"""Torch Dataset over any window source, with noise injection and missing-modality / stress modes."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import DataCfg
from .noise import NOISE_TYPES, NoiseSpec, corrupt, noise_rng
from .store import EHR_LAB, EHR_MED, EHR_TEXT

# Which samples to use, by available modality (spec 5.2.4 + MedFuse-style paired/partial reporting).
SUBSETS = {
    "all": lambda ix: np.ones(len(ix), bool),
    "paired": lambda ix: (ix.has_wave & ix.has_ehr).to_numpy(),
    "ehr_only": lambda ix: (~ix.has_wave & ix.has_ehr).to_numpy(),
    "wave_only": lambda ix: (ix.has_wave & ~ix.has_ehr).to_numpy(),
    "has_wave": lambda ix: ix.has_wave.to_numpy(),
}


class WindowDataset(Dataset):
    """
    Selection:
      split                      train | val | test
      task                       keep samples labelled for this task (``meta["tasks"]``); adds ``y``
      subset                     see SUBSETS
    Perturbations (combinable):
      noise=NoiseSpec(...)       fixed, deterministic eval-time corruption
      pair_rho=(lo, hi)          pre-training: also return a noisy copy (random rho, deterministic per
                                 (seed, epoch, sample)) for the consistency loss; "wave" stays clean
      augment_rho=max            fine-tuning augmentation: "wave" itself is corrupted (rho ~ U[0, max],
                                 deterministic per (seed, epoch, sample)); ``return_clean`` adds "wave_clean"
      noise_types=(...)          corruption types used by pair / augmentation (held-out types stay unseen)
      drop_channels=[...]        channels removed: their tokens are marked invalid (never attended)
      drop_ehr                   EHR modality removed
      ehr_gap_h                  long-gap stress: drop EHR events from the last ``ehr_gap_h`` hours
    """

    def __init__(self, reader, split: str, cfg: DataCfg, task: str | None = None, subset: str = "all",
                 noise: NoiseSpec | None = None, pair_rho: tuple[float, float] | None = None,
                 drop_channels: list[str] | None = None, drop_ehr: bool = False, ehr_gap_h: float = 0.0,
                 seed: int = 0, augment_rho: float = 0.0, return_clean: bool = False,
                 noise_types: tuple[str, ...] | list[str] | None = None):
        meta = reader.meta
        assert list(meta["channels"]) == list(cfg.channels), (meta["channels"], cfg.channels)
        ix = reader.index
        keep = (ix["split"] == split).to_numpy() & SUBSETS[subset](ix)
        self.label_cols = list(meta["tasks"][task]) if task else []
        if self.label_cols:
            keep &= ix[self.label_cols].notna().all(axis=1).to_numpy()
        self.r, self.cfg, self.idx = reader, cfg, ix.index[keep].to_numpy()
        self.noise, self.pair_rho = noise, pair_rho
        self.augment_rho, self.return_clean = augment_rho, return_clean
        self.noise_types = tuple(noise_types) if noise_types else NOISE_TYPES
        self.drop_ch = np.array([c in (drop_channels or []) for c in meta["channels"]])
        self.drop_ehr, self.ehr_gap_s = drop_ehr, ehr_gap_h * 3600
        self.seed, self.epoch = seed, 0
        self.mean = np.asarray(meta["wave_mean"], np.float32)[:, None]
        self.std = np.asarray(meta["wave_std"], np.float32)[:, None]
        self.lab_mean = np.asarray(meta["lab_mean"], np.float32)
        self.lab_std = np.asarray(meta["lab_std"], np.float32)
        self.n_lab, self.n_med = int(meta["n_lab_feats"]), int(meta["n_med_types"])
        self.C, self.P, self.L = len(meta["channels"]), cfg.n_patches, cfg.patch_len

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.idx)

    def _norm(self, w: np.ndarray) -> np.ndarray:
        """Robust z-score with the train stats; clipped so artifacts saturate instead of exploding. NaN -> 0
        (those patches are masked invalid anyway)."""
        z = np.clip((w - self.mean) / self.std, -self.cfg.wave_clip, self.cfg.wave_clip)
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    def _wave(self, sidx: int, wave: np.ndarray | None) -> dict:
        C, P, L, fs = self.C, self.P, self.L, self.cfg.sample_rate
        if wave is None:  # no waveform: every token invalid (never attended), content irrelevant
            z = np.zeros((C, P * L), np.float32)
            out = {"wave": z, "wave_valid": np.zeros((C, P), bool), "corrupt_mask": np.zeros((C, P), bool)}
            if self.pair_rho is not None:
                out.update(wave_noisy=z, noisy_mask=out["corrupt_mask"])
            if self.return_clean:
                out["wave_clean"] = z
            return out
        wave = wave[:, : P * L]
        valid = (np.isnan(wave).reshape(C, P, L).mean(-1) < 0.5) & ~self.drop_ch[:, None]  # gaps -> invalid
        ch_std, clean = self.std[:, 0], np.nan_to_num(wave)
        cmask = np.zeros((C, P), bool)
        if self.noise is not None and self.noise.rho > 0:
            rng = noise_rng(self.noise.seed, sidx, self.noise.rho, self.noise.noise_type)
            wave, cmask = corrupt(clean, L, self.noise.rho, self.noise.noise_type, rng, ch_std, fs)
        elif self.augment_rho > 0:
            rng = np.random.default_rng([self.seed, self.epoch, sidx, 7])
            wave, cmask = corrupt(clean, L, float(rng.uniform(0, self.augment_rho)), "mixed", rng, ch_std, fs,
                                  self.noise_types)
        out = {"wave": self._norm(wave), "wave_valid": valid, "corrupt_mask": cmask & valid}
        if self.return_clean:
            out["wave_clean"] = self._norm(clean)
        if self.pair_rho is not None:
            rng = np.random.default_rng([self.seed, self.epoch, sidx, 11])
            noisy, nmask = corrupt(clean, L, float(rng.uniform(*self.pair_rho)), "mixed", rng, ch_std, fs,
                                   self.noise_types)
            out.update(wave_noisy=self._norm(noisy), noisy_mask=nmask & valid)
        return out

    def __getitem__(self, i: int) -> dict:
        sidx = int(self.idx[i])
        wave, ehr, row = self.r.get(sidx)
        out = {"sample_idx": sidx, "subject_id": int(row["subject_id"]), **self._wave(sidx, wave)}

        keep = np.ones(len(ehr), bool)
        if self.drop_ehr:
            keep[:] = False
        if self.ehr_gap_s > 0:
            keep &= ehr.t <= self.cfg.window_s - self.ehr_gap_s
        keep_idx = np.flatnonzero(keep)[-self.cfg.max_M:]  # the most recent max_M events
        et, ft, tt = ehr.etype[keep_idx], ehr.feat[keep_idx], ehr.t[keep_idx]
        val = ehr.value[keep_idx].copy()
        lab = et == EHR_LAB
        val[lab] = (val[lab] - self.lab_mean[ft[lab]]) / self.lab_std[ft[lab]]
        code = np.where(lab, ft, np.where(et == EHR_MED, self.n_lab + ft, self.n_lab + self.n_med))
        text = np.zeros((len(et), self.cfg.text_dim), np.float32)
        is_text = et == EHR_TEXT
        if is_text.any():
            text_row = np.cumsum(ehr.etype == EHR_TEXT) - 1  # row of each event within ehr.text_emb
            text[is_text] = ehr.text_emb[text_row[keep_idx][is_text]].astype(np.float32)
        out.update(ehr_code=code.astype(np.int64), ehr_type=et.astype(np.int64), ehr_value=val.astype(np.float32),
                   ehr_t=tt.astype(np.float32), ehr_text=text,
                   y=np.array([row[c] for c in self.label_cols], np.float32))
        return out


def collate(batch: list[dict]) -> dict:
    """Stack waves; pad EHR to the longest sequence in the batch (possibly 0) with a validity mask."""
    out = {k: torch.from_numpy(np.stack([b[k] for b in batch]))
           for k in ("wave", "wave_valid", "corrupt_mask", "wave_noisy", "noisy_mask", "wave_clean", "y")
           if k in batch[0]}
    out["sample_idx"] = torch.tensor([b["sample_idx"] for b in batch])
    out["subject_id"] = torch.tensor([b["subject_id"] for b in batch])
    B, M, D = len(batch), max(len(b["ehr_code"]) for b in batch), batch[0]["ehr_text"].shape[1]
    pad = {"ehr_code": torch.zeros(B, M, dtype=torch.long), "ehr_type": torch.zeros(B, M, dtype=torch.long),
           "ehr_value": torch.zeros(B, M), "ehr_t": torch.zeros(B, M), "ehr_text": torch.zeros(B, M, D)}
    valid = torch.zeros(B, M, dtype=torch.bool)
    for i, b in enumerate(batch):
        m = len(b["ehr_code"])
        for k, v in pad.items():
            v[i, :m] = torch.from_numpy(b[k])
        valid[i, :m] = True
    return {**out, **pad, "ehr_valid": valid}
