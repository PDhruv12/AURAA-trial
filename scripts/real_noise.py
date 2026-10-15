"""Test A: REAL recorded noise (MIT-BIH Noise Stress Test Database) added to the VitalDB test windows. Eval only.
Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/real_noise.py --config configs/base.yaml configs/exp/vitaldb.yaml --task hypo10

Every noise type so far came from our own generator, which also produced the novel model's training noise. NSTDB has
three 30-min records of pure artifact recorded from active volunteers (electrodes placed where the ECG is not visible):
  bw  baseline wander      ma  muscle artifact      em  electrode motion (the hardest; can look like beats)
They are resampled to the store's rate and scaled to unit robust scale (median / central-98% range, as the store's
normalisation), then added to the NORMALISED test windows: runs of 2-8 consecutive patches on one channel, until a fraction
rho of the eligible (channel, patch) cells is corrupted, noise std = --amp x the channel's normal scale. The corrupted
cells are known, so r's detection and an oracle r can be scored as in ablate_r.py. NSTDB is ECG electrode noise: on PPG /
ABP it is an approximation (--channels ECG restricts it to the ECG channel).

Models: novel (learned r), novel r=1, novel oracle r, baseline, baseline+SQI (see real_artifacts.py).
Download (open access, ~6 MB):  see README / the command in PROGRESS.md (wfdb.dl_database("nstdb", ...)).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from real_artifacts import sqi_flags
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from auraa.config import load_config
from auraa.data import open_source
from auraa.data.dataset import WindowDataset, collate
from auraa.metrics import paired_bootstrap_delta, predict_many, task_metrics
from auraa.models import build_model
from auraa.train import best_or_last, run_dir, with_seed
from auraa.utils import resolve_device

TYPES = {"bw": 1, "ma": 2, "em": 3}
MODELS = ("novel", "novel r=1", "novel oracle", "baseline", "baseline+SQI")


def load_noise(nstdb_dir: str, typ: str, fs: float) -> np.ndarray:
    """NSTDB noise record -> [2, T] at ``fs``, each channel centred and scaled to unit robust scale."""
    import wfdb

    rec = wfdb.rdrecord(str(Path(nstdb_dir) / typ))
    up, down = int(round(fs)), int(round(rec.fs))
    g = np.gcd(up, down)
    x = resample_poly(np.nan_to_num(rec.p_signal), up // g, down // g, axis=0).T
    p1, med, p99 = np.percentile(x, [1, 50, 99], axis=1, keepdims=True)
    return ((x - med) / np.maximum((p99 - p1) / 4.6527, 1e-6)).astype(np.float32)


class RealNoise(Dataset):
    """Test windows with real noise added to runs of patches (deterministic per sample, rho and type)."""

    def __init__(self, base: WindowDataset, noise: np.ndarray, typ: str, rho: float, amp: float, channels: list[int],
                 clip: float, seed: int):
        self.base, self.noise, self.typ, self.rho, self.amp = base, noise, typ, rho, amp
        self.channels, self.clip, self.seed = channels, clip, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        if self.rho <= 0:
            return s
        wave, valid = s["wave"].copy(), s["wave_valid"]
        P = valid.shape[1]
        L = wave.shape[1] // P
        ok = np.zeros_like(valid)
        ok[self.channels] = valid[self.channels]
        mask = np.zeros_like(valid)
        rng = np.random.default_rng([self.seed, int(s["sample_idx"]), int(round(self.rho * 1e4)), TYPES[self.typ], 99])
        left = int(round(self.rho * ok.sum()))
        while left > 0:
            free = np.flatnonzero(ok & ~mask)
            if len(free) == 0:
                break
            c, p = divmod(int(rng.choice(free)), P)
            k, end = min(int(rng.integers(2, 9)), left), p
            while end < P and end - p < k and ok[c, end] and not mask[c, end]:
                end += 1
            n = (end - p) * L
            src = self.noise[int(rng.integers(len(self.noise)))]
            start = int(rng.integers(0, len(src) - n))
            wave[c, p * L:end * L] += self.amp * src[start:start + n]
            mask[c, p:end] = True
            left -= end - p
        return {**s, "wave": np.clip(wave, -self.clip, self.clip).astype(np.float32), "corrupt_mask": mask}


class RMode(nn.Module):
    """Stands in for ``model.reliability``: learned r, r = 1, or oracle r (eps on corrupted tokens, 1 elsewhere)."""

    def __init__(self, learned: nn.Module, eps: float):
        super().__init__()
        self.learned, self.eps, self.mode, self.mask = learned, eps, "learned", None

    def forward(self, x, z_near, stats):
        r = self.learned(x, z_near, stats)
        if self.mode == "ones":
            return torch.ones_like(r)
        if self.mode == "oracle":
            return torch.where(self.mask, torch.full_like(r, self.eps), torch.ones_like(r))
        return r


class View(nn.Module):
    def __init__(self, model, mode=None, sqi=None):
        super().__init__()
        self.model, self.mode, self.sqi = model, mode, sqi

    def forward(self, batch, **kw):
        if self.sqi is not None:
            f = self.sqi(batch)
            batch = {**batch, "wave_valid": batch["wave_valid"] & ~(f["flat"] | f["clipped"] | f["level"])}
        if self.mode is not None:
            self.model.reliability.mode = self.mode
            self.model.reliability.mask = batch["corrupt_mask"].reshape(batch["corrupt_mask"].shape[0], -1)
        return self.model(batch, **kw)


class RDetect:
    """Hook on the learned-r novel model: r on corrupted vs clean valid tokens."""

    need_weights = False

    def __init__(self):
        self.r, self.m = [], []

    def __call__(self, batch, enc):
        v = enc.aux["tok_valid"]
        self.r.append(enc.aux["r"][v].float().cpu().numpy())
        self.m.append(batch["corrupt_mask"].reshape(v.shape)[v].cpu().numpy())

    def summary(self):
        r, m = np.concatenate(self.r), np.concatenate(self.m).astype(bool)
        if not 0 < m.sum() < len(m):
            return {}
        return {"r clean": r[~m].mean(), "r corrupt": r[m].mean(), "detect AUROC": roc_auc_score(m, 1 - r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--nstdb", default="../dataset_private/external/nstdb")
    ap.add_argument("--types", nargs="*", default=list(TYPES))
    ap.add_argument("--rhos", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--amp", type=float, default=2.0, help="noise std in units of the channel's normal scale")
    ap.add_argument("--channels", nargs="*", default=None, help="channels to corrupt (default: all)")
    ap.add_argument("--n-boot", type=int, default=0, help="0 = eval.n_boot")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    labels, chans = reader.meta["tasks"][a.task], list(reader.meta["channels"])
    ch_idx = [chans.index(c) for c in (a.channels or chans)]
    n_boot, seeds = a.n_boot or cfg.eval.n_boot, cfg.eval.seeds
    sqi = lambda b: sqi_flags(b, cfg.data.patch_len, cfg.data.wave_clip, 0.05, 4.0)
    noise = {t: load_noise(a.nstdb, t, cfg.data.sample_rate) for t in a.types}
    print(f"run {cfg.run_name}, task {a.task}, seeds {seeds}; NSTDB noise {a.types}, amp {a.amp}, channels "
          f"{[chans[i] for i in ch_idx]}\n", flush=True)

    models = {}
    for seed in seeds:
        c = with_seed(cfg, seed, a.task)
        for kind in ("novel", "baseline"):
            m = build_model(c, reader.meta, kind, a.task)
            m.load_state_dict(torch.load(best_or_last(run_dir(c, kind, seed, f"finetune_{a.task}")), map_location="cpu",
                                         weights_only=False)["model"])
            m = m.to(device).eval()
            if kind == "novel":
                m.reliability = RMode(m.reliability, cfg.model.eps)
                models.update({("novel", seed): View(m, "learned"), ("novel r=1", seed): View(m, "ones"),
                               ("novel oracle", seed): View(m, "oracle")})
            else:
                models.update({("baseline", seed): View(m), ("baseline+SQI", seed): View(m, sqi=sqi)})

    base = WindowDataset(reader, "test", cfg.data, task=a.task, subset="has_wave")
    rows = []
    for typ, rho in [("clean", 0.0)] + [(t, r) for t in a.types for r in a.rhos]:
        ds = RealNoise(base, noise.get(typ, np.zeros((1, 1), np.float32)), typ, rho, a.amp, ch_idx,
                       cfg.data.wave_clip, cfg.eval.noise_seed)
        dl = DataLoader(ds, batch_size=cfg.eval.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
        hooks = {("novel", s): RDetect() for s in seeds}
        y, probs, g, _ = predict_many(models, dl, device, hooks)
        row = {"noise": typ, "rho": rho}
        for k in MODELS:
            au = [task_metrics(y, probs[k, s], labels)["auroc"] for s in seeds]
            row[k] = f"{np.mean(au):.3f} ± {np.std(au, ddof=1) if len(au) > 1 else 0:.3f}"
        for x, z in (("novel", "baseline"), ("novel", "baseline+SQI"), ("novel", "novel r=1"), ("novel oracle", "novel")):
            d = paired_bootstrap_delta(y, np.stack([probs[x, s] for s in seeds]), np.stack([probs[z, s] for s in seeds]),
                                       g, n_boot)
            row[f"{x} − {z}"] = f"{d['delta']:+.3f} [{d.get('delta_lo', np.nan):+.3f}, {d.get('delta_hi', np.nan):+.3f}]"
        det = pd.DataFrame([hooks["novel", s].summary() for s in seeds])
        for col in det.columns:
            row[col] = f"{det[col].mean():.3f}"
        rows.append(row)
        print(f"{typ} rho={rho} done", flush=True)

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print("\nAUROC (mean ± std over seeds); deltas: paired, patient bootstrap [95% CI]; r columns: novel model, "
          "mean over seeds\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
