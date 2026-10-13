"""Synthetic paired ECG / PPG / ABP + sparse irregular EHR generator with planted signal.

TEST-ONLY: never stored, never used for real results. ``SyntheticSource`` generates windows on demand
(deterministically from (seed, subject, window)) behind the same reader interface as the real store.

Planted structure (so both spec hypotheses are exercised):

* ``z_wave``   — within-window deterioration: HR ramps up, PPG amplitude and ABP pulse pressure fall.
                 The HR trend is visible in all three channels (redundancy for channel ablation).
* ``z_ehr``    — a single sparse anchor lab (lab feat 0, "lactate") is high; it sits hours in the past.
* ``y_binary`` = z_wave AND z_ehr (5% label noise). Either modality alone caps AUROC well below the
                 joint optimum, so a model whose EHR tokens are drowned out is measurably worse.
* ``y_hypo``       — MAP slides below 65 mmHg over the last ~2 minutes (ABP; weak EHR prior via text).
* ``y_arrhythmia`` — AF-like irregular RR with absent P-waves (ECG; PPG/ABP pulse irregularity),
                     weak EHR prior via an antiarrhythmic medication event.

Tasks: ``binary`` -> [y_binary], ``multilabel`` -> [y_hypo, y_arrhythmia]. A configurable fraction of
samples has no waveform or no EHR, like real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from ..config import DataCfg
from .store import EHR_LAB, EHR_MED, EHR_TEXT, EHREvents, NormStats, WindowRecord, check_disjoint

TASKS = {"binary": ["y_binary"], "multilabel": ["y_hypo", "y_arrhythmia"]}

LAB_LACTATE = 0
MED_VASOPRESSOR = 0
MED_ANTIARRHYTHMIC = 1


def assign_subject_splits(subject_ids, fracs: tuple[float, float, float], seed: int) -> dict[int, str]:
    """Random subject-level split (before any windowing)."""
    subjects = np.array(sorted({int(s) for s in subject_ids}))
    np.random.default_rng(seed).shuffle(subjects)
    n_train, n_val = round(fracs[0] * len(subjects)), round(fracs[1] * len(subjects))
    return {int(s): "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, s in enumerate(subjects)}


def _gauss(x, mu, amp, w):
    return amp * np.exp(-0.5 * ((x - mu) / w) ** 2)


def _templates(fs: float):
    """Single-beat templates; returns (template, zero_index) pairs."""
    pre, post = 0.3, 0.7
    x = np.arange(-pre, post, 1.0 / fs)
    z = int(round(pre * fs))
    qrst = _gauss(x, -0.035, -0.12, 0.012) + _gauss(x, 0, 1.0, 0.016) + _gauss(x, 0.035, -0.25, 0.014) \
        + _gauss(x, 0.28, 0.3, 0.05)
    ecg = qrst + _gauss(x, -0.18, 0.12, 0.025)
    ecg_af = qrst  # AF: no P wave
    xp = np.clip(x, 0, None)
    ppg = (xp**2) * np.exp(-xp / 0.07)
    ppg = ppg / ppg.max() + _gauss(x, 0.38, 0.25, 0.05) * (x > 0)
    abp = _gauss(x, 0.10, 1.0, 0.05) + _gauss(x, 0.32, 0.35, 0.05)
    return (ecg, z), (ecg_af, z), (ppg, z), (abp, z)


def _train(beats_idx: np.ndarray, amps: np.ndarray, tmpl: np.ndarray, z: int, T: int) -> np.ndarray:
    imp = np.zeros(T + len(tmpl))
    np.add.at(imp, beats_idx + z, amps)
    full = np.convolve(imp, tmpl, mode="full")
    return full[2 * z: 2 * z + T]


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class SyntheticGenerator:
    def __init__(self, cfg: DataCfg):
        self.cfg = cfg
        self.sc = cfg.synthetic
        self.fs = cfg.sample_rate
        self.T = cfg.window_len
        self.tmpl = _templates(self.fs)
        g = np.random.default_rng([self.sc.seed, 999])
        self.lab_mu = g.normal(0, 2, cfg.n_lab_feats)  # distractor lab feature means
        self.text_dir_ehr = g.normal(0, 1, cfg.text_dim)
        self.text_dir_ehr /= np.linalg.norm(self.text_dir_ehr)
        self.text_dir_hypo = g.normal(0, 1, cfg.text_dim)
        self.text_dir_hypo /= np.linalg.norm(self.text_dir_hypo)

    # -------------------------------------------------------------------------------------------
    def _waveform(self, rng, subj: dict, z_wave: bool, y_hypo: bool, y_arr: bool) -> np.ndarray:
        fs, T = self.fs, self.T
        t = np.arange(T) / fs
        frac = t / t[-1]
        ramp = _smoothstep(frac * 1.2 - 0.1) if z_wave else np.zeros(T)
        resp_f = rng.uniform(0.2, 0.33)
        resp = np.sin(2 * np.pi * resp_f * t + rng.uniform(0, 2 * np.pi))
        hr = subj["hr"] + 28.0 * ramp + 2.0 * resp

        # Beat times (sequential integration of instantaneous HR).
        beats = []
        tb = rng.uniform(0, 0.6)
        while tb < t[-1]:
            beats.append(tb)
            rr = 60.0 / hr[min(int(tb * fs), T - 1)]
            jitter = np.clip(rng.normal(0, 0.22), -0.4, 0.5) if y_arr else rng.normal(0, 0.02)
            tb += rr * (1.0 + jitter)
        beats = np.asarray(beats)
        bidx = np.clip(np.round(beats * fs).astype(int), 0, T - 1)
        n = len(bidx)

        (ecg_t, z), (ecg_af_t, _), (ppg_t, _), (abp_t, _) = self.tmpl
        ecg = _train(bidx, subj["ecg_amp"] * np.ones(n), ecg_af_t if y_arr else ecg_t, z, T)
        ecg += 0.06 * resp + rng.normal(0, 0.02, T)

        perf = (1.0 - 0.5 * ramp) * (1 + 0.05 * resp)
        ppg_idx = np.clip(bidx + int(0.2 * fs), 0, T - 1)
        ppg = _train(ppg_idx, subj["ppg_amp"] * perf[ppg_idx], ppg_t, z, T)
        ppg += rng.normal(0, 0.01, T)

        pp = subj["pp"] * (1.0 - 0.35 * ramp)
        abp_idx = np.clip(bidx + int(0.12 * fs), 0, T - 1)
        pulse = _train(abp_idx, pp[abp_idx], abp_t, z, T)
        pulse -= uniform_filter1d(pulse, size=int(1.5 * fs), mode="nearest")
        mean_ap = np.full(T, subj["map"]) + 1.5 * resp
        if y_hypo:
            onset = rng.uniform(0.55, 0.7)
            drop = subj["map"] - rng.uniform(48, 60)
            mean_ap -= drop * _smoothstep((frac - onset) / (1.0 - onset))
        abp = mean_ap + pulse + rng.normal(0, 0.5, T)
        return np.stack([ecg, ppg, abp]).astype(np.float32)

    # -------------------------------------------------------------------------------------------
    def _ehr(self, rng, z_ehr: bool, y_hypo: bool, y_arr: bool) -> EHREvents:
        cfg, sc = self.cfg, self.sc
        a_lo, a_hi = sc.anchor_range_h
        ev = []  # (etype, feat, value, t_seconds, text_vec|None)
        t_anchor = rng.uniform(a_lo, a_hi) * 3600
        lact = rng.normal(4.5, 0.7) if z_ehr else max(0.3, rng.normal(1.2, 0.4))
        ev.append((EHR_LAB, LAB_LACTATE, lact, t_anchor, None))
        if rng.random() < (0.6 if z_ehr else 0.15):
            ev.append((EHR_MED, MED_VASOPRESSOR, 0.0, min(t_anchor + rng.uniform(0, 2 * 3600), -60.0), None))
        if rng.random() < (0.35 if y_arr else 0.1):
            ev.append((EHR_MED, MED_ANTIARRHYTHMIC, 0.0, -rng.uniform(0, 12 * 3600), None))
        for _ in range(rng.integers(0, 4)):
            v = rng.normal(0, 1, cfg.text_dim) / np.sqrt(cfg.text_dim)
            v += 0.08 * (self.text_dir_ehr if z_ehr else -self.text_dir_ehr)
            v += 0.05 * (self.text_dir_hypo if y_hypo else -self.text_dir_hypo)
            ev.append((EHR_TEXT, 0, 0.0, -rng.uniform(0, cfg.ehr_lookback_h * 3600), v))

        d_lo, d_hi = sc.n_distractors
        n_dist = min(int(rng.integers(d_lo, d_hi + 1)), cfg.max_M - len(ev))
        recent_frac = 0.7
        for _ in range(n_dist):
            if rng.random() < recent_frac:
                te = -rng.uniform(0, 6 * 3600)
            else:
                te = -rng.uniform(0, cfg.ehr_lookback_h * 3600)
            if rng.random() < 0.75:
                f = int(rng.integers(2, cfg.n_lab_feats))
                ev.append((EHR_LAB, f, rng.normal(self.lab_mu[f], 1.0), te, None))
            else:
                ev.append((EHR_MED, int(rng.integers(2, cfg.n_med_types)), 0.0, te, None))

        ev.sort(key=lambda e: e[3])
        texts = [e[4] for e in ev if e[0] == EHR_TEXT]
        return EHREvents(
            etype=np.array([e[0] for e in ev], np.int8),
            feat=np.array([e[1] for e in ev], np.int32),
            value=np.array([e[2] for e in ev], np.float32),
            t=np.array([e[3] for e in ev], np.float32),
            text_emb=(np.stack(texts) if texts else np.zeros((0, cfg.text_dim))).astype(np.float16),
        )

    # -------------------------------------------------------------------------------------------
    def latents(self, subject_id: int, window_id: int) -> dict:
        """Labels, latents and modality availability, from their own RNG stream."""
        rng = np.random.default_rng([self.sc.seed, subject_id, window_id, 0])
        z_wave = bool(rng.random() < 0.5)
        z_ehr = bool(rng.random() < 0.5)
        y1 = z_wave and z_ehr
        if rng.random() < 0.05:
            y1 = not y1
        out = {"y_binary": float(y1), "y_hypo": float(rng.random() < 0.3),
               "y_arrhythmia": float(rng.random() < 0.25), "z_wave": float(z_wave), "z_ehr": float(z_ehr)}
        u = rng.random()  # at most one modality missing
        out["has_wave"] = not (u < self.sc.missing_wave_frac)
        out["has_ehr"] = not (self.sc.missing_wave_frac <= u < self.sc.missing_wave_frac + self.sc.missing_ehr_frac)
        return out

    def window(self, subject_id: int, window_id: int, split: str = "") -> WindowRecord:
        srng = np.random.default_rng([self.sc.seed, subject_id])
        subj = {
            "hr": srng.uniform(60, 95), "map": srng.uniform(75, 95), "pp": srng.uniform(35, 55),
            "ppg_amp": srng.uniform(0.8, 1.2), "ecg_amp": srng.uniform(0.8, 1.2),
        }
        lat = self.latents(subject_id, window_id)
        z_wave, z_ehr, y_hypo, y_arr = (bool(lat[k]) for k in ("z_wave", "z_ehr", "y_hypo", "y_arrhythmia"))
        wave = self._waveform(np.random.default_rng([self.sc.seed, subject_id, window_id, 1]),
                              subj, z_wave, y_hypo, y_arr) if lat["has_wave"] else None
        ehr = self._ehr(np.random.default_rng([self.sc.seed, subject_id, window_id, 2]), z_ehr, y_hypo, y_arr) \
            if lat["has_ehr"] else EHREvents.empty(self.cfg.text_dim)
        labels = {k: lat[k] for k in ("y_binary", "y_hypo", "y_arrhythmia")}
        return WindowRecord(subject_id, split, wave, ehr, labels)


class SyntheticSource:
    """In-memory, on-demand synthetic dataset with the reader interface (``meta``, ``index``, ``get``).

    Normalisation stats come from the first ``n_norm`` train windows (train subjects only, as for real data).
    """

    def __init__(self, cfg: DataCfg, n_norm: int = 64):
        sc = cfg.synthetic
        self.gen = SyntheticGenerator(cfg)
        splits = assign_subject_splits(range(sc.n_subjects), cfg.split_fracs, cfg.split_seed)
        rows = [{"subject_id": s, "window_id": w, "split": splits[s], **self.gen.latents(s, w)}
                for s in range(sc.n_subjects) for w in range(sc.windows_per_subject)]
        self.index = pd.DataFrame(rows)
        self.index.insert(0, "sample_idx", np.arange(len(self.index)))
        check_disjoint(self.index)
        stats = NormStats(len(cfg.channels), cfg.n_lab_feats)
        for r in self.index[self.index.split == "train"].head(n_norm).itertuples():
            rec = self.gen.window(r.subject_id, r.window_id)
            stats.add(rec.wave, rec.ehr)
        self.meta = {"source": "synthetic", "channels": list(cfg.channels), "text_dim": cfg.text_dim,
                     "sample_rate": cfg.sample_rate, "window_s": cfg.window_s, "n_lab_feats": cfg.n_lab_feats,
                     "n_med_types": cfg.n_med_types, "tasks": TASKS, **stats.to_meta()}

    def get(self, sample_idx: int) -> tuple[np.ndarray | None, EHREvents, pd.Series]:
        row = self.index.iloc[sample_idx]
        rec = self.gen.window(int(row["subject_id"]), int(row["window_id"]))
        return rec.wave, rec.ehr, row
