"""Shared data contract + the on-disk window store for real data.

Every source (MIMIC-III benchmark store, in-memory synthetic test source) exposes the same reader
interface:  ``meta`` (dict), ``index`` (DataFrame, one row per sample), ``get(sample_idx)``.

Time convention: seconds relative to the waveform-window onset. The window is [0, window_s) and ends
at the prediction time t*; EHR events are usually negative (the past).

Store layout (``store_dir``)::

    parts/<subject_id>/waves.npy     float16 [n_with_wave, C, T]   (memory-mapped at read time)
    parts/<subject_id>/ehr.npz       ragged EHR arrays + offsets + text embeddings
    parts/<subject_id>/index.parquet one row per sample of this subject
    parts/<subject_id>/stats.npz     train-split value samples for robust normalisation
    parts/<subject_id>/_DONE         part finished (preprocessing resumes by skipping done parts)
    index.parquet, meta.json         global index / metadata, written by ``finalize_store``
    _COMPLETE                        whole store finished

Index columns: sample_idx, subject_id, split, part, row, wave_row (-1 = no waveform), has_wave,
has_ehr, n_ehr, then one column per label (NaN where the sample isn't part of that task).
``meta["tasks"]`` maps task name -> list of its label columns.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# EHR event types
EHR_LAB = 0  # numeric observation (lab / vital): feat id in [0, n_lab_feats), value = measurement
EHR_MED = 1  # categorical medication / intervention: feat id in [0, n_med_types)
EHR_TEXT = 2  # free-text note: carries a frozen text embedding


@dataclass
class EHREvents:
    etype: np.ndarray  # int8 [M]
    feat: np.ndarray  # int32 [M]
    value: np.ndarray  # float32 [M]
    t: np.ndarray  # float32 [M] seconds rel. window onset
    text_emb: np.ndarray  # float16 [n_text, text_dim], rows aligned with etype == EHR_TEXT, in order

    @staticmethod
    def empty(text_dim: int) -> EHREvents:
        return EHREvents(np.zeros(0, np.int8), np.zeros(0, np.int32), np.zeros(0, np.float32),
                         np.zeros(0, np.float32), np.zeros((0, text_dim), np.float16))

    def __len__(self) -> int:
        return len(self.etype)


@dataclass
class WindowRecord:
    subject_id: int
    split: str
    wave: np.ndarray | None  # float32 [C, T] physical units, NaN in gaps; None = no waveform
    ehr: EHREvents
    labels: dict[str, float] = field(default_factory=dict)


def assign_subject_splits(subject_ids, fracs: tuple[float, float, float], seed: int) -> dict[int, str]:
    """Random subject-level split, decided before any windowing (sources without an official split)."""
    subjects = np.array(sorted({int(s) for s in subject_ids}))
    np.random.default_rng(seed).shuffle(subjects)
    n_train, n_val = round(fracs[0] * len(subjects)), round(fracs[1] * len(subjects))
    return {int(s): "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, s in enumerate(subjects)}


def check_disjoint(index_df: pd.DataFrame) -> None:
    """Raise if any subject appears in more than one split (spec 5.2.3)."""
    per_subject = index_df.groupby("subject_id")["split"].nunique()
    leaked = per_subject[per_subject > 1]
    if len(leaked):
        raise AssertionError(f"Subject leakage across splits: {leaked.index.tolist()[:10]}")


class NormStats:
    """Robust per-channel wave and per-feature lab scaling (feed it TRAIN samples only).

    centre = median, scale = (p99 - p1) / 4.653 (equals the std for clean Gaussian data), estimated from a bounded
    random subsample of values. Rare artifacts (< 1% of samples) barely move it; mean/std did: on VitalDB, ~0.15%
    glitch samples (up to 64,000 mmHg) inflated the ABP std from ~17 to ~2,200 and squashed every normal signal
    towards a constant. The central 98% (not the IQR) is used because ECG is mostly flat baseline with sharp QRS
    peaks: the IQR measured only the baseline (0.095 mV), pushing normal R-peaks to z ~ 16-20 (into the clip).
    """

    K = 2000  # values kept per channel / lab feature (per part, and again when merging)

    def __init__(self, n_channels: int, n_lab_feats: int, seed: int = 0):
        self.C, self.F = n_channels, n_lab_feats
        self.rng = np.random.default_rng(seed)
        self.w: list[list[np.ndarray]] = [[] for _ in range(n_channels)]
        self.l: list[list[np.ndarray]] = [[] for _ in range(n_lab_feats)]

    def _take(self, x: np.ndarray) -> np.ndarray:
        return x if len(x) <= self.K else self.rng.choice(x, self.K, replace=False)

    def add(self, wave: np.ndarray | None, ehr: EHREvents) -> None:
        if wave is not None:
            for c in range(self.C):
                x = wave[c][np.isfinite(wave[c])]
                if len(x):
                    self.w[c].append(self._take(x.astype(np.float32)))
        lab = (ehr.etype == EHR_LAB) & np.isfinite(ehr.value)
        for f in np.unique(ehr.feat[lab]):
            self.l[f].append(ehr.value[lab][ehr.feat[lab] == f].astype(np.float32))

    def _flat(self, lists) -> tuple[np.ndarray, np.ndarray]:
        vals = [self._take(np.concatenate(v)) if v else np.zeros(0, np.float32) for v in lists]
        ids = np.concatenate([np.full(len(v), i, np.int32) for i, v in enumerate(vals)]) if vals else np.zeros(0, np.int32)
        return (np.concatenate(vals) if vals else np.zeros(0, np.float32)), ids

    def arrays(self) -> dict[str, np.ndarray]:
        w, wc = self._flat(self.w)
        lv, lf = self._flat(self.l)
        return {"w_val": w, "w_ch": wc, "l_val": lv, "l_feat": lf, "shape": np.array([self.C, self.F])}

    def merge(self, a: dict) -> None:
        for c in range(self.C):
            v = a["w_val"][a["w_ch"] == c]
            if len(v):
                self.w[c].append(v)
        for f in np.unique(a["l_feat"]):
            self.l[f].append(a["l_val"][a["l_feat"] == f])

    @staticmethod
    def _robust(lists, n: int, default_scale: float = 1.0) -> tuple[list[float], list[float]]:
        centre, scale = [0.0] * n, [default_scale] * n
        for i, v in enumerate(lists):
            if not v:
                continue
            x = np.concatenate(v).astype(np.float64)
            p1, med, p99 = np.percentile(x, [1, 50, 99])
            sc = (p99 - p1) / 4.6527
            if sc <= 1e-8:  # e.g. mostly-constant values (drug rate 0): fall back to the std, then 1
                sc = float(np.std(x)) if np.std(x) > 1e-8 else 1.0
            centre[i], scale[i] = float(med), float(sc)
        return centre, scale

    def to_meta(self) -> dict:
        wm, ws = self._robust(self.w, self.C)
        lm, ls = self._robust(self.l, self.F)
        return {"wave_mean": wm, "wave_std": ws, "lab_mean": lm, "lab_std": ls, "norm": "median / central-98% range"}


# ------------------------------------------------------------------------------------------- writing
def part_done(part_dir: str | Path) -> bool:
    return (Path(part_dir) / "_DONE").exists()


def write_part(part_dir: str | Path, records: list[WindowRecord], n_channels: int, n_lab_feats: int,
               text_dim: int) -> None:
    """Write one subject's samples. ``_DONE`` is written last, so a crash leaves the part redoable."""
    d = Path(part_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "_DONE").unlink(missing_ok=True)
    stats = NormStats(n_channels, n_lab_feats, seed=int(records[0].subject_id) if records else 0)
    waves, rows = [], []
    for i, r in enumerate(records):
        if r.split == "train":
            stats.add(r.wave, r.ehr)
        wave_row = -1
        if r.wave is not None:
            wave_row = len(waves)
            waves.append(r.wave.astype(np.float16))
        rows.append({"subject_id": r.subject_id, "split": r.split, "row": i, "wave_row": wave_row,
                     "has_wave": r.wave is not None, "has_ehr": len(r.ehr) > 0, "n_ehr": len(r.ehr),
                     **r.labels})
    np.save(d / "waves.npy", np.stack(waves) if waves else np.zeros((0, n_channels, 0), np.float16))
    cat = lambda key, dt: np.concatenate([getattr(r.ehr, key) for r in records]).astype(dt)  # noqa: E731
    np.savez(d / "ehr.npz",
             offsets=np.cumsum([0] + [len(r.ehr) for r in records]).astype(np.int64),
             text_offsets=np.cumsum([0] + [len(r.ehr.text_emb) for r in records]).astype(np.int64),
             etype=cat("etype", np.int8), feat=cat("feat", np.int32), value=cat("value", np.float32),
             t=cat("t", np.float32),
             text_emb=np.concatenate([r.ehr.text_emb for r in records]).astype(np.float16).reshape(-1, text_dim))
    np.savez(d / "stats.npz", **stats.arrays())
    pd.DataFrame(rows).to_parquet(d / "index.parquet", index=False)
    (d / "_DONE").write_text("ok\n")


NORM_KEYS = ("wave_mean", "wave_std", "lab_mean", "lab_std", "norm")


def finalize_store(store_dir: str | Path, meta: dict, norm: dict | None = None) -> pd.DataFrame:
    """Combine finished parts into the global index + meta (train-only normalisation stats).

    ``norm``: normalisation to use instead (``NORM_KEYS``, e.g. a full run's, for an evaluation sample)."""
    d = Path(store_dir)
    parts = sorted(p for p in (d / "parts").iterdir() if part_done(p))
    frames, stats = [], None
    for p in parts:
        df = pd.read_parquet(p / "index.parquet")
        df["part"] = p.name
        frames.append(df)
        with np.load(p / "stats.npz") as z:
            s = {k: z[k] for k in z.files}
        if stats is None:
            stats = NormStats(*map(int, s["shape"]))
        stats.merge(s)
    index = pd.concat(frames, ignore_index=True)
    index.insert(0, "sample_idx", np.arange(len(index)))
    check_disjoint(index)
    index.to_parquet(d / "index.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({**meta, **(norm if norm is not None else stats.to_meta())}, indent=2))
    (d / "_COMPLETE").write_text("ok\n")
    return index


def store_is_complete(store_dir: str | Path) -> bool:
    return (Path(store_dir) / "_COMPLETE").exists()


# ------------------------------------------------------------------------------------------- reading
class StoreReader:
    def __init__(self, store_dir: str | Path, max_open_parts: int = 32):
        self.dir = Path(store_dir)
        if not store_is_complete(self.dir):
            raise FileNotFoundError(f"Store {self.dir} missing or incomplete (no _COMPLETE marker)")
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.index = pd.read_parquet(self.dir / "index.parquet")
        self.max_open = max_open_parts
        self._open: OrderedDict[str, tuple] = OrderedDict()  # LRU: part -> (waves memmap, ehr dict)

    def _part(self, name: str) -> tuple:
        if name in self._open:
            self._open.move_to_end(name)
            return self._open[name]
        p = self.dir / "parts" / name
        with np.load(p / "ehr.npz") as z:
            ehr = {k: z[k] for k in z.files}
        self._open[name] = (np.load(p / "waves.npy", mmap_mode="r"), ehr)
        if len(self._open) > self.max_open:  # dropping the memmap reference closes its file
            self._open.popitem(last=False)
        return self._open[name]

    def get(self, sample_idx: int) -> tuple[np.ndarray | None, EHREvents, pd.Series]:
        row = self.index.iloc[sample_idx]
        waves, z = self._part(str(row["part"]))
        r = int(row["row"])
        wave = None if row["wave_row"] < 0 else np.asarray(waves[int(row["wave_row"])], dtype=np.float32)
        a, b = z["offsets"][r], z["offsets"][r + 1]
        ta, tb = z["text_offsets"][r], z["text_offsets"][r + 1]
        ehr = EHREvents(z["etype"][a:b], z["feat"][a:b], z["value"][a:b], z["t"][a:b], z["text_emb"][ta:tb])
        return wave, ehr, row

    def __getstate__(self):  # DataLoader workers re-open their own files
        d = self.__dict__.copy()
        d["_open"] = OrderedDict()
        return d
