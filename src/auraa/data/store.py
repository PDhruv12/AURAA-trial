"""Shared data contract + the on-disk window store for real data.

Every source (MIMIC-III benchmark store, in-memory synthetic test source) exposes the same reader
interface:  ``meta`` (dict), ``index`` (DataFrame, one row per sample), ``get(sample_idx)``.

Time convention: seconds relative to the waveform-window onset. The window is [0, window_s) and ends
at the prediction time t*; EHR events are usually negative (the past).

Store layout (``store_dir``)::

    parts/<subject_id>/waves.npy     float16 [n_with_wave, C, T]   (memory-mapped at read time)
    parts/<subject_id>/ehr.npz       ragged EHR arrays + offsets + text embeddings
    parts/<subject_id>/index.parquet one row per sample of this subject
    parts/<subject_id>/stats.npz     train-split normalisation sums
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
    """Running per-channel wave and per-feature lab sums (feed it TRAIN samples only)."""

    def __init__(self, n_channels: int, n_lab_feats: int):
        self.s = {k: np.zeros(n_channels) for k in ("w_sum", "w_sq", "w_n")}
        self.s.update({k: np.zeros(n_lab_feats) for k in ("l_sum", "l_sq", "l_n")})

    def add(self, wave: np.ndarray | None, ehr: EHREvents) -> None:
        s = self.s
        if wave is not None:
            w = wave.astype(np.float64)
            ok = np.isfinite(w)
            s["w_sum"] += np.where(ok, w, 0).sum(1)
            s["w_sq"] += np.where(ok, w * w, 0).sum(1)
            s["w_n"] += ok.sum(1)
        lab = ehr.etype == EHR_LAB
        np.add.at(s["l_sum"], ehr.feat[lab], ehr.value[lab])
        np.add.at(s["l_sq"], ehr.feat[lab], ehr.value[lab] ** 2)
        np.add.at(s["l_n"], ehr.feat[lab], 1)

    def merge(self, other: dict) -> None:
        for k in self.s:
            self.s[k] += other[k]

    def to_meta(self) -> dict:
        s = self.s
        w_mean = s["w_sum"] / np.maximum(s["w_n"], 1)
        w_std = np.sqrt(np.maximum(s["w_sq"] / np.maximum(s["w_n"], 1) - w_mean**2, 1e-8))
        l_mean = s["l_sum"] / np.maximum(s["l_n"], 1)
        l_std = np.sqrt(np.maximum(s["l_sq"] / np.maximum(s["l_n"], 1) - l_mean**2, 1e-8))
        l_std[s["l_n"] < 2] = 1.0
        return {"wave_mean": w_mean.tolist(), "wave_std": w_std.tolist(),
                "lab_mean": l_mean.tolist(), "lab_std": l_std.tolist()}


# ------------------------------------------------------------------------------------------- writing
def part_done(part_dir: str | Path) -> bool:
    return (Path(part_dir) / "_DONE").exists()


def write_part(part_dir: str | Path, records: list[WindowRecord], n_channels: int, n_lab_feats: int,
               text_dim: int) -> None:
    """Write one subject's samples. ``_DONE`` is written last, so a crash leaves the part redoable."""
    d = Path(part_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "_DONE").unlink(missing_ok=True)
    stats = NormStats(n_channels, n_lab_feats)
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
    np.savez(d / "stats.npz", **stats.s)
    pd.DataFrame(rows).to_parquet(d / "index.parquet", index=False)
    (d / "_DONE").write_text("ok\n")


def finalize_store(store_dir: str | Path, meta: dict) -> pd.DataFrame:
    """Combine finished parts into the global index + meta (train-only normalisation stats)."""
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
            stats = NormStats(len(s["w_sum"]), len(s["l_sum"]))
        stats.merge(s)
    index = pd.concat(frames, ignore_index=True)
    index.insert(0, "sample_idx", np.arange(len(index)))
    check_disjoint(index)
    index.to_parquet(d / "index.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({**meta, **stats.to_meta()}, indent=2))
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
