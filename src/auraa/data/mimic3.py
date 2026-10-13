"""MIMIC-III adapter: benchmark samples + Waveform Database Matched Subset -> window store.

Samples, labels and the train/val/test split come from the MIMIC-III benchmark (Harutyunyan et al.;
https://github.com/YerevaNN/mimic3-benchmarks, run up to `split_train_val`). We never invent labels:

  ihm     in-hospital mortality, predicted at 48 h after ICU admission        -> y_ihm
  decomp  death within the next 24 h, predicted hourly (every k-th hour kept)  -> y_decomp
  pheno   25 acute-care phenotypes, predicted at the end of the stay           -> 25 label columns

Each sample (subject, ICU episode, prediction time t*) becomes one store row:
  waveform  the window_s seconds ending at t* from the matched-subset records (ECG II / PLETH / ABP,
            resampled to sample_rate). None if no record covers it well enough (EHR-only sample).
  EHR       events known at t* within the lookback: the benchmark's 17 clinical variables (numeric
            values, charttime as in the benchmark), medications from INPUTEVENTS_MV/CV and, optionally,
            notes (not discharge summaries) — both only if STORETIME <= t*.
A sample with a waveform but no EHR is waveform-only. Missing modalities are kept, not dropped.

Preprocessing is parallel over subjects and resumable: each subject is written as its own store part.
"""

from __future__ import annotations

import json
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .store import (EHR_LAB, EHR_MED, EHR_TEXT, EHREvents, WindowRecord, finalize_store, part_done,
                    write_part)

TASK_DIRS = {"ihm": "in-hospital-mortality", "decomp": "decompensation", "pheno": "phenotyping"}
IHM_HOURS = 48.0
MAX_STORED_EVENTS = 1024  # most recent events kept per sample (dataset uses max_M; gap stress needs older ones)
_CTX: dict = {}  # per-build shared state, inherited by forked workers


# ------------------------------------------------------------------------------------------- samples
def _listfile(task_dir: Path, split: str) -> Path:
    for p in (task_dir / f"{split}_listfile.csv", task_dir / split / "listfile.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no {split} listfile in {task_dir} (run mimic3-benchmarks split_train_val)")


def load_samples(cfg: Config) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One row per (subject, episode, hours); a label column per task label (NaN = not in that task)."""
    mc = cfg.data.mimic3
    root = Path(mc.benchmark_root)
    frames, tasks = [], {}
    for task in mc.tasks:
        tdir = root / TASK_DIRS[task]
        per_split = []
        for split in ("train", "val", "test"):
            df = pd.read_csv(_listfile(tdir, split))
            m = df["stay"].str.extract(r"^(\d+)_episode(\d+)_")
            out = pd.DataFrame({"subject_id": m[0].astype(int), "episode": m[1].astype(int), "split": split})
            if task == "ihm":
                out["hours"] = IHM_HOURS
                out["y_ihm"] = df["y_true"].astype(float)
                tasks["ihm"] = ["y_ihm"]
            elif task == "decomp":
                out["hours"] = df["period_length"].astype(float)
                out["y_decomp"] = df["y_true"].astype(float)
                out = out[np.round(out["hours"]).astype(int) % mc.decomp_stride_h == 0]
                tasks["decomp"] = ["y_decomp"]
            else:
                names = [c for c in df.columns if c not in ("stay", "period_length")]
                out["hours"] = df["period_length"].astype(float)
                out[names] = df[names].astype(float).to_numpy()
                tasks["pheno"] = names
            per_split.append(out)
        frames.append(pd.concat(per_split, ignore_index=True))
    key = ["subject_id", "episode", "hours", "split"]
    samples = frames[0]
    for f in frames[1:]:  # the same (stay, t*) can belong to several tasks: one row, several labels
        samples = samples.merge(f, on=key, how="outer")
    return samples.sort_values(key).reset_index(drop=True), tasks


def _subject_dir(root: Path, subject: int) -> Path:
    for p in (root / "root" / "train" / str(subject), root / "root" / "test" / str(subject), root / "root" / str(subject)):
        if p.exists():
            return p
    raise FileNotFoundError(f"benchmark subject dir for {subject} not found under {root}/root")


def load_episode(root: Path, subject: int, episode: int) -> tuple[pd.Timestamp, pd.DataFrame]:
    """(ICU intime, the benchmark's episode time series with ``Hours`` since intime)."""
    d = _subject_dir(root, subject)
    icustay = int(pd.read_csv(d / f"episode{episode}.csv")["Icustay"].iloc[0])
    stays = pd.read_csv(d / "stays.csv")
    intime = pd.Timestamp(stays.loc[stays["ICUSTAY_ID"] == icustay, "INTIME"].iloc[0])
    return intime, pd.read_csv(d / f"episode{episode}_timeseries.csv")


# ------------------------------------------------------------------------------------------- clinical tables
def _read_filtered(path: Path, subjects: set[int], usecols: list[str], cache: Path, dates: list[str]) -> pd.DataFrame:
    """Chunked read of a big MIMIC csv(.gz) keeping only ``subjects``; cached as parquet."""
    if cache.exists():
        return pd.read_parquet(cache)
    if path.exists():
        parts = [c[c["SUBJECT_ID"].isin(subjects)] for c in pd.read_csv(path, usecols=usecols, chunksize=2_000_000)]
        df = pd.concat(parts, ignore_index=True)
    else:
        df = pd.DataFrame(columns=usecols)
    for c in dates:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache.with_suffix(".tmp"), index=False)
    cache.with_suffix(".tmp").replace(cache)
    return df


def _find(root: Path, name: str) -> Path:
    for p in (root / f"{name}.csv.gz", root / f"{name}.csv"):
        if p.exists():
            return p
    return root / f"{name}.csv.gz"


def load_meds(cfg: Config, subjects: set[int], cache: Path) -> pd.DataFrame:
    """Medication events: SUBJECT_ID, ITEMID, time (start/chart), avail (STORETIME, else time)."""
    root = Path(cfg.data.mimic3.clinical_root)
    mv = _read_filtered(_find(root, "INPUTEVENTS_MV"), subjects, ["SUBJECT_ID", "ITEMID", "STARTTIME", "STORETIME"],
                        cache / "inputevents_mv.parquet", ["STARTTIME", "STORETIME"])
    cv = _read_filtered(_find(root, "INPUTEVENTS_CV"), subjects, ["SUBJECT_ID", "ITEMID", "CHARTTIME", "STORETIME"],
                        cache / "inputevents_cv.parquet", ["CHARTTIME", "STORETIME"])
    meds = pd.concat([mv.rename(columns={"STARTTIME": "time"}), cv.rename(columns={"CHARTTIME": "time"})],
                     ignore_index=True).dropna(subset=["time"])
    meds["avail"] = meds["STORETIME"].fillna(meds["time"])
    return meds[["SUBJECT_ID", "ITEMID", "time", "avail"]]


def load_notes(cfg: Config, subjects: set[int], cache: Path) -> pd.DataFrame | None:
    """Note events (no discharge summaries: written after the fact, they leak the outcome)."""
    path = _find(Path(cfg.data.mimic3.clinical_root), "NOTEEVENTS")
    if not cfg.data.mimic3.text_emb_cache or not path.exists():
        return None
    notes = _read_filtered(path, subjects, ["ROW_ID", "SUBJECT_ID", "CHARTTIME", "CHARTDATE", "STORETIME", "CATEGORY"],
                           cache / "noteevents.parquet", ["CHARTTIME", "CHARTDATE", "STORETIME"])
    notes = notes[notes["CATEGORY"].str.strip().str.lower() != "discharge summary"].copy()
    notes["time"] = notes["CHARTTIME"].fillna(notes["CHARTDATE"])
    notes["avail"] = notes["STORETIME"].fillna(notes["time"] + pd.Timedelta(days=1))
    return notes.dropna(subset=["time"])[["SUBJECT_ID", "ROW_ID", "time", "avail"]]


# ------------------------------------------------------------------------------------------- waveforms
def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    from scipy.signal import resample_poly

    if abs(fs_in - fs_out) < 1e-6:
        return x
    fr = Fraction(fs_out / fs_in).limit_denominator(1000)
    nan = np.isnan(x)
    y = resample_poly(np.where(nan, 0.0, x), fr.numerator, fr.denominator, axis=-1)
    if nan.any():  # carry gaps through resampling
        y[resample_poly(nan.astype(float), fr.numerator, fr.denominator, axis=-1) > 0.1] = np.nan
    return y


class SubjectWaveforms:
    """The matched-subset waveform records of one subject; reads windows ending at absolute times."""

    def __init__(self, waveform_root: str, subject: int, cfg: Config):
        import wfdb

        self.wfdb, self.cfg = wfdb, cfg
        d = Path(waveform_root) / f"p{subject:06d}"[:3] / f"p{subject:06d}"
        self.records = []  # (dir, start, fs, [(segment name, first sample, n samples)])
        if not (d / "RECORDS").exists():
            return
        for name in (d / "RECORDS").read_text().split():
            if name.endswith("n"):  # numerics records, not waveforms
                continue
            h = wfdb.rdheader(str(d / name))
            if h.base_datetime is None:
                continue
            segs, pos = [], 0
            for seg, n in zip(getattr(h, "seg_name", None) or [name], getattr(h, "seg_len", None) or [h.sig_len]):
                if seg != "~" and not seg.endswith("_layout"):
                    segs.append((seg, pos, int(n)))
                pos += int(n)
            self.records.append((d, pd.Timestamp(h.base_datetime), float(h.fs), segs))

    def window(self, t_end: pd.Timestamp) -> np.ndarray | None:
        """[C, window_s * sample_rate] float32 in physical units (NaN where missing), or None."""
        dc = self.cfg.data
        aliases, C, T = dc.mimic3.channel_names, len(dc.channels), dc.window_len
        t0 = t_end - pd.Timedelta(seconds=dc.window_s)
        out = np.full((C, T), np.nan, np.float32)
        for d, start, fs, segs in self.records:
            pad = int(fs)  # 1 s margin each side keeps resampling-filter edge ringing out of the window
            a = int(np.floor((t0 - start).total_seconds() * fs)) - pad  # window in this record's samples
            b = a + int(round(dc.window_s * fs)) + 2 * pad
            buf = np.full((C, b - a), np.nan)
            for seg, s0, n in segs:
                lo, hi = max(a, s0), min(b, s0 + n)
                if lo >= hi:
                    continue
                sh = self.wfdb.rdheader(str(d / seg))
                names = list(sh.sig_name)
                idx = [(c, next((names.index(al) for al in aliases.get(ch, [ch]) if al in names), None))
                       for c, ch in enumerate(dc.channels)]
                idx = [(c, i) for c, i in idx if i is not None]
                if not idx:
                    continue
                rec = self.wfdb.rdrecord(str(d / seg), sampfrom=lo - s0, sampto=hi - s0, channels=[i for _, i in idx])
                for j, (c, _) in enumerate(idx):
                    buf[c, lo - a: hi - a] = rec.p_signal[:, j]
            if np.isfinite(buf).any():
                cut = int(round(pad * dc.sample_rate / fs))
                res = _resample(buf, fs, dc.sample_rate)[:, cut: cut + T]
                out[:, : res.shape[1]] = np.where(np.isnan(out[:, : res.shape[1]]), res, out[:, : res.shape[1]])
        ok = np.isfinite(out).mean(axis=1) >= dc.mimic3.min_valid_frac
        return out if ok.any() else None


# ------------------------------------------------------------------------------------------- per subject
def _ehr(cfg: Config, ts: pd.DataFrame, intime: pd.Timestamp, hours: float, meds: pd.DataFrame,
         notes: pd.DataFrame | None) -> EHREvents:
    dc = cfg.data
    lab_names, med_vocab, text_emb = _CTX["lab_names"], _CTX["med_vocab"], _CTX["text_emb"]
    t_star = intime + pd.Timedelta(hours=hours)
    onset_h = hours - dc.window_s / 3600  # times are relative to the waveform-window onset
    lo_h = hours - dc.ehr_lookback_h
    ev = []  # (t seconds, etype, feat, value, text row key)
    rows = ts[(ts["Hours"] >= lo_h) & (ts["Hours"] <= hours)]
    for f, col in enumerate(lab_names):
        if col in rows:
            v = pd.to_numeric(rows[col], errors="coerce")
            ok = v.notna()
            ev += [((h - onset_h) * 3600, EHR_LAB, f, float(x), None) for h, x in zip(rows["Hours"][ok], v[ok])]
    lo = t_star - pd.Timedelta(hours=dc.ehr_lookback_h)
    m = meds[(meds["time"] >= lo) & (meds["time"] <= t_star) & (meds["avail"] <= t_star)]
    other = len(med_vocab)
    ev += [((t - t_star).total_seconds() + dc.window_s, EHR_MED, med_vocab.get(int(i), other), 0.0, None)
           for t, i in zip(m["time"], m["ITEMID"])]
    if notes is not None and text_emb:
        nt = notes[(notes["time"] >= lo) & (notes["time"] <= t_star) & (notes["avail"] <= t_star)
                   & notes["ROW_ID"].isin(text_emb)]
        ev += [((t - t_star).total_seconds() + dc.window_s, EHR_TEXT, 0, 0.0, int(r))
               for t, r in zip(nt["time"], nt["ROW_ID"])]
    ev.sort(key=lambda e: e[0])
    ev = ev[-MAX_STORED_EVENTS:]
    texts = [text_emb[e[4]] for e in ev if e[1] == EHR_TEXT]
    return EHREvents(np.array([e[1] for e in ev], np.int8), np.array([e[2] for e in ev], np.int32),
                     np.array([e[3] for e in ev], np.float32), np.array([e[0] for e in ev], np.float32),
                     (np.stack(texts) if texts else np.zeros((0, dc.text_dim))).astype(np.float16))


def _process_subject(subject: int) -> int:
    cfg, samples = _CTX["cfg"], _CTX["samples"]
    root = Path(cfg.data.mimic3.benchmark_root)
    part = Path(cfg.data.store_dir) / "parts" / str(subject)
    rows = samples[samples["subject_id"] == subject]
    meds = _CTX["meds"][_CTX["meds"]["SUBJECT_ID"] == subject]
    notes = _CTX["notes"]
    notes = notes[notes["SUBJECT_ID"] == subject] if notes is not None else None
    waves = SubjectWaveforms(cfg.data.mimic3.waveform_root, subject, cfg)
    label_cols = [c for cols in _CTX["tasks"].values() for c in cols]
    records, episodes = [], {}
    for r in rows.to_dict("records"):
        ep = int(r["episode"])
        if ep not in episodes:
            episodes[ep] = load_episode(root, subject, ep)
        intime, ts = episodes[ep]
        t_star = intime + pd.Timedelta(hours=r["hours"])
        records.append(WindowRecord(subject, r["split"], waves.window(t_star),
                                    _ehr(cfg, ts, intime, r["hours"], meds, notes),
                                    {c: float(r[c]) for c in label_cols}))
    write_part(part, records, len(cfg.data.channels), len(_CTX["lab_names"]), cfg.data.text_dim)
    return len(records)


# ------------------------------------------------------------------------------------------- build
def build_mimic3_store(cfg: Config, progress: bool = True) -> None:
    dc, mc = cfg.data, cfg.data.mimic3
    out, cache = Path(dc.store_dir), Path(dc.store_dir) / "_cache"
    samples, tasks = load_samples(cfg)
    subjects = sorted(samples["subject_id"].unique().tolist())
    train_subjects = set(samples.loc[samples["split"] == "train", "subject_id"])
    meds = load_meds(cfg, set(subjects), cache)
    vocab_path = cache / "vocab.json"
    if vocab_path.exists():
        vocab = json.loads(vocab_path.read_text())
    else:  # from TRAIN subjects only
        top = meds.loc[meds["SUBJECT_ID"].isin(train_subjects), "ITEMID"].value_counts().head(mc.n_top_meds - 1)
        s0, e0 = samples.iloc[0]["subject_id"], samples.iloc[0]["episode"]
        lab_names = [c for c in load_episode(Path(mc.benchmark_root), int(s0), int(e0))[1].columns if c != "Hours"]
        vocab = {"med": [int(i) for i in top.index], "lab_names": lab_names}
        cache.mkdir(parents=True, exist_ok=True)
        vocab_path.write_text(json.dumps(vocab))
    text_emb = None
    if mc.text_emb_cache and Path(mc.text_emb_cache).exists():
        z = np.load(mc.text_emb_cache)
        text_emb = dict(zip(z["row_id"].tolist(), z["emb"]))
    _CTX.update(cfg=cfg, samples=samples, tasks=tasks, meds=meds, notes=load_notes(cfg, set(subjects), cache),
                lab_names=vocab["lab_names"], med_vocab={i: k for k, i in enumerate(vocab["med"])},
                text_emb=text_emb)

    todo = [s for s in subjects if not part_done(out / "parts" / str(s))]
    print(f"[mimic3] {len(samples)} samples, {len(subjects)} subjects, {len(subjects) - len(todo)} already done")
    if mc.workers > 1:
        with get_context("fork").Pool(mc.workers) as pool:
            it = pool.imap_unordered(_process_subject, todo)
            _drain(it, len(todo), progress)
    else:
        _drain(map(_process_subject, todo), len(todo), progress)
    finalize_store(out, {"source": "mimic3", "channels": list(dc.channels), "text_dim": dc.text_dim,
                         "sample_rate": dc.sample_rate, "window_s": dc.window_s, "tasks": tasks,
                         "n_lab_feats": len(vocab["lab_names"]), "n_med_types": mc.n_top_meds,
                         "lab_names": vocab["lab_names"]})


def _drain(it, n: int, progress: bool) -> None:
    if progress:
        from tqdm import tqdm

        it = tqdm(it, total=n, desc="mimic3 subjects")
    for _ in it:
        pass


def embed_notes(cfg: Config, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
    """Offline frozen note embeddings for benchmark subjects (needs ``uv sync --extra text``)."""
    from sentence_transformers import SentenceTransformer

    mc = cfg.data.mimic3
    out = mc.text_emb_cache or str(Path(cfg.data.store_dir).parent / "mimic3_notes_minilm.npz")
    subjects = set(load_samples(cfg)[0]["subject_id"])
    parts = [c[c["SUBJECT_ID"].isin(subjects) & (c["CATEGORY"].str.strip().str.lower() != "discharge summary")]
             for c in pd.read_csv(_find(Path(mc.clinical_root), "NOTEEVENTS"),
                                  usecols=["ROW_ID", "SUBJECT_ID", "CATEGORY", "TEXT"], chunksize=200_000)]
    df = pd.concat(parts, ignore_index=True)
    emb = SentenceTransformer(model_name).encode(
        df["TEXT"].fillna("").str.slice(0, 2000).tolist(), batch_size=64, show_progress_bar=True,
        normalize_embeddings=True)
    np.savez(out, row_id=df["ROW_ID"].to_numpy(), emb=emb.astype(np.float16))
    print(f"[embed-notes] wrote {out}; set data.mimic3.text_emb_cache to it")
