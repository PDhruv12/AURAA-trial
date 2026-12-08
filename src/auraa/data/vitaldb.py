"""VitalDB adapter (open access, intra-operative): hypotension onset + post-op AKI -> window store.

Data (https://vitaldb.net): per surgery a ``.vital`` file with waveforms, plus public ``cases`` and ``labs``
tables. Times in the tables are seconds from case start (= row 0 of the signals).

Tasks (labels computed here with fixed, documented definitions):
  hypo<h>  hypotension ONSET within the next h minutes. t* every ``hypo_stride_s`` during surgery (cases with
           an arterial line). y = 1 if MAP < ``map_threshold`` for >= ``hypo_min_s`` starts in (t*, t*+h];
           no label if MAP was already below the threshold in the 60 s before t* (onset only) or if MAP is
           mostly missing in the horizon. MAP = 2-s mean of the arterial waveform; implausible values
           (< 20 or > 200 mmHg) are treated as missing for LABELLING only (inputs keep artifacts).
  aki      post-op acute kidney injury (KDIGO creatinine criteria), predicted at the end of surgery:
           post-op cr rise >= 0.3 mg/dL within 48 h, or >= 1.5 x baseline within 7 days. Baseline = last
           pre-op cr, else ``preop_cr``. No label if no post-op cr within 7 days.

Inputs at t*: the ``window_s`` seconds of ECG II / PLETH / ART ending at t* (100 Hz), and EHR known at t*
within the lookback: labs (``dt <= t*``, ``dt`` taken as availability time) and drug infusion rates as
numeric events (start / stop / rate change >= ``drug_change_ratio``).

Cohort: a fixed subset of ``max_cases`` cases, sampled by patient (seeded) from cases with ECG II or PLETH;
the list is saved and reused. Split: by patient, ``data.split_fracs``. Each case's signals are downloaded
ONCE into ``cache_dir/raw/<caseid>.npz``; rebuilding the store (other horizons, stride, labels) is offline.
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.request
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import atomic_npz_save
from .store import (EHR_LAB, NORM_KEYS, EHREvents, WindowRecord, assign_subject_splits, finalize_store, part_done,
                    write_part)

API = "https://api.vitaldb.net"
PRE_HYPO_S = 60.0  # onset only: no MAP below threshold in this many seconds before t*
MAP_PLAUSIBLE = (20.0, 200.0)
_CTX: dict = {}  # per-build shared state, inherited by forked workers


# ------------------------------------------------------------------------------------------- network
def _get_csv(url: str) -> pd.DataFrame:
    raw = urllib.request.urlopen(urllib.request.Request(url, headers={"Accept-Encoding": "gzip"}), timeout=600).read()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")


def fetch_tables() -> dict[str, pd.DataFrame]:
    """The public cases / labs / track-list tables (network)."""
    return {name: _get_csv(f"{API}/{name}") for name in ("cases", "labs", "trks")}


def fetch_signals(caseid: int, wave_tracks: list[str], drug_tracks: list[str], fs: float):
    """(waves [n_tracks, T] at ``fs`` Hz, drug rates [n_drugs, T1] at 1 Hz), from one ``.vital`` download."""
    import vitaldb
    from vitaldb.dataset import DATASET_VERSION, api_url

    vf = vitaldb.VitalFile(f"{api_url}/{DATASET_VERSION}/{caseid}.vital", wave_tracks + drug_tracks)
    waves = vf.to_numpy(wave_tracks, 1.0 / fs).T
    drugs = vf.to_numpy(drug_tracks, 1.0).T
    return waves, drugs


# ------------------------------------------------------------------------------------------- caches
def load_tables(cache: Path) -> dict[str, pd.DataFrame]:
    out = {}
    if all((cache / f"{n}.parquet").exists() for n in ("cases", "labs", "trks")):
        return {n: pd.read_parquet(cache / f"{n}.parquet") for n in ("cases", "labs", "trks")}
    cache.mkdir(parents=True, exist_ok=True)
    for name, df in fetch_tables().items():
        df.to_parquet(cache / f"{name}.tmp", index=False)
        (cache / f"{name}.tmp").replace(cache / f"{name}.parquet")
        out[name] = df
    return out


def select_cases(cfg: Config, tables: dict, cache: Path) -> list[int]:
    """Fixed case subset (by patient, seeded), saved and reused so rebuilds never change it."""
    vc = cfg.data.vitaldb
    path = cache / "case_list.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["max_cases"], saved["seed"]) != (vc.max_cases, vc.case_seed):
            raise RuntimeError(f"{path} was made with max_cases={saved['max_cases']}, seed={saved['seed']}; "
                               "delete it (and the store) or use another cache_dir to change the subset")
        return saved["caseids"]
    trks = tables["trks"]
    has_wave = set(trks.loc[trks.tname.isin([vc.channel_tracks.get("ECG"), vc.channel_tracks.get("PPG")]), "caseid"])
    cases = tables["cases"][tables["cases"].caseid.isin(has_wave)]
    subjects = cases.subjectid.unique()
    np.random.default_rng(vc.case_seed).shuffle(subjects)
    by_subject = cases.groupby("subjectid").caseid.apply(list)
    chosen = []
    for s in subjects:
        if vc.max_cases and len(chosen) >= vc.max_cases:
            break
        chosen += [int(c) for c in by_subject[s]]
    chosen = sorted(chosen)
    path.write_text(json.dumps({"max_cases": vc.max_cases, "seed": vc.case_seed, "caseids": chosen}))
    return chosen


def _drug_events(rates: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse drug events from 1 Hz rate tracks: start, stop, or a relative change >= ``ratio``."""
    ts, fs, vs = [], [], []
    for f, r in enumerate(rates):
        last = 0.0
        for t in np.flatnonzero(np.isfinite(r)):
            v = float(r[t])
            start_stop = (last == 0) != (v == 0)
            big = last > 0 and v > 0 and abs(v - last) >= ratio * last
            if start_stop or big:
                ts.append(float(t))
                fs.append(f)
                vs.append(v)
                last = v
    return np.asarray(ts, np.float32), np.asarray(fs, np.int32), np.asarray(vs, np.float32)


def case_signals(cfg: Config, caseid: int) -> dict[str, np.ndarray]:
    """Cached per-case signals; downloads (once) only if the cache file is missing."""
    vc = cfg.data.vitaldb
    path = Path(vc.cache_dir) / "raw" / f"{caseid}.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    tracks = [vc.channel_tracks[c] for c in cfg.data.channels]
    waves, rates = fetch_signals(caseid, tracks, vc.drug_tracks, cfg.data.sample_rate)
    dt, df, dv = _drug_events(rates, vc.drug_change_ratio)
    out = {"wave": waves.astype(np.float16), "drug_t": dt, "drug_feat": df, "drug_value": dv}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz_save(path, **out)
    return out


def _download_one(caseid: int) -> int:
    case_signals(_CTX["cfg"], caseid)
    return caseid


# ------------------------------------------------------------------------------------------- labels
def map_1hz(abp: np.ndarray, fs: float) -> np.ndarray:
    """Mean arterial pressure at 1 Hz (2-s mean of the waveform); implausible values -> NaN."""
    n = len(abp) // int(fs)
    x = abp[: n * int(fs)].astype(np.float64).reshape(n, int(fs))
    with warnings.catch_warnings():  # all-NaN seconds (no arterial signal) -> NaN, silently
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(x, axis=1)
    m = pd.Series(m).rolling(2, min_periods=1).mean().to_numpy(copy=True)  # writable (pandas 3: read-only views)
    m[(m < MAP_PLAUSIBLE[0]) | (m > MAP_PLAUSIBLE[1])] = np.nan
    return m


def hypo_label(mp: np.ndarray, t_star: float, horizon_s: float, thr: float, min_s: float) -> float:
    """Onset of MAP < thr for >= min_s starting in (t*, t*+h]; NaN if already low before t* or no data."""
    t0 = int(t_star)
    before = mp[max(0, t0 - int(PRE_HYPO_S)): t0]
    if np.nanmin(before, initial=np.inf) < thr:
        return float("nan")  # already hypotensive: not an onset
    seg = mp[t0: t0 + int(horizon_s + min_s)]  # an event starting near the end of the horizon needs min_s more
    if len(seg) < horizon_s or np.isfinite(seg[: int(horizon_s)]).mean() < 0.5:
        return float("nan")
    low = np.nan_to_num(seg, nan=np.inf) < thr
    run = 0
    for i, v in enumerate(low):
        run = run + 1 if v else 0
        if run >= min_s and i - run + 1 < horizon_s:  # the low stretch started inside the horizon
            return 1.0
    return 0.0


def aki_label(cr: pd.DataFrame, opend: float, preop_cr: float) -> float:
    """KDIGO (creatinine) post-op AKI; ``cr`` has columns dt (s from case start) and result."""
    pre = cr[cr.dt < 0].sort_values("dt")
    base = float(pre.result.iloc[-1]) if len(pre) else preop_cr
    post = cr[(cr.dt > opend) & (cr.dt <= opend + 7 * 86400)]
    if not np.isfinite(base) or base <= 0 or post.empty:
        return float("nan")
    p48 = post[post.dt <= opend + 48 * 3600].result
    rise48 = len(p48) and float(p48.max()) - base >= 0.3
    return float(bool(rise48 or float(post.result.max()) >= 1.5 * base))


# ------------------------------------------------------------------------------------------- samples
def _ehr(cfg: Config, labs: pd.DataFrame, sig: dict, t_star: float) -> EHREvents:
    dc = cfg.data
    lab_names, n_labs = _CTX["lab_names"], len(_CTX["lab_names"])
    lo, onset = t_star - dc.ehr_lookback_h * 3600, t_star - dc.window_s
    lb = labs[(labs.dt <= t_star) & (labs.dt >= lo)]
    t = list(lb.dt - onset)
    feat = [lab_names[n] for n in lb.name]
    val = list(lb.result)
    dmask = (sig["drug_t"] <= t_star) & (sig["drug_t"] >= lo)
    t += list(sig["drug_t"][dmask] - onset)
    feat += list(n_labs + sig["drug_feat"][dmask])  # drug rates are numeric features after the labs
    val += list(sig["drug_value"][dmask])
    o = np.argsort(np.asarray(t, np.float64), kind="stable")
    n = len(o)
    return EHREvents(np.full(n, EHR_LAB, np.int8), np.asarray(feat, np.int32)[o], np.asarray(val, np.float32)[o],
                     np.asarray(t, np.float32)[o], np.zeros((0, dc.text_dim), np.float16))


def _window(cfg: Config, wave: np.ndarray, t_star: float) -> np.ndarray | None:
    dc = cfg.data
    fs, T = dc.sample_rate, dc.window_len
    b = int(round(t_star * fs))
    a = b - T
    out = np.full((wave.shape[0], T), np.nan, np.float32)
    lo, hi = max(a, 0), min(b, wave.shape[1])
    if hi > lo:
        out[:, lo - a: hi - a] = wave[:, lo:hi]
    ok = np.isfinite(out).mean(axis=1) >= dc.vitaldb.min_valid_frac
    return out if ok.any() else None


def case_records(cfg: Config, case: pd.Series, labs: pd.DataFrame, split: str) -> list[WindowRecord]:
    vc, dc = cfg.data.vitaldb, cfg.data
    sig = case_signals(cfg, int(case.caseid))
    wave = sig["wave"].astype(np.float32)
    opstart, opend = float(case.opstart), float(case.opend)
    if not (np.isfinite(opstart) and np.isfinite(opend)) or opend <= opstart:
        return []
    labels: dict[float, dict] = {}
    if "hypo" in vc.tasks and "ABP" in dc.channels:
        abp = wave[dc.channels.index("ABP")]
        if np.isfinite(abp).any():
            mp = map_1hz(abp, dc.sample_rate)
            for h in vc.hypo_horizons_min:
                t = opstart + dc.window_s
                while t <= opend - h * 60:
                    y = hypo_label(mp, t, h * 60, vc.map_threshold, vc.hypo_min_s)
                    labels.setdefault(round(t, 3), {})[f"y_hypo{h}"] = y
                    t += vc.hypo_stride_s
    if "aki" in vc.tasks:
        cr = labs[labs.name == "cr"]
        preop = float(case.preop_cr) if pd.notna(case.get("preop_cr")) else float("nan")
        labels.setdefault(round(opend, 3), {})["y_aki"] = aki_label(cr, opend, preop)
    cols = _CTX["label_cols"]
    out = []
    for t_star in sorted(labels):
        lab = {c: labels[t_star].get(c, float("nan")) for c in cols}
        if all(np.isnan(v) for v in lab.values()):
            continue  # unlabelled for every task (e.g. already hypotensive): skip
        out.append(WindowRecord(int(case.subjectid), split, _window(cfg, wave, t_star), _ehr(cfg, labs, sig, t_star), lab))
    return out


def _process_subject(subject: int) -> int:
    cfg = _CTX["cfg"]
    cases = _CTX["cases"][_CTX["cases"].subjectid == subject]
    split = _CTX["splits"][subject]
    records = []
    for _, case in cases.sort_values("caseid").iterrows():
        records += case_records(cfg, case, _CTX["labs_by_case"].get(int(case.caseid), _CTX["empty_labs"]), split)
    if records:
        write_part(Path(cfg.data.store_dir) / "parts" / str(subject), records, len(cfg.data.channels),
                   _CTX["n_feats"], cfg.data.text_dim)
    else:  # mark done so a resume doesn't retry it
        d = Path(cfg.data.store_dir) / "parts" / str(subject)
        d.mkdir(parents=True, exist_ok=True)
        (d / "_EMPTY").write_text("no labelled samples\n")
    return len(records)


def task_columns(cfg: Config) -> dict[str, list[str]]:
    vc = cfg.data.vitaldb
    tasks = {}
    if "hypo" in vc.tasks:
        tasks.update({f"hypo{h}": [f"y_hypo{h}"] for h in vc.hypo_horizons_min})
    if "aki" in vc.tasks:
        tasks["aki"] = ["y_aki"]
    return tasks


# ------------------------------------------------------------------------------------------- build
def _run(fn, items, workers: int, progress: bool, desc: str) -> None:
    if workers > 1 and len(items) > 1:
        with get_context("fork").Pool(workers) as pool:
            it = pool.imap_unordered(fn, items)
            _drain(it, len(items), progress, desc)
    else:
        _drain(map(fn, items), len(items), progress, desc)


def _drain(it, n: int, progress: bool, desc: str) -> None:
    if progress:
        from tqdm import tqdm

        it = tqdm(it, total=n, desc=desc)
    for _ in it:
        pass


def build_vitaldb_store(cfg: Config, progress: bool = True) -> None:
    dc, vc = cfg.data, cfg.data.vitaldb
    cache, out = Path(vc.cache_dir), Path(dc.store_dir)
    tables = load_tables(cache / "_cache")
    if vc.only_cases:  # evaluation sample: exactly these cases, all in the test split
        if not vc.norm_meta:
            raise ValueError("data.vitaldb.only_cases needs data.vitaldb.norm_meta: a test-only sample has no "
                             "training patients to compute the normalisation from")
        caseids = sorted(vc.only_cases)
    else:
        caseids = select_cases(cfg, tables, cache / "_cache")
    cases = tables["cases"][tables["cases"].caseid.isin(caseids)].copy()
    labs = tables["labs"][tables["labs"].caseid.isin(caseids)].copy()
    labs["result"] = pd.to_numeric(labs["result"], errors="coerce")
    labs = labs.dropna(subset=["dt", "result"])
    if vc.only_cases:
        splits = {int(s): "test" for s in cases.subjectid.unique()}
    else:
        splits = assign_subject_splits(cases.subjectid.unique(), dc.split_fracs, dc.split_seed)
    lab_names = sorted(tables["labs"].name.dropna().unique().tolist())
    drug_names = [t.split("/")[-1] for t in vc.drug_tracks]
    tasks = task_columns(cfg)
    _CTX.update(cfg=cfg, cases=cases, splits=splits, lab_names={n: i for i, n in enumerate(lab_names)},
                n_feats=len(lab_names) + len(drug_names), label_cols=[c for cols in tasks.values() for c in cols],
                labs_by_case={int(k): g for k, g in labs.groupby("caseid")}, empty_labs=labs.iloc[:0])

    # 1) download each case once (resumable: cached cases are skipped)
    todo = [c for c in caseids if not (cache / "raw" / f"{c}.npz").exists()]
    print(f"[vitaldb] {len(caseids)} cases ({len(caseids) - len(todo)} cached), {cases.subjectid.nunique()} patients")
    _run(_download_one, todo, vc.workers, progress, "vitaldb download")
    # 2) build the store per patient (offline; resumable)
    subjects = [s for s in sorted(cases.subjectid.unique().tolist())
                if not part_done(out / "parts" / str(s)) and not (out / "parts" / str(s) / "_EMPTY").exists()]
    _run(_process_subject, subjects, vc.workers, progress, "vitaldb samples")
    meta = {"source": "vitaldb", "channels": list(dc.channels), "text_dim": dc.text_dim,
            "sample_rate": dc.sample_rate, "window_s": dc.window_s, "tasks": tasks,
            "n_lab_feats": len(lab_names) + len(drug_names), "n_med_types": 1,
            "lab_names": lab_names + [f"rate:{d}" for d in drug_names]}
    finalize_store(out, meta, norm=reference_norm(vc.norm_meta, meta) if vc.norm_meta else None)


def reference_norm(path: str, meta: dict) -> dict:
    """Normalisation of another store (its meta.json), checked to describe the same inputs as ``meta``."""
    ref = json.loads(Path(path).read_text())
    for k in ("channels", "n_lab_feats", "n_med_types", "lab_names", "sample_rate", "window_s"):
        if ref.get(k) != meta[k]:
            raise ValueError(f"{path}: {k} differs from this store's ({ref.get(k)!r} vs {meta[k]!r})")
    return {k: ref[k] for k in NORM_KEYS} | {"norm_from": str(path)}
