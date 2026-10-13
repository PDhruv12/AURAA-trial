"""MIMIC-III adapter, end-to-end on a tiny fake benchmark + matched-subset waveforms + clinical tables
with the real file layouts and schemas."""

import numpy as np
import pandas as pd
import pytest
import torch

wfdb = pytest.importorskip("wfdb")

from auraa.config import load_config  # noqa: E402
from auraa.data.dataset import WindowDataset, collate  # noqa: E402
from auraa.data.mimic3 import build_mimic3_store, load_samples  # noqa: E402
from auraa.data.store import EHR_LAB, EHR_MED, StoreReader, check_disjoint  # noqa: E402
from auraa.models import build_model  # noqa: E402

FS = 125
SPLIT = {101: "train", 102: "train", 103: "train", 104: "train", 105: "val", 106: "val", 107: "test", 108: "test"}
WITH_WAVE = (101, 105, 107)  # record covering the 48 h prediction time
OFF_WAVE = 102  # has a record, but it covers no prediction time -> EHR-only samples
STAY_H = 60
PHENOS = ["Acute renal failure", "Sepsis"]


def intime(s: int) -> pd.Timestamp:
    return pd.Timestamp("2101-01-01 08:00:00") + pd.Timedelta(days=s - 100)


def _write_record(d, name: str, base: pd.Timestamp) -> None:
    """Master header (variable layout): seg1 450 s (II, PLETH, ABP=100), gap 60 s, seg2 300 s (II, PLETH)."""
    n1, gap, n2 = 450 * FS, 60 * FS, 300 * FS
    t = np.arange(n1) / FS
    s1 = np.stack([np.sin(2 * np.pi * 1.2 * t), 0.5 + 0.5 * np.cos(2 * np.pi * 1.2 * t), np.full(n1, 100.0)], 1)
    t = np.arange(n2) / FS
    s2 = np.stack([np.sin(2 * np.pi * 1.2 * t), 0.5 + 0.5 * np.cos(2 * np.pi * 1.2 * t)], 1)
    seg1, seg2 = f"{name[1:7]}_0001", f"{name[1:7]}_0002"
    wfdb.wrsamp(seg1, fs=FS, units=["mV", "NU", "mmHg"], sig_name=["II", "PLETH", "ABP"], p_signal=s1, fmt=["16"] * 3,
                adc_gain=[2000.0, 2000.0, 50.0], baseline=[0, 0, 0], write_dir=str(d))
    wfdb.wrsamp(seg2, fs=FS, units=["mV", "NU"], sig_name=["II", "PLETH"], p_signal=s2, fmt=["16"] * 2,
                adc_gain=[2000.0, 2000.0], baseline=[0, 0], write_dir=str(d))
    (d / f"{name[1:7]}_layout.hea").write_text(
        f"{name[1:7]}_layout 3 {FS} 0\n~ 0 2000/mV 16 0 0 0 0 II\n~ 0 2000/NU 16 0 0 0 0 PLETH\n~ 0 50/mmHg 16 0 0 0 0 ABP\n")
    (d / f"{name}.hea").write_text(
        f"{name}/4 3 {FS} {n1 + gap + n2} {base:%H:%M:%S}.000 {base:%d/%m/%Y}\n"
        f"{name[1:7]}_layout 0\n{seg1} {n1}\n~ {gap}\n{seg2} {n2}\n")


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    root = tmp_path_factory.mktemp("mimic3")
    bench, waves, clin = root / "bench", root / "mimic3wdb-matched", root / "mimic3"
    rng = np.random.default_rng(0)
    lists = {t: {s: [] for s in ("train", "val", "test")} for t in ("ihm", "decomp", "pheno")}
    for s, split in SPLIT.items():
        d = bench / "root" / ("test" if split == "test" else "train") / str(s)
        d.mkdir(parents=True)
        pd.DataFrame({"SUBJECT_ID": [s], "HADM_ID": [s * 10], "ICUSTAY_ID": [s * 100], "INTIME": [intime(s)],
                      "OUTTIME": [intime(s) + pd.Timedelta(hours=STAY_H)]}).to_csv(d / "stays.csv", index=False)
        pd.DataFrame({"Icustay": [s * 100], "Mortality": [int(s == 101)]}).to_csv(d / "episode1.csv", index=False)
        hours = np.arange(0, STAY_H, 1.0)
        ts = pd.DataFrame({"Hours": hours, "Heart Rate": 80 + hours, "Glucose": np.where(hours % 6 == 0, 120.0, np.nan),
                           "Glascow coma scale eye opening": "4 Spontaneously"})
        ts = pd.concat([ts, pd.DataFrame({"Hours": [48.5], "Heart Rate": [999.0]})]).sort_values("Hours")
        ts.to_csv(d / "episode1_timeseries.csv", index=False)
        stay = f"{s}_episode1_timeseries.csv"
        lists["ihm"][split].append({"stay": stay, "y_true": int(s == 101)})
        for h in range(5, STAY_H):
            lists["decomp"][split].append({"stay": stay, "period_length": float(h), "y_true": int(s == 101 and h >= 40)})
        lists["pheno"][split].append({"stay": stay, "period_length": float(STAY_H),
                                      **{p: int(rng.random() < 0.5) for p in PHENOS}})
    dirs = {"ihm": "in-hospital-mortality", "decomp": "decompensation", "pheno": "phenotyping"}
    for t, by_split in lists.items():
        (bench / dirs[t]).mkdir()
        for split, rows in by_split.items():
            pd.DataFrame(rows).to_csv(bench / dirs[t] / f"{split}_listfile.csv", index=False)

    rec_dirs = []
    for s in (*WITH_WAVE, OFF_WAVE):
        d = waves / f"p{s:06d}"[:3] / f"p{s:06d}"
        d.mkdir(parents=True)
        hour = 20.0 if s == OFF_WAVE else 48.0
        base = intime(s) + pd.Timedelta(hours=hour) - pd.Timedelta(seconds=600)
        name = f"p{s:06d}-{base:%Y-%m-%d-%H-%M}"
        _write_record(d, name, base)
        (d / "RECORDS").write_text(f"{name}\n{name}n\n")  # numerics record listed but absent: must be skipped
        rec_dirs.append(f"p{s:06d}"[:3] + f"/p{s:06d}/")
    (waves / "RECORDS").write_text("\n".join(rec_dirs) + "\n")

    clin.mkdir()
    i = intime(101)
    pd.DataFrame({"SUBJECT_ID": [101, 101, 999], "ITEMID": [221906, 221749, 221906],
                  "STARTTIME": [i + pd.Timedelta(hours=47), i + pd.Timedelta(hours=47.5), i],
                  "STORETIME": [i + pd.Timedelta(hours=47.2), i + pd.Timedelta(hours=49), i]}
                 ).to_csv(clin / "INPUTEVENTS_MV.csv.gz", index=False)
    pd.DataFrame({"SUBJECT_ID": [102], "ITEMID": [30051], "CHARTTIME": [intime(102) + pd.Timedelta(hours=10)],
                  "STORETIME": [intime(102) + pd.Timedelta(hours=10)]}).to_csv(clin / "INPUTEVENTS_CV.csv.gz", index=False)

    def cfg_for(store, workers=1):
        return load_config(overrides=[
            "data.source=mimic3", f"data.store_dir={store}", f"data.mimic3.benchmark_root={bench}",
            f"data.mimic3.waveform_root={waves}", f"data.mimic3.clinical_root={clin}", f"data.mimic3.workers={workers}",
            "model.d=32", "model.k_wearable=8", "model.k_clinical=4", "model.n_fusion_layers=1", "model.rel_hidden=16"])

    cfg = cfg_for(root / "store")
    build_mimic3_store(cfg, progress=False)
    return cfg, StoreReader(cfg.data.store_dir), cfg_for


def _row(reader, subject, hours_col_val):
    ix = reader.index
    return ix[(ix.subject_id == subject) & hours_col_val(ix)]


def test_samples_follow_benchmark(fake):
    cfg, _, _ = fake
    samples, tasks = load_samples(cfg)
    assert tasks == {"ihm": ["y_ihm"], "decomp": ["y_decomp"], "pheno": PHENOS}
    s101 = samples[samples.subject_id == 101]
    assert sorted(s101.hours) == [6, 12, 18, 24, 30, 36, 42, 48, 54, 60]  # decomp stride 6 + ihm 48 + pheno 60
    at48 = s101[s101.hours == 48].iloc[0]
    assert at48.y_ihm == 1 and at48.y_decomp == 1 and np.isnan(at48["Sepsis"])  # one row, two tasks
    assert dict(samples.groupby("subject_id").split.first()) == SPLIT


def test_store_index_splits_and_tasks(fake):
    _, reader, _ = fake
    check_disjoint(reader.index)
    assert reader.meta["tasks"]["pheno"] == PHENOS and reader.meta["source"] == "mimic3"
    assert dict(reader.index.groupby("subject_id").split.first()) == SPLIT
    assert reader.meta["lab_names"][:2] == ["Heart Rate", "Glucose"]


def test_waveform_window_is_aligned_to_t_star(fake):
    cfg, reader, _ = fake
    row = reader.index[(reader.index.subject_id == 101) & reader.index.y_ihm.notna()].iloc[0]
    wave, _, _ = reader.get(int(row.sample_idx))
    fs = cfg.data.sample_rate
    # window = [t*-300 s, t*] = record [300 s, 600 s]: seg1 (ABP=100) for 150 s, gap 60 s, seg2 (no ABP) 90 s
    abp, ecg = wave[2], wave[0]
    assert np.allclose(abp[: int(140 * fs)], 100, atol=0.5)
    assert np.isnan(abp[int(152 * fs):]).all()
    assert np.isnan(ecg[int(152 * fs): int(208 * fs)]).all() and np.isfinite(ecg[int(212 * fs):]).all()
    assert row.has_wave


def test_missing_waveform_gives_ehr_only_samples(fake):
    _, reader, _ = fake
    ix = reader.index
    assert not ix[ix.subject_id == 102].has_wave.any()  # record exists but covers no prediction time
    assert not ix[ix.subject_id == 103].has_wave.any()  # no record at all
    assert ix[ix.subject_id == 101].has_wave.sum() == 1  # only t* = 48 h is covered
    assert ix.has_ehr.all()
    _, ehr, _ = reader.get(int(ix[ix.subject_id == 103].iloc[0].sample_idx))
    assert reader.get(int(ix[ix.subject_id == 103].iloc[0].sample_idx))[0] is None and len(ehr) > 0


def test_ehr_is_cut_at_prediction_time(fake):
    cfg, reader, _ = fake
    row = reader.index[(reader.index.subject_id == 101) & reader.index.y_ihm.notna()].iloc[0]
    _, ehr, _ = reader.get(int(row.sample_idx))
    hr = ehr.value[(ehr.etype == EHR_LAB) & (ehr.feat == 0)]
    assert hr.max() == 80 + 48 and 999 not in hr  # the 48.5 h value is in the future
    assert (ehr.t <= cfg.data.window_s + 1e-3).all()
    assert (ehr.t >= cfg.data.window_s - cfg.data.ehr_lookback_h * 3600 - 1e-3).all()
    meds = ehr.t[ehr.etype == EHR_MED]
    assert len(meds) == 1  # the 47.5 h infusion was only stored at 49 h -> not yet known at 48 h
    assert meds[0] == pytest.approx(cfg.data.window_s - 3600)
    assert not (ehr.feat[ehr.etype == EHR_LAB] == 2).any()  # text GCS values are dropped, not invented


def test_rebuild_resumes_parts(fake):
    cfg, _, cfg_for = fake
    parts = cfg.data.store_dir + "/parts"
    mt = {p: (pd.Timestamp.now(), __import__("os").path.getmtime(f"{parts}/{p}/index.parquet")) for p in ("101", "102")}
    __import__("os").remove(f"{parts}/102/_DONE")  # as if the worker died while writing subject 102
    (pd.io.common.Path(cfg.data.store_dir) / "_COMPLETE").unlink()
    build_mimic3_store(cfg, progress=False)
    os = __import__("os")
    assert os.path.getmtime(f"{parts}/101/index.parquet") == mt["101"][1]  # untouched
    assert os.path.getmtime(f"{parts}/102/index.parquet") > mt["102"][1]  # redone
    assert (pd.io.common.Path(cfg.data.store_dir) / "_COMPLETE").exists()


def test_parallel_build_matches_sequential(fake, tmp_path):
    cfg, reader, cfg_for = fake
    c2 = cfg_for(tmp_path / "store_par", workers=3)
    build_mimic3_store(c2, progress=False)
    par = StoreReader(c2.data.store_dir)
    cols = ["subject_id", "split", "has_wave", "has_ehr", "n_ehr", "y_ihm", "y_decomp"]
    a = reader.index.sort_values(["subject_id", "row"])[cols].reset_index(drop=True)
    b = par.index.sort_values(["subject_id", "row"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert par.meta["wave_mean"] == pytest.approx(reader.meta["wave_mean"])


def test_reader_lru_and_models_run(fake):
    cfg, _, _ = fake
    reader = StoreReader(cfg.data.store_dir, max_open_parts=2)
    for i in range(len(reader.index)):
        reader.get(i)
        assert len(reader._open) <= 2
    for task, k in (("ihm", 1), ("decomp", 1), ("pheno", 2)):
        ds = WindowDataset(reader, "train", cfg.data, task=task)
        b = collate([ds[i] for i in range(min(6, len(ds)))])
        assert b["y"].shape[1] == k
        for kind in ("novel", "baseline"):
            logits, _ = build_model(cfg, reader.meta, kind, task)(b)
            assert logits.shape == (len(ds) if len(ds) < 6 else 6, k) and torch.isfinite(logits).all()
