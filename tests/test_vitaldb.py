"""VitalDB adapter on fake tables + signals (network functions monkeypatched): labels, EHR cut-off, splits,
download-once cache, resume and parallel build."""

import numpy as np
import pandas as pd
import pytest
import torch

from auraa.data import vitaldb as vdb
from auraa.data.dataset import WindowDataset, collate
from auraa.data.store import EHR_LAB, StoreReader, check_disjoint
from auraa.models import build_model

from .conftest import tiny_config

FS = 100
OPSTART, OPEND = 600.0, 2400.0  # 30-min surgery; signals cover [0, 2700) s
DUR = 2700
SUBJ = {1: 101, 2: 102, 3: 103, 4: 104, 5: 105, 6: 106, 7: 107, 8: 108, 9: 108}  # caseid -> subject (108 twice)
NO_ART = 3  # no arterial line
GAP = 4  # arterial pressure missing during most of the surgery


def _map(caseid: int) -> np.ndarray:
    m = np.full(DUR, 80.0)
    if caseid == 1:
        m[1500:1600] = 55.0  # 100 s below 65 -> an event starting at 1500 s
    if caseid == 2:
        m[1500:1540] = 55.0  # 40 s: too short to count
    if caseid == GAP:
        m[700:2400] = np.nan
    return m


def fake_tables():
    cases = pd.DataFrame({"caseid": list(SUBJ), "subjectid": list(SUBJ.values()), "opstart": OPSTART,
                          "opend": OPEND, "preop_cr": 1.0})
    day = 86400.0
    labs = [  # caseid, dt, name, result
        (1, -day, "cr", 1.0), (1, OPEND + day, "cr", 1.4),  # +0.4 within 48 h -> AKI
        (1, 1300.0, "lac", 2.5),  # arrives mid-surgery: visible at t* >= 1300 only
        (2, -day, "cr", 1.0), (2, OPEND + 5 * day, "cr", 1.6),  # 1.6 x baseline within 7 d -> AKI
        (3, OPEND + day, "cr", 1.1),  # no pre-op lab: baseline from preop_cr (1.0) -> no AKI
        (5, -day, "cr", 1.0), (5, OPEND + day, "cr", 1.0),
        (6, -day, "cr", 1.0), (6, OPEND + day, "cr", 1.0), (7, -day, "cr", 1.0), (7, OPEND + day, "cr", 1.0),
        (8, -day, "cr", 1.0), (8, OPEND + day, "cr", 1.2), (9, -day, "hb", 12.0),
    ]  # case 4: no post-op cr -> AKI undefined
    labs = pd.DataFrame(labs, columns=["caseid", "dt", "name", "result"])
    tracks = [(c, t) for c in SUBJ for t in ("SNUADC/ECG_II", "SNUADC/PLETH")] + \
             [(c, "SNUADC/ART") for c in SUBJ if c != NO_ART]
    return {"cases": cases, "labs": labs, "trks": pd.DataFrame(tracks, columns=["caseid", "tname"])}


def fake_signals_factory(log_path):
    def fake_signals(caseid, wave_tracks, drug_tracks, fs):
        with open(log_path, "a") as f:  # works across forked workers
            f.write(f"{caseid}\n")
        t = np.arange(DUR * FS) / FS
        ecg = np.sin(2 * np.pi * 1.2 * t)
        ppg = 0.5 + 0.5 * np.cos(2 * np.pi * 1.2 * t)
        abp = np.repeat(_map(caseid), FS) + 10 * np.sin(2 * np.pi * 1.2 * t)  # 1-s mean ~= MAP
        if caseid == NO_ART:
            abp[:] = np.nan
        rates = np.full((len(drug_tracks), DUR), np.nan)
        if caseid == 1:
            p = drug_tracks.index("Orchestra/PHEN_RATE")
            rates[p, ::5] = 0.0
            rates[p, 1000:2000:5] = 5.0  # start at 1000
            rates[p, 1500:1600:5] = 5.2  # +4%: pump jitter, no event
            rates[p, 1600:2000:5] = 10.0  # +92%: event at 1600; stop at 2000
        return np.stack([ecg, ppg, abp]), rates
    return fake_signals


def _cfg(root, workers=1, max_cases=0):
    cfg = tiny_config()
    cfg.data.source = "vitaldb"
    cfg.data.store_dir = str(root / "store")
    cfg.data.vitaldb.cache_dir = str(root / "cache")
    cfg.data.vitaldb.workers = workers
    cfg.data.vitaldb.max_cases = max_cases
    return cfg


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("vitaldb")
    log = root / "fetch.log"
    mp = pytest.MonkeyPatch()
    mp.setattr(vdb, "fetch_tables", fake_tables)
    mp.setattr(vdb, "fetch_signals", fake_signals_factory(log))
    cfg = _cfg(root)
    vdb.build_vitaldb_store(cfg, progress=False)
    yield cfg, StoreReader(cfg.data.store_dir), root, log, mp
    mp.undo()


def _rows(reader, caseid_subject, col):
    ix = reader.index
    return ix[(ix.subject_id == caseid_subject) & ix[col].notna()]


def test_tasks_and_meta(built):
    cfg, reader, *_ = built
    assert reader.meta["tasks"] == {"hypo5": ["y_hypo5"], "hypo10": ["y_hypo10"], "hypo15": ["y_hypo15"],
                                    "aki": ["y_aki"]}
    assert reader.meta["source"] == "vitaldb"
    assert reader.meta["lab_names"][-8:] == [f"rate:{t.split('/')[-1]}" for t in cfg.data.vitaldb.drug_tracks]


def test_hypotension_onset_labels():
    mp = _map(1)
    m1 = vdb.map_1hz(np.repeat(mp, FS) + 10 * np.sin(2 * np.pi * 2 * np.arange(DUR * FS) / FS), FS)  # 2 Hz
    assert np.allclose(m1[10:1490], 80, atol=1.0)
    assert vdb.hypo_label(m1, 1230, 300, 65, 60) == 1.0  # dip starts at 1500 in (1230, 1530]
    assert vdb.hypo_label(m1, 930, 300, 65, 60) == 0.0
    assert vdb.hypo_label(m1, 930, 600, 65, 60) == 1.0  # 10-min horizon reaches it
    assert np.isnan(vdb.hypo_label(m1, 1530, 300, 65, 60))  # already hypotensive: not an onset
    assert vdb.hypo_label(m1, 1830, 300, 65, 60) == 0.0
    m2 = _map(2)
    assert vdb.hypo_label(m2, 1230, 300, 65, 60) == 0.0  # 40 s is too short
    assert np.isnan(vdb.hypo_label(_map(GAP), 930, 300, 65, 60))  # MAP missing in the horizon


def test_map_drops_implausible_values():
    x = np.repeat(np.array([80.0, 5.0, 300.0, 80.0]), FS)
    m = vdb.map_1hz(x, FS)
    assert np.isnan(m[1]) or m[1] >= 20  # rolling 2-s mean mixes neighbours; pure artifacts become NaN
    assert np.isnan(vdb.map_1hz(np.full(3 * FS, 0.0), FS)).all()


def test_aki_kdigo():
    cr = lambda rows: pd.DataFrame(rows, columns=["dt", "result"])  # noqa: E731
    day = 86400.0
    assert vdb.aki_label(cr([(-day, 1.0), (OPEND + day, 1.4)]), OPEND, np.nan) == 1.0  # +0.3 in 48 h
    assert vdb.aki_label(cr([(-day, 1.0), (OPEND + 5 * day, 1.6)]), OPEND, np.nan) == 1.0  # 1.5x in 7 d
    assert vdb.aki_label(cr([(-day, 1.0), (OPEND + 5 * day, 1.4)]), OPEND, np.nan) == 0.0  # +0.4 but after 48 h
    assert vdb.aki_label(cr([(OPEND + day, 1.1)]), OPEND, 1.0) == 0.0  # baseline from preop_cr
    assert vdb.aki_label(cr([(OPEND + day, 1.6)]), OPEND, 1.0) == 1.0
    assert np.isnan(vdb.aki_label(cr([(-day, 1.0)]), OPEND, 1.0))  # no post-op cr
    assert np.isnan(vdb.aki_label(cr([(-day, 1.0), (OPEND + 8 * day, 3.0)]), OPEND, 1.0))  # outside 7 d


def test_store_labels_per_case(built):
    cfg, reader, *_ = built
    ix = reader.index
    # case 1 (subject 101), h=5: t* = 630, 930, 1230, 1830 (opstart + 30 s window, stride 300, t* <= 2400 - 300);
    # 1530 is dropped (already hypotensive); only 1230 sees the dip start at 1500
    h5 = _rows(reader, 101, "y_hypo5")
    assert h5.y_hypo5.tolist().count(1.0) == 1 and len(h5) == 4
    assert _rows(reader, 101, "y_hypo10").y_hypo10.sum() == 2  # t* = 930 and 1230
    assert _rows(reader, 101, "y_aki").y_aki.tolist() == [1.0]
    assert _rows(reader, 102, "y_aki").y_aki.tolist() == [1.0] and _rows(reader, 102, "y_hypo5").y_hypo5.sum() == 0
    # no arterial line: no hypotension samples, AKI still there (waveform without ABP)
    assert ix[ix.subject_id == 103][["y_hypo5", "y_hypo10", "y_hypo15"]].isna().all().all()
    assert _rows(reader, 103, "y_aki").y_aki.tolist() == [0.0]
    # MAP missing in the horizon and no post-op cr: nothing labelled for case 4
    assert len(ix[ix.subject_id == 104]) == 0


def test_no_arterial_line_sample_has_waveform_without_abp(built):
    cfg, reader, *_ = built
    row = _rows(reader, 103, "y_aki").iloc[0]
    wave, _, _ = reader.get(int(row.sample_idx))
    assert wave is not None and np.isnan(wave[2]).all() and np.isfinite(wave[0]).all()


def test_ehr_cut_at_prediction_time_and_drug_events(built):
    cfg, reader, *_ = built
    names = reader.meta["lab_names"]
    lac, phen = names.index("lac"), names.index("rate:PHEN_RATE")
    onset = lambda t_star: t_star - cfg.data.window_s  # noqa: E731
    # the lab at 1300 s: absent before it arrives, present after; nothing after t* (post-op cr) ever appears
    _, ehr_aki, _ = reader.get(int(_rows(reader, 101, "y_aki").iloc[0].sample_idx))
    cr = names.index("cr")
    assert (ehr_aki.etype == EHR_LAB).all()  # labs and drug rates are numeric events
    assert (ehr_aki.t <= cfg.data.window_s + 1e-3).all()
    assert len(ehr_aki.t[ehr_aki.feat == cr]) == 1  # the pre-op value only
    assert len(ehr_aki.t[ehr_aki.feat == lac]) == 1
    assert ehr_aki.t[ehr_aki.feat == lac][0] == pytest.approx(1300 - onset(OPEND))
    # drug events: start (1000), big change (1600), stop (2000); the 4% jitter at 1500 is not an event
    d = ehr_aki.value[ehr_aki.feat == phen].tolist()
    td = (ehr_aki.t[ehr_aki.feat == phen] + onset(OPEND)).tolist()
    assert td == [1000.0, 1600.0, 2000.0] and d == [5.0, 10.0, 0.0]
    first = _rows(reader, 101, "y_hypo5").iloc[0]  # t* = 630: before the lab and the drug start
    _, ehr0, _ = reader.get(int(first.sample_idx))
    assert not (ehr0.feat == lac).any() and not (ehr0.feat == phen).any()


def test_split_by_patient(built):
    cfg, reader, *_ = built
    check_disjoint(reader.index)
    assert set(reader.index.split) <= {"train", "val", "test"}
    assert reader.index[reader.index.subject_id == 108].split.nunique() == 1  # both of 108's cases


def test_signals_are_downloaded_once(built):
    cfg, reader, root, log, _ = built
    calls = log.read_text().split()
    assert sorted(map(int, calls)) == sorted(SUBJ)  # one download per case
    import shutil

    shutil.rmtree(cfg.data.store_dir)  # e.g. to change horizons: rebuild offline
    vdb.build_vitaldb_store(cfg, progress=False)
    assert log.read_text().split() == calls  # zero new downloads
    assert len(StoreReader(cfg.data.store_dir).index) == len(reader.index)


def test_resume_skips_done_parts(built):
    cfg, *_ = built
    parts = cfg.data.store_dir + "/parts"
    import os

    m101 = os.path.getmtime(f"{parts}/101/index.parquet")
    os.remove(f"{parts}/102/_DONE")
    os.remove(cfg.data.store_dir + "/_COMPLETE")
    vdb.build_vitaldb_store(cfg, progress=False)
    assert os.path.getmtime(f"{parts}/101/index.parquet") == m101
    assert os.path.exists(f"{parts}/102/_DONE")


def test_parallel_build_matches_sequential(built, tmp_path):
    cfg, reader, *_ = built
    c2 = _cfg(tmp_path, workers=3)
    vdb.build_vitaldb_store(c2, progress=False)
    par = StoreReader(c2.data.store_dir)
    cols = ["subject_id", "split", "has_wave", "y_hypo5", "y_hypo10", "y_hypo15", "y_aki", "n_ehr"]
    key = ["subject_id", "row"]
    a = StoreReader(cfg.data.store_dir).index.sort_values(key)[cols].reset_index(drop=True)
    b = par.index.sort_values(key)[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_case_subset_is_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(vdb, "fetch_tables", fake_tables)
    cfg = _cfg(tmp_path, max_cases=3)
    tables = vdb.load_tables(tmp_path / "cache" / "_cache")
    a = vdb.select_cases(cfg, tables, tmp_path / "cache" / "_cache")
    assert len(a) >= 3 and a == vdb.select_cases(cfg, tables, tmp_path / "cache" / "_cache")
    assert not ({8, 9} & set(a)) or {8, 9} <= set(a)  # a patient's cases are taken together
    cfg.data.vitaldb.max_cases = 5
    with pytest.raises(RuntimeError, match="max_cases"):
        vdb.select_cases(cfg, tables, tmp_path / "cache" / "_cache")


def test_models_run_on_every_task(built):
    cfg, reader, *_ = built
    for task in reader.meta["tasks"]:
        ds = WindowDataset(reader, "train", cfg.data, task=task)
        if len(ds) == 0:
            continue
        b = collate([ds[i] for i in range(min(4, len(ds)))])
        for kind in ("novel", "baseline"):
            logits, _ = build_model(cfg, reader.meta, kind, task)(b)
            assert logits.shape == (len(b["y"]), 1) and torch.isfinite(logits).all()


def test_current_map_reference(built, tmp_path):
    from auraa.evaluate import CURRENT_MAP, ResultCache, current_map, current_map_cells

    cfg, reader, *_ = built
    fs = cfg.data.sample_rate
    assert current_map(np.full(int(120 * fs), 70.0), fs) == pytest.approx(70.0)
    assert np.isnan(current_map(np.full(int(120 * fs), np.nan), fs))
    assert np.isnan(current_map(np.full(int(120 * fs), 5.0), fs))  # implausible
    assert np.isnan(current_map(None, fs))

    cache = ResultCache(tmp_path)
    for task in ("aki", "hypo10"):
        n = current_map_cells(cfg, reader, cache, task, "e1")
        assert n == (len(cfg.eval.subsets) if task == "hypo10" else 0)  # hypotension tasks only
    rec = cache.get("clean", CURRENT_MAP, 0, {"subset": "all", "task": "hypo10"}, "none", "e1")
    assert rec["n"] > 0 and rec["n_with_map"] == rec["n"]
    assert current_map_cells(cfg, reader, cache, "hypo10", "e1") == 0  # cached


def test_evaluation_sample_uses_reference_norm(built, tmp_path):
    """only_cases + norm_meta: exactly these cases, every patient in the test split, normalised with the full
    store's statistics (a test-only sample has no training patients to compute its own)."""
    import json
    from pathlib import Path

    cfg, *_ = built
    full = StoreReader(cfg.data.store_dir)
    s = _cfg(tmp_path)
    s.data.vitaldb.only_cases = [1, 8, 9]  # subjects 101 and 108 (both of 108's cases)
    with pytest.raises(ValueError, match="norm_meta"):
        vdb.build_vitaldb_store(s, progress=False)
    s.data.vitaldb.norm_meta = str(Path(cfg.data.store_dir) / "meta.json")
    vdb.build_vitaldb_store(s, progress=False)
    sample = StoreReader(s.data.store_dir)

    assert set(sample.index.subject_id) == {101, 108} and set(sample.index.split) == {"test"}
    for subj in (101, 108):  # the same windows as in the full store
        assert (sample.index.subject_id == subj).sum() == (full.index.subject_id == subj).sum()
    for k in ("wave_mean", "wave_std", "lab_mean", "lab_std"):
        assert sample.meta[k] == full.meta[k]
    assert sample.meta["norm_from"] == s.data.vitaldb.norm_meta

    bad = json.loads(Path(s.data.vitaldb.norm_meta).read_text()) | {"n_lab_feats": 1}
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="n_lab_feats"):
        vdb.reference_norm(str(tmp_path / "bad.json"), {**full.meta})
