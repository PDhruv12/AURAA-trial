import numpy as np
import pytest
import torch

from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import NoiseSpec, corrupt, noise_rng
from auraa.data.store import EHR_LAB, assign_subject_splits, check_disjoint
from auraa.data.synthetic import SyntheticGenerator, SyntheticSource


def test_subject_splits_disjoint_and_complete(tiny_src):
    _, reader = tiny_src
    check_disjoint(reader.index)
    assert set(reader.index["split"]) == {"train", "val", "test"}
    s = assign_subject_splits(range(1000), (0.7, 0.15, 0.15), seed=0)
    assert sum(v == "train" for v in s.values()) == 700


def test_check_disjoint_detects_leak(tiny_src):
    _, reader = tiny_src
    bad = reader.index.copy()
    bad.loc[bad.index[0], "split"] = "test" if bad.loc[bad.index[0], "split"] != "test" else "train"
    with pytest.raises(AssertionError):
        check_disjoint(bad)


def test_generator_deterministic(tiny_src):
    cfg, _ = tiny_src
    a, b = SyntheticGenerator(cfg.data).window(3, 1), SyntheticGenerator(cfg.data).window(3, 1)
    np.testing.assert_array_equal(a.ehr.t, b.ehr.t)
    assert a.labels == b.labels and len(a.ehr) <= cfg.data.max_M
    if a.wave is not None:
        np.testing.assert_array_equal(a.wave, b.wave)


def test_synthetic_has_missing_modalities_and_tasks(tiny_src):
    cfg, src = tiny_src
    ix = src.index
    assert (~ix.has_wave).any() and (~ix.has_ehr).any() and (ix.has_wave | ix.has_ehr).all()
    sidx = int(ix.index[~ix.has_wave][0])
    assert src.get(sidx)[0] is None
    sidx = int(ix.index[~ix.has_ehr][0])
    assert len(src.get(sidx)[1]) == 0
    assert src.meta["tasks"] == {"binary": ["y_binary"], "multilabel": ["y_hypo", "y_arrhythmia"]}


def test_synthetic_source_is_in_memory(tiny_src, tmp_path, monkeypatch):
    cfg, src = tiny_src
    monkeypatch.chdir(tmp_path)
    s2 = SyntheticSource(cfg.data)
    s2.get(0)
    assert list(tmp_path.iterdir()) == []  # nothing written to disk
    assert s2.index.equals(src.index)


@pytest.mark.parametrize("kind", ["motion", "flatline", "drift", "mixed"])
@pytest.mark.parametrize("rho", [0.0, 0.1, 0.5, 0.75])
def test_noise_fraction_and_determinism(kind, rho):
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (3, 3000)).astype(np.float32)
    a, ma = corrupt(w, 250, rho, kind, noise_rng(1, 5, rho, kind), np.ones(3), 100.0)
    b, mb = corrupt(w, 250, rho, kind, noise_rng(1, 5, rho, kind), np.ones(3), 100.0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ma, mb)
    assert ma.sum() == round(rho * ma.size)
    keep = np.repeat(~ma, 250, axis=1)  # untouched cells are bit-identical
    np.testing.assert_array_equal(a[keep], w[keep])
    if rho > 0:
        assert not np.allclose(a, w)


def test_dataset_and_collate_shapes(tiny_src):
    cfg, reader = tiny_src
    ds = WindowDataset(reader, "train", cfg.data, task="multilabel", subset="paired", noise=NoiseSpec(0.5, "mixed", 0))
    b = collate([ds[i] for i in range(4)])
    C, P = len(cfg.data.channels), cfg.data.n_patches
    assert b["wave"].shape == (4, C, P * cfg.data.patch_len)
    assert b["wave_valid"].shape == (4, C, P) and b["wave_valid"].all()
    assert b["corrupt_mask"].float().mean().item() == pytest.approx(0.5, abs=0.02)
    assert b["y"].shape == (4, 2) and b["subject_id"].shape == (4,)
    assert b["ehr_valid"].sum(1).max() == b["ehr_code"].shape[1]
    assert torch.isfinite(b["wave"]).all() and torch.isfinite(b["ehr_value"]).all()
    ds2 = WindowDataset(reader, "train", cfg.data, task="multilabel", subset="paired", noise=NoiseSpec(0.5, "mixed", 0))
    np.testing.assert_array_equal(ds[0]["wave"], ds2[0]["wave"])  # eval-time noise is deterministic


def test_subsets_partition_the_split(tiny_src):
    cfg, reader = tiny_src
    n = {s: len(WindowDataset(reader, "train", cfg.data, subset=s)) for s in ("all", "paired", "ehr_only", "wave_only")}
    assert n["paired"] + n["ehr_only"] + n["wave_only"] == n["all"] and min(n.values()) > 0
    item = WindowDataset(reader, "train", cfg.data, subset="ehr_only")[0]
    assert not item["wave_valid"].any() and len(item["ehr_code"]) > 0
    item = WindowDataset(reader, "train", cfg.data, subset="wave_only")[0]
    assert item["wave_valid"].all() and len(item["ehr_code"]) == 0


def test_missing_modalities_produce_no_placeholders(tiny_src):
    cfg, reader = tiny_src
    ds = WindowDataset(reader, "val", cfg.data, subset="paired", drop_channels=["ECG"])
    b = collate([ds[i] for i in range(3)])
    assert not b["wave_valid"][:, 0].any() and b["wave_valid"][:, 1:].all()
    wave_only = WindowDataset(reader, "train", cfg.data, subset="wave_only")
    b = collate([wave_only[i] for i in range(min(3, len(wave_only)))])
    assert b["ehr_code"].shape[1] == 0  # no zero-token padding for absent EHR


def test_ehr_gap_hides_recent_events(tiny_src):
    cfg, reader = tiny_src
    full = WindowDataset(reader, "train", cfg.data, subset="paired")
    gap = WindowDataset(reader, "train", cfg.data, subset="paired", ehr_gap_h=2.0)
    cutoff = cfg.data.window_s - 2 * 3600
    seen_drop = False
    for i in range(len(full)):
        a, g = full[i], gap[i]
        assert (g["ehr_t"] <= cutoff).all()
        seen_drop |= len(g["ehr_t"]) < len(a["ehr_t"])
    assert seen_drop
    assert (full[0]["ehr_type"][full[0]["ehr_t"] < -3600] == EHR_LAB).any()


def test_pair_mode_returns_clean_and_noisy(tiny_src):
    cfg, reader = tiny_src
    item = WindowDataset(reader, "train", cfg.data, subset="paired", pair_rho=(0.3, 0.6))[0]
    assert item["noisy_mask"].mean() >= 0.25
    assert not np.allclose(item["wave"], item["wave_noisy"])


def test_norm_stats_robust_to_artifacts():
    from auraa.data.store import EHREvents, NormStats

    rng = np.random.default_rng(0)
    clean = rng.normal(80.0, 17.0, (3, 30000)).astype(np.float32)
    glitchy = clean.copy()
    idx = rng.choice(30000, 60, replace=False)  # 0.2% device-glitch samples, like VitalDB ABP
    glitchy[:, idx] = 64000.0
    empty = EHREvents.empty(4)
    ms = []
    for w in (clean, glitchy):
        s = NormStats(3, 1, seed=0)
        s.add(w, empty)
        ms.append(s.to_meta())
    for c in range(3):
        assert ms[1]["wave_mean"][c] == pytest.approx(80.0, abs=1.5)
        assert ms[1]["wave_std"][c] == pytest.approx(17.0, rel=0.08)  # mean/std would give ~2,200
    # per-part samples merged in finalize give (approximately) the same stats
    a, b = NormStats(3, 1, seed=1), NormStats(3, 1, seed=2)
    a.add(clean[:, :15000], empty)
    b.add(clean[:, 15000:], empty)
    m = NormStats(3, 1)
    m.merge(a.arrays())
    m.merge(b.arrays())
    assert m.to_meta()["wave_std"][0] == pytest.approx(17.0, rel=0.08)


def test_waveform_normalisation_is_clipped(tiny_src):
    cfg, reader = tiny_src
    ds = WindowDataset(reader, "train", cfg.data, subset="paired")
    z = ds._norm(np.full((3, 10), 1e6, np.float32))
    assert (z == cfg.data.wave_clip).all()
