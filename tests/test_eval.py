import copy
import json

import numpy as np
import pytest
import torch

from auraa.config import Config
from auraa.evaluate import ResultCache, cell_data_key, evaluate_all, experiment_cells
from auraa.metrics import bootstrap_ci, paired_bootstrap_delta, task_metrics
from auraa.report import load_paired, load_table, make_report
from auraa.train import run_dir, train_all

from .conftest import tiny_config


def test_cache_roundtrip_and_key_sensitivity(tmp_path):
    c = ResultCache(tmp_path)
    key = ("noise", "novel", 0, {"rho": 0.5, "type": "mixed", "task": "binary"}, "sha1", "e1")
    assert c.get(*key) is None
    c.put(*key, {"auroc": 0.9}, {})
    assert c.get(*key)["metrics"]["auroc"] == 0.9
    assert c.get("noise", "novel", 0, {"rho": 0.5, "type": "mixed", "task": "binary"}, "sha2", "e1") is None
    assert c.get("noise", "novel", 0, {"rho": 0.25, "type": "mixed", "task": "binary"}, "sha1", "e1") is None


def test_task_metrics_single_and_multilabel():
    y = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    p = np.array([[0.1, 0.9], [0.8, 0.2], [0.7, 0.6], [0.2, 0.1]])
    m = task_metrics(y, p, ["a", "b"])
    assert m["auroc"] == 1.0 and m["auroc_a"] == 1.0
    assert task_metrics(y[:, :1], p[:, :1])["auroc"] == 1.0


def test_fast_metrics_match_sklearn_including_ties():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, (300, 4)).astype(float)
    p = np.round(rng.random((300, 4)), 1)  # heavy ties, like a bootstrap resample with repeated samples
    p[:, 3] = 0.5  # one column with a single score
    m = task_metrics(y, p, ["a", "b", "c", "d"])
    for j, n in enumerate("abcd"):
        assert m[f"auroc_{n}"] == pytest.approx(roc_auc_score(y[:, j], p[:, j]))
        assert m[f"auprc_{n}"] == pytest.approx(average_precision_score(y[:, j], p[:, j]))
    y[:, 0] = 1  # single-class label -> NaN, excluded from the macro mean
    m = task_metrics(y, p, ["a", "b", "c", "d"])
    assert np.isnan(m["auroc_a"]) and m["auroc"] == pytest.approx(np.mean([m[f"auroc_{n}"] for n in "bcd"]))


def test_paired_bootstrap_delta():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 1)).astype(float)
    groups = np.repeat(np.arange(80), 5)
    good = np.stack([np.clip(y * 0.5 + rng.normal(0.25, 0.2, y.shape), 0, 1) for _ in range(3)])
    bad = np.stack([np.clip(y * 0.1 + rng.normal(0.45, 0.2, y.shape), 0, 1) for _ in range(3)])
    r = paired_bootstrap_delta(y, good, bad, groups, n_boot=200)
    assert r["delta"] > 0 and r["delta_lo"] > 0 and r["p_le0"] < 0.05 and r["n_seeds"] == 3
    same = paired_bootstrap_delta(y, good, good, groups, n_boot=50)
    assert same["delta"] == 0 and same["delta_lo"] == 0 == same["delta_hi"]


def test_bootstrap_resamples_patients():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (200, 1)).astype(float)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.25, (200, 1)), 0, 1)
    groups = np.repeat(np.arange(20), 10)
    ci = bootstrap_ci(y, p, groups, n_boot=100)
    point = task_metrics(y, p)["auroc"]
    assert ci["auroc_lo"] <= point <= ci["auroc_hi"] and ci["auroc_hi"] - ci["auroc_lo"] > 0


@pytest.fixture(scope="module")
def suite_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("suite")
    cfg = tiny_config()
    cfg.runs_dir, cfg.results_dir, cfg.reports_dir = str(root / "runs"), str(root / "results"), str(root / "reports")
    cfg.run_name = "t"
    cfg.eval.n_boot = 20
    train_all(cfg)
    assert not (root / "data_store").exists()  # synthetic: nothing stored
    return cfg


def _n_cells(cfg) -> int:
    cells = experiment_cells(cfg)
    per_task = 2 * len(cells) - sum(e == "reliability" for e, _ in cells)  # baseline skips reliability
    return 2 * per_task  # synthetic defines two tasks


def test_full_suite_and_cache_skip(suite_cfg):
    cfg = suite_cfg
    assert evaluate_all(cfg) == _n_cells(cfg)
    assert evaluate_all(cfg) == 0  # everything cached

    df = load_table(f"{cfg.results_dir}/{cfg.run_name}")
    assert set(df.exp) == {"clean", "noise", "channel", "gap", "attention", "reliability"}
    assert set(df[df.exp == "clean"].p_subset) == {"all", "paired", "ehr_only", "wave_only"}
    assert df[df.exp == "attention"]["ehr_mass_mean"].between(0, 1).all()
    assert df[df.exp == "reliability"]["r_mean_clean"].notna().all()
    assert df["auroc_lo"].notna().any()
    assert (df[df.exp == "attention"]["ehr_mass_ratio_mean"] > 0).all()

    pr = load_paired(f"{cfg.results_dir}/{cfg.run_name}")
    assert set(pr.exp) == {"clean", "noise", "channel", "gap"}  # not the novel-only / duplicate cells
    assert len(pr) == 2 * sum(e not in ("reliability", "attention") for e, _ in experiment_cells(cfg))
    # tiny synthetic ehr_only / wave_only test subsets can be single-class -> AUROC and Δ are NaN there
    assert pr[pr.p_subset == "paired"]["delta"].notna().all()
    ci = pr.dropna(subset=["delta_lo"])
    assert len(ci) and (ci["delta_lo"] <= ci["delta_hi"]).all()
    text = make_report(f"{cfg.results_dir}/{cfg.run_name}", f"{cfg.reports_dir}/{cfg.run_name}").read_text()
    assert all(f"### {e}" in text for e in ("clean", "noise", "channel", "gap", "attention", "reliability"))
    assert "Paired comparison" in text
    assert "| le0" not in text and "| holm" not in text  # p-value metrics are not experiment parameters


def test_retrained_checkpoint_invalidates_cells(suite_cfg):
    cfg = suite_cfg
    evaluate_all(cfg)
    ck = run_dir(cfg, "baseline", 0, "finetune_binary") / "ckpt" / "best.pt"
    original = ck.read_bytes()
    state = torch.load(ck, weights_only=False)
    state["model"]["head.bias"] += 0.1  # a "retrained" checkpoint
    torch.save(state, ck)
    try:
        assert evaluate_all(cfg) == sum(e != "reliability" for e, _ in experiment_cells(cfg))
    finally:
        ck.write_bytes(original)
    assert evaluate_all(cfg) == 0  # the original checkpoint's cells are still cached


def test_training_is_skipped_when_done(suite_cfg, capsys):
    train_all(suite_cfg)
    assert "epoch 0 done" not in capsys.readouterr().out
    done = json.loads((run_dir(suite_cfg, "novel", 0, "pretrain") / "DONE.json").read_text())
    assert done["steps"] > 0


def _changed_model_cfg(cfg):
    c = copy.deepcopy(cfg)
    c.model.tau = cfg.model.tau * 2  # not a parameter shape: a strict state_dict load would not notice
    return c


def test_eval_refuses_checkpoint_with_different_model_config(suite_cfg):
    evaluate_all(suite_cfg)
    c = _changed_model_cfg(suite_cfg)
    with pytest.raises(RuntimeError, match="model.tau"):
        evaluate_all(c)
    assert evaluate_all(c, force=True) == 0  # forced: allowed (cells cached under the same checkpoint)


def test_train_refuses_reusing_done_run_with_different_model_config(suite_cfg):
    with pytest.raises(RuntimeError, match="model.tau"):
        train_all(_changed_model_cfg(suite_cfg))


def test_holm_adjustment():
    from auraa.metrics import holm

    adj = holm(np.array([0.01, 0.04, np.nan, 0.03, 0.2]))
    np.testing.assert_allclose(adj[[0, 3, 1, 4]], [0.04, 0.09, 0.09, 0.2])  # 4 tests: 4p, 3p, max(.., 2p), 1p
    assert np.isnan(adj[2])
    assert holm(np.array([0.5, 0.6]))[1] == 1.0  # capped at 1


def test_paired_report_has_holm_column(suite_cfg):
    evaluate_all(suite_cfg)
    pr = load_paired(f"{suite_cfg.results_dir}/{suite_cfg.run_name}")
    ok = pr["p_le0"].notna()
    assert (pr.loc[ok, "p_holm"] >= pr.loc[ok, "p_le0"]).all()


def test_moving_the_store_does_not_invalidate_runs_or_cells(suite_cfg):
    evaluate_all(suite_cfg)
    c = copy.deepcopy(suite_cfg)
    c.data.store_dir = "/somewhere/else"  # same data, different machine/path
    assert evaluate_all(c) == 0  # no refusal, nothing recomputed
    train_all(c)  # finished runs are reused without --force


def test_cells_with_identical_inputs_share_one_pass():
    cells = experiment_cells(Config())
    key = {(e, str(p)): cell_data_key(e, p) for e, p in cells}
    k0 = key["noise", str({"rho": 0.0, "type": "motion"})]
    assert all(key["noise", str({"rho": 0.0, "type": t})] == k0 for t in ("flatline", "drift", "mixed"))
    assert key["channel", str({"drop": []})] == k0  # no noise, nothing dropped, windows with a waveform
    assert key["gap", str({"hours": 0.0})] == key["clean", str({"subset": "all"})]
    assert key["attention", "{}"] == key["clean", str({"subset": "paired"})]
    assert key["reliability", str({"rho": 0.5, "type": "drift"})] == key["noise", str({"rho": 0.5, "type": "drift"})]
    assert key["noise", str({"rho": 0.5, "type": "drift"})] != key["noise", str({"rho": 0.5, "type": "motion"})]
    assert len(set(key.values())) < len(cells)


def test_duplicate_cells_get_identical_predictions(suite_cfg):
    evaluate_all(suite_cfg)
    cache = ResultCache(f"{suite_cfg.results_dir}/{suite_cfg.run_name}")
    recs = {(r["exp"], json.dumps(r["params"], sort_keys=True)): r for r in cache.all_records()
            if r["model"] == "novel" and r["seed"] == 0 and r["params"]["task"] == "binary"}
    a = recs["clean", json.dumps({"subset": "all", "task": "binary"}, sort_keys=True)]
    b = recs["gap", json.dumps({"hours": 0.0, "task": "binary"}, sort_keys=True)]
    pa = np.load(cache.pred_path(a["exp"], "novel", 0, a["params"], a["ckpt_sha"], a["eval_hash"]))
    pb = np.load(cache.pred_path(b["exp"], "novel", 0, b["params"], b["ckpt_sha"], b["eval_hash"]))
    np.testing.assert_array_equal(pa["prob"], pb["prob"])
    rel = [r for (e, _), r in recs.items() if e == "reliability"]
    assert rel and all("r_detect_auroc" in r["metrics"] for r in rel)  # hook metrics only on their own cells
    assert not any("r_detect_auroc" in r["metrics"] for (e, _), r in recs.items() if e == "noise")
