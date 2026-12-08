import json

import pytest
import torch

from auraa.config import compat_diff
from auraa.data.dataset import WindowDataset
from auraa.models import build_model
from auraa.train import Trainer
from auraa.utils import seed_everything


def _trainer(src, run_dir, kind="novel", mode="finetune", init_from=None):
    cfg, reader = src
    seed_everything(cfg.seed)
    task = None if mode == "pretrain" else "binary"
    model = build_model(cfg, reader.meta, kind, task)
    if mode == "pretrain":
        model.attach_decoders()
    pair = cfg.train.consistency_rho if mode == "pretrain" else None
    tr = WindowDataset(reader, "train", cfg.data, task=task, pair_rho=pair)
    va = WindowDataset(reader, "val", cfg.data, task=task, pair_rho=pair)
    return Trainer(cfg, model, mode, run_dir, tr, va, init_from=init_from)


def _params(t):
    return torch.cat([p.detach().flatten() for p in t.model.parameters()])


@pytest.mark.parametrize("kind,mode", [("novel", "finetune"), ("baseline", "finetune"), ("novel", "pretrain"),
                                       ("baseline", "pretrain")])
def test_exact_resume_matches_uninterrupted(tiny_src, tmp_path, kind, mode):
    full = _trainer(tiny_src, tmp_path / "full", kind, mode)
    full.fit(resume=False)

    a = _trainer(tiny_src, tmp_path / "split", kind, mode)
    a.fit(max_epochs=1)  # "killed" after epoch 0
    assert not a.state["complete"] and a.state["epoch"] == 1
    b = _trainer(tiny_src, tmp_path / "split", kind, mode)
    assert b.fit()["complete"]
    torch.testing.assert_close(_params(b), _params(full), rtol=0, atol=0)
    assert (tmp_path / "split" / "DONE.json").exists() and (tmp_path / "split" / "ckpt" / "best.pt").exists()


def test_exact_resume_with_dropout(tiny_src, tmp_path):
    """Dropout draws from the global RNG every step: catches any RNG-stream desync on resume."""
    cfg, _ = tiny_src
    cfg.model.dropout = 0.1
    try:
        full = _trainer(tiny_src, tmp_path / "full", "baseline")
        full.fit(resume=False)
        _trainer(tiny_src, tmp_path / "split", "baseline").fit(max_epochs=1)
        b = _trainer(tiny_src, tmp_path / "split", "baseline")
        b.fit()
        torch.testing.assert_close(_params(b), _params(full), rtol=0, atol=0)
    finally:
        cfg.model.dropout = 0.0


def test_completed_run_is_skipped(tiny_src, tmp_path):
    t = _trainer(tiny_src, tmp_path / "r")
    t.fit()
    st = _trainer(tiny_src, tmp_path / "r").fit()
    assert st["step"] == t.state["step"] and st["complete"]


def test_model_config_change_refuses_resume(tiny_src, tmp_path):
    cfg, _ = tiny_src
    _trainer(tiny_src, tmp_path / "r").fit(max_epochs=1)
    cfg.model.tau *= 2  # same shapes, different model: must not silently resume
    try:
        with pytest.raises(RuntimeError, match="model.tau"):
            _trainer(tiny_src, tmp_path / "r").fit()
        assert _trainer(tiny_src, tmp_path / "r").fit(force=True)["complete"]
    finally:
        cfg.model.tau /= 2


def test_train_setting_change_allows_resume(tiny_src, tmp_path):
    cfg, _ = tiny_src
    _trainer(tiny_src, tmp_path / "r").fit(max_epochs=1)
    cfg.train.epochs += 1  # extend training: allowed
    try:
        assert compat_diff(torch.load(tmp_path / "r/ckpt/last.pt", weights_only=False)["config"], cfg) == []
        assert _trainer(tiny_src, tmp_path / "r").fit()["epoch"] == cfg.train.epochs
    finally:
        cfg.train.epochs -= 1


def test_pretrain_then_finetune_init(tiny_src, tmp_path):
    _trainer(tiny_src, tmp_path / "pt", "novel", "pretrain").fit()
    ft = _trainer(tiny_src, tmp_path / "ft", "novel", "finetune", init_from=str(tmp_path / "pt/ckpt/best.pt"))
    sd = torch.load(tmp_path / "pt/ckpt/best.pt", weights_only=False)["model"]
    assert any(k.startswith("ehr_decoder.") for k in sd)
    ft._load_init()
    torch.testing.assert_close(ft.model.state_dict()["robust.attn.q.weight"], sd["robust.attn.q.weight"])
    assert not any(k.startswith(("decoder.", "ehr_decoder.")) for k in ft.model.state_dict())
    assert json.loads((tmp_path / "pt" / "DONE.json").read_text())["steps"] > 0


def test_done_json_records_config(tiny_src, tmp_path):
    from auraa.train import run_config

    _trainer(tiny_src, tmp_path / "r").fit()
    cfg, _ = tiny_src
    saved = run_config(tmp_path / "r")
    assert saved["model"] == cfg.to_dict()["model"] and compat_diff(saved, cfg) == []  # JSON: tuples -> lists


def test_lfs_pointer_instead_of_weights_is_reported(tmp_path):
    """A clone without git-lfs has pointer files where the shipped checkpoints should be."""
    from auraa.train import best_or_last

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "best.pt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 7\n")
    with pytest.raises(RuntimeError, match="git lfs pull"):
        best_or_last(tmp_path)
