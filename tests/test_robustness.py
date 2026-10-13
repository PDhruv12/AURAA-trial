"""Noise-robustness training options (user-requested, off by default): training noise types, fine-tune
augmentation (A), supervised reliability (B), frozen reliability path, fine-tune consistency (C), run reuse."""

import copy

import numpy as np
import pytest
import torch

from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import corrupt
from auraa.losses import finetune_loss, pretrain_loss, reliability_targets
from auraa.models import build_model
from auraa.train import Trainer, run_dir, train_one
from auraa.utils import seed_everything


def _cfg(src, **train):
    cfg = copy.deepcopy(src[0])
    for k, v in train.items():
        setattr(cfg.train, k, v)
    return cfg


def test_mixed_noise_respects_training_types():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (3, 3000)).astype(np.float32)
    out, mask = corrupt(w, 250, 0.5, "mixed", np.random.default_rng(1), np.ones(3), 100.0, types=("flatline",))
    cells = out.reshape(3, 12, 250)[mask]
    assert mask.sum() == 18 and (np.abs(cells) < 0.1).all()  # every corrupted cell is a flatline


def test_finetune_augmentation_and_clean_copy(tiny_src):
    cfg, reader = tiny_src
    plain = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired")
    aug = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired", augment_rho=0.5,
                        return_clean=True, noise_types=["flatline", "motion"], seed=3)
    fracs = [aug[i]["corrupt_mask"].mean() for i in range(len(aug))]
    assert 0 < np.mean(fracs) <= 0.5 and max(fracs) <= 0.5
    np.testing.assert_array_equal(aug[0]["wave_clean"], plain[0]["wave"])  # clean copy = un-augmented input
    np.testing.assert_array_equal(aug[0]["wave"], aug[0]["wave"])  # deterministic within an epoch
    a0 = aug[0]["wave"]
    aug.set_epoch(1)
    assert not np.array_equal(a0, aug[0]["wave"])  # fresh corruption each epoch
    val = WindowDataset(reader, "val", cfg.data, task="binary", subset="paired")
    assert not val[0]["corrupt_mask"].any()  # validation stays clean


def test_reliability_targets_skip_real_artifacts():
    B, C, P, L = 1, 3, 4, 10
    wave = torch.randn(B, C, P * L)
    wave[0, 0, :L] = 20.0  # clipped glitch, not injected -> no target
    wave[0, 1, L:2 * L] = 0.3  # flat patch, not injected -> no target
    noisy_mask = torch.zeros(B, C, P, dtype=torch.bool)
    noisy_mask[0, 0, 0] = True  # ... unless we corrupted it: then the target is 0
    noisy_mask[0, 2, 3] = True
    batch = {"wave": wave, "wave_valid": torch.ones(B, C, P, dtype=torch.bool), "noisy_mask": noisy_mask}
    target, weight = reliability_targets(batch, clip=20.0)
    t, w = target.view(C, P), weight.view(C, P)
    assert w[0, 0] == 1 and t[0, 0] == 0  # real artifact we also corrupted: scored as corrupted
    assert w[1, 1] == 0  # real flat patch, not corrupted: no target
    assert w[2, 3] == 1 and t[2, 3] == 0
    assert w[2, 0] == 1 and t[2, 0] == 1  # ordinary clean token


def test_pretrain_reliability_loss(tiny_src):
    cfg = _cfg(tiny_src, r_weight=1.0)
    reader = tiny_src[1]
    ds = WindowDataset(reader, "train", cfg.data, subset="paired", pair_rho=(0.3, 0.6))
    b = collate([ds[i] for i in range(4)])
    for kind in ("novel", "baseline"):
        torch.manual_seed(0)
        m = build_model(cfg, reader.meta, kind)
        m.attach_decoders()
        out = pretrain_loss(m, b, cfg)
        assert ("reliability" in out) == (kind == "novel")
        out["loss"].backward()
        if kind == "novel":
            assert m.reliability.net[-1].weight.grad.abs().sum() > 0  # r now gets a direct signal


def test_finetune_consistency_option(tiny_src):
    cfg = _cfg(tiny_src, finetune_lam=1.0)
    reader = tiny_src[1]
    ds = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired", augment_rho=0.5, return_clean=True)
    b = collate([ds[i] for i in range(4)])
    out = finetune_loss(build_model(cfg, reader.meta, "novel", "binary"), b, cfg)
    assert "consistency" in out and out["loss"] > out["task"]
    out = finetune_loss(build_model(cfg, reader.meta, "baseline", "binary"), b, cfg)
    assert "consistency" not in out  # baseline has no wearable branch


def test_frozen_reliability_path_does_not_change(tiny_src, tmp_path):
    cfg = _cfg(tiny_src, freeze_reliability=True, finetune_rho_max=0.5)
    cfg.model.dropout = 0.2  # so train-mode dropout would show up if the frozen parts weren't in eval
    reader = tiny_src[1]
    seed_everything(0)
    m = build_model(cfg, reader.meta, "novel", "binary")
    frozen = {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("naive.", "reliability.", "q_naive"))}
    robust_before = m.state_dict()["robust.attn.q.weight"].clone()
    tr = WindowDataset(reader, "train", cfg.data, task="binary", augment_rho=0.5)
    va = WindowDataset(reader, "val", cfg.data, task="binary")
    t = Trainer(cfg, m, "finetune", tmp_path / "ft", tr, va)
    b = collate([tr[i] for i in range(4)])
    t._step(b)  # puts the model in train mode
    assert m.training and not m.naive.training and not m.reliability.training  # frozen parts stay in eval
    with torch.no_grad():  # so r is deterministic in train mode (no dropout in the naive pass)
        torch.testing.assert_close(m.wearable_branch(b)["r"], m.wearable_branch(b)["r"])
    t.fit(max_epochs=1)
    sd = m.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in frozen.items())
    assert not torch.equal(sd["robust.attn.q.weight"], robust_before)  # the rest still trains


def test_runs_reuse_another_runs_checkpoints(tiny_src, tmp_path):
    base = _cfg(tiny_src)
    base.runs_dir, base.run_name = str(tmp_path), "first"
    reader = tiny_src[1]
    for kind in ("novel", "baseline"):
        train_one(base, reader, kind, 0, "binary")
    second = _cfg(tiny_src, pretrain_from={"novel": "first"}, kind_from={"baseline": "first"}, finetune_rho_max=0.3)
    second.runs_dir, second.run_name = str(tmp_path), "second"
    assert run_dir(second, "novel", 0, "pretrain") == run_dir(base, "novel", 0, "pretrain")
    assert run_dir(second, "baseline", 0, "finetune_binary") == run_dir(base, "baseline", 0, "finetune_binary")
    for kind in ("novel", "baseline"):
        train_one(second, reader, kind, 0, "binary")
    made = sorted(p.relative_to(tmp_path / "second").as_posix() for p in (tmp_path / "second").glob("*/seed0/*"))
    assert made == ["novel/seed0/finetune_binary"]  # only the new fine-tune was trained in run "second"
    third = _cfg(tiny_src, kind_from={"baseline": "missing"})
    third.runs_dir, third.run_name = str(tmp_path), "third"
    with pytest.raises(RuntimeError, match="not finished"):
        train_one(third, reader, "baseline", 0, "binary")


def test_reuse_chain_like_arm2_then_arm3(tiny_src, tmp_path):
    """arm 2 borrows the baseline PRE-training from the original run; arm 3 borrows arm 2's whole baseline."""
    reader = tiny_src[1]

    def cfg(name, **train):
        c = _cfg(tiny_src, **train)
        c.runs_dir, c.run_name = str(tmp_path), name
        return c

    orig = cfg("orig")
    train_one(orig, reader, "baseline", 0, "binary")
    arm2 = cfg("arm2", pretrain_from={"baseline": "orig"}, finetune_rho_max=0.3)
    train_one(arm2, reader, "baseline", 0, "binary")
    assert not (tmp_path / "arm2" / "baseline" / "seed0" / "pretrain").exists()
    arm3 = cfg("arm3", pretrain_from={"baseline": "orig"}, kind_from={"baseline": "arm2"}, finetune_rho_max=0.3)
    fdir = train_one(arm3, reader, "baseline", 0, "binary")
    assert fdir == tmp_path / "arm2" / "baseline" / "seed0" / "finetune_binary"
    assert not (tmp_path / "arm3").exists()
