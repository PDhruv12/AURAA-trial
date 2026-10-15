"""Noise-robustness training options (user-requested, off by default): training noise types, fine-tune
augmentation (A), supervised reliability (B), frozen reliability path, run reuse."""

import copy

import numpy as np
import pytest
import torch

from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import corrupt
from auraa.losses import pretrain_loss, reliability_targets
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


def test_finetune_augmentation(tiny_src):
    cfg, reader = tiny_src
    plain = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired")
    aug = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired", augment_rho=0.5,
                        noise_types=["flatline", "motion"], seed=3)
    fracs = [aug[i]["corrupt_mask"].mean() for i in range(len(aug))]
    assert 0 < np.mean(fracs) <= 0.5 and max(fracs) <= 0.5
    a, p = aug[0], plain[0]
    untouched = ~np.repeat(a["corrupt_mask"], cfg.data.patch_len, axis=1)
    np.testing.assert_array_equal(a["wave"][untouched], p["wave"][untouched])  # only corrupted patches change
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


# ------------------------------------------------------------------------------------- arm 5: step / wander noise
def test_existing_noise_types_unchanged():
    """Golden sums from the original per-cell implementation: earlier runs' noise must stay bit-identical."""
    std = np.array([0.3, 13.6, 29.0])
    w = np.random.default_rng(5).normal(0, 1, (3, 3000)) * std[:, None]
    gold = {"motion": 3617.688428594307, "flatline": 2527.366343288328, "drift": -26655.834845486617,
            "mixed": 22588.957469101817}
    for typ, s in gold.items():
        out, m = corrupt(w, 250, 0.5, typ, np.random.default_rng(1), std, 100.0)
        assert float(out.sum()) == s and m.sum() == 18, typ


@pytest.mark.parametrize("typ,types", [("step", None), ("wander", None), ("mixed", ("flatline", "motion", "step"))])
def test_run_noise_types(typ, types):
    w = np.zeros((3, 30000))
    kw = {"types": types} if types else {}
    for rho in (0.1, 0.5, 1.0):
        out, m = corrupt(w, 250, rho, typ, np.random.default_rng(3), np.ones(3), 100.0, **kw)
        assert m.sum() == round(rho * 360)  # exactly rho of all cells, as for the per-patch types
        assert not ((out != 0).reshape(3, 120, 250).any(-1) & ~m).any()  # nothing outside the mask
    out, m = corrupt(w, 250, 0.25, typ, np.random.default_rng(3), np.ones(3), 100.0, **kw)
    if typ == "step":  # constant offset of 2-4 x scale over runs of consecutive patches
        vals = np.abs(out[out != 0])
        assert vals.min() >= 2 and vals.max() <= 4
        assert max(np.diff(np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0])))[::2].max() for row in m) >= 2
    if typ == "wander":  # continuous, tapered: no jumps anywhere, in particular not at patch edges
        assert np.abs(np.diff(out, axis=1)).max() < 0.1


# ------------------------------------------------------------------------------------- arm 5: context features
def test_context_stats_see_a_level_shift():
    from auraa.models.novel import N_CONTEXT_STATS, N_STATS, patch_stats

    B, C, P, L = 1, 3, 12, 25
    x = torch.sin(torch.arange(P * L, dtype=torch.float32) / 3).repeat(B, C, 1).reshape(B, C, P, L)
    x[0, 2, 5] += 3.0  # one ABP patch shifted up
    valid = torch.ones(B, C, P, dtype=torch.bool)
    assert patch_stats(x, valid).shape == (B, C * P, N_STATS)
    f = patch_stats(x, valid, context=True).reshape(B, C, P, N_STATS + N_CONTEXT_STATS)[0]
    lev2, jump, other = f[..., N_STATS + 1], f[..., N_STATS + 2], f[..., N_STATS + 4]
    assert lev2[2, 5] > 1 and lev2[2, 5] == lev2.abs().max()  # the shifted patch stands out from its neighbours
    assert jump[2, 5] > 1 and jump[0, 5] < 0.5
    assert other[0, 5] > other[0, 4] + 0.3 and other[1, 5] > other[1, 4] + 0.3  # ECG/PPG see that ABP moved...
    assert other[2, 5] < other[0, 5] - 0.3  # ... while ABP sees that they did not


def test_context_switch_model_and_reuse(tiny_src):
    from auraa.config import compat_diff

    cfg, reader = tiny_src
    on = copy.deepcopy(cfg)
    on.model.rel_context_stats = True
    ds = WindowDataset(reader, "train", cfg.data, task="binary", subset="paired")
    b = collate([ds[i] for i in range(4)])
    m = build_model(on, reader.meta, "novel", "binary")
    assert torch.isfinite(m(b)[0]).all()
    assert build_model(on, reader.meta, "baseline", "binary").ffn_hidden == \
        build_model(cfg, reader.meta, "baseline", "binary").ffn_hidden  # parity sizing unchanged
    saved = cfg.to_dict()
    assert compat_diff(saved, on, "novel") == ["model.rel_context_stats"]
    assert compat_diff(saved, on, "baseline") == []  # a baseline run can be reused under the novel-only switch
    del saved["model"]["rel_context_stats"]  # runs saved before the option existed = its default (off)
    assert compat_diff(saved, cfg, "novel") == []
