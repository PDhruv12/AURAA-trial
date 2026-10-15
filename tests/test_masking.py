"""Pre-training masking strategies (user-requested extension of spec 3.5)."""

import pytest
import torch

from auraa.config import MaskCfg
from auraa.data.dataset import WindowDataset, collate
from auraa.data.store import EHR_LAB
from auraa.losses import ehr_masks, pretrain_loss, wave_hide_mask
from auraa.models import build_model

from .conftest import without_ehr


def _batch(src, n=8, **kw):
    cfg, reader = src
    ds = WindowDataset(reader, "train", cfg.data, subset=kw.pop("subset", "paired"), **kw)
    return collate([ds[i] for i in range(n)])


def test_wave_random_ratio(tiny_src):
    cfg, _ = tiny_src
    valid = torch.ones(4, 3 * 12, dtype=torch.bool)
    h = wave_hide_mask(valid, 3, 12, "random", cfg.train.mask, 2.5)
    assert (h.sum(1) == round(cfg.train.mask.wave_ratio * 36)).all()


def test_wave_channel_hides_exactly_one_channel(tiny_src):
    cfg, _ = tiny_src
    valid = torch.ones(16, 3, 12, dtype=torch.bool)
    valid[:, 0] = False  # ECG missing everywhere -> must not be chosen
    h = wave_hide_mask(valid.view(16, -1), 3, 12, "channel", cfg.train.mask, 2.5).view(16, 3, 12)
    per_ch = h.all(-1)
    assert (per_ch.sum(1) == 1).all() and (h.sum((1, 2)) == 12).all()
    assert not per_ch[:, 0].any()


def test_wave_block_is_contiguous_across_channels(tiny_src):
    cfg, _ = tiny_src
    torch.manual_seed(0)
    h = wave_hide_mask(torch.ones(8, 36, dtype=torch.bool), 3, 12, "block", cfg.train.mask, 2.5).view(8, 3, 12)
    assert (h[:, 0] == h[:, 1]).all() and (h[:, 1] == h[:, 2]).all()  # same span on every channel
    lo, hi = cfg.train.mask.block_s
    for row in h[:, 0]:
        idx = row.nonzero().flatten()
        assert len(idx) == idx[-1] - idx[0] + 1  # contiguous
        assert round(lo / 2.5) <= len(idx) <= round(hi / 2.5)


def test_ehr_random_never_hides_all(tiny_src):
    cfg, _ = tiny_src
    b = _batch(tiny_src)
    hide, target = ehr_masks(b, "random", cfg.train.mask, cfg.data.window_s)
    assert torch.equal(hide, target)
    assert not (hide & ~b["ehr_valid"]).any()
    n = b["ehr_valid"].sum(1)
    assert ((hide.sum(1) >= 1) | (n < 2)).all() and (hide.sum(1) < n.clamp(min=1)).all()


def test_ehr_anchor_hides_recent_horizon_and_targets_one(tiny_src):
    cfg, _ = tiny_src
    mc = cfg.train.mask
    b = _batch(tiny_src)
    hide, target = ehr_masks(b, "anchor", mc, cfg.data.window_s)
    recent = b["ehr_valid"] & (b["ehr_t"] >= cfg.data.window_s - mc.anchor_horizon_h * 3600)
    older = b["ehr_valid"] & ~recent
    for i in range(len(hide)):
        if recent[i].any() and older[i].any():
            assert torch.equal(hide[i], recent[i])  # everything recent is removed from the encoder
            assert target[i].sum() == 1 and (target[i] & recent[i]).any()
            j = target[i].nonzero().item()
            abn = recent[i] & (b["ehr_type"][i] == EHR_LAB) & (b["ehr_value"][i].abs() >= mc.anchor_abnormal_z)
            if abn.any():  # an abnormal recent lab is preferred, the most recent one
                assert abn[j] and b["ehr_t"][i, j] == b["ehr_t"][i][abn].max()


def _ehr_batch(times: list[float]) -> dict:
    """One sample of normal-valued labs at the given times (seconds from window onset)."""
    t = torch.tensor([times])
    return {"ehr_valid": torch.ones_like(t, dtype=torch.bool), "ehr_t": t,
            "ehr_type": torch.full_like(t, EHR_LAB, dtype=torch.long), "ehr_value": torch.zeros_like(t)}


def test_ehr_anchor_horizon_is_measured_from_prediction_time():
    """t* sits at +window_s, so an event just over the horizon before t* is NOT hidden (even though it is
    within the horizon of the window onset)."""
    mc, window_s = MaskCfg(anchor_horizon_h=2.0), 300.0
    h = 2.0 * 3600
    b = _ehr_batch([window_s - h - 3600, window_s - h - 60, window_s - h + 60, window_s - 10])
    hide, target = ehr_masks(b, "anchor", mc, window_s)
    assert hide[0].tolist() == [False, False, True, True]
    assert target[0].tolist() == [False, False, False, True]  # no abnormal lab -> the most recent event


def test_ehr_anchor_without_older_history_falls_back_to_random():
    """If every event is within the horizon, anchor would hide the whole EHR; use random masking instead."""
    mc, window_s = MaskCfg(anchor_horizon_h=2.0), 300.0
    b = _ehr_batch([-600.0, -300.0, 0.0, 120.0, 240.0])
    torch.manual_seed(0)
    hide, target = ehr_masks(b, "anchor", mc, window_s)
    assert torch.equal(hide, target)
    assert 1 <= hide.sum() < b["ehr_valid"].sum()  # something is hidden, but never everything


def test_ehr_masks_empty_ehr(tiny_src):
    cfg, _ = tiny_src
    b = without_ehr(_batch(tiny_src))
    for strat in ("random", "anchor"):
        hide, target = ehr_masks(b, strat, cfg.train.mask, cfg.data.window_s)
        assert hide.shape == (8, 0)


@pytest.mark.parametrize("kind", ["novel", "baseline"])
@pytest.mark.parametrize("wave", ["random", "channel", "block"])
@pytest.mark.parametrize("ehr", ["random", "anchor"])
def test_every_strategy_combination_trains(tiny_src, kind, wave, ehr):
    cfg, reader = tiny_src
    mc = cfg.train.mask
    old = mc.wave_strategies, mc.wave_probs, mc.ehr_strategies, mc.ehr_probs
    mc.wave_strategies, mc.wave_probs, mc.ehr_strategies, mc.ehr_probs = [wave], [1.0], [ehr], [1.0]
    try:
        torch.manual_seed(0)
        model = build_model(cfg, reader.meta, kind)
        model.attach_decoders()
        out = pretrain_loss(model, _batch(tiny_src, pair_rho=(0.3, 0.6)), cfg)
        assert all(torch.isfinite(v) for v in out.values())
        out["loss"].backward()
    finally:
        mc.wave_strategies, mc.wave_probs, mc.ehr_strategies, mc.ehr_probs = old


def test_hidden_ehr_is_invisible_to_encoder(tiny_src):
    """Changing the content of hidden EHR events must not change the encoder output."""
    cfg, reader = tiny_src
    b = _batch(tiny_src)
    hide, _ = ehr_masks(b, "random", cfg.train.mask, cfg.data.window_s)
    for kind in ("novel", "baseline"):
        m = build_model(cfg, reader.meta, kind).eval()
        with torch.no_grad():
            z1 = m.encode(b, hide_ehr=hide).z
            b2 = dict(b)
            b2["ehr_value"] = b["ehr_value"].masked_fill(hide, 9.0)
            b2["ehr_code"] = b["ehr_code"].masked_fill(hide, 1)
            z2 = m.encode(b2, hide_ehr=hide).z
        valid = m.encode(b, hide_ehr=hide).valid
        torch.testing.assert_close(z1[valid], z2[valid])


def test_mismatched_strategy_probs_rejected(tiny_src):
    from auraa.losses import _pick

    with pytest.raises(ValueError, match="equal length"):
        _pick(["random"], [0.5, 0.5])
