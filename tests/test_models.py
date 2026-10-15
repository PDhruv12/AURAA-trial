import pytest
import torch

from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import NoiseSpec
from auraa.losses import pretrain_loss, task_loss
from auraa.models.novel import NovelModel, clinical_anchor_times
from auraa.models import build_model, count, parity_report

from .conftest import tiny_config, without_ehr


def _batch(src, split="train", n=4, subset="paired", **kw):
    cfg, reader = src
    ds = WindowDataset(reader, split, cfg.data, subset=subset, **kw)
    return collate([ds[i] for i in range(min(n, len(ds)))])


@pytest.mark.parametrize("kind", ["novel", "baseline"])
@pytest.mark.parametrize("task,n_out", [("binary", 1), ("multilabel", 2)])
def test_forward_backward(tiny_src, kind, task, n_out):
    cfg, reader = tiny_src
    torch.manual_seed(0)
    model = build_model(cfg, reader.meta, kind, task)
    b = _batch(tiny_src, task=task, noise=NoiseSpec(0.5, "mixed", 0))
    logits, enc = model(b)
    assert logits.shape == (4, n_out)
    loss = task_loss(logits, b)
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_reliability_bounds_and_log_finite(tiny_src):
    cfg, reader = tiny_src
    model = build_model(cfg, reader.meta, "novel")
    # push the reliability logits to extremes
    with torch.no_grad():
        model.reliability.net[-1].bias.fill_(-1e4)
    b = _batch(tiny_src)
    _, enc = model(b)
    r = enc.aux["r"]
    assert (r >= cfg.model.eps).all() and (r <= 1).all()
    assert torch.isfinite(torch.log(r)).all()
    assert torch.isclose(r.min(), torch.tensor(cfg.model.eps))


@pytest.mark.parametrize("kind", ["novel", "baseline"])
def test_missing_modalities(tiny_src, kind):
    """Spec 5.2.4: missing modality must run without placeholder zero tokens."""
    cfg, reader = tiny_src
    model = build_model(cfg, reader.meta, kind).eval()
    for kw in ({"no_ehr": True}, {"subset": "ehr_only"}, {"subset": "wave_only"}, {"subset": "all", "n": 16},
               {"drop_channels": ["ECG", "PPG"]}, {"no_ehr": True, "drop_channels": ["ABP"]}):
        kw = dict(kw)
        b = without_ehr(_batch(tiny_src, "train", **kw)) if kw.pop("no_ehr", False) else _batch(tiny_src, "train", **kw)
        logits, _ = model(b, need_weights=True)
        assert torch.isfinite(logits).all(), kw


@pytest.mark.parametrize("kind", ["novel", "baseline"])
def test_dropped_channel_content_is_ignored(tiny_src, kind):
    cfg, reader = tiny_src
    model = build_model(cfg, reader.meta, kind).eval()
    b = _batch(tiny_src, "val", drop_channels=["PPG"])
    with torch.no_grad():
        a, _ = model(b)
        b2 = dict(b)
        b2["wave"] = b["wave"].clone()
        b2["wave"][:, 1] = torch.randn_like(b2["wave"][:, 1]) * 100
        c, _ = model(b2)
    if kind == "baseline":
        torch.testing.assert_close(a, c)
    else:
        # cross-channel stats only use valid channels, and masked keys are never attended
        torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-4)


def test_parameter_parity_default_and_tiny(tiny_src):
    cfg, reader = tiny_src
    rep = parity_report(cfg, reader.meta, "binary")
    assert rep["within_tol"], rep
    full = tiny_config()
    full.model = type(full.model)()  # default (spec-size) model
    rep = parity_report(full, reader.meta, "binary")
    assert rep["within_tol"], rep
    assert 1.5e6 < rep["novel"] < 2.5e6


def test_parity_ignores_decoder(tiny_src):
    cfg, reader = tiny_src
    m = build_model(cfg, reader.meta, "novel")
    n = count(m)
    m.attach_decoders()
    assert count(m) == n


@pytest.mark.parametrize("kind", ["novel", "baseline"])
def test_pretrain_loss(tiny_src, kind):
    cfg, reader = tiny_src
    torch.manual_seed(0)
    model = build_model(cfg, reader.meta, kind)
    model.attach_decoders()
    b = _batch(tiny_src, pair_rho=(0.3, 0.6))
    out = pretrain_loss(model, b, cfg)
    assert torch.isfinite(out["loss"])
    assert ("consistency" in out) == (kind == "novel")
    assert {"wave_recon", "ehr_code", "ehr_value", "ehr_text"} <= set(out)
    out["loss"].backward()
    assert model.ehr_decoder.code.weight.grad is not None


def test_clinical_anchor_span():
    t = clinical_anchor_times(32, 72 * 3600, 300)
    assert torch.isclose(t[0], torch.tensor(-72 * 3600.0)) and torch.isclose(t[-1], torch.tensor(300.0))
    assert (t.diff() > 0).all()


def test_attention_weights_available(tiny_src):
    cfg, reader = tiny_src
    b = _batch(tiny_src)
    nv = build_model(cfg, reader.meta, "novel")
    _, enc = nv(b, need_weights=True)
    assert len(enc.aux["attn_fusion"]) == cfg.model.n_fusion_layers
    w = enc.aux["attn_fusion"][0]
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))
    assert isinstance(nv, NovelModel)
    bl = build_model(cfg, reader.meta, "baseline")
    _, enc = bl(b, need_weights=True)
    assert all(a is not None for a in enc.aux["attn_layers"])


def test_naive_pass_is_time_anchored(tiny_src):
    """Both waveform passes use CT-RoPE with queries at the anchor times (user-requested; see PROGRESS.md)."""
    cfg, reader = tiny_src
    model = build_model(cfg, reader.meta, "novel").eval()
    seen = {}

    def grab(name):
        def hook(_mod, args, kwargs):
            seen[name] = kwargs
        return hook

    model.naive.register_forward_pre_hook(grab("naive"), with_kwargs=True)
    model.robust.register_forward_pre_hook(grab("robust"), with_kwargs=True)
    with torch.no_grad():
        model(_batch(tiny_src))
    for name in ("naive", "robust"):
        kw = seen[name]
        assert kw["rope"] is model.rope
        torch.testing.assert_close(kw["tq"][0], model.t_wear)
    assert not hasattr(model, "time_lin")
