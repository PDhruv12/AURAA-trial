import torch

from auraa.models.layers import MHA, CrossAttnBlock, CTRoPE, LearnedTimeEmbedding, LogTALiBi, WavePatcher


def test_ct_rope_relative_shift_invariance():
    torch.manual_seed(0)
    rope = CTRoPE(16, 5.0, 3 * 86400.0)
    q, k = torch.randn(2, 4, 5, 16, dtype=torch.float64), torch.randn(2, 4, 7, 16, dtype=torch.float64)
    tq, tk = torch.rand(2, 5, dtype=torch.float64) * 300, -torch.rand(2, 7, dtype=torch.float64) * 86400
    s1 = rope(q, tq) @ rope(k, tk).transpose(-1, -2)
    shift = 12345.678
    s2 = rope(q, tq + shift) @ rope(k, tk + shift).transpose(-1, -2)
    torch.testing.assert_close(s1, s2, rtol=1e-6, atol=1e-6)
    # and it is not a no-op
    assert not torch.allclose(s1, q @ k.transpose(-1, -2))


def test_log_talibi_monotone_and_capped():
    ali = LogTALiBi(heads=4, tau=60.0, beta=8.0)
    tq = torch.zeros(1, 1)
    tk = -torch.logspace(0, 7, 50)[None]  # 1 s .. ~116 days ago
    b = ali(tq, tk)[0, :, 0]  # [H, Nk]
    assert (b <= 0).all() and (b >= -8.0).all()
    assert (b[:, 1:] <= b[:, :-1] + 1e-6).all()  # more distant -> larger penalty
    assert torch.isclose(b[0, -1], torch.tensor(-8.0))  # steepest head hits the cap
    assert (b[0] <= b[-1]).all()  # head slopes differ


def test_mha_all_masked_rows_no_nan_and_zero_grad_safe():
    torch.manual_seed(0)
    mha = MHA(32, 4)
    xq, xk = torch.randn(3, 4, 32, requires_grad=True), torch.randn(3, 6, 32)
    valid = torch.ones(3, 6, dtype=torch.bool)
    valid[1] = False  # sample 1 has no keys at all
    for nw in (False, True):
        out, _ = mha(xq, xk, valid, need_weights=nw)
        assert torch.isfinite(out).all()
        assert out[1].abs().max() == 0
        out.sum().backward()
        assert torch.isfinite(xq.grad).all()
        xq.grad = None


def test_mha_zero_length_keys():
    blk = CrossAttnBlock(32, 4, 64, 0.0)
    lat = torch.randn(2, 4, 32)
    out, w = blk(lat, torch.zeros(2, 0, 32), torch.zeros(2, 0, dtype=torch.bool), need_weights=True)
    assert torch.isfinite(out).all() and w.shape == (2, 4, 4, 0)


def test_masked_keys_content_is_irrelevant():
    torch.manual_seed(0)
    mha = MHA(32, 4).eval()
    xq, xk = torch.randn(2, 3, 32), torch.randn(2, 6, 32)
    valid = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 1, 0, 1, 0]], dtype=torch.bool)
    a, _ = mha(xq, xk, valid)
    xk2 = xk.clone()
    xk2[~valid] = 1e3 * torch.randn(int((~valid).sum()), 32)
    b, _ = mha(xq, xk2, valid)
    torch.testing.assert_close(a, b)


def test_bias_shifts_attention():
    torch.manual_seed(0)
    mha = MHA(16, 2)
    xq, xk = torch.randn(1, 1, 16), torch.randn(1, 4, 16)
    bias = torch.zeros(1, 1, 1, 4)
    bias[..., 0] = torch.log(torch.tensor(1e-4))
    _, w = mha(xq, xk, None, bias, need_weights=True)
    _, w0 = mha(xq, xk, None, None, need_weights=True)
    assert w[..., 0].max() < w0[..., 0].min()


def test_wave_patcher_shapes():
    p = WavePatcher(3, 32, 250, 2.5)
    wave = torch.randn(2, 3, 3000)
    tok, t, ch, v = p(wave, torch.ones(2, 3, 12, dtype=torch.bool))
    assert tok.shape == (2, 36, 32) and t.shape == (2, 36) and ch.shape == (36,) and v.shape == (2, 36)
    assert t[0, 0] == 1.25 and t[0, 12] == 1.25 and ch[12] == 1
    assert p.patches(wave).shape == (2, 3, 12, 250)


def test_learned_time_embedding_range():
    e = LearnedTimeEmbedding(8, 16, lookback_s=72 * 3600, window_s=300)
    out = e(torch.tensor([[-1e9, -3600.0, 0.0, 150.0, 1e9]]))
    assert out.shape == (1, 5, 8) and torch.isfinite(out).all()
