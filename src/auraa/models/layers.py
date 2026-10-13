"""Building blocks shared by both models.

Temporal encodings (CT-RoPE, Logarithmic T-ALiBi, time embeddings), multi-head attention with additive
bias + validity masks, pre-LN attention blocks, and the tokenizers (spec 2.1, 2.2, 4.1).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..data.store import EHR_LAB, EHR_TEXT


class CTRoPE(nn.Module):
    """Continuous-time rotary embedding: rotation angle = t_seconds * omega_k.

    Periods are geometric between ``min_period`` and ``max_period`` so both beat-level and
    multi-day offsets are resolvable. q·k then depends only on (t_q - t_k).
    """

    def __init__(self, head_dim: int, min_period: float, max_period: float):
        super().__init__()
        assert head_dim % 2 == 0
        n = head_dim // 2
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), n)
        self.register_buffer("omega", 2 * math.pi / periods, persistent=False)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x: [B, H, N, dh], t: [B, N] seconds."""
        # float64 angles: t*omega reaches ~1e5 rad for day-scale offsets, beyond float32 precision.
        ang = t[:, None, :, None].to(torch.float64) * self.omega.to(torch.float64)  # [B,1,N,dh/2]
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class LogTALiBi(nn.Module):
    """Score bias  -min(m_h * ln(1 + |t_q - t_k| / tau), beta)  with fixed head-specific slopes."""

    def __init__(self, heads: int, tau: float, beta: float, max_slope: float = 1.0, min_slope: float = 0.125):
        super().__init__()
        if heads == 1:
            slopes = torch.tensor([max_slope])
        else:
            slopes = torch.logspace(math.log10(max_slope), math.log10(min_slope), heads)
        self.register_buffer("slopes", slopes, persistent=False)
        self.tau = tau
        self.beta = beta

    def forward(self, tq: torch.Tensor, tk: torch.Tensor) -> torch.Tensor:
        """tq: [B, Nq], tk: [B, Nk] seconds -> bias [B, H, Nq, Nk]."""
        dt = (tq[:, :, None] - tk[:, None, :]).abs().to(torch.float32)
        pen = self.slopes[None, :, None, None] * torch.log1p(dt / self.tau)[:, None]
        return -pen.clamp(max=self.beta)


class LearnedTimeEmbedding(nn.Module):
    """Learned absolute time embedding over signed-log time buckets (linear interpolation).

    Signed-log bucketing lets one table cover both seconds inside the window and days of lookback.
    """

    def __init__(self, d: int, n_buckets: int, lookback_s: float, window_s: float, unit: float = 60.0):
        super().__init__()
        self.table = nn.Embedding(n_buckets, d)
        nn.init.normal_(self.table.weight, std=0.02)
        self.unit = unit
        self.lo = -math.log1p(lookback_s / unit)
        self.hi = math.log1p(window_s / unit)
        self.n = n_buckets

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        s = torch.sign(t) * torch.log1p(t.abs() / self.unit)
        x = ((s - self.lo) / (self.hi - self.lo)).clamp(0, 1) * (self.n - 1)
        i0 = x.floor().long().clamp(max=self.n - 2)
        w = (x - i0).unsqueeze(-1)
        return (1 - w) * self.table(i0) + w * self.table(i0 + 1)


class MHA(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.drop = dropout

    def forward(self, xq, xkv, key_valid=None, bias=None, rope: CTRoPE | None = None, tq=None, tk=None,
                need_weights: bool = False):
        """
        xq [B,Nq,d], xkv [B,Nk,d], key_valid [B,Nk] bool (True = attend), bias [B|1,H|1,Nq,Nk].
        Returns (out [B,Nq,d], weights [B,H,Nq,Nk] | None). Query rows with no valid key output 0.
        """
        B, Nq, _ = xq.shape
        Nk = xkv.shape[1]
        if Nk == 0:  # modality entirely absent: contribute nothing (no placeholder tokens needed)
            w = xq.new_zeros(B, self.h, Nq, 0) if need_weights else None
            return xq.new_zeros(B, Nq, xq.shape[-1]), w
        has_key = None
        if key_valid is not None:
            has_key = key_valid.any(-1)
            # Rows with no valid key would softmax over all -inf (NaN fwd/bwd). Let them attend
            # freely instead; their output is zeroed below, so they contribute exactly nothing.
            key_valid = key_valid | ~has_key[:, None]
        q = self.q(xq).view(B, Nq, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(B, Nk, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, Nk, self.h, self.dh).transpose(1, 2)
        if rope is not None:
            q, k = rope(q, tq), rope(k, tk)

        mask = None
        if bias is not None:
            mask = bias.to(q.dtype)
        if key_valid is not None:
            neg = torch.zeros(B, 1, 1, Nk, dtype=q.dtype, device=q.device)
            neg = neg.masked_fill(~key_valid[:, None, None, :], float("-inf"))
            mask = neg if mask is None else mask + neg

        if need_weights:
            scores = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
            if mask is not None:
                scores = scores + mask
            w = torch.softmax(scores, dim=-1)
            out = F.dropout(w, self.drop, self.training) @ v
        else:
            w = None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                 dropout_p=self.drop if self.training else 0.0)
        out = self.o(out.transpose(1, 2).reshape(B, Nq, -1))
        if has_key is not None:
            out = out * has_key[:, None, None].to(out.dtype)
            if w is not None:
                w = w * has_key[:, None, None, None].to(w.dtype)
        return out, w


class FFN(nn.Sequential):
    def __init__(self, d: int, hidden: int, dropout: float):
        super().__init__(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d), nn.Dropout(dropout))


class CrossAttnBlock(nn.Module):
    """Pre-LN Perceiver cross-attention: latents attend to inputs, then FFN."""

    def __init__(self, d: int, heads: int, ffn_hidden: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.attn = MHA(d, heads, dropout)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = FFN(d, ffn_hidden, dropout)

    def forward(self, lat, x, key_valid=None, bias=None, rope=None, tq=None, tk=None, need_weights=False):
        a, w = self.attn(self.ln_q(lat), self.ln_kv(x), key_valid, bias, rope, tq, tk, need_weights)
        lat = lat + a
        return lat + self.ffn(self.ln_f(lat)), w


class SelfAttnBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_hidden: int, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = MHA(d, heads, dropout)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = FFN(d, ffn_hidden, dropout)

    def forward(self, x, valid=None, bias=None, need_weights=False):
        h = self.ln(x)
        a, w = self.attn(h, h, valid, bias, need_weights=need_weights)
        x = x + a
        return x + self.ffn(self.ln_f(x)), w


def masked_mean(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    if valid is None:
        return x.mean(1)
    v = valid.to(x.dtype)[..., None]
    return (x * v).sum(1) / v.sum(1).clamp(min=1.0)


class WavePatcher(nn.Module):
    """One Conv1d per channel (grouped conv, kernel = stride = patch_len) + channel embedding."""

    def __init__(self, n_channels: int, d: int, patch_len: int, patch_s: float):
        super().__init__()
        self.C, self.L, self.d = n_channels, patch_len, d
        self.patch_s = patch_s
        self.conv = nn.Conv1d(n_channels, n_channels * d, kernel_size=patch_len, stride=patch_len, groups=n_channels)
        self.ch_emb = nn.Parameter(torch.randn(n_channels, d) * 0.02)

    def forward(self, wave: torch.Tensor, wave_valid: torch.Tensor):
        """wave [B,C,T] -> tokens [B,C*P,d], times [B,C*P], channel ids [C*P], valid [B,C*P]."""
        B, C, _ = wave.shape
        x = self.conv(wave)  # [B, C*d, P]
        P = x.shape[-1]
        x = x.view(B, C, self.d, P).permute(0, 1, 3, 2) + self.ch_emb[None, :, None, :]  # [B,C,P,d]
        t = (torch.arange(P, device=wave.device, dtype=torch.float32) + 0.5) * self.patch_s
        times = t.repeat(C)[None].expand(B, -1)
        ch = torch.arange(C, device=wave.device).repeat_interleave(P)
        return x.reshape(B, C * P, self.d), times, ch, wave_valid.reshape(B, C * P)

    def patches(self, wave: torch.Tensor) -> torch.Tensor:
        """Raw patches [B, C, P, L] (targets for MAE, inputs for reliability statistics)."""
        B, C, T = wave.shape
        P = T // self.L
        return wave[..., : P * self.L].reshape(B, C, P, self.L)


class EHRTokenizer(nn.Module):
    """Embedding(code) + MLP(value) for labs, + projected frozen text embedding for notes."""

    def __init__(self, n_codes: int, d: int, text_dim: int):
        super().__init__()
        self.code = nn.Embedding(n_codes, d)
        self.etype = nn.Embedding(3, d)
        self.value = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.text = nn.Linear(text_dim, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, batch: dict) -> torch.Tensor:
        et = batch["ehr_type"]
        x = self.code(batch["ehr_code"]) + self.etype(et)
        is_lab = (et == EHR_LAB).unsqueeze(-1).to(x.dtype)
        is_text = (et == EHR_TEXT).unsqueeze(-1).to(x.dtype)
        x = x + is_lab * self.value(batch["ehr_value"].clamp(-10, 10).unsqueeze(-1))
        x = x + is_text * self.text(batch["ehr_text"])
        return self.ln(x)
