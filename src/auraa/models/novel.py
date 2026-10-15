"""Decoupled Perceiver with Active Reliability Masking & Logarithmic Temporal ALiBi (spec section 3)."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..config import Config
from .base import Encoded, EncoderModel
from .layers import CrossAttnBlock, CTRoPE, EHRTokenizer, LogTALiBi, SelfAttnBlock, WavePatcher

N_STATS = 6


def clinical_anchor_times(k: int, lookback_s: float, window_s: float, unit: float = 60.0) -> torch.Tensor:
    """Fixed clinical-query timestamps, uniform in signed-log time over [-lookback, window]."""
    lo, hi = -math.log1p(lookback_s / unit), math.log1p(window_s / unit)
    s = torch.linspace(lo, hi, k)
    return torch.sign(s) * unit * torch.expm1(s.abs())


def patch_stats(patches: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Local signal statistics per token for the reliability predictor.

    patches [B,C,P,L] (normalised), valid [B,C,P] -> [B, C*P, N_STATS]:
      log std, log mean|diff| (HF energy), |mean|, deviation of log std from the channel's window
      median, cross-channel variance of log std over concurrent patches, cross-channel variance of
      the HF/std ratio over concurrent patches.
    """
    B, C, P, L = patches.shape
    std = patches.std(-1)
    lstd = torch.log(std + 1e-3)
    lhf = torch.log(patches.diff(dim=-1).abs().mean(-1) + 1e-3)
    mean_abs = patches.mean(-1).abs()
    v = valid.to(patches.dtype)
    med = torch.where(valid, lstd, torch.nan).nanmedian(dim=-1, keepdim=True).values.nan_to_num(0.0)
    dev = lstd - med

    def xvar(x):  # variance across valid channels at each patch index, broadcast back to channels
        n = v.sum(1, keepdim=True).clamp(min=1)
        mu = (x * v).sum(1, keepdim=True) / n
        return (((x - mu) ** 2) * v).sum(1, keepdim=True).div(n).expand(-1, C, -1)

    feats = torch.stack([lstd, lhf, mean_abs, dev, xvar(dev), xvar(lhf - lstd)], dim=-1)  # [B,C,P,6]
    return feats.reshape(B, C * P, N_STATS)


class ReliabilityPredictor(nn.Module):
    """2-layer MLP over [token ‖ nearest naive latent ‖ local stats] -> r in [eps, 1]."""

    def __init__(self, d: int, hidden: int, eps: float):
        super().__init__()
        self.eps = eps
        self.stats_ln = nn.LayerNorm(N_STATS)
        self.net = nn.Sequential(nn.Linear(2 * d + N_STATS, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[-1].bias, 3.0)  # start near r≈1 (trust everything)

    def forward(self, x, z_near, stats):
        logit = self.net(torch.cat([x, z_near, self.stats_ln(stats)], dim=-1)).squeeze(-1)
        r = self.eps + (1.0 - self.eps) * torch.sigmoid(logit)
        return r.clamp(min=self.eps, max=1.0)


class NovelModel(EncoderModel):
    def __init__(self, cfg: Config, n_codes: int, n_out: int):
        super().__init__(cfg, n_out, n_codes)
        m, dc = cfg.model, cfg.data
        d, H, ffn = m.d, m.heads, m.d * m.ffn_mult
        C = len(dc.channels)
        self.patcher = WavePatcher(C, d, dc.patch_len, dc.patch_s)
        self.ehr_tok = EHRTokenizer(n_codes, d, dc.text_dim)

        anchors_w = (torch.arange(m.k_wearable, dtype=torch.float32) + 0.5) * dc.window_s / m.k_wearable
        self.register_buffer("t_wear", anchors_w, persistent=False)
        self.register_buffer("t_clin", clinical_anchor_times(m.k_clinical, dc.ehr_lookback_h * 3600, dc.window_s),
                             persistent=False)

        # Both waveform passes: queries at fixed equidistant anchor times t_wear, CT-RoPE on queries and keys
        self.rope = CTRoPE(d // H, m.rope_min_period_s, m.rope_max_period_s)
        # Pass 1: naive cross-attention (time-anchored, so latent k summarises the signal around t_wear[k])
        self.q_naive = nn.Parameter(torch.randn(m.k_wearable, d) * 0.02)
        self.naive = CrossAttnBlock(d, H, ffn, m.dropout)
        # Reliability
        self.reliability = ReliabilityPredictor(d, m.rel_hidden, m.eps)
        # Pass 2: robust cross-attention with CT-RoPE + ln(r) bias
        self.q_wear = nn.Parameter(torch.randn(m.k_wearable, d) * 0.02)
        self.robust = CrossAttnBlock(d, H, ffn, m.dropout)
        # Clinical bottleneck with Log T-ALiBi
        self.q_clin = nn.Parameter(torch.randn(m.k_clinical, d) * 0.02)
        self.talibi = LogTALiBi(H, m.tau, m.beta)
        self.clinical = CrossAttnBlock(d, H, ffn, m.dropout)
        # Global fusion
        self.mod_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.fusion = nn.ModuleList(SelfAttnBlock(d, H, ffn, m.dropout) for _ in range(m.n_fusion_layers))

    # -------------------------------------------------------------------------------------------
    def wearable_branch(self, batch: dict, wave_key: str = "wave", hide: torch.Tensor | None = None) -> dict:
        wave = batch[wave_key]
        B = wave.shape[0]
        x, t, _, valid = self.patcher(wave, batch["wave_valid"])
        if hide is not None:  # MAE: hidden tokens are removed from attention entirely
            valid = valid & ~hide
        t_q = self.t_wear[None].expand(B, -1)

        # Pass 1: naive
        z_naive, _ = self.naive(self.q_naive.expand(B, -1, -1), x, valid, rope=self.rope, tq=t_q, tk=t)
        # Reliability: nearest naive latent in time
        near = torch.bucketize(t.contiguous(), self.t_wear).clamp(max=len(self.t_wear) - 1)
        left = (near - 1).clamp(min=0)
        pick = torch.where((t - self.t_wear[left]).abs() <= (self.t_wear[near] - t).abs(), left, near)
        z_near = torch.gather(z_naive, 1, pick[..., None].expand(-1, -1, z_naive.shape[-1]))
        stats = patch_stats(self.patcher.patches(wave), valid.view_as(batch["wave_valid"]))
        r = self.reliability(x, z_near, stats)
        log_r = torch.log(r.clamp(min=self.cfg.model.eps))  # finite by construction
        # Pass 2: robust
        z_w, _ = self.robust(self.q_wear.expand(B, -1, -1), x, valid, bias=log_r[:, None, None, :],
                             rope=self.rope, tq=t_q, tk=t)
        return {"z": z_w, "t": t_q, "r": r, "tok_valid": valid}

    def clinical_branch(self, batch: dict, hide_ehr: torch.Tensor | None = None, need_weights: bool = False) -> dict:
        B = batch["ehr_code"].shape[0]
        x = self.ehr_tok(batch)
        valid = batch["ehr_valid"] if hide_ehr is None else batch["ehr_valid"] & ~hide_ehr
        t_q = self.t_clin[None].expand(B, -1)
        bias = self.talibi(t_q, batch["ehr_t"])
        z_c, w = self.clinical(self.q_clin.expand(B, -1, -1), x, valid, bias=bias, need_weights=need_weights)
        return {"z": z_c, "t": t_q, "attn_clinical": w}

    def encode(self, batch, wave_key="wave", hide=None, hide_ehr=None, need_weights=False) -> Encoded:
        wb = self.wearable_branch(batch, wave_key, hide)
        cb = self.clinical_branch(batch, hide_ehr, need_weights)
        z = torch.cat([wb["z"] + self.mod_emb[0], cb["z"] + self.mod_emb[1]], dim=1)
        T = torch.cat([wb["t"], cb["t"]], dim=1)
        bias = self.talibi(T, T)
        attn = []
        for blk in self.fusion:
            z, w = blk(z, None, bias, need_weights=need_weights)
            attn.append(w)
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        aux = {"r": wb["r"], "tok_valid": wb["tok_valid"], "attn_fusion": attn,
               "attn_clinical": cb["attn_clinical"], "n_wearable": wb["z"].shape[1]}
        return Encoded(z, valid, T, aux)
