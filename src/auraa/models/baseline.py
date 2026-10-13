"""Standard early-fusion multimodal Transformer baseline (spec section 4)."""

from __future__ import annotations

import torch
from torch import nn

from ..config import Config
from .base import Encoded, EncoderModel
from .layers import EHRTokenizer, LearnedTimeEmbedding, SelfAttnBlock, WavePatcher


class BaselineModel(EncoderModel):
    def __init__(self, cfg: Config, n_codes: int, n_out: int, n_layers: int, ffn_hidden: int):
        super().__init__(cfg, n_out, n_codes)
        m, dc = cfg.model, cfg.data
        self.n_layers, self.ffn_hidden = n_layers, ffn_hidden
        self.patcher = WavePatcher(len(dc.channels), m.d, dc.patch_len, dc.patch_s)
        self.ehr_tok = EHRTokenizer(n_codes, m.d, dc.text_dim)
        self.time_emb = LearnedTimeEmbedding(m.d, m.time_buckets, dc.ehr_lookback_h * 3600, dc.window_s)
        self.mod_emb = nn.Parameter(torch.randn(2, m.d) * 0.02) # To help shift the tokens before fusion
        self.layers = nn.ModuleList(SelfAttnBlock(m.d, m.heads, ffn_hidden, m.dropout) for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(m.d)

    def encode(self, batch, wave_key="wave", hide=None, hide_ehr=None, need_weights=False) -> Encoded:
        x_w, t_w, _, v_w = self.patcher(batch[wave_key], batch["wave_valid"])
        if hide is not None:
            v_w = v_w & ~hide
        x_e = self.ehr_tok(batch)
        t_e, v_e = batch["ehr_t"], batch["ehr_valid"]
        if hide_ehr is not None:
            v_e = v_e & ~hide_ehr
        x = torch.cat([x_w + self.mod_emb[0], x_e + self.mod_emb[1]], dim=1)
        t = torch.cat([t_w, t_e], dim=1)
        valid = torch.cat([v_w, v_e], dim=1)
        x = x + self.time_emb(t)
        attn = []
        for blk in self.layers:
            x, w = blk(x, valid, None, need_weights=need_weights)
            attn.append(w)
        aux = {"attn_layers": attn, "n_wave_tokens": x_w.shape[1], "tok_valid": v_w}
        return Encoded(self.ln_out(x), valid, t, aux)
