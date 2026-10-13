"""Pieces shared by both models: the encoder interface, the classification head, the pre-training decoders."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from ..config import Config
from .layers import CrossAttnBlock, CTRoPE, masked_mean


@dataclass
class Encoded:
    z: torch.Tensor  # [B, N, d] final token/latent states
    valid: torch.Tensor  # [B, N] bool
    t: torch.Tensor  # [B, N] seconds
    aux: dict = field(default_factory=dict)  # reliability, attention maps, branch outputs, ...


class DecoderCore(nn.Module):
    """Queries cross-attend to the encoder output with CT-RoPE on both sides (time-aware lookup)."""

    def __init__(self, cfg: Config):
        m = cfg.model
        super().__init__()
        self.rope = CTRoPE(m.d // m.heads, m.rope_min_period_s, m.rope_max_period_s)
        self.blocks = nn.ModuleList(
            CrossAttnBlock(m.d, m.heads, m.d * m.ffn_mult, m.dropout) for _ in range(m.mae_decoder_layers)
        )
        self.ln = nn.LayerNorm(m.d)

    def forward(self, q: torch.Tensor, q_t: torch.Tensor, enc: Encoded) -> torch.Tensor:
        for blk in self.blocks:
            q, _ = blk(q, enc.z, enc.valid, rope=self.rope, tq=q_t, tk=enc.t)
        return self.ln(q)


class WaveDecoder(nn.Module):
    """Mask token + channel embedding at hidden patch times -> raw normalised patch."""

    def __init__(self, cfg: Config, n_channels: int, patch_len: int):
        super().__init__()
        d = cfg.model.d
        self.mask_token = nn.Parameter(torch.zeros(d))
        self.ch_emb = nn.Parameter(torch.randn(n_channels, d) * 0.02)
        self.core = DecoderCore(cfg)
        self.out = nn.Linear(d, patch_len)

    def forward(self, enc: Encoded, q_t: torch.Tensor, q_ch: torch.Tensor) -> torch.Tensor:
        return self.out(self.core(self.mask_token + self.ch_emb[q_ch], q_t, enc))


class EHRDecoder(nn.Module):
    """Mask token + event-type embedding at hidden event times -> code logits, lab value, text embedding."""

    def __init__(self, cfg: Config, n_codes: int):
        super().__init__()
        d = cfg.model.d
        self.mask_token = nn.Parameter(torch.zeros(d))
        self.type_emb = nn.Embedding(3, d)
        self.core = DecoderCore(cfg)
        self.code = nn.Linear(d, n_codes)
        self.value = nn.Linear(d, 1)
        self.text = nn.Linear(d, cfg.data.text_dim)

    def forward(self, enc: Encoded, q_t: torch.Tensor, q_type: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.core(self.mask_token + self.type_emb(q_type), q_t, enc)
        return {"code": self.code(h), "value": self.value(h).squeeze(-1), "text": self.text(h)}


class EncoderModel(nn.Module):
    """Common API. Subclasses implement ``encode`` and expose ``patcher``."""

    def __init__(self, cfg: Config, n_out: int, n_codes: int):
        super().__init__()
        self.cfg = cfg
        self.n_out = n_out
        self.n_codes = n_codes
        self.head_ln = nn.LayerNorm(cfg.model.d)
        self.head = nn.Linear(cfg.model.d, n_out)
        self.decoder: WaveDecoder | None = None
        self.ehr_decoder: EHRDecoder | None = None

    def encode(self, batch: dict, wave_key: str = "wave", hide: torch.Tensor | None = None,
               hide_ehr: torch.Tensor | None = None, need_weights: bool = False) -> Encoded:  # pragma: no cover
        """``hide`` [B, C*P] / ``hide_ehr`` [B, M]: tokens removed from attention (pre-training masks)."""
        raise NotImplementedError

    def classify(self, enc: Encoded) -> torch.Tensor:
        """Logits [B, n_out] (one column per label of the task)."""
        return self.head(self.head_ln(masked_mean(enc.z, enc.valid)))

    def forward(self, batch: dict, wave_key: str = "wave", need_weights: bool = False):
        enc = self.encode(batch, wave_key=wave_key, need_weights=need_weights)
        return self.classify(enc), enc

    def attach_decoders(self) -> None:
        self.decoder = WaveDecoder(self.cfg, len(self.cfg.data.channels), self.cfg.data.patch_len)
        self.ehr_decoder = EHRDecoder(self.cfg, self.n_codes)

    def encoder_param_count(self) -> int:
        """Parameters used at fine-tune / inference time (excludes the pre-training decoders)."""
        skip = {id(p) for m in (self.decoder, self.ehr_decoder) if m is not None for p in m.parameters()}
        return sum(p.numel() for p in self.parameters() if id(p) not in skip)
