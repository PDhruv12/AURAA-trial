"""Supervised task loss and the pre-training objective.

Pre-training (spec 3.5, extended with the user-requested masking strategies — see PROGRESS.md):

    L = L_wave + ehr_weight * L_ehr + lam * L_consistency

Per batch, ONE wave strategy and ONE EHR strategy are drawn (``train.mask``). Both masks are applied in
the same encoder pass, so the model can use either modality to fill in the other's gaps.

  wave  random   hide ``wave_ratio`` of all (channel, patch) tokens
        channel  hide one whole channel per sample (reconstruct it from the other channels + EHR)
        block    hide one contiguous time span across all channels per sample
  EHR   random   hide ``ehr_ratio`` of each sample's valid events (at least 1, never all)
        anchor   hide EVERY event in the last ``anchor_horizon_h`` before t*; predict one target among them
                 (an abnormal lab if any, else the most recent event) from the older history only. A sample
                 with no recent event or no older history falls back to ``random``

Optional (user-requested, off by default): ``train.r_weight`` adds a supervised loss on the reliability r of
the noisy copy (option B, ``reliability_targets``); ``finetune_loss`` can keep the consistency term during
fine-tuning (option C).

Wave targets are the clean raw patches (MSE). EHR targets are the event code (cross-entropy), the
z-scored value for labs (MSE) and the text embedding for notes (1 - cosine).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config, MaskCfg
from .data.store import EHR_LAB, EHR_TEXT
from .models.base import EncoderModel
from .models.novel import NovelModel


def task_loss(logits: torch.Tensor, batch: dict) -> torch.Tensor:
    """BCE over the task's label columns: logits and batch["y"] are both [B, n_labels]."""
    return F.binary_cross_entropy_with_logits(logits, batch["y"].to(logits.dtype))


def finetune_loss(model: EncoderModel, batch: dict, cfg: Config) -> dict[str, torch.Tensor]:
    """Task BCE; with ``train.finetune_lam`` > 0 (novel, option C) plus the consistency term between the clean
    and the (augmented) input window, so fine-tuning keeps the noise invariance pre-training built."""
    logits, _ = model(batch)
    out = {"task": task_loss(logits.float(), batch)}
    out["loss"] = out["task"]
    if isinstance(model, NovelModel) and cfg.train.finetune_lam > 0 and "wave_clean" in batch:
        z_noisy = model.wearable_branch(batch, "wave")["z"]
        z_clean = model.wearable_branch(batch, "wave_clean")["z"]
        out["consistency"] = F.mse_loss(z_noisy.float(), z_clean.float())
        out["loss"] = out["loss"] + cfg.train.finetune_lam * out["consistency"]
    return out


def reliability_targets(batch: dict, clip: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Targets for supervising r on the noisy copy (option B): 0 = injected corruption, 1 = clean.

    Returns (target, weight), both [B, C*P]. Tokens that already look like REAL artifacts in the clean window
    (clipped glitch values, or a flat patch) get no target unless we corrupted them: calling them "reliable"
    would teach r to trust real artifacts. Invalid (missing) tokens get no target either.
    """
    B, C, P = batch["wave_valid"].shape
    x = batch["wave"].reshape(B, C, P, -1)
    real_artifact = (x.abs() >= clip - 1e-3).any(-1) | (x.std(-1) < 1e-2)
    injected = batch["noisy_mask"]
    target = (~injected).float()
    weight = (batch["wave_valid"] & (injected | ~real_artifact)).float()
    return target.reshape(B, C * P), weight.reshape(B, C * P)


def reliability_loss(r: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted binary cross-entropy on r in float32 (F.binary_cross_entropy is not allowed under autocast)."""
    r = r.float().clamp(1e-6, 1 - 1e-6)
    bce = -(target * torch.log(r) + (1 - target) * torch.log(1 - r))
    return (bce * weight).sum() / weight.sum().clamp(min=1)


def _pick(names: list[str], probs: list[float]) -> str:
    if len(names) != len(probs) or not names:
        raise ValueError(f"mask strategies {names} and probabilities {probs} must be non-empty and equal length")
    p = torch.tensor(probs, dtype=torch.float)
    return names[int(torch.multinomial(p / p.sum(), 1))]


# ------------------------------------------------------------------------------------------- wave masks
def wave_hide_mask(tok_valid: torch.Tensor, C: int, P: int, strategy: str, mc: MaskCfg, patch_s: float) -> torch.Tensor:
    """bool [B, C*P] (channel-major token layout). Every sample hides the same number of tokens."""
    B, dev = tok_valid.shape[0], tok_valid.device
    hide = torch.zeros(B, C, P, dtype=torch.bool, device=dev)
    if strategy == "random":
        k = max(1, int(round(mc.wave_ratio * C * P)))
        idx = torch.rand(B, C * P, device=dev).topk(k, dim=1).indices
        return hide.view(B, C * P).scatter_(1, idx, True)
    elif strategy == "channel":
        has = tok_valid.view(B, C, P).any(-1).float() + 1e-6  # prefer channels with signal
        ch = torch.multinomial(has, 1).squeeze(1)
        hide[torch.arange(B, device=dev), ch] = True
    elif strategy == "block":
        lo, hi = mc.block_s
        n = int(round(float(torch.empty(1).uniform_(lo, hi)) / patch_s))
        n = min(max(n, 1), P)
        start = torch.randint(0, P - n + 1, (B,), device=dev)
        p = torch.arange(P, device=dev)
        span = (p[None] >= start[:, None]) & (p[None] < start[:, None] + n)  # [B, P]
        hide |= span[:, None, :]
    else:
        raise ValueError(f"unknown wave mask strategy {strategy}")
    return hide.view(B, C * P)


# ------------------------------------------------------------------------------------------- EHR masks
def ehr_masks(batch: dict, strategy: str, mc: MaskCfg, window_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (hide, target), both bool [B, M]. ``hide`` = removed from the encoder; ``target`` = scored.

    ``ehr_t`` is relative to the waveform-window onset, so the prediction time t* is at ``window_s``.
    """
    valid = batch["ehr_valid"]
    B, M = valid.shape
    if M == 0:
        return valid.clone(), valid.clone()
    dev = valid.device
    # random: rank valid events by a random score, hide the first k of each row
    n_valid = valid.sum(1)
    k = torch.clamp(torch.round(mc.ehr_ratio * n_valid.float()).long(), min=1)
    k = torch.minimum(k, (n_valid - 1).clamp(min=0))  # never hide everything
    score = torch.rand(B, M, device=dev).masked_fill(~valid, 2.0)
    rank = score.argsort(1).argsort(1)
    rnd = valid & (rank < k[:, None])
    if strategy == "random":
        return rnd, rnd
    if strategy != "anchor":
        raise ValueError(f"unknown EHR mask strategy {strategy}")
    recent = valid & (batch["ehr_t"] >= window_s - mc.anchor_horizon_h * 3600)
    abnormal = recent & (batch["ehr_type"] == EHR_LAB) & (batch["ehr_value"].abs() >= mc.anchor_abnormal_z)
    cand = torch.where(abnormal.any(1, keepdim=True), abnormal, recent)
    t = batch["ehr_t"].masked_fill(~cand, -float("inf"))
    target = torch.zeros_like(valid)
    target[torch.arange(B, device=dev), t.argmax(1)] = True
    target &= cand
    # no recent event, or nothing older to predict from -> fall back to random masking for that sample
    has = recent.any(1, keepdim=True) & (valid & ~recent).any(1, keepdim=True)
    return torch.where(has, recent, rnd), torch.where(has, target, rnd)


def ehr_loss(model: EncoderModel, enc, batch: dict, target: torch.Tensor) -> dict[str, torch.Tensor]:
    out = model.ehr_decoder(enc, batch["ehr_t"], batch["ehr_type"])
    zero = enc.z.new_zeros(())
    if not target.any():
        return {"ehr_code": zero, "ehr_value": zero, "ehr_text": zero}
    code = F.cross_entropy(out["code"][target].float(), batch["ehr_code"][target])
    lab = target & (batch["ehr_type"] == EHR_LAB)
    value = F.mse_loss(out["value"][lab].float(), batch["ehr_value"][lab].clamp(-10, 10)) if lab.any() else zero
    txt = target & (batch["ehr_type"] == EHR_TEXT)
    text = (1 - F.cosine_similarity(out["text"][txt].float(), batch["ehr_text"][txt], dim=-1)).mean() if txt.any() else zero
    return {"ehr_code": code, "ehr_value": value, "ehr_text": text}


# ------------------------------------------------------------------------------------------- total
def pretrain_loss(model: EncoderModel, batch: dict, cfg: Config) -> dict[str, torch.Tensor]:
    tc, mc = cfg.train, cfg.train.mask
    assert model.decoder is not None, "call model.attach_decoders() before pre-training"
    B, C, P = batch["wave_valid"].shape
    tok_valid = batch["wave_valid"].reshape(B, C * P)
    hide = wave_hide_mask(tok_valid, C, P, _pick(mc.wave_strategies, mc.wave_probs), mc, cfg.data.patch_s)
    use_ehr = mc.ehr_weight > 0
    if use_ehr:
        hide_ehr, target_ehr = ehr_masks(batch, _pick(mc.ehr_strategies, mc.ehr_probs), mc, cfg.data.window_s)
    else:
        hide_ehr = target_ehr = None
    enc = model.encode(batch, "wave", hide=hide, hide_ehr=hide_ehr)

    # wave reconstruction of hidden, valid, CLEAN patches
    patches = model.patcher.patches(batch["wave"]).reshape(B, C * P, -1)
    k = int(hide[0].sum())
    idx = hide.float().topk(k, dim=1).indices
    times = ((torch.arange(P, device=hide.device) + 0.5) * cfg.data.patch_s).repeat(C)
    chans = torch.arange(C, device=hide.device).repeat_interleave(P)
    recon = model.decoder(enc, times[idx], chans[idx])
    target = torch.gather(patches, 1, idx[..., None].expand(-1, -1, patches.shape[-1]))
    w = torch.gather(tok_valid, 1, idx).to(recon.dtype)[..., None]
    l_wave = (((recon - target) ** 2) * w).sum() / (w.sum() * recon.shape[-1]).clamp(min=1)
    out = {"wave_recon": l_wave}
    total = l_wave

    if use_ehr:
        e = ehr_loss(model, enc, batch, target_ehr)
        out.update(e)
        out["ehr"] = e["ehr_code"] + e["ehr_value"] + e["ehr_text"]
        total = total + mc.ehr_weight * out["ehr"]

    if isinstance(model, NovelModel) and (tc.lam > 0 or tc.r_weight > 0) and "wave_noisy" in batch:
        noisy = model.wearable_branch(batch, "wave_noisy")
        if tc.lam > 0:
            # spec 3.5: || Z_wearable(X) - Z_wearable(X_noisy) ||^2  (gradient flows through both branches)
            z_clean = model.wearable_branch(batch, "wave")["z"]
            out["consistency"] = F.mse_loss(noisy["z"], z_clean)
            total = total + tc.lam * out["consistency"]
        if tc.r_weight > 0:  # option B: r learns which tokens of the noisy copy we corrupted
            target, weight = reliability_targets(batch, cfg.data.wave_clip)
            out["reliability"] = reliability_loss(noisy["r"], target, weight)
            total = total + tc.r_weight * out["reliability"]
    out["loss"] = total
    return out
