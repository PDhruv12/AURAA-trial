"""Two eval-only checks of the reliability idea (no retraining). Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/real_artifacts.py --config configs/base.yaml configs/exp/vitaldb.yaml --task hypo10

1. REAL artifacts. No noise is injected: the test windows are split by how many of their patches a simple rule-based signal
   quality index (SQI) flags as artifact (flat line, saturated / clipped, level far outside the channel's normal range).
   On windows with real artifacts: does the novel model hold up better than the baseline, does its learned r agree with
   the SQI flags, and does the ln r bias help (learned r vs r = 1)?
2. A CHEAP COMPETITOR: the same SQI used as a mask. Flagged patches are marked invalid (never attended) before the
   baseline sees them ("baseline+SQI"); "novel+SQI" combines both. Scored on the clean test set, the real-artifact subsets
   and the synthetic noise cells. If baseline+SQI matches the novel model, learned reliability does not pay for itself.

SQI rule per (channel, patch), on the normalised signal the models see (robust z-score, clipped at +-data.wave_clip):
  flat      patch std < --flat-std           (a flatlined / disconnected line; real pulses have std ~0.3-1)
  clipped   any |value| >= wave_clip         (saturated glitch)
  level     |patch mean| > --level           (level far from the channel's normal centre, e.g. a flush or zeroing)
The SQI is a proxy for "real artifact", not ground truth; its agreement with r is reported, not assumed.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from auraa.config import load_config
from auraa.data import open_source
from auraa.data.dataset import collate
from auraa.evaluate import cell_dataset
from auraa.metrics import paired_bootstrap_delta, predict_many, task_metrics
from auraa.models import build_model
from auraa.train import best_or_last, run_dir, with_seed
from auraa.utils import resolve_device

RULES = ("flat", "clipped", "level")
MODELS = ("novel", "novel r=1", "novel+SQI", "baseline", "baseline+SQI")


def sqi_flags(batch: dict, patch_len: int, clip: float, flat_std: float, level: float) -> dict[str, torch.Tensor]:
    """Rule-based artifact flags [B, C, P] per rule (valid patches only)."""
    B, C, P = batch["wave_valid"].shape
    x = batch["wave"][..., : P * patch_len].reshape(B, C, P, patch_len).float()
    v = batch["wave_valid"]
    return {"flat": (x.std(-1) < flat_std) & v, "clipped": (x.abs() >= clip - 1e-3).any(-1) & v,
            "level": (x.mean(-1).abs() > level) & v}


class Scored(nn.Module):
    """One way of scoring a (shared) fine-tuned model: SQI masking on/off, and for the novel model r learned or 1."""

    def __init__(self, model: nn.Module, sqi, mask: bool = False, r_ones: bool = False):
        super().__init__()
        self.model, self.sqi, self.mask, self.r_ones = model, sqi, mask, r_ones

    def forward(self, batch, **kw):
        if self.mask:
            f = self.sqi(batch)
            batch = {**batch, "wave_valid": batch["wave_valid"] & ~(f["flat"] | f["clipped"] | f["level"])}
        rel = getattr(self.model, "reliability", None)
        if rel is not None:
            rel.ones = self.r_ones
        return self.model(batch, **kw)


class OnesSwitch(nn.Module):
    """Stands in for ``model.reliability``: r from the predictor, or 1 everywhere (ln r = 0) when ``ones``."""

    def __init__(self, learned: nn.Module):
        super().__init__()
        self.learned, self.ones = learned, False

    def forward(self, x, z_near, stats):
        r = self.learned(x, z_near, stats)
        return torch.ones_like(r) if self.ones else r


class Collector:
    """Hook on the plain novel model: per-window artifact share, and r on SQI-flagged vs unflagged patches."""

    need_weights = False

    def __init__(self, sqi):
        self.sqi, self.share, self.r, self.flag, self.ch, self.rule_counts = sqi, [], [], [], [], []

    def __call__(self, batch, enc):
        f = self.sqi(batch)
        any_ = f["flat"] | f["clipped"] | f["level"]
        v = batch["wave_valid"]
        self.share.append((any_.sum((1, 2)) / v.sum((1, 2)).clamp(min=1)).cpu().numpy())
        self.rule_counts.append({k: f[k].sum(dim=(0, 2)).cpu().numpy() for k in RULES} | {"valid": v.sum(dim=(0, 2)).cpu().numpy()})
        tv = enc.aux["tok_valid"].reshape(v.shape)
        r = enc.aux["r"].reshape(v.shape)
        ch = torch.arange(v.shape[1], device=v.device)[None, :, None].expand_as(v)
        self.r.append(r[tv].float().cpu().numpy())
        self.flag.append(any_[tv].cpu().numpy())
        self.ch.append(ch[tv].cpu().numpy())


def fmt(d: dict) -> str:
    return f"{d['delta']:+.3f} [{d.get('delta_lo', np.nan):+.3f}, {d.get('delta_hi', np.nan):+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--rhos", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--types", nargs="*", default=["flatline", "motion", "step", "drift", "wander", "mixed"])
    ap.add_argument("--flat-std", type=float, default=0.05)
    ap.add_argument("--level", type=float, default=4.0)
    ap.add_argument("--heavy", type=float, default=0.1, help="'heavy' subset: at least this share of patches flagged")
    ap.add_argument("--n-boot", type=int, default=0, help="0 = eval.n_boot")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    labels, chans = reader.meta["tasks"][a.task], list(reader.meta["channels"])
    n_boot, seeds = a.n_boot or cfg.eval.n_boot, cfg.eval.seeds
    sqi = lambda b: sqi_flags(b, cfg.data.patch_len, cfg.data.wave_clip, a.flat_std, a.level)
    print(f"run {cfg.run_name}, task {a.task}, seeds {seeds}; SQI: std < {a.flat_std}, |value| >= {cfg.data.wave_clip}, "
          f"|mean| > {a.level}\n", flush=True)

    models = {}
    for seed in seeds:
        c = with_seed(cfg, seed, a.task)
        for kind in ("novel", "baseline"):
            m = build_model(c, reader.meta, kind, a.task)
            m.load_state_dict(torch.load(best_or_last(run_dir(c, kind, seed, f"finetune_{a.task}")), map_location="cpu",
                                         weights_only=False)["model"])
            m = m.to(device).eval()
            if kind == "novel":
                m.reliability = OnesSwitch(m.reliability)
                models.update({("novel", seed): Scored(m, sqi), ("novel r=1", seed): Scored(m, sqi, r_ones=True),
                               ("novel+SQI", seed): Scored(m, sqi, mask=True)})
            else:
                models.update({("baseline", seed): Scored(m, sqi), ("baseline+SQI", seed): Scored(m, sqi, mask=True)})

    def run(rho, typ, collect=False):
        ds = cell_dataset(cfg, reader, a.task, "noise", {"rho": rho, "type": typ})
        dl = DataLoader(ds, batch_size=cfg.eval.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
        hooks = {("novel", s): Collector(sqi) for s in seeds} if collect else {}
        y, probs, g, _ = predict_many(models, dl, device, hooks)
        return y, probs, g, hooks

    def score(y, probs, g, idx):
        """AUROC per model (mean ± std over seeds) and paired deltas on the windows ``idx``."""
        yy, gg = y[idx], g[idx]
        row = {"windows": len(idx), "positives": int(yy.sum()), "patients+": len(np.unique(gg[yy[:, 0] == 1]))}
        if not 0 < yy.sum() < len(yy):
            return row
        for k in MODELS:
            au = [task_metrics(yy, probs[k, s][idx], labels)["auroc"] for s in seeds]
            row[k] = f"{np.mean(au):.3f} ± {np.std(au, ddof=1) if len(au) > 1 else 0:.3f}"
        for x, z in (("novel", "baseline"), ("novel", "baseline+SQI"), ("baseline+SQI", "baseline"), ("novel", "novel r=1"),
                     ("novel+SQI", "novel")):
            d = paired_bootstrap_delta(yy, np.stack([probs[x, s][idx] for s in seeds]),
                                       np.stack([probs[z, s][idx] for s in seeds]), gg, n_boot)
            row[f"{x} − {z}"] = fmt(d)
        return row

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)

    # ---------------------------------------------------------------- 1. real artifacts (clean test set, nothing injected)
    y, probs, g, hooks = run(0.0, "mixed", collect=True)
    h = hooks["novel", seeds[0]]
    share = np.concatenate(h.share)
    counts = {k: sum(d[k] for d in h.rule_counts) for k in RULES + ("valid",)}
    print("=== 1. REAL ARTIFACTS (clean test set, nothing injected) ===\n")
    print("share of valid patches flagged by each SQI rule, per channel:")
    print(pd.DataFrame({k: counts[k] / np.maximum(counts["valid"], 1) for k in RULES}, index=chans).round(4).to_string())
    print(f"\nwindows with any flagged patch: {(share > 0).mean():.1%}; with >= {a.heavy:.0%} flagged: "
          f"{(share >= a.heavy).mean():.1%} (of {len(share)})\n")
    subsets = {"all": share >= 0, "no artifact": share == 0, "any artifact": share > 0,
               f">= {a.heavy:.0%} flagged": share >= a.heavy}
    rows = [{"subset": k} | score(y, probs, g, np.flatnonzero(m)) for k, m in subsets.items()]
    print("AUROC (mean ± std over seeds); deltas: paired, patient bootstrap [95% CI]")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nlearned r on SQI-flagged vs unflagged patches (novel model, clean test set):")
    rr = []
    for s in seeds:
        hc = hooks["novel", s]
        r, f, ch = np.concatenate(hc.r), np.concatenate(hc.flag), np.concatenate(hc.ch)
        for ci, name in enumerate(chans):
            sel = ch == ci
            rf, ru = r[sel & f], r[sel & ~f]
            rr.append({"seed": s, "channel": name, "flagged": len(rf),
                       "r flagged": rf.mean() if len(rf) else np.nan, "r unflagged": ru.mean() if len(ru) else np.nan,
                       "agreement AUROC": roc_auc_score(f[sel], 1 - r[sel]) if 0 < f[sel].sum() < sel.sum() else np.nan})
    R = pd.DataFrame(rr)
    print(R.groupby("channel")[["flagged", "r flagged", "r unflagged", "agreement AUROC"]].mean().round(3).to_string())
    print("(agreement AUROC: how well 1 - r ranks SQI-flagged patches above unflagged ones; 0.5 = no agreement)")

    # ---------------------------------------------------------------- 2. SQI masking vs learned r on synthetic noise
    print("\n=== 2. SQI MASKING vs LEARNED r (synthetic noise cells) ===\n", flush=True)
    rows = [{"type": "clean", "rho": 0.0} | score(y, probs, g, np.arange(len(y)))]
    for typ in a.types:
        for rho in a.rhos:
            yc, pc, gc, _ = run(rho, typ)
            rows.append({"type": typ, "rho": rho} | score(yc, pc, gc, np.arange(len(yc))))
            print(f"{typ} rho={rho} done", flush=True)
    print("\nAUROC (mean ± std over seeds); deltas: paired, patient bootstrap [95% CI]")
    print(pd.DataFrame(rows).drop(columns=["windows", "positives", "patients+"]).to_string(index=False))


if __name__ == "__main__":
    main()
