"""Does the ln r bias help? Re-scores the NOVEL fine-tuned checkpoints with r replaced. Eval only, no retraining.
Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/ablate_r.py --config configs/base.yaml configs/exp/vitaldb.yaml \\
        configs/exp/vitaldb_fix_arm2.yaml --task hypo10

r modes (the rest of the model is unchanged):
  learned  r from the reliability predictor (what the model normally does)
  ones     r = 1 everywhere: ln r = 0, i.e. the robust pass without the reliability bias
  oracle   r = eps on the injected-corrupted tokens, 1 elsewhere: a perfect detector, so the most the bias can buy
  r^K      (``--powers K ...``) the learned r sharpened: ln r^K = K ln r, so uncertain tokens (r ~ 0.6) are masked
           harder. If this helps on drift without hurting clean, r ranks drift right but is too soft; if not,
           the detector itself has to improve.

Same test windows and noise as the report's noise cells (full test split, windows with a waveform). The
baseline (no r) is scored too, for reference. Paired deltas: patient-level bootstrap over all seeds.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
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

MODES = ("learned", "ones", "oracle")


class ROverride(nn.Module):
    """Stands in for ``model.reliability``; ``mask`` [B, C*P] (injected corruption) is set before each batch."""

    def __init__(self, learned: nn.Module, eps: float):
        super().__init__()
        self.learned, self.eps, self.mode, self.mask = learned, eps, "learned", None

    def forward(self, x, z_near, stats):
        r = self.learned(x, z_near, stats)
        if self.mode == "ones":
            return torch.ones_like(r)
        if self.mode == "oracle":
            return torch.where(self.mask, torch.full_like(r, self.eps), torch.ones_like(r))
        if self.mode.startswith("r^"):
            return (r ** float(self.mode[2:])).clamp(min=self.eps)
        return r


class ModeView(nn.Module):
    """The novel model scored with one r mode; all views of a seed share the same weights."""

    def __init__(self, model: nn.Module, override: ROverride, mode: str):
        super().__init__()
        self.model, self.override, self.mode = model, override, mode

    def forward(self, batch, **kw):
        self.override.mode = self.mode
        self.override.mask = batch["corrupt_mask"].reshape(batch["corrupt_mask"].shape[0], -1)
        return self.model(batch, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--rhos", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--types", nargs="*", default=["flatline", "drift", "motion", "mixed"])
    ap.add_argument("--powers", nargs="*", type=float, default=[], help="also score r^K for these K (e.g. 2 4 8)")
    ap.add_argument("--n-boot", type=int, default=0, help="0 = eval.n_boot")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    labels = reader.meta["tasks"][a.task]
    n_boot = a.n_boot or cfg.eval.n_boot
    modes = MODES + tuple(f"r^{k:g}" for k in a.powers)
    cells = [(0.0, "clean")] + [(r, t) for t in a.types for r in a.rhos]
    print(f"run {cfg.run_name}, task {a.task}, seeds {cfg.eval.seeds}\n", flush=True)

    models = {}  # (mode or "baseline", seed) -> model; every cell is built once and scored by all of them
    for seed in cfg.eval.seeds:
        c = with_seed(cfg, seed, a.task)
        for kind in ("novel", "baseline"):
            m = build_model(c, reader.meta, kind, a.task)
            ckpt = best_or_last(run_dir(c, kind, seed, f"finetune_{a.task}"))
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
            m = m.to(device).eval()
            if kind == "baseline":
                models["baseline", seed] = m
            else:
                m.reliability = override = ROverride(m.reliability, cfg.model.eps)
                models.update({(mode, seed): ModeView(m, override, mode) for mode in modes})

    preds: dict[tuple, np.ndarray] = {}  # (cell, model/mode, seed) -> prob [N, k]
    ref: dict[tuple, tuple] = {}  # cell -> (y, groups, sample ids)
    for rho, typ in cells:
        ds = cell_dataset(cfg, reader, a.task, "noise", {"rho": rho, "type": "mixed" if typ == "clean" else typ})
        dl = DataLoader(ds, batch_size=cfg.eval.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
        y, probs, g, s = predict_many(models, dl, device)
        ref[rho, typ] = (y, g, s)
        preds.update({((rho, typ), k, seed): p for (k, seed), p in probs.items()})
        print(f"{typ} rho={rho} done", flush=True)

    seeds = cfg.eval.seeds
    rows, per_seed = [], []
    for cell in cells:
        y, g, _ = ref[cell]
        row = {"type": cell[1], "rho": cell[0]}
        for k in modes + ("baseline",):
            au = [task_metrics(y, preds[cell, k, s], labels)["auroc"] for s in seeds]
            row[k] = f"{np.mean(au):.3f} ± {np.std(au, ddof=1) if len(au) > 1 else 0:.3f}"
            per_seed += [{"type": cell[1], "rho": cell[0], "seed": s, "r": k, "auroc": v} for s, v in zip(seeds, au)]
        for a_, b_ in (("learned", "ones"), ("oracle", "learned")) + tuple((m, "learned") for m in modes[3:]):
            d = paired_bootstrap_delta(y, np.stack([preds[cell, a_, s] for s in seeds]),
                                       np.stack([preds[cell, b_, s] for s in seeds]), g, n_boot)
            row[f"{a_} − {b_}"] = f"{d['delta']:+.3f} [{d.get('delta_lo', np.nan):+.3f}, {d.get('delta_hi', np.nan):+.3f}]"
        rows.append(row)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nAUROC (mean ± std over seeds) of the novel model with r = learned / ones (no bias) / oracle, and the "
          "baseline.\nlearned − ones > 0: the bias helps. oracle − learned > 0: better detection would help more.\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nper seed AUROC:")
    print(pd.DataFrame(per_seed).pivot_table(index=["type", "rho"], columns=["r", "seed"], values="auroc").round(3)
          .to_string())


if __name__ == "__main__":
    main()
