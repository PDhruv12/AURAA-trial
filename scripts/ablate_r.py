"""Does the ln r bias help? Re-scores the NOVEL fine-tuned checkpoints with r replaced. Eval only, no retraining.
Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/ablate_r.py --config configs/base.yaml configs/exp/vitaldb.yaml \\
        configs/exp/vitaldb_fix_arm2.yaml --task hypo10

r modes (the rest of the model is unchanged):
  learned  r from the reliability predictor (what the model normally does)
  ones     r = 1 everywhere: ln r = 0, i.e. the robust pass without the reliability bias
  oracle   r = eps on the injected-corrupted tokens, 1 elsewhere: a perfect detector, so the most the bias can buy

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
from auraa.metrics import paired_bootstrap_delta, task_metrics, to_device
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
        return r


@torch.no_grad()
def score(model, dl, device, override=None):
    ys, ps, gs, ss = [], [], [], []
    for b in dl:
        b = to_device(b, device)
        if override is not None:
            override.mask = b["corrupt_mask"].reshape(b["corrupt_mask"].shape[0], -1)
        logits, _ = model(b)
        ys.append(b["y"].float().cpu().numpy())
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        gs.append(b["subject_id"].cpu().numpy())
        ss.append(b["sample_idx"].cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs), np.concatenate(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--rhos", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--types", nargs="*", default=["flatline", "drift", "motion", "mixed"])
    ap.add_argument("--n-boot", type=int, default=0, help="0 = eval.n_boot")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    labels = reader.meta["tasks"][a.task]
    n_boot = a.n_boot or cfg.eval.n_boot
    cells = [(0.0, "clean")] + [(r, t) for t in a.types for r in a.rhos]
    print(f"run {cfg.run_name}, task {a.task}, seeds {cfg.eval.seeds}\n", flush=True)

    preds: dict[tuple, np.ndarray] = {}  # (cell, model/mode, seed) -> prob [N, k]
    ref: dict[tuple, tuple] = {}  # cell -> (y, groups, sample ids)
    for seed in cfg.eval.seeds:
        c = with_seed(cfg, seed, a.task)
        models = {}
        for kind in ("novel", "baseline"):
            m = build_model(c, reader.meta, kind, a.task)
            ckpt = best_or_last(run_dir(c, kind, seed, f"finetune_{a.task}"))
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
            models[kind] = m.to(device).eval()
        override = ROverride(models["novel"].reliability, cfg.model.eps)
        models["novel"].reliability = override
        for rho, typ in cells:
            ds = cell_dataset(c, reader, a.task, "noise", {"rho": rho, "type": "mixed" if typ == "clean" else typ})
            dl = DataLoader(ds, batch_size=cfg.eval.batch_size, collate_fn=collate, num_workers=cfg.train.num_workers)
            for mode in MODES:
                override.mode = mode
                y, p, g, s = score(models["novel"], dl, device, override)
                preds[(rho, typ), mode, seed] = p
                ref.setdefault((rho, typ), (y, g, s))
            y, p, g, s = score(models["baseline"], dl, device)
            assert np.array_equal(s, ref[(rho, typ)][2]), "models scored on different samples"
            preds[(rho, typ), "baseline", seed] = p
        print(f"seed {seed} done", flush=True)

    seeds = cfg.eval.seeds
    rows, per_seed = [], []
    for cell in cells:
        y, g, _ = ref[cell]
        row = {"type": cell[1], "rho": cell[0]}
        for k in MODES + ("baseline",):
            au = [task_metrics(y, preds[cell, k, s], labels)["auroc"] for s in seeds]
            row[k] = f"{np.mean(au):.3f} ± {np.std(au, ddof=1) if len(au) > 1 else 0:.3f}"
            per_seed += [{"type": cell[1], "rho": cell[0], "seed": s, "r": k, "auroc": v} for s, v in zip(seeds, au)]
        for a_, b_ in (("learned", "ones"), ("oracle", "learned")):
            d = paired_bootstrap_delta(y, np.stack([preds[cell, a_, s] for s in seeds]),
                                       np.stack([preds[cell, b_, s] for s in seeds]), g, n_boot)
            row[f"{a_} − {b_}"] = f"{d['delta']:+.3f} [{d.get('delta_lo', np.nan):+.3f}, {d.get('delta_hi', np.nan):+.3f}]"
        rows.append(row)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"\nAUROC (mean ± std over seeds) of the novel model with r = learned / ones (no bias) / oracle, and the "
          f"baseline.\nlearned − ones > 0: the bias helps. oracle − learned > 0: better detection would help more.\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nper seed AUROC:")
    print(pd.DataFrame(per_seed).pivot_table(index=["type", "rho"], columns=["r", "seed"], values="auroc").round(3)
          .to_string())


if __name__ == "__main__":
    main()
