"""Does r miss drift / motion only when the corruption is small, or also when it is large? Eval only.
Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/r_severity.py --config configs/base.yaml configs/exp/vitaldb.yaml \\
        configs/exp/vitaldb_fix_arm2.yaml --task hypo10

For a fixed random sample of test windows, every seed's NOVEL fine-tuned model, noise types drift and motion at
one rho: each injected-corrupted token gets a severity measured on the normalised signal (what the model sees):

  offset  |mean(noisy - clean)| over the patch: the level shift (drift's main effect)
  rms     sqrt(mean((noisy - clean)^2)): the total change

Tokens are binned by severity quintile (per noise type and channel). Per bin: mean r and the share of tokens
with r < 0.1 (i.e. ln r < -2.3, effectively masked). If r stays high in the TOP bins, the predictor is blind to
large corruption of that kind; if only the bottom bins have high r, it mostly trusts near-clean patches.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from auraa.config import load_config
from auraa.data import open_source
from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import NoiseSpec
from auraa.metrics import to_device
from auraa.models import build_model
from auraa.train import best_or_last, run_dir, with_seed
from auraa.utils import resolve_device


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=1024, help="test windows sampled")
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--types", nargs="*", default=["drift", "motion"])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    chans = list(reader.meta["channels"])
    clean = WindowDataset(reader, "test", cfg.data, task=a.task, subset="has_wave")
    idx = np.sort(np.random.default_rng(0).choice(len(clean), min(a.n, len(clean)), replace=False))
    print(f"run {cfg.run_name}, task {a.task}: {len(idx)} test windows, rho={a.rho}, seeds {cfg.eval.seeds}\n")

    rows = []
    for seed in cfg.eval.seeds:
        c = with_seed(cfg, seed, a.task)
        m = build_model(c, reader.meta, "novel", a.task)
        ckpt = best_or_last(run_dir(c, "novel", seed, f"finetune_{a.task}"))
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
        m = m.to(device).eval()
        L = cfg.data.patch_len
        for typ in a.types:
            noisy = WindowDataset(reader, "test", cfg.data, task=a.task, subset="has_wave",
                                  noise=NoiseSpec(a.rho, typ, cfg.eval.noise_seed))
            for s in range(0, len(idx), cfg.eval.batch_size):
                ids = idx[s:s + cfg.eval.batch_size]
                bc, bn = collate([clean[i] for i in ids]), collate([noisy[i] for i in ids])
                r = m.wearable_branch(to_device(bn, device), "wave")["r"].float().cpu()  # [B, C*P]
                B, C, P = bn["corrupt_mask"].shape
                d = (bn["wave"] - bc["wave"]).reshape(B, C, P, L)
                offset, rms = d.mean(-1).abs(), d.pow(2).mean(-1).sqrt()
                msk = bn["corrupt_mask"]
                r = r.reshape(B, C, P)
                ch = torch.arange(C)[None, :, None].expand(B, C, P)
                rows.append(pd.DataFrame({"seed": seed, "noise": typ, "channel": [chans[i] for i in ch[msk].tolist()],
                                          "offset": offset[msk].numpy(), "rms": rms[msk].numpy(),
                                          "r": r[msk].numpy()}))
        print(f"seed {seed} done", flush=True)

    D = pd.concat(rows, ignore_index=True)
    pd.set_option("display.width", 200)
    for sev in ("offset", "rms"):
        D["bin"] = D.groupby(["noise", "channel"])[sev].transform(
            lambda x: pd.qcut(x.rank(method="first"), 5, labels=["q1 (smallest)", "q2", "q3", "q4", "q5 (largest)"]))
        g = D.groupby(["noise", "channel", "bin"], observed=True)
        out = pd.DataFrame({f"{sev} (median)": g[sev].median(), "mean r": g["r"].mean(),
                            "share r<0.1": g["r"].apply(lambda x: (x < 0.1).mean()), "n": g["r"].size()})
        print(f"\nr by {sev.upper()} quintile of the injected corruption (normalised units; mean over seeds pooled)")
        print(out.round(3).to_string())
    print("\nper seed, mean r on corrupted tokens by channel:")
    print(D.pivot_table(index=["noise", "channel"], columns="seed", values="r").round(3).to_string())


if __name__ == "__main__":
    main()
