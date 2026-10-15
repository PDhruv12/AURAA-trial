"""Why does the novel model degrade under noise? Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/diagnose_noise.py --config configs/base.yaml configs/exp/vitaldb.yaml --task hypo10

For one task, every seed, both models (fine-tuned best checkpoints) and the novel model's pretrained encoder,
on a fixed random sample of test windows that have a waveform:

  1. prediction shift: mean predicted risk on clean vs noisy windows, split by label, with the corruption put
     on ONE channel at a time (ECG / PPG / ABP) or all, per noise type. A large rise on negatives when ABP is
     corrupted = "corruption read as hypotension" (false alarms).
  2. latent invariance (novel): relative change of Z_wearable, ||Z(noisy) - Z(clean)|| / ||Z(clean)||, for the
     PRETRAINED vs the FINE-TUNED encoder. Pretraining's consistency loss makes it small; if fine-tuning
     undoes that, the fine-tuned number is much larger.
  3. reliability (novel): mean r on clean vs corrupted tokens and AUROC of (1 - r) for finding them, per
     channel and noise type.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from auraa.config import load_config
from auraa.data import open_source
from auraa.data.dataset import WindowDataset, collate
from auraa.data.noise import NoiseSpec
from auraa.metrics import to_device
from auraa.models import build_model
from auraa.train import best_or_last, run_dir, with_seed
from auraa.utils import resolve_device


def load(cfg, reader, kind, seed, task, stage):
    c = with_seed(cfg, seed, task if stage != "pretrain" else "")
    path = best_or_last(run_dir(c, kind, seed, stage))
    m = build_model(c, reader.meta, kind, task if stage != "pretrain" else None)
    if stage == "pretrain":
        m.attach_decoders()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return m.eval()


def batches(cfg, reader, task, idx, noise=None, channel=None, bs=64):
    """Collated batches of the sampled windows; with ``channel`` set, only that channel keeps the corruption."""
    clean = WindowDataset(reader, "test", cfg.data, task=task, subset="has_wave")
    noisy = WindowDataset(reader, "test", cfg.data, task=task, subset="has_wave", noise=noise) if noise else None
    chans = list(reader.meta["channels"])
    for s in range(0, len(idx), bs):
        items = []
        for i in idx[s:s + bs]:
            a = clean[i]
            if noisy is not None:
                b = noisy[i]
                if channel is not None:  # keep the corruption on one channel only
                    c = chans.index(channel)
                    keep = np.zeros(len(chans), bool)
                    keep[c] = True
                    b["wave"] = np.where(keep[:, None], b["wave"], a["wave"])
                    b["corrupt_mask"] = b["corrupt_mask"] & keep[:, None]
                a = b
            items.append(a)
        yield collate(items)


@torch.no_grad()
def run(model, it, device, latents=False):
    probs, ys, zs, rs, ms, vs = [], [], [], [], [], []
    for b in it:
        b = to_device(b, device)
        if latents:
            wb = model.wearable_branch(b, "wave")
            zs.append(wb["z"].float().cpu())
            rs.append(wb["r"].float().cpu())
            vs.append(wb["tok_valid"].cpu())
            ms.append(b["corrupt_mask"].reshape(wb["r"].shape).cpu())
        if not latents or "y" in b:
            logits, _ = model(b)
            probs.append(torch.sigmoid(logits.float())[:, 0].cpu())
            ys.append(b["y"][:, 0].cpu())
    out = {}
    if probs:
        out["p"], out["y"] = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    if zs:
        out["z"], out["r"], out["valid"], out["mask"] = torch.cat(zs), torch.cat(rs), torch.cat(vs), torch.cat(ms)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=1024, help="test windows sampled")
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--types", nargs="*", default=["flatline", "drift", "motion"], help="e.g. add step wander")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    ds = WindowDataset(reader, "test", cfg.data, task=a.task, subset="has_wave")
    idx = np.sort(np.random.default_rng(0).choice(len(ds), min(a.n, len(ds)), replace=False))
    chans = list(reader.meta["channels"])
    pd.set_option("display.width", 200)
    print(f"task {a.task}: {len(idx)} test windows, rho={a.rho}, seeds {cfg.eval.seeds}\n")

    shift, inv, rel = [], [], []
    for seed in cfg.eval.seeds:
        models = {k: load(cfg, reader, k, seed, a.task, f"finetune_{a.task}").to(device) for k in ("novel", "baseline")}
        pre = load(cfg, reader, "novel", seed, a.task, "pretrain").to(device)
        base = {k: run(m, batches(cfg, reader, a.task, idx), device, latents=(k == "novel")) for k, m in models.items()}
        z_pre_clean = run(pre, batches(cfg, reader, a.task, idx), device, latents=True)["z"]
        for kind_noise in a.types:
            spec = NoiseSpec(a.rho, kind_noise, cfg.eval.noise_seed)
            for ch in chans + [None]:
                for k, m in models.items():
                    o = run(m, batches(cfg, reader, a.task, idx, spec, ch), device, latents=(k == "novel" and ch is None))
                    c0 = base[k]
                    for lab in (0, 1):
                        sel = c0["y"] == lab
                        shift.append({"seed": seed, "noise": kind_noise, "corrupted": ch or "all", "model": k,
                                      "label": lab, "clean_p": c0["p"][sel].mean(), "noisy_p": o["p"][sel].mean()})
                    if k == "novel" and ch is None:
                        dz = (o["z"] - c0["z"]).flatten(1).norm(dim=1) / c0["z"].flatten(1).norm(dim=1)
                        zp = run(pre, batches(cfg, reader, a.task, idx, spec), device, latents=True)["z"]
                        dzp = (zp - z_pre_clean).flatten(1).norm(dim=1) / z_pre_clean.flatten(1).norm(dim=1)
                        inv.append({"seed": seed, "noise": kind_noise, "pretrained": dzp.mean().item(),
                                    "fine_tuned": dz.mean().item()})
                        r, msk, v = o["r"], o["mask"], o["valid"]
                        P = r.shape[1] // len(chans)
                        for ci, cn in enumerate(chans):
                            sl = slice(ci * P, (ci + 1) * P)
                            rr, mm = r[:, sl][v[:, sl]].numpy(), msk[:, sl][v[:, sl]].numpy().astype(bool)
                            row = {"seed": seed, "noise": kind_noise, "channel": cn,
                                   "r_clean": float(rr[~mm].mean()) if (~mm).any() else np.nan,
                                   "r_corrupt": float(rr[mm].mean()) if mm.any() else np.nan,
                                   "detect_auroc": roc_auc_score(mm, 1 - rr) if 0 < mm.sum() < len(mm) else np.nan}
                            rel.append(row)
        print(f"seed {seed} done", flush=True)

    S = pd.DataFrame(shift)
    S["delta_p"] = S.noisy_p - S.clean_p
    print("\n1) PREDICTED RISK: mean over seeds of (noisy - clean) predicted probability")
    print("   label 0 = no hypotension coming (a rise = false alarms); label 1 = hypotension coming")
    print(S.pivot_table(index=["noise", "corrupted"], columns=["model", "label"], values="delta_p").round(3))
    print("\n   clean mean predicted risk:", S[S.noise == a.types[0]].groupby(["model", "label"]).clean_p.mean().round(3).to_dict())
    print("\n2) LATENT CHANGE ||Z(noisy)-Z(clean)|| / ||Z(clean)|| for the novel wearable latents (mean over seeds)")
    print(pd.DataFrame(inv).groupby("noise")[["pretrained", "fine_tuned"]].mean().round(3))
    print("\n3) RELIABILITY r per channel (novel; mean over seeds)")
    print(pd.DataFrame(rel).groupby(["noise", "channel"])[["r_clean", "r_corrupt", "detect_auroc"]].mean().round(3))
    print("\n   per seed (all channels):")
    print(pd.DataFrame(rel).groupby(["seed", "noise"])[["r_clean", "r_corrupt", "detect_auroc"]].mean().round(3))


if __name__ == "__main__":
    main()
