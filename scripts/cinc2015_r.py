"""Test B: does the learned r recognise REAL artifacts in ICU monitor data? Zero-shot, eval only, no labels used for
training. Prints AGGREGATE numbers only.

    uv run python scripts/cinc2015_r.py --config configs/base.yaml configs/exp/vitaldb.yaml --task hypo10

Data: PhysioNet/CinC Challenge 2015 "Reducing false arrhythmia alarms in the ICU" (open access), training set: 750
bedside-monitor records, 250 Hz, ECG leads + PLETH and/or ABP, the alarm fires at 5:00. Experts labelled each alarm true
or false; false alarms are mostly caused by artifacts / signal loss. We take the 5 min before the alarm (exactly our
window), map ECG <- lead II (else the first ECG lead), PPG <- PLETH, ABP <- ABP (missing channels = invalid tokens),
resample to the store's rate and normalise (--norm record: robust per-record scale, the store's definition, because
PLETH units differ between devices; --norm vitaldb: VitalDB's train statistics). Only the waveform branch is run.

Reported: does a window's trust (mean r over its valid tokens, over the whole 5 min or the last --last-s seconds before
the alarm) separate FALSE from TRUE alarms (AUROC of 1 - mean r; 0.5 = no separation), next to the rule-based SQI
(share of flagged patches) as a reference. Caveat: true alarms (VT, VF, asystole) are abnormal signals too, so a perfect
artifact detector need not reach AUROC 1 here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from real_artifacts import sqi_flags
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score

from auraa.config import load_config
from auraa.data import open_source
from auraa.models import build_model
from auraa.train import best_or_last, run_dir, with_seed
from auraa.utils import resolve_device

ECG_LEADS = ("II", "I", "III", "V", "aVR", "aVL", "aVF", "MCL")
SOURCE = {"ECG": ECG_LEADS, "PPG": ("PLETH",), "ABP": ("ABP",)}


def load_record(path: Path, chans: list[str], fs: float, window_s: float, alarm_s: float = 300.0):
    """-> (wave [C, T] at fs in physical units, NaN = missing; meta dict). The window ends at the alarm."""
    import wfdb

    rec = wfdb.rdrecord(str(path))
    i0, i1 = int(round((alarm_s - window_s) * rec.fs)), int(round(alarm_s * rec.fs))
    up, down = int(round(fs)), int(round(rec.fs))
    g = np.gcd(up, down)
    T = int(round(window_s * fs))
    out = np.full((len(chans), T), np.nan, np.float32)
    for ci, ch in enumerate(chans):
        name = next((n for n in SOURCE[ch] if n in rec.sig_name), None)
        if name is None:
            continue
        x = rec.p_signal[i0:i1, rec.sig_name.index(name)].astype(np.float64)
        miss = np.isnan(x)
        y = resample_poly(np.nan_to_num(x), up // g, down // g)[:T]
        m = resample_poly(miss.astype(float), up // g, down // g)[:T] > 0.5
        y[m] = np.nan
        out[ci, : len(y)] = y
    alarm, label = rec.comments[0], rec.comments[1]
    return out, {"record": path.name, "alarm": alarm, "false": label.lower().startswith("false")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="*", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", required=True, help="whose fine-tuned novel checkpoints to use (r is frozen after pre-training)")
    ap.add_argument("--data", default="../dataset_private/external/challenge-2015")
    ap.add_argument("--norm", choices=["record", "vitaldb"], default="record")
    ap.add_argument("--last-s", type=float, default=20.0)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    chans = list(reader.meta["channels"])
    dc = cfg.data
    P, L = dc.n_patches, dc.patch_len
    last = max(1, int(round(a.last_s / dc.patch_s)))

    waves, meta = [], []
    for hea in sorted(Path(a.data).glob("*.hea")):
        w, m = load_record(hea.with_suffix(""), chans, dc.sample_rate, dc.window_s)
        waves.append(w)
        meta.append(m)
    W = np.stack(waves)  # [N, C, T]
    valid = np.isnan(W[..., : P * L]).reshape(len(W), len(chans), P, L).mean(-1) < 0.5
    if a.norm == "vitaldb":
        mean = np.asarray(reader.meta["wave_mean"], np.float32)[None, :, None]
        std = np.asarray(reader.meta["wave_std"], np.float32)[None, :, None]
    else:
        p1, mean, p99 = np.nanpercentile(W, [1, 50, 99], axis=2, keepdims=True)
        std = np.maximum((p99 - p1) / 4.6527, 1e-6)
    Z = np.nan_to_num(np.clip((W - mean) / std, -dc.wave_clip, dc.wave_clip), nan=0.0).astype(np.float32)
    M = pd.DataFrame(meta)
    print(f"run {cfg.run_name}, task {a.task}, seeds {cfg.eval.seeds}; {len(M)} records "
          f"({int(M['false'].sum())} false alarms), norm={a.norm}, last {a.last_s:g} s = {last} patches")
    print("channel present in:", {c: f"{valid[:, i].any(-1).mean():.0%}" for i, c in enumerate(chans)}, "\n", flush=True)

    feats = {}
    batch = {"wave": torch.from_numpy(Z), "wave_valid": torch.from_numpy(valid)}
    f = sqi_flags(batch, L, dc.wave_clip, 0.05, 4.0)
    flag = (f["flat"] | f["clipped"] | f["level"]).numpy()
    nv = np.maximum(valid.sum((1, 2)), 1)
    feats["SQI share flagged (5 min)"] = flag.sum((1, 2)) / nv
    feats[f"SQI share flagged (last {a.last_s:g} s)"] = flag[..., -last:].sum((1, 2)) / np.maximum(
        valid[..., -last:].sum((1, 2)), 1)

    R = []
    with torch.no_grad():
        for seed in cfg.eval.seeds:
            c = with_seed(cfg, seed, a.task)
            m = build_model(c, reader.meta, "novel", a.task)
            m.load_state_dict(torch.load(best_or_last(run_dir(c, "novel", seed, f"finetune_{a.task}")),
                                         map_location="cpu", weights_only=False)["model"])
            m = m.to(device).eval()
            rs = []
            for s in range(0, len(Z), cfg.eval.batch_size):
                b = {k: v[s:s + cfg.eval.batch_size].to(device) for k, v in batch.items()}
                rs.append(m.wearable_branch(b, "wave")["r"].float().cpu().numpy())
            R.append(np.concatenate(rs).reshape(len(Z), len(chans), P))
    R = np.stack(R)  # [S, N, C, P]

    def mean_r(r, sel):  # mean r over the selected valid tokens of each record (NaN if none)
        num, den = (r * sel).sum((-2, -1)), sel.sum((-2, -1))
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    tail = np.zeros_like(valid)
    tail[..., -last:] = True
    rows = []
    for name, sel in (("5 min", valid), (f"last {a.last_s:g} s", valid & tail)):
        for ci, ch in [(None, "all channels")] + list(enumerate(chans)):
            s = sel if ci is None else sel & (np.arange(len(chans)) == ci)[None, :, None]
            per_seed = [mean_r(R[k], s) for k in range(len(R))]
            ok = ~np.isnan(per_seed[0])
            y = M["false"].to_numpy()[ok]
            au = [roc_auc_score(y, 1 - p[ok]) for p in per_seed] if 0 < y.sum() < len(y) else [np.nan]
            ens = np.mean(per_seed, 0)[ok]
            rows.append({"window": name, "channel": ch, "records": int(ok.sum()), "false alarms": int(y.sum()),
                         "mean r (true)": ens[~y].mean(), "mean r (false)": ens[y].mean(),
                         "AUROC false vs true": f"{np.mean(au):.3f} ± {np.std(au):.3f}"})
    for k, v in feats.items():
        y = M["false"].to_numpy()
        rows.append({"window": k, "channel": "rule-based SQI", "records": len(y), "false alarms": int(y.sum()),
                     "AUROC false vs true": f"{roc_auc_score(y, v):.3f}"})
    pd.set_option("display.width", 250)
    print("Does low trust (1 - mean r) flag FALSE alarms? (r: novel model, ± = over seeds; mean r columns: seed average)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nper alarm type (5 min, all channels, seed-averaged r):")
    M["mean r"] = np.nanmean(np.stack([mean_r(R[k], valid) for k in range(len(R))]), 0)
    rows = []
    for alarm, d in M.groupby("alarm"):
        y = d["false"].to_numpy()
        rows.append({"alarm": alarm, "records": len(d), "false share": y.mean(),
                     "mean r (true)": d.loc[~d["false"], "mean r"].mean(),
                     "mean r (false)": d.loc[d["false"], "mean r"].mean(),
                     "AUROC": roc_auc_score(y, 1 - d["mean r"]) if 0 < y.sum() < len(y) else np.nan})
    out = pd.DataFrame(rows).set_index("alarm")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
