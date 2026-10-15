"""Prediction loop and metrics: macro AUROC/AUPRC over a task's labels, patient-level bootstrap CIs, and the
paired novel-vs-baseline bootstrap of the AUROC difference.

AUROC/AUPRC are computed column-wise with numpy (same definitions as sklearn's ``roc_auc_score`` and
``average_precision_score``, ties included) because the bootstraps call them thousands of times.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata


def _auroc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-column AUROC = Mann-Whitney U with average ranks for ties. NaN where a column has one class."""
    pos = y.sum(0)
    neg = len(y) - pos
    r = rankdata(p, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = ((r * y).sum(0) - pos * (pos + 1) / 2) / (pos * neg)
    return np.where((pos > 0) & (neg > 0), a, np.nan)


def _auprc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-column average precision: sum over distinct thresholds of (R_n - R_{n-1}) * P_n. NaN for one class."""
    out = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        npos = y[:, j].sum()
        if npos == 0 or npos == len(y):
            continue
        o = np.argsort(-p[:, j], kind="mergesort")
        s, t = p[o, j], y[o, j]
        last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each tied-score group
        tp = np.cumsum(t)[last]
        out[j] = np.sum(np.diff(np.r_[0.0, tp / npos]) * (tp / (last + 1)))
    return out


def _nanmean(v: np.ndarray) -> float:
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")


def task_metrics(y: np.ndarray, p: np.ndarray, names: list[str] | None = None) -> dict[str, float]:
    """y, p: [N, n_labels]. Macro AUROC/AUPRC over labels (+ per label when there are several)."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    aur, aup = _auroc(y, p), _auprc(y, p)
    out = {}
    if y.shape[1] > 1 and names:
        for j, name in enumerate(names):
            out[f"auroc_{name}"], out[f"auprc_{name}"] = float(aur[j]), float(aup[j])
    out["auroc"], out["auprc"] = _nanmean(aur), _nanmean(aup)
    return out


def _patient_resamples(groups: np.ndarray, n_boot: int, seed: int):
    """Yield ``n_boot`` sample-index arrays, each drawing PATIENTS with replacement (all their samples)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])


def bootstrap_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """95% CI of macro AUROC/AUPRC, resampling PATIENTS (samples of one patient are correlated)."""
    if n_boot <= 0 or len(y) == 0:
        return {}
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    stats = {"auroc": [], "auprc": []}
    for idx in _patient_resamples(groups, n_boot, seed):
        stats["auroc"].append(_nanmean(_auroc(y[idx], p[idx])))
        stats["auprc"].append(_nanmean(_auprc(y[idx], p[idx])))
    out = {}
    for k, v in stats.items():
        v = np.asarray(v)
        v = v[~np.isnan(v)]
        if len(v):
            out[f"{k}_lo"], out[f"{k}_hi"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return out


def paired_bootstrap_delta(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, groups: np.ndarray, n_boot: int,
                           seed: int = 0) -> dict:
    """Paired patient-level bootstrap of macro-AUROC(a) - macro-AUROC(b).

    ``y`` [N, k] and ``groups`` [N] are shared; ``pa``/``pb`` [S, N, k] are the two models' probabilities for
    S training seeds on the SAME samples. Each resample draws patients once and scores every seed of both
    models on it, so the CI is for the seed-averaged difference under patient sampling variability (training
    -seed variability is reported separately as ``delta_seed_std``). ``p_le0`` = share of resamples with a
    difference <= 0, a one-sided bootstrap p-value for "a beats b".
    """
    y, pa, pb = np.asarray(y, np.float64), np.asarray(pa, np.float64), np.asarray(pb, np.float64)
    S = len(pa)

    def delta(idx):
        return [_nanmean(_auroc(y[idx], pa[s][idx])) - _nanmean(_auroc(y[idx], pb[s][idx])) for s in range(S)]

    full = np.asarray(delta(slice(None)))
    out = {"delta": float(np.mean(full)), "delta_seed_std": float(np.std(full, ddof=1)) if S > 1 else float("nan"),
           "n_seeds": S, "n": len(y), "n_subjects": len(np.unique(groups))}
    if n_boot <= 0 or len(y) == 0:
        return out
    d = np.asarray([np.mean(delta(idx)) for idx in _patient_resamples(groups, n_boot, seed)])
    d = d[~np.isnan(d)]
    if len(d):
        out.update(delta_lo=float(np.percentile(d, 2.5)), delta_hi=float(np.percentile(d, 97.5)),
                   p_le0=float(np.mean(d <= 0)), n_boot=len(d))
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control over all tests given; NaN ignored)."""
    p = np.asarray(p, np.float64)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok):
        o = ok[np.argsort(p[ok], kind="stable")]
        adj = np.maximum.accumulate((len(o) - np.arange(len(o))) * p[o])
        out[o] = np.minimum(adj, 1.0)
    return out


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def predict(model, loader, device, hook=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (labels [N, k], probabilities [N, k], subject ids [N], sample ids [N]).

    ``hook(batch, enc)`` collects extras.
    """
    y, probs, g, s = predict_many({0: model}, loader, device, {0: hook})
    return y, probs[0], g, s


@torch.no_grad()
def predict_many(models: dict, loader, device, hooks: dict | None = None):
    """Several models on the SAME batches (the data is loaded once). Returns (labels [N, k],
    {key: probabilities [N, k]}, subject ids [N], sample ids [N]); ``hooks[key](batch, enc)`` collects extras."""
    hooks = hooks or {}
    for m in models.values():
        m.eval()
    ys, gs, ss, ps = [], [], [], {k: [] for k in models}
    for batch in loader:
        batch = to_device(batch, device)
        ys.append(batch["y"].float().cpu().numpy())
        gs.append(batch["subject_id"].cpu().numpy())
        ss.append(batch["sample_idx"].cpu().numpy())
        for k, m in models.items():
            hook = hooks.get(k)
            logits, enc = m(batch, need_weights=bool(hook is not None and hook.need_weights))
            ps[k].append(torch.sigmoid(logits.float()).cpu().numpy())
            if hook is not None:
                hook(batch, enc)
    if not ys:
        return np.zeros((0, 0)), {k: np.zeros((0, 0)) for k in models}, np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(ys), {k: np.concatenate(v) for k, v in ps.items()}, np.concatenate(gs), np.concatenate(ss)
