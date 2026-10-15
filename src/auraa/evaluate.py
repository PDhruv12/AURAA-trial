"""Comparative evaluation (spec section 5): experiment cells, metrics, diagnostics, result cache.

For every (task, seed, model) the trained fine-tune checkpoint is run on the TEST split under each
experiment cell:

  clean        no perturbation, per modality subset (all / paired / ehr_only / wave_only)
  noise        corrupted fraction rho of waveform tokens, per noise type        (samples with waveform)
  channel      waveform channels removed                                        (samples with waveform)
  gap          long-gap stress: EHR events from the last h hours hidden         (all samples)
  attention    token-drowning analysis: attention mass flowing to EHR           (paired samples)
  reliability  novel only: does r_i flag the injected corruption?               (samples with waveform)

Hypotension tasks also get a no-model reference row in ``clean``: ``current_map`` (score = -current MAP).

Metrics are AUROC / AUPRC (macro over labels for multi-label tasks) with patient-level bootstrap
95% CIs. Each cell's result is cached as one JSON keyed by (cell, seed, checkpoint SHA256, eval
config), so re-running skips finished cells and a retrained checkpoint invalidates its old ones. The
cell's per-sample predictions are stored next to it (.npz).

Paired comparison: for every cell both models were scored on, a paired patient-level bootstrap of
macro-AUROC(novel) - macro-AUROC(baseline) over all seeds (cached under ``_paired/``).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .config import Config, without_paths
from .data import open_source, task_names
from .data.dataset import WindowDataset, collate
from .data.noise import NoiseSpec
from .metrics import bootstrap_ci, paired_bootstrap_delta, predict_many, task_metrics
from .models import build_model
from .models.baseline import BaselineModel
from .models.novel import NovelModel
from .train import KINDS, best_or_last, check_done_run, run_dir, run_is_complete, with_seed
from .utils import atomic_json_dump, atomic_npz_save, file_sha256, resolve_device

PAIRED_DIR = "_paired"


# ------------------------------------------------------------------------------------------- diagnostics
class AttentionCollector:
    """Token drowning: attention mass flowing to EHR-derived tokens/latents vs their share of the sequence.

    The raw mass is not comparable across models: the baseline attends over raw EHR tokens (share varies with
    M), the novel model over its clinical latents (share fixed at k_clinical / (k_wearable + k_clinical) by
    design). ``ehr_mass_ratio_*`` = mass / share per sample is: 1 = uniform attention, < 1 = EHR drowned out.
    """

    def __init__(self, model, max_batches: int):
        self.model, self.max_batches, self.n = model, max_batches, 0
        self.acc: dict[str, list[float]] = {}

    @property
    def need_weights(self) -> bool:
        return self.n < self.max_batches

    def _add(self, k, v):
        self.acc.setdefault(k, []).append(float(v))

    def __call__(self, batch, enc):
        if not self.need_weights:
            return
        self.n += 1
        # per sample: share [B] of the sequence that is EHR-derived, mass [B] per layer flowing to it
        if isinstance(self.model, BaselineModel):  # EHR tokens are the tail of the sequence
            nw, valid = enc.aux["n_wave_tokens"], enc.valid
            q = valid.float()[:, None, :]  # [B,1,N]: average over valid queries
            share = valid[:, nw:].sum(1) / valid.sum(1).clamp(min=1)
            masses = [((w[..., nw:].sum(-1) * q).sum(-1) / q.sum(-1).clamp(min=1)).mean(1)
                      for w in enc.aux["attn_layers"]]
        else:  # novel: clinical latents are the tail of Z_global
            nw, nz = enc.aux["n_wearable"], enc.z.shape[1]
            share = enc.z.new_full((enc.z.shape[0],), (nz - nw) / nz)
            masses = [w[..., nw:].sum(-1).mean((1, 2)) for w in enc.aux["attn_fusion"]]
        has = share > 0
        self._add("token_share_ehr", share.mean())
        for li, m in enumerate(masses):
            self._add(f"ehr_mass_ratio_L{li}", (m[has] / share[has]).mean())
        mass = torch.stack(masses).mean(0)  # [B], mean over layers
        self._add("ehr_mass_mean", mass.mean())
        self._add("ehr_mass_ratio_mean", (mass[has] / share[has]).mean())

    def summary(self) -> dict[str, float]:
        return {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan") for k, v in self.acc.items()}


class ReliabilityCollector:
    """AUROC of (1 - r_i) for detecting the injected corrupted tokens; mean r on clean vs corrupt."""

    need_weights = False

    def __init__(self):
        self.r, self.m = [], []

    def __call__(self, batch, enc):
        valid = enc.aux["tok_valid"]
        self.r.append(enc.aux["r"][valid].float().cpu().numpy())
        self.m.append(batch["corrupt_mask"].reshape(valid.shape)[valid].cpu().numpy())

    def summary(self) -> dict[str, float]:
        r, m = np.concatenate(self.r), np.concatenate(self.m).astype(bool)
        return {"r_mean_clean": float(r[~m].mean()) if (~m).any() else float("nan"),
                "r_mean_corrupt": float(r[m].mean()) if m.any() else float("nan"),
                "r_detect_auroc": float(roc_auc_score(m, 1 - r)) if 0 < m.sum() < len(m) else float("nan")}


# ------------------------------------------------------------------------------------------- cache
class ResultCache:
    """One JSON per cell under ``root/<exp>/<model>/``; key = (exp, model, seed, params, ckpt sha, eval hash)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, exp, model, seed, params, ckpt_sha, eval_hash) -> Path:
        key = json.dumps({"exp": exp, "model": model, "seed": seed, "params": params, "ckpt": ckpt_sha,
                          "eval": eval_hash}, sort_keys=True, default=str)
        slug = re.sub(r"[^A-Za-z0-9_.+-]", "", "_".join(f"{k}-{v}" for k, v in sorted(params.items())))[:80]
        return self.root / exp / model / f"seed{seed}__{slug}__{hashlib.sha256(key.encode()).hexdigest()[:10]}.json"

    def get(self, *key) -> dict | None:
        p = self.path(*key)
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except json.JSONDecodeError:
            return None

    def pred_path(self, *key) -> Path:
        return self.path(*key).with_suffix(".npz")

    def put(self, exp, model, seed, params, ckpt_sha, eval_hash, metrics: dict, extra: dict,
            preds: dict[str, np.ndarray] | None = None) -> None:
        key = (exp, model, seed, params, ckpt_sha, eval_hash)
        if preds is not None:  # written first: a JSON on disk always has its predictions
            atomic_npz_save(self.pred_path(*key), **preds)
        rec = {"exp": exp, "model": model, "seed": seed, "params": params, "ckpt_sha": ckpt_sha,
               "eval_hash": eval_hash, "metrics": metrics, "created": time.time(), **extra}
        atomic_json_dump(rec, self.path(*key))

    def load_preds(self, *key) -> dict[str, np.ndarray] | None:
        p = self.pred_path(*key)
        if not p.exists():
            return None
        with np.load(p) as z:
            return {k: z[k] for k in z.files}

    def all_records(self) -> list[dict]:
        out = []
        for p in sorted(self.root.rglob("*.json")):
            if PAIRED_DIR in p.relative_to(self.root).parts[:-1]:
                continue  # paired comparisons live in their own cache
            try:
                out.append(json.loads(p.read_text()))
            except json.JSONDecodeError:
                continue
        return out


# ------------------------------------------------------------------------------------------- cells
def experiment_cells(cfg: Config) -> list[tuple[str, dict]]:
    ec = cfg.eval
    return ([("clean", {"subset": s}) for s in ec.subsets]
            + [("noise", {"rho": r, "type": t}) for t in ec.noise_types for r in ec.rhos]
            + [("channel", {"drop": list(d)}) for d in ec.channel_drops]
            + [("gap", {"hours": h}) for h in ec.gap_hours]
            + [("attention", {})]
            + [("reliability", {"rho": ec.reliability_rho, "type": t}) for t in ec.noise_types])


def cell_dataset(cfg: Config, reader, task: str, exp: str, params: dict) -> WindowDataset:
    kw = {"subset": "has_wave" if exp in ("noise", "channel", "reliability") else "all"}
    if exp == "clean":
        kw["subset"] = params["subset"]
    elif exp == "attention":
        kw["subset"] = "paired"
    if exp in ("noise", "reliability"):
        kw["noise"] = NoiseSpec(params["rho"], params["type"], cfg.eval.noise_seed)
    if exp == "channel":
        kw["drop_channels"] = params["drop"]
    if exp == "gap":
        kw["ehr_gap_h"] = params["hours"]
    return WindowDataset(reader, "test", cfg.data, task=task, **kw)


def eval_hash(cfg: Config, task: str) -> str:
    d = cfg.to_dict()
    # eval.batch_size matters: the attention cell analyses the first attn_batches * batch_size samples
    # every data setting that can change samples or labels counts; locations (paths) do not
    payload = {"data": without_paths(d["data"]), "task": task,
               "noise_seed": cfg.eval.noise_seed, "attn_batches": cfg.eval.attn_batches,
               "batch_size": cfg.eval.batch_size, "n_boot": cfg.eval.n_boot, "v": 4}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def cell_data_key(exp: str, params: dict) -> tuple:
    """What a cell's test data depends on. Cells with the same key see identical inputs (e.g. noise at rho 0,
    channel drop "none", gap 0 h, the reliability cells vs the noise cells at the same rho), so they are scored
    in one pass."""
    ds_subset = params["subset"] if exp == "clean" else "paired" if exp == "attention" else \
        "has_wave" if exp in ("noise", "channel", "reliability") else "all"
    noise = (params["rho"], params["type"]) if exp in ("noise", "reliability") and params["rho"] > 0 else None
    drop = tuple(sorted(params["drop"])) if exp == "channel" and params["drop"] else None
    gap = params["hours"] if exp == "gap" and params["hours"] else None
    return ds_subset, noise, drop, gap


def evaluate_all(cfg: Config, kinds=KINDS, overwrite: bool = False, force: bool = False) -> int:
    """Run every (task, seed, model, cell) not yet cached, then the paired novel-vs-baseline comparisons.

    Returns the number of newly computed cells. A checkpoint whose data/model config differs from ``cfg`` is
    refused unless ``force`` (it would otherwise be evaluated with the current, different hyper-parameters).

    Speed: each distinct test input (``cell_data_key``) is built ONCE and every checkpoint (all seeds, both
    models) is scored on the same batches. Per-cell bootstrap CIs are only computed with a single seed: with
    several seeds the report shows mean ± std (the paired comparison has its own bootstrap).
    """
    cache = ResultCache(Path(cfg.results_dir) / cfg.run_name)
    device = resolve_device(cfg.device)
    reader = open_source(cfg)
    one_seed = len(cfg.eval.seeds) == 1
    new = 0
    for task in task_names(cfg, reader.meta):
        eh = eval_hash(cfg, task)
        labels = reader.meta["tasks"][task]
        shas: dict[tuple[int, str], str] = {}  # (seed, kind) -> checkpoint sha, for the paired comparison
        ckpts: dict[tuple[int, str], tuple[Config, Path]] = {}
        for seed in cfg.eval.seeds:
            for kind in kinds:
                c = with_seed(cfg, seed, task)
                fdir = run_dir(c, kind, seed, f"finetune_{task}")
                if not run_is_complete(fdir):
                    print(f"[eval] skip {fdir}: not trained")
                    continue
                check_done_run(fdir, c, force, kind)  # cheap (DONE.json); the checkpoint loads only if needed
                ckpt = best_or_last(fdir)
                shas[seed, kind] = file_sha256(ckpt)
                ckpts[seed, kind] = (c, ckpt)

        groups: dict[tuple, list[tuple[str, dict]]] = {}
        for exp, params in experiment_cells(cfg):
            groups.setdefault(cell_data_key(exp, params), []).append((exp, params))
        models: dict[tuple[int, str], torch.nn.Module] = {}  # loaded once per task, only if needed
        for cells in groups.values():
            todo = {}  # (seed, kind) -> cells to compute for that checkpoint
            for key, sha in shas.items():
                need = [(e, p) for e, p in cells if not (e == "reliability" and key[1] != "novel")
                        and (overwrite or cache.get(e, key[1], key[0], {**p, "task": task}, sha, eh) is None)]
                if need:
                    todo[key] = need
            if not todo:
                continue
            for key in todo:
                if key not in models:
                    c, ckpt = ckpts[key]
                    m = build_model(c, reader.meta, key[1], task)
                    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
                    models[key] = m.to(device).eval()
            with_attn = any(e == "attention" for need in todo.values() for e, _ in need)
            hooks = {}
            for key, need in todo.items():
                exps = {e for e, _ in need}
                if "attention" in exps:
                    hooks[key] = AttentionCollector(models[key], cfg.eval.attn_batches)
                elif "reliability" in exps and isinstance(models[key], NovelModel):
                    hooks[key] = ReliabilityCollector()
            ds = cell_dataset(cfg, reader, task, *cells[0])
            # attention is analysed on the first batches only: shuffle (fixed seed) so they are a random sample
            # of patients, not the first subjects of the sorted test set
            dl = DataLoader(ds, batch_size=cfg.eval.batch_size, collate_fn=collate,
                            num_workers=cfg.train.num_workers, shuffle=with_attn,
                            generator=torch.Generator().manual_seed(cfg.eval.noise_seed))
            y, probs, grp, sidx = predict_many({k: models[k] for k in todo}, dl, device, hooks)
            for key, need in todo.items():
                seed, kind = key
                prob = probs[key]
                base = task_metrics(y, prob, labels) if len(y) else {"auroc": float("nan"), "auprc": float("nan")}
                if one_seed:
                    base.update(bootstrap_ci(y, prob, grp, cfg.eval.n_boot))
                extra = hooks[key].summary() if key in hooks and len(y) else {}
                for exp, params in need:
                    metrics = {**base, **(extra if exp in ("attention", "reliability") else {})}
                    cache.put(exp, kind, seed, {**params, "task": task}, shas[key], eh, metrics,
                              {"n": len(y), "n_subjects": len(np.unique(grp)), "ckpt": str(ckpts[key][1])},
                              preds={"y": y.astype(np.float32), "prob": prob.astype(np.float32),
                                     "groups": grp, "sample_idx": sidx})
                    new += 1
                    print(f"[eval] {task} {kind} seed{seed} {exp} {params} n={len(y)} "
                          f"auroc={metrics['auroc']:.4f}", flush=True)
        compare_task(cfg, cache, task, eh, shas, overwrite)
        new += current_map_cells(cfg, reader, cache, task, eh, overwrite)
    print(f"[eval] {new} new cells computed")
    return new


CURRENT_MAP = "current_map"
MAP_PLAUSIBLE = (20.0, 200.0)


def current_map(abp: np.ndarray | None, fs: float, seconds: float = 60.0) -> float:
    """Mean arterial pressure over the last ``seconds`` of the window (NaN if mostly missing or implausible)."""
    if abp is None:
        return float("nan")
    x = abp[-int(seconds * fs):].astype(np.float64)
    if np.isfinite(x).mean() < 0.5:
        return float("nan")
    m = float(np.nanmean(x))
    return m if MAP_PLAUSIBLE[0] <= m <= MAP_PLAUSIBLE[1] else float("nan")


def current_map_cells(cfg: Config, reader, cache: ResultCache, task: str, eh: str, overwrite: bool = False) -> int:
    """Reference row for hypotension tasks: no model, score = -(current MAP), i.e. lower pressure = higher risk.

    Shows how much the models add beyond reading the current blood-pressure level. Same test samples, subsets
    and patient-level bootstrap as the models' ``clean`` cells. Samples without a usable arterial signal get
    the median score (uninformative); ``n_with_map`` reports how many had one.
    """
    channels = list(reader.meta["channels"])
    if not task.startswith("hypo") or "ABP" not in channels:
        return 0
    a, labels, new = channels.index("ABP"), reader.meta["tasks"][task], 0
    for subset in cfg.eval.subsets:
        p = {"subset": subset, "task": task}
        key = ("clean", CURRENT_MAP, 0, p, "none", eh)
        if not overwrite and cache.get(*key) is not None:
            continue
        ds = WindowDataset(reader, "test", cfg.data, task=task, subset=subset)
        y, maps, groups = [], [], []
        for sidx in ds.idx:
            wave, _, row = reader.get(int(sidx))
            y.append([row[c] for c in labels])
            groups.append(int(row["subject_id"]))
            maps.append(current_map(None if wave is None else wave[a], cfg.data.sample_rate))
        y, score, groups = np.asarray(y, np.float64).reshape(-1, len(labels)), -np.asarray(maps), np.asarray(groups)
        n_map = int(np.isfinite(score).sum())
        if n_map:
            score = np.where(np.isfinite(score), score, np.nanmedian(score))
        metrics = task_metrics(y, np.repeat(score[:, None], len(labels), 1)) if n_map else \
            {"auroc": float("nan"), "auprc": float("nan")}
        if n_map:
            metrics.update(bootstrap_ci(y, np.repeat(score[:, None], len(labels), 1), groups, cfg.eval.n_boot))
        cache.put(*key, metrics, {"n": len(y), "n_with_map": n_map, "n_subjects": len(np.unique(groups))})
        new += 1
    return new


def compare_task(cfg: Config, cache: ResultCache, task: str, eh: str, shas: dict[tuple[int, str], str],
                 overwrite: bool = False) -> int:
    """Paired bootstrap of AUROC(novel) - AUROC(baseline) per cell, over the seeds both models have.

    Skips the novel-only reliability cell and the attention cell (same samples as clean/paired).
    Returns the number of newly computed comparisons.
    """
    seeds = sorted(s for s in cfg.eval.seeds if (s, "novel") in shas and (s, "baseline") in shas)
    if not seeds:
        return 0
    paired = ResultCache(cache.root / PAIRED_DIR)
    joint_sha = hashlib.sha256("|".join(f"{s}:{shas[s, 'novel']}:{shas[s, 'baseline']}" for s in seeds)
                                .encode()).hexdigest()
    seed_key = "+".join(map(str, seeds))
    new = 0
    for exp, params in experiment_cells(cfg):
        if exp in ("reliability", "attention"):
            continue
        p = {**params, "task": task}
        key = (exp, "novel-baseline", seed_key, p, joint_sha, eh)
        if not overwrite and paired.get(*key) is not None:
            continue
        runs = {(s, k): cache.load_preds(exp, k, s, p, shas[s, k], eh) for s in seeds for k in ("novel", "baseline")}
        if any(v is None for v in runs.values()):
            print(f"[compare] skip {task} {exp} {params}: predictions missing (re-run eval with --overwrite)")
            continue
        ref = runs[seeds[0], "novel"]
        order = np.argsort(ref["sample_idx"], kind="stable")
        ref_ids = ref["sample_idx"][order]

        def aligned(r):  # same test samples in every run; align by sample id in case the order differs
            o = np.argsort(r["sample_idx"], kind="stable")
            if not np.array_equal(r["sample_idx"][o], ref_ids):
                raise RuntimeError(f"{task} {exp} {params}: the two models were scored on different samples")
            return r["prob"][o]

        pa = np.stack([aligned(runs[s, "novel"]) for s in seeds])
        pb = np.stack([aligned(runs[s, "baseline"]) for s in seeds])
        res = paired_bootstrap_delta(ref["y"][order], pa, pb, ref["groups"][order], cfg.eval.n_boot)
        paired.put(*key, res, {"seeds": seeds})
        new += 1
        lo, hi = res.get("delta_lo", float("nan")), res.get("delta_hi", float("nan"))
        print(f"[compare] {task} {exp} {params} dAUROC={res['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    return new
