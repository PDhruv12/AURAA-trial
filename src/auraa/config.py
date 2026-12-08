"""Typed experiment configuration.

Configs are plain dataclasses. YAML files are deep-merged on top of the defaults in order, then
dotted CLI overrides (``train.lr=3e-4``) are applied. ``compat_diff`` reports data/model differences
between a saved run and the current config so a checkpoint is never resumed under a different model.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SyntheticCfg:
    """Test-only synthetic data (never stored)."""

    n_subjects: int = 600
    windows_per_subject: int = 4
    seed: int = 0
    anchor_range_h: tuple[float, float] = (-48.0, -1.0)  # when the planted anchor lab happened
    n_distractors: tuple[int, int] = (8, 30)
    missing_wave_frac: float = 0.1  # samples with EHR only
    missing_ehr_frac: float = 0.1  # samples with waveform only


@dataclass
class Mimic3Cfg:
    """MIMIC-III benchmark (Harutyunyan et al.) tasks + MIMIC-III Waveform Database Matched Subset."""

    benchmark_root: str = ""  # mimic3-benchmarks `data/` dir: root/, in-hospital-mortality/, ...
    waveform_root: str = ""  # mimic3wdb-matched/1.0 (contains RECORDS, p00/ ...)
    clinical_root: str = ""  # MIMIC-III v1.4 CSVs (INPUTEVENTS_MV/CV, NOTEEVENTS)
    text_emb_cache: str = ""  # optional .npz from `auraa embed-notes`
    tasks: list[str] = field(default_factory=lambda: ["ihm", "decomp", "pheno"])
    decomp_stride_h: int = 6  # keep every k-th hourly decompensation sample (the full task is ~3M samples)
    channel_names: dict[str, list[str]] = field(
        default_factory=lambda: {"ECG": ["II"], "PPG": ["PLETH"], "ABP": ["ABP", "ART"]})
    min_valid_frac: float = 0.5  # a window has a waveform if >= 1 channel is at least this complete
    n_top_meds: int = 64
    workers: int = 8


@dataclass
class VitaldbCfg:
    """VitalDB (open, intra-operative): hypotension onset + post-op AKI. Fixed case subset, downloaded once."""

    cache_dir: str = ""  # raw/<caseid>.npz signal cache + _cache/ tables and case list
    tasks: list[str] = field(default_factory=lambda: ["hypo", "aki"])
    hypo_horizons_min: list[int] = field(default_factory=lambda: [5, 10, 15])  # one task hypo<h> per horizon
    hypo_stride_s: float = 300.0  # prediction times every k seconds during surgery
    map_threshold: float = 65.0  # hypotension: MAP < threshold ...
    hypo_min_s: float = 60.0  # ... for at least this long
    channel_tracks: dict[str, str] = field(
        default_factory=lambda: {"ECG": "SNUADC/ECG_II", "PPG": "SNUADC/PLETH", "ABP": "SNUADC/ART"})
    drug_tracks: list[str] = field(default_factory=lambda: [
        "Orchestra/PPF20_RATE", "Orchestra/RFTN20_RATE", "Orchestra/RFTN50_RATE", "Orchestra/PHEN_RATE",
        "Orchestra/NEPI_RATE", "Orchestra/DOPA_RATE", "Orchestra/EPI_RATE", "Orchestra/VASO_RATE"])
    drug_change_ratio: float = 0.5  # drug event at start / stop / a rate change of >= 50% (TCI pumps jitter)
    max_cases: int = 3000  # 0 = all eligible cases
    case_seed: int = 0
    # Evaluation sample: build exactly these cases and put every patient in the test split (pick them from a full
    # run's test split, e.g. with scripts/prepare_sample_check.py). Needs norm_meta.
    only_cases: list[int] = field(default_factory=list)
    norm_meta: str = ""  # take normalisation from this meta.json (e.g. the full run's) instead of this store's train split
    min_valid_frac: float = 0.5  # a window has a waveform if >= 1 channel is at least this complete
    workers: int = 8


@dataclass
class DataCfg:
    source: str = "mimic3"  # mimic3 | vitaldb (real, stored on disk) | synthetic (tests only; on the fly)
    store_dir: str = "data_store/mimic3"
    sample_rate: float = 100.0
    window_s: float = 300.0
    patch_s: float = 2.5
    channels: list[str] = field(default_factory=lambda: ["ECG", "PPG", "ABP"])
    max_M: int = 64
    wave_clip: float = 20.0  # normalised waveform values are clipped to +-wave_clip (artifacts saturate)
    text_dim: int = 384
    n_lab_feats: int = 32  # synthetic vocab sizes; the real store's meta carries its own
    n_med_types: int = 32
    ehr_lookback_h: float = 72.0
    split_fracs: tuple[float, float, float] = (0.7, 0.15, 0.15)  # synthetic + vitaldb; MIMIC uses benchmark splits
    split_seed: int = 0
    synthetic: SyntheticCfg = field(default_factory=SyntheticCfg)
    mimic3: Mimic3Cfg = field(default_factory=Mimic3Cfg)
    vitaldb: VitaldbCfg = field(default_factory=VitaldbCfg)

    @property
    def patch_len(self) -> int:
        return int(round(self.patch_s * self.sample_rate))

    @property
    def window_len(self) -> int:
        return int(round(self.window_s * self.sample_rate))

    @property
    def n_patches(self) -> int:
        return self.window_len // self.patch_len


@dataclass
class ModelCfg:
    d: int = 128
    heads: int = 4
    k_wearable: int = 64
    k_clinical: int = 32
    ffn_mult: int = 4
    dropout: float = 0.1
    n_fusion_layers: int = 5  # ~1.8M encoder params with the defaults (spec: ~2M)
    eps: float = 1e-4
    tau: float = 60.0  # seconds; Log T-ALiBi scale
    beta: float = 8.0  # Log T-ALiBi penalty cap
    rope_min_period_s: float = 5.0
    rope_max_period_s: float = 3.0 * 86400.0
    rel_hidden: int = 128
    time_buckets: int = 64
    parity_tol: float = 0.05
    mae_decoder_layers: int = 1


@dataclass
class MaskCfg:
    """Pre-training masking strategies. One wave strategy and one EHR strategy are drawn per batch."""

    wave_strategies: list[str] = field(default_factory=lambda: ["random", "channel", "block"])
    wave_probs: list[float] = field(default_factory=lambda: [0.4, 0.3, 0.3])
    wave_ratio: float = 0.5  # "random": fraction of (channel, patch) tokens hidden
    block_s: tuple[float, float] = (10.0, 30.0)  # "block": span hidden across all channels
    ehr_strategies: list[str] = field(default_factory=lambda: ["random", "anchor"])
    ehr_probs: list[float] = field(default_factory=lambda: [0.7, 0.3])
    ehr_ratio: float = 0.15  # "random": fraction of valid events hidden
    anchor_horizon_h: float = 6.0  # "anchor": every event this recent is hidden from the encoder
    anchor_abnormal_z: float = 2.0  # "anchor": prefer a recent lab with |z-scored value| >= this as target
    ehr_weight: float = 1.0  # 0 disables the EHR objective entirely


@dataclass
class TrainCfg:
    task: str = ""  # set per fine-tune run from eval.tasks
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.05
    epochs: int = 20
    warmup_steps: int = 200
    grad_clip: float = 1.0
    num_workers: int = 0
    amp: bool = True  # bf16 autocast on CUDA GPUs that support it; fp32 otherwise
    early_stop_patience: int = 5
    # Pre-training (spec 3.5): L = L_masked + lam * L_consistency
    pretrain_epochs: int = 10
    mask: MaskCfg = field(default_factory=MaskCfg)
    lam: float = 1.0
    consistency_rho: tuple[float, float] = (0.1, 0.75)
    # Noise robustness (user-requested deviations, default = arm 5a; spec-literal: r_weight 0, finetune_rho_max 0,
    # freeze_reliability false, noise_types [motion, flatline, drift]). drift and wander stay out of training.
    noise_types: list[str] = field(default_factory=lambda: ["flatline", "motion", "step"])  # training noise
    r_weight: float = 1.0  # B: BCE of reliability r vs the injected-noise mask in pre-training (novel)
    finetune_rho_max: float = 0.5  # A: fine-tune on windows corrupted with rho ~ U[0, max] (both models)
    freeze_reliability: bool = True  # novel fine-tuning: keep naive pass + reliability predictor frozen
    # Reuse finished runs of another run_name (kind -> run_name): pre-training only, or every stage.
    pretrain_from: dict[str, str] = field(default_factory=dict)
    kind_from: dict[str, str] = field(default_factory=dict)
    log_every_steps: int = 20


@dataclass
class EvalCfg:
    tasks: list[str] = field(default_factory=list)  # empty = every task in the data's meta["tasks"]
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    subsets: list[str] = field(default_factory=lambda: ["all", "paired", "ehr_only", "wave_only"])
    rhos: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.25, 0.5, 0.75])
    noise_types: list[str] = field(
        default_factory=lambda: ["motion", "flatline", "drift", "mixed", "step", "wander"])
    noise_seed: int = 1234
    channel_drops: list[list[str]] = field(
        default_factory=lambda: [[], ["ECG"], ["PPG"], ["ABP"], ["ECG", "PPG"], ["ECG", "ABP"], ["PPG", "ABP"]]
    )
    gap_hours: list[float] = field(default_factory=lambda: [0.0, 6.0, 24.0])  # long-gap: hide recent EHR
    reliability_rho: float = 0.5  # noise level for the reliability-vs-ground-truth diagnostic
    attn_batches: int = 4
    n_boot: int = 1000  # patient-level bootstrap resamples (per-cell CIs and the paired novel-vs-baseline test)
    batch_size: int = 64


@dataclass
class Config:
    run_name: str = "default"
    seed: int = 0
    device: str = "auto"
    runs_dir: str = "runs"
    results_dir: str = "results"
    reports_dir: str = "reports"
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------------------------
def _deep_merge(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _from_dict(cls, d: dict):
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in d.items():
        if k not in fields:
            raise KeyError(f"Unknown config key '{k}' for {cls.__name__}")
        ftype = fields[k].type
        sub = _DATACLASSES.get(ftype if isinstance(ftype, str) else getattr(ftype, "__name__", ""))
        if sub is not None and isinstance(v, dict):
            kwargs[k] = _from_dict(sub, v)
        elif isinstance(v, list) and ftype.startswith("tuple"):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


_DATACLASSES = {
    c.__name__: c for c in (SyntheticCfg, Mimic3Cfg, VitaldbCfg, DataCfg, ModelCfg, MaskCfg, TrainCfg, EvalCfg, Config)
}


def _parse_value(s: str) -> Any:
    return yaml.safe_load(s)


def load_config(paths: list[str | Path] | None = None, overrides: list[str] | None = None) -> Config:
    merged = Config().to_dict()
    for p in paths or []:
        with open(p) as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = merged
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown override key '{key}'")
        node[parts[-1]] = _parse_value(val)
    return _from_dict(Config, merged)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = list(v) if isinstance(v, tuple) else v
    return out


# Where data lives / how it was built on disk: may differ between machines without changing a checkpoint.
LOCATION_KEYS = ("data.store_dir", "data.mimic3.", "data.vitaldb.")


def without_paths(d: dict) -> dict:
    """Copy of a config dict without filesystem locations (keys ending in _dir/_root/_cache), recursively."""
    return {k: without_paths(v) if isinstance(v, dict) else v for k, v in d.items()
            if not k.endswith(("_dir", "_root", "_cache"))}


def compat_diff(saved: dict, current: Config) -> list[str]:
    """Keys under ``data`` / ``model`` / ``seed`` that differ between a saved run config and ``current``.

    These define what a checkpoint *is*; train-loop settings (epochs, lr, ...) may change between resumes,
    and locations (``LOCATION_KEYS``) may differ between machines. A key missing from an older saved config
    counts as its default (so adding a new, default-off option does not invalidate existing runs); a saved key
    the config no longer has (a removed option) is ignored.
    """
    cur, default = current.to_dict(), _flatten(Config().to_dict())
    a = _flatten({k: saved.get(k) for k in ("data", "model", "seed")})
    b = _flatten({k: cur[k] for k in ("data", "model", "seed")})
    return sorted(k for k in b if a.get(k, default.get(k)) != b[k] and not k.startswith(LOCATION_KEYS))


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg.to_dict(), default=list)), f, sort_keys=False)
