"""Models: the novel Decoupled Perceiver, the early-fusion baseline, and the factory that sizes the
baseline for parameter parity (spec section 5)."""

from __future__ import annotations

import copy

from ..config import NOVEL_ONLY_KEYS, Config
from .baseline import BaselineModel
from .novel import NovelModel


def n_codes_from_meta(meta: dict) -> int:
    return int(meta["n_lab_feats"]) + int(meta["n_med_types"]) + 1


def count(model) -> int:
    return model.encoder_param_count()


def match_baseline(cfg: Config, n_codes: int, n_out: int, target: int) -> tuple[int, int]:
    """Pick (n_layers, ffn_hidden) for the baseline so its parameter count matches ``target``.

    Layer count is estimated at the default FFN width; the FFN width is then solved exactly
    (params are affine in it) for the neighbouring layer counts and the closest in-tolerance option
    with FFN width nearest the default wins."""
    d = cfg.model.d
    base_ffn = d * cfg.model.ffn_mult
    n0 = count(BaselineModel(cfg, n_codes, n_out, 0, base_ffn))
    n1 = count(BaselineModel(cfg, n_codes, n_out, 1, base_ffn))
    per = n1 - n0
    layers = max(1, round((target - n0) / per))
    best = None
    for L in {max(1, layers - 1), layers, layers + 1}:
        # params are affine in ffn width for fixed L: solve, then round to a multiple of 8
        a = count(BaselineModel(cfg, n_codes, n_out, L, base_ffn))
        b = count(BaselineModel(cfg, n_codes, n_out, L, base_ffn + 8))
        slope = (b - a) / 8
        ffn = max(8, int(round((base_ffn + (target - a) / slope) / 8) * 8))
        n = count(BaselineModel(cfg, n_codes, n_out, L, ffn))
        key = (abs(n - target) / target > cfg.model.parity_tol, abs(ffn - base_ffn), abs(n - target))
        if best is None or key < best[0]:
            best = (key, L, ffn)
    return best[1], best[2]


def _parity_config(cfg: Config) -> Config:
    """``cfg`` with the novel-only options (``NOVEL_ONLY_KEYS``) at their defaults: the baseline is sized against
    this novel model, so switching such an option never changes the baseline (and its runs can be reused)."""
    c, default = copy.deepcopy(cfg), Config()
    for key in NOVEL_ONLY_KEYS:
        section, name = key.split(".")
        setattr(getattr(c, section), name, getattr(getattr(default, section), name))
    return c


def build_model(cfg: Config, meta: dict, kind: str, task: str | None = None):
    """``task`` sets the head size (its number of labels); pre-training models get a 1-unit head."""
    task = task or cfg.train.task
    n_codes, n_out = n_codes_from_meta(meta), len(meta["tasks"][task]) if task else 1
    if kind == "novel":
        return NovelModel(cfg, n_codes, n_out)
    if kind != "baseline":
        raise ValueError(kind)
    L, ffn = match_baseline(cfg, n_codes, n_out, count(NovelModel(_parity_config(cfg), n_codes, n_out)))
    return BaselineModel(cfg, n_codes, n_out, L, ffn)


def parity_report(cfg: Config, meta: dict, task: str | None = None) -> dict:
    nv = build_model(cfg, meta, "novel", task)
    bl = build_model(cfg, meta, "baseline", task)
    a, b = count(nv), count(bl)
    return {"novel": a, "baseline": b, "rel_diff": (b - a) / a, "baseline_layers": bl.n_layers,
            "baseline_ffn": bl.ffn_hidden, "within_tol": abs(b - a) / a <= cfg.model.parity_tol}
