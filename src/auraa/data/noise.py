"""Deterministic, parameter-controlled waveform corruption (spec 2.3).

Corruption is applied per (channel, patch) cell in physical units, before normalisation.
A fraction ``rho`` of all C x P cells is corrupted, chosen uniformly (so channels are hit at random).

Per-patch types (each corrupted patch independently): motion, flatline, drift (a slow sine of its own per patch).
Run types (user-requested, arm 5) corrupt a run of consecutive patches on one channel:
  step    a constant level offset of 2-4 x scale (random sign) over 2-8 patches: a moved / re-zeroed transducer
  wander  one continuous slow sine (0.05-0.3 Hz) over 4-12 patches, Hann-tapered so it starts and ends at 0:
          baseline wander without the patch-edge jumps of "drift"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

NOISE_TYPES = ("motion", "flatline", "drift")  # the eval "mixed" mix (and the fallback when no types are given)
RUN_TYPES = ("step", "wander")
RUN_PATCHES = {"step": (2, 8), "wander": (4, 12)}  # run length in patches (inclusive)
_TYPE_CODE = {"motion": 1, "flatline": 2, "drift": 3, "mixed": 4, "step": 5, "wander": 6}


@dataclass(frozen=True)
class NoiseSpec:
    rho: float
    noise_type: str = "mixed"  # motion | flatline | drift | step | wander | mixed
    seed: int = 0


def noise_rng(seed: int, sample_idx: int, rho: float, noise_type: str, extra: int = 0) -> np.random.Generator:
    return np.random.default_rng([seed, sample_idx, int(round(rho * 10000)), _TYPE_CODE[noise_type], extra])


_SOS_CACHE: dict[float, np.ndarray] = {}


def _motion_sos(fs: float) -> np.ndarray:
    if fs not in _SOS_CACHE:
        _SOS_CACHE[fs] = butter(4, [1.0, min(15.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    return _SOS_CACHE[fs]


def _patch(out, c, sl, kind, rng, s, t, motion):
    """Corrupt one patch in place (motion is only queued: it is filtered for all patches at once)."""
    n = sl.stop - sl.start
    if kind == "motion":
        raw = rng.normal(0, 1, n + 200)
        motion.append((c, sl, rng.uniform(2.0, 4.0) * s, raw))
    elif kind == "flatline":
        out[c, sl] = rng.normal(0, 0.01 * s, n)
    elif kind == "drift":
        f = rng.uniform(0.05, 0.3)
        out[c, sl] += rng.uniform(2.0, 4.0) * s * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    else:
        raise ValueError(f"Unknown noise type {kind}")


def _run(out, c, sl, kind, rng, s, fs):
    n = sl.stop - sl.start
    if kind == "step":
        out[c, sl] += (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(2.0, 4.0) * s
    elif kind == "wander":
        f, amp, phase = rng.uniform(0.05, 0.3), rng.uniform(2.0, 4.0) * s, rng.uniform(0, 2 * np.pi)
        out[c, sl] += amp * np.hanning(n) * np.sin(2 * np.pi * f * np.arange(n) / fs + phase)
    else:
        raise ValueError(f"Unknown noise type {kind}")


def corrupt(wave: np.ndarray, patch_len: int, rho: float, noise_type: str, rng: np.random.Generator,
            ch_std: np.ndarray, fs: float, types: tuple[str, ...] = NOISE_TYPES) -> tuple[np.ndarray, np.ndarray]:
    """Return (corrupted copy of wave [C, T], bool mask [C, P] of corrupted cells).

    ``noise_type="mixed"`` draws each cell's (or run's) type from ``types`` (training can hold some types out).
    Exactly ``round(rho * C * P)`` cells are corrupted either way."""
    C, T = wave.shape
    P = T // patch_len
    mask = np.zeros((C, P), dtype=bool)
    n = int(round(rho * C * P))
    if n == 0:
        return wave.copy(), mask
    out = wave.copy()
    t = np.arange(patch_len) / fs
    motion = []  # (c, slice, amplitude, raw noise)
    if noise_type not in RUN_TYPES and not (noise_type == "mixed" and set(types) & set(RUN_TYPES)):
        # per-patch types only: draw all cells up front (the original scheme; keeps earlier noise bit-identical)
        cells = rng.choice(C * P, size=n, replace=False)
        mask.flat[cells] = True
        for cell in cells:
            c, p = divmod(int(cell), P)
            kind = noise_type if noise_type != "mixed" else types[rng.integers(len(types))]
            _patch(out, c, slice(p * patch_len, (p + 1) * patch_len), kind, rng, float(ch_std[c]), t, motion)
    else:
        # runs: pick a free start cell, extend right over free cells of that channel, until n cells are used
        left = n
        while left > 0:
            kind = noise_type if noise_type != "mixed" else types[rng.integers(len(types))]
            c, p = divmod(int(rng.choice(np.flatnonzero(~mask))), P)
            if kind in RUN_TYPES:
                lo, hi = RUN_PATCHES[kind]
                k = min(int(rng.integers(lo, hi + 1)), left)
                end = p
                while end < P and end - p < k and not mask[c, end]:
                    end += 1
                mask[c, p:end] = True
                _run(out, c, slice(p * patch_len, end * patch_len), kind, rng, float(ch_std[c]), fs)
                left -= end - p
            else:
                mask[c, p] = True
                _patch(out, c, slice(p * patch_len, (p + 1) * patch_len), kind, rng, float(ch_std[c]), t, motion)
                left -= 1
    if motion:
        # one filter call for all motion patches (one sosfilt per patch dominated the cost); same numbers
        z = sosfilt(_motion_sos(fs), np.stack([m[3] for m in motion]), axis=-1)[:, 200:]
        for (c, sl, amp, _), zi in zip(motion, z):
            out[c, sl] += amp * zi / (zi.std() + 1e-8)
    return out, mask
