"""Deterministic, parameter-controlled waveform corruption (spec 2.3).

Corruption is applied per (channel, patch) cell in physical units, before normalisation.
A fraction ``rho`` of all C x P cells is corrupted, chosen uniformly (so channels are hit at random).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

NOISE_TYPES = ("motion", "flatline", "drift")
_TYPE_CODE = {"motion": 1, "flatline": 2, "drift": 3, "mixed": 4}


@dataclass(frozen=True)
class NoiseSpec:
    rho: float
    noise_type: str = "mixed"  # motion | flatline | drift | mixed
    seed: int = 0


def noise_rng(seed: int, sample_idx: int, rho: float, noise_type: str, extra: int = 0) -> np.random.Generator:
    return np.random.default_rng([seed, sample_idx, int(round(rho * 10000)), _TYPE_CODE[noise_type], extra])


_SOS_CACHE: dict[float, np.ndarray] = {}


def _motion_sos(fs: float) -> np.ndarray:
    if fs not in _SOS_CACHE:
        _SOS_CACHE[fs] = butter(4, [1.0, min(15.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    return _SOS_CACHE[fs]


def corrupt(wave: np.ndarray, patch_len: int, rho: float, noise_type: str, rng: np.random.Generator,
            ch_std: np.ndarray, fs: float, types: tuple[str, ...] = NOISE_TYPES) -> tuple[np.ndarray, np.ndarray]:
    """Return (corrupted copy of wave [C, T], bool mask [C, P] of corrupted cells).

    ``noise_type="mixed"`` draws each cell's type from ``types`` (training can hold some types out)."""
    C, T = wave.shape
    P = T // patch_len
    mask = np.zeros((C, P), dtype=bool)
    n = int(round(rho * C * P))
    if n == 0:
        return wave.copy(), mask
    out = wave.copy()
    cells = rng.choice(C * P, size=n, replace=False)
    mask.flat[cells] = True
    t = np.arange(patch_len) / fs
    # Random draws happen per cell in a fixed order; the motion filter runs once over all motion cells
    # (one sosfilt call per cell dominated the cost). Same numbers as filtering cell by cell.
    motion = []  # (c, slice, amplitude, raw noise)
    for cell in cells:
        c, p = divmod(int(cell), P)
        sl = slice(p * patch_len, (p + 1) * patch_len)
        kind = noise_type if noise_type != "mixed" else types[rng.integers(len(types))]
        s = float(ch_std[c])
        if kind == "motion":
            raw = rng.normal(0, 1, patch_len + 200)
            motion.append((c, sl, rng.uniform(2.0, 4.0) * s, raw))
        elif kind == "flatline":
            out[c, sl] = rng.normal(0, 0.01 * s, patch_len)
        elif kind == "drift":
            f = rng.uniform(0.05, 0.3)
            out[c, sl] += rng.uniform(2.0, 4.0) * s * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        else:
            raise ValueError(f"Unknown noise type {kind}")
    if motion:
        z = sosfilt(_motion_sos(fs), np.stack([m[3] for m in motion]), axis=-1)[:, 200:]
        for (c, sl, amp, _), zi in zip(motion, z):
            out[c, sl] += amp * zi / (zi.std() + 1e-8)
    return out, mask
