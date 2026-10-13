"""Small helpers: seeding / RNG state, atomic file writes, device choice, CSV metric log.

Atomic writes go to a temp file in the same dir, fsync, then os.replace: a process killed mid-write
leaves the previous file intact instead of a truncated one.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())  # set_rng_state only accepts a CPU ByteTensor
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _atomic_write(path: Path, write_fn) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    _atomic_write(Path(path), lambda f: torch.save(obj, f))


def atomic_json_dump(obj: Any, path: str | Path) -> None:
    _atomic_write(Path(path), lambda f: f.write(json.dumps(obj, indent=2, default=str).encode()))


def atomic_npz_save(path: str | Path, **arrays: np.ndarray) -> None:
    _atomic_write(Path(path), lambda f: np.savez_compressed(f, **arrays))


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class MetricLogger:
    def __init__(self, run_dir: str | Path):
        self.csv_path = Path(run_dir) / "metrics.csv"
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, split: str, metrics: dict[str, float]) -> None:
        new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["step", "split", "key", "value"])
            for k, v in metrics.items():
                w.writerow([step, split, k, float(v)])
