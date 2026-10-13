"""Data sources. Real data (MIMIC-III, VitalDB) is preprocessed into an on-disk store; synthetic data is
generated on the fly for tests."""

from __future__ import annotations

from ..config import Config
from .store import StoreReader, store_is_complete


def open_source(cfg: Config):
    """Reader with ``meta`` / ``index`` / ``get`` for the configured source."""
    if cfg.data.source == "synthetic":
        from .synthetic import SyntheticSource

        return SyntheticSource(cfg.data)
    if cfg.data.source in ("mimic3", "vitaldb"):
        if not store_is_complete(cfg.data.store_dir):
            raise FileNotFoundError(f"{cfg.data.source} store {cfg.data.store_dir} not built: run `auraa data` first.")
        return StoreReader(cfg.data.store_dir)
    raise ValueError(f"unknown data source {cfg.data.source}")


def ensure_data(cfg: Config) -> None:
    """Build the real-data store if needed (resumable). Synthetic data needs nothing."""
    if cfg.data.source not in ("mimic3", "vitaldb"):
        return
    if store_is_complete(cfg.data.store_dir):
        print(f"[data] {cfg.data.store_dir} complete, skipping")
        return
    if cfg.data.source == "mimic3":
        from .mimic3 import build_mimic3_store

        build_mimic3_store(cfg)
    else:
        from .vitaldb import build_vitaldb_store

        build_vitaldb_store(cfg)


def task_names(cfg: Config, meta: dict) -> list[str]:
    """Tasks to run: ``eval.tasks`` if set, else every task the data defines."""
    names = cfg.eval.tasks or list(meta["tasks"])
    unknown = set(names) - set(meta["tasks"])
    if unknown:
        raise ValueError(f"tasks {sorted(unknown)} not in data tasks {list(meta['tasks'])}")
    return names
