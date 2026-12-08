"""Maintainer only: everything a reader needs to check the shipped models without the full store.

Needs the full VitalDB store (index + meta) and the fine-tuned checkpoints of the run. Writes:

  configs/sample/meta.json        the full store's meta.json: normalisation (train split) + vocabulary
  checkpoints/<run>/<kind>/seed<k>/finetune_<task>/   the fine-tuned checkpoints with weights + config only
                                  (ckpt/best.pt, stored with Git LFS) and DONE.json

and prints the sample's case IDs for configs/exp/vitaldb_sample.yaml: ``--n-pos`` patients of the full store's
TEST split with a positive window for the task and ``--n-neg`` without (seeded), all cases of each patient.

    uv run python scripts/prepare_sample_check.py --config configs/base.yaml configs/exp/vitaldb.yaml --task hypo10
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from auraa.config import load_config
from auraa.data import vitaldb as vdb
from auraa.train import KINDS, best_or_last, run_dir, with_seed

SAMPLE_DIR = Path("configs/sample")
CKPT_DIR = Path("checkpoints")


def pick_sample(cfg, reader, task: str, n_pos: int, n_neg: int, seed: int) -> list[int]:
    cache = Path(cfg.data.vitaldb.cache_dir) / "_cache"
    tables = vdb.load_tables(cache)
    cases = tables["cases"][tables["cases"].caseid.isin(vdb.select_cases(cfg, tables, cache))]  # the full store's
    col = reader.meta["tasks"][task][0]
    test = reader.index[(reader.index.split == "test") & reader.index[col].notna()]
    has_pos = test.groupby("subject_id")[col].max()
    rng = np.random.default_rng(seed)
    pos = rng.choice(sorted(has_pos[has_pos == 1].index), n_pos, replace=False)
    neg = rng.choice(sorted(has_pos[has_pos == 0].index), n_neg, replace=False)
    chosen = cases[cases.subjectid.isin({int(s) for s in (*pos, *neg)})]
    sub = test[test.subject_id.isin(chosen.subjectid)]
    print(f"[sample] {task}: {len(pos)} + {len(neg)} test patients, {len(chosen)} cases, "
          f"{len(sub)} windows, {int(sub[col].sum())} positive")
    return sorted(chosen.caseid.astype(int).tolist())


def strip_checkpoints(cfg, task: str, runs: Path) -> None:
    for kind in KINDS:
        for seed in cfg.eval.seeds:
            src = run_dir(with_seed(cfg, seed, task), kind, seed, f"finetune_{task}")
            dst = runs / cfg.run_name / kind / f"seed{seed}" / f"finetune_{task}"
            (dst / "ckpt").mkdir(parents=True, exist_ok=True)
            ck = torch.load(best_or_last(src), map_location="cpu", weights_only=False)
            slim = {"model": ck["model"], "config": ck["config"], "git_sha": ck.get("git_sha")}
            torch.save(slim, dst / "ckpt" / "best.pt")
            back = torch.load(dst / "ckpt" / "best.pt", map_location="cpu", weights_only=False)["model"]
            assert all(torch.equal(back[k], v) for k, v in ck["model"].items())
            shutil.copy2(src / "DONE.json", dst / "DONE.json")
            print(f"[ckpt] {kind} seed{seed}: {(dst / 'ckpt' / 'best.pt').stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--task", default="hypo10")
    ap.add_argument("--n-pos", type=int, default=10)
    ap.add_argument("--n-neg", type=int, default=10)
    ap.add_argument("--sample-seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    store = Path(cfg.data.store_dir)  # only index.parquet + meta.json are needed (not the parts)
    reader = SimpleNamespace(meta=json.loads((store / "meta.json").read_text()),
                             index=pd.read_parquet(store / "index.parquet"))
    caseids = pick_sample(cfg, reader, a.task, a.n_pos, a.n_neg, a.sample_seed)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(cfg.data.store_dir) / "meta.json", SAMPLE_DIR / "meta.json")
    strip_checkpoints(cfg, a.task, CKPT_DIR)
    print(f"only_cases: {json.dumps(caseids)}")


if __name__ == "__main__":
    main()
