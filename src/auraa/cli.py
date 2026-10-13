"""Command line entry point:  ``uv run auraa <command> --config configs/base.yaml configs/exp/x.yaml --set k=v``

Commands
  data         build the MIMIC-III store (no-op for synthetic test data); resumable
  parity       print parameter counts / parity check
  train        pretrain + finetune (all kinds/seeds/tasks, or a subset via --kind/--seed/--task)
  eval         run every evaluation cell not yet in the result cache
  report       aggregate cached cells -> reports/<run_name>/summary.md + plots
  suite        data -> train -> eval -> report (all resumable; safe to re-run after any interruption)
  embed-notes  offline MiniLM embeddings of MIMIC-III notes (needs --extra text)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="auraa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["data", "parity", "train", "eval", "report", "suite", "embed-notes"])
    ap.add_argument("--config", nargs="*", default=["configs/base.yaml"], help="YAML files merged in order")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lr=1e-4")
    ap.add_argument("--kind", nargs="*", default=None, choices=["novel", "baseline"])
    ap.add_argument("--seed", nargs="*", type=int, default=None)
    ap.add_argument("--task", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="resume/reuse/evaluate runs even if their data/model config differs")
    ap.add_argument("--overwrite", action="store_true", help="recompute cached evaluation cells")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.seed:
        cfg.eval.seeds = args.seed
    if args.task:
        cfg.eval.tasks = args.task
    kinds = tuple(args.kind) if args.kind else ("novel", "baseline")
    cmd = args.command

    if cmd in ("data", "suite"):
        from .data import ensure_data

        ensure_data(cfg)
    if cmd == "parity":
        from .data import open_source, task_names
        from .models import parity_report

        meta = open_source(cfg).meta
        print(json.dumps(parity_report(cfg, meta, task_names(cfg, meta)[0]), indent=2))
    if cmd in ("train", "suite"):
        from .train import train_all

        train_all(cfg, kinds, args.force)
    if cmd in ("eval", "suite"):
        from .evaluate import evaluate_all

        evaluate_all(cfg, kinds, args.overwrite, args.force)
    if cmd in ("report", "suite"):
        from .report import make_report

        print(f"[report] {make_report(Path(cfg.results_dir) / cfg.run_name, Path(cfg.reports_dir) / cfg.run_name)}")
    if cmd == "embed-notes":
        from .data.mimic3 import embed_notes

        embed_notes(cfg)


if __name__ == "__main__":
    main()
