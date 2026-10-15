"""Windows, positives and patients per task and split. Prints AGGREGATE numbers only (safe to copy off the box).

    uv run python scripts/task_counts.py configs/base.yaml configs/exp/vitaldb.yaml
"""

from __future__ import annotations

import sys

from auraa.config import load_config
from auraa.data import open_source

r = open_source(load_config(sys.argv[1:], []))
ix = r.index
for t in r.meta["tasks"]:
    for s in ("train", "val", "test"):
        d = ix[(ix.split == s) & ix[f"y_{t}"].notna()]
        pos = d[d[f"y_{t}"] == 1]
        print(f"{t:6s} {s:5s} windows={len(d):6d} positives={len(pos):5d} ({len(pos) / max(len(d), 1):.1%}) "
              f"patients={d.subject_id.nunique():5d} patients_with_positive={pos.subject_id.nunique():4d}")
