"""Side-by-side table of several runs ("arms") for one task, from their result caches. Aggregate numbers only.

    uv run python scripts/compare_arms.py --results ../dataset_private/vitaldb/results --task hypo10 \\
        --runs vitaldb vitaldb_fix_arm2a vitaldb_fix_arm2 vitaldb_fix_arm2b vitaldb_fix_arm3 \\
        --baselines vitaldb vitaldb_fix_arm2 [--out ../dataset_private/vitaldb/reports/arms_hypo10.md]

Rows: evaluation cells (clean / noise / channel / gap). Columns: for every run the NOVEL model's AUROC
(mean ± std over seeds) and its paired ΔAUROC vs that run's own baseline [95% CI]; then the baseline AUROC of
the runs named in --baselines (arms that reuse a baseline would only repeat it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from auraa.report import load_paired, load_table, param_cols

EXPS = ("clean", "noise", "channel", "gap")


def _cell(row: pd.Series, keys: list[str]) -> str:
    parts = [str(row["exp"])]
    for k in keys:
        if pd.notna(row.get(k)):
            v = row[k]
            parts.append(f"{k.removeprefix('p_')}={v:g}" if isinstance(v, float) else f"{k.removeprefix('p_')}={v}")
    return " ".join(parts)


def _auroc(df: pd.DataFrame, model: str, keys: list[str]) -> pd.Series:
    d = df[df.model == model]
    if d.empty:
        return pd.Series(dtype=object)
    g = d.groupby(["cell"])["auroc"]
    m, s = g.mean(), g.std()
    return pd.Series({c: f"{m[c]:.3f}" + (f" ± {s[c]:.3f}" if pd.notna(s[c]) else "") for c in m.index})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results_dir (contains one folder per run_name)")
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baselines", nargs="*", default=[], help="runs whose baseline column to show")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    cols, order = {}, []
    for run in a.runs:
        df = load_table(Path(a.results) / run)
        if df.empty:
            print(f"[skip] {run}: no results")
            continue
        df = df[(df.task == a.task) & df.exp.isin(EXPS)]
        if "p_subset" in df:  # clean cells: the "all" subset only (the others are reported per run)
            df = df[(df.exp != "clean") | (df.p_subset == "all")]
        keys = param_cols(df)
        df = df.assign(cell=df.apply(lambda r: _cell(r, keys), axis=1))
        order += [c for c in df.sort_values(["exp"] + keys).cell.drop_duplicates() if c not in order]
        cols[f"{run}: novel"] = _auroc(df, "novel", keys)
        pr = load_paired(Path(a.results) / run)
        if len(pr):
            pr = pr[(pr.task == a.task) & pr.exp.isin(EXPS)]
            if "p_subset" in pr:
                pr = pr[(pr.exp != "clean") | (pr.p_subset == "all")]
            pk = param_cols(pr)
            pr = pr.assign(cell=pr.apply(lambda r: _cell(r, pk), axis=1))
            cols[f"{run}: Δ vs its baseline"] = pd.Series({
                r["cell"]: f"{r['delta']:+.3f}"
                + (f" [{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}]" if pd.notna(r.get("delta_lo")) else "")
                for _, r in pr.iterrows()})
        if run in a.baselines:
            cols[f"{run}: baseline"] = _auroc(df, "baseline", keys)
    table = pd.DataFrame(cols).reindex(order)
    table.index.name = f"{a.task} cell"
    text = (f"# Arms compared on {a.task}\n\nAUROC mean ± std over seeds; Δ = paired novel − baseline of the same run, "
            f"averaged over seeds, patient-bootstrap 95% CI.\n\n{table.fillna('').to_markdown(disable_numparse=True)}\n")
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f"[written] {a.out}")


if __name__ == "__main__":
    main()
