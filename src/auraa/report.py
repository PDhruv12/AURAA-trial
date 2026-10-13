"""Aggregate the result cache into tables (mean ± std over seeds, bootstrap CI) and the key plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .evaluate import PAIRED_DIR, ResultCache
from .metrics import holm

COLORS = {"novel": "#1f6feb", "baseline": "#d1495b"}
P_VALUES = {"p_le0", "p_holm"}  # metrics that happen to share the "p_" prefix of experiment parameters


def param_cols(df: pd.DataFrame) -> list[str]:
    """Experiment-parameter columns (``p_<name>``), excluding the p-value metrics."""
    return [c for c in df.columns if c.startswith("p_") and c not in P_VALUES]
# Diagnostic columns reported per experiment besides AUROC/AUPRC.
EXTRA = {"attention": ["token_share_ehr", "ehr_mass_mean", "ehr_mass_ratio_mean"],
         "reliability": ["r_detect_auroc", "r_mean_clean", "r_mean_corrupt"]}


def _records_table(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        p = dict(r["params"])
        row = {"exp": r["exp"], "model": r["model"], "seed": r["seed"], "task": p.pop("task"),
               "n": r.get("n"), "created": r["created"]}
        row.update({f"p_{k}": "+".join(map(str, v)) or "none" if isinstance(v, list) else v for k, v in p.items()})
        row.update(r["metrics"])
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):  # older checkpoints may have cells too: keep the newest per cell identity
        ident = ["exp", "model", "seed", "task"] + param_cols(df)
        df = df.sort_values("created").groupby(ident, dropna=False).tail(1)
    return df


def load_table(results_dir: str | Path) -> pd.DataFrame:
    return _records_table(ResultCache(results_dir).all_records())


def load_paired(results_dir: str | Path) -> pd.DataFrame:
    """Paired novel-vs-baseline comparisons (one row per task / cell; ``seed`` = the seeds used, e.g. "0+1+2")."""
    df = _records_table(ResultCache(Path(results_dir) / PAIRED_DIR).all_records())
    if len(df):  # a newer comparison (e.g. more seeds) supersedes the older one for the same cell
        ident = ["exp", "task"] + param_cols(df)
        df = df.sort_values("created").groupby(ident, dropna=False).tail(1)
        # many cells are tested per task: Holm-adjust the one-sided p-values within each task's family
        if "p_le0" in df:
            df["p_holm"] = df.groupby("task")["p_le0"].transform(lambda v: holm(v.to_numpy()))
    return df


def _fmt_p(p: float, n_boot) -> str:
    """A bootstrap p of 0 only means "below the resolution 1/n_boot"."""
    if pd.isna(p):
        return ""
    return f"< {1 / n_boot:.0e}" if p == 0 and pd.notna(n_boot) and n_boot else f"{p:.3f}"


def _paired_table(e: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in param_cols(e) if e[c].notna().any()]
    rows = []
    for _, r in e.iterrows():
        row = {c.removeprefix("p_"): r[c] for c in keys}
        row["ΔAUROC (novel − baseline)"] = f"{r['delta']:+.3f}"
        if pd.notna(r.get("delta_lo")):
            row["95% CI"] = f"[{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}]"
            row["P(Δ ≤ 0)"] = _fmt_p(r["p_le0"], r.get("n_boot"))
            row["Holm-adjusted"] = _fmt_p(r.get("p_holm"), r.get("n_boot"))
        if pd.notna(r.get("delta_seed_std")):
            row["seed std"] = f"{r['delta_seed_std']:.3f}"
        row["seeds"] = r["seed"]
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_table(e: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One row per (params, model): "mean ± std" over seeds; with one seed, the bootstrap 95% CI instead."""
    keys = [c for c in param_cols(e) if e[c].notna().any()] + ["model"]
    rows = []
    for k, g in e.groupby(keys, dropna=False):
        row = dict(zip((c.removeprefix("p_") for c in keys), k if isinstance(k, tuple) else (k,)))
        row["n"] = int(g["n"].iloc[0]) if "n" in g and g["n"].notna().any() else None
        for c in cols:
            if c not in g or not g[c].notna().any():
                continue
            m = g[c].mean()
            if len(g) > 1:
                row[c] = f"{m:.3f} ± {g[c].std():.3f}"
            elif f"{c}_lo" in g and g[f"{c}_lo"].notna().any():
                row[c] = f"{m:.3f} [{g[f'{c}_lo'].iloc[0]:.3f}, {g[f'{c}_hi'].iloc[0]:.3f}]"
            else:
                row[c] = f"{m:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def make_report(results_dir: str | Path, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(results_dir)
    path = out / "summary.md"
    if df.empty:
        path.write_text("# AURAA report\n\nNo cached results yet.\n")
        return path
    df.to_csv(out / "all_cells.csv", index=False)
    pr = load_paired(results_dir)
    if len(pr):
        pr.to_csv(out / "paired.csv", index=False)
    md = ["# AURAA comparative evaluation", "",
          f"seeds: {sorted(int(s) for s in df.seed.unique())} · with several seeds cells show mean ± std, "
          "with one seed the patient-level bootstrap 95% CI", "",
          "Paired tables: ΔAUROC = macro AUROC(novel) − AUROC(baseline), averaged over seeds, on the same test "
          "samples. 95% CI and P(Δ ≤ 0) come from a paired patient-level bootstrap (one-sided p for "
          "\"novel beats baseline\"); seed std is the spread of Δ across training seeds. The raw p-values are "
          "per cell; \"Holm-adjusted\" controls the family-wise error over all of a task's cells, use it for claims.", ""]
    for task, d in df.groupby("task"):
        md += [f"## {task}", ""]
        for exp, e in d.groupby("exp", sort=False):
            md += [f"### {exp}", "", _summary_table(e, ["auroc", "auprc"] + EXTRA.get(exp, [])).to_markdown(index=False), ""]
            pe = pr[(pr.task == task) & (pr.exp == exp)] if len(pr) else pr
            if len(pe):
                md += ["Paired comparison:", "", _paired_table(pe).to_markdown(index=False), ""]
        _plots(d, task, out, md)
    path.write_text("\n".join(md))
    return path


def _plots(d: pd.DataFrame, task: str, out: Path, md: list[str]) -> None:
    n = d[d.exp == "noise"]
    if len(n):  # AUROC vs rho, one panel per noise type
        types = sorted(n.p_type.unique())
        fig, axes = plt.subplots(1, len(types), figsize=(4 * len(types), 3.4), sharey=True, squeeze=False)
        for ax, ty in zip(axes[0], types):
            for m, g in n[n.p_type == ty].groupby("model"):
                a = g.groupby("p_rho")["auroc"].agg(["mean", "std"]).reset_index()
                ax.errorbar(a.p_rho, a["mean"], yerr=a["std"].fillna(0), marker="o", capsize=3, label=m,
                            color=COLORS.get(m))
            ax.set(title=ty, xlabel="corrupted token fraction ρ")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("AUROC")
        axes[0][-1].legend()
        fig.tight_layout()
        fig.savefig(out / f"{task}_noise_sweep.png", dpi=130)
        plt.close(fig)
        md += [f"![noise]({task}_noise_sweep.png)", ""]
    at = d[d.exp == "attention"]
    prefix = "ehr_mass_ratio_L"
    layers = sorted((c for c in d.columns if c.startswith(prefix)), key=lambda c: int(c[len(prefix):]))
    if len(at) and layers:  # attention to EHR relative to its share of the sequence, per layer
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for m, g in at.groupby("model"):
            vals = g[layers].mean().dropna()
            ax.plot(range(len(vals)), vals.values, marker="o", label=m, color=COLORS.get(m))
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1, label="uniform")
        ax.set(xlabel="layer (baseline: self-attention over tokens; novel: fusion over latents)",
               ylabel="EHR attention mass / share")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{task}_ehr_attention.png", dpi=130)
        plt.close(fig)
        md += [f"![attn]({task}_ehr_attention.png)", ""]
