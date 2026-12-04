"""Result tables (mean ± 95 % CI over seeds), a markdown report and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import load_json

METRICS = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "macro_f1",
           "weighted_f1", "mcc", "kappa", "roc_auc", "pr_auc", "log_loss", "brier", "rmse_prob",
           "detection_rate", "false_alarm_rate", "attack_as_benign", "attackers_excluded",
           "honest_excluded", "time_per_round_s"]
#: metrics with their own table in report.md (all of METRICS are in summary.csv)
TABLES = ["macro_f1", "accuracy", "precision_macro", "recall_macro", "roc_auc", "mcc",
          "false_alarm_rate", "rmse_prob"]
ORDER = ["centralized", "fedavg", "trimmed_mean", "multikrum", "fltrust", "v5", "proposed_norep",
         "proposed", "proposed_cw", "proposed_bc", "fedavg_bc", "trimmed_mean_bc",
         "multikrum_bc", "fltrust_bc", "v5_bc", "proposed_cw_bc"]


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = [load_json(p) for p in sorted(Path(runs_dir).glob("*/summary.json"))]
    return pd.DataFrame(rows)


MIN_SEEDS_FOR_CI = 3


def ci95(x: pd.Series) -> float:
    """Student-t 95 % CI half-width; NaN below 3 seeds (with 2 seeds t = 12.7, meaningless)."""
    x = x.dropna()
    if len(x) < MIN_SEEDS_FOR_CI:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "method", "attack", "fraction", "rounds"]
    cols = [m for m in METRICS if m in df]
    g = df.groupby(keys, dropna=False)
    out = g[cols].mean().add_suffix("_mean").join(g[cols].agg(ci95).add_suffix("_ci"))
    out["n_seeds"] = g.size()
    return out.reset_index()


def to_markdown(df: pd.DataFrame) -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    head = [str(df.index.name or "")] + [str(c) for c in df.columns]
    rows = [[str(i)] + ["–" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, float) else str(v))
                        for v in r] for i, r in zip(df.index, df.to_numpy())]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def _cell(mean: float, ci: float) -> str:
    if pd.isna(mean):
        return "–"
    return f"{mean:.3f}" if pd.isna(ci) else f"{mean:.3f} ± {ci:.3f}"


def pivot(agg: pd.DataFrame, task: str, metric: str) -> pd.DataFrame:
    """Rows = setting (clean, attack @ fraction), columns = methods, cells = mean ± CI."""
    a = agg[agg.task == task].copy()
    a["setting"] = np.where(a.attack == "none", "clean",
                            a.attack + " @ " + a.fraction.map(lambda f: f"{f:.1f}"))
    a["cell"] = [_cell(m, c) for m, c in zip(a[f"{metric}_mean"], a[f"{metric}_ci"])]
    t = a.pivot_table(index="setting", columns="method", values="cell", aggfunc="first")
    rows = ["clean"] + sorted(r for r in t.index if r != "clean")
    return t.reindex(index=[r for r in rows if r in t.index],
                     columns=[m for m in ORDER if m in t.columns])


def overview(agg: pd.DataFrame, task: str) -> pd.DataFrame:
    """Per method: clean F1, mean / worst F1 over attacked settings, attacker exclusion."""
    a = agg[(agg.task == task) & (agg.method != "centralized")]
    rows = []
    for m, g in a.groupby("method"):
        att = g[g.attack != "none"]
        clean = g[g.attack == "none"]
        rows.append({"method": m,
                     "clean_f1": clean.macro_f1_mean.mean() if len(clean) else np.nan,
                     "clean_acc": clean.accuracy_mean.mean() if len(clean) else np.nan,
                     "attacked_mean_f1": att.macro_f1_mean.mean(),
                     "attacked_worst_f1": att.macro_f1_mean.min(),
                     "attacked_mean_acc": att.accuracy_mean.mean(),
                     "attacked_mean_auc": att.get("roc_auc_mean", pd.Series(dtype=float)).mean(),
                     "attacked_mean_false_alarm": att.get("false_alarm_rate_mean",
                                                          pd.Series(dtype=float)).mean(),
                     "attackers_excluded": att.get("attackers_excluded_mean", pd.Series(dtype=float)).mean(),
                     "honest_excluded": g.get("honest_excluded_mean", pd.Series(dtype=float)).mean(),
                     "time_per_round_s": g.time_per_round_s_mean.mean()})
    df = pd.DataFrame(rows).set_index("method")
    return df.reindex([m for m in ORDER if m in df.index]).round(4)


def plots(df: pd.DataFrame, runs_dir: Path, out: Path) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    files = []
    fl = df[df.method != "centralized"]
    for task, t in fl.groupby("task"):
        for attack in sorted(a for a in t.attack.unique() if a != "none"):
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for m in [m for m in ORDER if m in t.method.unique()]:
                g = t[(t.method == m) & ((t.attack == attack) | (t.attack == "none"))]
                s = g.groupby("fraction").macro_f1.mean()
                ax.plot(s.index, s.values, marker="o", label=m)
            ax.set(title=f"{task}: {attack}", xlabel="malicious fraction", ylabel="macro-F1",
                   ylim=(0, 1))
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
            p = out / f"{task}_f1_vs_fraction_{attack}.png"
            fig.tight_layout()
            fig.savefig(p, dpi=130)
            plt.close(fig)
            files.append(p)
            frac = t[t.attack == attack].fraction.max()
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for m in [m for m in ORDER if m in t.method.unique()]:
                r = t[(t.method == m) & (t.attack == attack) & (t.fraction == frac) & (t.seed == 0)]
                if len(r):
                    rounds = pd.read_csv(Path(runs_dir) / r.run_id.iloc[0] / "rounds.csv")
                    ax.plot(rounds["round"], rounds["macro_f1"], label=m)
            ax.set(title=f"{task}: {attack} @ {frac:.1f}", xlabel="round", ylabel="macro-F1",
                   ylim=(0, 1))
            ax.grid(alpha=.3)
            ax.legend(fontsize=7)
            p = out / f"{task}_rounds_{attack}.png"
            fig.tight_layout()
            fig.savefig(p, dpi=130)
            plt.close(fig)
            files.append(p)
    return files


def write_report(runs_dir: Path, out_dir: Path) -> Path:
    df = collect(runs_dir)
    if df.empty:
        raise FileNotFoundError(f"no finished runs in {runs_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "runs.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(out_dir / "summary.csv", index=False)
    lines = ["# FL-IDS results", "",
             "Mean over seeds; ± 95 % CI shown only where 3 seeds exist. "
             "FL metrics = mean of the last 5 rounds.", ""]
    for task in sorted(agg.task.unique()):
        for metric in [m for m in TABLES if f"{m}_mean" in agg]:
            t = pivot(agg, task, metric)
            t.to_csv(out_dir / f"table_{task}_{metric}.csv")
            lines += [f"## {task}: {metric}", "", to_markdown(t), ""]
        o = overview(agg, task)
        o.to_csv(out_dir / f"overview_{task}.csv")
        lines += [f"## {task}: overview", "", to_markdown(o), ""]
    for p in plots(df, runs_dir, out_dir / "plots"):
        lines.append(f"![{p.stem}](plots/{p.name})")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
