"""Result tables from finished grid runs (Stage 10, Architecture README 7.3-7.4).

* ``load_runs``        all ``summary.json`` files -> one DataFrame (one row per run)
* ``mean_ci``          mean ± confidence interval over seeds per grid cell
* ``attack_impact``    accuracy / F1 drop vs. the attack-free run (same method, alpha, seed)
* ``clean_premium``    method minus FedAvg at 0 % attackers (same alpha, seed)
* ``pivot_table``      readable "mean ± ci" table: methods x (attack, fraction)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: Columns that identify a grid cell (seed excluded -> aggregated over seeds).
CELL = ["method", "attack", "fraction", "placement", "alpha"]
DETECTION = ["accuracy", "macro_f1", "mcc", "attack_success_rate"]
DEFENCE = ["screen_tpr", "screen_fpr", "cohort_ari", "abac_block_rate", "rounds_to_quarantine",
           "attackers_quarantined_frac", "false_quarantine_rate", "mean_admitted", "empty_rounds",
           "server_time_s", "ledger_append_ms", "ledger_verify_ms"]


def load_runs(runs_dir: Path | str) -> pd.DataFrame:
    """Read every ``<run>/summary.json`` under ``runs_dir``."""
    rows = []
    for p in sorted(Path(runs_dir).glob("*/summary.json")):
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    df = pd.DataFrame(rows)
    if not df.empty and "malicious" in df:
        df["malicious"] = df["malicious"].astype(str)
    return df


def ci_halfwidth(values: np.ndarray, level: float = 0.95) -> float:
    """Half-width of the Student-t confidence interval of the mean (0 for one value)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return 0.0
    return float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def mean_ci(df: pd.DataFrame, metrics, level: float = 0.95, by=CELL) -> pd.DataFrame:
    """Per cell: ``n_seeds``, ``<m>_mean`` and ``<m>_ci`` for every metric present."""
    metrics = [m for m in metrics if m in df.columns]
    rows = []
    for key, g in df.groupby(list(by), dropna=False, sort=True):
        row = dict(zip(by, key))
        row["n_seeds"] = len(g)
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").to_numpy(dtype=float)
            row[f"{m}_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            row[f"{m}_ci"] = ci_halfwidth(vals, level)
        rows.append(row)
    return pd.DataFrame(rows)


def attack_impact(df: pd.DataFrame, metrics=("accuracy", "macro_f1"), level: float = 0.95) -> pd.DataFrame:
    """Drop = clean value − attacked value, paired by (method, alpha, seed); then mean ± CI."""
    clean = df[df["fraction"] == 0].set_index(["method", "alpha", "seed_index"])
    att = df[df["fraction"] > 0].copy()
    if att.empty or clean.empty:
        return pd.DataFrame()
    for m in metrics:
        ref = att.apply(lambda r: clean[m].get((r["method"], r["alpha"], r["seed_index"]), np.nan), axis=1)
        att[f"{m}_drop"] = ref - att[m]
    return mean_ci(att, [f"{m}_drop" for m in metrics], level)


def clean_premium(df: pd.DataFrame, metrics=("accuracy", "macro_f1", "mcc"),
                  reference: str = "fedavg", level: float = 0.95) -> pd.DataFrame:
    """Method − ``reference`` at 0 % attackers, paired by (alpha, seed); then mean ± CI."""
    clean = df[df["fraction"] == 0].copy()
    ref = clean[clean["method"] == reference].set_index(["alpha", "seed_index"])
    if ref.empty:
        return pd.DataFrame()
    for m in metrics:
        clean[f"{m}_premium"] = clean.apply(
            lambda r: r[m] - ref[m].get((r["alpha"], r["seed_index"]), np.nan), axis=1)
    return mean_ci(clean, [f"{m}_premium" for m in metrics], level, by=["method", "alpha"])


def pivot_table(agg: pd.DataFrame, metric: str, digits: int = 3) -> pd.DataFrame:
    """Methods (rows) x attack / fraction (columns) with "mean ± ci" strings."""
    if agg.empty or f"{metric}_mean" not in agg:
        return pd.DataFrame()
    a = agg.copy()
    a["value"] = [f"{m:.{digits}f} ± {c:.{digits}f}" if np.isfinite(m) else "–"
                  for m, c in zip(a[f"{metric}_mean"], a[f"{metric}_ci"])]
    a["column"] = [f"{att} {f:.0%}" for att, f in zip(a["attack"], a["fraction"])]
    order = list(dict.fromkeys(a.sort_values(["fraction", "attack"])["column"]))
    t = a.pivot_table(index="method", columns="column", values="value", aggfunc="first")
    return t[[c for c in order if c in t.columns]]


def write_report(runs_dir: Path | str, out_dir: Path | str, cfg: dict) -> dict:
    """Write all tables (CSV) and plots (PNG) for the finished runs; return the paths."""
    from src.metrics.plots import plot_all            # matplotlib only needed here

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(runs_dir)
    if df.empty:
        raise FileNotFoundError(f"No finished runs (summary.json) under {runs_dir}")
    level = cfg["experiment"]["ci_level"]
    recalls = [c for c in df.columns if c.startswith("recall_") and not c.endswith("_last")]
    agg = mean_ci(df, DETECTION + recalls + DEFENCE, level)
    files = {"runs": out / "runs.csv", "summary": out / "summary_mean_ci.csv"}
    df.to_csv(files["runs"], index=False)
    agg.to_csv(files["summary"], index=False)

    for name, table in (("attack_impact", attack_impact(df, level=level)),
                        ("clean_premium", clean_premium(df, level=level))):
        if not table.empty:
            files[name] = out / f"{name}.csv"
            table.to_csv(files[name], index=False)
    for (placement, alpha), g in agg.groupby(["placement", "alpha"]):
        # clean runs are stored as "spread": show them in the concentrated tables too
        if placement != "spread":
            g = pd.concat([agg[(agg["fraction"] == 0) & (agg["alpha"] == alpha)], g])
        for metric in ("accuracy", "macro_f1", "mcc"):
            t = pivot_table(g, metric)
            key = f"table_{metric}_{placement}_a{alpha:g}"
            files[key] = out / f"{key}.csv"
            t.to_csv(files[key])
    defence = agg[agg["method"].str.startswith("proposed")]
    defence = defence[[c for c in CELL + ["n_seeds"] + [f"{m}_{s}" for m in DEFENCE for s in ("mean", "ci")]
                       if c in defence.columns]]
    if not defence.empty:
        files["defence"] = out / "defence_stats.csv"
        defence.to_csv(files["defence"], index=False)
    files.update(plot_all(df, agg, Path(runs_dir), out / "plots", cfg))
    return files
