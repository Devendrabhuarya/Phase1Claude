"""Plots for the grid results (Stage 10). PNG files via matplotlib (Agg backend).

* ``<metric>_vs_fraction_<group>_<placement>_a<alpha>.png`` — one panel per attack,
  x = malicious fraction, one line per method (mean ± 95 % CI over seeds);
  group ``methods`` = baselines + proposed, ``ablation`` = V1..V5.
* ``rounds_<attack>_f<frac>_<placement>_a<alpha>.png`` — test accuracy per round
  (mean over seeds) for every method at ``experiment.curve_fraction``.
* ``server_time.png`` — mean server time per round of each method.

Each method keeps the same colour and marker in every figure (legend always shown).
Colours: validated categorical palette (colour-blind-safe adjacent pairs).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "*", "X"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LABELS = {"fedavg": "FedAvg", "median": "Median", "trimmed_mean": "Trimmed mean", "krum": "Krum",
          "multikrum": "Multi-Krum", "fltrust": "FLTrust", "proposed:V5": "Proposed (V5)"}
METRIC_NAMES = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "mcc": "MCC"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)


def method_styles(methods) -> dict:
    """Fixed colour / marker per method, by its position in the group (never by rank)."""
    out = {}
    for i, m in enumerate(methods):
        k = 6 if m == "proposed:V5" else i % len(PALETTE)   # the full method is always violet
        out[m] = {"color": PALETTE[k], "marker": MARKERS[k]}
    return out


def label(m: str) -> str:
    return LABELS.get(m, m.replace("proposed:", "Proposed "))


def plot_vs_fraction(agg: pd.DataFrame, methods, attacks, metric: str, title: str, path: Path):
    """Panels per attack; x = malicious fraction (0 = shared clean run)."""
    methods = [m for m in methods if m in set(agg["method"])]
    attacks = [a for a in attacks if a in set(agg["attack"])]
    if not methods or not attacks:
        return None
    styles = method_styles(methods)
    ncol = min(3, len(attacks))
    nrow = int(np.ceil(len(attacks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    clean = agg[agg["fraction"] == 0]
    for ax, attack in zip(axes.flat, attacks):
        _style(ax)
        span = float(agg["fraction"].max() or 1.0)
        for i, m in enumerate(methods):
            dodge = (i - (len(methods) - 1) / 2) * 0.012 * span   # keep CI bars apart
            g = pd.concat([clean[clean["method"] == m],
                           agg[(agg["method"] == m) & (agg["attack"] == attack)]]).sort_values("fraction")
            if g.empty:
                continue
            ax.errorbar(g["fraction"] + dodge, g[f"{metric}_mean"], yerr=g[f"{metric}_ci"], label=label(m),
                        linewidth=2, markersize=6, capsize=3, elinewidth=1,
                        markeredgecolor=SURFACE, markeredgewidth=1, **styles[m])
        ax.set_title(attack.replace("_", " "), fontsize=10, color=INK)
        ax.set_xlabel("malicious fraction", fontsize=8, color=INK_2)
        ax.set_xticks(sorted(agg["fraction"].unique()))
        if metric in ("accuracy", "macro_f1"):
            ax.set_ylim(0, 1.02)                  # CI bars of few seeds may exceed [0, 1]
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in axes[:, 0]:
        ax.set_ylabel(METRIC_NAMES.get(metric, metric), fontsize=9, color=INK_2)
    for ax in list(axes.flat)[len(attacks):]:
        ax.set_visible(False)
    handles, labels_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=min(len(methods), 7), frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_round_curves(df: pd.DataFrame, runs_dir: Path, methods, attack: str, fraction: float,
                      placement: str, alpha: float, path: Path, metric: str = "accuracy"):
    """Per-round test metric (mean over seeds) for each method in one grid cell."""
    sel = df[(df["attack"] == attack) & (df["fraction"] == fraction) & (df["placement"] == placement)
             & (df["alpha"] == alpha) & (df["method"].isin(methods))]
    if sel.empty:
        return None
    present = [m for m in methods if m in set(sel["method"])]
    styles = method_styles(present)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for m in present:
        curves = []
        for rid in sel[sel["method"] == m]["run_id"]:
            f = runs_dir / rid / "rounds.csv"
            if f.is_file():
                r = pd.read_csv(f)
                if metric in r:
                    curves.append(r.set_index("round")[metric])
        if curves:
            mean = pd.concat(curves, axis=1).mean(axis=1)
            ax.plot(mean.index, mean.values, label=label(m), linewidth=2, color=styles[m]["color"])
    ax.set_xlabel("round", fontsize=8, color=INK_2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel(METRIC_NAMES.get(metric, metric), fontsize=9, color=INK_2)
    ax.set_title(f"{attack.replace('_', ' ')}, {fraction:.0%} attackers, {placement}, α = {alpha:g}",
                 fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_server_time(df: pd.DataFrame, methods, path: Path):
    """Horizontal bars: mean server time per round of each method (all runs)."""
    t = df.groupby("method")["server_time_s"].mean()
    present = [m for m in methods if m in t.index]
    if not present:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(present) + 1.0))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    vals = [1e3 * t[m] for m in present]
    ax.barh([label(m) for m in present], vals, height=0.55, color=PALETTE[0])
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.0f} ms", va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("server time per round (ms)", fontsize=8, color=INK_2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_all(df: pd.DataFrame, agg: pd.DataFrame, runs_dir: Path, out: Path, cfg: dict) -> dict:
    """Every plot the finished runs allow; returns ``{name: path}``."""
    e = cfg["experiment"]
    main = list(e["baselines"]) + [e["proposed"]]
    ablation = [f"proposed:{v}" for v in e["ablation_variants"]]
    extra = [m for m in df["method"].unique() if m not in main + ablation]
    groups = {"methods": main + extra, "ablation": ablation}
    attacks = list(e["attacks"])
    files = {}
    for alpha in sorted(agg["alpha"].unique()):
        for placement in sorted(agg["placement"].unique()):
            g = agg[(agg["alpha"] == alpha) & ((agg["placement"] == placement) | (agg["fraction"] == 0))]
            if g[g["fraction"] > 0].empty and placement != "spread":
                continue
            for gname, methods in groups.items():
                for metric in ("accuracy", "macro_f1"):
                    key = f"{metric}_vs_fraction_{gname}_{placement}_a{alpha:g}"
                    p = plot_vs_fraction(g, methods, attacks, metric,
                                         f"{METRIC_NAMES[metric]} — {gname}, {placement}, α = {alpha:g}",
                                         out / f"{key}.png")
                    if p:
                        files[key] = p
            frac = e["curve_fraction"]
            fracs = sorted(f for f in df["fraction"].unique() if f > 0)
            if fracs and frac not in fracs:
                frac = min(fracs, key=lambda f: abs(f - frac))
            for attack in attacks:
                key = f"rounds_{attack}_f{frac:g}_{placement}_a{alpha:g}"
                p = plot_round_curves(df, runs_dir, main + extra, attack, frac, placement, alpha,
                                      out / f"{key}.png")
                if p:
                    files[key] = p
    p = plot_server_time(df, main + [m for m in ablation if m not in main] + extra, out / "server_time.png")
    if p:
        files["server_time"] = p
    return files
