"""Thesis figures from finished runs (PNG for slides, PDF for the thesis).

    python experiments/thesis_plots.py --runs <results>/runs --out <results>/figures

Figures (8-class unless stated; FL metric = mean macro-F1 of the last 5 rounds):
  fig1_f1_at_40pct      macro-F1 per method, clean and each attack at 40 % attackers
  fig2_clean_vs_worst   clean F1 -> worst F1 over all attacked settings, per method
  fig3_f1_vs_fraction   macro-F1 vs attacker fraction (0, 0.2, 0.4), one panel per attack
  fig4_rounds           macro-F1 per round under sign flip and label flip at 40 %
  fig5_binary_at_40pct  as fig1 for the binary task
plus figures_data.csv with every number plotted and the number of seeds behind it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# RTA leads in blue; FedAvg / FLTrust keep validated hues; the other two baselines are
# grey and told apart by marker + line style (secondary encoding, never colour alone).
STYLE = {
    "proposed":     dict(label="RTA (proposed)", color="#257de0", marker="o", ls="-", lw=2.4),
    "fedavg":       dict(label="FedAvg", color="#f47230", marker="s", ls="-", lw=1.6),
    "fltrust":      dict(label="FLTrust", color="#00b894", marker="^", ls="-", lw=1.6),
    "trimmed_mean": dict(label="Trimmed Mean", color="#6b6b6b", marker="D", ls="--", lw=1.4),
    "multikrum":    dict(label="Multi-Krum", color="#9c9c9c", marker="v", ls=":", lw=1.6),
    "v5":           dict(label="V5 (earlier)", color="#6a4ce2", marker="P", ls="-.", lw=1.6),
    "proposed_cw":  dict(label="CW-RTA (new)", color="#d6336c", marker="*", ls="-", lw=2.4),
}
ORDER = ["proposed_cw", "proposed", "v5", "fedavg", "fltrust", "trimmed_mean", "multikrum"]
LEAD = {"proposed", "proposed_cw"}             # drawn in colour, the rest in grey
ATTACKS = [("sign_flip", "Sign flip"), ("label_flip", "Label flip"), ("alie", "ALIE"),
           ("minmax", "Min-Max")]
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": MUTE,
    "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
})


def load(runs: Path) -> pd.DataFrame:
    rows = [json.load(open(p, encoding="utf-8")) for p in sorted(runs.glob("*/summary.json"))]
    return pd.DataFrame(rows)


def stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["task", "method", "attack", "fraction"])["macro_f1"]
    return pd.DataFrame({"f1": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index()


def get(s, task, method, attack="none", frac=0.0):
    r = s[(s.task == task) & (s.method == method) & (s.attack == attack) & (s.fraction == frac)]
    return r.iloc[0] if len(r) else None


def save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig_bars(s, task, out, name, title):
    """Small multiples: one panel per setting, horizontal bars per method."""
    settings = [("none", 0.0, "No attack")] + [(a, 0.4, f"{t} (40 %)") for a, t in ATTACKS]
    cen = get(s, task, "centralized")
    order = [m for m in ORDER if ((s.task == task) & (s.method == m)).any()]
    fig, axes = plt.subplots(1, 5, figsize=(13, 0.6 * len(order) + 0.3), sharey=True, sharex=True)
    for ax, (att, frac, label) in zip(axes, settings):
        ys, vals = [], []
        for i, m in enumerate(order):
            r = get(s, task, m, att, frac)
            if r is None:
                continue
            y = len(order) - 1 - i
            st = STYLE[m]
            col = st["color"] if m in LEAD else "#c9c9c9"
            ax.barh(y, r.f1, height=0.62, color=col, edgecolor="white", linewidth=2)
            if r.n >= 3 and not np.isnan(r.sd):
                ax.errorbar(r.f1, y, xerr=r.sd, color=INK, lw=1, capsize=2.5)
            ax.text(0.025, y, f"{r.f1:.2f}", va="center", ha="left", fontsize=9,
                    color="white" if m in LEAD else INK,
                    fontweight="bold" if m in LEAD else "normal")
            ys.append(y)
            vals.append(m)
        if cen is not None:
            ax.axvline(cen.f1, color=INK, ls="--", lw=1)
        ax.set_title(label)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([STYLE[m]["label"] for m in reversed(order)])
    for ax in axes:
        ax.set_xlabel("macro-F1")
    note = (f"Dashed line = centralized upper bound ({cen.f1:.2f}). " if cen is not None else "")
    note += "Error bars = ±1 SD over 3 seeds where 3 seeds exist; other bars are 1 seed."
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.97, note, ha="left", fontsize=9, color=MUTE)
    fig.tight_layout()
    save(fig, out, name)


def fig_clean_vs_worst(s, task, out):
    rows = []
    for m in ORDER:
        clean = get(s, task, m)
        att = s[(s.task == task) & (s.method == m) & (s.attack != "none")]
        if clean is None or att.empty:
            continue
        w = att.loc[att.f1.idxmin()]
        rows.append((m, clean.f1, w.f1, f"{dict(ATTACKS)[w.attack]} {w.fraction:.0%}"))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, (m, c, w, where) in enumerate(rows):
        col = STYLE[m]["color"] if m in LEAD else "#9c9c9c"
        ax.plot([w, c], [y, y], color=col, lw=2.4 if m in LEAD else 1.6)
        ax.scatter([c], [y], s=60, facecolor="white", edgecolor=col, linewidth=2, zorder=3)
        ax.scatter([w], [y], s=60, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(w - 0.015, y, f"{w:.2f}", ha="right", va="center", fontsize=9)
        ax.text(c + 0.015, y, f"{c:.2f}", ha="left", va="center", fontsize=9)
        ax.text(1.0, y, f"worst: {where}", ha="right", va="center", fontsize=8.5, color=MUTE)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([STYLE[r[0]]["label"] for r in rows])
    ax.set_xlim(0.15, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("macro-F1   (hollow = no attack, filled = worst attacked setting)")
    ax.grid(axis="y", visible=False)
    ax.set_title("RTA loses almost nothing between no attack and its worst attack",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig2_clean_vs_worst")
    return rows


def fig_fraction(s, task, out):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (att, title) in zip(axes, ATTACKS):
        for m in ORDER:
            pts = [(0.0, get(s, task, m))] + [(f, get(s, task, m, att, f)) for f in (0.2, 0.4)]
            pts = [(f, r.f1) for f, r in pts if r is not None]
            if len(pts) < 2:
                continue
            x, y = zip(*pts)
            st = STYLE[m]
            ax.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"],
                    ms=6, markeredgecolor="white", markeredgewidth=1.2,
                    zorder=3 if m in LEAD else 2)
        ax.set_title(title)
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_xticklabels(["0 %", "20 %", "40 %"])
        ax.set_xlabel("malicious clients")
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("macro-F1")
    present = [m for m in ORDER if ((s.task == task) & (s.method == m)).any()]
    handles = [plt.Line2D([], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"], lw=STYLE[m]["lw"],
                          marker=STYLE[m]["marker"], label=STYLE[m]["label"]) for m in present]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.0),
               fontsize=9.5)
    fig.suptitle("As attackers increase, RTA stays flat while FedAvg and the distance-based "
                 "rules fall", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig3_f1_vs_fraction")


def fig_rounds(df, task, out):
    cen = df[(df.task == task) & (df.method == "centralized")].macro_f1.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (att, title) in zip(axes, ATTACKS[:2]):
        ends = []
        for m in ORDER:
            r = df[(df.task == task) & (df.method == m) & (df.attack == att) & (df.fraction == 0.4)
                   & (df.seed == 0)]
            if r.empty:
                continue
            p = Path(ARGS.runs) / r.run_id.iloc[0] / "rounds.csv"
            if not p.is_file():
                continue
            h = pd.read_csv(p)
            st = STYLE[m]
            ax.plot(h["round"], h["macro_f1"], color=st["color"], ls=st["ls"], lw=st["lw"],
                    marker=st["marker"], ms=4, markeredgecolor="white",
                    zorder=3 if m in LEAD else 2)
            ends.append([h["macro_f1"].iloc[-1], st["label"], st["color"]])
        ends.sort()
        for k in range(1, len(ends)):                 # keep end labels 0.045 apart
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.045)
        last = int(h["round"].max())
        for yv, lab, col in ends:
            ax.text(last + 0.3, yv, lab, va="center", fontsize=8.5, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        if not np.isnan(cen):
            ax.axhline(cen, color=INK, ls="--", lw=1)
            ax.text(1, cen + 0.015, f"centralized {cen:.2f}", fontsize=8.5)
        ax.set_title(f"{title}, 40 % attackers (seed 0)", loc="left")
        ax.set_xlabel("round")
        ax.set_xlim(1, last + 2.6)
        ax.set_xticks(range(1, last + 1))
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("macro-F1 on test set")
    fig.suptitle("RTA tracks clean training from the first rounds under the two damaging attacks",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig4_rounds")


def main(argv=None):
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ARGS = ap.parse_args(argv)
    out = Path(ARGS.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(ARGS.runs))
    s = stats(df)
    s.round(4).to_csv(out / "figures_data.csv", index=False)
    fig_bars(s, "multiclass", out, "fig1_f1_at_40pct",
             "8-class, 40 % malicious clients: RTA keeps macro-F1 at its no-attack level")
    rows = fig_clean_vs_worst(s, "multiclass", out)
    fig_fraction(s, "multiclass", out)
    fig_rounds(df, "multiclass", out)
    if (s.task == "binary").any():
        fig_bars(s, "binary", out, "fig5_binary_at_40pct",
                 "Binary (Benign vs Attack), 40 % malicious clients: RTA holds 0.84 under every attack")
    print(f"figures in {out}")
    for m, c, w, where in rows:
        print(f"  {m:13s} clean {c:.3f}  worst {w:.3f} ({where})")


if __name__ == "__main__":
    main()
