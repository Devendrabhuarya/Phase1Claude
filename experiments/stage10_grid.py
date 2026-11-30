"""Stage 10: run the experiment grid (resumable) and build tables + plots.

    python experiments/stage10_grid.py --grid smoke --synthetic        # quick end-to-end check
    python experiments/stage10_grid.py --list --grid all               # show the runs, no training
    python experiments/stage10_grid.py --grid main                     # priority 1 (Colab)
    python experiments/stage10_grid.py --grid main --max-runs 20       # a slice; re-run to continue
    python experiments/stage10_grid.py --grid mini                     # fast V5 tuning (27 runs, grid_mini/)
    python experiments/stage10_grid.py --grid mini --redo proposed:V5  # re-run V5 only after a change
    python experiments/stage10_grid.py --grid all                      # main, concentrated, alpha01
    python experiments/stage10_grid.py --report-only                   # tables + plots of finished runs

Results: <results_dir>/grid/runs/<run_id>/{config.yaml, rounds.csv, summary.json}
         <results_dir>/grid/report/*.csv and report/plots/*.png
Finished runs (summary.json present) are skipped, so the same command continues an
interrupted grid. ``--synthetic`` writes to <results_dir>/grid_synthetic instead;
``--grid mini`` writes to <results_dir>/grid_mini (kept apart from the full grid,
so tuning runs never get mixed into the final tables).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.grid import BLOCKS, build_grid  # noqa: E402
from experiments.runner import grid_dir, run_grid  # noqa: E402
from src.metrics.report import write_report  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="+", default=["smoke"], choices=list(BLOCKS) + ["all"])
    ap.add_argument("--synthetic", action="store_true", help="synthetic data (local test)")
    ap.add_argument("--rounds", type=int, help="override rounds (default experiment.rounds / fl.rounds)")
    ap.add_argument("--seeds", type=int, help="override the number of seeds")
    ap.add_argument("--max-runs", type=int, help="run at most N new runs, then report")
    ap.add_argument("--results-dir", help="override paths.results_dir")
    ap.add_argument("--redo", nargs="+", default=[], metavar="METHOD",
                    help="re-run finished runs of these methods (e.g. proposed:V5)")
    ap.add_argument("--list", action="store_true", help="print the grid and exit")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config("ciciot2023")
    if args.results_dir:
        cfg["paths"]["results_dir"] = args.results_dir
    if args.synthetic:
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "grid_synthetic")
    if args.grid == ["mini"]:
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "grid_mini")
    rounds = args.rounds
    if rounds is None and args.grid in (["smoke"], ["mini"]):
        rounds = cfg["experiment"][args.grid[0]]["rounds"]
    specs = build_grid(cfg, args.grid, n_seeds=args.seeds)

    if args.list:
        blocks = Counter((s.method, s.placement, s.alpha) for s in specs)
        print(f"{len(specs)} runs")
        for (m, p, a), n in sorted(blocks.items()):
            print(f"  {m:22s} {p:13s} alpha={a:g}: {n}")
        return {"specs": specs}

    out = {}
    if not args.report_only:
        out["run"] = run_grid(cfg, specs, synthetic=args.synthetic, rounds=rounds,
                              max_runs=args.max_runs, redo=args.redo)
        print(f"grid: {out['run']}")
    if not args.no_report:
        gd = grid_dir(cfg)
        files = write_report(gd / "runs", gd / "report", cfg)
        print(f"report: {len(files)} files in {gd / 'report'}")
        for k, v in files.items():
            print(f"  {k}: {v}")
        out["report"] = files
    return out


if __name__ == "__main__":
    main()
