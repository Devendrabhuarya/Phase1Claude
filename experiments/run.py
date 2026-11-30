"""Run experiment grids (resumable) and write the report.

    python experiments/run.py --grid smoke --synthetic        # 1-min local check
    python experiments/run.py --grid quick                    # ~30 min Colab check, 1 seed
    python experiments/run.py --grid main                     # 8-class, 3 seeds
    python experiments/run.py --grid binary                   # Benign vs Attack, 3 seeds
    python experiments/run.py --grid main --max-runs 40       # a slice; re-run to continue
    python experiments/run.py --grid main --list              # show the runs
    python experiments/run.py --report-only

Every grid also contains the centralized upper bound (one run per task and seed).
A run writes runs/<run_id>/{summary.json, rounds.csv}; finished runs are skipped.
The run id contains task, method, attack, fraction, seed AND rounds, so runs
with a different number of rounds are never mixed up.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import prepare_data  # noqa: E402
from src.fl import run_centralized, run_federated  # noqa: E402
from src.partition import partition  # noqa: E402
from src.report import write_report  # noqa: E402
from src.utils import get_logger, load_config, save_csv, save_json, set_seed  # noqa: E402

log = get_logger()


@dataclass(frozen=True)
class Spec:
    task: str
    method: str
    attack: str
    fraction: float
    seed: int
    rounds: int

    @property
    def run_id(self) -> str:
        return (f"{self.task}__{self.method}__{self.attack}__f{self.fraction:.1f}"
                f"__s{self.seed}__r{self.rounds}")


def grid_specs(cfg: dict, grid: str, n_seeds: int | None = None, rounds: int | None = None) -> list:
    e = dict(cfg["experiment"])
    e.update(e["grids"][grid])
    seeds = n_seeds or e["n_seeds"]
    r = rounds or e.get("rounds") or cfg["fl"]["rounds"]
    task, out = e["task"], []
    for s in range(seeds):
        out.append(Spec(task, "centralized", "none", 0.0, s, 0))
        out += [Spec(task, m, "none", 0.0, s, r) for m in e["methods"]]
        for f in e["fractions"]:
            for a in e["attacks"]:
                out += [Spec(task, m, a, float(f), s, r) for m in e["methods"]]
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="+", default=["smoke"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--max-runs", type=int)
    ap.add_argument("--results-dir")
    ap.add_argument("--redo", nargs="+", default=[], metavar="METHOD",
                    help="re-run finished runs of these methods")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print every round")
    args = ap.parse_args(argv)

    cfg = load_config()
    root = Path(args.results_dir or cfg["paths"]["results_dir"])
    if args.synthetic:
        root = root / "synthetic"
    runs_dir = root / "runs"
    specs, seen = [], set()
    for g in args.grid:
        for s in grid_specs(cfg, g, args.seeds, args.rounds):
            if s.run_id not in seen:
                seen.add(s.run_id)
                specs.append(s)
    if args.list:
        print(f"{len(specs)} runs")
        for s in specs:
            print(" ", s.run_id)
        return {"specs": specs}

    if not args.report_only:
        todo = [s for s in specs if s.method in args.redo
                or not (runs_dir / s.run_id / "summary.json").is_file()]
        log.info(f"{len(specs)} runs in grid, {len(specs) - len(todo)} already done, "
                 f"{len(todo)} to run" + (f" (limit {args.max_runs})" if args.max_runs else ""))
        todo = todo[:args.max_runs] if args.max_runs else todo
        data_cache, part_cache, t_start = {}, {}, time.perf_counter()
        for i, s in enumerate(todo, 1):
            c = load_config({"task": s.task, "seed": cfg["seed"]})
            if s.task not in data_cache:            # data + test set fixed (base seed)
                data_cache[s.task] = prepare_data(c, args.synthetic, verbose=False)
            data = data_cache[s.task]
            seed = cfg["seed"] + s.seed
            set_seed(seed)
            t0 = time.perf_counter()
            if s.method == "centralized":
                summary = run_centralized(data, c, seed, c["experiment"]["centralized_epochs"])
                history = []
            else:
                key = (s.task, seed)
                if key not in part_cache:
                    part_cache.clear()
                    part_cache[key] = partition(data.yf_pool, data.fine_class_names, c, seed)
                res = run_federated(data, part_cache[key], c, s.method, s.attack, s.fraction,
                                    seed, s.rounds, args.verbose)
                summary, history = res["summary"], res["history"]
                summary["malicious"] = res["malicious"]
            summary.update(asdict(s), run_id=s.run_id, wall_time_s=time.perf_counter() - t0)
            out = runs_dir / s.run_id
            if history:
                save_csv(history, out / "rounds.csv")
            save_json(summary, out / "summary.json")    # written last = run finished
            eta = (time.perf_counter() - t_start) / i * (len(todo) - i) / 3600
            log.info(f"[{i}/{len(todo)}] {s.run_id}  acc={summary['accuracy']:.4f} "
                     f"F1={summary['macro_f1']:.4f}  ({summary['wall_time_s']:.0f}s, ETA {eta:.1f} h)")

    report = write_report(runs_dir, root / "report")
    print(f"report: {report}")
    return {"specs": specs, "report": report}


if __name__ == "__main__":
    main()
