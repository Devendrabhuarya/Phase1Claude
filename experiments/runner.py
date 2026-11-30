"""Resumable experiment runner (Stage 10).

For every :class:`~experiments.grid.RunSpec` the runner writes, under
``<results_dir>/grid/runs/<run_id>/``:

* ``config.yaml``   the exact config of the run,
* ``rounds.csv``    per-round metrics,
* ``summary.json``  the run's 7.4 metrics (written last = "run finished").

A run whose ``summary.json`` already exists is skipped, so an interrupted
Colab session simply continues where it stopped.

Data: the sampled dataset, the global test set and the root set are built
once with the base seed, so every run is evaluated on the same test set.
The run seed (base seed + k) changes the client partition, the choice of
malicious clients, model initialisation and local training.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

from src.attacks import attack_from_config
from src.data.partition import partition_from_config
from src.data.preprocess import prepare_dataset
from src.fl.methods import build_method
from src.fl.pipeline import synthetic_bundle
from src.fl.server import make_fl_data, run_federated
from src.ledger import build_ledger
from src.metrics.summary import round_rows, summarize_run
from src.utils.config import save_config
from src.utils.io import get_logger, save_json, save_rows_csv, run_is_done
from src.utils.seed import set_seed

log = get_logger("runner")


def grid_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["results_dir"]) / "grid"


def run_dir(cfg: dict, spec) -> Path:
    return grid_dir(cfg) / "runs" / spec.run_id


class DataCache:
    """Builds the dataset once and the client partition once per (seed, alpha)."""

    def __init__(self, cfg: dict, synthetic: bool):
        self.cfg, self.synthetic = copy.deepcopy(cfg), synthetic
        self.bundle = None
        self._key, self._data = None, None

    def get(self, run_cfg: dict, alpha: float):
        if self.bundle is None:
            c = copy.deepcopy(self.cfg)
            self.bundle = synthetic_bundle(c) if self.synthetic else prepare_dataset(c, verbose=False)
        key = (run_cfg["seed"], float(alpha))
        if key != self._key:                      # keep only the current partition in memory
            part = partition_from_config(self.bundle.y_pool, self.bundle.class_names, run_cfg,
                                         alpha=alpha, verbose=False)
            self._key, self._data = key, make_fl_data(self.bundle, part)
        return self._data


def run_one(spec, cfg: dict, cache: DataCache, rounds: int | None = None) -> dict:
    """Run one grid cell, save its files and return its summary row."""
    run_cfg = spec.apply(cfg)
    if rounds is not None:
        run_cfg["fl"]["rounds"] = int(rounds)
    set_seed(run_cfg["seed"])
    data = cache.get(run_cfg, spec.alpha)
    attack, mal = attack_from_config(run_cfg, data.client_groups, data.benign_id)
    agg, admission = build_method(run_cfg, data.n_clients)
    out = run_dir(cfg, spec)
    ledger = None
    if run_cfg["aggregator"]["name"] == "proposed":
        path = out / "ledger.jsonl" if run_cfg["experiment"]["save_ledger"] else None
        ledger = build_ledger(run_cfg, path=path)
    t0 = time.perf_counter()
    res = run_federated(data, run_cfg, agg, attack=attack, admission=admission, ledger=ledger,
                        verbose=False)
    if ledger is not None:
        res["ledger_valid"] = ledger.verify()["valid"]
    summary = spec.as_dict()
    summary.update(malicious=sorted(int(m) for m in mal), wall_time_s=time.perf_counter() - t0)
    summary.update(summarize_run(res, mal, data.n_clients, run_cfg["experiment"]["final_window"]))
    save_config(run_cfg, out / "config.yaml")
    save_rows_csv(round_rows(res["history"]), out / "rounds.csv")
    save_json(summary, out / "summary.json")      # last: marks the run as finished
    return summary


def run_grid(cfg: dict, specs: list, synthetic: bool = False, rounds: int | None = None,
             max_runs: int | None = None, redo=()) -> dict:
    """Run every spec not finished yet (at most ``max_runs`` new ones).

    ``redo``: methods (e.g. ``["proposed:V5"]``) whose finished runs are run again
    (used while tuning V5: the baselines' results are kept).
    """
    redo = set(redo or ())
    e_rounds = cfg["experiment"].get("rounds")
    rounds = rounds if rounds is not None else e_rounds
    cache = DataCache(cfg, synthetic)
    todo = [s for s in specs
            if s.method in redo or not run_is_done(run_dir(cfg, s) / "summary.json")]
    log.info("%d runs in grid, %d already done, %d to run%s", len(specs), len(specs) - len(todo),
             len(todo), f" (limit {max_runs})" if max_runs else "")
    if max_runs is not None:
        todo = todo[:max_runs]
    t_start, done = time.perf_counter(), 0
    for i, spec in enumerate(todo, 1):
        s = run_one(spec, cfg, cache, rounds)
        done += 1
        elapsed = time.perf_counter() - t_start
        eta = elapsed / i * (len(todo) - i)
        log.info("[%d/%d] %s  acc=%.4f F1=%.4f  (%.0fs, ETA %.1f h)", i, len(todo), spec.run_id,
                 s["accuracy"], s["macro_f1"], s["wall_time_s"], eta / 3600)
    remaining = sum(1 for x in specs if not run_is_done(run_dir(cfg, x) / "summary.json"))
    return {"total": len(specs), "ran": done, "remaining": remaining}
