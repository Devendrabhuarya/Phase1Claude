"""Federated simulation (sequential, plain PyTorch) and the centralized upper bound."""

from __future__ import annotations

import time

import numpy as np
import torch

from src.aggregators import build_aggregator
from src.attacks import poison_data, poison_updates, select_malicious
from src.data import Data
from src.model import (build_model, get_weights, metrics, predict_proba, set_weights,
                       steps_per_round, train_local)
from src.partition import Partition
from src.utils import make_rng


def _seed(seed: int, *parts: int) -> int:
    return int(make_rng(seed, *parts).integers(2**31 - 1))


def evaluate(model, w, data: Data, cfg: dict, full: bool = True) -> dict:
    set_weights(model, w)
    return metrics(data.y_test, predict_proba(model, data.X_test, cfg["fl"]["eval_batch_size"]),
                   data.class_names, full=full)


def run_federated(data: Data, part: Partition, cfg: dict, method: str, attack: str = "none",
                  fraction: float = 0.0, seed: int | None = None, rounds: int | None = None,
                  verbose: bool = False) -> dict:
    """One FL run. Returns ``{"history": [...], "malicious": [...], "summary": {...}}``."""
    seed = cfg["seed"] if seed is None else seed
    rounds = rounds or cfg["fl"]["rounds"]
    n = part.n_clients
    malicious = select_malicious(part.client_zones, fraction, seed) if attack != "none" else []
    mal = set(malicious)
    X = [data.X_pool[i] for i in part.client_indices]
    y = [data.y_pool[i] for i in part.client_indices]
    for c in mal:
        X[c], y[c] = poison_data(attack, X[c], y[c])
    sizes = torch.tensor([len(v) for v in y], dtype=torch.float32)
    root_steps = int(round(np.mean([steps_per_round(len(v), cfg) for v in y])))

    torch.manual_seed(seed)
    model = build_model(data.n_features, data.n_classes, cfg)
    w = get_weights(model)
    n_last = sum(p.numel() for p in list(model.parameters())[-2:])   # last layer weight + bias
    final_layer = slice(len(w) - n_last, len(w))
    agg = build_aggregator(method, cfg, n)
    history = []
    for rnd in range(1, rounds + 1):
        excluded = agg.excluded(rnd)
        active = [c for c in range(n) if c not in excluded]
        t0 = time.perf_counter()
        updates = []
        for c in active:
            set_weights(model, w)
            train_local(model, X[c], y[c], data.n_classes, cfg, _seed(seed, 4, rnd, c))
            updates.append(get_weights(model) - w)
        t_clients = time.perf_counter() - t0
        t1 = time.perf_counter()
        if updates:
            U = torch.stack(updates)
            U = poison_updates(attack, U, torch.tensor([c in mal for c in active]), cfg)
            root = {}

            def root_update(_w=w, _rnd=rnd):
                if "g0" not in root:
                    set_weights(model, _w)
                    train_local(model, data.X_root, data.y_root, data.n_classes, cfg,
                                _seed(seed, 4, _rnd, 10_000), steps=root_steps)
                    root["g0"] = get_weights(model) - _w
                return root["g0"]

            ctx = {"round": rnd, "n_samples": sizes[active], "root_update": root_update,
                   "final_layer": final_layer}
            update, info = agg.aggregate(U, active, ctx)
            w = w + update
        else:
            info = {"selected": []}
        row = {"round": rnd, "n_active": len(active), "time_clients_s": t_clients,
               "time_server_s": time.perf_counter() - t1}
        if hasattr(agg, "commit"):                 # blockchain record (proposed_bc), timed apart
            agg.commit(rnd, w)
            row.update(agg.round_stats)
        # probability metrics (AUC, log loss, ...) only where the headline mean is taken
        row.update(evaluate(model, w, data, cfg, full=rnd > rounds - cfg["fl"]["final_window"]))
        if mal:
            row["attackers_excluded"] = len(excluded & mal) / len(mal)
        honest = n - len(mal)
        row["honest_excluded"] = len(excluded - mal) / honest if honest else 0.0
        history.append(row)
        if verbose:
            print(f"round {rnd:3d}  acc={row['accuracy']:.4f}  F1={row['macro_f1']:.4f}  "
                  f"active={len(active)}  ({t_clients:.1f}s)", flush=True)
    summary = summarize(history, cfg["fl"]["final_window"])
    if hasattr(agg, "summary"):                    # method-specific extras (V5: ABAC, ledger)
        summary.update(agg.summary())
    return {"history": history, "malicious": malicious, "summary": summary}


def summarize(history: list, window: int) -> dict:
    """Headline = mean of the last ``window`` rounds (curves oscillate round to round)."""
    tail = history[-window:]
    skip = {"round", "n_active", "time_clients_s", "time_server_s", "attackers_excluded",
            "honest_excluded"}
    keys = [k for k in history[-1] if k not in skip]
    out = {k: float(np.mean([h[k] for h in tail if k in h])) for k in keys}
    out["accuracy_last"] = history[-1]["accuracy"]
    out["macro_f1_last"] = history[-1]["macro_f1"]
    if "attackers_excluded" in history[-1]:
        out["attackers_excluded"] = float(np.mean([h["attackers_excluded"] for h in tail]))
    out["honest_excluded"] = float(np.mean([h["honest_excluded"] for h in history]))
    out["time_per_round_s"] = float(np.mean([h["time_clients_s"] + h["time_server_s"]
                                             for h in history]))
    out["server_time_ms"] = 1e3 * float(np.mean([h["time_server_s"] for h in history]))
    return out


def run_centralized(data: Data, cfg: dict, seed: int, epochs: int) -> dict:
    """Same model and training settings on the whole pool at once (upper bound)."""
    torch.manual_seed(seed)
    model = build_model(data.n_features, data.n_classes, cfg)
    t0 = time.perf_counter()
    train_local(model, data.X_pool, data.y_pool, data.n_classes, cfg, seed, epochs=epochs)
    out = metrics(data.y_test, predict_proba(model, data.X_test, cfg["fl"]["eval_batch_size"]),
                  data.class_names)
    out["time_s"] = time.perf_counter() - t0
    return out
