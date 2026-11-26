"""Per-run summary of the Architecture README 7.4 metrics (Stage 10).

``summarize_run`` turns the per-round history from ``run_federated`` into one
flat dict (one row of the results table); ``round_rows`` keeps the scalar
per-round values for ``rounds.csv``.
"""

from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np

#: History keys that are not scalar (kept out of rounds.csv or JSON-encoded).
_SKIP = {"info", "abac_decisions", "reputation", "denied_clients", "block_hash"}
_JSON = {"newly_quarantined", "released"}


def _mean(values: Iterable) -> float:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")


def round_rows(history: list) -> list:
    """Scalar per-round values (lists such as quarantined ids are JSON strings)."""
    rows = []
    for h in history:
        row = {}
        for k, v in h.items():
            if k in _SKIP:
                continue
            row[k] = json.dumps(v) if k in _JSON else v
        rows.append(row)
    return rows


def quarantine_stats(history: list, malicious: set, n_clients: int) -> dict:
    """Rounds until attacker quarantine and false-quarantine rate (7.4 Reputation)."""
    first = {}
    for h in history:
        for c in h.get("newly_quarantined", []):
            first.setdefault(int(c), h["round"])
    mal_rounds = [first[c] for c in malicious if c in first]
    honest = [c for c in range(n_clients) if c not in malicious]
    false_q = [c for c in honest if c in first]
    return {
        "attackers_quarantined_frac": len(mal_rounds) / len(malicious) if malicious else float("nan"),
        "rounds_to_quarantine": float(np.mean(mal_rounds)) if mal_rounds else float("nan"),
        "false_quarantine_rate": len(false_q) / len(honest) if honest else float("nan"),
    }


def summarize_run(res: dict, malicious, n_clients: int, window: int = 5) -> dict:
    """One flat row of 7.4 metrics for a finished run.

    * detection (accuracy, macro-F1, MCC, per-class recall, attack success rate):
      ``<metric>`` = mean over the last ``window`` evaluated rounds,
      ``<metric>_last`` = value of the final round;
    * screening TPR / FPR and cohort ARI: mean over rounds;
    * ABAC block rate, quarantine statistics, server time per round, ledger times.
    """
    history = res["history"]
    malicious = set(int(m) for m in malicious)
    evaluated = [h for h in history if "accuracy" in h]
    tail = evaluated[-window:] if window else evaluated[-1:]
    det_keys = [k for k in evaluated[-1] if k in ("accuracy", "macro_f1", "mcc", "attack_success_rate")
                or k.startswith("recall_")]
    out = {}
    for k in det_keys:
        out[k] = _mean(h[k] for h in tail)
        out[f"{k}_last"] = float(evaluated[-1][k])
    out.update(
        screen_tpr=_mean(h.get("screen_tpr") for h in history),
        screen_fpr=_mean(h.get("screen_fpr") for h in history),
        cohort_ari=_mean(h.get("cohort_ari") for h in history),
        server_time_s=_mean(h["time_server_s"] for h in history),
        client_time_s=_mean(h["time_clients_s"] for h in history),
        n_rounds=len(history),
        n_malicious=len(malicious),
    )
    if "intruders" in history[0]:
        tried = sum(h["intruders"] for h in history)
        blocked = sum(h["intruders_blocked"] for h in history)
        out["abac_block_rate"] = blocked / tried if tried else float("nan")
        out["mean_admitted"] = _mean(h["n_admitted"] for h in history)
        out["empty_rounds"] = sum(1 for h in history if h["n_admitted"] == 0)
        out.update(quarantine_stats(history, malicious, n_clients))
    ledger = res.get("ledger")
    if ledger is not None and getattr(ledger, "timings", None):
        out["ledger_append_ms"] = 1e3 * _mean(ledger.timings["append_s"])
        if ledger.timings["verify_s"]:
            out["ledger_verify_ms"] = 1e3 * ledger.timings["verify_s"][-1]
        out["ledger_valid"] = bool(res.get("ledger_valid", True))
    return out
