"""V5: the earlier proposed method (Phase1Claude, stage 11), ported for a fair comparison.

Runs on exactly the same data, clients, rounds and attacks as RTA. RTA's code and
config are not used or changed here; V5 has its own ``v5`` config section.

Per round:

1. ABAC admission. Each client must be registered, run firmware >= the minimum,
   have checked in recently, have reputation >= tau and not be quarantined.
   Four unauthorized join attempts are injected every round (unregistered, stale
   firmware, expired) and must be blocked. The rule is the v1 PyCasbin policy,
   written in plain Python here so no extra package is needed.
2. Median-norm clipping.
3. Cohorts: agglomerative clustering (average linkage) of the final-layer
   updates by cosine distance, K in {2, 3} chosen by silhouette, cohorts smaller
   than 6 merged into the nearest.
4. Per cohort: Multi-Krum (f = floor((n - 3) / 2)), then FLTrust trust scores.
5. Between cohorts: drop cohorts with cos(cohort update, g0) <= 0, weight the
   rest by total trust, cap any cohort at 50 % (water-filling). If every cohort
   is dropped, apply g0 and skip the reputation update.
6. Reputation (stage-11 settings): relative scores (x0.5 if Multi-Krum dropped
   the client, 0 if its cohort was dropped), EMA beta 0.8, quarantine 5 rounds
   below tau = 0.3, release at 0.5 with 3 grace rounds, at most 40 % quarantined.
7. Hash-chain ledger: one block per round with the SHA-256 of every update, their
   Merkle root, the cohorts, scores and quarantine events; verified at the end.

Deviation from v1: the root set is the shared 500 rows (v1 gave V5 2000), so
every method trains and is evaluated on identical data.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from src.aggregators import Aggregator, cosine


# ------------------------------------------------------------------ ledger


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merkle_root(leaves: list) -> str:
    level = leaves or [_sha(b"")]
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
        level = [_sha((a + b).encode()) for a, b in zip(level[::2], level[1::2])]
    return level[0]


class Ledger:
    """Append-only hash chain; each block stores the previous block's hash."""

    def __init__(self):
        self.blocks, self.append_s = [], []

    def append(self, record: dict) -> None:
        t0 = time.perf_counter()
        prev = self.blocks[-1]["hash"] if self.blocks else "0" * 64
        body = json.dumps(record, sort_keys=True, default=str)
        self.blocks.append({"prev": prev, "body": body, "hash": _sha((prev + body).encode())})
        self.append_s.append(time.perf_counter() - t0)

    def verify(self) -> bool:
        prev = "0" * 64
        for b in self.blocks:
            if b["prev"] != prev or b["hash"] != _sha((b["prev"] + b["body"]).encode()):
                return False
            prev = b["hash"]
        return True


# ------------------------------------------------------------------ helpers


def form_cohorts(feats: torch.Tensor, ks, min_size: int) -> np.ndarray:
    n = len(feats)
    if n < 2 * min_size:
        return np.zeros(n, dtype=int)
    f = feats.double()
    f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
    d = (1 - f @ f.T).clamp(0, 2).numpy()
    np.fill_diagonal(d, 0)
    d = (d + d.T) / 2
    best, best_s = None, -np.inf
    for k in ks:
        if 2 <= k <= n - 1:
            lab = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                          linkage="average").fit_predict(d)
            s = silhouette_score(d, lab, metric="precomputed")
            if s > best_s:
                best, best_s = lab, s
    lab = best.copy()
    while True:                                   # merge too-small cohorts into the nearest
        ids, counts = np.unique(lab, return_counts=True)
        if len(ids) <= 1 or counts.min() >= min_size:
            break
        small = ids[np.argmin(counts)]
        m = lab == small
        lab[m] = min((c for c in ids if c != small), key=lambda c: d[np.ix_(m, lab == c)].mean())
    return np.unique(lab, return_inverse=True)[1]


def multikrum(U: torch.Tensor) -> list:
    n = len(U)
    if n <= 2:
        return list(range(n))
    f = max(0, (n - 3) // 2)
    k = min(max(1, n - f - 2), n - 1)
    d2 = torch.cdist(U.double(), U.double()) ** 2
    d2.fill_diagonal_(float("inf"))
    scores = torch.topk(d2, k, dim=1, largest=False).values.sum(1)
    return sorted(torch.argsort(scores)[:n - f].tolist())


def capped_weights(raw: np.ndarray, cap: float) -> np.ndarray:
    k = len(raw)
    if k * cap < 1:
        return np.full(k, 1 / k)
    w, fixed = raw / raw.sum(), np.zeros(k, dtype=bool)
    while (w > cap + 1e-12).any():
        fixed |= w > cap + 1e-12
        w = np.where(fixed, cap, 0.0)
        free = ~fixed
        if free.any():
            w[free] = (1 - cap * fixed.sum()) * raw[free] / raw[free].sum()
    return w


# ------------------------------------------------------------------ V5


class V5(Aggregator):
    def __init__(self, cfg: dict, n_clients: int):
        super().__init__(cfg, n_clients)
        p = self.p = cfg["v5"]
        self.rep = {c: p["rep_init"] for c in range(n_clients)}
        self.q_until, self.grace_until = {}, {}
        self.max_q = int(p["max_quarantine_fraction"] * n_clients)
        firmware = p["registered_firmware"]
        self.registry = {c: {"firmware": firmware[c % len(firmware)], "last_seen": 0}
                         for c in range(n_clients)}
        self.intruders = self.intruders_blocked = self.fallbacks = 0
        self.ledger = Ledger()

    # ---- ABAC ----------------------------------------------------------
    def _permit(self, attrs, rnd: int, c=None) -> bool:
        p = self.p
        if attrs is None:                                         # unregistered identity
            return False
        fw = tuple(int(x) for x in attrs["firmware"].split("."))
        ok = fw >= tuple(int(x) for x in p["min_firmware"].split("."))
        ok &= rnd - attrs["last_seen"] <= p["freshness_window"]
        if c is not None:
            ok &= self.rep[c] >= p["rep_threshold"] and c not in self.q_until
        return bool(ok)

    def excluded(self, rnd: int) -> set:
        p = self.p
        for c in [c for c, r in self.q_until.items() if r < rnd]:   # release on probation
            del self.q_until[c]
            self.rep[c] = p["release_value"]
            self.grace_until[c] = rnd + p["grace_rounds"]
        for c in self.registry:
            self.registry[c]["last_seen"] = rnd                     # authenticated check-in
        attempts = [None, {"firmware": p["stale_firmware"], "last_seen": rnd},
                    {"firmware": p["min_firmware"], "last_seen": rnd - p["freshness_window"] - 10},
                    None][:p["n_intruders"]]
        self.intruders += len(attempts)
        self.intruders_blocked += sum(not self._permit(a, rnd) for a in attempts)
        return {c for c in self.registry if not self._permit(self.registry[c], rnd, c)}

    # ---- aggregation ---------------------------------------------------
    def aggregate(self, updates, ids, ctx):
        p = self.p
        n = len(updates)
        norms = updates.norm(dim=1)
        updates = updates * torch.clamp(norms.median() / norms.clamp_min(1e-12), max=1.0)[:, None]
        g0 = ctx["root_update"]().to(updates.dtype)
        labels = form_cohorts(updates[:, ctx["final_layer"]], p["k_candidates"], p["min_cohort_size"])

        mk_kept, trust, c_upd, c_trust, members = set(), {}, {}, {}, {}
        for k in sorted(set(labels.tolist())):
            pos = np.flatnonzero(labels == k)
            keep = multikrum(updates[pos])
            U = updates[pos[keep]]
            ts = torch.relu(cosine(U, g0))
            for j, t in zip(pos[keep], ts.tolist()):
                mk_kept.add(ids[j])
                trust[ids[j]] = t
            if ts.sum() <= 0:
                continue
            scaled = U * (g0.norm() / U.norm(dim=1).clamp_min(1e-12))[:, None]
            upd = (ts[:, None] * scaled).sum(0) / ts.sum()
            if float(cosine(upd[None], g0)) <= 0:             # cohort misaligned with root
                continue
            c_upd[k], c_trust[k] = upd, float(ts.sum())
            members[k] = [ids[j] for j, t in zip(pos[keep], ts.tolist()) if t > 0]

        ok = sorted(c_upd)
        if ok:
            w = capped_weights(np.array([c_trust[k] for k in ok]), p["cohort_weight_cap"])
            agg = sum(float(wk) * c_upd[k] for wk, k in zip(w, ok))
            selected = sorted(c for k in ok for c in members[k])
        else:                                                  # every cohort dropped
            agg, selected = g0.clone(), []
            self.fallbacks += 1

        newly = []
        if ok:                                                 # relative reputation scores
            all_ts = torch.relu(cosine(updates, g0)).tolist()
            pos_ts = [all_ts[ids.index(c)] for c in selected if all_ts[ids.index(c)] > 0]
            ref = float(np.median(pos_ts)) if pos_ts else 0.0
            below = []
            for i, c in enumerate(ids):
                s = 0.0
                if ref > 0 and int(labels[i]) in c_upd:
                    s = min(1.0, all_ts[i] / ref) * (1.0 if c in mk_kept else p["mk_dropped_factor"])
                self.rep[c] = p["rep_beta"] * self.rep[c] + (1 - p["rep_beta"]) * s
                if self.rep[c] < p["rep_threshold"]:
                    if ctx["round"] < self.grace_until.get(c, 0):
                        self.rep[c] = p["rep_threshold"]       # probation grace
                    else:
                        below.append(c)
            below.sort(key=lambda c: self.rep[c])
            free = max(0, self.max_q - len(self.q_until))
            for c in below[free:]:
                self.rep[c] = p["rep_threshold"]               # no free slot: hold at tau
            for c in below[:free]:
                self.q_until[c] = ctx["round"] + p["quarantine_rounds"]
                newly.append(c)

        self.ledger.append({
            "round": ctx["round"], "clients": list(ids),
            "merkle_root": merkle_root([_sha(u.numpy().tobytes()) for u in updates]),
            "cohorts": {int(c): int(k) for c, k in zip(ids, labels)},
            "selected": selected, "newly_quarantined": newly,
            "aggregate_hash": _sha(agg.numpy().tobytes())})
        return agg, {"selected": selected, "newly_quarantined": newly}

    def summary(self) -> dict:
        return {"abac_block_rate": self.intruders_blocked / self.intruders if self.intruders else np.nan,
                "cohort_fallback_rounds": self.fallbacks,
                "ledger_valid": self.ledger.verify(),
                "ledger_append_ms": 1e3 * float(np.mean(self.ledger.append_s or [0]))}
