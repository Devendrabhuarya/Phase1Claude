"""Zone-based non-IID partition of the pool into 20 clients.

Three hidden network zones emulate different IoT environments
(A: DDoS/DoS, B: Recon/Spoofing/BruteForce, C: Mirai/Web dominant).

1. each attack class sends a share ``s`` of its rows to its home zone and spreads
   the rest over the other zones; ``s`` is solved so that on average
   ``zone_dominant_fraction`` of a zone's attack rows come from its dominant classes;
2. inside a zone each class is split over the clients with Dirichlet(alpha) shares;
3. each client gets a Benign share b ~ U(0.3, 0.5) of its data.

Partitioning always uses the 8-class labels (also for the binary task).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils import make_rng

BENIGN = "Benign"


@dataclass
class Partition:
    client_indices: list          # per client: indices into the pool
    client_zones: list            # per client: zone name

    @property
    def n_clients(self) -> int:
        return len(self.client_indices)


def _split(idx: np.ndarray, shares) -> list:
    shares = np.asarray(shares, dtype=float)
    cuts = np.round(np.cumsum(shares / shares.sum()) * len(idx)).astype(int)[:-1]
    return np.split(idx, cuts)


def _zone_shares(home, zones, weights, s) -> np.ndarray:
    if home is None:
        return weights.copy()
    h = zones.index(home)
    out = np.zeros(len(zones))
    others = [i for i in range(len(zones)) if i != h]
    out[others] = (1 - s) * weights[others] / weights[others].sum()
    out[h] = s
    return out


def _mean_dominance(s, counts, homes, zones, weights) -> float:
    dom, tot = np.zeros(len(zones)), np.zeros(len(zones))
    for c, n in counts.items():
        sh = _zone_shares(homes[c], zones, weights, s) * n
        tot += sh
        if homes[c] is not None:
            dom[zones.index(homes[c])] += sh[zones.index(homes[c])]
    return float(np.divide(dom, tot, out=np.zeros_like(dom), where=tot > 0).mean())


def partition(yf: np.ndarray, class_names, cfg: dict, seed: int) -> Partition:
    p = cfg["partition"]
    rng = make_rng(seed, 3)
    zones = list(p["zones"])
    n_per_zone = np.array([p["zones"][z]["n_clients"] for z in zones])
    weights = n_per_zone / n_per_zone.sum()
    homes = {c: None for c in class_names if c != BENIGN}
    for z in zones:
        for c in p["zones"][z]["dominant"]:
            homes[c] = z
    rows = {c: np.flatnonzero(yf == i) for i, c in enumerate(class_names)}
    counts = {c: len(rows[c]) for c in homes if len(rows[c])}

    lo, hi = 0.0, 1.0                          # bisection for the home share s
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _mean_dominance(mid, counts, homes, zones, weights) < \
            p["zone_dominant_fraction"] else (lo, mid)
    s = (lo + hi) / 2

    zone_rows = {z: {} for z in zones}
    for c in counts:
        for z, part in zip(zones, _split(rng.permutation(rows[c]), _zone_shares(homes[c], zones, weights, s))):
            zone_rows[z][c] = part

    attack, client_zones = [], []
    for z, k in zip(zones, n_per_zone):
        for _ in range(200):
            per = [[] for _ in range(k)]
            for part in zone_rows[z].values():
                for j, piece in enumerate(_split(part, rng.dirichlet(np.full(k, p["dirichlet_alpha"])))):
                    per[j].append(piece)
            per = [np.concatenate(x) for x in per]
            if min(map(len, per)) >= p["min_samples_per_client"]:
                break
        else:
            raise ValueError(f"zone {z}: a client got < {p['min_samples_per_client']} attack rows")
        attack += per
        client_zones += [z] * k

    b = rng.uniform(*p["benign_fraction"], size=len(attack))
    a = np.array([len(x) for x in attack], dtype=float)
    need = a * b / (1 - b)
    benign = rng.permutation(rows[BENIGN])
    if need.sum() > len(benign):                 # not enough Benign: thin attack rows equally
        keep = len(benign) / need.sum()
        attack = [rng.choice(x, int(len(x) * keep), replace=False) for x in attack]
        need = np.array([len(x) for x in attack]) * b / (1 - b)
    need = np.maximum(1, np.floor(need).astype(int))
    starts = np.concatenate([[0], np.cumsum(need)])
    clients = [np.sort(np.concatenate([att, benign[starts[i]:starts[i + 1]]]))
               for i, att in enumerate(attack)]
    return Partition(clients, client_zones)


def client_table(part: Partition, yf: np.ndarray, class_names) -> pd.DataFrame:
    k = len(class_names)
    df = pd.DataFrame([np.bincount(yf[i], minlength=k) for i in part.client_indices],
                      columns=list(class_names), index=[f"c{i:02d}" for i in range(part.n_clients)])
    df.insert(0, "zone", part.client_zones)
    df["total"] = df[list(class_names)].sum(axis=1)
    return df
