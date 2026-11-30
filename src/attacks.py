"""Poisoning attacks and malicious-client selection.

| attack     | malicious clients send                                               |
|------------|----------------------------------------------------------------------|
| label_flip | honest training on data whose attack labels are set to Benign       |
| sign_flip  | -scale * update                                                     |
| alie       | mu - z*sigma of the benign updates (Baruch et al., NeurIPS 2019)    |
| minmax     | mu - gamma*std, largest gamma whose distance to every benign update |
|            | stays within the largest benign pairwise distance                   |
|            | (Shejwalkar & Houmansadr, NDSS 2021)                                |

ALIE and Min-Max are omniscient: they see this round's benign updates and all
attackers send the same vector. Attackers are spread evenly over the zones.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import torch

from src.utils import make_rng

ATTACKS = ("none", "sign_flip", "label_flip", "alie", "minmax")


def select_malicious(client_zones, fraction: float, seed: int) -> list:
    """round(fraction * n) attackers, taken from the zones in turn (spread placement)."""
    n_mal = int(round(fraction * len(client_zones)))
    rng = make_rng(seed, 6)
    pools = [list(rng.permutation([i for i, z in enumerate(client_zones) if z == zone]))
             for zone in sorted(set(client_zones))]
    chosen = []
    while len(chosen) < n_mal and any(pools):
        for p in pools:
            if p and len(chosen) < n_mal:
                chosen.append(int(p.pop(0)))
    return sorted(chosen)


def poison_data(attack: str, X: np.ndarray, y: np.ndarray, benign_id: int = 0):
    """Data poisoning (once, before training). Only label_flip changes the data."""
    if attack == "label_flip":
        y = np.where(y != benign_id, benign_id, y)
    return X, y


def alie_z(n: int, f: int) -> float:
    s = math.floor(n / 2 + 1) - f
    return NormalDist().inv_cdf(min(max((n - s) / n, 1e-6), 1 - 1e-6))


def poison_updates(attack: str, updates: torch.Tensor, mal: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Model poisoning of the malicious rows (``mal`` = boolean mask) of the update matrix."""
    if attack in ("none", "label_flip") or not mal.any() or mal.all():
        return updates
    a = cfg["attacks"]
    out = updates.clone()
    benign = updates[~mal].double()
    if attack == "sign_flip":
        out[mal] = -a["sign_flip_scale"] * updates[mal]
    elif attack == "alie":
        z = a["alie_z"] if a["alie_z"] is not None else alie_z(len(updates), int(mal.sum()))
        out[mal] = (benign.mean(0) - z * benign.std(0, unbiased=False)).to(updates.dtype)
    elif attack == "minmax":
        mu, p = benign.mean(0), benign.std(0, unbiased=False)
        limit = torch.cdist(benign, benign).max()
        gamma, step, ok = a["minmax_gamma_init"], a["minmax_gamma_init"] / 2, 0.0
        while abs(ok - gamma) > a["minmax_tol"]:
            if (benign - (mu - gamma * p)).norm(dim=1).max() <= limit:
                ok, gamma = gamma, gamma + step
            else:
                gamma -= step
            step /= 2
        out[mal] = (mu - ok * p).to(updates.dtype)
    else:
        raise ValueError(f"unknown attack '{attack}'")
    return out
