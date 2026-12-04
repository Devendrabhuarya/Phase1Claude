"""Aggregation rules: FedAvg, Trimmed Mean, Multi-Krum, FLTrust and the proposed method.

Interface: ``aggregate(updates, ids, ctx) -> (update, info)`` where ``updates`` is
the (n x d) matrix of this round's client updates, ``ids`` their client ids and
``ctx`` holds ``round``, ``n_samples`` (tensor) and ``root_update`` (callable
returning the server's root update g0, computed only when asked for).
``excluded(round)`` returns clients that must not train this round.

Proposed: **RTA — Reputation-gated Trust-weighted Aggregation**

1. median-norm clipping: no update may be longer than this round's median norm
   (bounds scaling-type attacks);
2. trust from the server's clean root update g0 (FLTrust idea, Cao et al.,
   NDSS 2021): TS_i = ReLU(cos(u_i, g0));
3. **relative, saturating trust** rel_i = min(1, TS_i / median_j TS_j) and
   aggregate = sum_i n_i rel_i u_i / sum_i n_i rel_i (sample counts n_i capped at
   2x the median). Unlike FLTrust, updates keep their own length and every
   client at or above the median trust gets its full FedAvg weight, so honest
   non-IID clients are not down-weighted (FLTrust rescales all updates to
   ||g0|| and weights by raw cosine, which costs accuracy on clean data);
4. reputation r_i <- beta r_i + (1 - beta) rel_i. A client with r_i < tau is
   quarantined (it does not train); the k-th quarantine lasts
   quarantine_rounds * 2^(k-1) rounds, then it returns with r_i = release_value.
   At most max_quarantine_fraction of the clients are quarantined at once.
   Judging clients over many rounds follows FLDetector (Zhang et al., KDD 2022):
   once attackers are out, aggregation is effectively FedAvg over honest clients.

``proposed_norep`` = steps 1-3 only (ablation: is the reputation loop needed?).

New: **CW-RTA - Class-wise RTA** (``proposed_cw``). RTA judges a client by one cosine
over the whole model. In a multi-class IDS the output layer has one row (weights +
bias) per class, and that row is exactly what a client teaches the model about that
class. CW-RTA keeps RTA steps 1 and 4 and changes steps 2-3:

2'. body trust b_i = ReLU(cos(body_i, g0_body)) over every layer except the output
    layer; class trust s_ic = ReLU(cos(row_ic, g0_row_c)) per class c; the class score
    of a client is the mean of s_ic weighted by how much it changed each row,
    a_ic = ||row_ic|| / sum_c ||row_ic||. Client trust TS_i = min(b_i, sum_c a_ic s_ic):
    a client must agree with the root both on the features and on the class decisions
    it actually changed (label flipping can leave the body plausible but turns the rows
    of the flipped classes against g0);
3'. relative trust rel_i = min(1, TS_i / median TS) as in RTA, used for the body and for
    the reputation; each output row c is aggregated separately with weights
    n_i * rel_i * rel_ic, rel_ic = min(1, s_ic / median_j s_jc), so the decision row of
    a class is learned from the clients that agree with the root on that class.

No new hyper-parameters: CW-RTA uses the ``proposed`` config section.
"""

from __future__ import annotations

import math

import torch

METHODS = ("fedavg", "trimmed_mean", "multikrum", "fltrust", "proposed", "proposed_norep",
           "proposed_cw", "v5")
#: every method can also run with the blockchain layer: add "_bc" (see src/chain.py)
BC_METHODS = tuple(f"{m}_bc" for m in METHODS if m != "proposed_norep")


class Aggregator:
    needs_root = False

    def __init__(self, cfg: dict, n_clients: int):
        self.cfg, self.n_clients = cfg, n_clients

    def excluded(self, rnd: int) -> set:
        return set()

    def aggregate(self, updates, ids, ctx):
        raise NotImplementedError


class FedAvg(Aggregator):
    def aggregate(self, updates, ids, ctx):
        w = ctx["n_samples"] / ctx["n_samples"].sum()
        return (w[:, None] * updates).sum(0), {"selected": list(ids)}


class TrimmedMean(Aggregator):
    """Coordinate-wise trimmed mean (Yin et al., ICML 2018)."""

    def aggregate(self, updates, ids, ctx):
        n = len(updates)
        k = min(int(math.floor(self.cfg["aggregators"]["trimmed_mean_beta"] * n)), (n - 1) // 2)
        s, _ = torch.sort(updates, dim=0)
        return s[k:n - k].mean(0), {"selected": None}


class MultiKrum(Aggregator):
    """Multi-Krum (Blanchard et al., NeurIPS 2017): mean of the n - f lowest Krum scores."""

    def aggregate(self, updates, ids, ctx):
        n = len(updates)
        f = min(int(self.cfg["aggregators"]["multikrum_f_fraction"] * n), max(0, (n - 3) // 2))
        k = min(max(1, n - f - 2), n - 1)
        d2 = torch.cdist(updates.double(), updates.double()) ** 2
        d2.fill_diagonal_(float("inf"))
        scores = torch.topk(d2, k, dim=1, largest=False).values.sum(1)
        keep = sorted(torch.argsort(scores)[:n - f].tolist())
        return updates[keep].mean(0), {"selected": [ids[i] for i in keep]}


def cosine(updates: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return (updates @ ref) / (updates.norm(dim=1) * ref.norm()).clamp_min(1e-12)


def relative(ts: torch.Tensor) -> torch.Tensor:
    """min(1, ts / median(ts)); all zeros when the median is not positive."""
    med = float(ts.median())
    return torch.clamp(ts / med, max=1.0) if med > 0 else torch.zeros_like(ts)


class FLTrust(Aggregator):
    """FLTrust (Cao et al., NDSS 2021): ReLU-cosine trust to g0, updates rescaled to ||g0||."""

    needs_root = True

    def aggregate(self, updates, ids, ctx):
        g0 = ctx["root_update"]().to(updates.dtype)
        ts = torch.relu(cosine(updates, g0))
        if ts.sum() <= 0:
            return torch.zeros_like(g0), {"selected": [], "scores": dict.fromkeys(ids, 0.0)}
        scaled = updates * (g0.norm() / updates.norm(dim=1).clamp_min(1e-12))[:, None]
        return (ts[:, None] * scaled).sum(0) / ts.sum(), \
            {"selected": [i for i, t in zip(ids, ts.tolist()) if t > 0],
             "scores": dict(zip(ids, ts.tolist()))}


class Proposed(Aggregator):
    """RTA: reputation-gated trust-weighted aggregation (see module docstring)."""

    needs_root = True

    def __init__(self, cfg: dict, n_clients: int, reputation: bool | None = None):
        super().__init__(cfg, n_clients)
        p = cfg["proposed"]
        self.p = p
        self.use_rep = p["reputation"] if reputation is None else reputation
        self.rep = {c: p["rep_init"] for c in range(n_clients)}
        self.q_until = {}                       # client -> last quarantined round
        self.offences = {}                      # client -> times quarantined
        self.max_q = int(p["max_quarantine_fraction"] * n_clients)
        self.events = []                        # (round, client, "quarantined" | "released")

    def excluded(self, rnd: int) -> set:
        for c in [c for c, r in self.q_until.items() if r < rnd]:
            del self.q_until[c]
            self.rep[c] = self.p["release_value"]
            self.events.append((rnd, c, "released"))
        return set(self.q_until)

    @staticmethod
    def _clip_and_weights(updates, ctx):
        """Step 1 (median-norm clipping); FedAvg weights with sample counts capped at 2x median."""
        norms = updates.norm(dim=1)
        updates = updates * torch.clamp(norms.median() / norms.clamp_min(1e-12), max=1.0)[:, None]
        n = ctx["n_samples"].to(updates.dtype)
        w = torch.minimum(n, 2 * n.median())
        return updates, w / w.sum()

    def aggregate(self, updates, ids, ctx):
        updates, w = self._clip_and_weights(updates, ctx)
        info = {"selected": list(ids), "newly_quarantined": []}
        g0 = ctx["root_update"]().to(updates.dtype)
        ts = torch.relu(cosine(updates, g0))
        rel = relative(ts)
        if rel.sum() <= 0:                      # nobody aligned with the root: follow g0
            agg = g0.clone()
        else:
            agg = ((w * rel)[:, None] * updates).sum(0) / (w * rel).sum()
        return self._reputation(agg, ids, rel.tolist(), ctx, info)

    def _reputation(self, agg, ids, scores, ctx, info):
        """Step 4: reputation EMA and escalating quarantine."""
        p = self.p
        if not self.use_rep:
            return agg, info
        below = []
        for c, s in zip(ids, scores):
            self.rep[c] = p["rep_beta"] * self.rep[c] + (1 - p["rep_beta"]) * s
            if self.rep[c] < p["rep_threshold"]:
                below.append(c)
        below.sort(key=lambda c: self.rep[c])
        free = max(0, self.max_q - len(self.q_until))
        for c in below[free:]:                  # no free quarantine slot: hold at tau
            self.rep[c] = p["rep_threshold"]
        for c in below[:free]:                  # repeat offenders stay out longer (x2 each time)
            self.offences[c] = self.offences.get(c, 0) + 1
            self.q_until[c] = ctx["round"] + p["quarantine_rounds"] * 2 ** (self.offences[c] - 1)
            self.events.append((ctx["round"], c, "quarantined"))
        info.update(newly_quarantined=below[:free], scores=dict(zip(ids, scores)))
        return agg, info


class ClassWiseRTA(Proposed):
    """CW-RTA: class-wise trust on the output layer (see module docstring)."""

    def __init__(self, cfg: dict, n_clients: int):
        super().__init__(cfg, n_clients)
        self.hidden = cfg["model"]["hidden_sizes"][-1]

    def class_rows(self, ctx, d: int) -> torch.Tensor:
        """(C, H+1) indices of each class's output row (weights, then bias) in the flat vector."""
        sl = ctx["final_layer"]
        start, length, h = sl.start, sl.stop - sl.start, self.hidden
        assert sl.stop == d and length % (h + 1) == 0, "output layer layout not as expected"
        c = length // (h + 1)
        w = start + torch.arange(c * h).reshape(c, h)
        b = start + c * h + torch.arange(c)[:, None]
        return torch.cat([w, b], dim=1)

    def aggregate(self, updates, ids, ctx):
        updates, w = self._clip_and_weights(updates, ctx)
        info = {"selected": list(ids), "newly_quarantined": []}
        g0 = ctx["root_update"]().to(updates.dtype)
        rows = self.class_rows(ctx, updates.shape[1])
        body = torch.ones(updates.shape[1], dtype=torch.bool)
        body[rows.flatten()] = False
        b = torch.relu(cosine(updates[:, body], g0[body]))             # body trust (n,)
        U, G = updates[:, rows], g0[rows]                               # (n, C, H+1), (C, H+1)
        s = torch.relu((U * G).sum(-1) / (U.norm(dim=-1) * G.norm(dim=-1)).clamp_min(1e-12))
        a = U.norm(dim=-1)
        a = a / a.sum(1, keepdim=True).clamp_min(1e-12)                 # share of change per class
        ts = torch.minimum(b, (a * s).sum(1))
        rel = relative(ts)
        if rel.sum() <= 0:                      # nobody aligned with the root: follow g0
            agg = g0.clone()
        else:
            agg = ((w * rel)[:, None] * updates).sum(0) / (w * rel).sum()
            for c in range(rows.shape[0]):     # each class row from the clients trusted on it
                wc = w * rel * relative(s[:, c])
                if wc.sum() > 0:
                    agg[rows[c]] = (wc[:, None] * U[:, c]).sum(0) / wc.sum()
        info["class_trust"] = dict(zip(ids, s.tolist()))
        return self._reputation(agg, ids, rel.tolist(), ctx, info)


def build_aggregator(name: str, cfg: dict, n_clients: int) -> Aggregator:
    table = {"fedavg": FedAvg, "trimmed_mean": TrimmedMean, "multikrum": MultiKrum,
             "fltrust": FLTrust, "proposed": Proposed}
    if name == "proposed_norep":
        return Proposed(cfg, n_clients, reputation=False)
    if name == "proposed_cw":
        return ClassWiseRTA(cfg, n_clients)
    if name.endswith("_bc"):                    # method + blockchain layer (src/chain.py)
        from src.chain import ChainLog, chain_rep
        inner = build_aggregator(name[:-3], cfg, n_clients)
        if isinstance(inner, Proposed) and inner.use_rep:
            return chain_rep(type(inner))(cfg, n_clients)     # level 2: on-chain reputation
        return ChainLog(inner, cfg, n_clients)                # level 1: audit log only
    if name == "v5":
        from src.v5 import V5                      # earlier method, kept separate from RTA
        return V5(cfg, n_clients)
    if name not in table:
        raise ValueError(f"unknown method '{name}'. Choose from {METHODS}")
    return table[name](cfg, n_clients)
