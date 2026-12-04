"""Blockchain layer for RTA: on-chain audit log (option 1) + on-chain reputation (option 2).

``proposed_bc`` = RTA whose step 4 (reputation EMA + escalating quarantine) is run by
the ``FLAudit`` smart contract (``contracts/FLAudit.sol``) instead of by the server's
Python code, and whose every round is recorded on-chain:

* off-chain (server / clients): the client updates and the global model, plus the
  SHA-256 of each (``update_hash``, ``model_hash``);
* on-chain, per round: Merkle root of the update hashes (clients in ascending id
  order), hash of the new global model, the trust scores the server submitted (they
  are the transaction's input data), and the reputation / quarantine state the
  contract computed from them.

Per round: ``beginRound`` (contract releases finished quarantines) -> the server reads
``excludedMask`` and lets only those clients train -> RTA steps 1-3 in Python ->
``commitRound(ids, scores, updatesRoot, modelHash)`` (contract updates reputations and
quarantines). The contract rejects: any caller but the server, re-writing a past
round, skipping ``beginRound``, scores for quarantined / unknown / duplicate clients,
and scores > 1.

The chain is an in-process Ethereum test chain (web3.py ``EthereumTesterProvider``,
py-evm): real EVM execution and gas metering, no network and no real Ether. Gas is
therefore exact, while wall time is that of a local single-node chain (no consensus
delay). Reputation is fixed point (1e-6 steps); a float copy of RTA step 4 runs
alongside as a reference and the share of rounds with identical quarantine
decisions is reported (``bc_decision_agreement``).

Any method can be run with the chain by adding ``_bc`` to its name
(``build_aggregator``):

* reputation methods (``proposed_bc``, ``proposed_cw_bc``): level 2, the contract runs
  reputation + quarantine (``ChainRep`` mixin over the method's own class);
* every other method (``fedavg_bc``, ``trimmed_mean_bc``, ``multikrum_bc``,
  ``fltrust_bc``, ``v5_bc``): level 1, ``ChainLog`` wraps the method unchanged; the
  contract runs in log-only mode (``useRep = false``) and stores the round record plus a
  per-client score as transaction data: FLTrust trust score, V5 reputation, Multi-Krum
  1 = selected / 0 = dropped, FedAvg / Trimmed Mean 1 for every client.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.aggregators import Proposed

ARTIFACT = Path(__file__).resolve().parent.parent / "contracts" / "FLAudit.json"
SCALE = 10**6


def to_fixed(x: float) -> int:
    return int(min(SCALE, max(0, round(float(x) * SCALE))))


def tensor_hash(t: torch.Tensor) -> str:
    """SHA-256 of the float32 bytes (same value -> same hash on any machine)."""
    return hashlib.sha256(t.detach().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()


def merkle_root(leaves: list) -> str:
    """Binary Merkle tree over hex SHA-256 leaves (odd level: last node paired with itself)."""
    level = list(leaves) or [hashlib.sha256(b"").hexdigest()]
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
        level = [hashlib.sha256(bytes.fromhex(a) + bytes.fromhex(b)).hexdigest()
                 for a, b in zip(level[::2], level[1::2])]
    return level[0]


def merkle_proof(leaves: list, index: int) -> list:
    """Sibling hashes (and side) from leaf ``index`` to the root."""
    level, proof = list(leaves), []
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
        sib = index ^ 1
        proof.append((level[sib], "left" if sib < index else "right"))
        level = [hashlib.sha256(bytes.fromhex(a) + bytes.fromhex(b)).hexdigest()
                 for a, b in zip(level[::2], level[1::2])]
        index //= 2
    return proof


def verify_proof(leaf: str, proof: list, root: str) -> bool:
    h = leaf
    for sib, side in proof:
        h = hashlib.sha256(bytes.fromhex(sib) + bytes.fromhex(h) if side == "left"
                           else bytes.fromhex(h) + bytes.fromhex(sib)).hexdigest()
    return h == root


class FLChain:
    """FLAudit deployed on an in-process Ethereum chain; the server is account 0."""

    def __init__(self, n_clients: int, p: dict, use_rep: bool = True):
        from web3 import EthereumTesterProvider, Web3

        self.w3 = Web3(EthereumTesterProvider())
        self.server = self.w3.eth.accounts[0]
        art = json.loads(ARTIFACT.read_text(encoding="utf-8"))
        self.n, self.max_q = n_clients, int(p["max_quarantine_fraction"] * n_clients)
        factory = self.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        t0 = time.perf_counter()
        tx = factory.constructor(n_clients, to_fixed(p["rep_init"]), to_fixed(p["rep_beta"]),
                                 to_fixed(p["rep_threshold"]), to_fixed(p["release_value"]),
                                 int(p["quarantine_rounds"]), self.max_q, bool(use_rep)).transact({"from": self.server})
        rc = self.w3.eth.wait_for_transaction_receipt(tx)
        self.deploy_gas, self.deploy_s = rc.gasUsed, time.perf_counter() - t0
        self.c = self.w3.eth.contract(address=rc.contractAddress, abi=art["abi"])
        self.txs = []                     # (round, function, gas, seconds, calldata bytes)

    def _send(self, rnd: int, fn: str, call, sender=None):
        t0 = time.perf_counter()
        tx = call.transact({"from": sender or self.server})
        rc = self.w3.eth.wait_for_transaction_receipt(tx)
        data = self.w3.eth.get_transaction(tx)["input"]
        self.txs.append((rnd, fn, rc.gasUsed, time.perf_counter() - t0, len(data)))
        return rc

    def begin(self, rnd: int) -> set:
        self._send(rnd, "beginRound", self.c.functions.beginRound(rnd))
        return self.excluded()

    def excluded(self) -> set:
        return {i for i, q in enumerate(self.c.functions.excludedMask().call()) if q}

    def commit(self, rnd: int, ids: list, scores: list, updates_root: str, model_hash: str):
        rc = self._send(rnd, "commitRound", self.c.functions.commitRound(
            rnd, [int(i) for i in ids], [to_fixed(s) for s in scores],
            bytes.fromhex(updates_root), bytes.fromhex(model_hash)))
        from web3.logs import DISCARD             # other events in the receipt are expected
        events = self.c.events.Quarantined().process_receipt(rc, errors=DISCARD)
        return [e["args"]["client"] for e in events]

    def record(self, rnd: int) -> dict:
        root, model, n, ts = self.c.functions.rounds(rnd).call()
        return {"updates_root": root.hex(), "model_hash": model.hex(), "n_updates": n,
                "timestamp": ts}

    def reputations(self) -> list:
        return [r / SCALE for r in self.c.functions.reputations().call()]


class _ChainBase:
    """Shared state and the per-round commit / verify / summary of both chain levels."""

    def _init_chain(self, n_clients: int, p: dict, use_rep: bool):
        self.chain = FLChain(n_clients, p, use_rep=use_rep)
        self.offchain = {}                           # round -> {"ids", "leaves", "model"}
        self.agree, self.chain_s, self.hash_s = [], [], []
        self._pending = None
        self.round_stats = {}

    def _begin(self, rnd: int) -> set:
        t0 = time.perf_counter()
        ex = self.chain.begin(rnd)
        self._t_begin = time.perf_counter() - t0
        self._pending = {"round": rnd, "ids": [], "scores": [], "leaves": []}
        return ex

    def _hash_updates(self, updates, ids):
        t0 = time.perf_counter()
        leaves = [tensor_hash(u) for u in updates]   # updates exactly as received
        self.hash_s.append(time.perf_counter() - t0)
        self._pending.update(ids=list(ids), leaves=leaves)

    def _agrees(self) -> bool:
        return True

    def commit(self, rnd: int, w: torch.Tensor) -> None:
        """Called by the FL loop after the global model is updated."""
        p = self._pending
        t0 = time.perf_counter()
        model_hash = tensor_hash(w)
        root = merkle_root(p["leaves"])
        t1 = time.perf_counter()
        newly_q = self.chain.commit(rnd, p["ids"], p["scores"], root, model_hash)
        t_commit = time.perf_counter() - t1
        self.offchain[rnd] = {"ids": p["ids"], "leaves": p["leaves"], "model": model_hash}
        self.agree.append(self._agrees())
        gas = sum(g for r, _, g, _, _ in self.chain.txs if r == rnd)
        total = self._t_begin + (t1 - t0) + t_commit
        self.chain_s.append(total)
        self.round_stats = {"chain_ms": 1e3 * total, "chain_gas": gas,
                            "chain_quarantined": len(newly_q)}

    def verify(self) -> bool:
        """Recompute every round's Merkle root and model hash from the off-chain store."""
        for rnd, off in self.offchain.items():
            rec = self.chain.record(rnd)
            if rec["updates_root"] != merkle_root(off["leaves"]) or rec["model_hash"] != off["model"]:
                return False
        return True

    def summary(self) -> dict:
        txs = self.chain.txs
        commit_gas = [g for _, f, g, _, _ in txs if f == "commitRound"]
        begin_gas = [g for _, f, g, _, _ in txs if f == "beginRound"]
        return {"bc_verified": self.verify(),
                "bc_decision_agreement": float(np.mean(self.agree or [1.0])),
                "bc_deploy_gas": self.chain.deploy_gas,
                "bc_gas_per_round": float(np.mean(commit_gas)) + float(np.mean(begin_gas)),
                "bc_commit_gas": float(np.mean(commit_gas)),
                "bc_begin_gas": float(np.mean(begin_gas)),
                "bc_total_gas": int(sum(g for _, _, g, _, _ in txs) + self.chain.deploy_gas),
                "bc_ms_per_round": 1e3 * float(np.mean(self.chain_s)),
                "bc_hash_ms_per_round": 1e3 * float(np.mean(self.hash_s or [0.0])),
                "bc_calldata_bytes_per_round": float(np.mean(
                    [sum(b for r2, _, _, _, b in txs if r2 == r) for r in self.offchain])),
                "bc_onchain_quarantines": int(sum(1 for _ in self.chain.c.events.Quarantined()
                                                  .get_logs(from_block=0)))}


class ChainRep(_ChainBase):
    """Level 2 mixin for reputation methods (RTA, CW-RTA): the contract runs step 4."""

    def __init__(self, cfg: dict, n_clients: int):
        super().__init__(cfg, n_clients)
        self._init_chain(n_clients, cfg["proposed"], use_rep=True)
        self.ref = Proposed(cfg, n_clients)          # float reference for step 4 only

    def excluded(self, rnd: int) -> set:
        ex = self._begin(rnd)
        self.ref.excluded(rnd)
        return ex

    def aggregate(self, updates, ids, ctx):
        self._hash_updates(updates, ids)
        return super().aggregate(updates, ids, ctx)

    def _reputation(self, agg, ids, scores, ctx, info):
        """Step 4 is done by the contract in ``commit``; here only the float reference."""
        self._pending["scores"] = list(scores)
        self.ref._reputation(agg, ids, scores, ctx, {})
        info.update(scores=dict(zip(ids, scores)))
        return agg, info

    def _agrees(self) -> bool:
        return set(self.chain.excluded()) == set(self.ref.q_until)


class ChainRTA(ChainRep, Proposed):
    """RTA with on-chain reputation / quarantine and an on-chain audit record per round."""


def chain_rep(base: type) -> type:
    """Level 2 version of a reputation method class (subclass of ``Proposed``)."""
    if base is Proposed:
        return ChainRTA
    return type(f"Chain{base.__name__}", (ChainRep, base), {})


class ChainLog(_ChainBase):
    """Level 1: any aggregator unchanged + on-chain audit record (contract in log-only mode)."""

    def __init__(self, inner, cfg: dict, n_clients: int):
        self.inner = inner
        self.needs_root = getattr(inner, "needs_root", False)
        self._init_chain(n_clients, cfg["proposed"], use_rep=False)

    def excluded(self, rnd: int) -> set:
        self._begin(rnd)                             # log-only: the contract never excludes
        return self.inner.excluded(rnd)

    def aggregate(self, updates, ids, ctx):
        self._hash_updates(updates, ids)
        agg, info = self.inner.aggregate(updates, ids, ctx)
        self._pending["scores"] = self._scores(ids, info)
        return agg, info

    def _scores(self, ids, info) -> list:
        if isinstance(info.get("scores"), dict):              # FLTrust trust score
            return [min(1.0, max(0.0, info["scores"].get(c, 0.0))) for c in ids]
        if isinstance(getattr(self.inner, "rep", None), dict):  # V5 reputation
            return [min(1.0, max(0.0, self.inner.rep[c])) for c in ids]
        sel = info.get("selected")
        if sel is not None:                                    # Multi-Krum, FedAvg
            sel = set(sel)
            return [1.0 if c in sel else 0.0 for c in ids]
        return [1.0] * len(ids)                                # Trimmed Mean

    def summary(self) -> dict:
        out = self.inner.summary() if hasattr(self.inner, "summary") else {}
        out.update(super().summary())
        return out
