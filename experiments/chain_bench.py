"""Blockchain measurements for the thesis (no data needed, a few minutes on CPU).

1. Scaling: gas, time and transaction size per round for 10 ... 200 clients.
2. Off-chain hashing cost for the real model size (SHA-256 per update, Merkle root).
3. Fixed point vs float: does the contract quarantine exactly the clients the
   float RTA would? (random score streams, many rounds, scores near the threshold)
4. Tamper / misuse tests: every attack on the record or the reputation rules must
   be detected (off-chain data) or rejected by the contract (transactions).
5. Optional (--runs DIR): RTA vs RTA+blockchain from finished FL runs
   (accuracy must be identical; time and gas overhead).

    python experiments/chain_bench.py                      # 1-4
    python experiments/chain_bench.py --runs <results>/runs  # + 5

Writes CSV tables and chain_report.md to --out (default <results_dir>/chain).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.aggregators import Proposed  # noqa: E402
from src.chain import (FLChain, merkle_proof, merkle_root, tensor_hash,  # noqa: E402
                       verify_proof)
from src.report import to_markdown  # noqa: E402
from src.utils import load_config, load_json  # noqa: E402


def round_scores(rng, ids, bad: set, near: bool = False) -> list:
    """Honest clients ~ U(0.5, 1) (1 if above the median, as rel saturates); attackers ~ 0."""
    out = []
    for c in ids:
        if c in bad:
            s = rng.uniform(0.0, 0.1)
        elif near:                                   # stress test around tau
            s = rng.uniform(0.0, 0.6)
        else:
            s = min(1.0, rng.uniform(0.5, 1.5))
        out.append(float(s))
    return out


def play(chain: FLChain, n: int, rounds: int, rng, bad: set, near=False, ref: Proposed | None = None):
    """Drive the contract like the FL loop does; returns per-round agreement with ``ref``."""
    agree = []
    for r in range(1, rounds + 1):
        ex = chain.begin(r)
        if ref is not None:
            ref.excluded(r)
        ids = [c for c in range(n) if c not in ex]
        s = round_scores(rng, ids, bad, near)
        leaves = [f"{rng.integers(2**63):064x}" for _ in ids]
        chain.commit(r, ids, s, merkle_root(leaves), f"{r:064x}")
        if ref is not None:
            ref._reputation(None, ids, s, {"round": r}, {})
            agree.append(chain.excluded() == set(ref.q_until))
    return agree


# ------------------------------------------------------------------ 1. scaling
def scaling(cfg, sizes, rounds, frac=0.4) -> pd.DataFrame:
    rows = []
    for n in sizes:
        rng = np.random.default_rng(n)
        chain = FLChain(n, cfg["proposed"])
        bad = set(rng.choice(n, int(frac * n), replace=False).tolist())
        t0 = time.perf_counter()
        play(chain, n, rounds, rng, bad)
        wall = (time.perf_counter() - t0) / rounds
        tx = pd.DataFrame(chain.txs, columns=["round", "fn", "gas", "s", "bytes"])
        per = tx.groupby("round").agg(gas=("gas", "sum"), s=("s", "sum"), bytes=("bytes", "sum"))
        b, c = tx[tx.fn == "beginRound"], tx[tx.fn == "commitRound"]
        rows.append({"clients": n, "deploy_gas": chain.deploy_gas,
                     "begin_gas": b.gas.mean(), "commit_gas": c.gas.mean(),
                     "gas_per_round": per.gas.mean(), "max_gas_per_round": per.gas.max(),
                     "gas_per_client_round": per.gas.mean() / n,
                     "tx_ms_per_round": 1e3 * per.s.mean(), "wall_ms_per_round": 1e3 * wall,
                     "calldata_bytes_per_round": per.bytes.mean(),
                     "onchain_bytes_per_round": 3 * 32,   # RoundRecord = 3 storage slots
                     "quarantines": len(chain.c.events.Quarantined().get_logs(from_block=0))})
        print(f"  n={n:4d}  gas/round={rows[-1]['gas_per_round']:,.0f}  "
              f"tx time/round={rows[-1]['tx_ms_per_round']:.0f} ms", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. hashing
def hashing(cfg, n_features=39, n_classes=8, sizes=(20, 50, 100, 200), reps=20) -> pd.DataFrame:
    dims = [n_features, *cfg["model"]["hidden_sizes"], n_classes]
    d = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
    rows = []
    for n in sizes:
        U = torch.randn(n, d)
        t0 = time.perf_counter()
        for _ in range(reps):
            leaves = [tensor_hash(u) for u in U]
        t_hash = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            merkle_root(leaves)
        t_root = (time.perf_counter() - t0) / reps
        proof = merkle_proof(leaves, 0)
        rows.append({"clients": n, "model_params": d, "update_kb": 4 * d / 1024,
                     "hash_all_updates_ms": 1e3 * t_hash, "merkle_root_ms": 1e3 * t_root,
                     "proof_hashes": len(proof), "proof_bytes": 32 * len(proof)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. agreement
def agreement(cfg, n=20, rounds=60, trials=10) -> pd.DataFrame:
    rows = []
    for near in (False, True):
        ok = []
        for t in range(trials):
            rng = np.random.default_rng(1000 + t)
            bad = set(rng.choice(n, int(0.4 * n), replace=False).tolist())
            ok += play(FLChain(n, cfg["proposed"]), n, rounds, rng, bad, near,
                       ref=Proposed(cfg, n))
        rows.append({"scores": "near threshold" if near else "typical",
                     "rounds_compared": len(ok), "identical_decisions": int(sum(ok)),
                     "agreement": float(np.mean(ok))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. tamper
def tamper(cfg) -> pd.DataFrame:
    from eth_tester.exceptions import TransactionFailed
    from web3.exceptions import ContractLogicError

    n, rows = 6, []
    chain = FLChain(n, cfg["proposed"])
    attacker = chain.w3.eth.accounts[1]
    R = 3                                            # client 5 scores 0 -> quarantined in round 3
    updates = {r: torch.randn(n, 50) for r in range(1, R + 1)}
    store = {}
    for r in range(1, R + 1):
        chain.begin(r)
        leaves = [tensor_hash(u) for u in updates[r]]
        model = torch.randn(50)
        scores = [1.0] * (n - 1) + [0.0]
        ids = list(range(n))
        chain.commit(r, ids, scores, merkle_root(leaves), tensor_hash(model))
        store[r] = {"leaves": leaves, "model": model.clone(), "updates": updates[r][:len(ids)].clone()}

    def onchain_ok(r, upd, model):
        rec = chain.record(r)
        return (rec["updates_root"] == merkle_root([tensor_hash(u) for u in upd])
                and rec["model_hash"] == tensor_hash(model))

    def add(test, kind, outcome_ok, detail):
        rows.append({"test": test, "type": kind, "expected": "detected / rejected",
                     "result": "PASS" if outcome_ok else "FAIL", "detail": detail})

    # off-chain tampering, detected by re-hashing against the on-chain record
    add("honest record re-verifies", "control", onchain_ok(1, store[1]["updates"], store[1]["model"]),
        "re-hashed data matches on-chain record")
    upd = store[1]["updates"].clone()
    upd[2, 0] += 1e-6
    add("change one weight of one stored client update", "off-chain",
        not onchain_ok(1, upd, store[1]["model"]), "Merkle root differs from on-chain root")
    m = store[1]["model"].clone()
    m[0] += 1e-6
    add("swap the stored global model", "off-chain", not onchain_ok(1, store[1]["updates"], m),
        "model hash differs from on-chain hash")
    upd = store[1]["updates"][[1, 0, 2, 3, 4, 5]]
    add("reorder clients' updates (attribution swap)", "off-chain",
        not onchain_ok(1, upd, store[1]["model"]), "Merkle root differs")
    leaves, root = store[1]["leaves"], chain.record(1)["updates_root"]
    add("client proves its update was aggregated (Merkle proof)", "control",
        verify_proof(leaves[3], merkle_proof(leaves, 3), root), f"proof of {len(merkle_proof(leaves, 3))} hashes verifies")
    add("forged update with a genuine proof", "off-chain",
        not verify_proof(tensor_hash(torch.randn(50)), merkle_proof(leaves, 3), root),
        "proof fails")

    # transactions the contract must reject
    def rejected(call, sender=None):
        try:
            call.transact({"from": sender or chain.server})
            return False, "accepted"
        except (ContractLogicError, TransactionFailed) as e:
            return True, "reverted: " + str(e).split(":")[-1].strip(" '\"")

    f = chain.c.functions
    z = b"\x00" * 32
    cases = [
        ("non-server account writes a round", f.beginRound(R + 1), attacker),
        ("server re-writes a past round", f.commitRound(1, [0], [10**6], z, z), None),
        ("server commits without beginRound", f.commitRound(R + 1, [0], [10**6], z, z), None),
    ]
    for name, call, who in cases:
        ok, why = rejected(call, who)
        add(name, "on-chain", ok, why)
    chain.begin(R + 1)
    q = sorted(chain.excluded())
    r = R + 1
    for name, call, who in [
        ("client raises its own reputation", f.commitRound(r, [0], [10**6], z, z), attacker),
        ("server lets a quarantined client back in", f.commitRound(r, [0, q[0]], [10**6, 10**6], z, z), None),
        ("server counts one client twice", f.commitRound(r, [0, 0], [10**6, 10**6], z, z), None),
        ("server submits trust score > 1", f.commitRound(r, [0], [2 * 10**6], z, z), None),
        ("server submits unknown client id", f.commitRound(r, [n + 5], [10**6], z, z), None),
        ("server skips a round number", f.commitRound(r + 1, [0], [10**6], z, z), None),
    ]:
        ok, why = rejected(call, who)
        add(name, "on-chain", ok, why)
    add("quarantine decided and stored on-chain", "control",
        set(q) == {i for i, x in enumerate(f.excludedMask().call()) if x} and len(q) > 0,
        f"quarantined on-chain: {q}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. FL runs
def fl_compare(runs: Path) -> pd.DataFrame:
    rows = [load_json(p) for p in sorted(Path(runs).glob("*__proposed*__*/summary.json"))]
    df = pd.DataFrame(rows)
    df = df[df.method.isin(["proposed", "proposed_bc"])]
    if df.empty or "proposed_bc" not in set(df.method):
        return pd.DataFrame()
    keys = ["task", "attack", "fraction", "seed", "rounds"]
    a = df[df.method == "proposed"].set_index(keys)
    b = df[df.method == "proposed_bc"].set_index(keys)
    j = a.join(b, lsuffix="_rta", rsuffix="_bc", how="inner")
    out = pd.DataFrame({
        "macro_f1_rta": j.macro_f1_rta, "macro_f1_bc": j.macro_f1_bc,
        "abs_f1_diff": (j.macro_f1_rta - j.macro_f1_bc).abs(),
        "attackers_excluded_rta": j.get("attackers_excluded_rta"),
        "attackers_excluded_bc": j.get("attackers_excluded_bc"),
        "round_s_rta": j.time_per_round_s_rta, "round_s_bc": j.time_per_round_s_bc,
        "chain_ms_per_round": j.bc_ms_per_round_bc,
        "overhead_pct": 100 * j.bc_ms_per_round_bc / 1e3 / j.time_per_round_s_rta,
        "gas_per_round": j.bc_gas_per_round_bc,
        "verified": j.bc_verified_bc, "decision_agreement": j.bc_decision_agreement_bc})
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--runs", help="runs folder with proposed and proposed_bc runs")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="small sizes (tests)")
    ap.add_argument("--fl-only", action="store_true", help="only part 5 (needs --runs)")
    args = ap.parse_args(argv)
    cfg = load_config()
    out = Path(args.out or Path(cfg["paths"]["results_dir"]) / "chain")
    out.mkdir(parents=True, exist_ok=True)
    sizes = [10, 20] if args.quick else args.sizes
    rounds = 5 if args.quick else args.rounds

    tables = {}
    if not args.fl_only:
        print("1. scaling", flush=True)
        tables["scaling"] = scaling(cfg, sizes, rounds)
        print("2. hashing", flush=True)
        tables["hashing"] = hashing(cfg, sizes=sizes, reps=3 if args.quick else 20)
        print("3. fixed point vs float", flush=True)
        tables["agreement"] = agreement(cfg, rounds=20 if args.quick else 60,
                                        trials=2 if args.quick else 10)
        print("4. tamper tests", flush=True)
        tables["tamper"] = tamper(cfg)
        print(tables["tamper"][["test", "result"]].to_string(index=False))
    else:                                            # keep the tables of an earlier full run
        for name in ("scaling", "hashing", "agreement", "tamper"):
            f = out / f"chain_{name}.csv"
            if f.is_file():
                tables[name] = pd.read_csv(f)
    if args.runs:
        tables["fl_overhead"] = fl_compare(Path(args.runs))
        if not tables["fl_overhead"].empty:
            print(tables["fl_overhead"].round(4).to_string(index=False))
    lines = ["# Blockchain layer: measurements", "",
             "In-process Ethereum chain (py-evm, web3.py `EthereumTesterProvider`): exact EVM gas,",
             "wall time of a local single-node chain (no network / consensus delay).", ""]
    for name, t in tables.items():
        if t.empty:
            continue
        t.to_csv(out / f"chain_{name}.csv", index=False)
        lines += [f"## {name}", "", to_markdown(t.round(4).set_index(t.columns[0])), ""]
    (out / "chain_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'chain_report.md'}")
    return tables


if __name__ == "__main__":
    main()
