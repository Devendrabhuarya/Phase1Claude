"""Blockchain layer: contract rules, audit record, and RTA equivalence (synthetic data)."""

import pytest
import torch

pytest.importorskip("web3")
pytest.importorskip("eth_tester")

from src.aggregators import Proposed  # noqa: E402
from src.chain import FLChain, merkle_proof, merkle_root, tensor_hash, verify_proof  # noqa: E402
from src.data import prepare_data  # noqa: E402
from src.fl import run_federated  # noqa: E402
from src.partition import partition  # noqa: E402
from src.utils import load_config  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_merkle_proofs():
    leaves = [tensor_hash(torch.randn(10)) for _ in range(7)]
    root = merkle_root(leaves)
    assert all(verify_proof(leaves[i], merkle_proof(leaves, i), root) for i in range(7))
    assert not verify_proof(tensor_hash(torch.randn(10)), merkle_proof(leaves, 2), root)


def test_contract_matches_float_rta_and_rejects_misuse(cfg):
    n = 6
    chain, ref = FLChain(n, cfg["proposed"]), Proposed(cfg, n)
    scores = [1.0, 0.9, 1.0, 0.8, 1.0, 0.0]          # client 5 always disagrees with g0
    for r in range(1, 5):
        ex = chain.begin(r)
        assert ex == ref.excluded(r)
        ids = [c for c in range(n) if c not in ex]
        s = [scores[c] for c in ids]
        chain.commit(r, ids, s, merkle_root([f"{c:064x}" for c in ids]), f"{r:064x}")
        ref._reputation(None, ids, s, {"round": r}, {})
        assert chain.excluded() == set(ref.q_until)
        assert chain.reputations() == pytest.approx([ref.rep[c] for c in range(n)], abs=1e-5)
    assert 5 in chain.excluded()
    f, z = chain.c.functions, b"\x00" * 32
    chain.begin(5)
    for call, who in [(f.commitRound(5, [0, 5], [10**6, 10**6], z, z), None),   # quarantined
                      (f.commitRound(5, [0, 0], [10**6, 10**6], z, z), None),   # duplicate
                      (f.commitRound(5, [0], [2 * 10**6], z, z), None),         # score > 1
                      (f.commitRound(1, [0], [10**6], z, z), None),             # past round
                      (f.commitRound(5, [0], [10**6], z, z), chain.w3.eth.accounts[1])]:
        with pytest.raises(Exception):
            call.transact({"from": who or chain.server})


def test_proposed_bc_equals_rta(cfg):
    data = prepare_data(cfg, synthetic=True, verbose=False)
    part = partition(data.yf_pool, data.fine_class_names, cfg, 42)
    a = run_federated(data, part, cfg, "proposed", "sign_flip", 0.4, rounds=8)["summary"]
    b = run_federated(data, part, cfg, "proposed_bc", "sign_flip", 0.4, rounds=8)["summary"]
    assert b["macro_f1"] == a["macro_f1"] and b["accuracy"] == a["accuracy"]
    assert b["attackers_excluded"] == a["attackers_excluded"]
    assert b["bc_verified"] and b["bc_decision_agreement"] == 1.0
    assert b["bc_gas_per_round"] > 0


@pytest.mark.parametrize("method", ["fedavg", "trimmed_mean", "multikrum", "fltrust", "v5",
                                    "proposed_cw"])
def test_every_method_with_chain_equals_without(cfg, method):
    """Adding _bc never changes the model; the on-chain record verifies; log-only methods
    are never excluded by the contract."""
    data = prepare_data(cfg, synthetic=True, verbose=False)
    part = partition(data.yf_pool, data.fine_class_names, cfg, 42)
    a = run_federated(data, part, cfg, method, "sign_flip", 0.4, rounds=4)["summary"]
    b = run_federated(data, part, cfg, f"{method}_bc", "sign_flip", 0.4, rounds=4)["summary"]
    assert b["macro_f1"] == a["macro_f1"] and b["accuracy"] == a["accuracy"]
    assert b["bc_verified"] and b["bc_decision_agreement"] == 1.0
    if method != "proposed_cw":
        assert b["bc_onchain_quarantines"] == 0
