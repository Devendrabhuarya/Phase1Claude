import numpy as np
import pytest
import torch

from src.aggregators import FLTrust, MultiKrum, Proposed, TrimmedMean, build_aggregator
from src.attacks import alie_z, poison_data, poison_updates, select_malicious
from src.data import prepare_data
from src.fl import run_centralized, run_federated
from src.model import class_weights
from src.partition import client_table, partition
from src.utils import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def setup(cfg):
    data = prepare_data(cfg, synthetic=True)
    return data, partition(data.yf_pool, data.fine_class_names, cfg, 42)


def test_partition(cfg, setup):
    data, part = setup
    assert part.n_clients == 20
    all_idx = np.concatenate(part.client_indices)
    assert len(all_idx) == len(np.unique(all_idx))                # no row shared
    t = client_table(part, data.yf_pool, data.fine_class_names)
    frac = t["Benign"] / t["total"]
    assert (frac > 0.25).all() and (frac < 0.55).all()


def test_class_weights():
    y = np.array([0] * 90 + [1] * 10)
    bal = class_weights(y, 2, "balanced", 10)
    assert torch.allclose(class_weights(y, 2, "sqrt", 10), bal.sqrt())
    assert class_weights(y, 2, "none", 10) is None


def test_attacks(cfg):
    zones = ["A"] * 7 + ["B"] * 7 + ["C"] * 6
    mal = select_malicious(zones, 0.4, 0)
    assert len(mal) == 8 and {zones[m] for m in mal} == {"A", "B", "C"}
    _, y = poison_data("label_flip", None, np.array([0, 3, 5]))
    assert list(y) == [0, 0, 0]
    U = torch.randn(10, 6)
    mask = torch.tensor([True] * 4 + [False] * 6)
    assert torch.allclose(poison_updates("sign_flip", U, mask, cfg)[:4], -U[:4])
    for a in ("alie", "minmax"):
        P = poison_updates(a, U, mask, cfg)
        assert torch.allclose(P[0], P[3]) and torch.equal(P[4:], U[4:])  # colluding; benign kept
    assert alie_z(20, 8) > 0


def _ctx(n, g0, rnd=1):
    return {"round": rnd, "n_samples": torch.ones(n), "root_update": lambda: g0}


def test_baselines_resist_outlier(cfg):
    honest = torch.ones(8, 4) + 0.01 * torch.randn(8, 4)
    U = torch.cat([honest, torch.full((2, 4), -50.0)])
    for agg in (TrimmedMean(cfg, 10), MultiKrum(cfg, 10), FLTrust(cfg, 10)):
        out, _ = agg.aggregate(U, list(range(10)), _ctx(10, torch.ones(4)))
        assert (out > 0).all(), type(agg).__name__


def test_proposed_keeps_honest_weight_and_quarantines(cfg):
    """Honest clients keep full weight (output ~ their mean, not shrunk); sign flippers
    get weight 0, lose reputation and are quarantined within a few rounds."""
    agg = Proposed(cfg, 10)
    for rnd in range(1, 6):
        agg.excluded(rnd)
        U = torch.cat([torch.ones(8, 4) + 0.05 * torch.randn(8, 4), -torch.ones(2, 4)])
        active = [c for c in range(10) if c not in agg.q_until]
        out, _ = agg.aggregate(U[active], active, _ctx(len(active), torch.ones(4), rnd))
        assert (out > 0.8).all()
    assert {8, 9} <= set(agg.q_until) and not set(range(8)) & set(agg.q_until)
    assert build_aggregator("proposed_norep", cfg, 10).use_rep is False


def test_cw_rta_class_rows_and_flipped_class(cfg, setup):
    """Output-row indices match the model layout; a client whose output rows point against
    the root (label flipping) gets zero trust although its body update looks honest."""
    from src.aggregators import ClassWiseRTA
    from src.model import build_model, get_weights
    data, _ = setup
    model = build_model(data.n_features, data.n_classes, cfg)
    w = get_weights(model)
    last_w, last_b = list(model.parameters())[-2:]
    n_last = last_w.numel() + last_b.numel()
    ctx = {"final_layer": slice(len(w) - n_last, len(w))}
    agg = ClassWiseRTA(cfg, 10)
    rows = agg.class_rows(ctx, len(w))
    assert rows.shape == (data.n_classes, last_w.shape[1] + 1)
    for c in range(data.n_classes):
        assert torch.equal(w[rows[c, :-1]], last_w[c].detach())
        assert w[rows[c, -1]] == last_b[c].detach()
    g = torch.Generator().manual_seed(0)
    g0 = torch.randn(len(w), generator=g)
    U = g0 + 0.3 * torch.randn(10, len(w), generator=g)            # 10 honest-looking clients
    U[9, rows.flatten()] = -g0[rows.flatten()]                      # client 9: rows flipped
    out, info = agg.aggregate(U, list(range(10)), {**ctx, "round": 1,
                              "n_samples": torch.ones(10), "root_update": lambda: g0})
    assert max(info["class_trust"][9]) == 0 and min(info["class_trust"][0]) > 0.5
    assert torch.cosine_similarity(out[rows.flatten()], g0[rows.flatten()], dim=0) > 0.9
    assert build_aggregator("proposed_cw", cfg, 10).use_rep is True


def test_cw_rta_end_to_end(cfg, setup):
    data, part = setup
    s = run_federated(data, part, cfg, "proposed_cw", "sign_flip", 0.4, rounds=12)["summary"]
    fed = run_federated(data, part, cfg, "fedavg", "sign_flip", 0.4, rounds=12)["summary"]
    assert s["macro_f1"] > fed["macro_f1"] + 0.3 and s["attackers_excluded"] >= 0.5


def test_repeat_offenders_stay_out_longer(cfg):
    agg = Proposed(cfg, 4)
    agg.offences[3], agg.rep[3] = 1, 0.0
    agg.aggregate(torch.cat([torch.ones(3, 2), -torch.ones(1, 2)]), [0, 1, 2, 3],
                  _ctx(4, torch.ones(2), rnd=5))
    assert agg.q_until[3] == 5 + 2 * cfg["proposed"]["quarantine_rounds"]


def test_end_to_end(cfg, setup):
    data, part = setup
    fed = run_federated(data, part, cfg, "fedavg", "sign_flip", 0.4, rounds=12)["summary"]
    rta = run_federated(data, part, cfg, "proposed", "sign_flip", 0.4, rounds=12)["summary"]
    clean = run_federated(data, part, cfg, "proposed", rounds=12)["summary"]
    assert rta["macro_f1"] > fed["macro_f1"] + 0.3
    assert rta["attackers_excluded"] >= 0.75
    assert clean["honest_excluded"] < 0.1
    assert run_centralized(data, cfg, 42, epochs=2)["accuracy"] > 0.8


def test_metrics_perfect_and_binary():
    from src.model import metrics
    y = np.array([0, 1, 2, 2, 0, 1])
    m = metrics(y, np.eye(3)[y], ["Benign", "A", "B"])
    for k in ("accuracy", "precision_macro", "recall_macro", "macro_f1", "roc_auc", "pr_auc",
              "mcc", "kappa", "detection_rate"):
        assert m[k] == pytest.approx(1.0), k
    assert m["false_alarm_rate"] == 0 and m["rmse_prob"] == pytest.approx(0, abs=1e-9)
    uniform = metrics(y, np.full((6, 3), 1 / 3), ["Benign", "A", "B"])
    assert uniform["roc_auc"] == pytest.approx(0.5)
    yb = np.array([0, 1, 1, 0])
    pb = np.array([[.9, .1], [.2, .8], [.4, .6], [.7, .3]])
    mb = metrics(yb, pb, ["Benign", "Attack"])
    assert mb["roc_auc"] == 1.0 and mb["false_alarm_rate"] == 0 and mb["detection_rate"] == 1


def test_v5_components():
    from src.v5 import Ledger, capped_weights, form_cohorts, merkle_root
    g = torch.Generator().manual_seed(0)
    feats = torch.cat([torch.eye(30)[k] * 5 + 0.1 * torch.randn(n, 30, generator=g)
                       for k, n in enumerate((7, 7, 6))])
    lab = form_cohorts(feats, [2, 3], 6)
    assert len(set(lab.tolist())) == 3                         # recovers the 3 groups
    assert np.allclose(capped_weights(np.array([8.0, 1, 1]), 0.5), [0.5, 0.25, 0.25])
    led = Ledger()
    for r in range(3):
        led.append({"round": r, "root": merkle_root(["a", "b", "c"])})
    assert led.verify()
    led.blocks[1]["body"] = led.blocks[1]["body"].replace('"round": 1', '"round": 9')
    assert not led.verify()                                    # tampering detected


def test_v5_end_to_end(cfg, setup):
    data, part = setup
    s = run_federated(data, part, cfg, "v5", "sign_flip", 0.4, rounds=8)["summary"]
    assert s["abac_block_rate"] == 1.0 and s["ledger_valid"] is True
    assert s["attackers_excluded"] > 0.5
