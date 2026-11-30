"""Stage 10 tests: grid definition, run summaries, result tables, resumable smoke grid."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.grid import RunSpec, block_runs, build_grid
from experiments.stage10_grid import main as grid_main
from src.metrics.report import attack_impact, ci_halfwidth, clean_premium, mean_ci, pivot_table
from src.metrics.summary import quarantine_stats, round_rows, summarize_run
from src.utils.config import load_config


@pytest.fixture
def cfg():
    return load_config("ciciot2023")


# ------------------------------------------------------------------ grid

def test_block_sizes_follow_readme_grid(cfg):
    # 6 attacks x 4 non-zero fractions + 1 clean run = 25 cells per method and seed
    assert len(block_runs(cfg, "main")) == 25 * 7 * 3
    assert len(block_runs(cfg, "concentrated")) == 24 * 7 * 3      # clean runs not repeated
    assert len(block_runs(cfg, "ablation")) == 25 * 5 * 3
    assert len(block_runs(cfg, "alpha01")) == 25 * 7 * 3
    # Stage 11: "all" = main, concentrated, alpha01 (no V1..V4 ablation)
    assert len(build_grid(cfg, ["all"])) == 525 + 504 + 525
    # V5 of an explicitly requested ablation is the main block's proposed method -> shared
    assert len(build_grid(cfg, ["main", "ablation"])) == 525 + 25 * 4 * 3
    assert {r.method for r in build_grid(cfg, ["all"])} == set(cfg["experiment"]["baselines"]) | {"proposed:V5"}


def test_mini_grid(cfg):
    runs = block_runs(cfg, "mini")
    assert len(runs) == 3 * (1 + 4 * 2)                             # 3 methods x (clean + 4 attacks x 2)
    assert {r.method for r in runs} == {"fedavg", "fltrust", "proposed:V5"}
    assert {r.seed_index for r in runs} == {0}


def test_grid_rules(cfg):
    runs = build_grid(cfg, ["main"])
    ids = [r.run_id for r in runs]
    assert len(ids) == len(set(ids))
    clean = [r for r in runs if r.fraction == 0]
    assert all(r.attack == "none" and r.placement == "spread" for r in clean)
    assert {r.method for r in runs} == set(cfg["experiment"]["baselines"]) | {"proposed:V5"}
    seeds = [r.seed_index for r in runs]
    assert seeds == sorted(seeds)                                   # seed-major order
    order = [r.run_id for r in build_grid(cfg, ["all"])]
    assert order.index(build_grid(cfg, ["concentrated"])[0].run_id) > order.index(ids[-1])
    assert all(r.alpha == 0.1 for r in block_runs(cfg, "alpha01"))
    assert all(r.placement == "concentrated" for r in block_runs(cfg, "concentrated"))
    with pytest.raises(ValueError):
        block_runs(cfg, "nbaiot")


def test_runspec_apply(cfg):
    spec = RunSpec("proposed:V3", "alie", 0.3, "concentrated", 0.1, 2)
    c = spec.apply(cfg)
    assert c["aggregator"]["name"] == "proposed" and c["ablation"]["variant"] == "V3"
    assert c["attacks"]["type"] == "alie" and c["attacks"]["malicious_fraction"] == 0.3
    assert c["attacks"]["placement"] == "concentrated"
    assert c["partition"]["dirichlet_alpha"] == 0.1
    assert c["seed"] == cfg["seed"] + 2
    assert cfg["aggregator"]["name"] == "fedavg"                    # original untouched
    assert spec.run_id == "proposed_V3__alie__f0.30__concentrated__a0.1__s2"


# ------------------------------------------------------------------ summaries

def _history():
    h = []
    for r in range(1, 7):
        h.append({"round": r, "time_server_s": 0.1, "time_clients_s": 1.0, "accuracy": 0.1 * r,
                  "macro_f1": 0.05 * r, "mcc": 0.0, "attack_success_rate": 0.0, "recall_Benign": 1.0,
                  "screen_tpr": 1.0, "screen_fpr": 0.25, "cohort_ari": float("nan"),
                  "n_admitted": 20, "intruders": 4, "intruders_blocked": 4 if r != 3 else 3,
                  "newly_quarantined": {2: [0], 3: [1, 5], 5: [0]}.get(r, []),
                  "info": {"big": "object"}, "abac_decisions": {}})
    return h


def test_quarantine_stats():
    q = quarantine_stats(_history(), malicious={0, 1, 2}, n_clients=10)
    assert q["attackers_quarantined_frac"] == pytest.approx(2 / 3)
    assert q["rounds_to_quarantine"] == pytest.approx(2.5)        # client 0 at r2, client 1 at r3
    assert q["false_quarantine_rate"] == pytest.approx(1 / 7)     # client 5


def test_summarize_run_window_and_rates():
    s = summarize_run({"history": _history()}, malicious=[0, 1, 2], n_clients=10, window=3)
    assert s["accuracy"] == pytest.approx(np.mean([0.4, 0.5, 0.6]))
    assert s["accuracy_last"] == pytest.approx(0.6)
    assert s["abac_block_rate"] == pytest.approx(23 / 24)
    assert s["screen_fpr"] == pytest.approx(0.25)
    assert np.isnan(s["cohort_ari"])
    rows = round_rows(_history())
    assert "info" not in rows[0] and "abac_decisions" not in rows[0]
    assert json.loads(rows[1]["newly_quarantined"]) == [0]


# ------------------------------------------------------------------ tables

def test_ci_halfwidth():
    assert ci_halfwidth([1.0, 2.0, 3.0]) == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)
    assert ci_halfwidth([0.7]) == 0.0


def _runs():
    rows = []
    for s in range(2):
        for m, clean, att in (("fedavg", 0.9, 0.5), ("proposed:V5", 0.88, 0.85)):
            rows.append(dict(method=m, attack="none", fraction=0.0, placement="spread", alpha=0.5,
                             seed_index=s, accuracy=clean + 0.01 * s, macro_f1=clean, mcc=clean))
            rows.append(dict(method=m, attack="sign_flip", fraction=0.2, placement="spread", alpha=0.5,
                             seed_index=s, accuracy=att + 0.01 * s, macro_f1=att, mcc=att))
    return pd.DataFrame(rows)


def test_attack_impact_and_clean_premium():
    df = _runs()
    imp = attack_impact(df).set_index("method")
    assert imp.loc["fedavg", "accuracy_drop_mean"] == pytest.approx(0.4)
    assert imp.loc["proposed:V5", "accuracy_drop_mean"] == pytest.approx(0.03)
    prem = clean_premium(df).set_index("method")
    assert prem.loc["proposed:V5", "accuracy_premium_mean"] == pytest.approx(-0.02)
    assert prem.loc["fedavg", "accuracy_premium_mean"] == pytest.approx(0.0)


def test_mean_ci_and_pivot():
    agg = mean_ci(_runs(), ["accuracy"])
    assert set(agg["n_seeds"]) == {2}
    t = pivot_table(agg, "accuracy")
    assert list(t.columns) == ["none 0%", "sign_flip 20%"]
    assert t.loc["fedavg", "sign_flip 20%"].startswith("0.505 ± ")


# ------------------------------------------------------------------ end to end

def test_smoke_grid_end_to_end_and_resume(tmp_path):
    args = ["--grid", "smoke", "--synthetic", "--results-dir", str(tmp_path), "--rounds", "2", "--seeds", "1"]
    out = grid_main(args)
    assert out["run"]["ran"] == 9 and out["run"]["remaining"] == 0
    runs = list((tmp_path / "grid_synthetic" / "grid" / "runs").iterdir())
    assert len(runs) == 9
    for r in runs:
        assert {"config.yaml", "rounds.csv", "summary.json"} <= {p.name for p in r.iterdir()}
    s = json.loads((tmp_path / "grid_synthetic" / "grid" / "runs" /
                    "proposed_V5__sign_flip__f0.20__spread__a0.5__s0" / "summary.json").read_text())
    assert s["ledger_valid"] is True and s["abac_block_rate"] == 1.0 and s["n_rounds"] == 2
    files = out["report"]
    for key in ("runs", "summary", "attack_impact", "clean_premium", "defence", "server_time",
                "accuracy_vs_fraction_methods_spread_a0.5", "rounds_sign_flip_f0.2_spread_a0.5"):
        assert files[key].is_file(), key
    again = grid_main(args)                                         # resumable: nothing re-run
    assert again["run"]["ran"] == 0
