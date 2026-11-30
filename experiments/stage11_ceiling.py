"""Stage 11: accuracy ceiling check (centralized, no FL) -- a few minutes on Colab.

Answers "is ~0.73 accuracy the model/data limit, or is FL losing it?" by training
on the WHOLE client pool at once and evaluating on the same global test set:

1. ``mlp``        the FL model (6.1 MLP, same training settings), current preprocessing
2. ``mlp_log1p``  same, with sign(x)·log1p(|x|) applied to the raw features before
                  scaling (CICIoT2023 features are heavy-tailed)
3. ``rf``         Random Forest on a stratified subsample (is the data separable at all?)

Nothing in the FL pipeline is changed. Output: a metrics table, the largest
confusions, and <results_dir>/ceiling_check.csv.

    python experiments/stage11_ceiling.py                 # real data (Stage-1 cache)
    python experiments/stage11_ceiling.py --epochs 5      # faster
    python experiments/stage11_ceiling.py --synthetic     # local check
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.data.ciciot2023 import load_or_build_sample  # noqa: E402
from src.data.preprocess import build_bundle  # noqa: E402
from src.data.synthetic import SYNTHETIC_FL_COUNTS, make_synthetic_sample  # noqa: E402
from src.fl.client import train_local  # noqa: E402
from src.metrics.detection import detection_metrics, predict  # noqa: E402
from src.models.mlp import build_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def signed_log1p(X: np.ndarray) -> np.ndarray:
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)


def top_confusions(y_true, y_pred, names, k=5) -> list:
    """The k largest off-diagonal cells as (true, predicted, share of the true class)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names))).astype(float)
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    np.fill_diagonal(share, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-share, axis=None), share.shape))[0][:k]
    return [(names[i], names[j], share[i, j]) for i, j in idx if share[i, j] > 0]


def run_mlp(bundle, cfg, epochs):
    torch.manual_seed(cfg["seed"])
    model = build_model(bundle.n_features, bundle.n_classes, cfg["model"])
    train_local(model, bundle.X_pool, bundle.y_pool, cfg["training"], bundle.n_classes,
                seed=cfg["seed"], epochs=epochs)
    return predict(model, bundle.X_test, cfg["fl"]["eval_batch_size"])


def run_rf(bundle, cfg, n_rows):
    X, y = bundle.X_pool, bundle.y_pool
    if len(y) > n_rows:
        X, _, y, _ = train_test_split(X, y, train_size=n_rows, stratify=y,
                                      random_state=cfg["seed"])
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=cfg["seed"],
                                class_weight="balanced")
    return rf.fit(X, y).predict(bundle.X_test)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=10, help="MLP epochs over the whole pool")
    ap.add_argument("--rf-rows", type=int, default=200_000, help="RF training subsample")
    ap.add_argument("--skip-rf", action="store_true")
    ap.add_argument("--out", help="CSV path (default: <results_dir>/ceiling_check.csv)")
    args = ap.parse_args(argv)

    cfg = load_config("ciciot2023")
    cfg["data"]["root_size_proposed"] = None        # same pool as the FL runs' baselines
    set_seed(cfg["seed"])
    if args.synthetic:
        cfg["data"]["root_size"] = 120
        sample = make_synthetic_sample(SYNTHETIC_FL_COUNTS, cfg["seed"])
    else:
        sample = load_or_build_sample(cfg)

    bundles = {"mlp": build_bundle(sample, cfg)}
    bundles["mlp_log1p"] = build_bundle(replace(sample, X=signed_log1p(sample.X)), cfg)
    names = bundles["mlp"].class_names
    print(f"pool {len(bundles['mlp'].y_pool):,} rows, test {len(bundles['mlp'].y_test):,} rows, "
          f"{bundles['mlp'].n_features} features")

    results, confusions = {}, {}
    jobs = [("mlp", lambda: run_mlp(bundles["mlp"], cfg, args.epochs)),
            ("mlp_log1p", lambda: run_mlp(bundles["mlp_log1p"], cfg, args.epochs))]
    if not args.skip_rf:
        jobs.append(("rf", lambda: run_rf(bundles["mlp"], cfg, args.rf_rows)))
    y_test = bundles["mlp"].y_test
    for name, job in jobs:
        t0 = time.perf_counter()
        y_pred = job()
        results[name] = detection_metrics(y_test, y_pred, names)
        results[name]["time_s"] = time.perf_counter() - t0
        confusions[name] = top_confusions(y_test, y_pred, names)
        r = results[name]
        print(f"{name:10s} acc={r['accuracy']:.4f} F1={r['macro_f1']:.4f} "
              f"mcc={r['mcc']:.4f}  ({r['time_s']:.0f}s)", flush=True)

    table = pd.DataFrame(results)
    print("\n" + table.round(4).to_string())
    for name, conf in confusions.items():
        print(f"\nlargest confusions, {name}:")
        for t, p, s in conf:
            print(f"  {t:>10s} -> {p:<10s} {s:6.1%} of {t}")

    out = Path(args.out) if args.out else Path(cfg["paths"]["results_dir"]) / "ceiling_check.csv"
    if not args.synthetic or args.out:
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out)
        print(f"\nSaved: {out}")
    return table


if __name__ == "__main__":
    main()
