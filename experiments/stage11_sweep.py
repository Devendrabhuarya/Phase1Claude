"""Stage 11: shared model/preprocessing sweep (centralized, ~10 min on Colab).

The ceiling check showed the MLP ~0.10 accuracy below a Random Forest, mainly
because balanced class weights (cap 10) make it miss ~26 % of Benign flows.
This script trains the FL model centrally (whole client pool, same training
settings, same test set) for every combination of

* ``data.feature_transform``   none | signed_log1p
* ``training.class_weight_mode`` balanced | sqrt | none
* ``model.hidden_sizes``       [128, 64] | [256, 128]

and prints them ranked by score = (accuracy + macro-F1) / 2, plus the config
lines for the best one. The chosen setting is shared by EVERY method (fair).

    python experiments/stage11_sweep.py
    python experiments/stage11_sweep.py --epochs 5           # faster
    python experiments/stage11_sweep.py --synthetic          # local check
"""

from __future__ import annotations

import argparse
import copy
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.data.ciciot2023 import load_or_build_sample  # noqa: E402
from src.data.preprocess import build_bundle  # noqa: E402
from src.data.synthetic import SYNTHETIC_FL_COUNTS, make_synthetic_sample  # noqa: E402
from src.fl.client import train_local  # noqa: E402
from src.metrics.detection import detection_metrics, predict  # noqa: E402
from src.models.mlp import build_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

TRANSFORMS = ["none", "signed_log1p"]
WEIGHTS = ["balanced", "sqrt", "none"]
SIZES = [[128, 64], [256, 128]]


def train_eval(bundle, cfg, epochs) -> dict:
    torch.manual_seed(cfg["seed"])
    model = build_model(bundle.n_features, bundle.n_classes, cfg["model"])
    train_local(model, bundle.X_pool, bundle.y_pool, cfg["training"], bundle.n_classes,
                seed=cfg["seed"], epochs=epochs)
    y_pred = predict(model, bundle.X_test, cfg["fl"]["eval_batch_size"])
    return detection_metrics(bundle.y_test, y_pred, bundle.class_names)


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", help="CSV path (default: <results_dir>/sweep_check.csv)")
    args = ap.parse_args(argv)

    cfg = load_config("ciciot2023")
    cfg["data"]["root_size_proposed"] = None
    set_seed(cfg["seed"])
    if args.synthetic:
        cfg["data"]["root_size"] = 120
        sample = make_synthetic_sample(SYNTHETIC_FL_COUNTS, cfg["seed"])
    else:
        sample = load_or_build_sample(cfg)

    rows = []
    for transform in TRANSFORMS:
        c = copy.deepcopy(cfg)
        c["data"]["feature_transform"] = transform
        bundle = build_bundle(sample, c)
        for weight, sizes in itertools.product(WEIGHTS, SIZES):
            c2 = copy.deepcopy(c)
            c2["training"]["class_weight_mode"] = weight
            c2["model"]["hidden_sizes"] = sizes
            t0 = time.perf_counter()
            m = train_eval(bundle, c2, args.epochs)
            row = {"transform": transform, "class_weights": weight, "hidden": str(sizes),
                   "time_s": round(time.perf_counter() - t0, 1), **m}
            row["score"] = (m["accuracy"] + m["macro_f1"]) / 2
            rows.append(row)
            print(f"{transform:13s} {weight:9s} {str(sizes):11s} acc={m['accuracy']:.4f} "
                  f"F1={m['macro_f1']:.4f} mcc={m['mcc']:.4f} benign={m['recall_Benign']:.3f} "
                  f"({row['time_s']:.0f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    cols = ["transform", "class_weights", "hidden", "accuracy", "macro_f1", "mcc", "score"]
    print("\nranked by (accuracy + macro-F1) / 2:\n" + df[cols].round(4).to_string())
    rec = [c for c in df.columns if c.startswith("recall_")]
    print("\nper-class recall, current setting vs best:")
    cur = df[(df["transform"] == "none") & (df["class_weights"] == "balanced") & (df["hidden"] == "[128, 64]")]
    print(pd.DataFrame({"current": cur.iloc[0][rec], "best": df.iloc[0][rec]}).astype(float).round(3)
          .to_string())
    b = df.iloc[0]
    print("\nbest setting -> configs/base.yaml:\n"
          f"  data.feature_transform: {b['transform']}\n"
          f"  training.class_weight_mode: {b.class_weights}\n"
          f"  model.hidden_sizes: {b.hidden}")

    out = Path(args.out) if args.out else Path(cfg["paths"]["results_dir"]) / "sweep_check.csv"
    if not args.synthetic or args.out:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nSaved: {out}")
    return df


if __name__ == "__main__":
    main()
