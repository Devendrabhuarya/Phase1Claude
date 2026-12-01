"""MLP, local training, prediction and detection metrics.

FL code works on flat weight vectors: an update is ``w_client - w_global``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


def build_model(n_features: int, n_classes: int, cfg: dict) -> nn.Module:
    layers, prev = [], n_features
    for h in cfg["model"]["hidden_sizes"]:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg["model"]["dropout"])]
        prev = h
    layers.append(nn.Linear(prev, n_classes))
    return nn.Sequential(*layers)


def get_weights(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector(model.parameters()).detach().clone()


def set_weights(model: nn.Module, w: torch.Tensor) -> None:
    vector_to_parameters(w.detach().clone(), model.parameters())


def class_weights(y: np.ndarray, n_classes: int, mode: str, cap: float):
    """Loss weights over the locally present classes: balanced n/(k n_c), its sqrt, or none."""
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.ones(n_classes)
    w[present] = counts.sum() / (present.sum() * counts[present])
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"unknown class_weight_mode '{mode}'")
    return torch.tensor(np.minimum(w, cap), dtype=torch.float32)


def train_local(model: nn.Module, X: np.ndarray, y: np.ndarray, n_classes: int, cfg: dict,
                seed: int, epochs: int | None = None, steps: int | None = None) -> None:
    """SGD on (X, y) in place: ``epochs`` passes, or exactly ``steps`` steps if given."""
    t = cfg["training"]
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y, n_classes, t["class_weight_mode"],
                                                       t["class_weight_max"]))
    opt = torch.optim.SGD(model.parameters(), lr=t["lr"], momentum=t["momentum"])
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))                         # dropout masks
    model.train()
    epochs = t["local_epochs"] if epochs is None else epochs
    bs, done, passes = t["batch_size"], 0, 0
    while (steps is None and passes < epochs) or (steps is not None and done < steps):
        order = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), bs):
            if steps is not None and done >= steps:
                break
            b = order[i:i + bs]
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
            done += 1
        passes += 1


def steps_per_round(n: int, cfg: dict) -> int:
    t = cfg["training"]
    return t["local_epochs"] * -(-n // t["batch_size"])


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Class probabilities (softmax), evaluation mode (no dropout)."""
    model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    out = [torch.softmax(model(Xt[i:i + batch]), dim=1) for i in range(0, len(Xt), batch)]
    p = torch.cat(out).double().numpy()
    return p / p.sum(axis=1, keepdims=True)


def metrics(y_true: np.ndarray, proba: np.ndarray, class_names, benign_id: int = 0,
            full: bool = True) -> dict:
    """Detection metrics from predicted probabilities.

    Always: accuracy, balanced accuracy, macro precision / recall / F1, weighted F1,
    MCC, Cohen's kappa, detection rate (attacks flagged as any attack), false-alarm
    rate (Benign flagged as attack), attacks classified as Benign, per-class
    precision / recall / F1.
    ``full`` adds the probability-based metrics (slower): ROC-AUC (macro one-vs-rest;
    binary: AUC of the Attack class), PR-AUC (macro average precision), log loss,
    Brier score and probability RMSE = sqrt(mean (p - one_hot)^2).
    """
    k = len(class_names)
    labels = list(range(k))
    y_pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    attack, benign = y_true != benign_id, y_true == benign_id
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                      zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "detection_rate": float((y_pred[attack] != benign_id).mean()) if attack.any() else np.nan,
        "false_alarm_rate": float((y_pred[benign] != benign_id).mean()) if benign.any() else np.nan,
        "attack_as_benign": float((y_pred[attack] == benign_id).mean()) if attack.any() else 0.0,
    }
    for c, pc, rc, fc in zip(class_names, p, r, f):
        out.update({f"precision_{c}": float(pc), f"recall_{c}": float(rc), f"f1_{c}": float(fc)})
    if full:
        onehot = np.eye(k)[y_true]
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]) if k == 2 else
                                   roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                                 labels=labels))
            out["pr_auc"] = float(average_precision_score(onehot, proba, average="macro"))
        except ValueError:                                   # a class missing from y_true
            out["roc_auc"] = out["pr_auc"] = float("nan")
        out["log_loss"] = float(log_loss(y_true, np.clip(proba, 1e-12, 1), labels=labels))
        sq = (proba - onehot) ** 2
        out["brier"] = float(sq.sum(1).mean())
        out["rmse_prob"] = float(np.sqrt(sq.mean()))
    return out
