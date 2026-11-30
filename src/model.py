"""MLP, local training, prediction and detection metrics.

FL code works on flat weight vectors: an update is ``w_client - w_global``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score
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
def predict(model: nn.Module, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    return torch.cat([model(Xt[i:i + batch]).argmax(1) for i in range(0, len(Xt), batch)]).numpy()


def metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names, benign_id: int = 0) -> dict:
    """Accuracy, macro-F1, MCC, per-class recall and the attack->Benign miss rate."""
    labels = list(range(len(class_names)))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    attack = y_true != benign_id
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                      zero_division=0)),
           "mcc": float(matthews_corrcoef(y_true, y_pred)),
           "attack_as_benign": float((y_pred[attack] == benign_id).mean()) if attack.any() else 0.0}
    out.update({f"recall_{c}": float(r) for c, r in zip(class_names, rec)})
    return out
