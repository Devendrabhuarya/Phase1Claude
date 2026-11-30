"""CICIoT2023: label mapping, class-capped loading, cache, splits, preprocessing.

Pipeline (``prepare_data``):

1. scan the 63 ``Merged*.csv`` files chunk by chunk and keep a uniform random
   sample of at most ``class_cap`` rows per class ("bottom-k" sampling: every
   row gets a random key, the smallest keys are kept), de-duplicated, with
   inf -> NaN. The sample is cached as ``.npz`` on Drive (the scan runs once);
2. stratified split: 20 % test set, ``root_size`` server root rows, rest = pool;
3. fixed per-value transform sign(x)·log1p(|x|) (heavy-tailed features), then
   median imputation + standard scaling fitted on the pool only;
4. task labels: 8 classes, or binary Benign (0) vs Attack (1). The 8-class
   labels are kept as ``yf_*`` because the client partition uses them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

KEY_COL = "__key__"
BENIGN = "Benign"


# ------------------------------------------------------------------ labels


class UnmappedLabelError(ValueError):
    pass


def normalize_label(label) -> str:
    text = str(label).upper()
    for ch in ("-", "_", " "):
        text = text.replace(ch, "")
    return text.strip()


def map_label(label, keywords) -> Optional[str]:
    """First keyword contained in the normalised label decides the class."""
    norm = normalize_label(label)
    for kw, cls in keywords:
        if kw in norm:
            return cls
    return None


def map_labels(labels: pd.Series, keywords) -> pd.Series:
    mapping, unmapped = {}, []
    for raw in labels.unique():
        cls = map_label(raw, keywords)
        (unmapped.append(raw) if cls is None else mapping.__setitem__(raw, cls))
    if unmapped:
        raise UnmappedLabelError(f"labels matching no keyword: {sorted(map(str, unmapped))}")
    return labels.map(mapping)


# ------------------------------------------------------------------ class-capped sample


@dataclass
class SampledData:
    """Class-capped raw sample (not split or scaled)."""

    X: np.ndarray
    y: np.ndarray
    feature_names: list
    class_names: list
    raw_label_counts: pd.Series = field(default_factory=lambda: pd.Series(dtype="int64"))
    class_rows_seen: pd.Series = field(default_factory=lambda: pd.Series(dtype="int64"))


def load_class_capped(files: Sequence[Path], cfg: dict, verbose: bool = True) -> SampledData:
    """Scan ``files`` and keep <= cap rows per class, uniformly over all files."""
    d = cfg["data"]
    label_col, classes = d["label_column"], list(d["classes"])
    caps = {c: int((d.get("class_cap_overrides") or {}).get(c, d["class_cap"])) for c in classes}
    columns = [c.strip() for c in pd.read_csv(files[0], nrows=0).columns]
    feats = [c for c in columns if c != label_col]
    if d.get("n_expected_features") and len(feats) != d["n_expected_features"]:
        raise ValueError(f"expected {d['n_expected_features']} features, found {len(feats)}")
    rng = np.random.default_rng(cfg["seed"])
    kept = dict.fromkeys(classes)
    raw_counts, seen, dropped = {}, dict.fromkeys(classes, 0), 0

    for i, path in enumerate(files):
        for chunk in pd.read_csv(path, chunksize=d["chunk_size"]):
            chunk.columns = [c.strip() for c in chunk.columns]
            bad = chunk[label_col].isna()
            dropped += int(bad.sum())
            chunk = chunk[~bad]
            if chunk.empty:
                continue
            for lab, n in chunk[label_col].value_counts().items():
                raw_counts[lab] = raw_counts.get(lab, 0) + int(n)
            try:
                cls = map_labels(chunk[label_col], d["label_keywords"])
            except UnmappedLabelError as err:
                raise UnmappedLabelError(f"{Path(path).name}: {err}") from None
            X = chunk[feats].apply(pd.to_numeric, errors="coerce").astype(d["float_dtype"])
            X = X.replace([np.inf, -np.inf], np.nan)
            X[KEY_COL] = rng.random(len(X))
            for c, part in X.groupby(cls.to_numpy(), sort=False):
                seen[c] += len(part)
                merged = part if kept[c] is None else pd.concat([kept[c], part], ignore_index=True)
                if d["drop_duplicates"]:
                    merged = merged.drop_duplicates(subset=feats)
                kept[c] = merged.nsmallest(caps[c], KEY_COL) if len(merged) > caps[c] else merged
        if verbose:
            print(f"[{i + 1}/{len(files)}] {Path(path).name}: "
                  f"{ {c: 0 if kept[c] is None else len(kept[c]) for c in classes} }", flush=True)
    if dropped and verbose:
        print(f"dropped {dropped} rows with an empty label")
    Xs, ys = [], []
    for k, c in enumerate(classes):
        if kept[c] is not None and len(kept[c]):
            df = kept[c].sort_values(KEY_COL)
            Xs.append(df[feats].to_numpy(dtype=d["float_dtype"]))
            ys.append(np.full(len(df), k, dtype=np.int64))
    return SampledData(np.concatenate(Xs), np.concatenate(ys), feats, classes,
                       pd.Series(raw_counts, name="count"), pd.Series(seen, name="seen"))


def cache_path(cfg: dict, n_files: int) -> Path:
    """Same naming as the v1 project, so the existing Drive cache is re-used."""
    d = cfg["data"]
    over = "".join(f"_{k}{v}" for k, v in sorted((d.get("class_cap_overrides") or {}).items()))
    name = (f"{cfg['dataset']}_files{n_files}_cap{d['class_cap']}{over}_seed{cfg['seed']}"
            f"_dedup{int(d['drop_duplicates'])}.npz")
    return Path(cfg["paths"]["cache_dir"]) / name


def save_sample(s: SampledData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=s.X, y=s.y, feature_names=np.array(s.feature_names, dtype=object),
                        class_names=np.array(s.class_names, dtype=object),
                        raw_labels=np.array([str(k) for k in s.raw_label_counts.index], dtype=object),
                        raw_counts=s.raw_label_counts.to_numpy(), seen=s.class_rows_seen.to_numpy())


def load_sample(path: Path) -> SampledData:
    z = np.load(path, allow_pickle=True)
    names = list(z["class_names"])
    return SampledData(z["X"], z["y"], list(z["feature_names"]), names,
                       pd.Series(z["raw_counts"], index=list(z["raw_labels"]), name="count"),
                       pd.Series(z["seen"], index=names, name="seen"))


def load_or_build_sample(cfg: dict, verbose: bool = True) -> SampledData:
    files = sorted(Path(cfg["paths"]["data_dir"]).glob(cfg["paths"]["file_pattern"]))
    if not files:
        raise FileNotFoundError(f"no {cfg['paths']['file_pattern']} in {cfg['paths']['data_dir']}")
    path = cache_path(cfg, len(files))
    if path.is_file():
        if verbose:
            print(f"Loading cached sample: {path}")
        return load_sample(path)
    s = load_class_capped(files, cfg, verbose)
    save_sample(s, path)
    if verbose:
        print(f"Saved sample cache: {path}")
    return s


# ------------------------------------------------------------------ split + preprocess


def feature_transform(X: np.ndarray, name: Optional[str]) -> np.ndarray:
    if name in (None, "none"):
        return X
    if name == "signed_log1p":
        with np.errstate(invalid="ignore"):
            return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)
    raise ValueError(f"unknown feature_transform '{name}'")


class Preprocessor:
    """Median imputation of NaN/inf + standard scaling, fitted on the pool only."""

    def fit(self, X: np.ndarray) -> "Preprocessor":
        X = np.where(np.isfinite(X), X, np.nan)
        med = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med)
        self.scaler_ = StandardScaler().fit(self._fill(X))
        return self

    def _fill(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, np.nan)
        return np.where(np.isnan(X), self.medians_, X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.scaler_.transform(self._fill(X)).astype(np.float32)


@dataclass
class Data:
    """Scaled arrays for one task. ``y_*`` = task labels, ``yf_*`` = 8-class labels."""

    X_pool: np.ndarray
    y_pool: np.ndarray
    yf_pool: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    yf_test: np.ndarray
    X_root: np.ndarray
    y_root: np.ndarray
    class_names: list
    fine_class_names: list
    feature_names: list

    @property
    def n_features(self) -> int:
        return self.X_pool.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def class_table(self) -> pd.DataFrame:
        k = len(self.fine_class_names)
        return pd.DataFrame({s: np.bincount(y, minlength=k) for s, y in
                             (("pool", self.yf_pool), ("test", self.yf_test))},
                            index=self.fine_class_names)


def task_labels(yf: np.ndarray, fine_names: Sequence[str], task: str):
    """(labels, class names) for ``multiclass`` or ``binary`` (Benign 0 / Attack 1)."""
    if task == "multiclass":
        return yf, list(fine_names)
    if task == "binary":
        return (yf != list(fine_names).index(BENIGN)).astype(np.int64), [BENIGN, "Attack"]
    raise ValueError(f"unknown task '{task}'")


def build_data(sample: SampledData, cfg: dict) -> Data:
    d = cfg["data"]
    idx = np.arange(len(sample.y))
    rest, test = train_test_split(idx, test_size=d["test_fraction"], stratify=sample.y,
                                  random_state=cfg["seed"])
    root, pool = train_test_split(rest, train_size=d["root_size"], stratify=sample.y[rest],
                                  random_state=cfg["seed"])
    X = feature_transform(sample.X, d.get("feature_transform"))
    prep = Preprocessor().fit(X[pool])
    yf = sample.y
    y, names = task_labels(yf, sample.class_names, cfg.get("task", "multiclass"))
    return Data(X_pool=prep.transform(X[pool]), y_pool=y[pool], yf_pool=yf[pool],
                X_test=prep.transform(X[test]), y_test=y[test], yf_test=yf[test],
                X_root=prep.transform(X[root]), y_root=y[root],
                class_names=names, fine_class_names=list(sample.class_names),
                feature_names=list(sample.feature_names))


def prepare_data(cfg: dict, synthetic: bool = False, verbose: bool = True) -> Data:
    if synthetic:
        from src.synthetic import synthetic_sample
        c = dict(cfg, data=dict(cfg["data"], root_size=min(cfg["data"]["root_size"], 120)))
        return build_data(synthetic_sample(cfg["seed"]), c)
    return build_data(load_or_build_sample(cfg, verbose), cfg)
