import numpy as np
import pandas as pd
import pytest

from src.data import (Preprocessor, UnmappedLabelError, build_data, cache_path, feature_transform,
                      load_class_capped, load_sample, map_label, map_labels, save_sample,
                      task_labels)
from src.synthetic import synthetic_sample, write_synthetic_csvs
from src.utils import load_config


@pytest.fixture
def cfg(tmp_path):
    return load_config({"paths": {"cache_dir": str(tmp_path / "cache")},
                        "data": {"class_cap": 100, "class_cap_overrides": {"Benign": 200},
                                 "chunk_size": 300, "root_size": 40}})


def test_label_mapping_order_and_errors(cfg):
    kw = cfg["data"]["label_keywords"]
    assert map_label("DDoS-ICMP_Flood", kw) == "DDoS"        # DDOS checked before DOS
    assert map_label("dos tcp flood", kw) == "DoS"
    assert map_label("MITM-ArpSpoofing", kw) == "Spoofing"
    with pytest.raises(UnmappedLabelError):
        map_labels(pd.Series(["Unknown_Thing"]), kw)


def test_class_capped_loading_and_cache(cfg, tmp_path):
    files = write_synthetic_csvs(tmp_path / "raw", n_files=2, rows=150)
    s = load_class_capped(files, cfg, verbose=False)
    counts = np.bincount(s.y, minlength=8)
    assert counts[0] <= 200 and counts[1:].max() <= 100       # caps respected
    assert counts.min() > 0
    assert not pd.DataFrame(s.X).duplicated().any()           # de-duplicated
    assert not np.isinf(s.X).any()                            # inf -> NaN
    path = cache_path(cfg, 2)
    assert path.name == "ciciot2023_files2_cap100_Benign200_seed42_dedup1.npz"
    save_sample(s, path)
    np.testing.assert_array_equal(s.y, load_sample(path).y)


def test_real_cache_name_matches_v1():
    """The Drive cache written by the v1 project must be found (no 30-min re-scan)."""
    assert cache_path(load_config(), 63).name == \
        "ciciot2023_files63_cap50000_Benign200000_seed42_dedup1.npz"


def test_transform_and_preprocessor():
    X = np.array([[-100.0, 0.0, np.e - 1, np.inf]], dtype=np.float32)
    t = feature_transform(X, "signed_log1p")
    np.testing.assert_allclose(t[0, :3], [-np.log1p(100), 0, 1], rtol=1e-6)
    Xtr = np.array([[1.0, np.nan], [3.0, 2.0], [np.inf, 4.0]])
    out = Preprocessor().fit(Xtr).transform(Xtr)
    assert np.isfinite(out).all() and out.dtype == np.float32


@pytest.mark.parametrize("task,k", [("multiclass", 8), ("binary", 2)])
def test_build_data_tasks(cfg, task, k):
    cfg["task"] = task
    d = build_data(synthetic_sample(0), cfg)
    assert d.n_classes == k and len(d.y_root) == 40
    assert set(np.unique(d.y_test)) == set(range(k))
    assert len(d.yf_pool) == len(d.y_pool) and d.yf_pool.max() == 7     # 8-class kept
    assert len(d.y_pool) + len(d.y_test) + len(d.y_root) == len(synthetic_sample(0).y)
    y, names = task_labels(np.array([0, 3, 0, 7]), d.fine_class_names, "binary")
    assert list(y) == [0, 1, 0, 1] and names == ["Benign", "Attack"]
