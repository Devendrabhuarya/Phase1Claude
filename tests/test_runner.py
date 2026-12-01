from pathlib import Path

from experiments.run import grid_specs, main
from src.utils import load_config


def test_grid_sizes():
    cfg = load_config()
    main_grid = grid_specs(cfg, "main")
    # per seed: centralized + 5 clean + 5 methods x 4 attacks x 2 fractions
    assert len(main_grid) == 3 * (1 + 5 + 40)
    assert len(grid_specs(cfg, "binary")) == 3 * (1 + 5 + 20)
    ids = [s.run_id for s in main_grid]
    assert len(ids) == len(set(ids)) and all("__r" in i for i in ids)


def test_smoke_grid_resumes(tmp_path):
    out = main(["--grid", "smoke", "--synthetic", "--results-dir", str(tmp_path)])
    runs_dir = tmp_path / "synthetic" / "runs"
    n = len(list(runs_dir.glob("*/summary.json")))
    assert n == len(out["specs"]) == 1 + 3 + 3 * 2
    assert Path(out["report"]).is_file()
    main(["--grid", "smoke", "--synthetic", "--results-dir", str(tmp_path)])   # all skipped
    assert len(list(runs_dir.glob("*/summary.json"))) == n


def test_ci_needs_three_seeds():
    import math
    import pandas as pd
    from src.report import ci95
    assert math.isnan(ci95(pd.Series([0.4, 0.5])))
    assert ci95(pd.Series([0.4, 0.5, 0.6])) > 0
