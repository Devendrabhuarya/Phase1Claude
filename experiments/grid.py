"""Experiment grid (Architecture README 7.3) as a list of run specifications.

A run is one (method, attack, malicious fraction, placement, alpha, seed)
combination. ``build_grid(cfg, blocks)`` returns the runs of the requested
blocks in the README priority order:

1. ``main``          baselines + proposed V5, alpha = 0.5, spread placement
2. ``concentrated``  same methods, concentrated placement
3. ``ablation``      proposed V1..V5, alpha = 0.5, spread
4. ``alpha01``       baselines + proposed V5, alpha = 0.1 (hard non-IID), spread
(+ ``mini``: fast V5 tuning grid from ``experiment.mini`` — fedavg, fltrust, V5;
 + ``smoke``: a tiny grid from ``experiment.smoke`` to test the pipeline.)
Stage 11: ``all`` = main, concentrated, alpha01 (ablation only when named).

Rules:
* Fraction 0 means no attacker, so the attack type and placement do not matter:
  there is one clean run per (method, alpha, seed), with attack ``none`` and
  placement ``spread``. Blocks that contain the same run share it (de-duplicated
  by ``run_id``), e.g. the clean runs and V5 of the ablation are taken from ``main``.
* Runs are ordered block by block, and inside a block seed by seed, so after the
  first pass over seed 0 a complete (single-seed) picture already exists.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

BLOCKS = ("main", "concentrated", "ablation", "alpha01", "mini", "smoke")


@dataclass(frozen=True)
class RunSpec:
    """One cell of the grid. ``method`` is an aggregator name or ``proposed:Vk``."""

    method: str
    attack: str
    fraction: float
    placement: str
    alpha: float
    seed_index: int

    @property
    def run_id(self) -> str:
        m = self.method.replace(":", "_")
        return (f"{m}__{self.attack}__f{self.fraction:.2f}__{self.placement}"
                f"__a{self.alpha:g}__s{self.seed_index}")

    def apply(self, cfg: dict) -> dict:
        """Return a copy of ``cfg`` configured for this run."""
        c = copy.deepcopy(cfg)
        name, _, variant = self.method.partition(":")
        c["aggregator"]["name"] = name
        if variant:
            c["ablation"]["variant"] = variant
        c["attacks"].update(type=self.attack, malicious_fraction=self.fraction,
                            placement=self.placement)
        c["partition"]["dirichlet_alpha"] = self.alpha
        c["seed"] = int(cfg["seed"]) + self.seed_index
        return c

    def as_dict(self) -> dict:
        return {"run_id": self.run_id, "method": self.method, "attack": self.attack,
                "fraction": self.fraction, "placement": self.placement, "alpha": self.alpha,
                "seed_index": self.seed_index}


def cells(methods, attacks, fractions, placements, alphas, n_seeds) -> list:
    """All runs of one block, seed-major, with fraction-0 runs collapsed to one clean run."""
    out = []
    for s in range(n_seeds):
        for alpha in alphas:
            for placement in placements:
                for frac in fractions:
                    for attack in (["none"] if frac == 0 else attacks):
                        for m in methods:
                            out.append(RunSpec(m, attack, float(frac),
                                               "spread" if frac == 0 else placement,
                                               float(alpha), s))
    return out


def block_runs(cfg: dict, block: str, n_seeds: int | None = None) -> list:
    """Runs of one named block (see module docstring)."""
    e = cfg["experiment"]
    n = e["n_seeds"] if n_seeds is None else n_seeds
    main_methods = list(e["baselines"]) + [e["proposed"]]
    alpha_main, alpha_hard = cfg["partition"]["dirichlet_alpha"], cfg["partition"]["dirichlet_alpha_hard"]
    attacks, fracs = e["attacks"], e["malicious_fractions"]
    if block == "main":
        return cells(main_methods, attacks, fracs, ["spread"], [alpha_main], n)
    if block == "concentrated":
        return cells(main_methods, attacks, [f for f in fracs if f > 0], ["concentrated"], [alpha_main], n)
    if block == "ablation":
        variants = [f"proposed:{v}" for v in e["ablation_variants"]]
        return cells(variants, attacks, fracs, ["spread"], [alpha_main], n)
    if block == "alpha01":
        return cells(main_methods, attacks, fracs, ["spread"], [alpha_hard], n)
    if block in ("smoke", "mini"):
        s = e[block]
        return cells(s["methods"], s["attacks"], s["malicious_fractions"], s["placements"],
                     s["alphas"], s["n_seeds"] if n_seeds is None else n_seeds)
    raise ValueError(f"Unknown grid block '{block}'. Choose from {BLOCKS} or 'all'.")


def build_grid(cfg: dict, blocks=("all",), n_seeds: int | None = None) -> list:
    """Runs of ``blocks`` (``"all"`` = the README priority order), de-duplicated by run_id."""
    names = []
    for b in blocks:
        names.extend(cfg["experiment"]["priority"] if b == "all" else [b])
    seen, out = set(), []
    for b in names:
        for r in block_runs(cfg, b, n_seeds):
            if r.run_id not in seen:
                seen.add(r.run_id)
                out.append(r)
    return out
