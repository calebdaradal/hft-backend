"""Impact calibration (SIM-5b/5c) and sensitivity sweeps (SIM-5, SIM-7). Results are always ranges, never one number."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np

from hft.core.hashing import hash_obj, rng
from hft.sim.models import STRESS_SCENARIOS, ImpactModel, QueueModel, SimConfig


def calibrate_impact(pct: list[float], slip_bps: list[float], seed: int = 42, n_boot: int = 500,
                     alpha: float = 0.05) -> tuple[ImpactModel, dict]:
    """OLS-through-origin slope (bps per 1% depth consumed) with bootstrap interval and held-out error."""
    x, y = np.asarray(pct, float), np.asarray(slip_bps, float)
    if len(x) < 20:
        raise ValueError("calibration needs >= 20 observations")

    def slope(a, b):
        d = float(a @ a)
        return float(a @ b) / d if d > 0 else 0.0

    k = slope(x, y)
    g = rng(seed, "impact_calibration")
    boots = []
    for _ in range(n_boot):
        i = g.integers(0, len(x), len(x))
        boots.append(slope(x[i], y[i]))
    lo, hi = float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
    perm = g.permutation(len(x))
    a_idx, b_idx = perm[: len(x) // 2], perm[len(x) // 2:]
    kf = slope(x[a_idx], y[a_idx])
    heldout = float(np.sqrt(np.mean((y[b_idx] - kf * x[b_idx]) ** 2)))
    fit_hash = hash_obj({"pct": [float(v) for v in x], "slip": [float(v) for v in y]})
    model = ImpactModel("calibrated", k, False, "calibrated", (lo, hi), heldout, fit_hash)
    model.validate()
    return model, {"k": k, "interval": (lo, hi), "heldout_rmse_bps": heldout, "n": len(x),
                   "significant_nonzero": not (lo <= 0.0 <= hi), "fit_data_hash": fit_hash}


def sweep(run_fn: Callable[[SimConfig], float], variants: dict[str, SimConfig]) -> dict:
    res = {name: float(run_fn(cfg)) for name, cfg in variants.items()}
    vals = list(res.values())
    return {"results": res, "range": (min(vals), max(vals)), "spread": max(vals) - min(vals),
            "config_hashes": {n: c.hash() for n, c in variants.items()}}


def impact_sweep(run_fn, base: SimConfig, scenarios=STRESS_SCENARIOS) -> dict:
    return sweep(run_fn, {s.label: replace(base, impact=s) for s in scenarios})


DEFAULT_QUEUES = (QueueModel("risk_adverse"), QueueModel("power_prob", 2.0), QueueModel("log_prob"))


def queue_sweep(run_fn, base: SimConfig, queues=DEFAULT_QUEUES) -> dict:
    return sweep(run_fn, {f"{q.name}:{q.param}": replace(base, queue=q) for q in queues})
