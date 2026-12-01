"""Controls CO-1..CO-6 (spec §16): the validation pipeline is itself tested on data whose truth is known.

- CO-1: a null strategy / zero-edge data must be rejected by G2.
- CO-2: a strategy with a planted, recoverable edge must pass G2 (and the G3 window rule).
- CO-3: both are reproducible from the registry (same input hash -> identical results hash).
- CO-4: the same holds under overlapping, autocorrelated observations (dependence-robust inference).
- CO-5: any change to validation/simulator/model code changes `pipeline_version()`; controls are stale until re-run.
- CO-6: control experiments are recorded with fixture=True and can never be used as evidence.
"""
from __future__ import annotations

import importlib
import inspect
import math

import numpy as np

from ..core import events as E
from ..core.clock import NO_CORRECTION
from ..core.hashing import code_hash, hash_obj, rng
from ..sim.models import SimConfig
from ..sim.runner import run_strategy
from ..strategy.fixtures import NullStrategy, PlantedEdgeStrategy
from .registry import Registry
from .validation import G2Config, PrimarySeries, bucket_from_equity, evaluate_g2
from .walkforward import GateConfig, WindowResult, evaluate_g3

S = 10**9
MS = 10**6
EXL = E.EXCH_EVENT | E.LOCAL_EVENT
B, A = E.BUY_EVENT, E.SELL_EVENT

PIPELINE_MODULES = ("hft.research.validation", "hft.research.walkforward", "hft.research.capacity",
                    "hft.sim.engine", "hft.sim.models", "hft.sim.impact", "hft.sim.book", "hft.core.accounting",
                    "hft.strategy.base", "hft.oms.oms")


class StaleControls(RuntimeError):
    """CO-5: evaluation refused because controls CO-1..4 are not green at the current pipeline version."""


def pipeline_version(overrides: dict[str, str] | None = None) -> str:
    """Hash of the source of everything that can change a verdict. `overrides` lets tests simulate an edit."""
    overrides = overrides or {}
    srcs = []
    for m in PIPELINE_MODULES:
        srcs.append(m + "\n" + overrides.get(m, inspect.getsource(importlib.import_module(m))))
    return code_hash(*srcs)[:16]


def require_green_controls(reg: Registry, version: str | None = None) -> str:
    v = version or pipeline_version()
    if not reg.controls_green(v):
        raise StaleControls(f"controls CO-1..4 are not green at pipeline version {v}; run `hft research controls`")
    return v


# ----------------------------------------------------------------------------------------------- synthetic data
def episode_feed(seed: int, *, episodes: int = 300, accuracy: float = 0.85, move: float = 0.6, mid0: float = 100.0,
                 tick: float = 0.1, period_ns: int = 5 * S, levels: int = 10, feed_lat: int = MS) -> np.ndarray:
    """Synthetic imbalance-then-move feed. Each episode: the book shows an imbalance (heavy side = signal), 0.5 s later
    the whole book moves by `move` in a hidden direction; the signal agrees with the direction with probability
    `accuracy`. accuracy=0.5 is a zero-edge feed (signal carries no information). Truth is known by construction."""
    g = rng(seed, "episode_feed")
    rows: list[tuple] = []

    def ev(kind, side, ts, px, qty):
        rows.append((kind | side | EXL, ts, ts + feed_lat, px, qty))

    def snap(ts, mid, bq, aq):
        ev(E.DEPTH_CLEAR_EVENT, B, ts - 1, 0, 0)
        ev(E.DEPTH_CLEAR_EVENT, A, ts - 1, 0, 0)
        for i in range(levels):
            ev(E.DEPTH_SNAPSHOT_EVENT, B, ts, round(mid - tick / 2 - i * tick, 8), bq)
            ev(E.DEPTH_SNAPSHOT_EVENT, A, ts, round(mid + tick / 2 + i * tick, 8), aq)

    mid = mid0
    snap(S, mid, 5.0, 5.0)
    for i in range(episodes):
        T = 2 * S + i * period_ns
        d = 1 if g.random() < 0.5 else -1
        sig = d if g.random() < accuracy else -d
        snap(T, mid, 10.0 if sig > 0 else 2.0, 2.0 if sig > 0 else 10.0)
        mid = round(mid + d * move, 8)
        snap(T + 500 * MS, mid, 5.0, 5.0)
    rows.sort(key=lambda r: r[1])
    return E.make(rows)


def planted_edge_feed(seed: int, **kw) -> np.ndarray:
    return episode_feed(seed, accuracy=kw.pop("accuracy", 0.85), **kw)


def null_feed(seed: int, **kw) -> np.ndarray:
    return episode_feed(seed, accuracy=0.5, **kw)


def ar1_series(seed: int, n: int, phi: float, mean: float, sd: float = 1.0) -> np.ndarray:
    g = rng(seed, "ar1")
    e = g.normal(0.0, sd * math.sqrt(1 - phi * phi), n)
    x = np.empty(n)
    x[0] = g.normal(0.0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x + mean


# ----------------------------------------------------------------------------------------------- runs
def run_bucket_series(events: np.ndarray, strategy, *, delta_ns: int = 5 * S, cfg: SimConfig | None = None,
                      horizon_ns: int = 3 * S, run_id: str = "ctl") -> tuple[PrimarySeries, dict]:
    res = run_strategy(events, strategy, cfg or SimConfig(), decision_interval_ns=50 * MS, run_id=run_id,
                       decision_log=False)
    vals = bucket_from_equity(res.equity, res.t0, res.t1, delta_ns, start_equity=res.sim.cfg.start_balance)
    return PrimarySeries("bucket", vals, horizon_ns, delta_ns), res.summary()


def _planted(**kw) -> PlantedEdgeStrategy:
    return PlantedEdgeStrategy(qty=1.0, hold_ns=2 * S, **kw)


def _evaluate(series: PrimarySeries, seed: int = 0) -> dict:
    return evaluate_g2(series, n_trials=1, cfg=G2Config(n_boot=400), seed=seed)


def _g3_from_series(series: PrimarySeries, k: int = 6, cfg: GateConfig | None = None) -> dict:
    cfg = cfg or GateConfig(n_min=10)
    x = series.values
    cap = 1000.0
    chunks = np.array_split(x, k)
    wins = [WindowResult(float(c.sum() / cap), int(len(c)), "active", list(np.cumsum(c) / cap)) for c in chunks]
    r = evaluate_g3(wins, cfg, sensitivity_ok=True)
    return {"decision": r.decision, "violated": r.violated, "insufficient": r.insufficient}


# ----------------------------------------------------------------------------------------------- the suite
def run_controls(reg: Registry, cat, *, directory=None, episodes: int = 300, seed: int = 7) -> dict:
    """Run CO-1..CO-6, persist results in the registry against the current pipeline version. Returns a summary."""
    ver = pipeline_version()
    out: dict[str, dict] = {}

    def dataset(arr, name):
        return cat.add_dataset(arr, name=name, symbol="SYNTH", source="synthetic", tag="integration_fixture",
                               files_hash=hash_obj(name), correction=NO_CORRECTION, quality={"score": 1.0},
                               directory=directory)

    plant_ev, null_ev = planted_edge_feed(seed, episodes=episodes), null_feed(seed, episodes=episodes)
    d_plant, d_null = dataset(plant_ev, "control_planted"), dataset(null_ev, "control_null")
    sw = reg.start_sweep("controls", "controls")

    def exp(name, strat, did, series, summary, verdict):
        return reg.record(name=name, strategy_id=strat.strategy_id, strategy_version="1",
                          code_hash=code_hash(inspect.getsource(type(strat))), dataset_id=did,
                          params=strat.params(), models={"sim": SimConfig().canonical()}, seed=seed,
                          results={"g2": verdict, "series_hash": hash_obj(series.values.tolist()), "run": summary},
                          verdict=verdict["verdict"], fixture=True, sweep_id=sw, pipeline_version=ver)

    # CO-1: null rejected (null strategy on null data -> degenerate; planted rule on zero-edge data -> FAIL)
    s_null, sum_null = run_bucket_series(null_ev, NullStrategy())
    v_null = _evaluate(s_null)
    s_zero, sum_zero = run_bucket_series(null_ev, _planted())
    v_zero = _evaluate(s_zero)
    co1 = v_null["verdict"] == "FAIL" and v_zero["verdict"] == "FAIL"
    out["CO-1"] = {"passed": co1, "null_strategy": v_null["verdict"], "zero_edge_data": v_zero["verdict"]}
    exp("co1_null_strategy", NullStrategy(), d_null, s_null, sum_null, v_null)
    exp("co1_zero_edge", _planted(), d_null, s_zero, sum_zero, v_zero)

    # CO-2: planted edge passes G2 and G3
    s_pl, sum_pl = run_bucket_series(plant_ev, _planted())
    v_pl = _evaluate(s_pl)
    g3 = _g3_from_series(s_pl)
    co2 = v_pl["verdict"] == "PASS" and g3["decision"] == "PASS"
    out["CO-2"] = {"passed": co2, "g2": v_pl["verdict"], "g3": g3["decision"], "mean": v_pl["mean"]}
    id_pl = exp("co2_planted_edge", _planted(), d_plant, s_pl, sum_pl, v_pl)

    # CO-3: reproducible from the registry
    s_pl2, _ = run_bucket_series(plant_ev, _planted())
    first = reg.get(id_pl)
    same_series = hash_obj(s_pl2.values.tolist()) == first["results"]["series_hash"]
    same_input = first["input_hash"] == reg.input_hash(dataset_id=d_plant, code_hash=first["code_hash"],
                                                       params=first["params"], models=first["models"], seed=seed)
    co3 = same_series and same_input and _evaluate(s_pl2)["verdict"] == first["verdict"]
    out["CO-3"] = {"passed": bool(co3), "same_series": same_series, "same_input_hash": same_input}

    # CO-4: dependence-robust: AR(1) rho=0.8 zero-mean is rejected at ~alpha; positive-mean AR(1) is recovered
    n, trials = 400, 30
    fp = sum(_evaluate(PrimarySeries("bucket", ar1_series(s, n, 0.8, 0.0), 3 * S, S), s)["verdict"] == "PASS"
             for s in range(trials))
    tp = sum(_evaluate(PrimarySeries("bucket", ar1_series(100 + s, n, 0.8, 0.8), 3 * S, S), s)["verdict"] == "PASS"
             for s in range(trials))
    co4 = fp / trials <= 0.10 and tp / trials >= 0.80
    out["CO-4"] = {"passed": co4, "false_positive_rate": fp / trials, "power": tp / trials, "trials": trials}

    # CO-5: pipeline_version reacts to code changes and controls are stale until re-run
    edited = pipeline_version({"hft.research.validation": "# edited"})
    co5 = edited != ver
    out["CO-5"] = {"passed": co5, "version": ver, "edited_version": edited}

    # CO-6: fixture quarantine
    from .registry import FixtureEvidenceError
    try:
        reg.evidence(id_pl)
        co6 = False
    except FixtureEvidenceError:
        co6 = True
    out["CO-6"] = {"passed": co6}

    for name, r in out.items():
        reg.record_control(ver, name, bool(r["passed"]), r)
    out["pipeline_version"] = ver
    out["green"] = reg.controls_green(ver)
    return out
