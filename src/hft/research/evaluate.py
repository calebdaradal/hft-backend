"""Phase 6 evaluation pipeline: G0 -> G1 -> G2 -> G3 for one strategy on one dataset (spec §17).

Rules enforced here:
- controls CO-1..4 must be green at the current pipeline version (CO-5) or evaluation is refused;
- gate config and the primary unit / bucket width / horizon / window plan are DECLARED before any result exists;
- only datasets tagged `recorded` are evidence; legacy / fixture / synthetic data yields verdict NOT_EVIDENCE;
- too little data is INSUFFICIENT, never a pass (K_min windows of n_min buckets are required);
- GATING scenarios are every queue model with impact off; impact stress scenarios are REPORTED as a range;
- every run is recorded in the registry (so DSR deflates by the true number of trials) and checkpointed on disk so an
  interrupted evaluation resumes without recomputing finished scenarios.
"""
from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

from ..core import config
from ..core import events as E
from ..core.hashing import code_hash, hash_obj
from ..obs.logs import get_logger
from ..sim.models import QUEUE_NAMES, STRESS_SCENARIOS, LatencyModel, QueueModel, SimConfig
from ..sim.runner import run_strategy
from ..strategy.fixtures import GLFTStrategy, ImbalanceStrategy
from .capacity import GRID, MIN_NOTIONAL, CapacityGuard, RoundTripProbe, capacity_sweep, shallow_book_feed
from .controls import pipeline_version, require_green_controls
from .registry import Registry
from .validation import G2Config, PrimarySeries, bucket_from_equity, declare_primary, evaluate_g2, sensitivity_plateau
from .walkforward import GateConfig, WindowResult, evaluate_g3, plan_windows

S, MS = 10**9, 10**6
log = get_logger("research")
G0_MIN_SCORE = 0.95
EVIDENCE_TAG = "recorded"
RISK_NOTIONAL_CAP = 300.0     # D17 net position limit (USDT); capacity guard never exceeds it

STRATEGIES = {"glft": GLFTStrategy, "imbalance": ImbalanceStrategy}
SENS_GRIDS = {"glft": {"gamma": (0.025, 0.05, 0.1), "k": (1.0, 1.5, 3.0)}}


@dataclass(frozen=True)
class EvalPlan:
    """Everything declared before results exist (VA-11)."""
    strategy_id: str = "glft"
    params: dict = field(default_factory=dict)
    delta_ns: int = 60 * S            # primary bucket width
    horizon_ns: int = 60 * S          # longest holding / markout horizon
    window_ns: int = 3600 * S         # minimum OOS window length
    seed: int = 0
    decision_interval_ns: int = 100 * MS
    capacity_impact_bps: float = 2.0  # max unwind slippage (bps) for a size to count as capacity
    sensitivity: bool = True
    gate_version: str = "gate-v1"

    def canonical(self) -> dict:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.__dict__.items()}


def make_strategy(plan: EvalPlan, **override):
    cls = STRATEGIES[plan.strategy_id]
    return cls(**{**plan.params, **override})


def _base_cfg(queue: str, impact=None) -> SimConfig:
    kw = {"queue": QueueModel(queue),
          "latency": LatencyModel(entry_ns=5 * MS, resp_ns=5 * MS, validated=False, source="assumed")}
    if impact is not None:
        kw["impact"] = impact
    return SimConfig(**kw)


# ---------------------------------------------------------------------------------------------- one scenario run
def _run_scenario(events, plan: EvalPlan, cfg: SimConfig, guard: CapacityGuard | None, label: str,
                  params_override: dict | None = None, say=None, frac=None) -> dict:
    """`frac(x)` (optional) is told how far through this run we are, 0..1, so the caller can show an overall bar."""
    strat = make_strategy(plan, **(params_override or {}))
    st = {"pct": -1, "p1": -1, "t": time.time()}

    def on_tick(res, t):
        if say is None or res.t1 <= res.t0:
            return
        x = (t - res.t0) / (res.t1 - res.t0)
        p1 = int(100 * x)
        if frac is not None and p1 > st["p1"]:
            st["p1"] = p1
            frac(min(1.0, max(0.0, x)), label)
        pct = p1 // 5 * 5
        if pct > st["pct"]:
            st["pct"] = pct
            say(f"  {label}: {pct}% of the recorded time simulated ({int(time.time() - st['t'])}s elapsed)")

    if say is not None:
        say(f"  {label}: preparing order-book tables (first run on a big dataset takes several minutes)")
        if frac is not None:
            frac(0.0, label)
    res = run_strategy(events, strat, cfg, risk=guard, decision_interval_ns=plan.decision_interval_ns,
                       run_id=f"eval-{label}", decision_log=False, on_tick=on_tick)
    if not res.equity:
        return {"label": label, "ok": False, "reason": "no equity samples (no book)", "t0": res.t0, "t1": res.t1}
    vals = bucket_from_equity(res.equity, res.t0, res.t1, plan.delta_ns, start_equity=cfg.start_balance)
    fill_ts = np.array([getattr(f, "local_ts", 0) or f.ts for f in res.fills], dtype=np.int64)
    halted_at = res.equity[-1][0] if res.oms.halted else None
    return {"label": label, "ok": True, "t0": res.t0, "t1": res.t1, "values": vals.tolist(),
            "fill_ts": fill_ts.tolist(), "halted_at": halted_at, "summary": res.summary(),
            "params": strat.params(), "capital": cfg.start_balance}


def _windows(run: dict, plan: EvalPlan, gate: GateConfig) -> tuple[list[WindowResult], dict]:
    wp = plan_windows(run["t0"], run["t1"], gate, min_window_ns=plan.window_ns)
    vals = np.asarray(run["values"], dtype=float)
    fts = np.asarray(run["fill_ts"], dtype=np.int64)
    cap = float(run["capital"])
    out: list[WindowResult] = []
    for w in wp.windows:
        a, b = w["oos"]
        i0 = int((a - run["t0"]) // plan.delta_ns)
        i1 = len(vals) if b >= run["t1"] else int((b - run["t0"]) // plan.delta_ns)
        c = vals[i0:i1]
        has_fill = bool(((fts >= a) & (fts < b)).any()) if len(fts) else False
        status = "active"
        if run["halted_at"] is not None and a >= run["halted_at"]:
            status = "halted"
        elif not has_fill:
            status = "inactive"
        out.append(WindowResult(float(c.sum() / cap), int(len(c)), status, list(np.cumsum(c) / cap) if len(c) else []))
    return out, {"K": wp.K, "sufficient": wp.sufficient, "reason": wp.reason, "plan_hash": wp.plan_hash}


# ---------------------------------------------------------------------------------------------- capacity (G1)
def capacity_for(events, plan: EvalPlan) -> dict:
    """Unwind capacity: largest grid notional whose market exit still fills >= 99% with slippage <= budget, for every
    queue model. Depth is a declared synthetic profile around the dataset's first price (assumption flagged)."""
    head = events[:2_000_000]                                   # reference price: first valid depth price
    px = head["px"][(head["ev"] & 0xFF) == 4]
    px = px[px > 0]
    ref = float(px[0]) if len(px) else 100.0
    level_qty = 0.5
    res = capacity_sweep(lambda q: RoundTripProbe(q, tick=0.1),
                         lambda: shallow_book_feed(mid0=ref, level_qty=level_qty), grid=GRID, queues=QUEUE_NAMES,
                         ref_px=ref, min_edge_bps=-1e9, min_fill_rate=0.99, seed=plan.seed, tag=plan.strategy_id)
    cap: dict[str, float] = {}
    for q in QUEUE_NAMES:
        ok_until = 0.0
        for n in GRID:
            p = next(x for x in res.points if x.queue == q and x.notional == n)
            if p.fill_rate >= 0.99 and abs(p.impact_bps) <= plan.capacity_impact_bps:
                ok_until = n
            else:
                break
        cap[q] = ok_until
    floor = min(cap.values())
    strat_max = _strategy_max_notional(plan, ref)
    return {"capacity_dollars": cap, "capacity_floor": floor, "ref_px": ref, "basis": "synthetic_depth_profile",
            "level_qty": level_qty, "strategy_max_notional": strat_max, "min_notional": MIN_NOTIONAL,
            "usable": bool(floor >= MIN_NOTIONAL and floor >= strat_max), "curve": res.curve}


def _strategy_max_notional(plan: EvalPlan, px: float) -> float:
    p = make_strategy(plan).params()
    return float(p.get("max_pos", p.get("qty", 0.0)) * px)


# ---------------------------------------------------------------------------------------------- checkpointing
def _ckpt_path(eval_id: str) -> Path:
    return config.subdir("state") / f"eval-{eval_id}.json"


def _load_ckpt(eval_id: str) -> dict:
    p = _ckpt_path(eval_id)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_ckpt(eval_id: str, d: dict) -> None:
    p = _ckpt_path(eval_id)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)


def _combine(decisions: list[str]) -> str:
    if "FAIL" in decisions:
        return "FAIL"
    if "UNSTABLE" in decisions:
        return "UNSTABLE"
    if "INSUFFICIENT" in decisions or not decisions:
        return "INSUFFICIENT"
    return "PASS"


# ---------------------------------------------------------------------------------------------- the pipeline
def evaluate(reg: Registry, cat, dataset_id: int, plan: EvalPlan | None = None, *, events=None,
             progress=None) -> dict:
    plan = plan or EvalPlan()
    say = progress or (lambda m: None)
    ver = require_green_controls(reg)                                   # CO-5: refuse on stale controls
    gate = GateConfig(version=plan.gate_version)
    reg.register_gate_config(gate.version, gate.params())               # WF-7: versioned, immutable
    ds = cat.dataset(dataset_id)
    evidence = ds["tag"] == EVIDENCE_TAG
    ev = cat.load_dataset(dataset_id, mmap=True) if events is None else events
    core_path = (config.subdir("datasets") / f"ds-{int(dataset_id):06d}-{str(ds['content_hash'])[:12]}.core"
                 if events is None else None)
    if core_path is not None and not core_path.exists():
        say("preparing the dataset for simulation (first time only; written to disk, uses little RAM)")
        say("@@PROGRESS|-1|preparing the dataset")
    ev = E.prepare_core(np.asarray(ev), path=core_path)
    strat_src = inspect.getsource(STRATEGIES[plan.strategy_id])
    chash = code_hash(strat_src)
    eval_id = hash_obj({"dataset": ds["content_hash"], "plan": plan.canonical(), "gate": gate.params(),
                        "pipeline": ver, "code": chash})[:16]
    subject = f"eval:{eval_id}"

    # ---- pre-evaluation declaration (before any result exists)
    try:
        reg.declaration(subject)
    except KeyError:
        wp0 = plan_windows(int(ds["start_ts"]), int(ds["end_ts"]), gate, min_window_ns=plan.window_ns)
        declare_primary(reg, subject, unit="bucket", delta_ns=plan.delta_ns, horizon_ns=plan.horizon_ns,
                        extra={"plan": plan.canonical(), "gate": gate.params(), "window_plan_hash": wp0.plan_hash,
                               "dataset_hash": ds["content_hash"]})
    log.info("evaluation_start", eval_id=eval_id, dataset_id=dataset_id, strategy=plan.strategy_id,
             evidence=evidence, pipeline=ver)

    ck = _load_ckpt(eval_id)
    sweep = reg.start_sweep(f"eval:{eval_id}", plan.strategy_id)
    fixture = not evidence

    def record(name, run, params, cfg, results, verdict=""):
        return reg.record(name=name, strategy_id=plan.strategy_id, strategy_version="1", code_hash=chash,
                          dataset_id=dataset_id, params=params, models={"sim": cfg.canonical()}, seed=plan.seed,
                          results=results, verdict=verdict, fixture=fixture, sweep_id=sweep, run_id=f"eval-{name}",
                          pipeline_version=ver)

    # ---- G1 capacity
    if "capacity" not in ck:
        say("capacity sweep")
        say("@@PROGRESS|-1|capacity sweep")
        ck["capacity"] = capacity_for(ev, plan)
        _save_ckpt(eval_id, ck)
    capd = ck["capacity"]
    guard = CapacityGuard(min(capd["capacity_floor"], RISK_NOTIONAL_CAP)) if capd["usable"] else None

    # ---- scenario runs: gating (each queue, impact off) + impact stress range (risk-adverse queue)
    runs = ck.setdefault("runs", {})
    scenarios = [(f"{q}|impact_off", _base_cfg(q, STRESS_SCENARIOS[0])) for q in QUEUE_NAMES]
    scenarios += [(f"risk_adverse|{m.label}", _base_cfg("risk_adverse", m)) for m in STRESS_SCENARIOS[1:]]
    sens = ck.setdefault("sens", {})
    grid = SENS_GRIDS.get(plan.strategy_id)
    combos = []
    if plan.sensitivity and grid:
        names = list(grid)
        combos = [json.dumps(dict(zip(names, c))) for c in product(*[grid[n] for n in names])]
    total = len(scenarios) + len(combos)                                # one "unit" per simulation run
    done = sum(1 for lb, _ in scenarios if lb in runs) + sum(1 for k in combos if k in sens)

    def bar(x, label):                                                  # "@@PROGRESS|overall fraction|label": drives the UI bar
        say(f"@@PROGRESS|{(done + x) / total:.4f}|{label}")

    for label, cfg in scenarios:
        if label not in runs:
            say(f"run {label}")
            runs[label] = _run_scenario(ev, plan, cfg, guard, label, say=say, frac=bar)
            _save_ckpt(eval_id, ck)
            done += 1

    # ---- sensitivity grid (W8) under the most conservative queue model
    for key in combos:
        if key not in sens:
            say(f"sensitivity {key}")
            r = _run_scenario(ev, plan, _base_cfg("risk_adverse", STRESS_SCENARIOS[0]), guard,
                              f"sens-{key}", json.loads(key), say=say, frac=bar)
            sens[key] = float(r["summary"]["pnl"]) if r["ok"] else float("-inf")
            _save_ckpt(eval_id, ck)
            done += 1

    # ---- record every run as a trial, then evaluate gates with the true trial count
    for label, cfg in scenarios:
        r = runs[label]
        if r["ok"]:
            record(label, r, r["params"], cfg, {"summary": r["summary"], "series_hash": hash_obj(r["values"])})
    for key, pnl in sens.items():
        record(f"sens-{key}", None, {**make_strategy(plan).params(), **json.loads(key)},
               _base_cfg("risk_adverse", STRESS_SCENARIOS[0]), {"pnl": pnl})
    n_trials = reg.trials(strategy_id=plan.strategy_id)

    g1_queue, g2_queue, g3_queue, per = {}, {}, {}, {}
    w8 = None
    if sens:
        names = list(grid)
        shape = tuple(len(grid[n]) for n in names)
        arr = np.array([sens[json.dumps(dict(zip(names, c)))] for c in product(*[grid[n] for n in names])])
        pl = sensitivity_plateau(arr.reshape(shape))
        w8 = pl["ok"]
        per["sensitivity"] = {"plateau": pl, "scores": sens}
    for q in QUEUE_NAMES:
        r = runs[f"{q}|impact_off"]
        if not r["ok"]:
            g1_queue[q], g2_queue[q], g3_queue[q] = "FAIL", "INSUFFICIENT", "INSUFFICIENT"
            per[q] = {"reason": r.get("reason")}
            continue
        vals = np.asarray(r["values"])
        pnl = r["summary"]["pnl"]
        g1_queue[q] = "PASS" if pnl > 0 else "FAIL"
        series = PrimarySeries("bucket", vals, plan.horizon_ns, plan.delta_ns)
        g2 = evaluate_g2(series, n_trials=n_trials, cfg=G2Config(), reg=reg, subject=subject, seed=plan.seed)
        wins, wp = _windows(r, plan, gate)
        g3 = evaluate_g3(wins, gate, w8)
        g2_queue[q] = g2["verdict"]
        g3_queue[q] = g3.decision
        per[q] = {"pnl": pnl, "fills": r["summary"]["fills"], "halted": r["summary"]["oms_halted"],
                  "g2": {k: g2.get(k) for k in ("verdict", "reason", "n", "mean", "n_eff", "dsr")},
                  "g3": {"decision": g3.decision, "criteria": g3.criteria, "violated": g3.violated,
                         "insufficient": g3.insufficient}, "windows": wp}

    stress = {}
    for m in STRESS_SCENARIOS[1:]:
        r = runs[f"risk_adverse|{m.label}"]
        stress[m.label] = float(r["summary"]["pnl"]) if r["ok"] else None
    stress["impact_off"] = per.get("risk_adverse", {}).get("pnl")

    g0 = {"decision": "PASS" if ds["quality_score"] >= G0_MIN_SCORE else "FAIL", "score": ds["quality_score"],
          "min_score": G0_MIN_SCORE}
    g1_cap = "PASS" if capd["usable"] else "FAIL"
    gates = {"G0": g0["decision"], "G1": _combine([g1_cap, *g1_queue.values()]),
             "G2": _combine(list(g2_queue.values())), "G3": _combine(list(g3_queue.values()))}
    if any(v == "FAIL" for v in gates.values()):
        overall = "FAIL"
    elif any(v != "PASS" for v in gates.values()):
        overall = "INSUFFICIENT" if all(v in ("PASS", "INSUFFICIENT") for v in gates.values()) else "UNSTABLE"
    else:
        overall = "PASS"
    if not evidence:
        overall = "NOT_EVIDENCE"

    span_h = (ds["end_ts"] - ds["start_ts"]) / 3.6e12
    need_h = gate.K_min * plan.window_ns / 3.6e12
    out = {"eval_id": eval_id, "strategy": plan.strategy_id, "dataset_id": dataset_id, "dataset_tag": ds["tag"],
           "evidence": evidence, "overall": overall, "gates": gates, "g0": g0,
           "g1": {"capacity": capd, "per_queue": g1_queue}, "g2": g2_queue, "g3": g3_queue,
           "per_queue": per, "impact_stress_pnl": stress, "n_trials": n_trials, "pipeline_version": ver,
           "gate_version": gate.version, "plan": plan.canonical(), "span_hours": span_h,
           "hours_needed_for_g3": need_h,
           "note": ("legacy/fixture/synthetic data is never evidence" if not evidence else
                    ("data span below the G3 minimum" if gates["G3"] == "INSUFFICIENT" else ""))}
    out["verdict_exp_id"] = record("verdict", None, make_strategy(plan).params(), _base_cfg("risk_adverse"),
                                   out, overall)
    out_path = config.subdir("reports") / f"eval-{eval_id}.json"
    out_path.write_text(json.dumps(out, indent=2, default=str))
    out["report_path"] = str(out_path)
    log.info("evaluation_done", eval_id=eval_id, overall=overall, gates=gates, span_hours=round(span_h, 3))
    return out
