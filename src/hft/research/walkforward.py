"""Walk-forward (spec §11.2) and the quantitative G3 rule W1..W8 (§11.2.1). `evaluate_g3` is a pure function of the
gate config and the per-window out-of-sample series; windows are fixed before evaluation and never shortened/merged."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from ..core.hashing import hash_obj


@dataclass(frozen=True)
class GateConfig:
    version: str = "gate-v1"
    K_min: int = 6
    n_min: int = 30
    p_win: float = 0.70
    L_win: float = 0.03          # fraction of allocated capital
    D_max: float = 0.10          # fraction of allocated capital

    def params(self) -> dict:
        return asdict(self)


@dataclass
class WindowResult:
    ret: float                   # OOS net return, fraction of allocated capital
    n_obs: int                   # primary-unit observations in the window
    status: str = "active"       # active | inactive | halted
    path: list[float] = field(default_factory=list)   # per-bucket net increments (fraction of capital), in time order


@dataclass
class G3Result:
    decision: str                # PASS | FAIL | INSUFFICIENT
    criteria: dict
    violated: list[str]
    insufficient: list[str]
    gate_version: str


def _eff_ret(w: WindowResult) -> float:
    return min(w.ret, 0.0) if w.status in ("inactive", "halted") else w.ret


def max_drawdown(increments) -> float:
    """Peak-to-trough drawdown of the cumulative curve (starting at 0), as a positive number."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(increments, dtype=float))])
    return float(np.max(np.maximum.accumulate(c) - c))


def evaluate_g3(windows: list[WindowResult], cfg: GateConfig, sensitivity_ok: bool | None) -> G3Result:
    K = len(windows)
    r = np.array([_eff_ret(w) for w in windows], dtype=float)
    crit: dict = {"K": K, "K_min": cfg.K_min}
    violated: list[str] = []
    insufficient: list[str] = []

    crit["W1_K_ok"] = K >= cfg.K_min
    if not crit["W1_K_ok"]:
        insufficient.append("W1")

    short = [i for i, w in enumerate(windows) if w.status == "active" and w.n_obs < cfg.n_min]
    crit["W2_short_windows"] = short
    if short:
        insufficient.append("W2")

    pooled = float(r.sum()) if K else 0.0
    crit["W3_pooled"] = pooled
    if not pooled > 0:
        violated.append("W3")

    breadth = float((r > 0).sum() / K) if K else 0.0
    crit["W4_breadth"] = breadth
    if breadth < cfg.p_win - 1e-12:
        violated.append("W4")

    worst = float(r.min()) if K else 0.0
    crit["W5_worst"] = worst
    if worst < -cfg.L_win - 1e-12:
        violated.append("W5")

    if all(len(w.path) for w in windows) and K:
        inc = np.concatenate([np.asarray(w.path, dtype=float) for w in windows])
        crit["W6_basis"] = "intra-window path"
    else:
        inc = r
        crit["W6_basis"] = "window returns"
    dd = max_drawdown(inc) if K else 0.0
    crit["W6_drawdown"] = dd
    if dd > cfg.D_max + 1e-12:
        violated.append("W6")

    best_removed = float(pooled - r.max()) if K else 0.0
    crit["W7_best_removed"] = best_removed
    if not best_removed > 0:
        violated.append("W7")

    crit["W8_sensitivity_ok"] = sensitivity_ok
    if sensitivity_ok is False:
        violated.append("W8")
    elif sensitivity_ok is None:
        insufficient.append("W8")

    if violated:
        decision = "FAIL"
    elif insufficient:
        decision = "INSUFFICIENT"
    else:
        decision = "PASS"
    return G3Result(decision, crit, violated, insufficient, cfg.version)


# ------------------------------------------------------------------------------------------ window planning
@dataclass
class WindowPlan:
    windows: list[dict]          # {train:(a,b), oos:(a,b), embargo_end:int}
    K: int
    sufficient: bool
    reason: str
    plan_hash: str


def plan_windows(t0: int, t1: int, cfg: GateConfig, *, min_window_ns: int, purge_ns: int = 0,
                 embargo_ns: int = 0, K: int | None = None) -> WindowPlan:
    """K equal, non-overlapping OOS windows of at least `min_window_ns`. If the data cannot hold K_min windows the
    plan is flagged insufficient; windows are never shortened or merged (WF-5)."""
    K_max = int((t1 - t0) // max(1, min_window_ns))
    K = min(K_max, K) if K else K_max
    sufficient = K >= cfg.K_min
    reason = "" if sufficient else f"data holds {K} windows of {min_window_ns} ns; K_min={cfg.K_min}"
    w = (t1 - t0) // max(1, K) if K else 0
    wins = []
    for k in range(K):
        a = t0 + k * w
        b = t1 if k == K - 1 else a + w
        wins.append({"train": (t0, max(t0, a - purge_ns)), "oos": (a, b), "embargo_end": b + embargo_ns})
    h = hash_obj({"t0": t0, "t1": t1, "K": K, "windows": wins, "purge": purge_ns, "embargo": embargo_ns,
                  "gate": cfg.params()})
    return WindowPlan(wins, K, sufficient, reason, h)


def train_mask(sample_ts: np.ndarray, oos_start: int, oos_end: int, *, label_h_ns: int, purge_ns: int,
               embargo_ns: int) -> np.ndarray:
    """Training-sample mask for a purged/embargoed split: drop samples whose label horizon [t, t+h] reaches into
    the OOS window (purge) and samples within the embargo after it."""
    ts = np.asarray(sample_ts, dtype=np.int64)
    before = ts + label_h_ns + purge_ns < oos_start
    after = ts >= oos_end + embargo_ns
    return before | after
