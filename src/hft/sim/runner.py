"""Replay driver: feeds a recorded/synthetic event array through Simulator + SimBroker + OMS + StrategyRunner.

Used by research (Phase 5/6) and by the paper engine's replay mode. Time advances on the LOCAL timeline; the strategy
is evaluated every `decision_interval_ns` (a recorded parameter) while the simulator itself is event-level.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hft.broker.sim import SimBroker
from hft.core import events as E
from hft.oms.oms import OMS, OMSConfig
from hft.sim.engine import Simulator
from hft.sim.models import SimConfig
from hft.strategy.base import MarketView, Strategy, StrategyRunner


@dataclass
class RunResult:
    sim: Simulator
    oms: OMS
    runner: StrategyRunner
    equity: list[tuple[int, float, float, float]] = field(default_factory=list)   # (ts, equity, position, mid)
    ticks: int = 0
    t0: int = 0
    t1: int = 0

    @property
    def fills(self):
        return self.sim.fills

    @property
    def decisions(self) -> list[dict]:
        return self.runner.decisions

    def summary(self) -> dict:
        eq0 = self.sim.cfg.start_balance
        last = self.equity[-1][1] if self.equity else eq0
        return {"ticks": self.ticks, "fills": len(self.sim.fills), "decisions": len(self.runner.decisions),
                "vetoes": self.runner.vetoes, "start_equity": eq0, "end_equity": last, "pnl": last - eq0,
                "position": self.sim.ledger.position, "oms_halted": self.oms.halted,
                "halt_reason": self.oms.halt_reason}


def run_strategy(events: np.ndarray, strategy: Strategy, cfg: SimConfig | None = None, *, fair: str | None = None,
                 risk=None, decision_interval_ns: int = 50 * 10**6, equity_interval_ns: int = 10**9,
                 t0: int | None = None, t1: int | None = None, run_id: str = "run", journal=None,
                 decision_log: bool = True, oms_cfg: OMSConfig | None = None, on_tick=None) -> RunResult:
    cfg = cfg or SimConfig()
    ev = np.asarray(events)
    lts = ev["local_ts"][(ev["ev"] & E.LOCAL_EVENT) != 0]
    if len(lts) == 0:
        raise ValueError("no local-timeline events")
    lo, hi = int(lts.min()), int(lts.max())
    t0 = lo if t0 is None else int(t0)
    t1 = hi if t1 is None else int(t1)
    sim = Simulator(ev, cfg, strategy.strategy_id)
    broker = SimBroker(sim)
    oms = OMS(broker, journal=journal, run_id=run_id, cfg=oms_cfg or OMSConfig(log=decision_log))
    view = MarketView(ev)
    runner = StrategyRunner(strategy, view, oms, risk=risk, venue=broker.name, fair=fair, decision_log=decision_log)
    res = RunResult(sim, oms, runner, t0=t0, t1=t1)
    t, next_eq = t0, t0
    while t <= t1 and not sim.ended:
        sim.run_until(t)
        runner.tick(t)
        res.ticks += 1
        if t >= next_eq:
            m = sim.mid()
            if not math.isnan(m):
                res.equity.append((t, sim.ledger.equity(m), sim.ledger.position, m))
            next_eq = t + equity_interval_ns
        if on_tick is not None:
            on_tick(res, t)
        if oms.halted:
            break
        t += decision_interval_ns
    runner.stop()
    return res
