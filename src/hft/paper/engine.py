"""Paper trading engine (spec §13, decision D-paper): near-real-time CHUNKED REPLAY of live-recorded data.

- PA-1: same Simulator / queue / latency / fee models as research replay (the caller passes the very same SimConfig).
- PA-2: paper capital is a hard ceiling (SimConfig margin + RiskEngine + a per-tick exposure check that halts).
- PA-3: `replay_check` re-runs the recorded period from scratch and diffs fills (`fill_divergence`).
- PA-4: orders go through the same OMS / RiskEngine / StrategyRunner path a live broker would use.

Crash-only: every order/fill is journaled write-ahead (OrderJournal). The ledger is REBUILT from the journal on resume
(journal = truth), the cursor resumes after the last journaled action, in-flight orders become UNKNOWN and §8.3 recovery runs.

Chunk boundary (documented deviation): resting orders are cancelled and drained before the Simulator is swapped, and the
last `drain_ns` of each chunk is not used for new decisions.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np

from hft.broker.sim import SimBroker
from hft.core import events as E
from hft.core.accounting import Fill, Ledger
from hft.monitor.monitor import Monitor, Profile, fill_divergence
from hft.obs.logs import get_logger, new_run_id, set_run_id
from hft.oms.oms import OMS, OMSConfig
from hft.risk.engine import RiskConfig, RiskEngine
from hft.sim.engine import Simulator
from hft.sim.models import SimConfig
from hft.store.journal import OrderJournal
from hft.strategy.base import MarketView, Strategy, StrategyRunner

STOPPED = ("killed", "halted", "paused", "capital_breach", "ruin")


def paper_risk_config(capital: float, **kw) -> RiskConfig:
    """Spec-default limits scale with capital (1000 -> 300 / 30 / 100 / 50). Exchange min notional stays 50."""
    base = dict(capital=capital, max_net_notional=0.30 * capital, daily_loss=0.03 * capital,
                drawdown_kill=0.10 * capital, cluster_loss=0.05 * capital)
    base.update(kw)
    return RiskConfig(**base)


@dataclass
class PaperConfig:
    name: str = "paper"
    capital: float = 1000.0
    decision_interval_ns: int = 50 * 10**6
    equity_interval_ns: int = 10**9
    save_every_ns: int = 10 * 10**9
    drain_ns: int = 10**9
    fsync: bool = True


class PaperBroker(SimBroker):
    """SimBroker that survives chunk swaps: monotonic clock, namespaced fill ids, `advance` for the OMS recovery wait."""

    def __init__(self, sim: Simulator, chunk: int, floor_ns: int = 0, name: str = "SIM"):
        super().__init__(sim, name)
        self.chunk, self.floor = chunk, int(floor_ns)

    def now(self) -> int:
        return max(self.sim.now, self.floor)

    def advance(self, ns: int) -> None:
        self.sim.run_until(self.sim.now + int(ns))
        self.floor = max(self.floor, self.sim.now)

    def _ns(self, fid: str) -> str:
        return f"c{self.chunk}-{fid}"

    def poll(self) -> list[dict]:
        out = super().poll()
        for e in out:
            if e["type"] == "fill":
                e["fill_id"] = self._ns(e["fill_id"])
        return out

    def query_orders(self, since_ts: int = 0) -> dict:
        r = super().query_orders(since_ts)
        r["as_of"] = self.now()
        return r

    def query_fills(self, since_ts: int = 0) -> dict:
        r = super().query_fills(since_ts)
        r["as_of"] = self.now()
        for f in r["fills"]:
            f["fill_id"] = self._ns(f["fill_id"])
        return r

    def query_position(self) -> dict:
        return {"as_of": self.now(), "position": self.sim.ledger.position}


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, default=float), encoding="utf-8")
    os.replace(tmp, path)


class PaperEngine:
    def __init__(self, strategy_factory: Callable[[], Strategy], sim_cfg: SimConfig, home_dir, *,
                 cfg: PaperConfig | None = None, risk_cfg: RiskConfig | None = None, profile: Profile | None = None,
                 fair: str | None = None, run_id: str | None = None, oms_cfg: OMSConfig | None = None):
        self.cfg = cfg or PaperConfig()
        self.dir = Path(home_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sim_cfg = sim_cfg
        self.factory, self.fair = strategy_factory, fair
        self.strategy = strategy_factory()
        self.sid = self.strategy.strategy_id
        self.log = get_logger("paper")
        self.oms_cfg = oms_cfg or OMSConfig()
        self._risk_cfg = risk_cfg or paper_risk_config(self.cfg.capital)
        self._profile = profile
        sp = self.dir / "state.json"
        st = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        self.run_id = st.get("run_id") or run_id or new_run_id()
        set_run_id(self.run_id)
        self.chunk = int(st.get("chunk", 0))
        self.cursor = int(st.get("cursor", 0))
        self.status = st.get("status", "ready")
        self.reason = st.get("reason", "")
        self.counts: dict[str, int] = dict(st.get("counts", {}))
        self.ticks = int(st.get("ticks", 0))
        self.max_exposure = float(st.get("max_exposure", 0.0))
        self.created = st.get("created", time.time())
        self.resumed = bool(st)
        self.tail: list[dict] = list(st.get("tail", []))
        self.journal = OrderJournal(self.dir / "orders.journal", fsync=self.cfg.fsync)
        recs = self.journal.records()
        self.ledger, self._jfills = self._rebuild_ledger(recs)
        if recs:
            self.cursor = max(self.cursor, max(int(r.get("ts", 0)) for r in recs))
        self.risk = RiskEngine(self._risk_cfg, self.dir / "risk.json")
        self.monitor = Monitor(profile, self.risk, state_path=self.dir / "monitor.json") if profile else None
        self.oms: OMS | None = None
        self.runner: StrategyRunner | None = None
        self.broker: PaperBroker | None = None
        self.equity: list[tuple] = []
        self._fills_f = open(self.dir / "fills.jsonl", "a", encoding="utf-8")
        self._eq_f = open(self.dir / "equity.jsonl", "a", encoding="utf-8")
        self._chunks_f = open(self.dir / "chunks.jsonl", "a", encoding="utf-8")
        self._last_t = self.cursor
        self._last_mid = math.nan

    # ------------------------------------------------------------------ resume helpers
    def _rebuild_ledger(self, recs: list[dict]):
        sid_of = {r["coid"]: r["strategy_id"] for r in recs if r["t"] == "order"}
        led, fills = Ledger(self.cfg.capital), []
        for r in recs:
            if r["t"] != "fill":
                continue
            f = Fill(r["fill_id"], "", int(r["fts"]), int(r["side"]), float(r["px"]), float(r["qty"]),
                     bool(r["maker"]), float(r["fee"]), r["coid"], sid_of.get(r["coid"], ""), int(r["ts"]))
            try:
                led.apply(f)
            except Exception:
                continue
            fills.append(f)
        return led, fills

    def _seed_ledger(self) -> Ledger:
        led = Ledger.from_state(self.ledger.to_state())
        led.seen = set()                       # simulator fill ids restart per chunk; ours are namespaced separately
        return led

    # ------------------------------------------------------------------ wiring
    def _boot(self, broker: PaperBroker, view: MarketView) -> None:
        self.oms = OMS(broker, journal=self.journal, run_id=self.run_id, cfg=self.oms_cfg)
        self.risk.attach(self.oms)
        for f in self._jfills:                 # risk ledgers may lag the journal after a crash
            if f.strategy_id and f.fill_id not in self.risk._ledger(f.strategy_id).seen:
                self.risk._on_fill(f)
        if self.monitor:
            self.oms.on_fill.append(self.monitor.on_fill)
        self.oms.on_fill.append(self._log_fill)
        self.runner = StrategyRunner(self.strategy, view, self.oms, risk=self.risk, venue=broker.name, fair=self.fair)
        self.log.info("paper_boot", run_id=self.run_id, resumed=self.resumed, cursor=self.cursor,
                      position=self.oms.positions.get("SIM", 0.0), frozen=self.oms.frozen)

    def _log_fill(self, f: Fill) -> None:
        d = f.to_dict()
        d.update(run_id=self.run_id, chunk=self.chunk)
        self._fills_f.write(json.dumps(d, default=float) + "\n")
        self._fills_f.flush()

    # ------------------------------------------------------------------ main step
    def step_chunk(self, events: np.ndarray, t_from: int | None = None) -> dict:
        """Run the strategy over one chunk of normalised events (must contain a depth snapshot at its start)."""
        if self.status in STOPPED:
            return self.summary()
        ev = np.asarray(events)
        loc = ev[(ev["ev"] & E.LOCAL_EVENT) != 0]
        if len(loc) == 0:
            return self.summary()
        lo, hi = int(loc["local_ts"].min()), int(loc["local_ts"].max())
        start = max(lo, self.cursor + 1 if self.cursor else lo, int(t_from or 0))
        stop = hi - self.cfg.drain_ns
        chunk_no = self.chunk
        sim = Simulator(ev, self.sim_cfg, self.sid)
        sim.ledger = self._seed_ledger()
        broker = PaperBroker(sim, chunk_no, self._last_t)
        view = MarketView(ev)
        if self.oms is None:
            self._boot(broker, view)
        else:
            self.oms.venues[broker.name] = broker
            self.runner.view = self.runner.ctx.view = view
        self.broker = broker
        self.status = "running"
        sim.run_until(start)
        t, next_eq, next_save = start, start, start + self.cfg.save_every_ns
        n0 = self.ticks
        try:
            while t <= stop and not sim.ended:
                sim.run_until(t)
                self.runner.tick(t)
                self.ticks += 1
                self._last_t = t
                self.cursor = max(self.cursor, t)
                m = sim.mid()
                if not math.isnan(m):
                    self._last_mid = m
                    self.risk.update(t, m)
                    expo = abs(sim.ledger.position * m)
                    self.max_exposure = max(self.max_exposure, expo)
                    if expo > self.cfg.capital * self.sim_cfg.max_leverage * 1.001:
                        self._stop("capital_breach", f"exposure {expo:.2f} > capital*max_leverage")
                    elif sim.ledger.equity(m) <= 0:
                        self._stop("ruin", "paper equity <= 0")
                    if t >= next_eq:
                        row = {"ts": t, "equity": sim.ledger.equity(m), "position": sim.ledger.position, "mid": m,
                               "pnl": sim.ledger.equity(m) - self.cfg.capital, "chunk": chunk_no,
                               "run_id": self.run_id}
                        self.equity.append(tuple(row.values()))
                        self._eq_f.write(json.dumps(row) + "\n")
                        self._eq_f.flush()
                        next_eq = t + self.cfg.equity_interval_ns
                if self.status not in STOPPED:
                    self._check_blocked(t)
                if self.status in STOPPED:
                    break
                if t >= next_save:
                    self._persist()
                    next_save = t + self.cfg.save_every_ns
                t += self.cfg.decision_interval_ns
            self._drain(sim, hi, t)
        finally:
            self.ledger = Ledger.from_state(sim.ledger.to_state())
            self._chunks_f.write(json.dumps({"chunk": chunk_no, "lo": lo, "hi": hi, "start": start, "stop": stop,
                                             "ticks": self.ticks - n0, "n_events": int(len(ev))}) + "\n")
            self._chunks_f.flush()
            sim.close()
            self.chunk += 1
            if self.status == "running":
                self.status = "idle"
            self._persist()
        return self.summary()

    def _check_blocked(self, t: int) -> None:
        if self.oms.halted:
            self._stop("halted", f"oms halt: {self.oms.halt_reason}")
        elif "portfolio" in self.risk.kills:
            self._stop("killed", self.risk.kills["portfolio"])
        elif self.monitor and self.monitor.level in ("paused", "halted"):
            self._stop(self.monitor.level, f"monitor {self.monitor.level}")

    def _stop(self, status: str, reason: str) -> None:
        if self.status in STOPPED:
            return
        self.status, self.reason = status, reason
        self.log.warn("paper_stopped", status=status, reason=reason, cursor=self.cursor)

    def _drain(self, sim: Simulator, hi: int, t: int) -> None:
        """Cancel resting orders and let them resolve before the simulator is swapped."""
        step = 10 * 10**6
        end = min(hi, t + self.cfg.drain_ns) if not sim.ended else t
        tt = t
        while True:
            self.oms.pump()
            live = self.oms.open_orders()
            if not live:
                break
            for o in live:
                self.oms.cancel(o.coid)
            if tt >= end or sim.ended:
                break
            tt = min(end, tt + step)
            sim.run_until(tt)
            self._last_t = max(self._last_t, tt)
        self.oms.pump()
        for o in self.oms.open_orders():       # could not resolve: let §8.3 recovery settle them against the next sim
            self.oms._to_unknown(o, "chunk_boundary")
            self.oms._need.append("chunk_boundary")
        self._drain_decisions()

    # ------------------------------------------------------------------ persistence / status
    def _drain_decisions(self) -> None:
        ds = self.runner.decisions if self.runner else []
        for d in ds:
            self.counts[d["action"]] = self.counts.get(d["action"], 0) + 1
        if ds:
            self.tail = (self.tail + [{k: v for k, v in d.items() if k in ("sim_ts", "action", "code", "side", "px",
                                                                           "qty", "position", "mid", "fair")}
                                      for d in ds])[-25:]
            ds.clear()

    def _persist(self) -> None:
        self._drain_decisions()
        self.risk.save()
        if self.monitor:
            self.monitor.save()
        st = {"run_id": self.run_id, "chunk": self.chunk, "cursor": self.cursor, "status": self.status,
              "reason": self.reason, "counts": self.counts, "ticks": self.ticks, "max_exposure": self.max_exposure,
              "created": self.created, "tail": self.tail, "updated": time.time()}
        _atomic_json(self.dir / "state.json", st)
        _atomic_json(self.dir / "status.json", self.summary())

    def summary(self) -> dict:
        m = self._last_mid
        eq = self.ledger.equity(m) if not math.isnan(m) else self.ledger.cash
        return {"name": self.cfg.name, "run_id": self.run_id, "strategy": self.sid, "status": self.status,
                "reason": self.reason, "chunk": self.chunk, "cursor_ns": self.cursor, "ticks": self.ticks,
                "capital": self.cfg.capital, "equity": eq, "pnl": eq - self.cfg.capital,
                "position": self.ledger.position, "fills": self.ledger.n_fills, "fees": self.ledger.fees_total,
                "realized_net": self.ledger.realized_net, "volume": self.ledger.volume,
                "max_exposure": self.max_exposure, "decisions": dict(self.counts),
                "kills": dict(self.risk.kills), "monitor": self.monitor.level if self.monitor else "none",
                "oms_frozen": bool(self.oms and self.oms.frozen), "oms_halted": bool(self.oms and self.oms.halted),
                "last_decisions": self.tail[-10:], "updated": time.time()}

    def fills(self) -> list[dict]:
        p = self.dir / "fills.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

    def close(self) -> None:
        self._persist()
        for f in (self._fills_f, self._eq_f, self._chunks_f):
            f.close()

    def reset_stop(self, note: str) -> None:
        """Operator reset (needs a note): clears OMS halt, portfolio kill and the monitor's halted/paused level."""
        if not note:
            raise ValueError("reset needs an operator note")
        if self.oms and self.oms.halted:
            self.oms.operator_reset(note)
        for scope in list(self.risk.kills):
            self.risk.reset(scope, note)
        if self.monitor and self.monitor.level != "active":
            self.monitor.requalify(True, note, self.cursor)
        self.status, self.reason = "idle", ""
        self._persist()


# ---------------------------------------------------------------------------------------------- PA-3 / G5
def replay_check(engine: PaperEngine, chunks: list[tuple[np.ndarray, int | None]], px_tol_bps: float = 1.0,
                 monitor: bool = True) -> dict:
    """PA-3: re-run the same chunks from scratch in a temp dir and diff the fills against the paper fills."""
    tmp = Path(tempfile.mkdtemp(prefix="paper-replay-"))
    try:
        cfg = PaperConfig(**{**asdict(engine.cfg), "name": engine.cfg.name + "-replay", "fsync": False})
        rep = PaperEngine(engine.factory, engine.sim_cfg, tmp, cfg=cfg, risk_cfg=engine._risk_cfg, fair=engine.fair,
                          oms_cfg=engine.oms_cfg, run_id=engine.run_id + "-replay")
        for ev, t_from in chunks:
            rep.step_chunk(ev, t_from)
        rfills = rep.fills()
        rep.close()
    finally:
        set_run_id(engine.run_id)
        shutil.rmtree(tmp, ignore_errors=True)
    for f in rfills:                                        # coids carry the run id; compare on the stable suffix
        f["client_order_id"] = f["client_order_id"].replace(engine.run_id + "-replay", engine.run_id)
    rep_ = fill_divergence(engine.fills(), rfills, px_tol_bps)
    if monitor and engine.monitor is not None:
        engine.monitor.check_divergence(engine.cursor, rep_)
    return rep_


def g5_verdict(summary: dict, divergence: dict | None, *, n_min: int = 30, min_match: float = 0.8,
               regime_documented: bool = False) -> dict:
    """§17 G5 (paper): results within tolerance of replay, regime attribution documented, monitor active."""
    checks = {
        "enough_fills": summary["fills"] >= n_min,
        "replay_divergence_ok": bool(divergence) and divergence["matched_frac"] >= min_match,
        "monitor_active": summary["monitor"] in ("active", "alert"),
        "no_halt_or_kill": summary["status"] not in STOPPED and not summary["kills"],
        "capital_ceiling_respected": summary["max_exposure"] <= summary["capital"] * 3.0 * 1.001,
        "regime_attribution_documented": regime_documented,
    }
    return {"passed": all(checks.values()), "checks": checks}
