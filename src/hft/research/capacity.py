"""Strategy capacity analysis (spec §11.4).

Sweeps order notional over a grid on a fixed synthetic order book, once per queue model, and records net PnL per trade,
edge per notional, fill rate and impact cost. `capacity_dollars` is the largest size S such that every grid size up to S
still has positive edge (above `min_edge_bps`) and a full fill; `capacity_floor` is the minimum across queue models and
is the hard cap enforced by the risk engine (`CapacityGuard`). If even the smallest size fails the strategy has no usable
capacity (G1 fails)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from hft.core import events as E
from hft.core.hashing import hash_obj
from hft.sim.models import QUEUE_NAMES, LatencyModel, QueueModel, SimConfig
from hft.sim.runner import run_strategy
from hft.strategy.base import Context, Strategy

S = 10**9
MS = 10**6
EXL = E.EXCH_EVENT | E.LOCAL_EVENT
GRID = (100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0)
MIN_NOTIONAL = 50.0         # Binance BTCUSDT MIN_NOTIONAL


# ----------------------------------------------------------------------------------------------- synthetic book
def shallow_book_feed(*, mid0: float = 100.0, tick: float = 0.1, levels: int = 120, level_qty: float = 2.0,
                      shift: float = 0.0, shift_at_ns: int = 20 * S, seconds: int = 40, feed_lat: int = MS):
    """Static symmetric book (`levels` levels each side, `level_qty` units per level, 1 tick spread around `mid0`).
    At `shift_at_ns` the whole book moves by `shift` (a known, planted price move). Depth per level is what makes
    capacity finite: notional S walks ~S/(price*level_qty) levels."""
    rows: list[tuple] = []

    def ev(kind, side, ts, px, qty):
        rows.append((kind | side | EXL, ts, ts + feed_lat, px, qty))

    def book(ts, off, kind_clear):
        if kind_clear:
            ev(E.DEPTH_CLEAR_EVENT, E.BUY_EVENT, ts - 1, 0, 0)
            ev(E.DEPTH_CLEAR_EVENT, E.SELL_EVENT, ts - 1, 0, 0)
        for i in range(levels):
            ev(E.DEPTH_SNAPSHOT_EVENT, E.BUY_EVENT, ts, round(mid0 + off - tick / 2 - i * tick, 8), level_qty)
            ev(E.DEPTH_SNAPSHOT_EVENT, E.SELL_EVENT, ts, round(mid0 + off + tick / 2 + i * tick, 8), level_qty)

    book(S, 0.0, True)
    if shift:
        book(shift_at_ns, shift, True)
    for i in range(2, seconds):                       # keep-alive far-level refreshes
        if i * S not in (shift_at_ns,):
            ev(E.DEPTH_EVENT, E.BUY_EVENT, i * S, 1.0, 1.0)
    rows.sort(key=lambda r: r[1])
    return E.make(rows)


class RoundTripProbe(Strategy):
    """Buy `qty` with an IOC at `enter_ns`, sell it all with an IOC at `exit_ns`. Used to measure taker capacity."""
    strategy_id = "capacity_probe"
    tags = ("integration_fixture", "capacity_probe")

    def __init__(self, qty: float, enter_ns: int = 10 * S, exit_ns: int = 30 * S, tick: float = 0.1, side: int = 1):
        self.qty, self.enter, self.exit, self.tick, self.side = qty, enter_ns, exit_ns, tick, side
        self.entered = self.exited = False

    def params(self) -> dict:
        return {"qty": self.qty, "enter_ns": self.enter, "exit_ns": self.exit}

    def on_timer(self, ctx: Context, t: int) -> None:
        v = ctx.view
        far = 1000.0
        if not self.entered and t >= self.enter:
            self.entered = True
            px = v.ask() + far if self.side > 0 else v.bid() - far
            ctx.place(self.side, px, self.qty, "IOC", "probe_entry", {"code": "probe_entry"})
        elif self.entered and not self.exited and t >= self.exit and abs(ctx.position) > 1e-12:
            self.exited = True
            px = v.bid() - far if ctx.position > 0 else v.ask() + far
            ctx.place(-1 if ctx.position > 0 else 1, px, abs(ctx.position), "IOC", "probe_exit",
                      {"code": "probe_exit"})
        else:
            ctx.hold("probe_waiting")


# ----------------------------------------------------------------------------------------------- sweep
@dataclass
class SizePoint:
    notional: float
    queue: str
    qty: float
    net_pnl: float
    pnl_per_trade: float
    edge_bps: float
    fill_rate: float
    impact_bps: float
    fills: int


@dataclass
class CapacityResult:
    grid: list[float]
    queues: list[str]
    points: list[SizePoint]
    capacity_dollars: dict[str, float]          # per queue model
    capacity_floor: float
    usable: bool
    min_edge_bps: float
    min_notional: float
    seed: int
    input_hash: str
    curve: dict[str, list[float]] = field(default_factory=dict)   # queue -> edge_bps per grid size

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def monotone_non_increasing(self, tol: float = 1e-9) -> bool:
        return all(all(b <= a + tol for a, b in zip(c, c[1:])) for c in self.curve.values())


def _run_size(strategy_factory, feed_factory, notional: float, queue: str, base_cfg: SimConfig, ref_px: float,
              lot: float, seed: int) -> SizePoint:
    qty = math.floor(notional / ref_px / lot + 1e-9) * lot
    cfg = SimConfig(queue=QueueModel(queue), latency=base_cfg.latency, fee=base_cfg.fee, impact=base_cfg.impact,
                    partial_fills=base_cfg.partial_fills, tick_size=base_cfg.tick_size, lot_size=base_cfg.lot_size,
                    start_balance=base_cfg.start_balance, leverage=base_cfg.leverage,
                    max_leverage=base_cfg.max_leverage)
    ev = feed_factory()
    res = run_strategy(ev, strategy_factory(qty), cfg, decision_interval_ns=100 * MS, equity_interval_ns=S,
                       decision_log=False, run_id=f"cap-{queue}-{int(notional)}")
    fills = res.fills
    traded = sum(f.px * f.qty for f in fills)
    pnl = res.sim.ledger.equity(res.sim.mid()) - cfg.start_balance
    entry = [f for f in fills if f.side == fills[0].side] if fills else []
    got = sum(f.qty for f in entry)
    first_mid = ref_px
    impact = 0.0
    if entry and got > 0:
        avg = sum(f.px * f.qty for f in entry) / got
        impact = (avg - first_mid) / first_mid * 1e4 * fills[0].side
    return SizePoint(notional=notional, queue=queue, qty=qty, net_pnl=pnl, pnl_per_trade=pnl,
                     edge_bps=(pnl / traded * 1e4) if traded > 0 else float("-inf"),
                     fill_rate=(got / qty) if qty > 0 else 0.0, impact_bps=impact, fills=len(fills))


def capacity_sweep(strategy_factory: Callable[[float], Strategy], feed_factory: Callable[[], np.ndarray], *,
                   grid: tuple[float, ...] = GRID, queues: tuple[str, ...] = QUEUE_NAMES,
                   base_cfg: SimConfig | None = None, ref_px: float = 100.0, min_edge_bps: float = 0.0,
                   min_fill_rate: float = 0.99, min_notional: float = MIN_NOTIONAL, seed: int = 0,
                   tag: str = "") -> CapacityResult:
    """strategy_factory(qty) -> Strategy sized at `qty` units; feed_factory() -> fresh event array (fixed book).
    Deterministic: same book, grid, models and seed give the identical curve (CA-4)."""
    base = base_cfg or SimConfig(latency=LatencyModel(5 * MS, 5 * MS, False, "sweep"), start_balance=1e7)
    pts: list[SizePoint] = []
    cap: dict[str, float] = {}
    curve: dict[str, list[float]] = {}
    for q in queues:
        ok_until = 0.0
        broke = False
        c = []
        for n in grid:
            p = _run_size(strategy_factory, feed_factory, n, q, base, ref_px, base.lot_size, seed)
            pts.append(p)
            c.append(p.edge_bps)
            if not broke and p.edge_bps > min_edge_bps and p.fill_rate >= min_fill_rate:
                ok_until = n
            else:
                broke = True
        cap[q] = ok_until
        curve[q] = c
    floor = min(cap.values()) if cap else 0.0
    ih = hash_obj({"grid": list(grid), "queues": list(queues), "cfg": base.canonical(), "ref_px": ref_px,
                   "min_edge_bps": min_edge_bps, "seed": seed, "tag": tag})
    return CapacityResult(list(grid), list(queues), pts, cap, floor, floor >= min_notional, min_edge_bps,
                          min_notional, seed, ih, curve)


# ----------------------------------------------------------------------------------------------- risk hook (CA-3)
class CapacityGuard:
    """Risk-engine check: reject any placement whose notional exceeds `capacity_floor` (§10.2, §11.4). Plugs into
    StrategyRunner(risk=...) via check(intent, oms, view)."""

    def __init__(self, capacity_floor: float):
        self.floor = float(capacity_floor)

    def check(self, intent, oms=None, view=None) -> str | None:
        if getattr(intent, "kind", "place") != "place":
            return None
        px = intent.px if intent.px > 0 else (view.mid() if view is not None else 0.0)
        notional = px * intent.qty
        if notional > self.floor + 1e-9:
            return f"capacity_floor_exceeded:{notional:.2f}>{self.floor:.2f}"
        return None
