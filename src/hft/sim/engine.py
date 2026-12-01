"""Simulator: our own interface in front of hftbacktest (D5).

Division of labour
- hftbacktest: local/exchange books, queue-position modelling and order latency for PASSIVE (resting) orders.
- This module: the taker walk (hftbacktest aggregates multi-level takers at one price, which is not a faithful
  level walk), signed fees/ledger (core.accounting is the single accounting source), impact stress, margin checks.

Ack-awareness (SIM-6): nothing is visible to the strategy before response latency has elapsed. A taker order is
executed on the exchange timeline at submit+entry_ns and becomes visible at submit+entry_ns+resp_ns.
Known deviations (documented, reported): marketable GTC limits are treated as IOC (remainder cancelled); takers do
not deplete hftbacktest's internal book (the next depth update overwrites the level anyway).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import hftbacktest as h
import numpy as np

from hft.core import events as E
from hft.core.accounting import Fill, Ledger
from hft.sim.book import ExchangeBook
from hft.sim.models import TIF, SimConfig

PENDING_NEW, LIVE, PARTIAL, FILLED, CANCELED, REJECTED, EXPIRED, PENDING_CANCEL = (
    "PENDING_NEW", "LIVE", "PARTIALLY_FILLED", "FILLED", "CANCELED", "REJECTED", "EXPIRED", "PENDING_CANCEL")
FINAL = {FILLED, CANCELED, REJECTED, EXPIRED}
_HBT_STATUS = {0: LIVE, 1: LIVE, 2: EXPIRED, 3: FILLED, 4: CANCELED, 5: PARTIAL, 6: REJECTED}


@dataclass
class SimOrder:
    oid: int
    side: int
    px: float
    qty: float
    tif: str
    otype: str
    client_order_id: str
    strategy_id: str
    route: str                      # "taker" | "passive"
    submit_ts: int
    visible_ts: int                 # local time at which the first response is visible
    leaves: float = 0.0
    exec_qty: float = 0.0
    status: str = PENDING_NEW
    reject_reason: str = ""
    cancel_requested: bool = False
    final_status: str = ""          # taker route: outcome applied at visible_ts
    nfills: int = 0

    def view(self) -> dict:
        return {k: getattr(self, k) for k in ("oid", "side", "px", "qty", "tif", "otype", "status", "leaves",
                                              "exec_qty", "client_order_id", "route", "reject_reason")}


@dataclass(order=True)
class _Release:
    visible_ts: int
    n: int
    fill: Fill = field(compare=False)
    oid: int = field(compare=False)
    order_final: str = field(compare=False, default="")


class Simulator:
    def __init__(self, events: np.ndarray, cfg: SimConfig | None = None, strategy_id: str = "s0"):
        self.cfg = cfg or SimConfig()
        self.strategy_id = strategy_id
        ev = np.asarray(events)
        if E.is_prepared_core(ev):
            core = ev           # shared read-only: hftbacktest does not modify it (saves GBs on big datasets)
        else:
            core = E.prepare_core(ev)
            # hftbacktest assumes a non-decreasing exchange clock; clock-offset jitter breaks that
        a = (h.BacktestAsset().data([core]).linear_asset(1.0)
             .constant_order_latency(int(self.cfg.latency.entry_ns), int(self.cfg.latency.resp_ns))
             .tick_size(self.cfg.tick_size).lot_size(self.cfg.lot_size).last_trades_capacity(4096))
        a = self.cfg.queue.apply(a)
        a = a.partial_fill_exchange() if self.cfg.partial_fills else a.no_partial_fill_exchange()
        self._core, self._asset = core, a   # hftbacktest keeps raw pointers into this array: it must outlive bt
        self.bt = h.HashMapMarketDepthBacktest([a])
        self.book = ExchangeBook(ev)
        self.ledger = Ledger(self.cfg.start_balance)
        self.orders: dict[int, SimOrder] = {}
        self._next_oid = 1
        self._rel: list[_Release] = []
        self._rel_n = 0
        self._hbt_leaves: dict[int, float] = {}
        self._perm_bps = 0.0
        self.fills: list[Fill] = []
        self.ended = False
        self._stuck = 0
        self.stuck_rc = 0
        self.bt.elapse(0)
        self._now = self._ts()

    # ---- time ----
    def _ts(self) -> int:
        t = self.bt.current_timestamp
        return 0 if t >= (1 << 62) else int(t)

    @property
    def now(self) -> int:
        return self._now

    def best_bid(self) -> float:
        return float(self.bt.depth(0).best_bid)

    def best_ask(self) -> float:
        return float(self.bt.depth(0).best_ask)

    def mid(self) -> float:
        b, a = self.best_bid(), self.best_ask()
        return (a + b) / 2 if not (math.isnan(a) or math.isnan(b)) else math.nan

    # ---- order entry ----
    def submit(self, side: int, px: float, qty: float, tif: str = "GTC", otype: str = "LIMIT",
               client_order_id: str = "") -> int:
        if tif not in TIF:
            raise ValueError(f"tif must be one of {list(TIF)}")
        oid = self._next_oid
        self._next_oid += 1
        now = self._now
        lat = self.cfg.latency
        o = SimOrder(oid, side, float(px), float(qty), tif, otype, client_order_id, self.strategy_id,
                     "taker", now, now + lat.entry_ns + lat.resp_ns, leaves=float(qty))
        self.orders[oid] = o
        reason = self._pre_trade(o)
        if reason:
            o.status, o.reject_reason, o.leaves = REJECTED, reason, 0.0
            return oid
        arrive = now + lat.entry_ns
        self.book.advance(arrive)
        market = otype == "MARKET"
        limit = (math.inf if side > 0 else -math.inf) if market else o.px
        bb, ba = self.book.best_bid(), self.book.best_ask()
        crosses = market or (side > 0 and not math.isnan(ba) and o.px >= ba) or (
            side < 0 and not math.isnan(bb) and o.px <= bb)
        if tif == "GTX" and crosses:
            self._schedule(o, [], arrive, REJECTED, "post_only_would_cross")
            return oid
        if crosses or tif in ("IOC", "FOK"):
            self._execute_taker(o, limit, arrive)
            return oid
        o.route = "passive"
        self._hbt_leaves[oid] = o.qty
        fn = self.bt.submit_buy_order if side > 0 else self.bt.submit_sell_order
        fn(0, oid, o.px, o.qty, TIF[tif], h.LIMIT, False)
        return oid

    def cancel(self, oid: int) -> bool:
        o = self.orders.get(oid)
        if o is None or o.status in FINAL or o.cancel_requested or o.route != "passive":
            return False
        o.cancel_requested = True
        self.bt.cancel(0, oid, False)
        return True

    # ---- pre-trade (isolated margin) ----
    def _pre_trade(self, o: SimOrder) -> str:
        if o.qty <= 0 or o.qty + 1e-12 < self.cfg.lot_size:
            return "qty_below_lot"
        if abs(o.qty / self.cfg.lot_size - round(o.qty / self.cfg.lot_size)) > 1e-6:
            return "qty_not_lot_multiple"
        px = o.px if o.otype == "LIMIT" else self.mid()
        if px is None or math.isnan(px):
            return "no_price"
        pos_after = self.ledger.position + o.side * o.qty
        if abs(pos_after) > abs(self.ledger.position):  # only exposure-increasing orders consume margin
            eq = self.ledger.equity(px)
            if abs(pos_after) * px / self.cfg.leverage > eq + 1e-9:
                return "insufficient_margin"
        return ""

    # ---- taker walk ----
    def _impact_px(self, side: int, px: float, pct: float) -> float:
        imp = self.cfg.impact
        bps = imp.bps_per_pct * pct if imp.kind != "none" else 0.0
        adj = side * bps + self._perm_bps
        return px * (1.0 + adj / 1e4)

    def _execute_taker(self, o: SimOrder, limit: float, arrive: int) -> None:
        walk = self.book.walk(o.side, limit, o.qty)
        got = sum(q for _, q in walk)
        top = self.book.top_qty(o.side)
        if (o.tif == "FOK" or not self.cfg.partial_fills) and got + 1e-12 < o.qty:
            walk, got = [], 0.0
        pct = 100.0 * got / top if top > 0 else 0.0
        fills = [(self._impact_px(o.side, p, pct), q) for p, q in walk]
        if self.cfg.impact.permanent and got > 0:
            self._perm_bps += o.side * self.cfg.impact.bps_per_pct * pct * 0.5
        self.book.consume(o.side, walk)
        final = FILLED if got + 1e-12 >= o.qty else EXPIRED
        self._schedule(o, fills, arrive, final, "")

    def _schedule(self, o: SimOrder, fills: list[tuple[float, float]], arrive: int, final: str, reason: str) -> None:
        o.final_status, o.reject_reason = final, reason
        vis = o.visible_ts
        for i, (px, q) in enumerate(fills):
            f = Fill(f"{o.oid}-{i + 1}", str(o.oid), arrive, o.side, px, q, False,
                     self.cfg.fee.fee(px, q, False), o.client_order_id, o.strategy_id, vis)
            self._rel_n += 1
            heapq.heappush(self._rel, _Release(vis, self._rel_n, f, o.oid, ""))
        self._rel_n += 1
        heapq.heappush(self._rel, _Release(vis, self._rel_n, None, o.oid, final))

    # ---- time stepping ----
    def step(self, max_wait_ns: int | None = None) -> bool:
        """Advance to the next feed event / order response / due release. False when data has ended."""
        timeout = int(max_wait_ns) if max_wait_ns is not None else 10**15
        if self._rel:
            timeout = max(0, min(timeout, self._rel[0].visible_ts - self._now))
        prev = self._now
        rc = self.bt.wait_next_feed(True, timeout)
        self._now = self._ts()
        if rc == 1:
            self.ended = True
        elif rc not in (0, 2, 3) and self._now <= prev:
            # hftbacktest error with no time progress would spin forever: bail out instead of hanging
            self._stuck += 1
            if self._stuck >= 50:
                self.ended = True
                self.stuck_rc = int(rc)
        else:
            self._stuck = 0
        self._poll_passive()
        self._release()
        return not self.ended

    def run_until(self, ts: int) -> None:
        while self._now < ts and not self.ended:
            self.step(ts - self._now)

    def _release(self) -> list[Fill]:
        out = []
        while self._rel and self._rel[0].visible_ts <= self._now:
            r = heapq.heappop(self._rel)
            o = self.orders[r.oid]
            if r.fill is not None:
                self.ledger.apply(r.fill)
                self.fills.append(r.fill)
                o.exec_qty += r.fill.qty
                o.leaves = max(0.0, o.leaves - r.fill.qty)
                o.nfills += 1
                out.append(r.fill)
            else:
                o.status = r.order_final
                if o.status in (FILLED, EXPIRED, REJECTED):
                    o.leaves = 0.0 if o.status == FILLED else o.leaves
                    if o.status == EXPIRED:
                        o.leaves = 0.0
        self._new_fills = getattr(self, "_new_fills", []) + out
        return out

    def _poll_passive(self) -> None:
        if not self._hbt_leaves:
            return
        hbt_orders = self.bt.orders(0)          # one boxed lookup per step, not per order
        for oid, prev in list(self._hbt_leaves.items()):
            ho = hbt_orders.get(oid)
            if ho is None:
                continue
            r = ho.arr[0]
            o = self.orders[oid]
            st = int(r["status"])
            leaves = float(r["leaves_qty"])
            if int(r["req"]) == 1 and st == 1:
                o.status = PENDING_NEW
            elif st in (1, 5, 3, 4, 2, 6):
                o.status = _HBT_STATUS[st]
                if o.cancel_requested and o.status in (LIVE, PARTIAL) and int(r["req"]) != 0:
                    o.status = PENDING_CANCEL
            if prev - leaves > 1e-12:
                q = prev - leaves
                px = float(r["exec_price_tick"]) * self.cfg.tick_size
                maker = bool(r["maker"])
                o.nfills += 1
                f = Fill(f"{oid}-{o.nfills}", str(oid), int(r["exch_timestamp"]), o.side, px, q, maker,
                         self.cfg.fee.fee(px, q, maker), o.client_order_id, o.strategy_id, self._now)
                self.ledger.apply(f)
                self.fills.append(f)
                self._new_fills = getattr(self, "_new_fills", []) + [f]
                o.exec_qty += q
                self._hbt_leaves[oid] = leaves
            o.leaves = leaves if o.status not in (CANCELED, EXPIRED, REJECTED) else 0.0
            if o.status in FINAL:
                del self._hbt_leaves[oid]

    def pop_fills(self) -> list[Fill]:
        """Fills visible to the strategy since the last call (visible = response latency elapsed)."""
        out = getattr(self, "_new_fills", [])
        self._new_fills = []
        return out

    def open_orders(self) -> list[dict]:
        return [o.view() for o in self.orders.values() if o.status not in FINAL]

    def close(self) -> None:
        self.bt.close()
