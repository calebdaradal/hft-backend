"""Strategy contract (spec §9).

- A strategy only ever sees a `MarketView` that is hard-limited to local time <= t (look-ahead is an error, ST-1).
- A strategy outputs INTENTS through its context (place / cancel / hold). It never calls a broker (ST-3: the same
  code runs in replay, paper and live; only the runner's broker differs).
- The fair-value provider is pluggable and recorded (ST-2); the risk layer can veto an intent and the strategy is
  told why (ST-4).
- Every decision (quote, cancel, hold, veto, fill) goes to the `decision` log with its inputs: this is the
  "why did it hold / buy / sell" trail. Consecutive identical holds are collapsed (with a repeat count).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from hft.core import events as E
from hft.core.accounting import Fill
from hft.obs.logs import get_logger
from hft.sim.book import ExchangeBook


class LookAheadError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------- market view
class MarketView:
    """Read-only local-timeline view. `advance(t)` moves time forward; any access to data after t raises."""

    def __init__(self, events: np.ndarray):
        ev = np.asarray(events)
        self.book = ExchangeBook(ev, "local")
        k = ev["ev"] & E.KIND_MASK
        tr = ev[(k == E.TRADE_EVENT) & ((ev["ev"] & E.LOCAL_EVENT) != 0)]
        tr = tr[np.argsort(tr["local_ts"], kind="stable")]
        self._tr_ts = tr["local_ts"].astype("i8")
        self._tr_px = tr["px"].astype("f8")
        self._tr_qty = tr["qty"].astype("f8")
        self._tr_side = np.where((tr["ev"] & E.BUY_EVENT) != 0, 1, -1).astype("i8")
        mk = ev[(k == E.MARK_EVENT) & ((ev["ev"] & E.LOCAL_EVENT) != 0)]
        self._mk = mk[np.argsort(mk["local_ts"], kind="stable")]
        self.t = -(1 << 62)

    def advance(self, t: int) -> None:
        if t < self.t:
            raise ValueError("time can only move forward")
        self.book.advance(t)
        self.t = int(t)

    def feed_age_ns(self) -> int:
        """Local time since the last order-book update (stale-feed check)."""
        return self.t - self.book.last_ts

    def _guard(self, ts: int, what: str) -> None:
        if ts > self.t:
            raise LookAheadError(f"{what}: requested ts {ts} > current time {self.t}")

    # --- book ---
    def bid(self) -> float: return self.book.best_bid()
    def ask(self) -> float: return self.book.best_ask()

    def mid(self) -> float:
        b, a = self.bid(), self.ask()
        return (a + b) / 2 if not (math.isnan(a) or math.isnan(b)) else math.nan

    def spread(self) -> float:
        return self.ask() - self.bid()

    def top(self, n: int = 5) -> dict:
        return self.book.top(n)

    # --- trades ---
    def trades(self, since: int, until: int | None = None) -> dict:
        until = self.t if until is None else int(until)
        self._guard(until, "trades(until)")
        i = np.searchsorted(self._tr_ts, since, "left")
        j = np.searchsorted(self._tr_ts, until, "right")
        return {"ts": self._tr_ts[i:j], "px": self._tr_px[i:j], "qty": self._tr_qty[i:j], "side": self._tr_side[i:j]}

    def last_trade(self) -> float:
        j = np.searchsorted(self._tr_ts, self.t, "right")
        return float(self._tr_px[j - 1]) if j else math.nan

    def vol(self, window_ns: int = 10**10) -> float:
        """Realised volatility of trade-price log returns per sqrt(second) over the trailing window."""
        tr = self.trades(self.t - window_ns)
        if len(tr["px"]) < 3:
            return 0.0
        r = np.diff(np.log(tr["px"]))
        dt = max(1e-9, (tr["ts"][-1] - tr["ts"][0]) / 1e9)
        return float(math.sqrt(float(np.sum(r * r)) / dt))

    def flow_imbalance(self, window_ns: int = 10**10) -> float:
        tr = self.trades(self.t - window_ns)
        tot = float(tr["qty"].sum())
        return float((tr["qty"] * tr["side"]).sum() / tot) if tot > 0 else 0.0

    def at(self, ts: int) -> dict:
        """Top of book as of an earlier time `ts` is NOT supported without replay; asking about the future fails."""
        self._guard(ts, "at()")
        return {"bid": self.bid(), "ask": self.ask(), "t": self.t}

    def mark(self) -> dict:
        j = np.searchsorted(self._mk["local_ts"], self.t, "right")
        if not j:
            return {}
        r = self._mk[j - 1]
        return {"mark": float(r["px"]), "index": float(r["qty"]), "funding": float(r["fval"])}


# --------------------------------------------------------------------------------------------- fair value
def fv_mid(v: MarketView) -> float:
    return v.mid()


def fv_wmid(v: MarketView) -> float:
    """Top-of-book quantity-weighted mid (leans toward the thinner side)."""
    t = v.top(1)
    if not t["bids"] or not t["asks"]:
        return math.nan
    (bp, bq), (ap, aq) = t["bids"][0], t["asks"][0]
    return (bp * aq + ap * bq) / (bq + aq)


def fv_micro(v: MarketView, depth: int = 5) -> float:
    """Depth-N imbalance-shifted mid: mid + (spread/2) * (Qb - Qa) / (Qb + Qa) over the top N levels."""
    t = v.top(depth)
    if not t["bids"] or not t["asks"]:
        return math.nan
    qb, qa = sum(q for _, q in t["bids"]), sum(q for _, q in t["asks"])
    mid = v.mid()
    return mid + (v.spread() / 2.0) * (qb - qa) / (qb + qa)


FAIR_VALUE: dict[str, Callable[[MarketView], float]] = {"mid": fv_mid, "wmid": fv_wmid, "micro": fv_micro}


# --------------------------------------------------------------------------------------------- intents
@dataclass
class Intent:
    kind: str                       # "place" | "cancel"
    side: int = 0
    px: float = 0.0
    qty: float = 0.0
    tif: str = "GTC"
    tag: str = ""
    coid: str = ""                  # cancel target
    why: dict = field(default_factory=dict)
    strategy_id: str = ""           # stamped by the runner before risk review


class Context:
    """What a strategy is handed. Intents go out through place()/cancel()/hold(); nothing else is reachable."""

    def __init__(self, strategy_id: str, view: MarketView, fair: Callable[[MarketView], float], oms,
                 venue: str | None = None):
        self.strategy_id = strategy_id
        self.view = view
        self._fair = fair
        self._oms = oms
        self._venue = venue
        self.intents: list[Intent] = []
        self.holds: list[dict] = []
        self.rejections: list[tuple[Intent, str]] = []

    @property
    def t(self) -> int:
        return self.view.t

    def fair(self) -> float:
        return self._fair(self.view)

    @property
    def position(self) -> float:
        return self._oms.position(self._venue)

    def open_orders(self):
        return self._oms.open_orders(self.strategy_id)

    def place(self, side: int, px: float, qty: float, tif: str = "GTC", tag: str = "", why: dict | None = None):
        self.intents.append(Intent("place", int(side), float(px), float(qty), tif, tag, why=why or {}))

    def cancel(self, coid: str, why: dict | None = None):
        self.intents.append(Intent("cancel", coid=coid, why=why or {}))

    def hold(self, code: str, **inputs):
        """Explicitly record WHY nothing is being done."""
        self.holds.append({"code": code, **inputs})


class Strategy:
    """Subclass and override. All hooks are optional."""
    strategy_id = "strategy"
    tags: tuple[str, ...] = ()
    fair_value = "mid"

    def params(self) -> dict:
        return {}

    def on_start(self, ctx: Context) -> None: ...
    def on_event(self, ctx: Context, ev: dict) -> None: ...
    def on_fill(self, ctx: Context, fill: Fill) -> None: ...
    def on_timer(self, ctx: Context, t: int) -> None: ...
    def on_reject(self, ctx: Context, intent: Intent, reason: str) -> None: ...
    def on_stop(self, ctx: Context) -> None: ...


# --------------------------------------------------------------------------------------------- runner
class StrategyRunner:
    """Drives a strategy: time -> view -> hooks -> intents -> (risk veto) -> OMS. Same code for replay/paper/live."""

    def __init__(self, strategy: Strategy, view: MarketView, oms, risk=None, venue: str | None = None,
                 fair: str | Callable | None = None, decision_log: bool = True):
        self.s = strategy
        self.view, self.oms, self.risk = view, oms, risk
        fv = fair or strategy.fair_value
        self.fair_name = fv if isinstance(fv, str) else getattr(fv, "__name__", "custom")
        self.ctx = Context(strategy.strategy_id, view, FAIR_VALUE[fv] if isinstance(fv, str) else fv, oms, venue)
        self.venue = venue
        self.log = get_logger("strategy")
        self.decision_log = decision_log
        self.decisions: list[dict] = []        # in-memory copy (tests, live monitor)
        self._last_hold: str | None = None
        self._hold_repeat = 0
        self.vetoes = 0
        self.fills = 0
        oms.on_fill.append(self._fill)
        self._started = False

    # --- decision logging ---
    def _inputs(self) -> dict:
        v = self.view
        fair = self.ctx.fair()
        return {"fair": fair, "fair_name": self.fair_name, "bid": v.bid(), "ask": v.ask(), "mid": v.mid(),
                "spread": v.spread(), "position": self.ctx.position, "vol": v.vol(),
                "flow_imb": v.flow_imbalance(), "open_orders": len(self.ctx.open_orders())}

    def _decide(self, action: str, code: str, **kw) -> None:
        rec = {"sim_ts": self.view.t, "strategy": self.s.strategy_id, "action": action, "code": code, **kw}
        self.decisions.append(rec)
        if self.decision_log:
            self.log.decision(action, **{k: v for k, v in rec.items() if k != "action"})

    # --- lifecycle ---
    def start(self) -> None:
        if not self._started:
            self._started = True
            self.s.on_start(self.ctx)
            self._decide("start", "start", params=self.s.params(), fair=self.fair_name, tags=list(self.s.tags))

    def stop(self) -> None:
        self.s.on_stop(self.ctx)
        self._flush_hold()
        self._decide("stop", "stop")

    def tick(self, t: int, ev: dict | None = None) -> list[str]:
        """Advance to local time t, let the strategy think, route its intents. Returns client order ids placed."""
        self.start()
        self.view.advance(t)
        self.oms.pump()
        if ev is not None:
            self.s.on_event(self.ctx, ev)
        self.s.on_timer(self.ctx, t)
        return self._route()

    def _flush_hold(self) -> None:
        if self._hold_repeat:
            self._decide("hold_repeat", self._last_hold or "", repeats=self._hold_repeat)
            self._hold_repeat = 0

    def _route(self) -> list[str]:
        ctx, placed = self.ctx, []
        for h in ctx.holds:
            if h["code"] == self._last_hold:
                self._hold_repeat += 1
            else:
                self._flush_hold()
                self._last_hold = h["code"]
                self._decide("hold", h["code"], **{**self._inputs(), **{k: v for k, v in h.items() if k != "code"}})
        if ctx.intents:
            self._last_hold = None
        ctx.holds = []
        intents, ctx.intents = ctx.intents, []
        for it in intents:
            inp = self._inputs()
            if it.kind == "cancel":
                ok = self.oms.cancel(it.coid)
                self._decide("cancel" if ok else "cancel_suppressed", it.why.get("code", "cancel"), coid=it.coid,
                             **{**inp, **{k: v for k, v in it.why.items() if k != "code"}})
                continue
            it.strategy_id = self.s.strategy_id
            veto = self.risk.check(it, self.oms, self.view) if self.risk is not None else None
            if veto:
                self.vetoes += 1
                self.log.risk("veto", strategy=self.s.strategy_id, side=it.side, px=it.px, qty=it.qty, reason=veto)
                self._decide("veto", veto, side=it.side, px=it.px, qty=it.qty, tag=it.tag, **inp)
                self.s.on_reject(ctx, it, veto)                       # ST-4: the strategy observes the rejection
                continue
            coid = self.oms.submit(self.s.strategy_id, it.side, it.px, it.qty, it.tif, self.venue, why=it.why)
            if coid is None:
                self._decide("suppressed", self.oms.suppressed[-1]["reason"], side=it.side, px=it.px, qty=it.qty,
                             tag=it.tag, **inp)
                self.s.on_reject(ctx, it, "suppressed:" + self.oms.suppressed[-1]["reason"])
                continue
            placed.append(coid)
            self._decide("place", it.why.get("code", it.tag or "place"), coid=coid, side=it.side, px=it.px,
                         qty=it.qty, tif=it.tif, tag=it.tag, **{**inp, **{k: v for k, v in it.why.items() if k != "code"}})
        return placed

    def _fill(self, f: Fill) -> None:
        self.fills += 1
        self._decide("fill", "fill", coid=f.client_order_id, side=f.side, px=f.px, qty=f.qty, maker=f.maker,
                     fee=f.fee, position=self.ctx.position, mid=self.view.mid(), fair=self.ctx.fair())
        self.s.on_fill(self.ctx, f)
