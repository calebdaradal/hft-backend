"""Order book + data-quality validation (spec 4.1-4.2). DQ-1..4.

Depth rows use: ival = update id u, order_id = previous update id pu (Binance futures semantics).
A message = contiguous rows sharing (ival, exch_ts); crossed-book checks happen per message, so a diff that
transiently crosses mid-message is not a false positive.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import events as E

CROSSED_BOOK_EVENT = 100
GAP_EVENT = 101


class OrderBook:
    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self._bb: float | None = None
        self._ba: float | None = None

    def clear(self):
        self.bids.clear(); self.asks.clear(); self._bb = self._ba = None

    def set_level(self, bid_side: bool, px: float, qty: float) -> None:
        d = self.bids if bid_side else self.asks
        if qty <= 0:
            d.pop(px, None)
        else:
            d[px] = qty
        self._bb = self._ba = None

    def best_bid(self):
        if self._bb is None and self.bids:
            self._bb = max(self.bids)
        return self._bb

    def best_ask(self):
        if self._ba is None and self.asks:
            self._ba = min(self.asks)
        return self._ba

    def top(self):
        b, a = self.best_bid(), self.best_ask()
        return (b, self.bids.get(b, 0.0), a, self.asks.get(a, 0.0)) if b is not None and a is not None else None

    def mid(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (b + a) / 2

    def crossed(self) -> bool:
        b, a = self.best_bid(), self.best_ask()
        return b is not None and a is not None and b >= a

    def depth(self, n: int):
        return (sorted(self.bids.items(), reverse=True)[:n], sorted(self.asks.items())[:n])

    def apply_row(self, r) -> None:
        k = int(r["ev"]) & E.KIND_MASK
        if k == E.DEPTH_CLEAR_EVENT:
            self.clear()
        elif k in (E.DEPTH_EVENT, E.DEPTH_SNAPSHOT_EVENT):
            self.set_level(bool(int(r["ev"]) & E.BUY_EVENT), float(r["px"]), float(r["qty"]))


@dataclass
class QualityReport:
    n_events: int = 0
    n_messages: int = 0
    span_ns: int = 0
    issues: list = field(default_factory=list)
    dirty_windows: list = field(default_factory=list)   # (start_ts, end_ts, reason)
    counts: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    events: np.ndarray | None = None                     # emitted CrossedBook / Gap marker events

    def add(self, typ: str, ts: int, **kw):
        self.counts[typ] = self.counts.get(typ, 0) + 1
        if self.counts[typ] <= 200:
            self.issues.append({"type": typ, "ts": int(ts), **kw})

    @property
    def dirty_ns(self) -> int:
        return sum(max(0, e - s) for s, e, _ in _merge(self.dirty_windows))

    @property
    def score(self) -> float:
        if self.span_ns <= 0 or self.n_messages == 0:
            return 0.0
        dirty = self.dirty_ns / self.span_ns
        pt_issues = sum(v for k, v in self.counts.items() if k not in ("Gap", "CrossedBook"))
        return float(max(0.0, 1.0 - dirty - min(0.5, 10.0 * pt_issues / self.n_messages)))

    def summary(self) -> dict:
        return {"n_events": self.n_events, "n_messages": self.n_messages, "span_s": self.span_ns / 1e9,
                "counts": self.counts, "dirty_windows": len(_merge(self.dirty_windows)),
                "dirty_s": self.dirty_ns / 1e9, "score": self.score, "latency": self.latency}


def _merge(w):
    out = []
    for s, e, r in sorted(w):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e), out[-1][2])
        else:
            out.append((s, e, r))
    return out


def in_dirty(windows, ts: int) -> bool:
    return any(s <= ts <= e for s, e, _ in windows)


class DataValidator:
    def __init__(self, tick_size: float = 0.0, lot_size: float = 0.0):
        self.tick, self.lot = tick_size, lot_size
        self.book = OrderBook()
        self.rep = QualityReport()
        self.prev_u: int | None = None
        self.open_gap: tuple | None = None       # (start_ts, reason)
        self.open_cross: int | None = None
        self.seen_trades: set = set()
        self.marks: list[tuple] = []
        self.first_ts = self.last_ts = None

    # ---- helpers ----
    def _marker(self, kind: int, ts: int, ival: int = 0):
        self.marks.append((kind | E.EXCH_EVENT | E.LOCAL_EVENT, ts, ts, 0.0, 0.0, 0, ival, 0.0))

    def _open(self, which: str, ts: int, reason: str):
        if which == "gap":
            if self.open_gap is None:
                self.open_gap = (ts, reason)
        elif self.open_cross is None:
            self.open_cross = ts

    def _close(self, ts: int):
        if self.open_gap is not None:
            self.rep.dirty_windows.append((self.open_gap[0], ts, self.open_gap[1])); self.open_gap = None
        if self.open_cross is not None:
            self.rep.dirty_windows.append((self.open_cross, ts, "crossed_book")); self.open_cross = None

    # ---- one depth message (rows sharing u/exch_ts), returns True if applied ----
    def apply_message(self, rows) -> bool:
        ts = int(rows[0]["exch_ts"])
        kinds = {int(r["ev"]) & E.KIND_MASK for r in rows}
        self.rep.n_messages += 1
        if E.DEPTH_CLEAR_EVENT in kinds or E.DEPTH_SNAPSHOT_EVENT in kinds:
            for r in rows:
                self.book.apply_row(r)
            self.prev_u = None                    # first diff after a snapshot is not pu-checked
            self._close(ts)                       # snapshot resyncs: gap and crossed windows end here
            return True
        u, pu = int(rows[0]["ival"]), int(rows[0]["order_id"])
        if u and self.prev_u is not None and pu != self.prev_u:
            self.rep.add("Gap", ts, expected_pu=self.prev_u, got_pu=pu, u=u)
            self._marker(GAP_EVENT, ts, u)
            self._open("gap", ts, "sequence_gap")
        if u:
            self.prev_u = u
        saved, ok = [], True
        for r in rows:
            px, q = float(r["px"]), float(r["qty"])
            if not np.isfinite(px) or not np.isfinite(q) or q < 0 or px <= 0:
                self.rep.add("BadValue", ts, px=px, qty=q); ok = False; continue
            if self.tick and abs(px / self.tick - round(px / self.tick)) > 1e-6:
                self.rep.add("TickViolation", ts, px=px)
            if self.lot and q and abs(q / self.lot - round(q / self.lot)) > 1e-6:
                self.rep.add("LotViolation", ts, qty=q)
            bid = bool(int(r["ev"]) & E.BUY_EVENT)
            d = self.book.bids if bid else self.book.asks
            saved.append((bid, px, d.get(px, 0.0)))
            self.book.set_level(bid, px, q)
        if self.book.crossed():
            for bid, px, old in reversed(saved):      # roll back: never expose the crossed state
                self.book.set_level(bid, px, old)
            self.rep.add("CrossedBook", ts, bid=max((p for b, p, _ in saved if b), default=None),
                         ask=min((p for b, p, _ in saved if not b), default=None))
            self._marker(CROSSED_BOOK_EVENT, ts, u)
            self._open("cross", ts, "crossed_book")
            return False
        if self.open_cross is not None:
            self.rep.dirty_windows.append((self.open_cross, ts, "crossed_book")); self.open_cross = None
        return True

    def feed_trade(self, r) -> bool:
        aid = int(r["ival"])
        key = (aid, int(r["exch_ts"]), float(r["px"]), float(r["qty"]))
        if aid and key in self.seen_trades:
            self.rep.add("DuplicateTrade", int(r["exch_ts"]), agg_id=aid)
            return False
        self.seen_trades.add(key)
        return True

    # ---- whole-array run on exchange timeline ----
    def run(self, arr: np.ndarray) -> QualityReport:
        rep = self.rep
        rep.n_events = len(arr)
        for iss in E.validate_event_order(arr):
            rep.add("OutOfOrder", iss.get("ts", 0), **iss)
        rep.latency = E.latency_stats(arr)
        if rep.latency.get("negative_flag"):
            rep.add("NegativeLatency", 0, n=rep.latency["negative"])
        ex = arr[(arr["ev"] & E.EXCH_EVENT) != 0]
        if len(ex):
            self.first_ts, self.last_ts = int(ex["exch_ts"].min()), int(ex["exch_ts"].max())
            rep.span_ns = self.last_ts - self.first_ts
        i, n = 0, len(ex)
        while i < n:
            k = int(ex["ev"][i]) & E.KIND_MASK
            if k == E.TRADE_EVENT:
                self.rep.n_messages += 1
                self.feed_trade(ex[i]); i += 1
            elif k in (E.DEPTH_EVENT, E.DEPTH_CLEAR_EVENT, E.DEPTH_SNAPSHOT_EVENT):
                j = i + 1
                if k == E.DEPTH_EVENT:
                    key = (ex["ival"][i], ex["exch_ts"][i])
                    while j < n and (int(ex["ev"][j]) & E.KIND_MASK) == E.DEPTH_EVENT and (ex["ival"][j], ex["exch_ts"][j]) == key:
                        j += 1
                else:   # clear + snapshot rows form one message
                    while j < n and (int(ex["ev"][j]) & E.KIND_MASK) in (E.DEPTH_CLEAR_EVENT, E.DEPTH_SNAPSHOT_EVENT):
                        j += 1
                self.apply_message(ex[i:j]); i = j
            elif k == E.GAP_EVENT:               # recorder marker: disconnect / stale feed / depth gap
                self._open("gap", int(ex["exch_ts"][i]), "recorder_marker")
                rep.add("Gap", int(ex["exch_ts"][i]), source="marker", code=int(ex["ival"][i]))
                self.prev_u = None
                i += 1
            else:
                i += 1
        end = self.last_ts if self.last_ts is not None else 0
        if self.open_gap is not None:
            rep.dirty_windows.append((self.open_gap[0], end, self.open_gap[1])); self.open_gap = None
        if self.open_cross is not None:
            rep.dirty_windows.append((self.open_cross, end, "crossed_book")); self.open_cross = None
        rep.events = E.make(self.marks)
        return rep


def validate(arr: np.ndarray, tick_size: float = 0.0, lot_size: float = 0.0) -> QualityReport:
    return DataValidator(tick_size, lot_size).run(arr)


def dedupe_trades(arr: np.ndarray) -> np.ndarray:
    """DQ-3: drop repeated trade rows (same aggregate id, ts, px, qty on the same timeline)."""
    keep = np.ones(len(arr), dtype=bool)
    seen = set()
    for i in np.nonzero((arr["ev"] & E.KIND_MASK) == E.TRADE_EVENT)[0]:
        key = (int(arr["ev"][i]) & (E.EXCH_EVENT | E.LOCAL_EVENT), int(arr["ival"][i]), int(arr["exch_ts"][i]),
               float(arr["px"][i]), float(arr["qty"][i]))
        if key[1] and key in seen:
            keep[i] = False
        seen.add(key)
    return arr[keep]
