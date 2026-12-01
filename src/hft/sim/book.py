"""Exchange-timeline order book maintained from the event stream (used for the simulator's own taker walk)."""
from __future__ import annotations

import heapq
import math

import numpy as np

from hft.core import events as E


def _k(px: float) -> float:
    return round(float(px), 10)


_COLS: dict = {}     # timeline -> (source array, columns). Read-only, shared by every run on the same dataset.


def _columns(ev: np.ndarray, timeline: str):
    key = (ev.__array_interface__["data"][0], len(ev), ev.dtype.str)
    hit = _COLS.get(timeline)
    if hit is not None and hit[0] == key:
        return hit[1]
    _COLS.pop(timeline, None)
    kind = ev["ev"] & E.KIND_MASK
    flag, tsf = (E.EXCH_EVENT, "exch_ts") if timeline == "exch" else (E.LOCAL_EVENT, "local_ts")
    sel = (((ev["ev"] & flag) != 0) &
           ((kind == E.DEPTH_EVENT) | (kind == E.DEPTH_CLEAR_EVENT) | (kind == E.DEPTH_SNAPSHOT_EVENT)))
    del kind
    idx = np.flatnonzero(sel)
    del sel
    idx = idx[np.argsort(ev[tsf][idx], kind="stable")]       # column-wise gathers: no full-row copies
    # Compact numpy columns (8 B/value). Plain Python lists are much faster to index per event than numpy rows,
    # but a full-size list costs ~35 B/value, so lists are materialised one chunk at a time (_load).
    tsa = np.ascontiguousarray(ev[tsf][idx], dtype=np.int64)
    eva = np.ascontiguousarray(ev["ev"][idx], dtype=np.uint64)
    px = np.ascontiguousarray(ev["px"][idx], dtype=np.float64)
    qa = np.ascontiguousarray(ev["qty"][idx], dtype=np.float64)
    del idx
    fin = np.isfinite(px)
    uniq = np.unique(px[fin])
    kc = np.array([_k(p) for p in uniq.tolist()], dtype=np.float64)   # few distinct prices: round each once
    keya = np.full(len(px), np.nan)
    keya[fin] = kc[np.searchsorted(uniq, px[fin])]
    cols = (tsa, eva, px, qa, keya)
    _COLS[timeline] = (key, cols, ev)    # ev kept alive so its address can't be reused by another array
    return cols


class ExchangeBook:
    def __init__(self, events: np.ndarray, timeline: str = "exch"):
        ev = np.asarray(events)
        self._tsa, self._eva, self._pxa, self._qa, self._keya = _columns(ev, timeline)
        self._n = len(self._tsa)
        self._lo = self._hi = 0
        self._ts: list = []
        self._ev: list = []
        self._px: list = []
        self._qty: list = []
        self._key: list = []
        self._i = 0
        self.ts = -(1 << 62)
        self.last_ts = -(1 << 62)           # time of the last book update applied (feed-staleness check)
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self._bb: float | None = None       # cached best bid / ask (None = recompute on demand)
        self._ba: float | None = None

    _CHUNK = 1 << 19

    def _load(self, i: int) -> None:
        lo = (i // self._CHUNK) * self._CHUNK
        hi = min(lo + self._CHUNK, self._n)
        self._ts = self._tsa[lo:hi].tolist()
        self._ev = self._eva[lo:hi].tolist()
        self._px = self._pxa[lo:hi].tolist()
        self._qty = self._qa[lo:hi].tolist()
        self._key = self._keya[lo:hi].tolist()
        self._lo, self._hi = lo, hi

    def advance(self, ts: int) -> None:
        if ts < self.ts:
            raise ValueError("ExchangeBook can only advance forward")
        i, n = self._i, self._n
        bids, asks = self.bids, self.asks
        KM, CL, BUY = E.KIND_MASK, E.DEPTH_CLEAR_EVENT, E.BUY_EVENT
        while i < n:
            if not (self._lo <= i < self._hi):
                self._load(i)
            lo, m = self._lo, self._hi - self._lo
            tl, evl, pxl, ql, kl = self._ts, self._ev, self._px, self._qty, self._key
            j = i - lo
            if tl[j] > ts:
                break
            while j < m and tl[j] <= ts:
                e = evl[j]
                is_bid = bool(e & BUY)
                side = bids if is_bid else asks
                if (e & KM) == CL:
                    px = pxl[j]
                    if px <= 0 or math.isnan(px):
                        side.clear()
                    elif is_bid:
                        for p in [p for p in side if p >= px]:
                            del side[p]
                    else:
                        for p in [p for p in side if p <= px]:
                            del side[p]
                    if is_bid:
                        self._bb = None
                    else:
                        self._ba = None
                else:
                    k = kl[j]
                    q = ql[j]
                    if q <= 0:
                        if side.pop(k, None) is not None:
                            if is_bid:
                                if k == self._bb:
                                    self._bb = None
                            elif k == self._ba:
                                self._ba = None
                    else:
                        side[k] = q
                        if is_bid:
                            if self._bb is not None and k > self._bb:
                                self._bb = k
                        elif self._ba is not None and k < self._ba:
                            self._ba = k
                j += 1
            self.last_ts = tl[j - 1]
            i = lo + j
        self._i = i
        self.ts = ts

    def best_bid(self) -> float:
        if not self.bids:
            return math.nan
        if self._bb is None:
            self._bb = max(self.bids)
        return self._bb

    def best_ask(self) -> float:
        if not self.asks:
            return math.nan
        if self._ba is None:
            self._ba = min(self.asks)
        return self._ba

    def top(self, n: int = 5) -> dict:
        b = heapq.nlargest(n, self.bids.items())
        a = heapq.nsmallest(n, self.asks.items())
        return {"bids": b, "asks": a}

    def top_qty(self, side: int) -> float:
        """Quantity at the best level on the side a taker of `side` (+1 buy) would hit."""
        book, px = (self.asks, self.best_ask()) if side > 0 else (self.bids, self.best_bid())
        return book.get(_k(px), 0.0) if book else 0.0

    def walk(self, side: int, limit_px: float, qty: float) -> list[tuple[float, float]]:
        """Level-by-level fills (px, qty) for a taker of `side` with a limit price (inf for market)."""
        book = self.asks if side > 0 else self.bids
        pick = heapq.nsmallest if side > 0 else heapq.nlargest
        depth = 32
        while True:
            levels = pick(depth, book.items())
            out, left, done = [], qty, False
            for px, q in levels:
                if left <= 1e-12:
                    done = True
                    break
                if (side > 0 and px > limit_px + 1e-12) or (side < 0 and px < limit_px - 1e-12):
                    done = True
                    break
                t = min(q, left)
                out.append((px, t))
                left -= t
            if done or left <= 1e-12 or len(levels) >= len(book):
                return out
            depth *= 8          # walked past the cached depth: widen and redo

    def consume(self, side: int, fills: list[tuple[float, float]]) -> None:
        book = self.asks if side > 0 else self.bids
        for px, q in fills:
            k = _k(px)
            rest = book.get(k, 0.0) - q
            if rest <= 1e-12:
                book.pop(k, None)
            else:
                book[k] = rest
        self._bb = self._ba = None
