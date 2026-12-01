"""Markouts, PnL attribution and per-strategy execution stats (spec §7, MO-1..4).

Convention: markout_h = side * (fair(t_fill + h) - fill_px), per unit. A maker buy followed by a price fall is
negative = adverse selection. Fair value is looked up with the look-ahead rule `ts <= t` on the exchange timeline.

Attribution identity (exact, per fill i, side s, qty q, price p, fair value f):
    equity_change = sum_i s*q*(M_end - p_i) - fees + funding
                  = spread_capture + adverse_selection(h) + inventory_drift(h) + fees + funding
    spread_capture_i = s*q*(f(t_i)   - p_i)
    adverse_i(h)     = s*q*(f(t_i+h) - f(t_i))
    drift_i(h)       = s*q*(M_end    - f(t_i+h))
When the book ends flat, equity_change == realized net PnL.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from hft.core import events as E

MS = 10**6
S = 10**9
HORIZONS: dict[str, int] = {"100ms": 100 * MS, "1s": S, "5s": 5 * S, "30s": 30 * S, "5m": 300 * S}

FairFn = Callable[[float, float, float, float], float]


def mid_fair(bid: float, ask: float, bq: float, aq: float) -> float:
    return 0.5 * (bid + ask)


def weighted_mid_fair(bid: float, ask: float, bq: float, aq: float) -> float:
    t = bq + aq
    return 0.5 * (bid + ask) if t <= 0 else (bid * aq + ask * bq) / t


FAIR_PROVIDERS: dict[str, FairFn] = {"mid": mid_fair, "weighted_mid": weighted_mid_fair}


class BookSeries:
    """Top-of-book (bid, ask, bid_qty, ask_qty) after each exchange timestamp of the event stream."""

    def __init__(self, events: np.ndarray):
        ev = np.asarray(events)
        kind = ev["ev"] & E.KIND_MASK
        sel = (((ev["ev"] & E.EXCH_EVENT) != 0) &
               ((kind == E.DEPTH_EVENT) | (kind == E.DEPTH_CLEAR_EVENT) | (kind == E.DEPTH_SNAPSHOT_EVENT)))
        rows = ev[sel]
        rows = rows[np.argsort(rows["exch_ts"], kind="stable")]
        bids: dict[float, float] = {}
        asks: dict[float, float] = {}
        bb, ba = math.nan, math.nan
        ts_l, bid_l, ask_l, bq_l, aq_l = [], [], [], [], []
        n = len(rows)
        for i in range(n):
            r = rows[i]
            e = int(r["ev"])
            k = e & E.KIND_MASK
            is_bid = bool(e & E.BUY_EVENT)
            book = bids if is_bid else asks
            px = float(r["px"])
            if k == E.DEPTH_CLEAR_EVENT:
                if px <= 0 or math.isnan(px):
                    book.clear()
                elif is_bid:
                    for p in [p for p in book if p >= px]:
                        del book[p]
                else:
                    for p in [p for p in book if p <= px]:
                        del book[p]
                bb = max(bids) if bids else math.nan
                ba = min(asks) if asks else math.nan
            else:
                q = float(r["qty"])
                kx = round(px, 10)
                if q <= 0:
                    book.pop(kx, None)
                    if is_bid and kx == bb:
                        bb = max(bids) if bids else math.nan
                    elif not is_bid and kx == ba:
                        ba = min(asks) if asks else math.nan
                else:
                    book[kx] = q
                    if is_bid and (math.isnan(bb) or kx > bb):
                        bb = kx
                    elif not is_bid and (math.isnan(ba) or kx < ba):
                        ba = kx
            if i + 1 < n and rows["exch_ts"][i + 1] == r["exch_ts"]:
                continue
            ts_l.append(int(r["exch_ts"]))
            bid_l.append(bb)
            ask_l.append(ba)
            bq_l.append(bids.get(bb, 0.0) if not math.isnan(bb) else 0.0)
            aq_l.append(asks.get(ba, 0.0) if not math.isnan(ba) else 0.0)
        self.ts = np.asarray(ts_l, dtype=np.int64)
        self.bid = np.asarray(bid_l, dtype=np.float64)
        self.ask = np.asarray(ask_l, dtype=np.float64)
        self.bq = np.asarray(bq_l, dtype=np.float64)
        self.aq = np.asarray(aq_l, dtype=np.float64)

    @property
    def start(self) -> int:
        return int(self.ts[0]) if len(self.ts) else 0

    @property
    def end(self) -> int:
        return int(self.ts[-1]) if len(self.ts) else 0

    def fair(self, t: int, provider: FairFn = mid_fair) -> float:
        """Fair value using only information with ts <= t; nan if unavailable or t is past the end of the tape."""
        if not len(self.ts) or t < self.ts[0] or t > self.ts[-1]:
            return math.nan
        i = int(np.searchsorted(self.ts, t, side="right")) - 1
        b, a = float(self.bid[i]), float(self.ask[i])
        if math.isnan(b) or math.isnan(a) or b >= a:
            return math.nan
        return provider(b, a, float(self.bq[i]), float(self.aq[i]))

    def spread(self, t: int) -> float:
        if not len(self.ts) or t < self.ts[0]:
            return math.nan
        i = int(np.searchsorted(self.ts, t, side="right")) - 1
        return float(self.ask[i] - self.bid[i])


def _row(f) -> dict:
    d = f if isinstance(f, dict) else f.to_dict()
    return d


def markouts(fills: Iterable, series: BookSeries, horizons: dict[str, int] | None = None,
             provider: FairFn = mid_fair) -> list[dict]:
    """One record per fill: spread capture and signed markout at each horizon (per unit and in bps of fill price)."""
    hz = horizons or HORIZONS
    out = []
    for f in fills:
        d = _row(f)
        side, px, ts = int(d["side"]), float(d["px"]), int(d["ts"])
        f0 = series.fair(ts, provider)
        rec = {
            "fill_id": d["fill_id"], "order_id": d["order_id"], "strategy_id": d.get("strategy_id", ""),
            "ts": ts, "side": side, "px": px, "qty": float(d["qty"]), "maker": bool(d["maker"]),
            "fee": float(d["fee"]), "fair_at_fill": f0,
            "spread_capture": side * (f0 - px) if not math.isnan(f0) else math.nan,
        }
        for name, h in hz.items():
            fh = series.fair(ts + h, provider)
            m = side * (fh - px) if not (math.isnan(fh) or math.isnan(f0)) else math.nan
            rec[f"mo_{name}"] = m
            rec[f"mo_{name}_bps"] = 1e4 * m / px if not math.isnan(m) else math.nan
        out.append(rec)
    return out


def attribute(fills: Iterable, series: BookSeries, mark_end: float, horizon: str = "1s",
              horizons: dict[str, int] | None = None, funding: float = 0.0,
              provider: FairFn = mid_fair) -> dict:
    """Decompose equity change into spread capture, adverse selection, inventory drift, fees and funding.

    Components sum to `total` exactly (floating-point tolerance). Fills whose horizon lies beyond the tape use the
    last available fair value, so the identity always holds; the number of clamped fills is reported.
    """
    h = (horizons or HORIZONS)[horizon]
    spread = adverse = drift = fees = 0.0
    clamped = 0
    for f in fills:
        d = _row(f)
        s, q, p, ts = int(d["side"]), float(d["qty"]), float(d["px"]), int(d["ts"])
        f0 = series.fair(ts, provider)
        fh = series.fair(ts + h, provider)
        if math.isnan(fh):
            fh = series.fair(series.end, provider)
            clamped += 1
        spread += s * q * (f0 - p)
        adverse += s * q * (fh - f0)
        drift += s * q * (mark_end - fh)
        fees -= float(d["fee"])
    total = spread + adverse + drift + fees + funding
    return {"horizon": horizon, "spread_capture": spread, "adverse_selection": adverse, "inventory_drift": drift,
            "fees": fees, "funding": funding, "total": total, "clamped_fills": clamped}


def strategy_stats(orders: Iterable, fills: Iterable, mo_records: Iterable[dict], horizon: str = "1s") -> dict:
    """Fill rate, adverse-fill rate (markout < 0), rejection rate and average latency (submit -> fill)."""
    ords = [o if isinstance(o, dict) else o.view() for o in orders]
    n_ord = len(ords)
    by_id = {o["oid"]: o for o in ords}
    n_filled = sum(1 for o in ords if o.get("exec_qty", 0) > 0)
    n_rej = sum(1 for o in ords if o.get("status") == "REJECTED")
    mos = [m[f"mo_{horizon}"] for m in mo_records if not math.isnan(m[f"mo_{horizon}"])]
    lats = []
    for f in fills:
        d = _row(f)
        o = by_id.get(d["order_id"])
        if o is not None and "submit_ts" in o:
            lats.append(int(d["ts"]) - int(o["submit_ts"]))
    return {
        "orders": n_ord, "fills": len(list(mo_records)) if not isinstance(mo_records, list) else len(mo_records),
        "fill_rate": n_filled / n_ord if n_ord else math.nan,
        "rejection_rate": n_rej / n_ord if n_ord else math.nan,
        "adverse_fill_rate": sum(1 for m in mos if m < 0) / len(mos) if mos else math.nan,
        "avg_markout_" + horizon: float(np.mean(mos)) if mos else math.nan,
        "avg_latency_ns": float(np.mean(lats)) if lats else math.nan,
    }


# ---------------------------------------------------------------- persistence
_COLS = ["run_id", "strategy_id", "regime", "fill_id", "order_id", "ts", "side", "px", "qty", "maker", "fee",
         "fair_at_fill", "spread_capture"]


class MarkoutStore:
    """SQLite store: markouts persisted with each fill, retrievable per strategy / regime / run (MO-4)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.execute("CREATE TABLE IF NOT EXISTS markouts (run_id TEXT, strategy_id TEXT, regime TEXT, "
                        "fill_id INTEGER, order_id INTEGER, ts INTEGER, side INTEGER, px REAL, qty REAL, maker INTEGER, "
                        "fee REAL, fair_at_fill REAL, spread_capture REAL, horizons TEXT, "
                        "PRIMARY KEY (run_id, strategy_id, fill_id))")
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_mo_strat ON markouts(strategy_id, regime)")
        self.db.commit()

    def add(self, run_id: str, records: Iterable[dict], regime_of: Callable[[int], str] | None = None) -> int:
        n = 0
        for r in records:
            hz = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items() if k.startswith("mo_")}
            vals = [run_id, r["strategy_id"], regime_of(r["ts"]) if regime_of else "none", r["fill_id"],
                    r["order_id"], r["ts"], r["side"], r["px"], r["qty"], int(r["maker"]), r["fee"],
                    None if math.isnan(r["fair_at_fill"]) else r["fair_at_fill"],
                    None if math.isnan(r["spread_capture"]) else r["spread_capture"], json.dumps(hz)]
            self.db.execute("INSERT OR REPLACE INTO markouts VALUES (" + ",".join("?" * 14) + ")", vals)
            n += 1
        self.db.commit()
        return n

    def query(self, run_id: str | None = None, strategy_id: str | None = None, regime: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM markouts WHERE 1=1", []
        for col, v in (("run_id", run_id), ("strategy_id", strategy_id), ("regime", regime)):
            if v is not None:
                sql += f" AND {col}=?"
                args.append(v)
        sql += " ORDER BY ts, fill_id"
        cur = self.db.execute(sql, args)
        names = [c[0] for c in cur.description]
        out = []
        for row in cur.fetchall():
            d = dict(zip(names, row))
            hz = json.loads(d.pop("horizons"))
            d.update({k: (math.nan if v is None else v) for k, v in hz.items()})
            d["maker"] = bool(d["maker"])
            out.append(d)
        return out

    def summary(self, strategy_id: str | None = None, regime: str | None = None, horizon: str = "1s") -> dict:
        rows = self.query(strategy_id=strategy_id, regime=regime)
        key = f"mo_{horizon}"
        v = [r[key] for r in rows if key in r and not math.isnan(r[key])]
        return {"fills": len(rows), "n_markouts": len(v), "mean": float(np.mean(v)) if v else math.nan,
                "adverse_rate": sum(1 for x in v if x < 0) / len(v) if v else math.nan}

    def close(self) -> None:
        self.db.close()
