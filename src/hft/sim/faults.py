"""Deterministic fault injection and a scripted venue (spec §15, §8.3).

MockVenue    - in-memory venue whose ground truth the test controls ("fate" of each order: live / fill / partial /
               reject / never received). This is what makes the four lost-ack ground truths testable.
FaultInjector- wraps ANY Venue (MockVenue or the sim broker) and corrupts the stream the OMS sees, without touching
               ground truth: drop / duplicate / delay events, fail / stale / corrupt queries, position offsets,
               injected disconnects, gaps and orphan fills. Probabilistic faults use named seeded streams, so the
               same fault script always yields the same sequence (RC-10).
"""
from __future__ import annotations

from typing import Callable

from hft.broker.base import VenueError
from hft.core import hashing


class MockVenue:
    def __init__(self, name: str = "V", fate: str | dict | Callable = "live", start_ts: int = 0, lot: float = 0.0):
        self.name = name
        self._t = int(start_ts)
        self.fate = fate
        self.truth: dict[str, dict] = {}
        self.fills: list[dict] = []
        self.position = 0.0
        self.sent: list[dict] = []          # every send attempt, including duplicates (test assertions)
        self.cancels: list[str] = []
        self.duplicates: list[str] = []
        self._ev: list[dict] = []
        self._xid = 0
        self._fid = 0

    # ---- clock ----
    def now(self) -> int:
        return self._t

    def advance(self, ns: int) -> None:
        self._t += int(ns)

    # ---- order entry ----
    def _fate_of(self, order: dict) -> str:
        n = len(self.sent) - 1
        f = self.fate
        if callable(f):
            return f(order)
        if isinstance(f, dict):
            return f.get(n, f.get("default", "live"))
        return f

    def send(self, order: dict) -> None:
        self.sent.append(dict(order))
        coid = order["coid"]
        if coid in self.truth:
            self.duplicates.append(coid)
            self._ev.append({"type": "rejected", "coid": coid, "reason": "duplicate_client_order_id", "ts": self._t})
            return
        fate = self._fate_of(order)
        if fate == "never":
            return                                              # venue never received it
        self._xid += 1
        o = {"coid": coid, "xid": f"X{self._xid}", "status": "NEW", "qty": float(order["qty"]), "exec_qty": 0.0,
             "side": int(order["side"]), "px": float(order["px"])}
        self.truth[coid] = o
        if fate == "reject":
            o["status"] = "REJECTED"
            self._ev.append({"type": "rejected", "coid": coid, "reason": "venue_reject", "ts": self._t})
            return
        self._ev.append({"type": "ack", "coid": coid, "xid": o["xid"], "ts": self._t})
        if fate == "fill":
            self.fill(coid, o["qty"])
        elif fate == "partial":
            self.fill(coid, o["qty"] / 2)

    def fill(self, coid: str, qty: float, px: float | None = None) -> None:
        """Venue-side fill (ground truth + event)."""
        o = self.truth[coid]
        qty = min(float(qty), o["qty"] - o["exec_qty"])
        self._fid += 1
        fid = f"F{self._fid}"
        px = o["px"] if px is None else px
        o["exec_qty"] += qty
        o["status"] = "FILLED" if o["exec_qty"] >= o["qty"] - 1e-12 else "PARTIALLY_FILLED"
        self.position += o["side"] * qty
        f = {"coid": coid, "fill_id": fid, "side": o["side"], "px": float(px), "qty": qty, "maker": True,
             "fee": 0.0, "ts": self._t}
        self.fills.append(f)
        self._ev.append({"type": "fill", **f})

    def cancel(self, coid: str) -> None:
        self.cancels.append(coid)
        o = self.truth.get(coid)
        if o is None:
            self._ev.append({"type": "cancel_rejected", "coid": coid, "reason": "unknown_order", "ts": self._t})
        elif o["status"] in ("NEW", "PARTIALLY_FILLED"):
            o["status"] = "CANCELED"
            self._ev.append({"type": "canceled", "coid": coid, "ts": self._t})
        else:
            self._ev.append({"type": "cancel_rejected", "coid": coid, "reason": o["status"].lower(), "ts": self._t})

    def poll(self) -> list[dict]:
        out, self._ev = self._ev, []
        return out

    # ---- ground truth ----
    def query_orders(self, since_ts: int) -> dict:
        return {"as_of": self._t, "orders": [dict(o) for o in self.truth.values()]}

    def query_fills(self, since_ts: int) -> dict:
        return {"as_of": self._t, "fills": [dict(f) for f in self.fills if f["ts"] >= since_ts]}

    def query_position(self) -> dict:
        return {"as_of": self._t, "position": self.position}

    def open_coids(self) -> list[str]:
        return [c for c, o in self.truth.items() if o["status"] in ("NEW", "PARTIALLY_FILLED")]


class FaultInjector:
    """Wraps a venue; faults are applied to what the OMS observes. Ground truth is never altered."""

    def __init__(self, venue, seed: int = 0):
        self._v = venue
        self.name = venue.name
        self._rng = hashing.rng(seed, "faults")
        self._rules: list[dict] = []
        self._delayed: list[tuple[int, dict]] = []
        self._polls = 0
        self._inject: list[dict] = []
        self._fail_q = 0
        self._stale_q = 0
        self._pos_off = 0.0
        self._corrupt = 0.0
        self.log: list[tuple] = []            # (poll_no, fault, event_type, coid): the executed fault script

    def __getattr__(self, k):                 # advance(), fill(), truth, sent, ... pass through
        return getattr(self._v, k)

    # ---- fault scripting ----
    def drop(self, on: str, coid: str | None = None, count: int = 1, p: float = 1.0):
        self._rules.append({"do": "drop", "on": on, "coid": coid, "count": count, "p": p}); return self

    def duplicate(self, on: str, coid: str | None = None, count: int = 1, p: float = 1.0):
        self._rules.append({"do": "dup", "on": on, "coid": coid, "count": count, "p": p}); return self

    def delay(self, on: str, polls: int, coid: str | None = None, count: int = 1, p: float = 1.0):
        self._rules.append({"do": "delay", "on": on, "coid": coid, "count": count, "p": p, "polls": polls}); return self

    def fail_queries(self, n: int):
        self._fail_q = n; return self

    def stale_queries(self, n: int):
        self._stale_q = n; return self

    def position_offset(self, x: float):
        self._pos_off = x; return self

    def corrupt_orders(self, delta: float):
        """Report exec_qty + delta for every order (contradicts the fills list)."""
        self._corrupt = delta; return self

    def inject(self, event: dict):
        self._inject.append(event); return self

    # ---- venue interface ----
    def now(self) -> int:
        return self._v.now()

    def send(self, order: dict) -> None:
        self._v.send(order)

    def cancel(self, coid: str) -> None:
        self._v.cancel(coid)

    def _match(self, r: dict, e: dict) -> bool:
        return r["on"] == e["type"] and (r["coid"] is None or r["coid"] == e.get("coid")) and r["count"] > 0

    def poll(self) -> list[dict]:
        self._polls += 1
        out: list[dict] = []
        due = [e for (p, e) in self._delayed if p <= self._polls]
        self._delayed = [(p, e) for (p, e) in self._delayed if p > self._polls]
        out.extend(due)
        for e in self._v.poll() + [self._inject.pop(0) for _ in range(len(self._inject))]:
            acted = False
            for r in self._rules:
                if self._match(r, e) and (r["p"] >= 1.0 or self._rng.random() < r["p"]):
                    r["count"] -= 1
                    self.log.append((self._polls, r["do"], e["type"], e.get("coid")))
                    if r["do"] == "drop":
                        pass
                    elif r["do"] == "dup":
                        out += [e, dict(e)]
                    else:
                        self._delayed.append((self._polls + r["polls"], e))
                    acted = True
                    break
            if not acted:
                out.append(e)
        return out

    def _q(self, fn, *a):
        if self._fail_q > 0:
            self._fail_q -= 1
            self.log.append((self._polls, "fail_query", fn.__name__, None))
            raise VenueError("injected query failure")
        r = fn(*a)
        if self._stale_q > 0:
            self._stale_q -= 1
            self.log.append((self._polls, "stale_query", fn.__name__, None))
            r = dict(r, as_of=r["as_of"] - 10**12)
        return r

    def query_orders(self, since_ts: int) -> dict:
        r = self._q(self._v.query_orders, since_ts)
        if self._corrupt:
            r = dict(r, orders=[dict(o, exec_qty=o["exec_qty"] + self._corrupt) for o in r["orders"]])
        return r

    def query_fills(self, since_ts: int) -> dict:
        return self._q(self._v.query_fills, since_ts)

    def query_position(self) -> dict:
        r = self._q(self._v.query_position)
        return dict(r, position=r["position"] + self._pos_off)
