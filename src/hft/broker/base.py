"""Venue interface (spec §8). Every execution venue (sim, paper, later live) implements this; the OMS only sees it.

Event dicts returned by `poll()` (`ts` is the venue/local time at which the event became visible):
  {"type": "ack",             "coid", "xid", "ts"}
  {"type": "fill",            "coid", "fill_id", "side", "px", "qty", "maker", "fee", "ts"}
  {"type": "canceled",        "coid", "ts"}
  {"type": "rejected",        "coid", "reason", "ts"}
  {"type": "expired",         "coid", "ts"}
  {"type": "cancel_rejected", "coid", "reason", "ts"}
  {"type": "disconnect" | "reconnect" | "gap", "ts"}

Ground-truth queries return {"as_of": ts, ...}; the OMS discards responses older than its freeze time (§8.3 step 2).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

OPEN_STATUSES = ("NEW", "PARTIALLY_FILLED")
CLOSED_STATUSES = ("FILLED", "CANCELED", "REJECTED", "EXPIRED")


class VenueError(RuntimeError):
    """Raised by a venue query that failed (timeout, transport error)."""


@runtime_checkable
class Venue(Protocol):
    name: str

    def now(self) -> int: ...
    def send(self, order: dict) -> None: ...
    def cancel(self, coid: str) -> None: ...
    def poll(self) -> list[dict]: ...
    def query_orders(self, since_ts: int) -> dict: ...      # {"as_of", "orders": [{coid, xid, status, qty, exec_qty, side, px}]}
    def query_fills(self, since_ts: int) -> dict: ...       # {"as_of", "fills": [{coid, fill_id, side, px, qty, maker, fee, ts}]}
    def query_position(self) -> dict: ...                   # {"as_of", "position"}
