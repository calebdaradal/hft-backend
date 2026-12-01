"""Order management system (spec §8): state machine, write-ahead journal, UNKNOWN state and the §8.3 recovery protocol.

Rules enforced here
- Every transition is journaled BEFORE it takes effect (write-ahead). A crash replays to the same state.
- Anything the OMS cannot prove (ack timeout, disconnect, gap, restart, unrecognised id, overfill, fill after final)
  becomes UNKNOWN. UNKNOWN is neither terminal nor a cue to cancel: the OMS freezes, queries ground truth by every
  path, reconciles by client_order_id first then exchange id, resolves exposure (venue position is authoritative),
  acts (cancel orphans by id) and only then releases - or HALTS if it cannot establish the truth.
- During a freeze nothing new is submitted; intents are journaled as suppressed. HALTED needs an operator reset.
- Fills are idempotent on (venue, fill_id). Time comes only from the venue (deterministic under replay).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from hft.broker.base import OPEN_STATUSES, VenueError
from hft.core import hashing
from hft.core.accounting import Fill
from hft.obs.logs import get_logger

CREATED, PENDING_NEW, LIVE, PARTIAL, FILLED = "CREATED", "PENDING_NEW", "LIVE", "PARTIALLY_FILLED", "FILLED"
PENDING_CANCEL, CANCELED, REJECTED, EXPIRED, UNKNOWN = "PENDING_CANCEL", "CANCELED", "REJECTED", "EXPIRED", "UNKNOWN"
FINAL = {FILLED, CANCELED, REJECTED, EXPIRED}
_ACTIVE = {PENDING_NEW, LIVE, PARTIAL, PENDING_CANCEL}

LEGAL = {
    CREATED: {PENDING_NEW, REJECTED},
    PENDING_NEW: {LIVE, PARTIAL, FILLED, REJECTED, CANCELED, EXPIRED, UNKNOWN},
    LIVE: {PARTIAL, FILLED, PENDING_CANCEL, CANCELED, EXPIRED, UNKNOWN},
    PARTIAL: {PARTIAL, FILLED, PENDING_CANCEL, CANCELED, EXPIRED, UNKNOWN},
    PENDING_CANCEL: {LIVE, PARTIAL, FILLED, CANCELED, UNKNOWN},
    UNKNOWN: {LIVE, PARTIAL, FILLED, CANCELED, REJECTED, EXPIRED},
    FILLED: {UNKNOWN}, CANCELED: {UNKNOWN}, REJECTED: {UNKNOWN}, EXPIRED: {UNKNOWN},
}
_VENUE_TO_STATE = {"NEW": LIVE, "PARTIALLY_FILLED": PARTIAL, "FILLED": FILLED, "CANCELED": CANCELED,
                   "REJECTED": REJECTED, "EXPIRED": EXPIRED}
_CANCEL_REJECT_FINALISH = {"filled", "canceled", "unknown_order", "rejected", "expired"}


@dataclass
class OMSConfig:
    ack_timeout_ns: int = 5 * 10**9
    query_retries: int = 3                 # bounded (§8.3 step 6)
    retry_wait_ns: int = 10**9
    lookback_ns: int = 60 * 10**9          # an order missing at the venue is only "missing" after this window
    qty_tol: float = 1e-9
    log: bool = True


@dataclass
class Order:
    coid: str
    venue: str
    strategy_id: str
    seq: int
    side: int
    px: float
    qty: float
    tif: str = "GTC"
    state: str = CREATED
    filled: float = 0.0
    notional: float = 0.0
    xid: str = ""
    submit_ts: int = 0
    last_ts: int = 0
    prev_state: str = ""
    reason: str = ""

    @property
    def leaves(self) -> float:
        return 0.0 if self.state in FINAL else max(0.0, self.qty - self.filled)

    @property
    def avg_px(self) -> float:
        return self.notional / self.filled if self.filled else math.nan

    def snapshot(self) -> dict:
        return {"coid": self.coid, "venue": self.venue, "strategy_id": self.strategy_id, "seq": self.seq,
                "side": self.side, "px": self.px, "qty": self.qty, "tif": self.tif, "state": self.state,
                "filled": self.filled, "notional": self.notional, "xid": self.xid, "submit_ts": self.submit_ts,
                "last_ts": self.last_ts, "prev_state": self.prev_state, "reason": self.reason}


class MemJournal:
    def __init__(self):
        self._r: list[dict] = []
        self.seq = 0

    def write(self, rec: dict) -> int:
        self._r.append({"jseq": self.seq, **rec})
        self.seq += 1
        return self.seq - 1

    def records(self, start: int = 0) -> list[dict]:
        return list(self._r[start:])


class OMS:
    def __init__(self, venues, journal=None, run_id: str = "run", cfg: OMSConfig | None = None,
                 wait: Callable[[int], None] | None = None):
        vs = venues if isinstance(venues, (list, tuple)) else [venues]
        self.venues = {v.name: v for v in vs}
        self.journal = journal if journal is not None else MemJournal()
        self.run_id = run_id
        self.cfg = cfg or OMSConfig()
        self._wait_hook = wait
        self.log = get_logger("oms")
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, float] = {n: 0.0 for n in self.venues}
        self._fills: set[tuple[str, str]] = set()
        self._seq: dict[str, int] = {}
        self.frozen = False
        self.halted = False
        self.halt_reason = ""
        self.freeze_reason = ""
        self._need: list[str] = []
        self._down: set[str] = set()
        self._orphan_cancels: set[str] = set()
        self.orphans: list[dict] = []
        self.orphan_fills: list[dict] = []
        self.suppressed: list[dict] = []
        self.dup_fills = 0
        self.on_fill: list[Callable[[Fill], None]] = []
        self.on_order: list[Callable[[Order, str, str], None]] = []
        self._replay(self.journal.records())

    # ------------------------------------------------------------------ time / logging / journal
    def now(self) -> int:
        return max((v.now() for v in self.venues.values()), default=0)

    def _j(self, t: str, **kw) -> None:
        self.journal.write({"t": t, "ts": self.now(), **kw})

    def _log(self, event: str, **kw) -> None:
        if self.cfg.log:
            self.log.order(event, **kw)

    def _wait(self, ns: int) -> None:
        if self._wait_hook:
            self._wait_hook(ns)
            return
        for v in self.venues.values():
            adv = getattr(v, "advance", None)
            if adv:
                adv(ns)

    # ------------------------------------------------------------------ state machine
    def _set_state(self, o: Order, new: str, reason: str = "") -> None:
        old = o.state
        if new == old:
            return
        if new not in LEGAL.get(old, ()):
            raise ValueError(f"illegal transition {old}->{new} for {o.coid}")
        if new == PENDING_CANCEL:
            o.prev_state = old
        snap = o.snapshot()
        snap.update(state=new, reason=reason, last_ts=self.now())
        self.journal.write({"t": "order", "ts": self.now(), **snap})          # write-ahead
        o.state, o.reason, o.last_ts = new, reason, snap["last_ts"]
        self._log("transition", coid=o.coid, venue=o.venue, frm=old, to=new, reason=reason,
                  filled=o.filled, qty=o.qty)
        for cb in self.on_order:
            cb(o, old, new)

    def _to_unknown(self, o: Order, why: str) -> None:
        if o.state not in (UNKNOWN, CREATED):
            self._set_state(o, UNKNOWN, why)
            self._need.append(why)

    # ------------------------------------------------------------------ strategy-facing API
    def submit(self, strategy_id: str, side: int, px: float, qty: float, tif: str = "GTC",
               venue: str | None = None, hedge_for: str | None = None, why: dict | None = None) -> str | None:
        vn = venue or next(iter(self.venues))
        block = ""
        if self.halted:
            block = "halted"
        elif self.frozen:
            block = "frozen"
        elif hedge_for and (self.orders.get(hedge_for) is None or self.orders[hedge_for].state == UNKNOWN):
            block = "hedge_leg_state_unknown"
        if block:
            rec = {"strategy_id": strategy_id, "venue": vn, "side": side, "px": px, "qty": qty, "tif": tif,
                   "reason": block, "hedge_for": hedge_for}
            self._j("suppressed", **rec)
            self.suppressed.append(rec)
            self._log("suppressed", **rec)
            return None
        seq = self._seq.get(strategy_id, 0) + 1
        self._seq[strategy_id] = seq
        coid = hashing.client_order_id(self.run_id, strategy_id, seq)
        o = Order(coid, vn, strategy_id, seq, int(side), float(px), float(qty), tif, CREATED,
                  submit_ts=self.now(), last_ts=self.now())
        self.journal.write({"t": "order", "ts": self.now(), **o.snapshot(), "why": why or {}})
        self.orders[coid] = o
        self._set_state(o, PENDING_NEW, "submit")
        self.venues[vn].send({"coid": coid, "side": o.side, "px": o.px, "qty": o.qty, "tif": tif})
        return coid

    def cancel(self, coid: str) -> bool:
        o = self.orders.get(coid)
        if o is None or o.state not in (LIVE, PARTIAL):
            self._j("cancel_suppressed", coid=coid, state=o.state if o else "missing")
            return False
        self._set_state(o, PENDING_CANCEL, "cancel_request")
        self.venues[o.venue].cancel(coid)
        return True

    def position(self, venue: str | None = None) -> float:
        return sum(self.positions.values()) if venue is None else self.positions.get(venue, 0.0)

    def open_orders(self, strategy_id: str | None = None) -> list[Order]:
        return [o for o in self.orders.values() if o.state in (LIVE, PARTIAL, PENDING_NEW, PENDING_CANCEL, UNKNOWN)
                and (strategy_id is None or o.strategy_id == strategy_id)]

    # ------------------------------------------------------------------ event intake
    def pump(self) -> None:
        """Poll venues, apply events, detect timeouts, run recovery if anything became uncertain."""
        for name, v in self.venues.items():
            for ev in v.poll():
                self._handle(name, ev)
        now = self.now()
        for o in list(self.orders.values()):
            if o.state in (PENDING_NEW, PENDING_CANCEL) and now - o.last_ts > self.cfg.ack_timeout_ns:
                self._to_unknown(o, "ack_timeout")
        if self._need and not self.halted and not self._down:
            self.recover(self._need[0])

    def _handle(self, vn: str, ev: dict) -> None:
        t = ev["type"]
        if t == "disconnect":
            self._down.add(vn)
            self._freeze("disconnect")
            for o in self.orders.values():
                if o.venue == vn and o.state in _ACTIVE:
                    self._to_unknown(o, "disconnect")
            return
        if t == "reconnect":
            self._down.discard(vn)
            self._need.append("reconnect")
            return
        if t == "gap":
            for o in self.orders.values():
                if o.venue == vn and o.state in _ACTIVE:
                    self._to_unknown(o, "sequence_gap")
            self._need.append("sequence_gap")
            return
        coid = ev.get("coid")
        o = self.orders.get(coid)
        if t == "fill":
            self._apply_fill(vn, ev, "event")
            return
        if o is None:
            if coid in self._orphan_cancels:
                return
            self._j("unrecognised_event", venue=vn, event=ev)
            self._need.append("unrecognised_id")
            return
        s = o.state
        if t == "ack":
            o.xid = ev.get("xid", o.xid)
            if s == PENDING_NEW:
                self._set_state(o, LIVE, "ack")
        elif t == "canceled":
            if s in (PENDING_CANCEL, LIVE, PARTIAL, PENDING_NEW):
                self._set_state(o, CANCELED, "canceled")
            # FILLED/CANCELED: a late cancel ack creates no phantom order (OM-3); UNKNOWN: recovery decides
        elif t == "rejected":
            if ev.get("reason") == "duplicate_client_order_id":
                self._log("duplicate_reject_ignored", coid=coid)
            elif s == PENDING_NEW:
                self._set_state(o, REJECTED, ev.get("reason", "rejected"))
        elif t == "expired":
            if s in (PENDING_NEW, LIVE, PARTIAL):
                self._set_state(o, EXPIRED, "expired")
        elif t == "cancel_rejected":
            if s == PENDING_CANCEL:
                if ev.get("reason") in _CANCEL_REJECT_FINALISH:
                    self._to_unknown(o, "cancel_rejected_" + ev.get("reason", ""))
                else:
                    self._set_state(o, PARTIAL if o.filled > 0 else LIVE, "cancel_rejected")

    def _apply_fill(self, vn: str, ev: dict, source: str) -> bool:
        key = (vn, ev["fill_id"])
        if key in self._fills:
            self.dup_fills += 1
            self._log("duplicate_fill_ignored", fill_id=ev["fill_id"], venue=vn)
            return False
        side, px, qty = int(ev["side"]), float(ev["px"]), float(ev["qty"])
        o = self.orders.get(ev["coid"])
        base = {"venue": vn, "coid": ev["coid"], "fill_id": ev["fill_id"], "side": side, "px": px, "qty": qty,
                "maker": bool(ev.get("maker", False)), "fee": float(ev.get("fee", 0.0)),
                "fts": int(ev.get("ts", self.now())), "source": source}
        self._j("fill", orphan=o is None, **base)                              # write-ahead
        self._fills.add(key)
        self.positions[vn] = self.positions.get(vn, 0.0) + side * qty
        if o is None:
            self.orphan_fills.append(base)
            self._need.append("unrecognised_fill")
            self._log("orphan_fill", **base)
            return True
        was_final = o.state in FINAL
        o.filled += qty
        o.notional += px * qty
        f = Fill(ev["fill_id"], o.xid or o.coid, base["fts"], side, px, qty, base["maker"], base["fee"], o.coid,
                 o.strategy_id, self.now())
        if o.state == UNKNOWN:
            pass                                                              # recovery sets the final state
        elif was_final:
            self._to_unknown(o, "fill_after_final")
        elif o.filled > o.qty + self.cfg.qty_tol:
            self._to_unknown(o, "overfill")
        elif o.filled >= o.qty - self.cfg.qty_tol:
            self._set_state(o, FILLED, "fill")
        elif o.state != PENDING_CANCEL:
            self._set_state(o, PARTIAL, "fill")
        self._log("fill", coid=o.coid, fill_id=f.fill_id, px=px, qty=qty, filled=o.filled, state=o.state)
        for cb in self.on_fill:
            cb(f)
        return True

    # ------------------------------------------------------------------ §8.3 recovery protocol
    def _freeze(self, reason: str) -> None:
        if not self.frozen:
            self._j("freeze", reason=reason)                                   # journal the freeze FIRST
            self.frozen, self.freeze_reason = True, reason
            self._log("freeze", reason=reason)

    def _halt(self, reason: str, evidence: dict | None = None) -> None:
        self._j("halt", reason=reason, evidence=evidence or {})
        self.halted = self.frozen = True
        self.halt_reason = reason
        self._need.clear()
        if self.cfg.log:
            self.log.error("halted", reason=reason, evidence=evidence or {})

    def operator_reset(self, note: str = "") -> None:
        self._j("operator_reset", note=note)
        self.halted = self.frozen = False
        self.halt_reason = self.freeze_reason = ""
        self._log("operator_reset", note=note)

    def _query_all(self, ts0: int) -> dict:
        since = max(0, ts0 - self.cfg.lookback_ns)
        out = {}
        for vn, v in self.venues.items():
            if vn in self._down:
                raise VenueError(f"{vn} still disconnected")
            oq, fq, pq = v.query_orders(since), v.query_fills(since), v.query_position()
            for r in (oq, fq, pq):
                if r["as_of"] < ts0:
                    raise VenueError("stale response discarded")
            fills: dict[str, list[dict]] = {}
            for f in fq["fills"]:
                fills.setdefault(f["coid"], []).append(f)
            orders = {r["coid"]: r for r in oq["orders"]}
            for c, r in orders.items():                       # contradiction check (only inside the lookback window)
                known = self.orders.get(c)
                if known is not None and known.submit_ts >= since:
                    tot = sum(f["qty"] for f in fills.get(c, []))
                    if abs(tot - r["exec_qty"]) > self.cfg.qty_tol:
                        raise VenueError(f"contradictory responses for {c}: fills {tot} vs exec {r['exec_qty']}")
            out[vn] = {"orders": orders, "fills": fills, "position": pq["position"]}
        return out

    def recover(self, trigger: str) -> bool:
        """Run §8.3. Returns True when released, False when HALTED."""
        if self.halted:
            return False
        ts0 = self.now()
        self._freeze(trigger)                                                  # 1. FREEZE
        triggers, self._need = list(self._need) or [trigger], []
        snap, evidence = None, {"trigger": trigger, "triggers": triggers}
        failures = 0
        for rnd in range(self.cfg.query_retries + 2):
            try:                                                               # 2. QUERY
                snap = self._query_all(ts0)
            except VenueError as e:
                failures += 1
                self._j("recovery_query_failed", error=str(e), attempt=failures)
                if failures > self.cfg.query_retries:
                    reason = "contradictory_responses" if "contradictory" in str(e) else "query_failed"
                    self._halt(reason, {**evidence, "error": str(e), "attempts": failures})
                    return False
                self._wait(self.cfg.retry_wait_ns)
                continue
            pending = self._reconcile(snap, evidence)                          # 3. RECONCILE
            if pending:                                                        # inside lookback window: wait, re-query
                self._wait(pending)
                ts0 = self.now()
                continue
            break
        else:
            self._halt("recovery_unresolved", evidence)
            return False
        if snap is None:
            self._halt("query_failed", evidence)
            return False
        for vn, s in snap.items():                                             # 4. RESOLVE EXPOSURE
            if abs(self.positions.get(vn, 0.0) - s["position"]) > 1e-9:
                self._halt("position_discrepancy",
                           {**evidence, "venue": vn, "oms_position": self.positions.get(vn, 0.0),
                            "venue_position": s["position"]})
                return False
        for vn, s in snap.items():                                             # 5. ACT (orphans by id only)
            for c, r in s["orders"].items():
                if c not in self.orders and r["status"] in OPEN_STATUSES and c.startswith(self.run_id + "-"):
                    self._j("orphan_cancel", venue=vn, coid=c, evidence=r)
                    self.orphans.append({"venue": vn, **r})
                    self._orphan_cancels.add(c)
                    self.venues[vn].cancel(c)
        left = [o.coid for o in self.orders.values() if o.state == UNKNOWN]
        if left:                                                               # 6. RELEASE or HALT
            self._halt("unknown_orders_unresolved", {**evidence, "orders": left})
            return False
        self._j("release", evidence=evidence)
        self.frozen, self.freeze_reason = False, ""
        self._log("release", trigger=trigger, **{k: v for k, v in evidence.items() if k == "outcomes"})
        return True

    def _reconcile(self, snap: dict, evidence: dict) -> int:
        """Apply venue truth. Returns >0 (ns to wait) if some order is missing but still inside the lookback."""
        outcomes, wait = evidence.setdefault("outcomes", {}), 0
        for vn, s in snap.items():                                             # venue fills for known orders first
            for coid, fl in s["fills"].items():
                for f in fl:
                    self._apply_fill(vn, f, "recovery")
        for o in list(self.orders.values()):
            if o.state != UNKNOWN:
                continue
            s = snap[o.venue]
            r = s["orders"].get(o.coid)
            if r is None and o.xid:
                r = next((x for x in s["orders"].values() if x.get("xid") == o.xid), None)
            if r is None:
                age = self.now() - o.submit_ts
                if age < self.cfg.lookback_ns:
                    wait = max(wait, self.cfg.lookback_ns - age)
                    outcomes[o.coid] = "missing_pending_lookback"
                    continue
                self._set_state(o, REJECTED, "missing_at_venue")
                outcomes[o.coid] = "missing_at_venue"
                continue
            o.xid = r.get("xid", o.xid)
            new = _VENUE_TO_STATE[r["status"]]
            if new == LIVE and o.filled > 0:
                new = PARTIAL
            self._set_state(o, new, "reconciled")
            outcomes[o.coid] = {LIVE: "matched_live", PARTIAL: "matched_partial", FILLED: "matched_filled",
                                CANCELED: "matched_canceled", REJECTED: "matched_rejected",
                                EXPIRED: "matched_expired"}[new]
        return int(wait)

    def verify_position(self) -> bool:
        """Explicit exposure check (account-category fault detection): runs §8.3 even with no UNKNOWN orders."""
        return self.recover("position_check")

    # ------------------------------------------------------------------ crash recovery
    def _replay(self, records: list[dict]) -> None:
        if not records:
            return
        fsum: dict[str, list[float]] = {}
        for r in records:
            t = r["t"]
            if t == "fill":
                s = fsum.setdefault(r["coid"], [0.0, 0.0])
                s[0] += r["qty"]
                s[1] += r["px"] * r["qty"]
            if t == "order":
                o = Order(**{k: r[k] for k in ("coid", "venue", "strategy_id", "seq", "side", "px", "qty", "tif",
                                               "state", "filled", "notional", "xid", "submit_ts", "last_ts",
                                               "prev_state", "reason")})
                self.orders[o.coid] = o
                self._seq[o.strategy_id] = max(self._seq.get(o.strategy_id, 0), o.seq)
            elif t == "fill":
                self._fills.add((r["venue"], r["fill_id"]))
                self.positions[r["venue"]] = self.positions.get(r["venue"], 0.0) + r["side"] * r["qty"]
            elif t == "freeze":
                self.frozen, self.freeze_reason = True, r["reason"]
            elif t == "release":
                self.frozen, self.freeze_reason = False, ""
            elif t == "halt":
                self.halted = self.frozen = True
                self.halt_reason = r["reason"]
            elif t == "operator_reset":
                self.halted = self.frozen = False
                self.halt_reason = self.freeze_reason = ""
        for c, (q, n) in fsum.items():                         # fills are the truth for filled qty
            if c in self.orders:
                self.orders[c].filled, self.orders[c].notional = q, n
        inflight = [o for o in self.orders.values() if o.state in _ACTIVE]
        for o in inflight:                                     # restart with an in-flight order -> UNKNOWN
            self._to_unknown(o, "restart_in_flight")
        if inflight or any(o.state == UNKNOWN for o in self.orders.values()):
            self._freeze("restart")
            self._need.append("restart")
        self._log("replayed", records=len(records), orders=len(self.orders), unknown=len(inflight))
