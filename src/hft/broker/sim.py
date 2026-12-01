"""Simulated broker: the `Venue` interface over the Simulator (same interface a live broker would implement, ST-3)."""
from __future__ import annotations

from hft.sim import engine as S
from hft.sim.engine import Simulator


class SimBroker:
    def __init__(self, sim: Simulator, name: str = "SIM"):
        self.name = name
        self.sim = sim
        self._oid: dict[str, int] = {}
        self._coid: dict[int, str] = {}
        self._acked: set[int] = set()
        self._final_sent: set[int] = set()
        self._fill_idx = 0

    def now(self) -> int:
        return self.sim.now

    def send(self, order: dict) -> None:
        oid = self.sim.submit(int(order["side"]), float(order["px"]), float(order["qty"]), order.get("tif", "GTC"),
                              "LIMIT", order["coid"])
        self._oid[order["coid"]] = oid
        self._coid[oid] = order["coid"]

    def cancel(self, coid: str) -> None:
        oid = self._oid.get(coid)
        if oid is not None:
            self.sim.cancel(oid)

    def poll(self) -> list[dict]:
        out: list[dict] = []
        now = self.sim.now
        for oid, o in self.sim.orders.items():
            c = self._coid.get(oid)
            if c is None:
                continue
            st = o.status
            if oid not in self._acked and st not in (S.PENDING_NEW, S.REJECTED):
                self._acked.add(oid)
                out.append({"type": "ack", "coid": c, "xid": str(oid), "ts": now})
        for f in self.sim.fills[self._fill_idx:]:
            if f.local_ts <= now:
                out.append({"type": "fill", "coid": f.client_order_id, "fill_id": f.fill_id, "side": f.side,
                            "px": f.px, "qty": f.qty, "maker": f.maker, "fee": f.fee, "ts": f.ts})
                self._fill_idx += 1
            else:
                break
        for oid, o in self.sim.orders.items():
            c = self._coid.get(oid)
            if c is None or oid in self._final_sent or o.status not in S.FINAL or o.status == S.FILLED:
                continue
            self._final_sent.add(oid)
            if o.status == S.REJECTED:
                out.append({"type": "rejected", "coid": c, "reason": o.reject_reason, "ts": now})
            elif o.status == S.CANCELED:
                out.append({"type": "canceled", "coid": c, "ts": now})
            else:
                out.append({"type": "expired", "coid": c, "ts": now})
        return out

    # --- ground-truth queries ---
    def query_orders(self, since_ts: int = 0) -> dict:
        rows = [{"coid": o.client_order_id, "xid": str(o.oid), "status": ("NEW" if o.status in (S.PENDING_NEW, S.LIVE, S.PENDING_CANCEL) else o.status),
                 "qty": o.qty, "exec_qty": o.exec_qty, "side": o.side, "px": o.px}
                for o in self.sim.orders.values() if o.client_order_id]
        return {"as_of": self.sim.now, "orders": rows}

    def query_fills(self, since_ts: int = 0) -> dict:
        return {"as_of": self.sim.now, "fills": [
            {"coid": f.client_order_id, "fill_id": f.fill_id, "side": f.side, "px": f.px, "qty": f.qty,
             "maker": f.maker, "fee": f.fee, "ts": f.ts} for f in self.sim.fills]}

    def query_position(self) -> dict:
        return {"as_of": self.sim.now, "position": self.sim.ledger.position}
