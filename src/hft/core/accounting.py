"""Fills, fees and FIFO position accounting (spec 3.2-3.3).

Fee is signed (positive = cost, negative = rebate). buy cash flow = -notional - fee; sell = +notional - fee.
Invariant: equity - start_balance == realized_net + unrealized + funding.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class FeeModel:
    mode: str = "value"           # value: notional*bps/10000 | qty: qty*per_unit
    maker: float = 2.0            # bps (value) or per-unit (qty); negative = rebate
    taker: float = 5.0
    flat: float = 0.0

    def fee(self, px: float, qty: float, maker: bool) -> float:
        rate = self.maker if maker else self.taker
        base = px * qty * rate / 10000.0 if self.mode == "value" else qty * rate
        return base + self.flat


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    ts: int                        # exchange-timeline ns
    side: int                      # +1 buy, -1 sell
    px: float
    qty: float
    maker: bool
    fee: float                     # signed
    client_order_id: str = ""
    strategy_id: str = ""
    local_ts: int = 0

    @property
    def notional(self) -> float:
        return self.px * self.qty

    @property
    def cash_flow(self) -> float:
        return -self.side * self.notional - self.fee

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(notional=self.notional, cash_flow=self.cash_flow, liquidity="maker" if self.maker else "taker")
        return d


class DuplicateFill(Exception):
    pass


@dataclass
class _Lot:
    side: int
    qty: float
    px: float
    fee: float
    ts: int = 0


@dataclass
class Ledger:
    start_balance: float
    cash: float = field(init=False)
    position: float = 0.0
    lots: deque = field(default_factory=deque)
    realized_gross: float = 0.0
    realized_net: float = 0.0
    fees_total: float = 0.0
    funding: float = 0.0
    n_fills: int = 0
    volume: float = 0.0
    seen: set = field(default_factory=set)

    def __post_init__(self):
        self.cash = self.start_balance

    def apply(self, f: Fill) -> dict:
        """Apply a fill exactly once (FL-1). Returns per-fill realized breakdown."""
        if f.fill_id in self.seen:
            raise DuplicateFill(f.fill_id)
        self.seen.add(f.fill_id)
        self.cash += f.cash_flow
        self.fees_total += f.fee
        self.n_fills += 1
        self.volume += f.notional
        rem, g_sum, n_sum = f.qty, 0.0, 0.0
        while rem > 1e-15 and self.lots and self.lots[0].side == -f.side:
            lot = self.lots[0]
            m = min(rem, lot.qty)
            entry_fee = lot.fee * m / lot.qty
            close_fee = f.fee * m / f.qty
            gross = lot.side * (f.px - lot.px) * m
            g_sum += gross
            n_sum += gross - entry_fee - close_fee
            lot.qty -= m
            lot.fee -= entry_fee
            rem -= m
            if lot.qty <= 1e-15:
                self.lots.popleft()
        if rem > 1e-15:
            self.lots.append(_Lot(f.side, rem, f.px, f.fee * rem / f.qty, f.ts))
        self.position += f.side * f.qty
        if abs(self.position) < 1e-12:
            self.position = 0.0
        self.realized_gross += g_sum
        self.realized_net += n_sum
        return {"cash_flow": f.cash_flow, "realized_gross": g_sum, "realized_net": n_sum}

    def apply_funding(self, amount: float) -> None:
        self.cash += amount
        self.funding += amount

    def avg_entry(self) -> float:
        q = sum(l.qty for l in self.lots)
        return sum(l.px * l.qty for l in self.lots) / q if q else 0.0

    def unrealized(self, mark: float) -> float:
        return sum(l.side * (mark - l.px) * l.qty - l.fee for l in self.lots)

    def equity(self, mark: float) -> float:
        return self.cash + self.position * mark

    def snapshot(self, mark: float) -> dict:
        return {"cash": self.cash, "position": self.position, "avg_entry": self.avg_entry(), "mark": mark,
                "equity": self.equity(mark), "realized_gross": self.realized_gross, "realized_net": self.realized_net,
                "unrealized": self.unrealized(mark), "fees": self.fees_total, "funding": self.funding,
                "volume": self.volume, "n_fills": self.n_fills}

    def check_invariant(self, mark: float, tol: float = 1e-9) -> float:
        err = (self.equity(mark) - self.start_balance) - (self.realized_net + self.unrealized(mark) + self.funding)
        if abs(err) > tol:
            raise AssertionError(f"accounting invariant violated: {err}")
        return err

    # persistence (checkpoint)
    def to_state(self) -> dict:
        return {"start_balance": self.start_balance, "cash": self.cash, "position": self.position,
                "lots": [asdict(l) for l in self.lots], "realized_gross": self.realized_gross,
                "realized_net": self.realized_net, "fees_total": self.fees_total, "funding": self.funding,
                "n_fills": self.n_fills, "volume": self.volume, "seen": sorted(self.seen)}

    @classmethod
    def from_state(cls, s: dict) -> "Ledger":
        L = cls(s["start_balance"])
        L.cash, L.position = s["cash"], s["position"]
        L.lots = deque(_Lot(**l) for l in s["lots"])
        for k in ("realized_gross", "realized_net", "fees_total", "funding", "n_fills", "volume"):
            setattr(L, k, s[k])
        L.seen = set(s["seen"])
        return L
