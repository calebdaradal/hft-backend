"""Risk engine (spec §10, D17).

Plugs into `StrategyRunner(risk=...)` through `check(intent, oms, view) -> str | None` (None = allowed, a string is the
veto reason; the runner logs it to the decision + risk streams and tells the strategy, RK-1).

Checks (in order): kill switches (portfolio -> cluster -> strategy; latched, manual reset, RK-3), strategy status
(probation/paused cannot place, DG-2), stale feed, drawdown / daily-loss triggers (RK-5), capital ceiling, order
sanity, open-order and order-rate caps, per-strategy and portfolio net exposure, correlated-loss cluster limit (RK-2).
Under a kill, orders that only REDUCE the position are still allowed so the book can be flattened.

Exposure bookkeeping is per strategy (a FIFO `Ledger` per strategy, fed by OMS fills); the portfolio figure is by
construction the sum of the per-strategy figures (RK-4).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from hft.core.accounting import Ledger
from hft.obs.logs import get_logger

DAY_NS = 86_400 * 10**9


@dataclass
class RiskConfig:
    capital: float = 1000.0                 # paper capital: HARD ceiling (PA-2)
    max_leverage: float = 3.0               # gross notional / capital
    max_net_notional: float = 300.0         # D17
    daily_loss: float = 30.0                # D17
    drawdown_kill: float = 100.0            # D17 (peak-to-trough of portfolio PnL)
    stale_feed_ns: int = 5 * 10**9          # D17
    max_open_orders: int = 6
    max_orders_per_window: int = 40
    order_window_ns: int = 10**9
    min_notional: float = 50.0              # Binance BTCUSDT MIN_NOTIONAL
    lot: float = 0.001
    cluster_loss: float = 50.0              # cluster loss (all members summed) that stops the whole cluster
    clusters: dict = field(default_factory=dict)   # name -> [strategy ids]
    on_breach: str = "reject"               # "reject" | "scale" (scale an exposure breach down to the headroom)


class RiskEngine:
    def __init__(self, cfg: RiskConfig | None = None, state_path: str | os.PathLike | None = None):
        self.cfg = cfg or RiskConfig()
        self.log = get_logger("risk")
        self.ledgers: dict[str, Ledger] = {}
        self.kills: dict[str, str] = {}               # "portfolio" | "cluster:<n>" | "strategy:<id>" -> reason
        self.status: dict[str, tuple[str, str]] = {}  # strategy -> (active|probation|paused|halted, reason)
        self.weights: dict[str, float] = {}
        self.hwm = 0.0
        self.day = None
        self.day_start_pnl = 0.0
        self.pnl = 0.0
        self._mark = math.nan
        self._order_ts: list[int] = []
        self.on_kill: list[Callable[[str, str], None]] = []
        self.vetoes: dict[str, int] = {}
        self.state_path = Path(state_path) if state_path else None
        if self.state_path and self.state_path.exists():
            self.from_state(json.loads(self.state_path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ wiring / state
    def attach(self, oms) -> "RiskEngine":
        oms.on_fill.append(self._on_fill)
        return self

    def _ledger(self, sid: str) -> Ledger:
        if sid not in self.ledgers:
            self.ledgers[sid] = Ledger(0.0)
        return self.ledgers[sid]

    def _on_fill(self, f) -> None:
        try:
            self._ledger(f.strategy_id).apply(f)
        except Exception:                          # duplicate fill: the OMS already de-duplicates; never crash on it
            return

    def position(self, sid: str) -> float:
        return self.ledgers[sid].position if sid in self.ledgers else 0.0

    def strategy_pnl(self, sid: str, mark: float | None = None) -> float:
        m = self._mark if mark is None else mark
        l = self.ledgers.get(sid)
        return 0.0 if l is None or math.isnan(m) else l.equity(m)

    def exposure(self, mark: float | None = None) -> dict:
        """RK-4: per-strategy and portfolio net/gross notional; portfolio net = sum of the strategies' nets."""
        m = self._mark if mark is None else mark
        per = {s: l.position * (0.0 if math.isnan(m) else m) for s, l in self.ledgers.items()}
        return {"per_strategy": per, "net": sum(per.values()), "gross": sum(abs(v) for v in per.values())}

    def to_state(self) -> dict:
        return {"kills": self.kills, "status": {k: list(v) for k, v in self.status.items()}, "weights": self.weights,
                "hwm": self.hwm, "day": self.day, "day_start_pnl": self.day_start_pnl,
                "ledgers": {k: l.to_state() for k, l in self.ledgers.items()}}

    def from_state(self, s: dict) -> None:
        self.kills = dict(s.get("kills", {}))
        self.status = {k: tuple(v) for k, v in s.get("status", {}).items()}
        self.weights = dict(s.get("weights", {}))
        self.hwm, self.day, self.day_start_pnl = s.get("hwm", 0.0), s.get("day"), s.get("day_start_pnl", 0.0)
        self.ledgers = {k: Ledger.from_state(v) for k, v in s.get("ledgers", {}).items()}

    def save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_state()), encoding="utf-8")
            os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------ operator / monitor controls
    def kill(self, scope: str, reason: str) -> None:
        if scope in self.kills:
            return
        self.kills[scope] = reason
        self.log.risk("kill", scope=scope, reason=reason, pnl=self.pnl, hwm=self.hwm)
        self.save()
        for cb in self.on_kill:
            cb(scope, reason)

    def reset(self, scope: str = "portfolio", note: str = "") -> bool:
        """Manual reset only (RK-3). Rebases drawdown/day baselines so the same breach does not instantly re-trigger."""
        if not note:
            raise ValueError("a reset needs an operator note")
        if scope not in self.kills:
            return False
        del self.kills[scope]
        if scope == "portfolio":
            self.hwm = self.pnl
            self.day_start_pnl = self.pnl
        self.log.risk("kill_reset", scope=scope, note=note)
        self.save()
        return True

    def set_status(self, strategy: str, status: str, reason: str = "") -> None:
        old = self.status.get(strategy, ("active", ""))[0]
        self.status[strategy] = (status, reason)
        if old != status:
            self.log.risk("strategy_status", strategy=strategy, frm=old, to=status, reason=reason)
        self.save()

    def set_weight(self, strategy: str, w: float) -> None:
        self.weights[strategy] = max(0.0, float(w))

    # ------------------------------------------------------------------ evaluation
    def update(self, t: int, mark: float) -> None:
        """Mark to market and evaluate the portfolio-level triggers. Call every tick (or every check)."""
        if not math.isnan(mark):
            self._mark = mark
        if math.isnan(self._mark):
            return
        self.pnl = sum(l.equity(self._mark) for l in self.ledgers.values())
        day = int(t // DAY_NS)
        if self.day != day:
            self.day, self.day_start_pnl = day, self.pnl
        self.hwm = max(self.hwm, self.pnl)
        if "portfolio" not in self.kills:
            if self.hwm - self.pnl >= self.cfg.drawdown_kill:
                self.kill("portfolio", f"drawdown {self.hwm - self.pnl:.2f}>={self.cfg.drawdown_kill:.2f}")
            elif self.day_start_pnl - self.pnl >= self.cfg.daily_loss:
                self.kill("portfolio", f"daily_loss {self.day_start_pnl - self.pnl:.2f}>={self.cfg.daily_loss:.2f}")
        for name, members in self.cfg.clusters.items():
            sc = f"cluster:{name}"
            if sc in self.kills:
                continue
            loss = -sum(self.strategy_pnl(m) for m in members)
            if loss >= self.cfg.cluster_loss:
                self.kill(sc, f"cluster_loss {loss:.2f}>={self.cfg.cluster_loss:.2f}")

    def _cluster_of(self, sid: str) -> list[str]:
        return [n for n, m in self.cfg.clusters.items() if sid in m]

    def _open_leaves(self, oms, sid: str, side: int) -> float:
        return sum(o.leaves for o in oms.open_orders(sid) if o.side == side) if oms is not None else 0.0

    def _veto(self, code: str) -> str:
        key = code.split(":", 1)[0]
        self.vetoes[key] = self.vetoes.get(key, 0) + 1
        return code

    # ------------------------------------------------------------------ the hook
    def check(self, intent, oms=None, view=None, strategy_id: str | None = None) -> str | None:
        if getattr(intent, "kind", "place") != "place":
            return None
        c = self.cfg
        sid = strategy_id or getattr(intent, "strategy_id", "") or "strategy"
        t = int(view.t) if view is not None else 0
        mark = view.mid() if view is not None else math.nan
        px = intent.px if intent.px > 0 else (mark if not math.isnan(mark) else 0.0)
        self.update(t, mark)

        pos = self.position(sid)
        reduces = intent.side == -int(math.copysign(1, pos)) and abs(pos) > 1e-12 and intent.qty <= abs(pos) + 1e-12

        # 1. kill switches (reduce-only still allowed so the position can be flattened)
        scopes = ["portfolio", *[f"cluster:{n}" for n in self._cluster_of(sid)], f"strategy:{sid}"]
        for sc in scopes:
            if sc in self.kills and not reduces:
                return self._veto(f"kill:{sc}:{self.kills[sc]}")
        # 2. strategy status (monitor): probation/paused/halted cannot place (DG-2)
        st, why = self.status.get(sid, ("active", ""))
        if st != "active" and not reduces:
            return self._veto(f"status:{st}:{why}")
        w = self.weights.get(sid)
        if w is not None and w <= 0 and not reduces:
            return self._veto("weight_zero")
        if reduces:
            return None
        # 3. data health
        if view is not None and view.feed_age_ns() > c.stale_feed_ns:
            return self._veto(f"stale_feed:{view.feed_age_ns() / 1e9:.1f}s")
        if math.isnan(px) or px <= 0:
            return self._veto("no_price")
        # 4. order sanity
        if intent.qty <= 0 or intent.qty + 1e-12 < c.lot:
            return self._veto("qty_below_lot")
        notional = px * intent.qty
        if notional + 1e-9 < c.min_notional:
            return self._veto(f"min_notional:{notional:.2f}<{c.min_notional:.2f}")
        # 5. order caps
        if oms is not None and len(oms.open_orders(sid)) >= c.max_open_orders:
            return self._veto(f"max_open_orders:{c.max_open_orders}")
        cut = t - c.order_window_ns
        self._order_ts = [x for x in self._order_ts if x > cut]
        if len(self._order_ts) >= c.max_orders_per_window:
            return self._veto(f"order_rate:{len(self._order_ts)}/{c.order_window_ns / 1e9:.0f}s")
        # 6. exposure: worst case if all open orders on this side fill (an intent that reduces exposure is never blocked)
        pend = self._open_leaves(oms, sid, intent.side)
        lim_s = c.max_net_notional * (1.0 if w is None else w)
        net_pos = sum(l.position for l in self.ledgers.values())
        gross_pos = sum(abs(l.position) for l in self.ledgers.values())

        def metrics(q: float) -> dict:
            """Worst case (all open orders on this side fill plus this one) for each limit: name -> (before, after, limit)."""
            pw = pos + intent.side * (pend + q)
            return {
                "net_exposure": (abs(pos) * px, abs(pw) * px, lim_s),
                "portfolio_net": (abs(net_pos) * px, abs(net_pos - pos + pw) * px, c.max_net_notional),
                "capital_ceiling": (gross_pos * px, (gross_pos - abs(pos) + abs(pw)) * px, c.capital * c.max_leverage),
            }

        def breach_of(q: float) -> str | None:
            for name, (before, after, lim) in metrics(q).items():
                if after > lim + 1e-9 and after > before + 1e-9:     # only exposure-increasing orders can breach
                    return name
            return None

        b = breach_of(intent.qty)
        if b:
            if c.on_breach == "scale":
                lo, hi = 0, int(round(intent.qty / c.lot))           # largest whole-lot qty that does not breach
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    lo, hi = (mid, hi) if breach_of(mid * c.lot) is None else (lo, mid - 1)
                q = lo * c.lot
                if q > 0 and q * px + 1e-9 >= c.min_notional:
                    intent.why = {**intent.why, "risk_scaled_from": intent.qty, "risk_scaled_by": b}
                    intent.qty = round(q, 8)
                    self._order_ts.append(t)
                    return None
            before, after, lim = metrics(intent.qty)[b]
            return self._veto(f"{b}:{after:.2f}>{lim:.2f}")
        if self.pnl + c.capital <= 0:
            return self._veto("capital_exhausted")
        self._order_ts.append(t)
        return None

    def snapshot(self) -> dict:
        return {"kills": dict(self.kills), "status": {k: list(v) for k, v in self.status.items()}, "pnl": self.pnl,
                "hwm": self.hwm, "drawdown": self.hwm - self.pnl, "day_pnl": self.pnl - self.day_start_pnl,
                "exposure": self.exposure(), "vetoes": dict(self.vetoes)}
