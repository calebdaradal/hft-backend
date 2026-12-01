"""Integration-fixture strategies (spec §9, CO-6). Every result produced with these is tagged `integration_fixture`:
they exist to exercise the pipeline and as controls, NOT as evidence of tradable edge.

- NullStrategy         : never trades (control CO-1; must be rejected by G2).
- GLFTStrategy         : Gueant-Lehalle-Fernandez-Tapia / Avellaneda-Stoikov market maker (the first real candidate, D4).
- ImbalanceStrategy    : simple order-book-imbalance signal; maker or taker mode.
- PlantedEdgeStrategy  : taker version of the imbalance rule, run on synthetic data with a planted edge (CO-2).
"""
from __future__ import annotations

import math

from hft.core.accounting import Fill
from hft.strategy.base import Context, Strategy

FIXTURE_TAG = "integration_fixture"


def _floor(x: float, tick: float) -> float:
    return math.floor(x / tick + 1e-9) * tick


def _ceil(x: float, tick: float) -> float:
    return math.ceil(x / tick - 1e-9) * tick


class NullStrategy(Strategy):
    strategy_id = "null"
    tags = (FIXTURE_TAG, "control_null")

    def on_timer(self, ctx: Context, t: int) -> None:
        ctx.hold("null_control_never_trades")


class GLFTStrategy(Strategy):
    """Infinite-horizon GLFT quotes (price in ticks):
        half_base = (1/g) ln(1+g/k)
        c         = sqrt( sigma^2 g / (2 k A) * (1+g/k)^(1+k/g) )
        bid = fair - (half_base + (2q+1)/2 * c) ticks ;  ask = fair + (half_base + (1-2q)/2 * c) ticks
    with q = inventory / order_qty. Quotes are post-only (GTX), clamped so they never cross, re-quoted only when
    they drift by >= requote_ticks, and withdrawn on the risk conditions below. Each hold has an explicit code."""
    strategy_id = "glft"
    tags = (FIXTURE_TAG,)

    def __init__(self, gamma: float = 0.05, k: float = 1.5, A: float = 0.2, order_qty: float = 0.002,
                 tick: float = 0.1, lot: float = 0.001, max_pos: float = 0.01, requote_ticks: float = 1.0,
                 vol_window_ns: int = 10**10, vol_max_ticks: float = 50.0, min_sigma_ticks: float = 0.5,
                 fair_value: str = "mid", max_age_ns: int = 30 * 10**9):
        self.gamma, self.k, self.A, self.q_unit = gamma, k, A, order_qty
        self.tick, self.lot, self.max_pos, self.requote = tick, lot, max_pos, requote_ticks
        self.vol_window, self.vol_max, self.min_sigma = vol_window_ns, vol_max_ticks, min_sigma_ticks
        self.fair_value = fair_value
        self.max_age = max_age_ns

    def params(self) -> dict:
        return {"gamma": self.gamma, "k": self.k, "A": self.A, "order_qty": self.q_unit, "max_pos": self.max_pos,
                "requote_ticks": self.requote, "vol_max_ticks": self.vol_max, "fair_value": self.fair_value}

    def quote_offsets(self, sigma_ticks: float, q: float) -> tuple[float, float]:
        g, k, A = self.gamma, self.k, self.A
        half = math.log(1 + g / k) / g
        c = math.sqrt(sigma_ticks ** 2 * g / (2 * k * A) * (1 + g / k) ** (1 + k / g))
        return half + (2 * q + 1) / 2 * c, half + (1 - 2 * q) / 2 * c

    def on_timer(self, ctx: Context, t: int) -> None:
        v = ctx.view
        fair = ctx.fair()
        bb, ba = v.bid(), v.ask()
        if math.isnan(fair) or math.isnan(bb) or math.isnan(ba):
            ctx.hold("no_book")
            self._pull(ctx, "no_book")
            return
        sigma_t = max(self.min_sigma, v.vol(self.vol_window) * v.mid() / self.tick)
        if sigma_t > self.vol_max:
            ctx.hold("volatility_too_high", sigma_ticks=sigma_t, limit=self.vol_max)
            self._pull(ctx, "volatility_too_high")
            return
        pos = ctx.position
        q = pos / self.q_unit
        d_bid, d_ask = self.quote_offsets(sigma_t, q)
        want = {
            1: min(_floor(fair - d_bid * self.tick, self.tick), ba - self.tick),
            -1: max(_ceil(fair + d_ask * self.tick, self.tick), bb + self.tick),
        }
        blocked = {1: pos >= self.max_pos - 1e-12, -1: pos <= -self.max_pos + 1e-12}
        why_base = {"sigma_ticks": sigma_t, "q": q, "d_bid_ticks": d_bid, "d_ask_ticks": d_ask}
        live = ctx.open_orders()
        for side in (1, -1):
            name = "bid" if side > 0 else "ask"
            mine = [o for o in live if o.side == side]
            if blocked[side]:
                ctx.hold(f"max_position_no_{name}", position=pos, max_pos=self.max_pos)
                for o in mine:
                    if o.state in ("LIVE", "PARTIALLY_FILLED"):
                        ctx.cancel(o.coid, {"code": f"cancel_{name}_max_position", "position": pos})
                continue
            if mine:
                o = mine[0]
                if o.state not in ("LIVE", "PARTIALLY_FILLED"):
                    ctx.hold(f"awaiting_{name}_state", state=o.state)
                    continue
                drift = abs(o.px - want[side]) / self.tick
                if drift >= self.requote or t - o.submit_ts > self.max_age:
                    ctx.cancel(o.coid, {"code": f"requote_{name}", "old_px": o.px, "new_px": want[side],
                                        "drift_ticks": drift, **why_base})
                else:
                    ctx.hold(f"{name}_quote_in_place", px=o.px, drift_ticks=drift)
                continue
            qty = min(self.q_unit, self.max_pos - abs(pos) if (pos * side) >= 0 else self.q_unit)
            qty = math.floor(qty / self.lot + 1e-9) * self.lot
            if qty < self.lot - 1e-12:
                ctx.hold(f"qty_below_lot_{name}")
                continue
            ctx.place(side, want[side], qty, "GTX", f"glft_{name}",
                      {"code": f"quote_{name}", "fair": fair, **why_base})

    def _pull(self, ctx: Context, code: str) -> None:
        for o in ctx.open_orders():
            if o.state in ("LIVE", "PARTIALLY_FILLED"):
                ctx.cancel(o.coid, {"code": "pull_" + code})


class ImbalanceStrategy(Strategy):
    strategy_id = "obi"
    tags = (FIXTURE_TAG,)

    def __init__(self, threshold: float = 0.3, depth: int = 5, qty: float = 0.002, tick: float = 0.1,
                 mode: str = "maker", hold_ns: int = 2 * 10**9, max_pos: float = 0.01):
        self.th, self.depth, self.qty, self.tick = threshold, depth, qty, tick
        self.mode, self.hold_ns, self.max_pos = mode, hold_ns, max_pos
        self._entry_ts: int | None = None

    def params(self) -> dict:
        return {"threshold": self.th, "depth": self.depth, "qty": self.qty, "mode": self.mode,
                "hold_ns": self.hold_ns, "max_pos": self.max_pos}

    def signal(self, ctx: Context) -> float:
        t = ctx.view.top(self.depth)
        qb, qa = sum(q for _, q in t["bids"]), sum(q for _, q in t["asks"])
        return (qb - qa) / (qb + qa) if (qb + qa) > 0 else 0.0

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        if self._entry_ts is None and abs(ctx.position) > 1e-12:
            self._entry_ts = ctx.t
        elif abs(ctx.position) < 1e-12:
            self._entry_ts = None

    def on_timer(self, ctx: Context, t: int) -> None:
        v = ctx.view
        if math.isnan(v.mid()):
            ctx.hold("no_book")
            return
        sig = self.signal(ctx)
        pos = ctx.position
        live = ctx.open_orders()
        if self.mode == "taker":
            if live:
                ctx.hold("awaiting_order", n=len(live))
                return
            if abs(pos) > 1e-12:
                if self._entry_ts is not None and t - self._entry_ts >= self.hold_ns:
                    side = -1 if pos > 0 else 1
                    px = v.ask() + 10 * self.tick if side > 0 else v.bid() - 10 * self.tick
                    ctx.place(side, px, abs(pos), "IOC", "obi_exit", {"code": "exit_time_stop", "signal": sig})
                else:
                    ctx.hold("holding_position", signal=sig)
                return
            if abs(sig) < self.th:
                ctx.hold("no_signal", signal=sig, threshold=self.th)
                return
            side = 1 if sig > 0 else -1
            px = v.ask() + 10 * self.tick if side > 0 else v.bid() - 10 * self.tick
            ctx.place(side, px, self.qty, "IOC", "obi_entry", {"code": "entry_imbalance", "signal": sig})
            return
        # maker mode
        want = 1 if sig > self.th else (-1 if sig < -self.th else 0)
        for o in live:
            if o.state in ("LIVE", "PARTIALLY_FILLED") and o.side != want:
                ctx.cancel(o.coid, {"code": "signal_flipped", "signal": sig})
        if want == 0:
            ctx.hold("no_signal", signal=sig, threshold=self.th)
            return
        if abs(pos + want * self.qty) > self.max_pos + 1e-12:
            ctx.hold("max_position", position=pos)
            return
        if any(o.side == want for o in live):
            ctx.hold("quote_in_place", signal=sig)
            return
        px = v.bid() if want > 0 else v.ask()
        ctx.place(want, px, self.qty, "GTX", "obi_quote", {"code": "quote_on_imbalance", "signal": sig})


class PlantedEdgeStrategy(ImbalanceStrategy):
    """Control CO-2: taker imbalance rule that must PASS on synthetic data whose edge is planted by construction."""
    strategy_id = "planted_edge"
    tags = (FIXTURE_TAG, "control_planted_edge")

    def __init__(self, **kw):
        kw.setdefault("mode", "taker")
        super().__init__(**kw)
