"""Phase 3 acceptance tests: MO-1..4 (spec §7), exact-input form with hand-computed expectations."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hft.analytics.markout import (BookSeries, MarkoutStore, attribute, markouts, strategy_stats,
                                   weighted_mid_fair)
from hft.core import events as E
from hft.core.accounting import FeeModel, Fill, Ledger

S, MS = 10**9, 10**6
EXL = E.EXCH_EVENT | E.LOCAL_EVENT
B, A = E.BUY_EVENT, E.SELL_EVENT


def tape(moves, qty=1.0):
    """moves: [(ts, bid, ask)] -> depth events moving the single-level book to (bid, ask) at ts."""
    rows, cur = [], (None, None)
    for ts, bid, ask in moves:
        for side, old, new in ((B, cur[0], bid), (A, cur[1], ask)):
            if old == new:
                continue
            if old is not None:
                rows.append((E.DEPTH_EVENT | side | EXL, ts, ts + MS, old, 0.0))
            rows.append((E.DEPTH_EVENT | side | EXL, ts, ts + MS, new, qty))
        cur = (bid, ask)
    return E.make(rows)


def fill(fid, ts, side, px, qty=1.0, maker=True, fee=0.0, strat="mm"):
    return Fill(fid, fid, ts, side, px, qty, maker, fee, strategy_id=strat)


MOVES = [(1 * S, 100.00, 100.10),      # mid 100.05
         (10 * S + 100 * MS, 99.90, 100.00),    # mid  99.95
         (11 * S, 99.70, 99.80),        # mid  99.75
         (15 * S, 99.40, 99.50),        # mid  99.45
         (40 * S, 100.40, 100.50),      # mid 100.45
         (310 * S, 101.00, 101.10)]     # mid 101.05


# ------------------------------------------------------------------ MO-1 hand-computed markouts
def test_mo1_markouts_match_hand_computation_at_every_horizon():
    ser = BookSeries(tape(MOVES))
    buy = fill(1, 10 * S, +1, 100.00)               # maker buy at 100.00, mid at fill 100.05
    sell = fill(2, 10 * S, -1, 100.10)              # maker sell at 100.10
    mb, ms_ = markouts([buy, sell], ser)
    assert mb["fair_at_fill"] == pytest.approx(100.05)
    assert mb["spread_capture"] == pytest.approx(0.05)
    exp_mid = {"100ms": 99.95, "1s": 99.75, "5s": 99.45, "30s": 100.45, "5m": 101.05}
    for h, m in exp_mid.items():
        assert mb[f"mo_{h}"] == pytest.approx(m - 100.00, abs=1e-9), h
        assert ms_[f"mo_{h}"] == pytest.approx(-(m - 100.10), abs=1e-9), h
    assert mb["mo_1s_bps"] == pytest.approx(1e4 * (-0.25) / 100.00)
    assert ms_["spread_capture"] == pytest.approx(0.05)


def test_mo1_no_lookahead_and_missing_horizon_is_nan_not_zero():
    ser = BookSeries(tape(MOVES))
    # fair value at t must not see the move that happens just after t
    assert ser.fair(10 * S + 100 * MS - 1) == pytest.approx(100.05)
    assert ser.fair(10 * S + 100 * MS) == pytest.approx(99.95)
    late = fill(3, 300 * S, +1, 101.0)
    (m,) = markouts([late], ser)
    assert math.isnan(m["mo_5m"]) and not math.isnan(m["mo_1s"])


def test_mo1_alternative_fair_value_provider_is_explicit():
    ser = BookSeries(tape(MOVES, qty=1.0))
    assert ser.fair(1 * S, weighted_mid_fair) == pytest.approx(100.05)   # equal sizes -> equals mid


# ------------------------------------------------------------------ MO-2 attribution sums to net PnL
def test_mo2_attribution_sums_to_realized_net_with_maker_rebate_sim2_e():
    fee = FeeModel("value", -5.0, 7.0, 0.0)
    moves = [(1 * S, 9999.0, 10001.0), (20 * S, 9999.5, 10001.5), (40 * S, 10009.0, 10011.0)]
    ser = BookSeries(tape(moves))
    f1 = fill(1, 10 * S, +1, 10000.0, 1.0, True, fee.fee(10000.0, 1.0, True))        # fee = -5.0 (rebate)
    f2 = fill(2, 30 * S, -1, 10010.0, 1.0, False, fee.fee(10010.0, 1.0, False))      # fee = +7.007
    assert f1.fee == pytest.approx(-5.0) and f2.fee == pytest.approx(7.007)
    led = Ledger(20000.0)
    led.apply(f1)
    led.apply(f2)
    assert led.position == 0.0
    assert led.realized_net == pytest.approx(7.993, abs=1e-12)
    mark = ser.fair(40 * S)
    for horizon in ("100ms", "1s", "5s", "30s", "5m"):
        a = attribute([f1, f2], ser, mark, horizon)
        parts = a["spread_capture"] + a["adverse_selection"] + a["inventory_drift"] + a["fees"] + a["funding"]
        assert parts == pytest.approx(a["total"], abs=1e-9)
        assert a["total"] == pytest.approx(led.realized_net, abs=1e-9), horizon     # flat => equals realized net
        assert a["fees"] == pytest.approx(5.0 - 7.007, abs=1e-12)                   # rebate is a positive contribution
    assert a["total"] == pytest.approx(led.equity(mark) - 20000.0, abs=1e-9)


def test_mo2_attribution_with_open_position_and_funding_matches_ledger_equity():
    ser = BookSeries(tape(MOVES))
    f1 = fill(1, 10 * S, +1, 100.00, 2.0, True, -0.02)
    led = Ledger(1000.0)
    led.apply(f1)
    led.apply_funding(-0.3)
    mark = ser.fair(40 * S)
    a = attribute([f1], ser, mark, "5s", funding=-0.3)
    assert a["total"] == pytest.approx(led.equity(mark) - 1000.0, abs=1e-9)
    assert led.check_invariant(mark) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ MO-3 random walk vs picked-off
def _random_walk(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    mids = 100.0 + 0.1 * np.cumsum(rng.choice([-1.0, 1.0], size=n))
    moves = [((i + 1) * S, round(m - 0.05, 6), round(m + 0.05, 6)) for i, m in enumerate(mids)]
    return mids, moves, rng


def _adverse(recs):
    return np.array([r["mo_1s"] - r["spread_capture"] for r in recs])


def test_mo3_spread_earner_on_random_walk_has_zero_adverse_component():
    mids, moves, rng = _random_walk()
    ser = BookSeries(tape(moves))
    fills = []
    for k, i in enumerate(rng.choice(np.arange(5, 1900), size=600, replace=False)):
        side = int(rng.choice([-1, 1]))
        t = (int(i) + 1) * S
        fills.append(fill(k, t, side, ser.fair(t) - side * 0.05))
    recs = markouts(fills, ser)
    adv = _adverse(recs)
    se = adv.std(ddof=1) / math.sqrt(len(adv))
    assert abs(adv.mean()) < 4 * se
    assert all(r["spread_capture"] == pytest.approx(0.05, abs=1e-9) for r in recs)


def test_mo3_systematically_picked_off_strategy_has_negative_markout():
    mids, moves, rng = _random_walk()
    ser = BookSeries(tape(moves))
    fills, k = [], 0
    for i in range(5, 1900):
        t = (i + 1) * S
        move = mids[i + 1] - mids[i]          # next-second move; the adversary fills us just before it hurts
        side = +1 if move < 0 else -1         # we buy right before a fall / sell right before a rise
        fills.append(fill(k, t, side, ser.fair(t) - side * 0.05))
        k += 1
    recs = markouts(fills, ser)
    adv = _adverse(recs)
    assert adv.mean() < -0.09
    assert np.mean([r["mo_1s"] for r in recs]) < 0 < recs[0]["spread_capture"]    # half-spread cannot cover it
    st = strategy_stats([], fills, recs)
    assert st["adverse_fill_rate"] == pytest.approx(1.0)


# ------------------------------------------------------------------ MO-4 persistence & retrieval
def test_mo4_markouts_persist_and_retrieve_per_strategy_and_regime(tmp_path):
    ser = BookSeries(tape(MOVES))
    recs = markouts([fill(1, 10 * S, +1, 100.0, strat="mmA"), fill(2, 10 * S, -1, 100.1, strat="mmA"),
                     fill(3, 300 * S, +1, 101.0, strat="mmB")], ser)
    store = MarkoutStore(tmp_path / "mo.sqlite")
    assert store.add("run1", recs, regime_of=lambda ts: "calm" if ts < 100 * S else "volatile") == 3
    store.close()
    store = MarkoutStore(tmp_path / "mo.sqlite")                    # reopen: persisted
    a = store.query(strategy_id="mmA")
    assert [r["fill_id"] for r in a] == [1, 2] and a[0]["regime"] == "calm"
    assert a[0]["mo_1s"] == pytest.approx(-0.25) and a[1]["mo_1s"] == pytest.approx(-(99.75 - 100.1))
    v = store.query(regime="volatile")
    assert len(v) == 1 and v[0]["strategy_id"] == "mmB" and math.isnan(v[0]["mo_5m"])
    assert store.summary(strategy_id="mmA", regime="calm")["fills"] == 2
    assert store.query(run_id="other") == []


# ------------------------------------------------------------------ per-strategy stats
def test_strategy_stats_fill_rejection_adverse_latency():
    ser = BookSeries(tape(MOVES))
    fills = [fill(1, 10 * S, +1, 100.0), fill(2, 10 * S, -1, 100.1)]
    recs = markouts(fills, ser)
    orders = [{"oid": 1, "exec_qty": 1.0, "status": "FILLED", "submit_ts": 10 * S - 5 * MS},
              {"oid": 2, "exec_qty": 1.0, "status": "FILLED", "submit_ts": 10 * S - 15 * MS},
              {"oid": 3, "exec_qty": 0.0, "status": "REJECTED", "submit_ts": 0},
              {"oid": 4, "exec_qty": 0.0, "status": "CANCELED", "submit_ts": 0}]
    st = strategy_stats(orders, fills, recs, "1s")
    assert st["fill_rate"] == 0.5 and st["rejection_rate"] == 0.25
    assert st["adverse_fill_rate"] == pytest.approx(0.5)            # buy -0.25 adverse, sell +0.35 not
    assert st["avg_latency_ns"] == pytest.approx(10 * MS)
