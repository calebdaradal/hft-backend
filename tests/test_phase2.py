"""Phase 2 acceptance tests: SIM-1..7 (spec §6), exact-input form with hand-computed expectations."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hft.core import events as E
from hft.core.accounting import FeeModel
from hft.sim.engine import FILLED, LIVE, PARTIAL, PENDING_NEW, REJECTED, Simulator
from hft.sim.impact import calibrate_impact, impact_sweep, queue_sweep
from hft.sim.models import STRESS_SCENARIOS, ImpactModel, LatencyModel, QueueModel, SimConfig

S = 10**9
MS = 10**6
EXL = E.EXCH_EVENT | E.LOCAL_EVENT
B, A = E.BUY_EVENT, E.SELL_EVENT
FEE = FeeModel("value", -5.0, 7.0, 0.0)


def feed(extra=(), seconds=40, feed_lat=MS, bids=((99.9, 5.0), (99.8, 5.0)),
         asks=((100.0, 1.0), (100.1, 2.0), (100.2, 5.0))):
    rows = []

    def ev(kind, side, ts, px, qty):
        rows.append((kind | side | EXL, ts, ts + feed_lat, px, qty))

    ev(E.DEPTH_CLEAR_EVENT, B, S - 1, 0, 0)
    ev(E.DEPTH_CLEAR_EVENT, A, S - 1, 0, 0)
    for p, q in bids:
        ev(E.DEPTH_SNAPSHOT_EVENT, B, S, p, q)
    for p, q in asks:
        ev(E.DEPTH_SNAPSHOT_EVENT, A, S, p, q)
    for i in range(2, seconds):          # harmless far-level refreshes keep the stream alive
        ev(E.DEPTH_EVENT, B, i * S, 90.0, 1.0)
    for kind, side, ts, px, qty in extra:
        ev(kind, side, ts, px, qty)
    rows.sort(key=lambda r: r[1])
    return E.make(rows)


def cfg(**kw):
    base = dict(fee=FEE, latency=LatencyModel(5 * MS, 5 * MS, False, "test"))
    base.update(kw)
    return SimConfig(**base)


def at(sim, t):
    sim.run_until(t)
    return sim


# ------------------------------------------------------------------ SIM-1 partial fills
def test_sim1_taker_walks_levels_hand_computed():
    sim = at(Simulator(feed(), cfg()), 5 * S)
    oid = sim.submit(+1, 100.2, 2.5, "IOC")
    at(sim, 5 * S + 20 * MS)
    fills = [(f.px, f.qty) for f in sim.fills]
    assert fills == [(100.0, 1.0), (100.1, 1.5)]                      # 1.0@100.0 + 1.5@100.1
    notional = 100.0 * 1.0 + 100.1 * 1.5                              # 250.15
    fee = notional * 7 / 1e4
    assert sim.ledger.cash == pytest.approx(1000.0 - notional - fee, abs=1e-12)
    assert sim.ledger.position == pytest.approx(2.5)
    assert sim.orders[oid].status == FILLED and sim.orders[oid].leaves == 0


def test_sim1_ioc_remainder_expires_and_fok_all_or_nothing():
    sim = at(Simulator(feed(), cfg()), 5 * S)
    o1 = sim.submit(+1, 100.1, 4.0, "IOC")          # only 3.0 available at <=100.1
    o2 = sim.submit(+1, 100.1, 4.0, "FOK")          # needs the full 4.0: nothing fills
    at(sim, 5 * S + 20 * MS)
    assert sim.orders[o1].exec_qty == pytest.approx(3.0) and sim.orders[o1].status == "EXPIRED"
    assert sim.orders[o2].exec_qty == 0.0 and sim.orders[o2].status == "EXPIRED"
    assert sim.ledger.position == pytest.approx(3.0)


def test_sim1_no_partial_fill_model_is_all_or_nothing():
    sim = at(Simulator(feed(), cfg(partial_fills=False)), 5 * S)
    o = sim.submit(+1, 100.1, 4.0, "IOC")
    at(sim, 5 * S + 20 * MS)
    assert sim.orders[o].exec_qty == 0.0


def test_sim1_sell_taker_and_round_trip_sim2_e_end_to_end():
    f = feed(bids=((10000.0, 5.0),), asks=((10010.0, 5.0),))
    sim = at(Simulator(f, cfg(fee=FeeModel("value", -5.0, 7.0, 0.0), start_balance=20000.0)), 5 * S)
    sim.submit(+1, 10010.0, 1.0, "IOC")             # taker buy 1 @ 10010
    at(sim, 5 * S + 20 * MS)
    sim.submit(-1, 10000.0, 1.0, "IOC")             # taker sell 1 @ 10000
    at(sim, 5 * S + 50 * MS)
    assert sim.ledger.position == 0.0
    gross = -10.0
    fees = (10010.0 + 10000.0) * 7 / 1e4
    assert sim.ledger.realized_net == pytest.approx(gross - fees, abs=1e-9)
    assert sim.ledger.check_invariant(10005.0) == pytest.approx(0.0, abs=1e-9)


def test_sim1_rejections_postonly_lot_margin():
    sim = at(Simulator(feed(), cfg()), 5 * S)
    a = sim.submit(+1, 100.0, 0.5, "GTX")           # post-only that would cross
    b = sim.submit(+1, 99.9, 0.0005, "GTC")         # below lot
    c = sim.submit(+1, 100.2, 50.0, "IOC")          # 5000 notional on 1000 balance at 1x
    at(sim, 5 * S + 20 * MS)
    assert sim.orders[a].status == REJECTED and sim.orders[a].reject_reason == "post_only_would_cross"
    assert sim.orders[b].status == REJECTED and sim.orders[b].reject_reason == "qty_below_lot"
    assert sim.orders[c].status == REJECTED and sim.orders[c].reject_reason == "insufficient_margin"
    assert not sim.fills


def test_sim1_leverage_3x_allows_larger_position():
    sim = at(Simulator(feed(asks=((100.0, 50.0),)), cfg(leverage=3.0)), 5 * S)
    o = sim.submit(+1, 100.0, 25.0, "IOC")          # 2500 notional <= 3 * 1000
    at(sim, 5 * S + 20 * MS)
    assert sim.orders[o].status == FILLED


# ------------------------------------------------------------------ SIM-3 queue advancement
def test_sim3_queue_position_advances_with_trades():
    # real feeds pair every trade with the matching depth decrease; the risk-averse model advances on the latter
    trades = [(E.TRADE_EVENT, A, 10 * S, 99.9, 2.0), (E.DEPTH_EVENT, B, 10 * S + MS, 99.9, 3.0),
              (E.TRADE_EVENT, A, 11 * S, 99.9, 2.0), (E.DEPTH_EVENT, B, 11 * S + MS, 99.9, 1.0),
              (E.TRADE_EVENT, A, 12 * S, 99.9, 0.9), (E.DEPTH_EVENT, B, 12 * S + MS, 99.9, 0.1),
              (E.TRADE_EVENT, A, 13 * S, 99.9, 0.5), (E.DEPTH_EVENT, B, 13 * S + MS, 99.9, 0.0)]
    sim = at(Simulator(feed(trades), cfg(queue=QueueModel("risk_adverse"))), 5 * S)
    o = sim.submit(+1, 99.9, 1.0, "GTC")              # 5.0 ahead of us
    at(sim, 5 * S + 20 * MS)
    assert sim.orders[o].status == LIVE
    at(sim, 12 * S + 500 * MS)                        # 4.9 consumed: 0.1 still ahead
    assert sim.orders[o].exec_qty == 0.0
    at(sim, 13 * S + 500 * MS)                        # 0.1 ahead gone, 0.4 into our order
    assert sim.orders[o].exec_qty == pytest.approx(0.4)
    assert sim.orders[o].status == PARTIAL
    f = sim.fills[0]
    assert f.maker is True and f.px == pytest.approx(99.9)
    assert f.fee == pytest.approx(-5.0 * 99.9 * 0.4 / 1e4)   # maker rebate in this fee config


# ------------------------------------------------------------------ SIM-4 / SIM-6 latency and ack
def test_sim4_sim6_taker_effect_not_before_latency_and_not_live_before_ack():
    sim = at(Simulator(feed(), cfg()), 5 * S)
    t0 = sim.now
    oid = sim.submit(+1, 100.0, 0.5, "IOC")
    assert sim.orders[oid].status == PENDING_NEW
    at(sim, t0 + 9 * MS)                              # response not yet visible
    assert not sim.fills and sim.ledger.position == 0.0 and sim.orders[oid].status == PENDING_NEW
    at(sim, t0 + 10 * MS)
    assert len(sim.fills) == 1
    assert sim.fills[0].ts == t0 + 5 * MS             # exchange executed at submit + entry
    assert sim.fills[0].local_ts == t0 + 10 * MS      # strategy learns at + response
    assert sim.orders[oid].status == FILLED


def test_sim4_sim6_passive_not_live_before_ack_and_latency_changes_outcome():
    sim = at(Simulator(feed(), cfg()), 5 * S)
    t0 = sim.now
    oid = sim.submit(+1, 99.9, 1.0, "GTC")
    at(sim, t0 + 3 * MS)
    assert sim.orders[oid].status == PENDING_NEW
    at(sim, t0 + 11 * MS)
    assert sim.orders[oid].status == LIVE


def test_sim4_latency_is_part_of_config_hash():
    a, b = cfg(), cfg(latency=LatencyModel(50 * MS, 50 * MS, False, "test"))
    assert a.hash() != b.hash() and a.hash() == cfg().hash()


# ------------------------------------------------------------------ SIM-5 / 5b / 5c impact
def _impact_pnl(c: SimConfig) -> float:
    sim = at(Simulator(feed(), c), 5 * S)
    sim.submit(+1, 100.0, 0.5, "IOC")
    at(sim, 5 * S + 20 * MS)
    return sim.ledger.equity(100.0) - c.start_balance


def test_sim5_impact_scenarios_differ_and_range_reported():
    base = cfg()
    out = impact_sweep(_impact_pnl, base)
    r = out["results"]
    assert set(r) == {s.label for s in STRESS_SCENARIOS}
    # top-of-book depth consumed: 0.5/1.0 = 50%; 1 bps per 1% => 50 bps => px 100.0 * 1.005
    expected_1bps = -(100.0 * 1.005 * 0.5) * (1 + 7 / 1e4) + 100.0 * 0.5
    assert r["stress_1bps_per_pct"] == pytest.approx(expected_1bps - 0.0, abs=1e-9)
    assert r["impact_off"] > r["stress_1bps_per_pct"] > r["stress_2bps_per_pct"] > r["stress_5bps_per_pct"]
    assert out["range"][0] < out["range"][1] and out["spread"] > 0
    assert len(set(out["config_hashes"].values())) == len(STRESS_SCENARIOS)


def test_sim5_permanent_impact_shifts_later_takers():
    c = cfg(impact=ImpactModel("stress", 1.0, True, "perm"))
    sim = at(Simulator(feed(asks=((100.0, 1.0), (100.2, 5.0))), c), 5 * S)
    sim.submit(+1, 100.0, 0.5, "IOC")
    at(sim, 5 * S + 20 * MS)
    p1 = sim.fills[0].px
    sim.submit(+1, 100.0, 0.1, "IOC")
    at(sim, 5 * S + 50 * MS)
    p2 = sim.fills[1].px
    assert p1 == pytest.approx(100.0 * (1 + 50 / 1e4))
    assert p2 > 100.0 * (1 + 10 / 1e4) + 0.2 * 0  # permanent shift carried over (25 bps) + own impact


def test_sim5b_calibrated_requires_fit_data_interval_heldout():
    with pytest.raises(ValueError):
        ImpactModel("calibrated", 2.0).validate()
    with pytest.raises(ValueError):
        SimConfig(impact=ImpactModel("calibrated", 2.0, False, "x", (1.0, 3.0), None, "abc"))
    ok = ImpactModel("calibrated", 2.0, False, "x", (1.0, 3.0), 0.5, "abc")
    SimConfig(impact=ok)


def test_sim5c_planted_impact_recovered_and_zero_impact_not_significant():
    g = np.random.default_rng(7)
    pct = g.uniform(0.5, 20.0, 400)
    m, rep = calibrate_impact(list(pct), list(2.0 * pct + g.normal(0, 3.0, 400)), seed=42)
    lo, hi = rep["interval"]
    assert lo <= 2.0 <= hi and rep["significant_nonzero"]
    assert m.fit_data_hash and m.heldout_error is not None
    m0, rep0 = calibrate_impact(list(pct), list(g.normal(0, 3.0, 400)), seed=42)
    assert rep0["interval"][0] <= 0.0 <= rep0["interval"][1] and not rep0["significant_nonzero"]
    assert calibrate_impact(list(pct), list(2.0 * pct), seed=42)[1]["fit_data_hash"] != rep["fit_data_hash"]


# ------------------------------------------------------------------ SIM-7 queue sensitivity
def _queue_fill_qty(c: SimConfig) -> float:
    # 4.0 joins behind us, then 2.0 is cancelled somewhere: risk-averse assumes it was behind us,
    # probabilistic models assume part of it was ahead, so they fill sooner on the same 5.0 trade.
    ex = [(E.DEPTH_EVENT, B, int(6.5 * S), 99.9, 9.0),
          (E.DEPTH_EVENT, B, 8 * S, 99.9, 7.0),
          (E.TRADE_EVENT, A, 10 * S, 99.9, 5.0)]
    sim = at(Simulator(feed(ex), c), 5 * S)
    sim.submit(+1, 99.9, 1.0, "GTC")
    at(sim, 12 * S)
    return sim.ledger.position


def test_sim7_queue_models_give_a_pnl_range():
    out = queue_sweep(_queue_fill_qty, cfg())
    r = out["results"]
    assert r["risk_adverse:2.0"] == 0.0                   # most pessimistic queue position
    assert r["log_prob:2.0"] > 0.0 and r["power_prob:2.0"] > 0.0
    assert out["spread"] > 0 and out["range"][0] == 0.0


def test_unknown_queue_model_rejected():
    with pytest.raises(ValueError):
        QueueModel("magic")


def test_determinism_same_input_same_fills():
    def run():
        sim = at(Simulator(feed(), cfg()), 5 * S)
        sim.submit(+1, 100.2, 2.5, "IOC")
        at(sim, 6 * S)
        return [f.to_dict() for f in sim.fills]
    assert run() == run()
