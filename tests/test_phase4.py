"""Phase 4 acceptance tests: OM-1..5, RC-1..10, FT-1..5 (spec §8, §15) and ST-1..4 (spec §9)."""
from __future__ import annotations

import pytest

from hft.broker.sim import SimBroker
from hft.core import events as E
from hft.core.accounting import FeeModel
from hft.oms.oms import (CANCELED, FILLED, LIVE, PARTIAL, PENDING_CANCEL, PENDING_NEW, REJECTED, UNKNOWN, OMS,
                         OMSConfig)
from hft.sim.faults import FaultInjector, MockVenue
from hft.sim.models import LatencyModel, SimConfig
from hft.sim.runner import run_strategy
from hft.strategy.base import LookAheadError, MarketView, Strategy, StrategyRunner
from hft.strategy.fixtures import FIXTURE_TAG, GLFTStrategy, NullStrategy

S = 10**9
MS = 10**6
EXL = E.EXCH_EVENT | E.LOCAL_EVENT
B, A = E.BUY_EVENT, E.SELL_EVENT
FEE = FeeModel("value", -5.0, 7.0, 0.0)
QTY = 1.0


# ------------------------------------------------------------------------------------------------ OMS helpers
def mk(fate="live", inj=False, seed=0, **cfgkw):
    v = MockVenue("V", fate=fate, start_ts=1 * S)
    iv = FaultInjector(v, seed) if inj else v
    oms = OMS(iv, run_id="r", cfg=OMSConfig(**cfgkw) if cfgkw else None)
    return v, iv, oms


def expire_ack(v, oms):
    v.advance(6 * S)           # > ack_timeout (5 s)
    oms.pump()


def jtypes(oms):
    return [r["t"] for r in oms.journal.records()]


def outcomes(oms):
    return [r["evidence"].get("outcomes", {}) for r in oms.journal.records() if r["t"] == "release"]


# ------------------------------------------------------------------------------------------------ OM-1..5
def test_om1_partial_then_cancel_race_reconciles_to_venue_final_state():
    v, iv, oms = mk()
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    assert oms.orders[c].state == LIVE
    v.fill(c, 0.4)                          # venue fills part ...
    assert oms.cancel(c)                    # ... while the OMS requests cancel of the remainder
    oms.pump()
    o = oms.orders[c]
    assert o.state == CANCELED and o.filled == pytest.approx(0.4)
    assert oms.position() == pytest.approx(v.position) == pytest.approx(0.4)
    assert v.truth[c]["status"] == "CANCELED"


def test_om1_out_of_order_ack_after_fill():
    v, iv, oms = mk("partial", inj=True)
    iv.delay("ack", polls=1)
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()                              # fill arrives first (PENDING_NEW -> PARTIAL)
    assert oms.orders[c].state == PARTIAL
    oms.pump()                              # delayed ack: state must not regress
    assert oms.orders[c].state == PARTIAL and oms.orders[c].xid == v.truth[c]["xid"]
    assert oms.orders[c].filled == pytest.approx(0.5) and not oms.frozen


def test_om2_lost_ack_goes_unknown_runs_protocol_no_cancel_no_duplicate():
    v, iv, oms = mk(inj=True)
    iv.drop("ack")
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    assert oms.orders[c].state == PENDING_NEW            # nothing proves anything yet
    expire_ack(v, oms)
    assert "freeze" in jtypes(oms) and "release" in jtypes(oms)
    states = [r["state"] for r in oms.journal.records() if r["t"] == "order" and r["coid"] == c]
    assert UNKNOWN in states                              # it really went through UNKNOWN
    assert v.cancels == [] and len(v.sent) == 1 and v.duplicates == []


def test_om3_cancel_after_fill_creates_no_phantom_order():
    v, iv, oms = mk()
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    v.fill(c, QTY)
    oms.cancel(c)                                         # venue answers cancel_rejected(filled)
    oms.pump()
    assert oms.orders[c].state == FILLED
    assert [o for o in oms.open_orders()] == []
    assert oms.position() == pytest.approx(QTY)


def test_om3_cancel_reject_with_lost_fill_resolves_via_protocol():
    v, iv, oms = mk(inj=True)
    iv.drop("fill")
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    v.fill(c, QTY)
    oms.cancel(c)
    oms.pump()                                            # cancel_rejected(filled) -> UNKNOWN -> §8.3
    assert oms.orders[c].state == FILLED and oms.position() == pytest.approx(v.position)
    assert not oms.frozen and not oms.halted


def test_om4_duplicate_fill_reports_are_idempotent():
    v, iv, oms = mk("fill", inj=True)
    iv.duplicate("fill")
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    assert oms.orders[c].state == FILLED
    assert oms.position() == pytest.approx(QTY) and oms.dup_fills == 1
    assert oms.orders[c].filled == pytest.approx(QTY)


def test_om5_reconnect_reconciles_position_and_open_orders():
    v, iv, oms = mk(inj=True)
    c1 = oms.submit("s", +1, 100.0, QTY)
    c2 = oms.submit("s", +1, 99.0, QTY)
    oms.pump()
    iv.inject({"type": "disconnect", "ts": v.now()})
    oms.pump()
    assert oms.frozen and oms.orders[c1].state == UNKNOWN and oms.orders[c2].state == UNKNOWN
    v.fill(c1, QTY)                                       # happened while we were blind
    v.advance(1 * S)
    iv.inject({"type": "reconnect", "ts": v.now()})
    oms.pump()
    assert oms.orders[c1].state == FILLED and oms.orders[c2].state == LIVE
    assert oms.position() == pytest.approx(v.position) and not oms.frozen


# ------------------------------------------------------------------------------------------------ RC-1..10
def test_rc1_lost_ack_order_live():
    v, iv, oms = mk("live", inj=True)
    iv.drop("ack")
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    o = oms.orders[c]
    assert o.state == LIVE and o.xid == v.truth[c]["xid"]
    assert len(v.sent) == 1 and v.cancels == []
    assert outcomes(oms)[-1][c] == "matched_live"
    assert oms.cancel(c) and v.cancels == [c]             # any cancel targets it by id


def test_rc2_lost_ack_order_filled():
    v, iv, oms = mk("fill", inj=True)
    iv.drop("ack").drop("fill")
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.orders[c].state == FILLED
    assert oms.position() == pytest.approx(v.position) == pytest.approx(QTY)
    assert v.cancels == [] and len(v.sent) == 1
    assert outcomes(oms)[-1][c] == "matched_filled"


def test_rc3_lost_ack_partial_and_live():
    v, iv, oms = mk("partial", inj=True)
    iv.drop("ack").drop("fill")
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    o = oms.orders[c]
    assert o.state == PARTIAL and o.filled == pytest.approx(0.5) and o.leaves == pytest.approx(0.5)
    assert oms.position() == pytest.approx(0.5) and v.cancels == []


def test_rc4_lost_ack_rejected():
    v, iv, oms = mk("reject", inj=True)
    iv.drop("rejected")
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.orders[c].state == REJECTED and oms.position() == 0.0
    assert outcomes(oms)[-1][c] == "matched_rejected"


def test_rc4_never_received_is_missing_only_after_lookback():
    v, iv, oms = mk("never")
    c = oms.submit("s", +1, 100.0, QTY)
    t_submit = oms.orders[c].submit_ts
    expire_ack(v, oms)
    o = oms.orders[c]
    assert o.state == REJECTED and o.reason == "reconciled" or o.reason == "missing_at_venue"
    rec = [r for r in oms.journal.records() if r["t"] == "order" and r["coid"] == c and r["reason"] == "missing_at_venue"]
    assert rec and rec[0]["ts"] - t_submit >= oms.cfg.lookback_ns       # not before the lookback window
    assert oms.position() == 0.0 and not oms.halted and v.cancels == []


def test_rc5_orphan_at_venue_cancelled_by_id_after_exposure_resolved():
    v, iv, oms = mk()
    orphan = "r-ghost-00000001"
    v.send({"coid": orphan, "side": 1, "px": 99.0, "qty": QTY})     # the OMS has no record of it
    oms.pump()
    assert v.truth[orphan]["status"] == "CANCELED" and v.cancels == [orphan]
    assert oms.orphans and oms.orphans[0]["coid"] == orphan
    assert "orphan_cancel" in jtypes(oms) and not oms.halted
    assert oms.position() == v.position == 0.0


def test_rc5_foreign_order_is_never_touched():
    v, iv, oms = mk()
    v.send({"coid": "someone-else-1", "side": 1, "px": 99.0, "qty": QTY})
    oms.pump()
    assert v.cancels == [] and v.truth["someone-else-1"]["status"] == "NEW"


def test_rc6_nothing_submitted_while_frozen_and_suppression_journaled():
    v, iv, oms = mk(inj=True)
    iv.inject({"type": "disconnect", "ts": v.now()})
    oms.pump()
    n = len(v.sent)
    assert oms.frozen and oms.submit("s", +1, 100.0, QTY) is None
    assert len(v.sent) == n
    assert oms.suppressed[-1]["reason"] == "frozen" and "suppressed" in jtypes(oms)


def test_rc7_query_failure_beyond_retry_bound_halts_and_submits_nothing():
    v, iv, oms = mk(inj=True)
    iv.drop("ack").fail_queries(100)
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.halted and oms.halt_reason == "query_failed"
    n = len(v.sent)
    assert oms.submit("s", +1, 100.0, QTY) is None and len(v.sent) == n
    assert oms.orders[c].state == UNKNOWN                  # never assumed
    oms.operator_reset("test")
    assert not oms.halted


def test_rc7_contradictory_responses_halt():
    v, iv, oms = mk("fill", inj=True)
    iv.drop("ack").drop("fill").corrupt_orders(0.5)
    oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.halted and oms.halt_reason == "contradictory_responses"


def test_rc7_stale_responses_are_discarded_then_recovered():
    v, iv, oms = mk(inj=True)
    iv.drop("ack").stale_queries(3)
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.orders[c].state == LIVE and not oms.halted
    assert any(f[1] == "stale_query" for f in iv.log)


def test_rc8_position_mismatch_not_explained_by_fills_halts():
    v, iv, oms = mk(inj=True)
    iv.position_offset(0.3)
    assert oms.verify_position() is False
    assert oms.halted and oms.halt_reason == "position_discrepancy"
    rec = [r for r in oms.journal.records() if r["t"] == "halt"][0]
    assert rec["evidence"]["venue_position"] == pytest.approx(0.3)


def test_rc9_two_venue_leg_a_ack_lost_no_hedge_until_a_is_known():
    a = MockVenue("A", fate="fill", start_ts=1 * S)
    ia = FaultInjector(a).drop("ack").drop("fill")
    b = MockVenue("B", fate="live", start_ts=1 * S)
    oms = OMS([ia, b], run_id="r")
    ca = oms.submit("arb", +1, 100.0, QTY, venue="A")
    ia.inject({"type": "disconnect", "ts": a.now()})
    oms.pump()
    assert oms.orders[ca].state == UNKNOWN
    assert oms.submit("arb", -1, 100.5, QTY, venue="B", hedge_for=ca) is None      # leg B withheld
    assert b.sent == []
    oms.frozen = False                                                             # even if the freeze were lifted
    assert oms.submit("arb", -1, 100.5, QTY, venue="B", hedge_for=ca) is None
    assert oms.suppressed[-1]["reason"] == "hedge_leg_state_unknown" and b.sent == []
    oms.frozen = True
    a.advance(1 * S)
    ia.inject({"type": "reconnect", "ts": a.now()})
    oms.pump()
    assert oms.orders[ca].state == FILLED and not oms.frozen
    cb = oms.submit("arb", -1, 100.5, oms.orders[ca].filled, venue="B", hedge_for=ca)
    assert cb is not None and len(b.sent) == 1                                     # hedge sized from the proven fill


def _scenario(seed):
    v = MockVenue("V", fate="live", start_ts=1 * S)
    iv = FaultInjector(v, seed).drop("ack", count=100, p=0.5).duplicate("fill", count=100, p=0.5)
    oms = OMS(iv, run_id="r")
    for i in range(12):
        c = oms.submit("s", +1, 100.0 + i, QTY)
        if i % 3 == 0:
            v.fill(c, QTY)
        v.advance(7 * S)
        oms.pump()
    return iv.log, oms.journal.records(), [(c, o.state, o.filled) for c, o in oms.orders.items()]


def test_rc10_protocol_deterministic_under_replay():
    a, b = _scenario(7), _scenario(7)
    assert a[0] == b[0] and len(a[0]) > 0          # same executed fault script
    assert a[1] == b[1]                             # identical journal
    assert a[2] == b[2]
    assert _scenario(8)[0] != a[0]                  # a different seed really changes the faults


# ------------------------------------------------------------------------------------------------ FT-1..5
GROUND_TRUTH = {                                    # fate -> (expected OMS state, expected position)
    "live": (LIVE, 0.0), "fill": (FILLED, QTY), "partial": (PARTIAL, 0.5), "reject": (REJECTED, 0.0),
    "never": (REJECTED, 0.0),
}


@pytest.mark.parametrize("fate", list(GROUND_TRUTH))
@pytest.mark.parametrize("fault", ["drop_all", "drop_ack", "dup_all", "disconnect"])
def test_ft1_ft2_ft4_every_scenario_consistent_or_safely_halted(fate, fault):
    v, iv, oms = mk(fate, inj=True)
    if fault == "drop_all":
        iv.drop("ack").drop("fill").drop("rejected")
    elif fault == "drop_ack":
        iv.drop("ack")
    elif fault == "dup_all":
        iv.duplicate("ack").duplicate("fill").duplicate("rejected")
    c = oms.submit("s", +1, 100.0, QTY)
    if fault == "disconnect":
        iv.inject({"type": "disconnect", "ts": v.now()})
        oms.pump()
        v.advance(1 * S)
        iv.inject({"type": "reconnect", "ts": v.now()})
    expire_ack(v, oms)
    want_state, want_pos = GROUND_TRUTH[fate]
    assert not oms.halted                                    # all of these are recoverable
    assert oms.orders[c].state == want_state
    assert oms.position() == pytest.approx(want_pos) == pytest.approx(v.position)
    assert len(v.sent) == 1 and v.duplicates == []           # never a duplicate order
    assert v.cancels == [] or all(x == c for x in v.cancels)  # a cancel never targets anything unknown


def test_ft2_unresolvable_state_is_halted_not_assumed():
    v, iv, oms = mk(inj=True)
    iv.drop("ack").fail_queries(1000)
    c = oms.submit("s", +1, 100.0, QTY)
    expire_ack(v, oms)
    assert oms.halted and oms.orders[c].state == UNKNOWN and oms.position() == 0.0


def test_ft3_duplicate_fault_injection_is_idempotent():
    v, iv, oms = mk("fill", inj=True)
    iv.duplicate("ack", count=5).duplicate("fill", count=5)
    c = oms.submit("s", +1, 100.0, QTY)
    for _ in range(3):
        oms.pump()
    assert oms.orders[c].state == FILLED and oms.position() == pytest.approx(QTY) and oms.dup_fills >= 1
    jf = [r for r in oms.journal.records() if r["t"] == "fill"]
    assert len(jf) == 1


def test_ft5_multi_venue_no_hedge_before_leg_known():
    test_rc9_two_venue_leg_a_ack_lost_no_hedge_until_a_is_known()


def test_crash_replay_restores_state_and_recovers_in_flight():
    v = MockVenue("V", fate="live", start_ts=1 * S)
    oms = OMS(v, run_id="r")
    c = oms.submit("s", +1, 100.0, QTY)
    oms.pump()
    c_fill = oms.submit("s", +1, 99.0, QTY)
    oms.pump()
    v.fill(c_fill, QTY)
    oms.pump()
    journal = oms.journal
    del oms                                                   # "crash"
    oms2 = OMS(v, journal=journal, run_id="r")
    assert oms2.frozen and oms2.orders[c].state == UNKNOWN       # in-flight -> UNKNOWN on restart
    assert oms2.orders[c_fill].state == FILLED and oms2.position() == pytest.approx(QTY)
    oms2.pump()                                               # §8.3 resolves it from the venue
    assert oms2.orders[c].state == LIVE and not oms2.frozen
    assert oms2.submit("s", +1, 98.0, QTY).endswith("00000003")   # sequence continues, no id reuse


# ------------------------------------------------------------------------------------------------ strategy helpers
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
    for i in range(2, seconds):
        ev(E.DEPTH_EVENT, B, i * S, 90.0, 1.0)
    for kind, side, ts, px, qty in extra:
        ev(kind, side, ts, px, qty)
    rows.sort(key=lambda r: r[1])
    return E.make(rows)


def cfg(**kw):
    base = dict(fee=FEE, latency=LatencyModel(5 * MS, 5 * MS, False, "test"))
    base.update(kw)
    return SimConfig(**base)


def placed(res):
    return [d for d in res.decisions if d["action"] == "place"]


# ------------------------------------------------------------------------------------------------ ST-1..4
def test_st1_future_access_raises():
    v = MarketView(feed(extra=[(E.TRADE_EVENT, B, 10 * S, 100.0, 1.0)]))
    v.advance(5 * S)
    with pytest.raises(LookAheadError):
        v.trades(0, 10 * S)
    with pytest.raises(LookAheadError):
        v.at(10 * S)
    assert len(v.trades(0)["ts"]) == 0                        # the 10 s trade is invisible at t = 5 s
    v.advance(11 * S)
    assert len(v.trades(0)["ts"]) == 1


def test_st1_strategy_reading_future_fails():
    class Cheater(Strategy):
        strategy_id = "cheat"

        def on_timer(self, ctx, t):
            ctx.view.trades(0, t + 1)

    with pytest.raises(LookAheadError):
        run_strategy(feed(), Cheater(), cfg(), t0=2 * S, t1=3 * S)


def test_st1_decisions_invariant_to_future_data():
    base = feed()
    future = feed(extra=[(E.TRADE_EVENT, A, 20 * S, 99.0, 100.0), (E.DEPTH_EVENT, B, 21 * S, 99.9, 500.0)])
    kw = dict(t0=2 * S, t1=15 * S)
    r1 = run_strategy(base, GLFTStrategy(), cfg(), **kw)
    r2 = run_strategy(future, GLFTStrategy(), cfg(), **kw)
    assert r1.decisions == r2.decisions and len(r1.decisions) > 5


def test_st2_fair_value_provider_changes_results_and_is_recorded():
    heavy = feed(bids=((99.9, 50.0), (99.8, 50.0)))
    kw = dict(t0=2 * S, t1=4 * S)
    r_mid = run_strategy(heavy, GLFTStrategy(), cfg(), fair="mid", **kw)
    r_mic = run_strategy(heavy, GLFTStrategy(), cfg(), fair="micro", **kw)
    pm = [(d["side"], d["px"]) for d in placed(r_mid)]
    pc = [(d["side"], d["px"]) for d in placed(r_mic)]
    assert pm and pc and pm != pc
    assert r_mid.decisions[0]["fair"] == "mid" and r_mic.decisions[0]["fair"] == "micro"   # recorded variable
    assert all(d["fair_name"] == "micro" for d in placed(r_mic))


def test_st3_same_strategy_code_on_sim_broker_and_mock_venue():
    ev = feed()
    r_sim = run_strategy(ev, GLFTStrategy(), cfg(), t0=2 * S, t1=3 * S)
    v = MockVenue("M", fate="live", start_ts=2 * S)
    oms = OMS(v, run_id="run")
    runner = StrategyRunner(GLFTStrategy(), MarketView(ev), oms, venue="M")
    t = 2 * S
    while t <= 3 * S:
        v.advance(t - v.now())
        runner.tick(t)
        t += 50 * MS
    runner.stop()
    first = lambda decs: [(d["side"], d["px"], d["qty"]) for d in decs if d["action"] == "place"][:2]
    assert first(r_sim.decisions) == first(runner.decisions) and len(first(runner.decisions)) == 2
    assert {s["side"] for s in v.sent} == {1, -1} and all(s["tif"] == "GTX" for s in v.sent)


class _VetoBuys:
    def check(self, intent, oms, view):
        return "test_no_buys" if intent.side > 0 else None


def test_st4_risk_veto_is_observed_by_strategy_and_logged():
    seen = []

    class G(GLFTStrategy):
        def on_reject(self, ctx, intent, reason):
            seen.append((intent.side, reason))

    r = run_strategy(feed(), G(), cfg(), risk=_VetoBuys(), t0=2 * S, t1=3 * S)
    assert seen and all(s == (1, "test_no_buys") for s in seen)
    assert r.summary()["vetoes"] == len(seen)
    assert not [d for d in placed(r) if d["side"] > 0]                   # no bid ever reached the OMS
    veto = [d for d in r.decisions if d["action"] == "veto"][0]
    assert veto["code"] == "test_no_buys" and "fair" in veto and "spread" in veto   # inputs are logged


# ------------------------------------------------------------------------------------------------ decision log / controls
def test_null_strategy_never_trades_and_explains_why():
    r = run_strategy(feed(), NullStrategy(), cfg(), t0=2 * S, t1=6 * S)
    assert r.summary()["fills"] == 0 and not placed(r)
    holds = [d for d in r.decisions if d["action"] in ("hold", "hold_repeat")]
    assert holds and holds[0]["code"] == "null_control_never_trades"
    assert FIXTURE_TAG in NullStrategy.tags


def test_glft_end_to_end_fills_and_accounting_identity():
    ev = feed(extra=[(E.TRADE_EVENT, A, 10 * S, 99.8, 50.0)], seconds=30)
    r = run_strategy(ev, GLFTStrategy(), cfg(), t0=2 * S, t1=25 * S)
    s = r.summary()
    assert s["fills"] >= 1 and not s["oms_halted"]
    assert any(d["action"] == "fill" for d in r.decisions)
    assert r.oms.position() == pytest.approx(r.sim.ledger.position)
    acts = {d["action"] for d in r.decisions}
    assert {"start", "place", "hold", "stop"} <= acts
    for d in placed(r):                                                  # every quote carries its reasons
        assert {"fair", "sigma_ticks", "q", "d_bid_ticks"} <= set(d)


def test_decision_log_stream_is_written_and_readable():
    from hft.obs.logs import read_stream
    run_strategy(feed(), GLFTStrategy(), cfg(), t0=2 * S, t1=3 * S)
    recs = list(read_stream("decision"))
    assert recs and any(r.get("action") == "place" or r.get("event") == "place" for r in recs)
