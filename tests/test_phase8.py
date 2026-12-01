"""Phase 8 tests: degradation monitor (DG-1..9) and paper engine (PA-1..4)."""
import numpy as np
import pytest

from hft.monitor import (Monitor, MonitorConfig, build_profile, detection_power, false_alarm_rate, fill_divergence,
                         neff_inflation, window_trades)
from hft.risk.engine import RiskConfig, RiskEngine


def healthy(n=300, mean=0.5, sd=1.0, seed=1):
    return np.random.default_rng(seed).normal(mean, sd, n)


def profile(pnl=None, dur_h=10.0, **kw):
    pnl = healthy() if pnl is None else pnl
    return build_profile("S", pnl, dur_h * 3600e9, "test", **kw) if kw else build_profile("S", pnl, dur_h * 3600e9, "test")


def feed(m, xs, t0=0):
    for i, x in enumerate(xs):
        m.observe(t0 + i, float(x))


def test_dg1_sustained_drop_escalates():
    r = RiskEngine(RiskConfig(), None)
    m = Monitor(profile(), risk=r)
    feed(m, healthy(100, seed=2))
    assert m.level == "active"
    feed(m, healthy(60, mean=-1.5, sd=1.0, seed=3), 1000)
    assert m.level in ("probation", "paused")
    assert r.weights.get("S", 1.0) == 0.0


def test_dg2_probation_cannot_place():
    r = RiskEngine(RiskConfig(), None)
    m = Monitor(profile(), risk=r)
    feed(m, healthy(60, mean=-2.0, seed=4))
    assert r.status["S"][0] in ("probation", "paused")


def test_dg3_no_reentry_without_requalification():
    r = RiskEngine(RiskConfig(), None)
    m = Monitor(profile(), risk=r)
    feed(m, healthy(60, mean=-2.0, seed=5))
    assert m.level != "active"
    feed(m, healthy(500, seed=6), 5000)          # recovery alone does not re-activate
    assert m.level in ("probation", "paused", "halted")
    assert m.requalify(False, "failed G2") is False
    with pytest.raises(ValueError):
        m.requalify(True, "")
    assert m.requalify(True, "G2/G3 rerun green") is True
    assert m.level == "active" and r.weights["S"] == 1.0


def test_dg4_divergence_halts():
    r = RiskEngine(RiskConfig(), None)
    m = Monitor(profile(), risk=r)
    paper = [{"coid": f"o{i}", "side": "BUY", "px": 100.0, "qty": 0.01} for i in range(10)]
    ok = fill_divergence(paper, paper)
    assert not m.check_divergence(1, ok)
    bad = fill_divergence(paper, paper[:3])
    assert m.check_divergence(2, bad) and m.level == "halted"
    assert "strategy:S" in r.kills
    assert m.requalify(True, "operator reviewed") and m.level == "active"


def test_dg5_single_bad_trade_does_not_pause():
    m = Monitor(profile())
    feed(m, healthy(100, seed=7))
    m.observe(999, -1000.0)
    assert m.level in ("active", "alert")


def test_dg6_false_alarm_budget():
    pnl = healthy(400, seed=8)
    p = profile(pnl)
    fa = false_alarm_rate(p, pnl, MonitorConfig.for_profile(p), horizon=150, sims=150, seed=1)
    assert fa <= 0.25


def test_dg7_detection_power():
    pnl = healthy(400, seed=9)
    p = profile(pnl)
    pw = detection_power(p, pnl, shift_sigma=2.0, cfg=MonitorConfig.for_profile(p), horizon=150, sims=150, seed=1)
    assert pw >= 0.6


def test_dg8_windows_adapt_to_trade_rate():
    fast = build_profile("F", healthy(1000, seed=10), 1 * 3600e9, "t")
    slow = build_profile("F", healthy(1000, seed=10), 100 * 3600e9, "t")
    assert fast.trades_per_hour == pytest.approx(100 * slow.trades_per_hour)
    from hft.monitor import window_seconds
    assert window_seconds(slow) == pytest.approx(100 * window_seconds(fast))


def test_dg9_neff_longer_for_autocorrelated():
    rng = np.random.default_rng(11)
    iid = rng.normal(0, 1, 600)
    ar = np.zeros(600)
    for i in range(1, 600):
        ar[i] = 0.7 * ar[i - 1] + rng.normal()
    assert neff_inflation(ar) > neff_inflation(iid) * 1.5
    p_iid = build_profile("A", iid + 1, 3600e9, "t")
    p_ar = build_profile("A", ar + 1, 3600e9, "t")
    assert window_trades(p_ar) >= window_trades(p_iid)


def test_monitor_state_roundtrip(tmp_path):
    p = profile()
    m = Monitor(p, state_path=tmp_path / "m.json")
    feed(m, healthy(40, mean=-2.0, seed=12))
    m.save()
    m2 = Monitor(p, state_path=tmp_path / "m.json")
    assert m2.level == m.level and m2.n == m.n
    assert m2.det["cusum"].s == m.det["cusum"].s


# ================================================================================================ paper engine (PA-1..4)
import json as _json

from hft.core import events as E
from hft.paper import PaperConfig, PaperEngine, g5_verdict, paper_risk_config, replay_check
from hft.sim.runner import run_strategy
from hft.strategy.fixtures import GLFTStrategy
from test_phase4 import cfg as _cfg, feed as _feed

S = 10**9
A_ = E.SELL_EVENT


def _tape(off_s=0, seconds=40):
    ev = _feed(extra=[(E.TRADE_EVENT, A_, 10 * S, 99.8, 50.0), (E.TRADE_EVENT, A_, 20 * S, 99.8, 50.0)], seconds=seconds)
    ev = ev.copy()
    ev["exch_ts"] += off_s * S
    ev["local_ts"] += off_s * S
    if "local_ts_raw" in ev.dtype.names:
        ev["local_ts_raw"] += off_s * S
    return ev


def _rk():
    return paper_risk_config(1000.0, min_notional=0.0)


def _pcfg(**kw):
    return PaperConfig(fsync=False, drain_ns=S, **kw)


def test_pa1_single_chunk_matches_research_replay(tmp_path):
    ev = _tape()
    ref = run_strategy(ev, GLFTStrategy(), _cfg(), t0=2 * S, t1=39 * S)
    pe = PaperEngine(GLFTStrategy, _cfg(), tmp_path / "p", cfg=_pcfg(), risk_cfg=_rk())
    s = pe.step_chunk(ev, t_from=2 * S)
    pe.close()
    assert s["fills"] >= 1
    assert s["fills"] == ref.summary()["fills"]
    assert s["position"] == pytest.approx(ref.sim.ledger.position)
    assert s["status"] == "idle"


def test_pa2_capital_ceiling_stops_paper(tmp_path):
    ev = _tape()
    pe = PaperEngine(GLFTStrategy, _cfg(), tmp_path / "p", cfg=_pcfg(capital=1000.0), risk_cfg=_rk())
    pe.step_chunk(ev, t_from=2 * S)
    s = pe.summary()
    pe.close()
    assert s["max_exposure"] <= s["capital"] * 3.0 * 1.001
    pe2 = PaperEngine(GLFTStrategy, _cfg(), tmp_path / "q", cfg=_pcfg(capital=1000.0), risk_cfg=_rk())
    pe2._stop("capital_breach", "test")
    before = pe2.chunk
    pe2.step_chunk(ev)
    assert pe2.chunk == before and pe2.summary()["status"] == "capital_breach"      # stopped engines do nothing
    pe2.close()
    assert paper_risk_config(1000.0).max_net_notional == pytest.approx(300.0)


def test_pa3_replay_reproduces_paper_and_divergence_halts(tmp_path):
    chunks = [(_tape(0), 2 * S), (_tape(60), None)]
    prof = profile()
    pe = PaperEngine(GLFTStrategy, _cfg(), tmp_path / "p", cfg=_pcfg(), risk_cfg=_rk(), profile=prof)
    for ev, t0 in chunks:
        pe.step_chunk(ev, t0)
    n = pe.summary()["fills"]
    assert n >= 2 and pe.chunk == 2
    rep = replay_check(pe, chunks)
    assert rep["matched_frac"] == pytest.approx(1.0) and rep["n_paper"] == rep["n_replay"] == n
    v = g5_verdict(pe.summary(), rep, n_min=1)
    assert v["checks"]["replay_divergence_ok"] and v["checks"]["enough_fills"]
    assert not g5_verdict(pe.summary(), rep, n_min=10_000)["passed"]
    assert pe.monitor.level != "halted"
    bad = dict(rep, matched_frac=0.2)                      # a diverging paper run must halt through the monitor
    pe.monitor.check_divergence(pe.cursor, bad)
    assert pe.monitor.level == "halted"
    pe.close()


def test_pa4_orders_journaled_and_resume_restores_state(tmp_path):
    home = tmp_path / "p"
    chunks = [(_tape(0), 2 * S), (_tape(60), None)]
    pe = PaperEngine(GLFTStrategy, _cfg(), home, cfg=_pcfg(), risk_cfg=_rk())
    pe.step_chunk(*chunks[0])
    s1 = pe.summary()
    recs = pe.journal.records()
    assert {"order", "fill"} <= {r["t"] for r in recs}      # same OMS write-ahead path as live
    assert all(r["coid"].startswith(pe.run_id) for r in recs if r["t"] == "order")
    pe.close()
    # "crash" + restart on the same directory
    pe2 = PaperEngine(GLFTStrategy, _cfg(), home, cfg=_pcfg(), risk_cfg=_rk())
    assert pe2.resumed and pe2.run_id == s1["run_id"] and pe2.chunk == 1
    assert pe2.ledger.position == pytest.approx(s1["position"]) and pe2.ledger.n_fills == s1["fills"]
    s2 = pe2.step_chunk(*chunks[1])
    assert s2["chunk"] == 2 and s2["fills"] >= s1["fills"]
    assert pe2.oms.positions.get("SIM", 0.0) == pytest.approx(s2["position"])
    pe2.close()
    ids = [f["fill_id"] for f in pe2.fills()]
    assert len(ids) == len(set(ids))                         # no duplicate fills across chunks/resume

