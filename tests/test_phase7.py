"""Phase 7 acceptance tests: RK-1..5 (risk §10), RG-1..7 (regime §12), PF-1..4 (portfolio §12)."""
from __future__ import annotations

import numpy as np
import pytest

from hft.core import events as E
from hft.core.accounting import Fill
from hft.portfolio.portfolio import PortfolioConfig, allocate, apply_to_risk, gate_g4
from hft.regime import regime as R
from hft.risk.engine import DAY_NS, RiskConfig, RiskEngine
from hft.strategy.base import Intent

S = 10**9


class V:
    """Minimal MarketView stand-in for the risk engine."""

    def __init__(self, t=10 * S, mid=100.0, age=0):
        self.t, self._mid, self.age = t, mid, age

    def mid(self):
        return self._mid

    def feed_age_ns(self):
        return self.age


_n = [0]


def fill(risk, sid, side, px, qty, ts=1):
    _n[0] += 1
    risk._ledger(sid).apply(Fill(f"f{_n[0]}", f"o{_n[0]}", ts, side, px, qty, True, 0.0, strategy_id=sid))


def place(side=1, px=100.0, qty=1.0, sid="a"):
    return Intent("place", side, px, qty, strategy_id=sid)


# ------------------------------------------------------------------------------------------ risk
def test_rk1_breach_rejected_and_reason_given():
    r = RiskEngine(RiskConfig(max_net_notional=300.0))
    assert r.check(place(qty=2.0), None, V()) is None            # 200 <= 300
    reason = r.check(place(qty=4.0), None, V())                  # 400 > 300
    assert reason and reason.startswith("net_exposure")
    assert r.vetoes["net_exposure"] == 1
    assert r.check(place(qty=0.1), None, V()).startswith("min_notional")   # 10 < 50
    assert r.check(place(), None, V(age=6 * S)).startswith("stale_feed")


def test_rk1_scale_down_and_reducing_never_blocked():
    r = RiskEngine(RiskConfig(max_net_notional=300.0, on_breach="scale"))
    it = place(qty=4.0)
    assert r.check(it, None, V()) is None and it.qty == pytest.approx(3.0) and "risk_scaled_from" in it.why
    fill(r, "a", 1, 100.0, 3.0)
    r.cfg.max_net_notional = 100.0                               # now over the limit: reducing orders still pass
    assert r.check(place(side=-1, qty=3.0), None, V()) is None


def test_rk1_runner_notifies_strategy_of_veto():
    from hft.sim.runner import run_strategy
    from hft.strategy.fixtures import GLFTStrategy
    from test_phase4 import cfg, feed                # reuse the Phase 4 synthetic feed

    seen = []

    class G(GLFTStrategy):
        def on_reject(self, ctx, intent, reason):
            seen.append(reason)

    risk = RiskEngine(RiskConfig(min_notional=1e9))  # everything breaches the min-notional rule
    r = run_strategy(feed(), G(), cfg(), risk=risk, t0=2 * S, t1=3 * S)
    assert seen and all(s.startswith("min_notional") for s in seen)
    assert risk.vetoes["min_notional"] == len(seen) and not [d for d in r.decisions if d["action"] == "place"]


def test_rk2_cluster_loss_stops_whole_cluster():
    r = RiskEngine(RiskConfig(clusters={"c": ["a", "b"]}, cluster_loss=50.0, drawdown_kill=1e9, daily_loss=1e9))
    fill(r, "a", 1, 100.0, 1.0)
    fill(r, "b", 1, 100.0, 1.0)
    fill(r, "z", 1, 100.0, 1.0)                                  # outside the cluster
    r.update(10 * S, 100.0)
    assert not r.kills
    r.update(11 * S, 70.0)                                       # a + b lose 60 > 50
    assert "cluster:c" in r.kills and "portfolio" not in r.kills
    assert r.check(place(sid="a"), None, V(mid=70.0)).startswith("kill:cluster:c")
    assert r.check(place(sid="b"), None, V(mid=70.0)).startswith("kill:cluster:c")
    assert r.check(place(sid="z", px=70.0, qty=1.0), None, V(mid=70.0)) is None
    assert r.check(place(side=-1, sid="a", px=70.0), None, V(mid=70.0)) is None     # flatten allowed


def test_rk3_kill_latches_needs_manual_reset(tmp_path):
    p = tmp_path / "risk.json"
    r = RiskEngine(RiskConfig(daily_loss=1e9, drawdown_kill=20.0), p)
    fill(r, "a", 1, 100.0, 1.0)
    r.update(10 * S, 100.0)
    r.update(11 * S, 70.0)
    assert "portfolio" in r.kills
    r.update(12 * S, 200.0)                                      # price recovers: stays killed
    assert "portfolio" in r.kills and r.check(place(), None, V()).startswith("kill:")
    assert RiskEngine(RiskConfig(), p).kills == r.kills          # survives a restart
    with pytest.raises(ValueError):
        r.reset("portfolio", "")
    assert r.reset("portfolio", "operator checked")
    assert r.check(place(), None, V(mid=200.0)) is None


def test_rk4_portfolio_exposure_equals_sum_of_strategies():
    r = RiskEngine(RiskConfig())
    fill(r, "a", 1, 100.0, 1.0)
    fill(r, "b", -1, 100.0, 0.5)
    fill(r, "c", 1, 100.0, 0.25)
    ex = r.exposure(110.0)
    assert ex["net"] == pytest.approx(sum(ex["per_strategy"].values())) == pytest.approx(110.0 * 0.75)
    assert ex["gross"] == pytest.approx(110.0 * 1.75)


def test_rk5_drawdown_not_profit_rate_triggers_kill():
    r = RiskEngine(RiskConfig(drawdown_kill=20.0, daily_loss=1e9))
    fill(r, "a", 1, 100.0, 1.0)
    for i, m in enumerate([100, 130, 160, 200]):                 # fast profits never trip anything
        r.update((10 + i) * S, float(m))
    assert not r.kills and r.hwm == pytest.approx(100.0)
    r.update(20 * S, 185.0)                                      # 15 give-back < 20
    assert not r.kills
    r.update(21 * S, 175.0)                                      # 25 give-back >= 20
    assert "portfolio" in r.kills and "drawdown" in r.kills["portfolio"]


def test_rk_daily_loss_and_status_and_weight():
    r = RiskEngine(RiskConfig(daily_loss=30.0, drawdown_kill=1e9))
    fill(r, "a", 1, 100.0, 1.0)
    r.update(1 * S, 100.0)
    r.update(2 * S, 65.0)
    assert "portfolio" in r.kills and "daily_loss" in r.kills["portfolio"]
    r2 = RiskEngine(RiskConfig())
    r2.set_status("a", "probation", "cusum")
    assert r2.check(place(), None, V()).startswith("status:probation")
    r2.set_status("a", "active")
    r2.set_weight("a", 0.0)
    assert r2.check(place(), None, V()) == "weight_zero"
    r2.set_weight("a", 0.5)                                      # 150 USDT budget
    assert r2.check(place(qty=2.0), None, V()).startswith("net_exposure")


# ------------------------------------------------------------------------------------------ regime
def tape(n=3000, seed=1):
    """Synthetic 1 Hz tape: calm -> volatile -> trending -> wide/thin."""
    rg = np.random.default_rng(seed)
    r = rg.normal(0, 1e-5, n)
    r[1000:1500] = rg.normal(0, 2e-4, 500)
    r[1500:2000] = 6e-5 + rg.normal(0, 1e-5, 500)
    mid = 100.0 * np.exp(np.cumsum(r))
    spread = np.full(n, 0.1)
    depth = np.full(n, 50_000.0)
    spread[2000:] = 3.0
    depth[2000:] = 4_000.0
    return mid, spread, depth


def feats_of(mid, spread, depth):
    return R.features_from_arrays(mid, spread, depth, S, 60 * S)


def test_rg1_features_have_no_lookahead():
    mid, spr, dep = tape()
    f1 = feats_of(mid, spr, dep)
    m2 = mid.copy()
    m2[1500:] *= 1.5                                             # alter the future
    f2 = feats_of(m2, spr, dep)
    for k in R.FEATURES:
        assert np.array_equal(f1[k][:1500], f2[k][:1500], equal_nan=True)


def test_rg2_synthetic_tape_classified_as_expected():
    mid, spr, dep = tape()
    f = feats_of(mid, spr, dep)
    ts = np.arange(len(mid), dtype="i8") * S
    th = R.calibrate(ts, f, train_end=int(1999 * S), pct=(70.0, 70.0, 80.0, 20.0))   # fit before the illiquid block
    lab = R.RegimeClassifier(th).label_series(ts, f)
    assert (lab[1200:1450] == R.VOLATILE).mean() > 0.8
    assert (lab[1700:1950] == R.TRENDING).mean() > 0.6
    assert (lab[2100:2900] == R.ILLIQUID).mean() > 0.9
    assert (lab[300:900] == R.QUIET).mean() > 0.6


def test_rg3_hysteresis_dwell_and_margin():
    th = R.Thresholds(1.0, 0.7, 5.0, 100.0, 0, 1, 100)
    c = R.RegimeClassifier(th, dwell_ns=5 * S, margin=0.10)
    f = lambda v: {"vol": v, "er": 0.0, "spread_bps": 1.0, "depth": 1000.0}
    assert c.update(0, f(1.05)) == R.QUIET                       # inside the 10% margin: no switch
    assert c.update(1 * S, f(1.5)) == R.QUIET                    # clears the margin but dwell not met
    assert c.update(3 * S, f(1.5)) == R.QUIET
    assert c.update(6 * S, f(1.5)) == R.VOLATILE                 # held for >= 5 s
    assert c.update(7 * S, f(0.95)) == R.VOLATILE                # exit needs to clear the margin too
    assert c.update(8 * S, f(0.5)) == R.VOLATILE
    assert c.update(14 * S, f(0.5)) == R.QUIET
    c2 = R.RegimeClassifier(th)
    flips = sum(c2.update(i * S, f(1.5 if i % 2 else 0.2)) != R.QUIET for i in range(40))
    assert flips == 0                                            # flicker never survives the dwell


def test_rg4_per_regime_pnl_sums_to_total():
    ts = np.arange(100, dtype="i8") * S
    lab = np.repeat([0, 1, 2, 3], 25).astype("i1")
    ev_ts = np.sort(np.random.default_rng(0).integers(0, 100 * S, 500))
    pnl = np.random.default_rng(1).normal(0, 1, 500)
    a = R.attribute(ts, lab, ev_ts, pnl)
    assert sum(a.values()) == pytest.approx(pnl.sum())


def test_rg5_recalibration_flag_after_volatility_shift():
    mid, spr, dep = tape()
    f = feats_of(mid, spr, dep)
    ts = np.arange(len(mid), dtype="i8") * S
    th = R.calibrate(ts, f, train_end=int(900 * S))
    assert not R.needs_recalibration(th, {k: v[300:900] for k, v in f.items()})
    assert R.needs_recalibration(th, {k: v[1100:1500] for k, v in f.items()})


def test_rg6_stationary_noise_rejected_as_regime_scheme():
    rg = np.random.default_rng(3)
    n = 4000
    y = rg.normal(0, 1, n)
    lab = np.repeat(rg.integers(0, 3, n // 50), 50).astype("i1")      # persistent but unrelated labels
    v = R.validate_scheme(lab, y)
    assert not v.valid
    assert (R.effective_labels(lab, v) == 0).all()                    # falls back to the single-regime baseline


def test_rg6_real_regime_effect_is_accepted():
    rg = np.random.default_rng(4)
    lab = np.repeat(rg.integers(0, 3, 80), 50).astype("i1")
    y = rg.normal(0, 1, len(lab)) + lab * 1.0
    assert R.validate_scheme(lab, y).valid


def test_rg7_thresholds_fit_on_training_window_only():
    mid, spr, dep = tape()
    f = feats_of(mid, spr, dep)
    ts = np.arange(len(mid), dtype="i8") * S
    th1 = R.calibrate(ts, f, train_end=int(900 * S))
    f2 = {k: v.copy() for k, v in f.items()}
    for k in f2:
        f2[k][901:] = 12345.0                                    # corrupt everything after the training window
    th2 = R.calibrate(ts, f2, train_end=int(900 * S))
    assert th1 == th2 and th1.hash == th2.hash and th1.train_end == 900 * S


def test_regime_events_features_and_persistence(tmp_path):
    ev = E.make([(E.DEPTH_CLEAR_EVENT | E.EXCH_EVENT | E.LOCAL_EVENT, 0, 0, 0.0, 0.0)] +
                [(E.DEPTH_SNAPSHOT_EVENT | E.EXCH_EVENT | E.LOCAL_EVENT | E.BUY_EVENT, 0, 0, 99.9, 10.0),
                 (E.DEPTH_SNAPSHOT_EVENT | E.EXCH_EVENT | E.LOCAL_EVENT | E.SELL_EVENT, 0, 0, 100.1, 10.0)], 1)
    ts, f = R.features_from_events(ev, 0, 120 * S, S, 30 * S)
    assert np.isfinite(f["spread_bps"][-1]) and f["spread_bps"][-1] == pytest.approx(20.0, rel=0.01)
    th = R.calibrate(ts, {k: np.nan_to_num(v) for k, v in f.items()}, int(120 * S))
    p = R.save_labels(tmp_path / "l.npz", ts, np.zeros(len(ts)), th, R.Verdict(False, ["x"], {}))
    t2, l2, meta = R.load_labels(p)
    assert meta["hash"] == th.hash and len(t2) == len(l2)


# ------------------------------------------------------------------------------------------ portfolio
def hist(seed, sd, n=500, t0=0):
    rg = np.random.default_rng(seed)
    return (t0 + np.arange(n, dtype="i8") * 60 * S, rg.normal(0.01, sd, n))


def test_pf1_weights_respect_caps():
    h = {"a": hist(1, 1.0), "b": hist(2, 5.0), "c": hist(3, 5.0)}
    cfg = PortfolioConfig(max_weight=0.4, lookback_ns=10**6 * S)
    w = allocate(499 * 60 * S, h, {"a": True, "b": True, "c": True}, cfg)
    assert max(w.values()) <= 0.4 + 1e-9 and sum(w.values()) <= 1 + 1e-9
    assert w["a"] > w["b"] or w["a"] == pytest.approx(0.4)       # lower vol never gets less than higher vol


def test_pf2_no_lookahead():
    h = {"a": hist(1, 1.0), "b": hist(2, 2.0)}
    t = 300 * 60 * S
    w1 = allocate(t, h, {"a": True, "b": True}, PortfolioConfig(max_weight=0.9, lookback_ns=10**6 * S))
    h2 = {k: (v[0], np.where(v[0] > t, 1e6, v[1])) for k, v in h.items()}
    w2 = allocate(t, h2, {"a": True, "b": True}, PortfolioConfig(max_weight=0.9, lookback_ns=10**6 * S))
    assert w1 == w2


def test_pf3_failed_gate_gets_zero_weight():
    h = {"a": hist(1, 1.0), "b": hist(2, 1.0)}
    w = allocate(499 * 60 * S, h, {"a": True, "b": False}, PortfolioConfig(max_weight=1.0, lookback_ns=10**6 * S))
    assert w["b"] == 0.0 and w["a"] > 0
    r = RiskEngine(RiskConfig())
    apply_to_risk(w, r)
    assert r.check(place(sid="b"), None, V()) == "weight_zero"
    assert gate_g4(h, {"a": 0.0, "b": 0.0})["status"] == "FAIL"
    assert gate_g4(h, {"a": 1.0, "b": 0.0})["status"] == "N/A"


def test_pf4_correlated_cluster_exposure_reduced():
    n = 500
    base = np.random.default_rng(5).normal(0, 1, n)
    ts = np.arange(n, dtype="i8") * 60 * S
    corr = {"a": (ts, base + np.random.default_rng(6).normal(0, 0.05, n)),
            "b": (ts, base + np.random.default_rng(7).normal(0, 0.05, n)),
            "c": (ts, np.random.default_rng(8).normal(0, 1, n))}
    ind = {"a": corr["a"], "b": (ts, np.random.default_rng(9).normal(0, 1, n)), "c": corr["c"]}
    cfg = PortfolioConfig(max_weight=0.5, cluster_cap=1.0, lookback_ns=10**6 * S, clusters={"x": ["a", "b"]})
    ok = {"a": True, "b": True, "c": True}
    wc, wi = allocate(499 * 60 * S, corr, ok, cfg), allocate(499 * 60 * S, ind, ok, cfg)
    assert wc["a"] + wc["b"] < wi["a"] + wi["b"] - 0.05
