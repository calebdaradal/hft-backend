"""Phase 5 tests: RE-1..3, WF-1..8, VA-1..13, CA-1..4, CO-1..6 (spec §11, §16)."""
import math
import sqlite3

import numpy as np
import pytest

from hft.core.clock import NO_CORRECTION
from hft.research import capacity as C
from hft.research import controls as K
from hft.research import validation as V
from hft.research import walkforward as W
from hft.research.registry import FixtureEvidenceError, Registry
from hft.store.catalog import Catalog
from hft.strategy.base import Intent

S, MS = 10**9, 10**6


@pytest.fixture
def reg(tmp_path):
    return Registry(Catalog(tmp_path / "c.sqlite"))


def _dataset(reg, tmp_path, seed=1, name="d"):
    arr = K.null_feed(seed, episodes=3)
    return reg.cat.add_dataset(arr, name=name, symbol="SYNTH", source="synthetic", tag="integration_fixture",
                               files_hash=name, correction=NO_CORRECTION, quality={"score": 1.0},
                               directory=tmp_path / "ds")


def _rec(reg, did, **kw):
    base = dict(name="x", strategy_id="s", strategy_version="1", code_hash="abc", dataset_id=did,
                params={"a": 1}, models={"q": "risk_adverse"}, seed=3, results={"m": 1.5}, verdict="PASS")
    base.update(kw)
    return reg.record(**base)


# ================================================================================================ registry
def test_re1_record_and_retrieve(reg, tmp_path):
    did = _dataset(reg, tmp_path)
    i = _rec(reg, did, fixture=False)
    e = reg.get(i)
    assert e["params"] == {"a": 1} and e["models"] == {"q": "risk_adverse"} and e["results"] == {"m": 1.5}
    assert e["code_hash"] == "abc" and e["seed"] == 3 and e["verdict"] == "PASS" and e["fixture"] is False
    assert e["dataset_hash"] == reg.cat.dataset(did)["content_hash"]
    assert len(e["input_hash"]) == 64
    assert reg.evidence(i)["exp_id"] == i
    with pytest.raises(KeyError):
        reg.get(999)


def test_re2_trial_counting(reg, tmp_path):
    did = _dataset(reg, tmp_path)
    s1, s2 = reg.start_sweep("a", "s"), reg.start_sweep("b", "t")
    for k in range(5):
        _rec(reg, did, params={"a": k}, sweep_id=s1)
    for k in range(2):
        _rec(reg, did, strategy_id="t", params={"a": k}, sweep_id=s2)
    assert reg.trials(sweep_id=s1) == 5 and reg.trials(sweep_id=s2) == 2
    assert reg.trials(strategy_id="s") == 5 and reg.trials() == 7
    assert len(reg.all("t")) == 2


def test_re3_reproducibility_hash(reg, tmp_path):
    did = _dataset(reg, tmp_path)
    a, b = _rec(reg, did), _rec(reg, did)
    assert reg.get(a)["input_hash"] == reg.get(b)["input_hash"]           # same inputs -> same hash
    assert reg.get(a)["input_hash"] != reg.get(_rec(reg, did, seed=4))["input_hash"]
    assert reg.get(a)["input_hash"] != reg.get(_rec(reg, did, params={"a": 2}))["input_hash"]
    assert reg.get(a)["input_hash"] != reg.get(_rec(reg, did, code_hash="zzz"))["input_hash"]
    d2 = _dataset(reg, tmp_path, seed=2, name="d2")
    assert reg.get(a)["input_hash"] != reg.get(_rec(reg, d2))["input_hash"]
    assert reg.get(a)["input_hash"] == reg.input_hash(dataset_id=did, code_hash="abc", params={"a": 1},
                                                      models={"q": "risk_adverse"}, seed=3)


# ================================================================================================ walk-forward
def _wins(rets_pct, n=40, **kw):
    return [W.WindowResult(r / 100.0, n, **kw) for r in rets_pct]


CFG = W.GateConfig()


def test_wf1_worked_table():
    cases = [
        ([1.2, 0.8, -0.5, 0.9, 1.1, 0.4], "PASS", [], dict(W3_pooled=3.9, W4_breadth=5 / 6, W5_worst=-0.5,
                                                          W7_best_removed=2.7)),
        ([5.0, -3.5, 0.5, 0.5, 0.5, 0.5], "FAIL", ["W5", "W7"], dict(W3_pooled=3.5, W7_best_removed=-1.5)),
        ([3.0, 0.1, 0.1, 0.1, 0.1, -2.9], "FAIL", ["W7"], dict(W3_pooled=0.5, W7_best_removed=-2.5)),
        ([1.0, -0.2, -0.2, 0.8, -0.3, 0.5], "FAIL", ["W4"], dict(W3_pooled=1.6, W4_breadth=0.5)),
    ]
    for rets, dec, viol, crit in cases:
        r = W.evaluate_g3(_wins(rets), CFG, True)
        assert r.decision == dec and r.violated == viol, (rets, r)
        for k, v in crit.items():
            assert r.criteria[k] == pytest.approx(v / 100.0 if k != "W4_breadth" else v, abs=1e-12), (rets, k)
    r = W.evaluate_g3(_wins([1, 1, 1, 1]), CFG, True)
    assert r.decision == "INSUFFICIENT" and r.insufficient == ["W1"] and not r.violated


def test_wf2_determinism():
    w = _wins([1.2, 0.8, -0.5, 0.9, 1.1, 0.4])
    assert W.evaluate_g3(w, CFG, True) == W.evaluate_g3(w, CFG, True)


def test_wf3_window_below_loss_limit():
    r = W.evaluate_g3(_wins([2, 2, 2, 2, 2, -3.01]), CFG, True)
    assert r.decision == "FAIL" and "W5" in r.violated
    r = W.evaluate_g3(_wins([2, 2, 2, 2, 2, -3.0]), CFG, True)           # exactly the limit is allowed
    assert "W5" not in r.violated


def test_wf4_best_window_dependence():
    r = W.evaluate_g3(_wins([6.0, 1.0, 1.0, 1.0, -1.0, -2.5]), CFG, True)
    assert r.criteria["W3_pooled"] > 0 and "W7" in r.violated and r.decision == "FAIL"


def test_wf5_short_data_insufficient_never_shortened():
    plan = W.plan_windows(0, 5 * 3600 * S, CFG, min_window_ns=3600 * S)
    assert not plan.sufficient and plan.K == 5 and len(plan.windows) == 5
    assert all(w["oos"][1] - w["oos"][0] >= 3600 * S for w in plan.windows)        # windows never shortened
    plan6 = W.plan_windows(0, 6 * 3600 * S + 1, CFG, min_window_ns=3600 * S)
    assert plan6.sufficient and plan6.K == 6
    assert plan6.windows[-1]["oos"][1] == 6 * 3600 * S + 1 and plan6.windows[0]["oos"][0] == 0
    assert W.plan_windows(0, 6 * 3600 * S + 1, CFG, min_window_ns=3600 * S).plan_hash == plan6.plan_hash
    r = W.evaluate_g3([W.WindowResult(0.01, 29)] * 6, CFG, True)                  # n_obs < n_min
    assert r.decision == "INSUFFICIENT" and r.insufficient == ["W2"]
    assert W.evaluate_g3(_wins([1] * 6), CFG, None).decision == "INSUFFICIENT"     # sensitivity not run


def test_wf6_inactive_or_halted_window_not_positive():
    w = _wins([1, 1, 1, 1, 1, 1])
    w[0] = W.WindowResult(0.05, 0, "inactive")
    r = W.evaluate_g3(w, CFG, True)
    assert r.criteria["W3_pooled"] == pytest.approx(0.05)          # +5% inactive counts as 0, not +5%
    assert r.criteria["W4_breadth"] == pytest.approx(5 / 6) and r.decision == "PASS"
    w[1] = W.WindowResult(-0.02, 10, "halted")                             # halted loss still counts
    r = W.evaluate_g3(w, CFG, True)
    assert r.criteria["W5_worst"] == pytest.approx(-0.02)
    assert not r.criteria["W2_short_windows"]                              # inactive windows are not "short"


def test_wf7_gate_config_versioning(reg):
    h = reg.register_gate_config("gate-v1", CFG.params())
    assert reg.register_gate_config("gate-v1", CFG.params()) == h          # idempotent
    with pytest.raises(ValueError):
        reg.register_gate_config("gate-v1", W.GateConfig(L_win=0.05).params())
    reg.register_gate_config("gate-v2", W.GateConfig(version="gate-v2", L_win=0.05).params())
    assert reg.gate_config("gate-v2")["L_win"] == 0.05
    assert W.evaluate_g3(_wins([2, 2, 2, 2, 2, -4]), CFG, True).gate_version == "gate-v1"
    assert W.evaluate_g3(_wins([2, 2, 2, 2, 2, -4]), W.GateConfig(version="gate-v2", L_win=0.05), True).decision == "PASS"
    with pytest.raises(KeyError):
        reg.gate_config("gate-v9")


def test_wf8_intra_window_drawdown():
    # every window ends positive, but inside window 3 equity falls 12% of capital
    path = [0.01] * 5
    wins = [W.WindowResult(0.05, 40, path=path) for _ in range(5)]
    wins.append(W.WindowResult(0.02, 40, path=[0.10, -0.12, 0.04]))
    r = W.evaluate_g3(wins, CFG, True)
    assert r.criteria["W6_basis"] == "intra-window path"
    assert r.criteria["W6_drawdown"] == pytest.approx(0.12) and "W6" in r.violated and r.decision == "FAIL"
    # same windows judged on window returns only would have passed W6 -> the path matters
    assert "W6" not in W.evaluate_g3([W.WindowResult(w.ret, 40) for w in wins], CFG, True).violated
    assert W.max_drawdown([0.1, -0.05, -0.05, 0.2]) == pytest.approx(0.10)


# ================================================================================================ validation
def test_va1_psr_dsr_reference():
    # sr=0.2, n=101, normal moments: z = 0.2*10/sqrt(1+0.5*0.04) = 1.98030 -> Phi = 0.97616
    assert V.psr(0.2, 101, 0.0, 3.0, 0.0) == pytest.approx(0.97616, abs=2e-4)
    # skew and fat tails lower it
    assert V.psr(0.2, 101, -1.0, 6.0, 0.0) < V.psr(0.2, 101, 0.0, 3.0, 0.0)
    # expected maximum of 100 trials with unit variance ~ 2.53 (Bailey & Lopez de Prado)
    assert V.expected_max_sr(100, 1.0) == pytest.approx(2.53, abs=0.01)
    assert V.expected_max_sr(1, 1.0) == 0.0
    x = K.ar1_series(3, 400, 0.0, 0.15)
    d1, d50 = V.dsr(x, 1), V.dsr(x, 50)
    assert d1["dsr"] == pytest.approx(d1["psr0"]) and d50["dsr"] < d1["dsr"]
    assert V.min_track_record_length(0.0, 0.0, 3.0) == float("inf")
    # n = 1 + (1+0.5 sr^2)(z_{0.95}/sr)^2 with sr=0.2 -> 1 + 1.02*(1.6449/0.2)^2
    assert V.min_track_record_length(0.2, 0.0, 3.0) == pytest.approx(1 + 1.02 * (1.6448536 / 0.2) ** 2, rel=1e-6)


def test_va2_pbo_random_high_informative_low():
    g = np.random.default_rng(0)
    rand = g.normal(0, 1, (400, 20))
    p_rand = V.pbo_cscv(rand, n_splits=8)["pbo"]
    inf = g.normal(0, 1, (400, 20))
    inf[:, 0] += 0.4
    p_inf = V.pbo_cscv(inf, n_splits=8)["pbo"]
    assert p_rand > 0.3 and p_inf < 0.1, (p_rand, p_inf)
    assert V.pbo_cscv(rand, n_splits=8)["n_combos"] == 70
    assert V.pbo_cscv(rand, n_splits=8)["pbo"] == p_rand                  # deterministic


def test_va3_purged_vs_naive_lookahead():
    ts = np.arange(100, dtype=np.int64)
    h, a, b, emb = 10, 50, 70, 5
    naive = (ts < a) | (ts >= b)
    purged = W.train_mask(ts, a, b, label_h_ns=h, purge_ns=0, embargo_ns=emb)

    def contaminated(m):                    # a training label window [t, t+h] reaching the OOS window
        return int(np.sum(m & (ts + h >= a) & (ts < b)))
    assert contaminated(naive) == 10 and contaminated(purged) == 0
    assert not purged[(ts >= b) & (ts < b + emb)].any()                    # embargo dropped
    assert purged[ts < a - h].all() and purged[ts >= b + emb].all()


def test_va4_sensitivity_rejects_spike():
    spike = np.zeros((3, 3))
    spike[1, 1] = 5.0
    plateau = np.full((3, 3), 4.0)
    plateau[1, 1] = 5.0
    assert V.sensitivity_plateau(spike)["ok"] is False
    assert V.sensitivity_plateau(plateau)["ok"] is True
    assert V.sensitivity_plateau(np.full((3, 3), -1.0))["ok"] is False
    assert V.sensitivity_plateau(np.array([3.0]))["ok"] is None


def test_va5_neff_vs_analytic_ar1():
    n = 20000
    for phi in (0.0, 0.5, 0.8):
        tau_true = (1 + phi) / (1 - phi)
        x = K.ar1_series(11, n, phi, 0.0)
        assert V.integrated_tau(x) == pytest.approx(tau_true, rel=0.2), phi
        assert V.n_eff(x) == pytest.approx(n / tau_true, rel=0.2)


def test_va6_hac_and_bootstrap_wider_than_naive():
    x = K.ar1_series(5, 3000, 0.8, 0.1)
    naive_se = x.std(ddof=1) / math.sqrt(len(x))
    assert V.hac_se(x, 40) > 2.0 * naive_se                                # analytic ratio sqrt(9) = 3
    lo_n, hi_n = V.naive_mean_ci(x)
    lo_b, hi_b = V.block_bootstrap_ci(x, 40, 500)
    assert (hi_b - lo_b) > 1.8 * (hi_n - lo_n)
    # i.i.d. data: HAC ~ naive
    y = K.ar1_series(6, 3000, 0.0, 0.0)
    assert V.hac_se(y, 5) == pytest.approx(y.std(ddof=1) / math.sqrt(3000), rel=0.15)


def test_va7_null_false_positive_rate_near_alpha():
    z = 1.96
    hits_hac = hits_naive = 0
    reps = 200
    for s in range(reps):
        x = K.ar1_series(1000 + s, 500, 0.5, 0.0)
        m = x.mean()
        hits_hac += abs(m / V.hac_se(x, 15)) > z
        hits_naive += abs(m / (x.std(ddof=1) / math.sqrt(500))) > z
    assert hits_hac / reps <= 0.12                                          # near alpha = 0.05
    assert hits_naive / reps > 0.15                                         # the i.i.d. test is badly wrong
    # the registry-level G2 decision on pure noise is not PASS
    fails = sum(V.evaluate_g2(V.PrimarySeries("bucket", K.ar1_series(s, 300, 0.5, 0.0), S, S), n_trials=1,
                              cfg=V.G2Config(n_boot=200), seed=s)["verdict"] == "PASS" for s in range(20))
    assert fails <= 2


def test_va8_block_length_stability():
    strong = V.PrimarySeries("bucket", K.ar1_series(7, 600, 0.5, 0.4), S, S)
    o = V.evaluate_g2(strong, n_trials=1, cfg=V.G2Config(n_boot=300))
    assert o["verdict"] == "PASS" and o["stable"] and len(o["variants"]) >= 3
    noise = V.PrimarySeries("bucket", K.ar1_series(8, 600, 0.5, 0.0), S, S)
    o = V.evaluate_g2(noise, n_trials=1, cfg=V.G2Config(n_boot=300))
    assert o["verdict"] in ("FAIL", "UNSTABLE") and o["verdict"] != "PASS"


def test_va9_overlap_report_hand_case():
    t = [0, 1, 5, 20]
    r = V.overlap_report(t, [2, 10])
    assert r[2] == {"overlap_fraction": 0.5, "mean_concurrency": 1.5}       # 0,1 overlap; 5 and 20 alone
    assert r[10] == {"overlap_fraction": 0.75, "mean_concurrency": 2.5}
    assert V.overlap_report([0, 100], [1])[1]["overlap_fraction"] == 0.0
    assert V.overlap_report([], [1])[1]["overlap_fraction"] == 0.0


def test_va10_per_fill_iid_rejected():
    with pytest.raises(V.PerFillRejected):
        V.evaluate_g2(np.random.default_rng(0).normal(0.1, 1, 500), n_trials=1)
    with pytest.raises(V.PerFillRejected):
        V.PrimarySeries("fill", np.zeros(5), S)
    with pytest.raises(ValueError):
        V.PrimarySeries("bucket", np.zeros(5), S)                          # bucket without delta
    with pytest.raises(ValueError):
        V.PrimarySeries("episode", np.zeros(5), S)                         # episode without times


def test_va11_g2_primary_unit_and_immutable_declaration(reg):
    h = V.declare_primary(reg, "exp1", unit="bucket", delta_ns=S, horizon_ns=S)
    series = V.PrimarySeries("bucket", K.ar1_series(7, 600, 0.5, 0.4), S, S)
    o = V.evaluate_g2(series, n_trials=1, cfg=V.G2Config(n_boot=200), reg=reg, subject="exp1")
    assert o["decl_hash"] == h and o["verdict"] == "PASS"
    with pytest.raises(V.DeclarationError):                                  # different bucket width than declared
        V.evaluate_g2(V.PrimarySeries("bucket", series.values, S, 2 * S), n_trials=1, reg=reg, subject="exp1")
    with pytest.raises(V.DeclarationError):                                  # never declared
        V.evaluate_g2(series, n_trials=1, reg=reg, subject="other")
    V.declare_primary(reg, "exp1", unit="bucket", delta_ns=2 * S, horizon_ns=S)   # later record is ignored
    assert reg.declaration("exp1")[1] == h
    with pytest.raises(V.DeclarationError):                                  # hash recorded with results differs
        V.verify_declaration(reg, "exp1", series, expected_hash="deadbeef")
    reg.db.execute("UPDATE declarations SET decl_json=? WHERE subject='exp1'",
                   ('{"delta_ns": 1, "horizon_ns": 1, "unit": "bucket"}',))
    reg.db.commit()
    with pytest.raises(V.DeclarationError):                                  # tampering detected
        V.verify_declaration(reg, "exp1", series)


def test_va12_time_kernel_hac_hand_and_clustered():
    # hand case: t = 0,1,2 ns, e = [1,-1,0], B = 2: sum = 1 + 1 + 2*0.5*(-1 + 0) = 1 -> se = 1/3
    assert V.hac_time_se([0, 1, 2], [1.0, -1.0, 0.0], 2.0) == pytest.approx(1 / 3, abs=1e-12)
    # block-length arithmetic: ceil(B / Delta)
    x = K.ar1_series(2, 120, 0.0, 0.0)
    cfg = V.G2Config(n_boot=20)
    for tb, want in ((250 * MS, 3), (200 * MS, 2), (300 * MS, 3), (100 * MS, 1), (101 * MS, 2)):
        assert V._variant(x, None, 100 * MS, tb, 100 * MS, cfg, 0)["block_obs"] == want, tb
    # irregular arrivals: alternating 5 / 500 fills per 100 ms, one shared shock per interval
    g = np.random.default_rng(4)
    times, vals = [], []
    for k in range(100):
        nk = 5 if k % 2 == 0 else 500
        c = g.choice([-1.0, 1.0])
        times += [int(k * 100 * MS + (j + 0.5) * 100 * MS / nk) for j in range(nk)]
        vals += [c] * nk
    times, vals = np.array(times), np.array(vals)
    N = len(vals)
    true_se = math.sqrt(50 * 25 + 50 * 500 ** 2) / N                       # sqrt(sum n_k^2)/N
    se_time = V.hac_time_se(times, vals, 100 * MS)
    se_ordinal = V.hac_se(vals, 5)
    naive = vals.std(ddof=1) / math.sqrt(N)
    assert 0.5 * true_se < se_time < 1.2 * true_se                          # triangular kernel ~ 2/3 of the truth
    assert se_time > 3 * se_ordinal and se_time > 10 * naive


def test_va13_block_selection():
    x = K.ar1_series(9, 4000, 0.8, 0.0)
    lags = V.b_auto_lags(x)
    assert 6 <= lags <= 30                                                  # 0.8^m < 2*sqrt(log10(n)/n) at m ~ 13
    assert V.b_auto_lags(x + 1000.0) == lags and V.b_auto_lags(x * 7.5) == lags      # mean/scale invariant
    assert V.b_auto_lags(K.ar1_series(9, 4000, 0.0, 0.0)) <= 3
    b, tb = V.select_block(x, S, 3 * S)
    assert b == lags * S and tb == max(3 * S, b)
    b2, tb2 = V.select_block(x, S, 1000 * S)                                 # never below the horizon h
    assert tb2 == 1000 * S
    b3, tb3 = V.select_block(K.ar1_series(9, 4000, 0.0, 0.0), S, 0)
    assert tb3 >= b3 >= S
    assert V.select_block(x, S, 3 * S) == (b, tb)                            # reproducible
    assert V.b_auto_lags(np.zeros(10)) == 1


# ================================================================================================ capacity
def _shallow():
    return C.shallow_book_feed(shift=0.5, levels=120, level_qty=2.0)


def _sweep(queues=("risk_adverse",), grid=C.GRID, seed=0):
    return C.capacity_sweep(lambda q: C.RoundTripProbe(q), _shallow, queues=queues, grid=grid, seed=seed)


def test_ca1_finite_capacity_monotone_curve():
    r = _sweep()
    cap = r.capacity_dollars["risk_adverse"]
    assert 0 < cap < max(C.GRID) and r.capacity_floor == cap and r.usable
    assert r.monotone_non_increasing()
    assert r.curve["risk_adverse"][0] > 0 > r.curve["risk_adverse"][-1]


def test_ca2_oversize_negative_pnl():
    r = _sweep(queues=("risk_adverse", "power_prob"))
    over = [p for p in r.points if p.notional > r.capacity_floor]
    assert over and any(p.net_pnl < 0 for p in over)
    assert all(p.net_pnl < 0 for p in r.points if p.queue == "risk_adverse" and p.notional >= 2500)


def test_ca3_risk_engine_rejects_above_floor():
    g = C.CapacityGuard(500.0)
    assert g.check(Intent("place", 1, 100.0, 4.0)) is None                  # $400
    assert g.check(Intent("place", 1, 100.0, 6.0)).startswith("capacity_floor_exceeded")   # $600
    assert g.check(Intent("cancel", coid="x")) is None
    # no capacity at all -> unusable (fails G1)
    tiny = C.capacity_sweep(lambda q: C.RoundTripProbe(q), lambda: C.shallow_book_feed(shift=-0.5, levels=120),
                            queues=("risk_adverse",), grid=(100.0, 250.0))
    assert tiny.capacity_floor == 0.0 and not tiny.usable


def test_ca4_reproducible_curve():
    a, b = _sweep(grid=(100.0, 500.0, 2500.0)), _sweep(grid=(100.0, 500.0, 2500.0))
    assert a.curve == b.curve and a.input_hash == b.input_hash and a.capacity_floor == b.capacity_floor
    assert [p.net_pnl for p in a.points] == [p.net_pnl for p in b.points]


# ================================================================================================ controls
def test_controls_co1_to_co6(tmp_path):
    reg = Registry(Catalog(tmp_path / "ctl.sqlite"))
    out = K.run_controls(reg, reg.cat, directory=tmp_path / "ds")
    for c in ("CO-1", "CO-2", "CO-3", "CO-4", "CO-5", "CO-6"):
        assert out[c]["passed"], (c, out[c])
    assert out["CO-2"]["g2"] == "PASS" and out["CO-2"]["g3"] == "PASS"
    assert out["CO-1"]["null_strategy"] == "FAIL" and out["CO-1"]["zero_edge_data"] == "FAIL"
    assert out["CO-4"]["false_positive_rate"] <= 0.10 and out["CO-4"]["power"] >= 0.80
    ver = out["pipeline_version"]
    assert out["green"] and reg.controls_green(ver) and K.require_green_controls(reg, ver) == ver
    # CO-5: an edit to validation code changes the version; controls are stale until re-run
    edited = K.pipeline_version({"hft.research.validation": "# edited"})
    assert edited != ver and K.pipeline_version() == ver
    assert not reg.controls_green(edited)
    with pytest.raises(K.StaleControls):
        K.require_green_controls(reg, edited)
    for mod in ("hft.sim.models", "hft.sim.engine", "hft.research.walkforward"):
        assert K.pipeline_version({mod: "# x"}) != ver
    # CO-6: every control experiment is a fixture and can never be evidence
    exps = reg.all()
    assert exps and all(e["fixture"] for e in exps)
    with pytest.raises(FixtureEvidenceError):
        reg.evidence(exps[0]["exp_id"])
    # CO-3: re-running yields the registry's series hash
    pl = [e for e in exps if e["name"] == "co2_planted_edge"][0]
    s, _ = K.run_bucket_series(K.planted_edge_feed(7, episodes=300), K._planted())
    assert V.hash_obj(s.values.tolist()) == pl["results"]["series_hash"]
