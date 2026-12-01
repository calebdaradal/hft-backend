"""Phase 6: evaluation pipeline (G0->G3), refusal rules, honesty on short / non-evidence data."""
import json
import os

import pytest

from hft.core.clock import NO_CORRECTION
from hft.research import controls as K
from hft.research import evaluate as E
from hft.research.registry import Registry
from hft.store.catalog import Catalog


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    old = os.environ.get("HFT_HOME")
    os.environ["HFT_HOME"] = str(home)
    reg = Registry(Catalog(home / "c.sqlite"))
    K.run_controls(reg, reg.cat, directory=home / "ctl_ds")
    yield reg, home
    if old is None:
        os.environ.pop("HFT_HOME", None)
    else:
        os.environ["HFT_HOME"] = old


def _add(reg, home, tag, name, seed=None):
    arr = K.null_feed(seed if seed is not None else sum(map(ord, name)), episodes=3)
    return reg.cat.add_dataset(arr, name=name, symbol="SYNTH", source="test", tag=tag, files_hash=name,
                               correction=NO_CORRECTION, quality={"score": 1.0}, directory=home / name)


FAST = E.EvalPlan(sensitivity=False, delta_ns=E.S, horizon_ns=E.S, window_ns=10 * E.S)


def test_ev1_non_recorded_is_not_evidence(env):
    reg, home = env
    did = _add(reg, home, "legacy", "legacy_ds")
    out = E.evaluate(reg, reg.cat, did, FAST)
    assert out["overall"] == "NOT_EVIDENCE" and out["evidence"] is False
    assert (home / "reports" / f"eval-{out['eval_id']}.json").exists()
    # every trial recorded from non-evidence data is flagged fixture
    assert all(e["fixture"] for e in reg.all("glft"))


def test_ev2_short_recorded_data_is_insufficient_never_pass(env):
    reg, home = env
    did = _add(reg, home, "recorded", "rec_ds")
    out = E.evaluate(reg, reg.cat, did, FAST)
    assert out["evidence"] is True
    assert out["overall"] in ("INSUFFICIENT", "FAIL")
    assert out["overall"] != "PASS"
    assert out["gates"]["G3"] in ("INSUFFICIENT", "FAIL")
    assert out["hours_needed_for_g3"] > 0


def test_ev3_declaration_precedes_results_and_resume(env):
    reg, home = env
    did = _add(reg, home, "recorded", "rec_ds2")
    out1 = E.evaluate(reg, reg.cat, did, FAST)
    subj = f"eval:{out1['eval_id']}"
    decl, _h = reg.declaration(subj)
    assert decl["delta_ns"] == FAST.delta_ns and decl["horizon_ns"] == FAST.horizon_ns
    ck = home / "state" / f"eval-{out1['eval_id']}.json"
    assert ck.exists()
    ran = []
    out2 = E.evaluate(reg, reg.cat, did, FAST, progress=ran.append)   # resumed: nothing recomputed
    assert not ran
    assert out2["eval_id"] == out1["eval_id"] and out2["overall"] == out1["overall"]


def test_ev4_stale_controls_refused(env, tmp_path):
    reg, home = env
    did = _add(reg, home, "recorded", "rec_ds3")
    fresh = Registry(Catalog(tmp_path / "empty.sqlite"))
    did2 = _add(fresh, tmp_path, "recorded", "x")
    with pytest.raises(K.StaleControls):
        E.evaluate(fresh, fresh.cat, did2, FAST)
    assert did  # original registry still fine


def test_ev5_report_is_valid_json(env):
    reg, home = env
    files = list((home / "reports").glob("eval-*.json"))
    assert files
    d = json.loads(files[0].read_text())
    assert {"gates", "overall", "n_trials", "impact_stress_pnl"} <= set(d)
