"""Phase 1 acceptance: EV, CL, DQ, DT, PS, FL (spec section numbers in BUILD_PLAN.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hft.core import events as E
from hft.core import hashing as H
from hft.core import quality as Q
from hft.core.accounting import DuplicateFill, FeeModel, Fill, Ledger
from hft.core.clock import NO_CORRECTION, ClockCorrection, Localizer, estimate_offset
from hft.data import normalizer as N
from hft.obs import logs
from hft.store.catalog import Catalog
from hft.store.journal import CheckpointStore, EventJournal, OrderJournal
from hft.store.segments import RAW_SCHEMA, write_table_atomic

import pyarrow as pa

MS = 1_000_000
EX, LO = E.EXCH_EVENT, E.LOCAL_EVENT


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HFT_HOME", str(tmp_path))
    logs.set_logs_dir(tmp_path / "logs")
    return tmp_path


# ----------------------------------------------------------------------------- synthetic raw data
BASE_WALL = 1_700_000_000_000_000_000
BASE_MONO = 5_000_000_000_000


def _msg(stream, data):
    return json.dumps({"stream": f"btcusdt@{stream}", "data": data})


def make_raw(root: Path, n_diffs=60, gap_at=None, session="s1", with_probe=True, lat_ms=150, wall_step_at=None):
    """Write one raw parquet segment: marker, snapshot, n depth diffs, trades, bookTicker, probes.
    Local clock is 500 ms behind the exchange clock; exch_ts = true_wall + 500ms - lat."""
    rows = []
    t = 0

    def add(stream, payload):
        """payload: str or callable(exch_ms) -> str"""
        nonlocal t
        true_wall = BASE_WALL + t * 100 * MS
        wall = true_wall + (10_000 * 1_000_000_000 if wall_step_at is not None and t >= wall_step_at else 0)
        exch = true_wall // MS + 500 - lat_ms
        rows.append((len(rows), session, wall, BASE_MONO + t * 100 * MS, stream, payload(exch) if callable(payload) else payload))
        t += 1

    add("__marker__", json.dumps({"kind": "session_start"}))
    add("__snapshot__", lambda x: json.dumps({"lastUpdateId": 100, "E": x, "T": x,
                                              "bids": [["99.9", "5"], ["99.8", "3"]], "asks": [["100.0", "4"], ["100.1", "2"]]}))
    u = 100
    for i in range(n_diffs):
        if gap_at is not None and i == gap_at:
            u += 50                                          # 50 diffs never received -> pu != last u
        pu = u
        u = u + 1
        add("depth", lambda x, u=u, pu=pu, i=i: _msg("depth@100ms", {"e": "depthUpdate", "E": x, "T": x, "U": u, "u": u,
                                                                    "pu": pu, "b": [["99.9", str(5 + i % 4)]], "a": [["100.0", str(4 + i % 3)]]}))
        if i % 5 == 0:
            add("aggTrade", lambda x, i=i: _msg("aggTrade", {"e": "aggTrade", "E": x, "T": x, "a": 1000 + i,
                                                             "p": "100.0", "q": "0.5", "m": bool(i % 2)}))
        if i % 7 == 0:
            add("bookTicker", lambda x, u=u: _msg("bookTicker", {"u": u, "E": x, "T": x, "b": "99.9", "B": "5",
                                                                 "a": "100.0", "A": "4"}))
    if with_probe:
        for k in range(8):
            add("__probe__", json.dumps({"rtt_ms": 40 + 10 * k, "offset_ms": 500.0 + (k % 2)}))
    cols = {n: [r[i] for r in rows] for i, n in enumerate(RAW_SCHEMA.names)}
    p = root / "BTCUSDT" / "20231114" / f"seg-{rows[0][2]}-{0:09d}-{session}.parquet"
    write_table_atomic(pa.table(cols, schema=RAW_SCHEMA), p)
    return p


def depth_rows(rows_out, ts, u, pu, bids=(), asks=(), lat=1000):
    for px, q in bids:
        rows_out.append((E.DEPTH_EVENT | E.BUY_EVENT | EX, ts, ts + lat, px, q, pu, u))
    for px, q in asks:
        rows_out.append((E.DEPTH_EVENT | E.SELL_EVENT | EX, ts, ts + lat, px, q, pu, u))


def snapshot_rows(rows_out, ts, last, bids, asks):
    rows_out.append((E.DEPTH_CLEAR_EVENT | E.BUY_EVENT | EX, ts, ts, 0.0, 0.0, 0, last))
    rows_out.append((E.DEPTH_CLEAR_EVENT | E.SELL_EVENT | EX, ts, ts, 0.0, 0.0, 0, last))
    for px, q in bids:
        rows_out.append((E.DEPTH_SNAPSHOT_EVENT | E.BUY_EVENT | EX, ts, ts, px, q, 0, last))
    for px, q in asks:
        rows_out.append((E.DEPTH_SNAPSHOT_EVENT | E.SELL_EVENT | EX, ts, ts, px, q, 0, last))


# ----------------------------------------------------------------------------- EV
def test_ev1_roundtrip_bytes():
    arr = E.make([(E.TRADE_EVENT | EX | E.BUY_EVENT, 10, 20, 100.5, 1.25, 0, 7, 0.0),
                  (E.DEPTH_EVENT | LO, 11, 21, float("nan"), 2.0)])
    b = E.to_bytes(arr)
    assert E.to_bytes(E.from_bytes(b)) == b


def test_core_dtype_matches_hftbacktest():
    from hftbacktest import event_dtype
    assert E.CORE_DTYPE == np.dtype(event_dtype)
    assert E.core_view(E.make([(1, 2, 3, 4.0, 5.0)])).dtype == np.dtype(event_dtype)


def test_ev2_replay_twice_identical_and_ev4_order(tmp_path):
    make_raw(tmp_path)
    files = N.segment_files(tmp_path, "BTCUSDT")
    a1, _ = N.normalize(files)
    a2, _ = N.normalize(files)
    assert E.to_bytes(a1) == E.to_bytes(a2)
    assert H.hash_events(a1) == H.hash_events(a2)
    assert E.validate_event_order(a1) == []                 # EV-4 each timeline non-decreasing
    assert len(a1) > 100


def test_ev3_shuffled_detected(tmp_path):
    make_raw(tmp_path)
    a, _ = N.normalize(N.segment_files(tmp_path, "BTCUSDT"))
    shuf = a.copy()
    np.random.default_rng(1).shuffle(shuf)
    assert E.validate_event_order(shuf)


def test_ev5_latency_distribution_and_negative_flag(tmp_path):
    make_raw(tmp_path, lat_ms=150)
    files = N.segment_files(tmp_path, "BTCUSDT")
    a, _ = N.normalize(files, N.estimate_correction(files))
    st = E.latency_stats(a)
    assert st["n"] > 0 and st["negative"] == 0 and 100 < st["p50_ms"] < 250
    a0, _ = N.normalize(files)                                       # uncorrected: local clock 500ms behind -> negative flagged
    assert E.latency_stats(a0)["negative_flag"] is True
    neg = E.make([(E.TRADE_EVENT | EX, 1_000_000_000, 900_000_000, 1.0, 1.0)])
    assert E.latency_stats(neg)["negative_flag"] is True


# ----------------------------------------------------------------------------- CL
def test_cl1_offset_converges_within_uncertainty():
    rng = np.random.default_rng(3)
    true = 500.0
    probes = []
    for _ in range(200):
        rtt = float(rng.uniform(20, 300))
        asym = float(rng.uniform(-rtt / 2, rtt / 2))        # one-way asymmetry bounded by rtt/2
        probes.append({"rtt_ms": rtt, "offset_ms": true + asym})
    c = estimate_offset(probes)
    assert abs(c.offset_ns / 1e6 - true) <= c.uncertainty_ns / 1e6
    assert estimate_offset([]) == NO_CORRECTION


def test_cl2_clock_jump_does_not_change_order():
    mono = BASE_MONO + np.arange(200, dtype=np.int64) * 100 * MS
    wall = BASE_WALL + np.arange(200, dtype=np.int64) * 100 * MS
    wall_jump = wall.copy()
    wall_jump[100:] += 30_000_000_000          # NTP step forward
    wall_back = wall.copy()
    wall_back[100:] -= 30_000_000_000          # NTP step backward
    base = Localizer()(wall, mono)
    for w in (wall_jump, wall_back):
        out = Localizer()(w, mono)
        assert np.all(np.diff(out) >= 0)
        assert np.array_equal(np.diff(out), np.diff(base))


def test_cl3_with_and_without_correction_differ_and_reproducible(tmp_path):
    make_raw(tmp_path)
    files = N.segment_files(tmp_path, "BTCUSDT")
    corr = N.estimate_correction(files)
    assert corr.n_probes == 8 and abs(corr.offset_ns / 1e6 - 500) < 2
    a0, _ = N.normalize(files, NO_CORRECTION)
    a1, _ = N.normalize(files, corr)
    a1b, _ = N.normalize(files, corr)
    assert H.hash_events(a0) != H.hash_events(a1)
    assert H.hash_events(a1) == H.hash_events(a1b)
    assert corr.version != NO_CORRECTION.version
    assert np.array_equal(np.sort(a0["local_ts_raw"]), np.sort(a1["local_ts_raw"]))    # raw receipt preserved


# ----------------------------------------------------------------------------- DQ
def _clean_book(n=100, ts0=10 * 10**9):
    rows = []
    snapshot_rows(rows, ts0, 100, [(99.9, 5.0)], [(100.0, 4.0)])
    u = 100
    for i in range(n):
        pu, u = u, u + 1
        depth_rows(rows, ts0 + (i + 1) * 100 * MS, u, pu, bids=[(99.9, 5.0 + i % 3)], asks=[(100.0, 4.0)])
    return rows


def test_dq1_sequence_gap_detected_and_window_flagged():
    rows = _clean_book(10)
    ts = 10 * 10**9 + 2000 * MS
    depth_rows(rows, ts, 999, 900, bids=[(99.9, 1.0)])       # pu != previous u
    rep = Q.validate(E.make(rows))
    assert rep.counts.get("Gap") == 1
    assert rep.dirty_windows and rep.dirty_windows[0][2] == "sequence_gap"
    assert rep.events is not None and (E.kind(rep.events["ev"]) == E.GAP_EVENT).any()


def test_dq2_crossed_book_detected_within_one_event():
    rows = []
    snapshot_rows(rows, 10**10, 100, [(99.95, 5.0)], [(100.0, 4.0)])
    depth_rows(rows, 10**10 + 100 * MS, 101, 100, bids=[(100.05, 1.0)])      # best bid 100.05 / ask 100.00
    depth_rows(rows, 10**10 + 200 * MS, 102, 101, bids=[(100.05, 0.0)])      # uncrosses (level removed)
    v = Q.DataValidator()
    rep = v.run(E.make(rows))
    assert rep.counts.get("CrossedBook") == 1
    assert (E.kind(rep.events["ev"]) == E.CROSSED_BOOK_EVENT).sum() == 1
    assert rep.dirty_windows and rep.dirty_windows[0][2] == "crossed_book"
    assert v.book.best_bid() == 99.95 and v.book.best_ask() == 100.0         # book never entered crossed state
    assert not v.book.crossed()


def test_dq3_duplicate_trades_deduplicated():
    tr = (E.TRADE_EVENT | EX | E.BUY_EVENT, 10**10, 10**10 + MS, 100.0, 1.0, 0, 55)
    arr = E.make([tr, tr, (E.TRADE_EVENT | EX | E.BUY_EVENT, 10**10 + MS, 10**10 + 2 * MS, 100.0, 1.0, 0, 56)])
    assert len(Q.dedupe_trades(arr)) == 2
    rep = Q.validate(arr)
    assert rep.counts.get("DuplicateTrade") == 1


def test_dq4_clean_scores_high_dirty_scores_low():
    clean = Q.validate(E.make(_clean_book(100)))
    assert clean.score >= 0.95 and not clean.dirty_windows
    rows = _clean_book(100)
    # a gap at ~10% of the span that never resyncs -> ~90% dirty
    rows2 = []
    snapshot_rows(rows2, 10 * 10**9, 100, [(99.9, 5.0)], [(100.0, 4.0)])
    u = 100
    for i in range(100):
        pu, u = u, u + 1 + (500 if i >= 10 and i % 10 == 0 else 0)
        depth_rows(rows2, 10 * 10**9 + (i + 1) * 100 * MS, u, pu if i != 10 else pu - 7, bids=[(99.9, 5.0)])
    dirty = Q.validate(E.make(rows2))
    assert dirty.score < 0.5 < clean.score


def test_dq_tick_lot_violations_reported():
    rows = []
    snapshot_rows(rows, 10**10, 100, [(99.9, 5.0)], [(100.0, 4.0)])
    depth_rows(rows, 10**10 + MS, 101, 100, bids=[(99.93, 1.0)])
    rep = Q.validate(E.make(rows), tick_size=0.1, lot_size=0.001)
    assert rep.counts.get("TickViolation") == 1


# ----------------------------------------------------------------------------- DT
def test_dt1_same_input_same_hash(tmp_path):
    make_raw(tmp_path)
    f = N.segment_files(tmp_path, "BTCUSDT")
    assert H.hash_events(N.normalize(f)[0]) == H.hash_events(N.normalize(f)[0])


def test_dt2_replays_differ_only_in_class_r():
    a = {"decision": "quote", "px": 100.0, "seq": 3, "run_id": "r1", "wall_ts": 1, "pid": 10}
    b = {"decision": "quote", "px": 100.0, "seq": 3, "run_id": "r2", "wall_ts": 2, "pid": 11}
    assert H.hash_obj(a) == H.hash_obj(b)
    assert H.hash_obj({**a, "px": 100.1}) != H.hash_obj(a)
    assert H.hash_obj({"x": float("nan")}) == H.hash_obj({"x": float("nan")})


def test_dt3_wall_clock_blocked_and_linted():
    import time
    assert H.lint_source("import time\nx = time.time()\n")
    assert H.lint_source("import random\nrandom.random()\n")
    assert not H.lint_source("x = 1 + 2\n")
    with H.deny_wall_clock():
        with pytest.raises(H.WallClockRead):
            time.time()
        logs.get_logger("t").info("log still works inside guard")      # logger bound its clock at import
    assert time.time() > 0


def test_dt4_canonical_input_tuple_changes_hash():
    base = dict(dataset_hash="d1", venue_config_version="v1", clock_correction_version="c1", strategy_code_hash="s1",
                params={"gamma": 0.1}, model_selections={"queue": "prob"}, seed=42, platform_version="0.1")
    h0 = H.canonical_input_hash(base)
    for k, v in (("dataset_hash", "d2"), ("venue_config_version", "v2"), ("clock_correction_version", "c2"),
                 ("strategy_code_hash", "s2"), ("params", {"gamma": 0.2}), ("model_selections", {"queue": "x"}),
                 ("seed", 43), ("platform_version", "0.2")):
        assert H.canonical_input_hash({**base, k: v}) != h0, k
    assert H.canonical_input_hash(dict(base)) == h0               # reverting restores
    with pytest.raises(KeyError):
        H.canonical_input_hash({"seed": 1})


def test_dt_named_streams_independent():
    a = H.rng(42, "fills").random(5)
    H.rng(42, "other").random(100)
    assert np.array_equal(a, H.rng(42, "fills").random(5))
    assert not np.array_equal(a, H.rng(42, "other").random(5))
    assert H.client_order_id("r1", "glft", 7) == "r1-glft-00000007"


def test_dt5_toy_session_replays_to_identical_decisions():
    def session(seed, tape):
        r = H.rng(seed, "decisions")
        return [("quote" if (px > 100.0) ^ (r.random() < 0.1) else "hold") for px in tape]
    tape = list(np.random.default_rng(5).normal(100, 0.5, 500))
    assert session(42, tape) == session(42, tape)


# ----------------------------------------------------------------------------- PS
def test_ps5_journal_append_only_and_torn_tail(tmp_path):
    p = tmp_path / "ev.journal"
    j = EventJournal(p)
    a = E.make([(E.TRADE_EVENT | EX, i, i, 1.0, 1.0) for i in range(5)])
    j.append_events(a)
    prefix_size = j.size()
    prefix_hash = j.prefix_hash(prefix_size)
    j.append_events(a)
    assert j.prefix_hash(prefix_size) == prefix_hash                 # earlier bytes never rewritten
    assert j.offset == 10
    j.close()
    with open(p, "ab") as f:                                          # crash mid-frame
        f.write(b"HFTJ\x40\x00\x00\x00\x00\x00\x00\x00partial")
    j2 = EventJournal(p)
    assert j2.repaired > 0 and Path(str(p) + ".torn").exists()
    assert j2.offset == 10 and len(j2.read()) == 10
    j2.append_events(a)
    assert j2.offset == 15 and len(EventJournal(p).read()) == 15
    assert E.to_bytes(j2.read(5)[:5]) == E.to_bytes(a)               # read(from_offset)


def test_order_journal_and_checkpoint(tmp_path):
    oj = OrderJournal(tmp_path / "o.journal")
    for i in range(3):
        oj.write({"coid": f"c{i}", "state": "PENDING_NEW"})
    oj.close()
    oj = OrderJournal(tmp_path / "o.journal")
    assert [r["jseq"] for r in oj.records()] == [0, 1, 2] and oj.write({"x": 1}) == 3
    cs = CheckpointStore(tmp_path / "ck", keep=3)
    for i in range(5):
        cs.save({"i": i}, event_offset=i * 10, order_offset=i)
    assert cs.latest()["state"] == {"i": 4} and len(list((tmp_path / "ck").glob("ckpt-*.json"))) == 3
    newest = sorted((tmp_path / "ck").glob("ckpt-*.json"))[-1]
    newest.write_bytes(newest.read_bytes()[:-20])                    # corrupt newest
    assert cs.latest()["state"] == {"i": 3}


def _toy_apply(L: Ledger, ev):
    """Toy deterministic consumer: every trade event becomes a fill."""
    f = Fill(fill_id=f"f{int(ev['seq'])}", order_id="o", ts=int(ev["exch_ts"]), side=1 if int(ev["ev"]) & E.BUY_EVENT else -1,
             px=float(ev["px"]), qty=float(ev["qty"]), maker=bool(int(ev["seq"]) % 2), fee=0.0)
    f = Fill(**{**f.__dict__, "fee": FeeModel("value", -1.0, 4.0).fee(f.px, f.qty, f.maker)})
    L.apply(f)


def _toy_events(n=400):
    r = np.random.default_rng(9)
    return E.make([(E.TRADE_EVENT | EX | (E.BUY_EVENT if r.random() < 0.5 else E.SELL_EVENT), i * 10, i * 10,
                    float(100 + r.normal()), 0.1) for i in range(n)])


def test_ps1_ps3_ps4_crash_restart_equals_uninterrupted(tmp_path):
    evs = _toy_events()
    full = Ledger(1000.0)
    for e in evs:
        _toy_apply(full, e)
    # interrupted run: journal events, checkpoint at 150, crash at 275, restart
    j = EventJournal(tmp_path / "j")
    cs = CheckpointStore(tmp_path / "ck")
    L = Ledger(1000.0)
    for i, e in enumerate(evs[:275]):
        j.append_events(evs[i:i + 1])
        _toy_apply(L, e)
        if i + 1 == 150:
            cs.save(L.to_state(), event_offset=j.offset, order_offset=0)
    j.close()                                                         # crash: in-memory state lost
    j = EventJournal(tmp_path / "j")
    ck = cs.latest()
    L2 = Ledger.from_state(ck["state"])
    for e in j.read(ck["event_offset"]):                              # PS-3 checkpoint + journal replay
        _toy_apply(L2, e)
    assert L2.to_state() == L.to_state()
    for e in evs[275:]:                                               # resume live
        j.append_events(evs[int(e["seq"]):int(e["seq"]) + 1])
        _toy_apply(L2, e)
    assert L2.to_state() == full.to_state()                            # PS-1
    # PS-4: two replays of the journal are identical
    r1, r2 = Ledger(1000.0), Ledger(1000.0)
    for e in j.read():
        _toy_apply(r1, e)
    for e in j.read():
        _toy_apply(r2, e)
    assert H.hash_obj(r1.to_state()) == H.hash_obj(r2.to_state()) == H.hash_obj(full.to_state())
    assert H.hash_events(j.read()) == H.hash_events(evs)


# ----------------------------------------------------------------------------- FL (SIM-2)
FM = FeeModel("value", maker=-5.0, taker=7.0)


def _fill(i, side, px, qty, maker):
    return Fill(fill_id=f"f{i}", order_id="o", ts=i, side=side, px=px, qty=qty, maker=maker, fee=FM.fee(px, qty, maker))


@pytest.mark.parametrize("side,maker,fee,cash", [(+1, True, -5.0, -9995.0), (+1, False, 7.0, -10007.0),
                                                  (-1, True, -5.0, 10005.0), (-1, False, 7.0, 9993.0)])
def test_fl4_sim2_cases_a_to_d(side, maker, fee, cash):
    f = _fill(0, side, 10000.0, 1.0, maker)
    assert abs(f.fee - fee) <= 1e-12 and abs(f.cash_flow - cash) <= 1e-12
    d = f.to_dict()
    assert d["liquidity"] == ("maker" if maker else "taker") and d["notional"] == 10000.0      # FL-3 persisted flag


def test_sim2_case_e_round_trip():
    L = Ledger(20000.0)
    b, s = _fill(0, +1, 10000.0, 1.0, True), _fill(1, -1, 10010.0, 1.0, False)
    assert abs(b.fee - -5.0) <= 1e-12 and abs(s.fee - 7.007) <= 1e-12
    assert abs(b.cash_flow - -9995.0) <= 1e-12 and abs(s.cash_flow - 10002.993) <= 1e-12
    L.apply(b)
    L.apply(s)
    assert abs(b.cash_flow + s.cash_flow - 7.993) <= 1e-12
    assert abs(L.realized_net - 7.993) <= 1e-12 and L.position == 0.0
    L.check_invariant(10010.0)


def test_fl1_duplicate_fill_rejected_idempotent():
    L = Ledger(1000.0)
    f = _fill(0, +1, 100.0, 1.0, True)
    L.apply(f)
    snap = L.to_state()
    with pytest.raises(DuplicateFill):
        L.apply(f)
    assert L.to_state() == snap


def test_fl2_fill_qty_sums_and_fl5_flat_equals_realized():
    L = Ledger(1000.0)
    seq = [(-1, 100.0, 2.0, False), (+1, 99.0, 0.7, True), (+1, 98.0, 1.3, True),   # short round trip, partial closes
           (+1, 97.0, 1.0, True), (-1, 99.0, 0.4, False), (-1, 101.0, 0.6, True)]    # long round trip
    filled = 0.0
    for i, (s, px, q, m) in enumerate(seq):
        L.apply(_fill(i, s, px, q, m))
        filled += q
        L.check_invariant(px)
    assert abs(L.volume - sum(px * q for _, px, q, _ in seq)) < 1e-9 and abs(filled - 6.0) < 1e-12
    assert abs(L.position) < 1e-12
    assert abs((L.cash - 1000.0) - L.realized_net) <= 1e-9          # FL-5 sum of cash flows = realized net


def test_ledger_partial_unrealized_and_funding():
    L = Ledger(1000.0)
    L.apply(_fill(0, +1, 100.0, 2.0, False))
    L.apply(_fill(1, -1, 101.0, 0.5, False))
    L.apply_funding(-0.25)
    mark = 100.5
    L.check_invariant(mark)
    assert abs(L.position - 1.5) < 1e-12 and L.funding == -0.25
    assert Ledger.from_state(L.to_state()).to_state() == L.to_state()


# ----------------------------------------------------------------------------- catalog + data CLI
def test_catalog_dedupe_and_load(home):
    cat = Catalog(home / "c.sqlite")
    arr = E.make([(E.TRADE_EVENT | EX, 5, 6, 1.0, 1.0), (E.TRADE_EVENT | LO, 5, 6, 1.0, 1.0)])
    d1 = cat.add_dataset(arr, name="a", symbol="X", source="t", tag="integration_fixture", files_hash="f",
                         correction=NO_CORRECTION, quality={"score": 1.0}, directory=home / "ds")
    d2 = cat.add_dataset(arr, name="a2", symbol="X", source="t", tag="integration_fixture", files_hash="f",
                         correction=NO_CORRECTION, quality={"score": 1.0}, directory=home / "ds")
    d3 = cat.add_dataset(arr, name="a3", symbol="X", source="t", tag="integration_fixture", files_hash="f",
                         correction=ClockCorrection(5, 1, 3), quality={"score": 1.0}, directory=home / "ds")
    assert d1 == d2 and d3 != d1
    assert E.to_bytes(cat.load_dataset(d1)) == E.to_bytes(arr)
    cat.start_run("r1", "replay", d1, "h")
    cat.end_run("r1", "ok", {"pnl": 1})
    assert cat.runs()[0]["status"] == "ok"
    cat.add_experiment("e", "glft", {"g": 1}, "h", d1, "r1", "PASS", {"m": 1})
    assert cat.experiments()[0]["verdict"] == "PASS"


def test_data_build_end_to_end(home):
    from hft.cli.cmd_data import build_dataset
    make_raw(home / "raw", n_diffs=80)
    r = build_dataset(name="fx", tag="integration_fixture")
    assert r["ok"] and r["events"] > 100
    assert r["dirty_windows"] == 0 and r["g0_pass"] is True
    assert abs(r["clock_offset_ms"] - 500) < 2
    r2 = build_dataset(name="fx", tag="integration_fixture")
    assert r2["dataset_id"] == r["dataset_id"]                       # same content -> same dataset
    cat = Catalog()
    assert cat.load_dataset(r["dataset_id"]).size == r["events"]


def test_data_build_flags_gap(home):
    from hft.cli.cmd_data import build_dataset
    make_raw(home / "raw", n_diffs=80, gap_at=40)
    r = build_dataset(tag="integration_fixture")
    assert r["counts"].get("Gap") == 1 and r["dirty_windows"] == 1 and r["g0_pass"] is False


def test_data_build_no_segments(home):
    from hft.cli.cmd_data import build_dataset
    assert build_dataset()["ok"] is False


# ----------------------------------------------------------------------------- legacy real data smoke
LEGACY = Path(__file__).resolve().parents[1] / "var" / "raw"


@pytest.mark.skipif(not (LEGACY / "BTCUSDT").exists(), reason="no recorded data present")
def test_legacy_real_data_smoke():
    files = N.segment_files(LEGACY, "BTCUSDT")[:4]
    corr = N.estimate_correction(files)
    a, st = N.normalize(files, corr)
    assert E.validate_event_order(a) == []
    assert H.hash_events(a) == H.hash_events(N.normalize(files, corr)[0])
    rep = Q.validate(a, 0.1, 0.001)
    assert rep.n_messages > 0 and rep.latency["negative"] == 0
