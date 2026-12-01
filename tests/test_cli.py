"""CLI + paper service tests: recorded-segment source, chunked resumable paper run, readiness gate, exports, report."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pyarrow as pa
import pytest

from hft.cli.main import main
from hft.core import config
from hft.obs import logs
from hft.paper import service as SV
from hft.store.segments import RAW_SCHEMA, write_table_atomic

MS, S = 10**6, 10**9
BASE_WALL = 1_700_000_000 * S
SEG_S, SNAP_S, STEPS = 5, 20, 50            # 5 s segments of 50 x 100 ms steps; snapshot every 4th segment


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HFT_HOME", str(tmp_path))
    logs.set_logs_dir(tmp_path / "logs")
    real = config.cfg

    def fake(section, key, default=None):
        if section == "recorder" and key == "snapshot_interval_s":
            return SNAP_S
        if section == "recorder" and key == "segment_seconds":
            return SEG_S
        return real(section, key, default)

    monkeypatch.setattr(config, "cfg", fake)
    return tmp_path


def _msg(stream, data):
    return json.dumps({"stream": f"btcusdt@{stream}", "data": data})


def make_stream(root: Path, n_seg: int, session="s1") -> list[int]:
    """Continuous recorder-format stream (BTC-like prices) split into SEG_S segments. Returns first-wall of each."""
    seq, u, firsts = 0, 100, []
    for s in range(n_seg):
        rows = []

        def add(stream, payload, t):
            nonlocal seq
            wall = BASE_WALL + t * 100 * MS
            exch = wall // MS + 500 - 150
            rows.append((seq, session, wall, 5 * 10**12 + t * 100 * MS, stream,
                         payload(exch) if callable(payload) else payload))
            seq += 1

        t0 = s * STEPS
        if s == 0:
            add("__marker__", json.dumps({"kind": "session_start"}), t0)
            for k in range(6):
                add("__probe__", json.dumps({"rtt_ms": 40 + 10 * k, "offset_ms": 500.0 + (k % 2)}), t0)
        if s % (SNAP_S // SEG_S) == 0:
            add("__snapshot__", lambda x, u=u: json.dumps(
                {"lastUpdateId": u, "E": x, "T": x, "bids": [["29999.9", "5"], ["29999.8", "3"]],
                 "asks": [["30000.0", "4"], ["30000.1", "2"]]}), t0)
        for i in range(STEPS):
            t = t0 + i
            pu, u = u, u + 1
            add("depth", lambda x, u=u, pu=pu, t=t: _msg("depth@100ms", {
                "e": "depthUpdate", "E": x, "T": x, "U": u, "u": u, "pu": pu,
                "b": [["29999.9", str(5 + t % 4)]], "a": [["30000.0", str(4 + t % 3)]]}), t)
            if t % 5 == 0:
                add("aggTrade", lambda x, t=t: _msg("aggTrade", {
                    "e": "aggTrade", "E": x, "T": x, "a": 1000 + t,
                    "p": "29999.8" if t % 10 else "30000.1", "q": "50.0", "m": bool(t % 10)}), t)
            if t % 7 == 0:
                add("bookTicker", lambda x, u=u: _msg("bookTicker", {
                    "u": u, "E": x, "T": x, "b": "29999.9", "B": "5", "a": "30000.0", "A": "4"}), t)
        cols = {n: [r[i] for r in rows] for i, n in enumerate(RAW_SCHEMA.names)}
        p = root / "BTCUSDT" / "20231114" / f"seg-{rows[0][2]}-{seq:09d}-{session}.parquet"
        write_table_atomic(pa.table(cols, schema=RAW_SCHEMA), p)
        firsts.append(rows[0][2])
    return firsts


def new_spec(name="t", chunk_s=40, **kw) -> SV.PaperSpec:
    spec = SV.PaperSpec(name=name, chunk_s=chunk_s, created=time.time(), **kw)
    SV.save_spec(spec)
    return spec


# --------------------------------------------------------------------------------------------- source
def test_source_window_waits_for_enough_finished_data(home):
    firsts = make_stream(config.subdir("raw"), 6)               # 30 s recorded
    spec = new_spec(chunk_s=40)
    src = SV.RecordedSource(spec)
    assert src.latest_wall() == firsts[-1]
    assert src.window(firsts[0]) is None                         # < chunk_s of finished data
    make_stream(config.subdir("raw") / "x", 0)
    firsts = make_stream(config.subdir("raw"), 12)               # 60 s (same names are rewritten atomically)
    w = src.window(firsts[0])
    assert w == (firsts[0], firsts[0] + 40 * S)


def test_source_build_starts_with_book_and_contains_both_clocks(home):
    from hft.core import events as E
    firsts = make_stream(config.subdir("raw"), 12)
    src = SV.RecordedSource(new_spec())
    ev = src.build(firsts[4], firsts[8])                         # starts mid-stream: warm-up must carry a snapshot
    assert len(ev) > 0
    kinds = ev["ev"] & E.KIND_MASK
    assert (kinds == E.DEPTH_SNAPSHOT_EVENT).any()
    assert ((ev["ev"] & E.LOCAL_EVENT) != 0).any() and ((ev["ev"] & E.EXCH_EVENT) != 0).any()


# --------------------------------------------------------------------------------------------- paper service
def test_run_paper_chunks_persist_and_resume_without_gaps(home):
    firsts = make_stream(config.subdir("raw"), 20)               # 100 s recorded -> windows of 40 s
    spec = new_spec(chunk_s=40)
    spec.scan_wall_ns = firsts[0]
    SV.save_spec(spec)
    s1 = SV.run_paper("t", once=True, max_chunks=1)
    sp = SV.load_spec("t")
    assert s1["chunk"] == 1 and sp.scan_wall_ns == firsts[0] + 40 * S
    assert s1["status"] == "idle" and s1["ticks"] > 0
    cur1 = s1["cursor_ns"]
    s2 = SV.run_paper("t", once=True)                             # resume: engine state + scan position restored
    assert s2["chunk"] >= 2 and s2["cursor_ns"] > cur1 and s2["fills"] >= 1
    rows = [json.loads(l) for l in (SV.paper_dir("t") / "source.jsonl").read_text().splitlines()]
    assert [r["chunk"] for r in rows] == list(range(len(rows)))   # unique, ordered
    assert all(rows[i]["wall_to"] == rows[i + 1]["wall_from"] for i in range(len(rows) - 1))   # no gap, no overlap
    assert (SV.paper_dir("t") / "service.json").exists() is False


def test_fresh_run_starts_at_live_edge_not_epoch(home):
    firsts = make_stream(config.subdir("raw"), 8)
    new_spec(chunk_s=600)
    SV.run_paper("t", once=True)
    assert SV.load_spec("t").scan_wall_ns == firsts[-1]


def test_stop_file_stops_loop_cleanly(home, monkeypatch):
    make_stream(config.subdir("raw"), 4)
    new_spec(chunk_s=600)                                         # never enough data -> would poll forever

    def sleeper(_):
        (SV.paper_dir("t") / "stop").write_text("stop")

    monkeypatch.setattr(SV.time, "sleep", sleeper)
    out = SV.run_paper("t", poll_s=0.0)
    assert out["status"] in ("ready", "idle")


def test_source_chunks_replay_matches_for_verify(home):
    from hft.paper.engine import g5_verdict, replay_check
    firsts = make_stream(config.subdir("raw"), 20)
    spec = new_spec(chunk_s=40)
    spec.scan_wall_ns = firsts[0]
    SV.save_spec(spec)
    SV.run_paper("t", once=True)
    chunks = SV.source_chunks("t")
    assert len(chunks) >= 2
    eng = SV.make_engine(SV.load_spec("t"))
    div = replay_check(eng, chunks)
    v = g5_verdict(eng.summary(), div)
    eng.close()
    assert div["n_paper"] >= 1 and div["matched_frac"] == 1.0 and div["px_mismatch"] == 0
    assert v["checks"]["replay_divergence_ok"] is True and v["checks"]["no_halt_or_kill"] is True
    assert v["passed"] is False                                   # tiny synthetic run: not enough fills for G5


def test_profile_from_fills_accepts_dicts(home):
    fills = [{"fill_id": f"f{i}", "order_id": "", "ts": i, "side": 1 if i % 2 == 0 else -1,
              "px": 100.0 + (0.1 if i % 2 else 0.0), "qty": 1.0, "maker": True, "fee": 0.0, "client_order_id": f"c{i}",
              "strategy_id": "s", "local_ts": i} for i in range(40)]
    p = SV.profile_from_fills("s", fills, 3600e9, "test", capital=1000.0)
    assert p is not None


# --------------------------------------------------------------------------------------------- readiness / CLI
def _eval(home, overall, evidence, gates, name="eval-1.json"):
    d = {"strategy": "glft", "overall": overall, "evidence": evidence, "gates": gates, "span_hours": 1.0}
    (config.subdir("reports") / name).write_text(json.dumps(d))


def test_readiness_no_without_verdict(home):
    r = SV.readiness("glft")
    assert r["ready"] is False and r["actions"]


def test_readiness_no_for_legacy_and_fail_yes_for_pass(home):
    _eval(home, "NOT_EVIDENCE", False, {"G0": "PASS"})
    assert SV.readiness("glft")["ready"] is False
    time.sleep(0.02)
    _eval(home, "FAIL", True, {"G3": "FAIL"}, "eval-2.json")
    assert SV.readiness("glft")["ready"] is False
    time.sleep(0.02)
    _eval(home, "PASS", True, {"G0": "PASS", "G1": "PASS", "G2": "PASS", "G3": "PASS"}, "eval-3.json")
    assert SV.readiness("glft")["ready"] is True


def test_cli_paper_ready_exit_code(home, capsys):
    assert main(["paper", "ready"]) == 1
    assert "PAPER TRADING READY: NO" in capsys.readouterr().out
    _eval(home, "PASS", True, {"G0": "PASS", "G1": "PASS", "G2": "PASS", "G3": "PASS"})
    assert main(["paper", "ready"]) == 0


def test_cli_paper_start_refused_without_pass_and_force_is_recorded(home, capsys):
    assert main(["paper", "start", "--name", "p1"]) == 3
    assert SV.load_spec("p1") is None
    make_stream(config.subdir("raw"), 12)
    rc = main(["paper", "start", "--name", "p1", "--force", "unit test", "--foreground", "--once", "--chunk-s", "600"])
    assert rc == 0
    spec = SV.load_spec("p1")
    assert spec.forced == "unit test"


# --------------------------------------------------------------------------------------------- exports / report
def _paper_run(home) -> str:
    firsts = make_stream(config.subdir("raw"), 20)
    spec = new_spec("pr", chunk_s=40)
    spec.scan_wall_ns = firsts[0]
    SV.save_spec(spec)
    SV.run_paper("pr", once=True)
    return "pr"


def test_exports_equity_decisions_and_report(home):
    name = _paper_run(home)
    out = home / "exports"
    assert main(["export", "equity", "--name", name, "--format", "csv", "--out", str(out / "eq.csv")]) == 0
    assert (out / "eq.csv").read_text().count("\n") > 1
    assert main(["export", "decisions", "--format", "jsonl", "--out", str(out / "dec.jsonl")]) == 0
    lines = [json.loads(l) for l in (out / "dec.jsonl").read_text().splitlines()]
    assert lines and all("event" in r and r["stream"] == "decision" for r in lines)
    assert any(r.get("code") for r in lines)                      # the "why" is present
    assert main(["export", "fills", "--name", name, "--format", "parquet", "--out", str(out / "f.parquet")]) == 0
    import pyarrow.parquet as pq
    assert pq.read_table(out / "f.parquet").num_rows >= 1
    assert main(["report", "--name", name]) == 0
    html = (config.subdir("reports") / f"run-{name}.html").read_text(encoding="utf-8")
    assert "Why - reason codes" in html


def test_decisions_tail_and_paper_status_run(home, capsys):
    name = _paper_run(home)
    assert main(["paper", "decisions", "--name", name, "-n", "3"]) == 0
    assert "DECISION" in capsys.readouterr().out
    assert main(["paper", "status", "--name", name]) == 0
    assert main(["status"]) == 0
