import json
import os
import subprocess
import sys

import pyarrow.parquet as pq
import pytest

from hft.obs import logs
from hft.obs.export import export_logs, export_records
from hft.obs.render import render
from hft.store.segments import SegmentWriter


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HFT_HOME", str(tmp_path))
    logs.set_logs_dir(tmp_path / "logs")
    yield tmp_path


def test_segment_writer_atomic_and_lossless(tmp_path):
    w = SegmentWriter(tmp_path, "BTCUSDT", "s1", 30, 100)
    for i in range(10):
        w.add(i, 1_700_000_000_000_000_000 + i, i, "depth", json.dumps({"u": i}))
    p = w.flush()
    assert p.exists() and not list(tmp_path.rglob("*.tmp"))
    t = pq.read_table(p).to_pylist()
    assert [r["seq"] for r in t] == list(range(10))
    assert json.loads(t[3]["payload"]) == {"u": 3}  # payload untouched


def test_segment_due_by_rows(tmp_path):
    w = SegmentWriter(tmp_path, "X", "s", 999, 3)
    for i in range(3):
        w.add(i, 1_700_000_000_000_000_000, i, "a", "{}")
    assert w.due()


def test_logs_roundtrip_and_export(home):
    log = logs.get_logger("t")
    logs.set_run_id("run-1")
    log.decision("hold", why="spread too tight", inputs={"spread_bps": 0.4})
    log.order("submit", oid="a1", side="buy")
    recs = list(logs.read_stream("decision"))
    assert recs and recs[0]["why"] == "spread too tight"
    assert "why:" in render(recs[0])
    for fmt in ("csv", "json", "jsonl", "parquet"):
        out = export_logs("decision", fmt, out=home / f"d.{fmt}")
        assert out.exists() and out.stat().st_size > 0
    assert export_logs("all", "csv", run_id="run-1", out=home / "all.csv").exists()


def test_export_mixed_types_parquet(tmp_path):
    out = export_records([{"a": 1}, {"a": "x"}, {"a": None, "b": [1, 2]}], tmp_path / "m.parquet", "parquet")
    assert pq.read_table(out).num_rows == 3


def test_cli_smoke(home):
    env = dict(os.environ, HFT_HOME=str(home))
    r = subprocess.run([sys.executable, "-m", "hft", "status"], capture_output=True, text=True, env=env)
    assert r.returncode == 0
