"""`hft` command line. Every control surface of the platform lives here.

  hft status                     overall health (recorder, data, paper, gates)
  hft recorder start|stop|status|run
  hft logs tail <stream> [-f]    live, human-readable (decision stream shows WHY)
  hft export logs|fills|decisions|data ...
  hft verify                     run the test suite
  (later phases register more: replay, backtest, research, paper, report)
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from hft.core import config
from hft.obs import export as exp
from hft.obs.logs import STREAMS, logs_dir, read_stream
from hft.obs.render import render


# ---------------- recorder ----------------
def _status_file() -> Path:
    return config.subdir("state") / "recorder_status.json"


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _recorder_state() -> dict | None:
    f = _status_file()
    if not f.exists():
        return None
    try:
        st = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    st["alive"] = _pid_alive(st.get("pid", -1)) and (time.time() - f.stat().st_mtime) < 30
    return st


def cmd_recorder(a) -> int:
    if a.action == "run":
        from hft.data.recorder import run_recorder

        run_recorder()
        return 0
    if a.action == "start":
        st = _recorder_state()
        if st and st["alive"]:
            print(f"recorder already running (pid {st['pid']}, up {st['uptime_s']}s)")
            return 0
        logf = open(config.subdir("logs") / "recorder_stdout.txt", "a")
        flags = 0
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        p = subprocess.Popen([sys.executable, "-m", "hft", "recorder", "run"], stdout=logf, stderr=logf, stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        time.sleep(4)
        st = _recorder_state()
        print(f"recorder started (pid {p.pid}). connected={st and st.get('connected')}  data -> {config.subdir('raw')}")
        print("status: hft recorder status   |   stop: hft recorder stop")
        return 0
    if a.action == "stop":
        st = _recorder_state()
        if not st or not st["alive"]:
            print("recorder not running")
            return 0
        (config.subdir("state") / "recorder.stop").write_text("stop")
        for _ in range(30):
            time.sleep(1)
            if not _pid_alive(st["pid"]):
                print("recorder stopped cleanly (buffer flushed)")
                return 0
        print("recorder did not stop within 30s")
        return 1
    # status
    st = _recorder_state()
    if not st:
        print("recorder: never started")
        return 0
    print(f"recorder: {'RUNNING' if st['alive'] else 'NOT RUNNING'}  connected={st['connected']}  up={st['uptime_s']}s  last_msg_age={st['last_msg_age_s']}s")
    print(f"  rows={st['rows_written']} segments={st['segments_written']} bytes={st['bytes_written']/1e6:.1f}MB gaps={st['gaps']} reconnects={st['reconnects']}")
    print(f"  rtt p50/p95/max = {st['rtt_ms_p50']}/{st['rtt_ms_p95']}/{st['rtt_ms_max']} ms   clock offset(min-rtt) = {st['clock_offset_ms_minrtt']} ms")
    print(f"  disk free {st['disk_free_gb']} GB   last_error={st['last_error']}")
    return 0


# ---------------- logs ----------------
def cmd_logs(a) -> int:
    streams = STREAMS if a.stream == "all" else (a.stream,)
    recs = []
    for s in streams:
        recs.extend(read_stream(s))
    recs.sort(key=lambda r: r.get("ts_ns", 0))
    for r in recs[-a.n :]:
        print(render(r))
    if not a.follow:
        return 0
    pos = {}
    for s in streams:
        pos[s] = _stream_files_size(s)
    try:
        while True:
            time.sleep(0.5)
            new = []
            for s in streams:
                new.extend(_read_new(s, pos))
            for r in sorted(new, key=lambda r: r.get("ts_ns", 0)):
                print(render(r), flush=True)
    except KeyboardInterrupt:
        return 0


def _stream_files_size(stream: str) -> dict:
    d = logs_dir() / stream
    return {str(f): f.stat().st_size for f in d.glob("*.jsonl")} if d.exists() else {}


def _read_new(stream: str, pos: dict) -> list:
    out = []
    d = logs_dir() / stream
    if not d.exists():
        return out
    cur = pos[stream]
    for f in sorted(d.glob("*.jsonl")):
        key, size = str(f), f.stat().st_size
        off = cur.get(key, 0)
        if size > off:
            with open(f, "r", encoding="utf-8") as fh:
                fh.seek(off)
                for line in fh:
                    if line.endswith("\n"):
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            cur[key] = size
    return out


# ---------------- export ----------------
def cmd_export(a) -> int:
    out = Path(a.out) if a.out else None
    if a.what in ("logs", "decisions", "orders", "risk", "errors", "recorder", "system"):
        stream = "all" if a.what == "logs" else {"decisions": "decision"}.get(a.what, a.what)
        if out is None:
            out = config.subdir("exports") / f"logs_{a.what}{'_' + a.run_id if a.run_id else ''}.{a.format}"
        p = exp.export_logs(stream, a.format, a.since, a.until, out, a.run_id)
        print(f"exported -> {p}")
        return 0
    mod = importlib.import_module("hft.cli.export_data")
    return mod.export_data(a)


def cmd_verify(a) -> int:
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *a.args], cwd=config.PKG_ROOT)


def cmd_status(a) -> int:
    cmd_recorder(argparse.Namespace(action="status"))
    try:
        mod = importlib.import_module("hft.cli.overview")
        mod.overview()
    except ModuleNotFoundError:
        pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hft", description="HFT research & paper-trading platform")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="overall health")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("recorder", help="market data recorder")
    s.add_argument("action", choices=["start", "stop", "status", "run"])
    s.set_defaults(fn=cmd_recorder)

    s = sub.add_parser("logs", help="view logs")
    s.add_argument("action", choices=["tail"])
    s.add_argument("stream", nargs="?", default="all", choices=["all", *STREAMS])
    s.add_argument("-n", type=int, default=30)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser("export", help="export logs / data to csv|json|parquet")
    s.add_argument(
        "what",
        choices=[
            "logs", "decisions", "orders", "risk", "errors", "recorder", "system",
            "fills", "equity", "trades", "markouts", "data",
        ],
    )
    s.add_argument("--format", "-F", default="csv", choices=["csv", "json", "jsonl", "parquet"])
    s.add_argument("--since")
    s.add_argument("--until")
    s.add_argument("--run-id")
    s.add_argument("--out")
    s.add_argument("--name", default="paper", help="paper run or replay run name (fills/equity/markouts)")
    s.add_argument("--dataset", type=int, help="dataset id (trades/markouts/data)")
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("verify", help="run the test suite")
    s.add_argument("args", nargs="*")
    s.set_defaults(fn=cmd_verify)

    # later phases register their commands here
    for name in ("data", "replay", "research", "paper", "report", "ui", "api"):
        try:
            importlib.import_module(f"hft.cli.cmd_{name}").register(sub)
        except ModuleNotFoundError as e:
            if e.name != f"hft.cli.cmd_{name}":
                raise
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
