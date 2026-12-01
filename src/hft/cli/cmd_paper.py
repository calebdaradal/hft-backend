"""hft paper start|run|stop|status|resume|reset-kill|decisions|verify|ready : paper trading control."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from hft.core import config
from hft.obs.logs import read_stream
from hft.obs.render import render
from hft.paper import service as SV


def _print_ready(r: dict) -> None:
    print("PAPER TRADING READY: " + ("YES" if r["ready"] else "NO"))
    for k, v in r["checks"].items():
        print(f"  [{'x' if v else ' '}] {k}")
    for a in r["actions"]:
        print(f"  -> {a}")


def _status(name: str) -> dict | None:
    p = SV.paper_dir(name) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def print_status(name: str) -> None:
    spec, st, svc = SV.load_spec(name), _status(name), SV.service_state(name)
    if spec is None:
        print(f"paper '{name}': not created (hft paper start)")
        return
    print(f"paper '{name}': service {'RUNNING' if svc['alive'] else 'NOT RUNNING'}  strategy={spec.strategy} "
          f"queue={spec.queue} capital={spec.capital}" + (f"  FORCED: {spec.forced}" if spec.forced else ""))
    if st:
        print(f"  status={st['status']} {st['reason']}  monitor={st['monitor']}  chunk={st['chunk']} ticks={st['ticks']}")
        print(f"  equity={st['equity']:.2f} pnl={st['pnl']:+.4f} position={st['position']:.4f} fills={st['fills']} "
              f"fees={st['fees']:.4f} realized_net={st['realized_net']:+.4f}")
        print(f"  decisions={st['decisions']}  kills={st['kills']}")
        for d in st.get("last_decisions", [])[-3:]:
            print(f"  last: {d}")
    else:
        print("  no data processed yet (waiting for a full chunk of recorded data)")


def _spawn(name: str) -> int:
    logf = open(config.subdir("logs") / "paper_stdout.txt", "a")
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    p = subprocess.Popen([sys.executable, "-m", "hft", "paper", "run", "--name", name], stdout=logf, stderr=logf,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    time.sleep(3)
    return p.pid


def cmd_paper(a) -> int:
    act = a.action
    if act == "ready":
        r = SV.readiness(a.strategy)
        _print_ready(r)
        return 0 if r["ready"] else 1
    if act == "start":
        spec = SV.load_spec(a.name)
        if spec is not None and SV.service_state(a.name)["alive"]:
            print(f"paper '{a.name}' already running")
            return 0
        if spec is None:
            r = SV.readiness(a.strategy)
            if not r["ready"]:
                if not a.force:
                    _print_ready(r)
                    print('\nREFUSED. Override (logged, marks the run FORCED): --force "reason"')
                    return 3
                print(f"WARNING: forced start without a passing research verdict: {a.force}")
            spec = SV.PaperSpec(name=a.name, strategy=a.strategy, queue=a.queue, capital=a.capital,
                                chunk_s=a.chunk_s, forced=(a.force or "") if not r["ready"] else "", created=time.time())
            spec = SV.freeze_clock(spec)
            SV.save_spec(spec)
        if a.foreground:
            SV.run_paper(a.name, once=a.once, max_chunks=a.max_chunks)
            print_status(a.name)
            return 0
        pid = _spawn(a.name)
        print(f"paper '{a.name}' started (pid {pid}). status: hft paper status | why: hft paper decisions -f | stop: hft paper stop")
        return 0
    if act == "resume":
        if SV.load_spec(a.name) is None:
            print(f"no paper run '{a.name}'")
            return 1
        if SV.service_state(a.name)["alive"]:
            print("already running")
            return 0
        print(f"resumed (pid {_spawn(a.name)})")
        return 0
    if act == "run":
        SV.run_paper(a.name, once=a.once, max_chunks=a.max_chunks)
        return 0
    if act == "stop":
        svc = SV.service_state(a.name)
        if not svc["alive"]:
            print("not running")
            return 0
        (SV.paper_dir(a.name) / "stop").write_text("stop")
        for _ in range(60):
            time.sleep(1)
            if not SV.service_state(a.name)["alive"]:
                print("stopped cleanly (state saved; `hft paper resume` continues)")
                return 0
        print("did not stop within 60s (it finishes the current chunk first)")
        return 1
    if act == "status":
        print_status(a.name)
        return 0
    if act == "reset-kill":
        if not a.note:
            print('needs --note "why it is safe to resume"')
            return 2
        spec = SV.load_spec(a.name)
        if spec is None or SV.service_state(a.name)["alive"]:
            print("run missing or still running (stop it first)")
            return 1
        eng = SV.make_engine(spec)
        eng.reset_stop(a.note)
        eng.close()
        print("kill/halt cleared (logged). `hft paper resume` to continue")
        return 0
    if act == "decisions":
        st = _status(a.name)
        rid = st["run_id"] if st else None
        recs = [r for r in read_stream("decision") if rid is None or r.get("run_id") == rid]
        for r in recs[-a.n:]:
            print(render(r))
        if a.follow:
            seen = len(recs)
            try:
                while True:
                    time.sleep(1)
                    recs = [r for r in read_stream("decision") if rid is None or r.get("run_id") == rid]
                    for r in recs[seen:]:
                        print(render(r), flush=True)
                    seen = len(recs)
            except KeyboardInterrupt:
                pass
        return 0
    if act == "verify":
        from hft.paper.engine import g5_verdict, replay_check

        spec = SV.load_spec(a.name)
        if spec is None:
            print(f"no paper run '{a.name}'")
            return 1
        eng = SV.make_engine(spec)
        chunks = SV.source_chunks(a.name)
        div = replay_check(eng, chunks) if chunks else None
        v = g5_verdict(eng.summary(), div)
        eng.close()
        print(json.dumps({"divergence": div, "g5": v}, indent=1, default=str))
        return 0 if v["passed"] else 1
    return 1


def register(sub) -> None:
    s = sub.add_parser("paper", help="paper trading (recorded-data, restart-safe)")
    s.add_argument("action", choices=["start", "run", "stop", "status", "resume", "reset-kill", "decisions", "verify", "ready"])
    s.add_argument("--name", default="paper")
    s.add_argument("--strategy", default="glft", choices=["glft", "imbalance"])
    s.add_argument("--queue", default="risk_adverse")
    s.add_argument("--capital", type=float, default=1000.0, help="paper money (USDT)")
    s.add_argument("--chunk-s", type=int, default=600)
    s.add_argument("--force", metavar="REASON", help="start without a PASS research verdict (logged)")
    s.add_argument("--foreground", action="store_true")
    s.add_argument("--once", action="store_true", help="process available data then exit")
    s.add_argument("--max-chunks", type=int)
    s.add_argument("--note", help="operator note (reset-kill)")
    s.add_argument("-n", type=int, default=30)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_paper)
