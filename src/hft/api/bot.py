"""Bot lifecycle for the control plane: start/stop the recorder and paper services, report health with a diagnosis, and a
supervisor that keeps whatever the operator switched ON alive (restart with exponential backoff, kill hung processes).

The bot itself is untouched: the recorder and paper services stay independent detached processes. This module only
spawns them (hft.core.proc.spawn_detached), writes their stop files and watches their status files.

Desired state (what the operator wants) lives in `<home>/state/bot_desired.json`:
    {"recorder": true, "paper": {"paper": true}}
Start => desired on. Stop => desired off (so the supervisor never fights a deliberate stop).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque

from hft.api import params
from hft.core import config
from hft.core.proc import spawn_detached

log = logging.getLogger("hft.api.bot")

REC_STALE_S = 30            # recorder status file older than this => not alive (see cli.main._recorder_state)
REC_HUNG_S = 120            # pid alive but no status update for this long => hung, kill + restart
PAPER_HUNG_S = 900          # same rule as paper.service.service_state
RESET_AFTER_S = 120         # alive this long => the restart counter resets
STOPPED = ("killed", "halted", "paused", "capital_breach", "ruin")

_lock = threading.RLock()
_events: deque[dict] = deque(maxlen=60)
_bo: dict[str, dict] = {}                   # key -> {"n": spawns in a row, "next": earliest next try, "error": str|None, "since": ts}
_thread: threading.Thread | None = None
_stop = threading.Event()
_last_tick = 0.0


def _event(level: str, msg: str) -> None:
    _events.append({"ts": time.time(), "level": level, "msg": msg})
    getattr(log, "warning" if level == "warn" else "error" if level == "error" else "info")(msg)


# ------------------------------------------------------------------------------------------------ desired state
def _desired_file():
    return config.subdir("state") / "bot_desired.json"


def _recorder_state() -> dict | None:
    from hft.cli.main import _recorder_state as rs
    return rs()


def desired() -> dict:
    with _lock:
        f = _desired_file()
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            return {"recorder": bool(d.get("recorder")), "paper": {k: bool(v) for k, v in (d.get("paper") or {}).items()}}
        except (OSError, ValueError):
            pass
        # first run: adopt whatever is running right now instead of auto-starting old runs
        rec = _recorder_state()
        d = {"recorder": bool(rec and rec.get("alive")), "paper": {n: True for n in _paper_names() if _paper_svc(n).get("alive")}}
        _save(d)
        return d


def _save(d: dict) -> None:
    f = _desired_file()
    with _lock:
        tmp = f.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(d), encoding="utf-8")
            os.replace(tmp, f)
        finally:
            tmp.unlink(missing_ok=True)


def set_desired(kind: str, on: bool, name: str = "") -> None:
    with _lock:
        d = desired()
        if kind == "recorder":
            d["recorder"] = on
        else:
            d["paper"][name] = on
        _save(d)


# ------------------------------------------------------------------------------------------------ process helpers
def _paper_names() -> list[str]:
    from hft.paper import service as SV
    pdir = config.home() / "paper"
    return sorted(p.name for p in pdir.iterdir() if p.is_dir() and SV.load_spec(p.name) is not None) if pdir.exists() else []


def _paper_svc(name: str) -> dict:
    from hft.paper import service as SV
    try:
        return SV.service_state(name)
    except Exception:  # noqa: BLE001  (corrupt service.json)
        return {"alive": False}


def _paper_status(name: str) -> dict | None:
    from hft.paper import service as SV
    try:
        return json.loads((SV.paper_dir(name) / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    from hft.cli.main import _pid_alive as pa
    return pa(pid)


def _is_hft_proc(pid: int) -> bool:
    """Guard against PID reuse: only ever kill a process whose command line is `... -m hft ...`."""
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"],
                                 capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW).stdout
        else:
            with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
                out = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return False
    return "-m hft" in out


def _kill(pid: int) -> None:
    if not _is_hft_proc(pid):
        _event("warn", f"pid {pid} is not an hft process (stale pid file); not killing it")
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=15,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.kill(pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass


# ------------------------------------------------------------------------------------------------ start / stop
def start_recorder() -> str:
    with _lock:
        st = _recorder_state()
        if st and st.get("alive"):
            return f"recorder already running (pid {st.get('pid')})"
        if st and st.get("pid") and _pid_alive(st["pid"]):
            _kill(st["pid"])                          # hung (status file stale but process alive)
            time.sleep(1)
        (config.subdir("state") / "recorder.stop").unlink(missing_ok=True)      # a leftover stop file would end it at once
        pid = spawn_detached(["recorder", "run"], config.subdir("logs") / "recorder_stdout.txt", settle_s=4)
        _event("info", f"recorder started (pid {pid})")
        return f"recorder started (pid {pid})"


def stop_recorder() -> str:
    with _lock:
        st = _recorder_state()
        if not st or not st.get("alive"):
            if st and st.get("pid") and _pid_alive(st["pid"]):
                _kill(st["pid"])
                return "recorder was hung; killed"
            return "recorder not running"
        (config.subdir("state") / "recorder.stop").write_text("stop")
        _event("info", "recorder stop requested (it flushes its buffer first)")
        return "recorder stop requested (flushing buffer, takes a few seconds)"


def start_paper(name: str) -> str:
    from hft.paper import service as SV
    with _lock:
        if SV.load_spec(name) is None:
            raise ValueError(f"no paper run '{name}' (create it from the Paper page first)")
        svc = _paper_svc(name)
        if svc.get("alive"):
            return f"paper '{name}' already running (pid {svc.get('pid')})"
        if svc.get("pid") and _pid_alive(int(svc["pid"])):
            _kill(int(svc["pid"]))                   # hung (heartbeat stale but process alive)
            time.sleep(1)
        (SV.paper_dir(name) / "stop").unlink(missing_ok=True)
        pid = spawn_detached(["paper", "run", "--name", name], config.subdir("logs") / "paper_stdout.txt",
                             env=params.env_for(name))
        _event("info", f"paper '{name}' started (pid {pid})")
        return f"paper '{name}' started (pid {pid})"


def stop_paper(name: str) -> str:
    from hft.paper import service as SV
    with _lock:
        svc = _paper_svc(name)
        if not svc.get("alive"):
            if svc.get("pid") and _pid_alive(int(svc["pid"])):
                _kill(int(svc["pid"]))
                return f"paper '{name}' was hung; killed"
            return f"paper '{name}' not running"
        (SV.paper_dir(name) / "stop").write_text("stop")
        _event("info", f"paper '{name}' stop requested (finishes the current chunk, state is saved)")
        return f"paper '{name}' stop requested (finishes the current chunk first)"


def turn_on(kind: str, name: str = "") -> str:
    """Operator pressed Start/Resume: remember it, start it now, let the supervisor keep it up."""
    set_desired(kind, True, name)
    key = "recorder" if kind == "recorder" else f"paper:{name}"
    _bo.pop(key, None)
    return start_recorder() if kind == "recorder" else start_paper(name)


def turn_off(kind: str, name: str = "") -> str:
    set_desired(kind, False, name)
    return stop_recorder() if kind == "recorder" else stop_paper(name)


def restart_recorder() -> str:
    set_desired("recorder", True)
    st = _recorder_state()
    if st and st.get("alive"):
        stop_recorder()
        for _ in range(35):
            time.sleep(1)
            if not _pid_alive(st["pid"]):
                break
        else:
            _kill(st["pid"])
    return start_recorder()


def note_started(name: str) -> None:
    """A fresh paper run was created via the legacy job path: switch it ON and give it time to write its heartbeat."""
    set_desired("paper", True, name)
    b = _bo.setdefault(f"paper:{name}", {"n": 0, "next": 0.0, "error": None, "since": 0.0})
    b["next"] = time.time() + 60


# ------------------------------------------------------------------------------------------------ health
def _writable() -> str | None:
    try:
        p = config.subdir("state") / ".write_test"
        p.write_text("x")
        p.unlink(missing_ok=True)
        return None
    except OSError as e:
        return f"cannot write to {config.home()}: {e}"


def health() -> dict:
    """One structured answer to 'is the bot OK, and if not, why'."""
    from hft.api import db
    now = time.time()
    des = desired()
    rec = _recorder_state()
    rec_alive = bool(rec and rec.get("alive"))
    issues: list[dict] = []

    def issue(level: str, code: str, msg: str) -> None:
        issues.append({"level": level, "code": code, "msg": msg})

    if (e := _writable()):
        issue("error", "home_not_writable", e)
    if not db.ping():
        issue("error", "db_down", "database is unreachable (logins, jobs and presets will fail)")

    r_out = {"desired": des["recorder"], "alive": rec_alive, "pid": rec.get("pid") if rec else None,
             "connected": rec.get("connected") if rec else None, "uptime_s": rec.get("uptime_s") if rec else None,
             "last_msg_age_s": rec.get("last_msg_age_s") if rec else None, "last_error": rec.get("last_error") if rec else None,
             "restarts": _bo.get("recorder", {}).get("n", 0), "retry_error": _bo.get("recorder", {}).get("error")}
    if des["recorder"] and not rec_alive:
        issue("error", "recorder_down", "Recorder is switched ON but not running"
              + (f" (last error: {rec['last_error']})" if rec and rec.get("last_error") else "")
              + ("; the supervisor will retry" if _supervising() else "; the supervisor is off, press Start"))
    elif not des["recorder"] and not rec_alive:
        issue("warn", "recorder_off", "Recorder is off: no new market data is being recorded")
    elif rec_alive and rec and not rec.get("connected"):
        issue("warn", "recorder_disconnected", "Recorder is running but not connected to the exchange (reconnecting)")
    elif rec_alive and rec and (rec.get("last_msg_age_s") or 0) > 30:
        issue("warn", "recorder_silent", f"Recorder connected but no message for {rec.get('last_msg_age_s')} s")

    papers = []
    for n in _paper_names():
        svc, st = _paper_svc(n), _paper_status(n)
        alive, want = bool(svc.get("alive")), des["paper"].get(n, False)
        status = (st or {}).get("status")
        item = {"name": n, "desired": want, "alive": alive, "pid": svc.get("pid"), "status": status,
                "reason": (st or {}).get("reason"), "heartbeat_age_s": round(now - svc["heartbeat"], 1) if svc.get("heartbeat") else None,
                "restarts": _bo.get(f"paper:{n}", {}).get("n", 0), "retry_error": _bo.get(f"paper:{n}", {}).get("error")}
        papers.append(item)
        if status in STOPPED:
            issue("warn", "paper_stopped_by_engine", f"Paper '{n}' stopped itself: {status} - {(st or {}).get('reason')}. "
                  "Clear the kill switch on the Paper page, then resume")
        elif want and not alive:
            issue("error", "paper_down", f"Paper '{n}' is switched ON but not running"
                  + ("; the supervisor will retry" if _supervising() else "; the supervisor is off, press Resume"))
        elif alive and not rec_alive:
            issue("warn", "paper_starved", f"Paper '{n}' is running but the recorder is not: it has no new data to trade on")

    sup = supervisor_info()
    if des["recorder"] or any(des["paper"].values()):
        if not sup["running"]:
            issue("warn", "supervisor_off", "Supervisor is not running: crashed bots will NOT restart automatically")
    ok = not any(i["level"] == "error" for i in issues)
    return {"ok": ok, "now": now, "issues": issues, "recorder": r_out, "paper": papers, "supervisor": sup, "events": list(_events)[-20:]}


# ------------------------------------------------------------------------------------------------ supervisor
def _supervising() -> bool:
    return _thread is not None and _thread.is_alive()


def supervisor_info() -> dict:
    return {"enabled": _thread is not None, "running": _supervising(),
            "last_tick_age_s": round(time.time() - _last_tick, 1) if _last_tick else None}


def _ensure(key: str, alive: bool, spawn, hung_pid: int | None, hung: bool) -> None:
    b = _bo.setdefault(key, {"n": 0, "next": 0.0, "error": None, "since": 0.0})
    now = time.time()
    if alive:
        b["since"] = b["since"] or now
        if b["n"] and now - b["since"] > RESET_AFTER_S:
            b.update(n=0, error=None)
        return
    b["since"] = 0.0
    if now < b["next"]:
        return
    if hung and hung_pid:
        _event("warn", f"{key} is hung (pid {hung_pid}); killing it")
        _kill(hung_pid)
    b["n"] += 1
    b["next"] = now + min(300.0, 10.0 * 2 ** (b["n"] - 1))
    try:
        _event("warn", f"{key} is down; restarting (attempt {b['n']})")
        spawn()
        b["error"] = None
    except (SystemExit, Exception) as e:  # noqa: BLE001
        b["error"] = str(e)[-600:]
        _event("error", f"{key} failed to start: {str(e)[-300:]}")


def tick() -> None:
    global _last_tick
    des = desired()
    with _lock:
        if des["recorder"]:
            rec = _recorder_state()
            pid = rec.get("pid") if rec else None
            hung = bool(rec and pid and not rec.get("alive") and _pid_alive(pid) and rec.get("uptime_s") is not None)
            if hung:
                try:
                    from hft.cli.main import _status_file
                    hung = time.time() - _status_file().stat().st_mtime > REC_HUNG_S
                except OSError:
                    hung = False
            _ensure("recorder", bool(rec and rec.get("alive")), start_recorder, pid, hung)
        for n, want in des["paper"].items():
            if not want:
                continue
            svc, st = _paper_svc(n), _paper_status(n)
            if (st or {}).get("status") in STOPPED:
                continue                              # the engine stopped itself on purpose; needs the operator
            if n not in _paper_names():
                continue
            pid = int(svc["pid"]) if svc.get("pid") else None
            hung = bool(pid and not svc.get("alive") and _pid_alive(pid))
            _ensure(f"paper:{n}", bool(svc.get("alive")), lambda n=n: start_paper(n), pid, hung)
    _last_tick = time.time()


def _loop(interval: float) -> None:
    while not _stop.wait(interval):
        try:
            tick()
        except Exception as e:  # noqa: BLE001  (the supervisor must never die)
            _event("error", f"supervisor tick failed: {e}")


def start_supervisor(interval: float = 10.0) -> None:
    global _thread
    if _supervising():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, args=(interval,), daemon=True, name="bot-supervisor")
    _thread.start()
    _event("info", f"supervisor started (every {interval:g}s)")


def stop_supervisor() -> None:
    _stop.set()
