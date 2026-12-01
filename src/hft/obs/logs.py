"""Structured JSONL logging with separate streams.

Streams (each its own daily-rotated file under <home>/logs/<stream>/):
  system    - lifecycle, config, warnings          (debugging)
  recorder  - connection state, gaps, latency, health
  decision  - WHY the bot held / quoted / bought / sold (inputs + reasoning + outcome)
  orders    - order lifecycle + fills
  risk      - vetoes, limit breaches, kill switch, halts
  errors    - exceptions with traceback

Every line: {"ts": iso, "ts_ns": int, "run_id": str, "stream": str, "component": str,
             "event": str, ...fields}. One JSON object per line => trivially exportable.
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from hft.core import config

_time_ns = time.time_ns   # bound at import: logging (class R) keeps working inside deny_wall_clock()
STREAMS = ("system", "recorder", "decision", "orders", "risk", "errors")

_lock = threading.Lock()
_run_id: str | None = None
_handles: dict[str, tuple[str, object]] = {}
_logs_dir_override: Path | None = None


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"


def set_run_id(run_id: str) -> None:
    global _run_id
    _run_id = run_id


def get_run_id() -> str:
    global _run_id
    if _run_id is None:
        _run_id = new_run_id("adhoc")
    return _run_id


def set_logs_dir(path: Path | None) -> None:
    """Redirect logs (used by tests and by isolated research runs)."""
    global _logs_dir_override
    with _lock:
        for _, (_, fh) in list(_handles.items()):
            try:
                fh.close()
            except Exception:
                pass
        _handles.clear()
        _logs_dir_override = path


def logs_dir() -> Path:
    if _logs_dir_override is not None:
        _logs_dir_override.mkdir(parents=True, exist_ok=True)
        return _logs_dir_override
    return config.subdir("logs")


def _fh(stream: str, day: str):
    cur = _handles.get(stream)
    if cur and cur[0] == day:
        return cur[1]
    if cur:
        try:
            cur[1].close()
        except Exception:
            pass
    d = logs_dir() / stream
    d.mkdir(parents=True, exist_ok=True)
    fh = open(d / f"{stream}-{day}.jsonl", "a", encoding="utf-8", buffering=1)
    _handles[stream] = (day, fh)
    return fh


def emit(stream: str, component: str, event: str, **fields) -> dict:
    now = _time_ns()
    rec = {
        "ts": datetime.fromtimestamp(now / 1e9, timezone.utc).isoformat(timespec="milliseconds"),
        "ts_ns": now,
        "run_id": get_run_id(),
        "stream": stream,
        "component": component,
        "event": event,
    }
    rec.update(fields)
    line = json.dumps(rec, default=str, separators=(",", ":"))
    day = rec["ts"][:10].replace("-", "")
    with _lock:
        try:
            _fh(stream, day).write(line + "\n")
        except (OSError, ValueError):
            # a stale/invalid handle (seen when started detached without a console) must never kill the bot: reopen once
            _handles.pop(stream, None)
            try:
                _fh(stream, day).write(line + "\n")
            except (OSError, ValueError):
                pass
    return rec


class Logger:
    def __init__(self, component: str):
        self.component = component

    def _e(self, stream, event, **kw):
        return emit(stream, self.component, event, **kw)

    def info(self, event, **kw):
        return self._e("system", event, level="INFO", **kw)

    def warn(self, event, **kw):
        return self._e("system", event, level="WARN", **kw)

    def error(self, event, exc: BaseException | None = None, **kw):
        if exc is not None:
            kw["error"] = repr(exc)
            kw["traceback"] = "".join(traceback.format_exception(exc))
        self._e("errors", event, level="ERROR", **kw)
        return self._e("system", event, level="ERROR", **{k: v for k, v in kw.items() if k != "traceback"})

    def recorder(self, event, **kw):
        return self._e("recorder", event, **kw)

    def decision(self, event, **kw):
        return self._e("decision", event, **kw)

    def order(self, event, **kw):
        return self._e("orders", event, **kw)

    def risk(self, event, **kw):
        return self._e("risk", event, **kw)


def get_logger(component: str) -> Logger:
    return Logger(component)


def read_stream(stream: str, since: str | None = None, until: str | None = None):
    """Yield parsed records from a stream, oldest first. since/until are ISO prefixes."""
    d = logs_dir() / stream
    if not d.exists():
        return
    for f in sorted(d.glob(f"{stream}-*.jsonl")):
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if since and rec.get("ts", "") < since:
                    continue
                if until and rec.get("ts", "") > until:
                    continue
                yield rec
