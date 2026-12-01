"""Persistent background jobs: every action runs the real `hft` CLI as a subprocess; status/output live in the DB so
they survive an API restart (jobs that were still running when the API died are marked failed on startup)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

from sqlalchemy import select, update

from hft.api import db
from hft.api.models import Job
from hft.core import config

OUT_CAP = 60000
FLUSH_S = 1.0


def _progress(job: dict, line: str) -> None:
    """'@@PROGRESS|<0..1 or -1>|<label>'. ETA is measured from the first real movement of the fraction."""
    try:
        _, f, label = line.rstrip("\r\n").split("|", 2)
        f, now = float(f), time.time()
    except ValueError:
        return
    if f < 0:
        job["progress"] = {"frac": None, "label": label, "eta": None}
        return
    base = job.get("_base")
    if base is None:
        job["_base"] = [now, f, False]
    elif not base[2] and f > base[1]:
        job["_base"] = [now, f, True]
    elif base[2] and f > base[1] and now > base[0]:
        job["progress"] = {"frac": f, "label": label, "eta": (1.0 - f) * (now - base[0]) / (f - base[1])}
        return
    job["progress"] = {"frac": f, "label": label, "eta": None}


def to_dict(j: Job, with_output: bool = True) -> dict:
    d = {"id": j.id, "title": j.title, "action": j.action, "cmd": j.cmd, "status": j.status, "started": j.started,
         "ended": j.ended, "code": j.code, "username": j.username,
         "progress": json.loads(j.progress_json) if j.progress_json else None}
    if with_output:
        d["output"] = j.output
    return d


def recover_orphans() -> int:
    with db.session() as s:
        res = s.execute(update(Job).where(Job.status == "running")
                        .values(status="failed", ended=time.time(), code=-1))
        return res.rowcount or 0


def listing(limit: int = 30) -> list[dict]:
    with db.session() as s:
        return [to_dict(j, with_output=False) for j in s.scalars(select(Job).order_by(Job.id.desc()).limit(limit))]


def get(jid: int) -> dict | None:
    with db.session() as s:
        j = s.get(Job, jid)
        return to_dict(j) if j else None


def run(title: str, args: list[str], action: str = "", username: str = "", env: dict | None = None) -> int:
    with db.session() as s:
        j = Job(title=title, action=action, cmd="hft " + " ".join(args), status="running", started=time.time(), username=username)
        s.add(j)
        s.flush()
        jid = j.id
    threading.Thread(target=_go, args=(jid, args, env), daemon=True, name=f"job-{jid}").start()
    return jid


def call(title: str, fn, action: str = "", username: str = "") -> int:
    """Run a Python callable as a job (output = what it returns)."""
    with db.session() as s:
        j = Job(title=title, action=action, cmd="api", status="running", started=time.time(), username=username)
        s.add(j)
        s.flush()
        jid = j.id

    def go() -> None:
        out, code = "", 0
        try:
            out = str(fn() or "")
        except Exception as e:  # noqa: BLE001
            out, code = f"ERROR: {e}", 1
        _finish(jid, out, None, code)

    threading.Thread(target=go, daemon=True, name=f"job-{jid}").start()
    return jid


def _flush(jid: int, out: str, progress: dict | None) -> None:
    with db.session() as s:
        s.execute(update(Job).where(Job.id == jid).values(output=out, progress_json=json.dumps(progress) if progress else ""))


def _finish(jid: int, out: str, progress: dict | None, code: int) -> None:
    with db.session() as s:
        s.execute(update(Job).where(Job.id == jid).values(
            output=out, progress_json=json.dumps(progress) if progress else "", status="done" if code == 0 else "failed",
            code=code, ended=time.time()))


def _go(jid: int, args: list[str], extra_env: dict | None) -> None:
    job: dict = {}
    out, code, last = "", 1, 0.0
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = {**os.environ, **(extra_env or {})}
        cfg_path = env.get("HFT_CONFIG")
        if cfg_path and not os.path.exists(cfg_path):
            env.pop("HFT_CONFIG")        # a dangling override path would crash every bot process at startup
        p = subprocess.Popen([sys.executable, "-m", "hft", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                             cwd=str(config.PKG_ROOT), creationflags=flags, env=env)
        assert p.stdout is not None
        for line in p.stdout:
            if line.startswith("@@PROGRESS|"):
                _progress(job, line)
            else:
                out = (out + line)[-OUT_CAP:]
            if time.time() - last >= FLUSH_S:
                last = time.time()
                _flush(jid, out, job.get("progress"))
        code = p.wait()
    except Exception as e:  # noqa: BLE001
        out += f"\nAPI error: {e}"
    _finish(jid, out, job.get("progress"), code)
