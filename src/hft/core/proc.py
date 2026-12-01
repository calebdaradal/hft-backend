"""Detached background processes (recorder / paper service) that outlive the process that started them."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def spawn_detached(args: list[str], log_path: Path, settle_s: float = 3.0, env: dict | None = None) -> int:
    """Start `python -m hft <args>` detached, logging to `log_path`. Raises SystemExit (with the log tail) if it
    dies during startup, instead of reporting a phantom pid.

    Windows: CREATE_NO_WINDOW (own hidden console) + NEW_PROCESS_GROUP. DETACHED_PROCESS is deliberately NOT used: it
    cannot be combined with CREATE_NO_WINDOW and, when the parent itself has no console (the API's job runner), the
    child ended up with invalid std handles and exited with code 120 before logging anything.
    """
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full = {**os.environ, **(env or {}), "HFT_STDIO_LOG": str(log_path)}
    cfg = full.get("HFT_CONFIG")
    if cfg and not os.path.exists(cfg):
        full.pop("HFT_CONFIG")                       # a dangling override path would crash the child at startup
    p = subprocess.Popen([sys.executable, "-m", "hft", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True,
                         start_new_session=(os.name != "nt"), env=full)
    time.sleep(settle_s)
    rc = p.poll()
    if rc is not None:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise SystemExit(f"`hft {' '.join(args)}` exited during startup (code {rc}). Log tail:\n{tail}")
    return p.pid
