"""WebSocket push: the API tails the bot's log + status files and streams them to the browser. The bot is untouched."""
from __future__ import annotations

import asyncio
import json
import time
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from hft.api import auth, db
from hft.api.settings import get_settings
from hft.obs.logs import STREAMS
from hft.obs.render import render

router = APIRouter()


def live_snapshot() -> dict:
    """Cheap status block (no catalog/dataset scan) - recorder + every paper run."""
    from dataclasses import asdict

    from hft.cli.main import _recorder_state
    from hft.core import config
    from hft.paper import service as SV
    from hft.ui.server import _read_json

    paper, pdir = [], config.home() / "paper"
    for p in sorted(x for x in pdir.iterdir() if x.is_dir()) if pdir.exists() else []:
        spec = SV.load_spec(p.name)
        if spec is None:
            continue
        paper.append({"name": p.name, "strategy": spec.strategy, "status": _read_json(p / "status.json"),
                      "service": SV.service_state(p.name)})
    return {"now": time.time(), "recorder": _recorder_state(), "paper": paper}


def new_logs(cursor: int, streams: tuple[str, ...], run_id: str | None) -> tuple[list[dict], int]:
    from hft.ui.server import tail_stream

    recs: list[dict] = []
    for s in streams:
        recs += [r for r in tail_stream(s, 300, 400_000, run_id) if r.get("ts_ns", 0) > cursor]
    recs.sort(key=lambda r: r.get("ts_ns", 0))
    recs = recs[-300:]
    cur = max([cursor] + [r.get("ts_ns", 0) for r in recs])
    return [{"line": render(r), "rec": r} for r in recs], cur


def _origin_ok(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    if not origin:
        return True                                   # non-browser client; cookie auth still required
    host = ws.headers.get("host", "")
    return urlparse(origin).netloc == host or origin in get_settings().cors_list


@router.websocket("/ws/live")
async def live(ws: WebSocket) -> None:
    def authed() -> bool:
        with db.session() as s:
            return auth.user_from_token(s, ws.cookies.get(auth.COOKIE)) is not None

    if not _origin_ok(ws) or not await asyncio.to_thread(authed):
        await ws.close(code=4401)
        return
    await ws.accept()
    streams: tuple[str, ...] = ("decision", "orders", "risk", "errors")
    run_id: str | None = None
    cursor = int(time.time() * 1e9) - 60 * 10**9          # start with the last minute
    interval = max(0.25, get_settings().ws_push_interval_s)

    async def reader() -> None:
        nonlocal streams, run_id, cursor
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except json.JSONDecodeError:
                continue
            if isinstance(msg.get("streams"), list):
                streams = tuple(x for x in msg["streams"] if x in STREAMS) or streams
            if "run_id" in msg:
                run_id = msg["run_id"] or None
            if msg.get("replay"):
                cursor = 0

    task = asyncio.create_task(reader())
    try:
        while not task.done():
            snap = await asyncio.to_thread(live_snapshot)
            logs, cursor = await asyncio.to_thread(new_logs, cursor, streams, run_id)
            await ws.send_json({"type": "tick", **snap, "logs": logs})
            await asyncio.sleep(interval)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()
