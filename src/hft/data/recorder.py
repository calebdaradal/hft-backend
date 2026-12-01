"""Phase-0 market data recorder (separate process, D8/D14/D15).

Records raw exchange payloads untouched, each stamped with local wall + monotonic receipt time:
  depth diffs (@100ms) + periodic/ on-gap REST snapshots, aggTrade (aggressor side), bookTicker,
  markPrice (+funding), forceOrder (liquidations). Plus __marker__ (connect/disconnect/gap) and
  __probe__ (REST RTT + server clock offset) rows. Nothing is derived here; the normalizer does that.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import statistics
import time
from collections import Counter, deque
from datetime import datetime, timezone

import httpx
import websockets

from hft.core import config
from hft.core.config import cfg
from hft.obs.logs import get_logger, new_run_id, set_run_id
from hft.store.segments import SegmentWriter

REST = "https://fapi.binance.com"
WS = "wss://fstream.binance.com"
CONNS = ("public", "market")


def prevent_sleep() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False


class Recorder:
    def __init__(self, symbol: str | None = None):
        self.symbol = (symbol or cfg("market", "symbol", "BTCUSDT")).upper()
        self.sym = self.symbol.lower()
        r = config.load_config()["recorder"]
        self.r = r
        self.session = new_run_id("rec")
        set_run_id(self.session)
        self.log = get_logger("recorder")
        self.state_dir = config.subdir("state")
        self.raw_root = config.subdir("raw")
        self.stop_file = self.state_dir / "recorder.stop"
        self.status_file = self.state_dir / "recorder_status.json"
        self.writer = SegmentWriter(self.raw_root, self.symbol, self.session, r["segment_seconds"], r["segment_max_rows"])
        self.seq = 0
        self.counts: Counter = Counter()
        self.last_msg_mono = time.monotonic()
        self.started = time.time()
        self.gaps = 0
        self.reconnects = 0
        self.last_depth_u: int | None = None
        self.rtts: deque = deque(maxlen=200)
        self.offsets: deque = deque(maxlen=200)
        self.connected = False
        self.conn_up = {c: False for c in CONNS}
        self.last_error: str | None = None
        self.snapshot_pending = False
        self.flush_errors = 0

    # ---------- raw row ----------
    def put(self, stream: str, payload: str, wall_ns: int | None = None, mono_ns: int | None = None) -> None:
        wall_ns = time.time_ns() if wall_ns is None else wall_ns
        mono_ns = time.monotonic_ns() if mono_ns is None else mono_ns
        self.seq += 1
        self.writer.add(self.seq, wall_ns, mono_ns, stream, payload)
        self.counts[stream] += 1

    def marker(self, kind: str, **kw) -> None:
        self.put("__marker__", json.dumps({"kind": kind, **kw}, separators=(",", ":")))
        self.log.recorder(kind, **kw)

    # ---------- tasks ----------
    async def snapshot(self, client: httpx.AsyncClient, reason: str) -> None:
        t0_wall, t0 = time.time_ns(), time.monotonic_ns()
        try:
            resp = await client.get(f"{REST}/fapi/v1/depth", params={"symbol": self.symbol, "limit": self.r["snapshot_limit"]}, timeout=10)
            resp.raise_for_status()
            wall, mono = time.time_ns(), time.monotonic_ns()
            self.put("__snapshot__", resp.text, wall, mono)
            self.marker("snapshot", reason=reason, req_wall_ns=t0_wall, req_mono_ns=t0, rtt_ms=(mono - t0) / 1e6)
        except Exception as e:  # snapshot failure must not kill recording; the normalizer sees the gap
            self.last_error = f"snapshot: {e!r}"
            self.log.error("snapshot_failed", exc=e, reason=reason)

    async def probe_loop(self, client: httpx.AsyncClient) -> None:
        while True:
            try:
                t_send, m_send = time.time_ns(), time.monotonic_ns()
                resp = await client.get(f"{REST}/fapi/v1/time", timeout=5)
                t_recv, m_recv = time.time_ns(), time.monotonic_ns()
                server_ms = resp.json()["serverTime"]
                rtt_ms = (m_recv - m_send) / 1e6
                offset_ms = server_ms - ((t_send + t_recv) / 2) / 1e6  # NTP-style (spec 4.3)
                self.rtts.append(rtt_ms)
                self.offsets.append((rtt_ms, offset_ms))
                self.put("__probe__", json.dumps({"rtt_ms": rtt_ms, "offset_ms": offset_ms, "server_ms": server_ms, "t_send_ns": t_send, "t_recv_ns": t_recv}))
                self.log.recorder("probe", rtt_ms=round(rtt_ms, 2), offset_ms=round(offset_ms, 2))
            except Exception as e:
                self.last_error = f"probe: {e!r}"
                self.log.warn("probe_failed", error=repr(e))
            await asyncio.sleep(self.r["probe_interval_s"])

    async def snapshot_loop(self, client: httpx.AsyncClient) -> None:
        while True:
            await asyncio.sleep(self.r["snapshot_interval_s"])
            if self.connected:
                await self.snapshot(client, "periodic")

    async def flush_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(1.0)
            try:
                await self._flush(loop, force=False)
            except Exception as e:  # never let the flush task die silently
                self.last_error = f"flush_loop: {e!r}"
                self.log.error("flush_loop_failed", exc=e)
            try:
                self.write_status()
            except Exception as e:  # Windows: os.replace fails while a reader (UI) has the file open
                self.last_error = f"status: {e!r}"

    async def _flush(self, loop, force: bool) -> None:
        if force or self.writer.due():
            cols = self.writer.detach()
            if cols:
                try:
                    p = await loop.run_in_executor(None, self.writer.write_cols, cols)
                    self.log.recorder("segment_written", path=str(p), rows=len(cols["seq"]))
                except Exception as e:  # keep rows in memory for retry rather than lose them
                    self.flush_errors += 1
                    self.last_error = f"flush: {e!r}"
                    self.log.error("segment_write_failed", exc=e)
                    for k, v in cols.items():
                        self.writer.cols[k][:0] = v

    def write_status(self) -> None:
        offs = sorted(self.offsets)
        best_off = offs[0][1] if offs else None  # min-RTT sample offset (spec 4.3)
        rtts = sorted(self.rtts)
        pct = lambda p: rtts[min(len(rtts) - 1, int(p * len(rtts)))] if rtts else None
        du = shutil.disk_usage(self.raw_root)
        st = {
            "pid": os.getpid(),
            "session": self.session,
            "symbol": self.symbol,
            "started_utc": datetime.fromtimestamp(self.started, timezone.utc).isoformat(timespec="seconds"),
            "uptime_s": round(time.time() - self.started),
            "connected": self.connected,
            "last_msg_age_s": round(time.monotonic() - self.last_msg_mono, 2),
            "messages": dict(self.counts),
            "buffered_rows": len(self.writer),
            "segments_written": self.writer.segments_written,
            "rows_written": self.writer.rows_written,
            "bytes_written": self.writer.bytes_written,
            "gaps": self.gaps,
            "reconnects": self.reconnects,
            "rtt_ms_p50": pct(0.5),
            "rtt_ms_p95": pct(0.95),
            "rtt_ms_max": rtts[-1] if rtts else None,
            "clock_offset_ms_minrtt": best_off,
            "disk_free_gb": round(du.free / 1e9, 2),
            "last_error": self.last_error,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        for i in range(5):  # retry: a reader may hold the target briefly on Windows
            try:
                os.replace(tmp, self.status_file)
                return
            except PermissionError:
                if i == 4:
                    raise
                time.sleep(0.05)

    # ---------- websocket ----------
    def ws_url(self, conn: str) -> str:
        """Binance split endpoints: /public = depth+bookTicker, /market = aggTrade+markPrice+forceOrder."""
        s = self.sym
        if conn == "public":
            streams = [f"{s}@{self.r['depth_stream']}", f"{s}@bookTicker"]
        else:
            streams = [f"{s}@aggTrade", f"{s}@markPrice@1s", f"{s}@forceOrder"]
        return f"{WS}/{conn}/stream?streams={'/'.join(streams)}"

    def on_message(self, raw: str, wall: int, mono: int, client, loop) -> None:
        self.last_msg_mono = time.monotonic()
        try:
            msg = json.loads(raw)
            stream = msg["stream"].split("@", 1)[1].split("@")[0]
            data = msg["data"]
        except Exception:
            self.put("__unparsed__", raw, wall, mono)
            return
        self.put(stream, raw, wall, mono)
        if stream == "depth":
            pu, u = data.get("pu"), data.get("u")
            if self.last_depth_u is not None and pu != self.last_depth_u:
                self.gaps += 1
                self.marker("depth_gap", expected_pu=self.last_depth_u, got_pu=pu, u=u)
                loop.create_task(self.snapshot(client, "gap"))
            self.last_depth_u = u

    async def ws_session(self, client: httpx.AsyncClient, conn: str) -> None:
        loop = asyncio.get_running_loop()
        async with websockets.connect(self.ws_url(conn), ping_interval=20, ping_timeout=20, max_size=2**24, open_timeout=15) as ws:
            self.conn_up[conn] = True
            self.connected = all(self.conn_up.values())
            self.last_msg_mono = time.monotonic()
            self.marker("connect", conn=conn, url=self.ws_url(conn))
            if conn == "public":
                self.last_depth_u = None
                loop.create_task(self.snapshot(client, "connect"))
            while True:
                if self.stop_file.exists():
                    return
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.r["stale_feed_s"])
                except asyncio.TimeoutError:
                    # /market streams (forceOrder) can be quiet, but markPrice@1s guarantees ~1 msg/s
                    self.marker("stale_feed", conn=conn, silent_s=self.r["stale_feed_s"])
                    return
                wall, mono = time.time_ns(), time.monotonic_ns()
                self.on_message(raw, wall, mono, client, loop)

    async def conn_loop(self, client: httpx.AsyncClient, conn: str) -> None:
        backoff = 1.0
        while not self.stop_file.exists():
            t0 = time.monotonic()
            try:
                await self.ws_session(client, conn)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.last_error = f"ws[{conn}]: {e!r}"
                self.log.error("ws_error", exc=e, conn=conn)
            if self.conn_up[conn]:
                self.conn_up[conn] = False
                self.connected = False
                self.marker("disconnect", conn=conn)
            if self.stop_file.exists():
                break
            self.reconnects += 1
            backoff = 1.0 if time.monotonic() - t0 > 60 else min(backoff * 2, 30)
            await asyncio.sleep(backoff)

    async def run(self) -> None:
        self.stop_file.unlink(missing_ok=True)
        sleep_ok = prevent_sleep() if self.r.get("prevent_sleep", True) else False
        self.log.info("recorder_start", symbol=self.symbol, session=self.session, prevent_sleep=sleep_ok, raw_root=str(self.raw_root))
        self.marker("session_start", session=self.session, pid=os.getpid())
        loop = asyncio.get_running_loop()
        async with httpx.AsyncClient() as client:
            tasks = [asyncio.create_task(self.flush_loop()), asyncio.create_task(self.probe_loop(client)), asyncio.create_task(self.snapshot_loop(client))]
            try:
                await asyncio.gather(*(self.conn_loop(client, c) for c in CONNS))
            finally:
                for t in tasks:
                    t.cancel()
                self.marker("session_stop", session=self.session)
                await self._flush(loop, force=True)
                self.connected = False
                self.write_status()
                self.log.info("recorder_stop", rows=self.writer.rows_written, segments=self.writer.segments_written)


def run_recorder() -> None:
    rec = Recorder()
    try:
        asyncio.run(rec.run())
    except KeyboardInterrupt:
        pass
