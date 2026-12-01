"""Raw recorded payloads -> canonical dual-timeline events (spec 3.1, 4.3).

exch_ts  = exchange transaction time T (markPrice: event time E), integer ns.
local_ts = monotonic-anchored receipt time + versioned clock correction; local_ts_raw keeps the uncorrected value.
Depth diffs received before a REST snapshot but newer than it are re-applied after it; older ones are dropped.
"""
from __future__ import annotations

import collections
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    import orjson as _json
    loads = _json.loads
except ImportError:  # pragma: no cover
    import json as _json
    loads = _json.loads

from ..core import events as E
from ..core.clock import NO_CORRECTION, ClockCorrection, Localizer, estimate_offset

MS = 1_000_000


def segment_files(root: Path, symbol: str, start_ns: int = 0, end_ns: int = 1 << 62) -> list[Path]:
    """Segments are named seg-<first_wall_ns>-<seq>-<session>; select by the first-row wall time."""
    out = []
    for p in sorted((Path(root) / symbol).glob("*/seg-*.parquet")):
        first = int(p.name.split("-")[1])
        out.append((first, p))
    out.sort()
    kept = set(drop_overlapping_sessions([p for _, p in out]))
    out = [(first, p) for first, p in out if p in kept]
    # keep the last segment starting at/before start_ns (it may overlap the range) ...
    idx = [i for i, (first, _) in enumerate(out) if first <= start_ns]
    lo = idx[-1] if idx else 0
    if out and start_ns > 0:
        # ... and every earlier segment of that session: the book snapshot + depth diffs live there (book warm-up)
        sess = _session_of(out[lo][1])
        lo = min(i for i, (_, p) in enumerate(out) if _session_of(p) == sess)
    return [p for first, p in out[lo:] if first < end_ns]


def _session_of(p: Path) -> str:
    return p.name[:-len(".parquet")].split("-", 3)[3]


def drop_overlapping_sessions(files: list[Path]) -> list[Path]:
    """Two recorders running at once record the same market twice. Keep the earliest-started session and
    drop any later session whose time span overlaps an already-kept one."""
    spans: dict[str, list] = {}
    for p in files:
        sess = p.name[:-len(".parquet")].split("-", 3)[3]
        first = int(p.name.split("-")[1])
        s = spans.setdefault(sess, [first, first, []])
        s[0] = min(s[0], first); s[1] = max(s[1], int(p.stat().st_mtime * 1e9)); s[2].append(p)
    kept, keep_files = [], set()
    for sess, (a, b, fl) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        if any(a < kb and ka < b for ka, kb in kept):
            continue
        kept.append((a, b)); keep_files.update(fl)
    return [p for p in files if p in keep_files]


def read_probes(files: list[Path]) -> list[dict]:
    probes = []
    import pyarrow.compute as pc
    for f in files:
        # Stream in small batches and keep only probe rows: never hold a whole file's payloads.
        for b in pq.ParquetFile(f).iter_batches(batch_size=20000, columns=["stream", "payload"]):
            sel = b.filter(pc.equal(b.column("stream"), "__probe__"))
            for p in sel.column("payload").to_pylist():
                try:
                    probes.append(loads(p))
                except Exception:
                    pass
    return probes


def estimate_correction(files: list[Path]) -> ClockCorrection:
    return estimate_offset(read_probes(files))


def files_hash(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode()); h.update(str(f.stat().st_size).encode())
    return h.hexdigest()[:16]


class Normalizer:
    _TMP_DTYPE = [("ev", "<u8"), ("exch_ts", "<i8"), ("local_ts", "<i8"), ("px", "<f8"),
                  ("qty", "<f8"), ("order_id", "<u8"), ("ival", "<i8"), ("fval", "<f8"), ("raw", "<i8")]

    def __init__(self, dataset_id: int = 0, correction: ClockCorrection = NO_CORRECTION,
                 include_bbo: bool = True, include_mark: bool = True, include_liq: bool = True,
                 hold_s: float = 10.0, start_ns: int = 0, end_ns: int = 1 << 62, bbo_interval_ns: int = 0,
                 spill_dir: Path | None = None, spill_rows: int = 4_000_000):
        self.dataset_id = dataset_id
        # spill_dir set: once more than spill_rows rows are buffered, packed chunks go to a temp file on disk
        # (big datasets would otherwise need 2-3 full copies in RAM while sorting).
        self.spill_dir, self.spill_rows = spill_dir, spill_rows
        self._spill_path: Path | None = None
        self._spill_f = None
        # bbo_interval_ns > 0: keep only the LAST best-bid/ask update of each interval (bookTicker is ~98% of raw
        # messages; full rate makes a 6 h dataset >100M rows). 0 = keep every update.
        self.bbo_interval_ns = int(bbo_interval_ns)
        self._bbo_pending: tuple | None = None
        self._bbo_bucket = -1
        self.corr = correction.offset_ns
        self.include_bbo, self.include_mark, self.include_liq = include_bbo, include_mark, include_liq
        self.hold_ns = int(hold_s * 1e9)
        self.start_ns, self.end_ns = start_ns, end_ns
        self.loc = Localizer()
        self.rows: list[tuple] = []
        self.chunks: list[np.ndarray] = []
        self._n = 0
        self.buf: collections.deque = collections.deque()      # held depth messages
        self.have_book = False
        self.session: str | None = None
        self.stats = collections.Counter()
        # shadow book built from messages BEFORE start_ns, so a time slice starts with a valid book
        self.sh_bids: dict[float, float] = {}
        self.sh_asks: dict[float, float] = {}
        self.sh_ready = False
        self.sh_last = 0
        self.sh_exch = 0

    def _warm(self, stream: str, payload: str):
        if stream == "__snapshot__":
            d = loads(payload)
            self.sh_bids = {float(p): float(q) for p, q in d.get("bids", ())}
            self.sh_asks = {float(p): float(q) for p, q in d.get("asks", ())}
            self.sh_last = int(d["lastUpdateId"])
            self.sh_exch = int(d.get("T", d.get("E", 0))) * MS
            self.sh_ready = True
        elif stream == "__marker__":
            if loads(payload).get("kind") in ("session_start", "disconnect", "stale_feed", "depth_gap"):
                self.sh_ready = False
                self.sh_bids, self.sh_asks = {}, {}
        elif stream == "depth" and self.sh_ready:
            msg = loads(payload)
            d = msg.get("data", msg)
            u = int(d["u"])
            if u <= self.sh_last:
                return
            for book, key in ((self.sh_bids, "b"), (self.sh_asks, "a")):
                for p, q in d.get(key, ()):
                    p, q = float(p), float(q)
                    if q == 0.0:
                        book.pop(p, None)
                    else:
                        book[p] = q
            self.sh_last = u
            self.sh_exch = int(d.get("T", d.get("E", 0))) * MS

    def _seed_from_shadow(self, raw: int):
        """First in-window message: emit the warmed-up book as a fresh snapshot."""
        self._emit(E.DEPTH_CLEAR_EVENT | E.BUY_EVENT, self.sh_exch, raw, 0.0, 0.0, 0, self.sh_last, 0.0)
        self._emit(E.DEPTH_CLEAR_EVENT | E.SELL_EVENT, self.sh_exch, raw, 0.0, 0.0, 0, self.sh_last, 0.0)
        for p, q in self.sh_bids.items():
            self._emit(E.DEPTH_SNAPSHOT_EVENT | E.BUY_EVENT, self.sh_exch, raw, p, q, 0, self.sh_last, 0.0)
        for p, q in self.sh_asks.items():
            self._emit(E.DEPTH_SNAPSHOT_EVENT | E.SELL_EVENT, self.sh_exch, raw, p, q, 0, self.sh_last, 0.0)
        self.have_book = True
        self.stats["seeded_from_warmup"] += 1

    # ---- emit: one row per timeline ----
    def _emit(self, ev: int, exch_ts: int, raw: int, px=0.0, qty=0.0, oid=0, ival=0, fval=0.0, local_ts: int | None = None):
        lt = (raw + self.corr) if local_ts is None else local_ts
        self.rows.append((ev | E.EXCH_EVENT, exch_ts, lt, px, qty, oid, ival, fval, raw))
        self.rows.append((ev | E.LOCAL_EVENT, exch_ts, lt, px, qty, oid, ival, fval, raw))
        if len(self.rows) >= 100_000:
            self._pack()

    def _pack(self):
        """Move buffered tuples into a compact structured array (keeps memory ~90 B/row, not ~1 KB)."""
        n = len(self.rows)
        if not n:
            return
        tmp = np.array(self.rows, dtype=self._TMP_DTYPE)
        part = E.empty(n)
        for f in E.CORE_FIELDS:
            part[f] = tmp[f]
        part["local_ts_raw"] = tmp["raw"]
        part["seq"] = np.arange(self._n, self._n + n, dtype=np.uint64)
        part["dataset_id"] = self.dataset_id
        self._n += n
        self.chunks.append(part)
        self.rows = []
        if self.spill_dir is not None and sum(len(c) for c in self.chunks) >= self.spill_rows:
            self._spill_chunks()

    def _spill_chunks(self) -> None:
        if self._spill_f is None:
            Path(self.spill_dir).mkdir(parents=True, exist_ok=True)
            self._spill_path = Path(self.spill_dir) / f"normalize-{id(self):x}.tmp"
            self._spill_f = open(self._spill_path, "wb")
        for c in self.chunks:
            c.tofile(self._spill_f)
        self.chunks = []

    def _emit_depth(self, m, local_ts: int | None = None):
        raw, exch, u, pu, levels = m
        for bid, px, q in levels:
            self._emit(E.DEPTH_EVENT | (E.BUY_EVENT if bid else E.SELL_EVENT), exch, raw, px, q, pu, u, 0.0, local_ts)

    def _flush(self, upto_raw: int):
        while self.buf and self.buf[0][0] < upto_raw - self.hold_ns:
            self._emit_depth(self.buf.popleft())

    # ---- per payload handlers ----
    def _depth(self, raw: int, d: dict):
        if not self.have_book:
            self.stats["depth_before_snapshot_dropped"] += 1
            return
        levels = [(True, float(p), float(q)) for p, q in d.get("b", ())] + \
                 [(False, float(p), float(q)) for p, q in d.get("a", ())]
        self.buf.append((raw, int(d.get("T", d.get("E", 0))) * MS, int(d["u"]), int(d.get("pu", 0)), levels))
        self.stats["depth_msgs"] += 1

    def _snapshot(self, raw: int, d: dict):
        last = int(d["lastUpdateId"])
        exch = int(d.get("T", d.get("E", 0))) * MS
        kept = [m for m in self.buf if m[2] > last]
        self.stats["depth_dropped_stale"] += len(self.buf) - len(kept)
        self.buf.clear()
        if kept:
            exch = min(exch, kept[0][1])
        lt = raw + self.corr
        self._emit(E.DEPTH_CLEAR_EVENT | E.BUY_EVENT, exch, raw, 0.0, 0.0, 0, last, 0.0)
        self._emit(E.DEPTH_CLEAR_EVENT | E.SELL_EVENT, exch, raw, 0.0, 0.0, 0, last, 0.0)
        for p, q in d.get("bids", ()):
            self._emit(E.DEPTH_SNAPSHOT_EVENT | E.BUY_EVENT, exch, raw, float(p), float(q), 0, last, 0.0)
        for p, q in d.get("asks", ()):
            self._emit(E.DEPTH_SNAPSHOT_EVENT | E.SELL_EVENT, exch, raw, float(p), float(q), 0, last, 0.0)
        for m in kept:
            self._emit_depth(m, local_ts=max(lt, m[0] + self.corr))
        self.have_book = True
        self.stats["snapshots"] += 1

    def _handle(self, raw: int, stream: str, payload: str):
        try:
            msg = loads(payload)
        except Exception:
            self.stats["bad_json"] += 1
            return
        if stream == "__snapshot__":
            self._snapshot(raw, msg)
            return
        if stream == "__marker__":
            kind = msg.get("kind")
            if kind == "session_start":
                self.have_book = False
                self.buf.clear()
            elif kind in ("disconnect", "stale_feed", "depth_gap"):
                self._emit(E.GAP_EVENT, raw + self.corr, raw, ival={"disconnect": 1, "stale_feed": 2, "depth_gap": 3}[kind])
            return
        if stream == "__probe__":
            return
        d = msg.get("data", msg)
        name = stream
        if name == "depth":
            self._depth(raw, d)
        elif name == "aggTrade":
            side = E.SELL_EVENT if d.get("m") else E.BUY_EVENT      # m = buyer is maker -> sell aggressor
            self._emit(E.TRADE_EVENT | side, int(d["T"]) * MS, raw, float(d["p"]), float(d["q"]), 0, int(d["a"]))
            self.stats["trades"] += 1
        elif name == "bookTicker" and self.include_bbo:
            ts = int(d.get("T", d.get("E", 0))) * MS
            u = int(d.get("u", 0))
            self.stats["bbo"] += 1
            cur = (ts, raw, float(d["b"]), float(d["B"]), float(d["a"]), float(d["A"]), u)
            if self.bbo_interval_ns > 0:
                bucket = raw // self.bbo_interval_ns
                if bucket != self._bbo_bucket:
                    self._flush_bbo()
                    self._bbo_bucket = bucket
                self._bbo_pending = cur
            else:
                self._emit_bbo(cur)
        elif name == "markPrice" and self.include_mark:
            self._emit(E.MARK_EVENT, int(d["E"]) * MS, raw, float(d["p"]), float(d.get("i", 0) or 0),
                       0, int(d.get("T", 0)), float(d.get("r", 0) or 0))
            self.stats["mark"] += 1
        elif name == "forceOrder" and self.include_liq:
            o = d.get("o", {})
            side = E.BUY_EVENT if o.get("S") == "BUY" else E.SELL_EVENT
            self._emit(E.LIQ_EVENT | side, int(o.get("T", d.get("E", 0))) * MS, raw,
                       float(o.get("ap") or o.get("p") or 0), float(o.get("q", 0)))
            self.stats["liq"] += 1

    def _emit_bbo(self, m: tuple) -> None:
        ts, raw, b, bq, a, aq, u = m
        self._emit(E.DEPTH_BBO_EVENT | E.BUY_EVENT, ts, raw, b, bq, 0, u)
        self._emit(E.DEPTH_BBO_EVENT | E.SELL_EVENT, ts, raw, a, aq, 0, u)

    def _flush_bbo(self) -> None:
        if self._bbo_pending is not None:
            self._emit_bbo(self._bbo_pending)
            self._bbo_pending = None

    def feed_file(self, path: Path) -> None:
        t = pq.read_table(path).to_pydict()
        if not t["seq"]:
            return
        sess = t["session"][0]
        if sess != self.session:
            self.loc.reset(); self.session = sess
        local = self.loc(t["recv_wall_ns"], t["recv_mono_ns"])
        walls = t["recv_wall_ns"]
        for i in range(len(local)):
            w = walls[i]
            if w >= self.end_ns:
                continue
            if w < self.start_ns:
                try:
                    self._warm(t["stream"][i], t["payload"][i])
                except Exception:
                    self.sh_ready = False
                continue
            raw = int(local[i])
            if not self.have_book and self.sh_ready:
                self._seed_from_shadow(raw)
            self._flush(raw)
            self._handle(raw, t["stream"][i], t["payload"][i])

    def finish(self) -> np.ndarray:
        while self.buf:
            self._emit_depth(self.buf.popleft())
        self._flush_bbo()
        self._pack()
        if self._spill_f is not None:
            self._spill_chunks()
            self._spill_f.close()
            self._spill_f = None
            mm = np.memmap(self._spill_path, dtype=E.EVENT_DTYPE, mode="r")
            try:
                return np.asarray(E.merge_timelines(mm))     # one gather straight from disk into RAM
            finally:
                mmap_obj = getattr(mm, "_mmap", None)
                del mm
                if mmap_obj is not None:
                    mmap_obj.close()
                self._spill_path.unlink(missing_ok=True)
        arr = np.concatenate(self.chunks) if self.chunks else E.empty(0)
        self.chunks = []
        return E.merge_timelines(arr)


def normalize(files: list[Path], correction: ClockCorrection = NO_CORRECTION, dataset_id: int = 0,
              **kw) -> tuple[np.ndarray, dict]:
    nz = Normalizer(dataset_id=dataset_id, correction=correction, **kw)
    for f in files:
        nz.feed_file(f)
    arr = nz.finish()
    return arr, dict(nz.stats)
