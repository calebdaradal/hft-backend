"""Append-only, crash-safe Parquet segment writer.

Rows are buffered and flushed as immutable segment files: write to .tmp, fsync, atomic rename.
A hard crash loses at most one unflushed buffer (<= segment_seconds). Segments are never rewritten.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

RAW_SCHEMA = pa.schema(
    [
        ("seq", pa.int64()),            # per-session monotone sequence (tie-break)
        ("session", pa.string()),
        ("recv_wall_ns", pa.int64()),   # local receipt, wall clock
        ("recv_mono_ns", pa.int64()),   # local receipt, monotonic clock
        ("stream", pa.string()),        # depth | aggTrade | bookTicker | markPrice | forceOrder | __snapshot__ | __marker__ | __probe__
        ("payload", pa.string()),       # raw exchange payload (JSON) - never altered
    ]
)


def fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return  # directories cannot be fsynced on Windows; file fsync + atomic rename is the best available
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_table_atomic(table: pa.Table, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    with open(tmp, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final_path)
    fsync_dir(final_path.parent)


class SegmentWriter:
    def __init__(self, root: Path, symbol: str, session: str, segment_seconds: float = 30, max_rows: int = 20000):
        self.root = Path(root)
        self.symbol = symbol
        self.session = session
        self.segment_seconds = segment_seconds
        self.max_rows = max_rows
        self.cols: dict[str, list] = {n: [] for n in RAW_SCHEMA.names}
        self.opened = time.monotonic()
        self.rows_written = 0
        self.segments_written = 0
        self.bytes_written = 0
        self.last_segment: Path | None = None

    def add(self, seq: int, recv_wall_ns: int, recv_mono_ns: int, stream: str, payload: str) -> None:
        c = self.cols
        c["seq"].append(seq)
        c["session"].append(self.session)
        c["recv_wall_ns"].append(recv_wall_ns)
        c["recv_mono_ns"].append(recv_mono_ns)
        c["stream"].append(stream)
        c["payload"].append(payload)

    def __len__(self) -> int:
        return len(self.cols["seq"])

    def due(self) -> bool:
        n = len(self)
        return n > 0 and (n >= self.max_rows or time.monotonic() - self.opened >= self.segment_seconds)

    def detach(self) -> dict[str, list] | None:
        """Swap out the buffer (fast, event-loop safe); pass the result to write_cols (slow, thread-safe)."""
        self.opened = time.monotonic()
        if len(self) == 0:
            return None
        cols, self.cols = self.cols, {k: [] for k in RAW_SCHEMA.names}
        return cols

    def write_cols(self, cols: dict[str, list]) -> Path:
        first_wall = cols["recv_wall_ns"][0]
        day = datetime.fromtimestamp(first_wall / 1e9, timezone.utc).strftime("%Y%m%d")
        name = f"seg-{first_wall}-{cols['seq'][0]:09d}-{self.session}.parquet"
        path = self.root / self.symbol / day / name
        write_table_atomic(pa.table(cols, schema=RAW_SCHEMA), path)
        self.rows_written += len(cols["seq"])
        self.segments_written += 1
        self.bytes_written += path.stat().st_size
        self.last_segment = path
        return path

    def flush(self) -> Path | None:
        cols = self.detach()
        return self.write_cols(cols) if cols else None
