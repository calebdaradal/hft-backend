"""Append-only, crash-safe framed logs (spec §5): event journal, order-state journal, checkpoints.

Frame = magic(4) | length(u32) | crc32(u32) | payload. Files are opened append-only; existing bytes are never
rewritten or truncated. A torn tail (crash mid-write) is detected on open, moved to a `.torn` sidecar, and the
journal resumes from the last complete frame.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np

from ..core import events as E

MAGIC = b"HFTJ"
HDR = struct.Struct("<4sII")


def _dumps(o) -> bytes:
    try:
        import orjson
        return orjson.dumps(o, option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY)
    except ImportError:  # pragma: no cover
        return json.dumps(o, sort_keys=True, default=str).encode()


def _loads(b: bytes):
    return json.loads(b)


class FramedLog:
    def __init__(self, path: Path, fsync: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self.repaired = 0
        if self.path.exists():
            self._repair()
        self.f = open(self.path, "ab")
        self.nframes = sum(1 for _ in self.iter_frames())

    def _scan(self) -> tuple[int, int]:
        """(good_bytes, frames)."""
        good = frames = 0
        with open(self.path, "rb") as f:
            while True:
                h = f.read(HDR.size)
                if len(h) < HDR.size:
                    break
                magic, n, crc = HDR.unpack(h)
                p = f.read(n)
                if magic != MAGIC or len(p) < n or zlib.crc32(p) != crc:
                    break
                good += HDR.size + n
                frames += 1
        return good, frames

    def _repair(self):
        good, _ = self._scan()
        size = self.path.stat().st_size
        if size > good:
            with open(self.path, "rb") as f:
                f.seek(good)
                torn = f.read()
            with open(str(self.path) + ".torn", "ab") as t:
                t.write(torn)
            with open(self.path, "rb+") as f:      # only ever removes the incomplete tail frame
                f.truncate(good)
            self.repaired = size - good

    def append(self, payload: bytes) -> int:
        self.f.write(HDR.pack(MAGIC, len(payload), zlib.crc32(payload)) + payload)
        self.f.flush()
        if self.fsync:
            os.fsync(self.f.fileno())
        self.nframes += 1
        return self.nframes - 1

    def iter_frames(self, start: int = 0) -> Iterator[bytes]:
        if not self.path.exists():
            return
        i = 0
        with open(self.path, "rb") as f:
            while True:
                h = f.read(HDR.size)
                if len(h) < HDR.size:
                    return
                magic, n, crc = HDR.unpack(h)
                p = f.read(n)
                if magic != MAGIC or len(p) < n or zlib.crc32(p) != crc:
                    return
                if i >= start:
                    yield p
                i += 1

    def size(self) -> int:
        return self.path.stat().st_size

    def prefix_hash(self, nbytes: int) -> str:
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            h.update(f.read(nbytes))
        return h.hexdigest()

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


class EventJournal(FramedLog):
    """Binary event batches. `offset` = number of events journaled (checkpoints store it)."""

    def __init__(self, path: Path, fsync: bool = True, dtype=E.EVENT_DTYPE):
        self.dtype = dtype
        super().__init__(path, fsync)
        self.offset = sum(len(p) // self.dtype.itemsize for p in self.iter_frames())

    def append_events(self, arr: np.ndarray) -> int:
        if len(arr):
            self.append(E.to_bytes(arr))
            self.offset += len(arr)
        return self.offset

    def read(self, from_offset: int = 0) -> np.ndarray:
        parts, pos = [], 0
        for p in self.iter_frames():
            a = np.frombuffer(p, dtype=self.dtype)
            if pos + len(a) > from_offset:
                parts.append(a[max(0, from_offset - pos):])
            pos += len(a)
        return np.concatenate(parts).copy() if parts else np.zeros(0, dtype=self.dtype)


class OrderJournal(FramedLog):
    """Write-ahead order-state journal (JSON records). Every state transition is journaled BEFORE it is acted on."""

    def __init__(self, path: Path, fsync: bool = True):
        super().__init__(path, fsync)
        self.seq = self.nframes

    def write(self, rec: dict) -> int:
        rec = {"jseq": self.seq, **rec}
        self.append(_dumps(rec))
        self.seq += 1
        return rec["jseq"]

    def records(self, start: int = 0) -> list[dict]:
        return [_loads(p) for p in self.iter_frames(start)]


class CheckpointStore:
    """Atomic JSON checkpoints with content hash; latest() skips corrupt files."""

    def __init__(self, directory: Path, keep: int = 5):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep

    def save(self, state: dict, event_offset: int, order_offset: int, meta: dict | None = None) -> Path:
        body = {"event_offset": int(event_offset), "order_offset": int(order_offset), "meta": meta or {}, "state": state}
        raw = _dumps(body)
        doc = _dumps({"sha256": hashlib.sha256(raw).hexdigest(), "body": body})
        n = len(list(self.dir.glob("ckpt-*.json")))
        existing = sorted(self.dir.glob("ckpt-*.json"))
        n = int(existing[-1].stem.split("-")[1]) + 1 if existing else 0
        final = self.dir / f"ckpt-{n:08d}.json"
        tmp = final.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(doc); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, final)
        for old in sorted(self.dir.glob("ckpt-*.json"))[:-self.keep]:
            old.unlink()
        return final

    def latest(self) -> dict | None:
        for p in sorted(self.dir.glob("ckpt-*.json"), reverse=True):
            try:
                d = json.loads(p.read_bytes())
                if hashlib.sha256(_dumps(d["body"])).hexdigest() == d["sha256"]:
                    return d["body"]
            except Exception:
                continue
        return None
