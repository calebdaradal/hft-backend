"""Determinism utilities (spec 2.5): canonical hashing, field classes, seeded sub-streams, wall-clock guard."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import struct
import time
from datetime import datetime

import numpy as np

from .events import CORE_FIELDS, DERIVED_FIELDS

CANON_NAN = struct.pack("<Q", 0x7FF8000000000000)
S_FIELDS = CORE_FIELDS          # class S (source)
D_FIELDS = DERIVED_FIELDS       # class D (derived, reproducible)
R_KEYS = {"run_id", "wall_ts", "wall_time", "created_at", "pid", "host", "path"}  # class R (run-specific)


def _column_bytes(arr: np.ndarray, f: str) -> bytes:
    col = np.ascontiguousarray(arr[f].astype(arr[f].dtype.newbyteorder("<"), copy=False))
    if col.dtype.kind == "f":
        col = col.copy()
        nan = np.isnan(col)
        if nan.any():
            col = col.view("<u8").copy()
            col[nan] = struct.unpack("<Q", CANON_NAN)[0]
    return col.tobytes()


def _fields(arr: np.ndarray, fields):
    return fields or tuple(f for f in (*S_FIELDS, *D_FIELDS) if f in (arr.dtype.names or ()))


def canonical_bytes(arr: np.ndarray, fields: tuple[str, ...] | None = None) -> bytes:
    """Fixed field order, little-endian, IEEE-754 bit patterns, NaN canonicalised. Class R never included."""
    return b"".join(_column_bytes(arr, f) for f in _fields(arr, fields))


def hash_events(arr: np.ndarray, fields: tuple[str, ...] | None = None) -> str:
    h = hashlib.sha256()          # same byte stream as canonical_bytes, one column at a time (low memory)
    for f in _fields(arr, fields):
        h.update(_column_bytes(arr, f))
    return h.hexdigest()


def _canon(o):
    if isinstance(o, float):
        return {"f": o.hex()}
    if isinstance(o, dict):
        return {str(k): _canon(v) for k, v in sorted(o.items()) if k not in R_KEYS}
    if isinstance(o, (list, tuple)):
        return [_canon(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return {"f": float(o).hex()}
    return o


def hash_obj(obj) -> str:
    """Canonical hash of a JSON-able object (class R keys dropped, floats by exact bits)."""
    return hashlib.sha256(json.dumps(_canon(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


CANONICAL_INPUT_KEYS = ("dataset_hash", "venue_config_version", "clock_correction_version", "strategy_code_hash",
                        "params", "model_selections", "seed", "platform_version")


def canonical_input_hash(inp: dict) -> str:
    """DT-4: changing any element of the canonical input tuple changes the hash; reverting restores it."""
    missing = [k for k in CANONICAL_INPUT_KEYS if k not in inp]
    if missing:
        raise KeyError(f"canonical input tuple incomplete: {missing}")
    return hash_obj({k: inp[k] for k in CANONICAL_INPUT_KEYS})


def code_hash(*sources: str) -> str:
    return hashlib.sha256("\x00".join(sources).encode()).hexdigest()


def rng(seed: int, stream: str) -> np.random.Generator:
    """Named, seeded sub-stream; independent of call order of other streams."""
    h = int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), h])))


def client_order_id(run_id: str, strategy_id: str, intent_seq: int) -> str:
    return f"{run_id}-{strategy_id}-{intent_seq:08d}"


# ---- wall-clock guard (DT-3) ----
BANNED_CALLS = {"time.time", "time.time_ns", "time.monotonic", "time.monotonic_ns", "time.perf_counter",
                "datetime.now", "datetime.utcnow", "datetime.datetime.now", "datetime.datetime.utcnow",
                "random.random", "random.randint", "random.choice", "random.shuffle", "random.uniform",
                "os.urandom", "uuid.uuid4"}


def lint_source(src: str) -> list[str]:
    """Static detection of non-deterministic calls in strategy code."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call):
            parts, f = [], node.func
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                parts.append(f.id)
                name = ".".join(reversed(parts))
                if name in BANNED_CALLS:
                    out.append(f"line {node.lineno}: {name}")
    return out


class WallClockRead(RuntimeError):
    pass


@contextlib.contextmanager
def deny_wall_clock():
    """Runtime guard: wall-clock reads raise inside the context (strategy execution)."""
    def _boom(*a, **k):
        raise WallClockRead("wall-clock read inside deterministic context")
    saved = (time.time, time.time_ns)
    time.time, time.time_ns = _boom, _boom
    try:
        yield
    finally:
        time.time, time.time_ns = saved
