"""Canonical event record (spec 3.1, 2.5). hftbacktest-compatible 8-field core + derived columns.

Core fields (class S): ev, exch_ts, local_ts, px, qty, order_id, ival, fval.
Derived columns (class D): seq (tie-break), dataset_id, local_ts_raw (before clock correction).
Timestamps are integer nanoseconds. One source message becomes up to two rows: one on the exchange
timeline (EXCH_EVENT) and one on the local timeline (LOCAL_EVENT), so each timeline can be ordered
independently (hftbacktest convention).
"""
from __future__ import annotations

import numpy as np

DEPTH_EVENT = 1
TRADE_EVENT = 2
DEPTH_CLEAR_EVENT = 3
DEPTH_SNAPSHOT_EVENT = 4
DEPTH_BBO_EVENT = 5
ADD_ORDER_EVENT = 10
CANCEL_ORDER_EVENT = 11
MODIFY_ORDER_EVENT = 12
FILL_EVENT = 13
# platform-specific kinds (>= 100) are never passed to hftbacktest
CROSSED_BOOK_EVENT = 100
GAP_EVENT = 101
MARK_EVENT = 110    # px=mark, qty=index, fval=funding rate, ival=next funding time (ms)
LIQ_EVENT = 111     # px=avg price, qty=qty, side flag = liquidation order side

EXCH_EVENT = 1 << 31
LOCAL_EVENT = 1 << 30
BUY_EVENT = 1 << 29
SELL_EVENT = 1 << 28
KIND_MASK = 0xFF

CORE_FIELDS = ("ev", "exch_ts", "local_ts", "px", "qty", "order_id", "ival", "fval")
CORE_DTYPE = np.dtype(
    [("ev", "<u8"), ("exch_ts", "<i8"), ("local_ts", "<i8"), ("px", "<f8"), ("qty", "<f8"),
     ("order_id", "<u8"), ("ival", "<i8"), ("fval", "<f8")]
)
EVENT_DTYPE = np.dtype(CORE_DTYPE.descr + [("seq", "<u8"), ("dataset_id", "<u8"), ("local_ts_raw", "<i8")])
DERIVED_FIELDS = ("seq", "dataset_id", "local_ts_raw")


def empty(n: int = 0) -> np.ndarray:
    return np.zeros(n, dtype=EVENT_DTYPE)


def kind(ev) -> np.ndarray:
    return np.asarray(ev) & KIND_MASK


def make(rows: list[tuple], dataset_id: int = 0) -> np.ndarray:
    """rows: (ev, exch_ts, local_ts, px, qty[, order_id, ival, fval]); seq assigned in order."""
    out = empty(len(rows))
    for i, r in enumerate(rows):
        r = tuple(r) + (0,) * (8 - len(r))
        out[i] = (*r[:8], i, dataset_id, r[2])
    return out


def core_view(arr: np.ndarray) -> np.ndarray:
    """The pure 8-field hftbacktest array (copy)."""
    out = np.zeros(len(arr), dtype=CORE_DTYPE)
    for f in CORE_FIELDS:
        out[f] = arr[f]
    return out


def is_prepared_core(arr: np.ndarray) -> bool:
    """True for a CORE_DTYPE array already sorted by local_ts with a non-decreasing exchange clock."""
    if arr.dtype != CORE_DTYPE:
        return False
    lt, ex = arr["local_ts"], arr["exch_ts"]
    return bool((lt[1:] >= lt[:-1]).all() and (ex[1:] >= ex[:-1]).all())


def prepare_core(arr: np.ndarray, path=None) -> np.ndarray:
    """Simulator-ready core array (sorted by local_ts, exchange clock made monotone). Build once, share across runs.

    With `path` the array lives in a file (memory-mapped), so a huge dataset needs almost no RAM and the prepared copy
    is reused by later evaluations of the same dataset."""
    import gc
    import os
    n = len(arr)
    if path is None:
        core = arr if arr.dtype == CORE_DTYPE else core_view(arr)
        core = core[np.argsort(core["local_ts"], kind="stable")]     # fancy-indexing: always a fresh copy
        core["exch_ts"] = np.maximum.accumulate(core["exch_ts"])
        return core
    path = os.fspath(path)
    if os.path.exists(path) and os.path.getsize(path) == n * CORE_DTYPE.itemsize:
        hit = np.memmap(path, dtype=CORE_DTYPE, mode="r+", shape=(n,))
        if is_prepared_core(hit):
            return hit
        del hit
        gc.collect()
    tmp = path + ".tmp"
    out = np.memmap(tmp, dtype=CORE_DTYPE, mode="w+", shape=(n,))
    lt = np.ascontiguousarray(arr["local_ts"])
    in_order = bool((lt[1:] >= lt[:-1]).all())
    order = None if in_order else np.argsort(lt, kind="stable")
    del lt
    for f in CORE_FIELDS:
        col = arr[f]
        out[f] = col if order is None else col[order]
        del col
    del order
    out["exch_ts"] = np.maximum.accumulate(np.ascontiguousarray(out["exch_ts"]))
    out.flush()
    del out
    gc.collect()
    os.replace(tmp, path)
    return np.memmap(path, dtype=CORE_DTYPE, mode="r+", shape=(n,))


def to_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False)).tobytes()


def from_bytes(b: bytes, dtype: np.dtype = EVENT_DTYPE) -> np.ndarray:
    return np.frombuffer(b, dtype=dtype).copy()


def merge_timelines(rows: np.ndarray) -> np.ndarray:
    """Order rows so that both timelines are non-decreasing: key (ts, kind, seq); exch before local on ties."""
    is_exch = (rows["ev"] & EXCH_EVENT) != 0
    ts = np.where(is_exch, rows["exch_ts"], rows["local_ts"])
    order = np.lexsort((rows["seq"], (~is_exch).astype(np.int8), ts))
    return rows[order]


def validate_event_order(arr: np.ndarray) -> list[dict]:
    """Return violations; empty list means each timeline is non-decreasing in (ts, seq)."""
    issues: list[dict] = []
    for name, flag, col in (("exch", EXCH_EVENT, "exch_ts"), ("local", LOCAL_EVENT, "local_ts")):
        sel = np.nonzero((arr["ev"] & flag) != 0)[0]
        if len(sel) < 2:
            continue
        ts = arr[col][sel]
        bad = np.nonzero(ts[1:] < ts[:-1])[0]
        for b in bad[:20]:
            issues.append({"timeline": name, "index": int(sel[b + 1]), "prev_ts": int(ts[b]), "ts": int(ts[b + 1])})
        if len(bad) > 20:
            issues.append({"timeline": name, "truncated": int(len(bad) - 20)})
    return issues


def latency_stats(arr: np.ndarray) -> dict:
    """EV-5: distribution of local_ts - exch_ts on rows carrying both timelines; negative latency flagged."""
    both = arr[((arr["ev"] & EXCH_EVENT) != 0) & (arr["exch_ts"] > 0) & (arr["local_ts"] > 0)]  # one row per message
    if len(both) == 0:
        return {"n": 0, "negative": 0}
    lat = (both["local_ts"] - both["exch_ts"]).astype(np.float64) / 1e6  # ms
    qs = np.percentile(lat, [1, 5, 25, 50, 75, 95, 99])
    return {"n": int(len(lat)), "negative": int((lat < 0).sum()), "negative_flag": bool((lat < 0).any()),
            "p01_ms": qs[0], "p05_ms": qs[1], "p25_ms": qs[2], "p50_ms": qs[3], "p75_ms": qs[4],
            "p95_ms": qs[5], "p99_ms": qs[6], "min_ms": float(lat.min()), "max_ms": float(lat.max())}
