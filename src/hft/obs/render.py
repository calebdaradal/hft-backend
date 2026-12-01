"""Human-readable one-line rendering of log records (used by `hft logs tail`)."""
from __future__ import annotations

import json


def _short(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"), default=str)
    return str(v)


def render(rec: dict) -> str:
    t = rec.get("ts", "")[11:23]
    stream = rec.get("stream", "")
    ev = rec.get("event", "")
    skip = {"ts", "ts_ns", "run_id", "stream", "component", "event"}
    if stream == "decision":
        # why-line first
        why = rec.get("why") or rec.get("reason") or ""
        keys = [k for k in rec if k not in skip and k not in ("why", "reason", "inputs")]
        extra = " ".join(f"{k}={_short(rec[k])}" for k in keys)
        inputs = rec.get("inputs")
        line = f"{t} DECISION {ev:<10} {extra}"
        if why:
            line += f"\n             why: {why}"
        if inputs:
            line += f"\n             inputs: {_short(inputs)}"
        return line
    fields = " ".join(f"{k}={_short(v)}" for k, v in rec.items() if k not in skip)
    return f"{t} {stream.upper():<8} {rec.get('component',''):<10} {ev:<18} {fields}"
