"""Export logs/data to CSV, JSON or Parquet. Nested values are kept as JSON strings in CSV/Parquet."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hft.core import config
from hft.obs.logs import STREAMS, read_stream


def export_records(records: list[dict], out: Path, fmt: str) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower()
    if fmt == "json":
        out.write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
        return out
    if fmt == "jsonl":
        out.write_text("\n".join(json.dumps(r, default=str) for r in records) + ("\n" if records else ""), encoding="utf-8")
        return out
    cols: list[str] = []
    for r in records:
        for k in r:
            if k not in cols:
                cols.append(k)
    flat = [{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in records]
    if fmt == "csv":
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(flat)
        return out
    if fmt == "parquet":
        data = {}
        for c in cols:
            vals = [r.get(c) for r in flat]
            kinds = {type(v) for v in vals if v is not None}
            if len(kinds) > 1 and kinds != {int, float}:  # mixed types -> stringify so Parquet never fails
                vals = [None if v is None else str(v) for v in vals]
            data[c] = vals
        pq.write_table(pa.table(data), out, compression="zstd")
        return out
    raise ValueError(f"unknown format {fmt}")


def export_logs(stream: str, fmt: str = "csv", since: str | None = None, until: str | None = None, out: Path | None = None, run_id: str | None = None) -> Path:
    streams = STREAMS if stream == "all" else (stream,)
    recs = []
    for s in streams:
        for r in read_stream(s, since, until):
            if run_id is None or r.get("run_id") == run_id:
                recs.append(r)
    recs.sort(key=lambda r: r.get("ts_ns", 0))
    if out is None:
        out = config.subdir("exports") / f"logs_{stream}.{fmt}"
    return export_records(recs, out, fmt)
