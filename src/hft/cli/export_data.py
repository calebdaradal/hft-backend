"""hft export fills|equity|trades|markouts|data : analysis-ready exports (csv|json|jsonl|parquet).

--name N   paper run N (or a saved replay run N under var/runs/N)
--dataset  dataset id (trades, markouts, data)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hft.core import config
from hft.core import events as E
from hft.obs import export as exp


def run_dir(name: str) -> Path | None:
    for d in (config.subdir("paper", name), config.subdir("runs", name)):
        if (d / "fills.jsonl").exists() or (d / "equity.jsonl").exists():
            return d
    return None


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def _window(recs: list[dict], key: str, since: str | None, until: str | None) -> list[dict]:
    import datetime as dt

    def ns(s):
        return int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp() * 1e9) if s else None

    lo, hi = ns(since), ns(until)
    return [r for r in recs if (lo is None or r.get(key, 0) >= lo) and (hi is None or r.get(key, 0) < hi)]


def _trades(ds: int) -> list[dict]:
    from hft.store.catalog import Catalog

    arr = Catalog().load_dataset(ds)
    t = arr[(arr["ev"] & E.KIND_MASK) == E.TRADE_EVENT]
    t = t[(t["ev"] & E.LOCAL_EVENT) != 0]
    return [{"local_ts": int(r["local_ts"]), "exch_ts": int(r["exch_ts"]), "px": float(r["px"]), "qty": float(r["qty"]),
             "side": "buy" if r["ev"] & E.BUY_EVENT else "sell"} for r in t]


def _book_events(a, fills: list[dict]) -> np.ndarray:
    if a.dataset is not None:
        from hft.store.catalog import Catalog

        return Catalog().load_dataset(a.dataset)
    from hft.paper import service as SV

    spec = SV.load_spec(a.name)
    rows = _jsonl(SV.paper_dir(a.name) / "source.jsonl") if spec else []
    if not rows:
        raise SystemExit("markouts needs --dataset <id> (or a paper run with recorded chunks)")
    return SV.RecordedSource(spec).build(min(r["wall_from"] for r in rows), max(r["wall_to"] for r in rows))


def export_data(a) -> int:
    fmt = a.format
    out = Path(a.out) if a.out else None
    name = getattr(a, "name", None) or "paper"
    a.name, a.dataset = name, getattr(a, "dataset", None)

    def dest(stem: str) -> Path:
        return out or config.subdir("exports") / f"{stem}.{fmt}"

    if a.what in ("fills", "equity", "markouts"):
        d = run_dir(name)
        if d is None:
            print(f"no run named '{name}' (paper or replay)")
            return 1
        if a.what == "equity":
            recs = _window(_jsonl(d / "equity.jsonl"), "ts", a.since, a.until)
            p = exp.export_records(recs, dest(f"equity_{name}"), fmt)
        elif a.what == "fills":
            recs = _window(_jsonl(d / "fills.jsonl"), "ts", a.since, a.until)
            p = exp.export_records(recs, dest(f"fills_{name}"), fmt)
        else:
            from hft.analytics.markout import BookSeries, markouts

            fills = _window(_jsonl(d / "fills.jsonl"), "ts", a.since, a.until)
            recs = markouts(fills, BookSeries(_book_events(a, fills)))
            p = exp.export_records(recs, dest(f"markouts_{name}"), fmt)
        print(f"exported {len(recs)} rows -> {p}")
        return 0
    if a.dataset is None:
        print(f"export {a.what} needs --dataset <id>")
        return 2
    if a.what == "trades":
        recs = _trades(a.dataset)
        p = exp.export_records(recs, dest(f"trades_ds{a.dataset}"), fmt)
        print(f"exported {len(recs)} trades -> {p}")
        return 0
    if a.what == "data":
        from hft.store.catalog import Catalog

        arr = Catalog().load_dataset(a.dataset)
        p = dest(f"events_ds{a.dataset}")
        p.parent.mkdir(parents=True, exist_ok=True)
        if fmt in ("csv", "parquet"):
            cols = {n: arr[n] for n in arr.dtype.names}
            tbl = pa.table(cols)
            if fmt == "parquet":
                pq.write_table(tbl, p, compression="zstd")
            else:
                import pyarrow.csv as pcsv

                pcsv.write_csv(tbl, p)
        else:
            return exp.export_records([{n: r[n].item() for n in arr.dtype.names} for r in arr], p, fmt) and 0
        print(f"exported {len(arr)} events -> {p}")
        return 0
    return 1
