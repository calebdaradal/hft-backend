"""hft data build|list|quality|filters : turn recorded raw segments into validated, versioned datasets (G0)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from hft.core import config, quality
from hft.data import normalizer as N
from hft.obs.logs import get_logger
from hft.store.catalog import Catalog

log = get_logger("data")

G0_MIN_SCORE = 0.95


def _ts(s: str | None, default: int) -> int:
    if not s:
        return default
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1e9)


def build_dataset(start: str | None = None, end: str | None = None, name: str | None = None, tag: str = "recorded",
                  cat: Catalog | None = None) -> dict:
    sym = config.cfg("market", "symbol", "BTCUSDT")
    tick, lot = config.cfg("market", "tick_size", 0.1), config.cfg("market", "lot_size", 0.001)
    s_ns, e_ns = _ts(start, 0), _ts(end, 1 << 62)
    files = N.segment_files(config.subdir("raw"), sym, s_ns, e_ns)
    if not files:
        return {"ok": False, "error": "no raw segments found - start the recorder first"}
    corr = N.estimate_correction(files)
    bbo_ms = float(config.cfg("data", "bbo_interval_ms", 100))
    arr, stats = N.normalize(files, corr, 0, start_ns=s_ns, end_ns=e_ns, bbo_interval_ns=int(bbo_ms * 1e6),
                          spill_dir=Path(config.cfg("data", "spill_dir", str(config.subdir("datasets")))))
    rep = quality.validate(arr, tick, lot)
    summ = rep.summary()
    summ["normalizer"] = stats
    summ["g0_pass"] = bool(rep.score >= G0_MIN_SCORE)
    cat = cat or Catalog()
    did = cat.add_dataset(arr, name=name or f"{sym}-{len(files)}seg", symbol=sym, source="binance_usdm_recorder",
                          tag=tag, files_hash=N.files_hash(files), correction=corr, quality=summ)
    log.info("dataset_built", dataset_id=did, events=len(arr), score=rep.score, g0_pass=summ["g0_pass"])
    return {"ok": True, "dataset_id": did, "events": len(arr), "score": rep.score, "g0_pass": summ["g0_pass"],
            "clock_offset_ms": corr.offset_ns / 1e6, "clock_uncertainty_ms": corr.uncertainty_ns / 1e6,
            "dirty_windows": summ["dirty_windows"], "counts": rep.counts, "normalizer": stats}


def cmd_data(a) -> int:
    cat = Catalog()
    if a.action == "build":
        r = build_dataset(a.start, a.end, a.name, a.tag, cat)
        print(json.dumps(r, indent=2, default=str))
        return 0 if r["ok"] else 1
    if a.action == "list":
        for d in cat.datasets():
            print(f"#{d['dataset_id']:<3} {d['name']:<24} tag={d['tag']:<10} events={d['n_events']:>10,} "
                  f"score={d['quality_score']:.3f} span={(d['end_ts'] - d['start_ts']) / 3.6e12:.2f}h clock={d['clock_correction_version']}")
        return 0
    if a.action == "quality":
        d = cat.dataset(a.id)
        print(json.dumps(json.loads(d["quality_json"]), indent=2))
        return 0
    if a.action == "filters":
        import httpx
        sym = config.cfg("market", "symbol", "BTCUSDT")
        r = httpx.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=20).json()
        s = next(x for x in r["symbols"] if x["symbol"] == sym)
        f = {x["filterType"]: x for x in s["filters"]}
        live = (float(f["PRICE_FILTER"]["tickSize"]), float(f["LOT_SIZE"]["stepSize"]), float(f["MIN_NOTIONAL"]["notional"]))
        cfgd = (config.cfg("market", "tick_size"), config.cfg("market", "lot_size"), config.cfg("market", "min_notional"))
        print(f"exchange: tick={live[0]} lot={live[1]} min_notional={live[2]}\nconfig:   tick={cfgd[0]} lot={cfgd[1]} min_notional={cfgd[2]}")
        print("MATCH" if live == cfgd else "MISMATCH - update config/hft.toml")
        return 0 if live == cfgd else 1
    return 1


def register(sub) -> None:
    s = sub.add_parser("data", help="build / inspect validated datasets (G0)")
    s.add_argument("action", choices=["build", "list", "quality", "filters"])
    s.add_argument("id", nargs="?", type=int)
    s.add_argument("--start", help="UTC ISO, e.g. 2026-11-27T00:00:00")
    s.add_argument("--end")
    s.add_argument("--name")
    s.add_argument("--tag", default="recorded", help="recorded | legacy | integration_fixture")
    s.set_defaults(fn=cmd_data)
