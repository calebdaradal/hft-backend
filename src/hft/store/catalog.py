"""SQLite catalog (spec §5): datasets, runs, experiments. Normalized datasets are stored as parquet-free .npy-less
`.evt` files (raw EVENT_DTYPE bytes) next to a manifest row; the catalog is the index and the audit trail."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from ..core import config, events as E
from ..core.hashing import hash_events

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(
  dataset_id INTEGER PRIMARY KEY, name TEXT, symbol TEXT, source TEXT, tag TEXT,
  start_ts INTEGER, end_ts INTEGER, n_events INTEGER, content_hash TEXT, files_hash TEXT,
  clock_correction_version TEXT, clock_offset_ns INTEGER, clock_uncertainty_ns INTEGER,
  quality_score REAL, quality_json TEXT, path TEXT, created_wall REAL);
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, kind TEXT, dataset_id INTEGER, input_hash TEXT, status TEXT,
  started_wall REAL, ended_wall REAL, summary_json TEXT);
CREATE TABLE IF NOT EXISTS experiments(
  exp_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, strategy TEXT, params_json TEXT, input_hash TEXT,
  dataset_id INTEGER, run_id TEXT, verdict TEXT, metrics_json TEXT, created_wall REAL);
"""


def db_path() -> Path:
    return config.subdir("store") / "catalog.sqlite"


def datasets_dir() -> Path:
    return config.subdir("datasets")


class Catalog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or db_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---- datasets ----
    def add_dataset(self, arr: np.ndarray, *, name: str, symbol: str, source: str, tag: str, files_hash: str,
                    correction, quality: dict, directory: Path | None = None) -> int:
        d = Path(directory or datasets_dir())
        d.mkdir(parents=True, exist_ok=True)
        chash = hash_events(arr)
        row = self.db.execute("SELECT dataset_id FROM datasets WHERE content_hash=? AND clock_correction_version=?",
                              (chash, correction.version)).fetchone()
        if row:
            return int(row[0])
        ex = arr[(arr["ev"] & E.EXCH_EVENT) != 0]["exch_ts"]
        ex = ex[ex > 0]
        cur = self.db.execute(
            "INSERT INTO datasets(name,symbol,source,tag,start_ts,end_ts,n_events,content_hash,files_hash,"
            "clock_correction_version,clock_offset_ns,clock_uncertainty_ns,quality_score,quality_json,created_wall)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (name, symbol, source, tag, int(ex.min()) if len(ex) else 0, int(ex.max()) if len(ex) else 0, len(arr),
             chash, files_hash, correction.version, correction.offset_ns, correction.uncertainty_ns,
             float(quality.get("score", 0.0)), json.dumps(quality, default=str), time.time()))
        did = int(cur.lastrowid)
        path = d / f"ds-{did:06d}.evt"
        tmp = path.with_suffix(".tmp")
        np.ascontiguousarray(arr).tofile(tmp)          # streams to disk, no in-RAM bytes copy
        tmp.replace(path)
        self.db.execute("UPDATE datasets SET path=? WHERE dataset_id=?", (str(path), did))
        self.db.commit()
        return did

    def dataset(self, dataset_id: int) -> dict:
        r = self.db.execute("SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if not r:
            raise KeyError(f"dataset {dataset_id} not found")
        return dict(r)

    def load_dataset(self, dataset_id: int, mmap: bool = False) -> np.ndarray:
        path = self.dataset(dataset_id)["path"]
        if mmap:
            return np.memmap(path, dtype=E.EVENT_DTYPE, mode="r")      # read-only, paged from disk
        return np.fromfile(path, dtype=E.EVENT_DTYPE)   # one copy, no bytes buffer

    def datasets(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM datasets ORDER BY dataset_id")]

    # ---- runs / experiments ----
    def start_run(self, run_id: str, kind: str, dataset_id: int | None, input_hash: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,NULL,NULL)",
                        (run_id, kind, dataset_id, input_hash, "running", time.time()))
        self.db.commit()

    def end_run(self, run_id: str, status: str, summary: dict) -> None:
        self.db.execute("UPDATE runs SET status=?, ended_wall=?, summary_json=? WHERE run_id=?",
                        (status, time.time(), json.dumps(summary, default=str), run_id))
        self.db.commit()

    def runs(self, kind: str | None = None) -> list[dict]:
        q = "SELECT * FROM runs" + (" WHERE kind=?" if kind else "") + " ORDER BY started_wall"
        return [dict(r) for r in self.db.execute(q, (kind,) if kind else ())]

    def add_experiment(self, name: str, strategy: str, params: dict, input_hash: str, dataset_id: int | None,
                       run_id: str, verdict: str, metrics: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO experiments(name,strategy,params_json,input_hash,dataset_id,run_id,verdict,metrics_json,"
            "created_wall) VALUES(?,?,?,?,?,?,?,?,?)",
            (name, strategy, json.dumps(params, default=str), input_hash, dataset_id, run_id, verdict,
             json.dumps(metrics, default=str), time.time()))
        self.db.commit()
        return int(cur.lastrowid)

    def experiments(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM experiments ORDER BY exp_id")]

    def close(self):
        self.db.close()
