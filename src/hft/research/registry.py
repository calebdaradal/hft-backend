"""Experiment registry (spec §11.1, RE-1..3) + gate-config versions (WF-7) + pre-evaluation declarations (VA-11)
+ control results (CO-1..6). Lives in the same SQLite catalog; append-only; every run is retrievable with its full
configuration and code version."""
from __future__ import annotations

import json
import time

from ..core.hashing import canonical_input_hash, hash_obj
from ..store.catalog import Catalog

PLATFORM_VERSION = "0.1.0"

SCHEMA = """
CREATE TABLE IF NOT EXISTS registry(
  exp_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, strategy_id TEXT, strategy_version TEXT, code_hash TEXT,
  dataset_id INTEGER, dataset_hash TEXT, clock_version TEXT, models_json TEXT, params_json TEXT, seed INTEGER,
  input_hash TEXT, platform_version TEXT, pipeline_version TEXT, fixture INTEGER, sweep_id INTEGER, run_id TEXT,
  results_json TEXT, verdict TEXT, created_wall REAL);
CREATE TABLE IF NOT EXISTS sweeps(sweep_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, strategy_id TEXT,
  created_wall REAL);
CREATE TABLE IF NOT EXISTS gate_configs(version TEXT PRIMARY KEY, config_hash TEXT, config_json TEXT,
  created_wall REAL);
CREATE TABLE IF NOT EXISTS declarations(decl_id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, decl_hash TEXT,
  decl_json TEXT, created_wall REAL);
CREATE TABLE IF NOT EXISTS controls(ctl_id INTEGER PRIMARY KEY AUTOINCREMENT, pipeline_version TEXT, control TEXT,
  passed INTEGER, detail_json TEXT, created_wall REAL);
"""


class FixtureEvidenceError(RuntimeError):
    """CO-6: integration fixtures can never feed a gate or a performance claim."""


class Registry:
    def __init__(self, cat: Catalog):
        self.cat = cat
        self.db = cat.db
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ------------------------------------------------------------------ experiments (RE-1..3)
    def start_sweep(self, name: str, strategy_id: str) -> int:
        cur = self.db.execute("INSERT INTO sweeps(name,strategy_id,created_wall) VALUES(?,?,?)",
                              (name, strategy_id, time.time()))
        self.db.commit()
        return int(cur.lastrowid)

    def input_hash(self, *, dataset_id: int, code_hash: str, params: dict, models: dict, seed: int,
                   venue_config_version: str = "v1") -> str:
        ds = self.cat.dataset(dataset_id)
        return canonical_input_hash({
            "dataset_hash": ds["content_hash"], "venue_config_version": venue_config_version,
            "clock_correction_version": ds["clock_correction_version"], "strategy_code_hash": code_hash,
            "params": params, "model_selections": models, "seed": seed, "platform_version": PLATFORM_VERSION})

    def record(self, *, name: str, strategy_id: str, strategy_version: str, code_hash: str, dataset_id: int,
               params: dict, models: dict, seed: int, results: dict, verdict: str = "", fixture: bool = False,
               sweep_id: int | None = None, run_id: str = "", pipeline_version: str = "") -> int:
        ds = self.cat.dataset(dataset_id)
        ih = self.input_hash(dataset_id=dataset_id, code_hash=code_hash, params=params, models=models, seed=seed)
        cur = self.db.execute(
            "INSERT INTO registry(name,strategy_id,strategy_version,code_hash,dataset_id,dataset_hash,clock_version,"
            "models_json,params_json,seed,input_hash,platform_version,pipeline_version,fixture,sweep_id,run_id,"
            "results_json,verdict,created_wall) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (name, strategy_id, strategy_version, code_hash, dataset_id, ds["content_hash"],
             ds["clock_correction_version"], json.dumps(models, sort_keys=True, default=str),
             json.dumps(params, sort_keys=True, default=str), int(seed), ih, PLATFORM_VERSION, pipeline_version,
             int(bool(fixture)), sweep_id, run_id, json.dumps(results, sort_keys=True, default=str), verdict,
             time.time()))
        self.db.commit()
        return int(cur.lastrowid)

    def get(self, exp_id: int) -> dict:
        r = self.db.execute("SELECT * FROM registry WHERE exp_id=?", (exp_id,)).fetchone()
        if not r:
            raise KeyError(f"experiment {exp_id} not found")
        d = dict(r)
        for k in ("models", "params", "results"):
            d[k] = json.loads(d.pop(k + "_json"))
        d["fixture"] = bool(d["fixture"])
        return d

    def all(self, strategy_id: str | None = None) -> list[dict]:
        q = "SELECT exp_id FROM registry" + (" WHERE strategy_id=?" if strategy_id else "") + " ORDER BY exp_id"
        return [self.get(int(r[0])) for r in self.db.execute(q, (strategy_id,) if strategy_id else ())]

    def trials(self, *, sweep_id: int | None = None, strategy_id: str | None = None) -> int:
        """RE-2: number of trials the significance layer must deflate by."""
        if sweep_id is not None:
            return int(self.db.execute("SELECT COUNT(*) FROM registry WHERE sweep_id=?", (sweep_id,)).fetchone()[0])
        if strategy_id is not None:
            return int(self.db.execute("SELECT COUNT(*) FROM registry WHERE strategy_id=?",
                                       (strategy_id,)).fetchone()[0])
        return int(self.db.execute("SELECT COUNT(*) FROM registry").fetchone()[0])

    def evidence(self, exp_id: int) -> dict:
        """CO-6: the only door a gate or performance claim may use."""
        e = self.get(exp_id)
        if e["fixture"]:
            raise FixtureEvidenceError(f"experiment {exp_id} ({e['strategy_id']}) is an integration fixture")
        return e

    # ------------------------------------------------------------------ gate-config versions (WF-7)
    def register_gate_config(self, version: str, cfg: dict) -> str:
        h = hash_obj(cfg)
        r = self.db.execute("SELECT config_hash FROM gate_configs WHERE version=?", (version,)).fetchone()
        if r:
            if r[0] != h:
                raise ValueError(f"gate config {version!r} already registered with different parameters; "
                                 "register a new version")
            return h
        self.db.execute("INSERT INTO gate_configs VALUES(?,?,?,?)",
                        (version, h, json.dumps(cfg, sort_keys=True), time.time()))
        self.db.commit()
        return h

    def gate_config(self, version: str) -> dict:
        r = self.db.execute("SELECT config_json FROM gate_configs WHERE version=?", (version,)).fetchone()
        if not r:
            raise KeyError(f"gate config {version!r} not registered")
        return json.loads(r[0])

    # ------------------------------------------------------------------ pre-evaluation declarations (VA-11)
    def declare(self, subject: str, decl: dict) -> str:
        h = hash_obj(decl)
        self.db.execute("INSERT INTO declarations(subject,decl_hash,decl_json,created_wall) VALUES(?,?,?,?)",
                        (subject, h, json.dumps(decl, sort_keys=True, default=str), time.time()))
        self.db.commit()
        return h

    def declaration(self, subject: str) -> tuple[dict, str]:
        r = self.db.execute("SELECT decl_json, decl_hash FROM declarations WHERE subject=? ORDER BY decl_id LIMIT 1",
                            (subject,)).fetchone()
        if not r:
            raise KeyError(f"no pre-evaluation declaration for {subject!r}")
        return json.loads(r[0]), r[1]

    # ------------------------------------------------------------------ controls (CO-1..6)
    def record_control(self, pipeline_version: str, control: str, passed: bool, detail: dict) -> None:
        self.db.execute("INSERT INTO controls(pipeline_version,control,passed,detail_json,created_wall) "
                        "VALUES(?,?,?,?,?)", (pipeline_version, control, int(passed),
                                              json.dumps(detail, default=str), time.time()))
        self.db.commit()

    def controls_green(self, pipeline_version: str, required=("CO-1", "CO-2", "CO-3", "CO-4")) -> bool:
        """CO-5: green only if the latest result of every required control at THIS pipeline version passed."""
        for c in required:
            r = self.db.execute("SELECT passed FROM controls WHERE pipeline_version=? AND control=? "
                                "ORDER BY ctl_id DESC LIMIT 1", (pipeline_version, c)).fetchone()
            if not r or not r[0]:
                return False
        return True
