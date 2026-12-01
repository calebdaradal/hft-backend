"""Paper-trading service: feeds PaperEngine with chunks of LIVE-RECORDED segments, crash-safe and resumable.

State per run lives in `<home>/paper/<name>/`: config.json (frozen spec), source.jsonl (chunk -> wall window, used by
`hft paper verify`), service.json (pid + heartbeat), stop (operator stop-file), plus the engine's own state files.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from hft.core import config
from hft.core.accounting import Fill, Ledger
from hft.core.clock import ClockCorrection
from hft.data import normalizer as N
from hft.monitor.monitor import Profile, build_profile
from hft.obs.logs import get_logger
from hft.paper.engine import PaperConfig, PaperEngine, STOPPED, paper_risk_config
from hft.research import evaluate as EV

S = 10**9
GATE_NEED = ("G0", "G1", "G2", "G3")


# ------------------------------------------------------------------------------------------------ spec / paths
@dataclass
class PaperSpec:
    name: str = "paper"
    strategy: str = "glft"
    queue: str = "risk_adverse"
    capital: float = 1000.0
    symbol: str = "BTCUSDT"
    chunk_s: int = 600
    offset_ns: int = 0
    uncertainty_ns: int = 0
    scan_wall_ns: int = 0            # source position: everything before this wall time is consumed
    forced: str = ""                 # non-empty = started without a passing research verdict (reason)
    profile: str = ""
    created: float = 0.0


def paper_dir(name: str) -> Path:
    return config.subdir("paper", name)


def load_spec(name: str) -> PaperSpec | None:
    p = paper_dir(name) / "config.json"
    return PaperSpec(**json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


def save_spec(spec: PaperSpec) -> None:
    p = paper_dir(spec.name) / "config.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(spec), indent=1), encoding="utf-8")
    os.replace(tmp, p)


def sim_config(spec: PaperSpec):
    return replace(EV._base_cfg(spec.queue), start_balance=spec.capital)


def make_engine(spec: PaperSpec, **kw) -> PaperEngine:
    prof = Profile.load(spec.profile) if spec.profile and Path(spec.profile).exists() else None
    pc = PaperConfig(name=spec.name, capital=spec.capital, **kw)
    cls = EV.STRATEGIES[spec.strategy]
    return PaperEngine(cls, sim_config(spec), paper_dir(spec.name), cfg=pc, risk_cfg=paper_risk_config(spec.capital),
                       profile=prof)


# ------------------------------------------------------------------------------------------------ profile / verdict
def profile_from_fills(strategy_id: str, fills: list, duration_ns: float, source: str, capital: float = 1000.0) -> Profile:
    """Per-fill realised-net increments (fees included) -> healthy-performance profile for the monitor."""
    led, prev, xs = Ledger(capital), 0.0, []
    for f in fills:
        led.apply(f if isinstance(f, Fill) else Fill(**{k: f[k] for k in Fill.__dataclass_fields__ if k in f}))
        xs.append(led.realized_net - prev)
        prev = led.realized_net
    return build_profile(strategy_id, xs, duration_ns, source)


def latest_verdict(strategy: str) -> dict | None:
    best = None
    for p in config.subdir("reports").glob("eval-*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("strategy") == strategy and (best is None or p.stat().st_mtime > best[0]):
            best = (p.stat().st_mtime, d)
    return best[1] if best else None


def readiness(strategy: str = "glft") -> dict:
    """The single yes/no: may paper trading start? (needs recorded evidence + a PASS research verdict)."""
    actions: list[str] = []
    v = latest_verdict(strategy)
    checks = {"research_verdict_exists": v is not None,
              "evidence_not_legacy": bool(v and v.get("evidence")),
              "gates_G0_G3_pass": bool(v and v.get("overall") == "PASS")}
    if v is None:
        actions += ["hft recorder start   (leave running, keep PC awake)",
                    "hft data build --start <iso> --end <iso>   (after enough hours are recorded)",
                    "hft research controls ; hft research evaluate <dataset_id>"]
    elif not v.get("evidence"):
        actions.append("latest dataset is legacy/not evidence: record fresh data with the current recorder, rebuild, re-evaluate")
    elif v.get("overall") != "PASS":
        actions.append(f"verdict {v.get('overall')} {v.get('gates')}: " + (v.get("note") or "see `hft research show <eval_id>`"))
        if v.get("gates", {}).get("G3") == "INSUFFICIENT":
            actions.append(f"record more data: need ~{v.get('hours_needed_for_g3', 0):.1f} h, have {v.get('span_hours', 0):.2f} h")
    return {"ready": all(checks.values()), "checks": checks, "verdict": (v or {}).get("overall"),
            "gates": (v or {}).get("gates"), "actions": actions}


# ------------------------------------------------------------------------------------------------ source
class RecordedSource:
    """Chunks the recorder's finished segments. A chunk re-reads a warm-up so its first event is a depth snapshot."""

    def __init__(self, spec: PaperSpec, root: Path | None = None, snapshot_interval_s: float | None = None,
                 segment_s: float | None = None):
        self.spec = spec
        self.root = Path(root) if root else config.subdir("raw")
        snap = snapshot_interval_s if snapshot_interval_s is not None else config.cfg("recorder", "snapshot_interval_s", 600)
        seg = segment_s if segment_s is not None else config.cfg("recorder", "segment_seconds", 30)
        self.warm = int((snap + 2 * seg) * S)
        self.corr = ClockCorrection(spec.offset_ns, spec.uncertainty_ns, 0, "frozen")

    def firsts(self) -> list[tuple[int, Path]]:
        out = []
        for p in sorted((self.root / self.spec.symbol).glob("*/seg-*.parquet")):
            out.append((int(p.name.split("-")[1]), p))
        return sorted(out)

    def latest_wall(self) -> int:
        f = self.firsts()
        return f[-1][0] if f else 0

    def window(self, scan: int) -> tuple[int, int] | None:
        """Wall window [scan, end) once at least chunk_s of finished data is available beyond `scan`."""
        end = self.latest_wall()            # the last finished segment's start: its rows are excluded (conservative)
        if end - scan >= self.spec.chunk_s * S:
            return scan, min(end, scan + self.spec.chunk_s * S)
        return None

    def build(self, w_from: int, w_to: int) -> np.ndarray:
        files = N.segment_files(self.root, self.spec.symbol, w_from - self.warm, w_to)
        arr, _ = N.normalize(files, self.corr, 0, start_ns=w_from - self.warm, end_ns=w_to)
        return arr


def freeze_clock(spec: PaperSpec, root: Path | None = None) -> PaperSpec:
    src = RecordedSource(spec, root)
    files = [p for _, p in src.firsts()][-40:]
    if files:
        c = N.estimate_correction(files)
        spec.offset_ns, spec.uncertainty_ns = int(c.offset_ns), int(c.uncertainty_ns)
    return spec


# ------------------------------------------------------------------------------------------------ service
def _hb(name: str, **kw) -> None:
    p = paper_dir(name) / "service.json"
    d = {"pid": os.getpid(), "heartbeat": time.time(), **kw}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, p)


def service_state(name: str) -> dict:
    p = paper_dir(name) / "service.json"
    if not p.exists():
        return {"alive": False}
    d = json.loads(p.read_text(encoding="utf-8"))
    alive = False
    try:
        from hft.cli.main import _pid_alive
        alive = _pid_alive(int(d["pid"])) and time.time() - d["heartbeat"] < 900
    except Exception:
        pass
    return {**d, "alive": alive}


def run_paper(name: str, *, once: bool = False, max_chunks: int | None = None, poll_s: float = 10.0,
              root: Path | None = None, log=None) -> dict:
    """Process chunks until stopped, a stop condition fires, or (once/max_chunks) the available data is consumed."""
    log = log or get_logger("paper")
    spec = load_spec(name)
    if spec is None:
        raise SystemExit(f"no paper run named '{name}' (hft paper start)")
    stop_f = paper_dir(name) / "stop"
    stop_f.unlink(missing_ok=True)
    eng = make_engine(spec)
    src = RecordedSource(spec, root)
    if spec.scan_wall_ns <= 0:                       # fresh run: begin at the live edge (never backfill from epoch 0)
        spec.scan_wall_ns = src.latest_wall()
        save_spec(spec)
    log.info("paper_service_start", name=name, strategy=spec.strategy, capital=spec.capital, resumed=eng.resumed,
             scan_wall_ns=spec.scan_wall_ns, forced=spec.forced or None)
    done = 0
    sf = paper_dir(name) / "source.jsonl"
    try:
        while True:
            _hb(name, chunk=eng.chunk, status=eng.status)
            if stop_f.exists():
                log.info("paper_service_stop", reason="operator stop-file")
                break
            if eng.status in STOPPED:
                log.warn("paper_service_stop", reason=f"engine {eng.status}: {eng.reason}")
                break
            w = src.window(spec.scan_wall_ns)
            if w is None:
                if once:
                    break
                time.sleep(poll_s)
                continue
            ev = src.build(*w)
            with open(sf, "a", encoding="utf-8") as f:                     # write-ahead: which window this chunk is
                f.write(json.dumps({"chunk": eng.chunk, "wall_from": w[0], "wall_to": w[1]}) + "\n")
            before = eng.cursor
            if len(ev):
                eng.step_chunk(ev)
            else:
                log.warn("paper_chunk_empty", wall_from=w[0], wall_to=w[1])
            spec.scan_wall_ns = w[1]
            save_spec(spec)
            done += 1
            if eng.cursor == before and eng.status == "idle":
                log.warn("paper_chunk_no_progress", wall_from=w[0], wall_to=w[1])
            if max_chunks is not None and done >= max_chunks:
                break
    finally:
        out = eng.summary()
        eng.close()
        (paper_dir(name) / "service.json").unlink(missing_ok=True)
    return out


def source_chunks(name: str, root: Path | None = None) -> list[tuple[np.ndarray, int | None]]:
    spec = load_spec(name)
    src = RecordedSource(spec, root)
    sf = paper_dir(name) / "source.jsonl"
    rows = [json.loads(l) for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()] if sf.exists() else []
    seen, out = set(), []
    for r in rows:                                   # a crashed chunk may be logged twice; keep the last window per chunk
        seen.add(r["chunk"])
    last = {r["chunk"]: r for r in rows}
    for c in sorted(last):
        r = last[c]
        ev = src.build(r["wall_from"], r["wall_to"])
        if len(ev):
            out.append((ev, None))
    return out
