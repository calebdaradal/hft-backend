"""Local web UI (stdlib only). `hft ui` -> http://127.0.0.1:8765 (dark mode).

Read endpoints reuse the platform's own functions; every action runs the real `hft` CLI as a background job, so the UI
can never do anything the CLI cannot. Bound to localhost; Host-header check + custom-header on POST (CSRF / DNS-rebinding).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from hft.core import config
from hft.obs.logs import STREAMS, logs_dir
from hft.obs.render import render

INDEX = Path(__file__).with_name("index.html")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?)?$")
STRATEGIES = ("glft", "imbalance")
EXPORT_FORMATS = ("csv", "json", "jsonl", "parquet")
EXPORT_WHAT = ("logs", "decisions", "orders", "risk", "errors", "recorder", "system", "fills", "equity", "trades", "markouts", "data")


# ------------------------------------------------------------------------------------------------ jobs
class Jobs:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items: dict[int, dict] = {}
        self.seq = 0

    def run(self, title: str, args: list[str]) -> int:
        with self.lock:
            self.seq += 1
            jid = self.seq
            self.items[jid] = {"id": jid, "title": title, "cmd": "hft " + " ".join(args), "status": "running",
                               "started": time.time(), "ended": None, "code": None, "output": ""}
        threading.Thread(target=self._go, args=(jid, args), daemon=True).start()
        return jid

    def call(self, title: str, fn) -> int:
        """Run a Python callable as a job (output = what it prints/returns)."""
        with self.lock:
            self.seq += 1
            jid = self.seq
            self.items[jid] = {"id": jid, "title": title, "cmd": "ui", "status": "running",
                               "started": time.time(), "ended": None, "code": None, "output": ""}
        job = self.items[jid]

        def go() -> None:
            try:
                job["output"] = str(fn() or "")
                job["code"], job["status"] = 0, "done"
            except Exception as e:  # noqa: BLE001
                job["output"] += f"\nERROR: {e}"
                job["code"], job["status"] = 1, "failed"
            job["ended"] = time.time()

        threading.Thread(target=go, daemon=True).start()
        return jid

    def _go(self, jid: int, args: list[str]) -> None:
        job = self.items[jid]
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            p = subprocess.Popen([sys.executable, "-m", "hft", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                 cwd=str(config.PKG_ROOT), creationflags=flags)
            assert p.stdout is not None
            for line in p.stdout:
                if line.startswith("@@PROGRESS|"):               # machine-readable: drives the UI bar + ETA, not shown as text
                    self._progress(job, line)
                    continue
                job["output"] = (job["output"] + line)[-60000:]
            job["code"] = p.wait()
            job["status"] = "done" if job["code"] == 0 else "failed"
        except Exception as e:  # noqa: BLE001
            job["output"] += f"\nUI error: {e}"
            job["status"] = "failed"
        job["ended"] = time.time()

    @staticmethod
    def _progress(job: dict, line: str) -> None:
        """'@@PROGRESS|<0..1 or -1 if unknown>|<label>'. ETA = remaining fraction / speed measured since the first
        real movement (so slow start-up work such as table building doesn't distort it)."""
        try:
            _, f, label = line.rstrip("\r\n").split("|", 2)
            f, now = float(f), time.time()
        except ValueError:
            return
        if f < 0:
            job["progress"] = {"frac": None, "label": label, "eta": None}
            return
        base = job.get("_base")
        if base is None:
            job["_base"] = [now, f, False]
        elif not base[2] and f > base[1]:
            job["_base"] = [now, f, True]                        # first tick: start measuring speed from here
        elif base[2] and f > base[1] and now > base[0]:
            eta = (1.0 - f) * (now - base[0]) / (f - base[1])
            job["progress"] = {"frac": f, "label": label, "eta": eta}
            return
        job["progress"] = {"frac": f, "label": label, "eta": None}

    def listing(self, since: int = 0) -> list[dict]:
        with self.lock:
            return [j for j in sorted(self.items.values(), key=lambda x: -x["id"])][:15]


JOBS = Jobs()


# ------------------------------------------------------------------------------------------------ data helpers
def _jsonl_tail(path: Path, max_bytes: int) -> list[dict]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            raw = f.read()
    except OSError:
        return []
    lines = raw.split(b"\n")
    if size > max_bytes:
        lines = lines[1:]
    out = []
    for ln in lines:
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def tail_stream(stream: str, n: int, max_bytes: int = 1_500_000, run_id: str | None = None) -> list[dict]:
    streams = STREAMS if stream == "all" else (stream,)
    recs: list[dict] = []
    for s in streams:
        d = logs_dir() / s
        for f in sorted(d.glob("*.jsonl"))[-2:] if d.exists() else []:
            recs.extend(_jsonl_tail(f, max_bytes))
    if run_id:
        recs = [r for r in recs if r.get("run_id") == run_id]
    recs.sort(key=lambda r: r.get("ts_ns", 0))
    return recs[-n:]


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _jsonl_all(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def run_folder(name: str) -> Path | None:
    for base in ("paper", "runs"):
        d = config.home() / base / name
        if d.is_dir():
            return d
    return None


def raw_span() -> dict | None:
    """Time range, size and segment count of everything the recorder has written so far."""
    sym = config.cfg("market", "symbol", "BTCUSDT")
    segs = list((config.subdir("raw") / sym).glob("*/seg-*.parquet"))
    if not segs:
        return None
    firsts = [int(p.name.split("-")[1]) / 1e9 for p in segs]
    st = [p.stat() for p in segs]
    return {"symbol": sym, "start": min(firsts), "end": max(s.st_mtime for s in st),
            "segments": len(segs), "mb": round(sum(s.st_size for s in st) / 1e6, 1)}


def state() -> dict:
    from hft.cli.main import _recorder_state
    from hft.paper import service as SV
    from hft.store.catalog import Catalog

    home = config.home()
    du = shutil.disk_usage(home)
    try:
        ds = [{k: d[k] for k in ("dataset_id", "name", "tag", "n_events", "quality_score", "start_ts", "end_ts")} for d in Catalog().datasets()]
    except Exception:  # noqa: BLE001
        ds = []
    paper = []
    pdir = home / "paper"
    for p in sorted(x for x in pdir.iterdir() if x.is_dir()) if pdir.exists() else []:
        spec = SV.load_spec(p.name)
        if spec is None:
            continue
        paper.append({"name": p.name, "spec": asdict(spec), "status": _read_json(p / "status.json"), "service": SV.service_state(p.name)})
    runs = []
    rdir = home / "runs"
    for p in sorted((x for x in rdir.iterdir() if x.is_dir()), key=lambda x: -x.stat().st_mtime)[:15] if rdir.exists() else []:
        runs.append({"name": p.name, "summary": _read_json(p / "summary.json")})
    files = []
    for sub in ("exports", "reports"):
        d = home / sub
        for f in sorted(d.glob("*"), key=lambda x: -x.stat().st_mtime)[:25] if d.exists() else []:
            if f.is_file():
                files.append({"dir": sub, "name": f.name, "size": f.stat().st_size, "mtime": f.stat().st_mtime})
    return {"now": time.time(), "home": str(home), "home_source": config.home_source(),
            "disk_free_gb": round(du.free / 1e9, 1), "disk_total_gb": round(du.total / 1e9, 1),
            "recorder": _recorder_state(), "raw": raw_span(), "datasets": ds, "paper": paper, "runs": runs,
            "readiness": SV.readiness("glft"), "verdict": SV.latest_verdict("glft"), "files": files,
            "jobs": JOBS.listing(), "streams": list(STREAMS), "strategies": list(STRATEGIES)}


def series(name: str) -> dict:
    d = run_folder(name)
    if d is None:
        return {"equity": [], "fills": []}
    eq = _jsonl_all(d / "equity.jsonl")
    step = max(1, len(eq) // 600)
    eq = [{"t": r.get("ts"), "equity": r.get("equity"), "pos": r.get("position"), "mid": r.get("mid")} for r in eq[::step]]
    fills = _jsonl_all(d / "fills.jsonl")[-200:]
    return {"equity": eq, "fills": fills}


def decisions(name: str, n: int, actions: set[str], text: str) -> list[dict]:
    d = run_folder(name)
    rid = (_read_json(d / "status.json") or {}).get("run_id") if d else None
    if d and (d / "decisions.jsonl").exists() and not rid:          # saved replay run
        recs = _jsonl_all(d / "decisions.jsonl")[-20000:]
        for r in recs:
            r.setdefault("event", r.get("action"))
    else:
        recs = tail_stream("decision", 100000, 6_000_000, rid or (name if d else None))
    if actions:
        recs = [r for r in recs if r.get("event") in actions]
    if text:
        t = text.lower()
        recs = [r for r in recs if t in json.dumps(r, default=str).lower()]
    return recs[-n:]


# ------------------------------------------------------------------------------------------------ actions
def _num(v, lo: float, hi: float, name: str) -> str:
    x = float(v)
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return str(x)


def _name(v, default: str = "paper") -> str:
    v = (v or default).strip()
    if not NAME_RE.match(v):
        raise ValueError("name: letters, digits, _ . - only (max 48)")
    return v


def build_action(act: str, p: dict) -> tuple[str, list[str]]:
    if act == "recorder_start":
        return "Start recorder", ["recorder", "start"]
    if act == "recorder_stop":
        return "Stop recorder", ["recorder", "stop"]
    if act in ("paper_start", "paper_resume", "paper_stop", "paper_reset"):
        n = _name(p.get("name"))
        if act == "paper_stop":
            return f"Stop paper '{n}'", ["paper", "stop", "--name", n]
        if act == "paper_resume":
            return f"Resume paper '{n}'", ["paper", "resume", "--name", n]
        if act == "paper_reset":
            note = (p.get("note") or "").strip()
            if len(note) < 3:
                raise ValueError("a note (why it is safe to resume) is required")
            return f"Clear kill on '{n}'", ["paper", "reset-kill", "--name", n, "--note", note]
        strat = p.get("strategy", "glft")
        if strat not in STRATEGIES:
            raise ValueError("unknown strategy")
        args = ["paper", "start", "--name", n, "--strategy", strat, "--capital", _num(p.get("capital", 1000), 10, 1e7, "capital"),
                "--chunk-s", str(int(float(_num(p.get("chunk_s", 600), 30, 86400, "chunk")))),]
        if (p.get("force") or "").strip():
            args += ["--force", p["force"].strip()]
        return f"Start paper '{n}'", args
    if act == "data_build":
        args = ["data", "build"]
        for k in ("start", "end"):
            v = (p.get(k) or "").strip()
            if v:
                if not ISO_RE.match(v):
                    raise ValueError(f"{k}: use YYYY-MM-DD or YYYY-MM-DDTHH:MM (UTC)")
                args += [f"--{k}", v]
        nm = (p.get("name") or "").strip()
        if nm:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", nm):
                raise ValueError("name: letters, digits, _ . - only")
            args += ["--name", nm]
        return "Build dataset", args
    if act == "controls":
        return "Validation controls", ["research", "controls"]
    if act == "evaluate":
        if p.get("strategy", "glft") not in STRATEGIES:
            raise ValueError("unknown strategy")
        return f"Evaluate dataset {int(p['dataset'])}", ["research", "evaluate", str(int(p["dataset"])), "--strategy", p.get("strategy", "glft")]
    if act == "replay":
        strat = p.get("strategy", "glft")
        if strat not in STRATEGIES:
            raise ValueError("unknown strategy")
        return f"Replay dataset {int(p['dataset'])}", ["replay", str(int(p["dataset"])), "--strategy", strat,
                                                            "--capital", _num(p.get("capital", 1000), 10, 1e7, "capital")]
    if act == "report":
        n = _name(p.get("name"))
        return f"Report '{n}'", ["report", "--name", n]
    if act == "export":
        what, fmt = p.get("what"), p.get("format", "csv")
        if what not in EXPORT_WHAT or fmt not in EXPORT_FORMATS:
            raise ValueError("bad export selection")
        args = ["export", what, "--format", fmt]
        if p.get("name"):
            args += ["--name", _name(p["name"])]
        if p.get("dataset") not in (None, ""):
            args += ["--dataset", str(int(p["dataset"]))]
        return f"Export {what} ({fmt})", args
    if act == "filters":
        return "Check exchange filters", ["data", "filters"]
    raise ValueError(f"unknown action {act}")


# ------------------------------------------------------------------------------------------------ data folder
def change_home(path: str, copy: bool) -> int:
    """Switch the data folder (persisted in data_folder.txt). Refused while the recorder or a paper run is alive."""
    from hft.cli.main import _recorder_state
    from hft.paper import service as SV

    if config.home_source() == "env":
        raise ValueError("HFT_HOME environment variable is set and overrides this setting; remove it first")
    path = (path or "").strip().strip('"')
    if path and not Path(path).is_absolute():
        raise ValueError("use a full path, e.g. D:\\hft-data")
    rec = _recorder_state()
    if rec and rec.get("alive"):
        raise ValueError("stop the recorder first")
    pdir = config.home() / "paper"
    for p in (x for x in pdir.iterdir() if x.is_dir()) if pdir.exists() else []:
        sv = SV.service_state(p.name)
        if sv and sv.get("alive"):
            raise ValueError(f"stop paper run '{p.name}' first")
    old = config.home()
    new = Path(path) if path else config.PKG_ROOT / "var"
    if new.resolve() == old.resolve():
        raise ValueError("that is already the data folder")
    if copy and (str(new.resolve()).startswith(str(old.resolve())) or str(old.resolve()).startswith(str(new.resolve()))):
        raise ValueError("old and new folders cannot be inside one another")
    new.mkdir(parents=True, exist_ok=True)

    def work() -> str:
        msg = ""
        if copy and old.exists():
            shutil.copytree(old, new, dirs_exist_ok=True)
            msg = f"copied {old} -> {new}\n"
        config.set_home(path or None)
        return msg + f"data folder is now {config.home()}\n(old data left untouched at {old}; delete it yourself once you are happy)"

    return JOBS.call("Change data folder", work)


# ------------------------------------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "hft-ui"

    def log_message(self, *a) -> None:  # quiet
        pass

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        return host in ("127.0.0.1", "localhost")

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._json(state())
            if u.path == "/api/series":
                return self._json(series(_name(q.get("name"))))
            if u.path == "/api/decisions":
                acts = {a for a in (q.get("actions") or "").split(",") if a}
                return self._json({"records": decisions(_name(q.get("name")), min(int(q.get("n", 200)), 2000), acts, q.get("q", ""))})
            if u.path == "/api/logs":
                s = q.get("stream", "all")
                if s != "all" and s not in STREAMS:
                    return self._json({"error": "bad stream"}, 400)
                recs = tail_stream(s, min(int(q.get("n", 200)), 2000))
                text = (q.get("q") or "").lower()
                if text:
                    recs = [r for r in recs if text in json.dumps(r, default=str).lower()]
                return self._json({"records": [{"line": render(r), "rec": r} for r in recs]})
            if u.path == "/api/job":
                j = JOBS.items.get(int(q.get("id", 0)))
                return self._json(j or {"error": "no such job"}, 200 if j else 404)
            if u.path.startswith("/files/"):
                _, _, sub, fname = u.path.split("/", 3)
                if sub not in ("exports", "reports") or "/" in unquote(fname) or "\\" in unquote(fname):
                    return self._send(404, b"not found", "text/plain")
                f = config.home() / sub / unquote(fname)
                if not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                ctype = "text/html; charset=utf-8" if f.suffix == ".html" else "application/octet-stream"
                extra = {} if f.suffix == ".html" else {"Content-Disposition": f'attachment; filename="{f.name}"'}
                return self._send(200, f.read_bytes(), ctype, extra)
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok() or self.headers.get("X-HFT-UI") != "1":
            return self._send(403, b"forbidden", "text/plain")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/home":
                return self._json({"job": change_home(body.get("path", ""), bool(body.get("copy")))})
            if self.path != "/api/action":
                return self._send(404, b"not found", "text/plain")
            title, args = build_action(body.get("action", ""), body.get("params") or {})
            return self._json({"job": JOBS.run(title, args)})
        except (ValueError, KeyError, TypeError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e)}, 500)


def serve(port: int = 8765, open_browser: bool = True) -> int:
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"cannot bind 127.0.0.1:{port}: {e}\n(is the UI already running? try --port <other>)")
        return 1
    url = f"http://127.0.0.1:{port}/"
    print(f"HFT control panel: {url}   (Ctrl+C to stop; the recorder and paper services keep running independently)")
    if open_browser:
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
