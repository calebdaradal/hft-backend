"""REST routes. Everything except /api/health and /api/auth/login requires the admin session cookie."""
from __future__ import annotations

import json
import time
from importlib import metadata

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from hft.api import auth, bot, db, jobs, live, mirror, params
from hft.api.db import get_session
from hft.api.models import AuditLog, RunSpec, RunSummary, SqliteMirror, StrategyPreset, User
from hft.core import config
from hft.obs.logs import STREAMS
from hft.obs.render import render
from hft.ui import server as legacy        # data readers + validated CLI action builder shared with the stdlib panel

public = APIRouter(prefix="/api")
router = APIRouter(prefix="/api", dependencies=[Depends(auth.current_user)])


def _version() -> str:
    try:
        return metadata.version("hft-platform")
    except metadata.PackageNotFoundError:
        return "dev"


# ------------------------------------------------------------------------------------------------ health / auth
class LoginIn(BaseModel):
    username: str
    password: str


class MeOut(BaseModel):
    username: str


class HealthOut(BaseModel):
    ok: bool
    db: bool
    version: str
    live_enabled: bool


@public.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    d = db.ping()
    return HealthOut(ok=d, db=d, version=_version(), live_enabled=live.status()["enabled"])


@public.post("/auth/login", response_model=MeOut)
def login(body: LoginIn, request: Request, response: Response, s: Session = Depends(get_session)) -> MeOut:
    ip = auth.client_ip(request)
    if auth.throttled(ip):
        raise HTTPException(429, "too many attempts, try again in a few minutes")
    if auth.CSRF_HEADER not in request.headers:
        raise HTTPException(403, "missing X-HFT header")
    u = s.scalar(select(User).where(User.username == body.username))
    if u is None or not auth.verify_password(body.password, u.password_hash):
        auth.note_failure(ip)
        auth.audit(s, body.username[:64], "login", ip=ip, ok=False)
        s.commit()
        raise HTTPException(401, "invalid credentials")
    auth.clear_failures(ip)
    u.last_login = time.time()
    token = auth.create_session(s, u, ip, request.headers.get("user-agent", ""))
    auth.audit(s, u.username, "login", ip=ip)
    auth.set_cookie(response, token)
    return MeOut(username=u.username)


@router.post("/auth/logout")
def logout(request: Request, response: Response, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    tok = request.cookies.get(auth.COOKIE)
    if tok:
        from hft.api.models import AuthSession
        s.execute(delete(AuthSession).where(AuthSession.token_hash == auth._tok_hash(tok)))
    auth.audit(s, user.username, "logout", ip=auth.client_ip(request))
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


@router.get("/auth/me", response_model=MeOut)
def me(user: User = Depends(auth.current_user)) -> MeOut:
    return MeOut(username=user.username)


# ------------------------------------------------------------------------------------------------ read: state / series / logs
@router.get("/state")
def state() -> dict:
    st = legacy.state()
    st["jobs"] = jobs.listing(15)
    st["live"] = live.status()
    return st


@router.get("/series")
def series(name: str = Query(pattern=legacy.NAME_RE.pattern)) -> dict:
    return legacy.series(name)


@router.get("/decisions")
def decisions(name: str = Query(pattern=legacy.NAME_RE.pattern), n: int = Query(200, ge=1, le=2000),
              actions: str = "", q: str = "") -> dict:
    acts = {a for a in actions.split(",") if a}
    return {"records": legacy.decisions(name, n, acts, q)}


@router.get("/logs")
def logs(stream: str = "all", n: int = Query(200, ge=1, le=2000), q: str = "", run_id: str | None = None) -> dict:
    if stream != "all" and stream not in STREAMS:
        raise HTTPException(400, "bad stream")
    recs = legacy.tail_stream(stream, n, run_id=run_id)
    if q:
        t = q.lower()
        recs = [r for r in recs if t in json.dumps(r, default=str).lower()]
    return {"records": [{"line": render(r), "rec": r} for r in recs]}


@router.get("/files/{sub}/{name}")
def get_file(sub: str, name: str) -> FileResponse:
    if sub not in ("exports", "reports") or "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(404, "not found")
    f = config.home() / sub / name
    if not f.is_file():
        raise HTTPException(404, "not found")
    if f.suffix == ".html":
        return FileResponse(f, media_type="text/html")
    return FileResponse(f, filename=f.name, media_type="application/octet-stream")


# ------------------------------------------------------------------------------------------------ jobs / actions
class ActionIn(BaseModel):
    action: str
    params: dict = Field(default_factory=dict)


class PaperStartIn(BaseModel):
    name: str
    strategy: str = "glft"
    capital: float = 1000
    chunk_s: int = 600
    force: str = ""
    preset_id: int | None = None
    overrides: dict = Field(default_factory=dict, description="{'risk': {'max_net_position_usdt': 200}} - see /api/params/schema")


class JobOut(BaseModel):
    id: int
    title: str
    action: str
    cmd: str
    status: str
    started: float
    ended: float | None
    code: int | None
    username: str
    progress: dict | None
    output: str | None = None


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(limit: int = Query(30, ge=1, le=200)) -> list[dict]:
    return jobs.listing(limit)


@router.get("/jobs/{jid}", response_model=JobOut)
def get_job(jid: int) -> dict:
    j = jobs.get(jid)
    if j is None:
        raise HTTPException(404, "no such job")
    return j


def _audit(s: Session, user: User, request: Request, action: str, detail: dict, ok: bool = True) -> None:
    auth.audit(s, user.username, action, json.dumps(detail, default=str)[:4000], auth.client_ip(request), ok)


def _start_paper(s: Session, user: User, request: Request, b: PaperStartIn) -> dict:
    try:
        legacy.build_action("paper_start", {"name": b.name, "strategy": b.strategy, "capital": b.capital,
                                            "chunk_s": b.chunk_s, "force": b.force})
        over = dict(b.overrides)
        if b.preset_id is not None:
            p = s.get(StrategyPreset, b.preset_id)
            if p is None:
                raise ValueError("unknown preset")
            over = {**json.loads(p.params_json), **over}
        clean = params.validate(over)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e)) from None
    title, args = legacy.build_action("paper_start", {"name": b.name, "strategy": b.strategy, "capital": b.capital,
                                                      "chunk_s": b.chunk_s, "force": b.force})
    try:
        ov_path = params.write_override(b.name, clean)
        if ov_path is None:
            params.override_path(b.name).unlink(missing_ok=True)       # never inherit a stale override from an old run
    except OSError as e:
        raise HTTPException(500, f"cannot write run parameters under {config.home()}: {e}") from None
    jid = jobs.run(title, args, "paper_start", user.username, env=params.env_for(b.name))
    bot.note_started(b.name)
    spec = s.scalar(select(RunSpec).where(RunSpec.run_name == b.name)) or RunSpec(run_name=b.name)
    spec.kind, spec.strategy, spec.capital = "paper", b.strategy, float(b.capital)
    spec.params_json, spec.preset_id, spec.job_id, spec.created_by, spec.created = json.dumps(clean), b.preset_id, jid, user.username, time.time()
    s.add(spec)
    _audit(s, user, request, "paper_start", {"name": b.name, "strategy": b.strategy, "capital": b.capital, "overrides": clean, "job": jid})
    return {"job": jid, "overrides": clean}


@router.post("/paper/start")
def paper_start(b: PaperStartIn, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    return _start_paper(s, user, request, b)


@router.post("/actions")
def action(b: ActionIn, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    if b.action == "paper_start":
        p = b.params
        return _start_paper(s, user, request, PaperStartIn(
            name=p.get("name") or "paper", strategy=p.get("strategy", "glft"), capital=p.get("capital", 1000),
            chunk_s=p.get("chunk_s", 600), force=p.get("force", ""), preset_id=p.get("preset_id"),
            overrides=p.get("overrides") or {}))
    try:
        title, args = legacy.build_action(b.action, b.params)
    except (ValueError, KeyError, TypeError) as e:
        _audit(s, user, request, b.action, {"params": b.params, "error": str(e)}, ok=False)
        s.commit()
        raise HTTPException(400, str(e)) from None
    if b.action in BOT_ACTIONS:                                    # direct, supervised control (no job round-trip)
        try:
            msg = BOT_ACTIONS[b.action](str(b.params.get("name") or "paper"))
        except (ValueError, KeyError) as e:
            _audit(s, user, request, b.action, {"params": b.params, "error": str(e)}, ok=False)
            s.commit()
            raise HTTPException(400, str(e)) from None
        except (SystemExit, OSError, RuntimeError) as e:
            _audit(s, user, request, b.action, {"params": b.params, "error": str(e)}, ok=False)
            s.commit()
            raise HTTPException(500, str(e) or type(e).__name__) from None
        _audit(s, user, request, b.action, {"params": b.params, "result": msg})
        return {"job": None, "message": msg}
    jid = jobs.run(title, args, b.action, user.username)
    _audit(s, user, request, b.action, {"params": b.params, "job": jid})
    return {"job": jid}


# ------------------------------------------------------------------------------------------------ bot control / health
BOT_ACTIONS = {
    "recorder_start": lambda _n: bot.turn_on("recorder"),
    "recorder_stop": lambda _n: bot.turn_off("recorder"),
    "paper_resume": lambda n: bot.turn_on("paper", n),
    "paper_stop": lambda n: bot.turn_off("paper", n),
}


@router.get("/bot/health")
def bot_health() -> dict:
    return bot.health()


@router.post("/bot/recorder/{op}")
def bot_recorder(op: str, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    fns = {"start": lambda: bot.turn_on("recorder"), "stop": lambda: bot.turn_off("recorder"), "restart": bot.restart_recorder}
    return _bot_call(s, user, request, f"recorder_{op}", fns, op, {})


@router.post("/bot/paper/{name}/{op}")
def bot_paper(name: str, op: str, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    if not legacy.NAME_RE.fullmatch(name):
        raise HTTPException(400, "bad run name")
    fns = {"start": lambda: bot.turn_on("paper", name), "stop": lambda: bot.turn_off("paper", name)}
    return _bot_call(s, user, request, f"paper_{op}", fns, op, {"name": name})


def _bot_call(s: Session, user: User, request: Request, action: str, fns: dict, op: str, detail: dict) -> dict:
    if op not in fns:
        raise HTTPException(404, f"unknown operation '{op}'")
    try:
        msg = fns[op]()
    except ValueError as e:
        _audit(s, user, request, action, {**detail, "error": str(e)}, ok=False)
        s.commit()
        raise HTTPException(400, str(e)) from None
    except (SystemExit, OSError, RuntimeError) as e:
        _audit(s, user, request, action, {**detail, "error": str(e)}, ok=False)
        s.commit()
        raise HTTPException(500, str(e) or type(e).__name__) from None
    _audit(s, user, request, action, {**detail, "result": msg})
    return {"message": msg}


# ------------------------------------------------------------------------------------------------ params / presets / runs
class PresetIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,48}$")
    strategy: str = "glft"
    params: dict = Field(default_factory=dict)
    note: str = Field("", max_length=255)


class PresetOut(BaseModel):
    id: int
    name: str
    strategy: str
    params: dict
    note: str
    updated: float


def _preset_out(p: StrategyPreset) -> PresetOut:
    return PresetOut(id=p.id, name=p.name, strategy=p.strategy, params=json.loads(p.params_json), note=p.note, updated=p.updated)


@router.get("/params/schema")
def params_schema() -> dict:
    return {"params": params.schema(), "strategies": list(legacy.STRATEGIES)}


@router.get("/presets", response_model=list[PresetOut])
def list_presets(s: Session = Depends(get_session)) -> list[PresetOut]:
    return [_preset_out(p) for p in s.scalars(select(StrategyPreset).order_by(StrategyPreset.name))]


def _save_preset(s: Session, p: StrategyPreset, b: PresetIn) -> PresetOut:
    if b.strategy not in legacy.STRATEGIES:
        raise HTTPException(400, "unknown strategy")
    try:
        clean = params.validate(b.params)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    p.name, p.strategy, p.params_json, p.note, p.updated = b.name, b.strategy, json.dumps(clean), b.note, time.time()
    s.add(p)
    s.flush()
    return _preset_out(p)


@router.post("/presets", response_model=PresetOut)
def create_preset(b: PresetIn, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> PresetOut:
    if s.scalar(select(StrategyPreset.id).where(StrategyPreset.name == b.name)):
        raise HTTPException(409, "a preset with that name exists")
    out = _save_preset(s, StrategyPreset(created=time.time()), b)
    _audit(s, user, request, "preset_create", {"name": b.name})
    return out


@router.put("/presets/{pid}", response_model=PresetOut)
def update_preset(pid: int, b: PresetIn, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> PresetOut:
    p = s.get(StrategyPreset, pid)
    if p is None:
        raise HTTPException(404, "no such preset")
    dup = s.scalar(select(StrategyPreset.id).where(StrategyPreset.name == b.name, StrategyPreset.id != pid))
    if dup:
        raise HTTPException(409, "a preset with that name exists")
    out = _save_preset(s, p, b)
    _audit(s, user, request, "preset_update", {"id": pid, "name": b.name})
    return out


@router.delete("/presets/{pid}")
def delete_preset(pid: int, request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    p = s.get(StrategyPreset, pid)
    if p is None:
        raise HTTPException(404, "no such preset")
    s.delete(p)
    _audit(s, user, request, "preset_delete", {"id": pid, "name": p.name})
    return {"ok": True}


class RunOut(BaseModel):
    run_name: str
    kind: str
    status: str
    strategy: str
    equity: float | None
    pnl: float | None
    fills: int | None
    updated: float
    params: dict | None = None
    capital: float | None = None
    created_by: str | None = None


@router.get("/runs", response_model=list[RunOut])
def list_runs(limit: int = Query(100, ge=1, le=500), s: Session = Depends(get_session)) -> list[RunOut]:
    specs = {r.run_name: r for r in s.scalars(select(RunSpec))}
    out = []
    for r in s.scalars(select(RunSummary).order_by(RunSummary.updated.desc()).limit(limit)):
        sp = specs.get(r.run_name)
        out.append(RunOut(run_name=r.run_name, kind=r.kind, status=r.status, strategy=r.strategy, equity=r.equity, pnl=r.pnl,
                          fills=r.fills, updated=r.updated, params=json.loads(sp.params_json) if sp else None,
                          capital=sp.capital if sp else None, created_by=sp.created_by if sp else None))
    return out


@router.get("/runs/{name}/spec")
def run_spec(name: str, s: Session = Depends(get_session)) -> dict:
    sp = s.scalar(select(RunSpec).where(RunSpec.run_name == name))
    if sp is None:
        raise HTTPException(404, "no registered spec for that run (started outside the web UI?)")
    return {"run_name": sp.run_name, "kind": sp.kind, "strategy": sp.strategy, "capital": sp.capital,
            "params": json.loads(sp.params_json), "preset_id": sp.preset_id, "job_id": sp.job_id,
            "created_by": sp.created_by, "created": sp.created}


# ------------------------------------------------------------------------------------------------ mirror / audit / live
@router.get("/mirror")
def mirror_status() -> list[dict]:
    return mirror.status()


@router.post("/mirror/sync")
def mirror_sync(request: Request, user: User = Depends(auth.current_user), s: Session = Depends(get_session)) -> dict:
    _audit(s, user, request, "mirror_sync", {})
    return mirror.sync_all()


@router.get("/mirror/{src}")
def mirror_rows(src: str, ref: str | None = None, limit: int = Query(200, ge=1, le=2000), s: Session = Depends(get_session)) -> dict:
    q = select(SqliteMirror).where(SqliteMirror.src == src)
    if ref:
        q = q.where(SqliteMirror.ref == ref)
    rows = s.scalars(q.order_by(SqliteMirror.synced.desc(), SqliteMirror.pk.desc()).limit(limit))
    return {"rows": [{"pk": r.pk, "ref": r.ref, "label": r.label, "data": json.loads(r.data)} for r in rows]}


@router.get("/audit")
def audit_log(limit: int = Query(100, ge=1, le=500), s: Session = Depends(get_session)) -> list[dict]:
    return [{"id": a.id, "ts": a.ts, "username": a.username, "action": a.action, "detail": a.detail_json, "ip": a.ip, "ok": a.ok}
            for a in s.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit))]


@router.get("/live/status")
def live_status() -> dict:
    return live.status()


@router.post("/live/orders")
def live_orders() -> dict:
    raise HTTPException(403, "live trading is not enabled (paper trading only)")
