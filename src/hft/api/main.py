"""FastAPI app factory for the HFT control plane."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from hft.api import auth, bot, db, jobs, mirror, routes, ws
from hft.api.settings import get_settings

log = logging.getLogger("hft.api")


def _web_dist() -> Path | None:
    p = os.environ.get("HFT_WEB_DIST")
    cand = Path(p) if p else Path(__file__).resolve().parents[3] / "web" / "dist"
    return cand if (cand / "index.html").exists() else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    st = get_settings()
    if st.auto_migrate:
        db.migrate()
    jobs.recover_orphans()
    with db.session() as s:
        log.info("admin: %s", auth.ensure_admin(s))
    mirror.start_background()
    if st.supervisor_enabled:
        bot.start_supervisor(st.supervisor_interval_s)
    yield
    bot.stop_supervisor()


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    """Never answer with a bare 'Internal Server Error': the UI shows `detail`."""
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)


def create_app() -> FastAPI:
    st = get_settings()
    app = FastAPI(title="HFT Platform API", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(Exception, _unhandled)
    if st.cors_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=st.cors_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.include_router(routes.public)
    app.include_router(routes.router)
    app.include_router(ws.router)

    dist = _web_dist()
    if dist:
        assets = dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
