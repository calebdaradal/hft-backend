"""FastAPI app factory for the HFT control plane."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hft.api import auth, db, jobs, mirror, routes, ws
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
    yield


def create_app() -> FastAPI:
    st = get_settings()
    app = FastAPI(title="HFT Platform API", version="0.1.0", lifespan=lifespan)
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
