"""API settings, read from environment variables / a `.env` file (see `.env.example`)."""
from __future__ import annotations

import secrets
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # One URL decides the database. Local dev: Docker MySQL on 3307. Prod: compose `mysql` service or a managed MySQL.
    database_url: str = "mysql+pymysql://hft:hft@127.0.0.1:3307/hft?charset=utf8mb4"
    db_pool_size: int = 5

    admin_username: str = "admin"
    admin_password: str = ""                      # empty => no admin is created; set it (or `hft api create-admin`)
    session_secret: str = Field(default_factory=lambda: secrets.token_hex(32))   # CSRF/WS tokens; set a fixed one in prod
    session_ttl_hours: int = 24 * 7
    cookie_secure: bool = False                   # True behind HTTPS (Caddy)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    bot_enabled_live: bool = False                # live trading stays disabled; see hft.api.live
    auto_migrate: bool = True                     # run Alembic upgrade on API startup
    mirror_interval_s: int = 300                  # SQLite -> MySQL mirror cadence (0 = disabled)
    ws_push_interval_s: float = 1.0
    supervisor_enabled: bool = True               # keep recorder/paper alive according to the UI's desired state
    supervisor_interval_s: float = 10.0

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
