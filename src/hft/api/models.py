"""ORM models. Portable on purpose: JSON is stored as text, times as epoch seconds, no engine-specific types."""
from __future__ import annotations

import time

from sqlalchemy import BigInteger, Boolean, Double, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import Mapped, mapped_column

from hft.api.db import Base

BigText = Text().with_variant(mysql.LONGTEXT(), "mysql", "mariadb")


def _now() -> float:
    return time.time()


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created: Mapped[float] = mapped_column(Double, default=_now)
    last_login: Mapped[float | None] = mapped_column(Double, nullable=True)


class AuthSession(Base):
    __tablename__ = "sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)      # sha256 of the cookie value
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    created: Mapped[float] = mapped_column(Double, default=_now)
    expires: Mapped[float] = mapped_column(Double)
    ip: Mapped[str] = mapped_column(String(64), default="")
    user_agent: Mapped[str] = mapped_column(String(255), default="")


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200))
    action: Mapped[str] = mapped_column(String(64), default="")
    cmd: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="running")       # running | done | failed
    started: Mapped[float] = mapped_column(Double, default=_now)
    ended: Mapped[float | None] = mapped_column(Double, nullable=True)
    code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output: Mapped[str] = mapped_column(BigText, default="")
    progress_json: Mapped[str] = mapped_column(Text, default="")
    username: Mapped[str] = mapped_column(String(64), default="")
    __table_args__ = (Index("ix_jobs_started", "started"),)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    ts: Mapped[float] = mapped_column(Double, default=_now)
    username: Mapped[str] = mapped_column(String(64), default="")
    action: Mapped[str] = mapped_column(String(64))
    detail_json: Mapped[str] = mapped_column(Text, default="")
    ip: Mapped[str] = mapped_column(String(64), default="")
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    __table_args__ = (Index("ix_audit_ts", "ts"),)


class StrategyPreset(Base):
    """Named, validated parameter set that can be picked when starting a paper run."""
    __tablename__ = "strategy_presets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    strategy: Mapped[str] = mapped_column(String(32))
    params_json: Mapped[str] = mapped_column(Text, default="{}")
    note: Mapped[str] = mapped_column(String(255), default="")
    created: Mapped[float] = mapped_column(Double, default=_now)
    updated: Mapped[float] = mapped_column(Double, default=_now)


class RunSpec(Base):
    """Run registry: the exact parameters a paper/replay run was started with (edits apply to NEW runs only)."""
    __tablename__ = "run_specs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(64), unique=True)
    kind: Mapped[str] = mapped_column(String(16), default="paper")
    strategy: Mapped[str] = mapped_column(String(32))
    capital: Mapped[float] = mapped_column(Double, default=0.0)
    params_json: Mapped[str] = mapped_column(Text, default="{}")
    preset_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_presets.id", ondelete="SET NULL"), nullable=True)
    job_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by: Mapped[str] = mapped_column(String(64), default="")
    created: Mapped[float] = mapped_column(Double, default=_now)


class RunSummary(Base):
    """Metrics index: one row per run folder, refreshed by the mirror."""
    __tablename__ = "run_summaries"
    run_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), default="paper")
    status: Mapped[str] = mapped_column(String(32), default="")
    strategy: Mapped[str] = mapped_column(String(32), default="")
    equity: Mapped[float | None] = mapped_column(Double, nullable=True)
    pnl: Mapped[float | None] = mapped_column(Double, nullable=True)
    fills: Mapped[int | None] = mapped_column(Integer, nullable=True)
    summary_json: Mapped[str] = mapped_column(BigText, default="")
    updated: Mapped[float] = mapped_column(Double, default=_now)


class SqliteMirror(Base):
    """Read-only mirror of the bot's SQLite tables (catalog, registry, markouts). The bot's files stay the source of truth."""
    __tablename__ = "catalog_mirror"
    src: Mapped[str] = mapped_column(String(32), primary_key=True)           # source table name
    pk: Mapped[str] = mapped_column(String(190), primary_key=True)           # source primary key joined with '|'
    ref: Mapped[str] = mapped_column(String(96), default="")                 # dataset / run / strategy it belongs to
    label: Mapped[str] = mapped_column(String(128), default="")              # name / verdict / regime
    data: Mapped[str] = mapped_column(BigText, default="")                   # the whole source row as JSON
    synced: Mapped[float] = mapped_column(Double, default=_now)
    __table_args__ = (Index("ix_mirror_ref", "src", "ref"),)


class MirrorState(Base):
    __tablename__ = "mirror_state"
    src: Mapped[str] = mapped_column(String(32), primary_key=True)
    rows: Mapped[int] = mapped_column(Integer, default=0)
    last_sync: Mapped[float] = mapped_column(Double, default=0.0)
    error: Mapped[str] = mapped_column(String(255), default="")
