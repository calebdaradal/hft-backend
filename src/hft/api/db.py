"""Database layer: sync SQLAlchemy 2.0 engine. Works on MySQL 8 and MariaDB (portable schema, no engine-specific features)."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from hft.api.settings import get_settings


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None
_factory: sessionmaker[Session] | None = None


def engine() -> Engine:
    global _engine, _factory
    if _engine is None:
        s = get_settings()
        kw: dict = {"pool_pre_ping": True, "pool_recycle": 1800}
        if not s.database_url.startswith("sqlite"):
            kw["pool_size"] = s.db_pool_size
        _engine = create_engine(s.database_url, **kw)
        _factory = sessionmaker(_engine, expire_on_commit=False)
    return _engine


def reset_engine() -> None:
    global _engine, _factory
    if _engine is not None:
        _engine.dispose()
    _engine, _factory = None, None


@contextmanager
def session() -> Iterator[Session]:
    engine()
    assert _factory is not None
    with _factory() as s:
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def get_session() -> Iterator[Session]:
    """FastAPI dependency."""
    with session() as s:
        yield s


def ping() -> bool:
    try:
        with engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def migrate(revision: str = "head") -> None:
    """Apply Alembic migrations programmatically (no alembic.ini needed at runtime)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url.replace("%", "%%"))
    command.upgrade(cfg, revision)
