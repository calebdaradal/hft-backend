"""Paths and configuration. One home directory holds all state (data, logs, runs, db)."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[3]  # hft-platform/


POINTER = PKG_ROOT / "data_folder.txt"  # written by the UI "Data folder" setting


def home_source() -> str:
    if os.environ.get("HFT_HOME"):
        return "env"
    return "setting" if POINTER.exists() and POINTER.read_text(encoding="utf-8").strip() else "default"


def home() -> Path:
    """Order: HFT_HOME env var > UI/`data_folder.txt` setting > hft-platform/var."""
    env = os.environ.get("HFT_HOME")
    if env:
        h = Path(env)
    elif POINTER.exists() and POINTER.read_text(encoding="utf-8").strip():
        h = Path(POINTER.read_text(encoding="utf-8").strip())
    else:
        h = PKG_ROOT / "var"
    h.mkdir(parents=True, exist_ok=True)
    return h


def set_home(path: str | None) -> None:
    """Persist the data folder (None/'' resets to default)."""
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)
        POINTER.write_text(str(Path(path)), encoding="utf-8")
    elif POINTER.exists():
        POINTER.unlink()


def subdir(*parts: str) -> Path:
    p = home().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_path() -> Path:
    return Path(os.environ.get("HFT_CONFIG", PKG_ROOT / "config" / "hft.toml"))


_cache: dict | None = None


def load_config(reload: bool = False) -> dict:
    global _cache
    if _cache is None or reload:
        with open(config_path(), "rb") as f:
            _cache = tomllib.load(f)
    return _cache


def cfg(section: str, key: str, default=None):
    return load_config().get(section, {}).get(key, default)
