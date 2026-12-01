"""Read-only mirror of the bot's file-based state into the app database. The bot's SQLite files stay the source of truth
and are opened read-only; nothing here can affect a run."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from sqlalchemy import delete, select

from hft.api import db
from hft.api.models import MirrorState, RunSummary, SqliteMirror
from hft.api.settings import get_settings
from hft.core import config

ROW_CAP = 20000          # per source table (newest rows win), keeps the mirror cheap
_REF_COLS = ("dataset_id", "run_id", "strategy_id", "name", "exp_id")
_LABEL_COLS = ("name", "verdict", "status", "regime", "tag", "kind")
_lock = threading.Lock()


def _ro(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)
    c.row_factory = sqlite3.Row
    return c


def _pick(row: dict, cols) -> str:
    for c in cols:
        if c in row and row[c] not in (None, ""):
            return str(row[c])[:96]
    return ""


def _sync_table(s, src: str, conn: sqlite3.Connection, table: str) -> int:
    info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    pks = [r["name"] for r in sorted(info, key=lambda r: r["pk"]) if r["pk"]]
    q = f'SELECT rowid AS _rowid_, * FROM "{table}" ORDER BY rowid DESC LIMIT {ROW_CAP}'
    now, seen = time.time(), set()
    for r in conn.execute(q):
        d = {k: r[k] for k in r.keys() if k != "_rowid_"}
        pk = "|".join(str(d[c]) for c in pks) if pks else str(r["_rowid_"])
        pk = pk[:190]
        seen.add(pk)
        row = s.get(SqliteMirror, (src, pk))
        data = json.dumps(d, default=str)
        if row is None:
            s.add(SqliteMirror(src=src, pk=pk, ref=_pick(d, _REF_COLS), label=_pick(d, _LABEL_COLS)[:128], data=data, synced=now))
        elif row.data != data:
            row.data, row.synced = data, now
    existing = set(s.scalars(select(SqliteMirror.pk).where(SqliteMirror.src == src)))
    gone = existing - seen
    for chunk in [list(gone)[i:i + 500] for i in range(0, len(gone), 500)]:
        s.execute(delete(SqliteMirror).where(SqliteMirror.src == src, SqliteMirror.pk.in_(chunk)))
    return len(seen)


def _sync_sqlite() -> dict[str, tuple[int, str]]:
    res: dict[str, tuple[int, str]] = {}
    store = config.home() / "store"
    for f in sorted(store.glob("*.sqlite")) if store.exists() else []:
        try:
            conn = _ro(f)
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        except sqlite3.Error as e:
            res[f.stem] = (0, str(e)[:255])
            continue
        for t in tables:
            src = f"{f.stem}.{t}"[:32]
            try:
                with db.session() as s:
                    res[src] = (_sync_table(s, src, conn, t), "")
            except Exception as e:  # noqa: BLE001
                res[src] = (0, str(e)[:255])
        conn.close()
    return res


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _sync_runs() -> int:
    """Run folders -> run_summaries (paper: status.json, replay/eval: summary.json)."""
    home, n, now = config.home(), 0, time.time()
    with db.session() as s:
        for kind, base, fname in (("paper", "paper", "status.json"), ("replay", "runs", "summary.json")):
            root = home / base
            for d in sorted(x for x in root.iterdir() if x.is_dir()) if root.exists() else []:
                j = _read_json(d / fname)
                if not isinstance(j, dict):
                    continue
                spec = _read_json(d / "config.json") or {}
                vals = dict(kind=kind, status=str(j.get("status") or j.get("state") or "")[:32],
                            strategy=str(j.get("strategy") or spec.get("strategy") or "")[:32],
                            equity=_num(j.get("equity")), pnl=_num(j.get("pnl", j.get("net_pnl"))),
                            fills=int(j["fills"]) if isinstance(j.get("fills"), (int, float)) else None,
                            summary_json=json.dumps(j, default=str), updated=now)
                row = s.get(RunSummary, d.name[:64])
                if row is None:
                    s.add(RunSummary(run_name=d.name[:64], **vals))
                else:
                    for k, v in vals.items():
                        setattr(row, k, v)
                n += 1
    return n


def sync_all() -> dict:
    if not _lock.acquire(blocking=False):
        return {"busy": True}
    try:
        now = time.time()
        res = _sync_sqlite()
        res["run_summaries"] = (_sync_runs(), "")
        with db.session() as s:
            for src, (rows, err) in res.items():
                st = s.get(MirrorState, src)
                if st is None:
                    s.add(MirrorState(src=src, rows=rows, last_sync=now, error=err))
                else:
                    st.rows, st.last_sync, st.error = rows, now, err
        return {src: {"rows": r, "error": e} for src, (r, e) in res.items()}
    finally:
        _lock.release()


def status() -> list[dict]:
    with db.session() as s:
        return [{"src": m.src, "rows": m.rows, "last_sync": m.last_sync, "error": m.error}
                for m in s.scalars(select(MirrorState).order_by(MirrorState.src))]


def start_background() -> None:
    iv = get_settings().mirror_interval_s
    if iv <= 0:
        return

    def loop() -> None:
        while True:
            try:
                sync_all()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(iv)

    threading.Thread(target=loop, daemon=True, name="mirror").start()
