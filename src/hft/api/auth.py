"""Single-admin auth: scrypt password hashes, DB-backed session cookie, CSRF header on writes, login throttling."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from hft.api.db import get_session
from hft.api.models import AuditLog, AuthSession, User
from hft.api.settings import get_settings

COOKIE = "hft_session"
CSRF_HEADER = "x-hft"            # any value; cross-site forms/fetches cannot set a custom header without CORS approval
_N, _R, _P = 2**14, 8, 1


# ------------------------------------------------------------------------------------------------ passwords
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return "scrypt$%d$%d$%d$%s$%s" % (_N, _R, _P, base64.b64encode(salt).decode(), base64.b64encode(h).decode())


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, base64.b64decode(h))
    except Exception:  # noqa: BLE001
        return False


def _tok_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ users / sessions
def ensure_admin(db: Session) -> str:
    """Create/refresh the admin account from ADMIN_USERNAME / ADMIN_PASSWORD. Returns a status string."""
    s = get_settings()
    if not s.admin_password:
        n = db.scalar(select(User.id).limit(1))
        return "ok (existing user)" if n else "NO ADMIN: set ADMIN_PASSWORD in .env (or run `hft api create-admin`)"
    u = db.scalar(select(User).where(User.username == s.admin_username))
    if u is None:
        db.add(User(username=s.admin_username, password_hash=hash_password(s.admin_password), created=time.time()))
        return f"admin '{s.admin_username}' created"
    if not verify_password(s.admin_password, u.password_hash):
        u.password_hash = hash_password(s.admin_password)
        return f"admin '{s.admin_username}' password updated from env"
    return f"admin '{s.admin_username}' ok"


def create_session(db: Session, user: User, ip: str, ua: str) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    db.add(AuthSession(token_hash=_tok_hash(token), user_id=user.id, created=now,
                      expires=now + get_settings().session_ttl_hours * 3600, ip=ip[:64], user_agent=ua[:255]))
    db.execute(delete(AuthSession).where(AuthSession.expires < now))       # opportunistic cleanup
    return token


def user_from_token(db: Session, token: str | None) -> User | None:
    if not token:
        return None
    row = db.get(AuthSession, _tok_hash(token))
    if row is None or row.expires < time.time():
        return None
    return db.get(User, row.user_id)


def set_cookie(resp: Response, token: str) -> None:
    s = get_settings()
    resp.set_cookie(COOKIE, token, max_age=s.session_ttl_hours * 3600, httponly=True, samesite="lax",
                    secure=s.cookie_secure, path="/")


def audit(db: Session, user: str, action: str, detail: str = "", ip: str = "", ok: bool = True) -> None:
    db.add(AuditLog(ts=time.time(), username=user, action=action, detail_json=detail, ip=ip[:64], ok=ok))


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "")) or ""


# ------------------------------------------------------------------------------------------------ throttling
_FAILS: dict[str, deque] = defaultdict(deque)
_WINDOW, _MAX = 300.0, 8


def throttled(ip: str) -> bool:
    q, now = _FAILS[ip], time.time()
    while q and q[0] < now - _WINDOW:
        q.popleft()
    return len(q) >= _MAX


def note_failure(ip: str) -> None:
    _FAILS[ip].append(time.time())


def clear_failures(ip: str) -> None:
    _FAILS.pop(ip, None)


# ------------------------------------------------------------------------------------------------ dependency
def current_user(request: Request, db: Session = Depends(get_session)) -> User:
    u = user_from_token(db, request.cookies.get(COOKIE))
    if u is None:
        raise HTTPException(401, "not authenticated")
    if request.method not in ("GET", "HEAD", "OPTIONS") and CSRF_HEADER not in request.headers:
        raise HTTPException(403, "missing X-HFT header")
    return u
