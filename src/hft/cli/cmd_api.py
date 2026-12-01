"""hft api : FastAPI control plane (auth, REST, WebSocket) for the web frontend."""
from __future__ import annotations


def cmd_api(a) -> int:
    import uvicorn

    uvicorn.run("hft.api.main:app", host=a.host, port=a.port, reload=a.reload, log_level="info")
    return 0


def cmd_create_admin(a) -> int:
    import getpass

    from hft.api import auth, db
    from hft.api.models import User
    from hft.api.settings import get_settings

    pw = a.password or getpass.getpass("New admin password: ")
    if len(pw) < 8:
        print("password must be at least 8 characters")
        return 2
    db.migrate()
    name = a.username or get_settings().admin_username
    with db.session() as s:
        u = s.query(User).filter(User.username == name).first()
        if u is None:
            u = User(username=name, password_hash=auth.hash_password(pw))
            s.add(u)
            print(f"created admin '{name}'")
        else:
            u.password_hash = auth.hash_password(pw)
            print(f"updated password for '{name}'")
    return 0


def register(sub) -> None:
    s = sub.add_parser("api", help="run the FastAPI backend for the web frontend")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=cmd_api)

    c = sub.add_parser("create-admin", help="create or reset the admin login")
    c.add_argument("--username", default="")
    c.add_argument("--password", default="")
    c.set_defaults(fn=cmd_create_admin)
