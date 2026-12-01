import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402

H = {"X-HFT": "1"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("ADMIN_PASSWORD", "correct-horse-battery")
    monkeypatch.setenv("MIRROR_INTERVAL_S", "0")
    monkeypatch.setenv("HFT_HOME", str(tmp_path / "home"))
    from hft.api import db
    from hft.api.settings import get_settings

    get_settings.cache_clear()
    db.reset_engine()
    from hft.api.main import create_app

    with TestClient(create_app()) as c:
        yield c
    db.reset_engine()
    get_settings.cache_clear()


def _login(c):
    r = c.post("/api/auth/login", json={"username": "admin", "password": "correct-horse-battery"}, headers=H)
    assert r.status_code == 200, r.text


def test_health_public(client):
    assert client.get("/api/health").status_code == 200


def test_auth_required(client):
    assert client.get("/api/state").status_code == 401
    assert client.post("/api/auth/login", json={"username": "admin", "password": "nope"}, headers=H).status_code == 401


def test_login_state_and_csrf(client):
    _login(client)
    assert client.get("/api/auth/me").json()["username"] == "admin"
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/presets", json={"name": "x", "params": {}}).status_code == 403   # no CSRF header


def test_presets_and_params(client):
    _login(client)
    sch = client.get("/api/params/schema").json()
    assert sch
    r = client.post("/api/presets", json={"name": "p1", "strategy": "glft", "params": {}}, headers=H)
    assert r.status_code == 200, r.text
    assert [p["name"] for p in client.get("/api/presets").json()] == ["p1"]
    bad = client.post("/api/presets", json={"name": "bad", "params": {"nope": 1}}, headers=H)
    assert bad.status_code == 400
    assert client.delete(f"/api/presets/{r.json()['id']}", headers=H).status_code == 200


def test_mirror_runs_audit_live(client):
    _login(client)
    assert client.post("/api/mirror/sync", headers=H).status_code == 200
    assert client.get("/api/runs").status_code == 200
    assert client.get("/api/jobs").status_code == 200
    assert client.get("/api/audit").status_code == 200
    assert client.get("/api/live/status").json()["enabled"] is False
    assert client.post("/api/live/orders", headers=H).status_code == 403


def test_websocket_requires_session(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/live"):
            pass
    _login(client)
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "tick"
