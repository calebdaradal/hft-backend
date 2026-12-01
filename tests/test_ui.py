import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from hft.ui import server


@pytest.fixture()
def srv(tmp_path, monkeypatch):
    monkeypatch.setenv("HFT_HOME", str(tmp_path))
    s = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}", tmp_path
    s.shutdown()


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers or {}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_index_is_dark_and_served(srv):
    base, _ = srv
    code, body = _get(base + "/")
    assert code == 200 and b"color-scheme:dark" in body.replace(b" ", b"")


def test_state_and_logs(srv):
    base, _ = srv
    code, body = _get(base + "/api/state")
    st = json.loads(body)
    assert code == 200 and {"recorder", "readiness", "datasets", "jobs"} <= st.keys()
    code, body = _get(base + "/api/logs?stream=system&n=5")
    assert code == 200 and "records" in json.loads(body)
    assert _get(base + "/api/logs?stream=bogus")[0] == 400


def test_host_and_csrf_guards(srv):
    base, _ = srv
    assert _get(base + "/api/state", {"Host": "evil.com"})[0] == 403
    assert _post(base + "/api/action", {"action": "filters"})[0] == 403  # no X-HFT-UI header


def test_bad_inputs_rejected(srv):
    base, _ = srv
    h = {"X-HFT-UI": "1"}
    for body in ({"action": "nope"},
                 {"action": "paper_start", "params": {"name": "../x"}},
                 {"action": "paper_start", "params": {"strategy": "rm -rf"}},
                 {"action": "paper_start", "params": {"capital": 0}},
                 {"action": "paper_reset", "params": {"name": "a"}},
                 {"action": "data_build", "params": {"start": "x; y"}},
                 {"action": "evaluate", "params": {"dataset": "1", "strategy": "bad"}}):
        assert _post(base + "/api/action", body, h)[0] == 400, body


def test_files_path_guard(srv):
    base, home = srv
    (home / "exports").mkdir()
    (home / "exports" / "a.csv").write_text("x")
    (home / "secret.txt").write_text("s")
    assert _get(base + "/files/exports/a.csv")[0] == 200
    assert _get(base + "/files/exports/..%5csecret.txt")[0] == 404
    assert _get(base + "/files/exports/..%2fsecret.txt")[0] == 404
    assert _get(base + "/files/other/a.csv")[0] == 404


def test_action_runs_real_cli_job(srv):
    base, _ = srv
    code, r = _post(base + "/api/action", {"action": "filters"}, {"X-HFT-UI": "1"})
    assert code == 200
    jid = r["job"]
    for _ in range(60):
        _, body = _get(f"{base}/api/job?id={jid}")
        j = json.loads(body)
        if j["status"] != "running":
            break
        time.sleep(0.5)
    assert j["status"] in ("done", "failed") and j["title"]


def test_change_home_guards(srv, monkeypatch, tmp_path):
    base, home = srv
    monkeypatch.delenv("HFT_HOME")
    monkeypatch.setattr("hft.core.config.POINTER", tmp_path / "ptr.txt")
    monkeypatch.setattr("hft.core.config.PKG_ROOT", tmp_path / "pkg")
    h = {"X-HFT-UI": "1"}
    assert _post(base + "/api/home", {"path": "relative\\x"}, h)[0] == 400
    new = tmp_path / "newhome"
    code, r = _post(base + "/api/home", {"path": str(new), "copy": False}, h)
    assert code == 200
    for _ in range(40):
        j = json.loads(_get(f"{base}/api/job?id={r['job']}")[1])
        if j["status"] != "running":
            break
        time.sleep(0.2)
    assert j["status"] == "done"
    from hft.core import config
    assert config.home() == new and config.home_source() == "setting"


def test_build_action_argv():
    t, a = server.build_action("paper_start", {"name": "r1", "capital": 500, "force": "ack"})
    assert a[:2] == ["paper", "start"] and "--force" in a and "500.0" in a
