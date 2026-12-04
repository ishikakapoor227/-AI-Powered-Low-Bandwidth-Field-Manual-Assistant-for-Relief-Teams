import json
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def login(client, user, pw):
    r = client.post("/api/login", json={"username": user, "password": pw})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_login_and_wrong_password(client):
    assert client.post("/api/login", json={"username": "volunteer", "password": "bad"}).status_code == 401
    assert client.get("/api/me").status_code == 401


def test_role_field_in_request_is_ignored(client):
    h = login(client, "volunteer", "volunteer123")
    r = client.post("/api/ask", data={"text": "Where are the supply depots?", "role": "team_lead"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "refused"


def test_forged_token_rejected(client):
    import jwt
    forged = jwt.encode({"sub": "volunteer", "role": "team_lead"}, "wrong-secret", algorithm="HS256")
    assert client.get("/api/me", headers={"Authorization": "Bearer " + forged}).status_code == 401


def test_logs_team_lead_only(client):
    hv, ht = login(client, "volunteer", "volunteer123"), login(client, "teamlead", "teamlead123")
    assert client.get("/api/logs", headers=hv).status_code == 403
    assert client.get("/api/logs", headers=ht).status_code == 200


def test_restricted_citation_is_404_for_volunteer(client):
    hv, ht = login(client, "volunteer", "volunteer123"), login(client, "teamlead", "teamlead123")
    assert client.get("/api/citation/depot_list_p1_s1", headers=hv).status_code == 404
    assert client.get("/api/citation/depot_list_p1_s1", headers=ht).status_code == 200


def test_ask_with_audio_and_image(client):
    h = login(client, "volunteer", "volunteer123")
    r = client.post("/api/ask", data={"text": "", "lang": "en"},
                    files={"audio": ("a.webm", b"MOCKAUDIO:how do I stop the generator", "audio/webm")}, headers=h)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answer" and body["audio_url"]
    assert client.get(body["audio_url"], headers=h).status_code == 200
    assert client.get(body["audio_url"]).status_code == 401
