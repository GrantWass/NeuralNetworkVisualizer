import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import app


@pytest.fixture()
def client(clean_local_state):
    return TestClient(app.app)


def seed(sid, score=90):
    app._save_session(sid, {
        "network": app.NeuralNetwork([4, 4, 3], ["tanh", "softmax"]),
        "dataset": "iris", "epochs_trained": 100, "leaderboard_eligible": True,
        "leaderboard_result": {"score": score, "epoch": 100},
    })


def submit(client, sid, name):
    return client.post("/leaderboard/submit", json={"session_id": sid, "username": name})


def test_name_belongs_to_first_session_case_insensitively(client):
    seed("owner", 90)
    seed("other", 99)
    assert submit(client, "owner", "MyName").status_code == 200
    response = submit(client, "other", "mYnAmE")
    assert response.status_code == 409
    assert "Name already taken" in response.json()["detail"]
    entries = client.get("/leaderboard/iris").json()["entries"]
    assert entries[0]["score"] == 90
    assert set(entries[0]) == {"rank", "username", "score", "epoch", "submitted_at"}
    assert "owner" not in str(entries)
    # A rejected name attempt must not bind the other session.
    assert submit(client, "other", "OtherName").status_code == 200


def test_one_session_cannot_submit_under_two_names(client):
    seed("one")
    assert submit(client, "one", "FirstName").json()["accepted"]
    assert submit(client, "one", "DifferentName").status_code == 409
    assert not submit(client, "one", "FIRSTNAME").json()["accepted"]
    assert len(client.get("/leaderboard/iris").json()["entries"]) == 1


def test_ownership_survives_expiry_and_cache_loss(client):
    seed("old")
    assert submit(client, "old", "Taken").json()["accepted"]
    app._delete_session("old")
    app._session_cache.clear()
    seed("new", 99)
    assert submit(client, "new", "taken").status_code == 409
    assert submit(client, "new", "FreshName").json()["accepted"]


def test_existing_legacy_names_cannot_be_claimed(client):
    app._local_sessions["leaderboard:iris"] = [
        {"username": "Animentors", "score": 80, "epoch": 100, "submitted_at": 1},
    ]
    seed("new", 99)
    assert submit(client, "new", "ANIMENTORS").status_code == 409
    assert submit(client, "new", "NewName").json()["accepted"]


def test_displaced_names_and_sessions_stay_reserved(client):
    for index in range(11):
        seed(f"session-{index}", 60 + index)
        assert submit(client, f"session-{index}", f"player{index}").json()["accepted"]
    assert len(client.get("/leaderboard/iris").json()["entries"]) == 10
    seed("challenger", 99)
    assert submit(client, "challenger", "player0").status_code == 409
    seed("session-0", 99)
    assert submit(client, "session-0", "different").status_code == 409
    assert submit(client, "session-0", "PLAYER0").json()["accepted"]


def test_legacy_name_stays_reserved_after_displacement(client):
    app._local_sessions["leaderboard:iris"] = [
        {"username": f"legacy{i}", "score": 50 + i, "epoch": 100, "submitted_at": 1}
        for i in range(10)
    ]
    seed("first", 99)
    assert submit(client, "first", "first").json()["accepted"]
    assert all(e["username"] != "legacy0" for e in client.get("/leaderboard/iris").json()["entries"])
    seed("second", 100)
    assert submit(client, "second", "legacy0").status_code == 409


def test_rejected_score_does_not_reserve_a_name(client):
    for index in range(10):
        seed(f"session-{index}", 80 + index)
        submit(client, f"session-{index}", f"player{index}")
    seed("low", 50)
    assert not submit(client, "low", "Available").json()["accepted"]
    seed("high", 99)
    assert submit(client, "high", "available").json()["accepted"]


@pytest.mark.parametrize("same_session", [False, True])
def test_concurrent_claims_have_only_one_winner(client, monkeypatch, same_session):
    seed("first", 90)
    seed("second", 95)
    barrier = threading.Barrier(2)
    local = threading.local()
    original_write = app._leaderboard_write

    def contend(*args, **kwargs):
        if not getattr(local, "waited", False):
            local.waited = True
            barrier.wait(timeout=5)
        return original_write(*args, **kwargs)

    monkeypatch.setattr(app, "_leaderboard_write", contend)
    requests = [("first", "name"), ("first", "different") if same_session else ("second", "NAME")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda request: submit(client, *request), requests))
    assert sorted(response.status_code for response in responses) == [200, 409]
    assert len(client.get("/leaderboard/iris").json()["entries"]) == 1
    owners = [value for key, value in app._local_sessions.items() if key.startswith("claim:iris:name:")]
    assert len(owners) == 1
    assert owners[0]["owner"] in [hashlib.sha256(sid.encode()).hexdigest() for sid in ["first", "second"]]
