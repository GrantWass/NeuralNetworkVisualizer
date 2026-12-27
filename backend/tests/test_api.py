import pytest
from fastapi.testclient import TestClient

import app


@pytest.fixture()
def client(clean_local_state):
    return TestClient(app.app)


def test_init_and_train_roundtrip(client):
    resp = client.post("/init_model", json={
        "layer_sizes": [4],
        "activations": ["relu"],
        "dataset": "xor",
    })
    assert resp.status_code == 200
    body = resp.json()
    session_id = body["session_id"]
    assert body["layer_sizes"] == [2, 4, 1]

    resp = client.post("/train", json={
        "session_id": session_id,
        "learning_rate": 0.5,
        "epochs": 3,
    })
    assert resp.status_code == 200
    results = resp.json()["training_results"]
    assert len(results) == 3
    # Only the last epoch carries full layer detail
    assert results[0]["layers"] == []
    assert results[-1]["layers"]
    assert results[-1]["epoch"] == 3
    # Every epoch reports held-out test metrics
    for r in results:
        assert r["test_name"] == r["name"]
        assert r["test_loss"] >= 0
        assert isinstance(r["test_metric"], (int, float))

    # Session survives save/load (JSON serialization path)
    resp = client.post("/train", json={"session_id": session_id, "epochs": 1})
    assert resp.status_code == 200

    resp = client.post("/clear_session", params={"session_id": session_id})
    assert resp.status_code == 200
    assert client.post("/train", json={"session_id": session_id, "epochs": 1}).status_code == 404


def test_init_model_validation(client):
    resp = client.post("/init_model", json={
        "layer_sizes": [4],
        "activations": ["relu", "tanh"],  # length mismatch
        "dataset": "xor",
    })
    assert resp.status_code == 400


def test_set_weights_out_of_range(client):
    session_id = client.post("/init_model", json={
        "layer_sizes": [4], "activations": ["relu"], "dataset": "xor",
    }).json()["session_id"]

    assert client.post("/set_weights", json={
        "session_id": session_id, "layer_index": 99,
        "from_index": 0, "to_index": 0, "new_value": 0.1,
    }).status_code == 400


def _verified_session(dataset, score, epoch):
    """Seed an official result; actual training and persistence are tested separately."""
    sid = f"test-{dataset}-{score}"
    network = app.NeuralNetwork([2, 4, 1], ["tanh", "sigmoid"])
    app._save_session(sid, {
        "network": network, "dataset": dataset, "epochs_trained": epoch,
        "leaderboard_result": {"score": score, "epoch": epoch}, "leaderboard_eligible": True,
    })
    return sid


def test_leaderboard_flow(client):
    dataset = "xor"
    for i, score in enumerate([12.0, 5.0]):
        sid = _verified_session(dataset, score, int(score))
        resp = client.post("/leaderboard/submit", json={
            "session_id": sid, "username": f"user{i}",
        })
        assert resp.status_code == 200
        assert resp.json()["accepted"] is True

    entries = resp.json()["entries"]
    assert entries[0]["username"] == "user1"  # lower is better for xor

    resp = client.get(f"/leaderboard/{dataset}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["higher_is_better"] is False
    assert [e["score"] for e in data["entries"]] == sorted(e["score"] for e in data["entries"])


def test_leaderboard_rejects_non_qualifying_score(client):
    dataset = "iris"  # higher is better
    for i in range(10):
        sid = _verified_session(dataset, 50.0 + i, 100)
        client.post("/leaderboard/submit", json={
            "session_id": sid, "username": f"user{i}",
        })
    sid = _verified_session(dataset, 10.0, 100)
    resp = client.post("/leaderboard/submit", json={
        "session_id": sid, "username": "bottom",
    })
    assert resp.json()["accepted"] is False


def test_leaderboard_validates_username(client):
    sid = _verified_session("xor", 1.0, 1)
    resp = client.post("/leaderboard/submit", json={
        "session_id": sid, "username": "bad name!",
    })
    assert resp.status_code == 400


def test_leaderboard_unknown_dataset(client):
    assert client.get("/leaderboard/not_a_dataset").status_code == 400


@pytest.mark.parametrize("dataset,scores,expected", [
    ("iris", [80, 95, 90], 95),
    ("mnist", [80, 95, 90], 95),
    ("xor", [12, 5, 9], 5),
    ("auto_mpg", [12, 5, 9], 5),
])
def test_existing_duplicate_names_show_only_the_best_score(client, dataset, scores, expected):
    names = ["Animentors", "animentors", "ANIMENTORS"]
    original = [
        {"username": name, "score": score, "epoch": 100, "submitted_at": i}
        for i, (name, score) in enumerate(zip(names, scores))
    ]
    app._local_sessions[f"leaderboard:{dataset}"] = original
    response = client.get(f"/leaderboard/{dataset}")
    assert response.status_code == 200
    entries = response.json()["entries"]
    assert len(entries) == 1
    assert entries[0]["score"] == expected
    assert entries[0]["rank"] == 1
    # Filtering a read must not delete historical records from storage.
    assert app._local_sessions[f"leaderboard:{dataset}"] == original


@pytest.mark.parametrize("dataset,first,better,worse", [
    ("iris", 80, 95, 75), ("mnist", 80, 95, 75),
    ("xor", 12, 5, 20), ("auto_mpg", 12, 5, 20),
])
def test_repeated_submissions_replace_only_with_a_personal_best(client, dataset, first, better, worse):
    sid = _verified_session(dataset, first, 100)
    for score, name, accepted in [
        (first, "Animentors", True), (worse, "animentors", False),
        (first, "ANIMENTORS", False), (better, "animentors", True),
    ]:
        session = app._load_session(sid)
        session["leaderboard_result"] = {"score": score, "epoch": 100}
        app._save_session(sid, session)
        response = client.post("/leaderboard/submit", json={"session_id": sid, "username": name})
        assert response.status_code == 200
        assert response.json()["accepted"] is accepted
        assert len(response.json()["entries"]) == 1
    stored = app._local_sessions[f"leaderboard:{dataset}"]
    assert len(stored) == 1
    assert float(stored[0]["score"]) == better


def test_improving_personal_best_on_full_board_preserves_other_players(client):
    owner_sid = None
    for i in range(10):
        sid = _verified_session("iris", 60 + i, 100)
        if i == 0:
            owner_sid = sid
        client.post("/leaderboard/submit", json={"session_id": sid, "username": f"user{i}"})
    session = app._load_session(owner_sid)
    session["leaderboard_result"] = {"score": 99, "epoch": 100}
    app._save_session(owner_sid, session)
    response = client.post("/leaderboard/submit", json={"session_id": owner_sid, "username": "USER0"})
    entries = response.json()["entries"]
    assert response.json()["rank"] == 1
    assert len(entries) == 10
    assert len({entry["username"].casefold() for entry in entries}) == 10
    assert entries[0]["score"] == 99
    assert [entry["rank"] for entry in entries] == list(range(1, 11))
