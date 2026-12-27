from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app


@pytest.fixture()
def client(clean_local_state):
    return TestClient(app.app)


def init(client, dataset="iris"):
    response = client.post("/init_model", json={
        "dataset": dataset, "layer_sizes": [4], "activations": ["tanh"],
    })
    assert response.status_code == 200
    return response.json()["session_id"]


def test_rejects_fabricated_scores_and_unqualified_sessions(client):
    assert client.post("/leaderboard/submit", json={
        "dataset": "iris", "score": 999, "epoch": -1, "username": "fake",
    }).status_code == 422
    sid = init(client)
    assert client.post("/leaderboard/submit", json={
        "session_id": sid, "username": "fake", "score": 999,
    }).status_code == 422
    assert client.post("/leaderboard/submit", json={
        "session_id": sid, "username": "early",
    }).status_code == 400
    assert client.post("/leaderboard/submit", json={
        "session_id": "missing", "username": "missing",
    }).status_code == 404


@pytest.mark.parametrize("dataset", ["iris", "auto_mpg"])
def test_preserves_official_cutoff_score_after_more_training_and_reload(client, monkeypatch, dataset):
    monkeypatch.setitem(app.LEADERBOARD_CONFIG[dataset], "epoch_cap", 2)
    sid = init(client, dataset)
    response = client.post("/train", json={"session_id": sid, "epochs": 4})
    assert response.status_code == 200
    data = response.json()
    expected = data["training_results"][1]["test_metric"]
    if dataset == "auto_mpg":
        expected *= app.load_dataset(dataset)[-1]
    assert data["leaderboard_score"] == pytest.approx(expected)
    assert data["leaderboard_epoch"] == 2
    # Exercise durable JSON storage, rather than trusting the warm Lambda cache.
    app._cache_evict(sid)
    client.post("/train", json={"session_id": sid, "epochs": 1})
    response = client.post("/leaderboard/submit", json={"session_id": sid, "username": "verified"})
    assert response.status_code == 200
    entry = response.json()["entries"][0]
    assert entry["score"] == pytest.approx(expected)
    assert entry["epoch"] == 2


def test_xor_records_first_perfect_epoch(client, monkeypatch):
    sid = init(client, "xor")
    metrics = iter([75.0, 100.0, 100.0, 75.0])
    monkeypatch.setattr(app, "calculate_metric", lambda *args: next(metrics))
    response = client.post("/train", json={"session_id": sid, "epochs": 4})
    assert response.status_code == 200
    assert response.json()["leaderboard_score"] == 2
    app._cache_evict(sid)
    response = client.post("/leaderboard/submit", json={"session_id": sid, "username": "xor_user"})
    assert response.json()["entries"][0]["score"] == 2
    assert response.json()["entries"][0]["epoch"] == 2


def test_manual_weight_edits_disqualify_session_persistently(client, monkeypatch):
    monkeypatch.setitem(app.LEADERBOARD_CONFIG["iris"], "epoch_cap", 1)
    sid = init(client)
    client.post("/train", json={"session_id": sid, "epochs": 1})
    response = client.post("/set_weights", json={
        "session_id": sid, "layer_index": 0, "from_index": 0, "to_index": 0, "new_value": 0.1,
    })
    assert response.status_code == 200
    app._cache_evict(sid)
    assert client.post("/leaderboard/submit", json={
        "session_id": sid, "username": "edited",
    }).status_code == 400
    response = client.post("/train", json={"session_id": sid, "epochs": 1})
    assert response.json()["leaderboard_score"] is None


def test_same_second_concurrent_leaderboard_writes_cannot_overwrite(monkeypatch):
    class Conflict(Exception):
        pass

    class Table:
        meta = SimpleNamespace(client=SimpleNamespace(exceptions=SimpleNamespace(ConditionalCheckFailedException=Conflict)))
        item = {"updated_at": 42, "entries": []}

        def put_item(self, **kwargs):
            if kwargs["ExpressionAttributeValues"][":prev"] != self.item["updated_at"]:
                raise Conflict()
            self.item = kwargs["Item"]

    table = Table()
    monkeypatch.setattr(app, "SESSION_BACKEND", "aws")
    monkeypatch.setattr(app, "_get_aws", lambda: {"leaderboard": table})
    monkeypatch.setattr(app.time, "time", lambda: 42)
    assert app._leaderboard_write("iris", [{"username": "first"}], 42)
    assert not app._leaderboard_write("iris", [{"username": "second"}], 42)
    assert table.item["entries"] == [{"username": "first"}]
    assert app._leaderboard_write("iris", [{"username": "first"}, {"username": "second"}], table.item["updated_at"])


@pytest.mark.parametrize("override", [
    {"layer_sizes": []}, {"layer_sizes": [0]}, {"layer_sizes": [-1]},
    {"layer_sizes": [129]}, {"layer_sizes": [1.5]}, {"layer_sizes": ["4"]},
    {"layer_sizes": [4, 4, 4, 4]}, {"activations": ["unknown"]},
    {"activations": ["softmax"]}, {"dataset": "unknown"},
])
def test_invalid_network_configuration_is_a_client_error(client, override):
    request = {"dataset": "xor", "layer_sizes": [4], "activations": ["relu"], **override}
    assert client.post("/init_model", json=request).status_code == 422


def test_nonfinite_weights_are_rejected(client):
    sid = init(client)
    response = client.post("/set_weights", content=(
        '{"session_id":"' + sid + '","layer_index":0,"from_index":0,"to_index":0,"new_value":NaN}'
    ), headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert np.isfinite(app._load_session(sid)["network"].layers[0].weights).all()


def test_submission_refreshes_a_stale_lambda_cache(client, monkeypatch):
    monkeypatch.setitem(app.LEADERBOARD_CONFIG["iris"], "epoch_cap", 1)
    sid = init(client)
    stale = dict(app._load_session(sid))
    client.post("/train", json={"session_id": sid, "epochs": 1})
    app._cache_put(sid, stale)
    response = client.post("/leaderboard/submit", json={"session_id": sid, "username": "fresh"})
    assert response.status_code == 200
    assert response.json()["accepted"] is True


def test_sessions_created_before_verification_cannot_qualify(client, monkeypatch):
    monkeypatch.setitem(app.LEADERBOARD_CONFIG["iris"], "epoch_cap", 1)
    sid = init(client)
    session = app._load_session(sid)
    session.pop("leaderboard_eligible")
    app._save_session(sid, session)
    response = client.post("/train", json={"session_id": sid, "epochs": 1})
    assert response.json()["leaderboard_score"] is None
    assert client.post("/leaderboard/submit", json={"session_id": sid, "username": "legacy"}).status_code == 400
