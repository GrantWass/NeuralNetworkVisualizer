"""Several Lambda copies serve one session, so a copy's in-process cache can be out of date."""
import copy

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def stale_session(clean_local_state):
    """A session trained to epoch 10 whose local cache still holds epoch 5."""
    app = clean_local_state
    client = TestClient(app.app)
    sid = client.post("/init_model", json={
        "layer_sizes": [4], "activations": ["tanh"], "dataset": "xor",
    }).json()["session_id"]
    train = {"session_id": sid, "learning_rate": 0.3, "epochs": 5}
    assert client.post("/train", json=train).json()["epochs_trained"] == 5
    old = copy.deepcopy(app._session_cache[sid])
    assert client.post("/train", json=train).json()["epochs_trained"] == 10
    app._session_cache[sid] = old
    return app, client, sid, train


def test_training_continues_from_the_saved_network(stale_session):
    _, client, _, train = stale_session
    assert client.post("/train", json=train).json()["epochs_trained"] == 15


def test_weight_edit_keeps_saved_progress(stale_session):
    app, client, sid, train = stale_session
    edit = {"session_id": sid, "layer_index": 0, "from_index": 0, "to_index": 0, "new_value": 0.5}
    assert client.post("/set_weights", json=edit).status_code == 200
    assert client.post("/train", json=train).json()["epochs_trained"] == 15
