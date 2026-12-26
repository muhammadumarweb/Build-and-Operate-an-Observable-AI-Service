"""Section 01: the FastAPI service handles valid and invalid requests."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.observability import Chaos
from app.registry import LABELS


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_version_endpoint_reports_lineage(client):
    body = client.get("/version").json()
    assert body["model_version"] == "1.0.0"
    assert body["model_type"] == "tfidf_logreg"
    assert len(body["data_sha256"]) == 64


@pytest.mark.parametrize("text,expected", [
    ("I was charged twice for my premium subscription", "billing"),
    ("I forgot my password and can't log in", "account"),
    ("where is my order 88213", "shipping"),
    ("the app keeps crashing when I open settings", "technical"),
    ("please cancel my membership", "cancellation"),
])
def test_predict_valid(client, text, expected):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == expected
    assert 0 <= body["confidence"] <= 1
    assert set(body["probabilities"]) == set(LABELS)
    assert body["model_version"] == "1.0.0"
    assert r.headers["X-Request-ID"] == body["request_id"]


@pytest.mark.parametrize("payload", [
    {"text": ""},
    {"text": "    "},
    {"text": "12345 !!!"},
    {"text": "x" * 2001},
    {"message": "wrong field"},
    {"text": 42},
    {"text": None},
    {"text": "valid text", "extra": 1},
    {},
])
def test_predict_invalid_returns_422(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error"
    assert body["request_id"] and body["details"]


def test_malformed_json_returns_422(client):
    r = client.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_unknown_route_404(client):
    assert client.get("/does-not-exist").status_code == 404


def test_request_id_is_propagated(client):
    r = client.post("/predict", json={"text": "my package has not arrived"}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_every_request_is_logged_with_required_fields(client):
    client.post("/predict", json={"text": "how do I reset my password"})
    client.post("/predict", json={"text": ""})
    records = [json.loads(line) for line in client.log_path.read_text().splitlines()]
    assert [r["status"] for r in records] == [200, 422]
    for r in records:
        for field in ("request_id", "ts", "status", "latency_ms", "model_version", "app_version", "path"):
            assert field in r
    assert {"label", "confidence", "n_tokens", "oov_rate"} <= set(records[0])
    assert "text" not in records[0], "raw customer text must never be logged"


def test_injected_fault_returns_500_and_is_logged(client):
    client.app_ref.state.chaos = Chaos(error_rate=1.0)
    r = client.post("/predict", json={"text": "where is my order"})
    assert r.status_code == 500
    assert r.json()["error"] == "internal_error"
    assert client.get("/metrics").json()["error_rate_5xx"] > 0


def test_candidate_version_can_be_served(production_registry, candidate, tmp_path):
    with TestClient(create_app(model_version=candidate, log_path=tmp_path / "l.jsonl")) as c:
        assert c.get("/health").json()["model_version"] == candidate
        assert c.post("/predict", json={"text": "cancel my plan"}).headers["X-Model-Version"] == candidate


def test_missing_model_reports_unhealthy(production_registry, tmp_path):
    with TestClient(create_app(model_version="9.9.9", log_path=tmp_path / "l.jsonl")) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json={"text": "hello there"}).status_code == 503
