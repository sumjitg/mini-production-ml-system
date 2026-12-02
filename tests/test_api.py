"""API contract tests using FastAPI's TestClient (real lifespan + artifact)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from serving.app import app


def test_health_and_info():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        assert info.json()["decision_threshold"] > 0


def test_predict_endpoint(sample_record):
    with TestClient(app) as client:
        response = client.post("/predict", json=sample_record.model_dump())
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_band"] in {"low", "medium", "high"}
        assert "X-Request-ID" in response.headers


def test_malformed_payload_returns_structured_422(sample_record):
    with TestClient(app) as client:
        payload = sample_record.model_dump()
        payload["internet_service"] = "Satellite"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"
        assert response.json()["error"]["details"]


def test_extra_field_returns_422(sample_record):
    with TestClient(app) as client:
        payload = sample_record.model_dump()
        payload["leaked_target"] = 1
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


def test_batch_endpoint(sample_record):
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"records": [sample_record.model_dump()] * 3}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 3
        assert len(body["results"]) == 3


def test_empty_batch_returns_422():
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"records": []})
        assert response.status_code == 422
