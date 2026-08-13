"""Integration test (test type 3 of Objective 2.6): exercises the FastAPI
app end-to-end through its HTTP interface (routing, validation, exception
handlers, and the underlying inference service) using Starlette's TestClient.
"""

from __future__ import annotations

import main as api_main
import pytest
from fastapi.testclient import TestClient

from heart_disease.inference import InferenceService
from heart_disease.repositories import PredictionRepository


@pytest.fixture
def client(trained_pipeline, monkeypatch):
    # Point the already-imported API module at the session's trained model
    # (saved to a temp directory by the `trained_pipeline` fixture) instead
    # of the default ./models directory.
    monkeypatch.setattr(api_main, "_model_repository", trained_pipeline["repo"])
    monkeypatch.setattr(
        api_main,
        "_inference_service",
        InferenceService(
            model_repository=trained_pipeline["repo"],
            prediction_repository=PredictionRepository(),
        ),
    )
    monkeypatch.setattr(
        api_main, "_prediction_repository", api_main._inference_service.prediction_repository
    )
    return TestClient(api_main.app)


def test_health_endpoint_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_200_and_expected_schema(client, sample_patient):
    response = client.post("/predict", json={"patient_id": "PT-API-1", "features": sample_patient})
    assert response.status_code == 200
    body = response.json()
    assert body["patient_id"] == "PT-API-1"
    assert body["prediction_label"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_tier"] in {"LOW", "MODERATE", "HIGH"}


def test_predict_endpoint_returns_422_for_invalid_payload(client, sample_patient):
    bad_patient = dict(sample_patient)
    bad_patient["age"] = -5  # violates Pydantic ge=0 constraint

    response = client.post("/predict", json={"patient_id": "PT-API-2", "features": bad_patient})
    assert response.status_code == 422


def test_predict_endpoint_returns_422_for_missing_field(client, sample_patient):
    incomplete = dict(sample_patient)
    del incomplete["chol"]

    response = client.post("/predict", json={"patient_id": "PT-API-3", "features": incomplete})
    assert response.status_code == 422


def test_predictions_log_endpoint_reflects_prior_calls(client, sample_patient):
    client.post("/predict", json={"patient_id": "PT-API-4", "features": sample_patient})
    response = client.get("/predictions")
    assert response.status_code == 200
    patient_ids = [record["patient_id"] for record in response.json()]
    assert "PT-API-4" in patient_ids


def test_predict_endpoint_returns_503_when_model_missing(
    trained_pipeline, monkeypatch, sample_patient, tmp_path
):
    from heart_disease.repositories import ModelRepository

    empty_repo = ModelRepository(model_dir=tmp_path / "no_model_here")
    monkeypatch.setattr(api_main, "_model_repository", empty_repo)
    monkeypatch.setattr(
        api_main,
        "_inference_service",
        InferenceService(model_repository=empty_repo, prediction_repository=PredictionRepository()),
    )
    client = TestClient(api_main.app)

    response = client.post("/predict", json={"patient_id": "PT-API-5", "features": sample_patient})
    assert response.status_code == 503
