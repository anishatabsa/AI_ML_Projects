"""Unit tests for the Repository Pattern classes."""

from __future__ import annotations

import pytest

from heart_disease.exceptions import ModelNotFoundError
from heart_disease.repositories import DataRepository, ModelRepository, PredictionRepository


def test_data_repository_returns_expected_shape():
    df = DataRepository().load_heart_disease_data(n_samples=50)
    assert df.shape == (50, 14)
    assert set(df["target"].unique()).issubset({0, 1})


def test_model_repository_save_and_load_round_trip(tmp_path):
    repo = ModelRepository(model_dir=tmp_path)
    dummy_model = {"type": "dummy"}
    path = repo.save(dummy_model, "unit_test_model")
    assert path.exists()

    loaded = repo.load("unit_test_model")
    assert loaded == dummy_model


def test_model_repository_load_missing_raises(tmp_path):
    repo = ModelRepository(model_dir=tmp_path)
    with pytest.raises(ModelNotFoundError):
        repo.load("does_not_exist")


def test_prediction_repository_logs_and_retrieves():
    repo = PredictionRepository()
    repo.log("PT-100", {"age": 50}, prediction=1, probability=0.87)
    log_df = repo.get_log()

    assert len(log_df) == 1
    assert log_df.iloc[0]["patient_id"] == "PT-100"
    assert log_df.iloc[0]["risk_label"] == "HIGH RISK"


def test_prediction_repository_export_json(tmp_path):
    repo = PredictionRepository()
    repo.log("PT-101", {"age": 40}, prediction=0, probability=0.12)
    out_path = tmp_path / "log.json"
    repo.export_json(str(out_path))
    assert out_path.exists()
