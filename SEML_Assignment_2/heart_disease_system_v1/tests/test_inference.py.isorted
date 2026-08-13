"""ML-specific inference tests (Objective 2.7b).

1. Output shape/range checks: prediction label in {0,1}, probability in [0,1].
2. Invariance test: changing a field that carries no clinical signal
   (patient_id) must not change the model's prediction.
3. Directional test: increasing a clinically established risk factor
   (oldpeak — ST depression) while holding everything else fixed must not
   decrease the predicted risk score.
4. Error-handling checks (DataValidationError / InferenceError paths).
"""

from __future__ import annotations

import copy

import pytest

from heart_disease.exceptions import DataValidationError, ModelNotFoundError
from heart_disease.inference import InferenceService
from heart_disease.repositories import ModelRepository, PredictionRepository


@pytest.fixture
def inference_service(trained_pipeline):
    repo = trained_pipeline["repo"]
    return InferenceService(model_repository=repo, prediction_repository=PredictionRepository())


def test_prediction_output_shape_and_range(inference_service, sample_patient):
    result = inference_service.predict("PT-TEST-1", sample_patient)

    assert result["prediction_label"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0
    assert 0.0 <= result["risk_score_pct"] <= 100.0
    assert result["risk_tier"] in {"LOW", "MODERATE", "HIGH"}


def test_prediction_invariant_to_patient_id(inference_service, sample_patient):
    result_a = inference_service.predict("PT-AAA", sample_patient)
    result_b = inference_service.predict("PT-ZZZ", sample_patient)

    assert result_a["prediction_label"] == result_b["prediction_label"]
    assert result_a["probability"] == pytest.approx(result_b["probability"])


def test_directional_risk_increases_with_oldpeak(inference_service, sample_patient):
    low_risk_patient = copy.deepcopy(sample_patient)
    low_risk_patient.update({"oldpeak": 0.0, "age": 35, "cp": 0, "thalach": 190, "ca": 0})

    high_risk_patient = copy.deepcopy(low_risk_patient)
    high_risk_patient["oldpeak"] = 6.0  # sharply higher ST depression, all else equal

    low_result = inference_service.predict("PT-LOW", low_risk_patient)
    high_result = inference_service.predict("PT-HIGH", high_risk_patient)

    assert (
        high_result["probability"] >= low_result["probability"]
    ), "Increasing oldpeak (a known risk factor) should not decrease predicted risk"


def test_missing_feature_raises_data_validation_error(inference_service, sample_patient):
    incomplete_patient = dict(sample_patient)
    del incomplete_patient["age"]

    with pytest.raises(DataValidationError):
        inference_service.predict("PT-BAD", incomplete_patient)


def test_out_of_range_feature_raises_data_validation_error(inference_service, sample_patient):
    bad_patient = dict(sample_patient)
    bad_patient["age"] = 250  # impossible age

    with pytest.raises(DataValidationError):
        inference_service.predict("PT-BAD-2", bad_patient)


def test_predict_raises_model_not_found_when_no_model(tmp_path, sample_patient):
    empty_repo = ModelRepository(model_dir=tmp_path)
    service = InferenceService(
        model_repository=empty_repo, prediction_repository=PredictionRepository()
    )

    with pytest.raises(ModelNotFoundError):
        service.predict("PT-NOMODEL", sample_patient)


def test_prediction_is_logged_to_repository(inference_service, sample_patient):
    inference_service.predict("PT-LOGCHECK", sample_patient)
    log_df = inference_service.prediction_repository.get_log()
    assert "PT-LOGCHECK" in log_df["patient_id"].values
