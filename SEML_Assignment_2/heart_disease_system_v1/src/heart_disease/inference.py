"""Inference service — used by both the CLI and the REST API layer.

Wraps model loading + prediction + risk-tier logic + audit logging behind a
single ``InferenceService.predict()`` call, so the FastAPI route handler
stays thin (Objective 1.5: good API design keeps business logic out of the
route function).
"""

from __future__ import annotations

import pandas as pd

from .config import settings
from .data_quality import VALID_RANGES
from .exceptions import DataValidationError, InferenceError, ModelNotFoundError
from .logging_config import get_logger
from .repositories import ModelRepository, PredictionRepository

logger = get_logger(__name__)


class InferenceService:
    """Runs single-patient inference through the trained pipeline."""

    def __init__(
        self,
        model_repository: ModelRepository | None = None,
        prediction_repository: PredictionRepository | None = None,
    ) -> None:
        self.model_repository = model_repository or ModelRepository()
        self.prediction_repository = prediction_repository or PredictionRepository()
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._model = self.model_repository.load()
        return self._model

    @staticmethod
    def _validate_patient_data(patient_data: dict) -> None:
        required = settings.all_features
        missing = [f for f in required if f not in patient_data]
        if missing:
            raise DataValidationError(f"Missing required features: {missing}")
        for feature, (lo, hi) in VALID_RANGES.items():
            if feature in patient_data:
                value = patient_data[feature]
                if value is None or not (lo <= value <= hi):
                    raise DataValidationError(
                        f"Feature '{feature}'={value} outside valid range [{lo}, {hi}]"
                    )

    @staticmethod
    def _risk_tier(risk_percent: float) -> tuple[str, str]:
        if risk_percent >= settings.high_risk_threshold:
            return (
                "HIGH",
                "Immediate cardiology referral advised. Consider stress test and echocardiogram.",
            )
        if risk_percent >= settings.moderate_risk_threshold:
            return (
                "MODERATE",
                "Further diagnostic workup recommended. Monitor cholesterol and blood pressure.",
            )
        return "LOW", "Routine follow-up. Maintain healthy lifestyle and annual check-ups."

    def predict(self, patient_id: str, patient_data: dict) -> dict:
        """Run end-to-end inference for one patient.

        This is one of the >=3 critical functions with explicit error
        handling + INFO/WARNING/ERROR logging required by Objective 1.3.

        Raises:
            DataValidationError: if patient_data fails schema/range checks.
            InferenceError: if the model fails to produce a prediction.
        """
        logger.info("Inference requested for patient_id=%s", patient_id)
        try:
            self._validate_patient_data(patient_data)
        except DataValidationError as exc:
            logger.error("Input validation failed for patient_id=%s: %s", patient_id, exc)
            raise

        # Model loading is deliberately outside the broad except below: a
        # missing artifact is a distinct failure mode (ModelNotFoundError ->
        # HTTP 503 "service unavailable") from an unexpected error during
        # prediction itself (InferenceError -> HTTP 500), and callers need
        # to tell the two apart.
        try:
            model = self._get_model()
        except ModelNotFoundError as exc:
            logger.error("No trained model available for patient_id=%s: %s", patient_id, exc)
            raise

        try:
            patient_df = pd.DataFrame([patient_data])
            prediction = model.predict(patient_df)[0]
            probability = model.predict_proba(patient_df)[0, 1]
        except Exception as exc:
            logger.error("Inference failed for patient_id=%s: %s", patient_id, exc)
            raise InferenceError(f"Inference failed: {exc}") from exc

        risk_percent = probability * 100
        risk_tier, recommendation = self._risk_tier(risk_percent)

        if 40 <= risk_percent <= 60:
            logger.warning(
                "Borderline risk score for patient_id=%s: %.2f%% — recommend clinician review",
                patient_id,
                risk_percent,
            )

        self.prediction_repository.log(patient_id, patient_data, prediction, probability)

        result = {
            "patient_id": patient_id,
            "prediction": "DISEASE PRESENT" if prediction == 1 else "NO DISEASE",
            "prediction_label": int(prediction),
            "probability": round(float(probability), 4),
            "risk_score_pct": round(float(risk_percent), 2),
            "risk_tier": risk_tier,
            "recommendation": recommendation,
        }
        logger.info(
            "Inference complete for patient_id=%s: risk_tier=%s risk_score_pct=%.2f",
            patient_id,
            risk_tier,
            risk_percent,
        )
        return result
