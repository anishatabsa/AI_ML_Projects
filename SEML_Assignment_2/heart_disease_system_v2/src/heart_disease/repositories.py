"""Repository Pattern implementation (carried over and hardened from Assignment I).

Each repository abstracts one I/O concern (data access, model persistence,
prediction audit logging) behind a small interface, so the ML pipeline and
API layer never touch raw files directly. Compared to the Assignment I
notebook version, these classes add: type hints, docstrings, structured
logging at appropriate levels, and explicit error handling instead of
letting I/O exceptions propagate uncaught.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import settings
from .exceptions import ModelNotFoundError
from .logging_config import get_logger

logger = get_logger(__name__)


class DataRepository:
    """Abstracts access to the clinical dataset."""

    def load_heart_disease_data(self, n_samples: int = 303) -> pd.DataFrame:
        """Load the heart disease dataset.

        In this environment (no network access to UCI), a seeded synthetic
        dataset that mirrors the statistical shape of the UCI Cleveland
        Heart Disease dataset is generated deterministically, matching the
        approach already used in Assignment I. Swapping this method body
        for a real ``pd.read_csv(...)`` call is the only change needed to
        point the same pipeline at the real UCI file — this is exactly the
        abstraction the Repository Pattern is meant to provide.
        """
        logger.info("Loading heart disease dataset (n_samples=%d)", n_samples)
        try:
            rng = np.random.default_rng(settings.random_state)
            data = pd.DataFrame(
                {
                    "age": rng.integers(29, 77, n_samples),
                    "sex": rng.integers(0, 2, n_samples),
                    "cp": rng.integers(0, 4, n_samples),
                    "trestbps": rng.integers(94, 200, n_samples),
                    "chol": rng.integers(126, 564, n_samples),
                    "fbs": rng.integers(0, 2, n_samples),
                    "restecg": rng.integers(0, 3, n_samples),
                    "thalach": rng.integers(71, 202, n_samples),
                    "exang": rng.integers(0, 2, n_samples),
                    "oldpeak": np.round(rng.uniform(0.0, 6.2, n_samples), 1),
                    "slope": rng.integers(0, 3, n_samples),
                    "ca": rng.integers(0, 4, n_samples),
                    "thal": rng.integers(1, 4, n_samples),
                }
            )
            risk_score = (
                (data["age"] > 55).astype(int) * 0.25
                + (data["cp"] >= 2).astype(int) * 0.30
                + (data["thalach"] < 130).astype(int) * 0.20
                + (data["oldpeak"] > 2.0).astype(int) * 0.15
                + (data["ca"] > 0).astype(int) * 0.10
            )
            noise = rng.uniform(0, 0.2, n_samples)
            data[settings.target_column] = ((risk_score + noise) > 0.45).astype(int)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Failed to load heart disease dataset: %s", exc)
            raise

        if data.isnull().values.any():
            logger.warning("Loaded dataset contains %d null values", int(data.isnull().sum().sum()))

        logger.info(
            "Dataset loaded successfully: %d records, %d columns, target balance=%s",
            data.shape[0],
            data.shape[1],
            dict(data[settings.target_column].value_counts()),
        )
        return data


class ModelRepository:
    """Abstracts model persistence (save/load) so storage backend can change
    (local disk today, S3/GCS/registry in production) without touching ML code.
    """

    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir or settings.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def save(self, model: Any, model_name: str | None = None) -> Path:
        model_name = model_name or settings.model_name
        path = self.model_dir / f"{model_name}.pkl"
        try:
            with open(path, "wb") as handle:
                pickle.dump(model, handle)
        except (OSError, pickle.PickleError) as exc:
            logger.error("Failed to save model to %s: %s", path, exc)
            raise
        logger.info("Model saved -> %s", path)
        return path

    def load(self, model_name: str | None = None) -> Any:
        model_name = model_name or settings.model_name
        path = self.model_dir / f"{model_name}.pkl"
        if not path.exists():
            logger.error("Model artifact not found at %s", path)
            raise ModelNotFoundError(f"No saved model found at {path}")
        try:
            with open(path, "rb") as handle:
                model = pickle.load(handle)
        except (OSError, pickle.PickleError) as exc:
            logger.error("Failed to load model from %s: %s", path, exc)
            raise
        logger.info("Model loaded <- %s", path)
        return model


class PredictionRepository:
    """Logs every prediction for audit/monitoring (in-memory + JSON export).

    In production this would write to a database or event stream; the
    interface is intentionally storage-agnostic.
    """

    def __init__(self) -> None:
        self._log: list[dict] = []

    def log(
        self,
        patient_id: str,
        features: dict,
        prediction: int,
        probability: float,
    ) -> dict:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "patient_id": patient_id,
            "prediction": int(prediction),
            "probability": round(float(probability), 4),
            "risk_label": "HIGH RISK" if prediction == 1 else "LOW RISK",
            "features": features,
        }
        self._log.append(record)
        logger.info(
            "Prediction logged: patient_id=%s prediction=%s probability=%.4f",
            patient_id,
            record["prediction"],
            record["probability"],
        )
        return record

    def get_log(self) -> pd.DataFrame:
        return pd.DataFrame(self._log)

    def export_json(self, path: str = "prediction_log.json") -> None:
        try:
            with open(path, "w") as handle:
                json.dump(self._log, handle, indent=2)
        except OSError as exc:
            logger.error("Failed to export prediction log to %s: %s", path, exc)
            raise
        logger.info("Prediction log exported -> %s (%d records)", path, len(self._log))
