"""Centralized configuration for the Heart Disease Prediction System.

Keeping configuration in one dataclass (instead of scattered magic numbers
across notebook cells) is one of the concrete research-vs-production
improvements made in Assignment II.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings.

    Attributes:
        model_dir: Directory where trained model artifacts are persisted.
        model_name: Base filename (without extension) for the persisted model.
        numerical_features: Numerical clinical feature columns.
        categorical_features: Categorical clinical feature columns.
        target_column: Name of the label column.
        test_size: Fraction of data held out for testing.
        random_state: Seed used everywhere for reproducibility.
        cv_folds: Number of stratified cross-validation folds.
        recall_target: Minimum acceptable recall (Goal G2 from Assignment I).
        roc_auc_target: Minimum acceptable ROC-AUC (Goal G1 from Assignment I).
        high_risk_threshold: Probability (%) above which risk tier is HIGH.
        moderate_risk_threshold: Probability (%) above which risk tier is MODERATE.
    """

    model_dir: Path = Path("models")
    model_name: str = "heart_disease_model"
    numerical_features: tuple = ("age", "trestbps", "chol", "thalach", "oldpeak")
    categorical_features: tuple = (
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "ca",
        "thal",
    )
    target_column: str = "target"
    test_size: float = 0.20
    random_state: int = 42
    cv_folds: int = 5
    recall_target: float = 0.88
    roc_auc_target: float = 0.90
    high_risk_threshold: float = 70.0
    moderate_risk_threshold: float = 40.0

    @property
    def all_features(self) -> list:
        return list(self.numerical_features) + list(self.categorical_features)


settings = Settings()
