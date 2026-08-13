"""Model training — Pipeline Pattern (carried over and hardened from Assignment I).

``ModelTrainer`` is a small, testable class wrapping the scikit-learn
Pipeline (preprocessor + classifier) with explicit error handling and
logging around the two riskiest operations: fitting on real data, and
persisting the trained artifact.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .config import settings
from .exceptions import ModelTrainingError
from .feature_engineering import FeatureEngineer
from .logging_config import get_logger
from .repositories import ModelRepository

logger = get_logger(__name__)


class ModelTrainer:
    """Trains, cross-validates, and persists the heart disease classifier."""

    def __init__(
        self,
        model_repository: ModelRepository | None = None,
        feature_engineer: FeatureEngineer | None = None,
        classifier=None,
    ) -> None:
        self.model_repository = model_repository or ModelRepository()
        self.feature_engineer = feature_engineer or FeatureEngineer()
        # NOTE: use an explicit `is not None` check rather than `classifier or
        # default(...)` — unfitted scikit-learn ensemble estimators define
        # __len__ (via ClassifierMixin/BaseEnsemble) that raises AttributeError
        # before fit(), which would make a falsy-looking-but-truthy `or` check
        # crash instead of short-circuiting.
        self.classifier = (
            classifier
            if classifier is not None
            else RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=settings.random_state,
                n_jobs=-1,
            )
        )
        self.pipeline: Pipeline | None = None

    def build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", self.feature_engineer.build_preprocessor()),
                ("classifier", self.classifier),
            ]
        )

    def train(self, X: pd.DataFrame, y: pd.Series, cross_validate: bool = True) -> Pipeline:
        """Fit the pipeline on (X, y). Raises ModelTrainingError on failure.

        This is one of the >=3 critical functions with explicit error
        handling + INFO/WARNING/ERROR logging required by Objective 1.3.
        """
        if X.empty or len(y) == 0:
            logger.error(
                "Training aborted: empty training data (X.empty=%s, len(y)=%d)", X.empty, len(y)
            )
            raise ModelTrainingError("Cannot train on empty dataset")

        if y.nunique() < 2:
            logger.error("Training aborted: target has only %d unique class(es)", y.nunique())
            raise ModelTrainingError("Target column must contain at least 2 classes")

        class_counts = y.value_counts()
        minority_pct = class_counts.min() / class_counts.sum() * 100
        if minority_pct < 10:
            logger.warning(
                "Severe class imbalance detected: minority class is %.1f%% of data", minority_pct
            )

        self.pipeline = self.build_pipeline()

        if cross_validate:
            try:
                skf = StratifiedKFold(
                    n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state
                )
                scores = cross_val_score(self.pipeline, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
                logger.info(
                    "Stratified %d-fold CV ROC-AUC: %.4f +/- %.4f",
                    settings.cv_folds,
                    scores.mean(),
                    scores.std(),
                )
                if scores.mean() < 0.5:
                    logger.warning(
                        "Cross-validated ROC-AUC (%.4f) is at or below random chance", scores.mean()
                    )
            except Exception as exc:
                logger.error("Cross-validation failed: %s", exc)
                raise ModelTrainingError(f"Cross-validation failed: {exc}") from exc

        try:
            self.pipeline.fit(X, y)
        except Exception as exc:
            logger.error("Model fitting failed: %s", exc)
            raise ModelTrainingError(f"Model fitting failed: {exc}") from exc

        logger.info("Model training complete on %d samples", len(X))
        return self.pipeline

    def save(self, model_name: str | None = None):
        if self.pipeline is None:
            logger.error("Cannot save: no trained pipeline in memory")
            raise ModelTrainingError("No trained pipeline to save. Call train() first.")
        return self.model_repository.save(self.pipeline, model_name)

    @staticmethod
    def split(X: pd.DataFrame, y: pd.Series):
        return train_test_split(
            X, y, test_size=settings.test_size, random_state=settings.random_state, stratify=y
        )
