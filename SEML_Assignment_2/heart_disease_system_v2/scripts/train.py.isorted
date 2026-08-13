"""CLI entry point: trains the model and persists it via ModelRepository.

Usage:
    python scripts/train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from heart_disease.config import settings  # noqa: E402
from heart_disease.data_quality import validate_schema  # noqa: E402
from heart_disease.logging_config import get_logger  # noqa: E402
from heart_disease.metrics import evaluate_model_quality  # noqa: E402
from heart_disease.model_training import ModelTrainer  # noqa: E402
from heart_disease.repositories import DataRepository  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    data_repo = DataRepository()
    df = data_repo.load_heart_disease_data()

    report = validate_schema(df, required_columns=settings.all_features)
    logger.info("Pre-training data quality: %s", report.summary())

    X = df.drop(columns=[settings.target_column])
    y = df[settings.target_column]

    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test = trainer.split(X, y)
    trainer.train(X_train, y_train)
    trainer.save()

    y_pred = trainer.pipeline.predict(X_test)
    y_prob = trainer.pipeline.predict_proba(X_test)[:, 1]
    quality = evaluate_model_quality(y_test.to_numpy(), y_pred, y_prob)

    print("\n=== Model Quality (held-out test set) ===")
    for name, value in quality.as_dict().items():
        print(f"  {name:<12}: {value:.4f}")

    g1 = "MET" if quality.roc_auc >= settings.roc_auc_target else "NOT MET"
    g2 = "MET" if quality.recall >= settings.recall_target else "NOT MET"
    print(f"\nGoal G1 (ROC-AUC >= {settings.roc_auc_target}): {quality.roc_auc:.4f} -> {g1}")
    print(f"Goal G2 (Recall  >= {settings.recall_target}): {quality.recall:.4f} -> {g2}")


if __name__ == "__main__":
    main()
