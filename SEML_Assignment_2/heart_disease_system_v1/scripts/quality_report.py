"""CLI entry point demonstrating Objective 2.8: Model Quality + Data Quality metrics.

Usage:
    python scripts/quality_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from heart_disease.config import settings  # noqa: E402
from heart_disease.data_quality import drift_report, validate_schema  # noqa: E402
from heart_disease.metrics import evaluate_model_quality  # noqa: E402
from heart_disease.model_training import ModelTrainer  # noqa: E402
from heart_disease.repositories import DataRepository  # noqa: E402


def main() -> None:
    print("=" * 70)
    print("DATA QUALITY REPORT")
    print("=" * 70)

    reference_df = DataRepository().load_heart_disease_data(n_samples=303)
    schema_report = validate_schema(reference_df, required_columns=settings.all_features)
    print(f"\nSchema/completeness check: {schema_report.summary()}")

    # Simulate a later batch of "production" traffic with a demographic
    # shift (older patient population) to demonstrate drift detection.
    drifted_df = reference_df.copy()
    drifted_df["age"] = np.clip(drifted_df["age"] + 15, 29, 90)
    drifted_df["chol"] = drifted_df["chol"] * 1.2

    print("\nDrift check (reference training data vs. simulated production batch):")
    drift = drift_report(reference_df, drifted_df)
    for feature, psi in drift.items():
        verdict = "OK" if psi < 0.1 else ("MONITOR" if psi < 0.25 else "SIGNIFICANT DRIFT")
        print(f"  {feature:<10}: PSI={psi:.4f}  -> {verdict}")

    print("\n" + "=" * 70)
    print("MODEL QUALITY REPORT")
    print("=" * 70)

    X = reference_df.drop(columns=[settings.target_column])
    y = reference_df[settings.target_column]
    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test = trainer.split(X, y)
    trainer.train(X_train, y_train, cross_validate=False)

    y_pred = trainer.pipeline.predict(X_test)
    y_prob = trainer.pipeline.predict_proba(X_test)[:, 1]
    quality = evaluate_model_quality(y_test.to_numpy(), y_pred, y_prob)

    print("\nHeld-out test set metrics:")
    for name, value in quality.as_dict().items():
        print(f"  {name:<12}: {value:.4f}")

    print(
        f"\nGoal G1 (ROC-AUC >= {settings.roc_auc_target}): "
        f"{'MET' if quality.roc_auc >= settings.roc_auc_target else 'NOT MET'}"
    )
    print(
        f"Goal G2 (Recall  >= {settings.recall_target}): "
        f"{'MET' if quality.recall >= settings.recall_target else 'NOT MET'}"
    )
    print(f"Calibration (Brier score, lower=better): {quality.brier_score:.4f}")


if __name__ == "__main__":
    main()
