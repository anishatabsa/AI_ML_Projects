"""Deliberately exercises INFO / WARNING / ERROR logging across every
critical module (repositories.py, model_training.py, inference.py,
data_quality.py) in one run, so the resulting console transcript can serve
as direct evidence for Objective 1.3 (error handling + logging in >=3
critical functions, with meaningful log levels).

Usage:
    python scripts/logging_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from heart_disease.config import settings  # noqa: E402
from heart_disease.data_quality import validate_schema  # noqa: E402
from heart_disease.exceptions import DataValidationError, ModelNotFoundError  # noqa: E402
from heart_disease.inference import InferenceService  # noqa: E402
from heart_disease.model_training import ModelTrainer  # noqa: E402
from heart_disease.repositories import (  # noqa: E402
    DataRepository,
    ModelRepository,
    PredictionRepository,
)


def rule(title: str) -> None:
    print(f"\n----- {title} -----")


def main() -> None:
    # 1. heart_disease.repositories -> INFO (clean load) + WARNING (nulls injected)
    rule("1. DataRepository.load_heart_disease_data()  [module: heart_disease.repositories]")
    repo = DataRepository()
    df = repo.load_heart_disease_data(n_samples=100)  # INFO: dataset loaded successfully
    df.loc[0, "chol"] = None  # simulate a dirty batch to trigger a WARNING downstream
    validate_schema(df, required_columns=settings.all_features)  # WARNING: missing values

    # 2. heart_disease.model_training -> INFO (fit) + WARNING (class imbalance)
    rule("2. ModelTrainer.train()  [module: heart_disease.model_training]")
    clean_df = repo.load_heart_disease_data(n_samples=200)
    X = clean_df.drop(columns=[settings.target_column])
    y = clean_df[settings.target_column]
    trainer = ModelTrainer()
    trainer.train(X, y, cross_validate=False)  # INFO: training complete

    imbalanced_y = y.copy()
    imbalanced_y.iloc[:] = 1
    imbalanced_y.iloc[:5] = 0  # 5 vs 195 -> severe imbalance -> WARNING
    trainer2 = ModelTrainer()
    trainer2.train(X, imbalanced_y, cross_validate=False)  # WARNING: severe class imbalance

    # 3. heart_disease.repositories (ModelRepository) -> INFO save + INFO load
    rule("3. ModelRepository.save() / .load()  [module: heart_disease.repositories]")
    model_repo = ModelRepository(model_dir="models")
    trainer.save()  # uses default ModelRepository -> INFO: model saved
    loaded_model = model_repo.load()  # INFO: model loaded
    print(f"    loaded object type: {type(loaded_model).__name__}")

    # 4. heart_disease.inference -> INFO (request/complete) + WARNING (borderline)
    #    + ERROR (bad input) + ERROR (missing model)
    rule("4. InferenceService.predict()  [module: heart_disease.inference]")
    inference = InferenceService(
        model_repository=model_repo, prediction_repository=PredictionRepository()
    )

    good_patient = {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 1,
    }
    result = inference.predict("PT-DEMO-1", good_patient)  # INFO x2 (request + complete)
    print(f"    prediction: {result['prediction']}  risk_tier={result['risk_tier']}")

    bad_patient = dict(good_patient)
    bad_patient["age"] = -5  # invalid -> ERROR (DataValidationError)
    try:
        inference.predict("PT-DEMO-2", bad_patient)
    except DataValidationError as exc:
        print(f"    caught expected DataValidationError: {exc}")

    empty_repo = ModelRepository(model_dir="/tmp/no_model_here_demo")
    inference_no_model = InferenceService(
        model_repository=empty_repo, prediction_repository=PredictionRepository()
    )
    try:
        inference_no_model.predict("PT-DEMO-3", good_patient)  # ERROR (ModelNotFoundError)
    except ModelNotFoundError as exc:
        print(f"    caught expected ModelNotFoundError: {exc}")

    rule("Summary")
    print("Log levels demonstrated: INFO, WARNING, ERROR")
    print(
        "Modules demonstrated: heart_disease.repositories, heart_disease.model_training, "
        "heart_disease.data_quality, heart_disease.inference"
    )


if __name__ == "__main__":
    main()
