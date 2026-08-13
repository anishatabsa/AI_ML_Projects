"""Shared pytest fixtures for the heart disease test suite."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

import pytest  # noqa: E402

from heart_disease.config import settings  # noqa: E402
from heart_disease.model_training import ModelTrainer  # noqa: E402
from heart_disease.repositories import DataRepository, ModelRepository  # noqa: E402


@pytest.fixture(scope="session")
def raw_dataframe():
    """The full synthetic heart-disease dataset, loaded once per test session."""
    return DataRepository().load_heart_disease_data()


@pytest.fixture(scope="session")
def trained_pipeline(tmp_path_factory, raw_dataframe):
    """A pipeline trained once per test session and persisted to a temp dir,
    shared across ML-component and integration tests to keep the suite fast.
    """
    model_dir = tmp_path_factory.mktemp("models")
    repo = ModelRepository(model_dir=model_dir)
    trainer = ModelTrainer(model_repository=repo)

    X = raw_dataframe.drop(columns=[settings.target_column])
    y = raw_dataframe[settings.target_column]
    X_train, X_test, y_train, y_test = trainer.split(X, y)
    trainer.train(X_train, y_train, cross_validate=False)
    trainer.save()

    return {
        "trainer": trainer,
        "repo": repo,
        "model_dir": model_dir,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


@pytest.fixture
def sample_patient() -> dict:
    return {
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
