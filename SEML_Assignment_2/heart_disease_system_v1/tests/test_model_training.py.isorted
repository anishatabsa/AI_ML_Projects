"""ML-specific training tests (Objective 2.7a).

1. Overfit-on-a-small-batch sanity check: a correctly wired training loop
   should be able to memorize a tiny batch almost perfectly. Failing this
   test usually means the pipeline is broken (e.g. features/labels
   misaligned, preprocessor not fit, wrong estimator).
2. Loss-decreases check: for a boosting model, the training loss recorded
   at each boosting stage (``train_score_``) must trend downward,
   confirming the optimizer is actually learning rather than the training
   loop being a no-op.
3. Error-handling checks for ModelTrainer's own input validation.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score

from heart_disease.config import settings
from heart_disease.exceptions import ModelTrainingError
from heart_disease.model_training import ModelTrainer


def test_overfits_small_batch(raw_dataframe):
    """A model trained on a tiny, easy-to-memorize batch should achieve
    near-perfect training accuracy — validating the training wiring."""
    small_batch = raw_dataframe.sample(n=20, random_state=1)
    X_small = small_batch.drop(columns=[settings.target_column])
    y_small = small_batch[settings.target_column]

    trainer = ModelTrainer()
    pipeline = trainer.train(X_small, y_small, cross_validate=False)

    train_predictions = pipeline.predict(X_small)
    train_accuracy = accuracy_score(y_small, train_predictions)

    assert (
        train_accuracy >= 0.95
    ), f"Expected near-perfect memorization of a 20-sample batch, got {train_accuracy:.2f}"


def test_training_loss_decreases_across_boosting_stages(raw_dataframe):
    """Uses a GradientBoostingClassifier (one of the candidate models from
    Assignment I's model comparison) to confirm the loss trends downward
    as boosting stages accumulate — a direct 'loss decreases' check."""
    X = raw_dataframe.drop(columns=[settings.target_column])
    y = raw_dataframe[settings.target_column]

    trainer = ModelTrainer(classifier=GradientBoostingClassifier(n_estimators=50, random_state=42))
    pipeline = trainer.train(X, y, cross_validate=False)

    train_score = pipeline.named_steps["classifier"].train_score_
    early_loss = np.mean(train_score[:5])
    late_loss = np.mean(train_score[-5:])

    assert late_loss < early_loss, "Training loss did not decrease over boosting stages"


def test_train_raises_on_empty_data():
    import pandas as pd

    trainer = ModelTrainer()
    with pytest.raises(ModelTrainingError):
        trainer.train(pd.DataFrame(), pd.Series(dtype=int))


def test_train_raises_on_single_class_target(raw_dataframe):
    X = raw_dataframe.drop(columns=[settings.target_column])
    y_single_class = raw_dataframe[settings.target_column] * 0  # all zeros

    trainer = ModelTrainer()
    with pytest.raises(ModelTrainingError):
        trainer.train(X, y_single_class, cross_validate=False)


def test_save_before_train_raises():
    trainer = ModelTrainer()
    with pytest.raises(ModelTrainingError):
        trainer.save()
