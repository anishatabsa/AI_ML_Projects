"""Unit tests (test type 2) for FeatureEngineer / preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from heart_disease.config import settings
from heart_disease.feature_engineering import FeatureEngineer


def test_preprocessor_output_is_fully_numeric(raw_dataframe):
    fe = FeatureEngineer()
    preprocessor = fe.build_preprocessor()
    X = raw_dataframe.drop(columns=[settings.target_column])

    transformed = preprocessor.fit_transform(X)

    assert np.issubdtype(transformed.dtype, np.floating)
    assert not np.isnan(transformed).any()


def test_preprocessor_expands_categorical_columns_via_one_hot(raw_dataframe):
    fe = FeatureEngineer()
    preprocessor = fe.build_preprocessor()
    X = raw_dataframe.drop(columns=[settings.target_column])
    preprocessor.fit(X)

    n_numeric = len(settings.numerical_features)
    n_categorical_expanded = sum(
        len(preprocessor.named_transformers_["cat"].named_steps["encoder"].categories_[i])
        for i in range(len(settings.categorical_features))
    )
    transformed = preprocessor.transform(X)
    assert transformed.shape[1] == n_numeric + n_categorical_expanded


def test_preprocessor_handles_unseen_category_gracefully(raw_dataframe):
    fe = FeatureEngineer()
    preprocessor = fe.build_preprocessor()
    X = raw_dataframe.drop(columns=[settings.target_column])
    preprocessor.fit(X)

    unseen = X.iloc[[0]].copy()
    unseen["thal"] = 999  # category never seen during fit

    # handle_unknown="ignore" must not raise
    transformed = preprocessor.transform(unseen)
    assert transformed.shape[0] == 1
