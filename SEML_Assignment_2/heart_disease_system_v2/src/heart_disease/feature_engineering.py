"""Feature engineering — Pipeline Pattern (carried over from Assignment I).

Isolating preprocessing into its own module (instead of building it inline
in a notebook cell) means it can be unit-tested independently of the model
and reused identically for both training and inference.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import settings


class FeatureEngineer:
    """Builds the reusable preprocessing ``ColumnTransformer``."""

    def __init__(
        self,
        numerical_features: list | None = None,
        categorical_features: list | None = None,
    ) -> None:
        self.numerical_features = list(numerical_features or settings.numerical_features)
        self.categorical_features = list(categorical_features or settings.categorical_features)

    def build_preprocessor(self) -> ColumnTransformer:
        """Return a fresh, unfitted ColumnTransformer for numeric + categorical
        clinical features. Numerical features are median-imputed and scaled;
        categorical features are mode-imputed and one-hot encoded.
        """
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, self.numerical_features),
                ("cat", categorical_pipeline, self.categorical_features),
            ]
        )
