"""Data quality validation and drift detection utilities.

Implements the Data Quality metrics required for Objective 2.8(b):
    1. Schema/completeness validation (missing values, dtypes, required columns)
    2. Value-range validation against clinically plausible bounds
    3. Distribution drift detection (Population Stability Index) between a
       reference and current dataset, e.g. training data vs. new production
       traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import settings
from .exceptions import DataValidationError
from .logging_config import get_logger

logger = get_logger(__name__)

# Clinically plausible bounds used for range validation.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "age": (0, 120),
    "trestbps": (60, 260),
    "chol": (80, 700),
    "thalach": (50, 250),
    "oldpeak": (0.0, 10.0),
    "sex": (0, 1),
    "cp": (0, 3),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "exang": (0, 1),
    "slope": (0, 2),
    "ca": (0, 4),
    "thal": (1, 3),
}


@dataclass
class DataQualityReport:
    """Structured result of a data quality check."""

    is_valid: bool
    missing_value_pct: float
    schema_errors: list[str] = field(default_factory=list)
    range_violations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "PASS" if self.is_valid else "FAIL"
        return (
            f"[{status}] missing_value_pct={self.missing_value_pct:.2f}% "
            f"schema_errors={len(self.schema_errors)} "
            f"range_violations={len(self.range_violations)}"
        )


def validate_schema(
    df: pd.DataFrame, required_columns: list[str] | None = None
) -> DataQualityReport:
    """Metric 1 & 2: completeness (missing values) + schema/range validation.

    Raises:
        DataValidationError: if the dataframe is empty or missing required
            columns entirely (hard failure). Range violations and partial
            missingness are recorded as soft failures in the returned report
            rather than raised, so callers can decide how to react.
    """
    required_columns = required_columns or settings.all_features
    if df.empty:
        logger.error("Data validation failed: dataframe is empty")
        raise DataValidationError("Input dataframe is empty")

    schema_errors = []
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        schema_errors.append(f"Missing required columns: {missing_cols}")
        logger.error("Schema validation error: missing columns %s", missing_cols)
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    missing_pct = float(df[required_columns].isnull().mean().mean() * 100)
    if missing_pct > 0:
        logger.warning("Data contains %.2f%% missing values", missing_pct)

    range_violations = []
    for col, (lo, hi) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        out_of_range = df[(df[col] < lo) | (df[col] > hi)]
        if len(out_of_range) > 0:
            msg = f"{col}: {len(out_of_range)} value(s) outside [{lo}, {hi}]"
            range_violations.append(msg)
            logger.warning("Range violation detected: %s", msg)

    is_valid = missing_pct < 5.0 and len(range_violations) == 0
    report = DataQualityReport(
        is_valid=is_valid,
        missing_value_pct=missing_pct,
        schema_errors=schema_errors,
        range_violations=range_violations,
    )
    logger.info("Data quality check complete: %s", report.summary())
    return report


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Metric 3 (drift detection): Population Stability Index (PSI).

    PSI < 0.1  -> no significant drift
    0.1 - 0.25 -> moderate drift, monitor
    > 0.25     -> significant drift, investigate/retrain

    Returns:
        The PSI value (float). Higher means more drift between the two
        distributions.
    """
    reference = reference.dropna().astype(float)
    current = current.dropna().astype(float)

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(reference, quantiles))
    if len(breakpoints) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    cur_counts, _ = np.histogram(current, bins=breakpoints)

    ref_pct = np.clip(ref_counts / max(len(reference), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(len(current), 1), 1e-6, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    logger.info("PSI computed: %.4f", psi)
    return psi


def drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, float]:
    """Compute PSI drift for every numerical feature, reference vs current."""
    result = {}
    for col in settings.numerical_features:
        if col in reference_df.columns and col in current_df.columns:
            result[col] = population_stability_index(reference_df[col], current_df[col])
    return result
