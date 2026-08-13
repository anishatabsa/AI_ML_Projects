"""Data validation tests (test type 1 of Objective 2.6).

Covers schema validation, missing-value detection, range checks, and
drift detection — the Data Quality metrics required by Objective 2.8(b).
"""

from __future__ import annotations

import pandas as pd
import pytest

from heart_disease.config import settings
from heart_disease.data_quality import (
    population_stability_index,
    validate_schema,
)
from heart_disease.exceptions import DataValidationError


def test_valid_dataframe_passes_schema_check(raw_dataframe):
    report = validate_schema(raw_dataframe, required_columns=settings.all_features)
    assert report.is_valid
    assert report.missing_value_pct == 0.0
    assert report.range_violations == []


def test_missing_required_column_raises():
    df = pd.DataFrame({"age": [50, 60]})  # missing all other required columns
    with pytest.raises(DataValidationError):
        validate_schema(df, required_columns=settings.all_features)


def test_empty_dataframe_raises():
    with pytest.raises(DataValidationError):
        validate_schema(pd.DataFrame(), required_columns=settings.all_features)


def test_out_of_range_value_flagged_not_raised(raw_dataframe):
    df = raw_dataframe.copy()
    df.loc[0, "age"] = 999  # clinically impossible
    report = validate_schema(df, required_columns=settings.all_features)
    assert not report.is_valid
    assert any("age" in v for v in report.range_violations)


def test_missing_values_reported_as_warning_not_hard_failure(raw_dataframe):
    df = raw_dataframe.copy()
    df.loc[0, "chol"] = None
    report = validate_schema(df, required_columns=settings.all_features)
    assert report.missing_value_pct > 0.0
    # A single missing cell out of ~4000 should stay under the 5% hard threshold.
    assert report.is_valid


def test_psi_zero_for_identical_distributions(raw_dataframe):
    psi = population_stability_index(raw_dataframe["age"], raw_dataframe["age"])
    assert psi == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shifted_distribution(raw_dataframe):
    shifted = raw_dataframe["age"] + 40  # large synthetic shift
    psi = population_stability_index(raw_dataframe["age"], shifted)
    assert psi > 0.25  # should be flagged as significant drift
