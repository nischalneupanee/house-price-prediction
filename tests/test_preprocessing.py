"""Tests for dataset loading, data quality, preprocessing, and input validation."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_california_housing,
    summarize_dataset,
)
from src.preprocessing import (
    build_preprocessor,
    inspect_data_quality,
    separate_features_target,
    validate_and_format_input,
)


def test_load_california_housing_shape_and_columns() -> None:
    X, y, full_df = load_california_housing()
    assert X.shape == (20640, 8)
    assert y.shape == (20640,)
    assert full_df.shape == (20640, 9)
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN


def test_dataset_summary_and_quality() -> None:
    _, _, full_df = load_california_housing()
    summary = summarize_dataset(full_df)
    quality = inspect_data_quality(full_df)

    assert summary.n_rows == 20640
    assert summary.n_columns == 9
    assert quality["total_missing"] == 0
    assert quality["duplicate_rows"] == 0
    assert quality["non_finite_values"] == 0


def test_separate_features_target() -> None:
    _, _, full_df = load_california_housing()
    X, y = separate_features_target(full_df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN

    with pytest.raises(ValueError, match="Missing expected columns"):
        separate_features_target(full_df.drop(columns=["MedInc"]))


def test_preprocessor_handles_missing_values_consistently() -> None:
    X, _, _ = load_california_housing()
    preprocessor = build_preprocessor(FEATURE_COLUMNS, scale_features=True)
    preprocessor.fit(X.iloc[:1000])

    sample_with_nan = X.iloc[:5].copy()
    sample_with_nan.iloc[0, 0] = np.nan
    transformed = preprocessor.transform(sample_with_nan)

    assert transformed.shape == (5, 8)
    assert np.all(np.isfinite(transformed))


def test_validate_and_format_input_orders_columns() -> None:
    reversed_input = {
        "Longitude": -118.49,
        "Latitude": 34.26,
        "AveOccup": 2.82,
        "Population": 1166.0,
        "AveBedrms": 1.05,
        "AveRooms": 5.23,
        "HouseAge": 29.0,
        "MedInc": 3.53,
    }
    formatted = validate_and_format_input(reversed_input)
    assert list(formatted.columns) == FEATURE_COLUMNS
    assert formatted.shape == (1, 8)
    assert all(dtype == np.float64 for dtype in formatted.dtypes)


@pytest.mark.parametrize(
    "bad_override,expected_msg",
    [
        ({"MedInc": "not_a_number"}, "must be numeric"),
        ({"MedInc": float("nan")}, "NaN or infinite"),
        ({"MedInc": float("inf")}, "NaN or infinite"),
        ({"Latitude": 10.0}, "outside the expected range"),
    ],
)
def test_validate_and_format_input_rejects_invalid_values(
    bad_override: dict[str, object],
    expected_msg: str,
) -> None:
    valid_input = {
        "MedInc": 3.53,
        "HouseAge": 29.0,
        "AveRooms": 5.23,
        "AveBedrms": 1.05,
        "Population": 1166.0,
        "AveOccup": 2.82,
        "Latitude": 34.26,
        "Longitude": -118.49,
    }
    valid_input.update(bad_override)
    with pytest.raises(ValueError, match=expected_msg):
        validate_and_format_input(valid_input)


def test_validate_and_format_input_missing_feature() -> None:
    incomplete = {"MedInc": 3.5, "HouseAge": 20.0}
    with pytest.raises(ValueError, match="Missing required feature"):
        validate_and_format_input(incomplete)
