"""Data loading and dataset inspection utilities for HomeValue AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import fetch_california_housing

FEATURE_COLUMNS: list[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN: str = "MedHouseVal"
TARGET_UNIT_DOLLARS: int = 100_000
DEFAULT_DATA_HOME: Path = Path(__file__).resolve().parent.parent / "data" / "scikit_learn_data"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "MedInc": "Median income in block group (in tens of thousands of USD, e.g., 3.5 = $35,000)",
    "HouseAge": "Median house age in block group (years)",
    "AveRooms": "Average number of rooms per household",
    "AveBedrms": "Average number of bedrooms per household",
    "Population": "Block group population",
    "AveOccup": "Average number of household members",
    "Latitude": "Block group latitude (degrees north)",
    "Longitude": "Block group longitude (degrees west)",
}

TARGET_EXPLANATION: str = (
    "MedHouseVal represents the median house value for California census block groups "
    "in units of $100,000. For example, a value of 3.50 corresponds to $350,000."
)


@dataclass(frozen=True)
class DatasetSummary:
    """Structured summary of the loaded California Housing dataset."""

    n_rows: int
    n_columns: int
    feature_names: list[str]
    target_name: str
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    duplicate_rows: int
    descriptive_stats: pd.DataFrame
    sample_records: pd.DataFrame
    target_explanation: str


def load_california_housing(
    data_home: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load the genuine California Housing dataset from scikit-learn.

    Reuses scikit-learn's local cache when available and handles download
    failures with an actionable error message.

    Args:
        data_home: Optional directory for scikit-learn's dataset cache.

    Returns:
        Tuple of (features_df, target_series, full_dataframe).

    Raises:
        RuntimeError: If the dataset cannot be downloaded or loaded.
    """
    resolved_data_home = Path(data_home) if data_home is not None else DEFAULT_DATA_HOME
    try:
        bunch = fetch_california_housing(
            data_home=str(resolved_data_home),
            as_frame=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load the California Housing dataset via scikit-learn. "
            "If this is the first run, ensure an active internet connection is available "
            "so scikit-learn can download and cache the dataset, or verify the local "
            "scikit-learn cache directory."
        ) from exc

    full_df = bunch.frame.copy()
    features_df = full_df[FEATURE_COLUMNS].copy()
    target_series = full_df[TARGET_COLUMN].copy()
    return features_df, target_series, full_df


def summarize_dataset(full_df: pd.DataFrame) -> DatasetSummary:
    """Compute a comprehensive data-understanding summary for the dataset.

    Args:
        full_df: Combined DataFrame containing features and target.

    Returns:
        DatasetSummary with dimensions, types, missing counts, duplicates,
        descriptive statistics, and sample records.
    """
    return DatasetSummary(
        n_rows=int(full_df.shape[0]),
        n_columns=int(full_df.shape[1]),
        feature_names=list(FEATURE_COLUMNS),
        target_name=TARGET_COLUMN,
        dtypes={col: str(dtype) for col, dtype in full_df.dtypes.items()},
        missing_values={col: int(count) for col, count in full_df.isna().sum().items()},
        duplicate_rows=int(full_df.duplicated().sum()),
        descriptive_stats=full_df.describe().T,
        sample_records=full_df.head(5).copy(),
        target_explanation=TARGET_EXPLANATION,
    )


def get_feature_bounds(features_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute min, max, median, and 1st/99th percentiles for UI validation.

    Args:
        features_df: DataFrame of input features.

    Returns:
        Mapping of feature name to summary statistics for sensible UI bounds.
    """
    bounds: dict[str, dict[str, Any]] = {}
    for col in FEATURE_COLUMNS:
        series = features_df[col]
        bounds[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "p01": float(series.quantile(0.01)),
            "p99": float(series.quantile(0.99)),
        }
    return bounds
