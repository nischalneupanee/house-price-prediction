"""Preprocessing, input validation, and scikit-learn pipeline builders."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN

# Reasonable domain bounds for California census block group inputs.
# Broad enough to cover valid California extremes without blocking legitimate inputs.
INPUT_VALIDATION_RULES: dict[str, tuple[float, float]] = {
    "MedInc": (0.1, 30.0),
    "HouseAge": (1.0, 100.0),
    "AveRooms": (1.0, 150.0),
    "AveBedrms": (0.1, 50.0),
    "Population": (1.0, 50_000.0),
    "AveOccup": (0.5, 1_500.0),
    "Latitude": (32.0, 42.5),
    "Longitude": (-124.5, -114.0),
}


def inspect_data_quality(full_df: pd.DataFrame) -> dict[str, Any]:
    """Check missing values, duplicate rows, and non-finite entries.

    Args:
        full_df: DataFrame containing features and optionally target.

    Returns:
        Dictionary with missing value counts, total missing count,
        duplicate row count, and non-finite count.
    """
    missing_by_col = {col: int(cnt) for col, cnt in full_df.isna().sum().items()}
    numeric_df = full_df.select_dtypes(include=[np.number])
    non_finite_count = int((~np.isfinite(numeric_df.to_numpy())).sum())

    return {
        "missing_by_column": missing_by_col,
        "total_missing": int(sum(missing_by_col.values())),
        "duplicate_rows": int(full_df.duplicated().sum()),
        "non_finite_values": non_finite_count,
    }


def separate_features_target(
    full_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate a DataFrame into ordered feature matrix X and target series y.

    Args:
        full_df: Combined DataFrame.
        feature_columns: Ordered list of feature names (defaults to FEATURE_COLUMNS).
        target_column: Target column name.

    Returns:
        Tuple of (X, y).
    """
    cols = feature_columns or FEATURE_COLUMNS
    missing_cols = [c for c in cols + [target_column] if c not in full_df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    X = full_df[cols].copy()
    y = full_df[target_column].copy()
    return X, y


def build_preprocessor(
    feature_columns: list[str] | None = None,
    scale_features: bool = True,
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numerical preprocessing.

    Includes median imputation for robustness against missing values at
    inference time, plus optional StandardScaler so linear/ridge models
    operate on standardized features without data leakage.

    Args:
        feature_columns: Ordered list of feature column names.
        scale_features: Whether to apply StandardScaler after imputation.

    Returns:
        Configured ColumnTransformer.
    """
    cols = feature_columns or FEATURE_COLUMNS
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_features:
        steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=steps)

    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def validate_and_format_input(
    data: Mapping[str, Any] | pd.DataFrame,
    feature_columns: list[str] | None = None,
    enforce_bounds: bool = True,
) -> pd.DataFrame:
    """Validate property/block-group input and return an ordered DataFrame.

    Args:
        data: Single mapping of feature -> value or a DataFrame of rows.
        feature_columns: Expected feature column ordering.
        enforce_bounds: Whether to enforce domain min/max bounds.

    Returns:
        Validated DataFrame with exact column order and float64 dtypes.

    Raises:
        ValueError: If required features are missing, non-numeric, non-finite,
            or outside valid domain bounds.
    """
    cols = feature_columns or FEATURE_COLUMNS

    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, Mapping):
        df = pd.DataFrame([dict(data)])
    else:
        raise ValueError("Input must be a mapping or pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    df = df[cols].copy()

    for col in cols:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric.") from exc

        if not np.all(np.isfinite(df[col].to_numpy())):
            raise ValueError(f"Feature '{col}' contains NaN or infinite values.")

        if enforce_bounds and col in INPUT_VALIDATION_RULES:
            low, high = INPUT_VALIDATION_RULES[col]
            out_of_range = df[(df[col] < low) | (df[col] > high)]
            if not out_of_range.empty:
                val = out_of_range[col].iloc[0]
                raise ValueError(
                    f"Feature '{col}' value {val} is outside the expected range [{low}, {high}]."
                )

    return df
