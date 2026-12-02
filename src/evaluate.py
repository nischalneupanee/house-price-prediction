"""Regression evaluation metrics and model comparison utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE (sqrt of MSE), and R^2 score.

    Args:
        y_true: Ground-truth target values (in $100,000 units).
        y_pred: Predicted target values (in $100,000 units).

    Returns:
        Dictionary containing mae, mse, rmse, and r2 as floats.
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


def run_cross_validation(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
) -> dict[str, Any]:
    """Run k-fold cross-validation on training data only.

    Uses negative RMSE and R^2 scoring so both error magnitude and
    explained variance are recorded across folds.

    Args:
        estimator: Unfitted scikit-learn estimator or Pipeline.
        X_train: Training feature matrix.
        y_train: Training target series.
        cv: Number of cross-validation folds.

    Returns:
        Dictionary with fold scores, mean, and standard deviation for RMSE and R^2.
    """
    neg_rmse_scores = cross_val_score(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    rmse_scores = -neg_rmse_scores

    r2_scores = cross_val_score(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
    )

    return {
        "cv_folds": int(cv),
        "rmse_folds": [float(s) for s in rmse_scores],
        "rmse_mean": float(np.mean(rmse_scores)),
        "rmse_std": float(np.std(rmse_scores)),
        "r2_folds": [float(s) for s in r2_scores],
        "r2_mean": float(np.mean(r2_scores)),
        "r2_std": float(np.std(r2_scores)),
    }


def extract_linear_coefficients(
    fitted_pipeline: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    """Extract feature coefficients and intercept from a fitted linear/ridge pipeline.

    Args:
        fitted_pipeline: Fitted scikit-learn Pipeline ending in a 'model' step.
        feature_names: Ordered feature names matching the model coefficients.

    Returns:
        DataFrame sorted by absolute coefficient magnitude descending.
    """
    model = fitted_pipeline.named_steps["model"]
    coefs = np.asarray(model.coef_, dtype=float)
    intercept = float(model.intercept_)

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
            "direction": ["Positive" if c >= 0 else "Negative" for c in coefs],
        }
    ).sort_values("abs_coefficient", ascending=False, ignore_index=True)

    df.attrs["intercept"] = intercept
    return df
