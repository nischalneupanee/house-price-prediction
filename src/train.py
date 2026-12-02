"""End-to-end training, cross-validation, evaluation, and artifact generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TARGET_UNIT_DOLLARS,
    load_california_housing,
)
from src.evaluate import (
    compute_regression_metrics,
    extract_linear_coefficients,
    run_cross_validation,
)
from src.preprocessing import (
    build_preprocessor,
    inspect_data_quality,
    separate_features_target,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_feature_coefficients,
    plot_model_comparison,
    plot_residuals,
)

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "docs" / "generated"

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5
RIDGE_ALPHA_CANDIDATES = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]


def select_best_ridge_alpha(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alphas: list[float] | None = None,
    cv: int = DEFAULT_CV_FOLDS,
) -> tuple[float, list[dict[str, float]]]:
    """Select Ridge regularization alpha using training-only cross-validation.

    Args:
        X_train: Training feature matrix.
        y_train: Training target series.
        alphas: Candidate alpha values to evaluate.
        cv: Number of cross-validation folds.

    Returns:
        Tuple of (best_alpha, alpha_search_results).
    """
    candidates = alphas or RIDGE_ALPHA_CANDIDATES
    results: list[dict[str, float]] = []

    for alpha in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(FEATURE_COLUMNS, scale_features=True)),
                ("model", Ridge(alpha=alpha)),
            ]
        )
        cv_stats = run_cross_validation(pipeline, X_train, y_train, cv=cv)
        results.append(
            {
                "alpha": float(alpha),
                "cv_rmse_mean": cv_stats["rmse_mean"],
                "cv_rmse_std": cv_stats["rmse_std"],
                "cv_r2_mean": cv_stats["r2_mean"],
            }
        )

    best_entry = min(results, key=lambda item: item["cv_rmse_mean"])
    return float(best_entry["alpha"]), results


def train_and_evaluate(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    data_home: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full training, CV, evaluation, and artifact-saving pipeline.

    Args:
        model_path: Output path for the serialized best sklearn Pipeline.
        metadata_path: Output path for JSON metadata and metrics.
        figures_dir: Directory where evaluation charts will be saved.
        test_size: Fraction of dataset reserved for testing.
        random_state: Random seed for reproducible train/test split.
        cv_folds: Number of cross-validation folds on training data.
        data_home: Optional scikit-learn data cache directory.

    Returns:
        Metadata dictionary summarizing training, CV, and test results.
    """
    _, _, full_df = load_california_housing(data_home=data_home)
    data_quality = inspect_data_quality(full_df)
    X, y = separate_features_target(full_df, FEATURE_COLUMNS, TARGET_COLUMN)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    # Tune Ridge alpha strictly on training data
    best_alpha, ridge_alpha_search = select_best_ridge_alpha(
        X_train, y_train, cv=cv_folds
    )

    # Define candidate models using consistent preprocessing
    candidates: list[dict[str, Any]] = [
        {
            "model_name": "Linear Regression (Baseline - MedInc)",
            "features_used": ["MedInc"],
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(["MedInc"], scale_features=True)),
                    ("model", LinearRegression()),
                ]
            ),
            "config": {"estimator": "LinearRegression", "n_features": 1},
        },
        {
            "model_name": "Multiple Linear Regression",
            "features_used": list(FEATURE_COLUMNS),
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(FEATURE_COLUMNS, scale_features=True)),
                    ("model", LinearRegression()),
                ]
            ),
            "config": {"estimator": "LinearRegression", "n_features": len(FEATURE_COLUMNS)},
        },
        {
            "model_name": f"Ridge Regression (alpha={best_alpha:g})",
            "features_used": list(FEATURE_COLUMNS),
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(FEATURE_COLUMNS, scale_features=True)),
                    ("model", Ridge(alpha=best_alpha)),
                ]
            ),
            "config": {
                "estimator": "Ridge",
                "alpha": best_alpha,
                "n_features": len(FEATURE_COLUMNS),
            },
        },
    ]

    comparison_rows: list[dict[str, Any]] = []
    fitted_candidates: list[dict[str, Any]] = []

    for candidate in candidates:
        name = candidate["model_name"]
        feats = candidate["features_used"]
        pipeline = candidate["pipeline"]

        X_tr_sub = X_train[feats]
        X_te_sub = X_test[feats]

        # 5-fold CV on training data only
        cv_results = run_cross_validation(pipeline, X_tr_sub, y_train, cv=cv_folds)

        # Fit on full training split and evaluate on held-out test split
        pipeline.fit(X_tr_sub, y_train)
        y_test_pred = pipeline.predict(X_te_sub)
        test_metrics = compute_regression_metrics(y_test, y_test_pred)

        comparison_rows.append(
            {
                "model_name": name,
                "cv_rmse_mean": cv_results["rmse_mean"],
                "cv_rmse_std": cv_results["rmse_std"],
                "cv_r2_mean": cv_results["r2_mean"],
                "cv_r2_std": cv_results["r2_std"],
                "test_mae": test_metrics["mae"],
                "test_mse": test_metrics["mse"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
            }
        )
        fitted_candidates.append(
            {
                "model_name": name,
                "features_used": feats,
                "pipeline": pipeline,
                "config": candidate["config"],
                "cv_results": cv_results,
                "test_metrics": test_metrics,
                "y_test_pred": y_test_pred,
            }
        )

    # Select final model based on training-only CV RMSE (lowest is best)
    best_candidate = min(
        fitted_candidates,
        key=lambda item: item["cv_results"]["rmse_mean"],
    )

    best_pipeline = best_candidate["pipeline"]
    best_name = best_candidate["model_name"]
    best_features = best_candidate["features_used"]
    best_y_pred = best_candidate["y_test_pred"]

    # Extract standardized coefficients for interpretation
    coef_df = extract_linear_coefficients(best_pipeline, best_features)
    intercept = float(coef_df.attrs["intercept"])

    # Save model artifact
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    # Generate evaluation & insight visualizations
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = pd.DataFrame(comparison_rows)
    plot_actual_vs_predicted(
        y_test,
        best_y_pred,
        model_name=best_name,
        save_path=figures_dir / "actual_vs_predicted.png",
    )
    plot_residuals(
        y_test,
        best_y_pred,
        model_name=best_name,
        save_path=figures_dir / "residuals_analysis.png",
    )
    plot_feature_coefficients(
        coef_df,
        model_name=best_name,
        save_path=figures_dir / "feature_coefficients.png",
    )
    plot_model_comparison(
        comparison_df,
        save_path=figures_dir / "model_comparison.png",
    )

    # Persist machine-readable metadata
    residuals = np.asarray(y_test, dtype=float) - np.asarray(best_y_pred, dtype=float)
    metadata: dict[str, Any] = {
        "project_name": "HomeValue AI",
        "model_name": best_name,
        "dataset_name": "California Housing (sklearn.datasets.fetch_california_housing)",
        "dataset_rows": int(full_df.shape[0]),
        "dataset_columns": int(full_df.shape[1]),
        "data_quality": data_quality,
        "feature_names": list(best_features),
        "all_dataset_features": list(FEATURE_COLUMNS),
        "target_name": TARGET_COLUMN,
        "target_unit": "$100,000 USD",
        "target_unit_dollars": TARGET_UNIT_DOLLARS,
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "split_config": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": float(test_size),
            "random_state": int(random_state),
        },
        "selection_criterion": "Lowest 5-fold cross-validation RMSE on training data only",
        "model_config": best_candidate["config"],
        "cross_validation": best_candidate["cv_results"],
        "test_metrics": best_candidate["test_metrics"],
        "residual_summary": {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "median": float(np.median(residuals)),
            "min": float(np.min(residuals)),
            "max": float(np.max(residuals)),
        },
        "ridge_alpha_search": ridge_alpha_search,
        "model_comparison": comparison_rows,
        "intercept": intercept,
        "coefficients": coef_df.to_dict(orient="records"),
    }

    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main() -> None:
    """CLI entrypoint for training and evaluating HomeValue AI models."""
    print("Training HomeValue AI models on California Housing dataset...")
    metadata = train_and_evaluate()

    print(f"\nSelected Model: {metadata['model_name']}")
    print(f"Selection Criterion: {metadata['selection_criterion']}")
    print(
        f"5-Fold CV RMSE: {metadata['cross_validation']['rmse_mean']:.4f} "
        f"(+/- {metadata['cross_validation']['rmse_std']:.4f})"
    )
    metrics = metadata["test_metrics"]
    print(
        "Held-out Test Metrics -> "
        f"MAE: {metrics['mae']:.4f} | "
        f"MSE: {metrics['mse']:.4f} | "
        f"RMSE: {metrics['rmse']:.4f} | "
        f"R2: {metrics['r2']:.4f}"
    )
    print(f"\nSaved pipeline to: {DEFAULT_MODEL_PATH}")
    print(f"Saved metadata to: {DEFAULT_METADATA_PATH}")
    print(f"Saved charts to:   {DEFAULT_FIGURES_DIR}")


if __name__ == "__main__":
    main()
