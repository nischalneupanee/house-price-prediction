"""Tests for model training, evaluation, serialization, and fresh-process loading."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from src.evaluate import compute_regression_metrics
from src.predict import load_model_metadata, load_trained_model
from src.train import train_and_evaluate


def test_compute_regression_metrics_rmse_equals_sqrt_mse() -> None:
    y_true = np.array([2.0, 3.0, 4.0])
    y_pred = np.array([2.5, 2.5, 4.5])
    metrics = compute_regression_metrics(y_true, y_pred)

    assert np.isclose(metrics["mae"], 0.5)
    assert np.isclose(metrics["mse"], 0.25)
    assert np.isclose(metrics["rmse"], np.sqrt(metrics["mse"]))
    assert metrics["r2"] > 0.0


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    model_path = tmp_path / "best_model.joblib"
    metadata_path = tmp_path / "model_metadata.json"
    figures_dir = tmp_path / "figures"

    metadata = train_and_evaluate(
        model_path=model_path,
        metadata_path=metadata_path,
        figures_dir=figures_dir,
    )

    assert model_path.exists()
    assert metadata_path.exists()
    assert (figures_dir / "actual_vs_predicted.png").exists()
    assert (figures_dir / "residuals_analysis.png").exists()
    assert (figures_dir / "feature_coefficients.png").exists()
    assert (figures_dir / "model_comparison.png").exists()

    assert metadata["split_config"]["train_rows"] == 16512
    assert metadata["split_config"]["test_rows"] == 4128
    assert len(metadata["model_comparison"]) == 3
    assert 0.0 < metadata["test_metrics"]["r2"] < 1.0
    assert np.isclose(
        metadata["test_metrics"]["rmse"],
        np.sqrt(metadata["test_metrics"]["mse"]),
    )

    loaded_model = load_trained_model(model_path)
    loaded_meta = load_model_metadata(metadata_path)
    assert loaded_meta["model_name"] == metadata["model_name"]
    assert hasattr(loaded_model, "predict")


def test_saved_model_loads_in_fresh_process() -> None:
    """Verify the committed/saved model artifact loads cleanly in an isolated process."""
    code = (
        "from src.predict import load_trained_model, load_model_metadata; "
        "m = load_trained_model(); meta = load_model_metadata(); "
        "assert hasattr(m, 'predict'); assert 'test_metrics' in meta"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh process load failed: {proc.stderr}"
