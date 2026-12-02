"""Model loading and inference utilities for HomeValue AI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, TARGET_UNIT_DOLLARS
from src.preprocessing import validate_and_format_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output in both target units and USD."""

    predicted_value_units: float
    predicted_price_usd: float
    model_name: str
    input_features: dict[str, float]


def load_trained_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the saved scikit-learn Pipeline from disk using Joblib.

    Args:
        model_path: Path to the serialized .joblib pipeline.

    Returns:
        Loaded scikit-learn Pipeline.

    Raises:
        FileNotFoundError: If the model artifact does not exist.
        RuntimeError: If the model file is corrupted or unreadable.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Run `python -m src.train` from the project root to train and save the model."
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load trained model from '{path}'. The file may be corrupted. "
            "Re-run `python -m src.train` to regenerate it."
        ) from exc


def load_model_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    """Load model evaluation and configuration metadata from JSON.

    Args:
        metadata_path: Path to model_metadata.json.

    Returns:
        Parsed metadata dictionary.

    Raises:
        FileNotFoundError: If metadata file does not exist.
        RuntimeError: If JSON is invalid or unreadable.
    """
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata file not found at '{path}'. "
            "Run `python -m src.train` from the project root to generate it."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse model metadata at '{path}'. Re-run `python -m src.train`."
        ) from exc


def predict_house_price(
    inputs: Mapping[str, Any] | pd.DataFrame,
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    enforce_bounds: bool = True,
) -> PredictionResult:
    """Validate inputs, run the saved pipeline, and return USD prediction.

    Args:
        inputs: Mapping of the 8 housing features or a single-row DataFrame.
        model: Optional pre-loaded scikit-learn Pipeline.
        metadata: Optional pre-loaded metadata dictionary.
        model_path: Fallback path if `model` is not provided.
        metadata_path: Fallback path if `metadata` is not provided.
        enforce_bounds: Whether to enforce domain validation ranges.

    Returns:
        PredictionResult with target units ($100k) and USD value.
    """
    loaded_model = model if model is not None else load_trained_model(model_path)
    loaded_meta = metadata if metadata is not None else load_model_metadata(metadata_path)

    expected_features = loaded_meta.get("feature_names", FEATURE_COLUMNS)
    formatted_df = validate_and_format_input(
        inputs,
        feature_columns=expected_features,
        enforce_bounds=enforce_bounds,
    )

    if len(formatted_df) != 1:
        raise ValueError("predict_house_price expects a single property record.")

    raw_pred = loaded_model.predict(formatted_df)
    pred_units = float(raw_pred[0])

    if not np.isfinite(pred_units):
        raise RuntimeError("Model produced a non-finite prediction.")

    unit_dollars = int(loaded_meta.get("target_unit_dollars", TARGET_UNIT_DOLLARS))
    pred_usd = pred_units * unit_dollars

    return PredictionResult(
        predicted_value_units=pred_units,
        predicted_price_usd=pred_usd,
        model_name=str(loaded_meta.get("model_name", "Trained Regression Model")),
        input_features={col: float(formatted_df[col].iloc[0]) for col in expected_features},
    )
