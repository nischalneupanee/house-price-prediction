"""Tests for inference predictions and Streamlit application startup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.predict import load_model_metadata, load_trained_model, predict_house_price


SAMPLE_PROPERTY = {
    "MedInc": 4.2,
    "HouseAge": 25.0,
    "AveRooms": 5.5,
    "AveBedrms": 1.1,
    "Population": 1200.0,
    "AveOccup": 2.9,
    "Latitude": 34.05,
    "Longitude": -118.25,
}


def test_predict_house_price_returns_finite_usd() -> None:
    model = load_trained_model()
    metadata = load_model_metadata()
    result = predict_house_price(SAMPLE_PROPERTY, model=model, metadata=metadata)

    assert np.isfinite(result.predicted_value_units)
    assert np.isfinite(result.predicted_price_usd)
    assert result.predicted_price_usd > 0.0
    assert np.isclose(
        result.predicted_price_usd,
        result.predicted_value_units * metadata["target_unit_dollars"],
    )
    assert list(result.input_features.keys()) == metadata["feature_names"]


def test_predict_house_price_rejects_missing_and_invalid_inputs() -> None:
    model = load_trained_model()
    metadata = load_model_metadata()

    with pytest.raises(ValueError, match="Missing required feature"):
        predict_house_price({"MedInc": 4.0}, model=model, metadata=metadata)

    bad_coords = dict(SAMPLE_PROPERTY, Latitude=0.0)
    with pytest.raises(ValueError, match="outside the expected range"):
        predict_house_price(bad_coords, model=model, metadata=metadata)


def test_streamlit_app_starts_and_renders_overview() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_streamlit_app_prediction_flow() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("House Price Prediction").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("ESTIMATED MEDIAN AREA HOUSE VALUE" in md.value for md in at.markdown)
