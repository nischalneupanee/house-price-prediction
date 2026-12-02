"""HomeValue AI — Interactive House Price Prediction & Analytics Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    TARGET_COLUMN,
    TARGET_EXPLANATION,
    get_feature_bounds,
    load_california_housing,
    summarize_dataset,
)
from src.predict import (
    load_model_metadata,
    load_trained_model,
    predict_house_price,
)
from src.preprocessing import INPUT_VALIDATION_RULES
from src.visualization import (
    plot_correlation_heatmap,
    plot_feature_distribution,
    plot_feature_vs_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "docs" / "generated"

PAGES = [
    "Overview",
    "House Price Prediction",
    "Model Performance",
    "Data Explorer",
    "Feature Insights",
    "About the Project",
]


st.set_page_config(
    page_title="HomeValue AI — House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply subtle, clean styling for cards and typography."""
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1.5rem 1.75rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
            color: #f8fafc;
            margin-bottom: 1.25rem;
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2.0rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            font-size: 1.05rem;
            color: #cbd5e1;
        }
        .prediction-card {
            padding: 1.5rem;
            border-radius: 12px;
            background-color: #f0f7ff;
            border: 1px solid #bfdbfe;
            margin: 1rem 0;
        }
        .prediction-price {
            font-size: 2.3rem;
            font-weight: 700;
            color: #1e40af;
            margin: 0.25rem 0;
        }
        .section-note {
            font-size: 0.92rem;
            color: #475569;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model() -> Any:
    """Load the serialized scikit-learn pipeline once per session."""
    return load_trained_model()


@st.cache_data(show_spinner=False)
def get_cached_metadata() -> dict[str, Any]:
    """Load model metadata JSON once."""
    return load_model_metadata()


@st.cache_data(show_spinner="Loading California Housing dataset...")
def get_cached_dataset() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load and cache the California Housing dataset for exploration."""
    return load_california_housing()


def _navigate_to(page_name: str) -> None:
    """Callback to switch the active navigation page."""
    st.session_state["active_page"] = page_name


def render_overview(metadata: dict[str, Any], full_df: pd.DataFrame) -> None:
    """Render Page 1: Overview."""
    st.markdown(
        """
        <div class="hero-box">
            <h1>HomeValue AI</h1>
            <p>Understand the market. Estimate the value.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "**HomeValue AI** is an end-to-end classical machine learning application that estimates "
        "median area-level house values across California census block groups using socio-economic "
        "and geographic indicators."
    )

    metrics = metadata["test_metrics"]
    cv = metadata["cross_validation"]
    split = metadata["split_config"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Model", metadata["model_name"])
    col2.metric("Test R² Score", f"{metrics['r2']:.4f}")
    col3.metric(
        "Test RMSE",
        f"${metrics['rmse'] * metadata['target_unit_dollars']:,.0f}",
        help=f"RMSE in target units: {metrics['rmse']:.4f} ($100,000s)",
    )
    col4.metric(
        "Dataset Records",
        f"{metadata['dataset_rows']:,}",
        help=f"{split['train_rows']:,} train / {split['test_rows']:,} test",
    )

    st.divider()

    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("What This System Does")
        st.markdown(
            """
            1. **Loads & Validates Real Data:** Uses the official California Housing dataset
               (`20,640` census block groups, `8` numerical features, `0` missing values).
            2. **Consistent Preprocessing:** Applies median imputation and feature scaling
               (`StandardScaler`) inside a scikit-learn `Pipeline` fitted strictly on training data.
            3. **Trains & Compares Classical Models:** Evaluates Simple Linear Regression (baseline),
               Multiple Linear Regression, and cross-validated Ridge Regression.
            4. **Delivers Transparent Estimates:** Converts model output into US Dollars and
               explains which features drive the estimate.
            """
        )
        st.button(
            "Go to House Price Prediction →",
            type="primary",
            on_click=_navigate_to,
            args=("House Price Prediction",),
        )

    with right:
        st.subheader("Dataset & Training Snapshot")
        median_usd = float(full_df[TARGET_COLUMN].median()) * metadata["target_unit_dollars"]
        mean_usd = float(full_df[TARGET_COLUMN].mean()) * metadata["target_unit_dollars"]
        snapshot_df = pd.DataFrame(
            [
                {"Metric": "Dataset", "Value": "California Housing (1990 Census)"},
                {"Metric": "Observations", "Value": f"{metadata['dataset_rows']:,}"},
                {"Metric": "Input Features", "Value": f"{len(metadata['feature_names'])}"},
                {"Metric": "Train / Test Split", "Value": f"{split['train_rows']:,} / {split['test_rows']:,} (80/20)"},
                {"Metric": "5-Fold CV RMSE", "Value": f"{cv['rmse_mean']:.4f} ± {cv['rmse_std']:.4f}"},
                {"Metric": "Median Block Value", "Value": f"${median_usd:,.0f}"},
                {"Metric": "Mean Block Value", "Value": f"${mean_usd:,.0f}"},
            ]
        )
        st.dataframe(snapshot_df, hide_index=True, use_container_width=True)


def render_prediction(
    model: Any,
    metadata: dict[str, Any],
    features_df: pd.DataFrame,
) -> None:
    """Render Page 2: House Price Prediction."""
    st.header("House Price Prediction")
    st.info(
        "**Important Context:** The California Housing dataset uses **census block-group** "
        "(area-level) features rather than individual home attributes. Predictions represent "
        "estimated **median area-level house values** and are not verified individual property appraisals."
    )

    bounds = get_feature_bounds(features_df)

    with st.form("prediction_form"):
        st.subheader("Enter Area & Property Characteristics")
        c1, c2 = st.columns(2)

        inputs: dict[str, float] = {}
        left_cols = FEATURE_COLUMNS[:4]
        right_cols = FEATURE_COLUMNS[4:]

        for col_name in left_cols:
            low, high = INPUT_VALIDATION_RULES[col_name]
            default_val = round(bounds[col_name]["median"], 2)
            with c1:
                inputs[col_name] = st.number_input(
                    f"{col_name}",
                    min_value=float(low),
                    max_value=float(high),
                    value=float(default_val),
                    step=0.1 if col_name != "HouseAge" else 1.0,
                    help=FEATURE_DESCRIPTIONS[col_name],
                )
                st.caption(FEATURE_DESCRIPTIONS[col_name])

        for col_name in right_cols:
            low, high = INPUT_VALIDATION_RULES[col_name]
            default_val = round(bounds[col_name]["median"], 2)
            with c2:
                step = 10.0 if col_name == "Population" else 0.05
                inputs[col_name] = st.number_input(
                    f"{col_name}",
                    min_value=float(low),
                    max_value=float(high),
                    value=float(default_val),
                    step=step,
                    help=FEATURE_DESCRIPTIONS[col_name],
                )
                st.caption(FEATURE_DESCRIPTIONS[col_name])

        submitted = st.form_submit_button("Estimate House Price", type="primary")

    if submitted:
        try:
            result = predict_house_price(
                inputs=inputs,
                model=model,
                metadata=metadata,
                enforce_bounds=True,
            )
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
            return
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="font-size: 0.95rem; color: #334155; font-weight: 600;">
                    ESTIMATED MEDIAN AREA HOUSE VALUE
                </div>
                <div class="prediction-price">${result.predicted_price_usd:,.0f}</div>
                <div style="font-size: 0.92rem; color: #475569;">
                    Target scale: <strong>{result.predicted_value_units:.4f}</strong> ($100,000 units)
                    &nbsp;|&nbsp; Model: <strong>{result.model_name}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Brief explanation grounded in input vs dataset median
        med_inc_diff = inputs["MedInc"] - bounds["MedInc"]["median"]
        income_note = (
            "above" if med_inc_diff >= 0 else "below"
        )
        st.subheader("Prediction Summary & Context")
        st.write(
            f"The entered median income (`MedInc = {inputs['MedInc']:.2f}`, i.e., "
            f"approx. ${inputs['MedInc'] * 10_000:,.0f}/year) is **{abs(med_inc_diff):.2f}** units "
            f"**{income_note}** the dataset median (`{bounds['MedInc']['median']:.2f}`). "
            f"Combined with geographic coordinates (`Latitude={inputs['Latitude']:.2f}`, "
            f"`Longitude={inputs['Longitude']:.2f}`) and housing density metrics, "
            f"the {result.model_name} pipeline produced this estimate."
        )

        summary_df = pd.DataFrame(
            [
                {"Feature": k, "Entered Value": v, "Dataset Median": round(bounds[k]["median"], 2)}
                for k, v in result.input_features.items()
            ]
        )
        st.dataframe(summary_df, hide_index=True, use_container_width=True)

        st.caption(
            "Disclaimer: This estimate is generated by a classical linear regression model trained on "
            "1990 California census data (where values were capped at $500,001). It is intended for "
            "educational and analytical purposes only, not real estate valuation or financial advice."
        )


def render_model_performance(metadata: dict[str, Any]) -> None:
    """Render Page 3: Model Performance."""
    st.header("Model Performance & Evaluation")

    metrics = metadata["test_metrics"]
    cv = metadata["cross_validation"]
    unit_dollars = metadata["target_unit_dollars"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test MAE", f"{metrics['mae']:.4f}", f"~${metrics['mae'] * unit_dollars:,.0f}")
    c2.metric("Test MSE", f"{metrics['mse']:.4f}")
    c3.metric("Test RMSE", f"{metrics['rmse']:.4f}", f"~${metrics['rmse'] * unit_dollars:,.0f}")
    c4.metric("Test R²", f"{metrics['r2']:.4f}")
    c5.metric("5-Fold CV RMSE", f"{cv['rmse_mean']:.4f}", f"± {cv['rmse_std']:.4f}")

    with st.expander("What Do These Metrics Mean? (Beginner Guide)", expanded=False):
        st.markdown(
            f"""
            - **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual
              values. Lower is better. Here, `{metrics['mae']:.4f}` means predictions are off by
              ~${metrics['mae'] * unit_dollars:,.0f} on average.
            - **MSE (Mean Squared Error):** Average of squared errors; penalizes large errors more heavily.
            - **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in the same units as
              the target ($100,000s). Easier to interpret than MSE.
            - **R² Score (Coefficient of Determination):** Proportion of variance in house values
              explained by the model (1.0 is perfect; 0.0 is predicting the mean).
            - **5-Fold Cross-Validation:** Splits the training data into 5 parts, trains on 4 and
              validates on 1 five times, and averages the score to measure stability without touching the test set.
            """
        )

    st.subheader("Model Comparison (Training CV & Held-Out Test Set)")
    comp_df = pd.DataFrame(metadata["model_comparison"])
    display_comp = comp_df.rename(
        columns={
            "model_name": "Model",
            "cv_rmse_mean": "CV RMSE (Mean)",
            "cv_rmse_std": "CV RMSE (Std)",
            "cv_r2_mean": "CV R² (Mean)",
            "test_mae": "Test MAE",
            "test_mse": "Test MSE",
            "test_rmse": "Test RMSE",
            "test_r2": "Test R²",
        }
    )
    st.dataframe(
        display_comp.style.format(
            {
                "CV RMSE (Mean)": "{:.4f}",
                "CV RMSE (Std)": "{:.4f}",
                "CV R² (Mean)": "{:.4f}",
                "Test MAE": "{:.4f}",
                "Test MSE": "{:.4f}",
                "Test RMSE": "{:.4f}",
                "Test R²": "{:.4f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    comp_img = FIGURES_DIR / "model_comparison.png"
    if comp_img.exists():
        st.image(str(comp_img), use_container_width=True)

    st.subheader("Actual vs. Predicted & Residual Diagnostics")
    col_a, col_b = st.columns(2)
    avp_img = FIGURES_DIR / "actual_vs_predicted.png"
    res_img = FIGURES_DIR / "residuals_analysis.png"

    with col_a:
        if avp_img.exists():
            st.image(str(avp_img), caption="Actual vs. Predicted Median House Value", use_container_width=True)
    with col_b:
        if res_img.exists():
            st.image(str(res_img), caption="Residual Distribution & Residuals vs. Predicted", use_container_width=True)


def render_data_explorer(full_df: pd.DataFrame) -> None:
    """Render Page 4: Data Explorer."""
    st.header("Data Explorer")
    summary = summarize_dataset(full_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{summary.n_rows:,}")
    c2.metric("Columns", f"{summary.n_columns}")
    c3.metric("Missing Values", f"{sum(summary.missing_values.values())}")
    c4.metric("Duplicate Rows", f"{summary.duplicate_rows}")

    st.caption(TARGET_EXPLANATION)

    st.subheader("Dataset Preview")
    n_preview = st.slider("Number of rows to preview", min_value=5, max_value=50, value=10)
    st.dataframe(full_df.head(n_preview), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(summary.descriptive_stats.round(3), use_container_width=True)

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Feature & Target Distributions")
        dist_col = st.selectbox(
            "Select column for distribution",
            options=FEATURE_COLUMNS + [TARGET_COLUMN],
            index=len(FEATURE_COLUMNS),
        )
        fig_dist = plot_feature_distribution(full_df, dist_col)
        st.pyplot(fig_dist)

    with col_right:
        st.subheader("Feature vs. Target Relationship")
        rel_col = st.selectbox(
            "Select feature to compare against MedHouseVal",
            options=FEATURE_COLUMNS,
            index=0,
        )
        fig_rel = plot_feature_vs_target(full_df, rel_col, TARGET_COLUMN)
        st.pyplot(fig_rel)

    st.subheader("Correlation Heatmap")
    fig_corr = plot_correlation_heatmap(full_df)
    st.pyplot(fig_corr)


def render_feature_insights(metadata: dict[str, Any]) -> None:
    """Render Page 5: Feature Insights."""
    st.header("Feature Insights & Model Interpretation")

    coef_df = pd.DataFrame(metadata["coefficients"])
    st.write(
        f"The selected model (**{metadata['model_name']}**) was trained on standardized features "
        f"(`StandardScaler`), so each coefficient represents the expected change in `MedHouseVal` "
        f"(in $100,000 units) for a **1 standard deviation increase** in that feature, holding all "
        f"other features constant. Model intercept: `{metadata['intercept']:.4f}`."
    )

    col_chart, col_table = st.columns([1.2, 1.0])
    with col_chart:
        coef_img = FIGURES_DIR / "feature_coefficients.png"
        if coef_img.exists():
            st.image(str(coef_img), use_container_width=True)

    with col_table:
        st.subheader("Standardized Coefficients")
        display_df = coef_df[["feature", "coefficient", "direction"]].rename(
            columns={
                "feature": "Feature",
                "coefficient": "Coefficient",
                "direction": "Effect Direction",
            }
        )
        st.dataframe(
            display_df.style.format({"Coefficient": "{:+.4f}"}),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Interpreting Positive & Negative Coefficients")
    st.markdown(
        """
        - **Positive Coefficients (`MedInc`, `AveBedrms`, `HouseAge`):** Higher values are associated
          with higher predicted house values when other features are held constant. Median income
          (`MedInc`) is the strongest positive socio-economic driver.
        - **Negative Coefficients (`Latitude`, `Longitude`, `AveRooms`, `AveOccup`, `Population`):**
          Higher values are associated with lower predicted values when other features are held constant.
          For example, moving further north (`Latitude` increases) or inland/east (`Longitude` becomes
          less negative) generally corresponds to lower prices in California outside coastal hubs.
        - **Why Feature Scaling Matters:** Without `StandardScaler`, raw coefficients would reflect
          feature units (e.g., Population in thousands vs. MedInc in tens of thousands) rather than
          relative standardized influence.
        """
    )

    st.warning(
        "**Causation Disclaimer:** Linear regression coefficients and correlations measure statistical "
        "associations in historical data—they do **not** establish cause-and-effect relationships."
    )


def render_about(metadata: dict[str, Any]) -> None:
    """Render Page 6: About the Project."""
    st.header("About HomeValue AI")
    st.markdown(
        f"""
        ### Project Objective
        **HomeValue AI** demonstrates a complete, disciplined classical machine learning workflow—from
        data inspection and exploratory analysis to cross-validated model selection, evaluation,
        interpretation, and deployment in an interactive web dashboard.

        ### Dataset
        - **Name:** {metadata['dataset_name']}
        - **Size:** {metadata['dataset_rows']:,} census block groups, {len(metadata['all_dataset_features'])} features
        - **Target:** `MedHouseVal` (median house value in units of $100,000 USD)

        ### Machine Learning Algorithms
        - **Linear Regression (Baseline):** Single-feature baseline using `MedInc`.
        - **Multiple Linear Regression:** `LinearRegression` fitted on all 8 standardized features
          *(note: Multiple Linear Regression is the same `LinearRegression` estimator with multiple predictors)*.
        - **Ridge Regression:** Linear regression with L2 regularization (`alpha` tuned via 5-fold
          cross-validation on training data only).

        ### Technology Stack
        - **Language:** Python 3.10+
        - **Data & ML:** NumPy, Pandas, Scikit-learn, Joblib
        - **Visualization & UI:** Matplotlib, Seaborn, Streamlit
        - **Testing:** Pytest

        ### Limitations & Future Improvements
        - **1990 Census Data:** Historical values do not reflect current California real estate prices.
        - **Target Capping:** Values at or above $500,001 are capped in the original dataset.
        - **Linear Assumptions:** Global linear models cannot capture complex non-linear coastal
          neighborhood effects as well as tree-based ensembles (e.g., Random Forest or Gradient Boosting),
          which are natural next steps for comparison.
        """
    )


def main() -> None:
    """Main Streamlit application entrypoint."""
    _inject_custom_css()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    with st.sidebar:
        st.title("🏠 HomeValue AI")
        st.caption("Understand the market. Estimate the value.")
        st.divider()
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="active_page",
        )
        st.divider()
        st.caption("Classical ML Portfolio Project • California Housing")

    # Load model and metadata gracefully
    try:
        model = get_cached_model()
        metadata = get_cached_metadata()
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(f"Model artifact error: {exc}")
        st.code("python -m src.train", language="bash")
        st.stop()

    try:
        _, _, full_df = get_cached_dataset()
        features_df = full_df[FEATURE_COLUMNS]
    except RuntimeError as exc:
        st.error(f"Dataset loading error: {exc}")
        st.stop()

    if selected_page == "Overview":
        render_overview(metadata, full_df)
    elif selected_page == "House Price Prediction":
        render_prediction(model, metadata, features_df)
    elif selected_page == "Model Performance":
        render_model_performance(metadata)
    elif selected_page == "Data Explorer":
        render_data_explorer(full_df)
    elif selected_page == "Feature Insights":
        render_feature_insights(metadata)
    elif selected_page == "About the Project":
        render_about(metadata)


if __name__ == "__main__":
    main()
