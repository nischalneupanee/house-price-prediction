# HomeValue AI — House Price Prediction System

> **Understand the market. Estimate the value.**

An end-to-end classical machine learning portfolio project that predicts median area-level California house values using **Linear Regression**, **Multiple Linear Regression**, and **Ridge Regression**, deployed through an interactive **Streamlit** analytics dashboard.

---

## 1. Project Overview
**HomeValue AI** demonstrates the complete supervised regression lifecycle from raw data inspection and exploratory data analysis (EDA) to leak-free preprocessing, cross-validated model selection, held-out test evaluation, model interpretation, and web deployment.

## 2. Problem Statement
Understanding how neighborhood socio-economic indicators (such as median income), housing characteristics (house age, rooms, bedrooms), and geographic coordinates relate to residential property values is a foundational regression problem in real estate analytics.

## 3. Project Objectives
- Load and validate the genuine **California Housing** dataset (`20,640` records, `8` features).
- Perform thorough exploratory data analysis in a reproducible Jupyter notebook.
- Build a leak-free `scikit-learn` `Pipeline` (`SimpleImputer` + `StandardScaler` + Regressor).
- Compare **Simple Linear Regression** (baseline), **Multiple Linear Regression**, and **Ridge Regression** using 5-fold cross-validation on training data only.
- Evaluate the selected model on a held-out 20% test set using **MAE**, **MSE**, **RMSE**, and **R²**.
- Deploy the saved model in a 6-page **Streamlit** application without retraining on launch.

## 4. Application Screenshots
> Screenshots are not included yet. See [screenshots/README.md](screenshots/README.md) for instructions on capturing screenshots of the running Streamlit dashboard (`Overview`, `House Price Prediction`, `Model Performance`, `Data Explorer`, and `Feature Insights`).

## 5. Main Features
- **Interactive Price Estimator:** Validated 8-feature form that predicts median area house value in US Dollars (`$`) with contextual explanation and disclaimers.
- **Model Performance Dashboard:** Displays real MAE, MSE, RMSE, R², 5-fold CV results, model comparison table, Actual vs. Predicted plot, and Residual diagnostics.
- **Data Explorer:** Interactive dataset preview, summary statistics, feature/target distributions, scatter comparisons, and correlation heatmap.
- **Feature Insights:** Standardized regression coefficients chart with plain-English positive/negative influence explanations and causation caveats.
- **Automated Test Suite:** 17 Pytest tests covering data loading, preprocessing, validation, training, serialization, fresh-process loading, prediction, and Streamlit app startup.

## 6. Dataset Information and Source
- **Source:** Official California Housing dataset via `sklearn.datasets.fetch_california_housing(as_frame=True)`.
- **Original Paper:** Pace, R. Kelley and Ronald Barry (1997), *"Sparse Spatial Autoregressions"*, Statistics and Probability Letters, 33, 291–297.
- **Basis:** 1990 California Census (each row represents a census block group).
- **Dimensions:** `20,640` rows × `9` columns (`8` features + `1` target), `0` missing values, `0` duplicate rows.

## 7. Dataset Features and Target Explanation

| Feature / Target | Description | Unit |
|---|---|---|
| `MedInc` | Median income in block group | Tens of thousands of USD (`$10,000s`) |
| `HouseAge` | Median house age in block group | Years |
| `AveRooms` | Average number of rooms per household | Rooms |
| `AveBedrms` | Average number of bedrooms per household | Bedrooms |
| `Population` | Block group population | People |
| `AveOccup` | Average number of household members | People per household |
| `Latitude` | Block group latitude | Degrees north |
| `Longitude` | Block group longitude | Degrees west |
| **`MedHouseVal`** *(Target)* | Median house value for California districts | Hundreds of thousands of USD (`$100,000s`) |

For example, a predicted `MedHouseVal` of `3.50` corresponds to **`$350,000`**.

## 8. Machine Learning Concepts Demonstrated
- Supervised regression learning & baseline modeling
- Simple vs. Multiple Linear Regression (and why both use `LinearRegression` in `scikit-learn`)
- L2 regularization with Ridge Regression
- Leak-free preprocessing (`ColumnTransformer` + `Pipeline`)
- 80/20 train/test splitting (`random_state=42`)
- 5-fold cross-validation (`cross_val_score`) for hyperparameter tuning and model selection
- Regression metrics (MAE, MSE, RMSE, R²) and residual diagnostics
- Standardized coefficient interpretation vs. causation

## 9. Technology Stack
- **Python:** 3.10+ (built and verified on Python 3.12.3)
- **Data & ML:** `numpy`, `pandas`, `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Web App:** `streamlit`
- **Testing:** `pytest`

## 10. System Architecture
1. `src/data_loader.py` loads and caches the California Housing dataset and computes dataset summaries.
2. `src/preprocessing.py` performs data quality checks, builds the `ColumnTransformer` (`SimpleImputer` + `StandardScaler`), and validates inference inputs.
3. `src/train.py` splits the data (80/20), tunes Ridge `alpha` via 5-fold CV on `X_train`, compares all 3 models, selects the winner by lowest CV RMSE, evaluates on `X_test`, and saves `models/best_model.joblib`, `models/model_metadata.json`, and charts in `docs/generated/`.
4. `src/predict.py` loads the saved pipeline and metadata, validates inputs, and converts predictions to USD.
5. `app.py` serves the 6-page interactive Streamlit dashboard.

## 11. Project Folder Structure

```text
house-price-prediction/
├── app.py                              # 6-page Streamlit web application
├── pytest.ini                          # Pytest configuration
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git exclusions
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Dataset loading, caching, and summaries
│   ├── preprocessing.py                # Quality checks, pipelines, input validation
│   ├── evaluate.py                     # Metrics, CV, coefficient extraction
│   ├── visualization.py                # Reusable Matplotlib/Seaborn charts
│   ├── train.py                        # Training, CV selection, artifact saving
│   └── predict.py                      # Model loading & USD prediction
├── models/
│   ├── .gitkeep
│   ├── best_model.joblib               # Trained scikit-learn Pipeline
│   └── model_metadata.json             # Genuine CV & test metrics metadata
├── data/
│   └── README.md                       # Dataset documentation
├── notebooks/
│   └── exploratory_data_analysis.ipynb # Full 10-section EDA notebook
├── docs/
│   ├── PROJECT_OVERVIEW.md             # Architecture & user journey
│   ├── TECHNICAL_EXPLANATION.md        # Beginner-friendly ML guide
│   ├── MODEL_EVALUATION.md             # Detailed evaluation report
│   └── generated/                      # Evaluation & insight PNG charts
├── screenshots/
│   └── README.md                       # Screenshot capture guide
└── tests/
    ├── test_preprocessing.py           # Data & validation tests
    ├── test_model.py                   # Training, metrics, fresh-load tests
    └── test_prediction.py              # Prediction & Streamlit AppTest tests
```

## 12. Installation Requirements
- Python **3.10 or higher**
- `pip` and `venv`
- Internet access on first dataset download (cached locally afterwards)

## 13. Virtual Environment Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate on macOS / Linux
source .venv/bin/activate

# Activate on Windows
.venv\Scripts\activate
```

## 14. Dependency Installation

```bash
pip install -r requirements.txt
```

## 15. Dataset Loading Instructions
The dataset is automatically downloaded and cached in `data/scikit_learn_data/` (excluded from Git via `.gitignore`) the first time `src/data_loader.py` or `python -m src.train` runs.

## 16. Model Training Instructions
Run the training pipeline from the repository root:

```bash
python -m src.train
```

This trains all candidate models, runs 5-fold cross-validation, evaluates on the held-out test set, and updates `models/best_model.joblib`, `models/model_metadata.json`, and `docs/generated/*.png`.

## 17. How to Launch the Application

```bash
streamlit run app.py
```

## 18. How to Run Tests

```bash
pytest -v
```

## 19. How Prediction Works
1. User enters the 8 census block-group features in the Streamlit form.
2. `validate_and_format_input()` verifies numeric types, finiteness, domain bounds, and exact column ordering.
3. The saved `best_model.joblib` `Pipeline` applies the training-fitted `SimpleImputer` and `StandardScaler`, then computes `MedHouseVal`.
4. `predict_house_price()` multiplies the prediction by `$100,000` to display the estimated median area house value in USD.

## 20. Model Evaluation Methodology
- **Train/Test Split:** `16,512` training rows (80%) / `4,128` test rows (20%), `random_state=42`.
- **Cross-Validation:** 5-fold `cross_val_score` on training data only (`neg_root_mean_squared_error` and `r2`).
- **Metrics:** MAE, MSE, RMSE (`sqrt(MSE)`), and R².

## 21. Actual Measured Model Results
Results from `python -m src.train` (saved in `models/model_metadata.json`):

- **Selected Model:** `Multiple Linear Regression`
- **5-Fold CV RMSE:** `0.7205 ± 0.0103`
- **5-Fold CV R²:** `0.6115 ± 0.0065`
- **Held-Out Test MAE:** `0.5332` (`~$53,320`)
- **Held-Out Test MSE:** `0.5559`
- **Held-Out Test RMSE:** `0.7456` (`~$74,558`)
- **Held-Out Test R²:** `0.5758`

## 22. Model Comparison

| Model | 5-Fold CV RMSE | 5-Fold CV R² | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression (Baseline - `MedInc`) | `0.8362 ± 0.0081` | `0.4767` | `0.6299` | `0.7091` | `0.8421` | `0.4589` |
| **Multiple Linear Regression** *(Selected)* | **`0.7205 ± 0.0103`** | **`0.6115`** | `0.5332` | `0.5559` | `0.7456` | `0.5758` |
| Ridge Regression (`alpha=0.01`) | `0.7205 ± 0.0103` | `0.6115` | `0.5332` | `0.5559` | `0.7456` | `0.5758` |

## 23. Feature Interpretation
Because all features are standardized before fitting, coefficients reflect the change in `MedHouseVal` (`$100,000s`) per 1 standard deviation increase in each feature (holding others constant):
- **Strongest Positive Driver:** `MedInc` (`+0.8544`) — higher district income strongly correlates with higher house values.
- **Geographic Drivers:** `Latitude` (`-0.8969`) and `Longitude` (`-0.8698`) capture broad north-south and east-west regional price gradients in California.
- **Note on Causation:** Coefficients measure statistical association, not causal impact.

## 24. Limitations
- **Historical Data (1990 Census):** Predictions reflect 1990 California housing patterns, not current market prices.
- **Target Capping:** `MedHouseVal` is capped at `5.00001` (`$500,001`) in ~4.81% of records.
- **Area-Level Granularity:** Features describe census block groups, not individual property conditions.
- **Linearity Assumption:** Global linear models cannot capture non-linear neighborhood micro-markets (`R² = 0.5758`).

## 25. Future Improvements
- Benchmark non-linear tree ensembles (Random Forest, Gradient Boosting / HistGradientBoosting) using the same CV framework.
- Add engineered spatial features (e.g., distance to major coastal cities) and compare CV RMSE.
- Add interactive map visualization on the Data Explorer page.

## 26. What I Learned
- How to structure a modular ML codebase (`src/`, `models/`, `tests/`, `docs/`) instead of keeping everything in one script or notebook.
- Why preprocessing (`StandardScaler`, `SimpleImputer`) must live inside a `Pipeline` to prevent data leakage and guarantee identical training/inference behavior.
- How to interpret regression metrics (MAE vs. RMSE vs. R²) and diagnose model limitations (target capping and outliers) from residual plots.

## 27. Author & Portfolio Information
Built as **Project 01/15 — HomeValue AI** for a classical Machine Learning & Data Science portfolio.
See [docs/TECHNICAL_EXPLANATION.md](docs/TECHNICAL_EXPLANATION.md) for a beginner-friendly walkthrough and [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md) for the full evaluation report.
