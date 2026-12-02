# Project Overview — HomeValue AI

## Problem
Estimating residential property values at a neighborhood or district level requires understanding how socio-economic factors (such as local median income), housing stock characteristics (age, average rooms, bedrooms), and geographic location (latitude and longitude) relate to market prices.

## Solution
**HomeValue AI** is an end-to-end classical machine learning system that predicts median house values for California census block groups using the official **California Housing dataset** (`20,640` records, `8` numerical features). It pairs a leak-free `scikit-learn` preprocessing and regression pipeline with an interactive **Streamlit** analytics dashboard.

## System Architecture

```text
California Housing Dataset (scikit-learn)
        │
        ▼
[src/data_loader.py] ──► Data Understanding & Caching
        │
        ▼
[src/preprocessing.py] ─► Quality Checks, Validation & ColumnTransformer (Imputer + StandardScaler)
        │
        ▼
[src/train.py] ─────────► 80/20 Split -> 5-Fold CV Model Selection -> Held-Out Test Evaluation
        │
        ├──► models/best_model.joblib (Saved Pipeline)
        ├──► models/model_metadata.json (Metrics, CV Scores, Coefficients)
        └──► docs/generated/*.png (Evaluation & Insight Charts)
                │
                ▼
        [src/predict.py] ──► Validated Inference & USD Conversion
                │
                ▼
        [app.py] ──────────► 6-Page Interactive Streamlit Dashboard
```

## Workflow
1. **Data Loading & Inspection:** Load `fetch_california_housing(as_frame=True)`, verify dimensions (`20,640 x 9`), confirm `0` missing values and `0` duplicates.
2. **Exploratory Data Analysis:** Inspect distributions, correlations (`MedInc` shows `r = 0.6881` with `MedHouseVal`), target capping at `$500,001`, and outliers in `notebooks/exploratory_data_analysis.ipynb`.
3. **Train/Test Split:** 80% training (`16,512` rows) and 20% held-out testing (`4,128` rows) with `random_state=42`.
4. **Model Training & Selection:** Compare Simple Linear Regression (`MedInc` baseline), Multiple Linear Regression (all 8 features), and Ridge Regression (alpha tuned via 5-fold CV on training data only).
5. **Evaluation & Visualization:** Compute MAE, MSE, RMSE, and R² on the held-out test set and generate diagnostic charts.
6. **Deployment:** Serve predictions and analytics in `app.py` without retraining on launch.

## Main Features
- **Overview Dashboard:** Project summary, key model metrics, and dataset snapshot.
- **House Price Prediction:** Validated 8-feature form that returns an estimated USD value with context and disclaimers.
- **Model Performance:** Metric cards, model comparison table, Actual vs. Predicted scatter plot, and Residual diagnostics.
- **Data Explorer:** Interactive dataset preview, summary statistics, feature distributions, scatter plots, and correlation heatmap.
- **Feature Insights:** Standardized regression coefficients and plain-English interpretation.
- **About the Project:** Accessible explanation of algorithms, limitations, and future improvements.

## Technology Stack
- **Language:** Python 3.12 (compatible with Python 3.10+)
- **Data & ML:** NumPy, Pandas, Scikit-learn, Joblib
- **Visualization & UI:** Matplotlib, Seaborn, Streamlit
- **Testing:** Pytest

## Expected User Journey
1. A visitor opens the **Overview** page to understand what HomeValue AI does and see its real test accuracy (`R² = 0.5758`, `RMSE = 0.7456`).
2. They click **Go to House Price Prediction →**, enter census block-group characteristics (or adjust the median defaults), and click **Estimate House Price**.
3. The app validates the inputs, runs the saved `best_model.joblib` pipeline, and displays the estimated median house value in US Dollars along with an explanation.
4. They explore **Model Performance**, **Data Explorer**, and **Feature Insights** to understand how the model behaves and where its limitations lie.
