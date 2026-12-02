# Model Evaluation Report — HomeValue AI

All metrics in this document were produced by executing `python -m src.train` on the genuine **California Housing** dataset (`20,640` rows, `8` features) and are recorded in `models/model_metadata.json`.

---

## 1. Train/Test & Cross-Validation Methodology
- **Train/Test Split:** 80% training (`16,512` rows) / 20% held-out testing (`4,128` rows) with `random_state=42`.
- **Leakage Prevention:** `SimpleImputer` and `StandardScaler` are fitted strictly inside each training fold during cross-validation and on `X_train` before final test evaluation.
- **Model Selection Rule:** Lowest 5-fold cross-validation RMSE on the **training set only**. The test set is never used for hyperparameter tuning or model selection.

---

## 2. Ridge Regularization Tuning (Training Set Only)

5-fold cross-validation results across candidate `alpha` values:

| `alpha` | 5-Fold CV RMSE (Mean) | 5-Fold CV RMSE (Std) | 5-Fold CV R² (Mean) |
|---:|---:|---:|---:|
| `0.01` | **0.720527** | 0.010285 | 0.611484 |
| `0.1` | 0.720527 | 0.010284 | 0.611484 |
| `1.0` | 0.720528 | 0.010280 | 0.611484 |
| `10.0` | 0.720540 | 0.010238 | 0.611471 |
| `50.0` | 0.720768 | 0.010066 | 0.611226 |
| `100.0` | 0.721377 | 0.009879 | 0.610570 |

Best Ridge `alpha`: **`0.01`**.

---

## 3. Model Comparison

| Model | CV RMSE (Mean ± Std) | CV R² (Mean) | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression (Baseline - `MedInc`) | `0.8362 ± 0.0081` | `0.4767` | `0.6299` | `0.7091` | `0.8421` | `0.4589` |
| **Multiple Linear Regression** *(Selected)* | **`0.7205 ± 0.0103`** | **`0.6115`** | `0.5332` | `0.5559` | `0.7456` | `0.5758` |
| Ridge Regression (`alpha=0.01`) | `0.7205 ± 0.0103` | `0.6115` | `0.5332` | `0.5559` | `0.7456` | `0.5758` |

![Model Comparison](generated/model_comparison.png)

---

## 4. Selected Model & Held-Out Test Performance
- **Selected Model:** `Multiple Linear Regression`
- **Why Selected:** Achieved the lowest 5-fold CV RMSE (`0.72052719`) on the training set. Because `16,512` samples with `8` standardized features already have low variance, L2 regularization (`alpha=0.01`) produces virtually identical results (`0.72052719` vs `0.72052719`).
- **Held-Out Test Metrics (4,128 samples):**
  - **MAE:** `0.5332` (~`$53,320`)
  - **MSE:** `0.5559`
  - **RMSE:** `0.7456` (~`$74,558`)
  - **R² Score:** `0.5758`

---

## 5. Actual vs. Predicted & Residual Analysis

![Actual vs Predicted](generated/actual_vs_predicted.png)

![Residual Analysis](generated/residuals_analysis.png)

### Key Observations
- **Residual Centering:** Residuals have a mean near zero (`0.0035`) and standard deviation `0.7456`.
- **Target Capping Effect:** In the Actual vs. Predicted plot, a vertical wall appears at `MedHouseVal = 5.00001` (`$500,001`) because the original 1990 census dataset capped high-value districts.
- **Extreme Outlier Sensitivity:** A small number of extreme `AveRooms` / `AveOccup` rows produce large negative residuals (minimum residual `-9.8753`), which is expected for an un-clipped global linear model.
- **Non-Linearity:** Linear regression explains ~57.6% of variance (`R² = 0.5758`), leaving ~42.4% unexplained—largely due to non-linear coastal/urban spatial effects that linear planes cannot fully capture.

---

## 6. Standardized Feature Coefficients

![Feature Coefficients](generated/feature_coefficients.png)

| Feature | Standardized Coefficient | Direction |
|---|---:|---|
| `Latitude` | `-0.8969` | Negative |
| `Longitude` | `-0.8698` | Negative |
| `MedInc` | `+0.8544` | Positive |
| `AveBedrms` | `+0.3393` | Positive |
| `AveRooms` | `-0.2944` | Negative |
| `HouseAge` | `+0.1225` | Positive |
| `AveOccup` | `-0.0408` | Negative |
| `Population` | `-0.0023` | Negative |

*Note: Coefficients reflect statistical associations on standardized features and do not imply causation.*
