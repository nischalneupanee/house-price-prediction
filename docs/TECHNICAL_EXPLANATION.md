# Technical Explanation — Beginner-Friendly Guide

This document explains every machine learning concept used in **HomeValue AI** in plain English, using real examples from this project.

---

## 1. What Is Machine Learning?
Traditional programming requires writing explicit rules (for example, `if income > 5 then price = 300000`). **Machine learning (ML)** instead learns those mathematical relationships automatically from historical examples.

## 2. What Is Supervised Learning?
In **supervised learning**, the algorithm learns from labeled examples where we already know the correct answer. In this project, each of the `20,640` rows has 8 input measurements and a known median house value (`MedHouseVal`).

## 3. What Is Regression?
**Regression** is a type of supervised learning where the goal is to predict a **continuous number** (like `$245,000` or `3.5`) rather than a category (like "spam" vs. "not spam").

## 4. What Is a Feature and What Is a Target?
- **Features (`X`):** The input variables used to make a prediction. Here, we have 8 features: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, and `Longitude`.
- **Target (`y`):** The output value we want to predict: `MedHouseVal` (median house value in units of `$100,000`).

## 5. Linear Regression vs. Multiple Linear Regression
- **Simple Linear Regression:** Uses **one** feature to predict the target by fitting a straight line:
  $$\hat{y} = \beta_0 + \beta_1 x$$
  In HomeValue AI, our baseline model uses only `MedInc` (median income).
- **Multiple Linear Regression:** Uses **two or more** features simultaneously:
  $$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_8 x_8$$
  **Important Note:** In `scikit-learn`, Multiple Linear Regression is **not** a separate class—it is simply `LinearRegression()` fitted on multiple columns instead of one.

## 6. What Is Ridge Regression?
**Ridge Regression** is linear regression with **L2 regularization**. It adds a small penalty (`alpha`) to the size of the coefficients so the model does not rely too heavily on any single noisy feature. Larger `alpha` shrinks coefficients more strongly. In HomeValue AI, we tested `alpha` values `[0.01, 0.1, 1.0, 10.0, 50.0, 100.0]` using cross-validation on the training set.

## 7. What Is Preprocessing?
Raw numbers often have different scales—for instance, `Population` ranges up to `35,682`, while `MedInc` ranges from `0.50` to `15.00`.
Our `ColumnTransformer` applies:
1. **`SimpleImputer(strategy="median")`:** Replaces any missing value with the training median (even though the original dataset has `0` missing values, this protects inference).
2. **`StandardScaler()`:** Centers each feature to mean `0` and standard deviation `1`, so Ridge regularization and coefficient comparisons are fair across features.

## 8. What Is Train/Test Splitting?
We split the `20,640` rows into:
- **Training Set (80% = `16,512` rows):** Used to fit the scaler and learn model coefficients.
- **Testing Set (20% = `4,128` rows):** Held out completely until the end to measure how well the model generalizes to unseen data.

## 9. What Is Cross-Validation?
**5-Fold Cross-Validation** splits the `16,512` training rows into 5 equal parts (folds). The model trains on 4 folds and validates on the 5th, repeating 5 times so every training row is validated once. Averaging the 5 scores gives a reliable estimate of model stability without ever peeking at the test set.

## 10. What Is Overfitting?
**Overfitting** happens when a model memorizes noise in the training data and performs poorly on new test data. Keeping the test set separate and using cross-validation helps detect and prevent overfitting.

## 11. Evaluation Metrics Explained
- **MAE (Mean Absolute Error):** Average absolute prediction error. Our selected model's test MAE is `0.5332` (`~$53,320`).
- **MSE (Mean Squared Error):** Average of squared errors (`0.5559`). Squaring penalizes large misses more heavily.
- **RMSE (Root Mean Squared Error):** Square root of MSE (`0.7456`, or `~$74,558`). Expressed in the same `$100,000` units as `MedHouseVal`.
- **R² Score:** Fraction of target variance explained by the model (`0.5758`, meaning the model explains ~57.6% of the variance in California block-group house values).

## 12. What Is a Prediction Pipeline?
A `scikit-learn` `Pipeline` bundles preprocessing (`SimpleImputer` + `StandardScaler`) and the regression estimator (`LinearRegression`) into a single object saved to `models/best_model.joblib`. This guarantees that the exact same scaling learned during training is applied to every user input at prediction time.

## 13. How Streamlit Interacts with the Saved Model
When `streamlit run app.py` starts:
1. It loads `models/best_model.joblib` and `models/model_metadata.json` from disk (cached in memory via `@st.cache_resource` and `@st.cache_data`).
2. When you click **Estimate House Price**, `src/predict.py` validates your 8 inputs, builds a 1-row DataFrame in the exact feature order, calls `model.predict(df)`, and multiplies the result by `100,000` to display the price in US Dollars.
