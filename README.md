# Boston House Price Prediction — Modular ML & Real-Estate Analytics Platform

A production-ready, modular machine learning application and multipage Streamlit dashboard for Boston residential property valuation, built by transforming the exploratory [`Boston_House_Price_Prediction.ipynb`](Boston_House_Price_Prediction.ipynb) workflow into a tested, explainable, deployment-ready Python engineering project.

---

## Project Overview

This platform predicts median owner-occupied home values (`MEDV`, expressed in **$1,000 USD**) across Boston census tracts using 13 structural, socioeconomic, environmental, and accessibility indicators.

It preserves complete numerical parity with the original notebook's winning `GradientBoostingRegressor` (`boston_house_price_model.pkl`, test $R^2 = 0.8999$, RMSE = \$2,709) while supporting all four trained notebook models behind a unified, schema-validated inference pipeline and an interactive SHAP explainability workbench.

---

## Key Features

- **Leakage-Free Modular ML Pipeline**: Train/test split (`80/20`, `random_state=42`) performed strictly before median imputation (`SimpleImputer`) and optional `StandardScaler` scaling.
- **Multi-Model Support**:
  - `GradientBoostingRegressor` (Primary — matches `boston_house_price_model.pkl`)
  - `Tuned Gradient Boosting` (5-fold `GridSearchCV`)
  - `Linear Regression` (with `StandardScaler`)
  - `Decision Tree Regressor`
- **Strict Input Validation & Schema Alignment**: Verifies column names, canonical feature order, numeric types, and domain bounds before prediction, and cleanly imputes permitted missing inputs.
- **6-Page Interactive Streamlit Dashboard**:
  1. **Home / Overview** — Executive summary, dataset overview, primary KPI cards, and quick navigation.
  2. **House Price Prediction** — Categorized property form, sample presets, validation, USD price output, multi-model comparison, and inline SHAP drivers.
  3. **Data Analytics** — Interactive market filters, price distribution, Pearson correlation heatmap, room/socioeconomic scatter plots, tier comparisons, and CSV export.
  4. **Model Performance** — Side-by-side R², MAE, RMSE, and MAPE comparison, actual vs. predicted plots, residual diagnostics, and feature importance.
  5. **Explainable AI** — Global SHAP importance & beeswarm plots plus local SHAP waterfall breakdowns with plain-language explanations.
  6. **About Project** — Problem statement, architecture, dataset provenance, limitations, and roadmap.
- **Automated Test Suite**: `pytest` suite covering preprocessing, validation, artifact loading, inverse target transformations, SHAP additivity, and notebook parity.

---

## Architecture

```text
HousingData.csv ──▶ src/data_loader.py (Schema & Type Validation)
                         │
                         ▼
                 src/preprocessing.py (80/20 Split → Median Imputer → Optional Scaler)
                         │
         ┌───────────────┴────────────────┐
         ▼                                ▼
   src/train.py                     src/predict.py
(Offline CLI Training)       (Validated Inference + Inverse Transform)
         │                                │
         ▼                                ▼
  artifacts/*.joblib ───────────▶ app.py (6-Page Streamlit + Plotly + SHAP UI)
  artifacts/evaluation_summary.json
```

---

## Dataset Details

- **Source**: Boston Housing Dataset (`HousingData.csv`) — 1978 U.S. Census SMSA data (Harrison & Rubinfeld).
- **Dimensions**: `506` census tracts × `14` columns (`13` input features + `MEDV` target), `0` duplicate rows.
- **Missing Values**: `20` missing entries each in `CRIM`, `ZN`, `INDUS`, `CHAS`, `AGE`, and `LSTAT` (`120` missing cells total; `0` missing in `MEDV`).
- **Target (`MEDV`)**: Median home value in **$1,000 USD** (`min = $5,000`, `median = $21,200`, `mean = $22,533`, `max = $50,000`).

---

## Actual Model Performance (Held-Out Test Set, `n = 102`)

| Model | R² Score | MAE ($1k) | MAE (USD) | RMSE ($1k) | RMSE (USD) | MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Primary)** | **0.8999** | **1.9224** | **\$1,922** | **2.7087** | **\$2,709** | **10.22%** |
| Tuned Gradient Boosting (`GridSearchCV`) | 0.8949 | 1.9709 | \$1,971 | 2.7765 | \$2,777 | 10.17% |
| Linear Regression (Scaled) | 0.6593 | 3.1476 | \$3,148 | 4.9983 | \$4,998 | 16.53% |
| Decision Tree (`random_state=42`) | 0.6436 | 3.1529 | \$3,153 | 5.1122 | \$5,112 | 17.33% |

- `GridSearchCV` (5-fold CV on 404 training rows) selected `{'learning_rate': 0.05, 'max_depth': 3, 'min_samples_split': 2, 'n_estimators': 200}` with 5-fold CV RMSE = `3.6772`.
- Parity check: `Gradient Boosting (Primary)` matches `boston_house_price_model.pkl` with `0.00e+00` maximum absolute difference across all 102 test predictions.

---

## Folder Structure

```text
Boston_House_Price_Prediction/
├── .streamlit/
│   └── config.toml                       # Light real-estate theme & server config
├── app/
│   ├── __init__.py
│   ├── charts.py                         # Interactive Plotly visualizations
│   ├── data_service.py                   # Cached dataset, models, and SHAP loaders
│   ├── styles.py                         # Custom CSS and KPI card components
│   └── pages/
│       ├── overview.py                   # Home / Overview page
│       ├── predict_price.py              # Interactive House Price Prediction page
│       ├── data_analytics.py             # Market Data Analytics page
│       ├── model_performance.py          # Model Performance & Residuals page
│       ├── explainable_ai.py             # Global & Local SHAP Explainability page
│       └── about_project.py              # Documentation & Limitations page
├── artifacts/
│   ├── gradient_boosting.joblib          # Primary Gradient Boosting pipeline
│   ├── tuned_gradient_boosting.joblib    # GridSearchCV tuned Gradient Boosting pipeline
│   ├── linear_regression.joblib          # Imputer + StandardScaler + LinearRegression
│   ├── decision_tree.joblib              # Imputer + DecisionTreeRegressor
│   └── evaluation_summary.json           # Precomputed metrics, residuals & feature importance
├── src/
│   ├── __init__.py
│   ├── config.py                         # pathlib paths, FeatureSpecs, MODEL_REGISTRY
│   ├── logger.py                         # Structured logging
│   ├── data_loader.py                    # CSV loading and schema checks
│   ├── preprocessing.py                  # Splitting, imputation, input validation
│   ├── feature_engineering.py            # Model feature guard + EDA segment enrichments
│   ├── evaluate.py                       # R2, MAE, MSE, RMSE, MAPE & residual diagnostics
│   ├── train.py                          # Standalone reproducible training CLI
│   ├── predict.py                        # Inference pipeline + inverse target transforms
│   └── explainability.py                 # SHAP TreeExplainer / LinearExplainer engine
├── tests/
│   ├── __init__.py
│   ├── test_data_and_preprocessing.py
│   ├── test_feature_validation.py
│   ├── test_model_loading_and_prediction.py
│   ├── test_notebook_consistency.py
│   └── test_streamlit_app.py
├── app.py                                # Main Streamlit multipage entrypoint
├── Boston_House_Price_Prediction.ipynb   # Preserved original notebook
├── boston_house_price_model.pkl          # Preserved original trained artifact
├── HousingData.csv                       # Boston Housing dataset
├── requirements.txt
├── render.yaml                           # Render cloud deployment blueprint
├── .gitignore
└── README.md
```

---

## Local Installation & Execution

1. **Clone the repository and enter the project directory:**
   ```bash
   git clone <your-repo-url>
   cd Boston_House_Price_Prediction
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # macOS / Linux
   python -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Re-run the training pipeline to regenerate `artifacts/`:**
   ```bash
   python -m src.train
   ```

5. **Run the automated test suite:**
   ```bash
   python -m pytest -v
   ```

6. **Launch the Streamlit dashboard:**
   ```bash
   python -m streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

---

## Dashboard Screenshots

> Add screenshots from your local or deployed Streamlit session inside a `docs/screenshots/` folder and link them below:
> - **Home / Overview**: `docs/screenshots/overview.png`
> - **House Price Prediction**: `docs/screenshots/prediction.png`
> - **Data Analytics**: `docs/screenshots/analytics.png`
> - **Model Performance**: `docs/screenshots/performance.png`
> - **Explainable AI (SHAP)**: `docs/screenshots/explainable_ai.png`

---

## Deployment Instructions

### Streamlit Community Cloud
1. Push this repository (including `app.py`, `src/`, `app/`, `artifacts/`, `HousingData.csv`, `.streamlit/config.toml`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy**.

### Render
1. Push the repository to GitHub (the included [`render.yaml`](render.yaml) configures the build and start commands automatically).
2. In the [Render Dashboard](https://dashboard.render.com), choose **New + → Blueprint** (or **Web Service**) and connect your repository.
3. Render executes:
   - **Build Command**: `pip install --no-cache-dir -r requirements.txt && python -m src.train`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

---

## Known Limitations

- **Historical Currency (1978 USD)**: `MEDV` reflects 1978 Boston SMSA values (`$5,000`–`$50,000`), not current inflation-adjusted real-estate prices.
- **Target Ceiling Censoring**: Ground-truth values in `HousingData.csv` are capped at `50.0` (`$50,000`), causing compression near high-end predictions.
- **Small Sample Size**: With `506` census tracts (`102` test samples), single-split test metrics ($R^2 = 0.8999$, RMSE = `2.7087`) are optimistic relative to 5-fold cross-validation (CV RMSE = `3.6772`).
- **Historical `B` Feature**: Feature `B` (`1000(Bk - 0.63)^2`) is included solely to preserve compatibility with `boston_house_price_model.pkl`; modern production real-estate models should exclude demographic proxy features.
