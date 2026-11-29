"""About Project page documenting problem statement, architecture, limitations, and roadmap."""

from __future__ import annotations

import streamlit as st

from app.styles import render_page_header


def render() -> None:
    """Render the About Project documentation page."""
    render_page_header(
        title="About This Project",
        subtitle=(
            "Architecture, methodology, dataset provenance, model limitations, and engineering roadmap "
            "behind the Boston House Price Prediction platform."
        ),
        badge="Documentation & Engineering Notes",
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(
            """
            <div class="info-card">
                <h4>Problem Statement</h4>
                <p>
                    Accurate residential valuation requires balancing structural property attributes
                    (room count, building age), neighborhood socioeconomic indicators, environmental
                    quality, and urban accessibility. This application transforms an exploratory
                    Jupyter Notebook into a modular, validated, explainable machine learning
                    service suitable for interactive real-estate decision support.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>Methodology & Anti-Leakage Design</h4>
                <ul>
                    <li><b>Data Split First:</b> 80/20 train-test split (<code>random_state=42</code>) is executed before any imputation or scaling.</li>
                    <li><b>Consistent Preprocessing:</b> <code>SimpleImputer(strategy="median")</code> is fitted exclusively on the 404 training rows; <code>StandardScaler</code> is applied only inside the Linear Regression pipeline.</li>
                    <li><b>Pre-Trained Inference:</b> Dashboard loads serialized <code>.joblib</code> / <code>.pkl</code> artifacts and precomputed JSON metrics without retraining on startup.</li>
                    <li><b>Input Validation:</b> Feature presence, canonical ordering, numeric types, and domain bounds are strictly enforced prior to prediction.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown(
            """
            <div class="info-card">
                <h4>Modular ML Architecture</h4>
                <ul>
                    <li><code>src/config.py</code> — Cross-platform <code>pathlib</code> paths, feature schema, and model registry.</li>
                    <li><code>src/data_loader.py</code> — CSV ingestion and dataset integrity validation.</li>
                    <li><code>src/preprocessing.py</code> — Leakage-free splitting, imputation, and input validation.</li>
                    <li><code>src/train.py</code> — Independent CLI training script producing versioned <code>.joblib</code> pipelines.</li>
                    <li><code>src/evaluate.py</code> — R², MAE, MSE, RMSE, MAPE, and residual diagnostics.</li>
                    <li><code>src/predict.py</code> — Unified inference pipeline compatible with legacy <code>.pkl</code> and new pipelines.</li>
                    <li><code>src/explainability.py</code> — Global & local SHAP explainability with natural-language summaries.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <h4>Technology Stack</h4>
                <p>
                    <b>ML & Data:</b> Python, scikit-learn, pandas, NumPy, Joblib, SHAP<br>
                    <b>Frontend & Visualization:</b> Streamlit, Plotly<br>
                    <b>Quality & Testing:</b> pytest, structured logging, type hints, PEP 8
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="info-card">
            <h4>Dataset Provenance & Known Limitations</h4>
            <ul>
                <li><b>Historical Dollar Scale:</b> Data originates from the 1978 U.S. Census for the Boston SMSA (Harrison & Rubinfeld). Predicted <code>MEDV</code> prices are in 1978 USD ($1,000s), not inflation-adjusted modern prices.</li>
                <li><b>Target Censoring at $50,000:</b> Median home values in the source dataset are capped at <code>50.0</code> ($50,000), which compresses predictions at the upper tail.</li>
                <li><b>Small Sample Size:</b> With 506 census tracts (102 test rows), single-split metrics can vary across random seeds; k-fold CV (5-fold RMSE = 3.68) gives a more conservative generalization estimate than the single split (RMSE = 2.71).</li>
                <li><b>Fairness / Ethical Note on Feature <code>B</code>:</b> The historical dataset includes feature <code>B = 1000(Bk - 0.63)^2</code>. It is retained solely for backward compatibility with the existing trained <code>boston_house_price_model.pkl</code> artifact and should be omitted or replaced in modern production real-estate systems.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
            <h4>Future Improvements</h4>
            <ul>
                <li>Incorporate modern housing datasets (e.g., Ames Housing or live MLS feeds) with inflation adjustment and geospatial coordinates.</li>
                <li>Add prediction intervals (quantile Gradient Boosting) to quantify valuation uncertainty per property.</li>
                <li>Expose a FastAPI REST microservice alongside the Streamlit UI and containerize with Docker.</li>
                <li>Track experiments and model versions with MLflow and automated CI drift checks.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


render()
