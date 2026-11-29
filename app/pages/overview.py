"""Home / Overview page for the Boston House Price Prediction dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.data_service import get_cached_dataset, get_cached_dataset_overview, get_cached_evaluation_summary
from app.styles import render_kpi_card, render_page_header
from src.config import FEATURE_SPECS, format_currency


def render() -> None:
    """Render the Home / Overview dashboard page."""
    render_page_header(
        title="Boston Real Estate Valuation Platform",
        subtitle=(
            "Production-ready machine learning valuation engine built from the Boston Housing "
            "dataset (506 census tracts, 13 structural and neighborhood indicators). "
            "Explore market analytics, estimate property values, benchmark models, and inspect SHAP explanations."
        ),
        badge="Overview & Executive Summary",
    )

    try:
        overview = get_cached_dataset_overview()
        eval_summary = get_cached_evaluation_summary()
        df = get_cached_dataset()
    except Exception as exc:
        st.error(f"Unable to load project data or model evaluation artifacts: {exc}")
        st.info("Run `python -m src.train` from the project root to generate model artifacts.")
        return

    primary_key = eval_summary["primary_model_key"]
    primary_model = eval_summary["models"][primary_key]
    metrics = primary_model["metrics"]

    # Top KPI Row
    st.subheader("Primary Model & Dataset Highlights")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            label="Primary Model R²",
            value=f"{metrics['r2']:.4f}",
            delta=f"{metrics['r2'] * 100:.2f}% price variance explained",
            accent="teal",
        )
    with c2:
        render_kpi_card(
            label="Test RMSE",
            value=format_currency(metrics["rmse"]),
            delta=f"{metrics['rmse']:.2f} ($1k MEDV units)",
            accent="navy",
        )
    with c3:
        render_kpi_card(
            label="Test MAE",
            value=format_currency(metrics["mae"]),
            delta=f"MAPE: {metrics['mape'] * 100:.2f}% average error",
            accent="navy",
        )
    with c4:
        render_kpi_card(
            label="Dataset Coverage",
            value=f"{overview['n_rows']} Tracts",
            delta=f"{overview['n_features']} features · Median {format_currency(df['MEDV'].median())}",
            accent="amber",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Navigation & Dataset Snapshot
    left_col, right_col = st.columns([1.2, 1.0])

    with left_col:
        st.markdown(
            """
            <div class="info-card">
                <h4>Dataset & Target Currency Summary</h4>
                <p>
                    Each record represents an owner-occupied housing tract in the Boston SMSA
                    (1978 U.S. Census). The target variable <code>MEDV</code> reports median home value
                    in <b>$1,000 USD</b>. Missing values (20 entries each across 6 features) are handled
                    strictly via a training-fitted median <code>SimpleImputer</code> to prevent data leakage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        stat_cols = st.columns(3)
        stat_cols[0].metric("Minimum Price", f"${overview['target_min_usd']:,.0f}")
        stat_cols[1].metric("Mean Price", f"${overview['target_mean_usd']:,.0f}")
        stat_cols[2].metric("Maximum Price (Cap)", f"${overview['target_max_usd']:,.0f}")

        st.markdown("##### Quick Navigation")
        nav_c1, nav_c2 = st.columns(2)
        with nav_c1:
            st.page_link("app/pages/predict_price.py", label="Launch Price Predictor", icon="🏠", width="stretch")
            st.page_link("app/pages/model_performance.py", label="Inspect Model Benchmarks", icon="📈", width="stretch")
        with nav_c2:
            st.page_link("app/pages/data_analytics.py", label="Explore Market Analytics", icon="📊", width="stretch")
            st.page_link("app/pages/explainable_ai.py", label="View SHAP Explainability", icon="🔍", width="stretch")

    with right_col:
        st.markdown("##### Top Predictive Drivers (Gradient Boosting)")
        top_feats = primary_model["feature_importance"][:6]
        top_df = pd.DataFrame(
            [
                {
                    "Feature": row["feature"],
                    "Description": FEATURE_SPECS[row["feature"]].label,
                    "Importance": f"{row['importance'] * 100:.1f}%",
                }
                for row in top_feats
            ]
        )
        st.dataframe(top_df, width="stretch", hide_index=True)

        st.caption(
            "Note: Original `boston_house_price_model.pkl` is preserved and verified at "
            "numerical parity with the modular Gradient Boosting pipeline."
        )

    with st.expander("View Complete 13-Feature Data Dictionary"):
        dict_rows = [
            {
                "Feature": spec.name,
                "Label": spec.label,
                "Category": spec.category,
                "Range": f"{spec.min_val} – {spec.max_val}",
                "Median / Default": spec.default_val,
                "Description": spec.description,
            }
            for spec in FEATURE_SPECS.values()
        ]
        st.dataframe(pd.DataFrame(dict_rows), width="stretch", hide_index=True)


render()
