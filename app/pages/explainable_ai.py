"""Explainable AI page featuring Global SHAP importance and Local prediction narratives."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import (
    plot_global_shap_bar,
    plot_local_shap_contributions,
    plot_shap_beeswarm,
)
from app.data_service import (
    compute_local_shap_explanation,
    get_cached_global_shap,
    get_cached_train_test_splits,
)
from app.styles import render_kpi_card, render_page_header
from src.config import FEATURE_NAMES, FEATURE_SPECS, MODEL_REGISTRY, format_currency


def render() -> None:
    """Render the Explainable AI (SHAP) dashboard page."""
    render_page_header(
        title="Explainable AI (SHAP Insights)",
        subtitle=(
            "Understand how structural and neighborhood features drive property valuations, "
            "separating global model behavior from individual prediction explanations."
        ),
        badge="Model Transparency & Interpretability",
    )

    st.info(
        "**Global Importance vs. Individual Explanation:** "
        "Global SHAP measures which features shift prices the most *across the entire Boston market* on average. "
        "Individual (Local) SHAP explains why *one specific home* is priced above or below the baseline average."
    )

    selected_model = st.selectbox(
        "Select Model for SHAP Explanation",
        options=list(MODEL_REGISTRY.keys()),
        index=0,
        format_func=lambda k: MODEL_REGISTRY[k].display_name,
    )

    # Global SHAP Analysis
    st.subheader("1. Global Feature Importance (Entire Test Set)")
    try:
        importance_df, shap_matrix, imputed_df, method_name = get_cached_global_shap(selected_model)
        st.caption(f"Computed via **{method_name}** on {len(imputed_df)} held-out test census tracts.")

        top_feat = importance_df.iloc[0]
        second_feat = importance_df.iloc[1]
        third_feat = importance_df.iloc[2]

        g1, g2, g3 = st.columns(3)
        with g1:
            render_kpi_card("#1 Global Driver", top_feat["feature"], f"Avg |impact|: ${top_feat['mean_abs_usd']:,.0f}", accent="teal")
        with g2:
            render_kpi_card("#2 Global Driver", second_feat["feature"], f"Avg |impact|: ${second_feat['mean_abs_usd']:,.0f}", accent="navy")
        with g3:
            render_kpi_card("#3 Global Driver", third_feat["feature"], f"Avg |impact|: ${third_feat['mean_abs_usd']:,.0f}", accent="amber")

        c_bar, c_bee = st.columns(2)
        with c_bar:
            st.plotly_chart(plot_global_shap_bar(importance_df), width="stretch")
        with c_bee:
            top_10 = importance_df["feature"].head(10).tolist()
            st.plotly_chart(plot_shap_beeswarm(shap_matrix, imputed_df, top_10), width="stretch")
    except Exception as exc:
        st.error(f"Unable to compute global SHAP values: {exc}")
        return

    st.markdown("---")

    # Local Individual Prediction Explanation
    st.subheader("2. Individual Property Explanation (Local SHAP)")
    try:
        _, X_test, _, y_test = get_cached_train_test_splits()
    except Exception as exc:
        st.error(f"Unable to load test split: {exc}")
        return

    has_recent = "last_prediction_inputs" in st.session_state
    source_options = (
        ["Latest Prediction from Calculator", "Select Test-Set Property"]
        if has_recent
        else ["Select Test-Set Property"]
    )
    source_choice = st.radio("Property to Explain", options=source_options, horizontal=True)

    actual_medv: float | None = None
    if source_choice == "Latest Prediction from Calculator" and has_recent:
        target_inputs = dict(st.session_state["last_prediction_inputs"])
        st.caption("Explaining the most recent property entered on the House Price Prediction page.")
    else:
        test_indices = list(range(len(X_test)))
        chosen_idx = st.selectbox(
            "Choose a Test-Set Census Tract",
            options=test_indices,
            index=0,
            format_func=lambda i: (
                f"Test Tract #{i + 1} (Index {X_test.index[i]}) — "
                f"RM={X_test.iloc[i]['RM']:.2f}, LSTAT={X_test.iloc[i]['LSTAT']:.1f}%, "
                f"Actual={format_currency(y_test.iloc[i])}"
            ),
        )
        target_inputs = {col: float(X_test.iloc[chosen_idx][col]) if pd.notna(X_test.iloc[chosen_idx][col]) else float("nan") for col in FEATURE_NAMES}
        actual_medv = float(y_test.iloc[chosen_idx])

    with st.spinner("Generating local SHAP breakdown..."):
        local_exp = compute_local_shap_explanation(selected_model, target_inputs)

    l1, l2, l3 = st.columns(3)
    with l1:
        render_kpi_card("Model Baseline (E[f(x)])", format_currency(local_exp.base_value_medv), "Average training-set expectation", accent="navy")
    with l2:
        render_kpi_card("Predicted Price", format_currency(local_exp.predicted_medv), f"{local_exp.predicted_medv:.2f} ($1k MEDV)", accent="teal")
    with l3:
        if actual_medv is not None:
            err = (actual_medv - local_exp.predicted_medv) * 1000.0
            render_kpi_card("Actual Price", format_currency(actual_medv), f"Error: {err:+,.0f} USD", accent="amber")
        else:
            net_shift = (local_exp.predicted_medv - local_exp.base_value_medv) * 1000.0
            render_kpi_card("Net SHAP Adjustment", f"${net_shift:+,.0f}", "Total deviation from baseline", accent="amber")

    st.markdown("##### Plain-Language Valuation Breakdown")
    for point in local_exp.narrative_points:
        st.markdown(f"- {point}")

    st.plotly_chart(
        plot_local_shap_contributions(local_exp.contributions, local_exp.predicted_medv * 1000.0),
        width="stretch",
    )

    with st.expander("Full Feature-by-Feature SHAP Contribution Table"):
        table_df = local_exp.contributions[["feature", "label", "value", "shap_usd", "direction"]].copy()
        table_df.columns = ["Feature", "Description", "Input Value", "Impact (USD)", "Direction"]
        table_df["Impact (USD)"] = table_df["Impact (USD)"].map(lambda x: f"${x:+,.0f}")
        st.dataframe(table_df, width="stretch", hide_index=True)


render()
