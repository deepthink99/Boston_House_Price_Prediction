"""Interactive House Price Prediction page with multi-model support and validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import plot_local_shap_contributions
from app.data_service import (
    compute_local_shap_explanation,
    get_cached_dataset_overview,
    get_cached_evaluation_summary,
    get_cached_model_artifact,
)
from app.styles import render_kpi_card, render_page_header
from src.config import FEATURE_NAMES, FEATURE_SPECS, MODEL_REGISTRY, format_currency
from src.predict import predict_house_price
from src.preprocessing import FeatureValidationError

PRESET_PROFILES: dict[str, dict[str, float]] = {
    "Custom / Dataset Medians": {name: spec.default_val for name, spec in FEATURE_SPECS.items()},
    "Notebook Benchmark Sample": {
        "CRIM": 0.03,
        "ZN": 18.0,
        "INDUS": 2.31,
        "CHAS": 0.0,
        "NOX": 0.538,
        "RM": 6.5,
        "AGE": 65.0,
        "DIS": 4.0,
        "RAD": 1.0,
        "TAX": 296.0,
        "PTRATIO": 15.3,
        "B": 396.9,
        "LSTAT": 5.0,
    },
    "Charles Riverfront Luxury Tract": {
        "CRIM": 0.05,
        "ZN": 20.0,
        "INDUS": 3.5,
        "CHAS": 1.0,
        "NOX": 0.44,
        "RM": 7.6,
        "AGE": 42.0,
        "DIS": 4.8,
        "RAD": 3.0,
        "TAX": 245.0,
        "PTRATIO": 14.8,
        "B": 394.0,
        "LSTAT": 4.2,
    },
    "High-Density Urban Corridor": {
        "CRIM": 11.5,
        "ZN": 0.0,
        "INDUS": 18.1,
        "CHAS": 0.0,
        "NOX": 0.69,
        "RM": 5.6,
        "AGE": 92.0,
        "DIS": 2.1,
        "RAD": 24.0,
        "TAX": 666.0,
        "PTRATIO": 20.2,
        "B": 360.0,
        "LSTAT": 21.5,
    },
}


def _init_form_state() -> None:
    """Initialize session state keys for all 13 feature inputs."""
    for name, spec in FEATURE_SPECS.items():
        key = f"input_{name}"
        if key not in st.session_state:
            st.session_state[key] = spec.default_val


def _apply_profile(profile_values: dict[str, float]) -> None:
    """Populate session state input controls with a preset or default dictionary."""
    for name, val in profile_values.items():
        st.session_state[f"input_{name}"] = float(val)


def _render_feature_control(name: str) -> float:
    """Render an appropriate Streamlit widget for a given FeatureSpec."""
    spec = FEATURE_SPECS[name]
    widget_key = f"input_{name}"

    if spec.dtype == "binary":
        current_int = int(round(float(st.session_state[widget_key])))
        selected = st.selectbox(
            spec.label,
            options=[0, 1],
            index=0 if current_int == 0 else 1,
            format_func=lambda v: "0 — Not on Charles River" if v == 0 else "1 — Bounds Charles River",
            help=spec.description,
            key=f"ui_{name}",
        )
        st.session_state[widget_key] = float(selected)
        return float(selected)

    if spec.dtype == "int":
        val = st.slider(
            spec.label,
            min_value=int(spec.min_val),
            max_value=int(spec.max_val),
            value=int(round(float(st.session_state[widget_key]))),
            step=int(spec.step),
            help=spec.description,
            key=f"ui_{name}",
        )
        st.session_state[widget_key] = float(val)
        return float(val)

    val = st.number_input(
        spec.label,
        min_value=float(spec.min_val),
        max_value=float(spec.max_val),
        value=float(st.session_state[widget_key]),
        step=float(spec.step),
        format="%.3f" if spec.step < 0.05 else "%.2f",
        help=spec.description,
        key=f"ui_{name}",
    )
    st.session_state[widget_key] = float(val)
    return float(val)


def render() -> None:
    """Render the interactive House Price Prediction page."""
    _init_form_state()

    render_page_header(
        title="House Price Prediction",
        subtitle=(
            "Configure property and neighborhood attributes to estimate median home value in USD. "
            "All inputs are validated against schema constraints before running inference."
        ),
        badge="Real-Time Valuation Engine",
    )

    try:
        overview = get_cached_dataset_overview()
        eval_summary = get_cached_evaluation_summary()
    except Exception as exc:
        st.error(f"Failed to load model metadata: {exc}")
        return

    # Top controls: Model Selector + Preset Loader + Reset
    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.4, 1.4, 0.8])
    model_options = list(MODEL_REGISTRY.keys()) + ["legacy_pkl"]

    def _format_model_name(k: str) -> str:
        if k == "legacy_pkl":
            return "Original Notebook Pickle (boston_house_price_model.pkl)"
        return MODEL_REGISTRY[k].display_name

    with ctrl_c1:
        selected_model = st.selectbox(
            "Prediction Model",
            options=model_options,
            index=0,
            format_func=_format_model_name,
            help="All compatible trained models from the project are available without retraining.",
        )

    with ctrl_c2:
        chosen_preset = st.selectbox(
            "Load Sample Property Profile",
            options=list(PRESET_PROFILES.keys()),
            index=0,
        )

    with ctrl_c3:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        btn_load, btn_reset = st.columns(2)
        with btn_load:
            if st.button("Apply", width="stretch", help="Apply selected profile"):
                _apply_profile(PRESET_PROFILES[chosen_preset])
                st.rerun()
        with btn_reset:
            if st.button("Reset", width="stretch", help="Reset all inputs to dataset medians"):
                _apply_profile(PRESET_PROFILES["Custom / Dataset Medians"])
                st.session_state.pop("prediction_output", None)
                st.rerun()

    st.markdown("---")

    # Categorized Property Form
    categories = [
        ("Property Characteristics", ["RM", "AGE", "CHAS"]),
        ("Neighborhood & Safety", ["CRIM", "LSTAT", "PTRATIO"]),
        ("Zoning & Environment", ["ZN", "INDUS", "NOX"]),
        ("Location, Access & Tax", ["DIS", "RAD", "TAX", "B"]),
    ]

    user_inputs: dict[str, float] = {}
    left_form, right_form = st.columns(2)

    for idx, (cat_title, feat_list) in enumerate(categories):
        target_col = left_form if idx % 2 == 0 else right_form
        with target_col:
            with st.container(border=True):
                st.markdown(f"#### {cat_title}")
                for feat in feat_list:
                    user_inputs[feat] = _render_feature_control(feat)

    action_c1, action_c2, _ = st.columns([1.2, 1.0, 1.8])
    with action_c1:
        predict_clicked = st.button("Predict House Price", type="primary", width="stretch")
    with action_c2:
        compare_all = st.checkbox("Compare across all 4 models", value=True)

    if predict_clicked:
        with st.spinner("Validating features and running valuation pipeline..."):
            try:
                artifact = get_cached_model_artifact(selected_model)
                result = predict_house_price(user_inputs, model_key=selected_model, artifact=artifact)
                st.session_state["prediction_output"] = {
                    "result": result,
                    "inputs": dict(user_inputs),
                    "model_key": selected_model,
                    "compare_all": compare_all,
                }
                st.session_state["last_prediction_inputs"] = dict(user_inputs)
                st.session_state["last_prediction_model"] = (
                    "gradient_boosting" if selected_model == "legacy_pkl" else selected_model
                )
            except FeatureValidationError as exc:
                st.error(f"Input Validation Error: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # Display Results if present
    if "prediction_output" in st.session_state:
        saved = st.session_state["prediction_output"]
        res = saved["result"]
        median_usd = overview["target_median_usd"]
        delta_usd = res.predicted_usd - median_usd
        delta_pct = (delta_usd / median_usd) * 100.0 if median_usd else 0.0

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="prediction-result-card">
                <div class="kpi-label">Estimated Property Market Value ({res.model_name})</div>
                <div class="prediction-price">{res.formatted_price}</div>
                <div class="prediction-meta">
                    Raw Model Output: <b>{res.predicted_medv:.2f}</b> ($1,000s MEDV) &nbsp;·&nbsp;
                    vs. Boston Median (${median_usd:,.0f}): <b>{delta_usd:+,.0f} ({delta_pct:+.1f}%)</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for warn in res.warnings:
            st.warning(warn)

        # KPI breakdown + summary
        k1, k2, k3 = st.columns(3)
        effective_key = "gradient_boosting" if res.model_key == "legacy_pkl" else res.model_key
        model_metrics = eval_summary["models"][effective_key]["metrics"]
        with k1:
            render_kpi_card(
                label="Model Test R²",
                value=f"{model_metrics['r2']:.4f}",
                delta=f"RMSE: {format_currency(model_metrics['rmse'])}",
                accent="teal",
            )
        with k2:
            render_kpi_card(
                label="Estimated Error Band (±MAE)",
                value=f"{format_currency(max(0.0, res.predicted_medv - model_metrics['mae']))} – {format_currency(res.predicted_medv + model_metrics['mae'])}",
                delta=f"Based on test MAE of {format_currency(model_metrics['mae'])}",
                accent="navy",
            )
        with k3:
            render_kpi_card(
                label="Key Property Metrics",
                value=f"{saved['inputs']['RM']:.2f} Rooms",
                delta=f"LSTAT: {saved['inputs']['LSTAT']:.1f}% · CRIM: {saved['inputs']['CRIM']:.2f}",
                accent="amber",
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        tab_summary, tab_compare, tab_explain = st.tabs(
            ["Prediction Summary", "Multi-Model Comparison", "Why This Price? (SHAP)"]
        )

        with tab_summary:
            summary_rows = [
                {
                    "Category": FEATURE_SPECS[f].category,
                    "Feature": FEATURE_SPECS[f].label,
                    "Entered Value": saved["inputs"][f],
                    "Dataset Median": FEATURE_SPECS[f].default_val,
                }
                for f in FEATURE_NAMES
            ]
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        with tab_compare:
            comp_rows = []
            for m_key, cfg in MODEL_REGISTRY.items():
                art = get_cached_model_artifact(m_key)
                m_res = predict_house_price(saved["inputs"], model_key=m_key, artifact=art)
                m_metrics = eval_summary["models"][m_key]["metrics"]
                comp_rows.append(
                    {
                        "Model": cfg.display_name,
                        "Predicted Price": m_res.formatted_price,
                        "MEDV ($1k)": round(m_res.predicted_medv, 2),
                        "Test R²": round(m_metrics["r2"], 4),
                        "Test RMSE ($)": format_currency(m_metrics["rmse"]),
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        with tab_explain:
            try:
                explain_key = "gradient_boosting" if selected_model == "legacy_pkl" else selected_model
                local_exp = compute_local_shap_explanation(explain_key, saved["inputs"])
                st.caption(f"Explainability engine: {local_exp.method_name}")
                for pt in local_exp.narrative_points:
                    st.markdown(f"- {pt}")
                st.plotly_chart(
                    plot_local_shap_contributions(local_exp.contributions, res.predicted_usd),
                    width="stretch",
                )
                st.page_link(
                    "app/pages/explainable_ai.py",
                    label="Open Full Explainable AI Workbench",
                    icon="🔍",
                )
            except Exception as exc:
                st.info(f"SHAP explanation unavailable for this configuration: {exc}")


render()
