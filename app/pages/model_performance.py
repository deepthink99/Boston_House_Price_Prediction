"""Model Performance & Diagnostics page comparing all trained regression models."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)
from app.data_service import get_cached_evaluation_summary
from app.styles import render_kpi_card, render_page_header
from src.config import MODEL_REGISTRY, format_currency
from src.evaluate import get_metric_definitions


def render() -> None:
    """Render the Model Performance & Diagnostics page."""
    render_page_header(
        title="Model Performance & Diagnostics",
        subtitle=(
            "Evaluated on the held-out 20% test split (102 census tracts, random_state=42) "
            "with strictly training-fitted preprocessing to eliminate data leakage."
        ),
        badge="Evaluation & Benchmarking",
    )

    try:
        summary = get_cached_evaluation_summary()
    except Exception as exc:
        st.error(f"Could not load evaluation summary: {exc}")
        return

    models_dict = summary["models"]

    # Comparison Table & Chart
    st.subheader("Model Benchmark Comparison")
    comp_rows = []
    for key, model_info in models_dict.items():
        m = model_info["metrics"]
        comp_rows.append(
            {
                "Model": model_info["display_name"],
                "Algorithm": model_info["algorithm"],
                "R² Score": round(m["r2"], 4),
                "MAE ($1k)": round(m["mae"], 4),
                "MAE (USD)": format_currency(m["mae"]),
                "RMSE ($1k)": round(m["rmse"], 4),
                "RMSE (USD)": format_currency(m["rmse"]),
                "MAPE (%)": round(m["mape"] * 100, 2),
                "Primary": "Yes" if model_info.get("is_primary") else "No",
            }
        )
    comp_df = pd.DataFrame(comp_rows).sort_values("R² Score", ascending=False)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.plotly_chart(plot_model_comparison(models_dict), width="stretch")

    st.markdown("---")
    st.subheader("Inspect Individual Model Diagnostics")

    selected_key = st.selectbox(
        "Select Model to Inspect",
        options=list(MODEL_REGISTRY.keys()),
        index=0,
        format_func=lambda k: MODEL_REGISTRY[k].display_name,
    )
    selected_info = models_dict[selected_key]
    m = selected_info["metrics"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("R² Score", f"{m['r2']:.4f}", f"{m['r2'] * 100:.2f}% variance explained", accent="teal")
    with k2:
        render_kpi_card("MAE", format_currency(m["mae"]), f"{m['mae']:.4f} ($1k MEDV)", accent="navy")
    with k3:
        render_kpi_card("RMSE", format_currency(m["rmse"]), f"{m['rmse']:.4f} ($1k MEDV)", accent="navy")
    with k4:
        render_kpi_card("MAPE", f"{m['mape'] * 100:.2f}%", f"MSE: {m['mse']:.4f}", accent="amber")

    if selected_key == "tuned_gradient_boosting":
        meta = selected_info.get("metadata", {})
        if "best_params" in meta:
            st.info(
                f"GridSearchCV (5-fold CV RMSE = {meta.get('cv_rmse', 0):.4f}) selected: "
                f"`{meta['best_params']}`. Default Gradient Boosting achieved slightly better held-out test R² (0.8999 vs 0.8949), matching the original notebook selection."
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    preds = selected_info["test_predictions"]
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            plot_actual_vs_predicted(preds["actual"], preds["predicted"], selected_info["display_name"]),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            plot_residuals(preds["actual"], preds["predicted"], selected_info["display_name"]),
            width="stretch",
        )

    st.plotly_chart(
        plot_feature_importance(selected_info["feature_importance"], selected_info["display_name"]),
        width="stretch",
    )

    with st.expander("Metric Definitions — What Each Evaluation Metric Represents"):
        for item in get_metric_definitions():
            st.markdown(f"**{item['metric']}** (`{item['formula']}`)")
            st.caption(item["interpretation"])


render()
