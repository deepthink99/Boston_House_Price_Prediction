"""Data Analytics page with interactive filters and Plotly real-estate visualizations."""

from __future__ import annotations

import streamlit as st

from app.charts import (
    plot_correlation_heatmap,
    plot_group_price_comparison,
    plot_lstat_vs_price,
    plot_price_distribution,
    plot_rooms_vs_price,
)
from app.data_service import get_cached_dataset
from app.styles import render_kpi_card, render_page_header
from src.config import FEATURE_NAMES


def render() -> None:
    """Render the Data Analytics dashboard page."""
    render_page_header(
        title="Boston Housing Market Analytics",
        subtitle=(
            "Interactive exploratory analysis of the 506 Boston census tracts. Filter by price band, "
            "dwelling size, river frontage, and highway accessibility to inspect real-estate patterns."
        ),
        badge="Exploratory Data Analysis",
    )

    try:
        df = get_cached_dataset()
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return

    # Interactive Dataset Filters
    with st.container(border=True):
        st.markdown("#### Interactive Market Filters")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            price_range = st.slider(
                "Price Range ($1,000s MEDV)",
                min_value=float(df["MEDV"].min()),
                max_value=float(df["MEDV"].max()),
                value=(float(df["MEDV"].min()), float(df["MEDV"].max())),
                step=1.0,
            )
        with f2:
            rm_range = st.slider(
                "Average Rooms (RM)",
                min_value=float(round(df["RM"].min(), 1)),
                max_value=float(round(df["RM"].max(), 1)),
                value=(float(round(df["RM"].min(), 1)), float(round(df["RM"].max(), 1))),
                step=0.1,
            )
        with f3:
            chas_filter = st.multiselect(
                "Charles River Frontage",
                options=["Non-Riverfront", "Charles Riverfront", "Unknown"],
                default=["Non-Riverfront", "Charles Riverfront", "Unknown"],
            )
        with f4:
            access_options = sorted(df["ACCESS_TIER"].unique().tolist())
            access_filter = st.multiselect(
                "Highway Access Tier (RAD)",
                options=access_options,
                default=access_options,
            )

    filtered = df[
        (df["MEDV"].between(price_range[0], price_range[1]))
        & (df["RM"].between(rm_range[0], rm_range[1]))
        & (df["CHAS_LABEL"].isin(chas_filter))
        & (df["ACCESS_TIER"].isin(access_filter))
    ].copy()

    # Empty-state handling
    if filtered.empty:
        st.warning("No census tracts match your current filter selection. Widen the sliders or reset filters to view charts.")
        return

    # Summary KPI row for filtered subset
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Matching Tracts", f"{len(filtered)} / {len(df)}", "Filtered census records", accent="navy")
    with k2:
        render_kpi_card("Median Home Price", f"${filtered['PRICE_USD'].median():,.0f}", f"Mean: ${filtered['PRICE_USD'].mean():,.0f}", accent="teal")
    with k3:
        render_kpi_card("Avg Rooms (RM)", f"{filtered['RM'].mean():.2f}", f"Range: {filtered['RM'].min():.1f}–{filtered['RM'].max():.1f}", accent="navy")
    with k4:
        render_kpi_card("Avg LSTAT (%)", f"{filtered['LSTAT'].mean():.1f}%", f"Avg Crime Rate: {filtered['CRIM'].mean():.2f}", accent="amber")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Row 1: Distribution + Correlation Heatmap
    tab_dist, tab_corr, tab_drivers, tab_segments, tab_preview = st.tabs(
        [
            "Price Distribution",
            "Correlation Heatmap",
            "Space & Quality Drivers",
            "Location & Riverfront Tiers",
            "Dataset Preview",
        ]
    )

    with tab_dist:
        st.plotly_chart(plot_price_distribution(filtered), width="stretch")
        st.caption(
            "Note the visible spike at $50,000: in the original 1978 Boston Housing dataset, "
            "MEDV values were capped (censored) at $50,000."
        )

    with tab_corr:
        st.plotly_chart(plot_correlation_heatmap(filtered), width="stretch")
        st.info(
            "Key observed correlations on the full dataset: **RM** (+0.70) strongly increases MEDV, "
            "while **LSTAT** (-0.74) and **PTRATIO** (-0.51) show strong inverse associations."
        )

    with tab_drivers:
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(plot_rooms_vs_price(filtered), width="stretch")
        with c_right:
            st.plotly_chart(plot_lstat_vs_price(filtered), width="stretch")

    with tab_segments:
        st.caption(
            "The Boston Housing dataset represents census tracts rather than named neighborhoods; "
            "below we compare property values across Room Tiers (size/quality proxy), Charles Riverfront "
            "status, and Radial Highway Access (RAD)."
        )
        s_left, s_right = st.columns(2)
        with s_left:
            st.plotly_chart(
                plot_group_price_comparison(
                    filtered,
                    group_col="ROOM_TIER",
                    title="Property Quality / Size Tier (RM) vs. Price",
                    x_label="Room Tier",
                ),
                width="stretch",
            )
        with s_right:
            st.plotly_chart(
                plot_group_price_comparison(
                    filtered,
                    group_col="CHAS_LABEL",
                    title="Charles River Frontage vs. Price",
                    x_label="River Frontage",
                ),
                width="stretch",
            )
        st.plotly_chart(
            plot_group_price_comparison(
                filtered,
                group_col="ACCESS_TIER",
                title="Highway Accessibility Band (RAD) vs. Price",
                x_label="Highway Access Tier",
            ),
            width="stretch",
        )

    with tab_preview:
        st.markdown(f"Showing **{len(filtered)}** filtered records (all 13 model features + `MEDV` + `PRICE_USD`).")
        display_cols = FEATURE_NAMES + ["MEDV", "PRICE_USD"]
        st.dataframe(filtered[display_cols], width="stretch", height=400)
        csv_bytes = filtered[FEATURE_NAMES + ["MEDV"]].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Dataset (CSV)",
            data=csv_bytes,
            file_name="boston_housing_filtered.csv",
            mime="text/csv",
        )


render()
