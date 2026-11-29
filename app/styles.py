"""Consistent real-estate analytics CSS styling and reusable UI card helpers."""

from __future__ import annotations

import html
import streamlit as st


CUSTOM_CSS = """
<style>
/* Typography and spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}

/* Header banner */
.hero-banner {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #1E4D7B;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}
.hero-subtitle {
    font-size: 0.98rem;
    color: #475569;
    margin: 0;
    line-height: 1.5;
}

/* KPI Cards */
.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1E4D7B;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-card.accent-teal {
    border-top-color: #0F766E;
}
.kpi-card.accent-amber {
    border-top-color: #B45309;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    margin-bottom: 0.25rem;
}
.kpi-delta {
    font-size: 0.82rem;
    color: #475569;
}

/* Section Card */
.info-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.info-card h4 {
    margin: 0 0 0.5rem 0;
    color: #0F172A;
    font-size: 1.05rem;
}
.info-card p, .info-card li {
    color: #334155;
    font-size: 0.92rem;
    line-height: 1.5;
}

/* Prediction result highlight */
.prediction-result-card {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 6px solid #0F766E;
    border-radius: 10px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
}
.prediction-price {
    font-size: 2.35rem;
    font-weight: 800;
    color: #0F766E;
    margin: 0.2rem 0;
}
.prediction-meta {
    font-size: 0.9rem;
    color: #475569;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: #EFF6FF;
    color: #1E4D7B;
    border: 1px solid #BFDBFE;
}
</style>
"""


def inject_custom_css() -> None:
    """Inject global dashboard styles once per page render."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a clean real-estate analytics header card."""
    badge_html = f'<div style="margin-bottom:0.45rem;"><span class="badge">{html.escape(badge)}</span></div>' if badge else ""
    st.markdown(
        f"""
        <div class="hero-banner">
            {badge_html}
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str = "",
    accent: str = "navy",
) -> None:
    """Render a consistent KPI metric card."""
    accent_cls = ""
    if accent == "teal":
        accent_cls = " accent-teal"
    elif accent == "amber":
        accent_cls = " accent-amber"
    st.markdown(
        f"""
        <div class="kpi-card{accent_cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
