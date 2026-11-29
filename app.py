"""Main Streamlit multipage application entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path across local, Cloud, and Render deployments
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.styles import inject_custom_css  # noqa: E402


def main() -> None:
    """Configure global Streamlit layout, navigation, and sidebar metadata."""
    st.set_page_config(
        page_title="Boston House Price Prediction | Real-Estate ML Platform",
        page_icon="🏡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    pages = [
        st.Page("app/pages/overview.py", title="Home / Overview", icon="🏛️", default=True),
        st.Page("app/pages/predict_price.py", title="House Price Prediction", icon="🏠"),
        st.Page("app/pages/data_analytics.py", title="Data Analytics", icon="📊"),
        st.Page("app/pages/model_performance.py", title="Model Performance", icon="📈"),
        st.Page("app/pages/explainable_ai.py", title="Explainable AI", icon="🔍"),
        st.Page("app/pages/about_project.py", title="About Project", icon="ℹ️"),
    ]

    with st.sidebar:
        st.markdown("### 🏡 Boston Realty ML")
        st.caption("Production Valuation & Explainability Suite")
        st.divider()

    nav = st.navigation(pages)

    with st.sidebar:
        st.divider()
        st.caption("Primary Model: GradientBoostingRegressor")
        st.caption("Test R²: 0.8999 · Test RMSE: $2,709")
        st.caption("Currency: 1978 USD ($1,000s MEDV)")

    nav.run()


if __name__ == "__main__":
    main()
