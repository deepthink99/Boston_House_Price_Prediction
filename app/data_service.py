"""Cached data, evaluation summary, model loading, and SHAP helpers for Streamlit."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.config import DATA_PATH, EVALUATION_SUMMARY_PATH, FEATURE_NAMES
from src.data_loader import get_dataset_overview, load_dataset
from src.explainability import LocalExplanation, compute_global_shap, explain_single_prediction
from src.feature_engineering import add_analytics_features
from src.predict import load_model_artifact
from src.preprocessing import create_train_test_split, split_features_target


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    """Load and validate the Boston Housing dataset with analytics enrichments."""
    df = load_dataset(DATA_PATH)
    return add_analytics_features(df)


@st.cache_data(show_spinner=False)
def get_cached_dataset_overview() -> dict[str, Any]:
    """Return cached descriptive statistics for the raw dataset."""
    df = load_dataset(DATA_PATH)
    return get_dataset_overview(df)


@st.cache_data(show_spinner=False)
def get_cached_train_test_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return deterministic train/test split matching the model training workflow."""
    df = load_dataset(DATA_PATH)
    X, y = split_features_target(df)
    return create_train_test_split(X, y)


@st.cache_data(show_spinner=False)
def get_cached_evaluation_summary() -> dict[str, Any]:
    """Load precomputed evaluation metrics and test diagnostics from disk."""
    if not EVALUATION_SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation summary not found at {EVALUATION_SUMMARY_PATH}. "
            "Run `python -m src.train` before launching the dashboard."
        )
    with EVALUATION_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def get_cached_model_artifact(model_key: str) -> dict[str, Any]:
    """Load and cache a serialized model artifact in memory without retraining."""
    return load_model_artifact(model_key=model_key)


@st.cache_data(show_spinner="Computing SHAP global explanations...")
def get_cached_global_shap(model_key: str) -> tuple[pd.DataFrame, Any, pd.DataFrame, str]:
    """Compute and cache global SHAP values across the held-out test set."""
    artifact = get_cached_model_artifact(model_key)
    _, X_test, _, _ = get_cached_train_test_splits()
    return compute_global_shap(artifact, X_test[FEATURE_NAMES])


def compute_local_shap_explanation(
    model_key: str,
    property_features: dict[str, float],
) -> LocalExplanation:
    """Compute a local SHAP explanation for a single property."""
    artifact = get_cached_model_artifact(model_key)
    X_train, _, _, _ = get_cached_train_test_splits()
    single_df = pd.DataFrame([property_features])[FEATURE_NAMES]
    return explain_single_prediction(artifact, single_df, X_train[FEATURE_NAMES])
