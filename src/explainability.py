"""SHAP explainability and plain-language local prediction explanation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_NAMES, FEATURE_SPECS, PRICE_MULTIPLIER, format_currency
from src.logger import get_logger
from src.predict import transform_features_for_pipeline

logger = get_logger(__name__)


@dataclass
class LocalExplanation:
    """Local SHAP explanation for a single property valuation."""

    base_value_medv: float
    predicted_medv: float
    contributions: pd.DataFrame
    narrative_points: list[str]
    method_name: str


def _prepare_explainer_inputs(
    artifact: dict[str, Any],
    X_raw: pd.DataFrame,
) -> tuple[Any, pd.DataFrame | np.ndarray, pd.DataFrame, str]:
    """Prepare the underlying estimator and preprocessed feature matrix for SHAP."""
    pipeline = artifact["pipeline"]
    estimator = pipeline.named_steps["model"]
    imputed_df, estimator_input = transform_features_for_pipeline(pipeline, X_raw[FEATURE_NAMES])
    algo = type(estimator).__name__
    return estimator, estimator_input, imputed_df, algo


def _compute_shap_matrix(
    estimator: Any,
    estimator_input: pd.DataFrame | np.ndarray,
    background_input: pd.DataFrame | np.ndarray,
    algo: str,
) -> tuple[np.ndarray, float, str]:
    """Compute SHAP values using the optimal explainer for the model family."""
    if algo in ("GradientBoostingRegressor", "DecisionTreeRegressor", "RandomForestRegressor"):
        explainer = shap.TreeExplainer(estimator)
        shap_vals = np.asarray(explainer.shap_values(estimator_input), dtype=float)
        expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        return shap_vals, expected, f"SHAP TreeExplainer ({algo})"

    if algo == "LinearRegression":
        explainer = shap.LinearExplainer(estimator, background_input)
        shap_vals = np.asarray(explainer.shap_values(estimator_input), dtype=float)
        expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        return shap_vals, expected, f"SHAP LinearExplainer ({algo})"

    explainer = shap.Explainer(estimator, background_input)
    explanation = explainer(estimator_input)
    shap_vals = np.asarray(explanation.values, dtype=float)
    expected = float(np.asarray(explanation.base_values).reshape(-1)[0])
    return shap_vals, expected, f"SHAP Kernel/Permutation Explainer ({algo})"


def compute_global_shap(
    artifact: dict[str, Any],
    X_sample: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, str]:
    """Compute global SHAP feature importance and per-sample SHAP matrix."""
    estimator, estimator_input, imputed_df, algo = _prepare_explainer_inputs(artifact, X_sample)
    shap_matrix, _, method_name = _compute_shap_matrix(
        estimator, estimator_input, estimator_input, algo
    )

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)

    rows = []
    for idx, feat in enumerate(FEATURE_NAMES):
        spec = FEATURE_SPECS[feat]
        rows.append(
            {
                "feature": feat,
                "label": spec.label,
                "mean_abs_shap": float(mean_abs[idx]),
                "mean_abs_usd": float(mean_abs[idx] * PRICE_MULTIPLIER),
                "mean_shap": float(mean_signed[idx]),
            }
        )

    importance_df = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return importance_df, shap_matrix, imputed_df, method_name


def explain_single_prediction(
    artifact: dict[str, Any],
    single_row_df: pd.DataFrame,
    background_df: pd.DataFrame,
) -> LocalExplanation:
    """Explain an individual property price prediction using SHAP + plain-English drivers."""
    estimator, single_ready, single_imp_df, algo = _prepare_explainer_inputs(artifact, single_row_df)
    _, bg_ready, _, _ = _prepare_explainer_inputs(artifact, background_df)

    shap_vals, expected_medv, method_name = _compute_shap_matrix(
        estimator, single_ready, bg_ready, algo
    )
    row_shap = shap_vals[0]
    predicted_medv = float(estimator.predict(single_ready)[0])

    rows = []
    for idx, feat in enumerate(FEATURE_NAMES):
        spec = FEATURE_SPECS[feat]
        val = float(single_imp_df.iloc[0][feat])
        impact_medv = float(row_shap[idx])
        rows.append(
            {
                "feature": feat,
                "label": spec.label,
                "value": val,
                "shap_medv": impact_medv,
                "shap_usd": impact_medv * PRICE_MULTIPLIER,
                "abs_shap": abs(impact_medv),
                "direction": "Increases Price" if impact_medv >= 0 else "Decreases Price",
            }
        )

    contrib_df = (
        pd.DataFrame(rows)
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    narrative_points: list[str] = [
        f"Baseline (dataset average model expectation): {format_currency(expected_medv)} "
        f"→ Final Prediction: {format_currency(predicted_medv)}."
    ]
    for _, r in contrib_df.head(4).iterrows():
        sign = "+" if r["shap_usd"] >= 0 else "-"
        usd_abs = abs(r["shap_usd"])
        verb = "pushes the estimated value UP" if r["shap_usd"] >= 0 else "pulls the estimated value DOWN"
        narrative_points.append(
            f"**{r['label']} = {r['value']:.2f}** {verb} by **{sign}${usd_abs:,.0f}**."
        )

    return LocalExplanation(
        base_value_medv=expected_medv,
        predicted_medv=predicted_medv,
        contributions=contrib_df,
        narrative_points=narrative_points,
        method_name=method_name,
    )
