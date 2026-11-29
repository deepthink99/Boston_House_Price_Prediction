"""Model evaluation metrics, residual diagnostics, and metric definitions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute R2, MAE, MSE, RMSE, and MAPE on original target scale ($1,000s)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    mape = float(mean_absolute_percentage_error(y_t, y_p))

    return {
        "r2": r2,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape,
    }


def compute_residuals(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Return a DataFrame of actual, predicted, residual, and error diagnostics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p
    abs_err = np.abs(residuals)
    pct_err = np.where(y_t != 0, (abs_err / np.abs(y_t)) * 100.0, np.nan)

    return pd.DataFrame(
        {
            "actual": y_t,
            "predicted": y_p,
            "residual": residuals,
            "abs_error": abs_err,
            "pct_error": pct_err,
        }
    )


def get_metric_definitions() -> list[dict[str, Any]]:
    """Return plain-English explanations of regression evaluation metrics."""
    return [
        {
            "metric": "R² Score (Coefficient of Determination)",
            "formula": "1 - SS_res / SS_tot",
            "interpretation": (
                "Proportion of variance in house prices explained by the model. "
                "1.00 indicates a perfect fit; 0.90 means 90% of price variance is captured."
            ),
        },
        {
            "metric": "MAE (Mean Absolute Error)",
            "formula": "mean(|y_actual - y_pred|)",
            "interpretation": (
                "Average absolute dollar error across predictions. Less sensitive to extreme "
                "outliers than RMSE and directly interpretable in $1,000s (e.g., 1.92 = $1,922)."
            ),
        },
        {
            "metric": "RMSE (Root Mean Squared Error)",
            "formula": "sqrt(mean((y_actual - y_pred)^2))",
            "interpretation": (
                "Square root of average squared errors. Penalizes large valuation misses more "
                "heavily than MAE, measured in the same units as MEDV ($1,000s)."
            ),
        },
        {
            "metric": "MAPE (Mean Absolute Percentage Error)",
            "formula": "mean(|y_actual - y_pred| / |y_actual|)",
            "interpretation": (
                "Average percentage error relative to the actual property price. Useful for "
                "comparing accuracy across low- and high-value homes."
            ),
        },
    ]
