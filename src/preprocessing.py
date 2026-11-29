"""Data preprocessing, train/test splitting, and strict input feature validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_NAMES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_BOUNDS,
)
from src.logger import get_logger

logger = get_logger(__name__)


class FeatureValidationError(ValueError):
    """Raised when prediction or training features fail validation."""


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the 13 input features (X) from the MEDV target variable (y)."""
    if TARGET_COLUMN not in df.columns:
        raise FeatureValidationError(
            f"Target column '{TARGET_COLUMN}' not found in dataframe."
        )
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target BEFORE any imputation or scaling to avoid data leakage."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info(
        "Created train/test split: train=%d rows, test=%d rows (random_state=%d)",
        len(X_train),
        len(X_test),
        random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(use_scaler: bool = False) -> Pipeline:
    """Build a scikit-learn preprocessing pipeline matching the notebook logic."""
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)


def _coerce_input_to_dataframe(
    input_data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Normalize dict, sequence of dicts, or DataFrame into a DataFrame copy."""
    if isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    elif isinstance(input_data, Mapping):
        df = pd.DataFrame([dict(input_data)])
    elif isinstance(input_data, Sequence) and not isinstance(input_data, (str, bytes)):
        df = pd.DataFrame(list(input_data))
    else:
        raise FeatureValidationError(
            f"Unsupported input type '{type(input_data).__name__}'. "
            "Expected DataFrame, dict, or sequence of dicts."
        )

    if df.empty:
        raise FeatureValidationError("Input data contains 0 rows.")
    return df


def validate_and_align_features(
    input_data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    expected_features: Sequence[str] = FEATURE_NAMES,
    allow_missing: bool = True,
    strict_bounds: bool = True,
) -> pd.DataFrame:
    """Validate column presence, order, numeric dtypes, and domain bounds."""
    df = _coerce_input_to_dataframe(input_data)
    expected = list(expected_features)

    missing_cols = [col for col in expected if col not in df.columns]
    if missing_cols:
        raise FeatureValidationError(
            f"Missing required feature columns: {missing_cols}"
        )

    # Enforce exact feature ordering and ignore extraneous columns cleanly
    aligned = df[expected].copy()

    for col in expected:
        try:
            aligned[col] = pd.to_numeric(aligned[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise FeatureValidationError(
                f"Feature '{col}' must contain valid numeric values."
            ) from exc

        series = aligned[col]
        if np.isinf(series.dropna()).any():
            raise FeatureValidationError(
                f"Feature '{col}' contains infinite values."
            )

        if not allow_missing and series.isnull().any():
            raise FeatureValidationError(
                f"Feature '{col}' contains missing values when allow_missing=False."
            )

        if strict_bounds and col in VALIDATION_BOUNDS:
            low, high = VALIDATION_BOUNDS[col]
            non_null = series.dropna()
            if not non_null.empty:
                if (non_null < low).any() or (non_null > high).any():
                    raise FeatureValidationError(
                        f"Feature '{col}' has values outside valid range [{low}, {high}]."
                    )
                if col == "CHAS" and not non_null.isin([0.0, 1.0]).all():
                    raise FeatureValidationError(
                        "Feature 'CHAS' is binary and must be 0 or 1."
                    )

    return aligned
