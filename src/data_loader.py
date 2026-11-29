"""Dataset loading and schema validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_PATH, FEATURE_NAMES, PRICE_MULTIPLIER, TARGET_COLUMN
from src.logger import get_logger

logger = get_logger(__name__)


class DatasetValidationError(ValueError):
    """Raised when the input dataset fails schema or integrity validation."""


def validate_dataset_schema(df: pd.DataFrame) -> None:
    """Validate that the loaded dataset has required columns, non-empty rows, and numeric types."""
    if df is None or df.empty:
        raise DatasetValidationError("Dataset is empty or could not be parsed.")

    required_columns = FEATURE_NAMES + [TARGET_COLUMN]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Dataset is missing required columns: {missing_cols}"
        )

    if df[TARGET_COLUMN].isnull().any():
        null_count = int(df[TARGET_COLUMN].isnull().sum())
        raise DatasetValidationError(
            f"Target column '{TARGET_COLUMN}' contains {null_count} missing values."
        )

    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DatasetValidationError(
                f"Column '{col}' must be numeric, got {df[col].dtype}."
            )


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the Boston Housing dataset from CSV and validate its schema."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path)
    validate_dataset_schema(df)

    # Enforce canonical column ordering
    ordered_cols = FEATURE_NAMES + [TARGET_COLUMN]
    df = df[ordered_cols].copy()

    logger.info(
        "Loaded dataset: %d rows x %d columns (%d missing feature cells)",
        df.shape[0],
        df.shape[1],
        int(df[FEATURE_NAMES].isnull().sum().sum()),
    )
    return df


def get_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real descriptive statistics for the dataset."""
    missing_by_col = {
        col: int(count) for col, count in df.isnull().sum().items() if count > 0
    }
    target = df[TARGET_COLUMN]
    return {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "n_features": len(FEATURE_NAMES),
        "n_duplicates": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isnull().sum().sum()),
        "missing_by_column": missing_by_col,
        "target_min_usd": float(target.min() * PRICE_MULTIPLIER),
        "target_max_usd": float(target.max() * PRICE_MULTIPLIER),
        "target_mean_usd": float(target.mean() * PRICE_MULTIPLIER),
        "target_median_usd": float(target.median() * PRICE_MULTIPLIER),
        "target_std_usd": float(target.std() * PRICE_MULTIPLIER),
    }
