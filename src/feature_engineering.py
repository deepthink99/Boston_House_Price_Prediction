"""Feature engineering and analytics enrichment helpers."""

from __future__ import annotations

import pandas as pd

from src.config import FEATURE_NAMES, PRICE_MULTIPLIER, TARGET_COLUMN
from src.preprocessing import validate_and_align_features


def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and return the exact 13 features consumed by the ML models."""
    return validate_and_align_features(
        df,
        expected_features=FEATURE_NAMES,
        allow_missing=True,
        strict_bounds=True,
    )


def add_analytics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich dataset with human-readable segments for EDA/analytics visualizations.

    Note: These derived columns are strictly for dashboard analytics and are never
    fed into the 13-feature prediction pipeline.
    """
    enriched = df.copy()

    if TARGET_COLUMN in enriched.columns:
        enriched["PRICE_USD"] = enriched[TARGET_COLUMN] * PRICE_MULTIPLIER

    if "CHAS" in enriched.columns:
        enriched["CHAS_LABEL"] = enriched["CHAS"].map(
            {0.0: "Non-Riverfront", 1.0: "Charles Riverfront"}
        ).fillna("Unknown")

    if "RM" in enriched.columns:
        enriched["ROOM_TIER"] = pd.cut(
            enriched["RM"],
            bins=[0.0, 5.5, 6.5, 7.5, 15.0],
            labels=[
                "Compact (<5.5 rms)",
                "Standard (5.5-6.5 rms)",
                "Spacious (6.5-7.5 rms)",
                "Luxury (7.5+ rms)",
            ],
            include_lowest=True,
        ).astype(str)

    if "RAD" in enriched.columns:
        enriched["ACCESS_TIER"] = pd.cut(
            enriched["RAD"],
            bins=[0, 4, 8, 25],
            labels=[
                "Suburban / Low Highway (RAD 1-4)",
                "Moderate Highway Access (RAD 5-8)",
                "Major Radial Beltway (RAD 24)",
            ],
            include_lowest=True,
        ).astype(str)

    if "LSTAT" in enriched.columns:
        enriched["SOCIOECONOMIC_BAND"] = pd.cut(
            enriched["LSTAT"],
            bins=[0.0, 7.5, 15.0, 25.0, 100.0],
            labels=["Affluent (<7.5%)", "Middle (7.5-15%)", "Moderate-High (15-25%)", "High LSTAT (25%+)"],
            include_lowest=True,
        ).astype(str)

    return enriched
