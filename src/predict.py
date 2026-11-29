"""Model loading, target inverse transformation, and validated prediction pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    FEATURE_NAMES,
    LEGACY_MODEL_PATH,
    MODEL_REGISTRY,
    PRICE_MULTIPLIER,
    format_currency,
)
from src.logger import get_logger
from src.preprocessing import FeatureValidationError, validate_and_align_features

logger = get_logger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a serialized model artifact cannot be loaded or is invalid."""


@dataclass
class PredictionResult:
    """Structured prediction output returned by the inference pipeline."""

    predicted_medv: float
    predicted_usd: float
    formatted_price: str
    model_key: str
    model_name: str
    imputed_features: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def inverse_transform_target(
    raw_prediction: float | np.ndarray,
    target_transform: str | None = None,
) -> float | np.ndarray:
    """Reverse any target transformation applied during training.

    Supports:
    - None / "none": identity (used by Boston Housing MEDV models)
    - "log": np.exp(raw_prediction)
    - "log1p": np.expm1(raw_prediction)
    """
    if target_transform in (None, "", "none"):
        return raw_prediction
    if target_transform == "log":
        return np.exp(raw_prediction)
    if target_transform == "log1p":
        return np.expm1(raw_prediction)
    raise ValueError(f"Unsupported target_transform: '{target_transform}'")


def _normalize_loaded_artifact(
    raw_obj: Any,
    model_key: str,
    display_name: str,
) -> dict[str, Any]:
    """Normalize both new Pipeline bundles and legacy dict pickles into one uniform contract."""
    if not isinstance(raw_obj, dict):
        raise ModelLoadError(
            f"Model artifact for '{model_key}' must be a dict, got {type(raw_obj).__name__}."
        )

    features = list(raw_obj.get("features", FEATURE_NAMES))
    target_transform = raw_obj.get("target_transform", None)
    price_multiplier = float(raw_obj.get("price_multiplier", PRICE_MULTIPLIER))

    # Case 1: Unified sklearn Pipeline stored in "pipeline"
    if "pipeline" in raw_obj and isinstance(raw_obj["pipeline"], Pipeline):
        pipeline = raw_obj["pipeline"]
    # Case 2: Legacy notebook format {"model": estimator, "imputer": SimpleImputer, "features": [...]}
    elif "model" in raw_obj and "imputer" in raw_obj:
        pipeline = Pipeline(
            steps=[
                ("imputer", raw_obj["imputer"]),
                ("model", raw_obj["model"]),
            ]
        )
    elif "model" in raw_obj and isinstance(raw_obj["model"], Pipeline):
        pipeline = raw_obj["model"]
    else:
        raise ModelLoadError(
            f"Artifact for '{model_key}' does not contain a valid pipeline or model+imputer."
        )

    return {
        "model_key": model_key,
        "display_name": raw_obj.get("display_name", display_name),
        "pipeline": pipeline,
        "features": features,
        "target_transform": target_transform,
        "price_multiplier": price_multiplier,
        "metrics": raw_obj.get("metrics", {}),
        "metadata": raw_obj.get("metadata", {}),
    }


def load_model_artifact(
    model_key: str = "gradient_boosting",
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    legacy_path: Path | str = LEGACY_MODEL_PATH,
    fallback_to_legacy: bool = True,
) -> dict[str, Any]:
    """Load a trained model artifact cleanly from disk without retraining."""
    if model_key == "legacy_pkl":
        target_path = Path(legacy_path)
        display_name = "Legacy Notebook Gradient Boosting (.pkl)"
    elif model_key in MODEL_REGISTRY:
        cfg = MODEL_REGISTRY[model_key]
        target_path = Path(artifacts_dir) / cfg.filename
        display_name = cfg.display_name
        if not target_path.exists() and fallback_to_legacy and model_key == "gradient_boosting":
            logger.warning(
                "Artifact %s not found; falling back to legacy pickle %s",
                target_path,
                legacy_path,
            )
            target_path = Path(legacy_path)
    else:
        raise ModelLoadError(f"Unknown model key: '{model_key}'")

    if not target_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {target_path}")

    try:
        raw_obj = joblib.load(target_path)
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to deserialize model artifact at {target_path}: {exc}"
        ) from exc

    normalized = _normalize_loaded_artifact(raw_obj, model_key, display_name)
    logger.info("Loaded model artifact '%s' from %s", model_key, target_path)
    return normalized


def transform_features_for_pipeline(
    pipeline: Pipeline,
    validated_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Apply preprocessing steps cleanly while preserving feature DataFrame column names."""
    features = list(validated_df.columns)
    X_current: pd.DataFrame | np.ndarray = validated_df

    # Step through preprocessing stages explicitly so imputed DataFrame retains column names
    # (prevents sklearn UserWarning on feature names when estimator was fit with DataFrame).
    if "imputer" in pipeline.named_steps:
        imputed_arr = pipeline.named_steps["imputer"].transform(X_current)
        imputed_df = pd.DataFrame(imputed_arr, columns=features, index=validated_df.index)
    else:
        imputed_df = validated_df.copy()

    if "scaler" in pipeline.named_steps:
        estimator_input: pd.DataFrame | np.ndarray = pipeline.named_steps["scaler"].transform(
            imputed_df
        )
    else:
        estimator_input = imputed_df

    return imputed_df, estimator_input


def predict_batch(
    input_data: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model_key: str = "gradient_boosting",
    artifact: dict[str, Any] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Run validated batch inference and apply any required target inverse transform."""
    loaded = artifact or load_model_artifact(model_key=model_key)
    expected_features = loaded["features"]
    pipeline: Pipeline = loaded["pipeline"]
    target_transform = loaded.get("target_transform")

    validated_df = validate_and_align_features(
        input_data,
        expected_features=expected_features,
        allow_missing=True,
        strict_bounds=True,
    )

    imputed_df, estimator_input = transform_features_for_pipeline(pipeline, validated_df)
    estimator = pipeline.named_steps["model"]
    raw_preds = np.asarray(estimator.predict(estimator_input), dtype=float)
    preds = np.asarray(inverse_transform_target(raw_preds, target_transform), dtype=float)
    return preds, imputed_df


def predict_house_price(
    input_data: Mapping[str, Any] | pd.DataFrame,
    model_key: str = "gradient_boosting",
    artifact: dict[str, Any] | None = None,
) -> PredictionResult:
    """Predict a single house price with full input validation and USD formatting."""
    loaded = artifact or load_model_artifact(model_key=model_key)
    validated_df = validate_and_align_features(
        input_data,
        expected_features=loaded["features"],
        allow_missing=True,
        strict_bounds=True,
    )
    if len(validated_df) != 1:
        raise FeatureValidationError(
            f"predict_house_price expects 1 row, received {len(validated_df)}. Use predict_batch for multiple rows."
        )

    warnings: list[str] = []
    missing_cols = [col for col in validated_df.columns if validated_df[col].isnull().any()]
    if missing_cols:
        warnings.append(
            f"Missing values detected in {missing_cols}; imputed using training median."
        )

    preds, imputed_df = predict_batch(validated_df, model_key=model_key, artifact=loaded)
    pred_medv = float(preds[0])
    pred_usd = pred_medv * float(loaded.get("price_multiplier", PRICE_MULTIPLIER))

    if pred_medv >= 50.0:
        warnings.append(
            "Predicted value meets or exceeds the $50,000 dataset ceiling (MEDV was censored at 50.0 in the 1978 Boston Census)."
        )
    elif pred_medv < 5.0:
        warnings.append(
            "Predicted value is below the historical $5,000 dataset floor."
        )

    return PredictionResult(
        predicted_medv=pred_medv,
        predicted_usd=pred_usd,
        formatted_price=format_currency(pred_medv, include_decimals=False),
        model_key=loaded["model_key"],
        model_name=loaded["display_name"],
        imputed_features=imputed_df,
        warnings=warnings,
    )
