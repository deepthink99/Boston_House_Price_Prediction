"""Standalone reproducible model training and artifact serialization CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    EVALUATION_SUMMARY_PATH,
    FEATURE_NAMES,
    LEGACY_MODEL_PATH,
    MODEL_REGISTRY,
    PRICE_MULTIPLIER,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.evaluate import compute_regression_metrics, compute_residuals
from src.logger import get_logger
from src.preprocessing import build_preprocessor, create_train_test_split, split_features_target

logger = get_logger(__name__)


def _fit_and_evaluate_pipeline(
    model_key: str,
    estimator: Any,
    use_scaler: bool,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, dict[str, float], np.ndarray]:
    """Fit preprocessing + estimator without data leakage and evaluate on test set."""
    preprocessor = build_preprocessor(use_scaler=use_scaler)

    # Fit preprocessor strictly on X_train
    X_train_imp = pd.DataFrame(
        preprocessor.named_steps["imputer"].fit_transform(X_train),
        columns=FEATURE_NAMES,
        index=X_train.index,
    )
    X_test_imp = pd.DataFrame(
        preprocessor.named_steps["imputer"].transform(X_test),
        columns=FEATURE_NAMES,
        index=X_test.index,
    )

    if use_scaler:
        scaler = preprocessor.named_steps["scaler"]
        X_train_ready: pd.DataFrame | np.ndarray = scaler.fit_transform(X_train_imp)
        X_test_ready: pd.DataFrame | np.ndarray = scaler.transform(X_test_imp)
        steps = [
            ("imputer", preprocessor.named_steps["imputer"]),
            ("scaler", scaler),
            ("model", estimator),
        ]
    else:
        X_train_ready = X_train_imp
        X_test_ready = X_test_imp
        steps = [
            ("imputer", preprocessor.named_steps["imputer"]),
            ("model", estimator),
        ]

    estimator.fit(X_train_ready, y_train)
    y_pred = np.asarray(estimator.predict(X_test_ready), dtype=float)
    metrics = compute_regression_metrics(y_test, y_pred)

    pipeline = Pipeline(steps=steps)
    logger.info(
        "Trained %-24s | R2=%.4f | MAE=%.4f | RMSE=%.4f | MAPE=%.4f",
        model_key,
        metrics["r2"],
        metrics["mae"],
        metrics["rmse"],
        metrics["mape"],
    )
    return pipeline, metrics, y_pred


def _extract_feature_importance(pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract normalized feature importance or absolute standardized coefficients."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        raw_vals = np.asarray(model.feature_importances_, dtype=float)
        method = "tree_impurity_importance"
    elif hasattr(model, "coef_"):
        abs_coef = np.abs(np.asarray(model.coef_, dtype=float))
        total = abs_coef.sum()
        raw_vals = abs_coef / total if total > 0 else abs_coef
        method = "normalized_abs_coefficient"
    else:
        return []

    rows = [
        {"feature": feat, "importance": float(val), "method": method}
        for feat, val in zip(FEATURE_NAMES, raw_vals)
    ]
    rows.sort(key=lambda item: item["importance"], reverse=True)
    return rows


def train_all_models(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train all notebook models reproducibly, save artifacts, and export evaluation summary."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = create_train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Fit Tuned Gradient Boosting via GridSearchCV (matching notebook cell 33)
    base_imputer = build_preprocessor(use_scaler=False).named_steps["imputer"]
    X_train_imp_cv = pd.DataFrame(
        base_imputer.fit_transform(X_train),
        columns=FEATURE_NAMES,
        index=X_train.index,
    )
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
        "min_samples_split": [2, 5],
    }
    grid_search = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    grid_search.fit(X_train_imp_cv, y_train)
    best_cv_rmse = float(np.sqrt(-grid_search.best_score_))
    best_params = dict(grid_search.best_params_)
    logger.info("GridSearchCV best params: %s (CV RMSE=%.4f)", best_params, best_cv_rmse)

    estimators: dict[str, tuple[Any, dict[str, Any]]] = {
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"note": "Matches notebook final_model & boston_house_price_model.pkl"},
        ),
        "tuned_gradient_boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE, **best_params),
            {"best_params": best_params, "cv_rmse": best_cv_rmse},
        ),
        "linear_regression": (
            LinearRegression(),
            {"note": "Ordinary Least Squares with StandardScaler"},
        ),
        "decision_tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"note": "CART Decision Tree baseline"},
        ),
    }

    evaluation_models: dict[str, Any] = {}
    for model_key, (estimator, extra_meta) in estimators.items():
        cfg = MODEL_REGISTRY[model_key]
        pipeline, metrics, y_pred = _fit_and_evaluate_pipeline(
            model_key=model_key,
            estimator=estimator,
            use_scaler=cfg.requires_scaling,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
        )

        feat_importance = _extract_feature_importance(pipeline)
        residuals_df = compute_residuals(y_test, y_pred)

        artifact_payload = {
            "model_key": model_key,
            "display_name": cfg.display_name,
            "algorithm": cfg.algorithm,
            "pipeline": pipeline,
            "features": FEATURE_NAMES,
            "target_transform": None,
            "price_multiplier": PRICE_MULTIPLIER,
            "metrics": metrics,
            "metadata": {
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                **extra_meta,
            },
        }
        out_path = artifacts_dir / cfg.filename
        joblib.dump(artifact_payload, out_path)
        logger.info("Saved artifact: %s", out_path)

        evaluation_models[model_key] = {
            "model_key": model_key,
            "display_name": cfg.display_name,
            "algorithm": cfg.algorithm,
            "is_primary": cfg.is_primary,
            "description": cfg.description,
            "metrics": metrics,
            "feature_importance": feat_importance,
            "metadata": artifact_payload["metadata"],
            "test_predictions": {
                "actual": [float(v) for v in residuals_df["actual"].tolist()],
                "predicted": [float(v) for v in residuals_df["predicted"].tolist()],
                "residual": [float(v) for v in residuals_df["residual"].tolist()],
            },
        }

    # Verify parity with preserved boston_house_price_model.pkl if present
    parity_diff = None
    if LEGACY_MODEL_PATH.exists():
        legacy = joblib.load(LEGACY_MODEL_PATH)
        gb_artifact = joblib.load(artifacts_dir / MODEL_REGISTRY["gradient_boosting"].filename)
        X_test_legacy = pd.DataFrame(
            legacy["imputer"].transform(X_test),
            columns=legacy["features"],
            index=X_test.index,
        )
        legacy_preds = legacy["model"].predict(X_test_legacy)
        gb_preds = gb_artifact["pipeline"].named_steps["model"].predict(
            pd.DataFrame(
                gb_artifact["pipeline"].named_steps["imputer"].transform(X_test),
                columns=FEATURE_NAMES,
                index=X_test.index,
            )
        )
        parity_diff = float(np.max(np.abs(legacy_preds - gb_preds)))
        logger.info("Max absolute diff vs legacy .pkl on test set: %.2e", parity_diff)

    summary = {
        "dataset": {
            "path": data_path.name,
            "total_rows": int(df.shape[0]),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features": FEATURE_NAMES,
            "target": "MEDV",
            "currency_unit": "USD ($1,000s)",
        },
        "primary_model_key": "gradient_boosting",
        "legacy_pkl_max_diff": parity_diff,
        "models": evaluation_models,
    }

    summary_path = artifacts_dir / EVALUATION_SUMMARY_PATH.name
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved evaluation summary to %s", summary_path)

    return summary


if __name__ == "__main__":
    train_all_models()
