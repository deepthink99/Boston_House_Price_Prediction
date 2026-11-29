"""Interactive Plotly charts for analytics, model performance, and SHAP explainability."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import FEATURE_NAMES, PRICE_MULTIPLIER, TARGET_COLUMN

PALETTE = {
    "navy": "#1E4D7B",
    "teal": "#0F766E",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#475569",
    "light_grid": "#E2E8F0",
}


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply consistent typography, margins, and grid styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A")),
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=25, t=55, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=PALETTE["light_grid"], zerolinecolor=PALETTE["light_grid"])
    fig.update_yaxes(gridcolor=PALETTE["light_grid"], zerolinecolor=PALETTE["light_grid"])
    return fig


def plot_price_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram + box marginal of property prices in USD."""
    fig = px.histogram(
        df,
        x="PRICE_USD",
        nbins=30,
        marginal="box",
        color_discrete_sequence=[PALETTE["navy"]],
        labels={"PRICE_USD": "Median Home Value (USD)"},
    )
    fig.update_traces(marker_line_width=1, marker_line_color="#FFFFFF", selector=dict(type="histogram"))
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, "House Price Distribution (USD)", height=430)


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap across features and MEDV."""
    cols = FEATURE_NAMES + [TARGET_COLUMN]
    corr = df[cols].corr(numeric_only=True).round(2)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return _apply_clean_layout(fig, "Feature Correlation Matrix (Pearson r)", height=560)


def plot_rooms_vs_price(df: pd.DataFrame) -> go.Figure:
    """Living space proxy (RM) vs house price scatter with OLS trendline."""
    fig = px.scatter(
        df,
        x="RM",
        y="PRICE_USD",
        color="CHAS_LABEL",
        color_discrete_map={
            "Non-Riverfront": PALETTE["navy"],
            "Charles Riverfront": PALETTE["teal"],
            "Unknown": PALETTE["amber"],
        },
        hover_data=["LSTAT", "CRIM", "TAX", "AGE"],
        labels={
            "RM": "Average Rooms per Dwelling (RM)",
            "PRICE_USD": "Median Home Value (USD)",
            "CHAS_LABEL": "River Frontage",
        },
        opacity=0.82,
    )
    # Add simple OLS line using numpy to avoid statsmodels dependency
    valid = df[["RM", "PRICE_USD"]].dropna()
    if len(valid) >= 2:
        slope, intercept = np.polyfit(valid["RM"], valid["PRICE_USD"], 1)
        x_line = np.linspace(valid["RM"].min(), valid["RM"].max(), 50)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name="Linear Trend",
                line=dict(color=PALETTE["coral"], width=2, dash="dash"),
            )
        )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, "Living Space Proxy (Rooms) vs. House Price", height=440)


def plot_lstat_vs_price(df: pd.DataFrame) -> go.Figure:
    """Lower-status population share vs house price scatter."""
    fig = px.scatter(
        df.dropna(subset=["LSTAT"]),
        x="LSTAT",
        y="PRICE_USD",
        color="ROOM_TIER",
        hover_data=["RM", "CRIM", "PTRATIO"],
        labels={
            "LSTAT": "Lower-Status Population (%)",
            "PRICE_USD": "Median Home Value (USD)",
            "ROOM_TIER": "Room Tier",
        },
        opacity=0.82,
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, "Neighborhood Socioeconomic Index (LSTAT) vs. Price", height=440)


def plot_group_price_comparison(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    x_label: str,
) -> go.Figure:
    """Box plot comparing house prices across neighborhood/property tiers."""
    fig = px.box(
        df,
        x=group_col,
        y="PRICE_USD",
        color=group_col,
        points="outliers",
        labels={group_col: x_label, "PRICE_USD": "Median Home Value (USD)"},
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(fig, title, height=430)


def plot_model_comparison(models_dict: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing R2, MAE, and RMSE across trained models."""
    rows = []
    for m in models_dict.values():
        rows.append(
            {
                "Model": m["display_name"].replace(" (Primary)", "").replace(" (GridSearchCV)", " (Tuned)"),
                "R² Score": m["metrics"]["r2"],
                "MAE ($1k)": m["metrics"]["mae"],
                "RMSE ($1k)": m["metrics"]["rmse"],
            }
        )
    comp_df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="R² Score", x=comp_df["Model"], y=comp_df["R² Score"], marker_color=PALETTE["teal"]))
    fig.add_trace(go.Bar(name="MAE ($1k)", x=comp_df["Model"], y=comp_df["MAE ($1k)"], marker_color=PALETTE["navy"]))
    fig.add_trace(go.Bar(name="RMSE ($1k)", x=comp_df["Model"], y=comp_df["RMSE ($1k)"], marker_color=PALETTE["amber"]))
    fig.update_layout(barmode="group")
    return _apply_clean_layout(fig, "Model Performance Comparison (Test Set)", height=430)


def plot_actual_vs_predicted(actual: list[float], predicted: list[float], model_name: str) -> go.Figure:
    """Actual vs predicted scatter plot in USD with 45-degree ideal line."""
    act_usd = np.asarray(actual) * PRICE_MULTIPLIER
    pred_usd = np.asarray(predicted) * PRICE_MULTIPLIER
    min_v = float(min(act_usd.min(), pred_usd.min()))
    max_v = float(max(act_usd.max(), pred_usd.max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=act_usd,
            y=pred_usd,
            mode="markers",
            name="Test Tracts",
            marker=dict(color=PALETTE["navy"], size=8, opacity=0.8),
            hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[min_v, max_v],
            y=[min_v, max_v],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=PALETTE["coral"], width=2, dash="dash"),
        )
    )
    fig.update_xaxes(title="Actual Price (USD)", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title="Predicted Price (USD)", tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, f"Actual vs. Predicted Prices — {model_name}", height=430)


def plot_residuals(actual: list[float], predicted: list[float], model_name: str) -> go.Figure:
    """Residual distribution histogram in USD."""
    res_usd = (np.asarray(actual) - np.asarray(predicted)) * PRICE_MULTIPLIER
    fig = px.histogram(
        x=res_usd,
        nbins=24,
        marginal="box",
        color_discrete_sequence=[PALETTE["teal"]],
        labels={"x": "Prediction Residual: Actual − Predicted (USD)"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["coral"])
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, f"Residual Error Distribution — {model_name}", height=430)


def plot_feature_importance(feat_imp: list[dict[str, Any]], model_name: str) -> go.Figure:
    """Horizontal bar chart of model feature importance."""
    df_imp = pd.DataFrame(feat_imp).sort_values("importance", ascending=True)
    fig = px.bar(
        df_imp,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Blues",
        labels={"importance": "Relative Importance", "feature": "Feature"},
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_clean_layout(fig, f"Model Feature Importance — {model_name}", height=440)


def plot_global_shap_bar(importance_df: pd.DataFrame) -> go.Figure:
    """Global mean |SHAP| impact in USD."""
    ordered = importance_df.sort_values("mean_abs_usd", ascending=True)
    fig = px.bar(
        ordered,
        x="mean_abs_usd",
        y="feature",
        orientation="h",
        color="mean_abs_usd",
        color_continuous_scale="Teal",
        hover_data=["label"],
        labels={"mean_abs_usd": "Mean |SHAP Impact| (USD)", "feature": "Feature"},
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(coloraxis_showscale=False)
    return _apply_clean_layout(fig, "Global SHAP Feature Importance (Mean |Impact| in USD)", height=450)


def plot_shap_beeswarm(shap_matrix: np.ndarray, imputed_df: pd.DataFrame, top_features: list[str]) -> go.Figure:
    """Interactive Plotly beeswarm-style summary of SHAP impacts across test properties."""
    fig = go.Figure()
    rng = np.random.default_rng(42)

    for idx, feat in enumerate(reversed(top_features)):
        col_idx = FEATURE_NAMES.index(feat)
        vals = imputed_df[feat].to_numpy(dtype=float)
        shap_usd = shap_matrix[:, col_idx] * PRICE_MULTIPLIER
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm_vals = (vals - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(vals)
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))

        fig.add_trace(
            go.Scatter(
                x=shap_usd,
                y=np.full(len(vals), idx, dtype=float) + jitter,
                mode="markers",
                name=feat,
                showlegend=False,
                marker=dict(
                    size=6,
                    color=norm_vals,
                    colorscale="RdBu_r",
                    cmin=0,
                    cmax=1,
                    opacity=0.78,
                    colorbar=dict(title="Feature<br>Value<br>(Low→High)") if idx == len(top_features) - 1 else None,
                ),
                customdata=np.column_stack([vals]),
                hovertemplate=f"<b>{feat}</b> = %{{customdata[0]:.2f}}<br>SHAP Impact: $%{{x:,.0f}}<extra></extra>",
            )
        )

    fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["slate"])
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(top_features))),
        ticktext=list(reversed(top_features)),
    )
    fig.update_xaxes(title="SHAP Impact on House Price (USD)", tickprefix="$", tickformat=",.0f")
    return _apply_clean_layout(fig, "Global SHAP Impact Distribution (Test Set)", height=480)


def plot_local_shap_contributions(contrib_df: pd.DataFrame, predicted_usd: float) -> go.Figure:
    """Horizontal diverging bar chart showing positive vs negative SHAP contributions for one home."""
    ordered = contrib_df.sort_values("abs_shap", ascending=True)
    colors = [PALETTE["teal"] if v >= 0 else PALETTE["coral"] for v in ordered["shap_usd"]]
    fig = go.Figure(
        go.Bar(
            x=ordered["shap_usd"],
            y=[f"{r['feature']} ({r['value']:.2f})" for _, r in ordered.iterrows()],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>Impact: $%{x:+,.0f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=PALETTE["slate"])
    fig.update_xaxes(title="Contribution to Price vs. Baseline (USD)", tickprefix="$", tickformat="+,.0f")
    return _apply_clean_layout(
        fig,
        f"Local Feature Contributions (Predicted Price: ${predicted_usd:,.0f})",
        height=440,
    )
