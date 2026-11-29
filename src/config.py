"""Central configuration, paths, feature specifications, and model registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Cross-platform project paths using pathlib
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = PROJECT_ROOT / "HousingData.csv"
LEGACY_MODEL_PATH: Path = PROJECT_ROOT / "boston_house_price_model.pkl"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
EVALUATION_SUMMARY_PATH: Path = ARTIFACTS_DIR / "evaluation_summary.json"
NOTEBOOK_PATH: Path = PROJECT_ROOT / "Boston_House_Price_Prediction.ipynb"

# Dataset & Modeling Constants (matching original notebook)
TARGET_COLUMN: str = "MEDV"
PRICE_MULTIPLIER: float = 1000.0  # MEDV is expressed in $1,000 USD
CURRENCY_SYMBOL: str = "$"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

FEATURE_NAMES: list[str] = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "B",
    "LSTAT",
]


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata and validation constraints for a single input feature."""

    name: str
    label: str
    category: str
    description: str
    min_val: float
    max_val: float
    default_val: float
    step: float
    dtype: Literal["float", "int", "binary"] = "float"
    unit: str = ""
    allowed_values: tuple[int, ...] | None = None


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "RM": FeatureSpec(
        name="RM",
        label="Average Rooms per Dwelling (RM)",
        category="Property Characteristics",
        description="Average number of rooms per dwelling in the tract.",
        min_val=3.0,
        max_val=9.5,
        default_val=6.21,
        step=0.05,
        dtype="float",
        unit="rooms",
    ),
    "AGE": FeatureSpec(
        name="AGE",
        label="Pre-1940 Units Share (AGE)",
        category="Property Characteristics",
        description="Proportion of owner-occupied units built prior to 1940.",
        min_val=0.0,
        max_val=100.0,
        default_val=76.8,
        step=0.5,
        dtype="float",
        unit="%",
    ),
    "CHAS": FeatureSpec(
        name="CHAS",
        label="Charles River Frontage (CHAS)",
        category="Property Characteristics",
        description="1 if the tract bounds the Charles River; 0 otherwise.",
        min_val=0.0,
        max_val=1.0,
        default_val=0.0,
        step=1.0,
        dtype="binary",
        unit="binary",
        allowed_values=(0, 1),
    ),
    "CRIM": FeatureSpec(
        name="CRIM",
        label="Per Capita Crime Rate (CRIM)",
        category="Neighborhood & Safety",
        description="Per capita crime rate by town.",
        min_val=0.0,
        max_val=90.0,
        default_val=0.25,
        step=0.05,
        dtype="float",
        unit="rate",
    ),
    "LSTAT": FeatureSpec(
        name="LSTAT",
        label="Lower-Status Population Share (LSTAT)",
        category="Neighborhood & Safety",
        description="Percentage of lower-status population in the neighborhood.",
        min_val=1.0,
        max_val=40.0,
        default_val=11.43,
        step=0.25,
        dtype="float",
        unit="%",
    ),
    "PTRATIO": FeatureSpec(
        name="PTRATIO",
        label="Pupil-Teacher Ratio (PTRATIO)",
        category="Neighborhood & Safety",
        description="Pupil-teacher ratio by town.",
        min_val=12.0,
        max_val=23.0,
        default_val=19.05,
        step=0.1,
        dtype="float",
        unit="ratio",
    ),
    "ZN": FeatureSpec(
        name="ZN",
        label="Residential Zoning Share (ZN)",
        category="Zoning & Environment",
        description="Proportion of residential land zoned for lots over 25,000 sq.ft.",
        min_val=0.0,
        max_val=100.0,
        default_val=0.0,
        step=1.0,
        dtype="float",
        unit="%",
    ),
    "INDUS": FeatureSpec(
        name="INDUS",
        label="Non-Retail Business Acres (INDUS)",
        category="Zoning & Environment",
        description="Proportion of non-retail business acres per town.",
        min_val=0.0,
        max_val=30.0,
        default_val=9.69,
        step=0.25,
        dtype="float",
        unit="%",
    ),
    "NOX": FeatureSpec(
        name="NOX",
        label="Nitric Oxides Concentration (NOX)",
        category="Zoning & Environment",
        description="Nitric oxides concentration (parts per 10 million).",
        min_val=0.35,
        max_val=0.90,
        default_val=0.538,
        step=0.005,
        dtype="float",
        unit="pp10m",
    ),
    "DIS": FeatureSpec(
        name="DIS",
        label="Employment Center Distance (DIS)",
        category="Location, Access & Tax",
        description="Weighted distances to five Boston employment centers.",
        min_val=1.0,
        max_val=13.0,
        default_val=3.21,
        step=0.1,
        dtype="float",
        unit="index",
    ),
    "RAD": FeatureSpec(
        name="RAD",
        label="Highway Accessibility Index (RAD)",
        category="Location, Access & Tax",
        description="Index of accessibility to radial highways (1-24).",
        min_val=1.0,
        max_val=24.0,
        default_val=5.0,
        step=1.0,
        dtype="int",
        unit="index",
    ),
    "TAX": FeatureSpec(
        name="TAX",
        label="Property Tax Rate (TAX)",
        category="Location, Access & Tax",
        description="Full-value property-tax rate per $10,000.",
        min_val=150.0,
        max_val=750.0,
        default_val=330.0,
        step=5.0,
        dtype="int",
        unit="$ / $10k",
    ),
    "B": FeatureSpec(
        name="B",
        label="Demographic Index (B)",
        category="Location, Access & Tax",
        description="1000(Bk - 0.63)^2 where Bk is the proportion of Black residents (historical 1978 census feature).",
        min_val=0.0,
        max_val=400.0,
        default_val=391.44,
        step=1.0,
        dtype="float",
        unit="index",
    ),
}

# Logical bounds used during programmatic input validation
# Wider than UI slider min/max where valid real-world inputs can exist,
# while still catching impossible values (e.g., negative crime/rooms, CHAS != 0/1).
VALIDATION_BOUNDS: dict[str, tuple[float, float]] = {
    "CRIM": (0.0, 150.0),
    "ZN": (0.0, 100.0),
    "INDUS": (0.0, 100.0),
    "CHAS": (0.0, 1.0),
    "NOX": (0.0, 2.0),
    "RM": (1.0, 20.0),
    "AGE": (0.0, 100.0),
    "DIS": (0.1, 50.0),
    "RAD": (1.0, 24.0),
    "TAX": (1.0, 2000.0),
    "PTRATIO": (1.0, 50.0),
    "B": (0.0, 400.0),
    "LSTAT": (0.0, 100.0),
}


@dataclass(frozen=True)
class ModelConfig:
    """Configuration entry for each supported model."""

    key: str
    display_name: str
    filename: str
    algorithm: str
    requires_scaling: bool
    is_primary: bool
    description: str


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "gradient_boosting": ModelConfig(
        key="gradient_boosting",
        display_name="Gradient Boosting Regressor (Primary)",
        filename="gradient_boosting.joblib",
        algorithm="GradientBoostingRegressor",
        requires_scaling=False,
        is_primary=True,
        description="Default Gradient Boosting model matching boston_house_price_model.pkl (highest test R² = 0.8999).",
    ),
    "tuned_gradient_boosting": ModelConfig(
        key="tuned_gradient_boosting",
        display_name="Tuned Gradient Boosting (GridSearchCV)",
        filename="tuned_gradient_boosting.joblib",
        algorithm="GradientBoostingRegressor",
        requires_scaling=False,
        is_primary=False,
        description="5-fold GridSearchCV tuned Gradient Boosting (n_estimators=200, lr=0.05, max_depth=3).",
    ),
    "linear_regression": ModelConfig(
        key="linear_regression",
        display_name="Linear Regression (Scaled)",
        filename="linear_regression.joblib",
        algorithm="LinearRegression",
        requires_scaling=True,
        is_primary=False,
        description="Ordinary Least Squares linear baseline with median imputation and StandardScaler.",
    ),
    "decision_tree": ModelConfig(
        key="decision_tree",
        display_name="Decision Tree Regressor",
        filename="decision_tree.joblib",
        algorithm="DecisionTreeRegressor",
        requires_scaling=False,
        is_primary=False,
        description="Single CART Decision Tree baseline (random_state=42).",
    ),
}


def format_currency(medv_value: float, include_decimals: bool = False) -> str:
    """Format a MEDV target value (in $1,000s) into US dollars."""
    usd = float(medv_value) * PRICE_MULTIPLIER
    if include_decimals:
        return f"{CURRENCY_SYMBOL}{usd:,.2f}"
    return f"{CURRENCY_SYMBOL}{usd:,.0f}"
