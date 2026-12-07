
from pathlib import Path
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = ROOT / "data" / "restaurants.csv"


def load_restaurants():
    """Load the unchanged restaurant reference data."""
    return pd.read_csv(RESTAURANTS_PATH)


def build_features(df, freq_counts):
    """
    Build ETA predictors using order data and restaurant attributes.

    Restaurant frequency counts must be calculated from the training
    split and passed into this function. No target-derived features
    are created here.
    """
    data = df.copy()

    # Preserve the original row index for safe alignment after the join.
    data = data.join(
        load_restaurants().set_index("restaurant_id"),
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    # Fail explicitly if an order has no matching restaurant.
    if data["cuisine"].isna().any():
        raise ValueError("Some orders have no matching restaurant record.")

    # Extract hour from the order timestamp.
    order_ts = pd.to_datetime(data["order_ts"], errors="raise")
    hour = order_ts.dt.hour

    data["order_hour"] = hour
    data["is_peak_hour"] = hour.between(19, 21).astype("int8")

    # Cyclical encoding of hour.
    import numpy as np

    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # Training-only restaurant frequency encoding.
    data["restaurant_frequency"] = (
        data["restaurant_id"].map(freq_counts).fillna(0)
    )

    # Weather interaction.
    data["is_rain"] = data["weather"].map({
    "clear": 0,
    "rain": 1,
    "heavy_rain": 1,
    })

    data["distance_rain_interaction"] = (
        data["distance_km"] * data["is_rain"]
    )

    # Distance bands. Missing distances remain missing.
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-float("inf"), 3, 8, float("inf")],
        labels=["short", "medium", "long"],
        right=True,
    )

    # Exclude identifiers, leakage fields, target, and unavailable
    # order-confirmation predictors.
    excluded_columns = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "rider_load",
    ]

    data = data.drop(columns=excluded_columns, errors="ignore")

    return data


def make_eta_validation_split(train_df):
    """
    Define the one reusable ETA validation split.

    The test set is not used here.
    """
    fit_df, validation_df = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
    )

    return fit_df.copy(), validation_df.copy()
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "is_value_outlier",
    "rating",
    "avg_prep_min",
    "price_tier",
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]
def make_linear_preprocessor():
    """Create preprocessing for linear and distance-based models."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def make_tree_preprocessor():
    """Create preprocessing for tree-based models."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )