"""Feature engineering for the Order-Sense-AI platform.

Part B Stage 1: ETA regression features.

`build_features` is stateless apart from `freq_counts`. It also joins the
reference tables, so the saved pipeline accepts the raw 17-column order rows
of `data/train.csv` / `data/test.csv` directly (imputation happens later in
the scikit-learn preprocessing step).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Columns from the merged imputed training frame that we will use / exclude
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
ID_COLUMNS = ("order_id", "customer_id", "restaurant_id")
LEAKY_COLUMNS = ("refund_issued", TARGET_ETA, TARGET_CANCEL)

# Categorical columns that need one-hot encoding
CATEGORICAL_COLS = (
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
)

# Numeric columns that need scaling / imputation
NUMERIC_COLS = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "rating",
    "avg_prep_min",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
    "promo_used",
)

# The ETA validation split (80/20 of training data, seed 42)
ETA_VAL_SEED = 42
ETA_VAL_TEST_SIZE = 0.2

# Columns supplied by the reference join; if they are absent the join runs.
_RESTAURANT_COLUMNS = ("cuisine", "rating", "avg_prep_min", "price_tier")
_CUSTOMER_COLUMNS = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)


def compute_restaurant_freq_counts(train: pd.DataFrame) -> dict[int, int]:
    """Compute {restaurant_id: training_order_count} from the training split."""
    return train["restaurant_id"].value_counts().to_dict()


def train_sha256() -> str:
    """SHA-256 hash of data/train.csv (64 hex chars)."""
    path = DATA_DIR / "train.csv"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _load_restaurants() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "restaurants.csv")


@lru_cache(maxsize=1)
def _load_customers() -> pd.DataFrame:
    # orders.csv already carries `city`; drop the duplicate to avoid city_x/city_y
    return pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"])


def _join_reference_tables(df: pd.DataFrame) -> pd.DataFrame:
    """Attach restaurant and customer attributes when they are not present.

    The left merge preserves row order, so predictions stay aligned with the
    input frame. Each order maps to exactly one restaurant and one customer.
    """
    if any(col not in df.columns for col in _RESTAURANT_COLUMNS):
        df = df.merge(
            _load_restaurants(), on="restaurant_id", how="left", validate="many_to_one"
        )
    if any(col not in df.columns for col in _CUSTOMER_COLUMNS):
        df = df.merge(
            _load_customers(), on="customer_id", how="left", validate="many_to_one"
        )
    return df


def build_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    """Add engineered features to an order-grain frame.

    Steps: (a) join restaurants.csv / customers.csv, (b) hour and peak-hour flag,
    (c) cyclical hour, (d) restaurant frequency encoding via `freq_counts`,
    (e) distance x rain interaction and a distance-band bin.

    This function is stateless except for the `freq_counts` dictionary, which is
    computed once on the training set and passed in at pipeline construction
    time. It travels inside the pickled pipeline via
    FunctionTransformer(kw_args={"freq_counts": freq_counts}).
    """
    out = _join_reference_tables(df.copy())

    # --- (b) hour and peak-hour flag from order_ts ---
    ts = pd.to_datetime(out["order_ts"])
    out["order_hour"] = ts.dt.hour
    out["is_peak_hour"] = ts.dt.hour.between(19, 21).astype(int)

    # --- (c) cyclical encoding of hour ---
    hour = out["order_hour"].astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # --- (d) frequency-encode restaurant_id (unseen ids -> 0) ---
    out["restaurant_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # --- (e) interaction feature: distance * rain indicator ---
    rain_indicator = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * rain_indicator

    # --- (e) binned feature: distance bands (missing kept as its own level) ---
    dist = out["distance_km"]
    out["distance_band"] = pd.cut(
        dist,
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
        right=False,
    )
    out["distance_band"] = (
        out["distance_band"].cat.add_categories("missing").fillna("missing")
    )

    return out


def make_preprocessing_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    drop_first: bool = True,
) -> ColumnTransformer:
    """ColumnTransformer: impute -> scale numeric, impute -> one-hot categorical."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) for the preprocessor.

    These are the columns that exist AFTER build_features runs.
    """
    numeric = [
        c
        for c in (
            *NUMERIC_COLS,
            "order_hour",
            "is_peak_hour",
            "hour_sin",
            "hour_cos",
            "restaurant_freq",
            "distance_x_rain",
        )
        if c in df.columns
    ]
    categorical = [c for c in (*CATEGORICAL_COLS, "distance_band") if c in df.columns]
    return numeric, categorical


def make_eta_validation_split(
    train: pd.DataFrame, test_size: float = ETA_VAL_TEST_SIZE, seed: int = ETA_VAL_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 random split of the training set for ETA validation.

    Used by Random Forest (OOB vs validation), XGBoost early stopping,
    and every val_rmse in the experiment log. Models are fitted on the 80%
    part only; the 20% part is never used for fitting or tuning.
    """
    from sklearn.model_selection import train_test_split

    tr, val = train_test_split(train, test_size=test_size, random_state=seed)
    return tr.reset_index(drop=True), val.reset_index(drop=True)


def check_linear_design_rank(
    preprocessor: ColumnTransformer, X_train: pd.DataFrame
) -> tuple[int, int]:
    """Fit preprocessor on X_train, return (rank, n_cols_with_intercept)."""
    X_trans = preprocessor.fit_transform(X_train)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_with_intercept = np.column_stack([np.ones(len(X_trans)), X_trans])
    rank = np.linalg.matrix_rank(X_with_intercept)
    return rank, X_with_intercept.shape[1]


# Leakage register for the report: every orders.csv column excluded from the
# feature set, plus the two quote-time availability decisions.
LEAKAGE_REGISTER = [
    {
        "column": "order_id",
        "reason": "identifier memorises rows",
        "decision": "excluded",
    },
    {
        "column": "customer_id",
        "reason": "identifier memorises rows (its attributes arrive via customers.csv)",
        "decision": "excluded",
    },
    {
        "column": "restaurant_id",
        "reason": "identifier memorises rows (frequency-encoded instead)",
        "decision": "excluded",
    },
    {
        "column": "order_ts",
        "reason": "raw timestamp; replaced by order_hour, is_peak_hour, hour_sin/cos",
        "decision": "excluded",
    },
    {
        "column": "cancelled",
        "reason": "cancellation target (leaks outcome)",
        "decision": "excluded",
    },
    {
        "column": "refund_issued",
        "reason": "post-outcome leak (r=0.92 with cancelled)",
        "decision": "excluded",
    },
    {
        "column": "is_value_outlier",
        "reason": "Part A audit flag derived from the value/target distribution; not available at quote time",
        "decision": "excluded",
    },
    {
        "column": "delivery_time_min",
        "reason": "ETA target itself",
        "decision": "excluded",
    },
    {
        "column": "prep_time_min",
        "reason": "known at quote time (restaurant's prep estimate)",
        "decision": "kept",
    },
    {
        "column": "rider_load",
        "reason": "known at quote time (live dispatch load)",
        "decision": "kept",
    },
]
