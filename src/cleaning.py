"""Cleaning, validation and splitting for the Order Intelligence Platform.

Part A of the brief: load the deliberately dirty ``data/orders.csv``, normalise
it, drop exact duplicates and impossible rows, and split into the train/test
pair that every later part reuses verbatim.

Design notes
------------
* Every function is pure: inputs are never mutated and nothing runs at import.
* The reference counts quoted in the brief are module constants and are
  asserted, so a change in the data (or in pandas' parser defaults) fails
  loudly instead of silently shifting Part B-E results.
* ``refund_issued`` is retained for the audit - it is a post-outcome leak - and
  is listed in :data:`LEAKY_COLUMNS`; it must never reach a feature matrix.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ORDERS_PATH = DATA_DIR / "orders.csv"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

# --- reference counts from the brief -------------------------------------
RAW_ROWS = 12_400
RAW_DUPLICATES = 400
RAW_MISSING_NUMERIC = 1_245
RAW_MISSING_WEATHER = 246
RAW_MISSING_TOTAL = RAW_MISSING_NUMERIC + RAW_MISSING_WEATHER

DEDUP_ROWS = 12_000
DEDUP_MISSING_TOTAL = 1_440
DEDUPE_CANCEL_RATE = 0.0653

CLEAN_ROWS = 11_960
CLEAN_MISSING_TOTAL = 1_437
DROP_ITEMS_ZERO = 25
DROP_NEGATIVE_DISTANCE = 15

TRAIN_ROWS = 9_568
TEST_ROWS = 2_392

# --- schema --------------------------------------------------------------
NUMERIC_COLS = ("distance_km", "prep_time_min", "rider_load")
CANONICAL_CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune")
CITY_ALIASES = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
}
WEATHER_DOMAIN = ("clear", "rain", "heavy_rain")
WEATHER_SENTINELS = {"na", "nan", "none", "<na>", ""}

TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
ID_COLUMNS = ("order_id", "customer_id", "restaurant_id")
#: Columns that leak the outcome and must not be used as model inputs.
LEAKY_COLUMNS = ("refund_issued", TARGET_ETA, TARGET_CANCEL)


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: str | Path = ORDERS_PATH) -> pd.DataFrame:
    """Load the deliberately dirty raw orders table.

    ``order_value_inr`` mixes plain numbers and ``"INR 1,240"`` strings, so it
    must be read as ``object`` rather than being coerced by the parser.
    """
    frame = pd.read_csv(path, dtype={"order_value_inr": object})
    if len(frame) != RAW_ROWS:
        raise AssertionError(f"expected {RAW_ROWS} raw rows, found {len(frame)}")
    return frame


def parse_order_ts(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Parse the two date formats present in ``order_ts``.

    ISO ``%Y-%m-%d %H:%M`` covers 80% of rows, ``%d/%m/%Y %H:%M`` the rest.
    Parsing per-format and combining is deliberate: a single ``to_datetime``
    call would either fail or silently coerce ambiguous days to months.
    """
    text = values.astype(str).str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d %H:%M", errors="coerce")
    dmy = pd.to_datetime(text, format="%d/%m/%Y %H:%M", errors="coerce")
    parsed = iso.fillna(dmy)
    if parsed.isna().any():
        bad = text[parsed.isna()].head(5).tolist()
        raise AssertionError(f"unparsed timestamps, e.g. {bad}")
    stats = {"iso": int(iso.notna().sum()), "dmy": int(dmy.notna().sum())}
    return parsed, stats


def parse_order_value(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Strip ``INR`` and thousands separators, then cast to float."""
    text = values.astype(str).str.strip()
    prefixed = text.str.upper().str.startswith("INR")
    cleaned = (
        text.str.replace(r"(?i)^INR", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.isna().any():
        bad = text[numeric.isna()].head(5).tolist()
        raise AssertionError(f"unparsed order values, e.g. {bad}")
    if not (numeric > 0).all():
        raise AssertionError("non-positive order_value_inr after parsing")
    stats = {
        "text_encoded": int(prefixed.sum()),
        "plain_numeric": int((~prefixed).sum()),
    }
    return numeric.astype(float), stats


def standardise_city(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Normalise the 21 case/space/spelling variants to 5 canonical cities."""
    raw = values.astype(str)
    key = raw.str.strip().str.casefold()
    canonical = key.replace(CITY_ALIASES).str.title()
    invalid = sorted(set(canonical.unique()) - set(CANONICAL_CITIES))
    if invalid:
        raise AssertionError(f"unmapped city values: {invalid}")
    dirty = int((raw.str.strip() != canonical).sum())
    stats = {
        "dirty_rows": dirty,
        "variants_before": int(raw.nunique()),
        "variants_after": int(canonical.nunique()),
    }
    return canonical, stats


def normalise_weather(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    """Map the ``NA`` sentinel to NaN and lower-case the weather domain."""
    # astype(str) turns NaN into "nan", which is exactly why "nan" is a sentinel.
    key = values.astype(str).str.strip().str.casefold()
    cleaned = key.replace({token: np.nan for token in WEATHER_SENTINELS})
    unknown = sorted(set(cleaned.dropna().unique()) - set(WEATHER_DOMAIN))
    if unknown:
        raise AssertionError(f"unexpected weather values: {unknown}")
    cleaned = cleaned.astype(object).where(cleaned.notna(), np.nan)
    stats = {
        "na_tokens": int((key == "na").sum()),
        "missing_before": int(values.isna().sum()),
        "missing_after": int(cleaned.isna().sum()),
        "counts": {str(k): int(v) for k, v in cleaned.value_counts().items()},
    }
    return cleaned, stats


def clean_orders(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full Part A cleaning pipeline and return ``(clean_df, report)``.

    The four recorded steps are the ones the brief asks to evidence:
    raw -> drop exact duplicates -> parse/normalise -> drop impossible rows.
    """
    steps: list[dict[str, Any]] = []

    def snapshot(step: str, action: str, frame: pd.DataFrame, **extra: Any) -> None:
        per_column = {
            column: int(frame[column].isna().sum())
            for column in frame.columns
            if frame[column].isna().any()
        }
        steps.append(
            {
                "step": step,
                "action": action,
                "rows": int(len(frame)),
                "missing_total": int(frame.isna().sum().sum()),
                "missing_numeric": int(frame[list(NUMERIC_COLS)].isna().sum().sum()),
                "missing_weather": int(frame["weather"].isna().sum()),
                "duplicate_rows": int(frame.duplicated().sum()),
                "missing_by_column": per_column,
                **extra,
            }
        )

    snapshot("1. raw", "loaded as-is, no coercion", df_raw)
    if steps[-1]["rows"] != RAW_ROWS:
        raise AssertionError(f"raw rows {steps[-1]['rows']} != {RAW_ROWS}")
    if steps[-1]["missing_numeric"] != RAW_MISSING_NUMERIC:
        raise AssertionError(
            f"raw numeric missing {steps[-1]['missing_numeric']} != {RAW_MISSING_NUMERIC}"
        )
    if steps[-1]["missing_weather"] != RAW_MISSING_WEATHER:
        raise AssertionError(
            f"raw weather missing {steps[-1]['missing_weather']} != {RAW_MISSING_WEATHER}"
        )
    if steps[-1]["duplicate_rows"] != RAW_DUPLICATES:
        raise AssertionError(
            f"exact duplicates {steps[-1]['duplicate_rows']} != {RAW_DUPLICATES}"
        )

    frame = df_raw.drop_duplicates().copy()
    if len(frame) != DEDUP_ROWS:
        raise AssertionError(f"deduplicated rows {len(frame)} != {DEDUP_ROWS}")
    cancel_rate_deduped = float(frame[TARGET_CANCEL].mean())
    if abs(cancel_rate_deduped - DEDUPE_CANCEL_RATE) > 1e-4:
        raise AssertionError(
            f"deduplicated cancellation rate {cancel_rate_deduped:.5f} "
            f"!= {DEDUPE_CANCEL_RATE} +/- 1e-4"
        )
    snapshot("2. dedupe", "dropped 400 exact duplicate rows", frame)

    frame["order_ts"], ts_stats = parse_order_ts(frame["order_ts"])
    frame["order_value_inr"], value_stats = parse_order_value(frame["order_value_inr"])
    frame["city"], city_stats = standardise_city(frame["city"])
    frame["weather"], weather_stats = normalise_weather(frame["weather"])
    snapshot(
        "3. parse/normalise",
        "2 date formats, INR text, city aliases, weather sentinel",
        frame,
        date_formats=ts_stats,
        value_formats=value_stats,
        city=city_stats,
        weather=weather_stats,
    )
    if steps[-1]["missing_total"] != DEDUP_MISSING_TOTAL:
        raise AssertionError(
            f"post-parse missing cells {steps[-1]['missing_total']} "
            f"!= {DEDUP_MISSING_TOTAL}"
        )

    items_zero = int((frame["items"] == 0).sum())
    # NaN distance comparisons are False, so only truly negative distances drop.
    negative_distance = int((frame["distance_km"] < 0).sum())
    if items_zero != DROP_ITEMS_ZERO:
        raise AssertionError(f"items == 0 rows {items_zero} != {DROP_ITEMS_ZERO}")
    if negative_distance != DROP_NEGATIVE_DISTANCE:
        raise AssertionError(
            f"negative distance rows {negative_distance} != {DROP_NEGATIVE_DISTANCE}"
        )
    invalid = (frame["items"] == 0) | (frame["distance_km"] < 0)
    frame = frame.loc[~invalid].reset_index(drop=True)
    snapshot(
        "4. drop impossible",
        "items == 0 and distance_km < 0",
        frame,
        dropped={"items_zero": items_zero, "negative_distance": negative_distance},
    )
    if len(frame) != CLEAN_ROWS:
        raise AssertionError(f"clean rows {len(frame)} != {CLEAN_ROWS}")
    if steps[-1]["missing_total"] != CLEAN_MISSING_TOTAL:
        raise AssertionError(
            f"clean missing cells {steps[-1]['missing_total']} != {CLEAN_MISSING_TOTAL}"
        )

    assert_invariants(frame)

    report = {
        "steps": steps,
        "dropped": {"items_zero": items_zero, "negative_distance": negative_distance},
        "date_formats": ts_stats,
        "value_formats": value_stats,
        "city": city_stats,
        "weather": weather_stats,
        "cancel_rate_deduped": cancel_rate_deduped,
        "cancel_rate_clean": float(frame[TARGET_CANCEL].mean()),
        "cancelled_clean": int(frame[TARGET_CANCEL].sum()),
        "missing_by_column_clean": steps[-1]["missing_by_column"],
    }
    return frame, report


def assert_invariants(frame: pd.DataFrame) -> None:
    """Assert the structural guarantees Parts B-E rely on."""
    if not frame["order_id"].is_unique:
        raise AssertionError("order_id is not unique")
    if not set(frame[TARGET_CANCEL].unique()) <= {0, 1}:
        raise AssertionError("cancelled must be binary")
    if not (frame[TARGET_ETA] > 0).all():
        raise AssertionError("non-positive delivery_time_min")
    if not (frame["items"] >= 1).all():
        raise AssertionError("items must be >= 1 after cleaning")
    if not (frame["distance_km"].dropna() > 0).all():
        raise AssertionError("non-positive distance_km")
    if not (frame["order_value_inr"] > 0).all():
        raise AssertionError("non-positive order_value_inr")
    if frame["order_ts"].isna().any():
        raise AssertionError("unparsed timestamps remain")
    if set(frame["city"].unique()) != set(CANONICAL_CITIES):
        raise AssertionError("city domain drifted")
    observed_weather = set(frame["weather"].dropna().unique())
    if not observed_weather <= set(WEATHER_DOMAIN):
        raise AssertionError("weather domain drifted")


def split_orders(
    frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plain 80/20 random split, seed 42 -> 9,568 train / 2,392 test rows.

    Deliberately *not* stratified: the brief fixes these exact sizes and this
    single split is the one every later part must reuse.
    """
    train, test = train_test_split(frame, test_size=test_size, random_state=seed)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    if len(train) != TRAIN_ROWS or len(test) != TEST_ROWS:
        raise AssertionError(f"unexpected split sizes: {len(train)}/{len(test)}")
    if set(train["order_id"]) & set(test["order_id"]):
        raise AssertionError("train/test order_id overlap")
    if set(train["order_id"]) | set(test["order_id"]) != set(frame["order_id"]):
        raise AssertionError("split does not cover every cleaned order")
    return train, test


def flag_outliers(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str] = (*NUMERIC_COLS, TARGET_ETA, "order_value_inr"),
    k: float = 1.5,
) -> tuple[pd.Series, dict[str, dict[str, float]]]:
    """IQR fences per column. Report-only: Part A drops no outlier rows.

    Returns a boolean mask (True = outside the fence on at least one column)
    and the per-column fence statistics.
    """
    mask = pd.Series(False, index=frame.index)
    info: dict[str, dict[str, float]] = {}
    for column in columns:
        series = frame[column].dropna()
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        outside = (frame[column] < lower) | (frame[column] > upper)
        mask |= outside.fillna(False)
        info[column] = {
            "q1": q1,
            "q3": q3,
            "lower": lower,
            "upper": upper,
            "n_outside": int(outside.sum()),
        }
    return mask, info


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    numeric_cols: tuple[str, ...] | list[str] = NUMERIC_COLS,
    weather_col: str = "weather",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Median/mode imputation fitted on **train only**, applied to both.

    ``*_was_missing`` flags are added so Part B can analyse the imputed rows
    (the brief asks for residual analysis on rows with missing distance).
    """
    train_imp, test_imp = train.copy(), test.copy()
    fill: dict[str, Any] = {}

    for column in numeric_cols:
        median = float(train[column].median())
        fill[column] = median
        for frame in (train_imp, test_imp):
            frame[f"{column}_was_missing"] = frame[column].isna()
            frame[column] = frame[column].fillna(median)

    if weather_col in train.columns:
        mode = str(train[weather_col].mode().iloc[0])
        fill[weather_col] = mode
        for frame in (train_imp, test_imp):
            frame[f"{weather_col}_was_missing"] = frame[weather_col].isna()
            frame[weather_col] = frame[weather_col].fillna(mode)

    if int(train_imp.isna().sum().sum()) or int(test_imp.isna().sum().sum()):
        raise AssertionError("imputation left missing cells behind")

    for column in numeric_cols:
        observed = test[column].notna()
        if not np.allclose(
            test_imp.loc[observed, column].to_numpy(dtype=float),
            test.loc[observed, column].to_numpy(dtype=float),
        ):
            raise AssertionError(f"imputation altered observed test values in {column}")
    return train_imp, test_imp, fill


def merge_reference(
    frame: pd.DataFrame,
    restaurants_path: str | Path = RESTAURANTS_PATH,
    customers_path: str | Path = CUSTOMERS_PATH,
) -> pd.DataFrame:
    """Left-join restaurant and customer attributes without changing row count.

    ``orders.city`` is authoritative; the customer ``city`` column is kept as
    ``city_customer`` for the audit check, verified equal, then dropped. The two
    merge-indicator columns are likewise verified then dropped, so callers see only
    real attributes.
    """
    restaurants = pd.read_csv(restaurants_path)
    customers = pd.read_csv(customers_path)
    before_missing = int(frame.isna().sum().sum())

    merged = frame.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_customer"),
        indicator="_merge_customer",
    )

    if len(merged) != len(frame):
        raise AssertionError("reference join changed the row count")
    if not (merged["_merge_restaurant"] == "both").all():
        raise AssertionError("unmatched restaurant_id after join")
    if not (merged["_merge_customer"] == "both").all():
        raise AssertionError("unmatched customer_id after join")
    if int(merged.isna().sum().sum()) != before_missing:
        raise AssertionError("reference join introduced missing cells")
    if "city_customer" not in merged.columns:
        raise AssertionError("expected city_customer guard column")
    if not (
        merged["city"].str.title() == merged["city_customer"].str.strip().str.title()
    ).all():
        raise AssertionError("orders.city disagrees with customers.city")
    return merged.drop(
        columns=["city_customer", "_merge_restaurant", "_merge_customer"]
    )
