"""Cleaning, validation and splitting for the Order Intelligence Platform.

Part A of the brief: load the deliberately dirty ``data/orders.csv``, normalise
it, drop exact duplicates and impossible rows, and split into the train/test
pair that every later part reuses verbatim.

Design notes
------------
* Functions never mutate their inputs and nothing runs at import. The only
  deliberate side effect is :func:`impute_train_test`, which writes the two
  ``*_imputed.csv`` artefacts the brief asks for.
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

# Feature helpers are intentionally re-exported here for backward-compatible
# imports used by the API and verification entry points.
from .features import (  # noqa: E402
    CATEGORICAL_COLS,
    build_features,
    compute_restaurant_freq_counts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ORDERS_PATH = DATA_DIR / "orders.csv"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

# --- reference counts from the brief -------------------------------------
RAW_ROWS = 12_400
RAW_DUPLICATES = 400
RAW_MISSING_NUMERIC = 1_245
RAW_WEATHER_NA_TOKENS = 246
RAW_MISSING_TOTAL = RAW_MISSING_NUMERIC

DEDUP_ROWS = 12_000
DEDUP_MISSING_TOTAL = 1_200
DEDUPE_CANCEL_RATE = 0.0653

STANDARDISED_MISSING_TOTAL = 1_440

CLEAN_ROWS = 11_960
CLEAN_MISSING_TOTAL = 1_437
DROP_ITEMS_ZERO = 25
DROP_NEGATIVE_DISTANCE = 15

TRAIN_ROWS = 9_568
TEST_ROWS = 2_392

# --- schema --------------------------------------------------------------
NUMERIC_COLS = ("distance_km", "prep_time_min", "rider_load")
MISSING_COLUMNS = (*NUMERIC_COLS, "weather")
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

ORDER_TS_START = pd.Timestamp("2026-01-01 00:00")
ORDER_TS_END = pd.Timestamp("2026-04-30 23:59")
OUTLIER_COLUMN = "is_value_outlier"


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: str | Path = ORDERS_PATH) -> pd.DataFrame:
    """Load the deliberately dirty raw orders table.

    ``keep_default_na=False`` is essential: it leaves the weather ``"NA"``
    sentinel as text so cleaning step 2 can turn it into a true missing value
    and show the missing count rise. ``na_values=[""]`` still treats genuinely
    empty cells as missing.
    """
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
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
    cleaned = key.where(~key.isin(WEATHER_SENTINELS))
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
    """Run the four Part A cleaning steps and return ``(clean_df, report)``.

    The order is fixed by the brief: remove exact duplicates; standardise
    strings (including the weather ``"NA"`` sentinel); correct types; remove
    impossible values. ``steps`` also contains a raw baseline row so the audit
    table shows the starting point, but that row is not a cleaning step.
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
                "missing_total": int(
                    frame[list(MISSING_COLUMNS)].isna().sum().sum()
                ),
                "missing_numeric": int(frame[list(NUMERIC_COLS)].isna().sum().sum()),
                "missing_weather": int(frame["weather"].isna().sum()),
                "duplicate_rows": int(frame.duplicated().sum()),
                "missing_by_column": per_column,
                **extra,
            }
        )

    raw_weather_na = int(
        df_raw["weather"].astype(str).str.strip().str.upper().eq("NA").sum()
    )
    snapshot(
        "Raw (baseline)",
        "loaded with keep_default_na=False, na_values=['']",
        df_raw,
        weather_na_tokens=raw_weather_na,
    )
    if steps[-1]["rows"] != RAW_ROWS:
        raise AssertionError(f"raw rows {steps[-1]['rows']} != {RAW_ROWS}")
    if steps[-1]["missing_numeric"] != RAW_MISSING_NUMERIC:
        raise AssertionError(
            f"raw numeric missing {steps[-1]['missing_numeric']} != {RAW_MISSING_NUMERIC}"
        )
    if steps[-1]["missing_total"] != RAW_MISSING_TOTAL:
        raise AssertionError(
            f"raw missing cells {steps[-1]['missing_total']} != {RAW_MISSING_TOTAL}"
        )
    if steps[-1]["missing_weather"] != 0:
        raise AssertionError("weather NA should still be text before cleaning step 2")
    if steps[-1]["weather_na_tokens"] != RAW_WEATHER_NA_TOKENS:
        raise AssertionError(
            f"raw weather NA tokens {steps[-1]['weather_na_tokens']} "
            f"!= {RAW_WEATHER_NA_TOKENS}"
        )
    if steps[-1]["duplicate_rows"] != RAW_DUPLICATES:
        raise AssertionError(
            f"exact duplicates {steps[-1]['duplicate_rows']} != {RAW_DUPLICATES}"
        )

    # --- cleaning step 1: exact duplicates, first occurrence kept ----------
    frame = df_raw.drop_duplicates(keep="first").copy()
    if len(frame) != DEDUP_ROWS:
        raise AssertionError(f"deduplicated rows {len(frame)} != {DEDUP_ROWS}")
    cancel_rate_deduped = float(frame[TARGET_CANCEL].mean())
    if abs(cancel_rate_deduped - DEDUPE_CANCEL_RATE) > 1e-4:
        raise AssertionError(
            f"deduplicated cancellation rate {cancel_rate_deduped:.5f} "
            f"!= {DEDUPE_CANCEL_RATE} +/- 1e-4"
        )
    snapshot(
        "Cleaning step 1",
        "remove exact duplicate rows, keep first",
        frame,
    )
    if steps[-1]["missing_total"] != DEDUP_MISSING_TOTAL:
        raise AssertionError(
            f"deduplicated missing cells {steps[-1]['missing_total']} "
            f"!= {DEDUP_MISSING_TOTAL}"
        )

    # --- cleaning step 2: standardise strings ------------------------------
    # Strip every text column; city gets title case + aliases, weather gets the
    # text "NA" turned into a real missing value (so the missing count rises).
    # City is left for standardise_city, which strips it internally and can
    # still report the full set of raw variants (including whitespace variants).
    for column in frame.columns:
        if column != "city" and pd.api.types.is_string_dtype(frame[column]):
            frame[column] = frame[column].str.strip()
    frame["city"], city_stats = standardise_city(frame["city"])
    frame["weather"], weather_stats = normalise_weather(frame["weather"])
    snapshot(
        "Cleaning step 2",
        "strip whitespace; title-case city; Bangalore -> Bengaluru; "
        "weather NA -> missing",
        frame,
        city=city_stats,
        weather=weather_stats,
    )
    if steps[-1]["missing_total"] != STANDARDISED_MISSING_TOTAL:
        raise AssertionError(
            f"post-standardisation missing cells {steps[-1]['missing_total']} "
            f"!= {STANDARDISED_MISSING_TOTAL}"
        )
    if steps[-1]["missing_weather"] != weather_stats["na_tokens"]:
        raise AssertionError("weather NA tokens were not converted to missing values")

    # --- cleaning step 3: correct types ------------------------------------
    frame["order_ts"], ts_stats = parse_order_ts(frame["order_ts"])
    frame["order_value_inr"], value_stats = parse_order_value(frame["order_value_inr"])
    snapshot(
        "Cleaning step 3",
        "parse order_ts with two explicit formats; parse order_value_inr text "
        "to float",
        frame,
        date_formats=ts_stats,
        value_formats=value_stats,
    )
    if steps[-1]["missing_total"] != STANDARDISED_MISSING_TOTAL:
        raise AssertionError("type correction changed a missing-value count")

    # --- cleaning step 4: impossible values --------------------------------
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
        "Cleaning step 4",
        "drop items == 0 and distance_km < 0",
        frame,
        dropped={"items_zero": items_zero, "negative_distance": negative_distance},
    )
    assert len(frame) == CLEAN_ROWS, f"clean rows {len(frame)} != {CLEAN_ROWS}"
    assert steps[-1]["missing_total"] == CLEAN_MISSING_TOTAL, (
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
    """Fail loudly if cleaning left any structural defect behind.

    Plain ``assert`` statements are intentional: these checks are the Part A
    contract, and a failure must stop the pipeline before any downstream task.
    """
    assert len(frame) == CLEAN_ROWS, f"clean rows {len(frame)} != {CLEAN_ROWS}"
    assert frame["order_id"].is_unique, "order_id is not unique"
    assert not frame.duplicated().any(), "duplicate rows remain after cleaning"
    assert set(frame["city"].unique()) == set(CANONICAL_CITIES), (
        f"city must be exactly {sorted(CANONICAL_CITIES)}"
    )
    assert (frame["items"] >= 1).all(), "items must be at least 1 after cleaning"
    assert (frame["distance_km"].dropna() > 0).all(), (
        "distance_km must be positive wherever present"
    )
    assert frame["order_ts"].notna().all(), "every order_ts must be parsed"
    assert pd.api.types.is_datetime64_any_dtype(frame["order_ts"]), (
        "order_ts must have a datetime dtype"
    )
    assert frame["order_ts"].between(ORDER_TS_START, ORDER_TS_END).all(), (
        "order_ts must be between 2026-01-01 00:00 and 2026-04-30 23:59"
    )
    assert pd.api.types.is_numeric_dtype(frame["order_value_inr"]), (
        "order_value_inr must be numeric"
    )
    assert frame["order_value_inr"].notna().all(), "order_value_inr must not be missing"
    assert (frame["order_value_inr"] > 0).all(), "order_value_inr must be positive"
    assert set(frame[TARGET_CANCEL].unique()) <= {0, 1}, "cancelled must be binary"
    assert (frame[TARGET_ETA] > 0).all(), "delivery_time_min must be positive"
    assert set(frame["weather"].dropna().unique()) <= set(WEATHER_DOMAIN), (
        "weather domain drifted"
    )


def audit_data_quality(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Count the four data-quality dimensions on the deduplicated raw data.

    This is an audit only: the frame is not modified. Counts are unique rows
    among the 12,000 deduplicated orders, so overlapping defects are not
    double-counted in the affected-row totals.
    """
    deduped = df_raw.drop_duplicates(keep="first")

    weather_na = deduped["weather"].astype(str).str.strip().str.upper().eq("NA")
    missing_any = deduped[list(MISSING_COLUMNS)].isna().any(axis=1)
    missing_cells = int(deduped[list(MISSING_COLUMNS)].isna().sum().sum())

    iso = pd.to_datetime(deduped["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    dmy = pd.to_datetime(deduped["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    text_value = deduped["order_value_inr"].astype(str).str.strip().str.upper().str.startswith("INR")
    canonical_city, _ = standardise_city(deduped["city"])
    dirty_city = deduped["city"].astype(str).str.strip() != canonical_city

    timestamps, _ = parse_order_ts(deduped["order_ts"])
    outside_window = (timestamps < ORDER_TS_START) | (timestamps > ORDER_TS_END)
    future = timestamps > pd.Timestamp.now()

    accuracy = (deduped["items"] == 0) | (deduped["distance_km"] < 0)
    completeness = missing_any | weather_na
    consistency = dmy.notna() | text_value | dirty_city
    timeliness = outside_window | future

    return {
        "audited_rows": int(len(deduped)),
        "accuracy": {
            "rows": int(accuracy.sum()),
            "items_zero": int((deduped["items"] == 0).sum()),
            "negative_distance": int((deduped["distance_km"] < 0).sum()),
        },
        "completeness": {
            "rows": int(completeness.sum()),
            "missing_cells": missing_cells,
            "text_na_rows": int(weather_na.sum()),
            "missing_rows": int(missing_any.sum()),
        },
        "consistency": {
            "rows": int(consistency.sum()),
            "dmy_dates": int(dmy.notna().sum()),
            "iso_dates": int(iso.notna().sum()),
            "text_values": int(text_value.sum()),
            "dirty_city": int(dirty_city.sum()),
        },
        "timeliness": {
            "rows": int(timeliness.sum()),
            "outside_window": int(outside_window.sum()),
            "future": int(future.sum()),
        },
    }


def split_orders(
    frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split on ``cancelled``, seed 42.

    The stratification preserves the cancellation rate in both splits. This is
    the only train/test split used by Parts B-E; all statistics are learned
    from the training frame after this boundary.
    """
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[TARGET_CANCEL],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    assert len(train) == TRAIN_ROWS and len(test) == TEST_ROWS, (
        f"unexpected split sizes: {len(train)}/{len(test)}"
    )
    assert not set(train["order_id"]) & set(test["order_id"]), "train/test overlap"
    assert set(train["order_id"]) | set(test["order_id"]) == set(frame["order_id"]), (
        "split does not cover every cleaned order"
    )
    return train, test


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    value_col: str = "order_value_inr",
    k: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Add ``is_value_outlier`` using training-only IQR fences.

    A row is flagged as 1 when ``value_col`` lies strictly outside
    ``Q1 - k*IQR`` and ``Q3 + k*IQR``; the fences are learned on ``train`` and
    applied unchanged to both frames. Flagged rows are retained, never removed
    or capped. Returns copies plus the fence statistics and per-split counts.
    """
    series = train[value_col].dropna()
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    def add_flag(frame: pd.DataFrame) -> pd.DataFrame:
        flagged = frame.copy()
        outside = (flagged[value_col] < lower) | (flagged[value_col] > upper)
        flagged[OUTLIER_COLUMN] = outside.fillna(False).astype(int)
        return flagged

    train_flagged = add_flag(train)
    test_flagged = add_flag(test)
    stats = {
        "column": value_col,
        "k": k,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "train_flagged": int(train_flagged[OUTLIER_COLUMN].sum()),
        "test_flagged": int(test_flagged[OUTLIER_COLUMN].sum()),
        "train_rows": int(len(train_flagged)),
        "test_rows": int(len(test_flagged)),
    }
    return train_flagged, test_flagged, stats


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

    assert int(train_imp.isna().sum().sum()) == 0, (
        "imputation left missing values in train"
    )
    assert int(test_imp.isna().sum().sum()) == 0, (
        "imputation left missing values in test"
    )

    for column in numeric_cols:
        observed = test[column].notna()
        assert np.allclose(
            test_imp.loc[observed, column].to_numpy(dtype=float),
            test.loc[observed, column].to_numpy(dtype=float),
        ), f"imputation altered observed test values in {column}"

    # Task 4 artefacts: complete but still unmerged. The reference joins happen
    # afterwards in task 5 so these files stay at order grain.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_imp.to_csv(DATA_DIR / "train_imputed.csv", index=False)
    test_imp.to_csv(DATA_DIR / "test_imputed.csv", index=False)
    return train_imp, test_imp, fill


def merge_reference(
    frame: pd.DataFrame,
    restaurants_path: str | Path = RESTAURANTS_PATH,
    customers_path: str | Path = CUSTOMERS_PATH,
) -> pd.DataFrame:
    """Left-join restaurant and customer attributes without changing row count.

    ``orders.city`` is authoritative, so ``customers.city`` is dropped before
    the second merge; this avoids a renamed duplicate city column. The two
    indicator columns use distinct names and are asserted to be ``both`` for
    every row before being dropped from the returned frame.
    """
    restaurants = pd.read_csv(restaurants_path)
    customers = pd.read_csv(customers_path).drop(columns=["city"])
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
        indicator="_merge_customer",
    )

    assert len(merged) == len(frame), "reference join changed the row count"
    assert (merged["_merge_restaurant"] == "both").all(), (
        "unmatched restaurant_id after join"
    )
    assert (merged["_merge_customer"] == "both").all(), (
        "unmatched customer_id after join"
    )
    assert int(merged.isna().sum().sum()) == before_missing, (
        "reference join introduced missing cells"
    )
    assert "city" in merged.columns, "orders.city disappeared during the merge"
    assert not any(column.startswith("city_") for column in merged.columns), (
        "duplicate city column was created by the merge"
    )
    return merged.drop(columns=["_merge_restaurant", "_merge_customer"])
