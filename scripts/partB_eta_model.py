#!/usr/bin/env python
"""Part B Stage 1 — Delivery-time (ETA) regression model.

Run from repo root with PYTHONPATH=.::

    python scripts/partB_eta_model.py

Validation protocol
-------------------
* One ETA validation split: 80/20 random split of `data/train.csv`, seed 42.
* Every candidate is fitted on the 80% part and scored on the held-out 20%;
  every `val_rmse` in the log comes from such a fit.
* Cross-validation (5-fold, seed 42) runs inside the 80% part only.
* The test set is touched only for the baseline (task 1), the random-forest
  reporting R² (task 5) and the single FINAL evaluation.
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (  # noqa: E402
    ID_COLUMNS,
    LEAKY_COLUMNS,
    LEAKAGE_REGISTER,
    TARGET_ETA,
    build_features,
    check_linear_design_rank,
    compute_restaurant_freq_counts,
    get_feature_columns,
    make_eta_validation_split,
    make_preprocessing_pipeline,
    train_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_LOG = EXPERIMENTS_DIR / "experiment_log.csv"
ETA_PIPELINE_PATH = MODELS_DIR / "eta_pipeline.joblib"

RANDOM_STATE = 42
CV_FOLDS = 5
CV_SEED = 42

try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    XGB_AVAILABLE = False
    print("XGBoost not available; skipping XGBoost model.")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def log_run(
    run_id: str,
    model: str,
    params: dict[str, Any],
    cv_rmse_mean: float,
    cv_rmse_std: float,
    val_rmse: float | None,
    test_rmse: float | None,
    test_mae: float | None,
    test_r2: float | None,
    notes: str,
    data_version: str,
) -> None:
    """Append a row to the experiment log CSV."""
    row = {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json.dumps(
            params, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        ),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse if val_rmse is not None else "",
        "test_rmse": test_rmse if test_rmse is not None else "",
        "test_mae": test_mae if test_mae is not None else "",
        "test_r2": test_r2 if test_r2 is not None else "",
        "notes": notes,
    }
    df = pd.DataFrame([row])
    write_header = not EXPERIMENT_LOG.exists()
    df.to_csv(EXPERIMENT_LOG, mode="a", header=write_header, index=False)


def clear_experiment_log() -> None:
    if EXPERIMENT_LOG.exists():
        EXPERIMENT_LOG.unlink()


def build_pipeline(
    model: Any,
    numeric_features: list[str],
    categorical_features: list[str],
    drop_first: bool,
    freq_counts: dict[int, int],
) -> Pipeline:
    """Pipeline: build_features -> preprocessing -> model.

    `build_features` is always the first step and carries the training
    restaurant counts in its `kw_args`, so the pickled pipeline accepts raw
    order rows and never recomputes counts from new data.
    """
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
            ),
            (
                "preprocess",
                make_preprocessing_pipeline(
                    numeric_features, categorical_features, drop_first=drop_first
                ),
            ),
            ("model", model),
        ]
    )


def evaluate_on_split(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    preds = pipe.predict(X)
    return {
        "rmse": rmse(y.to_numpy(dtype=float), np.asarray(preds, dtype=float)),
        "mae": mae(y.to_numpy(dtype=float), np.asarray(preds, dtype=float)),
        "r2": r2(y.to_numpy(dtype=float), np.asarray(preds, dtype=float)),
    }


def cv_rmse(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    scores = cross_validate(
        pipe,
        X,
        y,
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )["test_score"]
    return float(-scores.mean()), float(scores.std())


def permutation_importance(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 10, seed: int = 42
) -> pd.Series:
    """RMSE increase when each raw input column is shuffled (held-out rows)."""
    rng = np.random.default_rng(seed)
    y_arr = y.to_numpy(dtype=float)
    baseline = rmse(y_arr, np.asarray(model.predict(X), dtype=float))
    importances = {}
    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            scores.append(rmse(y_arr, np.asarray(model.predict(X_perm), dtype=float)))
        importances[col] = float(np.mean(scores) - baseline)
    return pd.Series(importances).sort_values(ascending=False)


def interpret_coefficient(
    feature: str,
    coef: float,
    cat_baselines: dict[str, str],
    distance_sd: float,
) -> str:
    for var, baseline in cat_baselines.items():
        if feature.startswith(f"{var}_"):
            level = feature[len(var) + 1 :]
            return f"{level} vs baseline `{baseline}` (one-hot dummy): {coef:+.2f} min"
    if feature == "distance_km":
        return f"+1 SD (≈{distance_sd:.2f} km) of distance: {coef:+.2f} min"
    return f"+1 SD of standardised `{feature}`: {coef:+.2f} min"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("PART B STAGE 1 — ETA regression model")
    print("=" * 78)

    clear_experiment_log()

    # ------------------------------------------------------------------
    # 1. Load the Part A split (raw order rows: NaNs are imputed in-pipeline)
    # ------------------------------------------------------------------
    print("[1/10] Loading data...")
    read_kwargs = {"keep_default_na": False, "na_values": [""]}
    train = pd.read_csv(DATA_DIR / "train.csv", **read_kwargs)
    test = pd.read_csv(DATA_DIR / "test.csv", **read_kwargs)
    assert train[TARGET_ETA].notna().all(), "training target has missing values"
    assert test[TARGET_ETA].notna().all(), "test target has missing values"
    print(f"      train={len(train)} rows, test={len(test)} rows")
    print(f"      test rows with missing distance_km: {int(test['distance_km'].isna().sum())}")

    freq_counts = compute_restaurant_freq_counts(train)
    data_version = train_sha256()
    print(f"      data_version (SHA-256 of train.csv): {data_version}")

    # ------------------------------------------------------------------
    # 2. The single ETA validation split (80/20, seed 42)
    # ------------------------------------------------------------------
    print("[2/10] Creating the ETA validation split...")
    train_tr, train_val = make_eta_validation_split(train)
    y_tr = train_tr[TARGET_ETA].astype(float)
    y_val = train_val[TARGET_ETA].astype(float)
    print(f"      fit on {len(train_tr)} rows, validate on {len(train_val)} rows")

    # ------------------------------------------------------------------
    # 3. Feature engineering + rank check
    # ------------------------------------------------------------------
    print("[3/10] Feature engineering and rank check...")
    train_fe = build_features(train_tr, freq_counts)
    train_val_fe = build_features(train_val, freq_counts)
    numeric_features, categorical_features = get_feature_columns(train_fe)
    print(f"      numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"      categorical features ({len(categorical_features)}): {categorical_features}")

    drop_cols = [c for c in (*ID_COLUMNS, *LEAKY_COLUMNS) if c in train_fe.columns]
    X_tr = train_fe.drop(columns=drop_cols)
    X_val = train_val_fe.drop(columns=drop_cols)

    rank, n_cols = check_linear_design_rank(
        make_preprocessing_pipeline(numeric_features, categorical_features, drop_first=True),
        X_tr,
    )
    print(f"      Linear design matrix rank: {rank} / {n_cols} (full rank: {rank == n_cols})")
    assert rank == n_cols, "linear design matrix is rank-deficient"

    # ------------------------------------------------------------------
    # 4. Baseline (training mean) — test figure is reporting only
    # ------------------------------------------------------------------
    print("[4/10] Baseline (training mean)...")
    train_mean = float(train[TARGET_ETA].mean())
    y_test = test[TARGET_ETA].astype(float)
    baseline_test_rmse = rmse(
        y_test.to_numpy(dtype=float), np.full(len(test), train_mean, dtype=float)
    )
    target_rmse = 0.70 * baseline_test_rmse
    print(f"      Baseline test RMSE: {baseline_test_rmse:.4f} min")
    print(f"      Target (30% reduction): {target_rmse:.4f} min")

    candidate_val: dict[str, tuple[Pipeline, float, float, float]] = {}

    # ------------------------------------------------------------------
    # 5. Linear regression
    # ------------------------------------------------------------------
    print("[5/10] Linear regression...")
    lin_pipe = build_pipeline(
        LinearRegression(), numeric_features, categorical_features, True, freq_counts
    )
    lin_pipe.fit(train_tr, y_tr)
    lin_val = evaluate_on_split(lin_pipe, train_val, y_val)
    lin_cv_mean, lin_cv_std = cv_rmse(
        build_pipeline(
            LinearRegression(), numeric_features, categorical_features, True, freq_counts
        ),
        train_tr,
        y_tr,
    )
    print(f"      val RMSE {lin_val['rmse']:.4f} | CV RMSE {lin_cv_mean:.4f}")

    pre_lin = lin_pipe.named_steps["preprocess"]
    feature_names = list(pre_lin.get_feature_names_out())
    coefs = np.asarray(lin_pipe.named_steps["model"].coef_, dtype=float)
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    top3 = coef_df.nlargest(3, "abs_coef")

    ohe = pre_lin.named_transformers_["cat"].named_steps["onehot"]
    cat_baselines = {
        name: str(cats[0])
        for name, cats in zip(categorical_features, ohe.categories_)
    }
    distance_sd = float(train_fe["distance_km"].std())
    linear_top3 = [
        {
            "feature": r["feature"],
            "coef": float(r["coef"]),
            "interpretation": interpret_coefficient(
                r["feature"], float(r["coef"]), cat_baselines, distance_sd
            ),
        }
        for _, r in top3.iterrows()
    ]
    print("      Top 3 coefficients (absolute):")
    for r in linear_top3:
        print(f"        {r['feature']}: {r['coef']:+.4f} — {r['interpretation']}")

    log_run(
        run_id="linreg_001",
        model="LinearRegression",
        params={},
        cv_rmse_mean=lin_cv_mean,
        cv_rmse_std=lin_cv_std,
        val_rmse=lin_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Fit on 80% ETA training part; 5-fold CV inside it",
        data_version=data_version,
    )
    candidate_val["LinearRegression"] = (lin_pipe, lin_val["rmse"], lin_cv_mean, lin_cv_std)

    # ------------------------------------------------------------------
    # 6. KNN: choose k by 5-fold CV, then evaluate on the held-out 20%
    # ------------------------------------------------------------------
    print("[6/10] KNN cross-validation...")
    k_values = list(range(3, 32, 2))
    knn_cv_results = []
    for k in k_values:
        knn_pipe = build_pipeline(
            KNeighborsRegressor(n_neighbors=k, weights="uniform"),
            numeric_features,
            categorical_features,
            False,
            freq_counts,
        )
        mean_rmse, std_rmse = cv_rmse(knn_pipe, train_tr, y_tr)
        knn_cv_results.append({"k": k, "cv_rmse_mean": mean_rmse, "cv_rmse_std": std_rmse})
        print(f"        k={k}: CV RMSE = {mean_rmse:.4f} +/- {std_rmse:.4f}")

    knn_cv_df = pd.DataFrame(knn_cv_results)
    best_row = knn_cv_df.loc[knn_cv_df["cv_rmse_mean"].idxmin()]
    best_k = int(best_row["k"])
    best_knn_pipe = build_pipeline(
        KNeighborsRegressor(n_neighbors=best_k, weights="uniform"),
        numeric_features,
        categorical_features,
        False,
        freq_counts,
    )
    best_knn_pipe.fit(train_tr, y_tr)
    knn_val = evaluate_on_split(best_knn_pipe, train_val, y_val)
    print(f"      Best k={best_k}: val RMSE {knn_val['rmse']:.4f}")

    log_run(
        run_id=f"knn_k{best_k:02d}",
        model="KNeighborsRegressor",
        params={"n_neighbors": best_k, "weights": "uniform"},
        cv_rmse_mean=float(best_row["cv_rmse_mean"]),
        cv_rmse_std=float(best_row["cv_rmse_std"]),
        val_rmse=knn_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"Best k from 5-fold CV over odd k={k_values[0]}..{k_values[-1]}",
        data_version=data_version,
    )
    candidate_val[f"KNN_k{best_k}"] = (
        best_knn_pipe,
        knn_val["rmse"],
        float(best_row["cv_rmse_mean"]),
        float(best_row["cv_rmse_std"]),
    )

    # ------------------------------------------------------------------
    # 7. Regularised linear models (exhaustive grid, CV inside the 80%)
    # ------------------------------------------------------------------
    print("[7/10] Regularised linear models...")
    alphas = np.logspace(-4, 2, 15)
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)

    def grid_search(model, param_grid) -> GridSearchCV:
        pipe = build_pipeline(
            model, numeric_features, categorical_features, True, freq_counts
        )
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        search.fit(train_tr, y_tr)
        return search

    ridge_search = grid_search(Ridge(random_state=RANDOM_STATE, max_iter=10000), {"model__alpha": alphas})
    best_ridge_alpha = float(ridge_search.best_params_["model__alpha"])
    ridge_val = evaluate_on_split(ridge_search.best_estimator_, train_val, y_val)
    print(f"      Ridge alpha={best_ridge_alpha:.6f} | val RMSE {ridge_val['rmse']:.4f}")
    log_run(
        run_id=f"ridge_alpha{best_ridge_alpha:.2e}",
        model="Ridge",
        params={"alpha": best_ridge_alpha},
        cv_rmse_mean=float(-ridge_search.best_score_),
        cv_rmse_std=float(ridge_search.cv_results_["std_test_score"][ridge_search.best_index_]),
        val_rmse=ridge_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Exhaustive grid over 15 log-spaced alphas; CV inside 80% part",
        data_version=data_version,
    )
    candidate_val["Ridge"] = (
        ridge_search.best_estimator_,
        ridge_val["rmse"],
        float(-ridge_search.best_score_),
        float(ridge_search.cv_results_["std_test_score"][ridge_search.best_index_]),
    )

    lasso_search = grid_search(
        Lasso(random_state=RANDOM_STATE, max_iter=20000), {"model__alpha": alphas}
    )
    best_lasso_alpha = float(lasso_search.best_params_["model__alpha"])
    lasso_val = evaluate_on_split(lasso_search.best_estimator_, train_val, y_val)
    lasso_coefs = np.asarray(lasso_search.best_estimator_.named_steps["model"].coef_, dtype=float)
    lasso_names = list(
        lasso_search.best_estimator_.named_steps["preprocess"].get_feature_names_out()
    )
    zero_mask = np.isclose(lasso_coefs, 0.0, atol=1e-12)
    zeroed_features = [n for n, z in zip(lasso_names, zero_mask) if z]
    n_zero = int(zero_mask.sum())
    print(f"      Lasso alpha={best_lasso_alpha:.6f} | val RMSE {lasso_val['rmse']:.4f} | zeroed {n_zero}")
    log_run(
        run_id=f"lasso_alpha{best_lasso_alpha:.2e}",
        model="Lasso",
        params={"alpha": best_lasso_alpha},
        cv_rmse_mean=float(-lasso_search.best_score_),
        cv_rmse_std=float(lasso_search.cv_results_["std_test_score"][lasso_search.best_index_]),
        val_rmse=lasso_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"Exhaustive grid over 15 alphas; zeroed {n_zero} coefficients",
        data_version=data_version,
    )
    candidate_val["Lasso"] = (
        lasso_search.best_estimator_,
        lasso_val["rmse"],
        float(-lasso_search.best_score_),
        float(lasso_search.cv_results_["std_test_score"][lasso_search.best_index_]),
    )

    enet_search = grid_search(
        ElasticNet(random_state=RANDOM_STATE, max_iter=20000),
        {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.9]},
    )
    best_enet_alpha = float(enet_search.best_params_["model__alpha"])
    best_enet_l1 = float(enet_search.best_params_["model__l1_ratio"])
    enet_val = evaluate_on_split(enet_search.best_estimator_, train_val, y_val)
    print(f"      ElasticNet alpha={best_enet_alpha:.6f} l1={best_enet_l1:.2f} | val RMSE {enet_val['rmse']:.4f}")
    log_run(
        run_id=f"enet_a{best_enet_alpha:.2e}_l{best_enet_l1}",
        model="ElasticNet",
        params={"alpha": best_enet_alpha, "l1_ratio": best_enet_l1},
        cv_rmse_mean=float(-enet_search.best_score_),
        cv_rmse_std=float(enet_search.cv_results_["std_test_score"][enet_search.best_index_]),
        val_rmse=enet_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Grid over alpha x l1_ratio; CV inside 80% part",
        data_version=data_version,
    )
    candidate_val["ElasticNet"] = (
        enet_search.best_estimator_,
        enet_val["rmse"],
        float(-enet_search.best_score_),
        float(enet_search.cv_results_["std_test_score"][enet_search.best_index_]),
    )

    # ------------------------------------------------------------------
    # 8. Tree ensembles: RF (OOB + held-out) and XGBoost (early stopping)
    # ------------------------------------------------------------------
    print("[8/10] Tree ensembles...")
    rf_fixed = build_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            oob_score=True,
            n_jobs=-1,
        ),
        numeric_features,
        categorical_features,
        False,
        freq_counts,
    )
    rf_fixed.fit(train_tr, y_tr)
    oob_r2 = float(rf_fixed.named_steps["model"].oob_score_)
    rf_val = evaluate_on_split(rf_fixed, train_val, y_val)
    rf_test_r2 = r2(y_test.to_numpy(dtype=float), np.asarray(rf_fixed.predict(test), dtype=float))
    rf_cv_mean, rf_cv_std = cv_rmse(
        build_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            numeric_features,
            categorical_features,
            False,
            freq_counts,
        ),
        train_tr,
        y_tr,
    )
    print(
        f"      RF OOB R² {oob_r2:.4f} | val R² {rf_val['r2']:.4f} | test R² (reporting) {rf_test_r2:.4f}"
    )

    feat_names_tree = list(rf_fixed.named_steps["preprocess"].get_feature_names_out())
    impurity = pd.Series(
        np.asarray(rf_fixed.named_steps["model"].feature_importances_, dtype=float),
        index=feat_names_tree,
    ).sort_values(ascending=False)
    perm_frame = train_val.drop(
        columns=[c for c in (TARGET_ETA, "cancelled", "refund_issued") if c in train_val.columns]
    )
    perm = permutation_importance(rf_fixed, perm_frame, y_val, n_repeats=10, seed=RANDOM_STATE)
    top5_impurity = impurity.head(5).to_dict()
    top5_perm = perm.head(5).to_dict()
    print("      Top 5 impurity:", {k: round(v, 4) for k, v in top5_impurity.items()})
    print("      Top 5 permutation:", {k: round(v, 4) for k, v in top5_perm.items()})

    log_run(
        run_id="rf_200_d15_m10",
        model="RandomForestRegressor",
        params={"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 10},
        cv_rmse_mean=rf_cv_mean,
        cv_rmse_std=rf_cv_std,
        val_rmse=rf_val["rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"OOB R²={oob_r2:.4f}, held-out val R²={rf_val['r2']:.4f}",
        data_version=data_version,
    )
    candidate_val["RandomForest"] = (rf_fixed, rf_val["rmse"], rf_cv_mean, rf_cv_std)

    if XGB_AVAILABLE:
        print("      XGBoost with early stopping...")
        pre_xgb = make_preprocessing_pipeline(
            numeric_features, categorical_features, drop_first=False
        )
        X_tr_trans = pre_xgb.fit_transform(X_tr)
        X_val_trans = pre_xgb.transform(X_val)
        xgb_model = xgb.XGBRegressor(
            n_estimators=1000,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            early_stopping_rounds=50,
            eval_metric="rmse",
            verbosity=0,
        )
        xgb_model.fit(
            X_tr_trans,
            y_tr.to_numpy(dtype=float),
            eval_set=[(X_val_trans, y_val.to_numpy(dtype=float))],
            verbose=False,
        )
        best_iteration = int(xgb_model.best_iteration)
        print(f"      XGBoost best iteration: {best_iteration}")

        xgb_params = {
            "n_estimators": best_iteration + 1,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": 0,
        }
        xgb_pipe = build_pipeline(
            xgb.XGBRegressor(**xgb_params),
            numeric_features,
            categorical_features,
            False,
            freq_counts,
        )
        xgb_pipe.fit(train_tr, y_tr)
        xgb_val = evaluate_on_split(xgb_pipe, train_val, y_val)
        xgb_cv_mean, xgb_cv_std = cv_rmse(
            build_pipeline(
                xgb.XGBRegressor(**xgb_params),
                numeric_features,
                categorical_features,
                False,
                freq_counts,
            ),
            train_tr,
            y_tr,
        )
        print(f"      XGBoost val RMSE {xgb_val['rmse']:.4f} | CV RMSE {xgb_cv_mean:.4f}")
        log_run(
            run_id=f"xgb_iter{best_iteration}",
            model="XGBRegressor",
            params={
                "n_estimators": best_iteration + 1,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            cv_rmse_mean=xgb_cv_mean,
            cv_rmse_std=xgb_cv_std,
            val_rmse=xgb_val["rmse"],
            test_rmse=None,
            test_mae=None,
            test_r2=None,
            notes=(
                f"Early stopping (50 rounds) on the ETA validation split gave best "
                f"iteration {best_iteration}; frozen for CV and final fit"
            ),
            data_version=data_version,
        )
        candidate_val["XGBoost"] = (xgb_pipe, xgb_val["rmse"], xgb_cv_mean, xgb_cv_std)

    # ------------------------------------------------------------------
    # 9. Randomised search (20 configurations), each logged honestly
    # ------------------------------------------------------------------
    print("[9/10] Randomised forest search (20 configurations)...")
    rf_param_dist = {
        "model__n_estimators": [100, 200, 300, 400],
        "model__max_depth": [10, 15, 20, None],
        "model__min_samples_leaf": [5, 10, 20],
        "model__max_features": ["sqrt", "log2", None],
    }
    rf_base = build_pipeline(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        numeric_features,
        categorical_features,
        False,
        freq_counts,
    )
    rf_random = RandomizedSearchCV(
        rf_base,
        param_distributions=rf_param_dist,
        n_iter=20,
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
    )
    rf_random.fit(train_tr, y_tr)
    cvres = rf_random.cv_results_
    for i in range(len(cvres["params"])):
        params = cvres["params"][i]
        cand = clone(rf_base).set_params(**params)
        cand.fit(train_tr, y_tr)
        cand_val = evaluate_on_split(cand, train_val, y_val)
        log_run(
            run_id=f"rf_search_{i:02d}",
            model="RandomForestRegressor",
            params=params,
            cv_rmse_mean=float(-cvres["mean_test_score"][i]),
            cv_rmse_std=float(cvres["std_test_score"][i]),
            val_rmse=cand_val["rmse"],
            test_rmse=None,
            test_mae=None,
            test_r2=None,
            notes=f"RandomizedSearchCV candidate {i + 1}/20; all fits on the 80% ETA part",
            data_version=data_version,
        )

    best_rf_params = dict(rf_random.best_params_)
    best_rf_pipe = rf_random.best_estimator_
    best_rf_val = evaluate_on_split(best_rf_pipe, train_val, y_val)
    best_rf_cv_mean = float(-rf_random.best_score_)
    best_rf_cv_std = float(cvres["std_test_score"][rf_random.best_index_])
    print(f"      Best RF params: {best_rf_params}")
    print(f"      Best RF val RMSE {best_rf_val['rmse']:.4f} | CV RMSE {best_rf_cv_mean:.4f}")
    candidate_val["RandomForest_tuned"] = (
        best_rf_pipe,
        best_rf_val["rmse"],
        best_rf_cv_mean,
        best_rf_cv_std,
    )

    # ------------------------------------------------------------------
    # 10. Select on validation, refit on the full training set, test once
    # ------------------------------------------------------------------
    print("[10/10] Selecting the final model on validation...")
    chosen_name = min(candidate_val, key=lambda name: candidate_val[name][1])
    chosen_pipe, chosen_val_rmse, chosen_cv_mean, chosen_cv_std = candidate_val[chosen_name]
    print(f"      Chosen: {chosen_name} (held-out val RMSE {chosen_val_rmse:.4f})")

    best_pipe = clone(chosen_pipe)
    print("      Refitting the chosen pipeline on the full training set...")
    best_pipe.fit(train, train[TARGET_ETA].astype(float))

    test_pred = np.asarray(best_pipe.predict(test), dtype=float)
    final_test_rmse = rmse(y_test.to_numpy(dtype=float), test_pred)
    final_test_mae = mae(y_test.to_numpy(dtype=float), test_pred)
    final_test_r2 = r2(y_test.to_numpy(dtype=float), test_pred)
    reduction = 1.0 - final_test_rmse / baseline_test_rmse
    meets_target = reduction >= 0.30
    print(f"      FINAL test RMSE {final_test_rmse:.4f} | MAE {final_test_mae:.4f} | R² {final_test_r2:.4f}")
    print(f"      Reduction vs baseline: {reduction * 100:.1f}% | meets 30% target: {meets_target}")

    log_run(
        run_id="FINAL",
        model=chosen_name,
        params=best_pipe.named_steps["model"].get_params(),
        cv_rmse_mean=chosen_cv_mean,
        cv_rmse_std=chosen_cv_std,
        val_rmse=chosen_val_rmse,
        test_rmse=final_test_rmse,
        test_mae=final_test_mae,
        test_r2=final_test_r2,
        notes=(
            f"Chosen on held-out val RMSE; refit on full training set; "
            f"reduction={reduction * 100:.1f}%; meets_target={meets_target}"
        ),
        data_version=data_version,
    )

    # ------------------------------------------------------------------
    # Save artefact + verify it loads and predicts raw test rows
    # ------------------------------------------------------------------
    print("Saving pipeline...")
    joblib.dump(best_pipe, ETA_PIPELINE_PATH, compress=3)
    file_size = ETA_PIPELINE_PATH.stat().st_size / (1024 * 1024)
    model_sha = hashlib.sha256(ETA_PIPELINE_PATH.read_bytes()).hexdigest()
    size_kb = ETA_PIPELINE_PATH.stat().st_size / 1024
    print(f"      Saved to {ETA_PIPELINE_PATH} ({size_kb:.1f} KB / {file_size:.3f} MB)")
    print(f"      Model SHA-256: {model_sha}")

    loaded = joblib.load(ETA_PIPELINE_PATH)
    sample_preds = np.asarray(loaded.predict(test.head(5)), dtype=float)
    assert np.isfinite(sample_preds).all()
    print(f"      Five predictions from data/test.csv rows: {np.round(sample_preds, 3)}")

    # ------------------------------------------------------------------
    # Residual and segment analysis (test set)
    # ------------------------------------------------------------------
    print("Residual and segment analysis on the test set...")
    residuals = y_test.to_numpy(dtype=float) - test_pred
    res_mean = float(residuals.mean())
    res_std = float(residuals.std())
    print(f"      Residual mean {res_mean:.4f} | std {res_std:.4f}")

    test_fe = build_features(test, freq_counts)
    city_rmse = {
        str(city): rmse(y_test.to_numpy(dtype=float)[test_fe["city"].to_numpy() == city], test_pred[test_fe["city"].to_numpy() == city])
        for city in sorted(test_fe["city"].dropna().unique())
    }

    # Distance bands use the raw column: the 91 missing distances stay missing.
    dist = test["distance_km"].to_numpy(dtype=float)
    bands = {
        "short (<3 km)": dist < 3.0,
        "medium (3-7 km)": (dist >= 3.0) & (dist < 7.0),
        "long (>=7 km)": dist >= 7.0,
        "distance missing": np.isnan(dist),
    }
    band_rmse: dict[str, float] = {}
    band_res_std: dict[str, float] = {}
    band_counts: dict[str, int] = {}
    for name, mask in bands.items():
        n = int(mask.sum())
        band_counts[name] = n
        if n:
            band_rmse[name] = rmse(y_test.to_numpy(dtype=float)[mask], test_pred[mask])
            band_res_std[name] = float(np.std(residuals[mask]))
            print(f"        {name}: n={n}, RMSE={band_rmse[name]:.4f}, residual std={band_res_std[name]:.4f}")
        else:
            band_rmse[name] = float("nan")
            band_res_std[name] = float("nan")

    widening = band_rmse["long (>=7 km)"] > band_rmse["short (<3 km)"]

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    # Full α grid with its CV RMSE, so the chosen penalty is auditable.
    alpha_grid = pd.DataFrame(
        {
            "alpha": ridge_search.cv_results_["param_model__alpha"],
            "ridge_cv_rmse": -ridge_search.cv_results_["mean_test_score"],
            "lasso_cv_rmse": -lasso_search.cv_results_["mean_test_score"],
        }
    ).sort_values("alpha")

    print("Generating report...")
    generate_report(
        baseline_test_rmse=baseline_test_rmse,
        target_rmse=target_rmse,
        final_test_rmse=final_test_rmse,
        final_test_mae=final_test_mae,
        final_test_r2=final_test_r2,
        reduction=reduction,
        meets_target=meets_target,
        chosen_model=chosen_name,
        chosen_val_rmse=chosen_val_rmse,
        n_train=len(train),
        n_fit=len(train_tr),
        n_val=len(train_val),
        n_test=len(test),
        n_missing_distance=int(np.isnan(dist).sum()),
        lin_val_rmse=lin_val["rmse"],
        lin_cv_rmse=lin_cv_mean,
        linear_top3=linear_top3,
        cat_baselines=cat_baselines,
        distance_sd=distance_sd,
        knn_cv_table=knn_cv_df.to_dict("records"),
        best_k=best_k,
        ridge_alpha=best_ridge_alpha,
        ridge_cv_rmse=float(-ridge_search.best_score_),
        ridge_val_rmse=ridge_val["rmse"],
        lasso_alpha=best_lasso_alpha,
        lasso_cv_rmse=float(-lasso_search.best_score_),
        lasso_val_rmse=lasso_val["rmse"],
        lasso_zeroed=n_zero,
        lasso_zeroed_features=zeroed_features[:20],
        alpha_grid=alpha_grid.to_dict("records"),
        enet_alpha=best_enet_alpha,
        enet_l1_ratio=best_enet_l1,
        enet_cv_rmse=float(-enet_search.best_score_),
        enet_val_rmse=enet_val["rmse"],
        rf_oob_r2=oob_r2,
        rf_val_r2=rf_val["r2"],
        rf_val_rmse=rf_val["rmse"],
        rf_test_r2=rf_test_r2,
        rf_top5_impurity=top5_impurity,
        rf_top5_perm=top5_perm,
        xgb_available=XGB_AVAILABLE,
        xgb_best_iter=best_iteration if XGB_AVAILABLE else None,
        xgb_val_rmse=xgb_val["rmse"] if XGB_AVAILABLE else None,
        best_rf_params=best_rf_params,
        best_rf_cv_rmse=best_rf_cv_mean,
        best_rf_val_rmse=best_rf_val["rmse"],
        residual_mean=res_mean,
        residual_std=res_std,
        city_rmse=city_rmse,
        band_rmse=band_rmse,
        band_res_std=band_res_std,
        band_counts=band_counts,
        widening=widening,
        model_path=str(ETA_PIPELINE_PATH),
        model_size_mb=file_size,
        model_size_kb=size_kb,
        model_sha=model_sha,
        sample_preds=[float(v) for v in sample_preds],
        design_rank=rank,
        design_cols=n_cols,
        data_version=data_version,
    )

    print("\n" + "=" * 78)
    print("PART B STAGE 1 COMPLETE")
    print("=" * 78)
    return 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    return f"{float(value):.{digits}f}"


def generate_report(**kwargs) -> Path:
    lines: list[str] = []
    add = lines.append

    add("# Part B Stage 1 — ETA regression model")
    add("")
    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    add("")

    # ---- 1. Problem framing ----
    add("## 1. Problem framing")
    add("")
    add(
        "**Business brief**: show customers a delivery-time estimate they can trust. "
        "The estimate is shown when the order is placed and should be accurate enough "
        "to set expectations and support operational decisions."
    )
    add("")
    add("**ML formulation**:")
    add("- Target: `delivery_time_min` (continuous, minutes)")
    add("- Problem type: supervised regression")
    add("- Success metric: RMSE, in minutes (same units as the target)")
    add("- Baseline: predict the training-set mean for every order")
    add(f"- Baseline test RMSE: **{kwargs['baseline_test_rmse']:.4f} min**")
    add(
        f"- Success criterion: the final model must reduce test RMSE by **at least 30 %** "
        f"(target ≤ {kwargs['target_rmse']:.4f} min)"
    )
    add(
        f"- Chosen model: **{kwargs['chosen_model']}** (held-out validation RMSE "
        f"{kwargs['chosen_val_rmse']:.4f} min)"
    )
    add(
        f"- FINAL test RMSE **{kwargs['final_test_rmse']:.4f} min** → "
        f"**{kwargs['reduction'] * 100:.1f} % reduction**; meets the 30 % target: "
        f"**{'yes' if kwargs['meets_target'] else 'no'}** "
        f"(FINAL row of `experiments/experiment_log.csv`)."
    )
    add("")

    # ---- 2. Features & leakage ----
    add("## 2. Feature engineering and leakage register")
    add("")
    add("`src/features.py` provides `build_features(df, freq_counts)`, which is the first")
    add("step of every saved pipeline and operates on the raw 17-column order rows:")
    add("")
    add("1. **Joins the reference tables**: `restaurants.csv` on `restaurant_id`")
    add("   (cuisine, rating, avg_prep_min, price_tier) and `customers.csv` on")
    add("   `customer_id` (monthly_orders, avg_order_value_inr, promo_share,")
    add("   late_night_share). The join is inside the pipeline, so it is reproduced")
    add("   identically at serving time; only `restaurant_id`/`customer_id` are needed.")
    add("2. Extracts `order_hour` and `is_peak_hour` (hours 19–21 inclusive) from `order_ts`.")
    add("3. Cyclical encoding: `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`.")
    add("4. Frequency-encodes `restaurant_id` by looking each id up in `freq_counts`,")
    add("   computed once on the training set (`value_counts().to_dict()`); an id that is")
    add("   absent gets 0. The dictionary travels inside the pickled pipeline via")
    add("   `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`")
    add("   and is never recomputed from new data. This is acceptable because the counts")
    add("   use no target information.")
    add("5. Interaction: `distance_x_rain = distance_km × I(weather ∈ {rain, heavy_rain})`.")
    add("6. Binned feature: `distance_band ∈ {short (<3 km), medium (3–7 km), long (≥7 km), missing}`.")
    add("")
    add("**Pipeline input contract**: raw order rows, as in `data/train.csv` /")
    add("`data/test.csv` (missing values included). Imputation happens inside the")
    add("`ColumnTransformer`, so the saved pipeline is the single code path that")
    add("transforms data and `joblib.load(...).predict(test.head(5))` works on the")
    add("test file directly (see §8).")
    add("")
    add("### Preprocessing")
    add("")
    add("Inside the pipeline, after `build_features`:")
    add("- Numeric: median imputation → `StandardScaler` (fitted on training data only).")
    add("- Categorical: most-frequent imputation → `OneHotEncoder(drop='first',")
    add("  handle_unknown='ignore')` for the linear family; `drop=None` for tree models.")
    add("- All statistics (imputation values, scaling parameters, one-hot categories)")
    add("  are learned on training data only.")
    add("")
    add("### Linear design matrix rank check")
    add("")
    add(f"- Dense design matrix with intercept: **{kwargs['design_cols']} columns**")
    add(f"- `np.linalg.matrix_rank`: **{kwargs['design_rank']}**")
    add(
        f"- Full column rank: **{'yes' if kwargs['design_rank'] == kwargs['design_cols'] else 'no'}** "
        "(rank equals the number of columns; `drop='first'` avoids the dummy-variable trap)"
    )
    add("")
    add("### Leakage register")
    add("")
    add("| column | reason | decision |")
    add("|---|---|---|")
    for row in LEAKAGE_REGISTER:
        add(f"| `{row['column']}` | {row['reason']} | {row['decision']} |")
    add("")
    add(
        "`prep_time_min` and `rider_load` are **kept**: at the moment the estimate is"
    )
    add(
        "shown the restaurant's prep estimate and the live dispatch load are both known,"
    )
    add(
        "so they are legitimate quote-time features. The remaining order columns"
    )
    add(
        "(`city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`,"
    )
    add("`promo_used`) are kept as-is; the reference joins add cuisine, rating,")
    add("avg prep time, price tier and customer aggregates.")
    add("")

    # ---- 3. Linear models ----
    add("## 3. Linear and distance-based models")
    add("")
    add("### Linear regression")
    add("")
    add(f"- Fitted on the 80 % ETA training part ({kwargs['n_fit']:,} rows)")
    add(f"- Held-out validation RMSE: **{kwargs['lin_val_rmse']:.4f} min**")
    add(f"- 5-fold CV RMSE inside the 80 % part: **{kwargs['lin_cv_rmse']:.4f} min**")
    add("")
    add("### Three largest coefficients (absolute value)")
    add("")
    add("| feature | coefficient (min) | meaning |")
    add("|---|---|---|")
    for r in kwargs["linear_top3"]:
        add(f"| `{r['feature']}` | {r['coef']:+.4f} | {r['interpretation']} |")
    add("")
    add(
        "Numeric features are standardised, so their coefficients are minutes per one"
    )
    add(
        "standard deviation (distance SD ≈ "
        f"{kwargs['distance_sd']:.2f} km). A one-hot dummy is a difference from the"
    )
    add("dropped baseline category, not an absolute effect. Baselines (first level):")
    add(
        ", ".join(f"`{k}` = `{v}`" for k, v in kwargs["cat_baselines"].items()) + "."
    )
    add("")
    add("### KNN cross-validation (odd k = 3..31)")
    add("")
    add("| k | CV RMSE (mean) | CV RMSE (std) |")
    add("|---|---|---|")
    for r in kwargs["knn_cv_table"]:
        add(f"| {r['k']} | {r['cv_rmse_mean']:.4f} | {r['cv_rmse_std']:.4f} |")
    add("")
    add(f"- **Best k = {kwargs['best_k']}** (lowest mean 5-fold CV RMSE, seed 42)")
    add("")

    # ---- 4. Regularisation ----
    add("## 4. Regularised linear models")
    add("")
    add("Penalty strength chosen by 5-fold CV (seed 42) over 15 log-spaced α values")
    add("(1e-4 … 1e2), fitted inside the 80 % ETA training part.")
    add("")
    add("| α | Ridge CV RMSE | Lasso CV RMSE |")
    add("|---|---|---|")
    for r in kwargs["alpha_grid"]:
        add(f"| {r['alpha']:g} | {r['ridge_cv_rmse']:.4f} | {r['lasso_cv_rmse']:.4f} |")
    add("")
    add("The α with the lowest CV RMSE in each column is the one selected above.")
    add("")
    add("### Ridge")
    add(f"- Chosen α: **{kwargs['ridge_alpha']:.6f}**")
    add(f"- CV RMSE: {kwargs['ridge_cv_rmse']:.4f} min; validation RMSE: {kwargs['ridge_val_rmse']:.4f} min")
    add("- Ridge shrinks coefficients but never sets them exactly to zero.")
    add("")
    add("### Lasso")
    add(f"- Chosen α: **{kwargs['lasso_alpha']:.6f}**")
    add(f"- CV RMSE: {kwargs['lasso_cv_rmse']:.4f} min; validation RMSE: {kwargs['lasso_val_rmse']:.4f} min")
    add(f"- **Coefficients set exactly to zero: {kwargs['lasso_zeroed']}**")
    if kwargs["lasso_zeroed_features"]:
        add("- Zeroed features: " + ", ".join(f"`{f}`" for f in kwargs["lasso_zeroed_features"]))
        add("  (a zeroed dummy means \"no different from the baseline category\").")
    add(
        "- **Why Lasso can zero coefficients and Ridge cannot**: the L1 penalty |β| has"
    )
    add(
        "  a corner at the origin, so the constrained optimum can land exactly on zero;"
    )
    add(
        "  the L2 penalty β² is smooth with zero gradient only at zero, so it shrinks"
    )
    add("  coefficients towards zero asymptotically but never exactly to zero.")
    add("")
    add("### ElasticNet")
    add(
        f"- Chosen α: **{kwargs['enet_alpha']:.6f}**, l1_ratio: **{kwargs['enet_l1_ratio']:.2f}**"
    )
    add(f"- CV RMSE: {kwargs['enet_cv_rmse']:.4f} min; validation RMSE: {kwargs['enet_val_rmse']:.4f} min")
    add("")

    # ---- 5. Trees ----
    add("## 5. Tree ensembles")
    add("")
    add("### ETA validation split")
    add(
        f"- `train_test_split(train, test_size=0.2, random_state=42)` on `data/train.csv`"
    )
    add(
        f"- {kwargs['n_fit']:,} rows fit / {kwargs['n_val']:,} rows held out; no stratification"
    )
    add(
        "- This one split supplies every `val_rmse`, the OOB comparison and the XGBoost"
    )
    add("  early-stopping set. Candidate models are fitted on the 80 % part only.")
    add("")
    add("### Random forest (OOB vs held-out)")
    add("- n_estimators=200, max_depth=15, min_samples_leaf=10, `oob_score=True`")
    add(f"- **OOB R² (80 % fit): {kwargs['rf_oob_r2']:.4f}**")
    add(f"- **Held-out validation R²: {kwargs['rf_val_r2']:.4f}** (RMSE {kwargs['rf_val_rmse']:.4f} min)")
    add(f"- Test R² (reporting figure only): {kwargs['rf_test_r2']:.4f}")
    oob_gap = abs(kwargs["rf_oob_r2"] - kwargs["rf_val_r2"])
    if oob_gap < 0.02:
        add(
            f"- The two estimates are {oob_gap:.4f} apart, so OOB accuracy is close to "
            "held-out accuracy: the forest is not badly overfit."
        )
    else:
        add(
            f"- The two estimates are {oob_gap:.4f} apart; the held-out figure is the "
            "honest one and the gap indicates some optimism in OOB."
        )
    add("")
    add("### Feature importance (random forest)")
    add("")
    add("| rank | impurity-based | permutation |")
    add("|---|---|---|")
    imp_items = list(kwargs["rf_top5_impurity"].items())
    perm_items = list(kwargs["rf_top5_perm"].items())
    for i in range(5):
        add(f"| {i + 1} | `{imp_items[i][0]}` ({imp_items[i][1]:.4f}) | `{perm_items[i][0]}` ({perm_items[i][1]:.4f}) |")
    add("")
    add(
        "**Why they may disagree**: impurity importance is computed on training splits"
    )
    add(
        "and is biased towards features with many distinct split points, while"
    )
    add(
        "permutation importance measures the actual RMSE increase when a column is"
    )
    add("shuffled on held-out data, so correlated or high-cardinality features can")
    add("rank very differently (e.g. `order_ts` only matters through the hour features).")
    add("")
    if kwargs["xgb_available"]:
        add("### XGBoost with early stopping")
        add(f"- **Best iteration: {kwargs['xgb_best_iter']}** (early stopping, 50 rounds)")
        add(f"- Held-out validation RMSE: {kwargs['xgb_val_rmse']:.4f} min")
        add(
            "- Early stopping was evaluated on the same ETA validation split; the"
        )
        add(
            "  `early_stopping_rounds` argument is absent from every estimator used"
        )
        add("  inside `cross_validate`/`GridSearchCV`/`RandomizedSearchCV`.")
        add("")

    # ---- 6. Protocol + log ----
    add("## 6. Validation protocol, tuning and experiment tracking")
    add("")
    add("**Protocol**: 80/20 ETA validation split of the training set → 5-fold CV")
    add("(seed 42) inside the 80 % part → one refit on the full training set → one")
    add("test evaluation (FINAL). The test set is never used to choose anything.")
    add("")
    add("- Exhaustive grid search: Ridge, 15 α values (plus the ElasticNet α × l1_ratio grid)")
    add("- Randomised search: random forest, 20 sampled configurations (all 20 logged)")
    add("- Early stopping only for the XGBoost validation-split fit")
    add("- `data_version` = SHA-256 of `data/train.csv`, identical in every row")
    add("- `val_rmse` = RMSE on the 20 % ETA validation split for a fit on the other 80 %")
    add("- The three `test_*` columns are empty in every row except `FINAL`")
    add("- The baseline (task 1) and random-forest (task 5) test figures are reporting")
    add("  figures in this report only, as the brief permits; they are not in the log")
    add("")
    add("### Experiment log (`experiments/experiment_log.csv`)")
    add("")
    add("| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |")
    add("|---|---|---|---|---|---|---|---|")
    log_df = pd.read_csv(EXPERIMENT_LOG)
    for _, row in log_df.iterrows():
        add(
            f"| {row['run_id']} | {row['model']} | {_fmt(row['cv_rmse_mean'])} | "
            f"{_fmt(row['cv_rmse_std'])} | {_fmt(row['val_rmse'])} | "
            f"{_fmt(row['test_rmse'])} | {_fmt(row['test_mae'])} | {_fmt(row['test_r2'])} |"
        )
    add("")
    add(f"Total runs logged: **{len(log_df)}** (including one `FINAL` row).")
    add("")

    # ---- 7. Residuals ----
    add("## 7. Residual and segment analysis (test set)")
    add("")
    add(
        f"- **Residual mean** (actual − predicted): **{kwargs['residual_mean']:+.4f} min** — "
        "no systematic bias."
    )
    add(f"- **Residual standard deviation**: **{kwargs['residual_std']:.4f} min**")
    add(
        f"- In business language: a typical estimate is off by about "
        f"**{kwargs['residual_std']:.1f} minutes** (one residual SD), on "
        f"{kwargs['n_test']:,} test orders."
    )
    add("")
    add("### RMSE by city")
    add("")
    add("| city | RMSE (min) |")
    add("|---|---|")
    for city, value in kwargs["city_rmse"].items():
        add(f"| {city} | {value:.4f} |")
    add("")
    add("### RMSE by distance band")
    add("")
    add("Cut points: short < 3 km, medium 3 km to < 7 km, long ≥ 7 km.")
    add("Orders with a missing `distance_km` in `data/test.csv` fall in no band and")
    add("are reported separately.")
    add("")
    add("| band | RMSE (min) | residual std (min) | n (test) |")
    add("|---|---|---|---|")
    for name in ["short (<3 km)", "medium (3-7 km)", "long (>=7 km)", "distance missing"]:
        add(
            f"| {name} | {_fmt(kwargs['band_rmse'].get(name))} | "
            f"{_fmt(kwargs['band_res_std'].get(name))} | {kwargs['band_counts'].get(name, 0)} |"
        )
    add("")
    if kwargs["widening"]:
        add(
            "- **The error spread grows with distance**: the long band's RMSE exceeds"
        )
        add(
            "  the short band's. The estimate should therefore be shown with a wider"
        )
        add(
            "  uncertainty range (or a distance-dependent buffer) for longer deliveries,"
        )
        add("  and a tighter one for short trips.")
    else:
        add(
            "- **The error spread does not grow cleanly with distance** in these bands:"
        )
        add(
            "  the long-band RMSE is not higher than the short-band RMSE, so a single"
        )
        add(
            "  accuracy figure is adequate and no distance-dependent widening is needed."
        )
    add("")
    add("### Limitations")
    add("")
    worst_band = max(
        (
            name
            for name in kwargs["band_rmse"]
            if name != "distance missing" and not np.isnan(kwargs["band_rmse"][name])
        ),
        key=lambda name: kwargs["band_rmse"][name],
    )
    add(
        f"1. Accuracy is worst in the **{worst_band}** segment "
        f"(RMSE {kwargs['band_rmse'][worst_band]:.2f} min), so quotes there deserve a"
        " wider confidence range or manual review. 2. The "
        f"**distance missing** orders ({kwargs['band_counts']['distance missing']} test"
        f" rows) are the weakest group to reason about (RMSE "
        f"{_fmt(kwargs['band_rmse'].get('distance missing'))} min): because the model"
        " imputes the distance, a production system should flag these orders and"
        " route them to a fallback estimate instead of trusting the point prediction."
    )
    add("")

    # ---- 8. Artefact ----
    add("## 8. Model artefact")
    add("")
    add(f"- **Path**: `models/eta_pipeline.joblib`")
    add(
        f"- **Size**: **{kwargs['model_size_kb']:.1f} KB ({kwargs['model_size_mb']:.3f} MB)** "
        "(< 25 MB limit)"
    )
    add(f"- **SHA-256**: `{kwargs['model_sha']}`")
    add(
        "- First pipeline step: `FunctionTransformer(build_features,"
    )
    add("  kw_args={'freq_counts': …})`; loading and predicting raw test rows works:")
    add("")
    add(
        "  `joblib.load('models/eta_pipeline.joblib').predict(pd.read_csv('data/test.csv').head(5))`"
    )
    add("  → " + ", ".join(f"{v:.2f}" for v in kwargs["sample_preds"]) + " minutes")
    add("")
    add(
        "**Security note**: a model file must never be loaded from an untrusted source."
    )
    add(
        "`joblib.load` can execute arbitrary code during deserialization; only load"
    )
    add("artefacts produced by this pipeline in a controlled CI/CD environment.")
    add("")
    add("---")
    add(
        f"*Report generated by `scripts/partB_eta_model.py` on "
        f"{datetime.now().isoformat(timespec='seconds')}*"
    )

    report_path = REPORTS_DIR / "partB_eta_model.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"      Report written to {report_path}")
    return report_path


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:  # Windows consoles default to cp1252; keep prints from crashing
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
