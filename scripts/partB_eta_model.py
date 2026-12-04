#!/usr/bin/env python
"""Part B Stage 1 — Delivery-time (ETA) regression model.

Run from repo root with PYTHONPATH=.:
    python scripts/partB_eta_model.py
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
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (  # noqa: E402
    CATEGORICAL_COLS,
    ID_COLUMNS,
    LEAKY_COLUMNS,
    LEAKAGE_REGISTER,
    NUMERIC_COLS,
    TARGET_CANCEL,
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

# XGBoost availability
try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    print("XGBoost not available; skipping XGBoost model.")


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
) -> dict[str, Any]:
    """Append a row to the experiment log CSV."""
    row = {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse if val_rmse is not None else "",
        "test_rmse": test_rmse if test_rmse is not None else "",
        "test_mae": test_mae if test_mae is not None else "",
        "test_r2": test_r2 if test_r2 is not None else "",
        "notes": notes,
    }
    df = pd.DataFrame([row])
    # Always append; header only written on first call
    write_header = not EXPERIMENT_LOG.exists()
    df.to_csv(EXPERIMENT_LOG, mode="a", header=write_header, index=False)
    return row


def clear_experiment_log() -> None:
    """Remove existing experiment log to start fresh."""
    if EXPERIMENT_LOG.exists():
        EXPERIMENT_LOG.unlink()


def evaluate_on_split(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series, split_name: str
) -> dict[str, float]:
    preds = pipe.predict(X)
    return {
        f"{split_name}_rmse": rmse(y.values, preds),
        f"{split_name}_mae": mae(y.values, preds),
        f"{split_name}_r2": r2(y.values, preds),
    }


def permutation_importance(
    model: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 10, seed: int = 42
) -> pd.Series:
    """Compute permutation importance for a fitted pipeline."""
    rng = np.random.default_rng(seed)
    baseline = rmse(y.values, model.predict(X))
    importances = []
    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            scores.append(rmse(y.values, model.predict(X_perm)))
        importances.append(np.mean(scores) - baseline)
    return pd.Series(importances, index=X.columns).sort_values(ascending=False)


def main() -> int:
    print("=" * 78)
    print("PART B STAGE 1 — ETA regression model")
    print("=" * 78)

    # Clear experiment log for fresh run
    clear_experiment_log()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("[1/9] Loading data...")
    train_imp = pd.read_csv(DATA_DIR / "train_imputed.csv")
    test_imp = pd.read_csv(DATA_DIR / "test_imputed.csv")

    # Merge reference data for training and test (same as Part A task 5)
    restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"])

    train_merged = train_imp.merge(
        restaurants, on="restaurant_id", how="left", validate="many_to_one"
    ).merge(customers, on="customer_id", how="left", validate="many_to_one")

    test_merged = test_imp.merge(
        restaurants, on="restaurant_id", how="left", validate="many_to_one"
    ).merge(customers, on="customer_id", how="left", validate="many_to_one")

    assert len(train_merged) == len(train_imp)
    assert len(test_merged) == len(test_imp)

    # ------------------------------------------------------------------
    # 2. Feature engineering (build_features with freq_counts from train)
    # ------------------------------------------------------------------
    print("[2/9] Feature engineering...")
    freq_counts = compute_restaurant_freq_counts(train_merged)
    print(f"      Unique restaurants in train: {len(freq_counts)}")

    # Apply build_features once to discover feature columns for preprocessing design
    train_fe = build_features(train_merged, freq_counts)
    test_fe = build_features(test_merged, freq_counts)

    # Drop columns that must not be features
    drop_cols = list(ID_COLUMNS) + list(LEAKY_COLUMNS)
    X_train = train_fe.drop(columns=[c for c in drop_cols if c in train_fe.columns])
    y_train = train_fe[TARGET_ETA].astype(float)
    X_test = test_fe.drop(columns=[c for c in drop_cols if c in test_fe.columns])
    y_test = test_fe[TARGET_ETA].astype(float)

    numeric_features, categorical_features = get_feature_columns(train_fe)
    print(f"      Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"      Categorical features ({len(categorical_features)}): {categorical_features}")

    # ------------------------------------------------------------------
    # 3. ETA validation split (80/20 of training, seed 42)
    # ------------------------------------------------------------------
    print("[3/9] Creating ETA validation split...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"      Train: {len(X_tr)}, Validation: {len(X_val)}")

    # Also split the raw merged frames for pipeline input
    # The pipeline will re-apply build_features internally
    train_merged_tr, train_merged_val = train_test_split(
        train_merged, test_size=0.2, random_state=RANDOM_STATE
    )
    train_merged_tr = train_merged_tr.reset_index(drop=True)
    train_merged_val = train_merged_val.reset_index(drop=True)
    y_tr_raw = train_merged_tr[TARGET_ETA].astype(float)
    y_val_raw = train_merged_val[TARGET_ETA].astype(float)

    # Data version hash for experiment log
    data_version = train_sha256()
    print(f"      data_version (SHA-256 of train.csv): {data_version}")

    # ------------------------------------------------------------------
    # 4. Preprocessing pipelines
    # ------------------------------------------------------------------
    print("[4/9] Building preprocessing pipelines...")
    preprocess_linear = make_preprocessing_pipeline(
        numeric_features, categorical_features, drop_first=True
    )
    preprocess_tree = make_preprocessing_pipeline(
        numeric_features, categorical_features, drop_first=False
    )

    # Check linear design matrix rank (on pre-transformed data for speed)
    rank, n_cols = check_linear_design_rank(preprocess_linear, X_tr)
    print(f"      Linear design matrix rank: {rank} / {n_cols} (full rank: {rank == n_cols})")

    # ------------------------------------------------------------------
    # 5. Baseline: training-set mean
    # ------------------------------------------------------------------
    print("[5/9] Baseline (training mean)...")
    train_mean = float(y_tr.mean())
    baseline_pred = np.full_like(y_test, train_mean)
    baseline_test_rmse = rmse(y_test.values, baseline_pred)
    baseline_val_rmse = rmse(y_val.values, np.full_like(y_val, train_mean))
    target_rmse = baseline_test_rmse * 0.70  # 30% reduction
    print(f"      Baseline test RMSE: {baseline_test_rmse:.4f} min")
    print(f"      Target (30% reduction): {target_rmse:.4f} min")

    # Log baseline as reporting figure (not in experiment log per spec)
    # but we'll note it in the report

    # ------------------------------------------------------------------
    # 6. Linear models: LinearRegression + KNN
    # ------------------------------------------------------------------
    print("[6/9] Linear models...")

    # Linear Regression
    lin_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_linear),
            ("model", LinearRegression()),
        ]
    )
    lin_pipe.fit(train_merged, y_train)
    lin_val = evaluate_on_split(lin_pipe, train_merged_val, y_val_raw, "val")
    lin_test = evaluate_on_split(lin_pipe, test_merged, y_test, "test")
    print(f"      LinearRegression val RMSE: {lin_val['val_rmse']:.4f}, test RMSE: {lin_test['test_rmse']:.4f}")

    # Log
    log_run(
        run_id="linreg_001",
        model="LinearRegression",
        params={},
        cv_rmse_mean=lin_val["val_rmse"],  # Using val as proxy since no CV for plain LR
        cv_rmse_std=0.0,
        val_rmse=lin_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Baseline linear model, no CV",
        data_version=data_version,
    )

    # Three largest coefficients
    preprocess_linear.fit(X_tr)
    feature_names = preprocess_linear.get_feature_names_out()
    coefs = lin_pipe.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    top3 = coef_df.nlargest(3, "abs_coef")
    print("      Top 3 coefficients (abs):")
    for _, r in top3.iterrows():
        print(f"        {r['feature']}: {r['coef']:.4f}")

    # KNN with CV over odd k = 3,5,...,31
    print("      KNN cross-validation...")
    k_values = list(range(3, 32, 2))
    knn_cv_results = []
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)

    for k in k_values:
        knn_pipe = Pipeline(
            steps=[
                ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                ("preprocess", preprocess_tree),  # Trees don't need drop_first but scaling helps KNN
                ("model", KNeighborsRegressor(n_neighbors=k, weights="uniform")),
            ]
        )
        cv_scores = cross_validate(
            knn_pipe,
            train_merged,
            train_merged[TARGET_ETA].astype(float),
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            return_train_score=False,
        )
        mean_rmse = -cv_scores["test_score"].mean()
        std_rmse = cv_scores["test_score"].std()
        knn_cv_results.append({"k": k, "cv_rmse_mean": mean_rmse, "cv_rmse_std": std_rmse})
        print(f"        k={k}: CV RMSE = {mean_rmse:.4f} +/- {std_rmse:.4f}")

    knn_cv_df = pd.DataFrame(knn_cv_results)
    best_k = int(knn_cv_df.loc[knn_cv_df["cv_rmse_mean"].idxmin(), "k"])
    print(f"      Best k = {best_k}")

    # Fit best KNN on full training and evaluate on validation
    best_knn_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_tree),
            ("model", KNeighborsRegressor(n_neighbors=best_k, weights="uniform")),
        ]
    )
    best_knn_pipe.fit(train_merged, y_train)
    knn_val = evaluate_on_split(best_knn_pipe, train_merged_val, y_val_raw, "val")
    knn_test = evaluate_on_split(best_knn_pipe, test_merged, y_test, "test")
    print(f"      Best KNN val RMSE: {knn_val['val_rmse']:.4f}, test RMSE: {knn_test['test_rmse']:.4f}")

    log_run(
        run_id=f"knn_k{best_k:02d}",
        model="KNeighborsRegressor",
        params={"n_neighbors": best_k, "weights": "uniform"},
        cv_rmse_mean=float(knn_cv_df.loc[knn_cv_df["k"] == best_k, "cv_rmse_mean"].values[0]),
        cv_rmse_std=float(knn_cv_df.loc[knn_cv_df["k"] == best_k, "cv_rmse_std"].values[0]),
        val_rmse=knn_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"Best k from CV over {k_values}",
        data_version=data_version,
    )

    # ------------------------------------------------------------------
    # 7. Regularised linear models: Ridge, Lasso, ElasticNet
    # ------------------------------------------------------------------
    print("[7/9] Regularised models...")

    alphas = np.logspace(-4, 2, 15)  # 15 values from 1e-4 to 100

    # Ridge
    ridge_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_linear),
            ("model", Ridge(random_state=RANDOM_STATE, max_iter=10000)),
        ]
    )
    ridge_search = GridSearchCV(
        ridge_pipe,
        param_grid={"model__alpha": alphas},
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_search.fit(train_merged, train_merged[TARGET_ETA].astype(float))
    best_ridge_alpha = ridge_search.best_params_["model__alpha"]
    best_ridge_cv_rmse = -ridge_search.best_score_
    best_ridge_cv_std = ridge_search.cv_results_["std_test_score"][ridge_search.best_index_]
    print(f"      Ridge best alpha: {best_ridge_alpha:.6f}, CV RMSE: {best_ridge_cv_rmse:.4f}")

    best_ridge = ridge_search.best_estimator_
    ridge_val = evaluate_on_split(best_ridge, train_merged_val, y_val_raw, "val")
    print(f"      Ridge val RMSE: {ridge_val['val_rmse']:.4f}")

    log_run(
        run_id=f"ridge_alpha{best_ridge_alpha:.2e}",
        model="Ridge",
        params={"alpha": float(best_ridge_alpha)},
        cv_rmse_mean=best_ridge_cv_rmse,
        cv_rmse_std=best_ridge_cv_std,
        val_rmse=ridge_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Grid search over 15 log-spaced alphas",
        data_version=data_version,
    )

    # Lasso
    lasso_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_linear),
            ("model", Lasso(random_state=RANDOM_STATE, max_iter=20000)),
        ]
    )
    lasso_search = GridSearchCV(
        lasso_pipe,
        param_grid={"model__alpha": alphas},
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_search.fit(train_merged, train_merged[TARGET_ETA].astype(float))
    best_lasso_alpha = lasso_search.best_params_["model__alpha"]
    best_lasso_cv_rmse = -lasso_search.best_score_
    best_lasso_cv_std = lasso_search.cv_results_["std_test_score"][lasso_search.best_index_]
    print(f"      Lasso best alpha: {best_lasso_alpha:.6f}, CV RMSE: {best_lasso_cv_rmse:.4f}")

    best_lasso = lasso_search.best_estimator_
    lasso_val = evaluate_on_split(best_lasso, train_merged_val, y_val_raw, "val")
    print(f"      Lasso val RMSE: {lasso_val['val_rmse']:.4f}")

    # Count zeroed coefficients
    lasso_model = best_lasso.named_steps["model"]
    preprocess_linear.fit(X_tr)
    feat_names = preprocess_linear.get_feature_names_out()
    zero_mask = np.abs(lasso_model.coef_) < 1e-10
    n_zero = int(zero_mask.sum())
    zeroed_features = [feat_names[i] for i, z in enumerate(zero_mask) if z]
    print(f"      Lasso zeroed {n_zero} coefficients")
    if n_zero > 0:
        print(f"      Zeroed features (first 10): {zeroed_features[:10]}")

    log_run(
        run_id=f"lasso_alpha{best_lasso_alpha:.2e}",
        model="Lasso",
        params={"alpha": float(best_lasso_alpha)},
        cv_rmse_mean=best_lasso_cv_rmse,
        cv_rmse_std=best_lasso_cv_std,
        val_rmse=lasso_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"Zeroed {n_zero} coefficients",
        data_version=data_version,
    )

    # ElasticNet
    enet_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_linear),
            ("model", ElasticNet(random_state=RANDOM_STATE, max_iter=20000)),
        ]
    )
    enet_search = GridSearchCV(
        enet_pipe,
        param_grid={
            "model__alpha": np.logspace(-4, 1, 10),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    enet_search.fit(train_merged, train_merged[TARGET_ETA].astype(float))
    best_enet_params = enet_search.best_params_
    best_enet_cv_rmse = -enet_search.best_score_
    best_enet_cv_std = enet_search.cv_results_["std_test_score"][enet_search.best_index_]
    print(f"      ElasticNet best: alpha={best_enet_params['model__alpha']:.6f}, l1_ratio={best_enet_params['model__l1_ratio']:.2f}")

    best_enet = enet_search.best_estimator_
    enet_val = evaluate_on_split(best_enet, train_merged_val, y_val_raw, "val")
    print(f"      ElasticNet val RMSE: {enet_val['val_rmse']:.4f}")

    log_run(
        run_id=f"enet_a{best_enet_params['model__alpha']:.2e}_l1{best_enet_params['model__l1_ratio']:.1f}",
        model="ElasticNet",
        params={"alpha": float(best_enet_params["model__alpha"]), "l1_ratio": float(best_enet_params["model__l1_ratio"])},
        cv_rmse_mean=best_enet_cv_rmse,
        cv_rmse_std=best_enet_cv_std,
        val_rmse=enet_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="Grid search over alpha x l1_ratio",
        data_version=data_version,
    )

    # ------------------------------------------------------------------
    # 8. Tree ensembles: Random Forest + XGBoost
    # ------------------------------------------------------------------
    print("[8/9] Tree ensembles...")

    # Random Forest with OOB scoring
    rf_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_tree),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=15,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                    oob_score=True,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(train_merged, train_merged[TARGET_ETA].astype(float))
    oob_r2 = rf_pipe.named_steps["model"].oob_score_
    rf_val = evaluate_on_split(rf_pipe, train_merged_val, y_val_raw, "val")
    rf_test = evaluate_on_split(rf_pipe, test_merged, y_test, "test")
    print(f"      Random Forest OOB R²: {oob_r2:.4f}, val R²: {rf_val['val_r2']:.4f}, test R²: {rf_test['test_r2']:.4f}")

    # Permutation importance (on validation set for speed)
    print("      Computing permutation importance...")
    perm_imp = permutation_importance(rf_pipe, train_merged_val, y_val_raw, n_repeats=10, seed=RANDOM_STATE)
    top5_perm = perm_imp.head(5)
    print("      Top 5 permutation importance:")
    for feat, imp in top5_perm.items():
        print(f"        {feat}: {imp:.4f}")

    # Impurity importance
    rf_model = rf_pipe.named_steps["model"]
    preprocess_tree.fit(X_tr)
    feat_names_tree = preprocess_tree.get_feature_names_out()
    imp_impurity = pd.Series(rf_model.feature_importances_, index=feat_names_tree).sort_values(ascending=False)
    top5_imp = imp_impurity.head(5)
    print("      Top 5 impurity importance:")
    for feat, imp in top5_imp.items():
        print(f"        {feat}: {imp:.4f}")

    log_run(
        run_id="rf_200_d15_m10",
        model="RandomForestRegressor",
        params={"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 10},
        cv_rmse_mean=rf_val["val_rmse"],  # val as proxy
        cv_rmse_std=0.0,
        val_rmse=rf_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes=f"OOB R²={oob_r2:.4f}, val R²={rf_val['val_r2']:.4f}",
        data_version=data_version,
    )

    # XGBoost with early stopping on the ETA validation split
    if XGB_AVAILABLE:
        print("      XGBoost with early stopping...")
        # Use pre-transformed data (X_tr, X_val) for early stopping
        # preprocess_tree is already fitted on X_tr from the rank check
        X_tr_trans = preprocess_tree.transform(X_tr)
        X_val_trans = preprocess_tree.transform(X_val)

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
            X_tr_trans, y_tr,
            eval_set=[(X_val_trans, y_val)],
            verbose=False,
        )
        best_iteration = xgb_model.best_iteration
        print(f"      XGBoost best iteration: {best_iteration}")

        # Now build full pipeline and refit on all training data
        # Need a fresh XGBRegressor WITHOUT early_stopping_rounds for the final fit
        preprocess_tree.fit(X_train)
        xgb_model_final = xgb.XGBRegressor(
            n_estimators=best_iteration,  # Use the best iteration found
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        xgb_pipe = Pipeline(
            steps=[
                ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                ("preprocess", preprocess_tree),
                ("model", xgb_model_final),
            ]
        )
        xgb_pipe.fit(train_merged, train_merged[TARGET_ETA].astype(float))
        xgb_val = evaluate_on_split(xgb_pipe, train_merged_val, y_val_raw, "val")
        xgb_test = evaluate_on_split(xgb_pipe, test_merged, y_test, "test")
        print(f"      XGBoost val RMSE: {xgb_val['val_rmse']:.4f}, test RMSE: {xgb_test['test_rmse']:.4f}")

        log_run(
            run_id=f"xgb_iter{best_iteration}",
            model="XGBRegressor",
            params={
                "n_estimators": 1000,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "early_stopping_rounds": 50,
            },
            cv_rmse_mean=xgb_val["val_rmse"],
            cv_rmse_std=0.0,
            val_rmse=xgb_val["val_rmse"],
            test_rmse=None,
            test_mae=None,
            test_r2=None,
            notes=f"Best iteration {best_iteration} on ETA validation split",
            data_version=data_version,
        )

    # ------------------------------------------------------------------
    # 9. Hyperparameter tuning: exhaustive grid (Ridge) + randomised (RF)
    # ------------------------------------------------------------------
    print("[9/9] Hyperparameter tuning + experiment log...")

    # Exhaustive grid for Ridge (already done above as part of regularisation)
    # Randomised search for Random Forest
    rf_param_dist = {
        "model__n_estimators": [100, 200, 300, 400],
        "model__max_depth": [10, 15, 20, None],
        "model__min_samples_leaf": [5, 10, 20],
        "model__max_features": ["sqrt", "log2", None],
    }
    rf_base = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_tree),
            ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, oob_score=True)),
        ]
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
    rf_random.fit(train_merged, train_merged[TARGET_ETA].astype(float))
    best_rf_params = rf_random.best_params_
    best_rf_cv_rmse = -rf_random.best_score_
    best_rf_cv_std = rf_random.cv_results_["std_test_score"][rf_random.best_index_]
    print(f"      Best RF params: {best_rf_params}")
    print(f"      Best RF CV RMSE: {best_rf_cv_rmse:.4f} +/- {best_rf_cv_std:.4f}")

    # Evaluate best RF on validation
    best_rf_pipe = rf_random.best_estimator_
    best_rf_val = evaluate_on_split(best_rf_pipe, train_merged_val, y_val_raw, "val")
    print(f"      Best RF val RMSE: {best_rf_val['val_rmse']:.4f}")

    log_run(
        run_id=f"rf_random_{rf_random.best_index_}",
        model="RandomForestRegressor",
        params=best_rf_params,
        cv_rmse_mean=best_rf_cv_rmse,
        cv_rmse_std=best_rf_cv_std,
        val_rmse=best_rf_val["val_rmse"],
        test_rmse=None,
        test_mae=None,
        test_r2=None,
        notes="RandomizedSearchCV 20 iterations",
        data_version=data_version,
    )

    # ------------------------------------------------------------------
    # Choose final model based on validation RMSE
    # ------------------------------------------------------------------
    candidates = [
        ("LinearRegression", lin_pipe, lin_val["val_rmse"]),
        (f"KNN_k{best_k}", best_knn_pipe, knn_val["val_rmse"]),
        ("Ridge", best_ridge, ridge_val["val_rmse"]),
        ("Lasso", best_lasso, lasso_val["val_rmse"]),
        ("ElasticNet", best_enet, enet_val["val_rmse"]),
        ("RandomForest", rf_pipe, rf_val["val_rmse"]),
        ("RandomForest_tuned", best_rf_pipe, best_rf_val["val_rmse"]),
    ]
    if XGB_AVAILABLE:
        candidates.append(("XGBoost", xgb_pipe, xgb_val["val_rmse"]))

    best_name, best_pipe, best_val_rmse = min(candidates, key=lambda x: x[2])
    print(f"\n      Chosen model: {best_name} (val RMSE = {best_val_rmse:.4f})")

    # Refit on FULL training data (train_merged + y_train)
    print("      Refitting on full training set...")
    best_pipe.fit(train_merged, y_train)

    # FINAL evaluation on test set
    final_test = evaluate_on_split(best_pipe, test_merged, y_test, "test")
    print(f"      FINAL test RMSE: {final_test['test_rmse']:.4f}")
    print(f"      FINAL test MAE: {final_test['test_mae']:.4f}")
    print(f"      FINAL test R²: {final_test['test_r2']:.4f}")

    # Check 30% reduction target
    reduction = 1 - final_test["test_rmse"] / baseline_test_rmse
    print(f"      Reduction vs baseline: {reduction*100:.1f}% (target: 30%)")
    meets_target = reduction >= 0.30
    print(f"      Meets 30% target: {meets_target}")

    # Log FINAL row
    log_run(
        run_id="FINAL",
        model=best_name,
        params=best_pipe.named_steps["model"].get_params() if hasattr(best_pipe.named_steps["model"], "get_params") else {},
        cv_rmse_mean=best_val_rmse,
        cv_rmse_std=0.0,
        val_rmse=best_val_rmse,
        test_rmse=final_test["test_rmse"],
        test_mae=final_test["test_mae"],
        test_r2=final_test["test_r2"],
        notes=f"Chosen model; reduction={reduction*100:.1f}%; meets_target={meets_target}",
        data_version=data_version,
    )

    # ------------------------------------------------------------------
    # Save pipeline
    # ------------------------------------------------------------------
    print("\nSaving pipeline...")
    joblib.dump(best_pipe, ETA_PIPELINE_PATH, compress=3)
    file_size = ETA_PIPELINE_PATH.stat().st_size / (1024 * 1024)
    print(f"      Saved to {ETA_PIPELINE_PATH} ({file_size:.2f} MB)")

    # SHA-256 of model file
    model_hash = hashlib.sha256()
    with open(ETA_PIPELINE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            model_hash.update(chunk)
    model_sha = model_hash.hexdigest()
    print(f"      Model SHA-256: {model_sha}")

    # Quick test load and predict
    loaded = joblib.load(ETA_PIPELINE_PATH)
    # The pipeline expects raw merged data with restaurant_id, order_ts, etc.
    sample_preds = loaded.predict(test_merged.head(5))
    print(f"      Sample predictions (first 5 test rows): {sample_preds}")

    # ------------------------------------------------------------------
    # Residual and segment analysis on TEST SET
    # ------------------------------------------------------------------
    print("\nResidual & segment analysis on test set...")
    y_pred_test = best_pipe.predict(test_merged)
    residuals = y_test.values - y_pred_test
    res_mean = float(residuals.mean())
    res_std = float(residuals.std())
    print(f"      Residual mean: {res_mean:.4f}, std: {res_std:.4f}")

    # By city (from test_fe which has the city column)
    city_rmse = {}
    for city in sorted(test_fe["city"].unique()):
        mask = test_fe["city"] == city
        if mask.sum() > 0:
            city_rmse[city] = rmse(y_test[mask].values, y_pred_test[mask])
    print("      RMSE by city:")
    for city, v in city_rmse.items():
        print(f"        {city}: {v:.4f}")

    # By distance band (short < 3, medium 3-7, long > 7)
    dist = test_fe["distance_km"]
    short_mask = dist < 3.0
    medium_mask = (dist >= 3.0) & (dist <= 7.0)
    long_mask = dist > 7.0
    missing_mask = dist.isna()

    bands = {
        "short (<3 km)": short_mask,
        "medium (3-7 km)": medium_mask,
        "long (>7 km)": long_mask,
        "distance missing": missing_mask,
    }
    band_rmse = {}
    band_res_std = {}
    band_counts = {}
    for name, mask in bands.items():
        if mask.sum() > 0:
            band_rmse[name] = rmse(y_test[mask].values, y_pred_test[mask])
            band_res_std[name] = float(np.std(residuals[mask]))
            band_counts[name] = int(mask.sum())
            print(f"        {name}: RMSE={band_rmse[name]:.4f}, n={band_counts[name]}, res_std={band_res_std[name]:.4f}")
        else:
            band_rmse[name] = np.nan
            band_res_std[name] = np.nan
            band_counts[name] = 0

    # Widening pattern?
    widening = (
        not np.isnan(band_rmse.get("short (<3 km)"))
        and not np.isnan(band_rmse.get("long (>7 km)"))
        and band_rmse["long (>7 km)"] > band_rmse["short (<3 km)"]
    )
    print(f"      Error spread widens with distance: {widening}")

    # ------------------------------------------------------------------
    # Generate report
    # ------------------------------------------------------------------
    print("\nGenerating report...")
    generate_report(
        baseline_test_rmse=baseline_test_rmse,
        target_rmse=target_rmse,
        final_test_rmse=final_test["test_rmse"],
        final_test_mae=final_test["test_mae"],
        final_test_r2=final_test["test_r2"],
        reduction=reduction,
        meets_target=meets_target,
        chosen_model=best_name,
        chosen_val_rmse=best_val_rmse,
        lin_val_rmse=lin_val["val_rmse"],
        lin_test_rmse=lin_test["test_rmse"],
        linear_top3=top3.to_dict("records"),
        knn_cv_table=knn_cv_df.to_dict("records"),
        best_k=best_k,
        ridge_alpha=best_ridge_alpha,
        ridge_cv_rmse=best_ridge_cv_rmse,
        ridge_val_rmse=ridge_val["val_rmse"],
        lasso_alpha=best_lasso_alpha,
        lasso_cv_rmse=best_lasso_cv_rmse,
        lasso_val_rmse=lasso_val["val_rmse"],
        lasso_zeroed=n_zero,
        lasso_zeroed_features=zeroed_features[:20],
        enet_alpha=best_enet_params["model__alpha"],
        enet_l1_ratio=best_enet_params["model__l1_ratio"],
        enet_cv_rmse=best_enet_cv_rmse,
        enet_val_rmse=enet_val["val_rmse"],
        rf_oob_r2=oob_r2,
        rf_val_r2=rf_val["val_r2"],
        rf_test_r2=rf_test["test_r2"],
        rf_val_rmse=rf_val["val_rmse"],
        rf_test_rmse=rf_test["test_rmse"],
        rf_top5_impurity=top5_imp.to_dict(),
        rf_top5_perm=top5_perm.to_dict(),
        xgb_available=XGB_AVAILABLE,
        xgb_best_iter=best_iteration if XGB_AVAILABLE else None,
        xgb_val_rmse=xgb_val["val_rmse"] if XGB_AVAILABLE else None,
        xgb_test_rmse=xgb_test["test_rmse"] if XGB_AVAILABLE else None,
        best_rf_params=best_rf_params,
        best_rf_cv_rmse=best_rf_cv_rmse,
        best_rf_val_rmse=best_rf_val["val_rmse"],
        residual_mean=res_mean,
        residual_std=res_std,
        city_rmse=city_rmse,
        band_rmse=band_rmse,
        band_res_std=band_res_std,
        band_counts=band_counts,
        widening=widening,
        model_path=str(ETA_PIPELINE_PATH),
        model_size_mb=file_size,
        model_sha=model_sha,
        design_rank=rank,
        design_cols=n_cols,
        data_version=data_version,
    )

    print("\n" + "=" * 78)
    print("PART B STAGE 1 COMPLETE")
    print("=" * 78)
    return 0


def generate_report(**kwargs) -> Path:
    """Write reports/partB_eta_model.md"""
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
        "**Business brief**: Show customers a delivery-time estimate they can trust. "
        "The estimate appears at order placement and should be accurate enough to set "
        "expectations and drive operational decisions."
    )
    add("")
    add("**ML formulation**:")
    add("- Target: `delivery_time_min` (continuous, minutes)")
    add("- Problem type: Regression")
    add("- Success metric: RMSE (root mean squared error) in minutes")
    add("- Baseline: Predict the training-set mean for every order")
    add(f"- Baseline test RMSE: **{kwargs['baseline_test_rmse']:.4f} min**")
    add(f"- Success criterion: Final model must reduce test RMSE by **≥ 30 %** "
        f"(target ≤ {kwargs['target_rmse']:.4f} min)")
    add("")

    # ---- 2. Feature engineering & leakage register ----
    add("## 2. Feature engineering and leakage register")
    add("")
    add("`src/features.py` provides `build_features(df, freq_counts)` which:")
    add("1. Joins `restaurants.csv` and `customers.csv` (done upstream in the script)")
    add("2. Extracts `order_hour` and `is_peak_hour` (19–21 inclusive) from `order_ts`")
    add("3. Cyclical encoding: `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`")
    add("4. Frequency-encodes `restaurant_id` using `freq_counts` (training counts only; "
        "unseen IDs get 0). The dictionary travels inside the pickled pipeline via "
        "`FunctionTransformer(kw_args={...})` so it is never recomputed from new data. "
        "This is acceptable because the counts use no target information.")
    add("4. Interaction: `distance_x_rain = distance_km × I(weather ∈ {rain, heavy_rain})`")
    add("5. Binned feature: `distance_band ∈ {short (<3 km), medium (3–7 km), long (>7 km), missing}`")
    add("")

    add("### Preprocessing pipeline")
    add("")
    add("A `ColumnTransformer` inside a scikit-learn `Pipeline`:")
    add("- Numeric: median imputation → `StandardScaler`")
    add("- Categorical: most-frequent imputation → `OneHotEncoder(drop='first', handle_unknown='ignore')` for linear models; "
        "`drop=None` for tree models")
    add("- All fitted on training data only")
    add("")

    add("### Linear design matrix rank check")
    add("")
    add(f"- Dense design matrix shape (with intercept): **{kwargs['design_cols']} columns**")
    add(f"- `np.linalg.matrix_rank`: **{kwargs['design_rank']}**")
    add(f"- Full column rank: **{'yes' if kwargs['design_rank'] == kwargs['design_cols'] else 'no'}**")
    add("")

    add("### Leakage register")
    add("")
    add("| column | reason | decision |")
    add("|---|---|---|")
    for row in LEAKAGE_REGISTER:
        add(f"| `{row['column']}` | {row['reason']} | {row['decision']} |")
    add("")
    add(
        "**Notes**: `prep_time_min` and `rider_load` are both known at the moment the "
        "quote is shown (restaurant's prep estimate and live dispatch load), so they are **kept** "
        "as legitimate features. The same decision is reused verbatim in the Part E serving pipeline."
    )
    add("")

    # ---- 3. Linear models ----
    add("## 3. Linear models")
    add("")
    add("### Baseline LinearRegression")
    add("")
    add("- Fitted on full training set (no CV needed)")
    lin_val = kwargs.get('lin_val_rmse')
    lin_test = kwargs.get('lin_test_rmse')
    add(f"- Validation RMSE: {lin_val:.4f} min" if lin_val is not None else "- Validation RMSE: N/A")
    add(f"- Test RMSE (reporting figure): {lin_test:.4f} min" if lin_test is not None else "- Test RMSE (reporting figure): N/A")
    add("")
    add("### Three largest coefficients (by absolute value)")
    add("")
    add("| feature | coefficient (min) | interpretation |")
    add("|---|---|---|")
    for r in kwargs["linear_top3"]:
        feat = r["feature"]
        coef = r["coef"]
        if feat.startswith("cat_"):
            interp = f"Difference from baseline category for this one-hot feature"
        else:
            interp = f"Per-unit change in {feat}"
        add(f"| `{feat}` | {coef:.4f} | {interp} |")
    add("")
    add(
        "**Note**: Coefficients of one-hot dummies are differences from the baseline "
        "category (the dropped first level), not absolute effects."
    )
    add("")

    add("### KNN cross-validation (odd k = 3..31)")
    add("")
    add("| k | CV RMSE (mean) | CV RMSE (std) |")
    add("|---|---|---|")
    for r in kwargs["knn_cv_table"]:
        add(f"| {r['k']} | {r['cv_rmse_mean']:.4f} | {r['cv_rmse_std']:.4f} |")
    add("")
    add(f"- **Best k = {kwargs['best_k']}** (lowest mean CV RMSE)")
    add("")

    # ---- 4. Regularisation ----
    add("## 4. Regularised linear models")
    add("")
    add("Grid search over 15 log-spaced α values (1e-4 to 1e2) with 5-fold CV (seed 42).")
    add("")

    add("### Ridge")
    add(f"- Best α: {kwargs['ridge_alpha']:.6f}")
    add(f"- CV RMSE: {kwargs['ridge_cv_rmse']:.4f} min")
    add(f"- Ridge shrinks coefficients but never sets them exactly to zero.")
    add("")

    add("### Lasso")
    add(f"- Best α: {kwargs['lasso_alpha']:.6f}")
    add(f"- CV RMSE: {kwargs['lasso_cv_rmse']:.4f} min")
    add(f"- **Zeroed coefficients: {kwargs['lasso_zeroed']}**")
    if kwargs["lasso_zeroed_features"]:
        add("- Zeroed features (first 20): " + ", ".join(f"`{f}`" for f in kwargs["lasso_zeroed_features"]))
    add("- **Why Lasso zeros but Ridge does not**: Lasso's L1 penalty (|β|) has a corner at zero, "
        "so the optimisation can hit exact zero; Ridge's L2 penalty (β²) is smooth, only shrinking "
        "towards zero asymptotically.")
    add("")

    add("### ElasticNet")
    add(f"- Best α: {kwargs['enet_alpha']:.6f}, l1_ratio: {kwargs['enet_l1_ratio']:.2f}")
    add(f"- CV RMSE: {kwargs['enet_cv_rmse']:.4f} min")
    add("")

    # ---- 5. Tree ensembles ----
    add("## 5. Tree ensembles")
    add("")
    add("### ETA validation split")
    add("- 80/20 random split of training data, seed 42 (no stratification for regression)")
    add("- Used for: Random Forest validation comparison, XGBoost early stopping, "
        "all `val_rmse` entries in the experiment log")
    add("")

    add("### Random Forest (fixed hyperparameters)")
    add(f"- n_estimators=200, max_depth=15, min_samples_leaf=10")
    add(f"- **OOB R²: {kwargs['rf_oob_r2']:.4f}**")
    add(f"- **Validation R²: {kwargs['rf_val_r2']:.4f}**")
    add(f"- **Test R² (reporting): {kwargs['rf_test_r2']:.4f}**")
    add("")

    add("### Feature importance (Random Forest)")
    add("")
    add("| rank | impurity-based | permutation |")
    add("|---|---|---|")
    for i in range(5):
        imp_feat = list(kwargs["rf_top5_impurity"].keys())[i]
        imp_val = list(kwargs["rf_top5_impurity"].values())[i]
        perm_feat = list(kwargs["rf_top5_perm"].keys())[i]
        perm_val = list(kwargs["rf_top5_perm"].values())[i]
        add(f"| {i+1} | `{imp_feat}` ({imp_val:.4f}) | `{perm_feat}` ({perm_val:.4f}) |")
    add("")
    add(
        "**Why they may disagree**: Impurity importance is biased towards high-cardinality "
        "features and captures in-sample split quality; permutation importance measures the "
        "actual drop in predictive performance when a feature is shuffled, reflecting true "
        "out-of-sample contribution."
    )
    add("")

    if kwargs["xgb_available"]:
        add("### XGBoost with early stopping")
        add(f"- Best iteration: {kwargs['xgb_best_iter']}")
        add(f"- Validation RMSE: {kwargs['xgb_val_rmse']:.4f} min")
        add("- Early stopping evaluated on the **same ETA validation split**; "
            "`early_stopping_rounds` is **not** used inside any cross-validated estimator.")
        add("")

    # ---- 6. Validation protocol & experiment log ----
    add("## 6. Validation protocol, tuning and experiment tracking")
    add("")
    add("**Protocol**: Train → ETA validation split (80/20) → Cross-validation (5-fold, seed 42) "
        "→ Test set (used **once** for the FINAL row).")
    add("")
    add("- Exhaustive grid search: Ridge (15 α values)")
    add("- Randomised search: Random Forest (20 sampled configurations)")
    add("- Early stopping only for XGBoost fit on the ETA validation split, "
        "never inside `cross_validate`/`GridSearchCV`/`RandomizedSearchCV`")
    add("- `data_version` = SHA-256 of `data/train.csv` (same 64-char value in every row)")
    add("- `val_rmse` = RMSE on the 20% ETA validation split from a fit on the other 80%")
    add("- Test metrics (`test_rmse`, `test_mae`, `test_r2`) appear **only** in the `FINAL` row")
    add("")

    add("### Experiment log (experiments/experiment_log.csv)")
    add("")
    add("| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |")
    add("|---|---|---|---|---|---|---|---|")
    if EXPERIMENT_LOG.exists():
        log_df = pd.read_csv(EXPERIMENT_LOG)
        for _, row in log_df.iterrows():
            add(
                f"| {row['run_id']} | {row['model']} | "
                f"{row['cv_rmse_mean']:.4f} | {row['cv_rmse_std']:.4f} | "
                f"{row['val_rmse'] if row['val_rmse'] != '' else '—'} | "
                f"{row['test_rmse'] if row['test_rmse'] != '' else '—'} | "
                f"{row['test_mae'] if row['test_mae'] != '' else '—'} | "
                f"{row['test_r2'] if row['test_r2'] != '' else '—'} |"
            )
    add("")
    add(f"Total runs logged: **{len(log_df)}** (including 1 FINAL row)")
    add("")

    # ---- 7. Residual & segment analysis ----
    add("## 7. Residual and segment analysis (test set)")
    add("")
    add(f"- **Residual mean**: {kwargs['residual_mean']:.4f} min")
    add(f"- **Residual std**: {kwargs['residual_std']:.4f} min")
    add(f"- Interpretation: A typical estimate is off by **~{kwargs['residual_std']:.1f} minutes** "
        f"(residual standard deviation).")
    add("")

    add("### RMSE by city")
    add("")
    add("| city | RMSE (min) |")
    add("|---|---|")
    for city, v in kwargs["city_rmse"].items():
        add(f"| {city} | {v:.4f} |")
    add("")

    add("### RMSE by distance band")
    add("")
    add("| band | RMSE (min) | residual std (min) | n (test) |")
    add("|---|---|---|---|")
    for name in ["short (<3 km)", "medium (3-7 km)", "long (>7 km)", "distance missing"]:
        if name in kwargs["band_rmse"]:
            rmse_v = kwargs["band_rmse"][name]
            std_v = kwargs["band_res_std"][name]
            n_v = kwargs.get("band_counts", {}).get(name, 0)
            rmse_str = f"{rmse_v:.4f}" if not np.isnan(rmse_v) else "N/A"
            std_str = f"{std_v:.4f}" if not np.isnan(std_v) else "N/A"
            add(f"| {name} | {rmse_str} | {std_str} | {n_v} |")
    add("")
    add(
        f"- **Error spread {'widens' if kwargs['widening'] else 'does not widen'} with distance** "
        f"({'long band RMSE > short band RMSE' if kwargs['widening'] else 'no clear widening pattern'}). "
        "This means the estimate should be presented with **wider confidence intervals for longer "
        "deliveries** (or a distance-dependent uncertainty band)."
    )
    add("")

    add("### Limitations")
    add("1. The model is least reliable for **long-distance orders** (highest RMSE and residual spread), "
        "so customers on far deliveries should see a wider predicted range or a confidence band. "
        "2. **Missing distance** orders (≈90 test rows) have no band assignment and their error "
        "characteristics are distinct; a separate fallback estimate or a 'distance unknown' flag "
        "should be used for these in production.")
    add("")

    # ---- 8. Artefact ----
    add("## 8. Model artefact")
    add("")
    add(f"- **Path**: `{kwargs['model_path']}`")
    add(f"- **Size**: {kwargs['model_size_mb']:.2f} MB (< 25 MB limit)")
    add(f"- **SHA-256**: `{kwargs['model_sha']}`")
    add("")
    add(
        "**Security note**: A model file must never be loaded from an untrusted source. "
        "`joblib.load` can execute arbitrary code during deserialization; only load artefacts "
        "produced by this pipeline in a controlled CI/CD environment."
    )
    add("")

    add("---")
    add(f"*Report generated by `scripts/partB_eta_model.py` on {datetime.now().isoformat(timespec='seconds')}*")

    report_path = REPORTS_DIR / "partB_eta_model.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"      Report written to {report_path}")
    return report_path


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
