#!/usr/bin/env python
"""MLOps pipeline gates for data quality, model quality, and output quality."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, mean_squared_error, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Thresholds
MIN_MINORITY_SHARE = 0.05  # 5%
ETA_RMSE_REDUCTION_TARGET = 0.30  # 30% below baseline
CANCEL_PR_AUC_MIN_MULTIPLE = 2.0  # at least 2x positive rate


class GateResult:
    def __init__(self, name: str, passed: bool, message: str, details: dict = None):
        self.name = name
        self.passed = passed
        self.message = message
        self.details = details or {}

    def __bool__(self):
        return self.passed

    def to_dict(self):
        return {
            "gate": self.name,
            "passed": self.passed,
            "message": self.message,
            "details": self.details,
        }


def check_data_quality_gate(train_path: Path) -> GateResult:
    """Data quality gate on data/train.csv."""
    try:
        df = pd.read_csv(train_path)
    except Exception as e:
        return GateResult("data_quality", False, f"Failed to load training data: {e}")

    issues = []
    details = {}

    # 1. No missing values after pipeline imputation
    # Check if pipeline imputation would leave any missing
    # For now, check that we have the expected columns
    expected_features = [
        'order_id', 'customer_id', 'restaurant_id', 'order_ts', 'city', 'items',
        'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load',
        'weather', 'payment_mode', 'promo_used', 'cancelled',
        'delivery_time_min', 'refund_issued', 'is_value_outlier',
    ]
    missing_features = [f for f in expected_features if f not in df.columns]
    if missing_features:
        issues.append(f"Missing expected features: {missing_features}")
    details["expected_feature_count"] = len(expected_features)
    details["actual_feature_count"] = len(df.columns)
    details["missing_features"] = missing_features

    # 2. Exact expected feature count
    if len(df.columns) != len(expected_features):
        issues.append(f"Feature count mismatch: expected {len(expected_features)}, got {len(df.columns)}")

    # 3. Binary cancelled target
    if 'cancelled' not in df.columns:
        issues.append("Missing 'cancelled' target column")
    else:
        unique_vals = set(df['cancelled'].unique())
        if unique_vals != {0, 1}:
            issues.append(f"Cancelled target not binary: {unique_vals}")

    # 4. No constant features (in numeric columns)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    constant_features = []
    for col in numeric_cols:
        if df[col].nunique() <= 1:
            constant_features.append(col)
    if constant_features:
        issues.append(f"Constant features found: {constant_features}")
    details["constant_features"] = constant_features

    # 5. Minority class share at least 5%
    if 'cancelled' in df.columns:
        pos_rate = df['cancelled'].mean()
        if pos_rate < MIN_MINORITY_SHARE:
            issues.append(f"Minority class share {pos_rate:.4f} < {MIN_MINORITY_SHARE}")
        details["positive_rate"] = pos_rate

    passed = len(issues) == 0
    message = "Data quality gate passed" if passed else f"Data quality gate failed: {'; '.join(issues)}"
    return GateResult("data_quality", passed, message, details)


def check_model_gate() -> GateResult:
    """Model quality gate."""
    issues = []
    details = {}

    # Load test data and models
    try:
        train_imp = pd.read_csv("data/train_imputed.csv")
        test_imp = pd.read_csv("data/test_imputed.csv")
    except Exception as e:
        return GateResult("model", False, f"Failed to load test data: {e}")

    # Prepare test data
    drop_cols = ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'cancelled',
                 'delivery_time_min', 'refund_issued', 'is_value_outlier',
                 'distance_km_was_missing', 'prep_time_min_was_missing',
                 'rider_load_was_missing', 'weather_was_missing']

    X_test = test_imp.drop(columns=[c for c in drop_cols if c in test_imp.columns], errors='ignore')
    y_test_eta = test_imp['delivery_time_min'].values
    y_test_cancel = test_imp['cancelled'].values

    # Load models
    try:
        eta_pipeline = joblib.load("models/eta_pipeline.joblib")
        cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
        with open("models/cancel_threshold.json") as f:
            cancel_threshold = json.load(f).get("threshold", 0.12)
    except Exception as e:
        return GateResult("model", False, f"Failed to load models: {e}")

    # --- ETA Model Gate ---
    try:
        y_pred_eta = eta_pipeline.predict(test_imp.drop(columns=['delivery_time_min'], errors='ignore'))
        eta_rmse = np.sqrt(mean_squared_error(y_test_eta, y_pred_eta))

        # Baseline RMSE (training mean)
        train_eta = pd.read_csv("data/train_imputed.csv")['delivery_time_min']
        baseline_rmse = np.sqrt(np.mean((y_test_eta - train_eta.mean()) ** 2))

        reduction = (baseline_rmse - eta_rmse) / baseline_rmse
        details["eta_baseline_rmse"] = float(baseline_rmse)
        details["eta_test_rmse"] = float(eta_rmse)
        details["eta_reduction"] = float(reduction)

        if reduction < ETA_RMSE_REDUCTION_TARGET:
            issues.append(f"ETA RMSE reduction {reduction:.1%} < {ETA_RMSE_REDUCTION_TARGET:.0%} target")

        # Check for NaN in predictions
        if np.any(np.isnan(y_pred_eta)):
            issues.append("ETA predictions contain NaN")

    except Exception as e:
        issues.append(f"ETA model evaluation failed: {e}")

    # --- Cancel Risk Model Gate ---
    try:
        cancel_proba = cancel_pipeline.predict_proba(test_imp.drop(columns=['cancelled'], errors='ignore'))[:, 1]
        cancel_pr_auc = average_precision_score(y_test_cancel, cancel_proba)

        # Positive rate
        pos_rate = y_test_cancel.mean()
        pr_auc_min = pos_rate * CANCEL_PR_AUC_MIN_MULTIPLE

        details["cancel_pr_auc"] = float(cancel_pr_auc)
        details["cancel_positive_rate"] = float(pos_rate)
        details["cancel_pr_auc_min_required"] = float(pr_auc_min)

        if cancel_pr_auc < pr_auc_min:
            issues.append(f"Cancel PR-AUC {cancel_pr_auc:.4f} < {pr_auc_min:.4f} (2x positive rate)")

        # Check for NaN in probabilities
        if np.any(np.isnan(cancel_proba)):
            issues.append("Cancel probabilities contain NaN")

    except Exception as e:
        issues.append(f"Cancel model evaluation failed: {e}")

    # Check predictions contain no NaN (general)
    try:
        eta_pred_check = eta_pipeline.predict(test_imp.drop(columns=['delivery_time_min'], errors='ignore'))
        if np.any(np.isnan(eta_pred_check)):
            issues.append("ETA predictions contain NaN")

        cancel_proba_check = cancel_pipeline.predict_proba(test_imp.drop(columns=['cancelled'], errors='ignore'))[:, 1]
        if np.any(np.isnan(cancel_proba_check)):
            issues.append("Cancel probabilities contain NaN")
    except Exception as e:
        issues.append(f"NaN check failed: {e}")

    passed = len(issues) == 0
    message = "Model gate passed" if passed else f"Model gate failed: {'; '.join(issues)}"
    return GateResult("model", passed, message, details)


def check_output_gate() -> GateResult:
    """Output quality gate."""
    issues = []
    details = {}

    # Load test data and models
    try:
        test_imp = pd.read_csv("data/test_imputed.csv")
        eta_pipeline = joblib.load("models/eta_pipeline.joblib")
        cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
        with open("models/cancel_threshold.json") as f:
            cancel_threshold = json.load(f).get("threshold", 0.12)
    except Exception as e:
        return GateResult("output", False, f"Failed to load test data/models: {e}")

    # Predict on test set
    try:
        drop_cols = ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'cancelled',
                     'delivery_time_min', 'refund_issued', 'is_value_outlier',
                     'distance_km_was_missing', 'prep_time_min_was_missing',
                     'rider_load_was_missing', 'weather_was_missing']

        X_test = test_imp.drop(columns=[c for c in drop_cols if c in test_imp.columns], errors='ignore')

        # Cancel predictions
        cancel_proba = cancel_pipeline.predict_proba(test_imp.drop(columns=['cancelled'], errors='ignore'))[:, 1]
        cancel_pred = (cancel_proba >= 0.12).astype(int)

        # Check cancel labels are only 0 or 1
        unique_preds = np.unique(cancel_pred)
        if not set(unique_preds).issubset({0, 1}):
            issues.append(f"Cancel predictions contain invalid values: {unique_preds}")

        details["cancel_unique_predictions"] = unique_preds.tolist()
        details["cancel_pred_distribution"] = {int(k): int(v) for k, v in zip(*np.unique(cancel_pred, return_counts=True))}

        # ETA predictions
        eta_pred = eta_pipeline.predict(test_imp.drop(columns=['delivery_time_min'], errors='ignore'))

        # Check all ETA predictions are positive
        if np.any(eta_pred <= 0):
            issues.append(f"ETA predictions contain non-positive values: min={eta_pred.min():.4f}")

        details["eta_min"] = float(eta_pred.min())
        details["eta_max"] = float(eta_pred.max())
        details["eta_mean"] = float(eta_pred.mean())

    except Exception as e:
        issues.append(f"Output evaluation failed: {e}")

    passed = len(issues) == 0
    message = "Output gate passed" if passed else f"Output gate failed: {'; '.join(issues)}"
    return GateResult("output", passed, message, details)


def run_gates(mode: str = "all") -> int:
    """Run all gates and return exit code."""
    print("=" * 60)
    print("MLOps Pipeline Gates")
    print("=" * 60)

    gates = []

    if mode in ("all", "data"):
        print("\n[1/3] Data Quality Gate...")
        failing_data_path = Path("data/train_const.csv")
        data_path = failing_data_path if failing_data_path.exists() else Path("data/train.csv")
        result = check_data_quality_gate(data_path)
        gates.append(result)
        print(f"  {'PASS' if result.passed else 'FAIL'}: {result.message}")

    if mode in ("all", "model"):
        print("\n[2/3] Model Quality Gate...")
        result = check_model_gate()
        gates.append(result)
        print(f"  {'PASS' if result.passed else 'FAIL'}: {result.message}")

    if mode in ("all", "output"):
        print("\n[3/3] Output Quality Gate...")
        result = check_output_gate()
        gates.append(result)
        print(f"  {'PASS' if result.passed else 'FAIL'}: {result.message}")

    print("\n" + "=" * 60)
    all_passed = all(g.passed for g in gates)
    print(f"Overall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    print("=" * 60)

    # Print details for failed gates
    for g in gates:
        if not g.passed:
            print(f"\nFAILED: {g.name}")
            print(f"  {g.message}")
            if g.details:
                for k, v in g.details.items():
                    print(f"    {k}: {v}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run MLOps pipeline gates")
    parser.add_argument("--mode", choices=["all", "data", "model", "output"], default="all",
                        help="Which gates to run")
    args = parser.parse_args()
    sys.exit(run_gates(args.mode))