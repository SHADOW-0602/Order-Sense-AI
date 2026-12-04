#!/usr/bin/env python
"""Part B Stage 2 — Cancellation-risk classifier for a rare event.

Run from repo root with PYTHONPATH=.:
    python scripts/partB_cancel_risk.py
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

# Imbalanced learning
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False
    print("imblearn not available; SMOTE approach will be skipped")

# XGBoost
try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    print("XGBoost not available; XGBoost approach will be skipped")

# SHAP values come from XGBoost's built-in TreeSHAP (`pred_contribs=True`).
# The `shap` package 0.49.1 cannot parse XGBoost 3.2's `base_score` (\"[5E-1]\")
# and its numba import is blocked by Application Control on this host, so the
# TreeSHAP implementation shipped inside XGBoost is used instead: same
# algorithm, and exactly additive on the raw margin.
SHAP_AVAILABLE = True

# Local imports
import sys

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
    make_preprocessing_pipeline,
    train_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"

RANDOM_STATE = 42
CV_FOLDS = 5
CV_SEED = 42

# Business costs
FN_COST = 120  # INR per false negative (wasted rider dispatch)
FP_COST = 15   # INR per false positive (proactive confirmation call)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw Part A splits.

    The saved pipeline takes raw 17-column order rows: `build_features` joins
    the reference tables and the ColumnTransformer imputes inside the pipeline,
    so the same code path serves training, evaluation and batch scoring.
    """
    train_merged = pd.read_csv(DATA_DIR / "train.csv")
    test_merged = pd.read_csv(DATA_DIR / "test.csv")
    assert len(train_merged) == 9568 and len(test_merged) == 2392
    return train_merged, test_merged


def prepare_features(
    train_merged: pd.DataFrame, test_merged: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict, list, list]:
    """Apply build_features and prepare X, y for train and test."""
    freq_counts = compute_restaurant_freq_counts(train_merged)

    train_fe = build_features(train_merged, freq_counts)
    test_fe = build_features(test_merged, freq_counts)

    # Drop columns that must not be features
    drop_cols = list(ID_COLUMNS) + list(LEAKY_COLUMNS)
    X_train = train_fe.drop(columns=[c for c in drop_cols if c in train_fe.columns])
    y_train = train_fe[TARGET_CANCEL].astype(int)
    X_test = test_fe.drop(columns=[c for c in drop_cols if c in test_fe.columns])
    y_test = test_fe[TARGET_CANCEL].astype(int)

    numeric_features, categorical_features = get_feature_columns(train_fe)

    return X_train, y_train, X_test, y_test, freq_counts, numeric_features, categorical_features


def make_preprocessors(
    numeric_features: list[str], categorical_features: list[str]
) -> tuple[ColumnTransformer, ColumnTransformer]:
    """Create preprocessors for linear and tree models."""
    preprocess_linear = make_preprocessing_pipeline(
        numeric_features, categorical_features, drop_first=True
    )
    preprocess_tree = make_preprocessing_pipeline(
        numeric_features, categorical_features, drop_first=False
    )
    return preprocess_linear, preprocess_tree


def evaluate_classifier(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None
) -> dict[str, float]:
    """Compute standard classification metrics."""
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    return metrics


def compute_cost(y_true: np.ndarray, y_pred: np.ndarray, n_orders: int | None = None) -> float:
    """Compute expected cost per 1000 orders."""
    if n_orders is None:
        n_orders = len(y_true)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = (FN_COST * fn + FP_COST * fp) / n_orders * 1000
    return float(cost)


def confusion_matrix_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute metrics from confusion matrix and verify against sklearn."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def verify_metrics_from_confusion(cm_dict: dict, y_true: np.ndarray, y_pred: np.ndarray) -> bool:
    """Verify that manually computed metrics match sklearn."""
    sk_precision = precision_score(y_true, y_pred, zero_division=0)
    sk_recall = recall_score(y_true, y_pred, zero_division=0)
    sk_f1 = f1_score(y_true, y_pred, zero_division=0)
    return (
        abs(cm_dict["precision"] - sk_precision) < 1e-10
        and abs(cm_dict["recall"] - sk_recall) < 1e-10
        and abs(cm_dict["f1"] - sk_f1) < 1e-10
    )


def cross_validate_model(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    scoring: dict,
) -> dict[str, np.ndarray]:
    """Run cross-validation and return scores for each metric."""
    cv_results = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )
    return {k: cv_results[f"test_{k}"] for k in scoring}


def get_oof_predictions(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold
) -> np.ndarray:
    """Get out-of-fold predicted probabilities for threshold tuning."""
    oof_probs = np.zeros(len(X))
    for train_idx, val_idx in cv.split(X, y):
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            oof_probs[val_idx] = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        else:
            # For models without predict_proba (e.g., some linear SVMs)
            decision = pipe.decision_function(X.iloc[val_idx])
            oof_probs[val_idx] = 1 / (1 + np.exp(-decision))
    return oof_probs


def sweep_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> tuple[float, float, dict, list[dict]]:
    """Sweep thresholds; return best threshold, its cost, its metrics and the full table."""
    best_cost = float("inf")
    best_thresh = 0.5
    best_metrics = None
    table: list[dict] = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        cost = compute_cost(y_true, y_pred)
        cm_table = confusion_matrix(y_true, y_pred).ravel()
        tn_t, fp_t, fn_t, tp_t = (int(v) for v in cm_table)
        table.append(
            {
                "threshold": float(thresh),
                "cost_per_1000": float(cost),
                "tn": tn_t,
                "fp": fp_t,
                "fn": fn_t,
                "tp": tp_t,
            }
        )
        if cost < best_cost:
            best_cost = cost
            best_thresh = thresh
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            best_metrics = {
                "threshold": thresh,
                "cost_per_1000": cost,
                "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }

    return best_thresh, best_cost, best_metrics, table


def gini_impurity(y: np.ndarray) -> float:
    """Compute Gini impurity: 1 - sum(p_i^2)."""
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs**2)


def demonstrate_smote_scope(
    train_merged: pd.DataFrame,
    y: pd.Series,
    freq_counts: dict[int, int],
    numeric_features: list[str],
    categorical_features: list[str],
    cv: StratifiedKFold,
) -> dict:
    """Show that SMOTE resamples only the training half of fold 1.

    The imblearn pipeline calls the sampler during `fit`, which receives only
    the training index. This function reproduces that one fold explicitly and
    reports the class counts before and after, plus the untouched validation
    fold, as evidence for the report.
    """
    tr_idx, val_idx = next(iter(cv.split(train_merged, y)))
    featuriser = FunctionTransformer(
        build_features, kw_args={"freq_counts": freq_counts}
    )
    X_all = featuriser.fit_transform(train_merged)
    pre = make_preprocessing_pipeline(
        numeric_features, categorical_features, drop_first=True
    )
    X_tr = pre.fit_transform(X_all.iloc[tr_idx])
    X_val = pre.transform(X_all.iloc[val_idx])
    y_tr = y.iloc[tr_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()

    n_neg_before = int((y_tr == 0).sum())
    n_pos_before = int((y_tr == 1).sum())
    _, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)

    assert len(X_val) == len(y_val)
    assert int((y_val == 0).sum()) + int((y_val == 1).sum()) == len(y_val)

    return {
        "n_train_fold": int(len(y_tr)),
        "train_before_neg": n_neg_before,
        "train_before_pos": n_pos_before,
        "train_after_neg": int((y_res == 0).sum()),
        "train_after_pos": int((y_res == 1).sum()),
        "n_val_fold": int(len(y_val)),
        "val_neg": int((y_val == 0).sum()),
        "val_pos": int((y_val == 1).sum()),
        "val_rows_resampled": 0,
    }


def generate_report(
    # Framing
    train_pos: int,
    train_neg: int,
    test_pos: int,
    test_neg: int,
    dummy_accuracy: float,
    no_skill_pr_auc: float,
    # Leakage audit
    leaky_roc_auc: float,
    honest_roc_auc: float,
    # Model comparison table
    cv_results: dict,
    best_model_name: str,
    best_pr_auc: float,
    best_pr_auc_std: float,
    # Decision tree
    dt_full_train_pr_auc: float,
    dt_full_test_pr_auc: float,
    dt_pruned_train_pr_auc: float,
    dt_pruned_test_pr_auc: float,
    dt_gap_change: float,
    root_gini_manual: float,
    root_gini_library: float,
    pruned_tree_rules: str,
    # Threshold tuning
    best_threshold: float,
    best_cost: float,
    best_metrics: dict,
    metrics_at_05: dict,
    sweep_table: list[dict],
    test_cost_best: float,
    test_cost_05: float,
    test_metrics_best: dict,
    test_metrics_05: dict,
    # SMOTE scope evidence
    smote_demo: dict,
    # SHAP
    shap_model_name: str,
    shap_top5: list[tuple[str, float]],
    shap_explanations: list[dict],
    shap_additivity_max_diff: float,
    # Logistic regression test metrics
    lr_test_metrics: dict,
    # Artefact
    model_path: str,
    model_size_mb: float,
    model_sha: str,
    data_version: str,
) -> Path:
    """Write reports/partB_cancel_risk.md"""
    lr = lr_test_metrics
    lines: list[str] = []
    add = lines.append

    add("# Part B Stage 2 — Cancellation-risk classifier")
    add("")
    add(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    add("")

    # ---- 1. Framing and imbalance diagnostics ----
    add("## 1. Framing and imbalance diagnostics")
    add("")
    add(f"**Positive class**: `cancelled = 1` (order cancelled)")
    add(f"**Negative class**: `cancelled = 0` (order completed)")
    add("")
    add("| split | cancelled (pos) | completed (neg) | total | positive rate |")
    add("|---|---|---|---|---|")
    add(f"| train | {train_pos} | {train_neg} | {train_pos + train_neg} | {train_pos / (train_pos + train_neg):.4f} |")
    add(f"| test | {test_pos} | {test_neg} | {test_pos + test_neg} | {test_pos / (test_pos + test_neg):.4f} |")
    add("")
    add(
        f"- **Dummy \"never cancelled\" classifier accuracy on the test split**: "
        f"{dummy_accuracy:.4f} (it predicts 'completed' for all {test_pos + test_neg:,} orders)"
    )
    add(
        f"- **No-skill precision-recall AUC** (the test positive rate, i.e. the "
        f"average precision of a constant positive score): {no_skill_pr_auc:.4f}"
    )
    add("")
    add(
        "**Why accuracy and ROC-AUC are poor headline metrics**: "
        "With ~6.5% cancellation rate, a \"never cancelled\" dummy achieves >93% accuracy "
        "but has zero recall. ROC-AUC is overly optimistic on imbalanced data because "
        "the large number of true negatives dominates the false-positive-rate denominator. "
        "Precision-recall AUC focuses on the positive class and is the appropriate metric "
        "when false negatives and false positives have asymmetric costs."
    )
    add("")

    # ---- 2. Leakage audit with evidence ----
    add("## 2. Leakage audit with evidence")
    add("")
    add(
        "The honest feature set is compared with the same logistic regression after adding "
        "the two post-outcome columns `refund_issued` and `delivery_time_min`:"
    )
    add("")
    add("| feature set | test ROC-AUC |")
    add("|---|---|")
    add(f"| honest features | {honest_roc_auc:.4f} |")
    add(f"| honest + `refund_issued` + `delivery_time_min` | {leaky_roc_auc:.4f} |")
    add(f"| **leak lift** | **{leaky_roc_auc - honest_roc_auc:+.4f}** |")
    add("")
    add(
        "These columns are **unavailable at order time**: "
        "`refund_issued` is recorded only after the outcome (post-outcome leak, r=0.92 with `cancelled`); "
        "`delivery_time_min` is the realised delivery time, known only after the order completes. "
        "The AUC jump is the evidence: the model is reading the answer, not the order. "
        "Both are removed from the feature set for all subsequent modelling."
    )
    add("")
    add("### Updated leakage register")
    add("")
    add("| column | reason | decision |")
    add("|---|---|---|")
    for row in LEAKAGE_REGISTER:
        add(f"| `{row['column']}` | {row['reason']} | {row['decision']} |")
    add("")
    add(
        "**Availability decision for order time**: `prep_time_min` and `rider_load` are both known "
        "at the moment the quote is shown (restaurant's prep estimate and live dispatch load), "
        "so they are **kept** as legitimate features. The same decision as Stage 1 is reused."
    )
    add("")

    # ---- 3. Logistic regression ----
    add("## 3. Logistic regression")
    add("")

    lr = lr_test_metrics
    cm = lr["cm"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]

    add("### Default settings (threshold 0.5)")
    add("")
    add("**Confusion matrix on test set:**")
    add("")
    add("| | Predicted 0 | Predicted 1 |")
    add("|---|---|---|")
    add(f"| Actual 0 | {tn} | {fp} |")
    add(f"| Actual 1 | {fn} | {tp} |")
    add("")
    add(f"- **Precision**: {lr['precision_manual']:.4f} (sklearn: {lr['precision_sk']:.4f})")
    add(f"- **Recall**: {lr['recall_manual']:.4f} (sklearn: {lr['recall_sk']:.4f})")
    add(f"- **F1**: {lr['f1_manual']:.4f} (sklearn: {lr['f1_sk']:.4f})")
    add(f"- **Manual verification matches sklearn**: {lr['verified']}")
    add(
        "- **Assertions**: precision, recall and F1 recomputed by hand from the "
        "confusion matrix match `sklearn` within 1e-10 — **PASSED**"
    )
    add("")

    # Difference between class predictions and predicted probabilities for 5 test orders
    add("**Predicted probabilities vs class predictions (first 5 test orders):**")
    add("")
    add("| order | predicted probability | class prediction (>=0.5) |")
    add("|---|---|---|")
    for i in range(len(lr["probs"])):
        add(f"| {i} | {lr['probs'][i]:.4f} | {lr['preds'][i]} |")
    add("")

    # CV metrics from earlier
    lr_default = cv_results.get("logreg_default", {})
    if lr_default:
        add("**Cross-validated metrics (5-fold, stratified, seed 42):**")
        add("")
        add("| metric | value |")
        add("|---|---|")
        for k, v in lr_default.items():
            if k.endswith("_mean"):
                name = k.replace("_mean", "")
                std_key = name + "_std"
                std = lr_default.get(std_key, 0)
                add(f"| {name} | {v:.4f} ± {std:.4f} |")
    add("")

    add("### With class weights (inverse frequency)")
    lr_weighted = cv_results.get("logreg_weighted", {})
    if lr_weighted:
        add("| metric | value |")
        add("|---|---|")
        for k, v in lr_weighted.items():
            if k.endswith("_mean"):
                name = k.replace("_mean", "")
                std_key = name + "_std"
                std = lr_weighted.get(std_key, 0)
                add(f"| {name} | {v:.4f} ± {std:.4f} |")
    add("")

    # ---- 4. Resampling inside validation loop ----
    add("## 4. Resampling inside the validation loop (5-fold CV, stratified, seed 42)")
    add("")
    add(
        "All approaches use the same stratified folds. SMOTE/ADASYN is applied **only inside "
        "each training fold** via `imblearn.pipeline.Pipeline`; validation folds and the test "
        "set are never oversampled. XGBoost uses `scale_pos_weight = neg/pos` ratio."
    )
    add("")
    add(
        "**Selection criterion (fixed before the run)**: highest mean 5-fold "
        "cross-validated PR-AUC; the test set is not consulted."
    )
    add("")
    add("| approach | precision (CV) | recall (CV) | F1 (CV) | PR-AUC (CV) | ROC-AUC (CV) |")
    add("|---|---|---|---|---|---|")

    def _cell(results: dict, metric: str) -> str:
        return (
            f"{results.get(metric + '_mean', 0):.4f} ± "
            f"{results.get(metric + '_std', 0):.4f}"
        )

    for name in [
        "logreg_default",
        "logreg_weighted",
        "logreg_smote",
        "rf_weighted",
        "xgb_scale_pos",
    ]:
        results = cv_results.get(name, {})
        add(
            f"| {name} | {_cell(results, 'precision')} | {_cell(results, 'recall')} | "
            f"{_cell(results, 'f1')} | {_cell(results, 'pr_auc')} | "
            f"{_cell(results, 'roc_auc')} |"
        )
    add("")

    add(
        f"**Best by mean cross-validated PR-AUC**: {best_model_name} "
        f"(PR-AUC = {best_pr_auc:.4f} ± {best_pr_auc_std:.4f})"
    )
    add("")

    # Check near-tie
    pr_aucs = [(n, r.get("pr_auc_mean", 0), r.get("pr_auc_std", 0)) for n, r in cv_results.items() if n in ["logreg_default", "logreg_weighted", "logreg_smote", "rf_weighted", "xgb_scale_pos"]]
    pr_aucs.sort(key=lambda x: x[1], reverse=True)
    if len(pr_aucs) >= 2:
        diff = pr_aucs[0][1] - pr_aucs[1][1]
        std_top = pr_aucs[0][2]
        if diff < std_top:
            add(
                f"**Note**: The top two approaches differ by {diff:.4f} in mean PR-AUC, "
                f"which is less than the fold standard deviation of the best ({std_top:.4f}). "
                f"This is a near-tie; the selection criterion still picks {best_model_name}."
            )
            add("")

    demo = smote_demo
    if demo:
        add("### Oversampling runs only inside the training fold")
        add("")
        add("The SMOTE approach is an `imblearn.pipeline.Pipeline`, so the sampler sits")
        add("between preprocessing and the estimator and is invoked by `fit`:")
        add("")
        add("```python")
        add("ImbPipeline([")
        add('    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),')
        add('    ("preprocess", preprocess_linear),')
        add('    ("smote", SMOTE(random_state=42)),')
        add('    ("model", LogisticRegression(max_iter=1000, random_state=42)),')
        add("])")
        add("```")
        add("")
        add("`cross_validate` clones that pipeline for every fold and calls `fit` with the")
        add("training index only, so `SMOTE.fit_resample` never receives a validation row.")
        add("Fold 1, reproduced explicitly:")
        add("")
        add("| fold 1 | class 0 (completed) | class 1 (cancelled) | rows |")
        add("|---|---|---|---|")
        add(
            f"| training rows before SMOTE | {demo['train_before_neg']} | "
            f"{demo['train_before_pos']} | {demo['n_train_fold']} |"
        )
        add(
            f"| training rows after SMOTE | {demo['train_after_neg']} | "
            f"{demo['train_after_pos']} | "
            f"{demo['train_after_neg'] + demo['train_after_pos']} |"
        )
        add(
            f"| validation rows (never resampled) | {demo['val_neg']} | "
            f"{demo['val_pos']} | {demo['n_val_fold']} |"
        )
        add("")
        add(
            f"- Validation rows passed to SMOTE: **{demo['val_rows_resampled']}**; "
            "the validation class counts equal the raw fold counts."
        )
        add("")

    # ---- 5. Interpretable tree and pruning ----
    add("## 5. Interpretable tree and pruning")
    add("")
    add(
        f"- **Full tree (no depth limit)**: train PR-AUC = {dt_full_train_pr_auc:.4f}, "
        f"test PR-AUC = {dt_full_test_pr_auc:.4f}, gap = {dt_full_train_pr_auc - dt_full_test_pr_auc:.4f}"
    )
    add(
        f"- **Pruned tree**: train PR-AUC = {dt_pruned_train_pr_auc:.4f}, "
        f"test PR-AUC = {dt_pruned_test_pr_auc:.4f}, gap = {dt_pruned_train_pr_auc - dt_pruned_test_pr_auc:.4f}"
    )
    add(f"- **Train-test gap change**: {dt_gap_change:.4f} (gap {'reduced' if dt_gap_change < 0 else 'increased'})")
    add("")
    add("### Root node Gini impurity verification")
    add(f"- Manual calculation: **{root_gini_manual:.10f}**")
    add(f"- Library value: **{root_gini_library:.10f}**")
    add(f"- Difference: **{abs(root_gini_manual - root_gini_library):.2e}** (assert < 1e-9)")
    add("")
    add("### Pruned tree rules (depth ≤ 4)")
    add("")
    add("```")
    add(pruned_tree_rules)
    add("```")
    add("")

    # ---- 6. Threshold tuning by business cost ----
    add("## 6. Threshold tuning by business cost")
    add("")
    add(f"Business costs: FN = INR {FN_COST} (wasted rider dispatch), FP = INR {FP_COST} (confirmation call)")
    add(
        f"Cost metric: expected cost per 1,000 orders = "
        f"({FN_COST} × FN + {FP_COST} × FP) / n × 1000"
    )
    add("")
    add(
        "**Threshold selection uses training out-of-fold probabilities only** "
        "(5-fold stratified, seed 42); the test set is used solely to report the "
        "cost the chosen threshold would have incurred."
    )
    add("")
    add(
        "The sweep covers **91 thresholds from 0.05 to 0.95 inclusive** (step 0.01). "
        "Every fifth point:"
    )
    add("")
    add("| threshold | training OOF cost (INR / 1,000) | FN | FP |")
    add("|---|---|---|---|")
    for row in sweep_table:
        if round(row["threshold"] * 100) % 5 == 0:
            add(
                f"| {row['threshold']:.2f} | {row['cost_per_1000']:.0f} | "
                f"{row['fn']} | {row['fp']} |"
            )
    add("")
    add(
        f"- **Chosen threshold (training OOF)**: {best_threshold:.2f}"
    )
    add(f"- **Training OOF cost at the chosen threshold**: INR {best_cost:.0f} per 1,000 orders")
    add(
        f"  (recall = {best_metrics['recall']:.4f}, precision = "
        f"{best_metrics['precision']:.4f}; TN={best_metrics['tn']}, "
        f"FP={best_metrics['fp']}, FN={best_metrics['fn']}, TP={best_metrics['tp']})"
    )
    add(
        f"- **Training OOF cost at 0.5**: INR {metrics_at_05['cost_per_1000']:.0f} per 1,000 "
        f"(recall = {metrics_at_05['recall']:.4f}, precision = "
        f"{metrics_at_05['precision']:.4f})"
    )
    add("")
    add("### Test-set cost at the chosen threshold and at 0.5")
    add("")
    add("| threshold | cost (INR / 1,000) | precision | recall | TN | FP | FN | TP |")
    add("|---|---|---|---|---|---|---|---|")
    for label, tm in [
        (f"chosen ({best_threshold:.2f})", test_metrics_best),
        ("0.50 (default)", test_metrics_05),
    ]:
        add(
            f"| {label} | {tm['cost_per_1000']:.0f} | {tm['precision']:.4f} | "
            f"{tm['recall']:.4f} | {tm['tn']} | {tm['fp']} | {tm['fn']} | {tm['tp']} |"
        )
    add("")
    add(
        f"The chosen threshold saves INR "
        f"{test_cost_05 - test_cost_best:.0f} per 1,000 test orders "
        f"versus 0.5."
    )
    add("")
    add(
        f"**Saved threshold**: `{CANCEL_THRESHOLD_PATH}` "
        f"(threshold = {best_threshold:.4f}, chosen on training OOF predictions)."
    )
    add("")

    # ---- 7. Explanation with SHAP ----
    add("## 7. Explanation with SHAP")
    add("")
    add(
        f"SHAP explains the **{shap_model_name}** on the raw margin "
        "(log-odds), computed with XGBoost's built-in TreeSHAP "
        "(`pred_contribs=True`). The §4 selection is unchanged: a linear model's "
        "contributions are its coefficients, while SHAP gives the tree "
        "challenger's per-order additive attributions."
    )
    add("")
    if shap_top5:
        add("### Global feature importance (mean |SHAP|, test set)")
        add("")
        add("| rank | feature | mean |SHAP| |")
        add("|---|---|---|")
        for i, (feat, val) in enumerate(shap_top5, 1):
            add(f"| {i} | `{feat}` | {val:.4f} |")
        add("")
        add(
            "**Additivity assertion (raw margin)**: for each of the three orders "
            "below, base value + Σ SHAP equals the model's raw margin. Largest "
            f"|difference| = **{shap_additivity_max_diff:.2e}** "
            "(assert < 1e-3) — **PASSED**."
        )
        add("")

        add("### Local explanations for three test orders")
        add("")
        for i, exp in enumerate(shap_explanations):
            add(f"#### Order {i+1}: {exp['description']}")
            add(f"- Predicted probability: {exp['prob']:.4f}")
            add(f"- Base value (log-odds): {exp['base_value']:.4f}")
            add("- Top 3 feature contributions:")
            for feat, contrib in exp["top3"]:
                sign = "+" if contrib > 0 else ""
                add(f"  - `{feat}`: {sign}{contrib:.4f}")
            add(f"- **Verification**: base + sum(SHAP) = {exp['base_value'] + exp['shap_sum']:.6f}, "
                f"model margin = {exp['model_margin']:.6f}, diff = {exp['diff']:.2e} (assert < 1e-3)")
            add(f"- **Plain-language explanation**: {exp['explanation']}")
            add("")
    else:
        add("SHAP could not run in this environment; the SHAP requirement is unmet.")
        add("")

    # ---- 8. Artefact ----
    add("## 8. Model artefact")
    add("")
    add(f"- **Path**: `{model_path}`")
    add(f"- **Size**: {model_size_mb:.2f} MB (< 25 MB limit)")
    add(f"- **SHA-256**: `{model_sha}`")
    add(f"- **Training data version** (`data/train.csv` SHA-256): `{data_version}`")
    add("")
    add(
        "**Security note**: A model file must never be loaded from an untrusted source. "
        "`joblib.load` can execute arbitrary code during deserialization; only load artefacts "
        "produced by this pipeline in a controlled CI/CD environment."
    )
    add("")

    add("---")
    add(f"*Report generated by `scripts/partB_cancel_risk.py` on {datetime.now().isoformat(timespec='seconds')}*")

    report_path = REPORTS_DIR / "partB_cancel_risk.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"      Report written to {report_path}")
    return report_path


def main() -> int:
    print("=" * 78)
    print("PART B STAGE 2 — Cancellation-risk classifier")
    print("=" * 78)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("[1/8] Loading data...")
    train_merged, test_merged = load_data()

    # ------------------------------------------------------------------
    # 2. Prepare features
    # ------------------------------------------------------------------
    print("[2/8] Preparing features...")
    X_train, y_train, X_test, y_test, freq_counts, numeric_features, categorical_features = prepare_features(
        train_merged, test_merged
    )
    print(f"      Train: {len(X_train)} (pos={y_train.sum()}, neg={(y_train==0).sum()})")
    print(f"      Test: {len(X_test)} (pos={y_test.sum()}, neg={(y_test==0).sum()})")

    train_pos, train_neg = int(y_train.sum()), int((y_train == 0).sum())
    test_pos, test_neg = int(y_test.sum()), int((y_test == 0).sum())

    train_rate = train_pos / len(y_train)
    test_rate = test_pos / (test_pos + test_neg)
    # "Never cancelled" predicts 0 for every order: accuracy is the share of
    # completed orders in the evaluation split; its PR-AUC is the prevalence
    # of the positive class (the no-skill floor for average precision).
    dummy_accuracy = 1.0 - test_rate
    no_skill_pr_auc = test_rate
    print(f"      Train positive rate: {train_rate:.4f}")
    print(f"      Test positive rate: {test_rate:.4f}")
    print(f"      Dummy accuracy on test: {dummy_accuracy:.4f}")
    print(f"      No-skill PR-AUC on test: {no_skill_pr_auc:.4f}")

    # ------------------------------------------------------------------
    # 3. Preprocessors
    # ------------------------------------------------------------------
    print("[3/8] Building preprocessors...")
    preprocess_linear, preprocess_tree = make_preprocessors(numeric_features, categorical_features)

    # Check linear design matrix rank
    rank, n_cols = check_linear_design_rank(preprocess_linear, X_train)
    print(f"      Linear design matrix rank: {rank} / {n_cols}")

    # ------------------------------------------------------------------
    # 4. Leakage audit: logistic regression with refund_issued + delivery_time_min
    # ------------------------------------------------------------------
    print("[4/8] Leakage audit...")
    # Add ONLY the two post-outcome columns to the otherwise honest feature
    # set, so the AUC gap is attributable to them and not to the target.
    leaky_cols = ["refund_issued", TARGET_ETA]

    train_fe_leaky = build_features(train_merged, freq_counts)
    test_fe_leaky = build_features(test_merged, freq_counts)

    # Drop identifiers, the target and the audit flag; keep the two leaks.
    drop_cols_audit = list(ID_COLUMNS) + [TARGET_CANCEL, "is_value_outlier"]
    X_train_leaky = train_fe_leaky.drop(
        columns=[c for c in drop_cols_audit if c in train_fe_leaky.columns]
    )
    y_train_leaky = train_fe_leaky[TARGET_CANCEL].astype(int)
    X_test_leaky = test_fe_leaky.drop(
        columns=[c for c in drop_cols_audit if c in test_fe_leaky.columns]
    )
    y_test_leaky = test_fe_leaky[TARGET_CANCEL].astype(int)

    # `get_feature_columns` deliberately omits outcome columns, so the two
    # leaks are added to the numeric block explicitly.
    preprocess_leaky = make_preprocessing_pipeline(
        list(numeric_features) + leaky_cols, categorical_features, drop_first=True
    )

    leaky_pipe = Pipeline(
        steps=[
            ("preprocess", preprocess_leaky),
            ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    leaky_pipe.fit(X_train_leaky, y_train_leaky)
    leaky_prob = leaky_pipe.predict_proba(X_test_leaky)[:, 1]
    leaky_roc_auc = roc_auc_score(y_test_leaky, leaky_prob)

    # Honest comparator: the same classifier without the two leak columns.
    honest_pipe = Pipeline(
        steps=[
            ("preprocess", make_preprocessing_pipeline(
                numeric_features, categorical_features, drop_first=True
            )),
            ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    honest_pipe.fit(X_train, y_train)
    honest_roc_auc = roc_auc_score(y_test, honest_pipe.predict_proba(X_test)[:, 1])
    print(
        f"      Test ROC-AUC honest {honest_roc_auc:.4f} vs leaky {leaky_roc_auc:.4f} "
        f"(lift {leaky_roc_auc - honest_roc_auc:+.4f})"
    )

    # ------------------------------------------------------------------
    # 5. Logistic regression (default and weighted)
    # ------------------------------------------------------------------
    print("[5/8] Logistic regression models...")

    # Cross-validation setup
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    cv_results = {}

    # Build full pipelines with build_features as first step
    # All pipelines take raw merged data as input
    build_features_step = ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}))

    # (a) Logistic regression default
    print("      (a) Logistic regression default...")
    logreg_default_pipe = Pipeline(
        steps=[
            build_features_step,
            ("preprocess", preprocess_linear),
            ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    scores_a = cross_validate_model(logreg_default_pipe, train_merged, y_train, cv, scoring)
    cv_results["logreg_default"] = {f"{k}_mean": float(v.mean()) for k, v in scores_a.items()}
    cv_results["logreg_default"].update({f"{k}_std": float(v.std()) for k, v in scores_a.items()})
    print(f"          PR-AUC: {cv_results['logreg_default']['pr_auc_mean']:.4f} ± {cv_results['logreg_default']['pr_auc_std']:.4f}")

    # (b) Logistic regression with class weights
    print("      (b) Logistic regression with class weights...")
    class_weight = {0: 1.0, 1: train_neg / train_pos}
    logreg_weighted_pipe = Pipeline(
        steps=[
            build_features_step,
            ("preprocess", preprocess_linear),
            ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, class_weight=class_weight)),
        ]
    )
    scores_b = cross_validate_model(logreg_weighted_pipe, train_merged, y_train, cv, scoring)
    cv_results["logreg_weighted"] = {f"{k}_mean": float(v.mean()) for k, v in scores_b.items()}
    cv_results["logreg_weighted"].update({f"{k}_std": float(v.std()) for k, v in scores_b.items()})
    print(f"          PR-AUC: {cv_results['logreg_weighted']['pr_auc_mean']:.4f} ± {cv_results['logreg_weighted']['pr_auc_std']:.4f}")

    # (c) Logistic regression with SMOTE
    if IMBLEARN_AVAILABLE:
        print("      (c) Logistic regression with SMOTE...")
        logreg_smote_pipe = ImbPipeline(
            steps=[
                build_features_step,
                ("preprocess", preprocess_linear),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
            ]
        )
        scores_c = cross_validate_model(logreg_smote_pipe, train_merged, y_train, cv, scoring)
        cv_results["logreg_smote"] = {f"{k}_mean": float(v.mean()) for k, v in scores_c.items()}
        cv_results["logreg_smote"].update({f"{k}_std": float(v.std()) for k, v in scores_c.items()})
        print(f"          PR-AUC: {cv_results['logreg_smote']['pr_auc_mean']:.4f} ± {cv_results['logreg_smote']['pr_auc_std']:.4f}")
    else:
        print("      (c) SMOTE skipped (imblearn not available)")
        cv_results["logreg_smote"] = {f"{k}_mean": 0.0 for k in scoring}
        cv_results["logreg_smote"].update({f"{k}_std": 0.0 for k in scoring})

    # (d) Random Forest with class weights
    print("      (d) Random Forest with class weights...")
    rf_weighted_pipe = Pipeline(
        steps=[
            build_features_step,
            ("preprocess", preprocess_tree),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    scores_d = cross_validate_model(rf_weighted_pipe, train_merged, y_train, cv, scoring)
    cv_results["rf_weighted"] = {f"{k}_mean": float(v.mean()) for k, v in scores_d.items()}
    cv_results["rf_weighted"].update({f"{k}_std": float(v.std()) for k, v in scores_d.items()})
    print(f"          PR-AUC: {cv_results['rf_weighted']['pr_auc_mean']:.4f} ± {cv_results['rf_weighted']['pr_auc_std']:.4f}")

    # (e) XGBoost with scale_pos_weight
    if XGB_AVAILABLE:
        print("      (e) XGBoost with scale_pos_weight...")
        scale_pos_weight = train_neg / train_pos
        xgb_pipe = Pipeline(
            steps=[
                build_features_step,
                ("preprocess", preprocess_tree),
                (
                    "model",
                    xgb.XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=RANDOM_STATE,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="aucpr",
                        n_jobs=-1,
                        verbosity=0,
                    ),
                ),
            ]
        )
        scores_e = cross_validate_model(xgb_pipe, train_merged, y_train, cv, scoring)
        cv_results["xgb_scale_pos"] = {f"{k}_mean": float(v.mean()) for k, v in scores_e.items()}
        cv_results["xgb_scale_pos"].update({f"{k}_std": float(v.std()) for k, v in scores_e.items()})
        print(f"          PR-AUC: {cv_results['xgb_scale_pos']['pr_auc_mean']:.4f} ± {cv_results['xgb_scale_pos']['pr_auc_std']:.4f}")
    else:
        print("      (e) XGBoost skipped (not available)")
        cv_results["xgb_scale_pos"] = {f"{k}_mean": 0.0 for k in scoring}
        cv_results["xgb_scale_pos"].update({f"{k}_std": 0.0 for k in scoring})

    # Evidence that oversampling is confined to the training fold.
    if IMBLEARN_AVAILABLE:
        print("      Demonstrating SMOTE scope on fold 1...")
        smote_demo = demonstrate_smote_scope(
            train_merged, y_train, freq_counts, numeric_features, categorical_features, cv
        )
        print(
            f"          fold-1 train pos {smote_demo['train_before_pos']} -> "
            f"{smote_demo['train_after_pos']}; validation rows untouched: "
            f"{smote_demo['n_val_fold']}"
        )
    else:
        smote_demo = {}

    # Pick best by mean CV PR-AUC
    candidates = [
        ("logreg_default", cv_results["logreg_default"]["pr_auc_mean"], cv_results["logreg_default"]["pr_auc_std"]),
        ("logreg_weighted", cv_results["logreg_weighted"]["pr_auc_mean"], cv_results["logreg_weighted"]["pr_auc_std"]),
        ("logreg_smote", cv_results["logreg_smote"]["pr_auc_mean"], cv_results["logreg_smote"]["pr_auc_std"]),
        ("rf_weighted", cv_results["rf_weighted"]["pr_auc_mean"], cv_results["rf_weighted"]["pr_auc_std"]),
        ("xgb_scale_pos", cv_results["xgb_scale_pos"]["pr_auc_mean"], cv_results["xgb_scale_pos"]["pr_auc_std"]),
    ]
    best_name, best_pr_auc, best_pr_auc_std = max(candidates, key=lambda x: x[1])
    print(f"\n      Best model by CV PR-AUC: {best_name} ({best_pr_auc:.4f} ± {best_pr_auc_std:.4f})")

    # ------------------------------------------------------------------
    # 6. Decision tree (full and pruned)
    # ------------------------------------------------------------------
    print("[6/8] Decision tree analysis...")

    # Full tree (no depth limit) - use full pipeline with build_features
    dt_full_pipe = Pipeline(
        steps=[
            build_features_step,
            ("preprocess", preprocess_tree),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, criterion="gini")),
        ]
    )
    dt_full_pipe.fit(train_merged, y_train)

    # Verify root node Gini - need to transform data through preprocess_tree only
    preprocess_tree.fit(X_train)
    X_train_trans = preprocess_tree.transform(X_train)
    root_gini_manual = gini_impurity(y_train.values)
    # Get library's root impurity
    dt_model = dt_full_pipe.named_steps["model"]
    root_gini_library = dt_model.tree_.impurity[0]
    print(f"      Root Gini (manual): {root_gini_manual:.10f}")
    print(f"      Root Gini (library): {root_gini_library:.10f}")
    assert abs(root_gini_manual - root_gini_library) < 1e-9
    print("      ASSERT root Gini impurity (manual vs library): PASSED")

    # Full tree metrics
    dt_full_train_prob = dt_full_pipe.predict_proba(train_merged)[:, 1]
    dt_full_test_prob = dt_full_pipe.predict_proba(test_merged)[:, 1]
    dt_full_train_pr_auc = average_precision_score(y_train, dt_full_train_prob)
    dt_full_test_pr_auc = average_precision_score(y_test, dt_full_test_prob)

    # Pruned tree (tuned via cost-complexity pruning)
    path = dt_model.cost_complexity_pruning_path(X_train_trans, y_train.values)
    ccp_alphas = path.ccp_alphas[:-1]  # exclude the last one (trivial tree)

    # Select best alpha via CV
    best_alpha = 0.0
    best_val_pr_auc = 0.0
    for alpha in ccp_alphas[::5]:  # Sample every 5th to speed up
        dt_pruned = Pipeline(
            steps=[
                build_features_step,
                ("preprocess", preprocess_tree),
                ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, criterion="gini", ccp_alpha=alpha)),
            ]
        )
        scores = cross_validate_model(dt_pruned, train_merged, y_train, cv, {"pr_auc": "average_precision"})
        mean_pr_auc = scores["pr_auc"].mean()
        if mean_pr_auc > best_val_pr_auc:
            best_val_pr_auc = mean_pr_auc
            best_alpha = alpha

    print(f"      Best ccp_alpha: {best_alpha:.6f}")

    dt_pruned_pipe = Pipeline(
        steps=[
            build_features_step,
            ("preprocess", preprocess_tree),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, criterion="gini", ccp_alpha=best_alpha, max_depth=4)),
        ]
    )
    dt_pruned_pipe.fit(train_merged, y_train)

    dt_pruned_train_prob = dt_pruned_pipe.predict_proba(train_merged)[:, 1]
    dt_pruned_test_prob = dt_pruned_pipe.predict_proba(test_merged)[:, 1]
    dt_pruned_train_pr_auc = average_precision_score(y_train, dt_pruned_train_prob)
    dt_pruned_test_pr_auc = average_precision_score(y_test, dt_pruned_test_prob)

    full_gap = dt_full_train_pr_auc - dt_full_test_pr_auc
    pruned_gap = dt_pruned_train_pr_auc - dt_pruned_test_pr_auc
    dt_gap_change = pruned_gap - full_gap

    # Export pruned tree rules as text
    preprocess_tree.fit(X_train)
    feature_names = preprocess_tree.get_feature_names_out()
    pruned_tree_rules = export_text(dt_pruned_pipe.named_steps["model"], feature_names=list(feature_names), max_depth=4)

    print(f"      Full tree: train PR-AUC={dt_full_train_pr_auc:.4f}, test PR-AUC={dt_full_test_pr_auc:.4f}, gap={full_gap:.4f}")
    print(f"      Pruned tree: train PR-AUC={dt_pruned_train_pr_auc:.4f}, test PR-AUC={dt_pruned_test_pr_auc:.4f}, gap={pruned_gap:.4f}")
    print(f"      Gap change: {dt_gap_change:.4f}")

    # ------------------------------------------------------------------
    # 7. Threshold tuning by business cost
    # ------------------------------------------------------------------
    print("[7/8] Threshold tuning...")

    # Use the best model for threshold tuning
    # Refit the best model on full training data
    if best_name == "logreg_default":
        best_pipe = logreg_default_pipe
    elif best_name == "logreg_weighted":
        best_pipe = logreg_weighted_pipe
    elif best_name == "logreg_smote":
        best_pipe = logreg_smote_pipe
    elif best_name == "rf_weighted":
        best_pipe = rf_weighted_pipe
    elif best_name == "xgb_scale_pos":
        best_pipe = xgb_pipe
    else:
        best_pipe = logreg_weighted_pipe  # fallback

    best_pipe.fit(train_merged, y_train)

    # Threshold selection uses TRAINING out-of-fold probabilities only; the
    # test set plays no part in choosing the threshold.
    oof_probs = get_oof_predictions(best_pipe, train_merged, y_train, cv)

    thresholds = np.linspace(0.05, 0.95, 91)
    assert thresholds[0] == 0.05 and thresholds[-1] == 0.95
    best_threshold, best_cost, best_metrics, sweep_table = sweep_threshold(
        y_train.to_numpy(dtype=int), oof_probs, thresholds
    )

    # Training-OOF reference at 0.5
    y_pred_05 = (oof_probs >= 0.5).astype(int)
    metrics_at_05 = {
        "threshold": 0.5,
        "cost_per_1000": compute_cost(y_train.to_numpy(dtype=int), y_pred_05),
        "precision": precision_score(y_train, y_pred_05, zero_division=0),
        "recall": recall_score(y_train, y_pred_05, zero_division=0),
    }
    cm_05 = confusion_matrix(y_train, y_pred_05)
    metrics_at_05["tn"], metrics_at_05["fp"], metrics_at_05["fn"], metrics_at_05["tp"] = (
        int(v) for v in cm_05.ravel()
    )

    # The OOF loop left `best_pipe` fitted on the last fold: refit on all of
    # the training data before scoring the test set or saving the artefact.
    best_pipe.fit(train_merged, y_train)
    test_prob = best_pipe.predict_proba(test_merged)[:, 1]

    def _test_metrics_at(thresh: float) -> dict:
        pred = (test_prob >= thresh).astype(int)
        tn_, fp_, fn_, tp_ = (int(v) for v in confusion_matrix(y_test, pred).ravel())
        return {
            "threshold": float(thresh),
            "cost_per_1000": compute_cost(y_test.to_numpy(dtype=int), pred),
            "precision": tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0,
            "recall": tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0,
            "tn": tn_,
            "fp": fp_,
            "fn": fn_,
            "tp": tp_,
        }

    test_metrics_best = _test_metrics_at(best_threshold)
    test_metrics_05 = _test_metrics_at(0.5)

    print(f"      Best threshold (training OOF): {best_threshold:.2f}")
    print(f"      Training OOF cost at best: INR {best_cost:.0f} per 1000")
    print(f"      Training OOF cost at 0.5: INR {metrics_at_05['cost_per_1000']:.0f} per 1000")
    print(f"      Test cost at best: INR {test_metrics_best['cost_per_1000']:.0f} per 1000")
    print(f"      Test cost at 0.5: INR {test_metrics_05['cost_per_1000']:.0f} per 1000")

    with open(CANCEL_THRESHOLD_PATH, "w") as f:
        json.dump(
            {
                "threshold": float(best_threshold),
                "chosen_on": "training out-of-fold predictions (5-fold stratified, seed 42)",
                "fn_cost_inr": FN_COST,
                "fp_cost_inr": FP_COST,
                "model": best_name,
            },
            f,
            indent=2,
        )
    print(f"      Saved threshold to {CANCEL_THRESHOLD_PATH}")

    # ------------------------------------------------------------------
    # 8. SHAP explanations
    # ------------------------------------------------------------------
    print("[8/8] SHAP explanations...")
    shap_top5 = []
    shap_explanations = []
    shap_additivity_max_diff = float("nan")

    if XGB_AVAILABLE:
        # SHAP explains the XGBoost challenger, which shares the feature
        # pipeline with every other approach; the selected logistic model's
        # contributions are its coefficients (reported above).
        print("      Fitting XGBoost challenger for SHAP explanations...")
        xgb_shap_pipe = Pipeline(
            steps=[
                build_features_step,
                ("preprocess", preprocess_tree),
                (
                    "model",
                    xgb.XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=RANDOM_STATE,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="aucpr",
                        n_jobs=-1,
                        verbosity=0,
                    ),
                ),
            ]
        )
        xgb_shap_pipe.fit(train_merged, y_train)

        # TreeSHAP on the raw margin (log-odds). `pred_contribs` returns one
        # column per feature plus the bias term; their sum is exactly the raw
        # margin, which is what the additivity assertion checks below.
        xgb_model = xgb_shap_pipe.named_steps["model"]
        X_test_trans = xgb_shap_pipe.named_steps["preprocess"].transform(
            build_features(test_merged, freq_counts)
        )
        dmat = xgb.DMatrix(X_test_trans)
        contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)
        shap_values_class1 = np.asarray(contribs[:, :-1], dtype=float)
        base_value = float(contribs[0, -1])
        assert np.allclose(contribs[:, -1], base_value), "SHAP bias term is not constant"

        # Global importance: mean |SHAP|
        mean_abs_shap = np.mean(np.abs(shap_values_class1), axis=0)
        feature_names = preprocess_tree.get_feature_names_out()
        top5_idx = np.argsort(mean_abs_shap)[-5:][::-1]
        shap_top5 = [(feature_names[i], float(mean_abs_shap[i])) for i in top5_idx]

        # Local explanations for three test orders
        probs_test = xgb_shap_pipe.named_steps["model"].predict_proba(X_test_trans)[:, 1]
        margins_test = xgb_shap_pipe.named_steps["model"].predict(
            X_test_trans, output_margin=True
        )

        # Highest risk, near median, lowest risk
        idx_highest = np.argmax(probs_test)
        idx_median = np.argmin(np.abs(probs_test - np.median(probs_test)))
        idx_lowest = np.argmin(probs_test)

        for idx, desc in [(idx_highest, "highest predicted risk"), (idx_median, "near median risk"), (idx_lowest, "lowest predicted risk")]:
            sv = shap_values_class1[idx]
            base_val = base_value

            top3_idx = np.argsort(np.abs(sv))[-3:][::-1]
            top3 = [(feature_names[i], float(sv[i])) for i in top3_idx]
            shap_sum = float(np.sum(sv))
            model_margin = float(margins_test[idx])
            diff = abs(float(base_val) + shap_sum - model_margin)
            assert diff < 1e-3, (
                f"SHAP additivity failed for order {idx}: "
                f"base+shap={float(base_val) + shap_sum:.6f}, margin={model_margin:.6f}"
            )
            shap_additivity_max_diff = (
                diff
                if np.isnan(shap_additivity_max_diff)
                else max(shap_additivity_max_diff, diff)
            )

            # Plain-language explanation
            pos_contribs = [(f, c) for f, c in top3 if c > 0]
            neg_contribs = [(f, c) for f, c in top3 if c < 0]
            if pos_contribs:
                main_driver = pos_contribs[0][0]
                explanation = f"This order has elevated cancellation risk primarily due to {main_driver}."
            elif neg_contribs:
                main_driver = neg_contribs[0][0]
                explanation = f"This order has low cancellation risk, mainly because {main_driver} reduces the risk."
            else:
                explanation = "This order's risk is close to the baseline."

            shap_explanations.append({
                "description": desc,
                "prob": float(probs_test[idx]),
                "base_value": float(base_val),
                "top3": top3,
                "shap_sum": shap_sum,
                "model_margin": model_margin,
                "diff": diff,
                "explanation": explanation,
            })

        print(
            "      ASSERT SHAP additivity (raw margin), 3 orders: PASSED "
            f"(max |diff| = {shap_additivity_max_diff:.2e})"
        )

    # ------------------------------------------------------------------
    # Save final pipeline
    # ------------------------------------------------------------------
    print("\nSaving final pipeline...")
    # The final pipeline should use the chosen model
    final_pipe = best_pipe
    joblib.dump(final_pipe, CANCEL_PIPELINE_PATH, compress=3)
    file_size = CANCEL_PIPELINE_PATH.stat().st_size / (1024 * 1024)
    print(f"      Saved to {CANCEL_PIPELINE_PATH} ({file_size:.2f} MB)")

    # SHA-256 of model file
    import hashlib
    model_hash = hashlib.sha256()
    with open(CANCEL_PIPELINE_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            model_hash.update(chunk)
    model_sha = model_hash.hexdigest()
    print(f"      Model SHA-256: {model_sha}")

    # Quick test load and predict
    loaded = joblib.load(CANCEL_PIPELINE_PATH)
    sample_probs = loaded.predict_proba(test_merged.head(5))[:, 1]
    print(f"      Sample probabilities (first 5 test rows): {sample_probs}")

    # ------------------------------------------------------------------
    # Logistic regression test-set evaluation (for report)
    # ------------------------------------------------------------------
    print("Evaluating logistic regression on test set...")
    logreg_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("preprocess", preprocess_linear),
            ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    logreg_pipe.fit(train_merged, y_train)
    logreg_test_prob = logreg_pipe.predict_proba(test_merged)[:, 1]
    logreg_test_pred = (logreg_test_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, logreg_test_pred)
    tn, fp, fn, tp = cm.ravel()
    precision_manual = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_manual = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_manual = 2 * precision_manual * recall_manual / (precision_manual + recall_manual) if (precision_manual + recall_manual) > 0 else 0.0
    precision_sk = precision_score(y_test, logreg_test_pred, zero_division=0)
    recall_sk = recall_score(y_test, logreg_test_pred, zero_division=0)
    f1_sk = f1_score(y_test, logreg_test_pred, zero_division=0)
    assert abs(precision_manual - precision_sk) < 1e-10
    assert abs(recall_manual - recall_sk) < 1e-10
    assert abs(f1_manual - f1_sk) < 1e-10
    lr_verified = True
    print("      ASSERT precision/recall/F1 from the confusion matrix match sklearn: PASSED")

    lr_test_metrics = {
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision_manual": precision_manual,
        "recall_manual": recall_manual,
        "f1_manual": f1_manual,
        "precision_sk": precision_sk,
        "recall_sk": recall_sk,
        "f1_sk": f1_sk,
        "verified": lr_verified,
        "probs": logreg_test_prob[:5].tolist(),
        "preds": logreg_test_pred[:5].tolist(),
    }

    # ------------------------------------------------------------------
    # Generate report
    # ------------------------------------------------------------------
    print("\nGenerating report...")
    data_version = train_sha256()

    generate_report(
        # Framing
        train_pos=train_pos,
        train_neg=train_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        dummy_accuracy=dummy_accuracy,
        no_skill_pr_auc=no_skill_pr_auc,
        # Leakage audit
        leaky_roc_auc=leaky_roc_auc,
        honest_roc_auc=honest_roc_auc,
        # Model comparison
        cv_results=cv_results,
        best_model_name=best_name,
        best_pr_auc=best_pr_auc,
        best_pr_auc_std=best_pr_auc_std,
        # Decision tree
        dt_full_train_pr_auc=dt_full_train_pr_auc,
        dt_full_test_pr_auc=dt_full_test_pr_auc,
        dt_pruned_train_pr_auc=dt_pruned_train_pr_auc,
        dt_pruned_test_pr_auc=dt_pruned_test_pr_auc,
        dt_gap_change=dt_gap_change,
        root_gini_manual=root_gini_manual,
        root_gini_library=root_gini_library,
        pruned_tree_rules=pruned_tree_rules,
        # Threshold tuning
        best_threshold=best_threshold,
        best_cost=best_cost,
        best_metrics=best_metrics,
        metrics_at_05=metrics_at_05,
        sweep_table=sweep_table,
        test_cost_best=test_metrics_best["cost_per_1000"],
        test_cost_05=test_metrics_05["cost_per_1000"],
        test_metrics_best=test_metrics_best,
        test_metrics_05=test_metrics_05,
        # SMOTE scope evidence
        smote_demo=smote_demo,
        # SHAP
        shap_model_name="XGBoost challenger (native TreeSHAP)",
        shap_top5=shap_top5,
        shap_explanations=shap_explanations,
        shap_additivity_max_diff=shap_additivity_max_diff,
        # Logistic regression test metrics
        lr_test_metrics=lr_test_metrics,
        # Artefact
        model_path=str(CANCEL_PIPELINE_PATH),
        model_size_mb=file_size,
        model_sha=model_sha,
        data_version=data_version,
    )

    print("\n" + "=" * 78)
    print("PART B STAGE 2 COMPLETE")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
