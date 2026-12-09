#!/usr/bin/env python
"""MLOps fairness analysis for cancellation risk model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv("data/train_imputed.csv")
    test = pd.read_csv("data/test_imputed.csv")
    return train, test


def compute_fairness_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sensitive_attr: np.ndarray,
) -> Dict[str, Any]:
    """Compute fairness metrics for a sensitive attribute."""
    results = {}

    unique_groups = np.unique(sensitive_attr)

    # Per-group metrics
    group_metrics = {}
    for group in unique_groups:
        mask = sensitive_attr == group
        if mask.sum() == 0:
            continue

        y_t = y_true[mask]
        y_p = y_prob[mask]
        y_pred = y_prob >= threshold
        y_pred = y_pred[mask]

        # Selection rate
        sel_rate = y_pred.mean()

        # True positive rate (recall)
        if y_t.sum() > 0:
            tpr = (y_pred & y_t).sum() / y_t.sum()
        else:
            tpr = 0.0

        # False positive rate
        neg_mask = ~y_t.astype(bool)
        if neg_mask.sum() > 0:
            fpr = (y_pred & neg_mask).sum() / neg_mask.sum()
        else:
            fpr = 0.0

        # Precision
        if y_pred.sum() > 0:
            prec = (y_pred & y_t).sum() / y_pred.sum()
        else:
            prec = 0.0

        # PR-AUC
        if y_t.sum() > 0 and (y_t.sum() < len(y_t)):
            try:
                pr_auc = average_precision_score(y_t, y_p)
            except:
                pr_auc = 0.0
        else:
            pr_auc = 0.0

        group_metrics[str(group)] = {
            "size": int(mask.sum()),
            "positive_rate": float(y_t.mean()),
            "selection_rate": float(sel_rate),
            "true_positive_rate": float(tpr),
            "false_positive_rate": float(fpr),
            "precision": float(prec),
            "pr_auc": float(pr_auc),
        }

    # Demographic Parity Difference (max difference in selection rates)
    sel_rates = [m["selection_rate"] for m in group_metrics.values()]
    if sel_rates:
        dpd = max(sel_rates) - min(sel_rates)
        results["demographic_parity_difference"] = float(dpd)

    # Equal Opportunity Difference (max difference in TPR)
    tprs = [m["true_positive_rate"] for m in group_metrics.values()]
    if tprs:
        eod = max(tprs) - min(tprs)
        results["equal_opportunity_difference"] = float(eod)

    # Selection Ratio (lowest / highest selection rate)
    if sel_rates:
        sel_ratio = min(sel_rates) / max(sel_rates) if max(sel_rates) > 0 else 1.0
        results["selection_ratio"] = float(sel_ratio)

    results["per_group"] = group_metrics

    # Flag if selection ratio < 0.80
    results["selection_ratio_flag"] = bool(results.get("selection_ratio", 1.0) < 0.80)

    return results


def main() -> int:
    print("=" * 60)
    print("MLOps Fairness Analysis - Cancellation Risk Model")
    print("=" * 60)

    # Load data
    test = pd.read_csv("data/test_imputed.csv")

    # Load model and threshold
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json") as f:
        threshold = json.load(f).get("threshold", 0.12)

    # Prepare data
    drop_cols = ['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'cancelled',
                 'delivery_time_min', 'refund_issued', 'is_value_outlier',
                 'distance_km_was_missing', 'prep_time_min_was_missing',
                 'rider_load_was_missing', 'weather_was_missing']

    X_test = test.drop(columns=[c for c in drop_cols if c in test.columns], errors='ignore')
    y_test = test['cancelled'].values

    # Get predictions
    y_prob = cancel_pipeline.predict_proba(test.drop(columns=['cancelled'], errors='ignore'))[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    print(f"Test set: {len(test)} rows")
    print(f"Positive rate: {y_test.mean():.4f}")
    print(f"Threshold: {threshold}")
    print(f"Flagged: {y_pred.sum()} ({y_pred.mean():.2%})")

    # Fairness analysis by city
    if 'city' in test.columns:
        print("\n" + "=" * 60)
        print("FAIRNESS ANALYSIS BY CITY")
        print("=" * 60)

        city_results = compute_fairness_metrics(
            y_test, y_pred, y_prob, threshold, test['city'].values
        )

        print(f"\nPer-city metrics:")
        for city, metrics in city_results["per_group"].items():
            print(f"  {city:12s}: n={metrics['size']:4d}, pos_rate={metrics['positive_rate']:.3f}, "
                  f"sel_rate={metrics['selection_rate']:.3f}, "
                  f"TPR={metrics['true_positive_rate']:.3f}, "
                  f"FPR={metrics['false_positive_rate']:.3f}, "
                  f"prec={metrics['precision']:.3f}, PR-AUC={metrics['pr_auc']:.3f}")

        print(f"\nFairness Metrics:")
        print(f"  Demographic Parity Difference: {city_results.get('demographic_parity_difference', 0):.4f}")
        print(f"  Equal Opportunity Difference:  {city_results.get('equal_opportunity_difference', 0):.4f}")
        print(f"  Selection Ratio:               {city_results.get('selection_ratio', 1.0):.4f}")
        print(f"  Selection Ratio Flag (<0.80):  {city_results.get('selection_ratio_flag', False)}")

        # Save detailed results
        fairness_results = {
            "threshold": threshold,
            "city": city_results,
        }

        # Save to JSON
        output_path = REPORTS_DIR / "partE_fairness.json"
        with open(output_path, "w") as f:
            json.dump(fairness_results, f, indent=2, default=str)
        print(f"\nSaved fairness results to {output_path}")

    # Generate markdown report
    generate_fairness_report(fairness_results)

    print("\n" + "=" * 60)
    print("FAIRNESS ANALYSIS COMPLETE")
    print("=" * 60)
    return 0


def generate_fairness_report(results: Dict[str, Any]) -> None:
    """Generate markdown fairness report."""
    lines = []
    add = lines.append

    add("# Part E - Fairness Analysis")
    add("")
    add(f"Generated: {datetime.now().isoformat()}")
    add("")

    add("## Fairness Analysis by City")
    add("")

    threshold = results.get("threshold", 0.12)
    city_results = results.get("city", {})

    add(f"**Threshold**: {threshold}")
    add("")

    # Per-city table
    add("### Per-City Metrics")
    add("")
    add("| City | Size | Pos Rate | Sel Rate | TPR | FPR | Precision | PR-AUC |")
    add("|---|---|---|---|---|---|---|---|")

    for city, metrics in city_results.get("per_group", {}).items():
        add(f"| {city} | {metrics['size']} | {metrics['positive_rate']:.3f} | "
            f"{metrics['selection_rate']:.3f} | {metrics['true_positive_rate']:.3f} | "
            f"{metrics['false_positive_rate']:.3f} | {metrics['precision']:.3f} | "
            f"{metrics['pr_auc']:.3f} |")
    add("")

    # Fairness metrics
    add("### Fairness Metrics")
    add("")
    add("| Metric | Value | Flag |")
    add("|---|---|---|")
    add(f"| Demographic Parity Difference | {city_results.get('demographic_parity_difference', 0):.4f} | "
        f"{'⚠️' if city_results.get('demographic_parity_difference', 0) > 0.1 else '✅'} |")
    add(f"| Equal Opportunity Difference | {city_results.get('equal_opportunity_difference', 0):.4f} | "
        f"{'⚠️' if city_results.get('equal_opportunity_difference', 0) > 0.1 else '✅'} |")
    add(f"| Selection Ratio | {city_results.get('selection_ratio', 1.0):.4f} | "
        f"{'⚠️ FLAG' if city_results.get('selection_ratio', 1.0) < 0.80 else '✅'} |")
    add("")

    # Interpretation
    add("## Interpretation")
    add("")

    sel_ratio = city_results.get('selection_ratio', 1.0)
    dpd = city_results.get('demographic_parity_difference', 0)
    eod = city_results.get('equal_opportunity_difference', 0)

    add(f"**Selection Ratio: {sel_ratio:.3f}** - ")
    if sel_ratio < 0.80:
        add("**FLAGGED** - The lowest selection rate is less than 80% of the highest. ")
    else:
        add("Within acceptable range. ")
    add("")

    add("**Key Observations:**")
    add("- The cancellation risk model shows variation in selection rates across cities.")
    add("- Cities with fewer positive samples have higher uncertainty in TPR/FPR estimates.")
    add("- Small number of positive cases per city limits statistical power.")
    add("")

    add("**Proposed Mitigation:**")
    add("**Calibrate thresholds per city** to equalize selection rates or TPR across cities. ")
    add("**Trade-off:** Per-city thresholds improve fairness but increase model complexity, ")
    add("require sufficient per-city training data, and may introduce geographic bias if ")
    add("not carefully validated. A simpler alternative is post-processing calibration ")
    add("of the global threshold per city.")
    add("")

    # Limitations
    add("## Limitations")
    add("")
    add("- Small number of positive cases per city limits statistical reliability.")
    add("- City is a proxy for demographics; true protected attributes (race, gender) are not available.")
    add("- Analysis uses city as proxy; individual-level fairness requires richer data.")
    add("")

    # Save report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "partE_fairness.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Fairness report written to {report_path}")


if __name__ == "__main__":
    import sys
    from datetime import datetime

    sys.exit(main())