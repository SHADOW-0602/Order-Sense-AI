#!/usr/bin/env python
"""MLOps drift detection: KS test and Population Stability Index (PSI)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

# Feature configuration
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

# Weather categories
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]

# PSI bins
PSI_BINS = 10
PSI_EPSILON = 1e-4  # For empty bins


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference (train) and current (test) data."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return train, test


def create_shifted_test(test: pd.DataFrame) -> pd.DataFrame:
    """
    Create shifted test set:
    - distance_km increased by 4
    - Relabel rows to heavy_rain until 25% are heavy_rain
    """
    shifted = test.copy()

    # 1. Increase distance_km by 4
    shifted["distance_km"] = shifted["distance_km"] + 4

    # 2. Relabel weather to heavy_rain until 25%
    # Current heavy_rain count
    current_heavy = (shifted["weather"] == "heavy_rain").sum()
    target_heavy = int(0.25 * len(shifted))
    needed = target_heavy - current_heavy

    if needed > 0:
        # Find rows that are not already heavy_rain
        non_heavy_mask = shifted["weather"] != "heavy_rain"
        non_heavy_indices = shifted[non_heavy_mask].index.tolist()

        # Randomly select indices to relabel
        np.random.seed(42)
        relabel_indices = np.random.choice(non_heavy_indices, size=min(needed, len(non_heavy_indices)), replace=False)
        shifted.loc[relabel_indices, "weather"] = "heavy_rain"

    return shifted


def ks_test(reference: np.ndarray, current: np.ndarray) -> Dict[str, Any]:
    """Two-sample Kolmogorov-Smirnov test."""
    # Remove NaN values
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]

    if len(ref_clean) < 2 or len(cur_clean) < 2:
        return {
            "statistic": None,
            "p_value": None,
            "error": "Insufficient data after removing NaN",
        }

    statistic, p_value = stats.ks_2samp(ref_clean, cur_clean, alternative="two-sided", mode="auto")
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "ref_n": int(len(ref_clean)),
        "cur_n": int(cur_clean),
    }


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = PSI_BINS) -> Dict[str, Any]:
    """
    Compute Population Stability Index (PSI).
    Uses quantile-based binning on reference data.
    """
    # Remove NaN values
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]

    if len(ref_clean) < 2 or len(cur_clean) < 2:
        return {
            "psi": None,
            "bins_used": 0,
            "error": "Insufficient data after removing NaN",
        }

    # Compute quantile edges from reference
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))

    # If duplicate edges (few distinct values), drop duplicates
    if len(edges) < 2:
        return {
            "psi": 0.0,
            "bins_used": 1,
            "note": "Feature has fewer than 2 distinct values; PSI = 0 by definition",
        }

    # Ensure edges cover full range
    edges = np.concatenate([[-np.inf], edges, [np.inf]])
    bins_used = len(edges) - 1

    # Compute histograms
    ref_hist, _ = np.histogram(ref_clean, bins=edges)
    cur_hist, _ = np.histogram(cur_clean, bins=edges)

    # Convert to proportions
    ref_prop = ref_hist / len(ref_clean)
    cur_prop = cur_hist / len(cur_clean)

    # Add epsilon to avoid log(0)
    ref_prop = np.where(ref_prop == 0, PSI_EPSILON, ref_prop)
    cur_prop = np.where(cur_prop == 0, PSI_EPSILON, cur_prop)

    # PSI = sum((actual - expected) * ln(actual / expected))
    psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))

    return {
        "psi": float(psi),
        "bins_used": bins_used,
        "ref_distribution": ref_prop.tolist(),
        "cur_distribution": cur_prop.tolist(),
        "bin_edges": edges.tolist(),
    }


def compute_weather_psi(reference: pd.Series, current: pd.Series) -> Dict[str, Any]:
    """Compute PSI for categorical weather feature."""
    # Ensure all categories present
    ref_counts = reference.value_counts()
    cur_counts = current.value_counts()

    all_categories = sorted(set(ref_counts.index) | set(cur_counts.index))

    # Ensure all weather categories are present
    for cat in WEATHER_CATEGORIES:
        if cat not in ref_counts:
            ref_counts[cat] = 0
        if cat not in cur_counts:
            cur_counts[cat] = 0

    # Reorder
    ref_counts = ref_counts.reindex(WEATHER_CATEGORIES, fill_value=0)
    cur_counts = cur_counts.reindex(WEATHER_CATEGORIES, fill_value=0)

    # Proportions
    ref_prop = ref_counts / ref_counts.sum()
    cur_prop = cur_counts / cur_counts.sum()

    # Add epsilon
    ref_prop = ref_prop.replace(0, PSI_EPSILON)
    cur_prop = cur_prop.replace(0, PSI_EPSILON)

    # PSI
    psi = float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))

    return {
        "psi": psi,
        "categories": WEATHER_CATEGORIES,
        "ref_distribution": ref_prop.to_dict(),
        "cur_distribution": cur_prop.to_dict(),
    }


def compute_drift_report(
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_shifted: pd.DataFrame,
) -> Dict[str, Any]:
    """Generate complete drift report."""
    report = {
        "reference": "data/train.csv",
        "comparisons": {
            "test_vs_train": {},
            "shifted_vs_train": {},
        },
    }

    # Numeric features
    for feature in NUMERIC_FEATURES:
        if feature not in train.columns or feature not in test.columns:
            continue

        ref_data = train[feature].values
        cur_data = test[feature].values
        shifted_data = test_shifted[feature].values

        # KS test
        ks_test = ks_test(train[feature].values, test[feature].values)
        ks_shifted = ks_test(train[feature].values, shifted_data)

        # PSI
        psi_test = compute_psi(train[feature].values, test[feature].values)
        psi_shifted = compute_psi(train[feature].values, shifted_data)

        # Classify drift
        def classify_psi(psi_val):
            if psi_val is None:
                return "error"
            if psi_val < 0.1:
                return "no_drift"
            elif psi_val < 0.2:
                return "monitor"
            else:
                return "significant_drift"

        psi_test_val = psi_test.get("psi")
        psi_shifted_val = psi_shifted.get("psi")

        report["comparisons"]["test_vs_train"][feature] = {
            "ks_test": ks_test,
            "psi": psi_test,
            "drift_level": classify_psi(psi_test_val),
        }

        report["comparisons"]["shifted_vs_train"][feature] = {
            "ks_test": ks_shifted,
            "psi": psi_shifted,
            "drift_level": classify_psi(psi_shifted_val),
        }

    # Weather (categorical)
    if "weather" in train.columns and "weather" in test.columns:
        # Handle missing weather as its own category
        train_weather = train["weather"].fillna("missing")
        test_weather = test["weather"].fillna("missing")
        shifted_weather = test_shifted["weather"].fillna("missing")

        psi_test_weather = compute_weather_psi(train_weather, test_weather)
        psi_shifted_weather = compute_weather_psi(train_weather, shifted_weather)

        def classify_psi_cat(psi_val):
            if psi_val < 0.1:
                return "no_drift"
            elif psi_val < 0.2:
                return "monitor"
            else:
                return "significant_drift"

        report["comparisons"]["test_vs_train"]["weather"] = {
            "psi": psi_test_weather,
            "drift_level": classify_psi_cat(psi_test_weather["psi"]),
        }

        report["comparisons"]["shifted_vs_train"]["weather"] = {
            "psi": psi_shifted_weather,
            "drift_level": classify_psi_cat(psi_shifted_weather["psi"]),
        }

    return report


def generate_report(report: Dict[str, Any]) -> str:
    """Generate markdown report."""
    lines = []
    add = lines.append

    add("# Part E - Drift Detection Report")
    add("")
    add(f"Generated: {datetime.now().isoformat()}")
    add("")

    add("## Summary")
    add("")
    add("| Feature | Test vs Train PSI | Drift Level | Shifted vs Train PSI | Drift Level |")
    add("|---|---|---|---|---|")

    for feature in NUMERIC_FEATURES:
        test_psi = report["comparisons"]["test_vs_train"].get(feature, {}).get("psi", {})
        shifted_psi = report["comparisons"]["shifted_vs_train"].get(feature, {}).get("psi", {})

        test_psi_val = test_psi.get("psi") if isinstance(test_psi, dict) else None
        shifted_psi_val = shifted_psi.get("psi") if isinstance(shifted_psi, dict) else None

        test_level = test_psi.get("drift_level", "N/A") if isinstance(test_psi, dict) else "N/A"
        shifted_level = shifted_psi.get("drift_level", "N/A") if isinstance(shifted_psi, dict) else "N/A"

        test_psi_str = f"{test_psi_val:.4f}" if test_psi_val is not None else "N/A"
        shifted_psi_str = f"{shifted_psi_val:.4f}" if shifted_psi_val is not None else "N/A"

        add(f"| {feature} | {test_psi_str} | {test_level} | {shifted_psi_str} | {shifted_level} |")

    # Weather
    test_weather = report["comparisons"]["test_vs_train"].get("weather", {})
    shifted_weather = report["comparisons"]["shifted_vs_train"].get("weather", {})

    test_weather_psi = test_weather.get("psi", {}).get("psi", "N/A") if isinstance(test_weather.get("psi"), dict) else "N/A"
    shifted_weather_psi = shifted_weather.get("psi", {}).get("psi", "N/A") if isinstance(shifted_weather.get("psi"), dict) else "N/A"

    test_level = test_weather.get("drift_level", "N/A") if isinstance(test_weather, dict) else "N/A"
    shifted_level = shifted_weather.get("drift_level", "N/A") if isinstance(shifted_weather, dict) else "N/A"

    add(f"| weather (categorical) | {test_weather_psi} | {test_level} | {shifted_weather_psi} | {shifted_level} |")
    add("")

    add("## Detailed Results")
    add("")

    for feature in NUMERIC_FEATURES:
        add(f"### {feature}")
        add("")
        test_psi = report["comparisons"]["test_vs_train"].get(feature, {})
        shifted_psi = report["comparisons"]["shifted_vs_train"].get(feature, {})

        add("| Metric | Test vs Train | Shifted vs Train |")
        add("|---|---|---|")

        for metric in ["psi", "bins_used", "ks_test"]:
            test_val = test_psi.get(metric, "N/A")
            shifted_val = shifted_psi.get(metric, "N/A")
            if metric == "ks_test":
                test_val = f"stat={test_val.get('statistic', 'N/A'):.4f}, p={test_val.get('p_value', 'N/A'):.4f}" if isinstance(test_val, dict) else "N/A"
                shifted_val = f"stat={shifted_val.get('statistic', 'N/A'):.4f}, p={shifted_val.get('p_value', 'N/A'):.4f}" if isinstance(shifted_val, dict) else "N/A"
            else:
                test_val = f"{test_val:.4f}" if isinstance(test_val, (int, float)) else str(test_val)
                shifted_val = f"{shifted_val:.4f}" if isinstance(shifted_val, (int, float)) else str(shifted_val)
            add(f"| {metric} | {test_val} | {shifted_val} |")
        add("")

    # Weather details
    add("### weather (categorical)")
    add("")
    test_weather = report["comparisons"]["test_vs_train"].get("weather", {})
    shifted_weather = report["comparisons"]["shifted_vs_train"].get("weather", {})

    add("| Metric | Test vs Train | Shifted vs Train |")
    add("|---|---|---|")
    for metric in ["psi", "categories", "ref_distribution", "cur_distribution"]:
        test_val = str(test_weather.get(metric, "N/A"))
        shifted_val = str(shifted_weather.get(metric, "N/A"))
        add(f"| {metric} | {test_val} | {shifted_val} |")
    add("")

    # Retraining rule
    add("## Retraining Rule")
    add("")
    add("> **Retraining Rule**: Retrain the model when any feature shows **significant drift** (PSI > 0.2) "
        "in the production data compared to the training reference, OR when the monitoring PSI (0.1–0.2) "
        "persists for more than two consecutive monitoring windows. For categorical features like weather, "
        "trigger retraining when PSI exceeds 0.15 due to higher sensitivity.")
    add("")

    add("---")
    add(f"*Report generated by `mlops/drift.py` on {datetime.now().isoformat()}*")

    return "\n".join(lines)


def main() -> int:
    print("=" * 60)
    print("MLOps Drift Detection")
    print("=" * 60)

    # Load data
    train, test = load_data()
    test_shifted = create_shifted_test(test)

    print(f"Reference (train): {len(train)} rows")
    print(f"Current (test): {len(test)} rows")
    print(f"Shifted (test): {len(test_shifted)} rows")

    # Generate report
    print("\nComputing drift metrics...")
    report = compute_drift_report(train, test, test_shifted)

    # Generate markdown report
    print("Generating report...")
    markdown = generate_report(report)

    report_path = REPORTS_DIR / "partE_drift_detection.md"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    print(f"Report written to {report_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("DRIFT SUMMARY")
    print("=" * 60)

    for feature in NUMERIC_FEATURES:
        test_psi = report["comparisons"]["test_vs_train"][feature].get("psi", {})
        shifted_psi = report["comparisons"]["shifted_vs_train"][feature].get("psi", {})

        test_psi_val = test_psi.get("psi") if isinstance(test_psi, dict) else None
        shifted_psi_val = shifted_psi.get("psi") if isinstance(shifted_psi, dict) else None

        test_level = "no_drift"
        if test_psi_val is not None:
            if test_psi_val >= 0.2:
                test_level = "significant_drift"
            elif test_psi_val >= 0.1:
                test_level = "monitor"

        shifted_level = "no_drift"
        if shifted_psi_val is not None:
            if shifted_psi_val >= 0.2:
                shifted_level = "significant_drift"
            elif shifted_psi_val >= 0.1:
                shifted_level = "monitor"

        print(f"  {feature:20s} | Test PSI: {test_psi_val:.4f} ({test_level}) | Shifted PSI: {shifted_psi_val:.4f} ({shifted_level})")

    # Weather
    test_weather = report["comparisons"]["test_vs_train"]["weather"]
    shifted_weather = report["comparisons"]["shifted_vs_train"]["weather"]
    print(f"  {'weather':20s} | Test PSI: {test_weather['psi']:.4f} | Shifted PSI: {shifted_weather['psi']:.4f}")

    # Save JSON report
    json_path = REPORTS_DIR / "partE_drift_data.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nJSON report saved to {json_path}")

    return 0


if __name__ == "__main__":
    import sys
    from datetime import datetime

    sys.exit(main())