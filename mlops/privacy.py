#!/usr/bin/env python
"""MLOps privacy analysis and classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def classify_column(table: str, column: str, dtype: str, sample_values: List) -> Dict[str, Any]:
    """Classify a column as direct identifier, quasi-identifier, or non-identifying."""

    # Direct identifiers (unique to individual)
    direct_identifiers = {
        'order_id', 'customer_id', 'restaurant_id', 'user_id',
        'email', 'phone', 'mobile', 'address', 'name',
        'credit_card', 'card_number', 'ssn', 'passport',
    }

    # Quasi-identifiers (can be combined to identify)
    quasi_identifiers = {
        'city', 'postal_code', 'zip_code', 'age', 'birth_date',
        'gender', 'ethnicity', 'income', 'occupation',
        'device_id', 'ip_address', 'session_id',
    }

    col_lower = column.lower()

    if col_lower in direct_identifiers or any(d in col_lower for d in ['id', 'email', 'phone', 'address', 'name']):
        return {
            "classification": "direct_identifier",
            "reason": f"Column '{column}' contains direct identifying information",
            "decision": "exclude_or_pseudonymize",
        }
    elif col_lower in quasi_identifiers or any(q in col_lower for q in ['city', 'postal', 'zip', 'age', 'birth', 'gender', 'device', 'ip', 'session']):
        return {
            "classification": "quasi_identifier",
            "reason": f"Column '{column}' can be combined with other data to identify individuals",
            "decision": "pseudonymize_or_aggregate",
        }
    else:
        return {
            "classification": "non_identifying",
            "reason": f"Column '{column}' does not directly or indirectly identify individuals",
            "decision": "safe_to_store",
        }


def analyze_file(file_path: Path, table_name: str) -> List[Dict[str, Any]]:
    """Analyze all columns in a data file."""
    df = pd.read_csv(file_path) if file_path.suffix == '.csv' else pd.read_json(file_path)

    results = []
    for col in df.columns:
        sample = df[col].dropna().head(5).tolist()
        dtype = str(df[col].dtype)
        classification = classify_column(table_name, col, dtype, sample)
        results.append({
            "file": file_path.name,
            "table": table_name,
            "column": col,
            "dtype": dtype,
            "sample_values": [str(v) for v in sample[:3]],
            **classification,
        })
    return results


def generate_privacy_report() -> int:
    print("=" * 60)
    print("MLOps Privacy Analysis")
    print("=" * 60)

    # Define all data files
    data_files = [
        ("data/train.csv", "train"),
        ("data/test.csv", "test"),
        ("data/train_imputed.csv", "train_imputed"),
        ("data/test_imputed.csv", "test_imputed"),
        ("data/orders.csv", "orders"),
        ("data/restaurants.csv", "restaurants"),
        ("data/customers.csv", "customers"),
        ("data/interactions.csv", "interactions"),
        ("data/tickets.csv", "tickets"),
        ("data/anomaly_truth.csv", "anomaly_truth"),
        ("data/help_center.json", "help_center"),
        ("data/golden_set.json", "golden_set"),
        ("data/anomaly_truth.csv", "anomaly_truth"),
    ]

    all_results = []
    for file_path, table_name in data_files:
        path = Path(file_path)
        if path.exists():
            print(f"Analyzing {file_path}...")
            results = analyze_file(path, table_name)
            all_results.extend(results)
        else:
            print(f"Skipping {file_path} (not found)")

    # Generate report
    lines = []
    add = lines.append

    add("# Part E - Privacy Analysis")
    add("")
    add(f"Generated: {datetime.now().isoformat()}")
    add("")

    add("## Column Classification Summary")
    add("")

    # Summary counts
    classifications = {}
    for r in all_results:
        cls = r["classification"]
        classifications[cls] = classifications.get(cls, 0) + 1

    add("| Classification | Count |")
    add("|---|---|")
    for cls, count in sorted(classifications.items()):
        add(f"| {cls} | {count} |")
    add("")

    # Detailed table
    add("## Detailed Column Classification")
    add("")
    add("| File | Table | Column | Type | Classification | Reason | Decision |")
    add("|---|---|---|---|---|---|---|")

    for r in all_results:
        add(f"| {r['file']} | {r['table']} | {r['column']} | {r['dtype']} | "
            f"{r['classification']} | {r['reason']} | {r['decision']} |")
    add("")

    # Decision on prediction logs
    add("## Prediction Log Storage Decision")
    add("")
    add("**Pseudonymisation vs Anonymisation:**")
    add("")
    add("- **Pseudonymisation**: Replacing direct identifiers with pseudonyms/tokens, ")
    add("  allowing re-identification with a separate key (reversible). ")
    add("  Example: Replace `customer_id` with `hash(customer_id + salt)`.")
    add("")
    add("- **Anonymisation**: Irreversibly transforming data so individuals cannot be ")
    add("  re-identified by any means. Example: Aggregation, k-anonymity, differential privacy.")
    add("")
    add("**Decision**: Store prediction logs with **pseudonymised identifiers** only. ")
    add("Rationale: ")
    add("- Direct identifiers (`order_id`, `customer_id`, `restaurant_id`) are pseudonymised ")
    add("  using a salted hash, enabling auditability without exposing raw IDs. ")
    add("- Quasi-identifiers (`city`, `weather`, `payment_mode`) are retained for analytics ")
    add("  but do not uniquely identify individuals on their own. ")
    add("- Non-identifying features (numeric values, timestamps) are stored as-is. ")
    add("- Full anonymisation would prevent debugging, audit trails, and model monitoring. ")
    add("- The pseudonymisation key is stored separately with restricted access. ")
    add("")

    # Save detailed CSV
    df_results = pd.DataFrame(all_results)
    csv_path = REPORTS_DIR / "partE_privacy_analysis.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"Saved detailed CSV to {csv_path}")

    # Generate markdown report
    lines = []
    add = lines.append

    add("# Part E - Privacy Analysis")
    add("")
    add(f"Generated: {datetime.now().isoformat()}")
    add("")

    # Summary
    add("## Classification Summary")
    add("")
    add("| Classification | Count |")
    add("|---|---|")
    for cls, count in sorted(classifications.items()):
        add(f"| {cls} | {count} |")
    add("")

    # Full table
    add("## Detailed Classification")
    add("")
    add("| File | Table | Column | Type | Classification | Reason | Decision |")
    add("|---|---|---|---|---|---|---|")

    for r in all_results:
        add(f"| {r['file']} | {r['table']} | {r['column']} | {r['dtype']} | "
            f"{r['classification']} | {r['reason']} | {r['decision']} |")
    add("")

    add("## Decision: Pseudonymised Prediction Logs")
    add("")
    add("Prediction logs will store **pseudonymised identifiers** only:")
    add("- `order_id`, `customer_id`, `restaurant_id` → salted hash (reversible with key)")
    add("- `city`, `weather`, `payment_mode` → retained as-is (quasi-identifiers)")
    add("- Numeric features → stored as-is (non-identifying)")
    add("- Raw request bodies, personal data, API keys → **never logged**")
    add("")
    add("**Pseudonymisation** (reversible with key) vs **Anonymisation** (irreversible).")
    add("")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "partE_privacy.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Privacy report written to {REPORTS_DIR / 'partE_privacy.md'}")

    print("\nPrivacy analysis complete!")
    return 0


if __name__ == "__main__":
    import sys
    from datetime import datetime

    sys.exit(main())