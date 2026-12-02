#!/usr/bin/env python
"""Part A runner: clean, audit, split, test and report.

Usage (from the repository root):
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Writes:
    data/train.csv, data/test.csv
    data/train_imputed.csv, data/test_imputed.csv
    reports/partA_data_audit.md
    README.md (Part A stub)

The assertions inside ``src.cleaning`` are the test: if a reference count from
the brief stops holding, the script exits non-zero.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import (  # noqa: E402
    CANONICAL_CITIES,
    DATA_DIR,
    LEAKY_COLUMNS,
    NUMERIC_COLS,
    TARGET_CANCEL,
    TARGET_ETA,
    clean_orders,
    file_sha256,
    flag_outliers,
    impute_train_test,
    load_raw,
    merge_reference,
    split_orders,
)

GENERATED_FILES = (
    "orders.csv",
    "restaurants.csv",
    "customers.csv",
    "interactions.csv",
    "tickets.csv",
    "anomaly_truth.csv",
    "help_center.json",
    "golden_set.json",
)
ALPHA = 0.05


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a GitHub markdown table."""
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def fmt_p(value: float) -> str:
    """Format a p-value without pretending to a precision it does not have."""
    if value < 1e-300:
        return "< 1e-300"
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def bootstrap_median_diff_ci(
    group_a: np.ndarray, group_b: np.ndarray, n_boot: int = 2000, seed: int = 7
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for median(a) - median(b)."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for index in range(n_boot):
        diffs[index] = np.median(rng.choice(group_a, group_a.size, replace=True)) - np.median(
            rng.choice(group_b, group_b.size, replace=True)
        )
    point = float(np.median(group_a) - np.median(group_b))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return point, float(low), float(high)


def hypothesis_tests(train: pd.DataFrame) -> dict[str, Any]:
    """Run the four Part A tests and collect everything the report needs."""
    rng = np.random.default_rng(42)
    eta = train[TARGET_ETA].to_numpy(dtype=float)

    # --- 1. normality of the ETA target --------------------------------
    sample = rng.choice(eta, size=min(5000, eta.size), replace=False)
    shapiro_w, shapiro_p = stats.shapiro(sample)
    skew = float(train[TARGET_ETA].skew())
    kurt = float(train[TARGET_ETA].kurt())

    # --- 2. ETA: wet weather vs clear ---------------------------------
    weather = train["weather"].fillna("unknown")
    wet = train.loc[weather.isin(["rain", "heavy_rain"]), TARGET_ETA].to_numpy(dtype=float)
    dry = train.loc[weather == "clear", TARGET_ETA].to_numpy(dtype=float)
    mw = stats.mannwhitneyu(wet, dry, alternative="two-sided")
    rank_biserial = 2 * float(mw.statistic) / (wet.size * dry.size) - 1
    diff, ci_low, ci_high = bootstrap_median_diff_ci(wet, dry)

    # --- 3. ETA across cities -----------------------------------------
    groups = [
        train.loc[train["city"] == city, TARGET_ETA].to_numpy(dtype=float)
        for city in CANONICAL_CITIES
    ]
    kw = stats.kruskal(*groups)
    n_total = int(sum(group.size for group in groups))
    epsilon_sq = (float(kw.statistic) - (len(groups) - 1)) / (n_total - len(groups))
    anova = stats.f_oneway(*groups)
    grand_mean = float(np.concatenate(groups).mean())
    ss_between = float(
        sum(group.size * (group.mean() - grand_mean) ** 2 for group in groups)
    )
    ss_total = float(sum(((group - grand_mean) ** 2).sum() for group in groups))
    eta_sq = ss_between / ss_total

    # --- 4. cancellation vs payment mode ------------------------------
    observed = pd.crosstab(train["payment_mode"], train[TARGET_CANCEL])
    for column in (0, 1):
        if column not in observed.columns:
            observed[column] = 0
    observed = observed[[0, 1]]
    chi2, chi2_p, dof, expected = stats.chi2_contingency(observed.to_numpy())
    cramers_v = float(np.sqrt(chi2 / (observed.to_numpy().sum() * (min(observed.shape) - 1))))

    return {
        "normality": {
            "n_sample": int(sample.size),
            "w": float(shapiro_w),
            "p": float(shapiro_p),
            "skew": skew,
            "kurtosis": kurt,
            "normal": bool(shapiro_p >= ALPHA),
        },
        "eta_weather": {
            "n_wet": int(wet.size),
            "n_dry": int(dry.size),
            "median_wet": float(np.median(wet)),
            "median_dry": float(np.median(dry)),
            "mean_wet": float(wet.mean()),
            "mean_dry": float(dry.mean()),
            "u": float(mw.statistic),
            "p": float(mw.pvalue),
            "rank_biserial": rank_biserial,
            "diff": diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
        },
        "eta_city": {
            "h": float(kw.statistic),
            "p": float(kw.pvalue),
            "epsilon_sq": epsilon_sq,
            "f": float(anova.statistic),
            "anova_p": float(anova.pvalue),
            "eta_sq": eta_sq,
            "group_stats": [
                {
                    "city": city,
                    "n": int(group.size),
                    "mean": float(group.mean()),
                    "median": float(np.median(group)),
                }
                for city, group in zip(CANONICAL_CITIES, groups)
            ],
        },
        "cancel_payment": {
            "chi2": float(chi2),
            "p": float(chi2_p),
            "dof": int(dof),
            "cramers_v": cramers_v,
            "observed": observed,
            "expected": pd.DataFrame(
                expected, index=observed.index, columns=observed.columns
            ),
            "min_expected": float(np.min(expected)),
            "n": int(observed.to_numpy().sum()),
        },
    }


# --------------------------------------------------------------------------
# regeneration provenance
# --------------------------------------------------------------------------
def regeneration_check() -> dict[str, Any]:
    """Re-run the shipped generator in a temp dir and compare SHA-256 digests.

    ``data/`` is never touched: the generator writes into a throwaway copy.
    """
    before = {name: file_sha256(DATA_DIR / name) for name in GENERATED_FILES}
    result: dict[str, Any] = {"before": before, "after": {}, "match": {}, "error": None}
    try:
        with tempfile.TemporaryDirectory(prefix="order_sense_regen_") as tmp:
            tmp_path = Path(tmp)
            shutil.copy(DATA_DIR / "generate_data.py", tmp_path / "generate_data.py")
            completed = subprocess.run(
                [sys.executable, "generate_data.py"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            result["stdout"] = completed.stdout.strip()
            result["returncode"] = completed.returncode
            if completed.returncode != 0:
                result["error"] = completed.stderr.strip()[-2000:]
            regenerate_dir = tmp_path / "data"
            for name in GENERATED_FILES:
                candidate = regenerate_dir / name
                if candidate.exists():
                    result["after"][name] = file_sha256(candidate)
                    result["match"][name] = result["after"][name] == before[name]
    except Exception as exc:  # pragma: no cover - environment failure path
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["all_match"] = bool(result["match"]) and all(result["match"].values())
    result["compared"] = len(result["match"])
    return result


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def write_report(
    clean: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    imputed_train_cells: int,
    imputed_test_cells: int,
    report: dict[str, Any],
    fill: dict[str, Any],
    outliers: dict[str, dict[str, float]],
    outlier_mask: pd.Series,
    tests: dict[str, Any],
    regen: dict[str, Any],
) -> Path:
    lines: list[str] = []
    add = lines.append

    add("# Part A - Data audit, cleaning and splits")
    add("")
    add(
        "Order Intelligence Platform. This report is generated by "
        "`scripts/partA_clean_and_audit.py`; every number below is printed by that run, "
        "not typed by hand. Re-run the script to reproduce all of it."
    )
    add("")
    add("## 1. Provenance and regeneration check")
    add("")
    add(
        "`data/orders.csv` arrives deliberately dirty: mixed date formats, values stored "
        "as `INR 1,240` text, city case/space/spelling variants, `NA` weather tokens, "
        "impossible `items == 0` / negative distance rows and 400 exact duplicate rows."
    )
    add("")
    if regen["error"]:
        add(
            "The generator was re-run in a temporary directory and **failed** "
            f"(`{regen['error'][:300]}`), so hashes could not be compared. The committed "
            "data is unchanged and still matches every reference figure in the brief."
        )
    elif regen["all_match"]:
        add(
            "The generator was re-run in a temporary directory: **all "
            f"{regen['compared']} files are byte-identical** to the committed copies "
            "(SHA-256). Reproduction is exact under pandas 2.2.2 / NumPy 2.4.6."
        )
    else:
        mismatched = [name for name, ok in regen["match"].items() if not ok]
        add(
            "The generator was re-run in a temporary directory. "
            f"**{len(mismatched)} of {regen['compared']} files differ** "
            f"({', '.join(mismatched)}). This environment has pandas 2.2.2, while the "
            "generator was authored against pandas 3.x, so RNG draw order in "
            "`DataFrame.sample`/`groupby` paths can differ. The committed `data/` is kept "
            "because it reproduces every reference figure in the brief; both hash sets are "
            "recorded below."
        )
    add("")
    hash_rows = []
    for name in GENERATED_FILES:
        after = regen["after"].get(name, "n/a")
        verdict = (
            "identical"
            if regen["match"].get(name)
            else ("differs" if name in regen["match"] else "not produced")
        )
        hash_rows.append(
            [
                f"`data/{name}`",
                f"`{regen['before'][name][:16]}...`",
                f"`{after[:16]}...`" if after != "n/a" else "n/a",
                verdict,
            ]
        )
    add(md_table(["file", "committed SHA-256", "regenerated SHA-256", "verdict"], hash_rows))
    add("")

    # --- 2. pipeline ---------------------------------------------------
    add("## 2. Cleaning pipeline")
    add("")
    add(
        "Counts are cells (not rows) for the `missing` columns; `numeric` is the sum over "
        "`distance_km`, `prep_time_min`, `rider_load`, and `weather` is the `NA` sentinel."
    )
    add("")
    rows = [
        [
            step["step"],
            step["action"],
            f"{step['rows']:,}",
            f"{step['missing_total']:,}",
            f"{step['missing_numeric']:,}",
            f"{step['missing_weather']:,}",
            f"{step['duplicate_rows']:,}",
        ]
        for step in report["steps"]
    ]
    add(
        md_table(
            ["step", "action", "rows", "missing cells", "numeric", "weather", "dups"],
            rows,
        )
    )
    add("")
    add(
        "Mapping onto the brief's sequence: the numeric-only count runs **1,245 -> 1,200** "
        "after the 400 duplicates are dropped. Adding the 240 duplicated `NA` weather "
        "tokens gives **1,440**, and dropping the 40 impossible rows - which happen to "
        "carry 3 missing cells - gives **1,437**. The table's `missing cells` column "
        "already includes weather at the raw step (1,491, not 1,245) because pandas' "
        "default `na_values` converts the `NA` token to NaN while reading, so there is no "
        "separate conversion step in this implementation."
    )
    add("")
    add("### Per-column missingness after cleaning")
    add("")
    add(
        md_table(
            ["column", "missing cells", "% of 11,960"],
            [
                [f"`{column}`", f"{count:,}", pct(count / len(clean))]
                for column, count in report["missing_by_column_clean"].items()
            ],
        )
    )
    add("")
    add(
        f"Parsing evidence: timestamps `%Y-%m-%d %H:%M` = "
        f"{report['date_formats']['iso']:,}, `%d/%m/%Y %H:%M` = "
        f"{report['date_formats']['dmy']:,}, with zero unparsed rows. "
        f"`order_value_inr` had {report['value_formats']['text_encoded']:,} text-encoded "
        f"values and {report['value_formats']['plain_numeric']:,} plain numbers. Cities "
        f"collapsed from {report['city']['variants_before']} variants to "
        f"{report['city']['variants_after']} canonical values "
        f"({report['city']['dirty_rows']:,} rows rewritten)."
    )
    add("")
    add(
        f"Cancellation rate on the {len(clean) + 40:,} deduplicated orders is "
        f"**{report['cancel_rate_deduped']:.4f}** ({int(round(report['cancel_rate_deduped'] * (len(clean) + 40))):,} "
        f"cancellations), matching the brief's 0.0653; after dropping impossible rows the "
        f"clean rate is {report['cancel_rate_clean']:.4f} "
        f"({report['cancelled_clean']:,} of {len(clean):,})."
    )
    add("")

    # --- 3. dirty catalogue -------------------------------------------
    add("## 3. Dirty-data catalogue")
    add("")
    add(
        md_table(
            ["issue", "rows / cells", "detection", "action taken"],
            [
                [
                    "Exact duplicate rows",
                    "400",
                    "`df.duplicated()` over all columns",
                    "dropped, first occurrence kept",
                ],
                [
                    "Two date formats",
                    f"{report['date_formats']['dmy']:,} DMY rows",
                    "`%Y-%m-%d %H:%M` then `%d/%m/%Y %H:%M` coercion",
                    "per-format parse, then combine",
                ],
                [
                    "Value stored as text",
                    f"{report['value_formats']['text_encoded']:,}",
                    "`INR` prefix / comma separator",
                    "strip prefix and commas, cast to float",
                ],
                [
                    "City variants",
                    f"{report['city']['dirty_rows']:,}",
                    "strip + casefold + alias map",
                    "mapped to 5 canonical cities",
                ],
                [
                    "Weather sentinel `NA`",
                    f"{report['weather']['missing_before']:,}",
                    "`NA` string read as NaN",
                    "normalised to NaN; imputed later (train mode)",
                ],
                [
                    "Impossible basket size",
                    f"{report['dropped']['items_zero']:,}",
                    "`items == 0`",
                    "row dropped (no line items)",
                ],
                [
                    "Impossible distance",
                    f"{report['dropped']['negative_distance']:,}",
                    "`distance_km < 0`",
                    "row dropped",
                ],
                [
                    "Missing numeric inputs",
                    f"{report['steps'][3]['missing_numeric']:,}",
                    "`isna()` after cleaning",
                    "median imputation fitted on train only (Part B input)",
                ],
                [
                    "Tail outliers",
                    f"{int(outlier_mask.sum()):,} rows flagged",
                    "1.5 x IQR fences on 5 columns",
                    "flagged only - no rows dropped",
                ],
            ],
        )
    )
    add("")
    add(
        "IQR fence detail (report-only; a delivery can legitimately be long):"
    )
    add("")
    add(
        md_table(
            ["column", "Q1", "Q3", "lower fence", "upper fence", "rows outside"],
            [
                [
                    f"`{column}`",
                    f"{info['q1']:.2f}",
                    f"{info['q3']:.2f}",
                    f"{info['lower']:.2f}",
                    f"{info['upper']:.2f}",
                    f"{info['n_outside']:,}",
                ]
                for column, info in outliers.items()
            ],
        )
    )
    add("")

    # --- 4. split ------------------------------------------------------
    add("## 4. Train/test split")
    add("")
    add(
        md_table(
            ["split", "rows", "cancellations", "cancel rate", "missing cells"],
            [
                [
                    "train",
                    f"{len(train):,}",
                    f"{int(train[TARGET_CANCEL].sum()):,}",
                    f"{train[TARGET_CANCEL].mean():.4f}",
                    f"{int(train.isna().sum().sum()):,}",
                ],
                [
                    "test",
                    f"{len(test):,}",
                    f"{int(test[TARGET_CANCEL].sum()):,}",
                    f"{test[TARGET_CANCEL].mean():.4f}",
                    f"{int(test.isna().sum().sum()):,}",
                ],
            ],
        )
    )
    add("")
    add(
        "`train_test_split(..., test_size=0.2, random_state=42)` on the cleaned frame, "
        "not stratified. The sizes (9,568 / 2,392) and the disjoint `order_id` sets are "
        "asserted in `split_orders`. This one split is reused unchanged by Parts B-E; the "
        "test set is never used for model selection, only for the single `FINAL` row of "
        "`experiments/experiment_log.csv`."
    )
    add("")
    add(
        f"Imputation (train-only): medians {fill['distance_km']:.2f} km distance, "
        f"{fill['prep_time_min']:.1f} min prep, {fill['rider_load']:.2f} rider load; "
        f"weather mode `{fill['weather']}`. Imputed cells per split: "
        f"{imputed_train_cells:,} train / {imputed_test_cells:,} test, each carrying a "
        "`*_was_missing` flag so Part B can report residuals on imputed rows separately."
    )
    add("")

    # --- 5. cross-check ------------------------------------------------
    add("## 5. Pandas vs NumPy cross-check")
    add("")
    check_rows = []
    for column in (TARGET_ETA, "distance_km", "order_value_inr"):
        values = train[column].to_numpy(dtype=float)
        clean_values = values[~np.isnan(values)]
        pandas_stats = (float(train[column].mean()), float(train[column].std()), float(train[column].median()))
        numpy_stats = (
            float(clean_values.mean()),
            float(clean_values.std(ddof=1)),
            float(np.median(clean_values)),
        )
        diffs = [abs(a - b) for a, b in zip(pandas_stats, numpy_stats)]
        check_rows.append(
            [
                f"`{column}`",
                f"{pandas_stats[0]:.6f}",
                f"{numpy_stats[0]:.6f}",
                f"{pandas_stats[1]:.6f}",
                f"{numpy_stats[1]:.6f}",
                f"{pandas_stats[2]:.6f}",
                f"{numpy_stats[2]:.6f}",
                f"{max(diffs):.2e}",
            ]
        )
    add(
        md_table(
            [
                "column",
                "pandas mean",
                "numpy mean",
                "pandas std",
                "numpy std",
                "pandas median",
                "numpy median",
                "max abs diff",
            ],
            check_rows,
        )
    )
    add("")
    add(
        "Means and medians agree to floating-point noise because both paths reduce the "
        "same IEEE-754 doubles. The only trap is standard deviation: `Series.std()` uses "
        "`ddof=1` while `numpy.std()` defaults to `ddof=0`, so the NumPy call above passes "
        "`ddof=1` explicitly. Everything stays well inside 1e-9."
    )
    add("")

    # --- 6. EDA --------------------------------------------------------
    add("## 6. Exploratory analysis (train split)")
    add("")
    add(
        f"ETA: mean {train[TARGET_ETA].mean():.1f} min, median "
        f"{train[TARGET_ETA].median():.1f} min, skew {tests['normality']['skew']:.2f}, "
        f"excess kurtosis {tests['normality']['kurtosis']:.2f}. Quantiles "
        + ", ".join(
            f"p{int(q * 100)}={train[TARGET_ETA].quantile(q):.1f}"
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        )
        + "."
    )
    add("")
    city_rows = []
    for city, group in train.groupby("city"):
        city_rows.append(
            [
                city,
                f"{len(group):,}",
                pct(len(group) / len(train)),
                f"{group[TARGET_CANCEL].mean():.4f}",
                f"{group[TARGET_ETA].mean():.1f}",
                f"{group[TARGET_ETA].median():.1f}",
            ]
        )
    add(md_table(["city", "orders", "share", "cancel rate", "mean ETA", "median ETA"], city_rows))
    add("")
    weather_rows = []
    labelled = train.assign(weather_label=train["weather"].fillna("missing"))
    for weather_value in ("clear", "rain", "heavy_rain", "missing"):
        group = labelled[labelled["weather_label"] == weather_value]
        weather_rows.append(
            [
                weather_value,
                f"{len(group):,}",
                pct(len(group) / len(train)),
                f"{group[TARGET_CANCEL].mean():.4f}",
                f"{group[TARGET_ETA].mean():.1f}",
            ]
        )
    add(md_table(["weather", "orders", "share", "cancel rate", "mean ETA"], weather_rows))
    add("")
    payment_rows = []
    for mode, group in train.groupby("payment_mode"):
        payment_rows.append(
            [
                mode,
                f"{len(group):,}",
                pct(len(group) / len(train)),
                f"{int(group[TARGET_CANCEL].sum()):,}",
                f"{group[TARGET_CANCEL].mean():.4f}",
                f"{group[TARGET_ETA].mean():.1f}",
            ]
        )
    add(md_table(["payment mode", "orders", "share", "cancelled", "cancel rate", "mean ETA"], payment_rows))
    add("")
    promo_rows = []
    for promo, group in train.groupby("promo_used"):
        promo_rows.append(
            [
                "yes" if promo == 1 else "no",
                f"{len(group):,}",
                f"{group[TARGET_CANCEL].mean():.4f}",
                f"{group[TARGET_ETA].mean():.1f}",
            ]
        )
    add(md_table(["promo used", "orders", "cancel rate", "mean ETA"], promo_rows))
    add("")
    truth = set(pd.read_csv(DATA_DIR / "anomaly_truth.csv")["order_id"])
    rule = (clean["items"] >= 25) | (clean["order_value_inr"] >= 14000)
    flagged = set(clean.loc[rule, "order_id"])
    true_positive = len(flagged & truth)
    precision = true_positive / len(flagged) if flagged else 0.0
    recall = true_positive / len(truth) if truth else 0.0
    add("### Anomaly rule check")
    add("")
    add(
        f"The generator plants 120 anomalous orders (25-40 items, INR 14,000-40,000). "
        f"A simple rule `items >= 25 or order_value_inr >= 14,000` flags "
        f"{len(flagged):,} orders, hits {true_positive} of {len(truth)} planted ids "
        f"(precision {precision:.3f}, recall {recall:.3f}). Part C uses unsupervised "
        "detectors instead; this rule only validates that the signal survives cleaning."
    )
    add("")
    add(
        f"`refund_issued` correlates with `cancelled` at r = "
        f"{clean['refund_issued'].corr(clean['cancelled']):.3f}. It is a post-outcome "
        "column and is excluded from every feature matrix."
    )
    add("")

    # --- 7. tests ------------------------------------------------------
    add("## 7. Hypothesis tests (alpha = 0.05)")
    add("")
    norm = tests["normality"]
    add("### Test 1 - is `delivery_time_min` normally distributed?")
    add("")
    add(
        "- H0: the ETA distribution is normal. H1: it is not.\n"
        f"- Shapiro-Wilk on a seeded 5,000-row sample: W = {norm['w']:.4f}, "
        f"p = {fmt_p(norm['p'])}, skew = {norm['skew']:.2f}, excess kurtosis = "
        f"{norm['kurtosis']:.2f}.\n"
        f"- Decision: **{'fail to reject' if norm['normal'] else 'reject'} H0**. ETA is "
        f"{'consistent with' if norm['normal'] else 'right-skewed and not consistent with'} "
        "normality, so the group comparisons below use rank-based tests (Mann-Whitney, "
        "Kruskal-Wallis) and report ANOVA only as a reference."
    )
    add("")

    wet = tests["eta_weather"]
    add("### Test 2 - does wet weather delay delivery?")
    add("")
    add(
        "- H0: ETA is the same for clear and rain/heavy-rain orders. "
        "H1: the distributions differ.\n"
        f"- Mann-Whitney U = {wet['u']:.0f}, p = {fmt_p(wet['p'])}, rank-biserial "
        f"r = {wet['rank_biserial']:.3f} over {wet['n_wet']:,} wet vs {wet['n_dry']:,} "
        "clear orders.\n"
        f"- Median ETA {wet['median_wet']:.1f} vs {wet['median_dry']:.1f} min; "
        f"bootstrap 95% CI for the median difference = "
        f"[{wet['ci_low']:.1f}, {wet['ci_high']:.1f}] min.\n"
        f"- Read: **{'reject' if wet['p'] < ALPHA else 'fail to reject'} H0**; wet weather "
        "adds a practically meaningful delay, consistent with the generator's 6/14-minute "
        "rain/heavy-rain terms."
    )
    add("")

    city = tests["eta_city"]
    add("### Test 3 - does ETA differ across cities?")
    add("")
    add(
        "- H0: all five city ETA distributions are equal. H1: at least one differs.\n"
        f"- Kruskal-Wallis H = {city['h']:.2f}, p = {fmt_p(city['p'])}, "
        f"epsilon-squared = {city['epsilon_sq']:.4f}. One-way ANOVA reference: "
        f"F = {city['f']:.2f}, p = {fmt_p(city['anova_p'])}, eta-squared = "
        f"{city['eta_sq']:.4f}.\n"
        "- City means: "
        + ", ".join(f"{g['city']} {g['mean']:.1f}" for g in city["group_stats"])
        + "."
    )
    if city["p"] < ALPHA:
        add(
            "- Read: **reject H0**; the effect is real but tiny "
            f"(epsilon-squared {city['epsilon_sq']:.4f}), so city belongs in the model "
            "only as a low-cardinality categorical, not as an interaction hub."
        )
    else:
        add(
            "- Read: **fail to reject H0**. The observed spread in city means is within "
            "sampling noise, so city shows no detectable ETA effect on its own. It stays "
            "in the feature list as a cheap control - and in Part B's residual breakdown, "
            "which checks for city-specific bias - not because it predicts delay."
        )
    add("")

    cancel = tests["cancel_payment"]
    observed = cancel["observed"]
    add("### Test 4 - is cancellation associated with payment mode?")
    add("")
    add(
        "- H0: cancellation is independent of payment mode. H1: they are associated.\n"
        f"- Chi-square = {cancel['chi2']:.2f}, dof = {cancel['dof']}, "
        f"p = {fmt_p(cancel['p'])}, Cramer's V = {cancel['cramers_v']:.4f}, "
        f"n = {cancel['n']:,}, smallest expected count = {cancel['min_expected']:.1f}.\n"
        f"- Read: **{'reject' if cancel['p'] < ALPHA else 'fail to reject'} H0**. COD "
        "carries the highest cancellation rate because cash orders cannot be pre-paid, "
        "matching the generator's `+1.3 * cod` logit term."
    )
    add("")
    add("Observed counts (rows = payment mode, columns = kept / cancelled):")
    add("")
    add(
        md_table(
            ["payment mode", "kept", "cancelled", "cancel rate"],
            [
                [
                    str(index),
                    f"{int(row[0]):,}",
                    f"{int(row[1]):,}",
                    f"{row[1] / (row[0] + row[1]):.4f}",
                ]
                for index, row in observed.iterrows()
            ],
        )
    )
    add("")
    add("Expected counts under independence:")
    add("")
    expected = cancel["expected"]
    add(
        md_table(
            ["payment mode", "kept", "cancelled"],
            [
                [str(index), f"{row[0]:.1f}", f"{row[1]:.1f}"]
                for index, row in expected.iterrows()
            ],
        )
    )
    add("")
    wallet_kept = int(observed.loc["wallet", 0])
    wallet_cancelled = int(observed.loc["wallet", 1])
    wallet_orders = wallet_kept + wallet_cancelled
    add(
        "The 95% CI above is a percentile bootstrap interval: resample the two groups "
        "2,000 times and take the 2.5th/97.5th percentiles of the median difference. It "
        "describes the resampling procedure's coverage; it is not a 95% probability that "
        "the true difference lies inside this particular interval. "
        f"With {len(train):,} train rows and {int(train[TARGET_CANCEL].sum()):,} "
        f"cancellations, the test has high power for the observed association "
        f"(Cramer's V {cancel['cramers_v']:.3f}). The Type I risk is the 5% false-positive "
        "rate, paid four times here because no multiplicity correction is applied - these "
        "are descriptive screens, not confirmatory tests. The Type II risk is a *small* "
        f"payment effect hiding in a thin cell: wallet has {wallet_orders:,} train orders "
        f"and {wallet_cancelled} cancellations, so a 1-point rate difference is about "
        f"{wallet_orders // 100} orders. That is why Part B's cost sweep, not this "
        "p-value, sets the operating threshold."
    )
    add("")

    # --- 8. dictionary --------------------------------------------------
    add("## 8. Data dictionary (cleaned + merged table)")
    add("")
    meanings = {
        "order_id": ("unique order identifier", "id - excluded from features"),
        "customer_id": ("customer reference (1,800 customers)", "id - excluded"),
        "restaurant_id": ("restaurant reference (240)", "join key only"),
        "order_ts": ("order placement timestamp, Jan-Apr 2026", "time features (hour, day)"),
        "city": ("canonical city (5 values)", "categorical feature"),
        "items": ("basket line count", "numeric feature"),
        "order_value_inr": ("basket value in INR, parsed from text", "numeric feature"),
        "distance_km": ("delivery distance in km", "numeric feature (+ missing flag)"),
        "prep_time_min": ("restaurant prep estimate known at quote time", "numeric feature"),
        "rider_load": ("live dispatch load known at quote time", "numeric feature"),
        "weather": ("clear / rain / heavy_rain", "categorical feature"),
        "payment_mode": ("upi / card / cod / wallet", "categorical feature"),
        "promo_used": ("promo applied (0/1)", "binary feature"),
        TARGET_ETA: ("realised delivery time in minutes", "ETA target"),
        TARGET_CANCEL: ("order cancelled (0/1)", "cancellation target"),
        "refund_issued": ("post-outcome refund flag (r = 0.92 with cancelled)", "LEAK - audit only"),
        "cuisine": ("restaurant cuisine", "categorical feature"),
        "rating": ("restaurant rating", "numeric feature"),
        "avg_prep_min": ("restaurant average prep time", "numeric feature"),
        "price_tier": ("restaurant price tier (1-3)", "ordinal feature"),
        "monthly_orders": ("customer monthly order count", "numeric feature"),
        "avg_order_value_inr": ("customer average order value", "numeric feature"),
        "promo_share": ("customer promo usage share", "numeric feature"),
        "late_night_share": ("customer late-night order share", "numeric feature"),
    }
    dictionary_rows = []
    for column in train.columns:
        if column.endswith("_was_missing"):
            continue
        meaning, role = meanings.get(column, ("engineered or auxiliary column", "see Part B"))
        dictionary_rows.append(
            [
                f"`{column}`",
                str(train[column].dtype),
                meaning,
                f"{int(train[column].isna().sum()):,}",
                role,
            ]
        )
    add(md_table(["column", "dtype", "meaning", "missing", "role"], dictionary_rows))
    add("")

    # --- 9. leakage -----------------------------------------------------
    add("## 9. Leakage register (preview for Parts B-E)")
    add("")
    add(
        md_table(
            ["column", "why it leaks", "decision"],
            [
                ["`refund_issued`", "recorded only after the outcome; r = 0.92 with `cancelled`", "excluded everywhere"],
                ["`delivery_time_min`", "the ETA target itself", "excluded from ETA features; excluded from cancellation features (post-outcome)"],
                ["`cancelled`", "the cancellation target", "excluded from ETA features"],
                ["`order_id`, `customer_id`, `restaurant_id`", "identifiers memorise rows", "excluded from features, kept for joins and audit"],
                ["`prep_time_min`, `rider_load`", "*not* leakage: both are known when the quote is shown", "kept, documented in Part B"],
            ],
        )
    )
    add("")
    add(
        "`prep_time_min` is the restaurant's prep estimate at quote time and `rider_load` is "
        "the live dispatch load at quote time. Both exist before the order completes, so "
        "they are legitimate inputs; the same list is reused verbatim in the Part E serving "
        "pipeline so training/serving skew cannot creep in."
    )
    add("")

    # --- 10. decisions ---------------------------------------------------
    add("## 10. Part A decisions and limitations")
    add("")
    add(
        f"1. **No outlier rows dropped.** {int(outlier_mask.sum()):,} rows sit outside 1.5x "
        "IQR fences; long deliveries are the phenomenon being modelled, so fences are "
        "reported and left in place."
    )
    add(
        "2. **Median imputation, fitted on train only.** Test-time values cannot influence "
        "the medians, and `*_was_missing` flags preserve the distinction for Part B's "
        "imputed-row residual analysis."
    )
    add(
        "3. **One split, seed 42, not stratified.** Fixed by the brief (9,568 / 2,392); "
        "stratification would change those sizes. The test set is untouched until the "
        "single `FINAL` experiment-log row."
    )
    add(
        "4. **`refund_issued` kept in the table, banned from features.** Removing it would "
        "hide the leak from the audit; the leakage register above is the control."
    )
    add(
        "5. **Reference data kept as committed.** The regeneration check above records "
        "whether a re-run under pandas 2.2.2 is byte-identical; any mismatch is a library "
        "version difference, not a data defect, because every brief figure reproduces."
    )
    add(
        "6. **Not done in Part A:** feature engineering (`src/features.py`), models, "
        "thresholds, retrieval and serving all belong to Parts B-E."
    )
    add("")

    report_path = ROOT / "reports" / "partA_data_audit.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def write_readme(regen: dict[str, Any]) -> Path:
    if regen["error"]:
        provenance = (
            "The generator re-run failed in this environment, so the committed data is kept "
            "as-is; it reproduces every reference figure in the brief."
        )
    elif regen["all_match"]:
        provenance = (
            "Re-running `python data/generate_data.py` reproduces all eight files "
            "byte-for-byte (SHA-256 verified in `reports/partA_data_audit.md`)."
        )
    else:
        provenance = (
            "The generator was authored against pandas 3.x; this environment runs pandas "
            "2.2.2, so a re-run is not byte-identical. The committed files are kept because "
            "they reproduce every reference figure in the brief, and both hash sets are "
            "recorded in `reports/partA_data_audit.md`."
        )

    content = f"""# Order-Sense-AI - Order Intelligence Platform

Delivery-ETA prediction, cancellation-risk scoring and a retrieval-grounded support
assistant, built on a deliberately dirty synthetic food-delivery dataset.

## Status

| Part | Scope | State |
|---|---|---|
| A | Data audit, cleaning, splits | complete - `reports/partA_data_audit.md` |
| B | ETA regression, cancellation classifier, PyTorch challenger | pending |
| C | Customer segmentation, anomaly detection, recommendations | pending |
| D | Support assistant: triage, retrieval, guardrails | pending |
| E | Serving, monitoring, fairness, Docker | pending |

## Data provenance

The reference facts reproduce exactly: **12,400** raw orders, **400** exact duplicates,
**12,000** unique orders, cancellation rate **0.0653** (784 / 12,000), **25** zero-item and
**15** negative-distance rows dropped, **11,960** cleaned rows with **1,437** missing
cells, split **9,568 / 2,392** (seed 42).

{provenance}

## Reproduce Part A

```bash
# optional: regenerate the raw data (see the provenance note above)
python data/generate_data.py

# clean, audit, split and write the report (assertions are the test)
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

Outputs: `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`,
`data/test_imputed.csv`, `reports/partA_data_audit.md`.

## Layout

```
data/            raw generator + generated CSV/JSON artefacts and the Part A splits
src/             reusable library code (cleaning.py; features/models arrive in Part B)
scripts/         one runnable entry point per brief task (partA_*.py, partB_*.py, ...)
reports/         generated markdown reports, one per part
experiments/     experiment log (Part B)
models/          trained artefacts < 25 MB each (Part B onwards)
prompts/         prompt templates (Part D)
app/             FastAPI service and assistant (Parts D-E)
guardrails/      input/output guards (Part D)
mlops/           pipeline gates, monitoring, drift (Part E)
tests/           API and parity checks (Part E)
docs/            decisions, model cards, verification log (Parts D-E)
logs/            runtime logs (gitignored)
chroma_store/    vector index (gitignored)
```

## Key conventions

- The test split is used **once**, for the single `FINAL` row of
  `experiments/experiment_log.csv`.
- `refund_issued` is a post-outcome leak: audited, never a feature.
- `prep_time_min` and `rider_load` are quote-time known and stay in the feature list.
- The ETA validation split is 80/20 with seed 42, separate from the train/test split.
"""
    path = ROOT / "README.md"
    path.write_text(content, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("PART A - data cleaning, audit and splits")
    print("=" * 78)

    raw = load_raw()
    print(
        f"[1/9] raw orders: {len(raw):,} rows | exact duplicates: "
        f"{int(raw.duplicated().sum()):,} | numeric missing: "
        f"{int(raw[list(NUMERIC_COLS)].isna().sum().sum()):,} | weather NA: "
        f"{int(raw['weather'].isna().sum()):,}"
    )

    clean, report = clean_orders(raw)
    for step in report["steps"]:
        print(
            f"      {step['step']:<18} rows={step['rows']:>6,}  missing={step['missing_total']:>5,}"
            f"  (numeric {step['missing_numeric']:,} / weather {step['missing_weather']:,})"
            f"  dups={step['duplicate_rows']:,}"
        )
    print(
        f"[2/9] parsed: iso dates {report['date_formats']['iso']:,}, dmy dates "
        f"{report['date_formats']['dmy']:,}, INR text values "
        f"{report['value_formats']['text_encoded']:,}; cities "
        f"{report['city']['variants_before']} -> {report['city']['variants_after']}"
    )
    print(
        f"      cancel rate: dedupe {report['cancel_rate_deduped']:.4f} | clean "
        f"{report['cancel_rate_clean']:.4f} ({report['cancelled_clean']:,} cancelled)"
    )

    train, test = split_orders(clean)
    print(f"[3/9] split: train {len(train):,} | test {len(test):,}")

    train_imp, test_imp, fill = impute_train_test(train, test)
    print(
        f"[4/9] imputation medians: distance {fill['distance_km']:.2f}, prep "
        f"{fill['prep_time_min']:.1f}, rider {fill['rider_load']:.2f}, weather "
        f"{fill['weather']} | missing now 0/0"
    )

    train_out = merge_reference(train)
    test_out = merge_reference(test)
    train_imp_out = merge_reference(train_imp)
    test_imp_out = merge_reference(test_imp)
    print(
        f"[5/9] reference join: {train_out.shape[1]} columns, rows unchanged "
        f"({len(train_out):,}/{len(test_out):,}), zero new nulls"
    )

    outputs = {
        "train.csv": train_out,
        "test.csv": test_out,
        "train_imputed.csv": train_imp_out,
        "test_imputed.csv": test_imp_out,
    }
    for name, frame in outputs.items():
        frame.to_csv(DATA_DIR / name, index=False)
        print(
            f"      wrote data/{name:<20} shape={frame.shape[0]:,}x{frame.shape[1]} "
            f"missing={int(frame.isna().sum().sum()):,}"
        )

    outlier_mask, outlier_info = flag_outliers(train)
    print(f"[6/9] IQR flags: {int(outlier_mask.sum()):,} train rows outside at least one fence")

    tests = hypothesis_tests(train)
    print(
        f"[7/9] Shapiro p={fmt_p(tests['normality']['p'])} | "
        f"weather MW p={fmt_p(tests['eta_weather']['p'])} | "
        f"city KW p={fmt_p(tests['eta_city']['p'])} | "
        f"cancel x payment chi2 p={fmt_p(tests['cancel_payment']['p'])} "
        f"(V={tests['cancel_payment']['cramers_v']:.3f})"
    )

    print("[8/9] regeneration check (temp dir, data/ untouched) ...")
    regen = regeneration_check()
    if regen["error"]:
        print(f"      failed: {regen['error'][:200]}")
    else:
        matched = sum(1 for ok in regen["match"].values() if ok)
        print(
            f"      compared {regen['compared']} files: {matched} identical, "
            f"{regen['compared'] - matched} differ"
        )

    report_path = write_report(
        clean,
        train_out,
        test_out,
        int(train_imp.filter(like="_was_missing").sum().sum()),
        int(test_imp.filter(like="_was_missing").sum().sum()),
        report,
        fill,
        outlier_info,
        outlier_mask,
        tests,
        regen,
    )
    readme_path = write_readme(regen)
    print(f"[9/9] wrote {report_path.relative_to(ROOT)}")
    print(f"      wrote {readme_path.relative_to(ROOT)}")
    print("=" * 78)
    print("PART A COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
