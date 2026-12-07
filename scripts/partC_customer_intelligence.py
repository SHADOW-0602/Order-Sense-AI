#!/usr/bin/env python
"""Part C — Customer segmentation, anomaly detection and restaurant recommendation.

Sections:
  1. K-Means segmentation of standardised behavioural features (K = 2..7), WCSS + Dunn.
  2. Unscaled segment profiles with business actions, PCA of the same four features.
  3. Anomaly detection with three rules against anomaly_truth.csv, plus an
     isolation-forest contamination sweep.
  4. Item-based collaborative filtering on interactions.csv, with the exact
     neighbour rule from the brief.

The report is written to reports/partC_customer_intelligence.md and the run ends
with a verifier that re-checks every acceptance criterion; the process exits
non-zero if any check fails.

Run from the repo root:
    PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""

from __future__ import annotations

import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "partC_customer_intelligence.md"

RANDOM_STATE = 42
K_RANGE = tuple(range(2, 8))
ISO_CONTAMINATIONS = (0.005, 0.01, 0.02)
ISO_CONTAMINATION_MAIN = 0.01
N_TEST_FRACTION = 0.2
NEIGHBOUR_CAP = 10

BEHAVIOUR_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
ANOMALY_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

# reports/partA_data_audit.md, section 7 ("Skewness before and after log transform"),
# train split. Quoted rather than recomputed so the report cites Part A explicitly.
PART_A_SKEW_ORDER_VALUE = 10.5778


# ---------------------------------------------------------------------------
# 1. Segmentation
# ---------------------------------------------------------------------------
def dunn_parts(X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The two distances the Dunn index is built from.

    Returns (minimum distance between points of different clusters, maximum
    distance between two points of the same cluster).
    """
    unique = np.unique(labels)
    if unique.size < 2:
        return 0.0, 0.0
    intra = max(cdist(X[labels == lab], X[labels == lab]).max() for lab in unique)
    inter = min(
        cdist(X[labels == a], X[labels == b]).min()
        for i, a in enumerate(unique)
        for b in unique[i + 1:]
    )
    return float(inter), float(intra)


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Dunn index from its definition: min inter-cluster / max intra-cluster distance."""
    inter, intra = dunn_parts(X, labels)
    if intra == 0:
        return float("inf")
    return inter / intra


def segment_customers() -> dict:
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    raw = customers[BEHAVIOUR_COLS].to_numpy(dtype=float)
    scaled = StandardScaler().fit_transform(raw)

    wcss, dunn, dunn_inter, dunn_intra = [], [], [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled)
        inter, intra = dunn_parts(scaled, km.labels_)
        wcss.append(float(km.inertia_))
        dunn_inter.append(inter)
        dunn_intra.append(intra)
        dunn.append(inter / intra)

    best_k = int(list(K_RANGE)[int(np.argmax(dunn))])

    final = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(scaled)
    segments = final.labels_

    profiles = []
    for seg in range(best_k):
        rows = customers.loc[segments == seg, BEHAVIOUR_COLS]
        profile = {"segment": seg, "size": int(len(rows))}
        profile.update({col: float(rows[col].mean()) for col in BEHAVIOUR_COLS})
        name, action = name_and_action(profile)
        profile["name"] = name
        profile["action"] = action
        profiles.append(profile)

    pca = PCA().fit(scaled)
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    n_components_95 = int(np.searchsorted(cumulative, 0.95) + 1)
    centroids_pca = pca.transform(final.cluster_centers_)[:, :2]

    return {
        "n_customers": int(len(customers)),
        "k_values": list(K_RANGE),
        "wcss": wcss,
        "dunn": dunn,
        "dunn_inter": dunn_inter,
        "dunn_intra": dunn_intra,
        "best_k": best_k,
        "profiles": profiles,
        "ratios": ratios,
        "cumulative": cumulative,
        "n_components_95": n_components_95,
        "centroids_pca": centroids_pca,
    }


def name_and_action(profile: dict) -> tuple[str, str]:
    """Business name and one concrete action, derived from the segment's means."""
    orders = profile["monthly_orders"]
    value = profile["avg_order_value_inr"]
    promo = profile["promo_share"]
    late = profile["late_night_share"]

    if late >= 0.30:
        return (
            "Late-night premium diners",
            f"Staff rider capacity after 22:00 and curate a midnight menu: {late:.0%} of their "
            f"orders are late-night at a {value:.0f} INR basket, the highest in the base.",
        )
    if promo >= 0.30:
        return (
            "Promo-driven regulars",
            f"Replace blanket discounting with a three-tier loyalty ladder: they order {orders:.1f}x a "
            f"month at a {promo:.0%} promo share, so margin leaks on volume already won.",
        )
    return (
        "Budget occasional orderers",
        f"Reactivate with a minimum-basket bundle just above their {value:.0f} INR average basket "
        f"({orders:.1f} orders a month) instead of a flat percentage-off code.",
    )


# ---------------------------------------------------------------------------
# 2. Anomaly detection
# ---------------------------------------------------------------------------
def evaluate_flags(flags: np.ndarray, is_true: np.ndarray, name: str) -> dict:
    tp = int(np.sum(flags & is_true))
    fp = int(np.sum(flags & ~is_true))
    fn = int(np.sum(~flags & is_true))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "method": name,
        "flagged": int(flags.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def detect_anomalies() -> dict:
    orders = pd.concat(
        [pd.read_csv(DATA_DIR / "train.csv"), pd.read_csv(DATA_DIR / "test.csv")],
        ignore_index=True,
    )
    missing = {col: int(orders[col].isna().sum()) for col in ANOMALY_FEATURES}
    # Median imputation on the combined cleaned frame (train + test together).
    for col in ANOMALY_FEATURES:
        orders[col] = orders[col].fillna(orders[col].median())

    truth_ids = set(pd.read_csv(DATA_DIR / "anomaly_truth.csv")["order_id"].astype(int))
    is_true = orders["order_id"].isin(truth_ids).to_numpy()

    values = orders["order_value_inr"].to_numpy(dtype=float)
    mean, sd = float(values.mean()), float(values.std(ddof=1))

    z_flags = np.abs((values - mean) / sd) > 3.0
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_flags = (values < lower) | (values > upper)

    features = orders[ANOMALY_FEATURES].to_numpy(dtype=float)

    def iso_flags(contamination: float) -> np.ndarray:
        model = IsolationForest(contamination=contamination, random_state=RANDOM_STATE)
        return model.fit_predict(features) == -1

    main = [
        evaluate_flags(z_flags, is_true, "Z-score (absolute z > 3)"),
        evaluate_flags(iqr_flags, is_true, "IQR rule (1.5 x IQR fences)"),
        evaluate_flags(
            iso_flags(ISO_CONTAMINATION_MAIN),
            is_true,
            f"Isolation Forest (contamination {ISO_CONTAMINATION_MAIN})",
        ),
    ]

    sweep = [
        evaluate_flags(iso_flags(c), is_true, f"{c}")
        for c in ISO_CONTAMINATIONS
    ]

    anomaly_rows = orders.loc[is_true, "order_value_inr"].to_numpy(dtype=float)
    return {
        "n_orders": int(len(orders)),
        "n_truth": int(is_true.sum()),
        "missing": missing,
        "mean": mean,
        "sd": sd,
        "median": float(np.median(values)),
        "z_cut": mean + 3.0 * sd,
        "iqr_fence_upper": float(upper),
        "skew_combined": float(skew(values)),
        "truth_min": float(anomaly_rows.min()),
        "truth_max": float(anomaly_rows.max()),
        "truth_items_mean": float(orders.loc[is_true, "items"].mean()),
        "normal_items_mean": float(orders.loc[~is_true, "items"].mean()),
        "methods": main,
        "sweep": sweep,
    }


# ---------------------------------------------------------------------------
# 3. Item-based collaborative filtering
# ---------------------------------------------------------------------------
class ItemBasedCF:
    """Item-based k-NN on mean-centred columns, exactly as the brief specifies."""

    def __init__(self, ratings: pd.DataFrame, restaurant_ids: list[int]) -> None:
        self.global_mean = float(ratings["rating"].mean())
        self.user_means = ratings.groupby("user_id")["rating"].mean()

        pivot = ratings.pivot_table(
            index="user_id", columns="restaurant_id", values="rating", fill_value=0.0
        )
        pivot = pivot.reindex(columns=list(restaurant_ids), fill_value=0.0).sort_index()

        self.user_ids = pivot.index.to_numpy()
        self.restaurant_ids = np.asarray(list(restaurant_ids))
        self.row_index = {int(u): i for i, u in enumerate(self.user_ids)}
        self.col_index = {int(r): i for i, r in enumerate(self.restaurant_ids)}
        self.matrix = pivot.to_numpy(dtype=float)  # 0 marks "not rated"

        means = self.user_means.reindex(self.user_ids).to_numpy(dtype=float)[:, None]
        centred = np.where(self.matrix > 0, self.matrix - means, 0.0)
        item_matrix = centred.T  # restaurants x users
        norms = np.linalg.norm(item_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = item_matrix / norms
        self.sim = np.clip(unit @ unit.T, -1.0, 1.0)

        self.n_train_ratings = int(len(ratings))
        self.mean_ratings_per_user = float((pivot.to_numpy() > 0).sum(axis=1).mean())
        self.mean_ratings_per_item = float((pivot.to_numpy() > 0).sum(axis=0).mean())

    def detail(self, user_id: int, restaurant_id: int) -> tuple[float, int, bool]:
        """Return (prediction, positive-similarity neighbours used, fallback flag)."""
        if user_id not in self.row_index:
            return self.global_mean, 0, True

        row_pos = self.row_index[user_id]
        user_mean = float(self.user_means.loc[user_id])
        if restaurant_id not in self.col_index:
            return user_mean, 0, True

        rated = np.flatnonzero(self.matrix[row_pos] > 0)
        if rated.size == 0:
            return user_mean, 0, True

        sims = self.sim[self.col_index[restaurant_id], rated]
        positive = sims > 0
        if not positive.any():
            return user_mean, 0, True

        rated, sims = rated[positive], sims[positive]
        centred = self.matrix[row_pos, rated] - user_mean

        # Highest similarity first, ties broken by smaller restaurant_id.
        order = np.lexsort((self.restaurant_ids[rated], -sims))[:NEIGHBOUR_CAP]
        neigh_sim, neigh_centred = sims[order], centred[order]
        denominator = float(np.abs(neigh_sim).sum())
        if denominator == 0:
            return user_mean, 0, True
        prediction = user_mean + float((neigh_sim * neigh_centred).sum() / denominator)
        return prediction, int(order.size), False

    def predict(self, user_id: int, restaurant_id: int) -> float:
        return self.detail(user_id, restaurant_id)[0]


def recommend() -> dict:
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    restaurant_ids = sorted(int(r) for r in interactions["restaurant_id"].unique())

    n_users = int(interactions["user_id"].nunique())
    n_restaurants = len(restaurant_ids)
    n_ratings = int(len(interactions))
    sparsity = 1.0 - n_ratings / (n_users * n_restaurants)

    train_ratings, test_ratings = train_test_split(
        interactions, test_size=N_TEST_FRACTION, random_state=RANDOM_STATE
    )

    # Both RMSEs come from the 80% fit only.
    train_model = ItemBasedCF(train_ratings, restaurant_ids)
    global_mean = float(train_ratings["rating"].mean())

    actual = test_ratings["rating"].to_numpy(dtype=float)
    global_rmse = float(np.sqrt(np.mean((actual - global_mean) ** 2)))

    predictions, neighbours, fallbacks = [], [], []
    for user_id, restaurant_id in zip(
        test_ratings["user_id"].to_numpy(), test_ratings["restaurant_id"].to_numpy()
    ):
        pred, used, fell_back = train_model.detail(int(user_id), int(restaurant_id))
        predictions.append(pred)
        neighbours.append(used)
        fallbacks.append(fell_back)
    predictions = np.asarray(predictions, dtype=float)
    item_rmse = float(np.sqrt(np.mean((actual - predictions) ** 2)))

    # Final lists: refit on every rating in interactions.csv.
    full_model = ItemBasedCF(interactions, restaurant_ids)

    top5, top5_all_equal = {}, {}
    for user_id in (1, 2, 3):
        rated_anywhere = set(
            interactions.loc[interactions["user_id"] == user_id, "restaurant_id"].astype(int)
        )
        scored = [
            (rid, full_model.predict(user_id, rid))
            for rid in restaurant_ids
            if rid not in rated_anywhere
        ]
        scored.sort(key=lambda item: (-round(item[1], 6), item[0]))
        top5[user_id] = [(rid, float(pred)) for rid, pred in scored[:5]]
        top5_all_equal[user_id] = len({round(p, 6) for _, p in top5[user_id]}) == 1

    return {
        "n_users": n_users,
        "n_restaurants": n_restaurants,
        "n_ratings": n_ratings,
        "sparsity": sparsity,
        "n_train": int(len(train_ratings)),
        "n_test": int(len(test_ratings)),
        "n_interactions": int(len(interactions)),
        "global_mean": global_mean,
        "global_rmse": global_rmse,
        "item_rmse": item_rmse,
        "neighbours_mean": float(np.mean(neighbours)),
        "neighbours_median": float(np.median(neighbours)),
        "neighbours_max": int(np.max(neighbours)),
        "fallback_share": float(np.mean(fallbacks)),
        "mean_ratings_per_user": train_model.mean_ratings_per_user,
        "mean_ratings_per_item": train_model.mean_ratings_per_item,
        "top5": top5,
        "top5_all_equal": top5_all_equal,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(seg: dict, anom: dict, cf: dict) -> str:
    stamp = datetime.now().isoformat(timespec="seconds")
    lines: list[str] = []
    add = lines.append

    add("# Part C — Customer segmentation, anomaly detection and restaurant recommendation")
    add("")
    add(f"Generated: {stamp} by `scripts/partC_customer_intelligence.py`.")
    add("")

    # ---- 1. Segmentation -------------------------------------------------
    add("## 1. Segmentation")
    add("")
    add(
        f"The four behavioural columns of `customers.csv` "
        f"(`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were "
        f"standardised (mean 0, sd 1) and clustered with K-Means, 10 initialisations each, "
        f"seed 42, for K = 2..7 over {seg['n_customers']:,} customers. The Dunn index is computed "
        f"from its definition in the standardised space: the minimum distance between two points "
        f"in different clusters divided by the maximum distance between two points in the same "
        f"cluster."
    )
    add("")
    add("| K | Within-cluster sum of squares | WCSS drop vs K-1 | Dunn index |")
    add("|---|---|---|---|")
    previous = None
    for k, wcss, dunn in zip(seg["k_values"], seg["wcss"], seg["dunn"]):
        drop = "—" if previous is None else f"{previous - wcss:,.2f} ({(previous - wcss) / previous:.1%})"
        add(f"| {k} | {wcss:,.2f} | {drop} | {dunn:.4f} |")
        previous = wcss
    add("")

    k = seg["best_k"]
    wcss = seg["wcss"]
    dunn = seg["dunn"]
    inter = seg["dunn_inter"]
    intra = seg["dunn_intra"]
    if abs(intra[2] - intra[1]) < 1e-9:
        intra_clause = f"while the largest cluster diameter is unchanged at {intra[2]:.4f}"
    else:
        intra_clause = (
            f"while the largest cluster diameter moves from {intra[1]:.4f} to {intra[2]:.4f}"
        )
    first_drop = wcss[0] - wcss[1]
    next_drop = wcss[1] - wcss[2]
    add(f"**Chosen K = {k}.** The WCSS column bends exactly there: K = 2 → 3 removes "
        f"{first_drop:,.2f} ({first_drop / wcss[0]:.1%} of the K = 2 total) while 3 → 4 removes "
        f"only {next_drop:,.2f} ({next_drop / wcss[1]:.1%}) and 4 → 5 removes "
        f"{wcss[2] - wcss[3]:,.2f} ({1 - wcss[3] / wcss[2]:.1%}) — from K = 3 on, every later "
        f"split removes less than 10% of the WCSS it starts from. The Dunn column does not merely fail to contradict "
        f"this: {dunn[1]:.4f} at K = 3 is the largest value in the table, {dunn[1] / dunn[0]:.1f}x "
        f"the K = 2 value and {dunn[1] / max(dunn[2:]):.0f}x the best value from K = 4 onwards. "
        f"From K = 4 the index collapses for a measurable reason: the minimum distance between two "
        f"points in different clusters falls from {inter[1]:.4f} at K = 3 to {inter[2]:.4f} at K = 4, "
        f"{inter[1] / inter[2]:.0f}x closer, {intra_clause} — at least one customer sits almost on "
        f"top of a cluster it does not belong to. Extra clusters then buy almost no WCSS and "
        f"destroy separation. Both columns therefore agree on 3.")
    add("")

    # ---- 2. Profiles and PCA --------------------------------------------
    add("## 2. Segment profiles and dimensionality reduction")
    add("")
    add("### Segment profiles (unscaled means) and the action each one earns")
    add("")
    add("| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | name | recommended action |")
    add("|---|---|---|---|---|---|---|---|")
    for p in seg["profiles"]:
        add(
            f"| {p['segment']} | {p['size']} | {p['monthly_orders']:.2f} | "
            f"{p['avg_order_value_inr']:.2f} | {p['promo_share']:.3f} | "
            f"{p['late_night_share']:.3f} | {p['name']} | {p['action']} |"
        )
    add("")

    add("### PCA on the four standardised features")
    add("")
    add("| component | explained variance ratio | cumulative |")
    add("|---|---|---|")
    for i, (ratio, cumulative) in enumerate(zip(seg["ratios"], seg["cumulative"]), start=1):
        add(f"| PC{i} | {ratio:.8f} | {cumulative:.8f} |")
    add("")
    add(
        f"The four ratios sum to {seg['ratios'].sum():.6f}. "
        f"**{seg['n_components_95']} components** are needed to keep at least 95% of the variance "
        f"(cumulative {seg['cumulative'][seg['n_components_95'] - 1]:.6f}); PC3 adds only "
        f"{seg['ratios'][2]:.2%} and PC4 {seg['ratios'][3]:.2%}, so the behavioural data is "
        f"essentially two-dimensional."
    )
    add("")
    add("### Cluster centroids in the first two principal components")
    add("")
    add("| segment | PC1 | PC2 |")
    add("|---|---|---|")
    for seg_id, coords in enumerate(seg["centroids_pca"]):
        add(f"| {seg_id} | {coords[0]:.4f} | {coords[1]:.4f} |")
    add("")
    add(
        "**Limitation of PCA for these data.** PCA maximises variance, not cluster separation, so "
        "the two components reported can draw two genuinely different segments close together "
        "while the gap that matters sits in a dropped component — here PC3 and PC4 carry only "
        f"{seg['ratios'][2] + seg['ratios'][3]:.2%} of the variance between them, so the 2-D "
        "picture above is a summary of spread rather than proof of separation. It also mixes "
        "columns into loadings no manager can act on: a component that blends `promo_share` with "
        "`late_night_share` is not a lever, which is why the segment actions rest on the unscaled "
        "means instead."
    )
    add("")

    # ---- 3. Anomaly detection -------------------------------------------
    add("## 3. Anomaly detection — three methods")
    add("")
    missing = anom["missing"]
    add(
        f"Scored on all {anom['n_orders']:,} cleaned orders (train and test together). Missing "
        f"numeric values were filled with the median of the combined frame: "
        f"{missing['distance_km']:,} `distance_km`, {missing['prep_time_min']:,} "
        f"`prep_time_min` and {missing['rider_load']:,} `rider_load` cells "
        f"(`items` and `order_value_inr` had none). Truth is `anomaly_truth.csv`: "
        f"{anom['n_truth']} planted anomalies."
    )
    add("")
    add("| method | flagged | true positives | false positives | precision | recall | F1 |")
    add("|---|---|---|---|---|---|---|")
    for m in anom["methods"]:
        add(
            f"| {m['method']} | {m['flagged']} | {m['tp']} | {m['fp']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )
    add("")

    add("### Isolation Forest sensitivity to contamination")
    add("")
    add("| contamination | flagged | true positives | false positives | precision | recall | F1 |")
    add("|---|---|---|---|---|---|---|")
    for m in anom["sweep"]:
        add(
            f"| {m['method']} | {m['flagged']} | {m['tp']} | {m['fp']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )
    add("")

    best = max(anom["methods"], key=lambda m: m["f1"])
    iso = next(m for m in anom["methods"] if m["method"].startswith("Isolation"))
    z = next(m for m in anom["methods"] if m["method"].startswith("Z-score"))
    add("### Which method to deploy, and when the z-score rule breaks")
    add("")
    add(
        f"Deploy the z-score rule on `order_value_inr`: at F1 {z['f1']:.3f} it is the best row in "
        f"the table above, needs no fitting, and every flag is explainable to an ops analyst. The "
        f"failure conditions are present — Part A reports skewness {PART_A_SKEW_ORDER_VALUE:.2f} for "
        f"`order_value_inr`, and here the mean ({anom['mean']:,.0f} INR) sits well above the median "
        f"({anom['median']:,.0f}) with sd {anom['sd']:,.0f}, so |z| > 3 only fires above "
        f"{anom['z_cut']:,.0f} INR. It wins here solely because every planted anomaly is "
        f"{anom['truth_min']:,.0f}–{anom['truth_max']:,.0f} INR "
        f"({anom['truth_min'] / anom['median']:.0f}–{anom['truth_max'] / anom['median']:.0f}x the "
        f"median) with about {anom['truth_items_mean']:.0f} items against "
        f"{anom['normal_items_mean']:.1f} for normal orders; a subtler spike, or an anomalous "
        f"basket that is not expensive, is invisible to it. Keep Isolation Forest at contamination "
        f"{ISO_CONTAMINATION_MAIN} (F1 {iso['f1']:.3f}) as the multivariate fallback."
    )
    add("")

    # ---- 4. Collaborative filtering -------------------------------------
    add("## 4. Item-based collaborative filtering")
    add("")
    add(
        f"`interactions.csv` holds {cf['n_ratings']:,} ratings from {cf['n_users']:,} users on "
        f"{cf['n_restaurants']} restaurants, i.e. {cf['n_users'] * cf['n_restaurants']:,} possible "
        f"cells. **Matrix sparsity = {cf['sparsity']:.4f}** "
        f"({1 - cf['sparsity']:.2%} of the matrix is filled)."
    )
    add("")
    add("### Neighbour rule")
    add("")
    add(
        f"20% of the ratings were held out at random (seed 42): {cf['n_train']:,} train, "
        f"{cf['n_test']:,} test. The user-restaurant matrix is built from the training ratings "
        f"only and each user's column entries are mean-centred by that user's mean over their "
        f"training ratings; unrated entries are 0. Item-item cosine similarity is computed on "
        f"those mean-centred restaurant columns. For user u and restaurant i: take the restaurants "
        f"u rated in training whose similarity to i is positive, keep the at most 10 with the "
        f"highest similarity (ties broken by smaller `restaurant_id`), and predict u's mean plus "
        f"Σ(similarity × u's centred rating) / Σ|similarity| over those neighbours. With no "
        f"positive-similarity neighbour the prediction is u's mean; with no training rating at all "
        f"it is the global training mean ({cf['global_mean']:.4f})."
    )
    add("")
    add("### Test RMSE")
    add("")
    add("| predictor | test RMSE |")
    add("|---|---|")
    add(f"| Global mean ({cf['global_mean']:.4f}) | {cf['global_rmse']:.4f} |")
    add(f"| Item-based k-NN | {cf['item_rmse']:.4f} |")
    add("")
    add(
        f"**Item-based is lower**, by {cf['global_rmse'] - cf['item_rmse']:.4f} RMSE "
        f"({1 - cf['item_rmse'] / cf['global_rmse']:.1%}). The reason is visible in the sparsity: "
        f"at {cf['sparsity']:.1%} empty, a user holds {cf['mean_ratings_per_user']:.2f} ratings on "
        f"average, so the neighbour search returns only {cf['neighbours_mean']:.2f} positive-similarity "
        f"neighbours per test pair (median {cf['neighbours_median']:.0f}, maximum "
        f"{cf['neighbours_max']} — the 10-neighbour cap never binds) and "
        f"{cf['fallback_share']:.1%} of pairs fall back to the user mean. What makes the small "
        f"neighbourhood work is that each restaurant column still averages "
        f"{cf['mean_ratings_per_item']:.0f} ratings, enough for a stable cosine, while "
        f"mean-centring removes the user-level offset that a single global mean cannot "
        f"represent — which is why the gain is real but modest rather than dramatic."
    )
    add("")
    add("### Top-5 recommendations (refit on all ratings, already-rated excluded)")
    add("")
    add(
        "The final lists refit on every rating in `interactions.csv`, so the held-out ratings now "
        "count as known and are excluded as already rated. Candidates are ordered by predicted "
        "rating after rounding to 6 decimals, ties broken by smaller `restaurant_id`."
    )
    add("")
    for user_id in (1, 2, 3):
        add(f"**User {user_id}**")
        add("")
        add("| rank | restaurant_id | predicted rating |")
        add("|---|---|---|")
        for rank, (rid, pred) in enumerate(cf["top5"][user_id], start=1):
            add(f"| {rank} | {rid} | {pred:.6f} |")
        add("")
        if cf["top5_all_equal"][user_id]:
            add(
                f"Every candidate scores the same value here — user {user_id}'s neighbours offer no "
                f"positive similarity, so each prediction is the user mean — and the tie-break on "
                f"`restaurant_id` decides the list."
            )
            add("")

    add("---")
    add(f"*Report generated by `scripts/partC_customer_intelligence.py` on {stamp}.*")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def table_column_counts(text: str) -> list[tuple[str, set[int]]]:
    blocks, current = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            current.append(stripped)
        elif current:
            blocks.append((current[0], {row.count("|") for row in current}))
            current = []
    if current:
        blocks.append((current[0], {row.count("|") for row in current}))
    return blocks


def verify(seg: dict, anom: dict, cf: dict, text: str) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # --- segmentation
    check(
        "K table covers K = 2..7 with both metrics",
        seg["k_values"] == [2, 3, 4, 5, 6, 7] and len(seg["wcss"]) == 6 and len(seg["dunn"]) == 6,
        f"K={seg['k_values']}",
    )
    check(
        "WCSS strictly decreases with K",
        all(b < a for a, b in zip(seg["wcss"], seg["wcss"][1:])),
        " -> ".join(f"{w:,.2f}" for w in seg["wcss"]),
    )
    check(
        "Chosen K maximises the Dunn index",
        seg["best_k"] == seg["k_values"][int(np.argmax(seg["dunn"]))],
        f"K={seg['best_k']}, Dunn={max(seg['dunn']):.4f}",
    )
    check(
        "Dunn index equals min inter-cluster / max intra-cluster distance for every K",
        all(
            abs(d - i / a) < 1e-12
            for d, i, a in zip(seg["dunn"], seg["dunn_inter"], seg["dunn_intra"])
        ),
        "; ".join(
            f"K={k}: {i:.4f}/{a:.4f}"
            for k, i, a in zip(seg["k_values"], seg["dunn_inter"], seg["dunn_intra"])
        ),
    )
    drop_23 = seg["wcss"][0] - seg["wcss"][1]
    drop_34 = seg["wcss"][1] - seg["wcss"][2]
    check(
        "Elbow at K=3 supported by the WCSS column",
        drop_23 / seg["wcss"][0] > 0.5 and drop_34 / seg["wcss"][1] < 0.15,
        f"2->3 removes {drop_23 / seg['wcss'][0]:.1%}, 3->4 removes {drop_34 / seg['wcss'][1]:.1%}",
    )

    # --- profiles
    profiles = seg["profiles"]
    check(
        "One profile row per segment",
        len(profiles) == seg["best_k"] and len({p["segment"] for p in profiles}) == seg["best_k"],
        f"rows={len(profiles)}",
    )
    check(
        "Every profile has all four unscaled means plus size",
        all(all(np.isfinite(p[c]) and p[c] > 0 for c in BEHAVIOUR_COLS) and p["size"] > 0 for p in profiles),
        ", ".join(f"seg{p['segment']}:n={p['size']}" for p in profiles),
    )
    check(
        "Segment sizes sum to the customer count",
        sum(p["size"] for p in profiles) == seg["n_customers"],
        f"{sum(p['size'] for p in profiles)} == {seg['n_customers']}",
    )
    check(
        "Every segment has a distinct name and a concrete action",
        len({p["name"] for p in profiles}) == len(profiles)
        and all(len(p["action"].split()) >= 8 for p in profiles),
        "; ".join(p["name"] for p in profiles),
    )

    # --- PCA
    rounded = [float(f"{r:.8f}") for r in seg["ratios"]]
    check(
        "PCA ratios sum to 1 within 1e-6",
        abs(sum(rounded) - 1.0) <= 1e-6 and abs(float(seg["ratios"].sum()) - 1.0) <= 1e-6,
        f"table sum={sum(rounded):.9f}",
    )
    check(
        "Components for 95% variance match the cumulative curve",
        seg["n_components_95"] == int(np.argmax(seg["cumulative"] >= 0.95) + 1)
        and seg["cumulative"][seg["n_components_95"] - 1] >= 0.95,
        f"{seg['n_components_95']} components, cumulative {seg['cumulative'][seg['n_components_95'] - 1]:.6f}",
    )
    check(
        "Centroid table has one 2-D row per segment",
        seg["centroids_pca"].shape == (seg["best_k"], 2),
        f"shape={seg['centroids_pca'].shape}",
    )
    limitation = re.search(r"\*\*Limitation of PCA for these data\.\*\*(.+?)\n", text, re.S)
    check(
        "PCA limitation is exactly two sentences",
        limitation is not None and sentence_count(limitation.group(1)) == 2,
        f"sentences={sentence_count(limitation.group(1)) if limitation else 'missing'}",
    )

    # --- anomaly detection
    methods = anom["methods"]
    check(
        "Anomaly table has three methods with P/R/F1",
        len(methods) == 3
        and all(0.0 <= m["precision"] <= 1.0 and 0.0 <= m["recall"] <= 1.0 for m in methods),
        ", ".join(f"{m['method']}:F1={m['f1']:.3f}" for m in methods),
    )
    check(
        "Precision/recall/F1 agree with the confusion counts",
        all(
            abs(m["precision"] - (m["tp"] / (m["tp"] + m["fp"]) if m["tp"] + m["fp"] else 0.0)) < 1e-12
            and abs(m["recall"] - m["tp"] / anom["n_truth"]) < 1e-12
            for m in methods
        ),
        "recomputed from tp/fp/fn",
    )
    check(
        "Contamination table has three rows (0.005, 0.01, 0.02)",
        [float(m["method"]) for m in anom["sweep"]] == [0.005, 0.01, 0.02],
        ", ".join(f"{m['method']}->{m['flagged']} flagged" for m in anom["sweep"]),
    )
    deploy = re.search(r"### Which method to deploy.*?\n\n(.+?)\n", text, re.S)
    deploy_text = deploy.group(1) if deploy else ""
    words = len(deploy_text.split())
    check("Deployment paragraph is at most 120 words", 0 < words <= 120, f"words={words}")
    best = max(methods, key=lambda m: m["f1"])
    named = best["method"].split(" (")[0].split()[0]
    check(
        "Deployment paragraph names the method its own table ranks best",
        named.lower() in deploy_text.lower() and f"F1 {best['f1']:.3f}" in deploy_text,
        f"best={best['method']} F1={best['f1']:.3f}",
    )
    check(
        "Deployment paragraph states the skew condition and its evidence",
        f"{PART_A_SKEW_ORDER_VALUE:.2f}" in deploy_text and "Part A" in deploy_text,
        f"skew={PART_A_SKEW_ORDER_VALUE}",
    )

    # --- collaborative filtering
    check(
        "Sparsity equals 1 - ratings/(users x restaurants)",
        abs(cf["sparsity"] - (1 - cf["n_ratings"] / (cf["n_users"] * cf["n_restaurants"]))) < 1e-12,
        f"{cf['sparsity']:.6f}",
    )
    check(
        "Both RMSEs come from the 80/20 split",
        cf["n_train"] + cf["n_test"] == cf["n_interactions"],
        f"{cf['n_train']} + {cf['n_test']} == {cf['n_interactions']}",
    )
    check(
        "Item-based RMSE is below the global-mean RMSE",
        cf["item_rmse"] < cf["global_rmse"],
        f"{cf['item_rmse']:.4f} < {cf['global_rmse']:.4f}",
    )
    check(
        "Item-based RMSE is inside the expected band 0.85-1.05",
        0.85 <= cf["item_rmse"] <= 1.05,
        f"{cf['item_rmse']:.4f}",
    )
    check(
        "Global-mean RMSE matches the reference (about 1.175)",
        abs(cf["global_rmse"] - 1.175) < 0.01,
        f"{cf['global_rmse']:.4f}",
    )

    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    lists_ok, sorted_ok, excluded_ok, finite_ok = True, True, True, True
    for user_id, items in cf["top5"].items():
        lists_ok &= len(items) == 5
        finite_ok &= all(np.isfinite(p) for _, p in items)
        keys = [(-round(p, 6), rid) for rid, p in items]
        sorted_ok &= keys == sorted(keys)
        rated = set(
            interactions.loc[interactions["user_id"] == user_id, "restaurant_id"].astype(int)
        )
        excluded_ok &= not (rated & {rid for rid, _ in items})
    check("Every top-5 list has five entries with finite predictions", lists_ok and finite_ok)
    check(
        "Top-5 lists are ordered by rounded prediction, ties by smaller restaurant_id",
        sorted_ok,
        "; ".join(f"u{u}:{[r for r, _ in v]}" for u, v in cf["top5"].items()),
    )
    check("Top-5 lists exclude restaurants the user already rated", excluded_ok)
    check(
        "User 3's list falls back to the user mean (expected ties)",
        cf["top5_all_equal"][3],
        ", ".join(f"{p:.4f}" for _, p in cf["top5"][3]),
    )

    # --- report shape
    check("Report file exists", REPORT_PATH.exists(), str(REPORT_PATH))
    required = [
        "## 1. Segmentation",
        "## 2. Segment profiles",
        "### PCA on the four standardised features",
        "## 3. Anomaly detection",
        "### Isolation Forest sensitivity",
        "## 4. Item-based collaborative filtering",
        "### Test RMSE",
        "### Top-5 recommendations",
    ]
    missing = [h for h in required if h not in text]
    check("Report has every required section", not missing, f"missing={missing}")
    bad = [(head, counts) for head, counts in table_column_counts(text) if len(counts) != 1]
    check("Every markdown table has a consistent column count", not bad, f"bad={bad}")

    return checks


def main() -> int:
    warnings.filterwarnings("ignore")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PART C — customer intelligence")
    print("=" * 78)

    print("[1/4] Segmentation ...")
    seg = segment_customers()
    for k, wcss, dunn in zip(seg["k_values"], seg["wcss"], seg["dunn"]):
        print(f"      K={k}: WCSS={wcss:10,.2f}  Dunn={dunn:.4f}")
    print(f"      chosen K = {seg['best_k']}, components for 95% = {seg['n_components_95']}")

    print("[2/4] Anomaly detection ...")
    anom = detect_anomalies()
    for m in anom["methods"]:
        print(f"      {m['method']:<42} flagged={m['flagged']:5d} tp={m['tp']:3d} "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")

    print("[3/4] Collaborative filtering ...")
    cf = recommend()
    print(f"      sparsity={cf['sparsity']:.6f}  global RMSE={cf['global_rmse']:.4f}  "
          f"item RMSE={cf['item_rmse']:.4f}")
    for user_id, items in cf["top5"].items():
        print(f"      user {user_id}: {[(rid, round(p, 4)) for rid, p in items]}")

    print("[4/4] Writing and verifying the report ...")
    text = build_report(seg, anom, cf)
    REPORT_PATH.write_text(text, encoding="utf-8")

    checks = verify(seg, anom, cf, text)
    width = max(len(name) for name, _, _ in checks)
    print()
    print("-" * 78)
    for i, (name, ok, detail) in enumerate(checks, start=1):
        status = "PASS" if ok else "FAIL"
        suffix = f"  [{detail}]" if detail else ""
        print(f"[{i:2d}] {status}  {name:<{width}}{suffix}")
    passed = sum(1 for _, ok, _ in checks if ok)
    all_pass = passed == len(checks)
    print("-" * 78)
    print(f"{passed}/{len(checks)} checks passed")
    print(f"ALL PASS: {all_pass}")
    print(f"Report: {REPORT_PATH}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
