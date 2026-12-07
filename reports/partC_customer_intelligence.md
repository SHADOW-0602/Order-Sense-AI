# Part C — Customer segmentation, anomaly detection and restaurant recommendation

Generated: 2026-12-06T10:22:04 by `scripts/partC_customer_intelligence.py`.

## 1. Segmentation

The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) were standardised (mean 0, sd 1) and clustered with K-Means, 10 initialisations each, seed 42, for K = 2..7 over 1,800 customers. The Dunn index is computed from its definition in the standardised space: the minimum distance between two points in different clusters divided by the maximum distance between two points in the same cluster.

| K | Within-cluster sum of squares | WCSS drop vs K-1 | Dunn index |
|---|---|---|---|
| 2 | 3,587.04 | — | 0.1740 |
| 3 | 900.64 | 2,686.40 (74.9%) | 0.3342 |
| 4 | 811.79 | 88.85 (9.9%) | 0.0108 |
| 5 | 741.75 | 70.04 (8.6%) | 0.0138 |
| 6 | 702.15 | 39.60 (5.3%) | 0.0282 |
| 7 | 667.21 | 34.94 (5.0%) | 0.0282 |

**Chosen K = 3.** The WCSS column bends exactly there: K = 2 → 3 removes 2,686.40 (74.9% of the K = 2 total) while 3 → 4 removes only 88.85 (9.9%) and 4 → 5 removes 70.04 (8.6%) — from K = 3 on, every later split removes less than 10% of the WCSS it starts from. The Dunn column does not merely fail to contradict this: 0.3342 at K = 3 is the largest value in the table, 1.9x the K = 2 value and 12x the best value from K = 4 onwards. From K = 4 the index collapses for a measurable reason: the minimum distance between two points in different clusters falls from 1.0276 at K = 3 to 0.0333 at K = 4, 31x closer, while the largest cluster diameter is unchanged at 3.0750 — at least one customer sits almost on top of a cluster it does not belong to. Extra clusters then buy almost no WCSS and destroy separation. Both columns therefore agree on 3.

## 2. Segment profiles and dimensionality reduction

### Segment profiles (unscaled means) and the action each one earns

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Late-night premium diners | Staff rider capacity after 22:00 and curate a midnight menu: 40% of their orders are late-night at a 647 INR basket, the highest in the base. |
| 1 | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Budget occasional orderers | Reactivate with a minimum-basket bundle just above their 281 INR average basket (3.1 orders a month) instead of a flat percentage-off code. |
| 2 | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Promo-driven regulars | Replace blanket discounting with a three-tier loyalty ladder: they order 9.0x a month at a 45% promo share, so margin leaks on volume already won. |

### PCA on the four standardised features

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.53410529 | 0.53410529 |
| PC2 | 0.40457350 | 0.93867879 |
| PC3 | 0.03369914 | 0.97237793 |
| PC4 | 0.02762207 | 1.00000000 |

The four ratios sum to 1.000000. **3 components** are needed to keep at least 95% of the variance (cumulative 0.972378); PC3 adds only 3.37% and PC4 2.76%, so the behavioural data is essentially two-dimensional.

### Cluster centroids in the first two principal components

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

**Limitation of PCA for these data.** PCA maximises variance, not cluster separation, so the two components reported can draw two genuinely different segments close together while the gap that matters sits in a dropped component — here PC3 and PC4 carry only 6.13% of the variance between them, so the 2-D picture above is a summary of spread rather than proof of separation. It also mixes columns into loadings no manager can act on: a component that blends `promo_share` with `late_night_share` is not a lever, which is why the segment actions rest on the unscaled means instead.

## 3. Anomaly detection — three methods

Scored on all 11,960 cleaned orders (train and test together). Missing numeric values were filled with the median of the combined frame: 479 `distance_km`, 360 `prep_time_min` and 359 `rider_load` cells (`items` and `order_value_inr` had none). Truth is `anomaly_truth.csv`: 120 planted anomalies.

| method | flagged | true positives | false positives | precision | recall | F1 |
|---|---|---|---|---|---|---|
| Z-score (absolute z > 3) | 120 | 120 | 0 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR fences) | 156 | 120 | 36 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (contamination 0.01) | 120 | 117 | 3 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest sensitivity to contamination

| contamination | flagged | true positives | false positives | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 0 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 3 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Which method to deploy, and when the z-score rule breaks

Deploy the z-score rule on `order_value_inr`: at F1 1.000 it is the best row in the table above, needs no fitting, and every flag is explainable to an ops analyst. The failure conditions are present — Part A reports skewness 10.58 for `order_value_inr`, and here the mean (1,019 INR) sits well above the median (710) with sd 2,721, so |z| > 3 only fires above 9,184 INR. It wins here solely because every planted anomaly is 14,264–39,937 INR (20–56x the median) with about 32 items against 3.5 for normal orders; a subtler spike, or an anomalous basket that is not expensive, is invisible to it. Keep Isolation Forest at contamination 0.01 (F1 0.975) as the multivariate fallback.

## 4. Item-based collaborative filtering

`interactions.csv` holds 19,694 ratings from 2,996 users on 80 restaurants, i.e. 239,680 possible cells. **Matrix sparsity = 0.9178** (8.22% of the matrix is filled).

### Neighbour rule

20% of the ratings were held out at random (seed 42): 15,755 train, 3,939 test. The user-restaurant matrix is built from the training ratings only and each user's column entries are mean-centred by that user's mean over their training ratings; unrated entries are 0. Item-item cosine similarity is computed on those mean-centred restaurant columns. For user u and restaurant i: take the restaurants u rated in training whose similarity to i is positive, keep the at most 10 with the highest similarity (ties broken by smaller `restaurant_id`), and predict u's mean plus Σ(similarity × u's centred rating) / Σ|similarity| over those neighbours. With no positive-similarity neighbour the prediction is u's mean; with no training rating at all it is the global training mean (2.9384).

### Test RMSE

| predictor | test RMSE |
|---|---|
| Global mean (2.9384) | 1.1751 |
| Item-based k-NN | 1.0055 |

**Item-based is lower**, by 0.1697 RMSE (14.4%). The reason is visible in the sparsity: at 91.8% empty, a user holds 5.27 ratings on average, so the neighbour search returns only 1.83 positive-similarity neighbours per test pair (median 2, maximum 8 — the 10-neighbour cap never binds) and 14.8% of pairs fall back to the user mean. What makes the small neighbourhood work is that each restaurant column still averages 197 ratings, enough for a stable cosine, while mean-centring removes the user-level offset that a single global mean cannot represent — which is why the gain is real but modest rather than dramatic.

### Top-5 recommendations (refit on all ratings, already-rated excluded)

The final lists refit on every rating in `interactions.csv`, so the held-out ratings now count as known and are excluded as already rated. Candidates are ordered by predicted rating after rounding to 6 decimals, ties broken by smaller `restaurant_id`.

**User 1**

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

Every candidate scores the same value here — user 3's neighbours offer no positive similarity, so each prediction is the user mean — and the tie-break on `restaurant_id` decides the list.

---
*Report generated by `scripts/partC_customer_intelligence.py` on 2026-12-06T10:22:04.*
