# Part B Stage 2 — Cancellation-risk classifier

Generated: 2026-12-09T13:12:49

## 1. Framing and imbalance diagnostics

**Positive class**: `cancelled = 1` (order cancelled)
**Negative class**: `cancelled = 0` (order completed)

| split | cancelled (pos) | completed (neg) | total | positive rate |
|---|---|---|---|---|
| train | 626 | 8942 | 9568 | 0.0654 |
| test | 157 | 2235 | 2392 | 0.0656 |

- **Dummy "never cancelled" classifier accuracy on the test split**: 0.9344 (it predicts 'completed' for all 2,392 orders)
- **No-skill precision-recall AUC** (the test positive rate, i.e. the average precision of a constant positive score): 0.0656

**Why accuracy and ROC-AUC are poor headline metrics**: With ~6.5% cancellation rate, a "never cancelled" dummy achieves >93% accuracy but has zero recall. ROC-AUC is overly optimistic on imbalanced data because the large number of true negatives dominates the false-positive-rate denominator. Precision-recall AUC focuses on the positive class and is the appropriate metric when false negatives and false positives have asymmetric costs.

## 2. Leakage audit with evidence

The honest feature set is compared with the same logistic regression after adding the two post-outcome columns `refund_issued` and `delivery_time_min`:

| feature set | test ROC-AUC |
|---|---|
| honest features | 0.8076 |
| honest + `refund_issued` + `delivery_time_min` | 0.9981 |
| **leak lift** | **+0.1904** |

These columns are **unavailable at order time**: `refund_issued` is recorded only after the outcome (post-outcome leak, r=0.92 with `cancelled`); `delivery_time_min` is the realised delivery time, known only after the order completes. The AUC jump is the evidence: the model is reading the answer, not the order. Both are removed from the feature set for all subsequent modelling.

### Updated leakage register

| column | reason | decision |
|---|---|---|
| `order_id` | identifier memorises rows | excluded |
| `customer_id` | identifier memorises rows (its attributes arrive via customers.csv) | excluded |
| `restaurant_id` | identifier memorises rows (frequency-encoded instead) | excluded |
| `order_ts` | raw timestamp; replaced by order_hour, is_peak_hour, hour_sin/cos | excluded |
| `cancelled` | cancellation target (leaks outcome) | excluded |
| `refund_issued` | post-outcome leak (r=0.92 with cancelled) | excluded |
| `is_value_outlier` | Part A audit flag derived from the value/target distribution; not available at quote time | excluded |
| `delivery_time_min` | ETA target itself | excluded |
| `prep_time_min` | known at quote time (restaurant's prep estimate) | kept |
| `rider_load` | known at quote time (live dispatch load) | kept |

**Availability decision for order time**: `prep_time_min` and `rider_load` are both known at the moment the quote is shown (restaurant's prep estimate and live dispatch load), so they are **kept** as legitimate features. The same decision as Stage 1 is reused.

## 3. Logistic regression

### Default settings (threshold 0.5)

**Confusion matrix on test set:**

| | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 | 2228 | 7 |
| Actual 1 | 144 | 13 |

- **Precision**: 0.6500 (sklearn: 0.6500)
- **Recall**: 0.0828 (sklearn: 0.0828)
- **F1**: 0.1469 (sklearn: 0.1469)
- **Manual verification matches sklearn**: True
- **Assertions**: precision, recall and F1 recomputed by hand from the confusion matrix match `sklearn` within 1e-10 — **PASSED**

**Predicted probabilities vs class predictions (first 5 test orders):**

| order | predicted probability | class prediction (>=0.5) |
|---|---|---|
| 0 | 0.0200 | 0 |
| 1 | 0.1826 | 0 |
| 2 | 0.0112 | 0 |
| 3 | 0.0067 | 0 |
| 4 | 0.5097 | 1 |

**Cross-validated metrics (5-fold, stratified, seed 42):**

| metric | value |
|---|---|
| precision | 0.5110 ± 0.1477 |
| recall | 0.0559 ± 0.0143 |
| f1 | 0.1003 ± 0.0252 |
| pr_auc | 0.2626 ± 0.0378 |
| roc_auc | 0.7783 ± 0.0245 |

### With class weights (inverse frequency)
| metric | value |
|---|---|
| precision | 0.1519 ± 0.0078 |
| recall | 0.6774 ± 0.0582 |
| f1 | 0.2481 ± 0.0135 |
| pr_auc | 0.2485 ± 0.0331 |
| roc_auc | 0.7756 ± 0.0235 |

## 4. Resampling inside the validation loop (5-fold CV, stratified, seed 42)

All approaches use the same stratified folds. SMOTE/ADASYN is applied **only inside each training fold** via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled. XGBoost uses `scale_pos_weight = neg/pos` ratio.

**Selection criterion (fixed before the run)**: highest mean 5-fold cross-validated PR-AUC; the test set is not consulted.

| approach | precision (CV) | recall (CV) | F1 (CV) | PR-AUC (CV) | ROC-AUC (CV) |
|---|---|---|---|---|---|
| logreg_default | 0.5110 ± 0.1477 | 0.0559 ± 0.0143 | 0.1003 ± 0.0252 | 0.2626 ± 0.0378 | 0.7783 ± 0.0245 |
| logreg_weighted | 0.1519 ± 0.0078 | 0.6774 ± 0.0582 | 0.2481 ± 0.0135 | 0.2485 ± 0.0331 | 0.7756 ± 0.0235 |
| logreg_smote | 0.1577 ± 0.0077 | 0.6886 ± 0.0559 | 0.2566 ± 0.0139 | 0.2506 ± 0.0307 | 0.7750 ± 0.0240 |
| rf_weighted | 0.3066 ± 0.0344 | 0.2557 ± 0.0421 | 0.2783 ± 0.0379 | 0.2512 ± 0.0296 | 0.7733 ± 0.0184 |
| xgb_scale_pos | 0.2592 ± 0.0331 | 0.2477 ± 0.0373 | 0.2530 ± 0.0340 | 0.2127 ± 0.0156 | 0.7385 ± 0.0184 |

**Best by mean cross-validated PR-AUC**: logreg_default (PR-AUC = 0.2626 ± 0.0378)

**Note**: The top two approaches differ by 0.0114 in mean PR-AUC, which is less than the fold standard deviation of the best (0.0378). This is a near-tie; the selection criterion still picks logreg_default.

### Oversampling runs only inside the training fold

The SMOTE approach is an `imblearn.pipeline.Pipeline`, so the sampler sits
between preprocessing and the estimator and is invoked by `fit`:

```python
ImbPipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("preprocess", preprocess_linear),
    ("smote", SMOTE(random_state=42)),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
```

`cross_validate` clones that pipeline for every fold and calls `fit` with the
training index only, so `SMOTE.fit_resample` never receives a validation row.
Fold 1, reproduced explicitly:

| fold 1 | class 0 (completed) | class 1 (cancelled) | rows |
|---|---|---|---|
| training rows before SMOTE | 7153 | 501 | 7654 |
| training rows after SMOTE | 7153 | 7153 | 14306 |
| validation rows (never resampled) | 1789 | 125 | 1914 |

- Validation rows passed to SMOTE: **0**; the validation class counts equal the raw fold counts.

## 5. Interpretable tree and pruning

- **Full tree (no depth limit)**: train PR-AUC = 1.0000, test PR-AUC = 0.0894, gap = 0.9106
- **Pruned tree**: train PR-AUC = 0.1750, test PR-AUC = 0.1787, gap = -0.0037
- **Train-test gap change**: -0.9143 (gap reduced)

### Root node Gini impurity verification
- Manual calculation: **0.1222916096**
- Library value: **0.1222916096**
- Difference: **1.11e-16** (assert < 1e-9)

### Pruned tree rules (depth ≤ 4)

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- class: 0

```

## 6. Threshold tuning by business cost

Business costs: FN = INR 120 (wasted rider dispatch), FP = INR 15 (confirmation call)
Cost metric: expected cost per 1,000 orders = (120 × FN + 15 × FP) / n × 1000

**Threshold selection uses training out-of-fold probabilities only** (5-fold stratified, seed 42); the test set is used solely to report the cost the chosen threshold would have incurred.

The sweep covers **91 thresholds from 0.05 to 0.95 inclusive** (step 0.01). Every fifth point:

| threshold | training OOF cost (INR / 1,000) | FN | FP |
|---|---|---|---|
| 0.05 | 6917 | 148 | 3228 |
| 0.10 | 5733 | 281 | 1409 |
| 0.15 | 5877 | 375 | 749 |
| 0.20 | 6188 | 442 | 411 |
| 0.25 | 6498 | 487 | 249 |
| 0.30 | 6724 | 517 | 153 |
| 0.35 | 6961 | 542 | 104 |
| 0.40 | 7210 | 566 | 71 |
| 0.45 | 7312 | 577 | 48 |
| 0.50 | 7470 | 591 | 37 |
| 0.55 | 7635 | 606 | 22 |
| 0.60 | 7682 | 611 | 12 |
| 0.65 | 7773 | 619 | 6 |
| 0.70 | 7795 | 621 | 4 |
| 0.75 | 7806 | 622 | 3 |
| 0.80 | 7803 | 622 | 1 |
| 0.85 | 7815 | 623 | 1 |
| 0.90 | 7839 | 625 | 0 |
| 0.95 | 7851 | 626 | 0 |

- **Chosen threshold (training OOF)**: 0.12
- **Training OOF cost at the chosen threshold**: INR 5694 per 1,000 orders
  (recall = 0.4888, precision = 0.2221; TN=7870, FP=1072, FN=320, TP=306)
- **Training OOF cost at 0.5**: INR 7470 per 1,000 (recall = 0.0559, precision = 0.4861)

### Test-set cost at the chosen threshold and at 0.5

| threshold | cost (INR / 1,000) | precision | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| chosen (0.12) | 5293 | 0.2442 | 0.5350 | 1975 | 260 | 73 | 84 |
| 0.50 (default) | 7268 | 0.6500 | 0.0828 | 2228 | 7 | 144 | 13 |

The chosen threshold saves INR 1975 per 1,000 test orders versus 0.5.

**Saved threshold**: `C:\Apps\Contributions\Order-Sense-AI\models\cancel_threshold.json` (threshold = 0.1200, chosen on training OOF predictions).

## 7. Explanation with SHAP

SHAP explains the **XGBoost challenger (native TreeSHAP)** on the raw margin (log-odds), computed with XGBoost's built-in TreeSHAP (`pred_contribs=True`). The §4 selection is unchanged: a linear model's contributions are its coefficients, while SHAP gives the tree challenger's per-order additive attributions.

### Global feature importance (mean |SHAP|, test set)

| rank | feature | mean |SHAP| |
|---|---|---|
| 1 | `distance_km` | 0.5598 |
| 2 | `order_value_inr` | 0.5551 |
| 3 | `rider_load` | 0.5496 |
| 4 | `payment_mode_cod` | 0.4339 |
| 5 | `promo_used` | 0.2594 |

**Additivity assertion (raw margin)**: for each of the three orders below, base value + Σ SHAP equals the model's raw margin. Largest |difference| = **1.93e-06** (assert < 1e-3) — **PASSED**.

### Local explanations for three test orders

#### Order 1: highest predicted risk
- Predicted probability: 0.9487
- Base value (log-odds): 0.4838
- Top 3 feature contributions:
  - `rider_load`: +1.3201
  - `payment_mode_cod`: +0.9796
  - `order_value_inr`: +0.2933
- **Verification**: base + sum(SHAP) = 2.916787, model margin = 2.916786, diff = 1.16e-06 (assert < 1e-3)
- **Plain-language explanation**: This order has elevated cancellation risk primarily due to rider_load.

#### Order 2: near median risk
- Predicted probability: 0.0840
- Base value (log-odds): 0.4838
- Top 3 feature contributions:
  - `rider_load`: -0.5966
  - `payment_mode_cod`: -0.3710
  - `promo_share`: -0.3683
- **Verification**: base + sum(SHAP) = -2.389717, model margin = -2.389716, diff = 7.50e-07 (assert < 1e-3)
- **Plain-language explanation**: This order has low cancellation risk, mainly because rider_load reduces the risk.

#### Order 3: lowest predicted risk
- Predicted probability: 0.0007
- Base value (log-odds): 0.4838
- Top 3 feature contributions:
  - `order_value_inr`: -1.6045
  - `rider_load`: -0.9590
  - `distance_km`: -0.9448
- **Verification**: base + sum(SHAP) = -7.200053, model margin = -7.200055, diff = 1.93e-06 (assert < 1e-3)
- **Plain-language explanation**: This order has low cancellation risk, mainly because order_value_inr reduces the risk.

## 8. Model artefact

- **Path**: `C:\Apps\Contributions\Order-Sense-AI\models\cancel_pipeline.joblib`
- **Size**: 0.00 MB (< 25 MB limit)
- **SHA-256**: `f45f8e0c8eeb17d78a21b0036a9ca0e13b722378696b7535776975de230a18de`
- **Training data version** (`data/train.csv` SHA-256): `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

**Security note**: A model file must never be loaded from an untrusted source. `joblib.load` can execute arbitrary code during deserialization; only load artefacts produced by this pipeline in a controlled CI/CD environment.

---
*Report generated by `scripts/partB_cancel_risk.py` on 2026-12-09T13:12:49*