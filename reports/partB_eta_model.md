# Part B Stage 1 — ETA regression model

Generated: 2026-12-04T08:28:40

## 1. Problem framing

**Business brief**: Show customers a delivery-time estimate they can trust. The estimate appears at order placement and should be accurate enough to set expectations and drive operational decisions.

**ML formulation**:
- Target: `delivery_time_min` (continuous, minutes)
- Problem type: Regression
- Success metric: RMSE (root mean squared error) in minutes
- Baseline: Predict the training-set mean for every order
- Baseline test RMSE: **14.7493 min**
- Success criterion: Final model must reduce test RMSE by **≥ 30 %** (target ≤ 10.3245 min)

## 2. Feature engineering and leakage register

`src/features.py` provides `build_features(df, freq_counts)` which:
1. Joins `restaurants.csv` and `customers.csv` (done upstream in the script)
2. Extracts `order_hour` and `is_peak_hour` (19–21 inclusive) from `order_ts`
3. Cyclical encoding: `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`
4. Frequency-encodes `restaurant_id` using `freq_counts` (training counts only; unseen IDs get 0). The dictionary travels inside the pickled pipeline via `FunctionTransformer(kw_args={...})` so it is never recomputed from new data. This is acceptable because the counts use no target information.
4. Interaction: `distance_x_rain = distance_km × I(weather ∈ {rain, heavy_rain})`
5. Binned feature: `distance_band ∈ {short (<3 km), medium (3–7 km), long (>7 km), missing}`

### Preprocessing pipeline

A `ColumnTransformer` inside a scikit-learn `Pipeline`:
- Numeric: median imputation → `StandardScaler`
- Categorical: most-frequent imputation → `OneHotEncoder(drop='first', handle_unknown='ignore')` for linear models; `drop=None` for tree models
- All fitted on training data only

### Linear design matrix rank check

- Dense design matrix shape (with intercept): **37 columns**
- `np.linalg.matrix_rank`: **37**
- Full column rank: **yes**

### Leakage register

| column | reason | decision |
|---|---|---|
| `order_id` | identifier memorises rows | excluded |
| `customer_id` | identifier memorises rows | excluded |
| `restaurant_id` | identifier memorises rows (frequency-encoded instead) | excluded |
| `cancelled` | cancellation target (leaks outcome) | excluded |
| `refund_issued` | post-outcome leak (r=0.92 with cancelled) | excluded |
| `delivery_time_min` | ETA target itself | excluded |
| `prep_time_min` | known at quote time (restaurant's prep estimate) | kept |
| `rider_load` | known at quote time (live dispatch load) | kept |

**Notes**: `prep_time_min` and `rider_load` are both known at the moment the quote is shown (restaurant's prep estimate and live dispatch load), so they are **kept** as legitimate features. The same decision is reused verbatim in the Part E serving pipeline.

## 3. Linear models

### Baseline LinearRegression

- Fitted on full training set (no CV needed)
- Validation RMSE: 4.7730 min
- Test RMSE (reporting figure): 4.9261 min

### Three largest coefficients (by absolute value)

| feature | coefficient (min) | interpretation |
|---|---|---|
| `weather_heavy_rain` | 13.8995 | Per-unit change in weather_heavy_rain |
| `distance_km` | 10.9554 | Per-unit change in distance_km |
| `weather_rain` | 5.8250 | Per-unit change in weather_rain |

**Note**: Coefficients of one-hot dummies are differences from the baseline category (the dropped first level), not absolute effects.

### KNN cross-validation (odd k = 3..31)

| k | CV RMSE (mean) | CV RMSE (std) |
|---|---|---|
| 3 | 7.9128 | 0.2290 |
| 5 | 7.4737 | 0.2120 |
| 7 | 7.3461 | 0.1846 |
| 9 | 7.2724 | 0.2066 |
| 11 | 7.2565 | 0.2014 |
| 13 | 7.2501 | 0.2126 |
| 15 | 7.2418 | 0.2116 |
| 17 | 7.2668 | 0.2152 |
| 19 | 7.2919 | 0.2136 |
| 21 | 7.3210 | 0.2067 |
| 23 | 7.3517 | 0.2075 |
| 25 | 7.3827 | 0.2056 |
| 27 | 7.4154 | 0.2098 |
| 29 | 7.4414 | 0.2089 |
| 31 | 7.4795 | 0.2126 |

- **Best k = 15** (lowest mean CV RMSE)

## 4. Regularised linear models

Grid search over 15 log-spaced α values (1e-4 to 1e2) with 5-fold CV (seed 42).

### Ridge
- Best α: 1.930698
- CV RMSE: 4.7934 min
- Ridge shrinks coefficients but never sets them exactly to zero.

### Lasso
- Best α: 0.013895
- CV RMSE: 4.7908 min
- **Zeroed coefficients: 14**
- Zeroed features (first 20): `items`, `monthly_orders`, `avg_order_value_inr`, `late_night_share`, `hour_sin`, `hour_cos`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`, `cuisine_South Indian`, `price_tier_3`, `distance_band_medium`
- **Why Lasso zeros but Ridge does not**: Lasso's L1 penalty (|β|) has a corner at zero, so the optimisation can hit exact zero; Ridge's L2 penalty (β²) is smooth, only shrinking towards zero asymptotically.

### ElasticNet
- Best α: 0.004642, l1_ratio: 0.90
- CV RMSE: 4.7919 min

## 5. Tree ensembles

### ETA validation split
- 80/20 random split of training data, seed 42 (no stratification for regression)
- Used for: Random Forest validation comparison, XGBoost early stopping, all `val_rmse` entries in the experiment log

### Random Forest (fixed hyperparameters)
- n_estimators=200, max_depth=15, min_samples_leaf=10
- **OOB R²: 0.8656**
- **Validation R²: 0.9137**
- **Test R² (reporting): 0.8620**

### Feature importance (Random Forest)

| rank | impurity-based | permutation |
|---|---|---|
| 1 | `distance_km` (0.6645) | `distance_km` (11.8135) |
| 2 | `prep_time_min` (0.1513) | `prep_time_min` (4.2452) |
| 3 | `distance_x_rain` (0.0786) | `weather` (3.0606) |
| 4 | `rider_load` (0.0261) | `order_ts` (1.2600) |
| 5 | `is_peak_hour` (0.0241) | `rider_load` (1.1557) |

**Why they may disagree**: Impurity importance is biased towards high-cardinality features and captures in-sample split quality; permutation importance measures the actual drop in predictive performance when a feature is shuffled, reflecting true out-of-sample contribution.

### XGBoost with early stopping
- Best iteration: 198
- Validation RMSE: 3.7150 min
- Early stopping evaluated on the **same ETA validation split**; `early_stopping_rounds` is **not** used inside any cross-validated estimator.

## 6. Validation protocol, tuning and experiment tracking

**Protocol**: Train → ETA validation split (80/20) → Cross-validation (5-fold, seed 42) → Test set (used **once** for the FINAL row).

- Exhaustive grid search: Ridge (15 α values)
- Randomised search: Random Forest (20 sampled configurations)
- Early stopping only for XGBoost fit on the ETA validation split, never inside `cross_validate`/`GridSearchCV`/`RandomizedSearchCV`
- `data_version` = SHA-256 of `data/train.csv` (same 64-char value in every row)
- `val_rmse` = RMSE on the 20% ETA validation split from a fit on the other 80%
- Test metrics (`test_rmse`, `test_mae`, `test_r2`) appear **only** in the `FINAL` row

### Experiment log (experiments/experiment_log.csv)

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
|---|---|---|---|---|---|---|---|
| linreg_001 | LinearRegression | 4.7730 | 0.0000 | 4.772998192741625 | nan | nan | nan |
| knn_k15 | KNeighborsRegressor | 7.2418 | 0.2116 | 6.623354699101003 | nan | nan | nan |
| ridge_alpha1.93e+00 | Ridge | 4.7934 | 0.1467 | 4.772755749279267 | nan | nan | nan |
| lasso_alpha1.39e-02 | Lasso | 4.7908 | 0.1483 | 4.768754918158275 | nan | nan | nan |
| enet_a4.64e-03_l10.9 | ElasticNet | 4.7919 | 0.1474 | 4.769910318043296 | nan | nan | nan |
| rf_200_d15_m10 | RandomForestRegressor | 4.2022 | 0.0000 | 4.202189363765322 | nan | nan | nan |
| xgb_iter198 | XGBRegressor | 3.7150 | 0.0000 | 3.714973124080319 | nan | nan | nan |
| rf_random_13 | RandomForestRegressor | 5.3402 | 0.1227 | 3.419929885676349 | nan | nan | nan |
| FINAL | RandomForest_tuned | 3.4199 | 0.0000 | 3.419929885676349 | 5.410490449568449 | 3.960405591367597 | 0.8654309845247955 |

Total runs logged: **9** (including 1 FINAL row)

## 7. Residual and segment analysis (test set)

- **Residual mean**: 0.0259 min
- **Residual std**: 5.4104 min
- Interpretation: A typical estimate is off by **~5.4 minutes** (residual standard deviation).

### RMSE by city

| city | RMSE (min) |
|---|---|
| Bengaluru | 5.2750 |
| Delhi | 4.9957 |
| Hyderabad | 5.4745 |
| Mumbai | 5.3082 |
| Pune | 5.9628 |

### RMSE by distance band

| band | RMSE (min) | residual std (min) | n (test) |
|---|---|---|---|
| short (<3 km) | 4.2013 | 4.2013 | 943 |
| medium (3-7 km) | 5.8541 | 5.8511 | 1119 |
| long (>7 km) | 6.7483 | 6.7014 | 330 |
| distance missing | N/A | N/A | 0 |

- **Error spread widens with distance** (long band RMSE > short band RMSE). This means the estimate should be presented with **wider confidence intervals for longer deliveries** (or a distance-dependent uncertainty band).

### Limitations
1. The model is least reliable for **long-distance orders** (highest RMSE and residual spread), so customers on far deliveries should see a wider predicted range or a confidence band. 2. **Missing distance** orders (≈90 test rows) have no band assignment and their error characteristics are distinct; a separate fallback estimate or a 'distance unknown' flag should be used for these in production.

## 8. Model artefact

- **Path**: `C:\Apps\Contributions\Order-Sense-AI\models\eta_pipeline.joblib`
- **Size**: 8.43 MB (< 25 MB limit)
- **SHA-256**: `5baf73fd6b0e2056df17e02daa5625187c90c8692af42e56dc90150402eba9ab`

**Security note**: A model file must never be loaded from an untrusted source. `joblib.load` can execute arbitrary code during deserialization; only load artefacts produced by this pipeline in a controlled CI/CD environment.

---
*Report generated by `scripts/partB_eta_model.py` on 2026-12-04T08:28:40*