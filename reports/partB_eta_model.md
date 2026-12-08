# Part B Stage 1 — ETA regression model

Generated: 2026-12-08T15:45:13

## 1. Problem framing

**Business brief**: show customers a delivery-time estimate they can trust. The estimate is shown when the order is placed and should be accurate enough to set expectations and support operational decisions.

**ML formulation**:
- Target: `delivery_time_min` (continuous, minutes)
- Problem type: supervised regression
- Success metric: RMSE, in minutes (same units as the target)
- Baseline: predict the training-set mean for every order
- Baseline test RMSE: **14.7496 min**
- Success criterion: the final model must reduce test RMSE by **at least 30 %** (target ≤ 10.3247 min)
- Chosen model: **Lasso** (held-out validation RMSE 4.7704 min)
- FINAL test RMSE **4.9105 min** → **66.7 % reduction**; meets the 30 % target: **yes** (FINAL row of `experiments/experiment_log.csv`).

## 2. Feature engineering and leakage register

`src/features.py` provides `build_features(df, freq_counts)`, which is the first
step of every saved pipeline and operates on the raw 17-column order rows:

1. **Joins the reference tables**: `restaurants.csv` on `restaurant_id`
   (cuisine, rating, avg_prep_min, price_tier) and `customers.csv` on
   `customer_id` (monthly_orders, avg_order_value_inr, promo_share,
   late_night_share). The join is inside the pipeline, so it is reproduced
   identically at serving time; only `restaurant_id`/`customer_id` are needed.
2. Extracts `order_hour` and `is_peak_hour` (hours 19–21 inclusive) from `order_ts`.
3. Cyclical encoding: `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`.
4. Frequency-encodes `restaurant_id` by looking each id up in `freq_counts`,
   computed once on the training set (`value_counts().to_dict()`); an id that is
   absent gets 0. The dictionary travels inside the pickled pipeline via
   `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`
   and is never recomputed from new data. This is acceptable because the counts
   use no target information.
5. Interaction: `distance_x_rain = distance_km × I(weather ∈ {rain, heavy_rain})`.
6. Binned feature: `distance_band ∈ {short (<3 km), medium (3–7 km), long (≥7 km), missing}`.

**Pipeline input contract**: raw order rows, as in `data/train.csv` /
`data/test.csv` (missing values included). Imputation happens inside the
`ColumnTransformer`, so the saved pipeline is the single code path that
transforms data and `joblib.load(...).predict(test.head(5))` works on the
test file directly (see §8).

### Preprocessing

Inside the pipeline, after `build_features`:
- Numeric: median imputation → `StandardScaler` (fitted on training data only).
- Categorical: most-frequent imputation → `OneHotEncoder(drop='first',
  handle_unknown='ignore')` for the linear family; `drop=None` for tree models.
- All statistics (imputation values, scaling parameters, one-hot categories)
  are learned on training data only.

### Linear design matrix rank check

- Dense design matrix with intercept: **38 columns**
- `np.linalg.matrix_rank`: **38**
- Full column rank: **yes** (rank equals the number of columns; `drop='first'` avoids the dummy-variable trap)

### Leakage register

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

`prep_time_min` and `rider_load` are **kept**: at the moment the estimate is
shown the restaurant's prep estimate and the live dispatch load are both known,
so they are legitimate quote-time features. The remaining order columns
(`city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`,
`promo_used`) are kept as-is; the reference joins add cuisine, rating,
avg prep time, price tier and customer aggregates.

## 3. Linear and distance-based models

### Linear regression

- Fitted on the 80 % ETA training part (7,654 rows)
- Held-out validation RMSE: **4.7806 min**
- 5-fold CV RMSE inside the 80 % part: **4.8083 min**

### Three largest coefficients (absolute value)

| feature | coefficient (min) | meaning |
|---|---|---|
| `weather_heavy_rain` | +14.0966 | heavy_rain vs baseline `clear` (one-hot dummy): +14.10 min |
| `distance_km` | +11.2034 | +1 SD (≈2.80 km) of distance: +11.20 min |
| `weather_rain` | +5.9356 | rain vs baseline `clear` (one-hot dummy): +5.94 min |

Numeric features are standardised, so their coefficients are minutes per one
standard deviation (distance SD ≈ 2.80 km). A one-hot dummy is a difference from the
dropped baseline category, not an absolute effect. Baselines (first level):
`city` = `Bengaluru`, `weather` = `clear`, `payment_mode` = `card`, `cuisine` = `Biryani`, `price_tier` = `1`, `distance_band` = `long`.

### KNN cross-validation (odd k = 3..31)

| k | CV RMSE (mean) | CV RMSE (std) |
|---|---|---|
| 3 | 7.9927 | 0.2147 |
| 5 | 7.6753 | 0.2516 |
| 7 | 7.5245 | 0.1986 |
| 9 | 7.4823 | 0.2023 |
| 11 | 7.4571 | 0.2144 |
| 13 | 7.4853 | 0.2214 |
| 15 | 7.4937 | 0.2325 |
| 17 | 7.5186 | 0.2321 |
| 19 | 7.5420 | 0.2252 |
| 21 | 7.5774 | 0.2269 |
| 23 | 7.6174 | 0.2333 |
| 25 | 7.6505 | 0.2260 |
| 27 | 7.6890 | 0.2161 |
| 29 | 7.7229 | 0.2121 |
| 31 | 7.7468 | 0.2179 |

- **Best k = 11** (lowest mean 5-fold CV RMSE, seed 42)

## 4. Regularised linear models

Penalty strength chosen by 5-fold CV (seed 42) over 15 log-spaced α values
(1e-4 … 1e2), fitted inside the 80 % ETA training part.

| α | Ridge CV RMSE | Lasso CV RMSE |
|---|---|---|
| 0.0001 | 4.8083 | 4.8082 |
| 0.00026827 | 4.8083 | 4.8080 |
| 0.000719686 | 4.8083 | 4.8075 |
| 0.0019307 | 4.8083 | 4.8064 |
| 0.00517947 | 4.8083 | 4.8044 |
| 0.013895 | 4.8083 | 4.8029 |
| 0.0372759 | 4.8083 | 4.8093 |
| 0.1 | 4.8083 | 4.8558 |
| 0.26827 | 4.8083 | 5.1696 |
| 0.719686 | 4.8082 | 5.8181 |
| 1.9307 | 4.8081 | 6.9556 |
| 5.17947 | 4.8082 | 10.3346 |
| 13.895 | 4.8105 | 14.6192 |
| 37.2759 | 4.8269 | 14.6192 |
| 100 | 4.8996 | 14.6192 |

The α with the lowest CV RMSE in each column is the one selected above.

### Ridge
- Chosen α: **1.930698**
- CV RMSE: 4.8081 min; validation RMSE: 4.7800 min
- Ridge shrinks coefficients but never sets them exactly to zero.

### Lasso
- Chosen α: **0.013895**
- CV RMSE: 4.8029 min; validation RMSE: 4.7704 min
- **Coefficients set exactly to zero: 12**
- Zeroed features: `items`, `monthly_orders`, `avg_order_value_inr`, `order_hour`, `restaurant_freq`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Desserts`, `cuisine_North Indian`, `cuisine_Pizza`
  (a zeroed dummy means "no different from the baseline category").
- **Why Lasso can zero coefficients and Ridge cannot**: the L1 penalty |β| has
  a corner at the origin, so the constrained optimum can land exactly on zero;
  the L2 penalty β² is smooth with zero gradient only at zero, so it shrinks
  coefficients towards zero asymptotically but never exactly to zero.

### ElasticNet
- Chosen α: **0.005179**, l1_ratio: **0.90**
- CV RMSE: 4.8049 min; validation RMSE: 4.7756 min

## 5. Tree ensembles

### ETA validation split
- `train_test_split(train, test_size=0.2, random_state=42)` on `data/train.csv`
- 7,654 rows fit / 1,914 rows held out; no stratification
- This one split supplies every `val_rmse`, the OOB comparison and the XGBoost
  early-stopping set. Candidate models are fitted on the 80 % part only.

### Random forest (OOB vs held-out)
- n_estimators=200, max_depth=15, min_samples_leaf=10, `oob_score=True`
- **OOB R² (80 % fit): 0.8639**
- **Held-out validation R²: 0.8614** (RMSE 5.3267 min)
- Test R² (reporting figure only): 0.8600
- The two estimates are 0.0025 apart, so OOB accuracy is close to held-out accuracy: the forest is not badly overfit.

### Feature importance (random forest)

| rank | impurity-based | permutation |
|---|---|---|
| 1 | `distance_km` (0.6769) | `distance_km` (10.7685) |
| 2 | `prep_time_min` (0.1489) | `prep_time_min` (3.3008) |
| 3 | `distance_x_rain` (0.0591) | `weather` (2.4176) |
| 4 | `rider_load` (0.0236) | `order_ts` (0.7723) |
| 5 | `is_peak_hour` (0.0231) | `rider_load` (0.6613) |

**Why they may disagree**: impurity importance is computed on training splits
and is biased towards features with many distinct split points, while
permutation importance measures the actual RMSE increase when a column is
shuffled on held-out data, so correlated or high-cardinality features can
rank very differently (e.g. `order_ts` only matters through the hour features).

### XGBoost with early stopping
- **Best iteration: 148** (early stopping, 50 rounds)
- Held-out validation RMSE: 4.9573 min
- Early stopping was evaluated on the same ETA validation split; the
  `early_stopping_rounds` argument is absent from every estimator used
  inside `cross_validate`/`GridSearchCV`/`RandomizedSearchCV`.

## 6. Validation protocol, tuning and experiment tracking

**Protocol**: 80/20 ETA validation split of the training set → 5-fold CV
(seed 42) inside the 80 % part → one refit on the full training set → one
test evaluation (FINAL). The test set is never used to choose anything.

- Exhaustive grid search: Ridge, 15 α values (plus the ElasticNet α × l1_ratio grid)
- Randomised search: random forest, 20 sampled configurations (all 20 logged)
- Early stopping only for the XGBoost validation-split fit
- `data_version` = SHA-256 of `data/train.csv`, identical in every row
- `val_rmse` = RMSE on the 20 % ETA validation split for a fit on the other 80 %
- The three `test_*` columns are empty in every row except `FINAL`
- The baseline (task 1) and random-forest (task 5) test figures are reporting
  figures in this report only, as the brief permits; they are not in the log

### Experiment log (`experiments/experiment_log.csv`)

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
|---|---|---|---|---|---|---|---|
| linreg_001 | LinearRegression | 4.8083 | 0.1294 | 4.7806 | N/A | N/A | N/A |
| knn_k11 | KNeighborsRegressor | 7.4571 | 0.2144 | 7.1873 | N/A | N/A | N/A |
| ridge_alpha1.93e+00 | Ridge | 4.8081 | 0.1299 | 4.7800 | N/A | N/A | N/A |
| lasso_alpha1.39e-02 | Lasso | 4.8029 | 0.1274 | 4.7704 | N/A | N/A | N/A |
| enet_a5.18e-03_l0.9 | ElasticNet | 4.8049 | 0.1298 | 4.7756 | N/A | N/A | N/A |
| rf_200_d15_m10 | RandomForestRegressor | 5.4763 | 0.1052 | 5.3267 | N/A | N/A | N/A |
| xgb_iter148 | XGBRegressor | 5.0491 | 0.1227 | 4.9573 | N/A | N/A | N/A |
| rf_search_00 | RandomForestRegressor | 6.5177 | 0.1353 | 6.1793 | N/A | N/A | N/A |
| rf_search_01 | RandomForestRegressor | 6.5661 | 0.1414 | 6.2804 | N/A | N/A | N/A |
| rf_search_02 | RandomForestRegressor | 6.5227 | 0.1303 | 6.1806 | N/A | N/A | N/A |
| rf_search_03 | RandomForestRegressor | 5.4085 | 0.1064 | 5.2648 | N/A | N/A | N/A |
| rf_search_04 | RandomForestRegressor | 6.7795 | 0.1412 | 6.4334 | N/A | N/A | N/A |
| rf_search_05 | RandomForestRegressor | 6.4963 | 0.1180 | 6.2181 | N/A | N/A | N/A |
| rf_search_06 | RandomForestRegressor | 5.4095 | 0.1111 | 5.2613 | N/A | N/A | N/A |
| rf_search_07 | RandomForestRegressor | 5.4763 | 0.1052 | 5.3267 | N/A | N/A | N/A |
| rf_search_08 | RandomForestRegressor | 5.4716 | 0.1055 | 5.3271 | N/A | N/A | N/A |
| rf_search_09 | RandomForestRegressor | 6.5807 | 0.1413 | 6.2855 | N/A | N/A | N/A |
| rf_search_10 | RandomForestRegressor | 6.1988 | 0.1409 | 5.9117 | N/A | N/A | N/A |
| rf_search_11 | RandomForestRegressor | 6.1829 | 0.1460 | 5.9108 | N/A | N/A | N/A |
| rf_search_12 | RandomForestRegressor | 6.7673 | 0.1445 | 6.4209 | N/A | N/A | N/A |
| rf_search_13 | RandomForestRegressor | 5.4084 | 0.1064 | 5.2649 | N/A | N/A | N/A |
| rf_search_14 | RandomForestRegressor | 5.4769 | 0.1082 | 5.3232 | N/A | N/A | N/A |
| rf_search_15 | RandomForestRegressor | 5.4768 | 0.1081 | 5.3233 | N/A | N/A | N/A |
| rf_search_16 | RandomForestRegressor | 5.4164 | 0.1075 | 5.2870 | N/A | N/A | N/A |
| rf_search_17 | RandomForestRegressor | 5.6607 | 0.1110 | 5.4630 | N/A | N/A | N/A |
| rf_search_18 | RandomForestRegressor | 6.4258 | 0.1518 | 6.1037 | N/A | N/A | N/A |
| rf_search_19 | RandomForestRegressor | 5.9912 | 0.1433 | 5.7400 | N/A | N/A | N/A |
| FINAL | Lasso | 4.8029 | 0.1274 | 4.7704 | 4.9105 | 3.5378 | 0.8892 |

Total runs logged: **28** (including one `FINAL` row).

## 7. Residual and segment analysis (test set)

- **Residual mean** (actual − predicted): **-0.0462 min** — no systematic bias.
- **Residual standard deviation**: **4.9103 min**
- In business language: a typical estimate is off by about **4.9 minutes** (one residual SD), on 2,392 test orders.

### RMSE by city

| city | RMSE (min) |
|---|---|
| Bengaluru | 4.6782 |
| Delhi | 4.6663 |
| Hyderabad | 4.9187 |
| Mumbai | 4.8134 |
| Pune | 5.4544 |

### RMSE by distance band

Cut points: short < 3 km, medium 3 km to < 7 km, long ≥ 7 km.
Orders with a missing `distance_km` in `data/test.csv` fall in no band and
are reported separately.

| band | RMSE (min) | residual std (min) | n (test) |
|---|---|---|---|
| short (<3 km) | 3.5954 | 3.5952 | 943 |
| medium (3-7 km) | 4.1865 | 4.1850 | 1027 |
| long (>=7 km) | 5.5706 | 5.5655 | 331 |
| distance missing | 13.7547 | 13.7462 | 91 |

- **The error spread grows with distance**: the long band's RMSE exceeds
  the short band's. The estimate should therefore be shown with a wider
  uncertainty range (or a distance-dependent buffer) for longer deliveries,
  and a tighter one for short trips.

### Limitations

1. Accuracy is worst in the **long (>=7 km)** segment (RMSE 5.57 min), so quotes there deserve a wider confidence range or manual review. 2. The **distance missing** orders (91 test rows) are the weakest group to reason about (RMSE 13.7547 min): because the model imputes the distance, a production system should flag these orders and route them to a fallback estimate instead of trusting the point prediction.

## 8. Model artefact

- **Path**: `models/eta_pipeline.joblib`
- **Size**: **4.0 KB (0.004 MB)** (< 25 MB limit)
- **SHA-256**: `2333920f6235cae7fe6dc476bcec3b5d173c888feaac56dbc92f48f42d28489d`
- First pipeline step: `FunctionTransformer(build_features,
  kw_args={'freq_counts': …})`; loading and predicting raw test rows works:

  `joblib.load('models/eta_pipeline.joblib').predict(pd.read_csv('data/test.csv').head(5))`
  → 49.50, 56.90, 58.90, 35.34, 58.62 minutes

**Security note**: a model file must never be loaded from an untrusted source.
`joblib.load` can execute arbitrary code during deserialization; only load
artefacts produced by this pipeline in a controlled CI/CD environment.

---
*Report generated by `scripts/partB_eta_model.py` on 2026-12-08T15:45:13*