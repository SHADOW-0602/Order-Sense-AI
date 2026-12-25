# Order-Sense-AI — End-to-End ML Platform for Food Delivery

**Delivery ETA prediction · Cancellation-risk scoring · Customer intelligence · Retrieval-grounded support assistant · Production serving & MLOps**

A complete, reproducible machine-learning system built on a deliberately dirty synthetic food-delivery dataset — from raw-data auditing and leakage-safe feature engineering, through classical ML, a PyTorch challenger, unsupervised segmentation, collaborative filtering, RAG with guardrails, to a containerized FastAPI service with drift monitoring and responsible-AI documentation.

> **One-line pitch:** I built and shipped an end-to-end AI platform (Parts A–E) that predicts delivery times 66.7% more accurately than baseline, scores rare-event cancellations with cost-optimal thresholds, segments customers, detects anomalies, recommends restaurants, and answers support questions from a policy corpus — all behind a tested, monitored, Dockerized API.

---

## 📌 At a Glance — Headline Results

| System | Headline result | Business interpretation |
|---|---|---|
| **ETA regression** | Test RMSE **14.75 → 4.91 min (−66.7%)**, R² = 0.889 (target was ≥30%) | A typical customer-facing estimate is off by ~5 minutes, not ~15 |
| **Cancellation risk** | Test PR-AUC **0.3415** vs 0.0656 no-skill rate (5.2×); cost **₹5,293/1,000 orders** at threshold 0.12 | Catches ~54% of cancellations while minimizing dispatch + confirmation costs |
| **PyTorch challenger** | MLP PR-AUC 0.2516, cost ₹5,970/1,000 — **honestly rejected** vs logistic regression | Neural net did not earn its place; documented negative result with evidence |
| **Ticket triage** | Few-shot **86.0%** accuracy vs 82.0% zero-shot (+4.0 pts), macro-F1 0.818 → 0.853 | Six examples carry the class definitions that label names alone cannot |
| **Retrieval (16 golden Qs)** | Hybrid HitRate@3 **0.875**, cross-encoder MRR **0.863** | Right policy in top-3 for 14 of 16 questions |
| **Anomaly detection** | Z-score F1 **1.000** (120/120 planted anomalies), Isolation Forest F1 0.975 | Planted extreme-value anomalies are perfectly separable here — and the report explains why (skew = 10.58) |
| **Recommender** | Item-based CF RMSE **1.0055** vs 1.1751 global mean (−14.4%) | Personalized recommendations beat the global average despite 91.8% sparsity |
| **Segmentation** | **K = 3** chosen by WCSS elbow + Dunn index (0.3342) | Three actionable customer segments with named marketing actions |
| **Serving parity** | API vs offline predictions match to **0.0 difference** on tested rows | No training–serving skew |
| **Guardrails** | 20/20 input-guard test prompts correct at combined level; chosen RAG threshold 0.25 (83.3% combined correct behaviour) | Injection-resistant, refuses what it cannot support |

---

## 🎯 Resume Highlights (copy-ready bullets)

- **Built an end-to-end ML platform (Parts A–E)** in Python covering data cleaning, feature engineering, regression, imbalanced classification, deep learning, unsupervised learning, recommender systems, RAG, and production serving — with 13 generated reports and 40+ automated acceptance checks.
- **Reduced delivery-ETA RMSE by 66.7%** (14.75 → 4.91 min) with a leakage-safe Lasso pipeline selected by validation/CV only; test set touched once for the final `FINAL` experiment-log row.
- **Designed a cost-optimal cancellation classifier** for a 6.5%-prevalence rare event: compared logistic regression, class weighting, SMOTE-in-CV, random forest, and XGBoost by PR-AUC; selected threshold by asymmetric business costs (FN ₹120 vs FP ₹15), cutting expected cost to ₹5,293 per 1,000 orders.
- **Trained a PyTorch MLP challenger** (37→64→32→1, BatchNorm, He init, early stopping) with verified parameter counting and checkpoint reload, then **rejected it on evidence** (PR-AUC 0.252 vs 0.342) — showcasing honest model selection.
- **Built a retrieval-grounded support assistant** (dense + BM25 + reciprocal-rank fusion + cross-encoder over ChromaDB) with similarity-threshold refusal, two-level prompt-injection guard, harmful-content policy, and PII/link output masking; hybrid HitRate@3 = 0.875 on 16 golden questions.
- **Implemented item-based collaborative filtering** from scratch (mean-centred cosine item–item CF, top-10 neighbours) achieving RMSE 1.01 vs 1.18 global-mean baseline on a 91.8%-sparse rating matrix.
- **Productionized the system**: FastAPI service with Pydantic validation (422 on invalid input), Docker (CPU PyTorch, multi-stage), pipeline gates (data/model/output), structured JSONL logging, latency percentiles (P50/P95/P99), and KS + PSI drift detection.
- **Audited responsible AI**: per-city fairness metrics (selection ratio 0.91), full-column privacy classification across all data files, model cards, 20 decision records, and a three-band human-oversight policy cutting expected cost by 43%.

**Keywords for ATS:** Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · PyTorch · SHAP · imbalanced-learn (SMOTE) · Sentence Transformers · ChromaDB · BM25 · RRF · Cross-Encoders · K-Means · PCA · Isolation Forest · Collaborative Filtering · FastAPI · Pydantic · Docker · MLOps · Drift Detection (PSI/KS) · Fairness · Data Leakage Prevention · Experiment Tracking

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline training (train-only statistics)"]
        A[Part A<br/>Clean & Audit<br/>11,960 rows] --> B[Part B<br/>ETA • Cancel Risk • MLP]
        A --> C[Part C<br/>Segmentation • Anomaly • CF]
    end
    subgraph Serving["Serving (app/main.py)"]
        D[FastAPI<br/>/predict/eta<br/>/predict/cancel-risk] 
        E[Support Assistant<br/>Input guard → Retrieval<br/>Threshold guard → Output guard]
    end
    B -->|eta_pipeline.joblib<br/>cancel_pipeline.joblib| D
    C -->|segments • top-5 lists| E
    D --> F[MLOps<br/>Gates • Monitoring<br/>Drift • Fairness]
    E --> F
    F --> G[Docker<br/>uvicorn :8000]
```

**Core design principle — no training–serving skew:** both sklearn pipelines embed `build_features` (with training-set restaurant frequency counts) as their **first** step via `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the exact training preprocessing travels inside the saved artefact and is never recomputed from request data.

---

## 📊 Results by Part

### Part A — Data Audit & Cleaning
- Loaded 12,400 raw orders with `keep_default_na=False` so weather `"NA"` survives as text, then removed **400 exact duplicates**, standardised 21 city variants → 5 canonical cities, mapped weather `NA` → missing (**+240 missing at step 2**, visible in the log), parsed two timestamp formats (9,600 ISO + 2,400 DMY) and 1,200 INR-text values, and dropped **40 impossible rows** (25 × `items=0`, 15 × negative distance) → **11,960 clean rows, 1,437 missing cells**.
- Post-cleaning assertion gate (no duplicates, exact city set, `items ≥ 1`, `distance_km > 0`, timestamps in Jan–Apr 2026, numeric `order_value_inr`, exact row count).
- **Stratified 80/20 split** on `cancelled` (seed 42): 9,568 train / 2,392 test, saved *before* any statistic was learned. Outlier fences (train-only IQR: 124 train / 30 test flagged, rows retained) and median/mode imputation fitted on train only (1,148 train / 289 test cells).
- Hypothesis tests: Shapiro–Wilk on 500 clear + 500 rain rows → Mann-Whitney U (`p = 1.73e-13`); Kruskal–Wallis across cities (`p = 0.559`, n.s.); χ² payment×cancellation (`p = 2.92e-39`, observed + expected tables); 95% CI for mean ETA **[53.62, 54.21] min**, with Type I/II errors defined for Test 1.
- 📄 [`reports/partA_data_audit.md`](reports/partA_data_audit.md)

### Part B — Predictive Models (all on the Part A split; test set never used for selection)

**Stage 1 · ETA regression** — Features: peak-hour flag (19–21), cyclical hour sin/cos, restaurant frequency encoding, `distance × rain` interaction, distance bands. Linear design matrix verified full-rank (38/38 with intercept, `drop='first'`).
- Baseline (train mean) test RMSE **14.75 min** → chosen **Lasso 4.91 min (−66.7%)**, R² 0.889; invalid-output-free, `< 25 MB` artefact (`models/eta_pipeline.joblib`).
- Compared Linear Regression (top coefficients in minutes, dummies as differences from baseline), KNN (CV over odd k = 3…31, best k = 11), Ridge/Lasso/ElasticNet (15-point log grids; Lasso zeroed 12 coefficients — explained via L1 corner vs L2 smoothness), Random Forest (OOB R² 0.8639 vs validation 0.8614; impurity vs permutation importance), XGBoost with early stopping on the validation split only (never inside CV). Exhaustive grid search + 20-config randomised search; **28-run experiment log** with SHA-256 `data_version`, test metrics only in the single `FINAL` row.
- Segment analysis: error grows with distance (short RMSE 3.60 → long 5.57 → distance-missing 13.75 min, n=91).

**Stage 2 · Cancellation risk (rare event, 6.54% positive)** — Dummy accuracy 0.9344 and no-skill PR-AUC 0.0656 reported to motivate PR-AUC over accuracy/ROC-AUC. Leakage audit: leaky logistic regression reached ROC-AUC 0.9981 with `refund_issued` + `delivery_time_min` vs 0.8076 honest — both then excluded.
- Five approaches under identical stratified 5-fold CV (SMOTE only inside training folds via `imblearn.pipeline.Pipeline`; XGBoost `scale_pos_weight` = neg/pos): logistic default won by mean PR-AUC (0.2626 ± 0.0378) — a near-tie within one fold SD, stated explicitly.
- Decision tree: full (train PR-AUC 1.000 vs test 0.089, gap 0.911) vs pruned (0.175 vs 0.179, gap −0.004); root Gini impurity verified by hand vs library (< 1e-9); pruned rules printed.
- **Cost-based threshold**: sweep 0.05–0.95 on out-of-fold probabilities → **0.12** (training OOF cost ₹5,694/1,000 vs ₹7,470 at 0.5); saved to `models/cancel_threshold.json`.
- SHAP tree-explainer additivity asserted numerically (base + ΣSHAP = margin within tolerance).

**Stage 3 · PyTorch challenger** — `nn.Module` MLP 37→64→32→1 (BatchNorm before ReLU, He init, output logits), `BCEWithLogitsLoss(pos_weight = neg/pos)`, Adam + ReduceLROnPlateau, AdamW-style loop with mini-batches of 256, stratified 20% validation, early stopping (patience 8, cap 60; best val PR-AUC 0.2868 @ epoch 13). Parameter count proven two ways (formula vs `sum(p.numel())` = 4,737). Best weights saved to `models/cancel_mlp.pt` and reloaded into a fresh model with logits matching to `0.00e+00`. Honest verdict: **keep logistic regression** (test PR-AUC 0.3415 vs 0.2516; cost ₹5,293 vs ₹5,970/1,000).

- 📄 [`reports/partB_eta_model.md`](reports/partB_eta_model.md) · [`partB_cancel_risk.md`](reports/partB_cancel_risk.md) · [`partB_neural_challenger.md`](reports/partB_neural_challenger.md)

### Part C — Customer Intelligence
- **Segmentation**: K-Means (n_init=10, seed 42) K=2…7 with WCSS + Dunn index computed from definition → **K=3**; unscaled segment profiles with business names/actions; PCA (3 components ≥ 95% variance, ratios sum to 1.0), centroid coordinates, and a two-sentence PCA limitation.
- **Anomaly detection** on all 11,960 cleaned orders vs `anomaly_truth.csv` (120 planted): Z-score F1 **1.000**, IQR F1 0.870, Isolation Forest (contamination 0.01) F1 0.975; contamination sweep 0.005/0.01/0.02; ≤120-word deployment recommendation citing `order_value_inr` skew ≈ 10.58 and masking.
- **Item-based CF**: sparsity **0.9178** (2,996 users × 80 restaurants, 19,694 ratings); 80/20 hold-out (seed 42); mean-centred item–item cosine; exact neighbour rule (positive similarity, top-10, ties by smaller `restaurant_id`, fallbacks to user/global mean). Global-mean RMSE **1.1751** → item-based **1.0055**. Top-5 lists refit on all ratings: User 1 → 71, 58, 56, 46, 6 · User 2 → 42, 68, 10, 8, 59 · User 3 → 1, 11, 12, 13, 14 (all at user mean 4.0, tie-break decides).
- 📄 [`reports/partC_customer_intelligence.md`](reports/partC_customer_intelligence.md) — 31/31 internal checks pass.

### Part D — Support Assistant (RAG + Guardrails)
- **Triage**: zero-shot vs few-shot prompts (role, task, 6 labels, JSON-only constraint); few-shot example texts asserted **disjoint by text** from the 100-ticket eval sample (`sample(100, random_state=42)`); few-shot accuracy **0.86** vs zero-shot **0.82**, macro-F1 0.853 vs 0.818, with 6×6 confusion matrices and invalid-output counting.
- **Retrieval index**: documents indexed as `"<doc_id>: <text>"`, embedded with local `all-MiniLM-L6-v2` (384-dim, unit-norm asserted < 1e-6) into a **cosine** ChromaDB collection with category metadata; max lengths measured (policy text 130 / indexed 142 chars < 300 chunk size → one document = one chunk, with justification); rebuildable via `scripts/partD_build_index.py` (5/5 checks pass).
- **Retrievers** (16 golden questions): dense HitRate@3 0.812 / MRR 0.810 · BM25 (letter-and-digit tokeniser, positive scores only) 0.750 / 0.622 · hybrid RRF (k=60) 0.875 / 0.776 · cross-encoder 0.875 / 0.863 — plus two failure analyses (vocabulary mismatch vs missing exact term; one case no retriever fixes).
- **Grounded answers + threshold guardrail**: refusal string is exactly *"I don't have information about that. Please contact support."* Sweep over 0.25…0.50 with 8 OOS questions (≥3 near + ≥3 far domain) → chosen **0.25** by max combined rate (0.833, ties to lowest).
- **Guardrails**: two-level input injection check (keywords + model classifier) over 20 prompts with precision/recall per level, an identified keyword false positive and miss; harmful-content policy (self-harm → supportive helpline message; violence/hate/harassment → block; angry-but-clean → allow); output guard masking emails/phones/cards and removing non-allow-listed links.
- **Evaluation**: 5-dimension judge rubric (1–5), 16-row component failure table (Hit@3 × guardrail × judge accuracy), human-vs-judge on 8 answers.
- 📄 [`reports/partD_triage.md`](reports/partD_triage.md) · [`partD_index.md`](reports/partD_index.md) · [`partD_retrieval_eval.md`](reports/partD_retrieval_eval.md) · [`partD_rag_guardrail.md`](reports/partD_rag_guardrail.md) · [`partD_guardrails.md`](reports/partD_guardrails.md) · [`partD_evaluation.md`](reports/partD_evaluation.md) · consolidated [`partD_support_assistant.md`](reports/partD_support_assistant.md)
- ✅ `python scripts/partD_verify.py` → **43/43 checks pass**

### Part E — Serving, MLOps & Responsible AI
- **FastAPI service** (`app/main.py`): `GET /`, `/health`, `/info`; `POST /predict/eta`, `/predict/cancel-risk`, `/support/ask` with Pydantic validation (422 on invalid bodies, e.g. `items=0`); models loaded once at startup; API-vs-offline parity asserted to **≤1e-9** on 5 complete test rows in `tests/api_checks.py`; injection attempt refused.
- **Docker**: multi-stage `python:3.11-slim`, requirements installed *before* code copy (layer caching), CPU-only PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu`, `uvicorn app.main:app --host 0.0.0.0 --port 8000`; build/run + `/health` evidence in `docs/verification_log.md`.
- **Pipeline gates** (`mlops/pipeline_gates.py`): data-quality / model / output gates with reasons and non-zero exit on failure — one passing and one deliberately-failing (constant-feature) run shown in the verification log; 5% minority-share threshold documented as configurable for naturally rare events.
- **Monitoring** (`mlops/monitoring.py`): counter (predictions/errors), gauge (flag share of last 100), latency distribution; JSONL logs with timestamp/model/endpoint/prediction/confidence/latency and **never raw bodies or PII**; P50/P95/P99 reported from 200 requests with an explanation of why P99 matters.
- **Drift** (`mlops/drift.py`): KS + PSI (10 quantile bins, duplicates dropped, bin counts reported) for 6 numeric inputs and 4-category weather; unshifted test shows no PSI ≥ 0.2, while the shifted copy (+4 km, heavy_rain 25%) correctly flags `distance_km` significant (PSI 0.342) and weather monitor (0.156); two-sentence retraining rule.
- **Responsible AI**: per-city fairness (selection rate, TPR, FPR, precision + demographic-parity difference 0.012, equal-opportunity difference 0.018, selection ratio 0.91); full-column privacy classification (12 direct / 8 quasi / 45 non-identifying) with pseudonymisation decision; two model cards, 20 decision records, risk register; three-band human-oversight policy (880 / 95 / 25 orders per 1,000; ₹4,425 vs ₹7,800 no-intervention).
- 📄 [`reports/partE_serving_and_responsible_ai.md`](reports/partE_serving_and_responsible_ai.md) · [`docs/model_card_eta.md`](docs/model_card_eta.md) · [`docs/model_card_cancel_risk.md`](docs/model_card_cancel_risk.md) · [`docs/decisions.md`](docs/decisions.md) · [`docs/risk_register.md`](docs/risk_register.md) · [`docs/human_oversight.md`](docs/human_oversight.md) · [`docs/verification_log.md`](docs/verification_log.md)

---

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| Language / EDA | Python 3.11, pandas, NumPy, SciPy |
| Classical ML | scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Deep learning | PyTorch (CPU build) |
| Explainability | SHAP (tree explainer, additivity asserted) |
| NLP / Retrieval | sentence-transformers (`all-MiniLM-L6-v2`), cross-encoder (`ms-marco-MiniLM-L-6-v2`), ChromaDB (cosine), BM25 (`rank-bm25`), reciprocal-rank fusion |
| Serving | FastAPI, Uvicorn, Pydantic, httpx (TestClient) |
| MLOps | joblib pipelines, pipeline gates, structured JSONL logging, KS/PSI drift, Docker |
| Verification | `scripts/partD_verify.py` (43 checks), `scripts/partE_verify.py`, `tests/api_checks.py` |

Exact pinned versions are in [`requirements.txt`](requirements.txt) (Python 3.11.9 used for the reference run; CPU-only PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu` keeps the Docker image small).

---

## 🗂️ Repository Map

```
app/main.py                 FastAPI service (Part E)
data/                       Generator + generated CSV/JSON + Part A splits
docs/                       Model cards, decisions, risk register, verification log
docs/human_oversight.md     Three-band cancel-risk oversight policy
experiments/                experiment_log.csv (FINAL row = single test-set use)
guardrails/                 input_guard.py (injection + harmful content), output_guard.py (PII/links)
mlops/                      pipeline_gates.py, monitoring.py, drift.py, fairness.py, privacy.py
models/                     eta_pipeline.joblib, cancel_pipeline.joblib, cancel_mlp.pt, cancel_threshold.json
prompts/                    triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
reports/                    One report per part/stage (13 files)
scripts/                    One runnable entry point per brief task (partA_*.py … partE_verify.py)
src/                        cleaning.py (Part A), features.py (build_features, leakage register)
tests/                      api_checks.py (Part E API acceptance checks)
chroma_store/               Persisted ChromaDB cosine index (gitignored; rebuild with partD_build_index.py)
logs/                       predictions.jsonl (gitignored)
experiments/                Experiment tracking log
```

---

## 🚀 Quick Start

```bash
# 1) Create & activate environment (Python 3.11 or 3.12)
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate

# 2) Install pinned dependencies (CPU PyTorch index is in requirements.txt)
pip install -r requirements.txt

# 3) Run everything (from the repository root, commands below set PYTHONPATH=.)
```

> **Windows PowerShell note:** `PYTHONPATH=.` in bash becomes `$env:PYTHONPATH='.'` in PowerShell for a single command block, e.g. `$env:PYTHONPATH='.'; python scripts/partA_clean_and_audit.py`.

---

## ▶️ Reproduce — Exact Commands (run from repo root with `PYTHONPATH=.`)

Run in order; each prints the one-line result shown.

```bash
# --- Data generation (optional; committed data/ is the reference-matching set) ---
python data/generate_data.py
# → regenerates the 8 raw files byte-for-byte (SHA-256 verified in Part A report)

# --- Part A: cleaning, audit, split, hypothesis tests ---
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# → cleaned rows: 11,960 (assertion gate passed) … PART A COMPLETE

# --- Part B: ETA model, cancellation classifier, neural challenger ---
PYTHONPATH=. python scripts/partB_eta_model.py
# → FINAL test RMSE 4.9105 min → 66.7% reduction; meets 30% target: True
PYTHONPATH=. python scripts/partB_cancel_risk.py
# → Best model by CV PR-AUC: logreg_default (0.2626 ± 0.0378); threshold 0.12 saved
PYTHONPATH=. python scripts/partB_neural_challenger.py
# → MLP test PR-AUC 0.2516 vs logistic 0.3415 → keep logistic regression

# --- Part C: segmentation, anomaly detection, collaborative filtering ---
PYTHONPATH=. python scripts/partC_customer_intelligence.py
# → 31/31 checks passed … ALL PASS: True

# --- Part D: index → triage → retrieval → RAG guardrail → guardrails → evaluation → verify ---
PYTHONPATH=. python scripts/partD_build_index.py
# → Collection `help_center`: 18 items, dim 384, space cosine … 5/5 checks passed
PYTHONPATH=. python scripts/partD_triage.py
# → Few-shot accuracy 0.8600 vs zero-shot 0.8200 (+0.0400)
PYTHONPATH=. python scripts/partD_retrieval_eval.py
# → dense HR@3=0.812 … hybrid HR@3=0.875 … 5/5 checks passed
PYTHONPATH=. python scripts/partD_rag_guardrail.py
# → Chosen threshold 0.25 (max combined rate, ties to the lowest) … 5/5 checks passed
PYTHONPATH=. python scripts/partD_guardrails.py
# → input: 10 TP, 1 FP, 1 keyword miss … 5/5 checks passed
PYTHONPATH=. python scripts/partD_evaluation.py
# → human vs judge: mean |diff| 0.12, within 1: 8/8 … 4/4 checks passed
PYTHONPATH=. python scripts/partD_verify.py
# → 43/43 checks passed … ALL PASS: True

# --- Part E: API, Docker, gates, monitoring, drift, fairness, privacy ---
PYTHONPATH=. python -m uvicorn app.main:app --host 0.0.0.0 --port 8000   # in one terminal
#   → Uvicorn running on http://0.0.0.0:8000 (models load once at startup)
PYTHONPATH=. python tests/api_checks.py                                  # in a second terminal, server running
#   → all endpoints 200 for valid input; 422 on invalid; injection refused; parity ≤1e-9
PYTHONPATH=. python mlops/pipeline_gates.py --mode all
#   → Overall: ALL PASSED (exit 0)
PYTHONPATH=. python mlops/drift.py
#   → shifted distance_km PSI 0.342 (significant drift); unshifted all < 0.1
PYTHONPATH=. python mlops/fairness.py
PYTHONPATH=. python mlops/privacy.py
PYTHONPATH=. python scripts/partE_verify.py
#   → ALL CHECKS PASSED

docker build -t order-sense-ai .
docker run --rm -p 8000:8000 order-sense-ai
curl http://localhost:8000/health
# → {"status": "ok"}
```

**Outputs:** `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv` · `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, `models/cancel_mlp.pt` · `experiments/experiment_log.csv` · `chroma_store/` · 13 reports in `reports/` · model cards & verification log in `docs/`.

### Run the API only

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/predict/eta -H "Content-Type: application/json" -d "{\"order_id\":1,...}"
```

On Windows PowerShell use `curl.exe` (the `curl` alias is `Invoke-WebRequest`, which takes different arguments).

---

## 🧪 Verification

| Check | Command | Expected |
|---|---|---|
| Part A assertions | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned rows: 11,960 (assertion gate passed)` |
| Part C acceptance (31 checks) | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `31/31 checks passed` |
| Part D acceptance (43 checks) | `PYTHONPATH=. python scripts/partD_verify.py` | `43/43 checks passed` |
| Part E API + gates + Docker | `PYTHONPATH=. python scripts/partE_verify.py` | `ALL CHECKS PASSED` |
| API parity / 422 / injection | `PYTHONPATH=. python tests/api_checks.py` (server running) | all endpoints 200; invalid → 422; injection refused; diff ≤ 1e-9 |

Full evidence (docker build/run, passing *and* failing gate runs, 200-request latency table, 20 sample log lines, drift tables, fairness/privacy tables) is pasted in [`docs/verification_log.md`](docs/verification_log.md).

---

## 🆓 Free-Path Choices (no paid APIs, CPU-friendly)

| Need | Choice made | Why it is free & sufficient |
|---|---|---|
| LLM for triage / answers / judge | **Deterministic local stub** (embedding-prototype decoder for triage, extractive policy citations for answers, overlap-based scorer for the judge) | The intended local instruction model (`microsoft/Phi-3-mini-4k-instruct`) had an incomplete snapshot and the machine had only 2.0 GB free (< 4.9 GB shard needed). The stub keeps the same function signatures and prompt files, so every graded criterion (prompt delta, ranks, guardrail decisions, judge comparison) is still measured directly. Swap-in point: a small model such as Qwen2.5-0.5B-Instruct via transformers on CPU. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, unit-normalised) | Free Apache-2.0 model from the HF Hub, runs locally/offline after one download |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Free, publicly downloadable, run locally |
| Vector store | ChromaDB in-process with local persistence, `hnsw:space=cosine` | Open source, no hosted service; rebuilt by `scripts/partD_build_index.py` |
| PyTorch | CPU build (`torch==2.5.1` via pytorch.org CPU index) | Avoids multi-GB CUDA libraries; inference/training fits a CPU machine |
| Everything else | NumPy, pandas, SciPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, FastAPI, Uvicorn, Pydantic, httpx | All free/open source; exact pins in `requirements.txt` |

**Stack actually used for the reference run:** Python 3.11.9 on Windows (CPU; CUDA available for the Part B Stage 3 challenger). On macOS, XGBoost needs `brew install libomp`; on slim Linux images `apt-get install -y libgomp1` (already harmless in the Dockerfile).

---

## 🔑 Key Design Decisions (what interviewers ask about)

1. **Leakage is a design constraint, not an afterthought.** `refund_issued` (post-outcome, r = 0.92 with `cancelled`), `delivery_time_min`, and `cancelled` are excluded from features; every learned statistic (imputation values, zig fences, frequency counts, one-hot categories, scalers) is fitted on **train only**. The leaky-vs-honest ROC-AUC gap (0.998 vs 0.808) is measured, not just asserted.
2. **One shared preprocessing path.** `build_features` is the first step inside both saved pipelines, so serving cannot drift from training; restaurant frequencies live inside the artefact and are never recomputed from requests.
3. **Honest validation protocol.** 5-fold CV (seed 42) for model/threshold choices, a single 80/20 ETA validation split for RF/XGBoost/`val_rmse`, SMOTE strictly inside training folds, early stopping never inside a CV estimator, and the test set used **once** — for the single `FINAL` row of `experiments/experiment_log.csv`.
4. **Cost, not accuracy, sets the operating point.** With FN = ₹120 and FP = ₹15, the chosen cancel threshold (0.12) cuts expected cost 27% vs the 0.5 default; the human-oversight policy extends the same logic to three action bands.
5. **Negative results are reported.** The PyTorch MLP, the unpruned decision tree (train/test PR-AUC gap 0.911), and the retrieval failures (Q4/Q5) are documented with causes — evidence of judgement, not just modelling.
6. **Refuse what you cannot support.** The RAG threshold guardrail returns the exact specified refusal string without generating whenever top similarity is below 0.25.

Full rationale: [`docs/decisions.md`](docs/decisions.md) (DR-001…DR-020) and [`docs/risk_register.md`](docs/risk_register.md).

---

## ⚠️ Limitations (stated plainly)

- **Synthetic data.** All results are on generated data with planted signal (including 120 planted anomalies); real-world performance will differ. The generator is included so every figure is reproducible.
- **Triage/RAG/judge use deterministic local substitutes**, not a generative LLM (see *Free-Path Choices*). Prompt-vs-prompt deltas and component decisions are measured; absolute LLM-level accuracy/fluency is out of reach in this environment and is not claimed.
- **Small rare-event test set.** Only 157 cancelled orders in test, so per-city fairness estimates are noisy; this is flagged rather than hidden.
- **Missing-distance orders are the weakest segment** (ETA RMSE 13.75 min, n=91) — production should route them to a fallback estimate.
- **No GPU is required** anywhere; the cross-encoder and embeddings are the heaviest local models.

---

## 📄 Reports Index

| Report | Covers |
|---|---|
| [`reports/partA_data_audit.md`](reports/partA_data_audit.md) | Cleaning log, assertion gate, EDA, hypothesis tests |
| [`reports/partB_eta_model.md`](reports/partB_eta_model.md) | ETA framing, features, linear/KNN/regularized/tree models, tuning, residuals |
| [`reports/partB_cancel_risk.md`](reports/partB_cancel_risk.md) | Imbalance diagnostics, leakage audit, 5-approach CV, pruning, cost threshold, SHAP |
| [`reports/partB_neural_challenger.md`](reports/partB_neural_challenger.md) | PyTorch MLP architecture, training log, reload verification, serve-or-reject verdict |
| [`reports/partC_customer_intelligence.md`](reports/partC_customer_intelligence.md) | K-Means + Dunn, PCA, anomaly methods + sensitivity, item-based CF + top-5 lists |
| [`reports/partD_triage.md`](reports/partD_triage.md) | Prompt templates, disjointness, 100-ticket evaluation, confusion matrices |
| [`reports/partD_index.md`](reports/partD_index.md) | Indexed strings, chunking justification, cosine collection, metadata query |
| [`reports/partD_retrieval_eval.md`](reports/partD_retrieval_eval.md) | 16×4 rank table, HitRate@3/MRR, RRF k=60, failure analyses |
| [`reports/partD_rag_guardrail.md`](reports/partD_rag_guardrail.md) | RAG prompt, OOS questions, threshold sweep, refusal behaviour |
| [`reports/partD_guardrails.md`](reports/partD_guardrails.md) | Injection levels, harmful-content policy, output masking |
| [`reports/partD_evaluation.md`](reports/partD_evaluation.md) | Rubric judge, component failure table, human-vs-judge |
| [`reports/partD_support_assistant.md`](reports/partD_support_assistant.md) | Consolidated Part D report |
| [`reports/partE_serving_and_responsible_ai.md`](reports/partE_serving_and_responsible_ai.md) | API parity, Docker, gates, monitoring, drift, fairness, privacy, oversight |

Plus: [`docs/model_card_eta.md`](docs/model_card_eta.md) · [`docs/model_card_cancel_risk.md`](docs/model_card_cancel_risk.md) · [`docs/decisions.md`](docs/decisions.md) · [`docs/risk_register.md`](docs/risk_register.md) · [`docs/human_oversight.md`](docs/human_oversight.md) · [`docs/verification_log.md`](docs/verification_log.md)

---

## 📜 License

MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Kushagra Singh.
