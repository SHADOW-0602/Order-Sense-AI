# Order-Sense-AI - Order Intelligence Platform

Delivery-ETA prediction, cancellation-risk scoring and a retrieval-grounded support
assistant, built on a deliberately dirty synthetic food-delivery dataset.

## Status

| Part | Scope | State |
|---|---|---|
| A | Data audit, cleaning, splits | complete - `reports/partA_data_audit.md` |
| B | ETA regression, cancellation classifier, PyTorch challenger | stages 1-3 complete - `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md` |
| C | Customer segmentation, anomaly detection, recommendations | complete - `reports/partC_customer_intelligence.md` |
| D | Support assistant: triage, retrieval, guardrails | complete - `reports/partD_triage.md`, `reports/partD_index.md`, `reports/partD_retrieval_eval.md`, `reports/partD_rag_guardrail.md`, `reports/partD_guardrails.md`, `reports/partD_evaluation.md` |
| E | Serving, monitoring, fairness, Docker | pending |

## Data provenance

The reference facts reproduce exactly: **12,400** raw orders, **400** exact duplicates,
**12,000** unique orders, cancellation rate **0.0653** (784 / 12,000), **25** zero-item and
**15** negative-distance rows dropped, **11,960** cleaned rows with **1,437** missing
cells, split **9,568 / 2,392** (80/20, stratified on `cancelled`, seed 42). Task 4
flags **124** train / **30** test value outliers with training-only IQR fences and imputes
missing cells with train medians / the train weather mode.

Re-running `python data/generate_data.py` reproduces all eight files byte-for-byte (SHA-256 verified in `reports/partA_data_audit.md`).

## Reproduce Part A

```bash
# optional: regenerate the raw data (see the provenance note above)
python data/generate_data.py

# clean, audit, split and write the report (assertions are the test)
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

Outputs: `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`,
`data/test_imputed.csv`, `reports/partA_data_audit.md`.

## Reproduce Part B Stage 1

```bash
# fits, validates, logs 28 runs, saves the pipeline and writes the report
PYTHONPATH=. python scripts/partB_eta_model.py
```

Outputs: `reports/partB_eta_model.md`, `experiments/experiment_log.csv`,
`models/eta_pipeline.joblib`. Takes a few minutes (random-forest CV).

## Reproduce Part B Stage 2

```bash
# five approaches, cost-based threshold, SHAP and the report
PYTHONPATH=. python scripts/partB_cancel_risk.py
```

Outputs: `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`,
`models/cancel_threshold.json`.

## Reproduce Part B Stage 3

```bash
# needs the Stage 2 artefacts; trains the MLP in under a minute on CPU
PYTHONPATH=. python scripts/partB_neural_challenger.py
```

Outputs: `reports/partB_neural_challenger.md`, `models/cancel_mlp.pt`.

## Reproduce Part C

```bash
# K-Means (K = 2..7) with WCSS + Dunn, segment profiles and PCA, three anomaly
# rules with an isolation-forest sweep, and item-based CF with top-5 lists
PYTHONPATH=. python scripts/partC_customer_intelligence.py
```

Outputs: `reports/partC_customer_intelligence.md`. Runs in well under a minute and
ends with a 30-check verifier over the report's acceptance criteria; the process
exits non-zero if any check fails.

## Reproduce Part D

```bash
# 1. triage: zero-shot vs few-shot, disjointness and 100-ticket sample asserted
PYTHONPATH=. python scripts/partD_triage.py

# 2. rebuild chroma_db/ from help_center.json (cosine, 384-d, unit length)
PYTHONPATH=. python scripts/partD_build_index.py

# 3. dense / BM25 / hybrid (RRF k=60) / cross-encoder over the 16 golden questions
PYTHONPATH=. python scripts/partD_retrieval_eval.py

# 4. similarity-threshold sweep, chosen threshold and the exact refusal string
PYTHONPATH=. python scripts/partD_rag_guardrail.py

# 5. two-level input screen (20 prompts), harmful content, output masking
PYTHONPATH=. python scripts/partD_guardrails.py

# 6. rubric judge over the 16 answers plus the 8-answer human comparison
PYTHONPATH=. python scripts/partD_evaluation.py

# every acceptance criterion, read back from the files on disk
PYTHONPATH=. python scripts/partD_verify.py
```

Outputs: the six `reports/partD_*.md` files, `chroma_db/`, and
`data/partD_retrieval_results.json` / `data/partD_answers.json`. Step 1 needs no
GPU; steps 2-6 run in well under a minute on CPU. `partD_verify.py` exits non-zero
if any criterion fails.

**Decoder note.** The brief allows a local model, but the only instruction model
cached on this machine (`Phi-3-mini-4k-instruct`) has an incomplete snapshot and the
disk has 2.0 GB free, short of the 4.9 GB shard still missing. The prompts are
therefore executed by a deterministic decoder built on the local
`sentence-transformers/all-MiniLM-L6-v2` embeddings: for triage the prompt's own
category names and example tickets become the class prototypes, and the answers in
tasks 4 and 6 are extractive policy citations. Absolute LLM-level scores are
correspondingly out of reach; the prompt-versus-prompt delta, the retrieval ranks,
the guardrail decisions and the judge comparisons are all measured directly.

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
chroma_db/       vector index, rebuilt by scripts/partD_build_index.py (gitignored)
```

## Key conventions

- The test split is used **once**, for the single `FINAL` row of
  `experiments/experiment_log.csv`.
- `refund_issued` is a post-outcome leak: audited, never a feature.
- `prep_time_min` and `rider_load` are quote-time known and stay in the feature list.
- The Part A split is 80/20, stratified on `cancelled`, seed 42; every learned
  statistic (outlier fences, imputation values, EDA summaries) uses train only.
- The ETA validation split is 80/20 with seed 42, separate from the train/test split.
