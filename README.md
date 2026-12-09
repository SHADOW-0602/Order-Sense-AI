# Order-Sense-AI - Order Intelligence Platform

Delivery-ETA prediction, cancellation-risk scoring and a retrieval-grounded support
assistant, built on a deliberately dirty synthetic food-delivery dataset.

## Status

| Part | Scope | State |
|---|---|---|
| A | Data audit, cleaning, splits | complete - `reports/partA_data_audit.md` |
| B | ETA regression, cancellation classifier, PyTorch challenger | complete - `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md` |
| C | Customer segmentation, anomaly detection, recommendations | complete - `reports/partC_customer_intelligence.md` |
| D | Support assistant: triage, retrieval, guardrails, evaluation | complete - `reports/partD_triage.md`, `reports/partD_index.md`, `reports/partD_retrieval_eval.md`, `reports/partD_rag_guardrail.md`, `reports/partD_guardrails.md`, `reports/partD_evaluation.md` |
| E | Serving, monitoring, drift, fairness, privacy, Docker | complete - `docs/verification_log.md`, `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`, `docs/human_oversight.md`, `docs/risk_register.md` |

## Data provenance

The reference facts reproduce exactly: **12,400** raw orders, **400** exact duplicates,
**12,000** unique orders, cancellation rate **0.0653** (784 / 12,000), **25** zero-item and
**15** negative-distance rows dropped, **11,960** cleaned rows with **1,437** missing
cells, split **9,568 / 2,392** (80/20, stratified on `cancelled`, seed 42). Task 4
flags **124** train / **30** test value outliers with training-only IQR fences and imputes
missing cells with train medians / the train weather mode.

Re-running `python data/generate_data.py` reproduces all eight files byte-for-byte (SHA-256 verified in `reports/partA_data_audit.md`).

## Reproduce Parts A–E

```bash
# Part A: generate raw data, clean, audit, split and write the report
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py

# Part B: ETA regression, cancellation-risk classifier, neural challenger
PYTHONPATH=. python scripts/partB_eta_model.py
PYTHONPATH=. python scripts/partB_cancel_risk.py
PYTHONPATH=. python scripts/partB_neural_challenger.py

# Part C: customer segmentation, anomaly detection, collaborative filtering
PYTHONPATH=. python scripts/partC_customer_intelligence.py

# Part D: index, triage, retrieval eval, RAG guardrail, guardrails, evaluation
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_verify.py

# Part E: API, MLOps gates, drift, fairness, privacy, verification
PYTHONPATH=. python mlops/pipeline_gates.py --mode all
PYTHONPATH=. python scripts/partE_verify.py
```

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
- The Part A split is 80/20, stratified on `cancelled`, seed 42; every learned
  statistic (outlier fences, imputation values, EDA summaries) uses train only.
- The ETA validation split is 80/20 with seed 42, separate from the train/test split.
