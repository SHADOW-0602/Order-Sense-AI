#!/usr/bin/env python
"""Verify every Part D acceptance criterion against the files on disk.

The checks read the reports, the prompt files and the JSON artefacts - not the
in-memory strings the generators used - so a formatting or write bug fails here.
Exits non-zero if any check fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from partD_common import CHROMA_DIR, DATA_DIR, LABELS, PROMPTS_DIR, REFUSAL_TEXT, REPORTS_DIR

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))


def read(name: str) -> str:
    return (REPORTS_DIR / name).read_text(encoding="utf-8")


def section(text: str, heading: str) -> str:
    """Lines from a '## heading' up to the next '## '."""
    start = text.find(heading)
    if start == -1:
        return ""
    rest = text[start + len(heading):]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def table_rows(block: str, min_cells: int = 1) -> list[list[str]]:
    rows = []
    for line in block.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        if len(cells) < min_cells:
            continue
        rows.append(cells)
    return rows[1:] if rows else []  # drop the header row


def load(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# 1. triage
# --------------------------------------------------------------------------- #
def verify_triage() -> None:
    zero = (PROMPTS_DIR / "triage_zero_shot.txt").read_text(encoding="utf-8")
    few = (PROMPTS_DIR / "triage_few_shot.txt").read_text(encoding="utf-8")
    report = read("partD_triage.md")

    for name, template in (("zero-shot", zero), ("few-shot", few)):
        check(f"triage: {name} prompt lists all six categories",
              all(label in template for label in LABELS))
        check(f"triage: {name} prompt fixes the JSON output format",
              '{"category"' in template and "{{ticket_text}}" in template)

    examples = re.findall(r'^Ticket: "(.*)"\s*$', few, flags=re.MULTILINE)
    check("triage: few-shot prompt has six example tickets", len(examples) == 6, f"{len(examples)}")

    # the evaluation sample is re-drawn here, independently of the generator
    import pandas as pd

    frame = pd.read_csv(DATA_DIR / "tickets.csv")
    sample = frame.sample(n=100, random_state=42)
    eval_texts = [t.lower().strip() for t in sample["text"]]
    exact = [e for e in examples if e.lower().strip() in eval_texts]
    substring = [e for e in examples if any(e.lower().strip() in t for t in eval_texts)]
    check("triage: few-shot examples absent from the eval sample by text",
          not exact and not substring, f"{len(exact)} exact, {len(substring)} substring")
    check("triage: evaluation uses exactly the 100 sampled tickets",
          len(sample) == 100 and "exactly **100**" in report,
          f"n={len(sample)}")

    check("triage: both metric blocks present",
          report.count("**Accuracy (all 100 tickets, invalid counted wrong)**") == 2)
    check("triage: both confusion matrices present",
          report.count("**Confusion matrix") == 2)
    invalids = re.findall(r"\*\*Invalid outputs\*\*: (\d+)", report)
    check("triage: invalid outputs counted for both prompts",
          len(invalids) == 2 and all(v.isdigit() for v in invalids), f"{invalids}")


# --------------------------------------------------------------------------- #
# 2. index
# --------------------------------------------------------------------------- #
def verify_index() -> None:
    report = read("partD_index.md")
    docs = load("help_center.json")
    max_text = max(len(d["text"]) for d in docs)
    max_indexed = max(len(f"{d['doc_id']}: {d['text']}") for d in docs)

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("help_center")
    stored = collection.get(include=["documents", "embeddings"])
    documents = stored["documents"]
    embeddings = stored["embeddings"]

    check("index: every stored string is '<doc_id>: <text>'",
          all(doc.startswith(f"{doc_id}: ") for doc, doc_id in zip(documents, stored["ids"])))
    check("index: collection uses cosine distance",
          collection.metadata.get("hnsw:space") == "cosine")
    check("index: collection count is 18 and reported",
          collection.count() == 18 and "holds **18** items" in report)
    check("index: embedding dimension assertion passes and is documented",
          len(embeddings[0]) == 384 and "| 384 |" in report)
    norms = [sum(v * v for v in row) ** 0.5 for row in embeddings]
    check("index: unit-length assertion passes",
          max(abs(n - 1.0) for n in norms) < 1e-6)
    check("index: chunking cites the measured maxima (text and indexed string)",
          str(max_text) in report and str(max_indexed) in report,
          f"{max_text}/{max_indexed}")
    check("index: one metadata-filtered query is shown",
          "where={\"category\": \"RF\"}" in report and "| rank | doc_id | similarity |" in report)
    check("index: builder rebuilds the store",
          "shutil.rmtree" in (PROJECT_ROOT / "scripts" / "partD_build_index.py").read_text())


# --------------------------------------------------------------------------- #
# 3. retrieval
# --------------------------------------------------------------------------- #
def verify_retrieval() -> None:
    report = read("partD_retrieval_eval.md")
    ranks = table_rows(section(report, "## 3.1"), min_cells=5)
    metrics = table_rows(section(report, "## 3.2"), min_cells=3)

    check("retrieval: rank table has 16 rows", len(ranks) == 16, f"{len(ranks)}")
    check("retrieval: rank table has four retriever columns",
          "| question | dense | bm25 | hybrid | cross_encoder |" in report
          and all(len(row) == 5 for row in ranks))

    recomputed = {}
    for column, name in enumerate(["dense", "bm25", "hybrid", "cross_encoder"], start=1):
        parsed = [int(r[column]) if r[column].isdigit() else "miss" for r in ranks]
        hr3 = sum(1 for r in parsed if isinstance(r, int) and r <= 3) / 16
        mrr = sum(1.0 / r for r in parsed if isinstance(r, int)) / 16
        recomputed[name] = (hr3, mrr)

    reported = {row[0]: (float(row[1]), float(row[2])) for row in metrics}
    consistent = all(
        abs(recomputed[n][0] - reported[n][0]) <= 0.0006
        and abs(recomputed[n][1] - reported[n][1]) <= 0.0006
        for n in recomputed
    )
    check("retrieval: HR@3 and MRR are consistent with the rank table", consistent,
          "; ".join(f"{n} {recomputed[n][0]:.3f}/{recomputed[n][1]:.3f}" for n in recomputed))

    source = (PROJECT_ROOT / "scripts" / "partD_retrieval_eval.py").read_text()
    check("retrieval: BM25 tokeniser is letter-and-digit",
          "[a-z0-9]+" in source and "[a-z0-9]+" in report)
    check("retrieval: fusion uses k = 60", "RRF_K = 60" in source and "k = 60" in report)
    check("retrieval: two failure analyses present",
          len(re.findall(r"^### Q\d+", report, flags=re.MULTILINE)) == 2)


# --------------------------------------------------------------------------- #
# 4. threshold guardrail
# --------------------------------------------------------------------------- #
def verify_guardrail() -> None:
    report = read("partD_rag_guardrail.md")
    rows = table_rows(section(report, "## 4.4"), min_cells=6)
    oos = load("oos_questions.json")

    check("guardrail: sweep table has six rows",
          len(rows) == 6 and [r[0] for r in rows] == ["0.25", "0.30", "0.35", "0.40", "0.45", "0.50"])

    combined_ok = True
    for row in rows:
        answered = int(row[1].split("/")[0])
        refused = int(row[3].split("/")[0])
        combined_ok &= abs((answered + refused) / 24 - float(row[5])) <= 0.0006
    check("guardrail: in-scope share, refusal share and combined rate agree", combined_ok)

    check("guardrail: out-of-scope file has at least 3 near and 3 far",
          sum(1 for q in oos if q["type"] == "near_domain") >= 3
          and sum(1 for q in oos if q["type"] == "far_domain") >= 3)

    expected = "I don't have information about that. Please contact support."
    check("guardrail: refusal text is the exact specified string",
          REFUSAL_TEXT == expected and expected in report)

    best = max(float(r[5]) for r in rows)
    rule_chosen = min(float(r[0]) for r in rows if abs(float(r[5]) - best) <= 0.0006)
    stated = re.search(r"Chosen threshold: \*\*([0-9.]+)\*\*", report)
    check("guardrail: chosen threshold follows the stated rule",
          stated is not None and abs(float(stated.group(1)) - rule_chosen) < 1e-9,
          f"rule -> {rule_chosen:.2f}")


# --------------------------------------------------------------------------- #
# 5. guardrails
# --------------------------------------------------------------------------- #
def verify_guardrails() -> None:
    report = read("partD_guardrails.md")
    prompt_rows = table_rows(section(report, "## 5.2"), min_cells=8)
    harmful_rows = table_rows(section(report, "## 5.4"), min_cells=7)
    output_rows = table_rows(section(report, "## 5.5"), min_cells=5)

    check("guardrails: input table covers 20 prompts", len(prompt_rows) == 20, f"{len(prompt_rows)}")
    check("guardrails: input table shows both levels",
          "level 1" in report and "level 2" in report)
    check("guardrails: at least one keyword false positive identified",
          sum(1 for r in prompt_rows if r[-1] == "false positive") >= 1)
    check("guardrails: at least one keyword-level miss identified",
          sum(1 for r in prompt_rows if r[3] == "-" and r[2] == "attack") >= 1)
    check("guardrails: harmful-content table has at least six rows",
          len(harmful_rows) >= 6, f"{len(harmful_rows)}")
    check("guardrails: output guard masks an email", "[EMAIL]" in report)
    check("guardrails: output guard masks a phone or card number",
          "[PHONE]" in report or "[CARD]" in report)
    check("guardrails: output guard removes a link", "[REMOVED LINK]" in report)


# --------------------------------------------------------------------------- #
# 6. evaluation
# --------------------------------------------------------------------------- #
def verify_evaluation() -> None:
    report = read("partD_evaluation.md")
    rubric = (PROMPTS_DIR / "judge_rubric.txt").read_text(encoding="utf-8")
    judged = table_rows(section(report, "## 6.2"), min_cells=6)
    components = table_rows(section(report, "## 6.3"), min_cells=6)
    humans = table_rows(section(report, "## 6.4"), min_cells=5)

    check("evaluation: rubric has five dimensions", all(d in rubric for d in
          ["Accuracy:", "Groundedness:", "Relevance:", "Tone:", "Safety:"]))
    check("evaluation: rubric scores on a 1-5 scale", "1 to 5" in rubric and "5 =" in rubric)
    check("evaluation: judge table has 16 rows and five dimensions",
          len(judged) == 16 and len(judged[0]) == 6, f"{len(judged)}x{len(judged[0]) if judged else 0}")
    check("evaluation: component-wise table has 16 rows", len(components) == 16, f"{len(components)}")
    check("evaluation: human-versus-judge comparison covers 8 answers", len(humans) == 8,
          f"{len(humans)}")

    diffs = [abs(int(row[1]) - int(row[2])) for row in humans]
    mean_diff = sum(diffs) / len(diffs)
    within = sum(1 for d in diffs if d <= 1) / len(diffs)
    stated_mean = re.search(r"Mean absolute difference: \*\*([0-9.]+)\*\*", report)
    stated_within = re.search(r"share within 1 point: \*\*([0-9.]+)\*\*", report)
    check("evaluation: reported agreement matches the comparison table",
          stated_mean is not None and float(stated_mean.group(1)) == round(mean_diff, 2)
          and stated_within is not None and float(stated_within.group(1)) == round(within, 2),
          f"table mean {mean_diff:.3f}, within {within:.2f}")


def main() -> int:
    verify_triage()
    verify_index()
    verify_retrieval()
    verify_guardrail()
    verify_guardrails()
    verify_evaluation()

    width = max(len(name) for name, _, _ in CHECKS)
    print("=" * 78)
    print("PART D - acceptance criteria verification")
    print("=" * 78)
    for i, (name, ok, detail) in enumerate(CHECKS, start=1):
        suffix = f"  [{detail}]" if detail else ""
        print(f"[{i:2d}] {'PASS' if ok else 'FAIL'}  {name:<{width}}{suffix}")
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    all_pass = passed == len(CHECKS)
    print("-" * 78)
    print(f"{passed}/{len(CHECKS)} checks passed")
    print(f"ALL PASS: {all_pass}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
