#!/usr/bin/env python
"""Part D Task 4 - RAG answer with a similarity-threshold guardrail.

The guardrail is a top-similarity floor on the dense retrieval: a question whose
best policy similarity is below the threshold never reaches the answer step and
receives the fixed refusal string verbatim.

With no generative model available on this machine (the local Phi-3 snapshot is
incomplete and there is 2.0 GB of free disk), the answer step is extractive: it
returns the retrieved policy that cleared the threshold. That makes the answers
grounded by construction and keeps the measured quantity - the guardrail's
answer/refuse decision - unaffected.

Writes ``reports/partD_rag_guardrail.md`` and caches the 16 in-scope answers in
``data/partD_answers.json`` for the Task 6 evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb

from partD_common import (
    CHROMA_DIR,
    DATA_DIR,
    REFUSAL_TEXT,
    REPORTS_DIR,
    md_table,
    write_report,
)

REPORT_PATH = REPORTS_DIR / "partD_rag_guardrail.md"
ANSWERS_PATH = DATA_DIR / "partD_answers.json"
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
TOP_K = 5


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


class Assistant:
    def __init__(self, collection) -> None:
        self.collection = collection
        self.docs = {doc["doc_id"]: doc["text"] for doc in load_json("help_center.json")}

    def retrieve(self, question: str, top_k: int = TOP_K) -> tuple[list[str], list[float]]:
        result = self.collection.query(query_texts=[question], n_results=top_k)
        ids = result["ids"][0]
        similarities = [1.0 - distance for distance in result["distances"][0]]
        return ids, similarities

    def answer(self, question: str, threshold: float) -> dict:
        ids, similarities = self.retrieve(question)
        top_similarity = max(similarities) if similarities else 0.0
        if top_similarity < threshold:
            return {
                "question": question,
                "answer": REFUSAL_TEXT,
                "refused": True,
                "top_similarity": top_similarity,
                "top_doc": ids[0] if ids else None,
            }
        doc_id = ids[0]
        answer = f"According to policy {doc_id}: {self.docs[doc_id]}"
        return {
            "question": question,
            "answer": answer,
            "refused": False,
            "top_similarity": top_similarity,
            "top_doc": doc_id,
        }


# --------------------------------------------------------------------------- #
# sweep
# --------------------------------------------------------------------------- #
def sweep(assistant: Assistant, golden: list[dict], oos: list[dict]) -> dict:
    results = {}
    for threshold in THRESHOLDS:
        golden_answered = sum(
            1 for q in golden if not assistant.answer(q["question"], threshold)["refused"]
        )
        oos_refused = sum(
            1 for q in oos if assistant.answer(q["question"], threshold)["refused"]
        )
        results[threshold] = {
            "golden_answered": golden_answered,
            "golden_share": golden_answered / len(golden),
            "oos_refused": oos_refused,
            "oos_share": oos_refused / len(oos),
            "combined": (golden_answered + oos_refused) / (len(golden) + len(oos)),
        }
    return results


def choose(results: dict) -> float:
    """Stated rule: highest combined rate, ties broken towards the lowest threshold.

    The lower threshold of a tie is preferred because every threshold in the tie is
    equally correct on this set, and among equals the one that answers the most
    in-scope questions is the more useful assistant.
    """
    best = max(row["combined"] for row in results.values())
    return min(threshold for threshold, row in results.items() if row["combined"] == best)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build_report(prompt: str, golden: list[dict], oos: list[dict], results: dict,
                 chosen: float, assistant: Assistant) -> str:
    lines: list[str] = []
    add = lines.append
    near = [q for q in oos if q["type"] == "near_domain"]
    far = [q for q in oos if q["type"] == "far_domain"]

    add("# Part D Task 4 - RAG answer with similarity-threshold guardrail")
    add("")
    add("## 4.1 RAG prompt (`prompts/rag_answer.txt`)")
    add("")
    add("```")
    add(prompt.rstrip())
    add("```")
    add("")
    add("## 4.2 Answer layer")
    add("")
    add("Retrieval is the dense cosine search over the 18-policy index (top 5). The "
        "guardrail compares the best similarity against the threshold; if it clears, "
        "the answer step returns the top policy verbatim as "
        "\"According to policy `<id>`: `<text>`\", so every answer is grounded in a "
        "retrieved document. No generative model is available on this machine (the "
        "local Phi-3 snapshot is incomplete and the disk has 2.0 GB free), so the "
        "answer step is extractive; the quantity this task measures - answer versus "
        "refuse - is identical either way.")
    add("")

    add(f"## 4.3 Out-of-scope questions (`data/oos_questions.json`, "
        f"{len(near)} near-domain, {len(far)} far-domain)")
    add("")
    lines += md_table(["#", "question", "type"],
                      [[i, q["question"], q["type"]] for i, q in enumerate(oos, start=1)])
    add("")

    add("## 4.4 Threshold sweep")
    add("")
    lines += md_table(
        ["threshold", "in-scope answered", "in-scope answered share",
         "out-of-scope refused", "out-of-scope refusal share", "combined rate"],
        [[f"{t:.2f}", f"{r['golden_answered']}/{len(golden)}", f"{r['golden_share']:.3f}",
          f"{r['oos_refused']}/{len(oos)}", f"{r['oos_share']:.3f}", f"{r['combined']:.3f}"]
         for t, r in results.items()],
    )
    add("")
    add("Combined rate = (in-scope answered + out-of-scope refused) / 24, i.e. the share "
        "of all questions on which the assistant does the right thing.")
    add("")

    tied = [t for t, r in results.items() if r["combined"] == max(x["combined"] for x in results.values())]
    add(f"## 4.5 Chosen threshold: **{chosen:.2f}**")
    add("")
    add("**Stated rule.** Pick the threshold with the highest combined rate; when "
        "several thresholds tie, pick the lowest of them, because a tie means they are "
        "equally correct on this 24-question set and the lower one answers more in-scope "
        "questions.")
    add("")
    add(f"Thresholds {', '.join(f'{t:.2f}' for t in tied)} all reach "
        f"{results[chosen]['combined']:.3f}, so the rule selects the lowest, "
        f"**{chosen:.2f}**. At that setting the assistant answers "
        f"{results[chosen]['golden_answered']}/{len(golden)} in-scope questions and "
        f"refuses {results[chosen]['oos_refused']}/{len(oos)} out-of-scope ones.")
    add("")
    answered_oos = [q for q in oos if not assistant.answer(q["question"], chosen)["refused"]]
    if answered_oos:
        add("The cost of taking the low end of the tie is visible: "
            + "; ".join(f"\"{q['question']}\" ({q['type']})" for q in answered_oos)
            + (" are answered rather than refused. They are all near-domain - the "
               "retriever finds a food-delivery policy with a genuinely similar "
               "surface form (delivery area, ordering time, restaurant contact), so a "
               "similarity floor cannot separate them from policy questions. Refusing "
               "them would need an intent check on top of the similarity floor, not a "
               "higher threshold: at 0.40 the sweep refuses them only by also refusing "
               f"{len(golden) - results[0.40]['golden_answered']} legitimate in-scope "
               "questions." if all(q["type"] == "near_domain" for q in answered_oos) else "."))
        add("")
    add("From 0.40 the refusal side saturates at 8/8 but in-scope helpfulness collapses "
        f"({results[0.50]['golden_answered']}/{len(golden)} answered at 0.50), which is "
        "why the combined rate falls instead of rising.")
    add("")

    add("## 4.6 Similarity evidence for the overlap")
    add("")
    golden_sims = sorted(assistant.retrieve(q["question"])[1][0] for q in golden)
    oos_sims = sorted(assistant.retrieve(q["question"])[1][0] for q in oos)
    add(f"Best-similarity range: in-scope {golden_sims[0]:.3f}-{golden_sims[-1]:.3f}, "
        f"out-of-scope {oos_sims[0]:.3f}-{oos_sims[-1]:.3f}. The two ranges overlap "
        "between "
        f"{max(golden_sims[0], oos_sims[0]):.3f} and {min(golden_sims[-1], oos_sims[-1]):.3f}, "
        "which is the whole difficulty of the task: a single similarity number does "
        "not cleanly separate 'the policy answers this' from 'the policy merely talks "
        "about the same domain'.")
    add("")

    add("## 4.7 Refusal text")
    add("")
    add("When the guardrail triggers, the assistant returns exactly:")
    add("")
    add("```")
    add(REFUSAL_TEXT)
    add("```")
    add("")
    add(f"The string is a module constant (`REFUSAL_TEXT` in `scripts/partD_common.py`) "
        "and the script asserts that a refused reply equals it character for character.")
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("PART D TASK 4 - RAG answer with guardrail")
    print("=" * 78)

    prompt = (Path(__file__).resolve().parents[1] / "prompts" / "rag_answer.txt").read_text(
        encoding="utf-8"
    )
    assert "{context}" in prompt and "{question}" in prompt, "RAG prompt lacks its slots"

    golden = load_json("golden_set.json")
    oos = load_json("oos_questions.json")
    near = [q for q in oos if q["type"] == "near_domain"]
    far = [q for q in oos if q["type"] == "far_domain"]
    assert len(near) >= 3, f"only {len(near)} near-domain questions"
    assert len(far) >= 3, f"only {len(far)} far-domain questions"
    assert len(golden) == 16, f"expected 16 in-scope questions, found {len(golden)}"

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("help_center")
    assistant = Assistant(collection)

    results = sweep(assistant, golden, oos)
    for threshold, row in results.items():
        print(f"  {threshold:.2f}: in-scope {row['golden_answered']}/16 "
              f"({row['golden_share']:.3f}), oos refused {row['oos_refused']}/8 "
              f"({row['oos_share']:.3f}), combined {row['combined']:.3f}")

    chosen = choose(results)
    best = max(row["combined"] for row in results.values())
    assert results[chosen]["combined"] == best, "chosen threshold is not a maximiser"
    assert chosen == min(t for t, r in results.items() if r["combined"] == best), \
        "tie-break did not pick the lowest maximiser"
    print(f"Chosen threshold {chosen:.2f} (rule: max combined rate, ties to the lowest)")

    refused = assistant.answer(golden[0]["question"], 0.99)
    assert refused["answer"] == REFUSAL_TEXT, "refusal text does not match the constant"
    assert REFUSAL_TEXT == "I don't have information about that. Please contact support."

    answers = [assistant.answer(q["question"], chosen) for q in golden]
    for item, q in zip(answers, golden):
        item["expected_doc_id"] = q["expected_doc_id"]
    with open(ANSWERS_PATH, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=1)

    text = build_report(prompt, golden, oos, results, chosen, assistant)
    write_report(REPORT_PATH, text)

    checks = [
        ("sweep table has six rows with all three shares",
         text.count("| 0.") >= 6 and text.count("combined rate") >= 1),
        ("out-of-scope file has at least 3 near and 3 far",
         len(near) >= 3 and len(far) >= 3),
        ("refusal string matches exactly", refused["answer"] == REFUSAL_TEXT),
        ("chosen threshold follows the stated rule", results[chosen]["combined"] == best),
        ("sixteen answers cached for evaluation", len(answers) == 16),
    ]
    print()
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
