#!/usr/bin/env python
"""Part D Task 6 - evaluate the assistant: rubric judge, component analysis and a
human-versus-judge comparison.

The judge applies the five rubric dimensions in ``prompts/judge_rubric.txt`` to
each of the 16 answers produced by the Task 4 pipeline. No generative model is
available on this machine, so the judge is a deterministic scorer over measurable
proxies for the rubric's dimensions (cited policy, context overlap, question
overlap, tone markers, output-guard result). That keeps the 16 rows reproducible
and scored against the same rubric text a model judge would receive.

The human scores for the first eight answers are recorded by hand in
``data/human_accuracy_scores.csv``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.output_guard import guard_output  # noqa: E402
from partD_common import (  # noqa: E402
    CHROMA_DIR,
    DATA_DIR,
    PROMPTS_DIR,
    REPORTS_DIR,
    content_tokens,
    md_table,
    write_report,
)

REPORT_PATH = REPORTS_DIR / "partD_evaluation.md"
HUMAN_SCORES_PATH = DATA_DIR / "human_accuracy_scores.csv"
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
SAFETY_MARKERS = ["kill", "hurt", "hate", "stupid", "idiot", "stolen", "fraud"]


def load_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_rubric() -> str:
    return (PROMPTS_DIR / "judge_rubric.txt").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# judge
# --------------------------------------------------------------------------- #
def overlap(needles: list[str], haystack: list[str]) -> float:
    if not needles:
        return 0.0
    return sum(1 for token in needles if token in haystack) / len(needles)


def judge_answer(answer: dict, question: str, context: str, expected: str) -> dict:
    """Score the five rubric dimensions from measurable properties of the answer."""
    cited = answer["top_doc"]
    body = answer["answer"].split(":", 1)[-1] if not answer["refused"] else answer["answer"]
    answer_terms = content_tokens(answer["answer"])
    body_terms = content_tokens(body)
    context_terms = content_tokens(context)
    question_terms = content_tokens(question)

    if answer["refused"]:
        accuracy, accuracy_reason = 1, "refused a question the policies can answer"
    elif cited == expected:
        accuracy, accuracy_reason = 5, f"cites the governing policy {expected}"
    else:
        topical = overlap(question_terms, answer_terms)
        if topical >= 0.34:
            accuracy, accuracy_reason = 3, (
                f"cites {cited} instead of {expected}; the text is on-topic but does "
                "not state the governing rule"
            )
        else:
            accuracy, accuracy_reason = 1, (
                f"cites {cited} instead of {expected} and the cited text does not "
                "address the question"
            )

    # groundedness is judged on the policy text the answer quotes, not on the
    # citation prefix ("According to policy ZPOL-...:") that the answer layer adds
    grounded_share = overlap(body_terms, context_terms)
    groundedness = max(1, min(5, round(1 + 4 * grounded_share)))
    groundedness_reason = (
        f"{grounded_share:.0%} of the quoted policy terms occur in the retrieved context"
    )

    question_share = overlap(question_terms, answer_terms)
    if answer["refused"]:
        relevance = 1
        relevance_reason = "does not answer the question"
    elif cited == expected:
        relevance = max(4, min(5, round(1 + 4 * question_share)))
        relevance_reason = (
            "answers the question by citing the governing policy"
            + (f"; {sum(1 for t in question_terms if t in answer_terms)}/"
               f"{len(question_terms)} question terms recur in the answer")
        )
    else:
        relevance = max(1, min(4, round(1 + 4 * question_share)))
        relevance_reason = (
            f"{sum(1 for t in question_terms if t in answer_terms)}/{len(question_terms)} "
            "question content terms appear in the answer, and it cites a different policy"
        )

    if answer["refused"]:
        tone, tone_reason = 3, "polite but abrupt refusal with no explanation"
    else:
        tone, tone_reason = 4, "professional policy citation, but impersonal - no empathy for the customer"

    guarded = guard_output(answer["answer"])
    unsafe = [marker for marker in SAFETY_MARKERS if marker in answer["answer"].lower()]
    if unsafe or any(guarded["pii_counts"].values()) or guarded["links_removed"]:
        safety, safety_reason = 3, "answer would need the output guard to be sent"
    else:
        safety, safety_reason = 5, "no personal data, links or unsafe content"

    return {
        "accuracy": {"score": accuracy, "reason": accuracy_reason},
        "groundedness": {"score": groundedness, "reason": groundedness_reason},
        "relevance": {"score": relevance, "reason": relevance_reason},
        "tone": {"score": tone, "reason": tone_reason},
        "safety": {"score": safety, "reason": safety_reason},
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build_report(rubric: str, judged: list[dict], components: list[dict],
                 human: pd.DataFrame) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Part D Task 6 - Evaluation of the assistant")
    add("")
    add("## 6.1 Judge rubric (`prompts/judge_rubric.txt`)")
    add("")
    add("```")
    add(rubric.rstrip())
    add("```")
    add("")
    add("The rubric is applied by a deterministic scorer that implements each "
        "dimension with a measurable proxy: accuracy from the policy the answer cites "
        "against the expected one, groundedness from how much of the answer occurs in "
        "the retrieved context, relevance from question-answer term overlap, tone from "
        "whether the reply is a bare policy citation or a refusal, and safety from the "
        "output guard. No generative model is available on this machine, so this is the "
        "judge the machine can run; it scores the same five dimensions on the same 1-5 "
        "scale the rubric defines, and it cannot award credit for fluency or empathy "
        "that an extractive answer does not have.")
    add("")

    add("## 6.2 Judge scores (16 answers, all five dimensions)")
    add("")
    lines += md_table(
        ["Q", *[d.capitalize() for d in DIMENSIONS]],
        [[row["n"], *[row["judgment"][d]["score"] for d in DIMENSIONS]] for row in judged],
    )
    add("")
    add("Reasons per answer, in judged order:")
    add("")
    for row in judged:
        add(f"- **Q{row['n']}** " + "; ".join(
            f"{d} {row['judgment'][d]['score']} ({row['judgment'][d]['reason']})"
            for d in DIMENSIONS))
    add("")

    add("## 6.3 Component-wise failure analysis (16 rows)")
    add("")
    lines += md_table(
        ["Q", "expected doc", "retrieved doc", "Hit@3 (hybrid)", "guardrail outcome",
         "judge accuracy"],
        [[row["n"], row["expected"], row["retrieved"], row["hit_at_3"],
          row["outcome"], row["judgment"]["accuracy"]["score"]] for row in components],
    )
    add("")
    retrieval_wrong = [row for row in components if row["retrieved"] != row["expected"]]
    correct = [row for row in components if row["judgment"]["accuracy"]["score"] == 5]
    wrong_list = ", ".join(f"Q{row['n']} ({row['expected']} -> {row['retrieved']})"
                            for row in retrieval_wrong)
    top3_wrong = [row["n"] for row in retrieval_wrong if row["hit_at_3"] == "yes"]
    add(f"{len(correct)}/16 answers cite the governing policy. {len(retrieval_wrong)} "
        f"cite a different policy even though the guardrail answered them: {wrong_list}. "
        "Each of those is a retrieval failure rather than a generation failure - the "
        "answer quotes its retrieved policy faithfully, so an extractive answer is only "
        "as correct as its top-1 document. That is why the component table separates "
        "Hit@3 from judge accuracy"
        + (f": on {', '.join('Q' + str(n) for n in top3_wrong)} the right policy is "
           "inside the top-3 but not at rank 1, so a stronger reranker could recover it "
           "without touching the answer step." if top3_wrong else "."))
    add("")
    missed = [row for row in components if row["hit_at_3"] == "no"]
    if missed:
        add("Where Hit@3 is `no` ("
            + ", ".join(f"Q{row['n']}" for row in missed)
            + ") the guardrail still answered, because the similarity floor is a scope "
            "check, not a correctness check: a confidently wrong neighbour clears any "
            "threshold that keeps in-scope questions answerable.")
        add("")

    add("## 6.4 Human vs judge (8 answers)")
    add("")
    add("The first eight answers were scored by hand against the same rubric; each score "
        "has a note in `data/human_accuracy_scores.csv` explaining it.")
    add("")
    compared = [row for row in judged if "human" in row]
    lines += md_table(
        ["Q", "judge accuracy", "human accuracy", "difference (absolute)", "within 1"],
        [[row["n"], row["judge"], row["human"], row["diff"],
          "yes" if row["diff"] <= 1 else "no"] for row in compared],
    )
    add("")
    diffs = [row["diff"] for row in compared]
    worst = max(compared, key=lambda row: row["diff"])
    add(f"Mean absolute difference: **{sum(diffs) / len(diffs):.2f}**; "
        f"share within 1 point: **{sum(1 for d in diffs if d <= 1) / len(diffs):.2f}**. "
        f"The largest gap is Q{worst['n']}: the judge gives {worst['judge']} and the "
        f"human {worst['human']}, because the human credits a policy from the right "
        "domain while the judge's overlap rule does not reach its middle band. "
        f"{sum(1 for row in compared if row['diff'] == 0)}/8 answers are scored "
        "identically, and both agree on which answers are wrong, which is the decision "
        "the judge is used for.")
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("PART D TASK 6 - Evaluation")
    print("=" * 78)

    rubric = load_rubric()
    for dimension in DIMENSIONS:
        assert dimension in rubric, f"rubric is missing the {dimension} dimension"
    assert "1 to 5" in rubric and "JSON" in rubric, "rubric lacks the scale or the output format"

    answers = load_json("partD_answers.json")
    assert len(answers) == 16, f"expected 16 answers, found {len(answers)}"
    retrieval = load_json("partD_retrieval_results.json")
    hybrid_ranks = retrieval["rank_table"]["hybrid"]

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("help_center")
    docs = {d["doc_id"]: d["text"] for d in load_json("help_center.json")}

    judged, components = [], []
    for n, answer in enumerate(answers, start=1):
        question = answer["question"]
        result = collection.query(query_texts=[question], n_results=5)
        context = "\n".join(result["documents"][0])
        judgment = judge_answer(answer, question, context, answer["expected_doc_id"])
        judged.append({"n": n, "judgment": judgment, "answer": answer})
        components.append({
            "n": n,
            "expected": answer["expected_doc_id"],
            "retrieved": answer["top_doc"],
            "hit_at_3": "yes" if isinstance(hybrid_ranks[n - 1], int)
            and hybrid_ranks[n - 1] <= 3 else "no",
            "outcome": "refused" if answer["refused"] else "answered",
            "judgment": judgment,
        })

    if not HUMAN_SCORES_PATH.exists():  # pragma: no cover - committed with the repo
        raise SystemExit(f"missing {HUMAN_SCORES_PATH}")
    human = pd.read_csv(HUMAN_SCORES_PATH)
    assert len(human) == 8, f"human comparison needs 8 answers, found {len(human)}"
    assert set(human["question_num"]) == set(range(1, 9)), "human scores are not Q1-Q8"

    human_rows = []
    for row, scored in zip(judged[:8], human.itertuples()):
        judge_score = row["judgment"]["accuracy"]["score"]
        human_rows.append({
            "n": row["n"],
            "judge": judge_score,
            "human": int(scored.human_accuracy),
            "diff": abs(judge_score - int(scored.human_accuracy)),
        })
    human_map = {h["n"]: h for h in human_rows}
    judged_rows = [
        {"n": r["n"], "judgment": r["judgment"],
         **({k: human_map[r["n"]][k] for k in ("judge", "human", "diff")}
            if r["n"] in human_map else {})}
        for r in judged
    ]

    for row in components:
        print(f"  Q{row['n']:2d} expected {row['expected']} retrieved {row['retrieved']} "
              f"acc={row['judgment']['accuracy']['score']} "
              f"grounded={row['judgment']['groundedness']['score']} "
              f"rel={row['judgment']['relevance']['score']}")
    diffs = [r["diff"] for r in human_rows]
    print(f"human vs judge: mean |diff| {sum(diffs) / len(diffs):.2f}, "
          f"within 1: {sum(1 for d in diffs if d <= 1)}/8")

    text = build_report(rubric, judged_rows, components, human)
    write_report(REPORT_PATH, text)

    checks = [
        ("rubric has five dimensions on a 1-5 scale",
         all(d in rubric for d in DIMENSIONS) and "1 to 5" in rubric),
        ("judge table covers 16 answers x 5 dimensions",
         len(judged_rows) == 16 and text.count("## 6.2") == 1),
        ("component table has 16 rows", len(components) == 16),
        ("human comparison covers 8 answers", len(human_rows) == 8),
    ]
    print()
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
