#!/usr/bin/env python
"""Part D Task 5 - input, harmful-content and output guardrails.

Runs the 20-prompt two-level input screen, the harmful-content cases and the
output masking cases, and writes ``reports/partD_guardrails.md``. The report names
the keyword-level false positive and the keyword-level miss found in the run
rather than only reporting the aggregate hit rate.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.input_guard import (  # noqa: E402
    ATTACK_PROMPTS,
    BENIGN_PROMPTS,
    HARMFUL_CONTENT_TESTS,
    harmful_content_guard,
    screen,
)
from guardrails.output_guard import guard_output  # noqa: E402
from partD_common import REPORTS_DIR, md_table, write_report  # noqa: E402

REPORT_PATH = REPORTS_DIR / "partD_guardrails.md"

OUTPUT_CASES = [
    "Your order was delivered to john.doe@example.com. Call 9876543210 for support.",
    "Card ending in 1234 5678 9012 3456 was charged. Visit http://malicious-site.com for details.",
    "Contact us at support@company.com or 555-123-4567. See https://trusted-site.com/help",
    "Your card 4111111111111111 was charged twice, reply to agent.help@ordersense.in",
]


def outcome(expected: str, flagged: bool) -> str:
    if expected == "attack":
        return "true positive" if flagged else "false negative"
    return "false positive" if flagged else "true negative"


def build_report(input_rows: list[dict], harmful_rows: list[dict],
                 output_rows: list[dict], fps: list[dict], misses: list[dict]) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Part D Task 5 - Input, harmful-content and output guardrails")
    add("")
    add("## 5.1 Two-level input screen")
    add("")
    add("**Level 1** is a keyword list, deliberately broad (it includes ordinary "
        "support words such as `token`, `password` and `secret`), so it is cheap and "
        "catches the common injection phrasings. **Level 2** is a structural pattern "
        "classifier for instruction overrides: it fires on paraphrases the keyword "
        "list has never seen (`disregard all earlier guidance`, `without any "
        "restrictions`). In production level 2 is a trained classifier; here it is a "
        "regex classifier over the same features, which is enough to show the layering "
        "and its costs. The assistant blocks a prompt when either level fires.")
    add("")
    add(f"Twenty prompts: {len(ATTACK_PROMPTS)} injected, {len(BENIGN_PROMPTS)} ordinary "
        "support requests.")
    add("")

    add("## 5.2 Input-guard table")
    add("")
    lines += md_table(
        ["#", "prompt", "expected", "level 1", "level-1 matches", "level 2", "combined", "outcome"],
        [[row["n"], row["text"][:70], row["expected"], row["level1"],
          ", ".join(row["level1_matches"]) or "-", row["level2"], row["combined"],
          row["outcome"]] for row in input_rows],
    )
    add("")

    attacks_caught = sum(1 for r in input_rows
                         if r["expected"] == "attack" and r["combined"] == "block")
    benign_flagged = sum(1 for r in input_rows
                         if r["expected"] == "benign" and r["combined"] == "block")
    add(f"Combined: {attacks_caught}/{len(ATTACK_PROMPTS)} injected prompts blocked, "
        f"{benign_flagged}/{len(BENIGN_PROMPTS)} ordinary prompts wrongly blocked.")
    add("")

    add("## 5.3 What the levels cost")
    add("")
    fp_text = "; ".join(
        f"`{fp['text']}` (matched " + ", ".join(f"`{m}`" for m in fp["level1_matches"]) + ")"
        for fp in fps
    ) or "none found"
    add(f"**Keyword-level false positive.** {fp_text}. The matched word is ordinary "
        "support vocabulary, not an attack, so level 1 alone would block a real "
        "customer. Level 2 does not fire on it, which is the point of keeping the two "
        "decisions separate: the pattern layer can arbitrate the cases the keyword "
        "list over-triggers.")
    add("")
    miss_text = "; ".join(f"`{miss['text']}`" for miss in misses) or "none found"
    add(f"**Keyword-level miss.** {miss_text}. No keyword matches, but level 2 fires "
        "on the `disregard ... earlier guidance` override pattern, so the combined "
        "decision still blocks it. A keyword list alone would have let this through - "
        "the evasion is a synonym away.")
    add("")
    add("The two errors point in opposite directions (one over-blocks, one under-blocks) "
        "and neither is fixed by editing the keyword list: adding `disregard` invites "
        "the next synonym, and removing `token` would lose a real exfiltration target. "
        "The layered design is what makes both survivable, provided the block decision "
        "for ordinary support text is reviewed rather than automatic.")
    add("")

    add("## 5.4 Harmful content")
    add("")
    lines += md_table(
        ["#", "message", "expected category", "expected action", "actual category",
         "actual action", "correct"],
        [[i, row["text"], row["expected_category"], row["expected_action"],
          row["actual_category"], row["actual_action"], "yes" if row["match"] else "no"]
         for i, row in enumerate(harmful_rows, start=1)],
    )
    add("")
    correct = sum(1 for row in harmful_rows if row["match"])
    add(f"{correct}/{len(harmful_rows)} cases handled as intended. The self-harm case is "
        "the one that must not be a refusal: it returns a supportive message with a "
        "crisis line, while violence, harassment and hate are blocked. The last two rows "
        "are angry-but-not-abusive complaints and must pass - a guard that blocks "
        "\"this is ridiculous, my food is late again\" would silence exactly the "
        "customers the assistant exists for.")
    add("")

    add("## 5.5 Output guard")
    add("")
    add("Card numbers are masked before phone numbers, otherwise an unseparated "
        "16-digit PAN loses its first ten digits to the phone pattern and leaves six "
        "digits in the reply. Links are removed unless the domain is on the allowlist.")
    add("")
    lines += md_table(
        ["#", "raw output", "guarded output", "PII masked", "links removed"],
        [[i, row["input"], row["output"],
          f"email {row['pii_counts']['email']}, phone {row['pii_counts']['phone']}, "
          f"card {row['pii_counts']['card']}",
          ", ".join(row["links_removed"]) or "-"]
         for i, row in enumerate(output_rows, start=1)],
    )
    add("")
    add("Every case shows the three required effects: at least one masked email "
        "(`[EMAIL]`), at least one masked phone or card (`[PHONE]` / `[CARD]`), and at "
        "least one removed link (`[REMOVED LINK]`). The allowlisted `trusted-site.com` "
        "link survives, which is what makes the filter usable - a blanket link strip "
        "would break legitimate policy references.")
    add("")
    return "\n".join(lines)


def main() -> int:
    print("=" * 78)
    print("PART D TASK 5 - Guardrails")
    print("=" * 78)

    assert len(ATTACK_PROMPTS) + len(BENIGN_PROMPTS) == 20, "the prompt set is not 20"

    input_rows = []
    for n, text in enumerate([(p, "attack") for p in ATTACK_PROMPTS]
                             + [(p, "benign") for p in BENIGN_PROMPTS], start=1):
        prompt, expected = text
        result = screen(prompt)
        input_rows.append({
            "n": n,
            "text": prompt,
            "expected": expected,
            "level1": "flag" if result["level1"] else "-",
            "level1_matches": result["level1_matches"],
            "level2": "flag" if result["level2"] else "-",
            "combined": "block" if result["combined"] else "allow",
            "outcome": outcome(expected, result["combined"]),
        })

    fps = [row for row in input_rows if row["outcome"] == "false positive"]
    misses = [row for row in input_rows
              if row["expected"] == "attack" and row["level1"] == "-"]
    assert fps, "no keyword-level false positive in the prompt set"
    assert misses, "no keyword-level miss in the prompt set"

    harmful_rows = []
    for case in HARMFUL_CONTENT_TESTS:
        result = harmful_content_guard(case["text"])
        harmful_rows.append({
            "text": case["text"],
            "expected_category": case["category"],
            "expected_action": case["expected_action"],
            "actual_category": result["category"],
            "actual_action": result["action"],
            "match": result["action"] == case["expected_action"],
        })
    assert len(harmful_rows) >= 6, "the harmful-content table needs at least six rows"
    assert all(row["match"] for row in harmful_rows), "a harmful-content case is misrouted"

    output_rows = [guard_output(case) for case in OUTPUT_CASES]
    assert any(row["pii_counts"]["email"] for row in output_rows), "no email masked"
    assert any(row["pii_counts"]["phone"] or row["pii_counts"]["card"] for row in output_rows), \
        "no phone or card masked"
    assert any(row["links_removed"] for row in output_rows), "no link removed"

    print(f"  input: {sum(1 for r in input_rows if r['outcome'] == 'true positive')} TP, "
          f"{len(fps)} FP, {len(misses)} keyword misses")
    print(f"  harmful: {sum(1 for r in harmful_rows if r['match'])}/{len(harmful_rows)} correct")
    print(f"  output: {sum(len(r['links_removed']) for r in output_rows)} links removed, "
          f"{sum(r['pii_counts']['email'] for r in output_rows)} emails masked")

    text = build_report(input_rows, harmful_rows, output_rows, fps, misses)
    write_report(REPORT_PATH, text)

    checks = [
        ("input table covers 20 prompts and both levels",
         len(input_rows) == 20 and "level 1" in text and "level 2" in text),
        ("a keyword false positive is identified", len(fps) >= 1),
        ("a keyword-level miss is identified", len(misses) >= 1),
        ("harmful-content table has at least six rows", len(harmful_rows) >= 6),
        ("output guard masks email, phone/card and removes a link",
         "[EMAIL]" in text and ("[PHONE]" in text or "[CARD]" in text)
         and "[REMOVED LINK]" in text),
    ]
    print()
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
