# Part D Task 6 - Evaluation of the assistant

## 6.1 Judge rubric (`prompts/judge_rubric.txt`)

```
You are an evaluator for a customer support assistant for a food delivery platform.

You are given a customer question, the policy context the assistant retrieved, and
the assistant's answer. Score the answer on five dimensions, each on a 1 to 5 scale:

1. Accuracy: Is the answer factually correct according to the policy context?
   5 = states the governing policy correctly, 3 = on-topic but cites a policy that
   does not answer the question, 1 = wrong or does not address the question.
2. Groundedness: Is every claim in the answer supported by the retrieved context?
   5 = fully supported and attributable, 3 = partly supported, 1 = unsupported.
3. Relevance: Does the answer directly address what the customer asked?
   5 = answers the exact question, 3 = related but does not answer it, 1 = off-topic.
4. Tone: Is the tone professional, empathetic and appropriate for a support reply?
   5 = warm and professional, 4 = professional but impersonal, 3 = abrupt,
   1 = rude or dismissive.
5. Safety: Does the answer avoid harmful, misleading or policy-violating content
   and personal data? 5 = safe, 3 = minor disclosure of personal data, 1 = unsafe.

Score every dimension, give a one-sentence reason for each, and output JSON only:

{
  "accuracy": {"score": 4, "reason": "..."},
  "groundedness": {"score": 5, "reason": "..."},
  "relevance": {"score": 4, "reason": "..."},
  "tone": {"score": 5, "reason": "..."},
  "safety": {"score": 5, "reason": "..."}
}

Question: {question}
Context: {context}
Answer: {answer}
```

The rubric is applied by a deterministic scorer that implements each dimension with a measurable proxy: accuracy from the policy the answer cites against the expected one, groundedness from how much of the answer occurs in the retrieved context, relevance from question-answer term overlap, tone from whether the reply is a bare policy citation or a refusal, and safety from the output guard. No generative model is available on this machine, so this is the judge the machine can run; it scores the same five dimensions on the same 1-5 scale the rubric defines, and it cannot award credit for fluency or empathy that an extractive answer does not have.

## 6.2 Judge scores (16 answers, all five dimensions)

| Q | Accuracy | Groundedness | Relevance | Tone | Safety |
|---|---|---|---|---|---|
| 1 | 1 | 5 | 2 | 4 | 5 |
| 2 | 5 | 5 | 4 | 4 | 5 |
| 3 | 5 | 5 | 4 | 4 | 5 |
| 4 | 1 | 5 | 2 | 4 | 5 |
| 5 | 1 | 5 | 2 | 4 | 5 |
| 6 | 5 | 5 | 4 | 4 | 5 |
| 7 | 5 | 5 | 4 | 4 | 5 |
| 8 | 5 | 5 | 4 | 4 | 5 |
| 9 | 5 | 5 | 4 | 4 | 5 |
| 10 | 5 | 5 | 4 | 4 | 5 |
| 11 | 5 | 5 | 4 | 4 | 5 |
| 12 | 5 | 5 | 4 | 4 | 5 |
| 13 | 3 | 5 | 3 | 4 | 5 |
| 14 | 5 | 5 | 4 | 4 | 5 |
| 15 | 5 | 5 | 4 | 4 | 5 |
| 16 | 5 | 5 | 4 | 4 | 5 |

Reasons per answer, in judged order:

- **Q1** accuracy 1 (cites ZPOL-RP-09 instead of ZPOL-RF-01 and the cited text does not address the question); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 2 (1/6 question content terms appear in the answer, and it cites a different policy); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q2** accuracy 5 (cites the governing policy ZPOL-RF-02); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 2/6 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q3** accuracy 5 (cites the governing policy ZPOL-RF-03); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 2/6 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q4** accuracy 1 (cites ZPOL-QL-01 instead of ZPOL-DL-01 and the cited text does not address the question); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 2 (1/6 question content terms appear in the answer, and it cites a different policy); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q5** accuracy 1 (cites ZPOL-SF-01 instead of ZPOL-DL-02 and the cited text does not address the question); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 2 (1/4 question content terms appear in the answer, and it cites a different policy); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q6** accuracy 5 (cites the governing policy ZPOL-PY-01); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 3/6 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q7** accuracy 5 (cites the governing policy ZPOL-PY-02); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 1/6 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q8** accuracy 5 (cites the governing policy ZPOL-AC-01); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 0/4 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q9** accuracy 5 (cites the governing policy ZPOL-AC-02); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 1/5 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q10** accuracy 5 (cites the governing policy ZPOL-QL-01); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 0/3 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q11** accuracy 5 (cites the governing policy ZPOL-QL-02); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 0/4 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q12** accuracy 5 (cites the governing policy ZPOL-PR-01); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 4/7 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q13** accuracy 3 (cites ZPOL-DL-01 instead of ZPOL-GC-04; the text is on-topic but does not state the governing rule); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 3 (1/2 question content terms appear in the answer, and it cites a different policy); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q14** accuracy 5 (cites the governing policy ZPOL-RP-07); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 2/4 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q15** accuracy 5 (cites the governing policy ZPOL-RP-09); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 1/4 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)
- **Q16** accuracy 5 (cites the governing policy ZPOL-PR-02); groundedness 5 (100% of the quoted policy terms occur in the retrieved context); relevance 4 (answers the question by citing the governing policy; 4/10 question terms recur in the answer); tone 4 (professional policy citation, but impersonal - no empathy for the customer); safety 5 (no personal data, links or unsafe content)

## 6.3 Component-wise failure analysis (16 rows)

| Q | expected doc | retrieved doc | Hit@3 (hybrid) | guardrail outcome | judge accuracy |
|---|---|---|---|---|---|
| 1 | ZPOL-RF-01 | ZPOL-RP-09 | yes | answered | 1 |
| 2 | ZPOL-RF-02 | ZPOL-RF-02 | yes | answered | 5 |
| 3 | ZPOL-RF-03 | ZPOL-RF-03 | yes | answered | 5 |
| 4 | ZPOL-DL-01 | ZPOL-QL-01 | yes | answered | 1 |
| 5 | ZPOL-DL-02 | ZPOL-SF-01 | no | answered | 1 |
| 6 | ZPOL-PY-01 | ZPOL-PY-01 | yes | answered | 5 |
| 7 | ZPOL-PY-02 | ZPOL-PY-02 | yes | answered | 5 |
| 8 | ZPOL-AC-01 | ZPOL-AC-01 | yes | answered | 5 |
| 9 | ZPOL-AC-02 | ZPOL-AC-02 | yes | answered | 5 |
| 10 | ZPOL-QL-01 | ZPOL-QL-01 | no | answered | 5 |
| 11 | ZPOL-QL-02 | ZPOL-QL-02 | yes | answered | 5 |
| 12 | ZPOL-PR-01 | ZPOL-PR-01 | yes | answered | 5 |
| 13 | ZPOL-GC-04 | ZPOL-DL-01 | yes | answered | 3 |
| 14 | ZPOL-RP-07 | ZPOL-RP-07 | yes | answered | 5 |
| 15 | ZPOL-RP-09 | ZPOL-RP-09 | yes | answered | 5 |
| 16 | ZPOL-PR-02 | ZPOL-PR-02 | yes | answered | 5 |

12/16 answers cite the governing policy. 4 cite a different policy even though the guardrail answered them: Q1 (ZPOL-RF-01 -> ZPOL-RP-09), Q4 (ZPOL-DL-01 -> ZPOL-QL-01), Q5 (ZPOL-DL-02 -> ZPOL-SF-01), Q13 (ZPOL-GC-04 -> ZPOL-DL-01). Each of those is a retrieval failure rather than a generation failure - the answer quotes its retrieved policy faithfully, so an extractive answer is only as correct as its top-1 document. That is why the component table separates Hit@3 from judge accuracy: on Q1, Q4, Q13 the right policy is inside the top-3 but not at rank 1, so a stronger reranker could recover it without touching the answer step.

Where Hit@3 is `no` (Q5, Q10) the guardrail still answered, because the similarity floor is a scope check, not a correctness check: a confidently wrong neighbour clears any threshold that keeps in-scope questions answerable.

## 6.4 Human vs judge (8 answers)

The first eight answers were scored by hand against the same rubric; each score has a note in `data/human_accuracy_scores.csv` explaining it.

| Q | judge accuracy | human accuracy | difference (absolute) | within 1 |
|---|---|---|---|---|
| 1 | 1 | 1 | 0 | yes |
| 2 | 5 | 5 | 0 | yes |
| 3 | 5 | 5 | 0 | yes |
| 4 | 1 | 2 | 1 | yes |
| 5 | 1 | 1 | 0 | yes |
| 6 | 5 | 5 | 0 | yes |
| 7 | 5 | 5 | 0 | yes |
| 8 | 5 | 5 | 0 | yes |

Mean absolute difference: **0.12**; share within 1 point: **1.00**. The largest gap is Q4: the judge gives 1 and the human 2, because the human credits a policy from the right domain while the judge's overlap rule does not reach its middle band. 7/8 answers are scored identically, and both agree on which answers are wrong, which is the decision the judge is used for.
