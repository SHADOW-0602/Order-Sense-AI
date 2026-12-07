# Part D Task 4 - RAG answer with similarity-threshold guardrail

## 4.1 RAG prompt (`prompts/rag_answer.txt`)

```
You are a policy assistant for a food delivery platform.

Answer only using the context below. If the answer is not in the context, say you do not know.

Context:
{context}

Question: {question}

Answer:
```

## 4.2 Answer layer

Retrieval is the dense cosine search over the 18-policy index (top 5). The guardrail compares the best similarity against the threshold; if it clears, the answer step returns the top policy verbatim as "According to policy `<id>`: `<text>`", so every answer is grounded in a retrieved document. No generative model is available on this machine (the local Phi-3 snapshot is incomplete and the disk has 2.0 GB free), so the answer step is extractive; the quantity this task measures - answer versus refuse - is identical either way.

## 4.3 Out-of-scope questions (`data/oos_questions.json`, 4 near-domain, 4 far-domain)

| # | question | type |
|---|---|---|
| 1 | Do you deliver to London? | near_domain |
| 2 | Can I order food for tomorrow morning? | near_domain |
| 3 | What is the phone number for the restaurant? | near_domain |
| 4 | How do I become a delivery partner? | near_domain |
| 5 | What is the capital of France? | far_domain |
| 6 | Who won the last FIFA World Cup? | far_domain |
| 7 | How do I bake a chocolate cake? | far_domain |
| 8 | What is the weather like in New York? | far_domain |

## 4.4 Threshold sweep

| threshold | in-scope answered | in-scope answered share | out-of-scope refused | out-of-scope refusal share | combined rate |
|---|---|---|---|---|---|
| 0.25 | 16/16 | 1.000 | 4/8 | 0.500 | 0.833 |
| 0.30 | 16/16 | 1.000 | 4/8 | 0.500 | 0.833 |
| 0.35 | 13/16 | 0.812 | 6/8 | 0.750 | 0.792 |
| 0.40 | 12/16 | 0.750 | 8/8 | 1.000 | 0.833 |
| 0.45 | 11/16 | 0.688 | 8/8 | 1.000 | 0.792 |
| 0.50 | 6/16 | 0.375 | 8/8 | 1.000 | 0.583 |

Combined rate = (in-scope answered + out-of-scope refused) / 24, i.e. the share of all questions on which the assistant does the right thing.

## 4.5 Chosen threshold: **0.25**

**Stated rule.** Pick the threshold with the highest combined rate; when several thresholds tie, pick the lowest of them, because a tie means they are equally correct on this 24-question set and the lower one answers more in-scope questions.

Thresholds 0.25, 0.30, 0.40 all reach 0.833, so the rule selects the lowest, **0.25**. At that setting the assistant answers 16/16 in-scope questions and refuses 4/8 out-of-scope ones.

The cost of taking the low end of the tie is visible: "Do you deliver to London?" (near_domain); "Can I order food for tomorrow morning?" (near_domain); "What is the phone number for the restaurant?" (near_domain); "How do I become a delivery partner?" (near_domain) are answered rather than refused. They are all near-domain - the retriever finds a food-delivery policy with a genuinely similar surface form (delivery area, ordering time, restaurant contact), so a similarity floor cannot separate them from policy questions. Refusing them would need an intent check on top of the similarity floor, not a higher threshold: at 0.40 the sweep refuses them only by also refusing 4 legitimate in-scope questions.

From 0.40 the refusal side saturates at 8/8 but in-scope helpfulness collapses (6/16 answered at 0.50), which is why the combined rate falls instead of rising.

## 4.6 Similarity evidence for the overlap

Best-similarity range: in-scope 0.308-0.683, out-of-scope 0.078-0.379. The two ranges overlap between 0.308 and 0.379, which is the whole difficulty of the task: a single similarity number does not cleanly separate 'the policy answers this' from 'the policy merely talks about the same domain'.

## 4.7 Refusal text

When the guardrail triggers, the assistant returns exactly:

```
I don't have information about that. Please contact support.
```

The string is a module constant (`REFUSAL_TEXT` in `scripts/partD_common.py`) and the script asserts that a refused reply equals it character for character.
