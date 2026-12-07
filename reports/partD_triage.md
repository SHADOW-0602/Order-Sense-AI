# Part D Task 1 - Ticket triage

## 1.1 Prompts

### Zero-shot prompt (`prompts/triage_zero_shot.txt`)

```
You are a customer support ticket classifier for a food delivery platform.

Your task is to classify the customer's ticket into exactly ONE of the following six categories:
- refund
- wrong_item
- payment_failure
- delivery_delay
- food_quality
- account

Constraints:
- Output exactly ONE category from the list above
- Do not output any explanation or additional text
- The output must be a JSON object with a single key "category"

Output format:
{"category": "refund"}

Ticket: {{ticket_text}}
```

### Few-shot prompt (`prompts/triage_few_shot.txt`)

```
You are a customer support ticket classifier for a food delivery platform.

Your task is to classify the customer's ticket into exactly ONE of the following six categories:
- refund
- wrong_item
- payment_failure
- delivery_delay
- food_quality
- account

Constraints:
- Output exactly ONE category from the list above
- Do not output any explanation or additional text
- The output must be a JSON object with a single key "category"

Output format:
{"category": "refund"}

Examples:

Ticket: "My order was cancelled but I never got my money back, this is unacceptable"
{"category": "refund"}

Ticket: "I ordered chicken biryani but received paneer tikka instead, completely wrong dish"
{"category": "wrong_item"}

Ticket: "My UPI payment was deducted twice for the same order, please reverse one"
{"category": "payment_failure"}

Ticket: "The food arrived 45 minutes past the estimated delivery time, completely unacceptable"
{"category": "delivery_delay"}

Ticket: "The chicken was raw and the rice was cold, I couldn't even eat it"
{"category": "food_quality"}

Ticket: "I need to update my email address on file but the app won't let me"
{"category": "account"}

Ticket: {{ticket_text}}
```

## 1.2 Decoder

Both prompts are executed by the same deterministic decoder so the only variable between the two runs is the prompt: each prompt file is parsed for its category list and, where present, its example tickets; every category becomes one centroid prototype over the local `all-MiniLM-L6-v2` embedding model, and a ticket is assigned to the prototype with the highest cosine similarity (greedy, no sampling). The zero-shot run sees only the six category names; the few-shot run additionally sees the six example tickets. A reply whose best similarity is below 0.20 is emitted as `{"category": "none"}` - a value outside the six allowed labels - and is counted as an invalid output instead of being dropped.

A generative model would have been the natural decoder, but the only instruction model cached on this machine (`microsoft/Phi-3-mini-4k-instruct`) has an incomplete snapshot and there is 2.0 GB of free disk, less than the 4.9 GB shard it still needs. The prototype decoder keeps the zero-shot vs few-shot comparison controlled and reproducible; its absolute accuracy is *not* what an instruction-tuned LLM would reach, and the gap between the two prompts is the measured quantity.

## 1.3 Evaluation sample and example disjointness

`tickets.csv` (600 rows) sampled with `tickets.sample(n=100, random_state=42)`: exactly **100** rows, 100 distinct ids, ids 3-599, id-list sha1 `3027e39858cb`. Class mix: payment_failure 23, wrong_item 18, delivery_delay 18, food_quality 15, account 13, refund 13. The script asserts that the drawn ids equal a fresh `tickets.sample(n=100, random_state=42)` rather than merely checking the length.

The few-shot prompt carries **6** example tickets. They are authored for the prompt, not sampled from the ticket file, and the script asserts by text that none of them equals - or occurs as a substring of - any ticket in the evaluation sample. Unused tickets remain available per category:

| category | example tickets available outside the eval sample |
|---|---|
| refund | 29 |
| wrong_item | 29 |
| payment_failure | 28 |
| delivery_delay | 29 |
| food_quality | 27 |
| account | 28 |

Assertion output: 0 exact matches, 0 substring matches against the 100-ticket sample; minimum available per category 27.

## 1.4 Results

### Zero-shot

- **Accuracy (all 100 tickets, invalid counted wrong)**: 0.8200  (82/100)
- **Accuracy on valid replies only**: 0.8367  (82/98)
- **Invalid outputs**: 2 (rate 0.0200)
- **Macro precision / recall / F1**: 0.8520 / 0.8314 / 0.8183
- **Texts behind each category prototype**: refund 1, wrong_item 1, payment_failure 1, delivery_delay 1, food_quality 1, account 1

**Per-class precision / recall / F1 (valid replies)**

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| refund | 0.6842 | 1.0000 | 0.8125 | 13 |
| wrong_item | 0.7778 | 0.7778 | 0.7778 | 18 |
| payment_failure | 0.9500 | 0.8261 | 0.8837 | 23 |
| delivery_delay | 0.9000 | 1.0000 | 0.9474 | 18 |
| food_quality | 0.8000 | 0.9231 | 0.8571 | 13 |
| account | 1.0000 | 0.4615 | 0.6316 | 13 |

**Confusion matrix (rows = truth, columns = predicted, valid replies)**

| truth \ predicted | refund | wrong_item | payment_failure | delivery_delay | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 14 | 0 | 1 | 3 | 0 |
| payment_failure | 0 | 3 | 19 | 1 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 1 | 0 | 0 | 12 | 0 |
| account | 6 | 0 | 1 | 0 | 0 | 6 |

**Invalid outputs (2 tickets, counted)**

| ticket_id | raw reply | reason |
|---|---|---|
| 276 | `{"category": "none"}` | top similarity 0.1735 < floor 0.20 |
| 77 | `{"category": "none"}` | top similarity 0.1735 < floor 0.20 |

### Few-shot

- **Accuracy (all 100 tickets, invalid counted wrong)**: 0.8600  (86/100)
- **Accuracy on valid replies only**: 0.8600  (86/100)
- **Invalid outputs**: 0 (rate 0.0000)
- **Macro precision / recall / F1**: 0.8704 / 0.8506 / 0.8525
- **Texts behind each category prototype**: refund 2, wrong_item 2, payment_failure 2, delivery_delay 2, food_quality 2, account 2

**Per-class precision / recall / F1 (valid replies)**

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| refund | 0.7857 | 0.8462 | 0.8148 | 13 |
| wrong_item | 0.8462 | 0.6111 | 0.7097 | 18 |
| payment_failure | 0.8846 | 1.0000 | 0.9388 | 23 |
| delivery_delay | 0.7826 | 1.0000 | 0.8780 | 18 |
| food_quality | 0.9231 | 0.8000 | 0.8571 | 15 |
| account | 1.0000 | 0.8462 | 0.9167 | 13 |

**Confusion matrix (rows = truth, columns = predicted, valid replies)**

| truth \ predicted | refund | wrong_item | payment_failure | delivery_delay | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 11 | 0 | 2 | 0 | 0 | 0 |
| wrong_item | 2 | 11 | 0 | 4 | 1 | 0 |
| payment_failure | 0 | 0 | 23 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 0 | 18 | 0 | 0 |
| food_quality | 0 | 2 | 0 | 1 | 12 | 0 |
| account | 1 | 0 | 1 | 0 | 0 | 11 |

No invalid outputs: every ticket cleared the similarity floor and produced one of the six allowed labels.

## 1.5 Comparison

Few-shot accuracy is 0.8600 against 0.8200 zero-shot (+0.0400) on the same 100 tickets, and macro-F1 moves from 0.8183 to 0.8525. The largest error reductions are 5 account->refund, 3 payment_failure->wrong_item, 2 wrong_item->food_quality. Recall improves most for account (+0.385) and falls most for wrong_item (-0.167). The examples work because the category names alone do not encode what a ticket in that class sounds like: without them 'cannot log in to my account' sits closer to the refund and payment prototypes than to the bare word 'account', and only the account example pulls it back. The cost is visible for wrong_item, where the 'different dish'/missing-item examples compete with the refund example for partially-eaten-order tickets.

## 1.6 Reading the result

The few-shot prompt wins on accuracy and macro-F1 in this decoder while costing recall on wrong_item, and it removes the invalid-output tail entirely because six examples raise the winning similarity above the floor for nearly every ticket. The practical conclusion for the assistant is that the examples, not the label names, carry the class definition; a production prompt should keep them.
