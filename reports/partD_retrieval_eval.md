# Part D Task 3 - Retrieval evaluation

16 golden questions, top-10 per retriever. Dense uses cosine similarity in the Chroma collection built by `partD_build_index.py` (`sentence-transformers/all-MiniLM-L6-v2`); BM25 uses a letter-and-digit tokeniser (`[a-z0-9]+`) so policy ids such as `ZPOL-GC-04` are searchable as their own tokens instead of being split on the hyphens; hybrid fuses the two with reciprocal rank fusion at k = 60; the cross-encoder re-ranks the fused top-10 with `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## 3.1 Rank table

Rank of the expected policy, `miss` when it is outside the top-10.

| question | dense | bm25 | hybrid | cross_encoder |
|---|---|---|---|---|
| 1 | 2 | 8 | 3 | 7 |
| 2 | 1 | 3 | 1 | 1 |
| 3 | 1 | 1 | 1 | 2 |
| 4 | 6 | 1 | 3 | 1 |
| 5 | 5 | miss | 9 | 6 |
| 6 | 1 | 1 | 1 | 1 |
| 7 | 1 | 2 | 1 | 1 |
| 8 | 1 | miss | 1 | 1 |
| 9 | 1 | 1 | 1 | 1 |
| 10 | 1 | miss | 7 | 1 |
| 11 | 1 | 2 | 1 | 1 |
| 12 | 1 | 1 | 1 | 1 |
| 13 | 10 | 1 | 2 | 1 |
| 14 | 1 | 1 | 1 | 1 |
| 15 | 1 | 2 | 1 | 1 |
| 16 | 1 | 1 | 1 | 1 |

## 3.2 Metrics

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| dense | 0.812 | 0.810 |
| bm25 | 0.750 | 0.622 |
| hybrid | 0.875 | 0.776 |
| cross_encoder | 0.875 | 0.863 |

Hit Rate@3 counts ranks 1-3 and ignores misses; MRR averages 1/rank with 0 for a miss. Both columns are computed from the table above in the same run, and the script re-parses the finished table and recomputes them to prove the two agree.

Best Hit Rate@3: **cross_encoder** (0.875). Hybrid beats the dense retriever on Hit Rate@3 by +0.062, and the cross-encoder changes MRR by +0.087 over the fused list it re-ranks.

## 3.3 Failure analyses

### Q4: "My food came 40 minutes later than promised, do I get anything?" (expected `ZPOL-DL-01`)

| retriever | rank |
|---|---|
| dense | 6 |
| bm25 | 1 |
| hybrid | 3 |
| cross_encoder | 1 |

- **Query terms absent from the policy:** `food`, `came`, `later`, `anything`.
- **Policy terms absent from the query:** `delivery`, `exceeds`, `arrival`, `time`, `more`, `delay`, `credit`, `added`.
- **Cause:** the wording differs, not the topic. `bm25` recovers the policy at rank 1 because it still shares surface terms with it, while the dense encoder reads the paraphrase as a different intent. An alias or query-rewrite layer is the fix.

### Q5: "The delivery partner is not picking up calls" (expected `ZPOL-DL-02`)

| retriever | rank |
|---|---|
| dense | 5 |
| bm25 | miss |
| hybrid | 9 |
| cross_encoder | 6 |

- **Query terms absent from the policy:** `delivery`, `partner`, `picking`, `calls`.
- **Policy terms absent from the query:** `rider`, `cannot`, `reached`, `minutes`, `support`, `assigns`, `order`, `informs`.
- **Cause:** no retriever puts the policy in the top-3, so the failure is shared by the whole stack rather than a ranking artefact: the query describes the situation in vocabulary the policy never uses. Retrieval cannot fix this alone - the answer needs a query rewrite or a clarifying follow-up before the policy is even searchable.


## 3.4 Fusion details

- Reciprocal rank fusion with **k = 60**: `score(d) = 1/(60 + rank_dense(d)) + 1/(60 + rank_bm25(d))`.
- Fuses the top 10 of dense and the top 10 of BM25; ties break on dense rank, then BM25 rank, then policy id, so the order is reproducible.
- A document found by only one retriever still scores 1/(60 + rank); that is why a single strong BM25 hit can outrank a mid-list dense hit that the other retriever also found late.

## 3.5 What the table says

BM25 misses 3 questions outright (Q5, Q8, Q10), the cases where the query shares no token with the policy. Dense never misses but is outside the top-3 on 3 questions, so the two retrievers fail on different questions - which is exactly the case for fusion. The remaining ceiling is lexical: when the customer's words and the policy's words do not overlap at all, no ranker in this stack can bridge it.
