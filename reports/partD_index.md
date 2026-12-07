# Part D Task 2 - Retrieval index

`scripts/partD_build_index.py` deletes and recreates `chroma_db/`, so the store always matches `data/help_center.json` (18 policies). Embeddings come from the local `sentence-transformers/all-MiniLM-L6-v2` model, normalised to unit length so that a dot product is a cosine similarity.

## 2.1 Indexed strings

Each document is embedded as `<doc_id>: <text>`, because the policy id is the only handle for a policy in the corpus and one golden question is answered by the id alone ("What does ZPOL-GC-04 say?"). The id is also kept as the Chroma id, and the two-letter category is stored as metadata for filtered queries.

| doc_id | indexed string (first 90 chars) | length |
|---|---|---|
| ZPOL-RF-01 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery wh... | 126 |
| ZPOL-RF-02 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the... | 142 |
| ZPOL-RF-03 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most ... | 119 |
| ZPOL-DL-01 | ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay... | 131 |
| ... | | |

## 2.2 Chunking justification

Measured document lengths: policy text alone runs 61-130 characters, and the indexed string (`<doc_id>: <text>`) runs up to **142** characters. Both maxima sit well below the 300-character chunk size, so every policy is a single chunk. Splitting would actively hurt: these are self-contained one- or two-sentence policies whose meaning depends on the whole sentence ('within 5 to 7 working days', 'at most 50 percent of the food value'), and a split would also separate a policy id from the text a question asks about. The measured maximum is the justification - no document comes near 300 characters, so no chunk boundary is needed.

Documents longer than 300 characters after prefixing: 0.

## 2.3 Assertions

| assertion | measured | result |
|---|---|---|
| collection count equals the number of policies | 18 == 18 | pass |
| embedding dimension equals the model output dimension | 384 | pass |
| every vector has unit length | max abs(norm - 1) = 1.19e-07 | pass |
| distance space is cosine | `cosine` | pass |
| metadata filter returns only the requested category | 3 ids, all `RF` | pass |

## 2.4 Collection count and a metadata-filtered query

Collection `help_center` holds **18** items.

Metadata-filtered query `'refund for a cancelled order'` with `where={"category": "RF"}`, top 5:

| rank | doc_id | similarity |
|---|---|---|
| 1 | ZPOL-RF-02 | 0.6288 |
| 2 | ZPOL-RF-03 | 0.6075 |
| 3 | ZPOL-RF-01 | 0.5109 |

The same query without a filter returns ZPOL-RF-02 (0.6288), ZPOL-RF-03 (0.6075), ZPOL-RF-01 (0.5109) first, which is the same refund family - the filter is a scope control, not a relevance fix, and it is what keeps a question about refunds from being answered out of a payment or partner policy.
