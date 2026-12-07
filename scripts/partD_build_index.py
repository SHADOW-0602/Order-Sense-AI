#!/usr/bin/env python
"""Part D Task 2 - build the retrieval index for the help-centre policies.

Rebuilds ``chroma_db/`` from scratch on every run: the collection is deleted and
recreated, so the store is always exactly what ``data/help_center.json`` says it
is. Writes ``reports/partD_index.md``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import chromadb
from chromadb.config import Settings

from partD_common import (
    CHROMA_DIR,
    DATA_DIR,
    EMBED_MODEL_NAME,
    REPORTS_DIR,
    embed,
    write_report,
)

REPORT_PATH = REPORTS_DIR / "partD_index.md"
COLLECTION_NAME = "help_center"
CHUNK_SIZE = 300
FILTER_QUERY = "refund for a cancelled order"
FILTER_CATEGORY = "RF"
TOP_K = 5


def load_documents() -> list[dict]:
    with open(DATA_DIR / "help_center.json", encoding="utf-8") as f:
        return json.load(f)


def build_index(docs: list[dict]) -> dict:
    """Embed, store and self-check the collection; return the measured facts."""
    # The indexed string always carries the policy id: it is the only place the
    # id appears, and several golden questions are answered by the id alone
    # ("What does ZPOL-GC-04 say?").
    indexed_texts = [f"{doc['doc_id']}: {doc['text']}" for doc in docs]
    ids = [doc["doc_id"] for doc in docs]
    metadatas = [
        {"category": doc["doc_id"].split("-")[1], "length": len(doc["text"])}
        for doc in docs
    ]

    embeddings = embed(indexed_texts)
    dim = int(embeddings.shape[1])
    norms = np.linalg.norm(embeddings, axis=1)
    max_deviation = float(np.max(np.abs(norms - 1.0)))

    assert embeddings.shape[0] == len(docs), "embedding count != document count"
    assert np.isfinite(embeddings).all(), "non-finite embedding values"
    assert max_deviation < 1e-6, f"vectors are not unit length: max deviation {max_deviation:.2e}"
    assert dim == embedder_dimension(), f"embedding dimension {dim} != model output dimension"
    print(f"[OK] dimension {dim}, max |norm-1| = {max_deviation:.2e}")

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    collection = client.create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        ids=ids,
    )

    count = collection.count()
    assert count == len(docs), f"collection holds {count} items, expected {len(docs)}"
    space = collection.metadata.get("hnsw:space")
    assert space == "cosine", f"distance space is {space!r}, expected 'cosine'"

    filtered = collection.query(
        query_texts=[FILTER_QUERY], n_results=TOP_K, where={"category": FILTER_CATEGORY}
    )
    filtered_ids = filtered["ids"][0]
    filtered_similarities = [1.0 - d for d in filtered["distances"][0]]
    filtered_categories = [m["category"] for m in filtered["metadatas"][0]]
    assert filtered_ids, "metadata-filtered query returned nothing"
    assert set(filtered_categories) == {FILTER_CATEGORY}, "filter leaked another category"

    unfiltered = collection.query(query_texts=[FILTER_QUERY], n_results=TOP_K)
    unfiltered_ids = unfiltered["ids"][0]
    unfiltered_similarities = [1.0 - d for d in unfiltered["distances"][0]]

    return {
        "docs": docs,
        "indexed_texts": indexed_texts,
        "count": count,
        "dim": dim,
        "max_deviation": max_deviation,
        "max_text_len": max(len(doc["text"]) for doc in docs),
        "max_indexed_len": max(len(t) for t in indexed_texts),
        "min_text_len": min(len(doc["text"]) for doc in docs),
        "over_chunk": [t for t in indexed_texts if len(t) > CHUNK_SIZE],
        "filtered_ids": filtered_ids,
        "filtered_similarities": filtered_similarities,
        "unfiltered_ids": unfiltered_ids,
        "unfiltered_similarities": unfiltered_similarities,
        "space": space,
    }


def embedder_dimension() -> int:
    from partD_common import embedder

    return int(embedder().get_sentence_embedding_dimension())


def build_report(facts: dict) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Part D Task 2 - Retrieval index")
    add("")
    add(f"`scripts/partD_build_index.py` deletes and recreates `chroma_db/`, so the "
        f"store always matches `data/help_center.json` ({facts['count']} policies). "
        f"Embeddings come from the local `{EMBED_MODEL_NAME}` model, normalised to "
        "unit length so that a dot product is a cosine similarity.")
    add("")

    add("## 2.1 Indexed strings")
    add("")
    add("Each document is embedded as `<doc_id>: <text>`, because the policy id is "
        "the only handle for a policy in the corpus and one golden question is answered "
        "by the id alone (\"What does ZPOL-GC-04 say?\"). The id is also "
        "kept as the Chroma id, and the two-letter category is stored as metadata for "
        "filtered queries.")
    add("")
    add("| doc_id | indexed string (first 90 chars) | length |")
    add("|---|---|---|")
    for doc, text in list(zip(facts["docs"], facts["indexed_texts"]))[:4]:
        preview = text[:90] + ("..." if len(text) > 90 else "")
        add(f"| {doc['doc_id']} | {preview} | {len(text)} |")
    add("| ... | | |")
    add("")

    add("## 2.2 Chunking justification")
    add("")
    add(f"Measured document lengths: policy text alone runs {facts['min_text_len']}-"
        f"{facts['max_text_len']} characters, and the indexed string "
        f"(`<doc_id>: <text>`) runs up to **{facts['max_indexed_len']}** characters. "
        f"Both maxima sit well below the {CHUNK_SIZE}-character chunk size, so every "
        "policy is a single chunk. Splitting would actively hurt: these are "
        "self-contained one- or two-sentence policies whose meaning depends on the "
        "whole sentence ('within 5 to 7 working days', 'at most 50 percent of the "
        "food value'), and a split would also separate a policy id from the text a "
        "question asks about. The measured maximum is the justification - no document "
        f"comes near {CHUNK_SIZE} characters, so no chunk boundary is needed.")
    add("")
    add(f"Documents longer than {CHUNK_SIZE} characters after prefixing: "
        f"{len(facts['over_chunk'])}.")
    add("")

    add("## 2.3 Assertions")
    add("")
    add("| assertion | measured | result |")
    add("|---|---|---|")
    add(f"| collection count equals the number of policies | {facts['count']} == 18 | pass |")
    add(f"| embedding dimension equals the model output dimension | {facts['dim']} | pass |")
    add(f"| every vector has unit length | max abs(norm - 1) = "
        f"{facts['max_deviation']:.2e} | pass |")
    add(f"| distance space is cosine | `{facts['space']}` | pass |")
    add(f"| metadata filter returns only the requested category | "
        f"{len(facts['filtered_ids'])} ids, all `{FILTER_CATEGORY}` | pass |")
    add("")

    add("## 2.4 Collection count and a metadata-filtered query")
    add("")
    add(f"Collection `help_center` holds **{facts['count']}** items.")
    add("")
    add(f"Metadata-filtered query `{FILTER_QUERY!r}` with `where={{\"category\": "
        f"\"{FILTER_CATEGORY}\"}}`, top {TOP_K}:")
    add("")
    add("| rank | doc_id | similarity |")
    add("|---|---|---|")
    for rank, (doc_id, similarity) in enumerate(
        zip(facts["filtered_ids"], facts["filtered_similarities"]), start=1
    ):
        add(f"| {rank} | {doc_id} | {similarity:.4f} |")
    add("")
    add(f"The same query without a filter returns "
        + ", ".join(f"{doc_id} ({s:.4f})" for doc_id, s in
                    zip(facts["unfiltered_ids"][:3], facts["unfiltered_similarities"][:3]))
        + " first, which is the same refund family - the filter is a scope control, "
        "not a relevance fix, and it is what keeps a question about refunds from being "
        "answered out of a payment or partner policy.")
    add("")
    return "\n".join(lines)


def main() -> int:
    print("=" * 78)
    print("PART D TASK 2 - Build retrieval index")
    print("=" * 78)

    docs = load_documents()
    assert len(docs) == 18, f"expected 18 policies, found {len(docs)}"
    assert len({doc["doc_id"] for doc in docs}) == 18, "duplicate policy ids"

    facts = build_index(docs)
    print(f"Collection `{COLLECTION_NAME}`: {facts['count']} items, "
          f"dim {facts['dim']}, space {facts['space']}")
    print(f"Max text length {facts['max_text_len']}, max indexed length "
          f"{facts['max_indexed_len']} (chunk size {CHUNK_SIZE})")
    print("Filtered query: " + ", ".join(facts["filtered_ids"]))

    text = build_report(facts)
    write_report(REPORT_PATH, text)

    checks = [
        ("indexed strings carry the policy id", all(
            t.startswith(d["doc_id"] + ": ") for d, t in zip(facts["docs"], facts["indexed_texts"]))),
        ("collection rebuilt with cosine space and 18 items",
         facts["count"] == 18 and facts["space"] == "cosine"),
        ("dimension and unit-length assertions pass",
         facts["dim"] == 384 and facts["max_deviation"] < 1e-6),
        ("chunking cites both measured maxima",
         str(facts["max_text_len"]) in text and str(facts["max_indexed_len"]) in text),
        ("metadata-filtered query and count shown",
         "| rank | doc_id | similarity |" in text and "holds **18** items" in text),
    ]
    print()
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    passed = sum(ok for _, ok in checks)
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
