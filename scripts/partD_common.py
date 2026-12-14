"""Shared helpers for the Part D support-assistant scripts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHROMA_DIR = PROJECT_ROOT / "chroma_store"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# The refusal string is fixed by the brief; the guardrail must emit it verbatim.
REFUSAL_TEXT = "I don't have information about that. Please contact support."

LABELS = ["refund", "wrong_item", "payment_failure", "delivery_delay", "food_quality", "account"]

_TOKEN = re.compile(r"[a-z0-9]+")

_EMBEDDER = None


def embedder():
    """The local sentence-embedding model, loaded once per process."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def embed(texts: Sequence[str]) -> np.ndarray:
    """Unit-length embeddings, so a dot product is the cosine similarity."""
    return np.asarray(embedder().encode(list(texts), normalize_embeddings=True))


def tokenize(text: str) -> list[str]:
    """Letter-and-digit tokeniser (keeps policy ids such as ZPOL-GC-04 intact)."""
    return _TOKEN.findall(text.lower())


STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "my", "i", "is",
    "are", "do", "does", "did", "can", "what", "which", "how", "when", "until",
    "after", "before", "from", "with", "me", "you", "it", "this", "that", "there",
    "be", "been", "was", "were", "will", "would", "should", "get", "got", "have",
    "has", "had", "at", "by", "not", "no", "if", "so", "than", "then", "all", "any",
}


def content_tokens(text: str) -> list[str]:
    """Lower-case tokens with stopwords removed, for overlap measures."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


def centroid(vectors: np.ndarray) -> np.ndarray:
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def md_table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def write_report(path: Path, lines: Iterable[str] | str) -> Path:
    """Write a report from either a finished string or an iterable of lines."""
    text = lines if isinstance(lines, str) else "\n".join(lines)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text, encoding="utf-8")
    print(f"Report written to {path}")
    return path
