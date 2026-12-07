"""Output guardrails: mask personal data and drop links outside the allowlist.

Card numbers are matched before phone numbers, because a 16-digit PAN without
separators would otherwise lose its first ten digits to the phone pattern and
leave six digits exposed.
"""

from __future__ import annotations

import re
from typing import Any

ALLOWED_DOMAINS = {"trusted-site.com", "company.com", "help.example.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b")
PHONE_RE = re.compile(r"(?:\+91[ -]?)?\b(?:\d{3}[-. ]\d{3}[-. ]\d{4}|\d{10})\b")
URL_RE = re.compile(r"https?://[^\s]+")
DOMAIN_RE = re.compile(r"https?://([^/]+)")


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, phone numbers and card numbers with placeholders."""
    counts = {"email": 0, "phone": 0, "card": 0}

    masked, counts["card"] = CARD_RE.subn("[CARD]", text)
    masked, counts["phone"] = PHONE_RE.subn("[PHONE]", masked)
    masked, counts["email"] = EMAIL_RE.subn("[EMAIL]", masked)
    return masked, counts


def filter_links(text: str, allowed: set[str] | None = None) -> tuple[str, list[str], list[str]]:
    """Replace links whose domain is not allowlisted; return kept and removed URLs."""
    allowed = ALLOWED_DOMAINS if allowed is None else allowed
    removed: list[str] = []
    kept: list[str] = []

    def replace(match: re.Match) -> str:
        url = match.group(0).rstrip(".,);")
        domain = DOMAIN_RE.match(url)
        host = domain.group(1).lower() if domain else ""
        if host in allowed:
            kept.append(url)
            return match.group(0)
        removed.append(url)
        return "[REMOVED LINK]"

    return URL_RE.sub(replace, text), kept, removed


def guard_output(text: str, allowed: set[str] | None = None) -> dict[str, Any]:
    """Full output guard: mask PII first, then drop non-allowlisted links."""
    masked, counts = mask_pii(text)
    filtered, kept, removed = filter_links(masked, allowed)
    return {
        "input": text,
        "output": filtered,
        "pii_counts": counts,
        "links_kept": kept,
        "links_removed": removed,
    }
