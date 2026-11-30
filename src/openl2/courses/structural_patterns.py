"""Shared structural-pattern predicates for authoring and runtime selection."""

from __future__ import annotations

import re


PLACEHOLDER_RE = re.compile(r"<[^<>]+>")
def is_word_order_pattern(text: str) -> bool:
    """Return whether a concept orders at least two constituents."""

    if not text:
        return False
    placeholder_count = len(PLACEHOLDER_RE.findall(text))
    fixed_text = PLACEHOLDER_RE.sub("", text).strip(" ,.…")
    return placeholder_count >= 2 or (placeholder_count == 1 and bool(fixed_text))
