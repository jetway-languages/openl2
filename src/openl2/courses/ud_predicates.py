"""Pure-stdlib UD slot predicate parser and evaluator shared with runtime matchers.

Supports:
- Standard UD morphological features (``Tense=Past``, ``Number!=Plur``)
- Exact ``lemma`` and ``surface``/``text`` matching
- Affix predicates: ``form_ends``, ``form_starts``, ``lemma_ends``, ``lemma_starts``
- Regex predicates: ``form_regex=/.../``, ``lemma_regex=/.../`` (case-insensitive)
- Declarative stem-transform predicate: ``form_from_lemma=RULE1|RULE2`` where each rule
  has the form ``[-strip_suffix]:[prefix]+[suffix]`` or ``[-strip_suffix]:(double)+[suffix]``
  (e.g., ``:+est``, ``-y:+iest``, ``-e:+est``, ``:(double)+est``, ``-en:+te|-en:+ten``,
  ``-en:ge+t|-n:ge+t``, ``-ar:+o``). A suffix may include a hyphen between
  letters for an attached pronoun, as in ``-ar:+á-lo`` (convidar → convidá-lo).
"""

from __future__ import annotations

import re
from functools import lru_cache

SLOT_FEATURE_RE = re.compile(r"([\w_]+)(!?=)(/[^/<>]+/|[\w_|:+\-()]+)")
SLOT_RE = re.compile(r"<([^<>,]+)((?:,\s*[\w_]+!?=(?:/[^/<>]+/|[\w_|:+\-()]+))*)>")

AFFIX_FEATURE_KEYS: frozenset[str] = frozenset({
    "form_ends",
    "form_starts",
    "form_regex",
    "lemma_ends",
    "lemma_starts",
    "lemma_regex",
    "form_from_lemma",
})

_FORM_FROM_LEMMA_RULE_RE = re.compile(
    r"^(?:-([^\W\d_]+))?:([^\W\d_]*)(\(double\))?\+((?:[^\W\d_]+(?:-[^\W\d_]+)?)?)$"
)


@lru_cache(maxsize=256)
def compile_slot_regex(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


@lru_cache(maxsize=1024)
def parse_slot_features(feature_str: str) -> tuple[tuple[str, bool, str], ...]:
    """Parse ``', k=v, k!=v, form_regex=/.../'`` into ``(key, negated, value)`` tuples."""
    parsed: list[tuple[str, bool, str]] = []
    for key, op, val in SLOT_FEATURE_RE.findall(feature_str):
        negated = op == "!="
        k_lower = key.casefold()
        if val.startswith("/") and val.endswith("/"):
            if k_lower not in {"form_regex", "lemma_regex"}:
                raise ValueError(f"Regex value {val!r} is only allowed on form_regex or lemma_regex, not {key!r}")
            inner = val[1:-1]
            try:
                compile_slot_regex(inner)
            except re.error as error:
                raise ValueError(f"Invalid regex in dependency slot {key}{op}{val}: {error}") from error
            parsed.append((key, negated, inner))
        elif k_lower == "form_from_lemma":
            for alt in val.split("|"):
                if not _FORM_FROM_LEMMA_RULE_RE.fullmatch(alt):
                    raise ValueError(
                        f"Invalid form_from_lemma rule {alt!r} in {key}{op}{val}; "
                        "expected '[-strip]:[prefix]+[(double)][suffix]'"
                    )
            parsed.append((key, negated, val))
        else:
            parsed.append((key, negated, val))
    return tuple(parsed)


def apply_form_from_lemma(lemma: str, rule: str) -> str | None:
    """Derive the expected regular surface form from ``lemma`` using one ``form_from_lemma`` rule."""
    m = _FORM_FROM_LEMMA_RULE_RE.fullmatch(rule)
    if m is None or not lemma:
        return None
    strip_suffix, prefix, double_flag, add_suffix = m.groups()
    stem = lemma.casefold()
    if strip_suffix:
        s_cf = strip_suffix.casefold()
        if not stem.endswith(s_cf) or len(stem) <= len(s_cf):
            return None
        stem = stem[: -len(s_cf)]
    if double_flag:
        if not stem:
            return None
        stem = stem + stem[-1]
    return f"{prefix.casefold()}{stem}{add_suffix.casefold()}"


def form_matches_lemma_rules(surface: str, lemma: str, rules_spec: str) -> bool:
    """Return True if ``surface`` equals any regular form derived from ``lemma`` by ``rules_spec``."""
    if not surface or not lemma:
        return False
    surf_cf = surface.casefold()
    for alt in rules_spec.split("|"):
        derived = apply_form_from_lemma(lemma, alt)
        if derived is not None and surf_cf == derived:
            return True
    return False
