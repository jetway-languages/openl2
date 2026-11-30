from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Literal, Protocol
import unicodedata


TokenKind = Literal["word", "punct", "space"]
DEFAULT_TOKEN_SIGNATURE = "default"


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    kind: TokenKind = "word"
    reading: str | None = None
    reading_is_unique: bool = False
    lemma: str | None = None


class LanguageTokenizer(Protocol):
    def tokenize(self, text: str, *, include_spaces: bool = False) -> list[Token]: ...


class TextSpan(Protocol):
    start: int
    end: int


def is_no_space_language(language: str | None) -> bool:
    return str(language or "").lower().startswith(("zh", "ja"))


def is_punctuation(text: str) -> bool:
    if not text:
        return False
    if len(text) > 1:
        return all(is_punctuation(ch) for ch in text)
    if text in ".,'?¿!¡-\"":
        return True
    return unicodedata.category(text).startswith("P")


def token_kind(text: str) -> TokenKind:
    if text.isspace():
        return "space"
    if is_punctuation(text):
        return "punct"
    return "word"


def _token_spec_value(token: object, key: str) -> Any:
    if isinstance(token, Mapping):
        return token.get(key)
    return getattr(token, key)


def token_signature_for_specs(token_specs: Iterable[object] | None) -> str:
    specs = list(token_specs or [])
    if not specs:
        return DEFAULT_TOKEN_SIGNATURE

    payload = [
        {
            "text": str(_token_spec_value(token, "text") or ""),
            "start": int(_token_spec_value(token, "start")),
            "end": int(_token_spec_value(token, "end")),
            "kind": str(_token_spec_value(token, "kind") or ""),
        }
        for token in specs
    ]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "tok:" + sha256(serialized.encode("utf-8")).hexdigest()[:24]


def span_boundaries(spans: Iterable[TextSpan]) -> frozenset[int]:
    return frozenset(boundary for span in spans for boundary in (span.start, span.end))


def split_token_at_boundaries(token: Token, boundaries: frozenset[int]) -> list[Token]:
    token_boundaries = [
        token.start,
        *sorted(boundary for boundary in boundaries if token.start < boundary < token.end),
        token.end,
    ]
    refined: list[Token] = []
    for start, end in zip(token_boundaries, token_boundaries[1:]):
        relative_start = start - token.start
        relative_end = end - token.start
        refined.append(
            Token(
                text=token.text[relative_start:relative_end],
                start=start,
                end=end,
                kind=token.kind,
            )
        )
    return refined


def split_tokens_at_span_boundaries(tokens: Iterable[Token], spans: Iterable[TextSpan]) -> list[Token]:
    """Refine tokens wherever an annotation starts or ends inside one."""
    boundaries = span_boundaries(spans)
    return [piece for token in tokens for piece in split_token_at_boundaries(token, boundaries)]
