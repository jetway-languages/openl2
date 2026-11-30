from __future__ import annotations

from dataclasses import dataclass

from .base import Token, is_no_space_language
from .parser import Parser


TokenMap = dict[int, str]
_DEFAULT_PARSER = Parser()


@dataclass(frozen=True)
class AnnotationTokenSpan:
    token_id: int
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class AnnotationTokenization:
    text: str
    spans: dict[int, AnnotationTokenSpan]

    @property
    def tokens(self) -> TokenMap:
        return {token_id: token_span.text for token_id, token_span in self.spans.items()}

    def surface_text(self, token_ids: list[int]) -> str:
        pieces = []
        for run in _token_runs(token_ids, self.spans):
            pieces.append(self.text[self.spans[run[0]].start : self.spans[run[-1]].end])
        return " ... ".join(pieces)


def _is_cjk_character(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3005 <= codepoint <= 0x3007
        or 0x3040 <= codepoint <= 0x30FF
        or 0x31F0 <= codepoint <= 0x31FF
        or 0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0xFF66 <= codepoint <= 0xFF9F
        or 0x20000 <= codepoint <= 0x3134F
    )


def _annotation_pieces(token: Token) -> list[Token]:
    if token.kind != "word" or not any(_is_cjk_character(character) for character in token.text):
        return [token]

    pieces: list[Token] = []
    run_start = 0
    for index, character in enumerate(token.text):
        if not _is_cjk_character(character):
            continue
        if run_start < index:
            pieces.append(
                Token(
                    text=token.text[run_start:index],
                    start=token.start + run_start,
                    end=token.start + index,
                    kind="word",
                )
            )
        pieces.append(
            Token(
                text=character,
                start=token.start + index,
                end=token.start + index + 1,
                kind="word",
            )
        )
        run_start = index + 1

    if run_start < len(token.text):
        pieces.append(
            Token(
                text=token.text[run_start:],
                start=token.start + run_start,
                end=token.end,
                kind="word",
            )
        )
    return pieces


def annotation_tokenization(
    text: str,
    language: str,
    *,
    parser: Parser | None = None,
) -> AnnotationTokenization:
    token_parser = parser or _DEFAULT_PARSER
    tokens = token_parser.tokenize(text, language)
    if is_no_space_language(language):
        tokens = [piece for token in tokens for piece in _annotation_pieces(token)]

    spans = {
        token_id: AnnotationTokenSpan(
            token_id=token_id,
            text=token.text,
            start=token.start,
            end=token.end,
        )
        for token_id, token in enumerate(tokens, start=1)
    }
    return AnnotationTokenization(text=text, spans=spans)


def annotation_tokenization_from_map(text: str, tokens: TokenMap) -> AnnotationTokenization:
    spans: dict[int, AnnotationTokenSpan] = {}
    cursor = 0
    for token_id, token_text in sorted(tokens.items()):
        if not token_text:
            raise ValueError(f"Annotation token {token_id} is empty")
        start = text.find(token_text, cursor)
        if start < 0:
            raise ValueError(f"Annotation token {token_id} {token_text!r} does not occur after offset {cursor}")
        if text[cursor:start] and not text[cursor:start].isspace():
            raise ValueError(f"Annotation tokens leave uncovered text at {cursor}:{start}")
        end = start + len(token_text)
        spans[token_id] = AnnotationTokenSpan(
            token_id=token_id,
            text=token_text,
            start=start,
            end=end,
        )
        cursor = end
    if text[cursor:] and not text[cursor:].isspace():
        raise ValueError(f"Annotation tokens leave uncovered text at {cursor}:{len(text)}")
    return AnnotationTokenization(text=text, spans=spans)


def _token_runs(
    token_ids: list[int],
    token_spans: dict[int, AnnotationTokenSpan],
) -> list[list[int]]:
    ids = [token_id for token_id in sorted(set(token_ids)) if token_id in token_spans]
    if not ids:
        return []

    runs = [[ids[0]]]
    for token_id in ids[1:]:
        if token_id == runs[-1][-1] + 1:
            runs[-1].append(token_id)
        else:
            runs.append([token_id])
    return runs
