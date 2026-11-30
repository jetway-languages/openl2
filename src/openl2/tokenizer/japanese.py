from __future__ import annotations

from functools import lru_cache
from threading import local

from sudachipy import Dictionary, SplitMode

from .base import Token, token_kind


@lru_cache(maxsize=1)
def _dictionary() -> Dictionary:
    return Dictionary(dict="core")


@lru_cache(maxsize=4096)
def _unique_reading(surface: str) -> bool:
    return len({entry.reading_form() for entry in _dictionary().lookup(surface)}) == 1


class JapaneseTokenizer:
    """Preserve source spans while analyzing words and their contextual readings."""

    def __init__(self) -> None:
        # Dictionary data can be shared, but Sudachi tokenizers are thread-local.
        self._local = local()

    def tokenize(self, text: str, *, include_spaces: bool = False) -> list[Token]:
        if not hasattr(self._local, "tokenizer"):
            self._local.tokenizer = _dictionary().tokenizer()
        tokens: list[Token] = []
        for morpheme in self._local.tokenizer.tokenize(text, SplitMode.B):
            start, end = morpheme.begin(), morpheme.end()
            surface = text[start:end]
            kind = token_kind(surface)
            if kind == "space" and not include_spaces:
                continue
            reading = morpheme.reading_form() if kind == "word" and not morpheme.is_oov() else None
            if reading and morpheme.part_of_speech()[0] == "助詞":
                reading = {"は": "ワ", "へ": "エ", "を": "オ"}.get(surface, reading)
            tokens.append(Token(
                text=surface, start=start, end=end, kind=kind, reading=reading,
                lemma=morpheme.dictionary_form() if kind == "word" else None,
                reading_is_unique=bool(reading) and _unique_reading(surface)
                and morpheme.part_of_speech()[1] != "固有名詞",
            ))
        return tokens
