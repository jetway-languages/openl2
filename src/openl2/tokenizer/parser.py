from __future__ import annotations

from .base import LanguageTokenizer, Token, is_no_space_language
from .chinese import ChineseTokenizer
from .default import DefaultTokenizer
from .japanese import JapaneseTokenizer


class Parser:
    def __init__(
        self,
        *,
        default_tokenizer: LanguageTokenizer | None = None,
        chinese_tokenizer: LanguageTokenizer | None = None,
        japanese_tokenizer: LanguageTokenizer | None = None,
    ) -> None:
        self.default_tokenizer = default_tokenizer or DefaultTokenizer()
        self.chinese_tokenizer = chinese_tokenizer or ChineseTokenizer()
        self.japanese_tokenizer = japanese_tokenizer or JapaneseTokenizer()

    def tokenizer_for_language(self, language: str | None) -> LanguageTokenizer:
        normalized = str(language or "").lower()
        if not is_no_space_language(normalized):
            return self.default_tokenizer
        if normalized.startswith("zh"):
            return self.chinese_tokenizer
        return self.japanese_tokenizer

    def tokenize(self, text: str, language: str | None, *, include_spaces: bool = False) -> list[Token]:
        return self.tokenizer_for_language(language).tokenize(text, include_spaces=include_spaces)
