from __future__ import annotations

import re

from .base import Token, token_kind


class DefaultTokenizer:
    def tokenize(self, text: str, *, include_spaces: bool = False) -> list[Token]:
        word_tokens = [(match.group(), match.start()) for match in re.finditer(r"\w+|[^\w\s]", text, re.UNICODE)]
        tokens: list[Token] = []
        for token_text, offset in word_tokens:
            if tokens:
                previous_end = tokens[-1].end
                if previous_end < offset and include_spaces:
                    space_text = text[previous_end:offset]
                    tokens.append(Token(text=space_text, start=previous_end, end=offset, kind="space"))
            tokens.append(Token(text=token_text, start=offset, end=offset + len(token_text), kind=token_kind(token_text)))
        return tokens
