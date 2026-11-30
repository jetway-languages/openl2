from __future__ import annotations

from collections.abc import Callable, Iterable
import logging

from .base import Token, is_punctuation, token_kind


_CHINESE_PRONOUN_PREFIXES = ("我们", "你们", "他们", "她们", "它们", "我", "你", "他", "她", "它", "您")
_CHINESE_PRODUCTIVE_AFTER_PRONOUN_PREFIXES = (
    "可以",
    "会",
    "想",
    "要",
    "能",
    "是",
    "有",
    "不",
    "没",
    "在",
    "去",
    "说",
    "叫",
    "姓",
    "的",
)
_CHINESE_NEGATOR_PREFIXES = ("不", "没")
_CHINESE_NEGATOR_FOLLOWERS = ("是", "有", "会", "想", "要", "能", "在", "去", "说", "喜欢", "好")
_CHINESE_MODAL_PREFIXES = ("可以", "会", "想", "要", "能")
_CHINESE_COMMON_VERB_PREFIXES = (
    "说",
    "去",
    "来",
    "吃",
    "喝",
    "买",
    "看",
    "听",
    "写",
    "读",
    "学",
    "做",
    "用",
    "找",
    "问",
    "叫",
    "住",
    "喜欢",
    "爱",
)
_CHINESE_FINAL_PARTICLES = ("吗", "呢", "吧")
_CHINESE_ASPECT_PARTICLES = ("了",)


def _is_punctuation_text(text: str) -> bool:
    return is_punctuation(text)


def _has_prefix(text: str, prefixes: tuple[str, ...]) -> bool:
    return text.startswith(prefixes)


def split_chinese_segment_for_learning(segment: str) -> list[str]:
    """Split high-confidence productive grammar pieces inside a Chinese segment."""
    if len(segment) <= 1 or segment.isspace() or _is_punctuation_text(segment):
        return [segment]

    for particle in _CHINESE_FINAL_PARTICLES:
        if segment.endswith(particle) and len(segment) > len(particle):
            return [*split_chinese_segment_for_learning(segment[: -len(particle)]), particle]

    for particle in _CHINESE_ASPECT_PARTICLES:
        if segment.endswith(particle) and len(segment) > len(particle):
            stem = segment[: -len(particle)]
            if _has_prefix(stem, _CHINESE_COMMON_VERB_PREFIXES):
                return [*split_chinese_segment_for_learning(stem), particle]

    for pronoun in _CHINESE_PRONOUN_PREFIXES:
        if segment.startswith(pronoun) and len(segment) > len(pronoun):
            remainder = segment[len(pronoun) :]
            if _has_prefix(remainder, _CHINESE_PRODUCTIVE_AFTER_PRONOUN_PREFIXES):
                return [pronoun, *split_chinese_segment_for_learning(remainder)]

    for negator in _CHINESE_NEGATOR_PREFIXES:
        if segment.startswith(negator) and len(segment) > len(negator):
            remainder = segment[len(negator) :]
            if _has_prefix(remainder, _CHINESE_NEGATOR_FOLLOWERS):
                return [negator, *split_chinese_segment_for_learning(remainder)]

    for modal in _CHINESE_MODAL_PREFIXES:
        if segment.startswith(modal) and len(segment) > len(modal):
            remainder = segment[len(modal) :]
            if _has_prefix(remainder, _CHINESE_COMMON_VERB_PREFIXES):
                return [modal, *split_chinese_segment_for_learning(remainder)]

    return [segment]


class ChineseTokenizer:
    def __init__(self, segmenter: Callable[[str], Iterable[str]] | None = None) -> None:
        self.segmenter = segmenter

    def _segmenter(self) -> Callable[[str], Iterable[str]]:
        if self.segmenter is not None:
            return self.segmenter

        import jieba

        jieba.setLogLevel(logging.ERROR)
        return jieba.cut

    def tokenize(self, text: str, *, include_spaces: bool = False) -> list[Token]:
        tokens: list[Token] = []
        offset = 0
        for segment in self._segmenter()(text):
            for token_text in split_chinese_segment_for_learning(segment):
                if not token_text:
                    continue
                token_end = offset + len(token_text)
                kind = token_kind(token_text)
                if include_spaces or kind != "space":
                    tokens.append(Token(text=token_text, start=offset, end=token_end, kind=kind))
                offset = token_end

        return tokens


def tokenize_chinese_for_learning(
    text: str,
    *,
    segmenter: Callable[[str], Iterable[str]] | None = None,
    include_spaces: bool = False,
) -> list[Token]:
    return ChineseTokenizer(segmenter=segmenter).tokenize(text, include_spaces=include_spaces)
