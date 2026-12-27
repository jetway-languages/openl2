"""Read written whole numbers in Korean, keeping their units separate.

A digit string has no one-to-one alignment with its spoken components.
In 200미터 the same three digits realize both 이 and 백. In 2시 20분
the readings of the two numbers use different counting systems.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .linguistic_analysis import AnalysisToken


_DIGITS = "영일이삼사오육칠팔구"
_ONES = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
_NATIVE_UNITS = frozenset("개 명 권 마리 장 잔 사람 켤레 벌 송이 병 살 대 그루 그릇 통 시간 곳 가지 달 채 상자".split())
_GROUPED = r"[1-9][0-9]{0,2}(?:,[0-9]{3}){1,5}"
_NUMBER = re.compile(rf"(?:0|[1-9][0-9]{{0,15}}|{_GROUPED})")
# Before dependency parsing, keep the grouped digits and their attached
# Korean unit/particle in one token. Kiwi can then align the single SN.
# A comma between items, a decimal and a phone number are not grouped counts.
GROUPED_COUNT_TOKEN = _GROUPED + r"[가-힣]*"
_MONTHS = ("", "일월", "이월", "삼월", "사월", "오월", "유월", "칠월", "팔월", "구월", "시월", "십일월", "십이월")


@dataclass(frozen=True, slots=True)
class NumberReading:
    start: int
    end: int
    parts: tuple[tuple[str, str], ...]
    unit: str = ""
    native: bool = False

    def lexemes(self) -> Iterator[tuple[int, int, str, str]]:
        """Group spans by the written digits, then the following counter."""
        for text, pos in dict.fromkeys(self.parts):
            yield self.start, self.end, text, pos
        if self.unit:
            pos = "numeral" if self.unit in {"십", "백", "천", "만", "억", "조"} else "classifier"
            yield self.end, self.end + len(self.unit), self.unit, pos


def _native(n: int) -> tuple[tuple[str, str], ...]:
    if n == 20:
        return (("스무", "determiner"),)
    tens, ones = divmod(n, 10)
    terms = []
    if tens:
        terms.append((_TENS[tens], "numeral"))
    if ones:
        terms.append((_ONES[ones], "determiner" if ones <= 4 else "numeral"))
    return tuple(terms)


def _sino(n: int) -> tuple[tuple[str, str], ...]:
    if n == 0:
        return (("영", "noun"),)
    words = []
    for i, scale in ((12, "조"), (8, "억"), (4, "만"), (0, "")):
        group, n = divmod(n, 10**i)
        if not group:
            continue
        if group != 1 or scale != "만":
            for place, name in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
                digit, group = divmod(group, place)
                if not digit:
                    continue
                if place == 10:
                    words.append(("" if digit == 1 else _DIGITS[digit]) + name)
                else:
                    if digit != 1 or place == 1:
                        words.append(_DIGITS[digit])
                    if name:
                        words.append(name)
        if scale:
            words.append(scale)
    return tuple((word, "numeral") for word in words)


def number_reading(token: AnalysisToken) -> NumberReading | None:
    """Interpret one aligned SN. Keep phone numbers and decimals out."""
    parts = token.morphemes
    ordinal = bool(parts and parts[0].tag == "XPN" and parts[0].form == "제")
    i = int(ordinal)
    if len(parts) <= i or parts[i].tag != "SN":
        return None
    number = parts[i]
    if number.start != i or token.text[i:number.end] != number.form or not _NUMBER.fullmatch(number.form):
        return None
    digits = number.form.replace(",", "")
    if len(digits) > 16:
        return None
    value = int(digits)
    start, end = token.start + i, token.start + number.end
    unit = ""
    if len(parts) > i + 1:
        following = parts[i + 1]
        if following.tag in {"NNB", "NNG", "NR"} and following.start == number.end:
            unit = following.form
            if token.text[following.start:following.end] != unit:
                return None
        elif not following.tag.startswith(("J", "VC", "XS")):
            return None
    if not ordinal and unit == "월" and 1 <= value <= 12:
        return NumberReading(start, end + 1, ((_MONTHS[value], "noun"),))
    # Small, spoken counts and 12-hour clock times contrast with calendar
    # dates, minutes, labels, measurements and 24-hour timetable hours.
    native = not ordinal and (0 < value < 100 and unit in _NATIVE_UNITS or 0 < value <= 12 and unit == "시")
    return NumberReading(start, end, _native(value) if native else _sino(value), unit, native)


def number_evidence(word: AnalysisToken, citation: str, pos: str | None, start: int, end: int) -> bool:
    if start < word.start or end > word.end or pos not in {"noun", "numeral", "determiner", "classifier"}:
        return False
    if citation == "퍼센트" and pos == "classifier" and word.text[start - word.start:end - word.start] == "%":
        return True
    reading = number_reading(word)
    return bool(reading and (start, end) == (reading.start, reading.end) and (citation, pos) in reading.parts)
