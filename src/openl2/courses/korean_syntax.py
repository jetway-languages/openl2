"""Links expressed inside the Korean space-delimited word (어절).

In 비가 와요, Universal Dependencies attaches 비가 to 와요 directly. There is
no separate case token for the subject marker. A match on that marker can
explain the attachment, provided the morpheme and the actual edge agree.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from .korean_morphology import Morpheme
from .korean_particles import quotation_start, quoted_host
from .korean_predicates import REPORT_LINKS, reported_connective
from .korean_word_forms import contracted_dative, nominal_boundary

if TYPE_CHECKING:
    from .construction_providers import ProviderGraph
    from .dependency_patterns import DependencyMatch
    from .linguistic_analysis import AnalysisToken, LinguisticAnalysis


_NUMBER = {"NR", "SN"}
_NOMINAL = {"NNG", "NNP", "NNB", "NP", "SL", *_NUMBER}
_PREDICATE = {"VV", "VA", "VX", "XSV", "XSA", "VCP", "VCN"}
_PARTICLE_RELATION = {"JKS": "nsubj", "JKC": "ccomp", "JKO": "obj", "JKB": "obl", "JKG": "nmod"}
_STOP = re.compile(r"(?:(?<!\d)\.|\.(?!\d)|[?!。？！\n])")
_NATIVE_NUMBER = re.compile(r"(?:(?:스물|서른|마흔|쉰|예순|일흔|여든|아흔)?(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)"
                            r"|열(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)?|스무|서른|마흔|쉰|예순|일흔|여든|아흔)")
_COUNTERS = frozenset("개 명 분 사람 마리 권 장 잔 그릇 컵 봉지 번 대 통 켤레 벌 살 병 조각 송이 자루 시간 시 달 해 주 주일 "
                      "줄 바퀴 채 척 편 상자 판 곳 군데 가지 팀 차례 걸음 타래 입 숟가락 정거장 접시 그루".split())
_UNMARKED_OBJECT_VERBS = frozenset("주 마시 먹 만나 사 읽 입 열 닫 타 찍 찾 좋아하 싫어하 고르 보 하 쓰 빌리 나누 준비하 팔 알려주 받 물어보 그리".split())
_ADDRESS = frozenset("씨 선생님 교수님 사장님 약사님 의사선생님 아버님 어머님 아버지 어머니 할머니 할아버지 여러분".split())
_OCCURRENCE = frozenset("고장 화 짜증 사고 소리 냄새 땀 피 눈물 열 탈".split())
_UNMARKED_TIME = frozenset("오늘 어제 내일 그제 엊그제 그저께 모레 글피 그날 이날 그때 지난주 지난달 다음날 지난해 작년 올해 내년 금년 "
                            "이번주 이번달 처음 요즘 지금 아까 나중 잠시 잠깐 매일 매년 매주 매달 때때로 방금 금방 그동안 한동안".split())
_DATE_NOUN = re.compile(r"(?:(?:월|화|수|목|금|토|일)요일|(?:[0-9일이삼사오유육칠팔구시십]+)월)")
_POSITION = frozenset("앞 뒤 안 밖 위 아래 밑 왼쪽 오른쪽 곁 옆 사이 가운데 맞은편 건너편 근처 속 주변 뒤쪽 앞쪽 내 외 입구 출구".split())
_TIME_UNIT = frozenset("초 분 시간 일 주 주일 개월 년 달 해".split())
_MEASURE = _TIME_UNIT | frozenset("원 달러 미터 킬로미터 킬로 그램 킬로그램 퍼센트 번 차례".split())
SU_FORMS = frozenset({"-을 수 있다/ㄹ 수 있다", "-을/ㄹ 수밖에 없다", "-을/ㄹ 수도 있다"})


def is_bare_nominal(t: AnalysisToken) -> bool:
    return _nominal(t) and all(tag in _NOMINAL or tag in {"XSN", "XPN"} for tag in _tags(t))


def native_numeral(t: AnalysisToken) -> bool:
    return bool(t.morphemes and t.morphemes[-1].tag in {"MM", "NR"} and _NATIVE_NUMBER.fullmatch(t.text))


def classifier(t: AnalysisToken) -> bool:
    return bool(_nominal(t) and t.morphemes[0].form in _COUNTERS and not any(
        m.tag in {"XSV", "XSA"} for m in t.morphemes
    ))


def _quantity(t: AnalysisToken) -> bool:
    return native_numeral(t) or t.text == "몇" or bool(t.morphemes and all(
        m.tag in _NUMBER for m in t.morphemes
    ))


def _time_adverb(word: AnalysisToken) -> bool:
    return word.text in _UNMARKED_TIME or _DATE_NOUN.fullmatch(word.text) is not None


def _tags(t: AnalysisToken) -> tuple[str, ...]:
    return tuple(m.tag.split("-")[0] for m in t.morphemes)


def _predicate(t: AnalysisToken) -> bool:
    tags = _tags(t)
    if tags[-2:] == ("ETM", "NNG"):
        # The adjective in 까만색 describes 색 inside a colour noun.
        return False
    return any(p in _PREDICATE for p in tags) or (bool(tags) and tags[-1] == "EF")


def contracted_intention(word: AnalysisToken, ending: str) -> bool:
    """Distinguish 가려다가 (about to go) from 가다가 (already going)."""
    parts = word.morphemes
    return (
        len(parts) >= 4 and parts[-3].form in {"려고", "으려고"} and parts[-3].tag == "EC"
        and parts[-2].tag == "VX" and parts[-2].form == "하" and parts[-2].start == parts[-2].end
        and parts[-1].tag == "EC" and parts[-1].form == ending
    )


def _nominal(t: AnalysisToken) -> bool:
    parts = t.morphemes
    # In 시간에 대한 불만족이 ... the negative prefix is inside
    # the subject. A prefixed adjective such as 불가능한 is a modifier.
    return bool(parts) and (
        parts[0].tag in _NOMINAL or (
            len(parts) >= 2 and parts[0].tag == "XPN" and parts[1].tag in {"NNG", "NNP"}
            and not _predicate(t)
        )
    )


def _finite(t: AnalysisToken) -> bool:
    if _focused_question(t):
        # In 언제 올지는 몰라요, 올지는 is not a sentence ending,
        # even if Kiwi reports ㄹ지/EF before the topic particle.
        return False
    return any(m.tag == "EF" for m in t.morphemes[-2:])


def _focused_question(word: AnalysisToken) -> str | None:
    parts = word.morphemes
    if (len(parts) >= 3 and parts[-1].tag in {"JX", "JKO"} and parts[-1].form in {"도", "는", "를"}
            and parts[-2].tag in {"EC", "EF"}):
        end = parts[-2].form.translate(_JAMO)
        if end in {"는지", "은지", "ㄴ지", "을지", "ㄹ지"}:
            return end
    return None


def _adjoined(first: AnalysisToken, second: AnalysisToken) -> bool:
    """An auxiliary requires an overt linking ending on its neighbour."""
    if not first.morphemes or not second.morphemes:
        return False
    link, verb = first.morphemes[-1], second.morphemes[0]
    if (link.tag == "JX" and link.form in {"는", "도", "만"} and len(first.morphemes) >= 3
            and (first.morphemes[-2].tag, first.morphemes[-2].form) == ("EC", "지")):
        # In 잡지도 못했다 the focus particle intervenes between
        # -지 and the negative auxiliary. Compare 지도 with a noun.
        return _predicate(first) and verb.tag == "VX" and verb.form in {"않", "못하", "말"}
    if link.tag == "JX" and link.form in {"만", "도"}:
        # The focus particle scopes over a nominalized predicate in
        # 쉬기만 했어요. Compare 운동만 했어요 with an ordinary noun.
        return bool(
            len(first.morphemes) >= 3 and _predicate(first)
            and (first.morphemes[-2].tag, first.morphemes[-2].form) == ("ETN", "기")
            and verb.tag in {"VV", "VX"} and verb.form == "하"
        )
    if link.tag == "ETM" and link.form in {"을", "ᆯ", "ㄹ"}:
        # In 읽을 만하다 and 떨어질 뻔했다 the dependent noun takes
        # 하다. The adjective in 답이 뻔했다 has neither dependent.
        return bool(
            _predicate(first) and verb.tag == "NNB" and verb.form in {"뻔", "만"}
            and len(second.morphemes) > 1
            and (second.morphemes[1].tag == "XSA" or verb.form == "만" and second.morphemes[1].tag == "VX")
            and second.morphemes[1].form == "하"
        )
    if link.tag == "EF" and link.form in {"ᆯ까", "을까", "ㄹ까"}:
        return verb.tag == "VX" and verb.form == "보"
    if link.tag != "EC":
        return False
    if link.form == "게" and first.morphemes[0].form in {"어떻", "이렇", "그렇", "저렇"}:
        # 어떻게 해요? and 이렇게 됐어요 express manner.
        return False
    if verb.tag == "VX":
        return True
    return verb.tag == "VV" and (
        (verb.form == "되" and link.form in {"어야", "아야", "여야", "어도", "아도", "게"})
        or (verb.form == "하" and link.form in {"게", "어야", "아야", "고자", "으려고", "려고"})
        or (verb.form == "하" and first.morphemes[0].form == "싶" and link.form == "어")
    )


def _modified_noun(words: list[AnalysisToken]) -> AnalysisToken | None:
    """A relative clause can precede another modifier, as in 있는 작은 집."""
    for i, word in enumerate(words):
        parts = word.morphemes
        if not parts:
            return None
        if (word.dependency == "advmod" and i + 1 < len(words)
                and word.head_start == words[i + 1].start and words[i + 1].morphemes
                and words[i + 1].morphemes[-1].tag == "ETM"):
            # In 선택한 가장 큰 이유, 가장 modifies 큰, not 선택하다.
            continue
        if parts[-1].tag in {"MM", "ETM"}:
            continue
        if _nominal(word) and not any(p.tag in {"XSV", "XSA"} for p in parts):
            return word
        return None
    return None


def _compound_head(member: AnalysisToken, head: AnalysisToken) -> bool:
    """In 생긴 주요 문제 the first noun belongs to the modified noun phrase."""
    return (
        member.dependency in {"compound", "nmod:unmarked"} and member.head_start == head.start
        and member.end + 1 == head.start and _nominal(head)
        and (is_bare_nominal(member) or (_tags(member) == ("XR",) and member.pos == "NOUN"))
    )


def _conjecture(verb: AnalysisToken, noun: AnalysisToken, judgement: AnalysisToken) -> bool:
    """A clause modifying 것 with an immediately following 같- judgement."""
    return bool(
        verb.morphemes and verb.morphemes[-1].tag == "ETM"
        and noun.text in {"것", "거"} and noun.morphemes and noun.morphemes[0].tag == "NNB"
        and judgement.morphemes and judgement.morphemes[0].form == "같"
        and judgement.morphemes[0].tag == "VA"
        and verb.end + 1 == noun.start and noun.end + 1 == judgement.start
    )


def modal_group(action: AnalysisToken, bound: AnalysisToken, state: AnalysisToken) -> bool:
    """Overt -(으)ㄹ + dependent 수 + 있/없, including 수가 and 수도.

    The noun in 마실 수도 (a water supply) or 남은 수 (a count)
    cannot be identified from its spelling or its part of speech alone.
    """
    return bool(
        bound.text in {"수", "수가", "수는", "수도", "수밖에"}
        and action.morphemes and action.morphemes[-1].tag == "ETM"
        and action.morphemes[-1].form in {"ᆯ", "ㄹ", "을"}
        and bound.morphemes and bound.morphemes[0].form == "수" and bound.morphemes[0].tag == "NNB"
        and all(p.tag.startswith("J") for p in bound.morphemes[1:])
        and state.morphemes and state.morphemes[0].form in {"있", "없"}
        and action.end + 1 == bound.start and bound.end + 1 == state.start
    )


def _modal_heads(words: list[AnalysisToken]) -> None:
    """Keep one external governor for a modal predicate.

    KAIST sometimes attaches 올 to the preceding noun or to the
    reporting verb in 올 수 있는지 물어보라고 했다. The ending on
    있는지 gives the link to 물어보라고. Retain that governor on 올,
    just as in the simple 올 수 있어요. Identifying the question or
    the modifier still requires a separate match on the ending.
    """
    for i, (verb, bound, state) in enumerate(zip(words, words[1:], words[2:])):
        if not modal_group(verb, bound, state):
            continue
        clause = {verb.start, bound.start, state.start}
        following = words[i + 3:]
        ending = state.morphemes[-1]
        if state.dependency == "ROOT":
            label, parent = "ROOT", verb.start
        elif (verb.dependency == "ROOT" or bound.dependency == "ROOT") and not any(
            w.dependency == "ROOT" and _finite(w) for w in following
        ):
            # Do not orphan an independent answer. When the parser
            # rooted 올 수 없다고 말했다 at 올, _interpret_clause has
            # already promoted 말했다. Only then move the whole clause.
            continue
        elif ending.tag == "ETM" and (noun := _modified_noun(following)):
            if noun.start not in {verb.head_start, state.head_start}:
                continue
            label, parent = "acl", noun.start
        elif (_focused_question(state) and state.dependency in {"advcl", "ccomp", "dislocated", "obj"}
              and any(w.start == state.head_start and _predicate(w) for w in following)):
            label, parent = "ccomp", state.head_start
        elif (ending.tag == "EC" and state.dependency in {"advcl", "ccomp"}
              and state.head_start not in clause
              and any(w.start == state.head_start and _predicate(w) for w in following)):
            label, parent = state.dependency, state.head_start
        elif (ending.tag == "ETN" and ending.form == "기" and following
              and state.dependency == "nmod" and state.head_start == following[0].start
              and following[0].morphemes and following[0].morphemes[0].form == "때문"):
            label, parent = "nmod", state.head_start
        else:
            continue
        words[i] = verb.model_copy(update={"dependency": label, "head_start": parent})
        words[i + 1] = bound.model_copy(update={"dependency": "aux", "head_start": verb.start})
        words[i + 2] = state.model_copy(update={"dependency": "fixed", "head_start": bound.start})


def _interpret_clause(words: list[AnalysisToken]) -> Iterator[AnalysisToken]:
    """Resolve conflicts between KAIST attachments and overt Korean marking.

    A predicted obj on 학생증이 is contradicted by the case morpheme.
    Prefer an existing predicate head. If it is itself a case-marked noun,
    look to the right for the predicate in this clause. No course knowledge
    is consulted, so a missing marker still fails preparation.
    """
    if not words:
        return
    heads = {word.start: word for word in words}
    predicates = [w for w in words if _predicate(w)]
    final = [
        w for i, w in enumerate(words) if _finite(w)
        and not (i + 1 < len(words) and _adjoined(w, words[i + 1]))
    ]
    roots = [w for w in words if w.dependency == "ROOT"]
    root = roots[0] if len(roots) == 1 else None
    # KAIST often roots 아니요, 맵지 않아요 at 아니요, or 먹으러
    # 가요 at 먹으러. Keep the lexical head of an auxiliary chain,
    # including -ㄹ 수 있다. Leave multiple finite clauses alone.
    original_root = root
    if root and len(final) == 1 and root.morphemes and root.start < final[0].start:
        if (root.morphemes[-1].tag in {"IC", "JKS", "JKB", "JX", "JKO", "JKC", "JC", "JKV", "JKG",
                                        "EC", "ETN", "ETM", *_NOMINAL}
                or (is_bare_nominal(root) and root.morphemes[-1].tag == "XSN"
                    and root.morphemes[-1].form in {"씩", "쯤"})):
            index = words.index(final[0])
            while index > 0 and _adjoined(words[index - 1], words[index]):
                index -= 1
            if index > 1 and modal_group(words[index - 2], words[index - 1], words[index]):
                index -= 2
                while index > 0 and _adjoined(words[index - 1], words[index]):
                    index -= 1
            if words[index].start > root.start:
                root = words[index]
    elif (root and not predicates and root.morphemes and root is not words[-1]
          and root.morphemes[-1].tag in {"JKG", "JC"} and _nominal(words[-1])):
        # A heading or signature such as 유나의 동생 can have a
        # nominal root. Its genitive modifier does not head the phrase.
        root = words[-1]
    elif (root and not final and root is not words[-1] and is_bare_nominal(root)
          and len(predicates) == 1 and predicates[0] is words[-1]
          and words[-1].morphemes[0].form in {"있", "없"}
          and words[-1].morphemes[-1].tag == "ETN"):
        # 화요일 모임 없음 is a complete nominalized notice.
        root = words[-1]

    for i, word in enumerate(words):
        parts = word.morphemes
        head = heads.get(word.head_start)
        if not parts or head is None or not word.dependency:
            yield word
            continue
        if word is root or (word.dependency == "ROOT" and word is not original_root):
            yield word.model_copy(update={"dependency": "ROOT", "head_start": word.start})
            continue
        last = parts[-1]
        relation = _PARTICLE_RELATION.get(last.tag)
        after = words[i + 1:]
        next_word = after[0] if after else None
        if len(after) >= 2 and _conjecture(word, after[0], after[1]):
            yield word.model_copy(update={"head_start": after[0].start, "dependency": "acl"})
            continue
        if i and next_word and _conjecture(words[i - 1], word, next_word):
            yield word.model_copy(update={"head_start": next_word.start, "dependency": "nsubj"})
            continue
        if (i and _adjoined(words[i - 1], word)
                and (word.morphemes[0].tag == "VX" or word.morphemes[0].form in {"되", "뻔"})
                and last.tag not in {"EC", "ETN"}
                and (words[i - 1] is root or words[i - 1].head_start != word.start)
                and words[i - 1].end + 1 == word.start):
            # In 가고 싶어요 the auxiliary may have been attached to
            # an earlier place or interjection. Keep it next to 가고.
            yield word.model_copy(update={"head_start": words[i - 1].start, "dependency": "aux"})
            continue
        if (i and next_word and modal_group(words[i - 1], word, next_word)
                and words[i - 1].head_start != word.start):
            yield word.model_copy(update={"head_start": words[i - 1].start, "dependency": "aux"})
            continue
        governor = head if head.start > word.start and _predicate(head) else next(
            (w for w in after if _predicate(w)), None
        )
        if word is original_root and root is not word and _nominal(word) and last.tag in _NOMINAL:
            # A bare argument still needs an analysis of its attachment.
            # Do not silently absorb unmarked nouns into an auxiliary.
            relation, governor = "dep", root
        if last.tag == "JKB" and last.form == "보고":
            target = next((w for w in after if w.morphemes and w.morphemes[-1].tag in {"EC", "EF"}
                           and w.morphemes[-1].form in {"라고", "으라고", "자고", "냐고", "느냐고", "래요", "재요"}), None)
            if target:
                relation, governor = "obl", target
        if last.tag == "JKV":
            relation = "vocative"
        if last.tag == "ETN" and last.form == "기" and governor and governor.morphemes:
            # In 찾기 어렵다 and 걷기 좋다, the predicate of evaluation
            # takes the nominalized activity as its subject.
            if governor.morphemes[0].form in {
                "어렵", "힘들", "좋", "나쁘", "불편", "편하", "쉽", "싫", "귀찮", "위험", "필요", "알맞", "낫",
            }:
                relation = "csubj"
        if last.tag == "EC" and _predicate(word):
            if (word.text in {"테니", "테니까", "텐데"} and parts[0].form == "터"
                    and governor and governor.morphemes[-1].tag == "ETM"):
                # 옮길 테니 위에 있는 책을 치워 주세요. 있는 modifies
                # 책. The proposed division of labour concerns 치우다.
                governor = next((w for w in after if _predicate(w)
                                  and w.morphemes[-1].tag in {"EC", "EF"}), governor)
                relation = "advcl"
            elif next_word and _adjoined(word, next_word):
                # In 먹고 싶어서 왔어요 the auxiliary itself bears the
                # connective to the next clause. Keep that link available.
                if next_word.morphemes[-1].tag in {"EC", "ETN"}:
                    relation, governor = "xcomp", next_word
                elif (next_word.morphemes[-1].tag == "ETM" and next_word.morphemes[0].tag == "VX"
                        and next_word.head_start == word.start and (noun := _modified_noun(after[1:]))):
                    relation, governor = "acl", noun
                elif next_word.head_start != word.start or word is original_root:
                    relation, governor = "aux", next_word
            elif next_word and next_word.morphemes and next_word.morphemes[0].tag == "NNB":
                # Bound nominals require the specific construction.
                pass
            elif (next_word and last.form in {"는지", "은지", "ᆫ지"} and next_word.morphemes
                  and _predicate(next_word) and next_word.morphemes[0].form in {
                      "알", "모르", "묻", "물어보", "확인", "궁금", "판단", "결정", "기억", "살피",
                  }):
                relation, governor = "ccomp", next_word
            elif governor and (governor.start <= word.start or governor.morphemes[0].tag == "VX"):
                governor = next((w for w in after if _predicate(w) and w.morphemes[0].tag != "VX"), None)
                relation = "advcl"
            elif governor:
                relation = "advcl"
            if (relation == "advcl" and governor and governor.morphemes[-1].tag == "ETM"
                    and last.form in {"게", "도록"}
                    and (parts[0].tag == "VV" or parts[0].form in {"있", "없"})
                    and (noun := _modified_noun(after))
                    and noun.morphemes[-1].tag in {"JKO", "JKB"}
                    and (action := heads.get(noun.head_start)) and action.start > noun.start and _predicate(action)
                    and action.morphemes[-1].tag in {"EF", "EC"}):
                # In 보이게 굵은 글씨로 써요, 굵은 modifies 글씨.
                # The purpose concerns the action using that instrument.
                governor = action
            if relation == "advcl" and governor and "ETN" in _tags(governor) and governor.morphemes[-1].tag in {"JKS", "JX"}:
                # In 작아서 읽기가 힘들어요 the size explains the
                # difficulty, while reading is the activity being rated.
                if (evaluation := heads.get(governor.head_start)) and evaluation.start > governor.start and (
                    evaluation.morphemes and evaluation.morphemes[0].form in {"힘들", "어렵", "쉽", "좋", "나쁘"}
                ):
                    governor = evaluation
        if last.tag == "JX":
            if (last.form == "야" and len(parts) >= 3 and parts[-2].tag == "JKB" and parts[-2].form == "에"
                    and word.text.endswith("에야") and governor):
                relation = "obl"
            if (len(parts) >= 3 and next_word and _adjoined(word, next_word)
                    and parts[-2].form in {"지", "기"} and next_word.head_start != word.start):
                relation, governor = "xcomp", next_word
            elif len(parts) > 1 and last.form in {"은", "는"} and parts[-2].tag in {"EC", "EF"} and parts[-2].form in {
                "을지", "ᆯ지", "는지", "은지", "ᆫ지",
            }:
                relation = "dislocated"
            elif len(parts) > 1 and parts[-2].tag == "EC":
                relation = "advcl"
            elif last.form in {"나", "이나"} and _nominal(word):
                if parts[-2].tag == "JKB" or (i and _quantity(words[i - 1])):
                    relation = "obl"
                elif word.dependency not in {"obj", "nsubj", "obl"}:
                    relation = "dislocated"
            elif len(parts) > 2 and parts[-2].tag == "JX" and parts[-2].form in {"까지", "부터", "마다"} and last.form == "만":
                # The range is an oblique even when limited with 만.
                relation = "obl"
            elif last.form in {"은", "는", "ᆫ"}:
                relation = "dislocated"
            elif last.form in {"부터", "까지", "마다", "대로"}:
                relation = "obl"
            elif last.form in {"도", "만", "마저", "밖에"} and _nominal(word):
                # Focus particles can replace a case marker. Do not infer
                # a subject or object from their spelling alone.
                if word.dependency not in {"nsubj", "obj", "obl"}:
                    relation = "dislocated"
        if (i and words[i - 1].text == "몇" and _tags(word) == ("NNB",)
                and next_word and next_word.morphemes and next_word.morphemes[0].tag.startswith("VV")
                and next_word.morphemes[0].form in {"나오", "남", "오", "모이"}
                and not any(w.morphemes and w.morphemes[-1].tag == "JKS" for w in words[:i - 1])):
            # 몇 장 나왔어요? asks about the number of unstated items.
            # In 사진이 몇 장 나왔어요? 사진 is already the subject.
            relation, governor = "nsubj", next_word
        if last.tag == "JKG":
            governor = _modified_noun(after) or next((w for w in after if _nominal(w)), None)
        if (last.tag == "ETN" and next_word and next_word.morphemes and next_word.morphemes[0].form in {"전", "직전", "때문"}
                and next_word.morphemes[0].tag in {"NNB", "NNG"}):
            relation, governor = "nmod", next_word
        if last.tag == "ETN" and last.form == "기" and next_word and next_word.morphemes:
            stem = next_word.morphemes[0].form
            if (stem in {"쉽", "어렵", "편하", "힘들", "귀찮", "불편", "괜찮", "편"}
                    and any(m.tag.split("-")[0] in {"VA", "XSA"} for m in next_word.morphemes)):
                # The activity is evaluated by the adjacent adjective,
                # even when the adjective itself modifies another noun.
                relation, governor = "csubj", next_word
            elif stem == "위하" and next_word.morphemes[-1].tag in {"EC", "ETM"}:
                relation, governor = "nmod", next_word
            elif stem in {"시작", "시작하", "바라"} and _predicate(next_word):
                relation, governor = "xcomp" if stem != "바라" else "ccomp", next_word
            elif stem in {"모임", "대회", "행사", "수업", "활동", "봉사", "축제", "체험", "교실", "경기", "프로그램", "운동"} and (
                _nominal(next_word) and not _predicate(next_word)
            ):
                # 나무 심기 행사. The event is named for its activity.
                relation, governor = "nmod", next_word
        if last.tag == "IC" and len(parts) == 1 and governor:
            relation = "discourse"
        if last.tag == "MAG" and len(parts) == 1 and governor and word.start < governor.start:
            relation = "advmod"
        if (governor and last.form == "들" and last.tag in {"JX", "XSN"} and parts[0].tag == "MAG"
                and len(parts) == 2):
            relation = "advmod"
        if (word.text == "한번" and _tags(word) == ("MM", "NNB") and governor
                and governor.start > word.start and (governor.morphemes[0].tag in {"VV", "VX"}
                                                      or "XSV" in _tags(governor))):
            # 한번 먹어 보세요 invites a try. The separate count 한 번
            # and the particle-bearing 한번은 have their own analyses.
            relation = "advmod"
        if (is_bare_nominal(word) and next_word and next_word.text == "역시"
                and word.dependency == "dep" and word.head_start == next_word.start
                and (main := heads.get(next_word.head_start)) and main.start > next_word.start and _finite(main)
                and not any(w.morphemes and w.morphemes[-1].tag == "JKS"
                            for w in after if w.start < main.start)
                and (parts[0].tag in {"NP", "NNP"} or parts[0].form in {
                    "동생", "부모님", "아버지", "어머니", "형", "언니", "누나", "오빠", "선생님", "친구",
                })):
            # In 동생 역시 커피를 좋아해요 the person is a subject.
            # Keep 음식 역시 좋아해요 ambiguous without that evidence.
            relation, governor = "nsubj", main
        if (last.tag == "XSN" and last.form in {"씩", "쯤"} and len(parts) > 1 and governor
                and parts[0].tag in _NOMINAL):
            relation = "obl:unmarked"
        if (last.tag == "JX" and parts[0].tag == "MAG" and len(parts) >= 3
                and parts[-2].tag == "JKB" and parts[-2].form in {"서", "에서"} and governor):
            relation = "obl"
        if (last.tag == "JC" and (noun := _modified_noun(after))
                and noun.morphemes[0].form not in {"중", "가운데"}):
            relation, governor = "conj", noun
        if next_word and is_bare_nominal(word) and next_word.morphemes:
            verb = next_word.morphemes[0]
            if (parts[0].tag == "NR" and word.text in {"하나", "둘", "셋", "넷"}
                    and verb.form in {"주", "먹", "사", "골라", "고르", "가져가", "가져오"}
                    and verb.tag.startswith("VV") and not any(
                        t.morphemes and t.morphemes[-1].tag == "JKO" for t in words[max(0, i - 2):i]
                    )):
                relation, governor = "obj", next_word
            if (verb.tag.startswith(("VV", "VA")) and (first := parts[0]).tag in {"NNG", "NNP", "NP", "NNB"}
                    and first.form not in {"여기", "저기", "거기", "얼마", "어디", "언제", "우리", "저희", "나", "저"}):
                if (verb.form in _UNMARKED_OBJECT_VERBS and first.tag != "NNP") or (
                    (first.form, verb.form) in {("이야기", "듣"), ("얘기", "듣"), ("마중", "나가"),
                                               ("자리", "잡"), ("소풍", "가"), ("여행", "가")}):
                    relation, governor = "obj", next_word
                elif ((verb.form == "다니" and first.form in {"학교", "회사", "학원", "대학교", "고등학교"})
                      or verb.form == "떨" and first.form == "수다"):
                    relation, governor = "obj", next_word
                elif ((verb.form == "오" and word.text in {"전화", "문자", "연락", "답", "손님"})
                      or verb.form in {"있", "없", "되", "맞"} or (verb.form == "나" and first.form in _OCCURRENCE)):
                    relation, governor = "nsubj", next_word
                elif word.text in {"수고", "고생", "사람", "손님", "일", "돈", "기회", "시간"} and verb.form in {"많", "적"}:
                    relation, governor = "nsubj", next_word
                elif ((verb.form == "계시" and (word.text in _ADDRESS or word.text.endswith("님")))
                      or (verb.form == "깊" and word.text in {"인상", "관심", "관계", "생각", "관련"})):
                    relation, governor = "nsubj", next_word
            if (len(after) >= 2 and next_word.text in {"또한", "역시"} and _tags(next_word) == ("MAG",)
                    and any(p.tag in {"VA", "XSA"} for p in after[1].morphemes)):
                # The focus adverb separates the unmarked subject from
                # the adjective in 비용 또한 중요하다. A transitive
                # verb can instead take that noun as its object.
                relation, governor = "nsubj", after[1]
        # A bare time noun behaves as a temporal adjunct. It has no
        # implicit 에 for which to award credit. Preserve marked arguments
        # and the separate quantity in e.g. 물 한 병을 샀어요.
        previous = words[i - 1] if i else None
        if is_bare_nominal(word):
            if (next_word and next_word.morphemes and parts[0].tag in {"NNG", "NNP", "NR", "NP"}
                    and (next_word.morphemes[0].tag == "VCN"
                         or (next_word.morphemes[0].tag == "VA" and next_word.morphemes[0].form == "같"
                             and (next_word.morphemes[-1].tag in {"EF", "EC"}
                                  or (next_word.text in {"같은", "같다는"}
                                      and next_word.morphemes[-1].tag == "ETM"
                                      and word.text not in {"날", "달", "이후", "뒤", "이전", "전", "때", "동안"}
                                      and not _time_adverb(word)
                                      and word.end + 1 == next_word.start))))):
                # In 가방 아니야 and 꿈 같아요 the adjacent bare noun
                # supplies the predicate's complement. A bound 것 in
                # 갈 것 같아요 belongs to a clausal conjecture.
                relation, governor = "ccomp", next_word
            elif (next_word and next_word.morphemes and next_word.morphemes[0].tag == "MAG"
                  and next_word.morphemes[0].form in {"없이", "내내"} and word.end + 1 == next_word.start
                  and (next_word.morphemes[0].form == "없이" or word.text in _TIME_UNIT | {
                      "시절", "여행", "방학", "겨울", "여름", "주말", "회의", "수업", "하루", "아침", "밤",
                  })):
                # The preceding noun supplies what is absent in 예약 없이
                # or the duration in 회의 내내. The adverb, not the noun,
                # modifies the following action.
                relation, governor = "obl:unmarked", next_word
            elif _time_adverb(word) and governor:
                relation = "obl:tmod"
            elif word.text in {"오랫동안", "한번"} and governor and governor.start > word.start:
                relation = "advmod" if word.text == "한번" else "obl:tmod"
            elif (word.text == "정도" and previous and previous.morphemes and governor
                    and previous.morphemes[0].form in _MEASURE):
                relation = "obl:tmod" if previous.text in _TIME_UNIT else "obl:unmarked"
            elif (word.text == "때" and previous and previous.morphemes
                  and previous.morphemes[-1].tag == "ETM" and governor):
                relation = "obl:tmod"
            elif next_word and next_word.text == "말고" and next_word.morphemes and next_word.morphemes[-1].tag == "EC":
                relation, governor = "obl", next_word
            elif word.text in {"여기", "저기", "거기", "어디", "얼마"} and governor:
                relation = "advmod"
            elif (last.tag == "XSN" and last.form == "여" and parts[0].tag in _NUMBER
                  and next_word and _nominal(next_word) and next_word.morphemes[0].form in _COUNTERS | _MEASURE):
                relation, governor = "nummod", next_word
            elif (last.tag == "XSN" and last.form == "간" and parts[0].form in _TIME_UNIT | {
                "이틀", "사흘", "나흘", "닷새", "열흘", "주일",
            } and governor and _predicate(governor)):
                relation = "obl:tmod"
            elif previous and _quantity(previous) and word.text in _MEASURE and governor:
                relation = "obl:tmod" if word.text in _TIME_UNIT else "obl:unmarked"
            elif previous and _quantity(previous) and len(parts) == 2 and parts[1].tag == "XSN":
                if (parts[1].form in {"쯤", "씩"} and governor
                        and parts[0].form in _MEASURE | {"시", "정거장", "명", "사람", "마리", "권", "벌", "개"}):
                    relation = "obl:tmod" if parts[0].form in _TIME_UNIT | {"시"} else "obl:unmarked"
                if parts[1].form == "짜리" and next_word and _nominal(next_word):
                    relation, governor = "nmod:unmarked", next_word
            elif word.text == "동안" and previous and governor:
                relation = "obl:tmod"
            elif next_word and next_word.start == word.end + 1:
                if _nominal(next_word):
                    noun = next_word.morphemes[0].form
                    if noun in _POSITION and not any(m.tag in {"XSV", "XSA"} for m in next_word.morphemes):
                        relation, governor = "nmod:unmarked", next_word
                    elif noun in {"씨", "님", "사람", "국민"} and parts[0].tag == "NNP":
                        relation, governor = "compound", next_word
                    elif (parts[0].tag in {"NNG", "NNP", "NNB"}
                          and (word.text.endswith("색") or word.text in {"씨", "님"}
                               or (head is next_word and word.dependency in {"acl", "amod"})
                               or (word.dependency == "dep" and any(m.tag == "VCP" for m in next_word.morphemes)))
                          and not any(m.tag in {"XSV", "XSA"} for m in next_word.morphemes)):
                        # A colour name in 빨간색 모자 is a noun modifier.
                        # The descriptive predicate in 빨간 모자 still
                        # needs the attributive ending.
                        relation, governor = "nmod:unmarked", next_word
                if (_quantity(next_word) and len(after) > 1 and classifier(after[1])
                        and after[1].morphemes[0].form not in _MEASURE and not _quantity(word)):
                    relation, governor = "nmod:unmarked", after[1]
            if (word.dependency == "dep" and previous and previous.text in {"이", "그", "저"}
                    and _tags(previous) == ("MM",) and parts[0].tag == "NNG" and len(after) > 1
                    and after[0].text in {"같이", "함께", "좀"} and _tags(after[0]) == ("MAG",)
                    and after[1].morphemes and after[1].morphemes[0].tag.startswith("VV")
                    and after[1].morphemes[0].form in {"나누", "읽", "먹", "마시", "사", "주", "빌리", "입"}):
                # 이 빵 같이 나눠 먹어요. The adverb can intervene
                # between a bare object and its transitive verb.
                relation, governor = "obj", after[1]
            if previous and _quantity(previous) and classifier(word) and i > 1 and governor:
                item = words[i - 2]
                # In 사과를 두 개 먹어요, 두 개 quantifies the overt
                # argument. It is not a second unmarked object.
                if (item.morphemes and item.morphemes[-1].tag in {"JKS", "JKO", "JX"}
                        and word.text not in _MEASURE and item.end + 1 == previous.start):
                    relation = "obl:unmarked"
            if (word.text in {"나", "저", "우리", "저희"} and next_word
                    and next_word.text in {"함께", "같이", "모두"} and governor and _predicate(governor)):
                relation = "nsubj"
            if (_quantity(word) and next_word and next_word.morphemes
                    and next_word.morphemes[0].form == "맞"):
                relation, governor = "nsubj", next_word
        if last.tag == "JX" and last.form == "부터" and not final:
            endpoint = next((w for w in after if w.morphemes and w.morphemes[-1].form == "까지"), None)
            if endpoint:
                relation, governor = "obl", endpoint
        if next_word is not None and _nominal(next_word):
            if native_numeral(word) and classifier(next_word):
                relation, governor = "nummod", next_word
            elif last.tag == "MM" and word.dependency != "nummod":
                relation, governor = "det", next_word
            elif last.tag in _NUMBER:
                relation, governor = "nummod", next_word
            elif (last.tag == "ETM" and next_word.text != "수"
                  and (next_word.dependency != "aux" or next_word is root or next_word.morphemes[0].form == "터")
                  and not any(p.tag in {"XSV", "XSA"} for p in next_word.morphemes)):
                relation, governor = "acl", next_word
            elif last.tag == "JC":
                relation, governor = "conj", next_word
        if (i and words[i - 1].morphemes and words[i - 1].morphemes[-1].tag == "JC"
                and is_bare_nominal(word) and next_word and next_word.text in {"중에", "중에서", "가운데", "가운데서"}):
            # 녹차하고 홍차 중에서. Keep both items inside the set.
            relation, governor = "nmod:unmarked", next_word
        if (last.tag == "ETM" and next_word and next_word.morphemes
                and next_word.morphemes[-1].tag in {"MM", "ETM"}
                and (noun := _modified_noun(after))):
            relation, governor = "acl", noun
        # With an identification, a demonstrative can stand alone
        # before a possessor (그거 제 거예요). Likewise 두 권 다 ...
        # contrasts with a transitive clause such as 두 권 다 읽어요.
        if is_bare_nominal(word) and next_word and (
            word.text in {"이거", "그거", "저거", "이것", "그것", "저것"}
            and next_word.text in {"제", "내", "네", "우리", "저희"}
            or previous and _quantity(previous) and classifier(word) and next_word.text in {"다", "모두"}
        ):
            for complement in after[1:4]:
                if any(p.tag == "VCP" for p in complement.morphemes):
                    relation, governor = "nsubj", complement
                    break
                if _predicate(complement) or any(p.tag in {"JKS", "JKO", "JX"} for p in complement.morphemes):
                    break
        if relation and governor and word.start < governor.start:
            yield word.model_copy(update={"head_start": governor.start, "dependency": relation})
        else:
            yield word


def _resolve_particle(word: AnalysisToken) -> AnalysisToken:
    """Resolve ambiguous splits using the independent KAIST analysis.

    In 옆에서 보세요 the locative 에서 is sometimes split into 에 + 서다.
    Compare 옆에 서 보세요, where 서 is a separate word. Similarly 이건
    as the topic of a clause is distinct from the alternative ending in
    학생이건 선생이건. Do not guess from just the final syllable.
    """
    parts = word.morphemes
    if not parts:
        return word
    if (_tags(word)[:2] == ("MM", "NNG") and word.text.startswith("한때")
            and parts[0].form == "한" and parts[1].form == "때"
            and all(p.tag.startswith("J") for p in parts[2:])):
        # 한때를 보내다 describes a period of someone's life.
        # A separate determiner in 한 때 would be its own token.
        return word.model_copy(update={
            "lemma": "+".join(("한때", *(p.form for p in parts[2:]))),
            "morphemes": (Morpheme("한때", "NNG", 0, 2), *parts[2:]),
        })
    if (len(parts) == 2 and (parts[1].form, parts[1].tag) == ("같이", "MAG")
            and (parts[0].tag in {"NNG", "NNP"} or (parts[0].form, parts[0].tag) == ("아이", "IC"))
            and word.text == parts[0].form + "같이" and (word.lemma or "") == parts[0].form + "같+이"
            and (word.tag or "").startswith(("ncn+", "nq+"))):
        # 아이같이 웃다 can be misread as an interjection followed
        # by the free adverb 같이. Require the independent nominal
        # reading and a single orthographic word. 아이, 같이 is separate.
        noun = Morpheme(parts[0].form, "NNG" if parts[0].tag == "IC" else parts[0].tag, 0, parts[0].end)
        return word.model_copy(update={"morphemes": (noun, Morpheme("같이", "JKB", noun.end, len(word.text)))})
    if (len(parts) >= 4 and word.text.endswith("에서") and (word.tag or "").endswith("+jca")
            and (word.lemma or "").endswith("+에서") and parts[-4].tag in _NOMINAL
            and [(m.form, m.tag) for m in parts[-3:]] == [("에", "JKB"), ("서", "VV"), ("어", "EC")]
            and parts[-4].end == len(word.text) - 2):
        particle = Morpheme("에서", "JKB", parts[-4].end, len(word.text))
        return word.model_copy(update={"morphemes": (*parts[:-3], particle)})
    if (word.text in {"이건", "그건", "저건"} and (word.tag or "").endswith("+jxt")
            and (word.lemma or "").startswith((word.text[0] + "것+", word.text[0] + "거+"))
            and parts[-1].tag == "EC" and parts[-1].form == "건"):
        return word.model_copy(update={
            "morphemes": (Morpheme(word.text[0] + "거", "NP", 0, 2), Morpheme("ᆫ", "JX", 1, 2)),
        })
    return word


def _parse_word(word: AnalysisToken) -> AnalysisToken:
    # The joined connective in 떠나려는데 is a contraction of 떠나려고
    # 하는데. Keep a separately written dependent noun (떠나려는 데)
    # intact. Use the same silent auxiliary as Kiwi's other contractions.
    parts = word.morphemes
    # In 도와 달라고 크게 외치다 the auxiliary takes one reported
    # command ending. Kiwi sometimes adds a silent 하 and splits off
    # the final 고 as an independent coordination.
    if (word.text == "달라고" and len(parts) == 4 and parts[2].start == parts[2].end == 2
            and [(p.form, p.tag) for p in parts] == [("달", "VX"), ("라고", "EC"), ("하", "VV"), ("고", "EC")]):
        return word.model_copy(update={
            "morphemes": (parts[0], Morpheme("라고", "EC", 1, 3)), "lemma": "달+라고", "pos": "AUX",
        })
    if (len(parts) >= 3 and parts[-2].tag == "ETM" and parts[-2].form in {"려는", "으려는"}
            and parts[-1].form == "데" and parts[-1].tag == "NNB"
            and word.text[parts[-2].start:] == parts[-2].form + "데"):
        joint = len(word.text) - 2
        return word.model_copy(update={"morphemes": (
            *parts[:-2], Morpheme(parts[-2].form[:-1] + "고", "EC", parts[-2].start, joint),
            Morpheme("하", "VX", joint, joint), Morpheme("는데", "EC", joint, len(word.text)),
        )})
    # Quotation marks can be tagged as nouns or verbs by the parser.
    # Keep their positions for “…”라고 and the scope of the quotation.
    # Never remove or reclassify any word within that quotation.
    if (word.text in {"“", "”", "‘", "’", "「", "」", "『", "』", "〈", "〉", "《", "》", '"', "'"}
            and len(word.morphemes) == 1 and word.morphemes[0].tag in {"SSO", "SSC", "SS"}
            and word.morphemes[0].form == word.text and word.dependency != "ROOT"):
        return word.model_copy(update={"pos": "PUNCT", "dependency": "punct"})
    return _resolve_particle(word)


def _parallel_list(words: list[AnalysisToken]) -> None:
    """Recognize a repeated noun in 이런 사진하고 저런 사진.

    Kiwi can split 하고 into the verb-forming suffix 하 and the linker 고.
    Require the noun to recur with a different determiner and the KAIST
    reading to mark a particle. 공부하고 저런 공부를 하다 is a verb use.
    """
    for i in range(1, len(words) - 2):
        previous, word, other, paired = words[i - 1:i + 3]
        parts = word.morphemes
        if (len(parts) != 3 or parts[0].tag != "NNG" or parts[1].tag != "XSV"
                or parts[-1].tag != "EC" or not word.text.endswith("하고")
                or not (word.lemma or "").endswith("+하고") or "+j" not in (word.tag or "")):
            continue
        if (previous.text not in {"이런", "그런", "저런", "이", "그", "저"}
                or other.text not in {"이런", "그런", "저런", "이", "그", "저"}
                or previous.text == other.text or paired.text != parts[0].form
                or word.text != paired.text + "하고"):
            continue
        particle = Morpheme("하고", "JC", len(paired.text), len(word.text))
        words[i] = word.model_copy(update={"morphemes": (parts[0], particle)})


def _process_subjects(words: list[AnalysisToken]) -> None:
    """Separate 할인이 돼요 from 학생이 돼요.

    Kiwi can mark the subject of a process, feeling or elapsed period
    as the new state of a different entity. Require the corresponding
    noun, a local 되다 predicate and no separate subject in this clause.
    """
    processes = {"전화", "이해", "정리", "할인", "걱정", "연결", "신청", "결제", "예약",
                 "계산", "준비", "해결", "통화", "접수", "카드", "현금", "인터넷", "소화",
                 "기대", "후회", "안심", "입금", "화해", "합의", "각오", "결정", "배치", "보험"}
    for i, word in enumerate(words[:-1]):
        parts = word.morphemes
        if len(parts) != 2 or parts[1].tag != "JKC" or parts[0].tag not in {"NNG", "NNB"}:
            continue
        timed = parts[0].form in {
            "일주일", "하루", "이틀", "사흘", "나흘", "열흘", "보름", "정오", "이튿날", "밤", "저녁", "아침",
            "한낮", "시간", "차례",
        } or parts[0].form in _TIME_UNIT | {"시", "살", "명", "원", "퍼센트", "배"} and i and (
            _quantity(words[i - 1]) or words[i - 1].text == "몇"
        )
        if not timed and parts[0].form not in processes:
            continue
        j = i + 1
        if words[j].text in {"안", "잘", "벌써", "아직"} and j + 1 < len(words):
            j += 1
        if not words[j].morphemes or words[j].morphemes[0].form != "되":
            continue
        previous = next((
            w.morphemes[-1].tag for w in reversed(words[:i])
            if w.morphemes and w.morphemes[-1].tag in {"EC", "EF", "ETM", "JKS"}
        ), None)
        if previous != "JKS":
            case = parts[1]
            words[i] = word.model_copy(update={
                "morphemes": (parts[0], Morpheme(case.form, "JKS", case.start, case.end)),
            })


def _motion_after_action(words: list[AnalysisToken], i: int) -> bool:
    """A transfer can precede a lexical motion verb, as in 책을 빌려 가요.

    오랫동안 빌려 왔다 can instead describe a sustained practice.
    Leave doubtful cases to the supplied analysis.
    """
    if not i or not (parts := words[i].morphemes) or parts[0].form not in {"가", "오"}:
        return False
    previous = words[i - 1].morphemes
    if (parts[0].tag != "VX" or not previous or previous[-1].tag != "EC"
            or previous[-1].form not in {"어", "아", "여"}
            or previous[0].form not in {"빌리", "챙기", "데리", "받", "옮기", "앞서", "담", "사", "거치", "덜"}):
        return False
    if any(w.text.startswith(("점점", "점차", "계속", "꾸준히", "차츰", "조금씩", "줄곧", "해마다", "매년"))
           or w.text.endswith(("동안", "때부터", "년간")) for w in words[:i - 1]):
        return False
    if previous[0].form == "덜":
        # Taking a portion away is motion. Without a portion or food
        # context 덜다 can also describe gradual relief (부담을 덜어 가다).
        return any(w.morphemes and w.morphemes[0].form in {
            "밥", "국", "국물", "반찬", "과일", "음식", "접시", "그릇", "냄비", "인분", "조각",
        } for w in words[:i - 1])
    if previous[0].form in {"받", "사", "담"}:
        return any(w.morphemes and w.morphemes[-1].tag in {"JKO", "JX"} for w in words[max(0, i - 5):i - 1])
    return True


def _direct_speech(text: str, tokens: dict[int, AnalysisToken]) -> None:
    """Recover the head of an explicitly delimited direct quotation.

    A predicted root on ” or 라고 leaves both clauses dependent on a
    punctuation mark. Keep the quoted predicate, its reporting predicate
    and the quotative marker separate. A relative clause like 적힌 날
    keeps its existing nominal head.
    """
    words = list(tokens.values())
    for i, marker in enumerate(words):
        if marker.text not in {"이라고", "라고"} or _tags(marker) not in {("JKQ",), ("VCP", "EC")}:
            continue
        start = quotation_start(text, marker)
        if start is None or start not in tokens or marker.start - 1 not in tokens:
            continue
        left, right = tokens[start], tokens[marker.start - 1]
        if left.end != left.start + 1 or right.end != marker.start:
            continue
        quote = [w for w in words[:i] if left.end <= w.start < right.start and w.pos not in {"PUNCT", "SYM"}]
        if not quote or not (_finite(quote[-1]) or is_bare_nominal(quote[-1])
                             or _tags(quote[-1]) in {("IC",), ("IC", "SF")}):
            continue
        last = quote[-1]
        speech = next((w for w in words[i + 1:] if _predicate(w)), None)
        if (not speech or _STOP.search(text, marker.end, speech.start)
                or speech.morphemes[0].form not in {
                    "하", "쓰", "쓰이", "적", "적히", "듣", "부르", "말", "말하", "외치", "묻", "물어보",
                    "전하", "알리", "안내", "고치", "기록", "답", "답하", "대답", "중얼거리", "강조", "속삭이", "덧붙이", "소리치",
                }):
            continue
        group = {left.start, right.start, marker.start, last.start}
        parent = speech.head_start
        visited = set()
        while parent in tokens and parent not in visited and parent not in group:
            visited.add(parent)
            parent = tokens[parent].head_start
        if parent in group:
            if not any(tokens[b].dependency == "ROOT" for b in group):
                continue
            root = speech
            # Keep the coordination in ‘남’이라고 답했고 … ‘여’라고
            # 답했다. The first speech verb bears a connective ending.
            outer = tokens.get(speech.head_start)
            if (outer and speech.morphemes[-1].tag == "EC" and speech.morphemes[-1].form in {"고", "며", "지만"}
                    and speech.end < outer.start and _finite(outer) and outer.head_start in group
                    and not _STOP.search(text, speech.end, outer.start)):
                root = outer
            tokens[root.start] = root.model_copy(update={"dependency": "ROOT", "head_start": root.start})
        for punct in (left, right):
            tokens[punct.start] = punct.model_copy(update={
                "pos": "PUNCT", "dependency": "punct", "head_start": last.start,
            })
        tokens[marker.start] = marker.model_copy(update={
            "dependency": "case", "head_start": last.start, "lemma": marker.text, "pos": "ADP",
            "morphemes": (Morpheme(marker.text, "JKQ", 0, len(marker.text)),),
        })
        tokens[last.start] = last.model_copy(update={"dependency": "ccomp", "head_start": speech.start})
        for w in words[:i]:
            # In 아버지가 “앉으세요”라고 하셨어요 the subject outside
            # the quote belongs to the speech event. The parser can
            # attach it to a quotation mark or to an inner predicate.
            across_quote = (
                w.start < start and w.head_start in tokens
                and left.end <= w.head_start < right.start and _predicate(tokens[w.head_start])
            )
            if (not across_quote and w.head_start not in {left.start, right.start}
                    or not w.morphemes or w.start in group):
                continue
            # 여기서 in “여기서 만나요” belongs to the meeting,
            # 메모지에 in 메모지에 “…”라고 썼어요 to the writing.
            if _STOP.search(text, w.end, left.start if w.start < left.start else last.start):
                continue
            target = last if w.start > start else speech
            if not _predicate(target):
                continue
            mark = w.morphemes[-1]
            relation = _PARTICLE_RELATION.get(mark.tag)
            if mark.tag == "MAG":
                relation = "advmod"
            if mark.tag == "JX" and mark.form in {"은", "는", "도"}:
                relation = "dislocated"
            if across_quote and w.dependency == "advcl" and mark.tag == "EC":
                relation = "advcl"
            if relation in {"obl", "nsubj", "obj", "advmod", "dislocated", "advcl"}:
                tokens[w.start] = w.model_copy(update={"dependency": relation, "head_start": target.start})


def _choice_questions(text: str, words: list[AnalysisToken]) -> None:
    """Restore the first question ending in 갈까요, (아니면) 기다릴까요?"""
    if len(words) < 2 or text[words[-1].end:words[-1].end + 1] not in {"?", "？"}:
        return
    right = words[-1]
    if not _finite(right) or not _predicate(right):
        return
    for i, first in enumerate(words[:-1]):
        if not first.morphemes or not _predicate(first):
            continue
        end = first.morphemes[-1]
        if end.tag not in {"EC", "EF"} or not first.text.endswith(("요", "니까")):
            continue
        link = words[i + 1]
        if text[first.end:link.start].strip() not in {",", "，"}:
            continue
        # Bare juxtaposition is good evidence for two proposals, but
        # a pause in e.g. 갔는데요, 오늘도 갈까요? is insufficient.
        if link.text != "아니면" and not (
            end.form.translate(_JAMO) in {"을까요", "ㄹ까요"}
            and right.morphemes[-1].form.translate(_JAMO) in {"을까요", "ㄹ까요"}
        ):
            continue
        if end.tag == "EC" and end.form.translate(_JAMO) in {
            "어요", "아요", "에요", "예요", "세요", "으세요", "을까요", "ㄹ까요", "을래요", "ㄹ래요", "습니까", "ㅂ니까",
        }:
            ending = Morpheme(end.form, "EF", end.start, end.end)
            words[i] = first.model_copy(update={"morphemes": (*first.morphemes[:-1], ending)})


def _question_head(word: AnalysisToken, tokens: dict[int, AnalysisToken]) -> AnalysisToken:
    """Follow the predicate across 넣고 싶으세요 and 받을 수 있습니까."""
    while word.dependency in {"aux", "fixed"} and (prev := tokens.get(word.head_start)):
        if prev.end + 1 != word.start or not (
            _adjoined(prev, word) or prev.text in {"수", "수도", "수밖에"} or word.text in {"수", "수도", "수밖에"}
        ):
            break
        word = prev
    return word


def _link_questions(text: str, words: list[AnalysisToken]) -> None:
    """Attach the alternatives to the final question, keeping auxiliary chains intact."""
    if len(words) < 2 or text[words[-1].end:words[-1].end + 1] not in {"?", "？"} or not _finite(words[-1]):
        return
    tokens = {t.start: t for t in words}
    second = _question_head(words[-1], tokens)
    roots = [i for i, item in enumerate(words) if item.dependency == "ROOT"]
    if len(roots) != 1:
        return
    root = roots[0]
    for i, word in enumerate(words[:-1]):
        if (not _finite(word) or text[word.end:words[i + 1].start].strip() not in {",", "，"}
                or not (words[i + 1].text == "아니면" or (word.text.endswith("까요") and second.text.endswith("까요")))):
            continue
        first = _question_head(word, tokens)
        if words[root] not in (first, second):
            # KAIST can place both predicates under a topic (문의만
            # 하시겠어요, 아니면 등록도 하시겠어요?) or a condition.
            topic = words[root]
            if root >= i or not topic.morphemes or topic.morphemes[-1].tag not in {"EC", "JX"}:
                continue
            if topic.morphemes[-1].tag == "EC":
                words[root] = topic.model_copy(update={"dependency": "advcl", "head_start": second.start})
            else:
                words[root] = topic.model_copy(update={"dependency": "dislocated", "head_start": first.start})
        root = words.index(second)
        words[root] = second.model_copy(update={"dependency": "ROOT", "head_start": second.start})
        words[words.index(first)] = first.model_copy(update={"dependency": "conj", "head_start": second.start})
        for j in range(i + 1, root):
            here = words[j]
            if here.text in {"여기", "거기", "저기"} and here.head_start == first.start and here.dependency == "conj":
                words[j] = here.model_copy(update={"dependency": "advmod", "head_start": second.start})
        break
    for i, word in enumerate(words[:-1]):
        if (word.text == "아니면" and word.morphemes and word.morphemes[-1].form == "면"
                and words[root].start == second.start
                and ((i and _finite(words[i - 1])) or (not i and text[:word.start].rstrip().endswith(("?", "？"))))):
            words[i] = word.model_copy(update={"dependency": "cc", "head_start": second.start})


def interpret_attachments(source: LinguisticAnalysis) -> LinguisticAnalysis:
    """A derived KAIST reading. Explicit author analyses stay authoritative."""
    if not source.analyzer or source.analyzer.engine != "spacy" or not any(t.morphemes for t in source.tokens):
        return source
    tokens = {t.start: _parse_word(t) for t in source.tokens}

    def attach(words: list[AnalysisToken]) -> None:
        for i, (item, activity) in enumerate(zip(words, words[1:])):
            # Kiwi has lexical 던지기 for a field event or a wrestling
            # technique. In 공을 던지기 the verb still takes an object.
            # A ball, ring or die in an activity label can omit 을/를.
            # Keep a standalone noun and field events such as 창 던지기.
            if (activity.morphemes and (activity.morphemes[0].form, activity.morphemes[0].tag) == ("던지기", "NNG")
                    and all(m.tag.startswith("J") for m in activity.morphemes[1:])
                    and activity.text.startswith("던지기") and item.end + 1 == activity.start
                    and item.morphemes and (item.morphemes[-1].tag == "JKO"
                                            or item.text in {"공", "고리", "주사위", "콩주머니", "다트"})):
                tail = activity.morphemes[1:]
                words[i + 1] = activity.model_copy(update={
                    "lemma": "+".join(("던지", "기", *(m.form for m in tail))),
                    "morphemes": (Morpheme("던지", "VV", 0, 2), Morpheme("기", "ETN", 2, 3), *tail),
                })
            elif (item.text in {"원반", "포환", "창", "해머"} and item.end + 1 == activity.start
                  and _tags(activity) == ("VV", "ETN") and activity.text == "던지기"
                  and i + 2 < len(words) and activity.end + 1 == words[i + 2].start
                  and re.fullmatch(r"(경기|종목|선수|대회|[0-9]+점)(?:은|는|이|가|에서|이다)?", words[i + 2].text)):
                # A field event can be printed with a space in a results
                # table. The event name is lexical (원반던지기), unlike
                # an instruction with an overt object, 원반을 던지기.
                words[i + 1] = activity.model_copy(update={
                    "lemma": "던지기", "pos": "NOUN", "tag": "ncn",
                    "morphemes": (Morpheme("던지기", "NNG", 0, 3),),
                })
        # Kiwi can split 네 시면 돼요? as a reply (네/IC) and a sour
        # taste (시/VA). Require a contiguous numeral, the time word
        # and an expression of sufficiency. Preserve 네, 시면 ... with
        # a pause and 사과가 시면 ... with an overt subject.
        for i, (number, unit, result) in enumerate(zip(words, words[1:], words[2:])):
            if (i and unit.text in {"있는지", "없는지"} and modal_group(words[i - 1], number, unit)
                    and _tags(unit) == ("VA", "ETM", "NNB") and result.morphemes
                    and (result.morphemes[0].form in {"궁금", "알", "모르", "확인", "기억", "물어보", "묻"}
                         or (result.text in {"같이", "다시", "함께", "직접", "먼저"} and i + 3 < len(words)
                             and words[i - 1].head_start == words[i + 3].start and words[i + 3].morphemes
                             and words[i + 3].morphemes[0].form in {"물어보", "확인", "알아보", "묻"}))):
                # Distinguish 가능한지 from the elapsed interval in
                # 떠난 지 사흘. In an embedded question -는지 is one ending.
                words[i + 1] = unit.model_copy(update={
                    "lemma": unit.text[0] + "+는지",
                    "morphemes": (unit.morphemes[0], Morpheme("는지", "EC", 1, 3)),
                })
            if (i and unit.text in {"있는가", "없는가"} and modal_group(words[i - 1], number, unit)
                    and _tags(unit) == ("VA", "ETM", "VV", "EC") and result.morphemes
                    and result.morphemes[0].form == "보" and unit.end + 1 == result.start
                    and (unit.head_start == result.start or words[i - 1].head_start == result.start)):
                # 고를 수 있는가 봐요 contains an inference, not
                # 있는 + 가다 (a motion predicate).
                words[i + 1] = unit.model_copy(update={
                    "lemma": unit.text[0] + "+는가",
                    "morphemes": (unit.morphemes[0], Morpheme("는가", "EC", 1, 3)),
                })
            if (_tags(unit) == ("NNB", "JKS", "Z_CODA") and unit.text.endswith("인")
                    and unit.morphemes[-1].form == "ᆫ" and _quantity(number)
                    and number.end + 1 == unit.start and unit.end + 1 == result.start and _nominal(result)):
                # 열 명인 수업 has an attributive copula. Attaching ㄴ
                # to a subject particle would leave the noun unmodified.
                point = len(unit.text) - 1
                words[i + 1] = unit.model_copy(update={
                    "morphemes": (unit.morphemes[0], Morpheme("이", "VCP", point, point + 1),
                                  Morpheme("ᆫ", "ETM", point, point + 1)),
                })
            if (unit.text == "시면" and (number.text == "네" or native_numeral(number))
                    and result.text.startswith(("돼", "되", "됩", "된", "괜찮", "충분"))
                    and source.text[number.end:unit.start].isspace()
                    and source.text[unit.end:result.start].isspace()
                    and unit.morphemes and unit.morphemes[0].tag == "VA"):
                if number.text == "네":
                    words[i] = number.model_copy(update={
                        "pos": "DET", "lemma": "네", "tag": "mmd", "morphemes": (Morpheme("네", "MM", 0, 1),),
                    })
                words[i + 1] = unit.model_copy(update={
                    "pos": "NOUN", "lemma": "시+이+면", "tag": "nbu+jp+ecs",
                    "morphemes": (Morpheme("시", "NNB", 0, 1), Morpheme("이", "VCP", 1, 1),
                                  Morpheme("면", "EC", 1, 2)),
                })
        for i, word in enumerate(words):
            if (word.morphemes and word.morphemes[-1].tag == "EF" and word.morphemes[-1].form == "거든"
                    and i + 1 < len(words) and _finite(words[-1])
                    and words[-1].text.endswith(("세요", "주십시오", "주렴", "시겠어요", "자", "줘", "해"))
                    and not any(_finite(x) for x in words[i + 1:-1])
                    and not re.search(r"[:“”‘’]", source.text[word.end:words[-1].start])):
                # In 시간이 있거든 전화해 주세요, the directive is
                # still in this clause. Compare 시간이 있거든. 전화해!
                tail = word.morphemes[-1]
                word = words[i] = word.model_copy(update={
                    "morphemes": (*word.morphemes[:-1], Morpheme(tail.form, "EC", tail.start, tail.end)),
                })
            if (word.morphemes and word.morphemes[-1].tag == "EF"
                    and word.morphemes[-1].form in {"아야지", "어야지", "여야지"}
                    and any(modal_group(*words[k:k + 3]) for k in range(i + 1, len(words) - 2))
                    and not re.search(r"[,，:‘’“”]", source.text[word.end:words[-1].start])):
                # 로그인해야지 신청 내용을 볼 수 있죠 specifies a
                # condition, unlike 너도 로그인해야지. A second,
                # complete ability predicate is required here.
                tail = word.morphemes[-1]
                word = words[i] = word.model_copy(update={
                    "morphemes": (*word.morphemes[:-1], Morpheme(tail.form, "EC", tail.start, tail.end)),
                })
            if _motion_after_action(words, i):
                first, *rest = word.morphemes
                words[i] = word.model_copy(update={
                    "pos": "VERB", "morphemes": (Morpheme(first.form, "VV", first.start, first.end), *rest),
                })
            if (word.text == "누구보고"
                    and [(p.form, p.tag) for p in word.morphemes] == [("누구", "NP"), ("보", "VV"), ("고", "EC")]
                    and any(w.morphemes and w.morphemes[-1].tag == "EC"
                            and w.morphemes[-1].form in {"라고", "으라고", "자고", "냐고", "느냐고"}
                            for w in words[i + 1:])):
                # In 누구보고 맡으라고 했어요? 보고 marks the addressee.
                # Compare 누구 보고 웃었어요? with a separate lexical verb.
                words[i] = word.model_copy(update={
                    "pos": "PRON", "lemma": "누구+보고",
                    "morphemes": (word.morphemes[0], Morpheme("보고", "JKB", 2, 4)),
                })
        _choice_questions(source.text, words)
        _process_subjects(words)
        _parallel_list(words)
        reading = list(_interpret_clause(words))
        _modal_heads(reading)
        _link_questions(source.text, reading)
        # A pause following a title can mark the addressee. In
        # 사장님, 시간을 바꿔 주세요 the object is 시간을. Keep an
        # explicitly marked argument and a coordinated list distinct.
        for i, (word, following) in enumerate(zip(reading, reading[1:])):
            if (word.text in _ADDRESS and is_bare_nominal(word)
                    and source.text[word.end:following.start].strip() == ","
                    and (i == 0 or reading[i - 1].dependency in {"compound", "nmod:unmarked", "discourse"})
                    and word.dependency != "ROOT" and not following.text.endswith(("님", "씨"))
                    and (predicate := next((w for w in reading[i + 1:] if _finite(w)), None))):
                reading[i] = word.model_copy(update={"dependency": "vocative", "head_start": predicate.start})
        # Rotate a predicted root from the right. In 서류를 내고 기다린다,
        # attach 내고 to 기다린다 before moving an erroneous 서류를 root
        # under 내고. Never move an ancestor under its own descendant.
        def adopt(new: AnalysisToken) -> bool:
            previous = tokens[new.start]
            if previous.head_start != new.head_start and new.head_start != new.start:
                parent = new.head_start
                chain = set()
                while parent is not None and parent not in chain and parent != new.start:
                    chain.add(parent)
                    parent = tokens[parent].head_start
                if parent == new.start:
                    return False
            tokens[new.start] = new
            return True

        deferred = []
        for new in sorted(reading, key=lambda t: (t.dependency != "ROOT", -t.start)):
            if not adopt(new):
                deferred.append(new)
        # A leftward rotation of 읽을 ← 수도 ← 있다 moves 수도
        # out from under 있다 first. Recheck blocked arcs after that
        # move, retaining the same cycle test.
        for new in reversed(deferred):
            adopt(new)
        # A split quotation or an incomplete analysis may make only part
        # of a rotation possible. Keep the original connected component.
        if sum(tokens[w.start].dependency == "ROOT" for w in words) != sum(w.dependency == "ROOT" for w in words):
            tokens.update((w.start, w) for w in words)

    clause: list[AnalysisToken] = []
    for word in list(tokens.values()):
        if clause and _STOP.search(source.text, clause[-1].end, word.start):
            attach(clause)
            clause.clear()
        if word.pos not in {"PUNCT", "SYM"}:
            # Kiwi can segment a dictionary noun such as 빈방 or
            # 작은집 into a predicate, an adnominal ending and a noun.
            # Only collapse the joined spelling. In 빈 방 the modifier
            # and its dependent remain independently teachable.
            if (len(word.morphemes) >= 3 and _tags(word)[0] in {"VA", "VV"}
                    and _tags(word)[1:3] == ("ETM", "NNG")
                    and word.morphemes[1].end == word.morphemes[2].start
                    and word.morphemes[2].form not in {"지", "데", "듯", "것", "수", "줄"}
                    and word.morphemes[2].form == word.text[word.morphemes[2].start:word.morphemes[2].end]):
                end = word.morphemes[2].end
                word = tokens[word.start] = word.model_copy(update={
                    "morphemes": (Morpheme(word.text[:end], "NNG", 0, end), *word.morphemes[3:]),
                })
            # Kiwi can turn the demonstrative in the isolated question
            # 이건요? into a copula and the alternative connective -건.
            # Only reinterpret that exact split as a topic in a complete
            # fragment. Leave alternatives (학생이건 선생이건) intact.
            if (word.text in {"이건요", "그건요", "저건요"} and word.dependency == "ROOT"
                    and source.text[word.end:word.end + 1] in {"?", "？"}
                    and not clause
                    and [(m.form, m.tag) for m in word.morphemes] == [
                        (word.text[0], "NP"), ("이", "VCP"), ("건", "EC"), ("요", "EF"),
                    ]):
                word = tokens[word.start] = word.model_copy(update={
                    "pos": "PRON", "lemma": word.text[0] + "거+ㄴ+요",
                    "morphemes": (Morpheme(word.text[0] + "거", "NP", 0, 2),
                                  Morpheme("ᆫ", "JX", 1, 2), Morpheme("요", "EF", 2, 3)),
                })
            # A locative followed directly by the independently tagged
            # lexical verb 보다 does not supply an action to try.
            if (clause and clause[-1].morphemes and clause[-1].morphemes[-1].tag == "JKB"
                    and word.morphemes and word.morphemes[0].tag == "VX" and word.morphemes[0].form == "보"
                    and (word.tag or "").startswith("pvg+") and clause[-1].end + 1 == word.start):
                base, *endings = word.morphemes
                word = tokens[word.start] = word.model_copy(update={
                    "morphemes": (Morpheme(base.form, "VV", base.start, base.end), *endings),
                })
            clause.append(word)
    attach(clause)
    _direct_speech(source.text, tokens)
    return source.model_copy(update={"tokens": list(tokens.values())})


# Each entry states a function, its realized allomorphs and the attachment
# it can explain. An ETM in 읽을 is never an object particle.
_CASE = {
    "서/이서": ({"JKS"}, {"서", "이서"}, {"nsubj"}),
    "이/가": ({"JKS"}, {"이", "가"}, {"nsubj"}),
    "께서": ({"JKS"}, {"께서"}, {"nsubj"}),
    "이/가 아니에요": ({"JKC", "JKS"}, {"이", "가"}, {"nsubj", "ccomp"}),
    "이/가 아니라": ({"JKC", "JKS"}, {"이", "가"}, {"nsubj", "ccomp"}),
    "이/가 되다": ({"JKC", "JKS"}, {"이", "가"}, {"nsubj", "ccomp"}),
    "을/를": ({"JKO"}, {"을", "를", "ᆯ"}, {"obj"}),
    "의": ({"JKG"}, {"의"}, {"nmod"}),
    "은/는": ({"JX"}, {"은", "는", "ᆫ"}, {"dislocated", "nsubj"}),
    "도": ({"JX"}, {"도"}, {"nsubj", "obj", "obl", "dislocated", "advmod"}),
    "만": ({"JX"}, {"만"}, {"nsubj", "obj", "obl", "dislocated", "advmod"}),
    "밖에": ({"JX"}, {"밖에"}, {"nsubj", "obj", "obl", "dislocated"}),
    "마저": ({"JX"}, {"마저"}, {"nsubj", "obj", "obl"}),
    "으로/로": ({"JKB"}, {"으로", "로"}, {"obl"}),
    "으로부터/로부터": ({"JKB"}, {"으로부터", "로부터"}, {"obl"}),
    "만큼": ({"JKB"}, {"만큼"}, {"obl"}),
    "대로": ({"JX"}, {"대로"}, {"obl"}),
    "이랑/랑": ({"JKB", "JC"}, {"이랑", "랑"}, {"obl", "conj"}),
    "과/와": ({"JKB", "JC"}, {"과", "와"}, {"obl", "conj"}),
    "과/와 함께": ({"JKB"}, {"과", "와"}, {"obl"}),
    "보고": ({"JKB"}, {"보고"}, {"obl"}),
    "하고": ({"JKB", "JC"}, {"하고"}, {"obl", "conj"}),
    "하고 같이": ({"JKB"}, {"하고"}, {"obl"}),
    "이나/나": ({"JC", "JX"}, {"이나", "나"}, {"conj", "obl", "obj", "nsubj", "dislocated"}),
    "에게로": ({"JKB"}, {"에게로"}, {"obl"}),
    "에서부터/서부터": ({"JKB"}, {"에서부터", "서부터"}, {"obl"}),
    "에다가": ({"JKB"}, {"에다가"}, {"obl"}),
    "에서": ({"JKB"}, {"에서", "서"}, {"obl"}),
    "중에/중에서": ({"JKB"}, {"에", "에서"}, {"obl"}),
    "외에/이외에": ({"JKB"}, {"에"}, {"obl"}),
    "에게/한테": ({"JKB"}, {"에게", "한테"}, {"obl", "iobj"}),
    **{s: ({"JKB"}, {s}, {"obl", "iobj"}) for s in ("께", "에게", "한테")},
    **{s: ({"JKB"}, {s}, {"obl"}) for s in ("에", "처럼", "같이", "보다", "한테서", "에게서")},
    **{s: ({"JX"}, {s}, {"obl"}) for s in ("부터", "까지", "마다")},
}


def _marked(token: AnalysisToken, form: str) -> bool:
    rule = _CASE.get(form)
    if not rule or token.dependency not in rule[2]:
        return False
    tags, surfaces, _ = rule
    parts = token.morphemes
    if "에게" in surfaces and contracted_dative(token):
        return True
    if token.dependency == "advmod" and form in {"도", "만"}:
        # 아직도 and 조금만 focus an adverb. A connective followed by
        # 도, such as 먼데도, needs a construction of its own.
        return (len(parts) == 2 and parts[0].tag == "MAG" and parts[1].tag == "JX"
                and parts[1].form == form and token.text == parts[0].form + form)
    if (form == "으로/로" and token.text == "걸로요" and token.dependency == "obl"
            and len(parts) == 3 and parts[0].tag == "NNB" and parts[0].form in {"것", "거"}
            and parts[1].tag == "JKB" and parts[1].form in {"으로", "ᆯ로"} and parts[2].form == "요"):
        return True
    if (len(parts) > 1 and token.dependency in {"nsubj", "obl"} and
            parts[-2].tag in {"NNB", "NP"} and parts[-2].form in {"것", "거", "이거", "그거", "저거", "이것", "그것", "저것"}):
        # In 게 (것이) and 걸로 (것으로) the case changes the spelling
        # of the noun. Still require independent aligned case evidence.
        if form == "이/가" and parts[-1].tag == "JKS" and parts[-1].form == "이" and token.text.endswith("게"):
            return True
        if form == "으로/로" and parts[-1].tag == "JKB" and parts[-1].form in {"으로", "ᆯ로"} and token.text.endswith("걸로"):
            return True
    if (form == "으로/로" and token.text == "뭘로" and token.dependency == "obl"
            and len(parts) == 2 and (parts[0].form, parts[0].tag) == ("뭐", "NP")
            and parts[1].tag == "JKB" and parts[1].form in {"으로", "ᆯ로"}):
        return True
    if (form == "에게로" and len(parts) >= 3 and token.text.endswith("에게로")
            and [(p.form, p.tag) for p in parts[-2:]] == [("에게", "JKB"), ("로", "JKB")]):
        return True
    if (form == "에서부터/서부터" and len(parts) >= 3 and parts[-2].tag == "JKB"
            and parts[-2].form in {"에서", "서"} and parts[-1].tag == "JX" and parts[-1].form == "부터"
            and token.text[parts[-2].start:] == parts[-2].form + parts[-1].form):
        return True
    if form in {"이/가 아니에요", "이/가 아니라"} and token.text.endswith("게") and parts[-1].tag == "JKC":
        return (parts[-1].form == "이" and len(parts) > 1 and parts[-2].tag == "NNB"
                and parts[-2].form in {"것", "거"})
    return any(
        p.tag in tags and p.form in surfaces and n > 0
        and ((p.start > 0 and token.text[p.start:p.end] == p.form) or (
            p.form in {"ᆫ", "ᆯ"} and p.end == len(token.text)
            and "가" <= token.text[-1] <= "힣" and (ord(token.text[-1]) - ord("가")) % 28 == ord(p.form) - 0x11A7
        ))
        and all(t.tag == "JX" or (t.tag == "EF" and t.form == "요") for t in token.morphemes[n + 1:])
        for n, p in enumerate(token.morphemes)
    )


_JAMO = str.maketrans("ᆫᆯᆷᆸ", "ㄴㄹㅁㅂ")


def _connective(word: AnalysisToken, head: AnalysisToken, form: str) -> bool:
    """Does the skill explain the clause dependency on this predicate?

    Korean has no separate mark token in 먹으러 가요. Look for the
    connective in the first predicate and the other predicate in the
    same matched pattern. A coincidentally similar noun, an unrelated
    inflection, or a link to a different clause cannot supply the edge.
    """
    if (word.dependency == "dislocated" and _focused_question(word)
            and form in {"-는지/은지/ㄴ지", "-을지/ㄹ지"}):
        return (_predicate(head) and _predicate(word) and word.start < head.start
                and _focused_question(word) in form[1:].split("/"))
    if word.dependency not in {"advcl", "ccomp", "xcomp", "conj"} or not _predicate(head):
        return False
    if word.start >= head.start or not word.morphemes or not _predicate(word):
        return False
    parts = word.morphemes
    tail = parts[-1]
    if form == "-을지도/ㄹ지도 모르다":
        return (_focused_question(word) in {"ㄹ지", "을지"} and tail.form == "도"
                and word.end + 1 == head.start and head.morphemes[0].form == "모르")
    if form in {"-는지/은지/ㄴ지", "-을지/ㄹ지"} and (question := _focused_question(word)):
        # -지도 in 아는지도 물었어요 does not end in -어도.
        # Require the matched question and the actual matrix verb.
        return question in form[1:].split("/")
    if tail.tag == "JX" and len(parts) > 1 and parts[-2].tag == "EC":
        ending = parts[-2].form + tail.form
    elif tail.tag == "EC":
        ending = tail.form
    else:
        return False
    if form == "이/가 아니라":
        return parts[0].tag == "VCN" and ending == "라"
    if form in {"을/를 위해", "-기 위해"}:
        return parts[0].form == "위하" and ending in {"어", "여", "어서", "여서"}
    if form == "이라서/라서" and any(p.tag == "VCP" for p in parts):
        return ending in {"라서", "어서", "여서", "라"}
    if not form.startswith("-") and not any(p.tag == "VCP" for p in parts):
        return False
    # A quoted clause attaches to the reporting predicate. The speech
    # verb in the definition isn't part of the connective on that clause.
    quoted = {
        "-이라고/라고 하다", "-으라고/라고 하다", "-냐고 묻다", "-자고 하다",
        "-는다고/ㄴ다고/다고 하다", "-는다고/ㄴ다고/다고 생각하다", "-는다고/ㄴ다고/다고/이라고/라고 생각하다",
    }
    if form in quoted and tail.tag == "JX" and tail.form in {"만", "도", "는"}:
        ending = parts[-2].form
    if form == "-냐고 묻다":
        return ending in {"냐고", "느냐고", "으냐고"}
    if form == "-아/어 달라고 하다":
        return ending == "라고" and (parts[0].form, parts[0].tag) == ("달", "VX")
    if form == "-는다고/ㄴ다고/다고/이라고/라고 생각하다" and ending == "라고":
        return any(p.tag in {"VCP", "VCN"} for p in parts)
    if form == "-느라고":
        return ending in {"느라", "느라고"}
    if form == "-으면/면 되다":
        return (ending in {"으면", "면"} and head.start == word.end + 1
                and head.morphemes[0].form == "되" and parts[0].tag != "VCP")
    if form == "-아/어도":
        return ending in {"아도", "어도", "여도"}
    if form == "-는가 보다":
        return ending == "는가" and head.morphemes[0].form == "보" and word.end + 1 == head.start
    if form == "-았/었다면":
        return ending == "다면" and any(p.tag == "EP" and p.form in {"았", "었", "였"} for p in parts)
    if form == "든지/든":
        # 어느 집에서든, 누구든지. Kiwi can analyse the free choice
        # particle as a copula followed by a clausal ending. This edge
        # still requires a matched interrogative host.
        return (ending in {"든", "든지"} and len(parts) >= 3
                and parts[-2].tag == "VCP" and parts[0].tag in {"NNG", "NNB", "NP", "MAG"})
    if form == "-아서야/어서야":
        return ending in {"아서야", "어서야", "여서야"}
    if form == "-고 나서도":
        return ending == "어서도" and parts[0].form == "나" and parts[0].tag == "VX"
    if form == "-게" and ending in {"게까지", "게도"}:
        return parts[0].form in {"그렇", "이렇", "저렇", "어떻", "밤늦", "늦"}
    if form == "-아/어 보이다":
        return (ending in {"아", "어", "여"} and word.end + 1 == head.start
                and len(parts) >= 2 and parts[-2].tag.split("-")[0] in {"VA", "XSA"}
                and head.morphemes[0].form == "보이")
    if form == "-아/어야지":
        return ending in {"아야지", "어야지", "여야지"}
    if form == "-을/ㄹ 테니":
        return word.text in {"테니", "테니까"} and parts[0].form == "터"
    if form == "-을/ㄹ 텐데":
        return word.text == "텐데" and parts[0].form == "터" and ending.translate(_JAMO) == "ㄴ데"
    if form == "-으려다가/려다가":
        return contracted_intention(word, "다가")
    if form == "-았다가/었다가":
        return ending in {"다", "다가"} and len(parts) >= 3 and parts[-2].tag == "EP" and parts[-2].form in {
            "았", "었", "였",
        }
    if form == "-을까/ㄹ까 하다":
        return (ending.translate(_JAMO) in {"을까", "ㄹ까"} and head.morphemes[0].form == "하"
                and word.end + 1 == head.start)
    if form in {"이라도/라도", "-이라도/라도"}:
        return ending == "라도" and len(parts) >= 3 and parts[-2].tag == "VCP"
    if form == "-아서는/어서는/고는":
        return ending in {"아서는", "어서는", "여서는", "고는"}
    if form == "-아서는/어서는 안 되다":
        return ending in {"아서는", "어서는", "여서는"} and head.morphemes[0].form == "되"
    if form == "-다고 해서 … 것은 아니다":
        return (ending.translate(_JAMO) in {"는다고", "ㄴ다고", "다고", "라고"}
                or word.text == "해서" and ending == "여서")
    if form == "-았/었더니":
        return (ending == "더니" and len(parts) >= 3 and parts[-2].tag == "EP"
                and parts[-2].form in {"았", "었", "였"})
    if form in {"-다/다가 보니", "-고 보니"}:
        # In 듣다 보니 시간이 지났다 the repeated action and
        # the discovery have different links. 보니 carries the latter.
        return ending in {"니", "니까"} and parts[0].form == "보" and parts[0].tag in {"VV", "VX"}
    if form == "-을까/ㄹ까 보다" and parts[0].tag == "VX":
        return word.text == "봐" and ending == "어"
    if form in REPORT_LINKS.values():
        link = reported_connective(word)
        return bool(link and link[1] == form)
    connector = form.partition(" ")[0] if form in quoted else form
    if form in {"-아/어야", "-아서/어서/해서"}:
        return ending in ({"아야", "어야", "여야"} if form == "-아/어야" else {"아서", "어서", "여서"})
    return ending.translate(_JAMO) in connector.removeprefix("-").split("/")


def lexical_edges(
    analysis: LinguisticAnalysis, graph: ProviderGraph, occurrences: Iterable[tuple[int, int, str]],
) -> Iterator[tuple[int, str, int]]:
    """Account for inherently attributive lexical entries, not free predicates."""
    selected = defaultdict(list)
    derived = defaultdict(set)
    for a, b, ref in occurrences:
        definition = graph.concepts.get(ref)
        if definition and definition.kind != "skill":
            selected[a].append((b, definition))
        elif definition and definition.text.startswith("-"):
            derived[a, b].add(definition.text[1:])
    tokens = {t.start: t for t in analysis.tokens}
    for n, word in enumerate(analysis.tokens):
        label = word.dependency
        if not label or word.head_start not in tokens or word.head_start == word.start:
            continue
        head = tokens[word.head_start]
        # Require lexical material to cover the entire determiner, name or
        # compound numeral. A single bracketed stem does not license a suffix.
        offset = word.start
        parts = []
        while offset < word.end:
            end, item = max(selected[offset], key=lambda p: p[0], default=(offset, None))
            if end <= offset or end > word.end:
                break
            parts.append(item)
            offset = end
        if not parts:
            continue
        if offset != word.end:
            # A derived noun can modify a following noun just like an
            # attested whole word. Require the exact base, suffix, and
            # nominal boundary. No postposition may be left over.
            if (label in {"nmod:unmarked", "compound"} and is_bare_nominal(word)
                    and _nominal(head) and word.end < head.start
                    and not _STOP.search(analysis.text, word.end, head.start)
                    and len(parts) == 1 and parts[0].pos == "noun"
                    and (noun := nominal_boundary(word))
                    and noun.base == parts[0].text == analysis.text[word.start:offset]
                    and noun.suffix == analysis.text[offset:word.end]
                    and noun.suffix in derived[word.start, word.end]):
                yield head.start, label, word.start
            continue
        pos = {p.pos for p in parts}
        preceding = word.start < head.start and not _STOP.search(analysis.text, word.end, head.start)
        if label == "conj" and preceding and _nominal(head) and is_bare_nominal(word):
            # 전화 혹은 이메일로: require the overt, independently
            # prepared coordinator immediately between the two nouns.
            conjunction = tokens.get(word.end + 1)
            if (conjunction and conjunction.end + 1 == head.start
                    and conjunction.text in {"또는", "혹은", "및", "그리고", "아니면"}
                    and any(b == conjunction.end and d.text == conjunction.text and d.kind == "lexical"
                            for b, d in selected[conjunction.start])):
                yield head.start, label, word.start
            # Repeated measures in a compact result, e.g. 달리기 8점,
            # 공 던지기 7점이다. Both measurements need the same unit
            # and the second must carry the copula.
            if (_tags(word) == ("SN", "NNB") and _tags(head)[:3] == ("SN", "NNB", "VCP")
                    and word.morphemes[1].form == head.morphemes[1].form
                    and analysis.text[word.end:head.start].startswith((",", "，"))):
                yield head.start, label, word.start
        if (label == "obl" and word.text == "데" and n and preceding and _predicate(head)
                and len(parts) == 1 and parts[0].text == "데" and pos == {"noun"}
                and [(p.form, p.tag) for p in word.morphemes] == [("데", "NNB"), ("에", "JKB")]
                and word.morphemes[1].start == 0):
            # Kiwi may supply a zero-width or overlapping 에 in 읽는 데
            # 걸리다. The bound noun is overt. The written 데에 still
            # needs separate credit for its second syllable.
            left = analysis.tokens[n - 1]
            if (left.end + 1 == word.start and left.morphemes and left.morphemes[-1].tag == "ETM"
                    and left.morphemes[-1].form == "는" and left.head_start == word.start):
                yield head.start, label, word.start
        if (label == "cc" and word.text in {"또는", "혹은", "및"} and preceding and _nominal(head) and n
                and len(parts) == 1 and parts[0].text == word.text and pos == {"adverb"}):
            # In 책 또는 공책을 the second noun bears the case. Korean
            # parses may give that noun both the first noun and the
            # intervening coordinator as children. Require both arcs.
            left = analysis.tokens[n - 1]
            if (left.dependency == "conj" and left.head_start == head.start and is_bare_nominal(left)
                    and left.end + 1 == word.start):
                yield head.start, "conj", left.start
        if (label == "appos" and word.text in {"월", "화", "수", "목", "금", "토", "일"}
                and pos == {"noun"} and len(parts) == 1 and parts[0].text == word.text
                and re.fullmatch(r"(?:0?[1-9]|[12][0-9]|3[01])일", head.text)
                and analysis.text[head.end:word.start] == "(" and analysis.text[word.end:word.end + 1] == ")"):
            # An abbreviated weekday in 12일(목) labels a calendar date.
            yield head.start, label, word.start
        # A whole adverbial entry (e.g. 해마다) can still be segmented
        # into a noun and particle. The bare noun 해 is insufficient.
        if (preceding and label == "obl" and _predicate(head) and len(parts) == 1
                and pos == {"adverb"} and parts[0].text == word.text and word.morphemes
                and word.morphemes[-1].tag in {"JKB", "JX"}):
            yield head.start, label, word.start
        if label in {"advmod", "obl:tmod", "obl:unmarked", "nmod:unmarked", "compound", "nummod"}:
            # Match the ordinary lexical-adjunct rule when a complete word
            # has multiple entries, e.g. 그+날 or 스물+한. A partially
            # covered word and a case-marked core argument do not qualify.
            if len(parts) > 1 and is_bare_nominal(word):
                yield head.start, label, word.start
        if preceding and (_nominal(head) or (
            head.morphemes and len(head.morphemes) >= 2 and _tags(head)[:2] == ("MM", "NNG")
        )):
            if label in {"det", "amod", "nummod"} and pos <= {"determiner", "numeral"}:
                yield head.start, label, word.start
            if label in {"nmod", "det", "amod"} and pos == {"pronoun"} and word.text in {"내", "제", "네"}:
                yield head.start, label, word.start
        if all(p.kind == "orthography" for p in parts):
            if label == "compound" and preceding and head.text.startswith(("씨", "님")):
                yield head.start, label, word.start
            if (label == "conj" and head.end < word.start and "," in analysis.text[head.end:word.start]
                    and any(b == head.end and d.kind == "orthography" for b, d in selected[head.start])):
                yield head.start, label, word.start


def _predicate_chains(
    words: list[AnalysisToken], positions: dict[int, int], groups: list[tuple[str, list[int]]],
) -> dict[int, set[int]]:
    """Index consecutive, matched predicate pieces by lexical head.

    In 할 수 있어요, 할 carries the attachment but 있어요 carries
    the question ending. In 찍어 주지 않는, two separately matched
    auxiliaries intervene. Neither proximity nor an arbitrary VX in the
    same sentence licenses a connection to the last predicate.
    """
    tails: dict[int, set[int]] = defaultdict(set)
    for form, group in groups:
        if group[0] not in positions:
            continue
        first = positions[group[0]]
        phrase = words[first:first + len(group)]
        if ([w.start for w in phrase] != group or any(not w.morphemes for w in phrase)
                or any(a.end + 1 != b.start for a, b in zip(phrase, phrase[1:]))):
            continue
        if len(group) == 3 and form in SU_FORMS and modal_group(*phrase):
            tails[group[0]].add(group[-1])
            continue
        for a, b in zip(phrase, phrase[1:]):
            if a.head_start != b.start and b.head_start != a.start:
                continue
            if (form == "-기로 하다" and a.dependency == "obl" and b.morphemes[0].form == "하"
                    and [(m.form, m.tag) for m in a.morphemes[-2:]] == [("기", "ETN"), ("로", "JKB")]):
                tails[a.start].add(b.start)
            elif (form == "-을/ㄹ 만하다" and a.morphemes[-1].tag == "ETM"
                  and a.morphemes[-1].form in {"을", "ㄹ", "ᆯ"} and b.morphemes[0].form == "만"):
                tails[a.start].add(b.start)
            elif _adjoined(a, b) and _predicate(a) and _predicate(b):
                tails[a.start].add(b.start)
    for first in sorted(tails, reverse=True):
        for last in tuple(tails[first]):
            tails[first].update(tails.get(last, ()))
    return tails


def _composed_modifiers(
    words: list[AnalysisToken], matches: list[DependencyMatch], graph: ProviderGraph,
) -> Iterator[tuple[int, str, int]]:
    """Combine two *matched* operations when the UD head is the first verb.

    In 메고 있는 가방 the noun governs 메고. The attributive ending
    lives on 있는. Neither -고 있다 alone nor an unrelated modifier
    accounts for that acl. The same holds for 읽을 수 있는 책.
    """
    modifiers = set()
    positions = {word.start: i for i, word in enumerate(words)}
    connectors: dict[int, list[tuple[str, set[int]]]] = defaultdict(list)
    bound_nouns: set[tuple[int, int]] = set()
    groups = []
    for match in matches:
        definition = graph.definition(match.concept_ref)
        if definition.kind != "skill":
            continue
        practice = sorted({b.head_start for b in match.bindings if b.role in definition.practice})
        for start in practice:
            connectors[start].append((definition.text, {b.head_start for b in match.bindings}))
        if len(practice) > 1:
            groups.append((definition.text, practice))
            if definition.text in {
                "-는 것", "-을/ㄹ 것", "-을/ㄹ 거예요", "-기 때문에", "-는 모양이다", "-을 모양이다/ㄹ 모양이다",
                *SU_FORMS,
            } or (
                len(practice) == 3 and definition.text.endswith(" 것 같다")
                and all(p in positions for p in practice)
                and _conjecture(*(words[positions[p]] for p in practice))
            ):
                bound_nouns.add((practice[0], practice[1]))
        if "head" in definition.roles:
            modifiers.update(practice)
    chains = _predicate_chains(words, positions, groups)
    for form, group in groups:
        if form != "-을/ㄹ 만하다" or len(group) != 2 or any(p not in positions for p in group):
            continue
        action, evaluation = (words[positions[p]] for p in group)
        if action.end + 1 != evaluation.start or not _adjoined(action, evaluation):
            continue
        if action.head_start == evaluation.start and action.dependency in {"ccomp", "xcomp", "obj", "acl"}:
            yield evaluation.start, action.dependency, action.start
        # In 타 볼 만하다 the evaluation selects 볼, but UD can put
        # the clause edge on 타. Require a separate match of -어 보다.
        if action.head_start in chains and action.start in chains[action.head_start]:
            lexical = words[positions[action.head_start]]
            if lexical.head_start == evaluation.start and lexical.dependency in {"ccomp", "xcomp"}:
                yield evaluation.start, lexical.dependency, lexical.start
    for word in words:
        if word.head_start not in chains or word.start not in connectors:
            continue
        head = words[positions[word.head_start]]
        if any(bound.intersection(chains[head.start]) and _connective(word, head, form)
               for form, bound in connectors[word.start]):
            yield head.start, word.dependency, word.start
    for start, end in ((s, e) for s, ends in chains.items() for e in ends):
        first = positions[start]
        phrase = words[first:positions[end] + 1]
        group = [w.start for w in phrase]
        verb, auxiliary = phrase[0], phrase[-1]
        if not auxiliary.morphemes:
            continue
        if ((auxiliary.morphemes[-1].tag == "EC" or _focused_question(auxiliary)
             or (len(auxiliary.morphemes) >= 2 and auxiliary.morphemes[-1].tag == "JX"
                 and auxiliary.morphemes[-2].tag == "EC"))
                and verb.dependency in {"advcl", "ccomp"}
                and verb.head_start in positions and auxiliary.end < verb.head_start
                and auxiliary.head_start in {verb.head_start, *group[:-1]}):
            # In 올 수 있는지 궁금해요, UD can put the complement link
            # on 올. Require the whole auxiliary group AND an independent
            # match of -는지 with the actual predicate 궁금해요.
            predicate = words[positions[verb.head_start]]
            linked = auxiliary.model_copy(update={"dependency": verb.dependency, "head_start": predicate.start})
            if any(predicate.start in bound and _connective(linked, predicate, form)
                   for form, bound in connectors[auxiliary.start]):
                yield predicate.start, verb.dependency, verb.start
        if (auxiliary.morphemes[-1].tag == "ETN" and auxiliary.morphemes[-1].form == "기"
                and verb.dependency == "nmod" and (auxiliary.start, verb.head_start) in bound_nouns
                and (reason := positions.get(verb.head_start)) == first + len(group)
                and words[reason].morphemes and words[reason].morphemes[0].form == "때문"):
            yield verb.head_start, "nmod", verb.start
        if auxiliary.morphemes[-1].tag != "ETM":
            continue
        noun = _modified_noun(words[first + len(group):])
        if not noun:
            continue
        linked = (auxiliary.start, noun.start) in bound_nouns
        if verb.dependency == "acl" and verb.head_start == noun.start and (linked or group[-1] in modifiers):
            yield noun.start, "acl", verb.start
        if linked and noun.dependency == "aux" and noun.head_start == verb.start:
            yield verb.start, "aux", noun.start


def _choice_edges(
    analysis: LinguisticAnalysis, matches: list[DependencyMatch], graph: ProviderGraph,
) -> Iterator[tuple[int, str, int]]:
    """A linking 아니면 requires the alternative reading, even between two questions."""
    tokens = {t.start: t for t in analysis.tokens}
    if not any(t.text == "아니면" or t.text.endswith("까요") for t in tokens.values()):
        return
    links = set()
    questions = set()
    forms = {
        "-을까요/ㄹ까요", "-겠어요/겠습니까", "-아요/어요", "이에요/예요", "-으세요/세요",
        "-습니까/ㅂ니까", "-을래요/ㄹ래요", "-나요", "-으시/시-", "-고 싶다", "-을 수 있다/ㄹ 수 있다",
        "-았/었/였-",
    }
    for match in matches:
        d = graph.definition(match.concept_ref)
        if d.kind != "skill" or d.text not in forms | {"아니면"}:
            continue
        for binding in match.bindings:
            if binding.role not in d.practice or not (word := tokens.get(binding.head_start)):
                continue
            if (d.text == "아니면" and word.text == "아니면" and word.dependency == "cc"
                    and any(b.head_start in tokens and _question_head(tokens[b.head_start], tokens).start == word.head_start
                            for b in match.bindings)):
                links.add((word.start, word.head_start))
                yield word.head_start, "cc", word.start
            elif d.text in forms and _finite(word):
                if d.text == "-았/었/였-" and word.morphemes[-1].form != "어요":
                    continue
                if d.text == "-으시/시-" and not word.text.endswith("세요"):
                    continue
                questions.add(word.start)
    endings = {_question_head(tokens[start], tokens).start: tokens[start] for start in questions}
    for start, left in endings.items():
        head = tokens[start]
        if head.dependency != "conj" or head.head_start not in endings:
            continue
        right = endings[head.head_start]
        gap = analysis.text[left.end:right.start]
        if (right.start <= left.end or not gap.startswith((",", "，")) or _STOP.search(gap)
                or analysis.text[right.end:right.end + 1] not in {"?", "？"}):
            continue
        if gap[1:].lstrip().startswith("아니면"):
            if not any(left.end < a < right.start and b == head.head_start for a, b in links):
                continue
        elif not (left.text.endswith("까요") and right.text.endswith("까요")):
            continue
        yield head.head_start, head.dependency, head.start


def bound_edges(
    analysis: LinguisticAnalysis, matches: Iterable[DependencyMatch], graph: ProviderGraph,
) -> Iterator[tuple[int, str, int]]:
    """Project matches at their practice word, without searching for new senses."""
    tokens = {t.start: t for t in analysis.tokens}
    words = list(analysis.tokens)
    indexes = {w.start: i for i, w in enumerate(words)}
    matches = list(matches)
    yield from _choice_edges(analysis, matches, graph)
    yield from _composed_modifiers(words, matches, graph)
    # An intonation choice asks two complete questions in one breath
    # (학생이에요, 선생님이에요?). Each copula must have its own
    # match. Do not infer a missing ending from the other question.
    copulas = {
        binding.head_start for match in matches
        if (definition := graph.definition(match.concept_ref)).kind == "skill"
        and definition.text == "이에요/예요"
        for binding in match.bindings if binding.role in definition.practice
    }
    for start in copulas:
        child = tokens.get(start)
        if not child or child.dependency not in {"conj", "parataxis"} or child.head_start not in copulas:
            continue
        left, right = sorted((child, tokens[child.head_start]), key=lambda t: t.start)
        gap = analysis.text[left.end:right.start]
        if (all(len(t.morphemes or ()) >= 2 and t.morphemes[-2].tag == "VCP"
                and t.morphemes[-1].tag == "EF" for t in (left, right))
                and gap.startswith((",", "，")) and not _STOP.search(gap)
                and analysis.text[right.end:].startswith(("?", "？"))):
            yield child.head_start, child.dependency, start
    for match in matches:
        definition = graph.definition(match.concept_ref)
        if definition.kind != "skill":
            continue
        practice = {b.head_start for b in match.bindings if b.role in definition.practice}
        bound = {b.head_start for b in match.bindings}
        for start in practice:
            token = tokens.get(start)
            # In a title like 커피숍과 식당 the conjunction is written
            # on the first noun. The second conjunct can depend on it.
            case = _CASE.get(definition.text)
            if (token and token.morphemes and token.morphemes[-1].tag == "JC"
                    and case and "JC" in case[0] and token.morphemes[-1].form in case[1]):
                for child in tokens.values():
                    if (child.dependency == "conj" and child.head_start == start
                            and start < child.start and _nominal(child)
                            and not _STOP.search(analysis.text, token.end, child.start)):
                        yield start, "conj", child.start
            if token is None or not token.dependency or token.head_start not in tokens or start == token.head_start:
                continue
            head = tokens[token.head_start]
            if definition.text == "뿐 아니라/뿐만 아니라":
                # In 학생뿐 아니라 교사도 왔다, the first noun is
                # predicated of 아니라, and both groups are included.
                link = next((b.head_start for b in match.bindings if b.role == "link"), None)
                if (head.start == link and head.text == "아니라" and token.end + 1 == head.start
                        and token.dependency in {"nsubj", "csubj", "dislocated", "advcl"}
                        and _nominal(token) and any(p.tag == "JX" and p.form == "뿐" for p in token.morphemes)):
                    yield head.start, token.dependency, start
                if (start == link and token.text == "아니라" and token.dependency == "advcl" and _predicate(head)
                        and any(b.role == "rest" and start < b.head_start < head.start for b in match.bindings)
                        and not _STOP.search(analysis.text, token.end, head.start)):
                    yield head.start, "advcl", start
            if (definition.text == "-는 동안에" and token.text == "동안" and token.dependency == "obl:tmod"
                    and start < head.start and _predicate(head) and _nominal(token)
                    and any(b.role == "action" and b.end + 1 == start
                            and tokens[b.head_start].morphemes and tokens[b.head_start].morphemes[-1].tag == "ETM"
                            for b in match.bindings) and not _STOP.search(analysis.text, token.end, head.start)):
                yield head.start, "obl:tmod", start
            if (definition.text == "횟수 + 번에" and token.text.startswith("번에")
                    and token.dependency == "obl" and _predicate(head) and start < head.start
                    and _tags(token)[:2] == ("NNB", "JKB")
                    and any(b.role == "action" and b.head_start == head.start for b in match.bindings)
                    and any(b.role == "count" and b.end + 1 == start for b in match.bindings)):
                yield head.start, "obl", start
            if (definition.text == "을/를 통한" and token.text == "통한" and token.dependency == "acl"
                    and token.morphemes and token.morphemes[-1].tag == "ETM" and _nominal(head)
                    and any(b.role == "noun" and b.head_start == head.start for b in match.bindings)):
                yield head.start, "acl", start
            if (definition.text == "-으시기 바랍니다/시기 바랍니다"
                    and token.dependency in {"ccomp", "obj", "xcomp"} and head.start in practice
                    and token.end + 1 == head.start and token.morphemes and head.morphemes
                    and (token.morphemes[-1].tag, token.morphemes[-1].form) == ("ETN", "기")
                    and head.morphemes[0].form == "바라"):
                yield head.start, token.dependency, start
            if (definition.text == "-여" and token.dependency == "nummod" and head.start in bound
                    and _tags(token) in {("NR", "XSN"), ("SN", "XSN")}
                    and token.morphemes[-1].form == "여" and token.end + 1 == head.start and _nominal(head)):
                yield head.start, "nummod", start
            if (definition.text in {"-ㄴ/은/는/던 대로", "-는 대로"} and token.text == "대로"
                    and _tags(token) == ("NNB",) and token.dependency in {"advmod", "obl"} and head.start in bound
                    and _predicate(head) and start < head.start
                    and any(t.start in practice and t.end + 1 == start and t.morphemes
                            and t.morphemes[-1].tag == "ETM" for t in words)):
                yield head.start, token.dependency, start
            if (definition.text in {"-이라고/라고 하다", "-자고 하다"}
                    and start < head.start and token.morphemes and token.head_start in bound):
                last = token.morphemes[-1]
                if (last.tag == "JKQ" and last.form in {"이라고", "라고"}
                        and _nominal(token) and token.dependency in {"advcl", "ccomp"} and _predicate(head)
                        and any(b.role == "wording" and b.head_start == start for b in match.bindings)):
                    yield head.start, token.dependency, start
                if (last.tag == "EC" and last.form in {"라고", "자고"} and is_bare_nominal(head)
                        and token.dependency in {"obj", "ccomp", "advcl"}
                        and any(b.role == "shorthand" and b.head_start == head.start for b in match.bindings)):
                    yield head.start, token.dependency, start
            form = definition.text
            if form == "든지/든" and _connective(token, head, form):
                yield head.start, token.dependency, start
            if (form == "제-" and token.dependency in {"nmod", "nmod:unmarked", "compound"}
                    and len(token.morphemes) >= 3 and _tags(token)[0] == "XPN"
                    and token.morphemes[0].form == "제" and _tags(token)[-1] in {"NNB", "NNG"}
                    and all(t in {"SN", "NR"} for t in _tags(token)[1:-1])
                    and (i := indexes[start]) + 1 < len(words) and token.end + 1 == words[i + 1].start
                    and _nominal(head) and (words[i + 1] is head or _compound_head(words[i + 1], head))):
                # 제2부 공연 and 제3회 음악 공연. The title can
                # include its own noun modifier after the ordinal.
                yield head.start, token.dependency, start
            if (form in {"-을 만큼/ㄹ 만큼", "-는 만큼"} and start < head.start
                    and token.dependency in {"mark", "advmod", "obl"} and _predicate(head)
                    and head.start in bound and token.morphemes
                    and (token.morphemes[0].form, token.morphemes[0].tag) == ("만큼", "NNB")
                    and (i := indexes[start]) and words[i - 1].start in practice
                    and words[i - 1].end + 1 == token.start and words[i - 1].morphemes
                    and words[i - 1].morphemes[-1].tag == "ETM"
                    and words[i - 1].head_start == token.start):
                # 먹을 만큼 덜어요 contrasts with the case particle
                # in 언니만큼. Demand both members and their governor.
                yield head.start, token.dependency, start
            if (form == "에야" and len(token.morphemes) >= 3 and token.text.endswith("에야")
                    and [(p.form, p.tag) for p in token.morphemes[-2:]] == [("에", "JKB"), ("야", "JX")]
                    and token.dependency == "obl" and head.start in bound and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "-기까지" and token.dependency == "obl" and token.text.endswith("기까지")
                    and head.start in bound and start < head.start and _predicate(head) and _predicate(token)
                    and [(p.form, p.tag) for p in token.morphemes[-2:]] == [("기", "ETN"), ("까지", "JX")]):
                yield head.start, token.dependency, start
            if (form == "-을지/ㄹ지" and token.dependency == "acl"
                    and token.morphemes and token.morphemes[-1].tag == "EC"
                    and token.morphemes[-1].form.translate(_JAMO) in {"을지", "ㄹ지"}
                    and token.end + 1 == head.start and _nominal(head)
                    and any(b.role == "agenda" and b.head_start == head.start for b in match.bindings)):
                # 의논할지 결정 and 도입할지 여부 can head a note.
                # The decision noun, like a finite 결정하다, takes the question.
                yield head.start, token.dependency, start
            if (case and token.dependency in case[2] and quoted_host(analysis.text, token)
                    and token.morphemes[0].tag in case[0] and token.morphemes[0].form in case[1]):
                yield head.start, token.dependency, start
            # In (가)를 고르다 the label is the object. Its particle
            # can be a separate case child, with punctuation in between.
            # Only project the label's own edge, licensed by this marker.
            if (case and token.dependency in {"case", "cc"} and (inner := quoted_host(analysis.text, token))
                    and token.morphemes[0].tag in case[0] and token.morphemes[0].form in case[1]
                    and (i := indexes[start]) >= 2):
                label, close = words[i - 2], words[i - 1]
                if (close.end == start and close.pos == "PUNCT" and label.end == close.start and label.text == inner
                        and label.dependency in case[2] and label.head_start in tokens):
                    governor = tokens[label.head_start]
                    attaches = token.dependency == "case" and head is label and token.morphemes[0].tag != "JC"
                    joins = (token.dependency == "cc" and token.morphemes[0].tag == "JC"
                             and label.dependency == "conj" and head is governor)
                    if ((attaches or joins) and start < governor.start
                            and not _STOP.search(analysis.text, token.end, governor.start)):
                        yield head.start, token.dependency, start
                        yield governor.start, label.dependency, label.start
            # When a quote closes before the particle, the quoted word
            # itself may carry the dependency. In ‘넓다’의 반대말, 의
            # licenses that exact nominal modifier. Similarly, a quoted
            # proverb can be the relative clause in “…”라는 속담.
            if (form == "요" and token.text in {"요", "이요"} and token.dependency == "case"
                    and token.morphemes and token.morphemes[-1].tag == "JX"
                    and quoted_host(analysis.text, token) == head.text and _nominal(head)
                    and head.end + 1 == start):
                # A short polite answer like ‘금요일’이요. The isolated
                # marker closes the quotation and is not a subject.
                yield head.start, "case", start
            if (form == "은/는" and _tags(token) == ("JX",) and token.text in {"은", "는"}
                    and (inner := quoted_host(analysis.text, token))
                    and (i := indexes[start]) >= 2 and i + 1 < len(words)):
                quoted, close, predicate = words[i - 2], words[i - 1], words[i + 1]
                if ((quoted.text == inner or inner.endswith(" " + quoted.text) and _nominal(quoted))
                        and quoted.end == close.start and close.end == start
                        and close.pos == "PUNCT" and quoted.dependency == "dislocated"
                        and quoted.head_start == predicate.start and _predicate(predicate)):
                    yield predicate.start, "dislocated", quoted.start
            if (form in {"의", "-이라는/라는"} and (left := quotation_start(analysis.text, token)) is not None
                    and (i := indexes[start]) >= 2 and i + 1 < len(words)):
                quoted, close, noun = words[i - 2], words[i - 1], words[i + 1]
                if (left < quoted.start and quoted.end == close.start and close.end == start
                        and close.pos == "PUNCT" and quoted.head_start == noun.start and _nominal(noun)):
                    if (form == "의" and quoted.dependency == "nmod" and _tags(token) == ("JKG",)
                            and quoted_host(analysis.text, token)):
                        yield noun.start, "nmod", quoted.start
                    if (form == "-이라는/라는" and quoted.dependency == "acl" and noun.start in bound
                            and _finite(quoted) and _tags(token) == ("VCP", "ETM")
                            and token.morphemes[-1].form == "라는"):
                        yield noun.start, "acl", quoted.start
            if (form == "이라고/라고" and token.morphemes and token.morphemes[0].tag == "JKQ"
                    and token.dependency == "ccomp" and start < head.start and head.start in bound
                    and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "이라고/라고" and _tags(token) == ("JKQ",) and token.dependency == "case"
                    and (left := quotation_start(analysis.text, token)) is not None
                    and left < head.start and head.end < start and head.dependency == "ccomp"
                    and head.head_start in bound and head.head_start > start
                    and _predicate(tokens[head.head_start])):
                yield head.start, "case", start
                yield head.head_start, "ccomp", head.start
            if (form in {"-쯤", "-씩", "-짜리", "-간"} and token.morphemes and len(token.morphemes) >= 2
                    and token.morphemes[-1].tag == "XSN" and token.morphemes[-1].form == form[1:]
                    and token.morphemes[0].tag in _NOMINAL):
                # 십 분쯤 걸려요 and 오백 원짜리 동전. The suffix
                # contributes the approximation, distribution or value.
                if (form == "-짜리" and token.dependency in {"nmod:unmarked", "amod"} and _nominal(head)
                        and start < head.start):
                    yield head.start, token.dependency, start
                if (form != "-짜리" and token.dependency in {"obl:tmod", "obl:unmarked", "advmod"}
                        and start < head.start and _predicate(head)):
                    yield head.start, token.dependency, start
            if (form == "마음에 들다" and token.dependency == "obl" and token.text == "마음에"
                    and _marked(token, "에") and start < head.start and head.start in practice
                    and head.morphemes and head.morphemes[0].form == "들" and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "만으로" and _marked(token, "으로/로") and any(
                (p.form, p.tag, q.form, q.tag) == ("만", "JX", "으로", "JKB")
                for p, q in zip(token.morphemes, token.morphemes[1:])
            )):
                yield head.start, token.dependency, start
            if (form in {"에 따라", "에 대하여", "에 대한", "에 관한", "에 관하여", "에 따르면", "에 따른"} and token.head_start in practice
                    and token.start < head.start and _marked(token, "에")):
                yield head.start, token.dependency, start
            if form in {"에 비하여/에 비해", "을/를 통해"}:
                case = "에" if form == "에 비하여/에 비해" else "을/를"
                if (head.start in practice and token.end + 1 == head.start and _marked(token, case)):
                    yield head.start, token.dependency, start
                if (token.dependency == "advcl" and head.start in bound and _predicate(head)
                        and start < head.start and any(p < start for p in practice)
                        and token.morphemes and token.morphemes[-1].tag == "EC"
                        and not _STOP.search(analysis.text, token.end, head.start)):
                    # Survey results, rather than the verb of comparison
                    # or transmission, head these adverbial clauses.
                    stem = "".join(p.form for p in token.morphemes[:-1])
                    if stem == ("비하" if case == "에" else "통하"):
                        yield head.start, token.dependency, start
            if (form in {"에 따라", "에 대하여", "에 따르면", "에 관하여"} and token.dependency == "advcl" and _predicate(head)
                    and head.start > start and not _STOP.search(analysis.text, token.end, head.start)
                    and token.morphemes and any(p.tag == "EC" for p in token.morphemes)
                    and token.morphemes[0].form == {"따": "따르", "대": "대하", "관": "관하"}[form[2]]
                    and any(p < start for p in practice)):
                yield head.start, token.dependency, start
            if (form in {"에 대한", "에 관한", "에 따른"} and token.text == form[2:] and token.dependency in {"acl", "amod"}
                    and head.start in bound and token.morphemes and token.morphemes[-1].tag == "ETM"
                    and token.morphemes[0].form == ("따르" if form == "에 따른" else form[2] + "하") and _nominal(head)):
                yield head.start, token.dependency, start
            if (form == "-는 길에" and token.text.startswith("길에") and _marked(token, "에")
                    and head.start in bound and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "-기" and "judgement" in definition.roles and token.morphemes
                    and token.morphemes[-1].tag == "ETN" and token.morphemes[-1].form == "기"
                    and head.start in bound and _predicate(head) and token.dependency in {"nsubj", "csubj"}):
                yield head.start, token.dependency, start
            if (form == "-기" and head.start in bound and token.end + 1 == head.start
                    and token.dependency in {"nmod", "nmod:unmarked"} and token.morphemes
                    and (token.morphemes[-1].tag, token.morphemes[-1].form) == ("ETN", "기")
                    and any(b.role in {"score", "ban"} and b.head_start == head.start for b in match.bindings)):
                yield head.start, token.dependency, start
            if (form == "-아/어 달라고 하다" and token.text == "달라고" and token.head_start in practice
                    and token.dependency in {"ccomp", "advcl"} and head.start > start and _predicate(head)
                    and token.morphemes and token.morphemes[-1].form == "라고"):
                yield head.start, token.dependency, start
            if (form == "명사 말고" and
                    ((token.dependency == "obl" and head.text == "말고" and head.start in practice and is_bare_nominal(token))
                     or (token.text == "말고" and token.dependency == "advcl" and _predicate(head)
                         and token.head_start > token.start and not _STOP.search(analysis.text, token.end, head.start)))):
                yield head.start, token.dependency, start
            if (form == "때문에" and token.text == "때문에" and token.dependency == "obl"
                    and token.head_start in bound and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "-기 때문에" and token.text == "때문에" and token.dependency == "obl"
                    and head.start > token.start and _predicate(head)
                    and not _STOP.search(analysis.text, token.end, head.start)
                    and any(b.role == "cause" and b.end + 1 == start for b in match.bindings)
                    and [(p.tag, p.form) for p in token.morphemes] == [("NNB", "때문"), ("JKB", "에")]):
                yield head.start, token.dependency, start
            if (form in {"-기 위해", "-기 위한"} and token.dependency == "nmod" and token.morphemes
                    and token.morphemes[-1].tag == "ETN" and token.morphemes[-1].form == "기"
                    and head.start in practice and head.start == token.end + 1
                    and head.morphemes and head.morphemes[0].form == "위하"
                    and (head.morphemes[-1].tag == ("ETM" if form == "-기 위한" else "EC")
                         or form == "-기 위해" and _tags(head) == ("VV", "EC", "VCP", "EF")
                         and head.morphemes[1].form in {"어서", "여서"}
                         and any(b.role == "copular_end" for b in match.bindings))):
                yield head.start, token.dependency, start
            if (form == "-기 위한" and token.text == "위한" and token.dependency == "acl"
                    and head.start in bound and _nominal(head) and head.start > start
                    and _tags(token) == ("VV", "ETM") and token.morphemes[0].form == "위하"):
                yield head.start, token.dependency, start
            if (form in {"-기 시작하다", "-으시기 바랍니다/시기 바랍니다"} and token.morphemes
                    and token.morphemes[-1].tag == "ETN" and token.morphemes[-1].form == "기"
                    and head.start == token.end + 1 and head.start in practice and _predicate(head)
                    and ((form == "-기 시작하다" and head.morphemes[0].form in {"시작", "시작하"}
                          and token.dependency == "xcomp")
                         or (head.text == "바랍니다" and head.morphemes[0].form == "바라"
                             and token.dependency == "ccomp"))):
                yield head.start, token.dependency, start
            if (form == "-기 + 명사" and token.dependency == "nmod"
                    and head.start in bound and _nominal(head) and token.morphemes
                    and token.morphemes[-1].tag == "ETN" and token.morphemes[-1].form == "기"
                    and analysis.text[token.end:head.start].strip() in {"", "’", "”"}):
                yield head.start, token.dependency, start
            if (_marked(token, "에") and start < head.start and _predicate(head)
                    and not _STOP.search(analysis.text, token.end, head.start)
                    and (i := indexes[start]) and words[i - 1].start in practice
                    and words[i - 1].end + 1 == token.start):
                # These constructions include the case on the second
                # word. A lexical wind (바람/NNG) is a different analysis.
                marker = (token.text, token.morphemes[0].tag)
                if (form, marker) in {
                    ("기간 + 만에", ("만에", "NNB")), ("-는 중이다", ("중에", "NNB")),
                    ("-는 바람에", ("바람에", "NNB")),
                } or (head.start in bound and (form, marker) in {
                    ("-는 대신에", ("대신에", "NNG")),
                    ("-는 반면에/은 반면에/ㄴ 반면에", ("반면에", "NNG")),
                }):
                    yield head.start, token.dependency, start
            if (form == "-기로 하다" and token.text.endswith("기로") and token.dependency == "obl"
                    and token.head_start in bound and token.morphemes and head.morphemes
                    and head.morphemes[0].form in {"하", "결심", "결정"} and _predicate(head)
                    and [(m.form, m.tag) for m in token.morphemes[-2:]] == [("기", "ETN"), ("로", "JKB")]):
                yield head.start, token.dependency, start
            if (form == "-들" and "scope" in definition.roles and token.dependency == "advmod"
                    and token.head_start in bound and token.morphemes and token.morphemes[-1].form == "들"):
                yield head.start, token.dependency, start
            if (form == "-고 나다" and token.dependency == "advcl" and _predicate(head)
                    and head.start > start and token.morphemes and token.morphemes[0].form == "나"
                    and token.morphemes[-1].tag == "EC" and any(p < start for p in practice)
                    and not _STOP.search(analysis.text, token.end, head.start)):
                yield head.start, token.dependency, start
            if (form == "-고 나서도" and start < head.start and token.dependency == "advcl"
                    and head.start in bound and token.morphemes and token.morphemes[-1].form == "고"
                    and token.morphemes[-1].tag == "EC" and (i := indexes[start]) + 1 < len(words)):
                after = words[i + 1]
                if (after.start in practice and after.head_start == start and after.dependency == "aux"
                        and after.text == "나서도" and _tags(after) == ("VX", "EC", "JX")):
                    yield head.start, token.dependency, start
            if (form == "-은/ㄴ 결과" and token.text == "결과" and token.dependency in {"advcl", "obl"}
                    and _tags(token) == ("NNG",) and head.start in bound and _predicate(head)
                    and start < head.start and any(p < start for p in practice)):
                yield head.start, token.dependency, start
            if (form == "-은/ㄴ 적이 있다" and token.text == "적이" and token.dependency == "nsubj"
                    and _marked(token, "이/가") and head.start in practice and head.morphemes
                    and head.morphemes[0].form in {"있", "없"}):
                yield head.start, token.dependency, start
            if (form == "-게" and token.dependency in {"advmod", "xcomp"} and token.head_start in bound
                    and token.morphemes and token.morphemes[-1].tag == "EC" and token.morphemes[-1].form == "게"):
                yield head.start, token.dependency, start
            if (form == "-은/ㄴ 지" and token.text == "지" and token.head_start in bound and _predicate(head)
                    and token.dependency in {"advmod", "obl:tmod"}):
                yield head.start, token.dependency, start
            if (token.dependency == "aux" and token.text == "것" and token.head_start in practice
                    and head.morphemes and head.morphemes[-1].tag == "ETM" and " 것" in form):
                yield head.start, token.dependency, start
            if (token.dependency == "nsubj" and form.endswith(" 것 같다") and token.head_start in practice
                    and (i := indexes[start]) > 0 and words[i - 1].start in practice
                    and _conjecture(words[i - 1], token, head)):
                yield head.start, token.dependency, start
            if (token.dependency == "mark" and token.text == "줄" and token.head_start in practice
                    and " 줄" in form and _predicate(head)):
                yield head.start, token.dependency, start
            if (form == "-을/ㄹ 때" and token.text == "때" and token.dependency == "obl:tmod"
                    and _predicate(head) and head.start > token.start and not _STOP.search(analysis.text, token.end, head.start)):
                yield head.start, token.dependency, start
            if _marked(token, definition.text):
                yield token.head_start, token.dependency, start
            elif (token.dependency in {"acl", "amod"}
                  and token.morphemes and token.morphemes[-1].tag == "ETM"
                  and "head" in definition.roles and _nominal(head)
                  and (any(b.role == "head" and (b.head_start == token.head_start or (
                           b.head_start in tokens and token.end + 1 == b.head_start
                           and _compound_head(tokens[b.head_start], head)
                       )) for b in match.bindings)
                       or _modified_noun(words[indexes[start] + 1:]) is head)):
                # The attributive ending is practised on the modifier,
                # while its head noun is contextual in the same match.
                yield token.head_start, token.dependency, start
            elif _connective(token, tokens[token.head_start], definition.text):
                head = tokens[token.head_start]
                if (form == "-을까/ㄹ까 보다" and (i := indexes[start]) > 0
                        and words[i - 1].start in practice and _adjoined(words[i - 1], token)
                        and words[i - 1].morphemes[-1].form.translate(_JAMO) in {"ㄹ까", "을까"}
                        and not _STOP.search(analysis.text, token.end, head.start)):
                    # 늦을까 봐요 can stand alone. Continuing 봐 also
                    # attaches the same concern to a later precaution.
                    yield head.start, token.dependency, start
                if token.head_start in bound:
                    yield token.head_start, token.dependency, start
            # A multi-word auxiliary can be parsed with either member as
            # head. Only the actual two members of the same match qualify.
            elif token.head_start in practice and token.dependency in {"aux", "ccomp", "xcomp", "advcl", "conj"}:
                head = tokens[token.head_start]
                first, second = (token, head) if start < head.start else (head, token)
                if _adjoined(first, second) or (
                    token.dependency == "aux" and form in SU_FORMS and len(practice) == 3
                    and modal_group(*(tokens[p] for p in sorted(practice)))
                ):
                    yield token.head_start, token.dependency, start
            elif token.head_start in practice and token.dependency in {"acl", "amod", "nmod", "compound"}:
                if token.morphemes and token.morphemes[-1].tag in {"ETM", "ETN"} and _nominal(tokens[token.head_start]):
                    yield token.head_start, token.dependency, start
            elif token.dependency == "obl" and definition.text in {"-은 후에/ㄴ 후에", "-기 전에", "-는 동안에"}:
                if token.text in {"전에", "후에", "동안에"}:
                    yield token.head_start, token.dependency, start
