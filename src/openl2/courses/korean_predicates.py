"""Word-internal predicates with more than one interpretation in Korean."""

from __future__ import annotations

import re

from .linguistic_analysis import AnalysisToken


def result_link(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """Interpret the final linking ending even on an embedded auxiliary.

    크게 쓰다 describes manner, 보이게 쓰다 gives a purpose and
    보이게 하다 causes a result. The neighbouring predicate matters.
    """
    word = words[i]
    parts = word.morphemes
    if (len(parts) >= 3 and (parts[-2].tag, parts[-2].form) == ("EC", "게")
            and parts[-1].tag == "JX" and parts[-1].form in {"도", "까지"}
            and parts[0].form in {"그렇", "이렇", "저렇", "어떻", "밤늦", "늦"}):
        return "Manner"
    if not parts or parts[-1].tag != "EC" or parts[-1].form not in {"게", "도록"}:
        return None
    stem = parts[0].form
    previous = words[i - 1] if i and words[i - 1].end + 1 == word.start else None
    before = previous.text if previous else ""
    if parts[-1].form == "도록":
        if (stem == "밤새" or stem == "새" and before in {"날이", "밤이"}
                or stem in {"지나", "넘"} and before.endswith(("년이", "달이", "시가", "살이", "일이", "시간이"))):
            return "Duration"
        if (stem in {"죽", "닳", "터지"} or stem == "깊" and before == "밤이"
                or stem == "쉬" and before == "목이" or stem == "차" and before == "숨이"):
            # There is no positive evidence for a purpose in 목이 쉬도록.
            return None
        if word.morphology.get("Predicate") in {"VV", "XSV", "VX"} or stem in {"있", "없"}:
            return "Aim"
        if word.morphology.get("Predicate") in {"VA", "XSA"} and stem in {"쉽", "편하", "자연", "안전", "충분"}:
            return "Aim"
        return None
    nxt = words[i + 1] if i + 1 < len(words) else None
    following = ""
    if (nxt and nxt.morphemes and nxt.morphemes[0].tag in {"VV", "VX"}
            and not text[word.end:nxt.start].strip()):
        following = nxt.morphemes[0].form
    if stem in {"그렇", "이렇", "저렇", "어떻"}:
        return "Manner"
    if stem == "맞" and before.endswith("에"):
        # 규칙에 맞게 고르다 (in accordance with) vs 맞게 하다.
        return "Manner"
    if stem == "모르" and before in {"나도", "저도", "자신도", "자기도", "우리도"}:
        return "Unaware"
    quality = word.morphology.get("Predicate") in {"VA", "XSA"} and stem not in {"있", "없"}
    if following == "되":
        return "Manner" if quality else "Change"
    if following == "하":
        if quality and (stem in {"자유", "열심", "힘차", "재미있"}
                        or stem == "짧" and before in {"말을", "설명을", "발표를"}):
            return "Manner"
        if stem in {"않", "못하"} and before.endswith("지"):
            # 만지지 못하게 해 주세요 asks for prevention, even
            # though an affirmative request may give permission.
            return "Effect"
        if stem in {"기다리", "웃", "울", "알", "보이"}:
            clause = re.split(r"[.!?。？！\n]", text[:word.start])[-1]
            if re.search(r"마음대로|자유롭게|뜻대로|억지로|강제로|무조건|반드시|명령", clause):
                return "Causative"
        if quality or stem in {"보이", "놀라", "기다리", "알", "울", "웃", "들리", "없"}:
            return "Effect"
        return "Causative"
    if quality:
        return "Manner"
    if word.morphology.get("Predicate") in {"VV", "VX", "XSV"} or stem in {"있", "없"}:
        return "Aim"
    return None


def go_aspect(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """Read -고 있다 as an ongoing action or a maintained state.

    Use the auxiliary analysis to exclude a second lexical predicate.
    With an ambiguous verb such as 쓰다, look for a local object. Without
    one, the surface form alone doesn't decide between writing and wearing.
    """
    if not i:
        return None
    action, tail = words[i - 1], words[i]
    if not tail.morphemes or not action.morphemes:
        return None
    auxiliary = tail.morphemes[0]
    if auxiliary.tag != "VX" or auxiliary.form not in {"있", "계시"}:
        return None
    if (action.morphology.get("EC") != "고" or action.morphemes[-1].tag != "EC"
            or not re.fullmatch(r"[ \t]+", text[action.end:tail.start])):
        return None
    stem = action.morphemes[0].form
    if action.morphology.get("Predicate") not in {"VV", "VX", "XSV"}:
        return None
    if any(p.tag == "XSV" for p in action.morphemes):
        return "Ongoing"
    before = re.split(r"[.!?,;\n]", text[:action.start])[-1]
    if stem in {"쓰", "차", "감", "타", "잡", "들"}:
        if re.search(r"(?:천천히|서서히|한창|차례로)\s+$", before):
            return "Ongoing"
        if stem == "들":
            # 듣다 also has a ㄹ alternant, but 듣고 and 들고 differ.
            return "Maintained"
        if stem == "타":
            return "Maintained" if re.search(
                r"(?:버스|택시|전철|열차|기차|차|비행기|배|지하철|자전거|오토바이|말)(?:에|를|을)\s+$", before,
            ) else "Ongoing"
        if re.search(
            r"(?:모자|마스크|안경|우산|헬멧|시계|팔찌|안전띠|눈|손|줄|끈|손잡이|밧줄|벨트)"
            r"(?:을|를|은|는|만|도)?\s+(?:(?:꼭|꽉|이미|아직|살짝|단단히)\s+)*$", before,
        ):
            return "Maintained"
        # 잡고 있던 손잡이 places the object after the relative clause.
        if stem == "잡" and re.match(r"\s+(?:손|끈|줄|밧줄|난간)", text[tail.end:]):
            return "Maintained"
        if stem == "쓰" and not re.search(r"(?:을|를|은|는|도|만)\s+(?:\S+\s+){0,2}$", before):
            return None
    if stem in {"가지", "갖", "입", "신", "껴입", "메", "매", "지니", "안", "품", "붙들", "물", "다물",
                "알", "잊", "가리", "짚", "쥐", "업", "맡", "걸치", "끼", "놓치", "기억하"}:
        return "Maintained"
    return "Ongoing"


def alternative_question(words: list[AnalysisToken], i: int, text: str) -> bool:
    """A question offering a second option after a complete first clause."""
    link = words[i]
    if link.text != "아니면" or link.morphology.get("EC") != "면" or not i:
        return False
    j = i - 1
    while j > 0 and words[j].text in {",", "?", "，", "？"}:
        j -= 1
    previous = words[j]
    if not re.fullmatch(r"[ \t]*[,?，？]?[ \t]*", text[previous.end:link.start]):
        return False
    # In 예약한 분이 아니면 들어갈 수 있어요?, 아니면 belongs
    # to the nominal on the left. A question mark alone isn't enough.
    if not (previous.morphology.get("EF") or previous.text.endswith(("요", "니까"))
            and previous.morphology.get("Predicate")):
        return False
    return bool(re.match(r"[^.!?。？！\n]+[?？]", text[link.end:]))


def evaluation_role(words: list[AnalysisToken], i: int, text: str) -> str | None:
    """Distinguish an action worth doing from a plausible event in -을 만하다."""
    word = words[i]
    if (not i or len(word.morphemes) < 2 or word.morphemes[0].form != "만"
            or word.morphemes[0].tag != "NNB" or word.morphemes[1].tag not in {"XSA", "VX"}
            or word.morphemes[1].form != "하"):
        return None
    action = words[i - 1]
    if (action.morphology.get("ETM") not in {"을", "ㄹ"} or not action.morphemes
            or not re.fullmatch(r"[ \t]+", text[action.end:word.start])):
        return None
    stem = action.morphemes[0].form
    if (action.morphology.get("Past") or action.morphology.get("Predicate") in {"VA", "XSA", "VCP"}
            or stem in {"나", "헷갈리", "놀라", "생기", "일어나", "의심", "오해", "그렇", "착각", "속상", "울", "화나"}
            or re.match(r"\s+(이유|까닭|근거|가능성|사정)", text[word.end:])):
        return "Plausible"
    if action.morphology.get("Predicate") in {"VV", "XSV", "VX"}:
        return "Worthwhile"
    return None


def question_role(word: AnalysisToken, before: str, after: str, previous: AnalysisToken | None) -> str | None:
    """Distinguish deliberation, evaluation and conjecture in -(으)ㄹ까(요)."""
    ending = word.morphology.get("EF")
    if ending not in {"ㄹ까", "을까", "ㄹ까요", "을까요"} or not word.morphemes:
        return None
    if ending.endswith("까") and re.match(r"\s+(?:봐|보|봅|했|하|싶|걱정|고민|두렵|두려)", after):
        return None
    stem = word.morphemes[0].form
    if stem == "되" and previous and previous.morphology.get("EC") in {"아도", "어도", "여도"}:
        return "Permission"
    if word.morphology.get("Past") == "Yes" or word.morphology.get("Predicate") in {"VCN", "VCP"}:
        return "Conjecture"
    # 비가 올까요? asks about the weather. 비가 오면 같이 갈까요?
    # asks about plans, even though it also mentions the weather.
    if re.search(r"(?:^|\s)(?:비|눈|바람|태풍|기온|날씨|기후|운세)(?:이|가|은|는|도)?\s+(?:(?:더|좀|많이|내일|계속)\s+)*$", before):
        return "Conjecture"
    if stem == "있" and re.search(r"(?:제가|내가|우리)\s+(?:여기 |거기 )?(?:같이 |함께 |더 )?$", before):
        return "Proposal"
    if stem in {"있", "없"}:
        return "Conjecture"
    if word.morphology.get("Predicate") in {"VA", "XSA"}:
        if ending.endswith("요") and stem in {
            "좋", "낫", "괜찮", "필요", "알맞", "적당", "적절", "편리", "편", "바람직", "유리", "어떻", "가능", "효과적",
        }:
            return "Evaluation"
        return "Conjecture"
    if (stem in {"되", "그러", "그렇", "보이", "들리", "맞", "않", "늘", "줄", "달라지", "생기", "열리", "일어나"}
            or word.morphology.get("VerbalJi") in {"Passive", "Spontaneous", "Inchoative"}
            or (stem == "지" and word.morphemes[0].tag == "VX")
            or re.search(r"(?:인구|기온|가격|비율|수입|매출|속도|온도|물가|해|달)(?:이|가|은|는) (?:더 |얼마나 )?$", before)):
        return "Conjecture"
    if word.morphology.get("Predicate") in {"VV", "VX", "XSV"}:
        return "Proposal"
    return None


def jul_role(words: list[AnalysisToken], i: int, before: str) -> str | None:
    """Distinguish how to do something from what someone took to be true."""
    if not 0 < i < len(words) - 1:
        return None
    action, bound, knowledge = words[i - 1:i + 2]
    if (not bound.morphemes or bound.morphemes[0].tag != "NNB"
            or bound.morphemes[0].form != "줄" or any(p.tag != "JX" for p in bound.morphemes[1:])
            or not knowledge.morphemes or not knowledge.morphemes[0].tag.startswith("VV")
            or knowledge.morphemes[0].form not in {"알", "모르"}):
        return None
    ending = action.morphology.get("ETM")
    if ending in {"ㄴ", "은", "는", "던"} or (
        action.text in {"이런", "그런", "저런"} and action.morphemes and action.morphemes[-1].tag == "MM"
    ):
        return "Fact"
    if ending not in {"ㄹ", "을"}:
        return None
    if action.morphology.get("Predicate") in {"VA", "XSA", "VCP", "VCN"}:
        return "Expectation"
    if action.morphology.get("Predicate") not in {"VV", "VX", "XSV"}:
        return None
    # A cost incurred or a smell absorbed is not a learned action.
    if re.search(r"(?:돈|시간|비용|힘|수고)(?:이|가|도|은|는) 들$|(?:냄새|향기|향)(?:이|가|도|은|는).{0,18} 밸$", before):
        return "Expectation"
    if (re.search(r"(?:당연히|설마|뜻밖에|이렇게 (?:빨리|늦게|일찍)|내일|다음 주|(?:예상|예정|계획)대로)(?:은|는|에)?\s", before)
            or re.search(r"(?:비|눈|소나기|태풍|손님)(?:이|가|도|은|는)\s+(?:더 |또 |많이 )?(?:올|오실|내릴)$", before)
            or (action.morphology.get("Honorific") and action.morphemes[0].form in {"오", "가", "도착"}
                and knowledge.morphology.get("EC") == "고")):
        return "Expectation"
    if re.search(r"(?:때|살|시절|예전|년 전)부터\s", before):
        return "Method"
    # 수영할 줄 알았어요 can report former ability or an expectation.
    if knowledge.morphology.get("Past") == "Yes" or knowledge.morphology.get("EC") in {"고", "어서"}:
        return "Ambiguous"
    return "Method"


# Kiwi sometimes returns a single dictionary VV for an inchoative, even
# with a transparent adjective base. Restrict the alternative to attested
# stems. A surface ending like 어졌어요 also occurs in 떨어졌어요 and
# 지어졌어요. Neither has a descriptive base.
_INCHOATIVE = frozenset("""
가까워지 가벼워지 강해지 검어지 굵어지 길어지 깊어지 나빠지 낮아지 넓어지 높아지 느려지
늦어지 달라지 더러워지 더워지 뜨거워지 많아지 멀어지 무거워지 빨개지 빨라지 쉬워지
어두워지 어려워지 예뻐지 작아지 적어지 좁아지 좋아지 짧아지 추워지 커지 하얘지
""".split())

_SHORT_REPORT = {
    "대": "Statement", "ᆫ대": "Statement", "는대": "Statement",
    "래": "Order", "으래": "Order", "재": "Proposal", "냬": "Question",
}
_QUOTED = {
    "다고": "Statement", "ᆫ다고": "Statement", "는다고": "Statement",
    "라고": "Order", "으라고": "Order", "자고": "Proposal",
    "냐고": "Question", "느냐고": "Question", "으냐고": "Question",
}


def short_link(
    word: AnalysisToken, head: AnalysisToken, between: list[AnalysisToken], previous: AnalysisToken | None,
) -> str | None:
    """Distinguish a compressed reason from the means or first step of an action.

    Both are written -아/어. A state can supply a reason for an action,
    but the adjective in 넓어 보여요 is the quality being judged.
    A second subject rules out a continuous action. It is insufficient on
    its own to establish cause (길을 건너 동생이 기다렸다).
    """
    if (not word.morphemes or not head.morphemes or word.dependency != "advcl"
            or head.start <= word.end or word.morphemes[-1].tag != "EC"
            or word.morphemes[-1].form not in {"아", "어", "여"}):
        return None
    stem = word.morphemes[0].form
    target = head.morphemes[0]
    if stem in {"위하", "대하", "의하", "비하", "인하", "관하", "통하"}:
        return None
    if stem == "따르" and previous and previous.morphology.get("JKB") == "에":
        return None  # 기준에 따라 vs 길을 따라
    if target.tag == "VX" or (not between and target.form == "보이" and
                              word.morphology.get("Predicate") in {"VA", "XSA"}):
        return None
    # The lexical verb in 답을 적어 내다 means submit. Contrast
    # completive 내다 (참아 냈다), which does not describe a second act.
    if not between and stem in {"적", "쓰", "작성"} and (target.form, target.tag) == ("내", "VV"):
        return "Action"
    if (not between and target.form in {"주", "보", "두", "놓", "버리", "있", "계시", "내"}
            and target.tag in {"VV", "VA"}):
        return None
    if word.morphology.get("Predicate") in {"VA", "XSA"}:
        return "Reason"
    # The preceding action is what prompts the apology or thanks.
    # In 불편을 드려 죄송합니다, 드리다 is a lexical verb with an
    # object. An auxiliary 드리다 requires its own analysis.
    if (not between and word.morphology.get("Predicate") in {"VV", "XSV"}
            and (target.form, target.tag) in {("죄송", "XR"), ("미안", "XR"), ("감사", "NNG"), ("고맙", "VA")}):
        return "Reason"
    if word.morphology.get("Predicate") == "VX":
        if stem in {"싶", "않", "못하"} or word.morphology.get("VerbalJi") or word.morphology.get("QualityChange"):
            return "Reason"
        return None
    different_subject = any(w.dependency == "nsubj" and w.head_start == head.start for w in between)
    if stem in {"놓치", "다치", "넘어지", "부서지", "잃", "늦", "떨어지", "고장", "끊기", "무너지", "막히"}:
        return "Reason"
    if different_subject:
        if stem in {"녹", "모이", "내리", "늘", "줄", "일어나", "생기", "오르", "내려가", "급증"}:
            return "Reason"
        return None
    if any(p.tag == "VX" for p in head.morphemes):
        return None
    if word.morphology.get("Predicate") in {"VV", "XSV"}:
        return "Action"
    return None


def observation_after_ni(word: AnalysisToken, before: str, after: str) -> bool | None:
    """Separate grounds for a decision from a result noticed in doing something.

    The short connective in 보니 is not the familiar question in 봤니?
    A prior completed action in 읽고 보니 is evidence for a separate
    construction. Do not also count the second verb as lexical 'see'.
    """
    if not after.strip() or word.text in {"보니", "보니까"} and before.rstrip().endswith("고"):
        return None
    if re.search(r"(?:세요|시오|시겠어요|시겠습니까|실래요|시죠|시다|십시오|까요|자|말 것|바라요|바랍니다)\s*$", after):
        return False
    if re.search(r"(?:[가-힣]게요|거예요|거야|겁니다|겠습니다|겠죠|겠어요|할래요|하죠|할까|지요|나요|줄 수 있어요)\s*$", after):
        return False
    if (word.morphology.get("Past") == "Yes" or word.morphology.get("Predicate") in {"VA", "XSA", "VCP", "VCN"}
            or word.morphemes[0].form in {"있", "없", "모르", "금하"}):
        return False
    # A present action followed by a perceived state, newly learned
    # fact or event. Unmarked imperatives in 해요 and conditional
    # consequences cannot always be distinguished from reports.
    if word.morphology.get("Predicate") in {"VV", "XSV", "VX"}:
        if word.morphemes[0].form in {"보", "확인", "살펴보", "찾아보", "알아보", "물어보"}:
            return True
        if re.search(r"(?:같이|어서|빨리|먼저|꼭|이제는?)\s+\S+(?:봐요|해요|가요|와요|어요|아요)\s*$", after):
            return False
        if re.search(r"(?:해야|어야|아야|지 맙|지 말|지 마|필요하|필요해|주십시오|부탁드|좋겠)", after):
            return False
        if word.morphemes[0].form == "걸리" and re.search(r"처음부터|미리", after):
            return False
        return True
    return None


REPORT_LINKS = {
    "니": "-는다니/ㄴ다니/다니/라니",
    "는데": "-는다는데/ㄴ다는데/다는데/라는데",
    "더니": "-는다더니/ㄴ다더니/다더니/라더니",
    "며": "-는다며/ㄴ다며/다며/라며",
}


def reported_connective(word: AnalysisToken) -> tuple[str, str] | None:
    """Return the surface connective and its family for two Kiwi segmentations.

    The embedded report in 온다는데 can be one ending or ㄴ다고 +
    silent 하 + 는데. An overt predicate such as 한다고 하는데,
    and a question such as 온다며?, have separate readings.
    """
    parts = word.morphemes
    if parts and (parts[-1].form, parts[-1].tag) == ("요", "JX"):
        parts = parts[:-1]
    if not parts or parts[-1].tag != "EC":
        return None
    last = parts[-1].form
    if (last in REPORT_LINKS and len(parts) >= 4 and parts[-2].tag in {"VV", "VX"}
            and parts[-2].form == "하" and parts[-2].start == parts[-2].end
            and parts[-3].tag == "EC" and parts[-3].form in {"는다고", "ᆫ다고", "다고", "라고"}):
        last = parts[-3].form[:-1] + last
        parts = parts[:-2]
    if not last.startswith(("는다", "ᆫ다", "ㄴ다", "다", "라")):
        return None
    if last.startswith("라") and not any(p.tag in {"VCP", "VCN"} for p in parts):
        # 가라더니 reports an instruction, not a noun predicate.
        return None
    for family in REPORT_LINKS.values():
        if last.replace("ᆫ", "ㄴ") in family[1:].split("/"):
            return last, family
    return None


def short_report(word: AnalysisToken) -> str | None:
    """Normalize two Sejong readings of the same spoken contraction.

    Kiwi can give 온대요 as 오 + ㄴ대 + 요 or 오 + ㄴ다고 + 하 + 어요
    with zero-width 하. In contrast, the 래 in 온대요's counterpart
    오실래요 is part of a single preference ending ㄹ래요.
    """
    parts = word.morphemes
    if len(parts) < 2 or not word.text.removesuffix("요").endswith(("대", "래", "재", "냬")):
        return None
    last = parts[-1]
    if last.tag == "JX" and last.form == "요":
        parts = parts[:-1]
        last = parts[-1]
    if last.tag != "EF":
        return None
    if (len(parts) >= 4 and last.form in {"어요", "어", "여", "여요"}
            and parts[-2].form == "하" and parts[-2].tag in {"VV", "VX"}
            and parts[-2].start == parts[-2].end and parts[-3].tag == "EC"):
        kind = _QUOTED.get(parts[-3].form)
        base = parts[:-3]
    else:
        kind = _SHORT_REPORT.get(last.form.removesuffix("요"))
        base = parts[:-1]
    if not kind:
        return None
    pred = next((p.tag.split("-")[0] for p in reversed(base)
                 if p.tag.startswith(("V", "XSV", "XSA"))), None)
    if kind == "Order" and pred in {"VCP", "VCN"}:
        # 학생이래요 reports an identity. 학생을 데려오래요 relays a request.
        return "Nominal"
    if kind in {"Order", "Proposal"} and pred not in {"VV", "VX", "XSV"}:
        return None
    return kind if pred else None


def quality_change(word: AnalysisToken) -> bool:
    """An adjective plus -아/어지다, as distinct from a verb plus the passive."""
    parts = word.morphemes
    if parts and parts[0].tag.startswith("VV") and parts[0].form in _INCHOATIVE:
        return True
    return any(
        base.tag.split("-")[0] in {"VA", "XSA"}
        and link.tag == "EC" and link.form in {"어", "아", "여"}
        and aux.tag == "VX" and aux.form == "지"
        for base, link, aux in zip(parts, parts[1:], parts[2:])
    )


# -어지다 after an action stem can report what was done to an object
# (지어졌다) or something experienced without trying (느껴졌다).
# Neither the written tail nor VV by itself separates these readings.
# Keep lexical forms such as 넘어지다 and genuinely ambiguous bases
# outside both sets. Some transparent combinations are one Kiwi stem.
_PASSIVE_BASES = frozenset("""
가하 그리 굽 나누 더하 만들 미루 밝히 새기 세우 쓰 옮기 전하 정하 주 지우 짓 켜 행하
""".split())
_FUSED_PASSIVES = frozenset("""
그려지 구워지 나누어지 만들어지 미뤄지 밝혀지 새겨지 세워지 쓰여지 알려지
옮겨지 전해지 정해지 주어지 지워지 지어지 켜지
""".split())
_SPONTANEOUS = frozenset({"느끼", "믿", "생각하"})


def verbal_ji(word: AnalysisToken) -> str | None:
    """Interpret the two verbal readings of -아/어지다 when supported."""
    parts = word.morphemes
    if not parts:
        return None
    if parts[0].tag.startswith("VV"):
        if parts[0].form in _FUSED_PASSIVES:
            return "Passive"
        if parts[0].form in {"느껴지", "믿어지"}:
            return "Spontaneous"
    for i, (base, link, aux) in enumerate(zip(parts, parts[1:], parts[2:])):
        if (link.tag != "EC" or link.form not in {"어", "아", "여"}
                or aux.tag != "VX" or aux.form != "지"):
            continue
        if base.tag.startswith("VV"):
            stem = base.form
        elif i and base.tag == "XSV" and base.form == "하":
            stem = parts[i - 1].form + base.form
        else:
            continue
        if stem in _SPONTANEOUS:
            return "Spontaneous"
        if stem in _PASSIVE_BASES:
            return "Passive"
    return None


def modal_role(word: AnalysisToken, before: str, after: str) -> str | None:
    """Use the speaker, predicate and utterance ending to distinguish -겠-.

    This is only a preference for the open reading. A bare intention and a
    guess about another person's plans can be identical. Leave unsupported
    cases unselected. Resolve -어야겠- and -으면 좋겠다 as complete forms.
    """
    parts = word.morphemes
    if not any(m.form == "겠" and m.tag == "EP" for m in parts):
        return None
    if any(m.tag == "EC" and m.form in {"어야", "아야", "여야"} for m in parts):
        return None
    stem = parts[0].form
    if stem == "좋" and re.search(r"면\s*$", before):
        return None
    if stem in {"알", "모르"} and parts[0].tag.startswith("VV"):
        return "Understanding"
    if any(p.tag == "EP" and p.form in {"았", "었", "였"} for p in parts):
        return "Inference"
    # 더는 못 먹겠어요 states a limit. A commitment not to do
    # something (먹지 않겠습니다) does not supply this reading.
    if (re.search(r"(?:^|\s)못\s+$", before) and word.pos in {"VERB", "AUX"}
            and word.text.endswith(("겠어요", "겠어", "겠다", "겠습니다"))
            and not after.lstrip().startswith(("?", "？"))):
        return "Inability"
    choice = word.morphology.get("EF") and re.match(r"\s*[,，][ \t]*아니면\s+[^.?!。？！\n]+[?？]", after)
    if (choice or after.lstrip().startswith(("?", "？")) or word.text.endswith("습니까")) and (
        any(p.tag == "EP" and p.form in {"시", "으시"} for p in parts)
        or stem in {"드시", "계시", "주무시"}
    ) and word.pos in {"VERB", "AUX"}:
        if not re.search(r"께서(?:는|도)?\s", before):
            return "Willingness"
    if word.pos == "ADJ" or any(m.tag in {"VA", "XSA", "VCP", "VCN"} for m in parts):
        return "Inference"
    if word.text.startswith(("신나겠", "헷갈리겠")) or (
        stem == "들" and re.search(r"(?:비|돈|시간|비용)(?:이|가|도|는|은)\s+(?:(?:꽤|많이|더|오래)\s+)*$", before)
    ):
        return "Inference"
    if stem == "않" and (re.search(r"히지\s+$", before)
                        or (after.lstrip().startswith(("?", "？")) and before.strip().startswith(("그러면", "그럼", "그러다")))):
        return "Inference"
    if (word.pos == "VERB" and after.lstrip().startswith(("?", "？")) and word.text.endswith(("겠어요", "겠습니까"))
            and re.search(r"(?:^|\s)(?:어느|어떤|무엇을|뭘|여러분은|그럼|지금)\s", before)
            and not re.search(r"께서|누가|제가|내가|어떻게|왜|감히", before)
            and stem in {"고르", "택하", "선택", "꼽", "찾아뵙", "주문", "확인", "먹", "쓰", "사"}):
        return "Willingness"
    if re.search(r"겠(?:네요|네|지요|지|죠|구나|군요|지만)$", word.text):
        return "Inference"
    if after.lstrip().startswith(("?", "？")) and re.search(r"(?:언제|어디|누구|왜|어떻게|얼마)", before):
        return None
    if re.search(r"(?:^|\s)(?:제가|저[는도]|내가|나[는도]|저라면|나라면|우리(?:가|는|도)?|저희(?:가|는|도)?)\s", before):
        return "Intention"
    if re.search(r"(?:^|\s)(?:눈|비|바람|소나기|태풍|기온|날씨|구름|안개)(?:은|는|이|가|도)\s", before):
        return "Inference"
    if stem in {"늦", "걸리", "되", "오르", "내리", "내려가", "그치", "맞"}:
        return "Inference"
    if re.search(r"(?:^|\s)(?:다|모두|함께)\s+$", before) and stem == "모이" and word.text.endswith("겠다며"):
        return "Inference"
    if (word.pos == "VERB" and word.text.endswith("겠다") and re.search(r"[을를]\s", before)
            and not after.lstrip().startswith(("?", "？")) and stem in {"미루", "발표", "넘기", "돕", "알리", "맡"}):
        return "Intention"
    if word.text.endswith(("겠습니다", "겠다고", "겠다고만", "겠다는", "겠대요", "겠다니")):
        return "Intention"
    return None
