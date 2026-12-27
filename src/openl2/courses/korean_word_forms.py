"""Recover dictionary forms from segmented Korean eojeol without splitting tokens."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

from .korean_morphology import Morpheme, complete_reading
from .korean_numbers import number_evidence
from .linguistic_analysis import AnalysisToken

_NOMINAL_POS = frozenset({"noun", "proper_noun", "pronoun", "classifier", "numeral"})
_PREDICATE_POS = frozenset({"adjective", "verb"})
_PARTICLES = frozenset({
    "이", "가", "은", "는", "을", "를", "도", "만", "과", "와", "랑", "이랑", "하고", "의", "께서",
    "에", "에서", "에게", "한테", "께", "부터", "까지", "보다", "로", "으로",
})
_ENDINGS = frozenset({
    "다", "아", "어", "여", "요", "아요", "어요", "여요", "고", "지", "기", "러", "으러", "아서", "어서",
    "았", "었", "였", "시", "으시", "습니다", "습니까", "으니까", "니까", "지만", "는",
    "을", "은", "ㄹ", "ㄴ", "ㅂ니다", "ㅂ니까", "ㅂ시다", "읍시다", "으세요",
    "ㄹ까", "ㄹ까요", "을까", "을까요", "겠", "겠다", "겠습니다", "세요", "고요",
    "으면", "면", "어도", "아도", "던", "는지", "ㄹ지", "ㄴ다", "는다", "ㄴ다고", "는다고", "다고",
})
_CODAS = {"ㄹ": "ᆯ", "ㄴ": "ᆫ", "ㅂ": "ᆸ"}
# Dropping ㅎ is lexical. Applying it to all stems would also turn 좋다
# into 존 and 놓다 into 논. Only the listed irregular stems lose ㅎ.
_H_IRREGULAR = frozenset({
    "파랗", "노랗", "빨갛", "하얗", "까맣", "동그랗", "조그맣", "커다랗", "이렇", "그렇", "저렇", "어떻",
})
# These alternations are lexical too. For example, 무겁다 gives 무거운,
# but 좁다 gives 좁은. A spelling ending in ㅂ alone is insufficient.
_B_IRREGULAR = frozenset({
    "가깝", "가렵", "가볍", "간지럽", "고맙", "곱", "괴롭", "굽", "귀엽", "그립", "까다롭",
    "날카롭", "너그럽", "놀랍", "눕", "더럽", "덥", "돕", "두껍", "두렵", "뜨겁", "매끄럽", "맵", "무겁",
    "무덥", "무섭", "미끄럽", "밉", "반갑", "번거롭", "부끄럽", "부드럽", "부럽", "새롭", "서럽",
    "손쉽", "쉽", "시끄럽", "싱겁", "아깝", "아름답", "아쉽", "안타깝", "어둡", "어렵", "어지럽",
    "여유롭", "외롭", "우습", "이롭", "자유롭", "줍", "즐겁", "지겹", "지혜롭", "차갑", "춥",
    "평화롭", "해롭", "흥미롭",
})
_S_IRREGULAR = frozenset({"긋", "낫", "붓", "잇", "젓", "짓"})
_REU_IRREGULAR = frozenset({
    "가르", "게으르", "고르", "구르", "기르", "나르", "누르", "다르", "두르", "떠오르",
    "마르", "머무르", "모르", "목마르", "바르", "배부르", "별다르", "부르", "빠르", "색다르",
    "서두르", "서투르", "오르", "올바르", "이르", "자르", "저지르", "조르", "지르", "찌르", "타오르", "흐르",
})
# Medial vowels in canonically decomposed blocks. The suffix can have its
# own final ㅆ, which stays in place when the vowels coalesce (보+았 → 봤).
_VOWELS = {
    ("ᅡ", "ᅡ"): "ᅡ", ("ᅥ", "ᅥ"): "ᅥ", ("ᅩ", "ᅡ"): "ᅪ",
    ("ᅮ", "ᅥ"): "ᅯ", ("ᅵ", "ᅥ"): "ᅧ", ("ᅬ", "ᅥ"): "ᅫ",
    ("ᅢ", "ᅥ"): "ᅢ", ("ᅦ", "ᅥ"): "ᅦ",
    ("ᅧ", "ᅥ"): "ᅧ",
}


def _expands_before_vowel(head: str) -> bool:
    return head in _B_IRREGULAR or head.endswith("스럽") or head in _S_IRREGULAR


def _predicate_surfaces(head: str, ending: str) -> Iterator[str]:
    """Compose only forms licensed by the supplied morphemes, in the forward direction."""
    if not head or not ending or not "가" <= head[-1] <= "힣":
        return
    stem = unicodedata.normalize("NFD", head)
    if head == "그러" and ending.startswith(("어", "었")):
        # 그러다 “do that” has 그래 and 그랬다. It is a verb in
        # 그랬어요, distinct from the adjective 그렇다 “be like that”.
        yield ("그래" if ending[0] == "어" else "그랬") + ending[1:]
        return
    if head in _H_IRREGULAR and ending.startswith("으세"):
        # 어떻+으세요 → 어떠세요. 좋다 retains the final ㅎ in 좋으세요.
        yield unicodedata.normalize("NFC", stem[:-1]) + ending[1:]
        return
    if head in _H_IRREGULAR and ending in {"네", "네요"}:
        # Both 그렇네요 and 그러네요 are standard. This is not a
        # general license to drop ㅎ before consonants (그렇지만).
        yield unicodedata.normalize("NFC", stem[:-1]) + ending
    # A final ㄹ drops before 는, 니까 and the honorific 시 or 세요.
    # The caller still has the original stem, distinguishing 살+는 from 사+는.
    if stem.endswith("ᆯ") and ending.startswith(("는", "나", "니", "시", "세요")):
        stem = stem[:-1]
        head = unicodedata.normalize("NFC", stem)
    # Compose the following ending with 시 itself, e.g. 사+시+ㄴ다고
    # gives 사신다고, and 사+시+었+어요 gives 사셨어요.
    if ending.startswith("시") and len(ending) > 1 and "ᅡ" <= stem[-1] <= "ᅵ":
        head += "시"
        stem += "시"
        ending = ending[1:]
    elif ending.startswith("으시") and len(ending) > 2 and "\u11a8" <= stem[-1] <= "\u11c2" and not stem.endswith("ᆯ"):
        # Apply the stem alternation before attaching an ending to 으시.
        # 돕+으시+ㄴ다고 → 도우시+ㄴ다고 → 도우신다고.
        for honorific in _predicate_surfaces(head, "으시"):
            yield from _predicate_surfaces(honorific, ending[2:])
        return
    if ending.startswith(("ㄴ다", "는다")):
        # The present declarative in a report takes 는 after a consonant
        # (먹는다고), unlike the attributive 은 (먹은). ㄹ drops in 산다고.
        bare = stem.removesuffix("ᆯ")
        morpheme = "는" if "\u11a8" <= bare[-1] <= "\u11c2" else "ᆫ"
        yield unicodedata.normalize("NFC", bare + morpheme) + ending[1:]
        return
    if ending == "ㅁ":
        # In short notes the nominal ending closes the last syllable
        # (빌리+ㅁ → 빌림). An existing ㄹ combines with ㅁ instead of dropping.
        if stem.endswith("ᆯ"):
            yield unicodedata.normalize("NFC", stem[:-1] + "ᆱ")
        elif not "\u11a8" <= stem[-1] <= "\u11c2":
            yield unicodedata.normalize("NFC", stem + "ᆷ")
        return
    suffix = unicodedata.normalize("NFD", ending)
    if _expands_before_vowel(head):
        # An analyzer may use either ㄴ or 은 after a consonant. Keep the
        # rest of the ending, including the ㅆ of a contracted past form.
        if ending.startswith(("ㄴ", "ㄹ")):
            suffix = "으" + _CODAS[ending[0]] + ending[1:]
        if suffix.startswith(("으", "아", "어")):
            if head in _S_IRREGULAR:
                # 짓+어 → 지어, 낫+아 → 나아. Preserve the two vowels.
                if suffix[1] == "ᅳ" or suffix[1] == ("ᅡ" if head == "낫" else "ᅥ"):
                    yield unicodedata.normalize("NFC", stem[:-1] + suffix)
            else:
                # 돕+아 → 도와, 무겁+어 → 무거워, 무겁+은 → 무거운.
                vowel = "ᅡ" if head in {"곱", "돕"} else "ᅥ"
                if suffix[1] in {"ᅳ", vowel}:
                    medial = {"ᅳ": "ᅮ", "ᅡ": "ᅪ", "ᅥ": "ᅯ"}[suffix[1]]
                    yield unicodedata.normalize("NFC", stem[:-1] + "ᄋ" + medial + suffix[2:])
            return
    if head in {"푸르", "이르"} and suffix.startswith("어"):
        # 푸르+어 → 푸르러, 이르+어 (reach) → 이르러. The homonyms
        # meaning 'tell' or 'be early' also license 일러 below.
        yield unicodedata.normalize("NFC", stem + "ᄅ" + suffix[1:])
        if head == "푸르":
            return
    if head in _REU_IRREGULAR and suffix.startswith(("아", "어")):
        # The preceding syllable gains ㄹ, and 르 loses ㅡ.
        # 고르+아 → 골라, 부르+었 → 불렀.
        if suffix[1] == ("ᅡ" if stem[-3] in {"ᅡ", "ᅩ"} else "ᅥ"):
            yield unicodedata.normalize("NFC", stem[:-2] + "ᆯᄅ" + suffix[1:])
        return
    coda = _CODAS.get(ending[0])
    if coda:
        if head in _H_IRREGULAR and ending[0] in {"ㄴ", "ㄹ"}:
            yield unicodedata.normalize("NFC", stem[:-1] + coda) + ending[1:]
            return
        # Some Korean UD models use ㄹ for both 만날 (만나+ㄹ) and 먹을 (먹+ㄹ).
        stem = stem.removesuffix("ᆯ")
        if "\u11a8" <= stem[-1] <= "\u11c2":
            if ending.startswith(("ㄴ", "ㄹ")):
                yield head + ("은" if ending[0] == "ㄴ" else "을") + ending[1:]
            return
        yield unicodedata.normalize("NFC", stem + coda) + ending[1:]
        return

    if head == "푸" and suffix.startswith("어"):
        # Only 푸다 drops ㅜ before 어 (푸+었어요 → 펐어요).
        # Other ㅜ stems can keep the vowel or contract it with 어 to ㅝ.
        yield unicodedata.normalize("NFC", stem[:-1] + suffix[1:])
        return
    if stem.endswith("ᅳ") and suffix.startswith(("아", "어")):
        if head.endswith("르") and not head.endswith(("따르", "치르", "들르")):
            return
        # In a compound ending in 쓰다 the final verb still selects 어,
        # e.g. 받아써요. A simple ㅡ stem looks back one vowel (바빠요).
        prior = next((c for c in reversed(stem[:-2]) if "ᅡ" <= c <= "ᅵ"), "")
        bright = prior in {"ᅡ", "ᅩ"} and not head.endswith("쓰")
        if suffix[1] == ("ᅡ" if bright else "ᅥ"):
            yield unicodedata.normalize("NFC", stem[:-1] + suffix[1:])
        return
    if head in _H_IRREGULAR and suffix.startswith(("아", "어")):
        # 파랗+아 → 파래, 그렇+어 → 그래, 하얗+아 → 하얘.
        contracted = "ᅤ" if stem[-2] == "ᅣ" else "ᅢ"
        yield unicodedata.normalize("NFC", stem[:-2] + contracted + suffix[2:])
        return
    yield head + ending
    if len(suffix) < 2 or suffix[0] != "ᄋ":
        return
    if head.endswith("놓") and suffix.startswith("아"):
        yield head[:-1] + unicodedata.normalize("NFC", "놔" + suffix[2:])
    vowel = _VOWELS.get((stem[-1], suffix[1]))
    if head.endswith("하") and suffix[1] in {"ᅧ", "ᅥ"}:
        vowel = "ᅢ"
    if vowel:
        yield unicodedata.normalize("NFC", stem[:-1] + vowel + suffix[2:])


@dataclass(frozen=True)
class KoreanDerivation:
    base: str
    suffix: str
    pos: str

    @property
    def citation(self) -> str:
        return self.base + self.suffix


# These are candidate boundaries, not a test that the syllable is a
# suffix. Only a matching formation rule can license a decomposition.
NOUN_SUFFIXES = frozenset("가 감 객 관 기 력 료 률 물 문 비 사 생 소 실 심 용 원 율 자 장 점 제 품 학 형 회".split())


def nominal_boundary(token: AnalysisToken) -> KoreanDerivation | None:
    """Locate the last syllable of a common noun before case or a copula.

    The tagger can keep 회계사 together or show a derivational XSN.
    Do not strip the final written syllable: in 회사에 the 에 is case,
    and in 회계사에게 the 게 is part of the recipient marker.
    """
    parts = token.morphemes
    if not parts or parts[0].tag != "NNG":
        return None
    root = parts[0].form
    if len(parts) > 1 and parts[1].tag == "XSN" and parts[1].form in NOUN_SUFFIXES:
        root += parts[1].form
    if len(root) < 3 or root[-1] not in NOUN_SUFFIXES or not token.text.startswith(root):
        return None
    if root[-1] in {"율", "률"} and "가" <= root[-2] <= "힣":
        # 比率 is 비율. Use 율 after a vowel or ㄴ, 률 after other
        # codas. A pattern for a rate cannot justify a misspelling.
        coda = (ord(root[-2]) - ord("가")) % 28
        if (root[-1] == "율") != (coda in {0, 4}):
            return None
    return KoreanDerivation(root[:-1], root[-1], "noun")


def korean_derivation(token: AnalysisToken) -> KoreanDerivation | None:
    """Recognize a nominal base plus a productive suffix, never a string prefix."""
    parts = token.morphemes
    if not parts:
        # KAIST segmented predicates provide a weaker, independently
        # checkable fallback when the optional morpheme layer is absent.
        tags = (token.tag or "").lower().split("+")
        pieces = (token.lemma or "").split("+")
        if (len(tags) != len(pieces) or len(tags) < 3 or not all(pieces) or tags[0] not in {"ncpa", "ncps", "ncn"}
                or not all(t.startswith("e") for t in tags[2:])):
            return None
        base, stem, *endings = pieces
        if (tags[1], stem) not in {("xsv", "하"), ("xsv", "되"), ("xsm", "하")}:
            return None
        if not token.text.startswith(base) or token.text not in _predicate_surfaces(base + stem, "".join(endings)):
            return None
        return KoreanDerivation(base, stem + "다", "adjective" if tags[1] == "xsm" else "verb")
    if len(parts) < 2 or parts[0].tag != "NNG":
        return None
    # A derived predicate can be nominalized and take a particle.
    # The topic in 운전하기는 does not undo the derivation of 운전하다.
    tail = parts[2:]
    first_postposition = next((i for i, p in enumerate(tail) if not p.tag.startswith("E")), len(tail))
    if first_postposition != len(tail) and not (
        first_postposition and (
            tail[first_postposition - 1].tag in {"ETN", "EC"}
            # A polite particle can follow a sentence ending. Kiwi
            # splits 말씀드리려고요 as 말씀 + 드리 + 려고/EF + 요/JX.
            or (tail[first_postposition - 1].tag == "EF"
                and first_postposition == len(tail) - 1
                and (tail[-1].tag, tail[-1].form) == ("JX", "요"))
        )
        and all(p.tag.startswith("J") for p in tail[first_postposition:])
    ):
        return None
    base, suffix = parts[:2]
    if token.text[:base.end] != base.form or suffix.start != base.end or suffix.end == suffix.start:
        return None
    tag = suffix.tag.split("-")[0]
    # Kiwi also analyzes 말씀드리다 as 말씀/NNG + 드리/VV.
    # In 말씀을 드리다 and 설명해 드리다 there is no suffix.
    if (suffix.form == "드리" and tag in {"XSV", "VV"} and tail
            and base.form in {
                "말씀", "인사", "연락", "부탁", "감사", "축하", "보고", "문의", "설명", "안내", "사과",
                "약속", "소개", "전화", "위로", "답변", "조언", "양해", "기도", "경례", "추천",
            }):
        return KoreanDerivation(base.form, "드리다", "verb")
    if (tag, suffix.form) not in {("XSV", "하"), ("XSV", "되"), ("XSA", "하")}:
        return None
    return KoreanDerivation(base.form, suffix.form + "다", "adjective" if tag == "XSA" else "verb")


_SIMPLE_CLASSES = {
    "NNG": frozenset({"noun", "classifier"}), "NNP": frozenset({"proper_noun", "noun"}),
    "NP": frozenset({"pronoun"}), "NR": frozenset({"numeral"}),
    "MAG": frozenset({"adverb"}), "MM": frozenset({"determiner"}),
    "MAJ": frozenset({"conjunction"}), "IC": frozenset({"interjection"}),
}
# The curriculum can teach the inflected pronoun itself. Check the case
# as well as the spelling: 제 가방 and 제가 have different heads.
_PRONOUN_FORMS = {
    "내": ("나", "의", "JKG"), "제": ("저", "의", "JKG"), "네": ("너", "의", "JKG"),
    "네가": ("너", "가", "JKS"),
}
_SUBJECT_CONTRACTIONS = {"저": "제", "나": "내", "너": "네", "누구": "누"}


def joined_help(token: AnalysisToken) -> AnalysisToken:
    """Keep 도와드릴게요 parallel to 도와 드릴게요 for both Kiwi analyses."""
    parts = token.morphemes
    if (len(parts) < 2 or parts[0].form != "도와드리" or parts[0].tag != "VV"
            or not token.text.startswith("도와드") or parts[0].start != 0 or parts[0].end != 4):
        return token
    # Do not split other verbs ending in 드리다 (두드리다, 건드리다).
    expanded = (
        Morpheme("돕", "VV-I", 0, 1), Morpheme("어", "EC", 1, 2),
        Morpheme("드리", "VX", 2, 4), *parts[1:],
    )
    alternative = token.model_copy(update={"morphemes": expanded})
    return alternative if _aligned_inflection(alternative, "돕", "verb") else token


def contracted_dative(token: AnalysisToken) -> str | None:
    """Recover the pronoun syllable shared with 에게 in 내게, 네게, 제게."""
    parts = token.morphemes
    if (len(parts) < 2 or parts[0].tag != "NP" or parts[0].form not in {"저", "나", "너"}
            or (parts[1].tag, parts[1].form) != ("JKB", "에게")):
        return None
    initial = _SUBJECT_CONTRACTIONS[parts[0].form]
    rest = parts[2:]
    if any(p.tag != "JX" for p in rest):
        return None
    # A following topic marker may also share a syllable, as in 제겐.
    spelled = unicodedata.normalize("NFC", initial + "게" + "".join(p.form for p in rest))
    return initial if token.text == spelled else None


def _spoken_thing(token: AnalysisToken) -> str | None:
    """Recover 거/이거/그거/저거 under case, with independent particle evidence.

    A colloquial 거 and a bound 것 can share the same aligned reading in
    게, 건 and 걸. Neither the crab 게 nor the standalone 걸다 has one.
    """
    parts = token.morphemes
    surface = token.text
    if (len(parts) >= 3 and parts[-1].form == "요" and parts[-1].tag in {"EF", "JX"}
            and (parts[-1].start, parts[-1].end) == (len(surface) - 1, len(surface))
            and surface.endswith("요")):
        # In 이건요? the pronoun and the topic share 건. Politeness
        # is independently recoverable and outside the lexical span.
        surface, parts = surface[:-1], parts[:-1]
    if len(parts) == 2:
        base, case = parts
        if base.tag == "NNB" and base.form in {"거", "것"}:
            prefix = ""
        elif base.tag == "NP" and base.form in {"이거", "그거", "저거", "이것", "그것", "저것"}:
            prefix = base.form[0]
        else:
            return None
    elif (len(parts) == 3 and parts[0].tag == "MM" and parts[0].form in {"이", "그", "저"}
          and parts[1].tag == "NNB" and parts[1].form in {"것", "거"}):
        prefix, case = parts[0].form, parts[2]
    else:
        return None
    if (case.form, case.tag, surface.removeprefix(prefix)) in {
        ("ᆫ", "JX", "건"), ("ᆯ", "JKO", "걸"), ("이", "JKS", "게"),
        ("이", "JKC", "게"), ("으로", "JKB", "걸로"), ("ᆯ로", "JKB", "걸로"),
    } and surface.startswith(prefix):
        return prefix + "거"
    return None


def _pronoun_surface(token: AnalysisToken, citation: str) -> str | None:
    """Reconstruct the pronoun part, including a case consonant in its syllable."""
    if token.morphemes and token.morphemes[0].form == citation and (base := contracted_dative(token)):
        return base
    if citation.endswith("거") and _spoken_thing(token) == citation:
        return token.text.removesuffix("요").removesuffix("로")
    if len(token.morphemes) >= 3 and citation in {"누구", "뭐", "어디", "거", "나", "저", "너"}:
        # 누군지, 뭔가요, 뭘까요, 건가요. The copula and the initial
        # consonant share the last syllable with the nominal. Contrast
        # the object particle in 뭘 먹어요? and the verb in 걸어요.
        root, copula, ending = token.morphemes[:3]
        if ((root.form, root.tag, root.start) == (citation, "NNB" if citation == "거" else "NP", 0)
                and (copula.form, copula.tag) == ("이", "VCP")
                and ending.tag in {"EC", "EF", "ETM"} and ending.form.startswith(("ᆫ", "ᆯ", "ᆸ"))):
            contracted = unicodedata.normalize("NFC", citation + ending.form[0])
            if token.text.startswith(contracted):
                return contracted
    if len(token.morphemes) != 2:
        return None
    pronoun, case = token.morphemes
    if pronoun.tag != "NP" or pronoun.form != citation or pronoun.start != 0:
        return None
    if case.form == "가" and case.tag in {"JKS", "JKC"}:
        base = _SUBJECT_CONTRACTIONS.get(citation)
        if base and token.text == base + "가":
            return base
    if citation == "뭐" and case.tag == "JKB" and case.form in {"ᆯ로", "으로"} and token.text == "뭘로":
        return "뭘"
    if (case.form, case.tag) in {("ᆯ", "JKO"), ("ᆫ", "JX")} and citation in {"나", "너", "저", "뭐", "우리", "누구"}:
        if unicodedata.normalize("NFC", citation + case.form) == token.text:
            return token.text
    return None


def _derived_quality(parts: tuple[Morpheme, ...]) -> tuple[str, int] | None:
    """A productive suffix may also be part of an established adjective."""
    base = int(parts[0].tag == "XPN")
    if len(parts) <= base + 2 or parts[base].tag not in {"NNG", "XR"}:
        return None
    suffix = parts[base + 1]
    if (suffix.tag.split("-")[0] == "XSA" and suffix.form in {"롭", "스럽"}
            or suffix.tag in {"VV", "VA"} and suffix.form in {"있", "없"}):
        return "".join(p.form for p in parts[:base + 2]), base + 2
    return None


def _morpheme_head(token: AnalysisToken) -> tuple[str, frozenset[str]] | None:
    """Read the lexical part of an aligned eojeol, preserving lexicalized predicates."""
    root, *rest = token.morphemes
    tag = root.tag.split("-")[0]
    if quality := _derived_quality(token.morphemes):
        head, _ = quality
        return head + "다", frozenset({"adjective"})
    if spoken := _spoken_thing(token):
        return spoken, frozenset({"noun" if spoken == "거" else "pronoun"})
    if (tag == "NP" and len(rest) == 1
            and _PRONOUN_FORMS.get(token.text) == (root.form, rest[0].form, rest[0].tag)):
        # The surface 네 alone expresses possession, while the subject
        # form 네가 includes the case marker. Keep the diagnostic syllable.
        return token.text, _SIMPLE_CLASSES["NP"]
    if tag == "MM" and (token.tag or "").lower().endswith("+etm") and token.pos in {"VERB", "ADJ"}:
        # When a determiner and an inflected predicate coincide (다른),
        # keep an independently segmented predicate that reconstructs exactly.
        predicate = _reconstructed_head(token)
        if predicate and predicate[1] == _PREDICATE_POS:
            return predicate
    if tag in _SIMPLE_CLASSES:
        # A nominal before a copula can serve as the citation even when the
        # copula has no separate surface syllable, as in 의사예요.
        if rest and rest[0].tag == "VCP" and all(m.tag.startswith("E") for m in rest[1:]):
            rest = []
        if all(m.tag.startswith("J") for m in rest) and (token.text.startswith(root.form) or tag == "NP"):
            return root.form, _SIMPLE_CLASSES[tag]
    if tag in {"VV", "VA"} and (
        all(p.tag.startswith("E") for p in rest) or _stacked_predicate(rest)
    ):
        # 있다 can also be a verb in the tagger and an adjective in a library.
        allowed = _PREDICATE_POS if root.form in {"있", "없"} else frozenset({"verb" if tag == "VV" else "adjective"})
        return root.form + "다", allowed
    if tag == "XR" and rest and rest[0].tag.startswith(("XSA", "XSV")) and (
        all(p.tag.startswith("E") for p in rest[1:]) or _stacked_predicate(rest[1:])
    ):
        return root.form + rest[0].form + "다", frozenset({"adjective" if rest[0].tag == "XSA" else "verb"})
    return None


def korean_lexical_head(token: AnalysisToken) -> tuple[str, frozenset[str]] | None:
    """Prefer aligned morphology when proposing lexical candidates for a passage."""
    token = joined_help(token)
    derived = korean_derivation(token)
    if derived is not None:
        return derived.citation, frozenset({derived.pos})
    if token.morphemes:
        reading = _morpheme_head(token)
        if reading:
            return reading
    return _reconstructed_head(token)


def korean_lexical_choices(
    token: AnalysisToken, head: tuple[str, frozenset[str]],
) -> Iterator[tuple[str, frozenset[str]]]:
    """Try a dictionary category variant only after an empty primary lookup."""
    yield head
    if not token.morphemes:
        return
    citation, _ = head
    root, *rest = token.morphemes
    tag = root.tag.split("-")[0]
    if tag == "NP" and citation != root.form and token.text in _PRONOUN_FORMS:
        # A library that does not list the contraction can still teach 너.
        yield root.form, _SIMPLE_CLASSES["NP"]
    elif tag in {"VA", "VV"} and citation == root.form + "다":
        # Some descriptive predicates are verbs in the learner dictionary.
        # Require a second analysis that reconstructs the very same word.
        if _reconstructed_head(token) == (citation, _PREDICATE_POS):
            yield citation, _PREDICATE_POS
    elif citation == root.form and token.text.startswith(citation):
        if tag == "NNG":
            yield citation, frozenset({"proper_noun"})
            # Temporal nouns such as 오늘(은) and 이번(에) can be listed as
            # adverbs or determiners. Keep subjects and objects nominal.
            if all(p.tag == "JX" or (p.tag == "JKB" and p.form == "에") for p in rest):
                yield citation, frozenset({"adverb", "determiner"})
        elif tag in {"NP", "NR"} and all(p.tag.startswith("J") for p in rest):
            yield citation, frozenset({"noun"})
        elif not rest:
            if tag == "MM":
                yield citation, frozenset({"numeral"})
            elif tag == "MAJ" or (tag == "IC" and token.pos == "ADV"):
                yield citation, frozenset({"adverb"})
            elif tag == "MAG" and token.pos == "NOUN":
                yield citation, frozenset({"noun"})


def _reconstructed_head(token: AnalysisToken) -> tuple[str, frozenset[str]] | None:
    """Validate a segmented lemma by reconstructing the observed form.

    An attached particle or ending can determine the POS of the entire token
    (학교+에 is often ADV). The caller still has to find the exact citation and
    a compatible lexical POS in its inventory. Never guess an unmarked boundary.
    """
    parts = (token.lemma or "").split("+")
    if len(parts) < 2 or not all(parts):
        return None
    head, *rest = parts
    exact = "".join(parts) == token.text
    if rest == ["이", "다"] and exact:
        return head, _NOMINAL_POS
    if rest in (["이", "에요"], ["예", "요"], ["이에요"], ["예요"]) and "가" <= head[-1] <= "힣":
        ending = "이에요" if (ord(head[-1]) - ord("가")) % 28 else "예요"
        return (head, _NOMINAL_POS) if head + ending == token.text else None
    if token.pos in {"VERB", "ADJ", "AUX", "SCONJ", "CCONJ"}:
        # Keep the nominal parse intact if the predicate analysis fails.
        prefix = 2 if len(rest) > 1 and rest[0] in {"하", "있", "없"} else 1
        stem = "".join(parts[:prefix])
        endings = parts[prefix:]
        if len(rest) > 1 and rest[0] in {"해", "했"}:
            # Some analyzers leave 하+여 contracted in noun + 하다 predicates.
            stem = head + "하"
            endings = ["여" if rest[0] == "해" else "였", *rest[1:]]
        valid_endings = (
            all(part in _ENDINGS for part in endings)
            or endings == ["ㅁ"]
            or (stem == "아니" and endings == ["에", "요"])
        )
        if valid_endings and token.text in _predicate_surfaces(stem, "".join(endings)):
            if stem == "이르" and token.text.startswith(("이르러", "이르렀")):
                return "이르다", frozenset({"verb"})
            return stem + "다", _PREDICATE_POS
    if not exact:
        return None
    if rest[-1] == "다":
        # Keep compound citations such as 돌아+가+다 after checking past forms.
        return token.text, _PREDICATE_POS
    # Keep the entire noun before the first particle. Never infer 배 inside
    # 배추+를. The particle 에서 can also be segmented as 에+서.
    if rest == ["이", "를"]:
        # The 이 in 고양+이+를 belongs to the noun, before the object marker.
        return head + "이", _NOMINAL_POS
    if rest[:2] == ["에", "서"]:
        rest[:2] = ["에서"]
    if all(part in _PARTICLES for part in rest):
        return head, _NOMINAL_POS
    if len(parts) > 2 and parts[-1] in _PARTICLES and not any(part in _PARTICLES for part in parts[1:-1]):
        return "".join(parts[:-1]), _NOMINAL_POS
    return None


_FINAL_JAMO = str.maketrans("ᆫᆯᆷᆸ", "ㄴㄹㅁㅂ")


def _vowel_ending(stem: str, ending: str) -> str:
    """Restore the allomorph hidden by Kiwi's common 어/었 spelling."""
    if not ending.startswith(("어", "었")):
        return ending
    if stem.endswith("하"):
        return ("여" if ending[0] == "어" else "였") + ending[1:]
    # In ㅡ and 르 stems, look through that vowel. Most ㅂ irregulars
    # take 워 (무거워), even after a bright vowel (가까워).
    if stem in _B_IRREGULAR or stem.endswith("스럽"):
        bright = stem in {"곱", "돕"}
    else:
        decomposed = unicodedata.normalize("NFD", stem)
        vowels = [c for c in decomposed if "ᅡ" <= c <= "ᅵ"]
        if decomposed.endswith("ᅳ"):
            vowels.pop()
        bright = bool(vowels and vowels[-1] in {"ᅡ", "ᅣ", "ᅩ"} and not stem.endswith("쓰"))
    return ("아" if ending[0] == "어" else "았") + ending[1:] if bright else ending


def _stacked_predicate(parts: list[Morpheme]) -> bool:
    """An auxiliary following an overt connective, or focus on a connective."""
    return any(
        a.tag == "EC" and (
            (a.form in {"어", "아", "여", "어다", "아다"} and b.tag == "VX")
            or (a.form == "지" and b.tag == "JX" and b.form in {"는", "ᆫ", "도", "만"})
            or (a.form in {"는데", "ᆫ데", "은데"} and b.tag == "JX" and b.form == "도")
            or (a.form in {"고", "다가", "었다가", "게"} and b.tag == "JX" and b.form == "도")
            or (a.form == "고" and b.tag == "JX" and b.form in {"만", "는"})
            or (a.form == "고서" and b.tag == "JX" and b.form == "야")
            or (a.form == "게" and b.tag == "JX" and b.form == "까지")
            or (a.form in {"아야", "어야", "여야"} and b.tag == "JX" and b.form == "만")
            or (a.form in {"아서", "어서", "여서"} and b.tag == "JX" and b.form in {"는", "도", "야"})
            or (a.form in {"ᆸ니다", "습니다"} and b.tag == "JX" and b.form == "만")
            or (a.form in {"다고", "라고", "으라고", "ᆫ다고", "는다고", "자고", "냐고", "느냐고", "으냐고"}
                and b.tag == "JX" and b.form in {"만", "도", "는"})
        )
        for a, b in zip(parts, parts[1:])
    )


def _aligned_inflection(token: AnalysisToken, stem: str, pos: str) -> bool:
    """Check a complete, segmented predicate when the UD lemma is opaque.

    Alignment alone cannot validate a word form. Check the stem, its category,
    the ending sequence and the spelling produced by combining them.
    """
    parts = token.morphemes
    if not parts or not complete_reading(parts, len(token.text)):
        return False
    # KAIST can keep the punctuation of a question inside a quotation
    # attached to the predicate. Require the exact, disjoint SF span.
    if len(parts) >= 3 and parts[-2].tag == "EF" and parts[-1].tag == "SF":
        last = parts[-1]
        if (parts[-2].end != last.start or token.text[last.start:] != last.form
                or not last.form or set(last.form) - set(".!?。！？")):
            return False
        token = token.model_copy(update={
            "text": token.text[:last.start], "end": token.start + last.start, "morphemes": parts[:-1],
        })
        parts = token.morphemes
    root, *rest = parts
    tag = root.tag.split("-")[0]
    head = root.form
    if tag == "MAG" and head == "잘" and rest and rest[0].tag == "MAG" and rest[0].form == "못":
        head += rest.pop(0).form
    if (len(rest) >= 3 and tag in {"VV", "VA"} and pos == "verb"
            and rest[0].tag == "EC" and rest[0].form in {"어", "아", "여", "어다", "아다"}
            and rest[1].tag.split("-")[0] in {"VV", "VX"} and rest[0].end == rest[1].start
            and stem == token.text[:rest[1].start] + rest[1].form):
        # A lexical verb such as 돌려받다 can be segmented 돌리+어+받.
        # Prove the contraction of the first verb as well as the complete
        # inflection of the second. Mere adjacency supplies no evidence.
        link, second = rest[:2]
        return (
            _matches_tail(token.text[:second.start], root.form, root.tag, [link])
            and _matches_tail(token.text[second.start:], second.form, second.tag, rest[2:], second.start)
        )
    if quality := _derived_quality(parts):
        head, count = quality
        tag, rest = "VA", list(parts[count:])
    elif tag in {"NNG", "NNB", "XR", "MAG"} and rest and rest[0].tag in {"XSA", "XSV", "VV", "VA"}:
        suffix = rest.pop(0)
        head += suffix.form
        tag = "VA" if suffix.tag in {"XSA", "VA"} else "VV"
    if tag not in {"VA", "VV", "VX", "VCN"} or head != stem or not rest:
        return False
    if stem not in {"있", "없"} and pos != ("adjective" if tag in {"VA", "VCN"} else "verb"):
        return False
    return _matches_tail(token.text, stem, root.tag, rest)


def _matches_tail(text: str, stem: str, tag: str, rest: list[Morpheme], offset: int = 0) -> bool:
    # In 연다니요? polite 요 follows a report with silent 하.
    # Validate the contraction itself as well as the final particle.
    if (len(rest) >= 4 and (rest[-1].form, rest[-1].tag) == ("요", "JX")
            and rest[-2].tag == "EC" and rest[-2].form in {"니", "더니", "는데", "며"}
            and rest[-3].form == "하" and rest[-3].start == rest[-3].end
            and rest[-4].tag == "EC" and rest[-1].start == rest[-2].end
            and rest[-1].end == len(text) + offset and text.endswith("요")):
        return _matches_tail(text[:-1], stem, tag, rest[:-1], offset)
    if len(rest) >= 3 and rest[-3].tag == "EC" and rest[-2].form == "하":
        # Omitted 고 하 has a zero-width verb in Kiwi. Reconstruct
        # the entire contracted ending, including tense on the first verb.
        link, verb, last = rest[-3:]
        short = None
        if verb.start == verb.end:
            if verb.tag in {"VV", "VX"} and last.tag == "EF" and last.form in {"어", "어요", "여", "여요"}:
                reported = {"ᆫ다고": "ㄴ대", "는다고": "는대", "다고": "대", "자고": "재", "라고": "래", "으라고": "으래"}
                if link.form in reported:
                    short = reported[link.form] + ("요" if last.form.endswith("요") else "")
            if (verb.tag in {"VV", "VX"} and link.form in {"다고", "ᆫ다고", "는다고", "라고"}
                    and last.tag == "EC" and last.form in {"니", "더니", "는데", "며"}):
                short = link.form[:-1] + last.form
            if verb.tag == "VX" and link.form in {"려고", "으려고"} and last.tag == "EC":
                suffix = {"다가": "다가", "다": "다", "어야": "야", "는데": "는데"}.get(last.form)
                if suffix:
                    short = link.form[:-1] + suffix
        if short:
            return _matches_tail(text, stem, tag, [*rest[:-3], Morpheme(short, last.tag, link.start, last.end)], offset)
    if (len(rest) >= 3 and rest[-3].tag == "EC" and rest[-3].form in {"어야", "아야", "여야"}
            and rest[-2].tag == "EP" and rest[-2].form == "겠" and rest[-1].tag == "EF"):
        # 알아봐야겠어요. The necessitative connective precedes 겠.
        link, modal, last = rest[-3:]
        return _matches_tail(text, stem, tag, [
            *rest[:-3], Morpheme(link.form + modal.form + last.form, "EF", link.start, last.end),
        ], offset)
    copula_at = next((i for i, p in enumerate(rest) if p.tag == "VCP" and p.form == "이"), None)
    if (copula_at and copula_at + 1 < len(rest)
            and (rest[copula_at - 1].tag == "ETN"
                 or rest[copula_at - 1].tag == "EC" and rest[copula_at - 1].form in {"어서", "아서", "여서"})):
        # The two verbs in 추워서인지 each have their own contraction.
        copula = rest[copula_at]
        boundary = copula.start - offset
        return (
            _matches_tail(text[:boundary], stem, tag, rest[:copula_at], offset)
            and _matches_tail(text[boundary:], "이", "VCP", rest[copula_at + 1:], copula.start)
        )
    # In 좋아졌어요 each predicate has its own contraction: 좋+아 and
    # 지+었+어요. Prove the spelling on both sides of an auxiliary boundary.
    # In particular, a literal prefix such as 좋 does not suffice.
    for i, aux in enumerate(rest):
        if aux.tag != "VX":
            continue
        if (not i or i + 1 >= len(rest) or rest[i - 1].end != aux.start
                or not _stacked_predicate(rest[i - 1:i + 1])):
            return False
        split = aux.start - offset
        return (
            _matches_tail(text[:split], stem, tag, rest[:i], offset)
            and _matches_tail(text[split:], aux.form, aux.tag, rest[i + 1:], aux.start)
        )
    # A nominalization such as 찾기 takes case, and 기로 can in turn
    # select a decision verb. Validate the case as a separate surface
    # sequence. A lexical noun ending in 기 is not an ETN.
    tail = rest
    if any(p.tag == "ETN" for p in rest):
        i = next(i for i, p in enumerate(rest) if p.tag == "ETN")
        if any(not (p.tag.startswith("J") or (p is rest[-1] and p.tag == "EF" and p.form == "요"))
               or text[p.start - offset:p.end - offset] != p.form for p in rest[i + 1:]):
            return False
        tail = rest[:i + 1]
    elif rest[-1].tag == "JX" and rest[-1].form == "요":
        tail = rest[:-1]
    elif len(rest) > 1 and rest[-1].tag in {"JX", "JKO", "JKB"} and (
        _stacked_predicate(rest[-2:]) or (
            rest[-2].tag in {"EF", "EC"} and rest[-2].form.translate(_FINAL_JAMO) in {"ㄹ지", "을지", "는지", "은지", "ㄴ지"}
                 and rest[-1].form in {"는", "만", "도", "를", "에"}
        )
    ):
        tail = rest[:-1]
    if not tail or any(p.tag != "EP" for p in tail[:-1]) or tail[-1].tag not in {"EF", "EC", "ETM", "ETN"}:
        return False
    # The last two blocks in 계세요 encode the polite contraction of
    # 시 + 어요. A stem merely containing ㅅ cannot make that substitution.
    ending = "".join(p.form for p in tail).translate(_FINAL_JAMO)
    extra = "".join(p.form for p in rest[len(tail):])
    if extra == "ᆫ" and ending == "지":
        ending, extra = "진", ""
    if ending == "어요" and not extra and stem.endswith("시") and text == stem[:-1] + "세요":
        return True
    ending = _vowel_ending(stem, ending)
    # 걷다 (walk) and 묻다 (ask) alternate ㄷ and ㄹ. Their regular
    # homographs keep ㄷ. Require the analyzed irregular reading and
    # preserve the intervening 으 in 걸을 and 물으면.
    if tag == "VV-I" and unicodedata.normalize("NFD", stem).endswith("ᆮ"):
        if ending.startswith(("ㄹ", "ㄴ")) and not ending.startswith("ㄴ다"):
            ending = ("을" if ending.startswith("ㄹ") else "은") + ending[1:]
        if unicodedata.normalize("NFD", ending).startswith("ᄋ"):
            changed = unicodedata.normalize("NFC", unicodedata.normalize("NFD", stem)[:-1] + "ᆯ")
            if ending.startswith("으시") and len(ending) > 2:
                return any(text == form + extra for form in _predicate_surfaces(changed + "으시", ending[2:]))
            return text == changed + ending + extra
    return any(text == form + extra for form in _predicate_surfaces(stem, ending))


def _segmented_stem(lemma: str, stem: str) -> bool:
    """Compare a proposed compound stem with a decomposed KAIST lemma."""
    pieces = lemma.split("+")
    if len(pieces) >= 3 and "".join(pieces[:2]) == stem:
        return True
    # KAIST can segment 쓰러져 as 쓰+러+지+어. Keep 러 inside
    # the lexical stem only if it agrees with the aligned predicate.
    # The caller still reconstructs the contraction and all endings.
    if len(pieces) >= 4 and pieces[1:3] == ["러", "지"] and "".join(pieces[:3]) == stem:
        return True
    # 들어가+어 and 들+어+가+아. Compare the shared citation
    # before consulting the spelling of the final inflection.
    if len(pieces) < 4 or pieces[1] not in {"아", "어", "여", "아다", "어다"}:
        return False
    return any(first + pieces[2] == stem for first in _predicate_surfaces(pieces[0], pieces[1]))


def korean_inflection(token: AnalysisToken, citation: str, pos: str | None) -> bool:
    """A predicate or a pronoun can span a fused form, e.g. 있어요 or 뭘."""
    if number_evidence(token, citation, pos, token.start, token.end):
        return True
    if pos == "pronoun" or (pos == "noun" and citation == "거"):
        return _pronoun_surface(token, citation) == token.text
    if pos not in _PREDICATE_POS:
        return False
    if joined_help(token) is not token:
        return citation == "돕다" and pos == "verb"
    # KAIST sometimes treats the first syllable of a 르 contraction as
    # a different stem (길+러+요 for 기르+어요, 골+라 for 고르+아).
    # Only override that particular split with a complete, independently
    # reconstructed 르 reading. 가르+어 and arbitrary ㄹ stems cannot
    # license this. Keep the pronominal and nominal checks above.
    if len(token.morphemes) > 1 and (token.lemma or "").replace("+", "") == token.text:
        root, suffix = token.morphemes[:2]
        first = token.lemma.split("+", 1)[0]
        if (root.form in _REU_IRREGULAR and root.tag.split("-")[0] in {"VV", "VA"}
                and suffix.tag in {"EC", "EF", "EP"} and suffix.form.startswith(("어", "아", "었", "았"))
                and unicodedata.normalize("NFD", first) == unicodedata.normalize("NFD", root.form[:-1]) + "ᆯ"):
            category = "adjective" if root.tag.startswith("VA") else "verb"
            if _aligned_inflection(token, root.form, category):
                return citation == root.form + "다" and category == pos
    head = _reconstructed_head(token)
    if head is not None and head[0] == citation and pos in head[1]:
        return True
    if not citation.endswith("다"):
        return False
    stem = citation[:-1]
    if (stem in {"이렇", "그렇", "저렇"} and token.lemma == stem[:-1] + "러하+게"
            and token.text == stem + "게" and pos == "adjective" and len(token.morphemes) == 2
            and token.morphemes[0].form == stem and token.morphemes[0].tag.split("-")[0] == "VA"
            and token.morphemes[1].tag == "EC" and token.morphemes[1].form == "게"):
        # KAIST expands 저렇- to 저러하-. Require the contracted
        # spelling and aligned adjective to agree with the citation.
        return True
    # KAIST can return the surface in blocks (마셔+요 or +읽+었+어+요).
    # Splitting off 요 does not establish a new lexical stem 마셔-. Keep
    # contrary segmentations like 사+는 vs 살+는 authoritative.
    lemma = token.lemma or ""
    compact = lemma.replace("+", "")
    # 높+아+지+지 can name 높아지다 as a whole. A split KAIST
    # adjective head (높다) need not contradict that reading. Check
    # both analyses and reconstruct both halves, including the ending.
    if (pos == "verb" and len(token.morphemes) >= 4 and _segmented_stem(lemma, stem)
            and token.morphemes[0].tag.split("-")[0] == "VA"
            and (token.morphemes[2].form, token.morphemes[2].tag) == ("지", "VX")
            and len(lemma.split("+")) >= 4 and lemma.split("+")[2] == "지"):
        return _aligned_inflection(token, stem, pos)
    surface = compact == token.text
    # A surface ㅆ belongs to the past marker in e.g. 만났+어+요, not
    # a lexical 만났다. A spurious +이 before 요 is also common after
    # predicates. Require a complete alternative derivation in either case.
    prefinal = next((p for p in token.morphemes if p.tag == "EP"), None)
    first = lemma.split("+", 1)[0]
    opaque = (
        surface and (head is None or lemma == token.text[:-1] + "+요"
                     or (prefinal is not None and len(first) >= prefinal.end))
        or (lemma.endswith("+이+요") and compact[:-2] + "요" == token.text)
    )
    if token.morphemes and not (head and head[1] == _PREDICATE_POS and head[0] != citation):
        # A word like 가기로 may be tagged ADV or NOUN on the outside,
        # even when both analysers agree on the internal stem. Also
        # allow a segmentation of the surface (기다려+도 for 기다리+어도).
        # A competing predicate reading such as 사+는 remains decisive.
        opaque |= surface or compact.startswith(stem) and any(m.tag == "ETN" for m in token.morphemes)
        opaque |= head is None and _segmented_stem(lemma, stem)
    if head is not None and not opaque:
        return False
    if lemma and not opaque and lemma != citation and not lemma.startswith(stem + "+"):
        return False
    return _aligned_inflection(token, stem, pos)


def korean_stem_evidence(token: AnalysisToken, citation: str, pos: str | None, start: int, end: int) -> bool:
    """Check a nested stem, including a syllable shared with the ending.

    In [마셔]요 the surface stem occupies the two blocks of 마시- and
    the full token must still reconstruct from 마시+어+요. In [구워]요
    the alternation of 굽- spans the extra block shared with the ending.
    A shorter prefix or a string without a segmented analysis gives no proof.
    """
    if number_evidence(token, citation, pos, start, end):
        return True
    if pos == "pronoun" or (pos == "noun" and citation == "거"):
        return start == token.start and _pronoun_surface(token, citation) == token.text[:end - start]
    stem = citation.removesuffix("다")
    extended = _expands_before_vowel(stem) and not token.text.startswith(stem)
    return (
        start == token.start
        and end < token.end
        and citation.endswith("다")
        and end - start == len(stem) + int(extended)
        and korean_inflection(token, citation, pos)
    )
