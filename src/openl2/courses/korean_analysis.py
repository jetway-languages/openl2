"""Interpret Korean word-internal evidence for passages and authored text.

Retain the saved parse. Use overt Korean marking to interpret attachments and
expose aligned morphemes to form detectors. An author's selected reading in a
closed annotation is independent of contextual preferences between senses.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from itertools import pairwise
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from .dependency_patterns import DependencyMatch, RoleBinding, match_covered_edges
from .korean_morphology import Morpheme
from .korean_numbers import number_reading
from .korean_particles import daero_role, focus_role, particle_role, quotation_start, quoted_host, rado_role
from .korean_predicates import (
    alternative_question, evaluation_role, go_aspect, jul_role, modal_role, observation_after_ni, quality_change,
    question_role, reported_connective, result_link, short_link, short_report, verbal_ji,
)
from .korean_syntax import SU_FORMS, classifier, contracted_intention, interpret_attachments, is_bare_nominal, native_numeral
from .korean_word_forms import NOUN_SUFFIXES, joined_help, korean_derivation, nominal_boundary
from .linguistic_analysis import AnalysisToken, LinguisticAnalysis

if TYPE_CHECKING:
    from .construction_providers import ProviderGraph
    from .inventory_models import SkillConcept


class AmbiguousSkill(BaseModel):
    """Different uses of the same form that the context does not resolve."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: int
    end: int
    text: str
    candidate_refs: tuple[str, ...]


class WordEnding(BaseModel):
    """A word-final ending or particle, independently of its interpretation.

    Offsets cover the host word. A final consonant can share its syllable
    with a stem, so the normalized ending need not be a substring.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    start: int
    end: int
    form: str
    tag: str


_JAMO = str.maketrans("ᆫᆯᆷᆸ", "ㄴㄹㅁㅂ")
_PREDICATES = {"VV": "VERB", "VA": "ADJ", "VX": "AUX", "XSV": "VERB", "XSA": "ADJ", "VCP": "AUX", "VCN": "ADJ"}
_NOMINALS = {"NNG": "NOUN", "NNB": "NOUN", "NNP": "PROPN", "NP": "PRON", "NR": "NUM", "SN": "NUM"}
_REPORT_FORMS = {
    "Statement": {"-는대요/ㄴ대요/대요", "-대요?/이래요?"},
    "Nominal": {"-이래요/래요", "-대요?/이래요?"},
    "Order": {"-으래요/래요"}, "Proposal": {"-재요"}, "Question": {"-냬요"},
}
_CONNECTIVES = {"-으면/면": {"으면", "면"}, "-지만": {"지만"}, "-거나": {"거나"}, "-고": {"고"}}
_AUXILIARIES = {
    "-고 있다": {"고"}, "-지 않다": {"지"}, "-고 싶다": {"고"}, "-지 못하다": {"지"},
    "-게 하다": {"게"}, "-아/어 있다": {"아", "어"},
    "-아/어 두다": {"아", "어"}, "-아/어 놓다": {"아", "어"},
    "-아/어 주다": {"아", "어"}, "-아/어 드리다": {"아", "어"},
    "-아/어 보다": {"아", "어"}, "-아/어 보이다": {"아", "어"},
    "-아/어 오다": {"아", "어"}, "-아/어 가다": {"아", "어"},
    "-게 되다": {"게"}, "-지 말다": {"지"},
    "-으려고 하다/려고 하다": {"으려고", "려고"},
    "-아/어 가지고": {"아", "어", "여"}, "-아/어도 되다": {"아도", "어도", "여도"},
    "-아야/어야 되다": {"아야", "어야", "여야"},
}
_MODIFIERS = {
    "-을/ㄹ": {"ㄹ", "을"}, "-(으)ㄹ": {"ㄹ", "을"},
    "-은/ㄴ": {"ㄴ", "은"}, "-(으)ㄴ": {"ㄴ", "은"},
    "-는": {"는"}, "-던": {"던"},
}
_PARTICLES = {
    "을/를": ("JKO", {"을", "를", "ㄹ"}), "은/는": ("JX", {"은", "는", "ㄴ"}), "의": ("JKG", {"의"}),
    "만": ("JX", {"만"}), "도": ("JX", {"도"}), "이/가": ("JKS", {"이", "가"}),
    "마다": ("JX", {"마다"}), "대로": ("JX", {"대로"}),
    "서/이서": ("JKS", {"서", "이서"}),
}
_INTERPRETED_FORMS = _PARTICLES.keys() | {
    "못 -겠-",
    "이며/며", "이에요/예요", "이라고/라고",
    "께", "께서", "이/가 되다", "이/가 아니에요", "이/가 아니라", "을/를 위해", "에", "보다", "에게", "한테", "으로/로",
    "과/와 함께", "아/야", "요", "이야/야", "이나/나", "이면/면", "이고/고", "신-", "재-",
    "마음에 들다", "에 관하여", "에 관한", "에 따르면", "만으로", "을/를 통해", "을/를 통한",
    "을/를 생략", "이/가 생략", "은/는 아니에요", "고유어 수 + 단위 명사", "횟수 + 번에",
    "이/가 생략 + 아니다", "명사 + 같다", "보고", "외에/이외에", "으로는/로는 … 이/가 있다",
    "명사 + 명사", "명사 말고", "있는/없는", "인", "때문에", "이라서/라서", "-아/어",
    "-은/ㄴ 결과", "-기에", "에 대한", "에 따라", "해요", "아니면", "때문이다", "에 따른",
    "에서", "중에/중에서", "까지", "하고", "하고 같이", "과/와", "이랑/랑", "에게/한테",
    "처럼", "만큼", "이라도/라도", "밖에", "뿐", "뿐 아니라/뿐만 아니라", "부터", "에게서", "한테서", "기간 + 만에",
    "으로부터/로부터", "에서부터/서부터", "에 비하여/에 비해", "의", "같이", "에야", "에서야",
    "-는 중이다", "-는 바람에", "-는 반면에/은 반면에/ㄴ 반면에", "-는 대신에",
}
_SENSE_FAMILIES = {
    "-게 하다": "-게 하다", "-는데": "-는데", "-는데/은데/ㄴ데": "-는데", "-던": "-던", "-관": "-관",
    "-지요": "-지요", "-으시지요/시지요": "-지요",
    "-을/ㄹ 줄 알다": "-을/ㄹ 줄 알다",
}
# A title followed by a particle or quotative remains inside the sentence,
# even when the title ends in a question mark or an exclamation point.
_BOUNDARY = re.compile(
    r"""(?:(?<!\d)\.|\.(?!\d)|[?!。？！\n])(?!['"’”」』](?:이?라|하|[이가을를은는에]|[ \t](?:하고\b|하는\b|하며\b|했)))"""
)


def _word_view(token: AnalysisToken) -> AnalysisToken:
    """Use the last predicate before an ending, or the nominal before a particle."""
    token = joined_help(token)
    parts = token.morphemes
    if not parts:
        # KAIST can put a connective's POS on the entire predicate, e.g.
        # 있+어서/SCONJ. Preserve the predicate for construction matching.
        lemma = token.lemma or ""
        if lemma.startswith(("있+", "없+")) and token.text.startswith(("있", "없")):
            return token.model_copy(update={"pos": "ADJ"})
        # Some KAIST ETM readings retain a fused ㄹ in the final block.
        # Decompose only the ending in the rule view, never the source lemma.
        if ((token.tag or "").lower().endswith("+etm") and not lemma.endswith(("+ㄹ", "+을"))
                and "가" <= token.text[-1] <= "힣" and (ord(token.text[-1]) - ord("가")) % 28 == 8):
            plain = token.text[:-1] + chr(ord(token.text[-1]) - 8)
            return token.model_copy(update={"lemma": plain + "+ㄹ"})
        return token
    # The contiguous particle sequence in 줄에서야 can be segmented
    # as 줄+에+서+어야. The actual prerequisite (줄에 서야) has a
    # separate predicate word. Keep the original tokens in the saved
    # analysis and resolve only this fully aligned nominal ending here.
    if (len(parts) == 4 and parts[0].tag in {"NNG", "NNP", "NNB"}
            and [(p.form, p.tag) for p in parts[1:]] == [("에", "JKB"), ("서", "VV"), ("어야", "EC")]
            and token.text == parts[0].form + "에서야" and parts[0].end == len(token.text) - 3):
        size = len(token.text)
        parts = (parts[0], Morpheme("에서", "JKB", size - 3, size - 1), Morpheme("야", "JX", size - 1, size))
        token = token.model_copy(update={"morphemes": parts, "lemma": parts[0].form + "+에서+야"})
    nominal = _NOMINALS.get(parts[0].tag)
    # Kiwi splits demonstrative nouns such as 저곳 and 저분 into
    # MM + noun. It is the complete noun which takes the particle.
    # Do not reclassify a separate determiner in 저 사람.
    if len(parts) > 1 and parts[0].tag in {"MM", "XPN"} and parts[1].tag in {"NNG", "NNB"}:
        nominal = "NOUN"
    pos = token.pos
    for part in parts:
        tag = part.tag.split("-")[0]
        if tag != "VCP" or not nominal or parts[-1].tag == "EC":
            pos = _PREDICATES.get(tag, pos)
    # A nominalization carrying an object marker behaves as a noun even
    # though the last lexical morpheme can be a verb (e.g. 배웠음을).
    if nominal and parts[-1].tag == "ETM" and len(parts) > 1 and parts[-2].tag == "VCP":
        # In 길이가 일 미터인 상자 the unit has a copula and a
        # modifier ending. The entire eojeol can be tagged ADV or CCONJ.
        pos = nominal
    elif (nominal and parts[-1].form == "요" and len(parts) > 1
          and (parts[-2].tag in {"JKB", "JX"} or parts[-2].form == "쯤" and parts[-2].tag in {"NNB", "XSN"})):
        pos = nominal
    elif parts[0].tag == "MAG" and all(p.tag in {"JKB", "JX"} for p in parts[1:]):
        pos = "ADV"
    elif (parts[-1].tag.startswith("J") and parts[-1].form != "요"
            and not (len(parts) > 1 and parts[-2].tag in {"EC", "EF"})):
        pos = nominal or ("NOUN" if len(parts) > 1 and parts[-2].tag == "ETN" else pos)
    elif nominal and (len(parts) == 1 or all(p.tag == "XSN" for p in parts[1:])):
        # 동창들 is still a noun even when an unmarked plural argument
        # was tagged as an adverb. 잘들 has a different lexical head.
        pos = nominal
    lemma = "+".join(p.form.translate(_JAMO) for p in parts)
    # Make the aligned Sejong analysis available in ordinary UD pattern
    # slots. A surface form such as 일기 is no evidence for 기/ETN. Endings
    # such as ㄹ may share their written syllable with the stem.
    features = dict(token.morphology)
    if any(a.tag == "EC" and a.form in {"어", "아", "여"} and b.form == "드리" and b.tag == "VX"
           and a.end == b.start and p.tag.split("-")[0] in {"VV", "XSV", "VX"}
           for p, a, b in zip(parts, parts[1:], parts[2:])):
        features["Benefactive"] = "Humble"
    if nominal and not any(m.tag.split("-")[0] in {"XSV", "XSA", "VV", "VA"} for m in parts):
        features["Nominal"] = "Yes"
    # The noun that hosts a derivational ending may itself be one
    # dictionary morpheme. Keep its last syllable across plural/case
    # markers and the copula, but never use a matched particle as
    # evidence for the ending (정치 + 가 vs 정치가).
    for part in parts:
        if part.tag in {"NNG", "NNP", "XSN"} and part.form and part.form != "들":
            features["NounEnd"] = part.form[-1]
        elif part.tag not in {"XPN", "MM", "SN", "XR", "SL"}:
            break
    if is_bare_nominal(token):
        features["Bare"] = "Yes"
    if native_numeral(token):
        features["NativeNumber"] = "Yes"
        pos = "NUM"
    if classifier(token):
        features["Classifier"] = "Yes"
    if parts[0].tag == "NNB" and parts[0].form in {"중", "바람", "만"}:
        features["BoundNoun"] = parts[0].form
    if (len(parts) == 2 and parts[0].tag == "NNB" and parts[0].form == "만"
            and parts[1].tag == "JKB" and parts[1].form == "에" and token.text == "만에"):
        features["BoundMan"] = "Yes"
    if reading := number_reading(token):
        if reading.native:
            features["WrittenCount"] = "Native"
        if not any(p.tag.startswith(("VC", "XS")) for p in parts):
            pos = "NUM"
    if quality_change(token):
        features["QualityChange"] = "Yes"
    elif ji := verbal_ji(token):
        features["VerbalJi"] = ji
    if reported := short_report(token):
        features["ShortReport"] = reported
    if (nominal and len(parts) >= 3 and any(
        a.tag == "JX" and a.form == "만" and b.tag == "JKB" and b.form == "으로"
        for a, b in pairwise(parts)
    )):
        features["BasisOnly"] = "Yes"
    if (len(parts) >= 2 and parts[-1].tag == "JX" and parts[-2].tag in {"EC", "EF"}
            and parts[-2].form.translate(_JAMO) in {"ㄹ지", "을지", "는지", "은지", "ㄴ지"}):
        features["EmbeddedQuestion"] = "Yes"
    if len(parts) >= 2 and parts[-1].tag == "JX" and parts[-1].form == "도":
        previous = parts[-2]
        if (previous.tag == "EC" and previous.form.translate(_JAMO) in {"는데", "은데", "ㄴ데"}
                or len(parts) >= 3 and previous.tag == "NNB" and previous.form == "데"
                and parts[-3].tag == "ETM" and parts[-3].form.translate(_JAMO) in {"는", "은", "ㄴ"}):
            # Kiwi can segment 없는데도 as 없/는/데/도. A nominal 데도
            # in a separate word as in 짐을 놓는 데도 is not concessive.
            features["Concessive"] = "Yes"
    if (len(parts) >= 3 and parts[-2].tag == "JX"
            and (parts[-1].tag == "JX" or (parts[-1].tag == "EF" and parts[-1].form == "요"))):
        features["InnerParticle"] = parts[-2].form.translate(_JAMO)
    for part in parts:
        tag = part.tag.split("-")[0]
        if tag in {"XPN", "XSN", "ETN", "EF", "EC", "ETM", "EP", "JKO", "JX", "JKB", "JKV", "JKS"}:
            features[tag] = part.form.translate(_JAMO)
        if tag in _PREDICATES:
            features["Predicate"] = tag
        if tag.startswith("JK") or tag == "JC":
            features["CaseMark"] = tag
        if tag == "VCP":
            features["Copula"] = "Yes"
        if tag == "EP" and part.form in {"시", "으시"}:
            features["Honorific"] = "Yes"
        if tag == "EP" and part.form in {"았", "었", "였"}:
            features["Past"] = "Yes"
    # -더니 after a past marker has a different evidential reading.
    # Contracted stems (섰더니, 샀더니) cannot be separated by suffix spelling.
    if features.get("EC") in {"더니", "다면", "ㄴ다면", "는다면", "라면", "자"}:
        features.setdefault("Past", "No")
    if report := reported_connective(token):
        features["EC"] = report[0].translate(_JAMO)
        features["ReportedLink"] = "Yes"
    return token.model_copy(update={"pos": pos, "lemma": lemma, "morphology": features})


def _modifier(token: AnalysisToken, endings: set[str]) -> bool:
    if token.morphemes:
        last = token.morphemes[-1]
        return last.tag == "ETM" and last.form.translate(_JAMO) in endings
    # spaCy's Korean tags are KAIST-style, not Sejong. A nominal/particle
    # analysis contradicts the surface rule even without the separate parser.
    tag = (token.tag or "").split("+")[-1].lower()
    if tag == "etm":
        tail = (token.lemma or "").split("+")[-1].translate(_JAMO)
        return tail in endings or tail not in {"ㄴ", "ㄹ", "은", "을", "는", "던"}
    # A particle tag is only probative if the putative particle could
    # actually be there. A fused verbal suffix in 할 or 될 is not a case marker.
    if tag.startswith("j"):
        return "ㄹ" in endings and token.text.endswith(("할", "될"))
    if tag.startswith(("nb", "nq", "np", "mag", "ec")):
        return False
    if token.pos in {"NOUN", "PROPN", "PRON", "NUM"}:
        return tag == "ncn" and "던" in endings and token.text.endswith("던")
    return True


def derivation_pos(definition: SkillConcept) -> str:
    """Return the output category, distinguishing 공부하다 and 건강하다."""
    # 신청자 and 사진기 have nominal bases. The endings in 신청하자
    # and 사진 찍기 share their spellings but attach to predicates.
    if (definition.text.startswith("-") and definition.text[1:] in NOUN_SUFFIXES
            and (definition.text not in {"-자", "-기", "-가"}
                 or any(f"NounEnd={definition.text[1:]}" in r for r in definition.roles.values()))):
        return "noun"
    if definition.text == "-하다" and "action_noun" not in definition.practice:
        return "adjective"
    return "verb"


def _bound_su(action: AnalysisToken, bound: AnalysisToken, state: AnalysisToken) -> bool:
    """Prospective modifier + dependent 수 (possibly marked) + 있/없."""
    if not bound.text.startswith("수") or not state.text.startswith(("있", "없")):
        return False
    if bound.morphemes:
        head, *rest = bound.morphemes
        if head.form != "수" or head.tag != "NNB" or any(not p.tag.startswith("J") for p in rest):
            return False
    elif bound.text not in {"수", "수밖에"}:
        return False
    if state.morphemes and state.morphemes[0].form not in {"있", "없"}:
        return False
    if not action.morphemes and not (action.lemma or "").endswith(("+을", "+ㄹ", "+ᆯ")):
        return False
    return _modifier(action, _MODIFIERS["-을/ㄹ"])


class KoreanInterpretation:
    """Read aligned Korean morphemes without changing the saved parse."""

    def __init__(self, source: LinguisticAnalysis):
        source = self.source = interpret_attachments(source)
        words = [_word_view(t) for t in source.tokens]
        self.tokens = {t.start: t for t in words}
        for i, word in enumerate(words):
            features = dict(word.morphology)
            if word.morphemes and word.morphemes[0].tag == "MAG" and word.pos == "ADV":
                features["AdverbBase"] = "Yes"
            if role := particle_role(words, i, source.text, self.tokens):
                features["CaseRole"] = role
            if scope := focus_role(words, i, source.text):
                features["Focus"] = scope
            if rado := rado_role(words, i, source.text):
                features["RadoRole"] = rado
            if aspect := go_aspect(words, i, source.text):
                features["GoAspect"] = aspect
            if link := result_link(words, i, source.text):
                features["ResultLink"] = link
            if alternative_question(words, i, source.text):
                features["Alternative"] = "Yes"
            if evaluation := evaluation_role(words, i, source.text):
                features["Evaluation"] = evaluation
            if word.text.startswith("대로") and (role := daero_role(words, i, source.text)):
                features["Daero"] = role
            if word.text.startswith("줄") and (role := jul_role(
                words, i, _BOUNDARY.split(source.text[:word.start])[-1].rstrip(),
            )):
                features["BoundJul"] = role
                features.pop("Classifier", None)
            if quoted_host(source.text, word) is not None:
                features["QuotedHost"] = "Yes"
            if (features.get("JKB") == "께" and word.dependency == "ROOT"
                    and (i == 0 or not _BOUNDARY.search(source.text, 0, word.start))
                    and re.match(r"[ \t]*\n\s*\S", source.text[word.end:])):
                # The single-line address 선생님께 can precede a whole
                # letter. A recipient does not require a verb on that line.
                features["CaseRole"] = "Addressee"
            if "겠" in word.text:
                before = _BOUNDARY.split(source.text[:word.start])[-1]
                if role := modal_role(word, before, source.text[word.end:]):
                    features["ModalRole"] = role
            if word.text.endswith(("까", "까요")):
                before = _BOUNDARY.split(source.text[:word.start])[-1]
                previous = words[i - 1] if i and before.strip() else None
                if role := question_role(word, before, source.text[word.end:], previous):
                    features["QuestionRole"] = role
            if features != word.morphology:
                words[i] = self.tokens[word.start] = word.model_copy(update={"morphology": features})
        self.reading = source.model_copy(update={"tokens": words})
        self.ends = {t.end for t in words}
        self.endings = [
            WordEnding(start=t.start, end=t.end, form=last.form.translate(_JAMO), tag=last.tag)
            for t in words if t.morphemes and (last := t.morphemes[-1]).tag.startswith(("E", "J"))
        ]
        # Reserve these exact words even when the current inventory does not
        # teach the construction. An unrecognized use must not count as known.
        self.su = {
            (v.start, n.start, p.start)
            for v, n, p in zip(words, words[1:], words[2:])
            if _bound_su(v, n, p) and not _BOUNDARY.search(source.text, v.end, p.start)
        }
        self.functional = {s for _, n, p in self.su for s in (n, p)}
        # A particle outside a quotation is a token of its own. Its host
        # still needs preparation inside the quotes. In ‘금’은 the JX
        # must never supply a lexical occurrence of 은 (silver).
        self.functional.update(w.start for w in words if w.morphology.get("QuotedHost"))
        # An auxiliary following a connective is not the standalone verb.
        self.auxiliary_heads = {
            p.start: v.start for v, p in pairwise(words)
            if v.morphemes and v.morphemes[-1].tag == "EC"
            and p.morphemes and p.morphemes[0].tag == "VX"
            and not _BOUNDARY.search(source.text, v.end, p.start)
        }
        # The closed part of 올지도 몰라요 contributes a possibility,
        # not an independent claim of ignorance. In 올지 몰라요 the
        # speaker can instead be answering a question about plans.
        self.auxiliary_heads.update({
            p.start: v.start for v, p in pairwise(words)
            if v.morphology.get("EmbeddedQuestion") and v.morphology.get("JX") == "도"
            and v.morphemes[-2].form.translate(_JAMO) in {"을지", "ㄹ지"}
            and v.end + 1 == p.start and p.morphemes and p.morphemes[0].form == "모르"
            and p.morphemes[0].tag.startswith("VV")
        })
        self.functional.update(self.auxiliary_heads)

    def whole_expression(self, start: int, end: int) -> bool:
        """A fixed expression cannot consume part of a word or an auxiliary alone."""
        if start not in self.tokens or end not in self.ends:
            return False
        token = self.tokens[start]
        if token.end != end:
            return True
        # 네 can be an acknowledgement, a number, or a pronoun.
        return start not in self.functional and not (
            token.text == "네" and token.morphemes and token.morphemes[0].tag in {"MM", "NP", "NR"}
        )

    def for_form(self, form: str) -> LinguisticAnalysis:
        return self.reading if form in _INTERPRETED_FORMS or form.startswith("-") else self.source

    def owns_function_word(self, definition: SkillConcept, match: DependencyMatch, binding: RoleBinding) -> bool:
        if binding.start not in self.functional or binding.role not in definition.practice:
            return False
        if definition.text in SU_FORMS:
            return True
        if self.tokens[binding.start].morphology.get("QuotedHost"):
            return True
        head = self.auxiliary_heads.get(binding.start)
        return any(b.start == head and b.role in definition.practice for b in match.bindings)

    def uncovered_parts(
        self, graph: ProviderGraph, occurrences: Iterable[tuple[int, int, str]], matches: Iterable[DependencyMatch],
    ) -> Iterator[tuple[int, int, str]]:
        """Check evidence *inside* an otherwise fully bracketed word.

        In 비가 와요, annotating all of 와요 as the lexical verb leaves the
        ending unexplained. Annotating it only as the ending hides 오다. A
        literal expression such as 안녕하세요 can be learned as one unit.
        In 먹고 싶어요 the open slot needs a verb, but 싶다 is supplied by
        the construction. Require a matched practice role on that very word.
        """
        spans = [(a, b, graph.definition(r)) for a, b, r in occurrences if r in graph.concepts]
        if not spans:
            return
        functions: set[int] = set()
        forms: dict[int, set[str]] = defaultdict(set)
        derived: set[tuple[int, str, str]] = set()
        for match in matches:
            definition = graph.definition(match.concept_ref)
            if definition.kind != "skill":
                continue
            hosts = sorted((b for b in match.bindings if b.role in definition.practice), key=lambda b: b.start)
            for i, binding in enumerate(hosts):
                forms[binding.start].add(definition.text)
                if definition.text in {"-하다", "-되다", "-드리다"}:
                    derived.add((binding.start, definition.text[1:], derivation_pos(definition)))
                if self.owns_function_word(definition, match, binding):
                    functions.add(binding.start)
                elif binding.role == "link" and (
                    definition.text == "때문에" and binding.text == "때문에"
                    or definition.text == "때문이다" and binding.text.startswith("때문")
                    and (reason := self.tokens.get(binding.start)) is not None and reason.morphemes
                    and (reason.morphemes[0].form, reason.morphemes[0].tag) == ("때문", "NNB")
                ):
                    # The dependent noun in 비 때문에 or 비 때문입니다.
                    # Its reason, 비, still needs lexical evidence.
                    functions.add(binding.start)
                elif i and (word := self.tokens.get(binding.start)) is not None and word.morphemes:
                    # Only the closed part of a construction, for example
                    # the temporal noun in -기 전에, can supply a word.
                    stem = word.morphemes[0].form
                    if any(t.startswith(stem) for t in definition.text.split()[1:]):
                        functions.add(binding.start)
                    elif (definition.text, binding.text, stem) in {
                        ("-을/ㄹ 테니", "테니", "터"),
                        ("-을/ㄹ 테니", "테니까", "터"),
                        ("-을/ㄹ 텐데", "텐데", "터"),
                        ("에 따라", "따라", "따르"),
                        ("에 따른", "따른", "따르"),
                        ("-기 위한", "위한", "위하"),
                        ("에 따르면", "따르면", "따르"),
                        ("에 관한", "관한", "관하"),
                        ("에 관하여", "관해", "관하"),
                        ("에 대한", "대한", "대하"),
                        ("에 대하여", "대해", "대하"),
                        ("을/를 통해", "통해", "통하"),
                        ("을/를 통해", "통해서", "통하"),
                        ("을/를 통해", "통하여", "통하"),
                        ("을/를 통해", "통하여서", "통하"),
                        ("을/를 통한", "통한", "통하"),
                        ("-는 것", "게", "거"),
                        ("-는 것", "걸", "거"),
                        ("-는 것", "건", "거"),
                    }:
                        # The construction supplies the fixed, inflected
                        # component. Following a path (길을 따라) and
                        # handling a situation (일을 대한) still need verbs.
                        functions.add(binding.start)
                    elif (definition.text in {"에 대하여", "에 관하여", "에 따라"}
                            and stem == {"대": "대하", "관": "관하", "따": "따르"}[definition.text[2]]
                            and any(p.tag == "EC" for p in word.morphemes)):
                        functions.add(binding.start)

        for word in self.tokens.values():
            parts = word.morphemes
            if not parts or word.pos in {"PUNCT", "SYM"}:
                continue
            at = [(a, b, d) for a, b, d in spans if a < word.end and word.start < b]
            # Arabic numerals are usually exempt from lexical coverage.
            # The unit in 2시 cannot establish that the learner knows 두.
            if reading := number_reading(word):
                readings = {(d.text, d.pos) for a, b, d in at
                            if (a, b) == (reading.start, reading.end) and d.kind == "lexical"}
                for text, pos in dict.fromkeys(reading.parts):
                    if (text, pos) not in readings:
                        yield reading.start, reading.end, f"Include ‘{text}’ in the reading of ‘{word.text}’."
                if reading.unit and not any(
                    a == reading.end and b == reading.end + len(reading.unit) and d.kind == "lexical"
                    for a, b, d in at
                ):
                    yield reading.end, reading.end + len(reading.unit), f"Annotate the unit ‘{reading.unit}’."
                if reading.native and "고유어 수 + 단위 명사" not in forms[word.start]:
                    yield word.start, word.end, f"Match the native number with the unit in ‘{word.text}’."
            if not any(a <= word.start and word.end <= b for a, b, _ in at):
                continue  # Ordinary uncovered text and partial spans are checked separately.
            lexical = [(a, b, d) for a, b, d in at if d.kind != "skill"]
            # A literal string can hide a wrong number reading. A separately
            # analyzed common or dependent noun (팔, 천, 칠, 만) is not a
            # numeral. Do not apply this to a substring of a larger number.
            first = parts[0].tag.split("-")[0]
            if first in {"NNG", "NNB"} and parts[0].start == 0:
                split = word.start + parts[0].end
                if any(a == word.start and b == split and d.kind == "lexical"
                       and d.pos == "numeral" and d.text == parts[0].form for a, b, d in lexical):
                    yield word.start, split, f"‘{parts[0].form}’ is analyzed as a noun here. Check the numeral reading."
            # In 육이네요 and 삼만, 이 and 만 can be a copula and a
            # particle. Require an exact, independent morpheme boundary.
            # A fused ending or a digit in a compound like 삼십이 is fine.
            for a, b, d in lexical:
                if d.kind != "lexical" or d.pos != "numeral" or self.source.text[a:b] != d.text:
                    continue
                if any((p.tag == "VCP" or p.tag.startswith("J")) and p.form == d.text
                       and word.start + p.start == a and word.start + p.end == b for p in parts):
                    yield a, b, f"‘{d.text}’ is grammatical here. Check the numeral reading."
            if any(a <= word.start and word.end <= b and self.source.text[a:b] in {d.text, *(d.aliases or ())}
                   for a, b, d in lexical):
                continue
            if word.start not in functions and not lexical and first in {*_NOMINALS, "VV", "VA", "XR", "MAG", "MM", "VX"}:
                yield word.start, word.end, f"Annotate the lexical base of ‘{word.text}’ inside the grammatical pattern."
            if boundary := nominal_boundary(word):
                # A particle outside a nested base cannot supply the
                # intervening suffix. A learned whole word still suffices.
                split = word.start + len(boundary.base)
                if (any(a == word.start and b == split and d.text == boundary.base and d.pos == "noun"
                        for a, b, d in lexical)
                        and not any(a <= split < b for a, b, _ in lexical)
                        and "-" + boundary.suffix not in forms[word.start]):
                    yield word.start, word.end, f"Explain ‘{boundary.suffix}’ after the noun ‘{boundary.base}’."
            # A learner can know the whole predicate. But with only a noun
            # as its lexical base, the action or quality suffix is required
            # independently of e.g. politeness or past tense.
            formation = korean_derivation(word)
            if (formation and any(
                    a == word.start and b == word.start + len(formation.base) and d.pos == "noun"
                    for a, b, d in lexical
                ) and not any(d.text == formation.citation and d.pos == formation.pos for _, _, d in lexical)
                    and (word.start, formation.suffix, formation.pos) not in derived):
                yield (
                    word.start, word.end,
                    f"The {formation.pos} ‘{formation.citation}’ requires the derivation from ‘{formation.base}’.",
                )
            endings = [m for m in parts if m.tag.startswith(("E", "J"))]
            if not endings:
                continue
            if not forms[word.start]:
                last = endings[-1]
                yield word.start, word.end, f"‘{word.text}’ includes {last.form}/{last.tag} without a matched grammatical form."
            elif any(p.tag == "EP" and p.form in {"었", "았", "였"} for p in parts) and not any(
                re.search("았|었|였", form) for form in forms[word.start]
            ):
                yield word.start, word.end, f"The past marker in ‘{word.text}’ needs its own interpretation."
            if forms[word.start]:
                for missing in _independent_endings(word, forms[word.start]):
                    yield word.start, word.end, f"Interpret {missing} separately in ‘{word.text}’."
            if any(p.tag == "EP" and p.form == "겠" for p in parts) and not any(
                "겠" in form for form in forms[word.start]
            ):
                yield word.start, word.end, f"Interpret the modal marker 겠 in ‘{word.text}’."
            if "-아/어지다" not in forms[word.start] and not any(
                d.pos == "verb" and d.text.endswith("지다") for _, _, d in lexical
            ):
                if word.morphology.get("QualityChange"):
                    yield word.start, word.end, f"‘{word.text}’ changes a quality with -아/어지다."
                elif ji := word.morphology.get("VerbalJi"):
                    yield word.start, word.end, f"Interpret the {ji.lower()} use of -아/어지다 in ‘{word.text}’."

    def _practice_binding(self, binding: RoleBinding) -> RoleBinding:
        """Keep the final ending, excluding a fused punctuation/quotation tail."""
        token = self.tokens[binding.start]
        if binding.end == token.end:
            for prev, part in pairwise(token.morphemes):
                if prev.tag == "EF" and part.tag == "SF" and prev.end == part.start:
                    return binding.model_copy(update={"end": token.start + part.start, "text": token.text[:part.start]})
        return binding

    def practice_match(self, match: DependencyMatch, definition: SkillConcept) -> DependencyMatch:
        """Use the same extent for explicit credit and automatic discovery."""
        bindings = tuple(self._practice_binding(b) if b.role in definition.practice else b for b in match.bindings)
        return match if bindings == match.bindings else match.model_copy(update={"bindings": bindings})

    def _beneficiary(self, predicate: AnalysisToken, before: str) -> bool:
        """In -ㄹ 수 있게 하다, look for an explicit recipient of an opportunity."""
        if not predicate.text.startswith("있") or not any(p == predicate.start for _, _, p in self.su):
            return False
        left = predicate.start - len(before)
        for word in reversed(self.reading.tokens):
            if word.start < left:
                break
            if word.start >= predicate.start or not word.morphemes:
                continue
            last = word.morphemes[-1]
            if last.tag == "EC" and last.form in {"고", "지만", "는데", "려고", "니까"}:
                break
            if last.tag == "JKB" and last.form in {"에게", "한테", "께"}:
                return True
            if last.tag == "JX" and last.form == "만":
                return word.morphemes[0].tag in {"NNG", "NNP", "NP"}
            if last.tag == "JKS":
                # Do not borrow an actor from an earlier clause. With a
                # bare subject we cannot infer permission from ability.
                return any(p.tag == "NP" or (p.tag == "XSN" and p.form == "들") for p in word.morphemes)
        return False

    def supports(self, definition: SkillConcept, match: DependencyMatch) -> bool:
        """Do not accept a homographic ending in the wrong grammatical role."""
        form = definition.text
        if len(match.bindings) > 1:
            starts = sorted(b.start for b in match.bindings)
            # Include the last word in the lookahead. In 누가 “앗!”
            # 했어요? the quoted exclamation belongs to the clause
            # headed by 했어요. A full stop outside the quote still
            # separates two independent sentences.
            boundary = _BOUNDARY.search(self.source.text, starts[0], starts[-1] + 6)
            if boundary and boundary.start() < starts[-1]:
                return False
            if form in SU_FORMS:
                return tuple(starts) in self.su
            if form == "은/는" and any(b.role == "focus_su" for b in match.bindings):
                return tuple(starts) in self.su
        word = min((b.start for b in match.bindings if b.role in definition.practice), default=None)
        if word is None:
            return True
        token = self.tokens[word]
        if form in {"-율", "-률"}:
            # Keep whole lexical items such as 환율 and the distinct
            # homophone in 법률 out of the productive rate pattern.
            boundary = nominal_boundary(token)
            return boundary is not None and boundary.suffix == form[1:]
        if form in {
            "-이라고/라고 하다", "-으라고/라고 하다", "-냐고 묻다", "-자고 하다",
            "-는다고/ㄴ다고/다고 하다", "-아/어 달라고 하다", "-는다고/ㄴ다고/다고",
        }:
            # Allow a speaker, an adverb or a medium between a quotation
            # and its governor. Do not borrow a later verb across a
            # different predicate (아프다고 쉬었다고 말했다).
            target = next((b for b in match.bindings if b.role in {
                "reporting_verb", "post", "event",
            }), None)
            if target and target.start > token.end:
                first = max(b.end for b in match.bindings if b.end <= target.start and b.role != "medium")
                if any(
                    first <= w.start < target.start and w.morphology.get("Predicate")
                    and w.morphology.get("ResultLink") != "Manner"
                    and (not w.morphology.get("ETM") or w.morphology.get("EC"))
                    for w in self.tokens.values()
                ):
                    return False
                # In 피로가 풀리라고 마사지를 했다 the object forms a
                # distinct action with 하다. It is not a speech verb.
                governor = self.tokens.get(target.start)
                if (target.role == "reporting_verb" and governor and governor.morphemes
                        and governor.morphemes[0].form == "쓰" and governor.morphology.get("ETM") == "는"
                        and re.match(r"\s+(?:건|것[은이]|게)\s+아니", self.source.text[governor.end:])
                        and any(first <= w.start < target.start and (
                            w.text in {"다", "모두", "전부", "잘", "항상", "늘", "누구나", "꼭"}
                            or w.text in {"글을", "글도", "글은", "편지를", "돈을", "기계를", "것을", "책을"}
                        ) for w in self.tokens.values())):
                    # 글을 잘 쓰는 건 아니다 denies a generalization about
                    # writing ability. It does not quote what was written.
                    return False
                if (target.role == "reporting_verb" and governor and governor.morphemes
                        and governor.morphemes[0].form == "하"
                        and any(first <= w.start < target.start and w.morphology.get("JKO")
                                for w in self.tokens.values())):
                    return False
            if (any(b.role == "shorthand" for b in match.bindings)
                    and not re.match(r"[ \t]*(?:[.!?。？！\n]|$)", self.source.text[max(b.end for b in match.bindings):])):
                # 토요일에 모이자고 제안 is a complete note.
                # In 제안한 사람, 제안한 is a separate predicate.
                return False
        if form == "이라고/라고":
            return (quotation_start(self.source.text, token) is not None
                    and any(b.role == "close" and b.end == token.start for b in match.bindings))
        if form == "-으며/며" and "other" in definition.roles:
            # Kiwi can give the noun list 의자며 책상이며 the same
            # copula and connective as 입장은 무료이며. A second
            # event is required. Who performs it matters as well.
            other = next((b.start for b in match.bindings if b.role in {"other", "report"}), None)
            if other is None:
                return False
            intervening = [w for w in self.tokens.values() if word < w.start < other]
            # 웃으며 “비가 와요”라고 했다 links 웃다 to 하다.
            # The quoted subject and verb describe a different event.
            # Only skip a complete quote governed by the second verb.
            for marker in self.tokens.values():
                if marker.start <= word or marker.text not in {"라고", "이라고"}:
                    continue
                opening = quotation_start(self.source.text, marker)
                if opening is None or not word < opening < other:
                    continue
                if other < marker.start:
                    return False
                quoted = self.tokens.get(marker.head_start)
                if (quoted and quoted.dependency == "ccomp" and quoted.head_start == other
                        and opening < quoted.start < marker.start):
                    intervening = [w for w in intervening if not opening <= w.start < marker.end]
            for middle in intervening:
                features = middle.morphology
                if (not features.get("Predicate") or "ETM" in features
                        or features.get("ResultLink") == "Manner"):
                    continue
                # 멍이 들었는지는 확인하지 못했다 is one of two
                # observations in a report. A question governed by the
                # second verb is not a third independent assertion.
                if ("fact" in definition.practice and middle.head_start == other
                        and middle.dependency in {"ccomp", "dislocated"}
                        and any(m.tag in {"EF", "EC"} and m.form.translate(_JAMO) in {"는지", "은지", "ㄴ지"}
                                for m in middle.morphemes)):
                    continue
                return False
            changed_subject = any(
                w.morphology.get("JKS") or w.morphology.get("JX") in {"은", "는", "도"}
                for w in intervening
            )
            if "activity" in definition.practice:
                return not changed_subject and not any(
                    m.tag == "EP" and m.form != "시" for m in token.morphemes
                )
            return changed_subject or (
                token.morphology.get("Predicate") in {"VCP", "VA", "XSA"}
                and any(w.morphology.get("JKO") for w in intervening)
            )
        if form in {"-지요", "-지"}:
            # The question word in 어디로 가는지 알지요? belongs to
            # 가는지. The matrix question asks for confirmation.
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            independent = re.split(r"(?:는지|은지|을지|인지)(?:를|는|도)?\s", before)[-1]
            asking = re.search(
                r"(?:^|[\s,])(?:어떤|어느|무슨|언제|어떻게|누가|왜|어디|몇|누구|뭐|뭘|무엇|얼마)"
                r"(?:에|로|에서|서|가|이|을|를|랑|와|한테|에게|까지|부터|나)?(?:\s|$)", independent,
            )
            interrogative = bool(asking) or bool(re.fullmatch(
                r"(?:어떡하|뭐|어디|누구|언제|어떻|얼마)(?:이|었|였|겠)?지", token.text,
            ))
            open_question = bool({"seek", "unsure", "how"}.intersection(definition.practice))
            if self.source.text[token.end:].startswith(("?", "？")) and interrogative != open_question:
                return False
        if form in {"-을까요/ㄹ까요", "-을까/ㄹ까"} and token.morphemes:
            role = "Conjecture" if "uncertain" in definition.roles else (
                "Evaluation" if "evaluation" in definition.roles else "Proposal"
            )
            return token.morphology.get("QuestionRole") == role
        if form == "-는데요":
            # Both endings have the same surface form. A period after
            # 진짜 잘하는데요 does not turn praise into a request for a
            # reaction, nor does a bang after 안 열리는데요 prove praise.
            start = _BOUNDARY.split(self.source.text[:word])[-1]
            expressive = re.search(
                r"(?:^|\s)(?:와|우와|어머|정말|참|아주|너무|진짜|상당히|생각보다|의외로)(?=[,，!\s]|$)", start,
            )
            # 잘 되는데요 can report normal operation. Without an
            # expressive cue it need not praise someone's performance.
            praise = token.text.startswith("잘하") or (
                re.search(r"(?:^|\s)잘\s*$", start)
                and not token.text.startswith(("되는데", "됐는데", "돼", "보이는데", "들리는데"))
            )
            problem = bool(re.search(r"(?:^|\s)(?:안|못)\s*$", start)) or token.text.startswith(
                ("곤란", "불편", "어렵", "어려", "힘들", "힘든", "없", "모르")
            )
            if bool((expressive or praise) and not problem) != ("word" in definition.roles):
                return False
            if token.morphemes:
                forms = [(p.tag, p.form) for p in token.morphemes]
                return (
                    (forms[-1][0] == "EF"
                     and forms[-1][1].translate(_JAMO) in {"는데", "은데", "ㄴ데", "는데요", "은데요", "ㄴ데요"})
                    or (len(forms) >= 2 and forms[-1] == ("JX", "요") and forms[-2][0] in {"EC", "EF"}
                        and forms[-2][1].translate(_JAMO) in {"는데", "은데", "ㄴ데"})
                    or forms[-3:] == [("ETM", "는"), ("NNB", "데"), ("JX", "요")]
                    # In a single word before a full stop, Kiwi can
                    # split 없는데. into 없 + 는 + 데. A free 데 in
                    # 앉을 데 is a separate word and cannot qualify.
                    or forms[-2:] == [("ETM", "는"), ("NNB", "데")]
                )
        if form == "-고 싶다" and any(
            b.role == "wish" and re.match(
                r"싶어\s*(?:하|해|했|합|한|할)", self.source.text[b.start:]
            )
            for b in match.bindings
        ):
            # An observed desire (아이가 가고 싶어 해요) needs the
            # reporting construction, even when 싶어 and 해요 are split.
            return False
        if form == "-아서/어서/해서" and token.morphology.get("EC") not in {"아서", "어서", "여서"}:
            # Nouns like 혼자서 (JKS) and 설명서 end in the same syllable.
            return False
        if form == "-아서/어서/해서" and any(b.role == "answer" for b in match.bindings):
            # A written answer to 왜? can omit the consequence. Never
            # count this reading in the middle of a continuous action,
            # in a polite -아서요 reply, or before an imminent next step.
            return (token.morphemes[-1].tag == "EC"
                    and not self.source.text[token.end:].strip(" .。…!\n")
                    and not token.text.endswith(("가서", "와서", "만나서", "통해서", "대해서", "위해서", "따라서")))
        if form == "-는가/은가/ㄴ가":
            # Kiwi splits the polite spoken ending in 좋은가요 into EF + JX.
            return token.morphology.get("JX") != "요"
        if form == "-는다니까/ㄴ다니까/다니까" and token.morphology.get("JX") == "요":
            # A final reminder can also be segmented as a contracted
            # quotation. In a linked clause the same sequence gives a reason.
            return (
                [(p.tag, p.form.translate(_JAMO)) for p in token.morphemes[-3:]]
                == [("VV", "하"), ("EC", "니까"), ("JX", "요")]
                and len(token.morphemes) >= 4
                and token.morphemes[-4].form.translate(_JAMO) in {"는다고", "ㄴ다고", "다고"}
            )
        case = token.morphology.get("CaseRole")
        if form == "이/가" and token.morphology.get("CaseMark") == "JKC" and any(
            w.start == token.end + 1 and w.morphology.get("Predicate") == "VCN" for w in self.tokens.values()
        ):
            return False
        if form == "에" and case == "Destination" and any(
            b.role == "predicate" and self.tokens[b.start].morphology.get("Predicate") == "VV"
            and (self.tokens[b.start].lemma or "").startswith("적+") for b in match.bindings
        ):
            # 적어요 is also a possible description of quantity. Its
            # verbal reading establishes where the writing is placed.
            return False
        if ((form == "에" and case in {"Pairing", "Circumstance", "Addition", "WithinCount"})
                or (form == "까지" and case in {"Extent", "Extra"})
                or (form == "으로/로" and case in {"Capacity", "Classification", "Evidence", "Figure"})
                or (form == "에서" and case in {"Collective", "Context", "Origin"})):
            return any(f"CaseRole={case}" in slot for slot in definition.roles.values())
        if form == "까지" and token.morphology.get("ETN") == "기":
            # 버스가 여기까지 왔다 and 버스가 오기까지 기다렸다
            # set different limits, one spatial and one on an event.
            return False
        if case == "InitialValue" and form == "에서":
            return "initial" in definition.roles
        if case in {"Selection", "About", "Beyond"} and form in {"에", "에서"}:
            return False
        if case == "Examples" and form == "으로/로":
            return False
        # 대한 in 수업에 대한 질문 introduces the subject of a question.
        # No event has been completed. Compare 사람을 따뜻이 대한 이유.
        if form == "-은/ㄴ" and token.text in {"대한", "관한"} and any(
            w.morphology.get("CaseRole") == "About" and w.end + 1 == word
            for w in self.tokens.values()
        ):
            return False
        if (form in {"-은/ㄴ", "-아서/어서/해서"} and token.text in {"통한", "통해서", "통하여서"}
                and any(w.end + 1 == word and w.morphology.get("JKO") in {"을", "를"} for w in self.tokens.values())):
            # 방송을 통한 설명 names a medium. 말이 통한 친구
            # describes a past experience, and 말이 통해서 can give a reason.
            return False
        if case in {"Experiencer", "Source", "Target", "Agent", "Causee", "PersonalGoal"} and form in {"에게", "한테"}:
            return False
        if form == "과/와" and case == "Relation":
            return any("CaseRole=Relation" in slot for slot in definition.roles.values())
        if case in {"List", "Comparison", "Relation"} and form in {"하고 같이", "과/와 함께"}:
            return False
        if form == "-던" and token.morphemes:
            # The explicit past in 읽었던 puts it in a different paradigm.
            if token.morphology.get("Past") == "Yes":
                return False
            if "habit" not in definition.roles:
                state = token.morphology.get("Predicate") in {"VA", "XSA", "VCP", "VCN"} or any(
                    p.tag.startswith("VV") and p.form in {"원하", "알", "모르", "바라"}
                    for p in token.morphemes
                )
                if token.morphemes[0].tag == "VX" and token.morphemes[0].form in {"있", "계시"}:
                    # 들고 있던 가방 and 붙어 있던 사진 recall a state.
                    # In 읽고 있던 책 the activity was still in progress.
                    state = token.morphology.get("GoAspect") == "Maintained" or any(
                        w.end + 1 == word and w.morphemes and w.morphemes[-1].tag == "EC"
                        and w.morphemes[-1].form in {"아", "어", "여"} for w in self.tokens.values()
                    )
                if state != ("state" in definition.roles):
                    return False
        if form in _MODIFIERS:
            return _modifier(token, _MODIFIERS[form])
        if form == "-은/ㄴ 결과":
            # 마치면 결과는 has a conditional, despite the syllable-final ㄴ.
            return _modifier(token, {"은", "ㄴ"}) and token.pos in {"VERB", "AUX"}
        if form == "-을/ㄹ 때":
            return _modifier(token, _MODIFIERS["-을/ㄹ"])
        if form in _CONNECTIVES and (token.tag or "").lower() in {"mag", "maj"} and not token.morphemes:
            return False
        if not token.morphemes:
            return True
        last = token.morphemes[-1]
        if last.tag == "SF" and len(token.morphemes) >= 2 and token.morphemes[-2].tag == "EF":
            # KAIST sometimes retains the question mark inside the
            # quoted predicate, e.g. “어때요?”라고. See _practice_binding.
            last = token.morphemes[-2]
        if token.morphology.get("ShortReport") and form in {"-아요/어요", "해요", "요"}:
            # The 어요 on the elided reporting verb is not an independent
            # polite ending on the original predicate.
            return False
        if (form == "-을지/ㄹ지" and token.morphology.get("JX") == "도"
                and self.auxiliary_heads.get(token.end + 1) == word):
            return False
        if form == "-는지/은지/ㄴ지":
            # A syllable ending in ㄴ followed by 지 may be part of a
            # noun. 반지를 찾다 and 편지를 확인하다 have an overt
            # object, unlike 어디 있는지를 확인하다.
            return any(
                part.tag in {"EC", "EF"} and part.form.translate(_JAMO) in {"는지", "은지", "ㄴ지"}
                for part in token.morphemes
            )
        if form == "밖에" and "negative" in definition.roles:
            # 밖 + 에 is a location, including in 문밖에 사람이 없어요.
            return last.tag == "JX" and last.form == "밖에"
        if form == "처럼":
            return any(p.tag == "JKB" and p.form == "처럼" for p in token.morphemes)
        if form == "이면/면" and "enough" in definition.roles:
            if not (token.morphology.get("Copula") == "Yes" and last.tag == "EC" and last.form == "면"):
                return False
            # 쉰 명 이상이면 할인이 돼요 says when a discount applies.
            # The subject of 돼요 is 할인이. The amount itself is not
            # the subject of a predicate meaning "enough".
            result = next(b.start for b in match.bindings if b.role == "enough")
            return not any(
                w.morphology.get("CaseMark") in {"JKS", "JKC", "JKO"}
                for w in self.tokens.values() if word < w.start < result
            )
        if form == "-아/어지다":
            if "passive" in definition.roles:
                return token.morphology.get("VerbalJi") == "Passive"
            if "spontaneous" in definition.roles:
                return token.morphology.get("VerbalJi") == "Spontaneous"
            return token.morphology.get("QualityChange") == "Yes"
        if form == "-음/ㅁ" and "end" in definition.roles:
            # On a bare report line Kiwi can call the ending either ETN
            # or EF. 점심 and 그림 are simply nouns, even before a stop.
            if any(b.role in {"entry", "entry_noun"} for b in match.bindings):
                # An unpunctuated memo or table cell may end at a
                # newline or column break. A nominalization within a
                # sentence (준비되었음에도) cannot supply such a break.
                rest = self.source.text[token.end:]
                if not (re.match(r"(?:$|\s*\n|\t|　|  +(?=\d))", rest) or (
                    rest.startswith((",", "，")) and re.match(r"[,，]\s+[^.?!。？！\n]+", rest)
                    and any(w.start > token.end and w.morphemes and w.morphemes[-1].tag in {"EF", "ETN"}
                            and w.morphemes[-1].form.translate(_JAMO) in {"음", "ㅁ"}
                            and not _BOUNDARY.search(self.source.text, token.end, w.start)
                            for w in self.tokens.values())
                )):
                    return False
            return (
                last.tag in {"ETN", "EF"} and last.form.translate(_JAMO) in {"음", "ㅁ"}
                and "Predicate" in token.morphology
            )
        if form in {"-지 않다", "-지 못하다", "-지 말다"}:
            # Particle focus can intervene (춥지는 않다). Do not
            # treat nouns such as 편지 as the negative connective.
            return any(p.tag == "EC" and p.form == "지" for p in token.morphemes)
        if form == "-겠-" and "predicate" in definition.practice:
            return token.morphology.get("ModalRole") == "Intention"
        if form == "-아/어" and {"first", "reason"}.intersection(definition.practice):
            # The homographic informal sentence ending is a separate
            # EF match. Only clauses linked by EC have a second predicate.
            head = self.tokens.get(token.head_start)
            if not head:
                return False
            stop = _BOUNDARY.search(self.source.text, token.end, head.start + 6)
            if stop and stop.start() < head.start:
                return False
            between = [w for w in self.tokens.values() if word < w.start < head.start]
            previous = next((w for w in self.tokens.values() if w.end + 1 == word), None)
            return short_link(token, head, between, previous) == ("Reason" if "reason" in definition.roles else "Action")
        if form == "-기에":
            # Kiwi also segments a reason like 울기에 as 울 + 기 + 에.
            # Require a predicate in either analysis, excluding e.g. 세탁기에.
            if last.tag == "EC":
                return last.form == "기에"
            return (
                last.tag == "JKB" and last.form == "에"
                and any(p.tag == "ETN" and p.form == "기" for p in token.morphemes)
                and token.morphology.get("Predicate") is not None
            )
        if (form in {"-으라고/라고 하다", "-는다고/ㄴ다고/다고 하다"}
                and last.tag == "JX" and last.form in {"만", "도", "는"} and len(token.morphemes) >= 2):
            # 있다고만 했다 still reports a statement. 만 has its own
            # scope and needs a separate match on this word.
            last = token.morphemes[-2]
        if form == "-으라고/라고 하다":
            # 친구라고, 마시라고 and 아니라고 differ in their predicate.
            # The shared surface suffix does not identify a command.
            return (
                last.tag == "EC" and last.form in {"으라고", "라고"}
                and token.morphology.get("Predicate") in {"VV", "XSV", "VX"}
                and not any(p.form == "달" and p.tag == "VX" for p in token.morphemes)
            )
        if form == "-는다고/ㄴ다고/다고 하다":
            return last.tag == "EC" and last.form.translate(_JAMO) in {"다고", "ㄴ다고", "는다고"}
        if form == "-다고 해서 … 것은 아니다":
            # The negation in 비싸다고 말한 것은 아니다 denies saying
            # something. Only an independent judgement can be rejected.
            conclusion = next(b for b in match.bindings if b.role == "conclusion")
            predicate = self.tokens[conclusion.start]
            if not predicate.morphemes or predicate.morphemes[0].form in {
                "하", "말", "말하", "생각", "믿", "발표", "전하", "주장", "판단", "인정", "듣", "알리",
                "밝혀지", "밝히", "확인", "보도", "증명", "증언", "보고", "드러나", "알려지", "판명",
            }:
                return False
            if predicate.morphemes[0].form == "쓰" and not any(
                token.end < w.start < predicate.start
                and (w.morphology.get("JKO") or w.text in {"다", "모두", "전부", "누구나", "항상", "늘"})
                for w in self.tokens.values()
            ):
                return False
            if token.morphology.get("EC") == "라고" and not token.morphology.get("Copula"):
                return False
            return not any(
                token.start < w.start < conclusion.start
                and (w.morphology.get("EF") or w.morphology.get("EC") in {"지만", "는데", "니까", "며"})
                for w in self.tokens.values()
            )
        if form == "-아서는/어서는/고는":
            if token.morphology.get("JX") != "는" or token.morphology.get("EC") not in {"아서", "어서", "여서", "고"}:
                return False
            if token.morphemes[0].form in {"대하", "관하", "통하", "위하"}:
                return False
            outcome = next(b.start for b in match.bindings if b.role == "negative")
            return not any(
                token.start < w.start < outcome
                and (w.morphology.get("EF") or w.morphology.get("EC") in {"지만", "는데", "니까", "며", "고"})
                for w in self.tokens.values()
            )
        if form == "-는다고/ㄴ다고/다고":
            # In 집에 간다고 문자가 왔어요 the embedded clause is
            # the content of a message. It gives no reason for an act.
            return (last.tag == "EC" and last.form.translate(_JAMO) in {"다고", "ㄴ다고", "는다고"}
                    and not re.match(
                        r"\s+(?:바로 |다시 |먼저 )?(?:글|기사|소식|답장|공지|문자|메일|편지|메시지|이메일)[을를]\s+"
                        r"(?:보내|보냈|보냅|올리|올릴|올렸|올려|쓰|써|썼|쓴|남기|남겼|적)",
                        self.source.text[token.end:],
                    ) and not re.match(
                        r"\s+(?:소식|전화|연락|문자|이메일|편지|답장|답|대답|통지|보고|신고|소문)[이가]\s+"
                        r"(?:오|와|왔|옵|온|들리|들려|들렸|도착|퍼지|퍼져|퍼졌)", self.source.text[token.end:],
                    ))
        if form in {"-고요", "-던데요"}:
            # 보고요 can also be the noun 보고 with polite 요.
            # In 싸다던데요 it is a report, not a direct observation.
            ending = form[1:-1]
            if not any(p.tag in {"EC", "EF"} and p.form in {ending, ending + "요"} for p in token.morphemes):
                return False
            if form == "-고요":
                asking = self.source.text[token.end:].startswith(("?", "？"))
                return asking == ("stop" in definition.roles)
        if form == "요" and last.tag == "JX" and len(token.morphemes) > 1:
            if token.morphology.get("Copula") and token.morphemes[-2].form in {"라서", "어서"}:
                return True
            return token.morphemes[-2].tag not in {"EC", "EF"}
        if form in _CONNECTIVES:
            if form == "-으면/면" and token.morphology.get("Alternative"):
                return False
            if (form == "-으면/면" and (following := self.tokens.get(token.end + 1))
                    and following.morphemes and following.morphemes[0].form == "되"):
                # 가면 돼요 gives sufficient instructions. In 가면
                # 자리가 있어요, the condition has its own result.
                return False
            if form == "-고" and token.text == "말고":
                # 커피 말고 차 is a noun alternative. 먹지 말고
                # is the connective on the negative auxiliary.
                if not any(w.end + 1 == word and w.morphology.get("EC") == "지" for w in self.tokens.values()):
                    return False
            return last.tag == "EC" and last.form in _CONNECTIVES[form]
        if form in _PARTICLES:
            tag, endings = _PARTICLES[form]
            if form == "도" and token.morphology.get("Focus") in {"Negative", "Unlicensed"}:
                return token.morphology["Focus"] == "Negative" and "negative_focus" in definition.roles
            if form in {"도", "만"} and len(token.morphemes) > 1:
                before = token.morphemes[-2]
                if (form == "만" and (last.tag, last.form) == ("JX", "은")
                        and (before.tag, before.form) == ("JX", "만")):
                    # 사실만은 combines focus with contrast. 불만은 has
                    # the same spelling but no intervening focus marker.
                    return (before.end == last.start and before.start > 0
                            and token.text[before.start:last.end] == "만은"
                            and any(b.role == "emphatic" for b in match.bindings))
                if before.tag in {"EC", "EF"}:
                    # Removing the particle leaves a report in 보자고만
                    # 했다, or an embedded question in 누구인지도 안다.
                    # In 와도, 왔는데도 and 올지도 모른다 it does not.
                    report = {"자고", "ㄴ다고", "는다고", "다고", "라고", "으라고", "냐고", "느냐고"}
                    if form == "만":
                        if (token.morphology.get("EmbeddedQuestion") == "Yes"
                                and before.form.translate(_JAMO) in {"는지", "은지", "ㄴ지", "을지", "ㄹ지"}):
                            # 누가 오는지만 확인해요 limits the whole question.
                            # Contrast the single connective -지만 in 오지만.
                            return (last.tag, last.form) == ("JX", "만") and any(
                                b.role == "limited_question" for b in match.bindings
                            )
                        if before.form.translate(_JAMO) not in report and before.form != "지":
                            return False
                    elif before.form.translate(_JAMO) in {"을지", "ㄹ지"}:
                        # 어디로 갈지도 정했다 can add a second decision.
                        return self.auxiliary_heads.get(token.end + 1) != word
                    elif before.form.translate(_JAMO) not in {"는지", "은지", "ㄴ지", "게"}:
                        return False
                elif before.tag == "ETN" and before.form == "기":
                    # The auxiliaries in 듣기만 하다 and 듣기도 하다
                    # take the whole nominalised predicate.
                    if any(w.start == token.end + 1 and w.morphemes and w.morphemes[0].form == "하"
                           and w.morphemes[0].tag in {"VX", "VV"} for w in self.tokens.values()):
                        return False
            if last.tag in {"EF", "JX"} and last.form == "요" and len(token.morphemes) > 1:
                # The reply marker in 친구는요? preserves the topic.
                inner = token.morphemes[-2]
                return inner.tag == tag and inner.form.translate(_JAMO) in endings
            # In the subject/complement family some uses of 되다 are
            # analysed as JKC. The course rules distinguish the change of role.
            return last.form.translate(_JAMO) in endings and (last.tag == tag or (tag == "JKS" and last.tag == "JKC"))
        if form == "-았/었었-":
            return "".join(m.form for m in token.morphemes if m.tag == "EP").endswith(("었었", "았었", "였었"))
        if form == "-기 전에":
            return last.tag == "ETN" and last.form == "기"
        if form == "-으려는/려는":
            # Contrast the imminent change in 비가 오려는 것 같다
            # with a deliberate plan in 한국에 오려는 사람.
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            return not (
                token.morphemes
                and token.morphemes[0].form in {"오", "내리", "그치", "뜨", "지", "불", "터지", "시작"}
                and re.search(r"(?:비|눈|해|달|바람|폭풍|태풍|장마)(?:이|가|은|는)\s*$", before)
            )
        if form == "-는 편이다" and any(b.role == "note" for b in match.bindings):
            # Habits are sometimes recorded without the copula in
            # notes. A bare 편 inside a phrase could instead mean a
            # side, a team, or one instalment of a series.
            note = next(b for b in match.bindings if b.role == "note")
            nominal = self.tokens[note.start]
            return (bool(nominal.morphemes) and nominal.morphemes[0].tag == "NNB"
                    and re.match(r"(?:$|\n)", self.source.text[note.end:]) is not None)
        if form == "-기" and "judgement" in definition.roles:
            if any(b.role == "label" for b in match.bindings):
                # A heading or list item may stand alone. The same
                # ending is part of a larger construction in 읽기 전에.
                return (last.tag == "ETN" and last.form == "기"
                        and re.match(r"(?:$|[.,?!\n:·/]|[ \t]{2,})", self.source.text[token.end:]) is not None)
            return any(m.tag == "ETN" and m.form == "기" for m in token.morphemes)
        if form == "아/야":
            # In a direct address the vocative particle attaches to a
            # nominal. Neither 좋아, nor 아니야, is a name.
            return last.tag == "JKV" and last.form in {"아", "야"} and token.morphology.get("Nominal") == "Yes"
        if form in {"-으니/니", "-으니까/니까"} and token.text in {"테니", "테니까"}:
            return False  # 터 + 이 + 니 forms the second half of -(으)ㄹ 테니.
        if form in {"-으니/니", "-으니까/니까"}:
            # Kiwi sometimes labels the end of a quoted intimate
            # question as EC, as in “잘 지냈니?” 하고 물었다.
            if (token.morphology.get("EC") not in form[1:].split("/")
                    or self.source.text[token.end:].startswith(("?", "？"))):
                return False
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            after = _BOUNDARY.split(self.source.text[token.end:])[0]
            # The same clauses can be linked with the short or long ending.
            # Distinguish an observation from grounds for a request or decision.
            discovery = "observed" in definition.roles or "experience" in definition.roles
            # 비가 오니까 쉴까 해요 presents a reason for a plan.
            # Avoid deciding by the surface string 까 alone, as in
            # 밖에 나오니까 벌써 이렇게 어두울까 싶었어요.
            plan = self.tokens.get(token.head_start)
            if plan and plan.morphology.get("EC") in {"을까", "ㄹ까"}:
                intent = self.tokens.get(plan.head_start)
                if (intent and token.end < plan.start and plan.end + 1 == intent.start
                        and plan.morphology.get("Predicate") in {"VV", "XSV"}
                        and "Past" not in plan.morphology
                        and intent.text in {"해", "해요", "합니다", "한다", "했어", "했어요", "했다", "했습니다", "하려고요"}):
                    return not discovery
            if (token.morphemes[0].form == "하" and token.morphemes[0].tag == "VX"
                    and any(w.end + 1 == word and w.morphology.get("EC") in {"아야", "어야", "여야"}
                            for w in self.tokens.values())):
                # 지켜야 하니까 is an obligation offered as grounds, even
                # when the consequent is a declarative prohibition.
                return not discovery
            return observation_after_ni(token, before, after) is discovery
        if form == "-이야/야" and token.morphology.get("Copula"):
            return not self.source.text[token.end:].startswith((",", "，"))
        if form == "이나/나":
            # A quantity + 이나/JX ('as many as') is not a noun list.
            if focus := token.morphology.get("Focus"):
                return {
                    "LargeAmount": "large_quantity", "FreeChoice": "unrestricted",
                    "OpenAmount": "estimate", "Inclusive": "inclusive",
                }.get(focus) in definition.roles
            other = self.tokens[max(b.start for b in match.bindings)]
            return last.form in {"이나", "나"} and last.tag in {"JC", "JX"} and (
                not other.morphemes or (other.morphemes[0].tag in _NOMINALS
                                        and not any(m.tag in {"XSA", "XSV"} for m in other.morphemes))
            )
        if form == "-아/어도":
            # 해도 될까요? is permission. In 해도 환불이 될까요?
            # 되다 has an independent subject and the first event is
            # a concessive condition, even if both end in 될까요.
            following = self.tokens.get(token.end + 1)
            if (following and following.morphemes and following.morphemes[0].form == "되"
                    and following.morphemes[0].tag in {"VV", "VX"}):
                return False
            return last.tag == "EC" and last.form in {"아도", "어도", "여도"}
        if form == "이라도/라도":
            reading = token.morphology.get("RadoRole")
            if "option" in definition.practice:
                return reading == "Alternative"
            return reading == ("Minimum" if "minimum" in definition.practice else "Concession")
        if form == "-아야지/어야지" and "self" in definition.roles:
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            return not re.search(r"(?:^|\s)(?:네가|니가|너(?:는|도|부터)?|넌|당신(?:이|은|도)?)\s", before)
        if form == "-아야지/어야지" and "listener" in definition.roles:
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            return not re.search(r"(?:^|\s)(?:제가|저[는도]|내가|나(?:는|도|부터)|난)\s", before)
        if form == "-을까/ㄹ까 보다":
            tail = self.tokens[max(b.start for b in match.bindings)]
            # A continuing 봐 introduces a precaution. With a final 봐요
            # distinguish a prospective choice from a feared outcome.
            if not tail.morphemes:
                return "consider" in definition.roles
            if (tail.morphemes[0].form != "보" or tail.morphemes[0].tag != "VX"
                    or last.form.translate(_JAMO) not in {"ㄹ까", "을까"}):
                return False
            part = tail.morphemes[-1]
            if part.tag not in {"EF", "EC"}:
                return False
            before = _BOUNDARY.split(self.source.text[:word])[-1]
            # 있다 can mean choosing to stay somewhere (저는 집에
            # 있을까 봐요) or an unwelcome existence (벌레가 있을까 봐요).
            stay = (token.morphemes[0].form == "있" and re.search(r"(?:에|서)\s*$", before)
                    and not re.search(r"\S+[이가]\s", before))
            feared = (
                part.tag == "EC" or (token.morphology.get("Predicate") in {"VA", "XSA", "VCN", "VCP"} and not stay)
                or token.morphology.get("Past") == "Yes"
                or any(p.form in {"늦", "다치", "깨지", "떨어지", "막히", "넘어지", "잃어버리", "상하"}
                       for p in token.morphemes)
                or re.search(r"(?:^|\s)(?:비|눈|바람)(?:가|이)?\s*$", before) is not None
            )
            return feared == ("risk" in definition.roles)
        if form == "해요":
            return (last.tag == "EF" and last.form in {"어요", "여요"}
                    and len(token.morphemes) >= 2 and token.morphemes[-2].form.endswith("하"))
        if form == "-아요/어요":
            if token.morphemes[0].tag == "VCN":
                # 아니다 allows 아니에요 as well as 아니어요. In a
                # self-correction it can occur without a nominal complement.
                return (
                    "correction" in definition.practice and last.tag == "EF"
                    and last.form in {"에요", "어요"} and token.text in {"아니에요", "아니어요"}
                )
            if last.tag != "EF" or last.form not in {"아요", "어요", "여요"}:
                return False
            if any(m.tag in {"EP", "VCP", "VCN"} for m in token.morphemes):
                return False
            if len(token.morphemes) >= 2 and token.text.endswith("해요") and token.morphemes[-2].form.endswith("하"):
                return False
            # 긷다 and 길다 both give 길어요. 있다 also has a verbal
            # reading for 'stay', including in locative statements.
            stative = (token.pos == "ADJ" or token.morphemes[0].form in {"있", "없"}
                       or token.morphology.get("Predicate") == "VA" and token.morphemes[-1].tag == "SF")
            return stative == ("predicate" in definition.practice)
        if form == "-게":
            role = "Manner" if "manner" in definition.practice else "Aim"
            # The adverbial -게 is still present underneath focus in
            # 늦게까지 and 그렇게도. Require both the analysis of
            # the stem and the actual connective before the particle.
            link = token.morphemes[-2] if (
                len(token.morphemes) > 2 and role == "Manner"
                and last.tag == "JX" and last.form in {"도", "까지"}
            ) else last
            return link.tag == "EC" and link.form == "게" and token.morphology.get("ResultLink") == role
        if form == "-고자":
            return last.tag == "EC" and last.form == "고자"
        if form == "-으려고/려고":
            if last.tag != "EC" or last.form not in {"으려고", "려고"}:
                return False
            # With immediately following 하다 the speaker states a plan.
            # An independent predicate supplies the purpose clause reading.
            following = next((w for w in self.reading.tokens if w.start >= token.end), None)
            if following and following.morphemes:
                verb = following.morphemes[0]
                if verb.form == "하" and verb.tag in {"VV", "VX"}:
                    return False
        if form == "-고도":
            return token.pos in {"VERB", "AUX"} and any(
                m.tag == "EC" and m.form in {"고", "고도"} for m in token.morphemes
            )
        if form == "이고/고":
            if "first" in definition.practice:
                return token.morphology.get("Copula") == "Yes" and token.morphology.get("EC") == "고"
            hosts = (self.tokens[b.start] for b in match.bindings if b.role in definition.practice)
            return all(t.morphology.get("Copula") == "Yes" and t.morphology.get("EC") == "고" for t in hosts)
        if form == "-도록":
            role = "Duration" if "interval" in definition.practice else "Aim"
            return last.form == "도록" and token.morphology.get("ResultLink") == role
        if form == "-는다/ㄴ다":
            return last.tag == "EF" and last.form.translate(_JAMO) in {"ㄴ다", "는다"}
        if _SENSE_FAMILIES.get(form) == "-지요":
            # -어야죠 expresses an obligation. 시 in 시지요 may instead
            # be the time noun 시 followed by a copula.
            if last.tag == "EF" and last.form not in {"지요", "죠"}:
                return False
            if form == "-으시지요/시지요":
                return any(p.tag == "EP" and p.form in {"시", "으시"} for p in token.morphemes)
        if (form == "-으려고 하다/려고 하다" and "contracted" in definition.roles
                and any(b.role == "contracted" for b in match.bindings)):
            return contracted_intention(token, "는데")
        if form == "-으려다가/려다가":
            return contracted_intention(token, "다가")
        if form == "-다가":
            return (not contracted_intention(token, "다가") and token.morphology.get("Past") != "Yes"
                    and last.tag == "EC" and last.form == "다가")
        if form == "-을까/ㄹ까 하다":
            return token.morphology.get("Past") != "Yes" and not self.source.text[
                max(b.end for b in match.bindings):
            ].startswith(("?", "？"))
        if form in _AUXILIARIES:
            if form == "-아/어 드리다" and token.morphology.get("Benefactive") == "Humble":
                return len(match.bindings) == 1
            if last.tag != "EC" or (
                last.form not in _AUXILIARIES[form] and not (last.form == "여" and "어" in _AUXILIARIES[form])
            ):
                return False
            if form in {"-아/어 보다", "-아/어 보이다"}:
                # 보이다 after a property describes an appearance.
                # In 지워져 보이지 않다, 보이다 has its own meaning
                # ("be visible"). Neither use is the auxiliary 보다.
                tail = self.tokens[max(b.start for b in match.bindings)].morphemes
                if not tail:
                    return False
                category = token.morphology.get("Predicate")
                if form == "-아/어 보이다":
                    return (category in {"VA", "XSA"} and tail[0].form == "보이"
                            and tail[0].tag in {"VV", "VX"})
                return category in {"VV", "XSV", "VX"} and (tail[0].form, tail[0].tag) == ("보", "VX")
            if form == "-게 하다":
                tail = self.tokens[max(b.start for b in match.bindings)].morphemes
                if "effect" in definition.practice and token.text == "있게":
                    # A change to an object can make an action possible
                    # (글자를 키워 읽을 수 있게 했다). Preserve a
                    # competing permission reading for an explicit actor.
                    return any(p == token.start for _, _, p in self.su)
                link = "Effect" if "effect" in definition.practice else "Causative"
                return (token.morphology.get("ResultLink") == link and bool(tail)
                        and tail[0].form == "하" and tail[0].tag in {"VV", "VX"})
            if form in {"-아/어 오다", "-아/어 가다"}:
                # A following lexical verb of motion is not evidence of
                # a continuing action. Also exclude homographs like 값.
                tail = self.tokens[max(b.start for b in match.bindings)].morphemes
                return bool(tail and tail[0].tag == "VX" and tail[0].form == form[-2])
            if form == "-게 되다":
                # 어떻게 됐어요? asks how things turned out. It supplies
                # no action for the change of circumstances construction.
                return token.morphology.get("ResultLink") == "Change"
        if form == "-드리다":
            formation = korean_derivation(token)
            return formation is not None and formation.suffix == "드리다"
        if form in {"-하다", "-되다"}:
            expected = "XSA" if derivation_pos(definition) == "adjective" else "XSV"
            if expected == "XSV":
                formation = korean_derivation(token)
                return formation is not None and formation.suffix == form[1:] and formation.pos == "verb"
            return any(p.tag == expected and p.form == form[1] for p in token.morphemes)
        if _SENSE_FAMILIES.get(form) == "-는데":
            if token.morphology.get("ReportedLink"):
                return False
            if token.text == "텐데" and token.morphemes[0].form == "터":
                return False
            # In a request Kiwi may parse 는데 as 는 + 데 + 에. Preserve
            # the independent connective reading in the dependency parser.
            if last.tag == "EC" and last.form.translate(_JAMO) in {"는데", "은데", "ㄴ데"}:
                return True
            # 찾는데 길 좀 알려 주실래요? can receive a nominal
            # analysis (찾+는+데+에). The independent KAIST lemma,
            # joined spelling and a following request support the link.
            independent = next(t for t in self.source.tokens if t.start == word)
            if not (independent.lemma or "").endswith("+는데"):
                return False
            if (independent.tag or "").endswith("ecs"):
                return True
            return (
                token.text.endswith("는데") and (independent.tag or "").endswith("+etm")
                and [p.tag for p in token.morphemes[-3:]] == ["ETM", "NNB", "JKB"]
                and "request" in definition.roles
                and bool(re.search(r"주(?:세|실|시|겠)|부탁|궁금", _BOUNDARY.split(self.source.text[token.end:])[0]))
            )
        return True

    def resolve_senses(
        self, matches: list[DependencyMatch], graph: ProviderGraph,
    ) -> tuple[list[DependencyMatch], list[AmbiguousSkill]]:
        """Compete only within one form at one practice span. Preserve nested forms."""
        buckets = defaultdict(list)
        selected = []
        unresolved = []
        seen = set()
        for match in matches:
            definition = graph.definition(match.concept_ref)
            family = _SENSE_FAMILIES.get(definition.text)
            match = self.practice_match(match, definition)
            words = [b for b in match.bindings if b.role in definition.practice]
            # A surface rule and a morpheme rule can independently find
            # 마실 in 마실 시간. Count one reading when their roles bind the
            # same material and explain precisely the same dependencies.
            key = (
                match.concept_ref,
                tuple(sorted((
                    b.start, b.end, b.head_start, b.concept_ref or "", b.role in definition.practice,
                    b.role in definition.coverage_anchors,
                ) for b in match.bindings)),
                match_covered_edges(match, graph),
            )
            if key in seen:
                continue
            seen.add(key)
            if not family or not words:
                selected.append(match)
                continue
            buckets[family, min(b.start for b in words), max(b.end for b in words)].append(match)
        text = self.source.text
        for (family, start, end), options in sorted(buckets.items()):
            refs = {m.concept_ref for m in options}
            before = _BOUNDARY.split(text[:start])[-1]
            stop = _BOUNDARY.search(text, end)
            after = text[end:stop.end() if stop else None]
            roles = {b.role for m in options for b in m.bindings}
            predicate = self.tokens[start]
            if family == "-게 하다":
                role = _causative_role(before, after, self._beneficiary(predicate, before))
            elif family == "-는데":
                role = _connective_role(predicate, before, after, self.reading.tokens)
            else:
                role = _context_role(family, predicate, before, after)
            if len(refs) == 1:
                # The fallback event role can match *any* second predicate.
                # A narrative sequence by itself does not establish contrast.
                if family == "-는데" and "event" in roles and role != "event":
                    continue
                # A past state or a long-running activity alone does
                # not imply that someone interrupted an action.
                if family == "-던" and "habit" not in roles and "state" not in roles:
                    stative = predicate.pos == "ADJ" or any(
                        p.tag.startswith("VV") and p.form in {"원하", "알", "모르", "바라"}
                        for p in predicate.morphemes
                    )
                    if stative or re.search(r"(?:년|개월|달|주일)\s*동안\s*$", before):
                        continue
                selected.extend(options)
                continue
            preferred = [m for m in options if any(b.role == role for b in m.bindings)]
            if len({m.concept_ref for m in preferred}) == 1:
                selected.extend(preferred)
            else:
                unresolved.append(AmbiguousSkill(start=start, end=end, text=text[start:end], candidate_refs=tuple(sorted(refs))))
        # At the same position show a construction before its inflection.
        def span_order(m: DependencyMatch) -> tuple[int, int]:
            b = [w for w in m.bindings if w.role in graph.definition(m.concept_ref).practice] or m.bindings
            return min(w.start for w in b), -max(w.end for w in b)

        selected.sort(key=span_order)
        return selected, unresolved


def _independent_endings(word: AnalysisToken, forms: set[str]) -> Iterator[str]:
    """Require evidence for an inner particle or ending hidden by an outer match.

    시간 in 한 시간 is a count. 한 시간이나 adds a focus particle.
    Likewise, the topic in 집에는 doesn't explain the location and the
    derivation in 신청할까요 doesn't account for the question. Use only
    observed morphemes. Whole entries have already been handled above.
    """
    parts = word.morphemes
    contraction = word.morphology.get("ShortReport")
    if word.morphology.get("GoAspect") and parts[0].form == "계시" and "-고 계시다" not in forms:
        yield "계시/VX"
    if contraction and not forms.intersection(_REPORT_FORMS.get(contraction, ())):
        yield f"{word.text}/ShortReport"
    linked = reported_connective(word)
    # A challenge such as 연다니요? can be segmented as reported
    # speech with silent 하. Its matched question already explains the
    # report. A declarative -다니, by itself, does not explain it.
    echo = "-다니요/라니요" in forms and word.text.endswith(("다니요", "라니요"))
    if linked and linked[1] not in forms and not echo:
        yield f"{word.text}/EC"
    for index, p in enumerate(parts):
        if index == 0:
            continue
        value = p.form.translate(_JAMO)
        if p.tag in {"JKB", "JC", "JKS", "JKO", "JX"}:
            if value in {"요", "이요"}:
                value = "요"
                if linked and linked[1] in forms and word.text.endswith(("다는데요", "라는데요")):
                    continue
            elif value == "ㄹ로":
                value = "로"
            elif value in {"ㄴ", "ㄹ"} or (value == "게" and p.tag == "JKB"):
                continue
            # A rewritten contraction, e.g. 게 from 것이, has no literal
            # particle boundary. The construction must prove it instead.
            if not p.start or word.text[p.start:p.end] != p.form:
                continue
            if value in {"이", "가", "을", "를"} and not (
                forms <= {"고유어 수 + 단위 명사", "-들", "-님", "-장", "명사 + 명사"}
            ):
                continue
            if value in {"에", "에서", "에게", "한테", "께", "께서", "으로", "로", "과", "와",
                         "하고", "이나", "나", "이랑", "랑", "까지", "부터", "마다",
                         "만", "도", "은", "는", "요", "이", "가", "을", "를"}:
                if not any(value in form for form in forms):
                    yield f"{p.form}/{p.tag}"
        if p.tag == "EP" and value in {"시", "으시"} and not any(
            "시" in f or "십" in f or "세" in f for f in forms
        ):
            yield f"{p.form}/EP"
        if p.tag == "ETN" and value == "기" and not any("기" in f for f in forms):
            yield "기/ETN"
        if p.tag == "EC" and value in {"고", "면", "으면", "니까", "으니까", "는데", "은데", "ㄴ데", "지만", "게", "도록",
                                       "려고", "으려고", "아서", "어서", "여서", "다고", "라고"}:
            if contraction and index == len(parts) - 3:
                continue
            if linked:
                last = len(parts) - (2 if parts[-1].tag == "JX" else 1)
                if index == last or (
                    index == last - 2 and parts[index + 1].form == "하"
                    and parts[index + 1].start == parts[index + 1].end
                ):
                    continue
            if (value in {"니", "니까"} and word.text in {"테니", "테니까"}
                    and "-을/ㄹ 테니" in forms):
                continue
            if value == "ㄴ데" and word.text == "텐데" and "-을/ㄹ 텐데" in forms:
                continue
            if (value in {"ㄴ데", "은데"} and "-는데요" in forms and index + 2 == len(parts)
                    and (parts[-1].tag, parts[-1].form) == ("JX", "요")):
                # 사람인데요 and 좋은데요 are copular and descriptive
                # forms of the same sentence-final construction.
                continue
            if (value in {"려고", "으려고"} and "-으려다가/려다가" in forms
                    and contracted_intention(word, "다가")):
                continue
            if value in {"어서", "여서"} and (
                (word.text.startswith("대해서") and "에 대하여" in forms)
                or (word.text.startswith("관해서") and "에 관하여" in forms)
                or (word.text in {"통해서", "통하여서"} and "을/를 통해" in forms)
                or (parts[index - 1].tag == "VCP" and "이라서/라서" in forms)
                or (parts[0].form == "위하" and "-기 위해" in forms)
            ):
                continue
            if value == "면" and "에 비하여/에 비해" in forms and parts[0].form == "비하":
                continue
            if value == "여서":
                value = "해서"
            if not any(value in form for form in forms):
                if value == "어서" and "-고 나다" in forms and parts[0].form == "나":
                    continue
                yield f"{p.form}/EC"
        if p.tag == "EF" and value in {"ㄹ게요", "을게요", "ㄹ까요", "을까요", "ㄹ래요", "을래요"}:
            if value == "ㄹ까요" and "-아/어도 되다" in forms and parts[0].form == "되":
                continue
            if not any(value[1:] in form for form in forms):
                yield f"{p.form}/EF"


def _context_role(form: str, predicate: AnalysisToken, before: str, after: str) -> str | None:
    """Use local grammatical cues only when they distinguish the candidate roles."""
    if form == "-관":
        # 예술관 can be a view of art (觀) or an arts centre (館).
        if re.search(r"의\s*$", before) and re.search(r"뚜렷|분명|확립|바뀌|형성|가치|드러", after):
            return "outlook"
        if re.search(r"(?:세대|작가|사상가|학자|시인|개인|그들)의\s*$", before) and re.search(r"비교|연구|분석|이해", after):
            return "outlook"
        if predicate.text.endswith(("관에서", "관으로", "관에")) and re.search(r"방문|가요|들어|만나|전시|행사", after):
            return "facility"
        return None
    if form == "-던":
        # The habit role requires an overt frequency marker. The otherwise
        # identical two-word pattern is insufficient to assert an interruption.
        return "habit"
    if form == "-지요":
        # Joint invitations need an action. Descriptions, past events and
        # confirmation questions keep the punctuation-constrained reading.
        past = any(p.tag == "EP" and p.form in {"었", "았", "였"} for p in predicate.morphemes)
        if after.endswith(("?", "？")) or past or (predicate.morphemes and predicate.pos == "ADJ"):
            return "end"
        if re.search(r"(?:^|\s)(?:같이|함께|다들)\s", before):
            return "company"
        if re.search(r"(?:^|\s)(?:우리|저희)\s", before):
            return "end" if re.search(r"(?:우리|저희)\s+\S+[은는이가]\s", before) else "company"
    return None


def _connective_role(
    predicate: AnalysisToken, before: str, after: str, words: list[AnalysisToken],
) -> str | None:
    """Read the clause following -는데, leaving ordinary narration uncredited."""
    if re.search(r"주세요|주실|주겠|까요|궁금|되나요|돼요\?|부탁|혹시\s", after):
        return "request"
    # A negative consequence inside a later hypothetical does not establish
    # a contrast between the initial clauses.
    clause = after
    following = []
    for word in words:
        if word.start < predicate.end:
            continue
        if word.start >= predicate.end + len(after):
            break
        if (any(p.tag == "EC" and p.form.endswith(("다면", "라면")) for p in word.morphemes)
                or (not word.morphemes and word.text.endswith("다면"))):
            clause = after[:word.start - predicate.end]
            break
        following.append(word)
    parts = [m for t in following for m in t.morphemes]
    # 다르다 → 달랐다 and 모르다 → 몰랐다 lose the literal stem.
    # A verb such as 없애다 contains 없 but does not mean "be absent".
    stems = {m.form for m in parts if m.tag.startswith(("V", "XS"))}
    negative = bool(stems & {"없", "않", "다르", "모르", "못하"}) or any(
        not t.morphemes and re.search(r"없(?!애|앴)|않|다르|달랐|모르|몰랐", t.text) for t in following
    )
    contrast = negative or any(p.form == "없이" and p.tag == "MAG" for p in parts) or re.search(
        r"그런데|오히려|그래도|그대로|여전히|아직|반대|반면|(?:^|\s)(?:또|못|안)\s"
        r"|(?:지금|요즘|이번)은|(?:올해|이제)는|(?:^|\s)하지만", clause,
    )
    if after.endswith(("?", "？")) and not contrast:
        return "request"
    # Short negation can precede the verb attached to an auxiliary
    # (안 해 봤는데). Keep the window within the immediate predicate.
    negated = re.search(r"(?:^|\s)(?:못|안)\s*$|수는\s*$", before)
    if predicate.morphemes and predicate.morphemes[0].tag == "VX":
        negated = negated or re.search(r"(?:^|\s)(?:못|안)\s+\S+\s*$", before)
    if contrast or negated or predicate.text.startswith(("않는데", "없는데")):
        return "event"
    if re.search(r"옛날|예전|처음|작년", before) and re.search(r"지금|현재|요즘|올해", clause):
        return "event"
    if (re.search(r"(?:언제나|항상|보통|평소|매일)", before) and re.search(r"(?:오늘|어제|이번)은", clause)
            or re.search(r"(?:아침|오전)에는", before) and re.search(r"(?:저녁|오후)에는", clause)):
        return "event"
    if (predicate.pos == "ADJ" and re.search(r"[은는]\s", before)
            and re.search(r"[은는]\s", clause) and any(t.pos == "ADJ" for t in following)):
        return "event"
    if re.search(r"(?:줄|거라고)\s+알았는데$", before + predicate.text):
        return "event"
    # Paired topics, quantities or time frames make the comparison
    # explicit, even with action verbs (낮에는 ... 밤에는).
    if (re.search(r"(?:에는|에서는|첫째는|둘째는)\s", before)
            and re.search(r"(?:에는|에서는|첫째는|둘째는)\s", clause)):
        return "event"
    if (re.search(r"(?:처음|지난[달주]|그때)(?:에는|엔|은)?\s", before)
            and re.search(r"(?:이제|지금|나중에|결국)\s", clause)):
        return "event"
    restriction = any(p.tag == "JX" and p.form == "만" for p in parts)
    if (restriction and re.search(r"(?:원|장|명|개|병|봉지|시간)(?:을|를|이나|씩)?\s*", before)
            and any(p.tag in {"NR", "SN", "MM"} for p in parts)):
        return "event"
    if re.search(r"(?:^|\s)(?:잘못|생각보다|예상보다|뜻밖에|의외로|다행히)\s", clause):
        return "event"
    # Compare named qualities, including XSA predicates such as
    # 부족하다. The bare suffix 하 alone gives no such evidence.
    if (re.search(r"(?:잘하|있|같|좋|충분하|구수하|같았|열심히\s*하)\S*데$", before + predicate.text)
            and (stems & {"어렵", "모자라", "강하", "찢어지", "세"}
                 or any(a.form in {"강", "부족"} and b.tag in {"XSA", "XSV"} for a, b in pairwise(parts)))):
        return "event"
    if re.search(r"(?:기는|긴)\s*하는데$", before + predicate.text):
        return "event"
    # A problem arising or a restriction encountered when trying to act
    # supplies an unexpected outcome. Intention alone is just background.
    if any(p.form in {"문제", "오해", "고장", "사고", "오류"} and p.tag == "NNG" for p in parts) and stems & {
        "생기", "나오", "일어나", "나",
    }:
        return "event"
    if "놓치" in stems and (re.search(r"(?:려고|야|일찍)\s", before) or "려고" in predicate.text):
        return "event"
    if "닫히" in stems and re.search(r"(?:찾|가|오|방문|도착).{0,4}는데$", predicate.text):
        return "event"
    if re.search(r"(?:려고\s*하|고\s*싶었)는데$", before + predicate.text):
        if restriction and any(p.form in {"더라", "더라고요", "었", "았"} for p in parts):
            return "event"
    # A report after a question or encounter, or an event during
    # an ongoing action, establishes a setting rather than a conflict.
    if (contracted_intention(predicate, "는데")
            or any(t.morphology.get("Evaluation") == "Plausible" for t in following)
            or re.search(r"고\s*있(?:었)?는데$", before + predicate.text)
            or re.search(r"(?:전화|연락|문자|소식)(?:이|가)\s", clause) and "오" in stems):
        return "request"
    if (predicate.morphology.get("Past") == "Yes" and (
        any(t.morphology.get("ShortReport") for t in following)
        or any(p.form in {"냐고", "느냐고", "으냐고"} for p in parts)
        or any(p.form in {"던데", "던데요"} and p.tag in {"EC", "EF"} for p in parts)
    )):
        return "request"
    # A visit or encounter sets the scene for a first-hand observation.
    # Contrast cues above take precedence, e.g. 갔는데 아무도 없더라.
    if (predicate.morphology.get("Past") == "Yes" and any(p.tag == "EF" and p.form in {"더라", "더라고요"} for p in parts)
            and any(p.form in {"가", "오", "들르", "만나", "도착", "보", "방문", "찾아가"} for p in predicate.morphemes)):
        return "request"
    if (re.search(r"따라\s|때문에\s|너무\s", clause)
            or any(w.text.startswith(("걱정이", "궁금하", "궁금해")) for w in following)):
        return "request"
    return None


def _causative_role(before: str, after: str, beneficiary: bool) -> str | None:
    """Distinguish explicit choice from a directive, abstaining on conflicts."""
    clause = re.split(r"[,，]|(?:지만|는데|려고|니까|해서)\s", before)[-1]
    permission = beneficiary or re.search(r"마음대로|자유롭게|원하는|원하면|뜻대로|허락", clause)
    requirement = re.search(r"억지로|강제로|의무|전원(?:에게|한테)|반드시|무조건|명령", clause)
    if permission or requirement:
        if permission and requirement:
            return None
        return "allow" if permission else "cause"
    # A participant taking the initiative or requesting permission.
    if (re.search(r"[이가]\s+(?:\S+[을를]\s+)?(?:직접|스스로)\s*$", clause)
            or re.match(r"\s*주(?:세|시|실|셨|십)", after)):
        return "allow"
    # A causer and an overt group of affected participants, or an order
    # for a recipient to repeat an action. A person's job title is no cue.
    if re.search(r"[이가은는]\s+(?:\S+\s+)*\S+들을\s*$|(?:에게|한테)\s.*다시\s|[은는]\s+모두\s+\S+[을를]\s", clause):
        return "cause"
    if re.search(r"[이가은는]\s+\S+(?:에게|한테)\s+.*(?:한|두|세|네|다섯|여섯|\d+)\s*(?:번|회|바퀴|장|쪽|시간|분)\s*$", clause):
        return "cause"
    return None
