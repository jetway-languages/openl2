"""Korean open-world analysis on injected token facts. No NLP install is required."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.korean_analysis import KoreanInterpretation
from openl2.courses.korean_morphology import Morpheme, enrich_korean, with_morphemes
from openl2.courses.korean_numbers import GROUPED_COUNT_TOKEN, number_reading
from openl2.courses.korean_word_forms import korean_inflection, korean_stem_evidence
from openl2.courses.libraries import load_library, validate_skill_examples
from openl2.courses.linguistic_analysis import AnalysisToken, AnalyzerIdentity, LinguisticAnalysis, TextAnalyzer
from openl2.courses.passage_analysis import analyze_passage
from openl2.courses.site import render_analysis_report_html


@pytest.fixture(scope="module")
def korean():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "ko-kr")
    return ProviderGraph(source.compile())


def _word(text, pos, *parts, lemma=None, tag=None):
    return AnalysisToken(
        text=text, start=0, end=len(text), pos=pos, lemma=lemma or text, tag=tag,
        morphemes=tuple(Morpheme(*p) for p in parts),
    )


def _sentence(*words):
    text = ""
    tokens = []
    for w in words:
        if text and w.pos != "PUNCT":
            text += " "
        tokens.append(w.model_copy(update={"start": len(text), "end": len(text) + len(w.text)}))
        text += w.text
    return LinguisticAnalysis(text=text, tokens=tokens)


def _read(graph, *words, prepared=None, legacy=False):
    return analyze_passage(
        graph.inventory, _sentence(*words), graph=graph, legacy_coverage=legacy,
        prepared=None if prepared is None else {graph.resolve_ref(k) for k in prepared},
    )


def _skills(graph, report):
    return [graph.concepts[m.concept_ref].authoring_id for m in report.matched_skills]


def _parsed_korean(*arcs):
    source = _sentence(*(w for w, _, _ in arcs))
    for token, (_, relation, parent) in zip(source.tokens, arcs, strict=True):
        token.dependency, token.head_start = relation, source.tokens[parent].start
    source.analyzer = AnalyzerIdentity(engine="spacy", engine_version="3", model="ko", model_version="1", config_digest="k")
    return source


def test_korean_conjecture_preserves_the_setting_and_the_time_of_the_event(korean):
    snow = _word("눈이", "NOUN", ("눈", "NNG", 0, 1), ("이", "JKS", 1, 2))
    for surface, ending, expected, other in [
        ("오는", "는", "ko-seems-now", "ko-seems-done"),
        ("온", "ᆫ", "ko-seems-done", "ko-seems-now"),
    ]:
        event = _word(surface, "VERB", ("오", "VV", 0, 1), (ending, "ETM", len(surface) - 1, len(surface)), lemma="오+" + ending)
        source = _parsed_korean(
            (_word("밖에", "NOUN", ("밖", "NNG", 0, 1), ("에", "JKB", 1, 2)), "advcl", 2),
            (snow, "nsubj", 2),
            (event, "ROOT", 2),
            (_word("것", "NOUN", ("것", "NNB", 0, 1)), "aux", 2),
            (_word("같아요", "ADJ", ("같", "VA", 0, 1), ("아요", "EF", 1, 3), lemma="같+아요"), "fixed", 3),
        )
        place, _, action, noun, final = KoreanInterpretation(source).tokens.values()
        assert (place.dependency, place.head_start) == ("obl", action.start)
        assert (action.dependency, action.head_start) == ("acl", noun.start)
        assert (noun.dependency, noun.head_start) == ("nsubj", final.start)
        assert (final.dependency, final.head_start) == ("ROOT", final.start)
        readings = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
        assert expected in readings and other not in readings


def test_korean_ability_can_be_the_content_of_a_question(korean):
    source = _parsed_korean(
        (_word("갈", "VERB", ("가", "VV", 0, 1), ("ᆯ", "ETM", 0, 1), lemma="가+ᆯ"), "ccomp", 3),
        (_word("수", "NOUN", ("수", "NNB", 0, 1)), "aux", 0),
        (_word("있는지", "ADJ", ("있", "VA", 0, 1), ("는", "ETM", 1, 2), ("지", "NNB", 2, 3)), "fixed", 1),
        (_word("궁금해요", "ADJ", ("궁금", "NNG", 0, 2), ("하", "XSA", 2, 3), ("어요", "EF", 2, 4)), "ROOT", 3),
    )
    readings = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    assert {"ko-can", "ko-embedded-unknown"} <= set(readings)
    assert "ko-elapsed" not in readings
    assert source.tokens[2].morphemes[-1].tag == "NNB"


@pytest.mark.parametrize(("form", "tag", "modal"), [
    ("수", "NNB", True),
    ("수도", "NNG", False),
])
def test_modal_head_requires_dependent_noun_and_prospective_modifier(korean, form, tag, modal):
    verb, _, state = _ability()
    parts = [("수", tag, 0, 1), ("도", "JX", 1, 2)] if modal else [(form, tag, 0, len(form))]
    noun = _word("수도", "NOUN", *parts)
    source = _parsed_korean((verb, "acl", 1), (noun, "nsubj", 2), (state, "ROOT", 2))
    parsed = KoreanInterpretation(source)
    assert (parsed.tokens[0].dependency == "ROOT") == modal
    if modal:
        assert [w.dependency for w in parsed.tokens.values()] == ["ROOT", "aux", "fixed"]
    result = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    assert ("ko-possible-outcome" in result) == modal
    assert "ko-can" not in result


def test_modal_report_follows_actual_embedded_question():
    action, bound, _ = _ability()
    question = _word("있는지", "ADJ", ("있", "VA", 0, 1), ("는지", "EC", 1, 3))
    ask = _word("물어보라고", "VERB", ("물어보", "VV", 0, 3), ("라고", "EC", 3, 5))
    report = _word("했어요", "VERB", ("하", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3))
    source = _parsed_korean((action, "ccomp", 4), (bound, "aux", 0), (question, "advcl", 3),
                            (ask, "advcl", 4), (report, "ROOT", 4))
    read, su, state, ask, report = KoreanInterpretation(source).tokens.values()
    assert (read.head_start, read.dependency) == (ask.start, "ccomp")
    assert (su.head_start, state.head_start) == (read.start, su.start)
    assert source.tokens[0].head_start == report.start



@pytest.mark.parametrize(("ending", "skill"), [("도록", "outcome-link"), ("게", "goal-link")])
def test_nested_ability_requires_independent_evidence_for_purpose(korean, ending, skill):
    verb, bound, _ = _ability()
    link = _word("있" + ending, "ADJ", ("있", "VA", 0, 1), (ending, "EC", 1, 1 + len(ending)))
    write = _word("써요", "VERB", ("쓰", "VV", 0, 1), ("어요", "EF", 0, 2), lemma="쓰+어요")
    source = _parsed_korean((verb, "advcl", 3), (bound, "aux", 0), (link, "fixed", 1), (write, "ROOT", 3))
    report = analyze_passage(korean.inventory, source, graph=korean)
    assert {"ko-can", "ko-" + skill} <= set(_skills(korean, report))
    for taught in (False, True):
        marked = f"[있{ending}](concept:ko-{skill})" if taught else f"있{ending}"
        text = f"[[읽](concept:ko-read)을 수 {marked}](concept:ko-can) [[써](concept:ko-write)요](concept:ko-polite)"
        issues = validate_annotation(korean.inventory, text, analysis=source, validation_closure="strict").issues
        if taught:
            assert not issues
        else:
            assert any(e.code == "uncovered_text" and ending + "/EC" in e.message for e in issues)


def test_distinguish_duration_from_a_goal_and_an_unrelated_adverb(korean):
    night = _word("밤새도록", "VERB", ("밤새", "VV", 0, 2), ("도록", "EC", 2, 4))
    rain = _word("왔어요", "VERB", ("오", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3))
    adverb = _word("되도록", "ADV", ("되도록", "MAG", 0, 3))
    uses = {"ko-through-interval", "ko-outcome-link"}
    assert set(_skills(korean, _read(korean, night, rain))) & uses == {"ko-through-interval"}
    assert not set(_skills(korean, _read(korean, adverb, rain))) & uses



def test_information_question_uses_the_object_contraction_but_confirmation_does_not(korean):
    ask = _word("사셨지요", "VERB", ("사", "VV", 0, 1), ("시", "EP", 1, 2), ("었", "EP", 1, 2), ("지요", "EF", 2, 4))
    mark = _word("?", "PUNCT", ("?", "SF", 0, 1))
    what = _word("뭘", "PRON", ("뭐", "NP", 0, 1), ("ᆯ", "JKO", 0, 1))
    apple = _word("사과를", "NOUN", ("사과", "NNG", 0, 2), ("를", "JKO", 2, 3))
    opened = _skills(korean, _read(korean, what, ask, mark))
    closed = _skills(korean, _read(korean, apple, ask, mark))
    assert "ko-friendly-question" in opened and "ko-confirm-fact" not in opened
    assert "ko-confirm-fact" in closed and "ko-friendly-question" not in closed


@pytest.mark.parametrize(("digits", "unit", "spoken", "native"), [
    ("3", "시", ["세"], True),
    ("16", "시", ["십", "육"], False),
    ("3", "분", ["삼"], False),
    ("12", "시", ["열", "두"], True),
    ("20", "명", ["스무"], True),
    ("24", "개", ["스물", "네"], True),
    ("200", "미터", ["이", "백"], False),
    ("30,500", "원", ["삼", "만", "오", "백"], False),
    ("1,200", "명", ["천", "이", "백"], False),
    ("1,002,300", "원", ["백", "만", "이", "천", "삼", "백"], False),
    ("6", "월", ["유월"], False),
    ("10", "월", ["시월"], False),
    ("11", "월", ["십일월"], False),
])
def test_written_number_depends_on_unit(digits, unit, spoken, native):
    n = len(digits)
    token = _word(digits + unit, "NUM", (digits, "SN", 0, n), (unit, "NNB", n, n + len(unit)))
    number = number_reading(token)
    assert number is not None
    assert number.native == native
    assert [part for part, _ in number.parts] == spoken
    assert number.end == n + int(unit == "월")
    for part, pos in number.parts:
        assert korean_stem_evidence(token, part, pos, number.start, number.end)
    assert not korean_stem_evidence(token, "이", "determiner", number.start, number.end)


@pytest.mark.parametrize("digits", ["010", "00", "09:10", "10.3", "3,29", "1-2", "1,00,000"])
def test_serial_and_fractional_numbers_do_not_prove_cardinal_readings(digits):
    assert number_reading(_word(digits, "NUM", (digits, "SN", 0, len(digits)))) is None


@pytest.mark.parametrize(("surface", "noun_id", "number_id"), [("천", "fabric", "thousand"), ("팔", "arm", "eight")])
def test_a_noun_reading_cannot_supply_a_homophonous_number(korean, surface, noun_id, number_id):
    for tag, good, other in [("NNG", noun_id, number_id), ("NR", number_id, noun_id)]:
        word = _word(surface, "NOUN" if tag == "NNG" else "NUM", (surface, tag, 0, 1))
        facts = _sentence(word)
        facts.tokens[0].dependency, facts.tokens[0].head_start = "ROOT", 0
        annotated = f"[{surface}](concept:ko-{good})"
        assert not validate_annotation(korean.inventory, annotated, analysis=facts, validation_closure="strict").issues
        if tag == "NNG":
            wrong = f"[{surface}](concept:ko-{other})"
            issues = validate_annotation(korean.inventory, wrong, analysis=facts, validation_closure="strict").issues
            assert any(e.code == "uncovered_text" and "numeral reading" in e.message for e in issues)
    marked = _word(surface + "을", "NOUN", (surface, "NNG", 0, 1), ("을", "JKO", 1, 2))
    readings = _read(korean, marked, prepared={"ko-" + number_id, "ko-object"})
    assert readings.prepared_token_count == 0
    assert {korean.definition(z.concept_ref).authoring_id for z in readings.lexical_occurrences} == {"ko-" + noun_id}

def test_a_copula_after_a_digit_cannot_receive_credit_for_two(korean):
    six = _word("육이네요", "VERB", ("육", "NR", 0, 1), ("이", "VCP", 1, 2), ("네요", "EF", 2, 4))
    facts = _parsed_korean((six, "ROOT", 0))
    for part, valid in [("이", True), ("[이](concept:ko-two)", False)]:
        text = f"[[육](concept:ko-six){part}네요](concept:ko-fresh-reaction)"
        issues = validate_annotation(korean.inventory, text, analysis=facts, validation_closure="strict").issues
        if valid:
            assert not issues
        else:
            assert any(e.code == "uncovered_text" and "numeral reading" in e.message for e in issues)

    twelve = _word("십이", "NUM", ("십", "NR", 0, 1), ("이", "NR", 1, 2))
    digits = "[십](concept:ko-ten)[이](concept:ko-two)"
    assert not validate_annotation(
        korean.inventory, digits, analysis=_parsed_korean((twelve, "ROOT", 0)), validation_closure="strict",
    ).issues





def test_number_component_and_counter_are_separate_prerequisites(korean):
    hour = _word("3시", "NOUN", ("3", "SN", 0, 1), ("시", "NNB", 1, 2))
    refs = {"ko-oclock", "ko-three-before", "ko-native-count"}
    result = _read(korean, hour, prepared=refs)
    assert "ko-native-count" in _skills(korean, result)
    assert {
        (item.start, item.end, korean.definition(item.concept_ref).authoring_id)
        for item in result.lexical_occurrences
    } == {(0, 1, "ko-three-before"), (1, 2, "ko-oclock")}
    assert result.prepared_token_count == 1
    for missing in refs:
        assert _read(korean, hour, prepared=refs - {missing}).prepared_token_count == 0
    facts = _sentence(hour)
    facts.tokens[0].dependency, facts.tokens[0].head_start = "ROOT", 0
    full = "[[3](concept:ko-three-before)[시](concept:ko-oclock)](concept:ko-native-count)"
    assert not validate_annotation(korean.inventory, full, analysis=facts, validation_closure="strict").issues
    for missing in (
        full.replace("[3](concept:ko-three-before)", "3"),
        full.replace("[시](concept:ko-oclock)", "시"),
        full.replace("ko-three-before", "ko-three"),
        "[3](concept:ko-three-before)[시](concept:ko-oclock)",
    ):
        issues = validate_annotation(korean.inventory, missing, analysis=facts, validation_closure="strict").issues
        assert any(e.code == "uncovered_text" for e in issues)


def test_magnitude_is_required_even_if_the_digit_and_unit_are_known(korean):
    distance = _word("200미터", "NUM", ("200", "SN", 0, 3), ("미터", "NNB", 3, 5))
    refs = {"ko-hundred", "ko-two", "ko-metres"}
    result = _read(korean, distance, prepared=refs - {"ko-hundred"})
    assert "ko-native-count" not in _skills(korean, result)
    assert {korean.definition(ref).authoring_id for ref in result.matched_lexical_refs} == refs
    assert result.prepared_token_count == 0
    assert _read(korean, distance, prepared=refs).prepared_token_count == 1


def test_korean_rest_modifier_and_fifty_before_hours_share_only_the_spelling(korean):
    rested = _word("쉰", "VERB", ("쉬", "VV", 0, 1), ("ᆫ", "ETM", 0, 1), lemma="쉬+ㄴ")
    fifty = _word("쉰", "NUM", ("쉰", "NR", 0, 1))
    time = _word("시간", "NOUN", ("시간", "NNG", 0, 2))
    hours = _word("시간", "NOUN", ("시간", "NNB", 0, 2))
    elapsed = analyze_passage(
        korean.inventory, _parsed_korean((rested, "acl", 1), (time, "ROOT", 1)), graph=korean,
    )
    counted = analyze_passage(
        korean.inventory, _parsed_korean((fifty, "det", 1), (hours, "ROOT", 1)), graph=korean,
    )
    alternatives = {"ko-done-noun", "ko-native-count"}
    assert alternatives.intersection(_skills(korean, elapsed)) == {"ko-done-noun"}
    assert alternatives.intersection(_skills(korean, counted)) == {"ko-native-count"}
    assert korean_inflection(rested, "쉬다", "verb")
    assert not korean_inflection(fifty, "쉬다", "verb")

def test_jul_requires_a_modifier_and_knowledge_predicate(korean):
    action = _word("탈", "VERB", ("타", "VV", 0, 1), ("ᆯ", "ETM", 0, 1))
    ongoing = _word("타는", "VERB", ("타", "VV", 0, 1), ("는", "ETM", 1, 2))
    state = _word("길", "ADJ", ("길", "VA", 0, 1), ("ᆯ", "ETM", 0, 1))
    jul = _word("줄", "NOUN", ("줄", "NNB", 0, 1))
    know = _word("알아요", "VERB", ("알", "VV", 0, 1), ("어요", "EF", 1, 3))
    knew = _word("알았어요", "VERB", ("알", "VV", 0, 1), ("었", "EP", 1, 2), ("어요", "EF", 2, 4))
    missed = _word("몰랐어요", "VERB", ("모르", "VV", 0, 2), ("었", "EP", 1, 2), ("어요", "EF", 2, 4))
    readings = {"ko-know-how", "ko-anticipated", "ko-unaware", "ko-mistaken-belief", "ko-native-count"}

    def selected(*words):
        return readings.intersection(_skills(korean, _read(korean, *words)))

    assert selected(action, jul, know) == {"ko-know-how"}
    assert selected(ongoing, jul, knew) == {"ko-mistaken-belief"}
    assert selected(ongoing, jul, missed) == {"ko-unaware"}
    assert selected(state, jul, missed) == {"ko-anticipated"}
    assert selected(_word("내일", "NOUN"), action, jul, knew) == {"ko-anticipated"}
    assert not selected(action, _word("줄", "NOUN", ("줄", "NNG", 0, 1)), knew)
    assert not selected(ongoing, jul, _word("잡아요", "VERB", ("잡", "VV", 0, 1), ("어요", "EF", 1, 3)))

    # Without a time reference, this can report either former ability or an expectation.
    ambiguous = _read(korean, action, jul, knew)
    assert not readings.intersection(_skills(korean, ambiguous))
    options = {korean.resolve_ref(k) for k in ("ko-know-how", "ko-anticipated")}
    assert any(set(item.candidate_refs) == options for item in ambiguous.ambiguous_skills)



def test_valid_local_particle_survives_a_longer_branch_that_crosses_a_boundary(korean):
    wall = _word("벽에", "NOUN", ("벽", "NNG", 0, 1), ("에", "JKB", 1, 2))
    first = (
        wall, _word("있는", "ADJ", ("있", "VA", 0, 1), ("는", "ETM", 1, 2)),
        _word("안내문이", "NOUN", ("안내문", "NNG", 0, 3), ("이", "JKS", 3, 4)),
        _word("보여요", "VERB", ("보이", "VV", 0, 2), ("어요", "EF", 1, 3)), _word("?", "PUNCT"),
    )
    second = (
        _word("끝에", "NOUN", ("끝", "NNG", 0, 1), ("에", "JKB", 1, 2)),
        _word("뭐가", "PRON", ("뭐", "NP", 0, 1), ("가", "JKS", 1, 2)),
        _word("있어요", "ADJ", ("있", "VA", 0, 1), ("어요", "EF", 1, 3)), _word("?", "PUNCT"),
    )
    ref = korean.resolve_ref("ko-located")
    for words, expected in [(first, {"벽에"}), (first + second, {"벽에", "끝에"})]:
        report = _read(korean, *words)
        practice = korean.definition(ref).practice
        assert {
            b.text for m in report.matched_skills if m.concept_ref == ref
            for b in m.bindings if b.role in practice
        } == expected


@pytest.mark.parametrize(("surface", "stem", "pos", "parts", "wrong"), [
    ("어려워졌어요", "어렵다", "adjective",
     [("어렵", "VA-I", 0, 3), ("어", "EC", 2, 3), ("지", "VX", 3, 4),
      ("었", "EP", 3, 4), ("어요", "EF", 4, 6)], "어려워젔어요"),
    ("믿지는", "믿다", "verb", [("믿", "VV-R", 0, 1), ("지", "EC", 1, 2), ("는", "JX", 2, 3)], "믿지는요"),
    ("했을지는", "하다", "verb",
     [("하", "VV", 0, 1), ("었", "EP", 0, 1), ("을지", "EC", 1, 3), ("는", "JX", 3, 4)], "했을지만"),
    ("얇아요", "얇다", "adjective", [("얇", "VA", 0, 1), ("어요", "EF", 1, 3)], "얇어요"),
    ("받아써요", "받아쓰다", "verb", [("받아쓰", "VV", 0, 3), ("어요", "EF", 2, 4)], "받아싸요"),
    ("어떠세요", "어떻다", "adjective", [("어떻", "VA-I", 0, 2), ("으세요", "EF", 1, 4)], "어떻세요"),
])
def test_aligned_inflections_reconstruct_spelling_including_the_suffixes(surface, stem, pos, parts, wrong):
    upos = "VERB" if pos == "verb" else "ADJ"
    assert korean_inflection(_word(surface, upos, *parts), stem, pos)
    assert not korean_inflection(_word(wrong, upos, *parts), stem, pos)
    assert not korean_inflection(_word(surface, upos, *parts), stem, "verb" if pos == "adjective" else "adjective")


def test_subject_and_object_contractions_need_the_pronoun_and_the_case():
    who = _word("누가", "PRON", ("누구", "NP", 0, 1), ("가", "JKS", 1, 2))
    assert korean_stem_evidence(who, "누구", "pronoun", 0, 1)
    assert not korean_stem_evidence(who, "나", "pronoun", 0, 1)
    assert not korean_inflection(who, "누구", "pronoun")
    what = _word("뭘", "PRON", ("뭐", "NP", 0, 1), ("ᆯ", "JKO", 0, 1))
    assert korean_inflection(what, "뭐", "pronoun")
    assert not korean_inflection(what, "너", "pronoun")
    assert not korean_inflection(_word("뭘", "INTJ", ("뭘", "IC", 0, 1)), "뭐", "pronoun")

    whom = _word("누굴", "PRON", ("누구", "NP", 0, 2), ("ᆯ", "JKO", 1, 2))
    assert korean_inflection(whom, "누구", "pronoun")
    assert not korean_inflection(whom, "누가", "pronoun")
    by_what = _word("뭘로", "PRON", ("뭐", "NP", 0, 1), ("ᆯ로", "JKB", 0, 2))
    assert korean_stem_evidence(by_what, "뭐", "pronoun", 0, 1)
    assert not korean_inflection(by_what, "뭐", "pronoun")
    self_id = _word("접니다", "PRON", ("저", "NP", 0, 1), ("이", "VCP", 1, 1), ("ᆸ니다", "EF", 0, 3))
    pay = _word("냅니다", "VERB", ("내", "VV", 0, 1), ("ᆸ니다", "EF", 0, 3))
    assert korean_stem_evidence(self_id, "저", "pronoun", 0, 1)
    assert not korean_stem_evidence(pay, "나", "pronoun", 0, 1)


def test_case_contractions_keep_the_demonstrative_and_the_dependent_noun_distinct():
    thing = _word("게", "NOUN", ("것", "NNB", 0, 1), ("이", "JKS", 0, 1))
    that = _word("그게", "PRON", ("그것", "NP", 0, 2), ("이", "JKS", 1, 2))
    this = _word("이걸로", "PRON", ("이", "MM", 0, 1), ("것", "NNB", 1, 2), ("으로", "JKB", 1, 3))
    assert korean_inflection(thing, "거", "noun")
    assert korean_inflection(that, "그거", "pronoun")
    assert not korean_inflection(that, "이거", "pronoun")
    assert korean_stem_evidence(this, "이거", "pronoun", 0, 2)
    assert not korean_inflection(this, "이거", "pronoun")
    assert not korean_inflection(_word("게", "NOUN", ("게", "NNG", 0, 1)), "거", "noun")
    assert not korean_inflection(_word("걸", "VERB", ("걸", "VV", 0, 1)), "거", "noun")


def test_a_locative_is_not_an_attempt_to_stand(korean):
    wrong_split = _word(
        "옆에서", "ADV", ("옆", "NNG", 0, 1), ("에", "JKB", 1, 2),
        ("서", "VV", 2, 3), ("어", "EC", 2, 3), lemma="옆+에서", tag="ncn+jca",
    )
    look = _word("보세요", "VERB", ("보", "VX", 0, 1), ("세요", "EF", 1, 3), lemma="보+세요", tag="pvg+ef")
    source = _sentence(wrong_split, look)
    source.tokens[0].dependency, source.tokens[0].head_start = "advcl", 4
    source.tokens[1].dependency, source.tokens[1].head_start = "ROOT", 4
    source.analyzer = AnalyzerIdentity(engine="spacy", engine_version="3", model="ko", model_version="1", config_digest="k")
    projected = KoreanInterpretation(source)
    assert projected.tokens[0].morphology["JKB"] == "에서"
    assert projected.tokens[4].pos == "VERB"
    assert source.tokens[0].morphemes[-1].tag == "EC"
    assert "ko-try-action" not in _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    stand = _word("서", "VERB", ("서", "VV", 0, 1), ("어", "EC", 0, 1), lemma="서+어", tag="pvg+ecx")
    assert "ko-try-action" in _skills(korean, _read(korean, stand, look))


def test_granting_permission_requires_an_action_not_a_nominal_with_do(korean):
    also = _word("저희도", "PRON", ("저희", "NP", 0, 2), ("도", "JX", 2, 3))
    may = _word("돼요", "VERB", ("되", "VV", 0, 1), ("어요", "EF", 0, 2))
    act = _word("가도", "VERB", ("가", "VV", 0, 1), ("어도", "EC", 0, 2))
    assert "ko-permission" not in _skills(korean, _read(korean, also, may))
    assert "ko-permission" in _skills(korean, _read(korean, act, may))


@pytest.mark.parametrize(("noun", "reading"), [
    ("주말", "ko-recurring"), ("휴일", "ko-recurring"), ("금요일", "ko-recurring"),
    ("과일", "ko-each-member"), ("사람", "ko-each-member"), ("층", "ko-each-member"),
    ("반", "ko-each-member"),
])
def test_every_distinguishes_time_intervals_from_members_of_a_set(korean, noun, reading):
    noun_case = _word(noun + "마다", "NOUN", (noun, "NNG", 0, len(noun)), ("마다", "JX", len(noun), len(noun) + 2))
    detected = set(_skills(korean, _read(korean, noun_case)))
    assert detected & {"ko-recurring", "ko-each-member"} == {reading}

@pytest.mark.parametrize(("surface", "tag", "role"), [
    ("일", "NNG", "ko-priority"), ("표시", "NNG", "ko-priority"),
    ("엊그제", "NNG", "ko-start-time"), ("지금", "NNG", "ko-start-time"),
])
def test_from_depends_on_the_whole_base_not_its_last_syllable(korean, surface, tag, role):
    n = len(surface)
    start = _word(surface + "부터", "NOUN", (surface, tag, 0, n), ("부터", "JX", n, n + 2))
    task = _word("확인해요", "VERB", ("확인", "NNG", 0, 2), ("하", "XSV", 2, 3), ("어요", "EF", 2, 4))
    roles = {"ko-priority", "ko-start-time", "ko-scope-start"}
    assert set(_skills(korean, _read(korean, start, task))) & roles == {role}


def test_starting_date_price_and_source_do_not_claim_priority(korean):
    sold = _word("팔아요", "VERB", ("팔", "VV", 0, 1), ("아요", "EF", 1, 3))
    date = _word("1일부터", "NUM", ("1", "SN", 0, 1), ("일", "NNB", 1, 2), ("부터", "JX", 2, 4))
    money = _word("원부터", "NOUN", ("원", "NNB", 0, 1), ("부터", "JX", 1, 3))
    number = _word("천", "NUM", ("천", "NR", 0, 1))
    organization = _word("학교로부터", "NOUN", ("학교", "NNG", 0, 2), ("로부터", "JKB", 2, 5))
    got = _word("받아요", "VERB", ("받", "VV", 0, 1), ("아요", "EF", 1, 3))
    roles = {"ko-priority", "ko-start-time", "ko-scope-start", "ko-formal-source"}
    assert set(_skills(korean, _read(korean, date, sold))) & roles == {"ko-start-time"}
    assert set(_skills(korean, _read(korean, number, money, sold))) & roles == {"ko-scope-start"}
    assert set(_skills(korean, _read(korean, organization, got))) & roles == {"ko-formal-source"}




def test_haeyo_can_describe_a_state_but_requires_a_predicate(korean):
    state = _word("한산해요", "ADJ", ("한산", "NNG", 0, 2), ("하", "XSA", 2, 3), ("어요", "EF", 2, 4))
    # A bare noun followed by the polite particle in a short answer.
    fragment = _word("해요", "NOUN", ("해", "NNG", 0, 1), ("요", "JX", 1, 2))
    assert "ko-ha" in _skills(korean, _read(korean, state))
    assert "ko-ha" not in _skills(korean, _read(korean, fragment))


def test_inline_examples_and_passages_use_same_derived_case_evidence(korean):
    inventory = korean.inventory
    skill = next(s for s in inventory.skills if any(c.authoring_id == "ko-object" for c in s.concepts))
    concept = next(c for c in skill.concepts if c.authoring_id == "ko-object")
    examples = concept.examples.model_copy(update={"matches": ["뭘"], "near_misses": ["살"]})
    sample = concept.model_copy(update={
        "pattern": "item", "roles": {"item": "<PRON, JKO=ㄹ>"}, "practice": ("item",), "examples": examples,
    })
    focus = skill.model_copy(update={"concepts": [sample]})
    facts = {
        "뭘": _sentence(_word("뭘", "PRON", ("뭐", "NP", 0, 1), ("ᆯ", "JKO", 0, 1))),
        "살": _sentence(_word("살", "VERB", ("사", "VV", 0, 1), ("ᆯ", "ETM", 0, 1))),
    }
    assert not validate_skill_examples(
        inventory.model_copy(update={"skills": [focus]}), language="ko-kr", analyze_fn=facts.get,
    )


def test_strict_korean_requires_the_particle_at_the_actual_dependent(korean):
    facts = _sentence(
        _word("비가", "NOUN", ("비", "NNG", 0, 1), ("가", "JKS", 1, 2)),
        _word("와요", "VERB", ("오", "VV", 0, 1), ("어요", "EF", 0, 2)),
    )
    rain, comes = facts.tokens
    rain.dependency, rain.head_start = "nsubj", comes.start
    comes.dependency, comes.head_start = "ROOT", comes.start
    marked = "[[비](concept:ko-rain)가](concept:ko-subject) [[와](concept:ko-come)요](concept:ko-polite)"
    prepared = {korean.resolve_ref("ko-" + k) for k in ("rain", "subject", "come", "polite")}
    subject = korean.resolve_ref("ko-subject")
    result = validate_annotation(korean.inventory, marked, analysis=facts, prepared=prepared)
    assert not result.issues
    assert subject in result.preparation_refs
    withheld = validate_annotation(korean.inventory, marked, analysis=facts, prepared=prepared - {subject})
    assert any(e.code == "unprepared_concept" and subject in e.concept_refs for e in withheld.issues)
    bare = marked.replace("[[비](concept:ko-rain)가](concept:ko-subject)", "[비](concept:ko-rain)가")
    missing = validate_annotation(korean.inventory, bare, analysis=facts, prepared=prepared)
    assert {"uncovered_text", "unmatched_dependency"} <= {e.code for e in missing.issues}
    rain.dependency = "obj"
    incorrect = validate_annotation(korean.inventory, marked, analysis=facts, prepared=prepared)
    assert any(e.code == "unmatched_dependency" for e in incorrect.issues)


@pytest.mark.parametrize("annotation", [
    "[비가](concept:ko-subject) [[와](concept:ko-come)요](concept:ko-polite)",
    "[[비](concept:ko-rain)가](concept:ko-subject) [와요](concept:ko-polite)",
    "[[비](concept:ko-rain)가](concept:ko-subject) [와요](concept:ko-come)",
])
def test_whole_brackets_do_not_hide_a_missing_word_or_ending(korean, annotation):
    facts = _sentence(
        _word("비가", "NOUN", ("비", "NNG", 0, 1), ("가", "JKS", 1, 2)),
        _word("와요", "VERB", ("오", "VV", 0, 1), ("어요", "EF", 0, 2)),
    )
    rain, comes = facts.tokens
    rain.dependency, rain.head_start = "nsubj", comes.start
    comes.dependency, comes.head_start = "ROOT", comes.start
    result = validate_annotation(korean.inventory, annotation, analysis=facts, validation_closure="strict")
    assert "uncovered_text" in {issue.code for issue in result.issues}


def test_a_known_greeting_is_a_unit_before_productive_endings(korean):
    facts = _sentence(_word("안녕하세요", "VERB", ("안녕", "NNG", 0, 2), ("하", "XSA", 2, 3), ("세요", "EF", 3, 5)))
    facts.tokens[0].dependency, facts.tokens[0].head_start = "ROOT", 0
    ref = korean.resolve_ref("ko-hello")
    result = validate_annotation(korean.inventory, "[안녕하세요](concept:ko-hello)", analysis=facts, prepared={ref})
    assert not result.issues
    assert result.preparation_refs == [ref]


def test_only_the_matched_auxiliary_is_supplied_by_want(korean):
    facts = _sentence(
        _word("먹고", "VERB", ("먹", "VV", 0, 1), ("고", "EC", 1, 2)),
        _word("싶어요", "AUX", ("싶", "VX", 0, 1), ("어요", "EF", 1, 3)),
    )
    first, second = facts.tokens
    first.dependency, first.head_start = "ROOT", 0
    second.dependency, second.head_start = "aux", 0
    full = "[[먹](concept:ko-eat)고 싶어요](concept:ko-want)"
    assert not validate_annotation(korean.inventory, full, analysis=facts).issues
    hidden = validate_annotation(korean.inventory, "[먹고 싶어요](concept:ko-want)", analysis=facts)
    assert [(e.start, e.end) for e in hidden.issues if e.code == "uncovered_text"] == [(0, 2)]


def test_object_particle_requires_a_case_reading_in_closed_text(korean):
    facts = _sentence(
        _word("물을", "NOUN", ("물", "NNG", 0, 1), ("을", "JKO", 1, 2)),
        _word("마셔요", "VERB", ("마시", "VV", 0, 2), ("어요", "EF", 1, 3)),
    )
    water, drink = facts.tokens
    water.dependency, water.head_start = "obj", drink.start
    drink.dependency, drink.head_start = "ROOT", drink.start
    marked = "[[물](concept:ko-water)을](concept:ko-object) [[마셔](concept:ko-drink)요](concept:ko-polite)"
    assert not validate_annotation(korean.inventory, marked, analysis=facts).issues
    # 물을 can also be 묻다 + 을, as in 물을 질문. The predicate
    # and the relative clause ending do not earn object marker credit.
    water.morphemes = (Morpheme("묻", "VV-I", 0, 1), Morpheme("을", "ETM", 1, 2))
    result = validate_annotation(korean.inventory, marked, analysis=facts)
    assert any(e.code == "dependency_pattern_unresolved" for e in result.issues)


@pytest.mark.parametrize(("action", "link", "skill"), [
    ("읽을", "을", "can"), ("읽고", "고", "progress"),
])
def test_outer_relative_clause_and_inner_construction_have_separate_requirements(korean, action, link, skill):
    action_word = _word(action, "VERB", ("읽", "VV", 0, 1), (link, "ETM" if link == "을" else "EC", 1, 2))
    middle = [_word("수", "NOUN", ("수", "NNB", 0, 1))] if skill == "can" else []
    facts = _sentence(
        action_word, *middle,
        _word("있는", "AUX", ("있", "VA" if middle else "VX", 0, 1), ("는", "ETM", 1, 2)),
        _word("책", "NOUN", ("책", "NNG", 0, 1)),
    )
    verb, *auxiliaries, book = facts.tokens
    verb.dependency, verb.head_start = "acl", book.start
    book.dependency, book.head_start = "ROOT", book.start
    for auxiliary in auxiliaries:
        auxiliary.dependency, auxiliary.head_start = "aux", verb.start
    inner = f"[[읽](concept:ko-read){link}" + (" 수" if middle else "")
    marked = f"{inner} [있는](concept:ko-state-noun)](concept:ko-{skill}) [책](concept:ko-book)"
    known = {korean.resolve_ref("ko-" + k) for k in (skill, "state-noun", "read", "book")}
    assert not validate_annotation(korean.inventory, marked, analysis=facts, prepared=known).issues
    for prerequisite in ("state-noun", skill):
        withheld = korean.resolve_ref("ko-" + prerequisite)
        result = validate_annotation(korean.inventory, marked, analysis=facts, prepared=known - {withheld})
        assert any(e.code == "unprepared_concept" and withheld in e.concept_refs for e in result.issues)
    # Even a deliberately omitted annotation cannot turn the inner verb
    # construction into the missing modifier of 책.
    hidden = marked.replace("[있는](concept:ko-state-noun)", "있는")
    result = validate_annotation(korean.inventory, hidden, analysis=facts, prepared=known)
    assert any(e.code == "unmatched_dependency" and e.start == verb.start for e in result.issues)


def test_verb_before_a_nominalizer_and_particle_keeps_its_lexeme():
    word = _word("가기로", "NOUN", ("가", "VV", 0, 1), ("기", "ETN", 1, 2), ("로", "JKB", 2, 3))
    assert korean_stem_evidence(word, "가다", "verb", 0, 1)
    assert not korean_stem_evidence(word, "오다", "verb", 0, 1)
    noun = _word("일기로", "NOUN", ("일기", "NNG", 0, 2), ("로", "JKB", 2, 3))
    assert not korean_stem_evidence(noun, "일다", "verb", 0, 1)


def test_a_polite_answer_to_with_whom_is_not_a_verb_linker(korean):
    with_friend = _word("친구하고요", "VERB", ("친구", "NNG", 0, 2), ("하고", "JKB", 2, 4), ("요", "JX", 4, 5))
    reporting = _word("일하고요", "VERB", ("일", "NNG", 0, 1), ("하", "XSV", 1, 2), ("고요", "EC", 2, 4))
    reply = _skills(korean, _read(korean, with_friend))
    assert {"ko-with-spoken", "ko-polite-fragment"} <= set(reply)
    assert "ko-add-detail" not in reply
    detail = _skills(korean, _read(korean, reporting))
    assert "ko-add-detail" in detail
    assert {"ko-with-spoken", "ko-polite-fragment"}.isdisjoint(detail)


def test_alignment_preserves_dependencies_contractions_and_identity():
    source = _sentence(_word("또", "ADV"), _word("왔대요", "VERB", lemma="오+았+대+요"))
    source.tokens[0].head_start = 2
    source.analyzer = AnalyzerIdentity(engine="spacy", engine_version="3", model="ko", model_version="1", config_digest="before")
    readings = [
        Morpheme("또", "MAG", 0, 1), Morpheme("오", "VV", 2, 3), Morpheme("었", "EP", 2, 3),
        Morpheme("다고", "EC", 3, 4), Morpheme("하", "VV", 4, 4), Morpheme("어요", "EF", 3, 5),
    ]
    enriched = with_morphemes(source, readings, "kiwi:1")
    assert enriched.tokens[0].head_start == 2
    assert enriched.tokens[1].lemma == source.tokens[1].lemma
    assert [(m.start, m.end) for m in enriched.tokens[1].morphemes] == [(0, 1), (0, 1), (1, 2), (2, 2), (1, 3)]
    assert not source.tokens[1].morphemes
    assert enriched.analyzer.config_digest != source.analyzer.config_digest
    assert enriched.analyzer.config_digest != with_morphemes(source, readings, "kiwi:2").analyzer.config_digest
    assert LinguisticAnalysis.model_validate_json(enriched.model_dump_json()) == enriched


def test_alignment_rejects_cross_token_and_partial_morphemes():
    source = _sentence(_word("두", "NUM"), _word("글자를", "NOUN"), _word("봐", "VERB"))
    result = with_morphemes(source, [
        Morpheme("두글", "NNG", 0, 3), Morpheme("자", "NNG", 3, 4), Morpheme("를", "JKO", 4, 5),
        Morpheme("보", "VV", 6, 7), Morpheme("어", "EF", 6, 7),
    ], "kiwi:1")
    assert result.tokens[:2] == source.tokens[:2]
    assert result.tokens[2].morphemes[0].form == "보"
    with pytest.raises(ValueError):
        _sentence(_word("글자를", "NOUN", ("글", "NNG", 0, 1), ("를", "JKO", 2, 3)))


def test_kiwi_runtime_is_optional_unless_explicit(monkeypatch):
    monkeypatch.delenv("OPENL2_KIWI_PYTHON", raising=False)
    source = [_sentence(_word("물", "NOUN"))]
    runtime = Path("/parser/python")
    other = Path("/kiwi/python")
    attempted = []

    def run(cmd, **kwargs):
        attempted.append(cmd[0])
        assert json.loads(kwargs["input"]) == ["물"]
        return subprocess.CompletedProcess(cmd, 42, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert enrich_korean(source, python=runtime) == source
    monkeypatch.setenv("OPENL2_KIWI_PYTHON", str(other))
    with pytest.raises(ValueError, match="kiwipiepy"):
        enrich_korean(source, python=runtime)
    with pytest.raises(ValueError, match="kiwipiepy"):
        enrich_korean(source, python=runtime, kiwi_python=runtime)
    assert attempted == [str(runtime), str(other), str(runtime)]


def test_kiwi_batch_preserves_word_boundaries_and_registers_both_honorific_readings(tmp_path, monkeypatch):
    # Exercise the subprocess without installing the model. Return each registered
    # reading in turn so the test can check the alternatives and their offsets.
    (tmp_path / "kiwipiepy.py").write_text("""
from collections import namedtuple

__version__ = "1"
Token = namedtuple("Token", "form tag start end")

class Kiwi:
    def __init__(self, *, num_workers, model_type, load_multi_dict=True):
        self.merge = load_multi_dict
        self.readings = {}

    def add_pre_analyzed_word(self, form, parts):
        self.readings.setdefault(form, []).append([Token(*p) for p in parts])

    def tokenize(self, texts):
        for text in texts:
            if text in self.readings:
                yield self.readings[text].pop()
            elif self.merge:
                yield [Token(text, "NNP", 0, len(text))]
            else:
                yield [Token(w, "NNG", text.index(w), text.index(w) + len(w)) for w in text.split()]
""", encoding="utf-8")
    metadata = tmp_path / "kiwipiepy_model-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: kiwipiepy_model\nVersion: 1\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    source = _sentence(_word("소포", "NOUN"), _word("상자", "NOUN"))
    source.analyzer = AnalyzerIdentity(engine="spacy", engine_version="3", model="ko", model_version="1", config_digest="base")
    honorific = _sentence(_word("계세요", "VERB"))
    runtime = Path(sys.executable)
    result, first, second = enrich_korean([source, honorific, honorific], python=runtime, kiwi_python=runtime)
    assert [t.morphemes for t in result.tokens] == [(Morpheme("소포", "NNG", 0, 2),), (Morpheme("상자", "NNG", 0, 2),)]
    assert {first.tokens[0].morphemes, second.tokens[0].morphemes} == {
        (Morpheme("계시", tag, 0, 2), Morpheme("어요", "EF", 1, 3)) for tag in ("VV", "VX")
    }
    assert "load_multi_dict=false" in result.provenance
    assert result.analyzer.config_digest != with_morphemes(source, [], "kiwi:1:cong:1").analyzer.config_digest


def test_morphemes_separate_object_from_modifier(korean):
    result = _read(
        korean,
        _word("물을", "VERB", ("물", "NNG", 0, 1), ("을", "JKO", 1, 2), lemma="물+을"),
        _word("마실", "NOUN", ("마시", "VV", 0, 2), ("ᆯ", "ETM", 1, 2)),
        _word("시간", "NOUN", ("시간", "NNG", 0, 2)),
    )
    matches = {korean.concepts[m.concept_ref].authoring_id: m for m in result.matched_skills}
    assert matches["ko-object"].bindings[0].start == 0
    assert _skills(korean, result).count("ko-next-noun") == 1
    assert min(b.start for b in matches["ko-next-noun"].bindings) == 3


def test_spacy_only_tag_rejects_nominal_lookalike_without_mutating_legacy(korean):
    obj = _word("소를", "NOUN", lemma="소+를", tag="ncn+jco")
    head = _word("볼", "VERB", lemma="보+ㄹ", tag="pvg+etm")
    noun = _word("계획", "NOUN")
    result = _read(korean, obj, head, noun)
    assert _skills(korean, result).count("ko-next-noun") == 1
    obj = _word("풀", "NOUN", lemma="풀", tag="ncn")
    assert "ko-next-noun" not in _skills(korean, _read(korean, obj, noun))
    assert "ko-next-noun" in _skills(korean, _read(korean, obj, noun, legacy=True))


def _ability():
    return (
        _word("읽을", "NOUN", ("읽", "VV", 0, 1), ("을", "ETM", 1, 2)),
        _word("수", "NOUN", ("수", "NNB", 0, 1)),
        _word("있다", "ADJ", ("있", "VA", 0, 1), ("다", "EF", 1, 2)),
    )


def test_ability_is_a_grammatical_unit_with_separate_preparation(korean):
    report = _read(korean, *_ability(), prepared={"ko-read", "ko-count-value", "ko-wed", "ko-exist"})
    assert set(report.matched_lexical_refs) == {korean.resolve_ref("ko-read")}
    assert not report.polysemous_tokens
    skills = _skills(korean, report)
    assert skills.index("ko-can") < skills.index("ko-next-noun")
    assert report.matched_token_count == 3
    assert report.grammar_only_token_count == 2
    assert report.prepared_token_count == 1
    prepared = _read(korean, *_ability(), prepared={"ko-can", "ko-read"})
    assert prepared.prepared_token_count == 3
    assert not prepared.later_level_tokens


def test_only_the_bound_occurrence_is_reserved(korean):
    report = _read(
        korean, _word("회원", "NOUN"), _word("수", "NOUN", ("수", "NNG", 0, 1)), _word(".", "PUNCT"),
        *_ability(),
    )
    ambiguous, = report.polysemous_tokens
    assert ambiguous.start == len("회원 ")
    assert {korean.resolve_ref(ref) for ref in ("ko-count-value", "ko-wed")} <= set(ambiguous.candidate_refs)
    assert report.grammar_only_token_count == 2


def test_bound_noun_requires_a_predicate_and_an_attributive_ending(korean):
    _, su, state = _ability()
    result = _read(korean, _word("행사를", "ADV", ("행사", "NNG", 0, 2), ("를", "JKO", 2, 3)), su, state)
    assert "ko-can" not in _skills(korean, result)
    assert korean.resolve_ref("ko-exist") in result.matched_lexical_refs
    action = _word("읽을", "VERB", lemma="읽+을", tag="pvg+etm")
    result = _read(korean, action, _word("수", "NOUN"), _word("있어요", "ADJ", lemma="있+어+요"))
    assert "ko-can" in _skills(korean, result)
    assert not result.polysemous_tokens


def test_marked_bound_noun_does_not_license_the_bare_form(korean):
    action, _, state = _ability()
    result = _read(korean, action, _word("수도", "ADV", ("수", "NNB", 0, 1), ("도", "JX", 1, 2)), state)
    assert "ko-possible-outcome" in _skills(korean, result)
    assert "ko-can" not in _skills(korean, result)
    restricted = _read(korean, action, _word("수는", "NOUN", ("수", "NNB", 0, 1), ("는", "JX", 1, 2), lemma="수+는"), state)
    assert {"ko-can", "ko-topic"} <= set(_skills(korean, restricted))
    assert "ko-possible-outcome" not in _skills(korean, restricted)
    assert not set(result.matched_lexical_refs) & {korean.resolve_ref(k) for k in ("ko-count-value", "ko-wed", "ko-exist")}
    limit = _read(
        korean, action,
        _word("수밖에", "ADV", ("수", "NNB", 0, 1), ("밖에", "JX", 1, 3)),
        _word("없다", "ADJ", ("없", "VA", 0, 1), ("다", "EF", 1, 2)),
    )
    assert "ko-no-choice" in _skills(korean, limit)
    assert "ko-can" not in _skills(korean, limit)
    assert limit.grammar_only_token_count == 2

def test_question_about_a_possibility_is_not_a_proposal(korean):
    go = _word("갈까요", "VERB", ("가", "VV", 0, 1), ("ᆯ까요", "EF", 0, 3))
    come = _word("올까요", "VERB", ("오", "VV", 0, 1), ("ᆯ까요", "EF", 0, 3))
    came = _word("왔을까요", "VERB", ("오", "VV", 0, 1), ("었", "EP", 0, 1), ("을까요", "EF", 1, 4))
    plain = _word("왔을까", "VERB", ("오", "VV", 0, 1), ("었", "EP", 0, 1), ("을까", "EF", 1, 3))
    rain = _word("비가", "NOUN", ("비", "NNG", 0, 1), ("가", "JKS", 1, 2))
    condition = _word("오면", "VERB", ("오", "VV", 0, 1), ("면", "EC", 1, 2))
    possible = _word("있을까요", "ADJ", ("있", "VA", 0, 1), ("을까요", "EF", 1, 4))
    offer = _word("가도", "VERB", ("가", "VV", 0, 1), ("어도", "EC", 0, 2))
    allow = _word("될까요", "AUX", ("되", "VV", 0, 1), ("ᆯ까요", "EF", 0, 3))

    def readings(*words):
        choices = {"ko-wonder-about", "ko-wonder-plain", "ko-suggest", "ko-familiar-proposal", "ko-permission"}
        return choices.intersection(_skills(korean, _read(korean, *words, _word("?", "PUNCT"))))

    assert readings(rain, come) == {"ko-wonder-about"}
    assert readings(rain, condition, go) == {"ko-suggest"}
    assert readings(came) == {"ko-wonder-about"}
    assert readings(plain) == {"ko-wonder-plain"}
    assert readings(offer, allow) == {"ko-permission"}
    assert readings(*_ability()[:2], possible) == {"ko-wonder-about"}



def test_quoted_predicate_ends_before_fused_punctuation(korean):
    action, su, _ = _ability()
    quoted = _word("있나?라고", "NUM", ("있", "VA", 0, 1), ("나", "EF", 1, 2), ("?", "SF", 2, 3), ("라고", "JKQ", 3, 5))
    result = _read(korean, action, su, quoted)
    skill = next(m for m in result.matched_skills if m.concept_ref == korean.resolve_ref("ko-can"))
    end = max(skill.bindings, key=lambda b: b.end)
    assert end.text == result.text[end.start:end.end] == "있나"
    assert result.text[end.end:] == "?라고"


def test_quoted_question_preserves_final_syllable_and_excludes_question_mark(korean):
    quoted = _word("어때요?", "ADJ", ("어떻", "VA-I", 0, 2), ("어요", "EF", 1, 3), ("?", "SF", 3, 4))
    source = _parsed_korean((quoted, "ROOT", 0))
    report = analyze_passage(korean.inventory, source, graph=korean)
    match = next(m for m in report.matched_skills if m.concept_ref == korean.resolve_ref("ko-describe"))
    assert [(b.start, b.end, b.text) for b in match.bindings] == [(0, 3, "어때요")]
    full = "[[어때](concept:ko-how-be)요](concept:ko-describe)?"
    partial = "[[어때](concept:ko-how-be)](concept:ko-describe)요?"
    assert not validate_annotation(korean.inventory, full, analysis=source, validation_closure="strict").issues
    errors = validate_annotation(korean.inventory, partial, analysis=source, validation_closure="strict").issues
    assert any(e.code == "dependency_pattern_unresolved" for e in errors)


def test_participant_particle_is_not_a_causal_connective(korean):
    participant = _word("혼자서", "NOUN", ("혼자", "NNG", 0, 2), ("서", "JKS", 2, 3))
    action = _word("먹어요", "VERB", ("먹", "VV", 0, 1), ("어요", "EF", 1, 3))
    source = _parsed_korean((participant, "nsubj", 1), (action, "ROOT", 1))
    readings = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    assert "ko-participants-seo" in readings
    assert "ko-cause" not in readings


def test_completed_change_of_action_differs_from_interruption(korean):
    walk = _word("걷다가", "VERB", ("걷", "VV-I", 0, 1), ("다가", "EC", 1, 3))
    change = _word("갔다가", "VERB", ("가", "VV", 0, 1), ("었", "EP", 0, 1), ("다가", "EC", 1, 3))
    back = _word("돌아왔어요", "VERB", ("돌아오", "VV", 0, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    for action, expected, other in [(walk, "interruption", "completed-switch"), (change, "completed-switch", "interruption")]:
        source = _parsed_korean((action, "advcl", 1), (back, "ROOT", 1))
        readings = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
        assert f"ko-{expected}" in readings and f"ko-{other}" not in readings


def test_derived_verb_points_to_the_base_without_awarding_a_whole_word(korean):
    word = _word("공부했어요", "VERB", ("공부", "NNG", 0, 2), ("하", "XSV", 2, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    report = _read(korean, _word("또", "ADV"), word, prepared={"ko-study", "ko-do", "ko-quality-derive"})
    evidence, = report.derived_words
    assert report.text[evidence.start:evidence.base_end] == "공부"
    assert report.text[evidence.start:evidence.end] == evidence.text == word.text
    assert evidence.base_refs == (korean.resolve_ref("ko-study"),)
    base = next(m for m in report.lexical_occurrences if m.start == evidence.start)
    assert report.text[base.start:base.end] == "공부"
    assert evidence.citation == "공부하다"
    assert evidence.pos == "verb"
    assert report.prepared_token_count == 0
    assert word.text in {t.text for t in report.later_level_tokens}
    assert korean.resolve_ref("ko-do") not in report.matched_lexical_refs
    assert not _read(korean, word, legacy=True).derived_words


def test_noun_and_tense_do_not_explain_an_activity_verb_on_their_own(korean):
    facts = _sentence(_word(
        "공부했어요", "VERB", ("공부", "NNG", 0, 2), ("하", "XSV", 2, 3),
        ("었", "EP", 2, 3), ("어요", "EF", 3, 5),
    ))
    facts.tokens[0].dependency, facts.tokens[0].head_start = "ROOT", 0
    noun_and_tense = "[[공부](concept:ko-study)했어요](concept:ko-past)"
    missing = validate_annotation(korean.inventory, noun_and_tense, analysis=facts)
    assert any(e.code == "uncovered_text" for e in missing.issues)
    full = f"[{noun_and_tense}](concept:ko-action-derive)"
    assert not validate_annotation(korean.inventory, full, analysis=facts).issues
    activity = korean.resolve_ref("ko-action-derive")
    withheld = validate_annotation(korean.inventory, full, analysis=facts, prepared=set(korean.concepts) - {activity})
    assert any(e.code == "unprepared_concept" and activity in e.concept_refs for e in withheld.issues)
    assert _read(korean, *facts.tokens, prepared={"ko-study", "ko-action-derive"}).prepared_token_count == 1
    assert _read(korean, *facts.tokens, prepared={"ko-study", "ko-quality-derive"}).prepared_token_count == 0


def test_whole_predicate_has_priority_over_its_polysemous_noun(korean):
    word = _word("말했다", "VERB", ("말", "NNG", 0, 1), ("하", "XSV", 1, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    report = _read(korean, word, prepared={"ko-speech", "ko-horse"})
    assert set(report.matched_lexical_refs) == {korean.resolve_ref("ko-say")}
    assert not report.derived_words
    assert not report.polysemous_tokens
    assert report.prepared_token_count == 0


@pytest.mark.parametrize(("noun", "suffix", "tag", "base", "skill"), [
    ("건강", "하", "XSA", "ko-health", "ko-quality-derive"),
    ("변경", "되", "XSV", "ko-revision", "ko-passive-derive"),
])
def test_preparation_requires_both_base_and_matching_derivation(korean, noun, suffix, tag, base, skill):
    word = _word(noun + suffix + "다", "VERB", (noun, "NNG", 0, 2), (suffix, tag, 2, 3), ("다", "EF", 3, 4))
    assert _read(korean, word, prepared={base}).prepared_token_count == 0
    assert _read(korean, word, prepared={skill}).prepared_token_count == 0
    assert _read(korean, word, prepared={base, skill}).prepared_token_count == 1
    if suffix == "하":
        verb = _word(word.text, "VERB", (noun, "NNG", 0, 2), (suffix, "XSV", 2, 3), ("다", "EF", 3, 4))
        assert _read(korean, verb, prepared={base, skill}).prepared_token_count == 0
        # A less specific KAIST prediction need not veto a lexicalized course
        # pattern, but a conflicting verb reading cannot earn adjective credit.
        coarse = _word(word.text, "VERB", lemma=noun + "+하+다", tag="ncpa+xsv+ef")
        report = _read(korean, coarse, prepared={base, skill})
        assert skill in _skills(korean, report)
        assert report.prepared_token_count == 0


def test_no_derivation_from_a_prefix_or_a_conflicting_analysis(korean):
    report = _read(
        korean,
        _word("공부방", "NOUN", ("공부", "NNG", 0, 2), ("방", "NNG", 2, 3)),
        _word("공부하는", "VERB"),
        _word("운동했다", "VERB", ("공부", "NNG", 0, 2), ("하", "XSV", 2, 3), ("었다", "EF", 2, 4)),
    )
    assert not report.derived_words
    assert korean.resolve_ref("ko-study") not in report.matched_lexical_refs
    # A candidate from a second parser cannot waive explicit annotation validation.
    word = _word("읽었다", "VERB", ("읽", "VV", 0, 1), ("었", "EP", 1, 2), ("다", "EF", 2, 3), lemma="먹+었+다")
    assert not korean_inflection(word, "읽다", "verb")


@pytest.mark.parametrize(("citation", "analysis", "observed", "wrong"), [
    ("두렵다", "두렵+은", "두려운", "두렵은"),
    ("아깝다", "아깝+ㄴ", "아까운", "아깝은"),
    ("흥미롭다", "흥미롭+었+어요", "흥미로웠어요", "흥미롭었어요"),
    ("안타깝다", "안타깝+어요", "안타까워요", "안타까와요"),
    ("좁다", "좁+은", "좁은", "조운"),
    ("커다랗다", "커다랗+ㄴ", "커다란", "커다랗은"),
    ("사이좋다", "사이좋+은", "사이좋은", "사이존"),
])
def test_korean_adjective_alternations_require_the_right_stem(citation, analysis, observed, wrong):
    assert korean_inflection(_word(observed, "ADJ", lemma=analysis), citation, "adjective")
    assert not korean_inflection(_word(wrong, "ADJ", lemma=analysis), citation, "adjective")


@pytest.mark.parametrize(("citation", "analysis", "observed", "wrong"), [
    ("붙잡다", "붙잡+았+어요", "붙잡았어요", "붙자왔어요"),
    ("구르다", "구르+었+다", "굴렀다", "구렀다"),
    ("머무르다", "머무르+어+요", "머물러요", "머무러요"),
    ("잇따르다", "잇따르+았+다", "잇따랐다", "잇딸랐다"),
    ("뒤따르다", "뒤따르+아", "뒤따라", "뒤딸라"),
])
def test_korean_motion_predicates_keep_regular_forms_distinct(citation, analysis, observed, wrong):
    assert korean_inflection(_word(observed, "VERB", lemma=analysis), citation, "verb")
    assert not korean_inflection(_word(wrong, "VERB", lemma=analysis), citation, "verb")


@pytest.mark.parametrize(("citation", "analysis", "observed", "wrong"), [
    ("살다", "살+는", "사는", "살는"),
    ("살다", "살+는지+는", "사는지는", "살는지는"),
    ("살다", "살+ㄹ지+는", "살지는", "사지는"),
    ("살다", "살+시+ㄴ다고", "사신다고", "살신다고"),
    ("살다", "살+시+었+다고+요", "사셨다고요", "살셨다고요"),
    ("열다", "열+세요", "여세요", "열세요"),
    ("만들다", "만들+니까", "만드니까", "만들니까"),
    ("알다", "알+는지", "아는지", "알는지"),
    ("살다", "살+고", "살고", "사고"),
    ("살다", "살+면", "살면", "사면"),
    ("살다", "살+았+어요", "살았어요", "샀어요"),
    ("사다", "사+았+어요", "샀어요", "살았어요"),
    ("사다", "사+시+었+어요", "사셨어요", "살았어요"),
    ("읽다", "읽+는", "읽는", "이는"),
])
def test_l_final_predicates_drop_the_coda_only_before_selected_endings(citation, analysis, observed, wrong):
    assert korean_inflection(_word(observed, "VERB", lemma=analysis), citation, "verb")
    assert not korean_inflection(_word(wrong, "VERB", lemma=analysis), citation, "verb")


@pytest.mark.parametrize(("citation", "analysis", "observed", "wrong"), [
    ("닫다", "닫+는다+고", "닫는다고", "닫은다고"),
    ("먹다", "먹+ㄴ다고", "먹는다고", "먹은다고"),
    ("살다", "살+는다고", "산다고", "사는다고"),
    ("하다", "하+ㄴ다+고", "한다고", "하는다고"),
    ("돕다", "돕+ㄴ다고", "돕는다고", "도운다고"),
    ("돕다", "돕+으시+ㄴ다고", "도우신다고", "돕으신다고"),
    ("앓다", "앓+으시+었+다고", "앓으셨다고", "앓셨다고"),
])
def test_reported_present_and_honorifics_use_the_predicate_ending(citation, analysis, observed, wrong):
    assert korean_inflection(_word(observed, "VERB", lemma=analysis), citation, "verb")
    assert not korean_inflection(_word(wrong, "VERB", lemma=analysis), citation, "verb")


@pytest.mark.parametrize(("surface", "stem", "end", "parts", "citation", "pos"), [
    ("가요", "가", 1, (("어요", "EF", 0, 2),), "가다", "verb"),
    ("와요", "오", 1, (("어요", "EF", 0, 2),), "오다", "verb"),
    ("갔어요", "가", 1, (("었", "EP", 0, 1), ("어요", "EF", 1, 3)), "가다", "verb"),
    ("바빠요", "바쁘", 2, (("어요", "EF", 1, 3),), "바쁘다", "adjective"),
    ("추워요", "춥", 2, (("어요", "EF", 1, 3),), "춥다", "adjective"),
    ("만들어요", "만들", 2, (("어요", "EF", 2, 4),), "만들다", "verb"),
])
def test_aligned_ending_checks_the_spelling_of_an_opaque_lemma(surface, stem, end, parts, citation, pos):
    word = _word(surface, "NOUN", (stem, "VV" if pos == "verb" else "VA-I", 0, end), *parts)
    assert korean_stem_evidence(word, citation, pos, 0, end)
    assert not korean_inflection(word, citation, "adjective" if pos == "verb" else "verb")
    other = "쉬" + surface[1:]
    assert not korean_inflection(word.model_copy(update={"text": other, "lemma": other}), citation, pos)


def test_aligned_forms_cannot_select_the_wrong_homograph():
    lives = _word("사는", "VERB", ("살", "VV", 0, 1), ("는", "ETM", 1, 2))
    buys = _word("사는", "VERB", ("사", "VV", 0, 1), ("는", "ETM", 1, 2))
    assert korean_stem_evidence(lives, "살다", "verb", 0, 1)
    assert korean_stem_evidence(buys, "사다", "verb", 0, 1)
    assert not korean_stem_evidence(lives, "사다", "verb", 0, 1)
    assert not korean_stem_evidence(buys, "살다", "verb", 0, 1)


def test_saneun_requires_evidence_for_the_intended_citation():
    residence = _word("사는", "VERB", lemma="살+는")
    purchase = _word("사는", "VERB", lemma="사+는")
    assert korean_stem_evidence(residence, "살다", "verb", 0, 1)
    assert korean_stem_evidence(purchase, "사다", "verb", 0, 1)
    assert not korean_stem_evidence(residence, "사다", "verb", 0, 1)
    assert not korean_stem_evidence(purchase, "살다", "verb", 0, 1)


def test_aligned_hangul_blocks_must_still_reconstruct_the_inflected_word():
    drink = _word("마셔요", "VERB", ("마시", "VV", 0, 2), ("어요", "EF", 1, 3), lemma="마셔+요")
    assert korean_stem_evidence(drink, "마시다", "verb", 0, 2)
    assert not korean_stem_evidence(drink, "마시다", "verb", 0, 1)
    assert not korean_inflection(drink.model_copy(update={"lemma": "먹+어+요"}), "마시다", "verb")
    buy = _word("사는", "VERB", ("살", "VV", 0, 1), ("는", "ETM", 1, 2), lemma="사+는")
    assert not korean_inflection(buy, "살다", "verb")


@pytest.mark.parametrize(("surface", "ending", "kind"), [
    ("걸을", "ᆯ", "ETM"), ("걸어요", "어요", "EF"), ("걸으면", "으면", "EC"),
])
def test_irregular_d_requires_the_irregular_reading(surface, ending, kind):
    ending_part = (ending, kind, 1, len(surface))
    walk = _word(surface, "VERB", ("걷", "VV-I", 0, 1), ending_part)
    collect = _word(surface, "VERB", ("걷", "VV-R", 0, 1), ending_part)
    assert korean_inflection(walk, "걷다", "verb")
    assert not korean_inflection(collect, "걷다", "verb")


@pytest.mark.parametrize(("surface", "lemma", "parts", "citation", "pos"), [
    ("어때요", "어때+이+요", (("어떻", "VA-I", 0, 2), ("어요", "EF", 1, 3)), "어떻다", "adjective"),
    ("켰어요", "켰+어요", (("켜", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3)), "켜다", "verb"),
    ("잘해요", "잘해요", (("잘", "MAG", 0, 1), ("하", "XSV", 1, 2), ("어요", "EF", 1, 3)), "잘하다", "verb"),
    ("가고요", "가고요", (("가", "VV", 0, 1), ("고", "EC", 1, 2), ("요", "JX", 2, 3)), "가다", "verb"),
    ("물으셨어요", "물으셨어요", (
        ("묻", "VV-I", 0, 1), ("으시", "EP", 1, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5),
    ), "묻다", "verb"),
])
def test_kiwi_reads_opaque_kaist_lemmas_without_inventing_an_ending(surface, lemma, parts, citation, pos):
    token = _word(surface, "VERB", *parts, lemma=lemma)
    assert korean_inflection(token, citation, pos)
    different = "땅" + surface[1:]
    assert not korean_inflection(token.model_copy(update={"text": different, "lemma": different}), citation, pos)


@pytest.mark.parametrize(("citation", "analysis", "observed", "wrong"), [
    ("푸다", "푸+어", "퍼", "풔"),
    ("푸다", "푸+었+어요", "펐어요", "푸었어요"),
    ("푸다", "푸+어서", "퍼서", "풔서"),
    ("푸다", "푸+고", "푸고", "퍼고"),
    ("주다", "주+었+어요", "줬어요", "젔어요"),
    ("배우다", "배우+어", "배워", "배어"),
])
def test_only_puda_loses_u_before_eo(citation, analysis, observed, wrong):
    assert korean_inflection(_word(observed, "VERB", lemma=analysis), citation, "verb")
    assert not korean_inflection(_word(wrong, "VERB", lemma=analysis), citation, "verb")


@pytest.mark.parametrize(("citation", "pos", "analysis", "observed", "wrong"), [
    ("이르다", "verb", "이르+었+어요", "일렀어요", "이렀어요"),
    ("이르다", "verb", "이르+어", "이르러", "이르어"),
    ("이르다", "adjective", "이르+어+요", "일러요", "이러요"),
    ("푸르다", "adjective", "푸르+었+다", "푸르렀다", "풀렀다"),
    ("들르다", "verb", "들르+어", "들러", "들려"),
    ("치르다", "verb", "치르+었+어요", "치렀어요", "칠렀어요"),
])
def test_reu_endings_depend_on_the_lexeme(citation, pos, analysis, observed, wrong):
    tag = "ADJ" if pos == "adjective" else "VERB"
    assert korean_inflection(_word(observed, tag, lemma=analysis), citation, pos)
    assert not korean_inflection(_word(wrong, tag, lemma=analysis), citation, pos)


def test_reaching_a_destination_does_not_match_the_adjective_for_early():
    token = _word("이르렀어요", "VERB", lemma="이르+었+어요")
    assert korean_inflection(token, "이르다", "verb")
    assert not korean_inflection(token, "이르다", "adjective")


def test_korean_shared_syllable_in_an_irregular_nested_stem():
    token = _word("두려워서", "ADJ", lemma="두렵+어서")
    assert korean_stem_evidence(token, "두렵다", "adjective", 0, 3)
    assert not korean_stem_evidence(token, "두렵다", "adjective", 0, 2)
    assert not korean_stem_evidence(token, "두렵다", "adjective", 0, 4)


def test_smooth_and_slippery_have_distinct_irregular_stems():
    for stem, adjective, polite in [("매끄럽", "매끄러운", "매끄러워요"), ("미끄럽", "미끄러운", "미끄러워요")]:
        token = _word(adjective, "ADJ", (stem, "VA-I", 0, 4), ("은", "ETM", 3, 4), lemma=stem + "+은")
        assert korean_inflection(token, stem + "다", "adjective")
        assert not korean_inflection(token, "미끄럽다" if stem == "매끄럽" else "매끄럽다", "adjective")
        polite_form = _word(polite, "ADJ", (stem, "VA-I", 0, 4), ("어요", "EF", 3, 5), lemma=stem + "+어요")
        assert korean_stem_evidence(polite_form, stem + "다", "adjective", 0, 4)
        assert not korean_stem_evidence(polite_form, stem + "다", "adjective", 0, 3)



def _causative():
    return (
        _word("뛰게", "SCONJ", ("뛰", "VV", 0, 1), ("게", "EC", 1, 2)),
        _word("해요", "VERB", ("하", "VX", 0, 1), ("어요", "EF", 0, 2)),
    )


def test_distinguish_meanings_at_each_occurrence_and_abstain_on_conflicts(korean):
    stop = _word(".", "PUNCT")
    free, force = _word("자유롭게", "ADV"), _word("강제로", "ADV")
    report = _read(korean, free, *_causative(), stop, force, *_causative(), stop, *_causative(), stop, free, force, *_causative())
    choices = {korean.resolve_ref("ko-enable"), korean.resolve_ref("ko-require-action")}
    hits = [m for m in report.matched_skills if m.concept_ref in choices]
    assert [m.concept_ref for m in hits] == [korean.resolve_ref("ko-enable"), korean.resolve_ref("ko-require-action")]
    assert len(report.ambiguous_skills) == 2
    for item in report.ambiguous_skills:
        assert set(item.candidate_refs) == choices
        assert report.text[item.start:item.end] == item.text == "뛰게 해요"
        assert item.start > max(b.start for m in hits for b in m.bindings)
    assert korean.resolve_ref("ko-do") not in report.matched_lexical_refs


def test_no_causative_for_an_unrelated_homographic_verb(korean):
    action, _ = _causative()
    other = _word("하락했다", "VERB", ("하락", "NNG", 0, 2), ("하", "XSV", 2, 3), ("었", "EP", 2, 3), ("다", "EF", 3, 4))
    result = _read(korean, action, other)
    assert not result.ambiguous_skills
    assert {"ko-enable", "ko-require-action"}.isdisjoint(_skills(korean, result))



@pytest.mark.parametrize(("finish", "punctuation", "choice"), [
    ("도와주세요", ".", "ko-backdrop"), ("없네요", ".", "ko-unexpected"), ("괜찮을까요", "?", "ko-backdrop"),
    ("가요", ".", None),
])
def test_connector_evidence_and_uncertainty(korean, finish, punctuation, choice):
    report = _read(
        korean,
        _word("떠나는데", "VERB", ("떠나", "VV", 0, 2), ("는데", "EC", 2, 4)),
        _word(finish, "VERB"), _word(punctuation, "PUNCT"),
    )
    pair = {"ko-unexpected", "ko-backdrop"}
    assert set(_skills(korean, report)) & pair == ({choice} if choice else set())
    assert bool(report.ambiguous_skills) == (choice is None)


def test_recollection_uses_only_local_frequency_evidence(korean):
    recollection = _word("읽던", "VERB", ("읽", "VV", 0, 1), ("던", "ETM", 1, 2))
    first = _word("잡지", "NOUN")
    second = _word("소설", "NOUN")
    report = _read(korean, _word("매주", "ADV"), recollection, first, _word(".", "PUNCT"), recollection, second)
    uses = [s for s in _skills(korean, report) if s in {"ko-former-habit", "ko-unfinished"}]
    assert uses == ["ko-former-habit", "ko-unfinished"]


@pytest.mark.parametrize(("verb", "punctuation", "expected"), [
    (_word("읽죠", "VERB", ("읽", "VV", 0, 1), ("죠", "EF", 1, 2)), ".", "ko-gentle-invite"),
    (_word("읽죠", "VERB", ("읽", "VV", 0, 1), ("죠", "EF", 1, 2)), "?", "ko-confirm-fact"),
    (_word("읽었죠", "VERB", ("읽", "VV", 0, 1), ("었", "EP", 1, 2), ("죠", "EF", 2, 3)), ".", "ko-known-fact"),
])
def test_joint_proposal_requires_an_action_and_intonation(korean, verb, punctuation, expected):
    result = _read(korean, _word("함께", "ADV"), verb, _word(punctuation, "PUNCT"))
    family = {"ko-gentle-invite", "ko-gentle-direction", "ko-confirm-fact", "ko-known-fact"}
    assert family.intersection(_skills(korean, result)) == {expected}


def test_no_argument_from_another_sentence_but_keep_a_quoted_title(korean):
    marker = _word("금요일에", "ADV")
    verb = _word("시작한다", "VERB")
    first = _read(korean, marker, _word(".", "PUNCT"), verb)
    second = _read(korean, marker, _word("‘모여라!’라는", "ADV"), _word("행사를", "NOUN"), verb)
    assert "ko-time" not in _skills(korean, first)
    assert "ko-time" in _skills(korean, second)



def test_spacy_derivation_requires_both_a_tagged_suffix_and_a_reconstructed_form(korean):
    good = _word("공부합니다", "VERB", lemma="공부+하+ㅂ니다", tag="ncpa+xsv+ef")
    assert _read(korean, good).derived_words[0].citation == "공부하다"
    for bad in [
        good.model_copy(update={"lemma": "공부+하+었다"}),
        good.model_copy(update={"tag": "ncpa+pvg+ef"}),
        good.model_copy(update={"tag": None}),
    ]:
        assert not _read(korean, bad).derived_words


def test_uncommitted_form_retains_its_analysis_without_semantic_credit(korean):
    word = _word("봤는데", "SCONJ", ("보", "VV", 0, 1), ("었", "EP", 0, 1), ("는데", "EC", 1, 3))
    result = _read(korean, word, _word("좋았다", "ADJ"), _word(".", "PUNCT"))
    ending, = result.word_endings
    assert (ending.form, ending.tag) == ("는데", "EC")
    assert result.text[ending.start:ending.end] == word.text
    assert {"ko-backdrop", "ko-unexpected"}.isdisjoint(_skills(korean, result))


def test_confirmation_does_not_include_obligation_or_open_questions(korean):
    obligation = _word("가야죠", "VERB", ("가", "VV", 0, 1), ("어야죠", "EF", 0, 3))
    result = _read(korean, obligation, _word(".", "PUNCT"))
    assert "ko-known-fact" not in _skills(korean, result)
    question = _read(korean, _word("언제", "ADV"), _word("시작하죠", "VERB"), _word("?", "PUNCT"))
    assert "ko-confirm-fact" not in _skills(korean, question)


def test_html_uses_lexical_evidence_per_occurrence_and_distinguishes_unresolved_skills(korean):
    words = [
        _word("사람", "NOUN"), _word("수", "NOUN", ("수", "NNG", 0, 1)), _word(".", "PUNCT"),
        *_ability(), _word(".", "PUNCT"), *_causative(),
    ]
    report = _read(korean, *words)
    html = render_analysis_report_html(report, analysis=_sentence(*words), inventory=korean.inventory)
    data = json.loads(re.search(r"const popData = (.+);", html)[1])
    count, bound = [v for v in data.values() if v["surface"] == "수"]
    assert len(set(count["candidates"])) == 2
    assert not bound["concept"] and not bound["candidates"]
    assert any(s["role"] == "bound" for s in bound["skills"])
    action = next(v for v in data.values() if v["surface"] == "뛰게")
    assert set(action["unresolved"]) == {
        korean.definition(korean.resolve_ref(key)).sense for key in ("ko-require-action", "ko-enable")
    }



@pytest.mark.parametrize(("surface", "reading"), [
    ("네시간", [("네", "MM", 0, 1), ("시간", "NNG", 1, 3)]),
    ("보내네", [("보내", "VV", 0, 2), ("네", "EF", 2, 3)]),
    ("네", [("네", "MM", 0, 1)]),
])
def test_fixed_reply_requires_a_whole_word_with_the_right_role(korean, surface, reading):
    report = _read(korean, _word(surface, "NOUN", *reading), prepared={"ko-yes"})
    assert korean.resolve_ref("ko-yes") not in {m.concept_ref for m in report.matched_chunks}
    assert report.prepared_token_count == 0
    assert report.prepared_token_count + len(report.later_level_tokens) == report.matched_token_count


def test_fixed_reply_keeps_its_positive_reading(korean):
    report = _read(korean, _word("네", "NUM", ("네", "IC", 0, 1)), _word(".", "PUNCT"), prepared={"ko-yes"})
    assert report.prepared_token_count == 1
    assert korean.resolve_ref("ko-yes") in {m.concept_ref for m in report.matched_chunks}


def test_lexical_connective_and_inflected_condition_have_distinct_endings(korean):
    why = _word("왜냐하면", "CCONJ", ("왜냐하면", "MAG", 0, 4))
    when = _word("필요하면", "SCONJ", ("필요", "NNG", 0, 2), ("하", "XSA", 2, 3), ("면", "EC", 3, 4))
    result = _read(korean, why, when, _word("가요", "VERB"))
    condition, = [m for m in result.matched_skills if m.concept_ref == korean.resolve_ref("ko-if-plan")]
    assert min(b.start for b in condition.bindings) == len(why.text) + 1


@pytest.mark.parametrize(("actor", "permission"), [
    (_word("동생에게", "ADV", ("동생", "NNG", 0, 2), ("에게", "JKB", 2, 4)), True),
    (_word("친구들이", "NOUN", ("친구", "NNG", 0, 2), ("들", "XSN", 2, 3), ("이", "JKS", 3, 4)), True),
    (_word("장치가", "NOUN", ("장치", "NNG", 0, 2), ("가", "JKS", 2, 3)), False),
    (_word("십분만", "ADV", ("십", "NR", 0, 1), ("분", "NNB", 1, 2), ("만", "JX", 2, 3)), False),
])
def test_nested_ability_does_not_by_itself_prove_permission(korean, actor, permission):
    action, bound, _ = _ability()
    _, aux = _causative()
    state = _word("있게", "ADJ", ("있", "VA", 0, 1), ("게", "EC", 1, 2))
    result = _read(korean, actor, action, bound, state, aux)
    skills = _skills(korean, result)
    assert "ko-can" in skills
    assert ("ko-enable" in skills) == permission
    assert "ko-require-action" not in skills
    assert bool(result.ambiguous_skills) != permission


def test_a_topic_marker_on_a_temporal_word_preserves_the_time_adverb(korean):
    today = _word("오늘은", "NOUN", ("오늘", "NNG", 0, 2), ("은", "JX", 2, 3))
    result = _read(korean, today)
    assert set(result.matched_lexical_refs) == {korean.resolve_ref("ko-today")}


@pytest.mark.parametrize(("word", "expected"), [
    (_word("내", "PRON", ("나", "NP", 0, 1), ("의", "JKG", 0, 1)), "ko-informal-my"),
    (_word("내가", "PRON", ("나", "NP", 0, 1), ("가", "JKS", 1, 2)), "ko-informal-i"),
    (_word("제", "ADJ", ("저", "NP", 0, 1), ("의", "JKG", 0, 1)), "ko-my"),
    (_word("제가", "PRON", ("저", "NP", 0, 1), ("가", "JKS", 1, 2)), "ko-i"),
    (_word("네가", "PRON", ("너", "NP", 0, 1), ("가", "JKS", 1, 2)), "ko-you-subject"),
    (_word("네", "PRON", ("너", "NP", 0, 1), ("의", "JKG", 0, 1)), "ko-informal-your"),
    (_word("네", "NUM", ("네", "MM", 0, 1)), "ko-four-before"),
    (_word("이", "DET", ("이", "MM", 0, 1)), "ko-this"),
    (_word("이", "DET", ("이", "NR", 0, 1)), "ko-two"),
    (_word("영이", "NOUN", ("영", "NR", 0, 1), ("이", "JKS", 1, 2)), "ko-zero"),
    (_word("영", "ADV", ("영", "MAG", 0, 1)), "ko-not-in-the-least"),
])
def test_lexical_readings_respect_case_and_prefer_the_attested_category(korean, word, expected):
    result = _read(korean, word)
    assert result.matched_lexical_refs == [korean.resolve_ref(expected)]
    assert not result.polysemous_tokens
    assert not result.matched_chunks


@pytest.mark.parametrize(("word", "target"), [
    (_word("한글로", "ADV", ("한글", "NNG", 0, 2), ("로", "JKB", 2, 3)), "ko-hangul"),
    (_word("아무것도", "ADV", ("아무것", "NP", 0, 3), ("도", "JX", 3, 4)), "ko-anything"),
    (_word("어저께", "NOUN", ("어저께", "MAG", 0, 3)), "ko-yesterday-alt"),
    (_word("예컨대", "ADV", ("예컨대", "MAJ", 0, 3)), "ko-for-instance"),
    (_word("하하", "ADV", ("하하", "IC", 0, 2)), "ko-ha-ha"),
])
def test_an_alternate_dictionary_category_preserves_the_headword(korean, word, target):
    result = _read(korean, word, prepared={target})
    assert result.matched_lexical_refs == [korean.resolve_ref(target)]
    assert result.prepared_token_count == 1


def test_predicate_category_fallback_needs_the_same_reconstructed_citation(korean):
    parts = (("낡", "VA", 0, 1), ("었", "EP", 1, 2), ("고", "EC", 2, 3))
    same = _word("낡았고", "CCONJ", *parts, lemma="낡+았+고")
    conflict = _word("낡았고", "CCONJ", *parts, lemma="맑+았+고")
    expected = korean.resolve_ref("ko-worn-out")
    assert _read(korean, same).matched_lexical_refs == [expected]
    assert expected not in _read(korean, conflict).matched_lexical_refs


@pytest.mark.parametrize(("finish", "contrast"), [
    (_word("달랐다", "ADJ", ("다르", "VA", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3)), True),
    (_word("몰랐다", "VERB", ("모르", "VV", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3)), True),
    (_word("없었다", "ADJ", ("없", "VA", 0, 1), ("었", "EP", 1, 2), ("다", "EF", 2, 3)), True),
    (_word("없앴다", "VERB", ("없애", "VV", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3)), False),
    (_word("없앴다", "VERB"), False),
])
def test_contrast_reads_the_predicate_and_keeps_neutral_form_evidence(korean, finish, contrast):
    start = _word("봤는데", "VERB", ("보", "VV", 0, 1), ("었", "EP", 0, 1), ("는데", "EC", 1, 3))
    report = _read(korean, start, finish)
    assert ("ko-unexpected" in _skills(korean, report)) == contrast
    assert report.word_endings[0].form == "는데"


def test_a_hypothetical_consequence_is_outside_the_contrast(korean):
    action = _word("쓰는데", "VERB", ("쓰", "VV", 0, 1), ("는데", "EC", 1, 3))
    condition = _word("간다면", "VERB", ("가", "VV", 0, 1), ("ᆫ다면", "EC", 0, 3))
    result = _word("없다", "ADJ", ("없", "VA", 0, 1), ("다", "EF", 1, 2))
    assert "ko-unexpected" not in _skills(korean, _read(korean, action, condition, result))
    ramen = _word("라면", "NOUN", ("라면", "NNG", 0, 2))
    assert "ko-unexpected" in _skills(korean, _read(korean, action, ramen, result))


def test_an_explicit_request_takes_priority_over_negative_evidence(korean):
    result = _read(korean, _word("모르는데", "VERB"), _word("다른", "DET"),
                   _word("방법이", "NOUN"), _word("없는지", "ADJ"), _word("알려주세요", "VERB"))
    assert "ko-backdrop" in _skills(korean, result)
    assert "ko-unexpected" not in _skills(korean, result)


def test_unfulfilled_intention_requires_evidence_of_an_obstacle(korean):
    start = [_word("사려고", "VERB"), _word("하는데", "AUX")]
    limit = _word("대형만", "NOUN", ("대형", "NNG", 0, 2), ("만", "JX", 2, 3))
    observed = _word("남았더라", "VERB", ("남", "VV", 0, 1), ("았", "EP", 1, 2), ("더라", "EF", 2, 4))
    assert "ko-unexpected" in _skills(korean, _read(korean, *start, limit, observed))
    assert "ko-unexpected" not in _skills(korean, _read(korean, *start, observed))


def test_remembered_desire_is_not_an_interrupted_action(korean):
    word = _word("원하던", "VERB", ("원하", "VV", 0, 2), ("던", "ETM", 2, 3))
    result = _read(korean, word, _word("가방", "NOUN"))
    assert result.word_endings[0].form == "던"
    assert "ko-unfinished" not in _skills(korean, result)


@pytest.mark.parametrize(("noun", "expected"), [
    ("정류장", "ko-at"), ("역", "ko-at"), ("터미널", "ko-at"),
    ("버스", "ko-origin"), ("택시", "ko-origin"), ("기차", "ko-origin"),
])
def test_getting_off_at_a_stop_or_leaving_the_vehicle(korean, noun, expected):
    form = noun + "에서"
    marked = _word(form, "NOUN", (noun, "NNG", 0, len(noun)), ("에서", "JKB", len(noun), len(form)))
    leave = _word("내려요", "VERB", ("내리", "VV", 0, 2), ("어요", "EF", 1, 3))
    result = _read(korean, marked, leave)
    assert set(_skills(korean, result)) & {"ko-at", "ko-origin"} == {expected}


def test_falling_from_a_height_is_distinct_from_failing_an_exam(korean):
    fall = _word("떨어졌어요", "VERB", ("떨어지", "VV", 0, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    for noun, physical in [("지붕", True), ("시험", False), ("선반", True), ("면접", False)]:
        start = _word(noun + "에서", "NOUN", (noun, "NNG", 0, 2), ("에서", "JKB", 2, 4))
        assert ("ko-origin" in _skills(korean, _read(korean, start, fall))) is physical


def test_comma_after_an_answer_does_not_license_a_vocative(korean):
    name = _word("지훈아", "PROPN", ("지훈", "NNP", 0, 2), ("아", "JKV", 2, 3))
    response = _word("좋아", "ADJ", ("좋", "VA", 0, 1), ("어", "EF", 1, 2))
    negative = _word("아니야", "ADJ", ("아니", "VCN", 0, 2), ("야", "EF", 2, 3))
    pause = _word(",", "PUNCT")
    for first in (name, response, negative):
        actual = _read(korean, first, pause, _word("내일", "NOUN"), _word("보자", "VERB"))
        assert ("ko-call-name" in _skills(korean, actual)) is (first is name)


def test_humble_suffix_requires_a_nominal_base_and_cannot_replace_an_auxiliary(korean):
    word = _word("인사드렸어요", "VERB", ("인사", "NNG", 0, 2), ("드리", "VV", 2, 4),
                 ("었", "EP", 3, 4), ("어요", "EF", 4, 6))
    source = _parsed_korean((word, "ROOT", 0))
    base = "[[인사](concept:ko-greeting)드렸어요](concept:ko-past)"
    annotation = f"[{base}](concept:ko-humble-derive)"
    assert not validate_annotation(korean.inventory, annotation, analysis=source, validation_closure="strict").issues
    missing = validate_annotation(korean.inventory, base, analysis=source, validation_closure="strict")
    assert any(issue.code == "uncovered_text" for issue in missing.issues)
    suffix = korean.resolve_ref("ko-humble-derive")
    withheld = validate_annotation(korean.inventory, annotation, analysis=source, prepared=set(korean.concepts) - {suffix})
    assert any(issue.code == "unprepared_concept" and suffix in issue.concept_refs for issue in withheld.issues)
    assert _read(korean, word, prepared={"ko-greeting", "ko-humble-derive"}).prepared_token_count == 1
    assert _read(korean, word, prepared={"ko-greeting", "ko-offer-respect"}).prepared_token_count == 0
    help_out = _word("도와", "VERB", ("돕", "VV-I", 0, 1), ("어", "EC", 1, 2))
    give = _word("드렸어요", "AUX", ("드리", "VX", 0, 2), ("었", "EP", 1, 2), ("어요", "EF", 2, 4))
    assert "ko-humble-derive" not in _skills(korean, _read(korean, help_out, give))


def test_unknown_detail_and_confirmation_use_the_same_familiar_ending(korean):
    time = _word("언제", "ADV", ("언제", "MAG", 0, 2))
    met = _word("만났지", "VERB", ("만나", "VV", 0, 2), ("었", "EP", 1, 2), ("지", "EF", 2, 3))
    question = _word("?", "PUNCT")
    checks = {"ko-familiar-check", "ko-familiar-wonder", "ko-familiar-tell"}
    for parts, expected in [
        ((met, question), "ko-familiar-check"),
        ((time, met, question), "ko-familiar-wonder"),
        ((met, _word(".", "PUNCT")), "ko-familiar-tell"),
    ]:
        assert set(_skills(korean, _read(korean, *parts))) & checks == {expected}


@pytest.mark.parametrize(("surface", "lemma", "citation", "pos", "parts", "wrong"), [
    ("들어가", "들+어+가+아", "들어가다", "verb",
     [("들어가", "VV", 0, 3), ("어", "EC", 2, 3)], "들아가"),
    ("달라진", "다르+아+지+ㄴ", "달라지다", "verb",
     [("달라지", "VV", 0, 3), ("ᆫ", "ETM", 2, 3)], "달라질"),
    ("돌려받습니다", "돌려받습니다", "돌려받다", "verb",
     [("돌리", "VV", 0, 2), ("어", "EC", 1, 2), ("받", "VV-R", 2, 3), ("습니다", "EF", 3, 6)], "돌려받습니까"),
    ("자유롭게", "자유롭+게", "자유롭다", "adjective",
     [("자유", "NNG", 0, 2), ("롭", "XSA-I", 2, 3), ("게", "EC", 3, 4)], "자유로게"),
    ("자연스러워요", "자연스러워요", "자연스럽다", "adjective",
     [("자연", "NNG", 0, 2), ("스럽", "XSA-I", 2, 5), ("어요", "EF", 4, 6)], "자연스럽어요"),
    ("밤늦게까지", "밤늦게+까지", "밤늦다", "adjective",
     [("밤늦", "VA", 0, 2), ("게", "EC", 2, 3), ("까지", "JX", 3, 5)], "밤늦기까지"),
    ("그랬어", "그랬+어", "그러다", "verb",
     [("그러", "VV", 0, 2), ("었", "EP", 1, 2), ("어", "EF", 2, 3)], "그럿어"),
    ("정했대요", "정했대요", "정하다", "verb",
     [("정하", "VV", 0, 2), ("었", "EP", 1, 2), ("다고", "EC", 2, 3),
      ("하", "VV", 3, 3), ("어요", "EF", 2, 4)], "정했데요"),
    ("가려다가", "가려다가", "가다", "verb",
     [("가", "VV", 0, 1), ("려고", "EC", 1, 2), ("하", "VX", 2, 2), ("다가", "EC", 2, 4)], "가려다니"),
    ("정해야겠어요", "정해야겠어요", "정하다", "verb",
     [("정하", "VV", 0, 2), ("어야", "EC", 1, 3), ("겠", "EP", 3, 4), ("어요", "EF", 4, 6)], "정해야겠네요"),
    ("추워서인지", "추워서+인+지", "춥다", "adjective",
     [("춥", "VA-I", 0, 2), ("어서", "EC", 1, 3), ("이", "VCP", 3, 4), ("ᆫ지", "EC", 3, 5)], "춥어서인지"),
    ("듣고도", "듣+고+도", "듣다", "verb",
     [("듣", "VV-I", 0, 1), ("고", "EC", 1, 2), ("도", "JX", 2, 3)], "들고도"),
])
def test_segmented_compounds_and_contracted_tails(surface, lemma, citation, pos, parts, wrong):
    token = _word(surface, "VERB" if pos == "verb" else "ADJ", *parts, lemma=lemma)
    assert korean_inflection(token, citation, pos)
    assert not korean_inflection(token.model_copy(update={"text": wrong, "lemma": wrong}), citation, pos)
    assert not korean_inflection(token, "읽다", "verb")


def test_collective_agent_in_a_relative_clause_ends_at_its_own_predicate(korean):
    city = _word("시에서", "NOUN", ("시", "NNG", 0, 1), ("에서", "JKB", 1, 3))
    decide = _word("결정한다는", "VERB", ("결정", "NNG", 0, 2), ("하", "XSV", 2, 3), ("ᆫ다는", "ETM", 2, 5))
    rumor = _word("소문이", "NOUN", ("소문", "NNG", 0, 2), ("이", "JKS", 2, 3))
    exists = _word("있어요", "ADJ", ("있", "VA", 0, 1), ("어요", "EF", 1, 3))
    residents = _word("주민이", "NOUN", ("주민", "NNG", 0, 2), ("이", "JKS", 2, 3))
    assert "ko-group-agent" in _skills(korean, _read(korean, city, decide, rumor, exists))
    assert "ko-group-agent" not in _skills(korean, _read(korean, city, residents, decide, rumor, exists))


@pytest.mark.parametrize(("surface", "parts", "expected"), [
    ("늦는대요", [("늦", "VV", 0, 1), ("는대", "EF", 1, 3), ("요", "JX", 3, 4)], "ko-news-short"),
    ("먹재요", [("먹", "VV", 0, 1), ("자고", "EC", 1, 2), ("하", "VV", 2, 2),
             ("어요", "EF", 1, 3)], "ko-proposal-short"),
    ("내래요", [("내", "VV", 0, 1), ("래요", "EF", 1, 3)], "ko-order-short"),
    ("선생님이래요", [("선생", "NNG", 0, 2), ("님", "XSN", 2, 3), ("이", "VCP", 3, 4),
                ("래요", "EF", 4, 6)], "ko-short-identity"),
    ("모래요", [("모래", "NNG", 0, 2), ("요", "JX", 2, 3)], None),
    ("갈래요", [("가", "VV", 0, 1), ("ᆯ래요", "EF", 0, 3)], None),
])
def test_compressed_speech_requires_its_own_source_predicate(korean, surface, parts, expected):
    word = _word(surface, "VERB" if parts[0][1] == "VV" else "NOUN", *parts)
    reports = {"ko-news-short", "ko-proposal-short", "ko-order-short", "ko-short-identity", "ko-check-short-report"}
    actual = set(_skills(korean, _read(korean, word, _word(".", "PUNCT"))))
    assert actual & reports == ({expected} if expected else set())
    if expected in {"ko-short-identity", "ko-news-short"}:
        question = set(_skills(korean, _read(korean, word, _word("?", "PUNCT"))))
        assert question & reports == {"ko-check-short-report"}


def test_contracted_quotation_with_a_reaction_differs_from_advice(korean):
    news = _word("먹는다니", "VERB", ("먹", "VV", 0, 1), ("는다고", "EC", 1, 3),
                 ("하", "VV", 3, 3), ("니", "EC", 3, 4))
    relief = _word("다행이에요", "ADJ", ("다행", "NNG", 0, 2), ("이", "VCP", 2, 3), ("에요", "EF", 3, 5))
    skills = _skills(korean, _read(korean, news, relief))
    assert "ko-heard-reaction" in skills and "ko-advice-reason" not in skills
    reason = _word("늦었으니", "VERB", ("늦", "VV", 0, 1), ("었", "EP", 1, 2), ("으니", "EC", 2, 4))
    hurry = _word("서두르세요", "VERB", ("서두르", "VV", 0, 3), ("세요", "EF", 3, 5))
    skills = _skills(korean, _read(korean, reason, hurry))
    assert "ko-advice-reason" in skills and "ko-heard-reaction" not in skills


@pytest.mark.parametrize(("word", "stem", "suffix", "base", "pattern"), [
    ("경제학", "경제", "학", "ko-economy", "ko-field-suffix"),
    ("문화원", "문화", "원", "ko-culture", "ko-institute-suffix"),
    ("상담료", "상담", "료", "ko-consultation", "ko-fee-suffix"),
    ("연습실", "연습", "실", "ko-practice", "ko-room-suffix"),
    ("신청자", "신청", "자", "ko-application", "ko-participant-suffix"),
])
def test_korean_noun_formation_requires_both_parts(korean, word, stem, suffix, base, pattern):
    token = _word(word, "NOUN", (word, "NNG", 0, 3))
    report = _read(korean, token, prepared={base, pattern})
    evidence, = report.derived_words
    assert evidence.pos == "noun" and evidence.citation == word
    assert report.text[evidence.start:evidence.base_end] == stem
    assert report.text[evidence.base_end:evidence.end] == suffix
    assert evidence.base_refs == (korean.resolve_ref(base),)
    assert report.prepared_token_count == 1
    assert _read(korean, token, prepared={base}).prepared_token_count == 0
    assert _read(korean, token, prepared={pattern}).prepared_token_count == 0
    full = f"[[{stem}](concept:{base}){suffix}](concept:{pattern})"
    sentence = _sentence(token)
    sentence.tokens[0].dependency, sentence.tokens[0].head_start = "ROOT", 0
    assert not validate_annotation(korean.inventory, full, analysis=sentence).issues
    for withheld in (base, pattern):
        ref = korean.resolve_ref(withheld)
        result = validate_annotation(korean.inventory, full, analysis=sentence, prepared=set(korean.concepts) - {ref})
        assert any(e.code == "unprepared_concept" and ref in e.concept_refs for e in result.issues)


def test_korean_nominal_suffix_stops_before_a_particle(korean):
    token = _word("문화원에", "NOUN", ("문화원", "NNG", 0, 3), ("에", "JKB", 3, 4))
    reported = _read(korean, token)
    assert reported.derived_words[0].citation == "문화원"
    assert reported.derived_words[0].base_end == 2
    known = _word("대학원에", "NOUN", ("대학원", "NNG", 0, 3), ("에", "JKB", 3, 4))
    report = _read(korean, known, prepared={"ko-graduate-school"})
    assert not report.derived_words and report.prepared_token_count == 1
    assert korean.resolve_ref("ko-college") not in report.matched_lexical_refs
    # 수도원 (monastery) is unrelated to 수도 (capital city).
    assert not _read(korean, _word("수도원", "NOUN", ("수도원", "NNG", 0, 3))).derived_words

@pytest.mark.parametrize(("noun", "key", "base"), [
    ("설명회", "gathering-suffix", "설명"),
    ("건의문", "written-genre", "건의"),
    ("사진기", "device-suffix", "사진"),
    ("사진가", "expert-suffix", "사진"),
    ("위원회", "gathering-suffix", None),
    ("출입문", "written-genre", None),
])
def test_noun_suffixes_require_an_appropriate_base(korean, noun, key, base):
    token = _word(noun + "에", "NOUN", (noun, "NNG", 0, len(noun)), ("에", "JKB", len(noun), len(noun) + 1))
    report = _read(korean, token)
    skill = korean.resolve_ref("ko-" + key)
    assert any(item.concept_ref == skill for item in report.matched_skills) is bool(base)
    if base:
        assert any(item.citation == noun and item.base_end == len(base) for item in report.derived_words)




@pytest.mark.parametrize(("base", "ending", "expected"), [
    ("참여", "율", "ko-rate-yul"),
    ("할인", "율", "ko-rate-yul"),
    ("가입", "률", "ko-rate-ryul"),
    ("이용", "률", "ko-rate-ryul"),
    ("출석", "율", None),
    ("감소", "률", None),
    ("할인", "률", None),
    ("법", "률", None),
    ("환", "율", None),
])
def test_rate_suffix_depends_on_the_final_consonant(korean, base, ending, expected):
    word = base + ending
    for parts in [
        [(word, "NNG", 0, len(word))],
        [(base, "NNG", 0, len(base)), (ending, "XSN", len(base), len(word))],
    ]:
        read = _read(korean, _word(word, "NOUN", *parts))
        assert set(_skills(korean, read)) & {"ko-rate-yul", "ko-rate-ryul"} == ({expected} if expected else set())


def test_derived_noun_modifier_needs_both_morphemes_before_the_next_noun(korean):
    place = _word("문화원", "NOUN", ("문화원", "NNG", 0, 3))
    name = _word("이름", "NOUN", ("이름", "NNG", 0, 2))
    source = _parsed_korean((place, "nmod:unmarked", 1), (name, "ROOT", 1))
    full = "[[문화](concept:ko-culture)원](concept:ko-institute-suffix) [이름](concept:ko-name)"
    assert not validate_annotation(korean.inventory, full, analysis=source).issues
    for omitted in ("ko-culture", "ko-institute-suffix"):
        ref = korean.resolve_ref(omitted)
        result = validate_annotation(korean.inventory, full, analysis=source, prepared=set(korean.concepts) - {ref})
        assert any(e.code == "unprepared_concept" and ref in e.concept_refs for e in result.issues)
    missing = "[문화](concept:ko-culture)원 [이름](concept:ko-name)"
    issues = validate_annotation(korean.inventory, missing, analysis=source).issues
    assert {e.code for e in issues} >= {"unmatched_dependency", "uncovered_text"}


def test_joined_korean_compounds_keep_case_without_credit_for_a_free_modifier(korean):
    for text, verb, pos, tail in [("큰집", "크", "VA", "집"), ("빈방", "비", "VV", "방")]:
        first = [(verb, pos, 0, 1), ("ᆫ", "ETM", 0, 1)]
        tag = "ADJ" if pos == "VA" else "VERB"
        joined = _word(text + "에", tag, *first, (tail, "NNG", 1, 2), ("에", "JKB", 2, 3))
        school = _word("가요", "VERB", ("가", "VV", 0, 1), ("어요", "EF", 0, 2))
        sentence = _parsed_korean((joined, "obl", 1), (school, "ROOT", 1))
        compound = KoreanInterpretation(sentence).tokens[0]
        assert compound.morphology.get("CaseMark") == "JKB"
        assert (compound.pos, compound.morphemes[0].form) == ("NOUN", text)
        assert "ETM" not in compound.morphology and "Predicate" not in compound.morphology
        assert sentence.tokens[0].morphemes == joined.morphemes
        adjective = _word(text[0], tag, *first)
        noun = _word(tail, "NOUN", (tail, "NNG", 0, 1))
        separate = _parsed_korean((adjective, "acl", 1), (noun, "ROOT", 1))
        separate_reading = KoreanInterpretation(separate)
        assert separate_reading.tokens[0].morphology["ETM"] == "ㄴ"
        assert separate_reading.tokens[2].morphology["Bare"] == "Yes"
    question = _word("넓은지", "ADJ", ("넓", "VA", 0, 1), ("은", "ETM", 1, 2), ("지", "NNG", 2, 3))
    assert KoreanInterpretation(_sentence(question)).tokens[0].morphemes == question.morphemes




def test_korean_decision_and_observation_use_distinct_reasons(korean):
    start = _word("오니까", "VERB", ("오", "VV", 0, 1), ("니까", "EC", 1, 3))
    discovery = _word("보여요", "VERB", ("보이", "VV", 0, 2), ("어요", "EF", 1, 3))
    offer = _word("갈게요", "VERB", ("가", "VV", 0, 1), ("ᆯ게요", "EF", 0, 3))
    choices = {"ko-noticed-result", "ko-reason-for-request"}
    assert set(_skills(korean, _read(korean, start, discovery))) & choices == {"ko-noticed-result"}
    assert set(_skills(korean, _read(korean, start, offer))) & choices == {"ko-reason-for-request"}
    rest = _word("쉴까", "VERB", ("쉬", "VV", 0, 1), ("ᆯ까", "EC", 0, 2))
    intend = _word("해요", "VERB", ("하", "VV", 0, 1), ("어요", "EF", 0, 2))
    plan = _parsed_korean((start, "advcl", 1), (rest, "advcl", 2), (intend, "ROOT", 2))
    skills = set(_skills(korean, analyze_passage(korean.inventory, plan, graph=korean)))
    assert skills & choices == {"ko-reason-for-request"}
    assert "ko-tentative-ha" in skills


def test_exception_and_place_with_similar_spellings(korean):
    move = _word("있어요", "ADJ", ("있", "VA", 0, 1), ("어요", "EF", 1, 3))
    noun = _word("건물", "NOUN", ("건물", "NNG", 0, 2))
    other = _word("외에", "NOUN", ("외", "NNB", 0, 1), ("에", "JKB", 1, 2))
    place = _word("교외에", "NOUN", ("교외", "NNG", 0, 2), ("에", "JKB", 2, 3))
    park = _word("공원도", "NOUN", ("공원", "NNG", 0, 2), ("도", "JX", 2, 3))
    choices = {"ko-beyond-set", "ko-located", "ko-to"}
    assert choices.intersection(_skills(korean, _read(korean, noun, other, park, move))) == {"ko-beyond-set"}
    assert choices.intersection(_skills(korean, _read(korean, place, park, move))) == {"ko-located"}


@pytest.mark.parametrize(("spelling", "base", "other"), [("제게", "저", "나"), ("내게", "나", "너"), ("네게", "너", "저")])
def test_contracted_recipient_keeps_the_pronoun_and_case(korean, spelling, base, other):
    word = _word(spelling, "PRON", (base, "NP", 0, 1), ("에게", "JKB", 0, 2))
    sent = _word("보냈어요", "VERB", ("보내", "VV", 0, 2), ("었", "EP", 1, 2), ("어요", "EF", 2, 4))
    assert korean_stem_evidence(word, base, "pronoun", 0, 1)
    assert not korean_stem_evidence(word, other, "pronoun", 0, 1)
    assert "ko-recipient" in _skills(korean, _read(korean, word, sent))
    for tail, text in [("도", spelling + "도"), ("ᆫ", spelling[:1] + "겐")]:
        marked = _word(text, "PRON", (base, "NP", 0, 1), ("에게", "JKB", 0, 2),
                       (tail, "JX", len(text) - 1, len(text)))
        assert korean_stem_evidence(marked, base, "pronoun", 0, 1)
        assert not korean_stem_evidence(marked, other, "pronoun", 0, 1)
    ending = _word("내게", "VERB", ("내", "VV", 0, 1), ("게", "EC", 1, 2))
    assert not korean_stem_evidence(ending, "나", "pronoun", 0, 1)
    assert "ko-recipient" not in _skills(korean, _read(korean, ending, sent))


def test_joined_help_preserves_the_benefactive_and_lexical_verb(korean):
    fused = _word("도와드릴까요", "VERB", ("도와드리", "VV", 0, 4), ("ᆯ까요", "EF", 3, 6))
    read = _word("읽어드려요", "AUX", ("읽", "VV", 0, 1), ("어", "EC", 1, 2),
                 ("드리", "VX", 2, 4), ("어요", "EF", 3, 5))
    knock = _word("두드려요", "VERB", ("두드리", "VV", 0, 3), ("어요", "EF", 2, 4))
    assert korean_stem_evidence(fused, "돕다", "verb", 0, 2)
    assert not korean_stem_evidence(fused, "드리다", "verb", 0, 2)
    assert "ko-offer-respect" in _skills(korean, _read(korean, fused))
    assert "ko-offer-respect" in _skills(korean, _read(korean, read))
    assert "ko-offer-respect" not in _skills(korean, _read(korean, knock))
    assert fused.morphemes[0].form == "도와드리"


def test_korean_change_of_plan_and_interrupted_action(korean):
    intended = _word("가려다가", "VERB", ("가", "VV", 0, 1), ("려고", "EC", 1, 2),
                     ("하", "VX", 2, 2), ("다가", "EC", 2, 4))
    started = _word("가다가", "VERB", ("가", "VV", 0, 1), ("다가", "EC", 1, 3))
    result = _word("돌아왔어요", "VERB", ("돌아오", "VV", 0, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    choices = {"ko-interruption", "ko-change-intent"}
    assert set(_skills(korean, _read(korean, intended, result))) & choices == {"ko-change-intent"}
    assert set(_skills(korean, _read(korean, started, result))) & choices == {"ko-interruption"}


def test_korean_contracted_plan_preserves_a_separate_de(korean):
    joined = _word("바꾸려는데", "VERB", ("바꾸", "VV", 0, 2), ("려는", "ETM", 2, 4), ("데", "NNB", 4, 5))
    verb = _word("바꾸려는", "VERB", ("바꾸", "VV", 0, 2), ("려는", "ETM", 2, 4))
    noun = _word("데", "NOUN", ("데", "NNB", 0, 1))
    end = _word("어때요", "ADJ", ("어떻", "VA-I", 0, 2), ("어요", "EF", 1, 3))
    question = _word("?", "PUNCT")
    sentence = _parsed_korean((joined, "acl", 1), (end, "ROOT", 1), (question, "punct", 1))
    report = analyze_passage(korean.inventory, sentence, graph=korean)
    assert {"ko-plan-to", "ko-backdrop"} <= set(_skills(korean, report))
    assert sentence.tokens[0].morphemes[-1].tag == "NNB"
    assert "ko-plan-to" not in _skills(korean, _read(korean, verb, noun, end, question))


def test_korean_list_of_nouns_differs_from_actions_and_parallel_facts(korean):
    seat = _word("의자며", "NOUN", ("의자", "NNG", 0, 2), ("이", "VCP", 2, 2), ("며", "EC", 2, 3))
    desk = _word("책상이며", "NOUN", ("책상", "NNG", 0, 2), ("이", "VCP", 2, 3), ("며", "EC", 3, 4))
    smile = _word("웃으며", "VERB", ("웃", "VV", 0, 1), ("으며", "EC", 1, 3))
    sing = _word("노래하며", "VERB", ("노래", "NNG", 0, 2), ("하", "XSV", 2, 3), ("며", "EC", 3, 4))
    talk = _word("말했다", "VERB", ("말", "NNG", 0, 1), ("하", "XSV", 1, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    person = _word("아이는", "NOUN", ("아이", "NNG", 0, 2), ("는", "JX", 2, 3))
    sister = _word("언니는", "NOUN", ("언니", "NNG", 0, 2), ("는", "JX", 2, 3))
    choices = {"ko-list-nouns", "ko-coordinate-facts", "ko-concurrent-actions"}
    assert choices.intersection(_skills(korean, _read(korean, seat, desk))) == {"ko-list-nouns"}
    assert choices.intersection(_skills(korean, _read(korean, person, smile, talk))) == {"ko-concurrent-actions"}
    report = _read(korean, person, sing, sister, talk)
    assert choices.intersection(_skills(korean, report)) == {"ko-coordinate-facts"}


def test_concurrent_action_with_reported_speech(korean):
    # The rain is the subject of 와요. The sister is the one who both
    # smiles and speaks, even if the statistical parse attaches her to 와요.
    source = _parsed_korean(
        (_word("언니가", "NOUN", ("언니", "NNG", 0, 2), ("가", "JKS", 2, 3)), "nsubj", 4),
        (_word("웃으며", "VERB", ("웃", "VV", 0, 1), ("으며", "EC", 1, 3)), "advcl", 4),
        (_word("“", "PUNCT", ("“", "SSO", 0, 1)), "punct", 4),
        (_word("비가", "NOUN", ("비", "NNG", 0, 1), ("가", "JKS", 1, 2)), "nsubj", 4),
        (_word("와요", "VERB", ("오", "VV", 0, 1), ("아요", "EF", 0, 2)), "ccomp", 7),
        (_word("”", "PUNCT", ("”", "SSC", 0, 1)), "punct", 4),
        (_word("라고", "ADP", ("라고", "JKQ", 0, 2)), "case", 4),
        (_word("했어요", "VERB", ("하", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3)), "ROOT", 7),
    )
    source.text = "언니가 웃으며 “비가 와요”라고 했어요"
    for w, start, parent in zip(source.tokens, [0, 4, 8, 9, 12, 14, 15, 18], [12, 12, 12, 12, 18, 12, 12, 18], strict=True):
        w.start, w.end, w.head_start = start, start + len(w.text), parent
    words = KoreanInterpretation(source).tokens
    assert [words[s].head_start for s in (0, 4, 9, 12)] == [18, 18, 12, 18]
    report = analyze_passage(korean.inventory, source, graph=korean)
    assert {"ko-concurrent-actions", "ko-quote-words"} <= set(_skills(korean, report))
    assert "ko-coordinate-facts" not in _skills(korean, report)


def test_korean_quoted_weekday_topic_is_not_silver(korean):
    label = _word("금", "NOUN", ("금", "NNG", 0, 1))
    topic = _word("은", "NOUN", ("은", "JX", 0, 1))
    terms = (_word("‘", "PUNCT", ("‘", "SSO", 0, 1)), label,
             _word("’", "PUNCT", ("’", "SSC", 0, 1)), topic)
    sentence = LinguisticAnalysis(text="‘금’은", tokens=[
        t.model_copy(update={"start": i, "end": i + 1}) for i, t in enumerate(terms)
    ])
    report = analyze_passage(korean.inventory, sentence, graph=korean)
    assert "ko-topic" in _skills(korean, report)
    assert korean.resolve_ref("ko-silver") not in report.matched_lexical_refs
    assert "ko-topic" not in _skills(korean, _read(korean, topic))
    silver = _word("은", "NOUN", ("은", "NNG", 0, 1))
    assert korean.resolve_ref("ko-silver") in _read(korean, silver).matched_lexical_refs

@pytest.mark.parametrize(("prefix", "form", "tag", "expected"), [
    ("(가)", "를", "JKO", "object"),
    ("(나)", "와", "JC", "formal-list"),
    ("(다)", "의", "JKG", "of"),
    ("(가)", "을", "JKO", None),
    ("가)", "를", "JKO", None),
    ("(가)", "와", "VV", None),
    ("대표(가)", "를", "JKO", None),
])
def test_passage_label_hosts_separate_particle_only_if_supported(korean, prefix, form, tag, expected):
    terms = [_word(c, "PUNCT" if c in "()" else "NOUN",
                   (c, {"(": "SSO", ")": "SSC"}.get(c, "NNG"), 0, 1)) for c in prefix]
    terms.append(_word(form, "NOUN", (form, tag, 0, 1)))
    source = LinguisticAnalysis(text=prefix + form, tokens=[
        term.model_copy(update={"start": i, "end": i + 1}) for i, term in enumerate(terms)
    ])
    report = analyze_passage(korean.inventory, source, graph=korean)
    matches = set(_skills(korean, report)) & {"ko-object", "ko-of", "ko-formal-list"}
    assert matches == ({"ko-" + expected} if expected else set())




def test_direct_quotation_with_root_on_closing_mark(korean):
    opener = _word("“", "NOUN", ("“", "SSO", 0, 1))
    quote = _word("가요", "VERB", ("가", "VV", 0, 1), ("어요", "EF", 0, 2))
    closer = _word("”", "PRON", ("”", "SSC", 0, 1))
    marker = _word("라고", "VERB", ("이", "VCP", 0, 0), ("라고", "EC", 0, 2))
    report = _word("했어요", "VERB", ("하", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3))
    source = _parsed_korean((opener, "compound", 1), (quote, "acl", 2), (closer, "ROOT", 2),
                            (marker, "flat", 2), (report, "conj", 2))
    source.text = "“가요”라고 했어요"
    for w, start, parent in zip(source.tokens, [0, 1, 3, 4, 7], [1, 3, 3, 3, 3], strict=True):
        w.start, w.end, w.head_start = start, start + len(w.text), parent
    reading = KoreanInterpretation(source)
    assert [(t.dependency, t.head_start) for t in reading.tokens.values()] == [
        ("punct", 1), ("ccomp", 7), ("punct", 1), ("case", 1), ("ROOT", 7),
    ]
    assert reading.tokens[4].morphemes[0].tag == "JKQ"
    assert source.tokens[2].dependency == "ROOT"
    matched = analyze_passage(korean.inventory, source, graph=korean)
    assert "ko-quote-words" in _skills(korean, matched)
    assert "ko-nominal-report" not in _skills(korean, matched)
    assert "ko-quote-words" not in _skills(korean, _read(korean, quote, closer, marker, report))
    for shown in (True, False):
        label = "[라고](concept:ko-quote-words)" if shown else "라고"
        text = f"“[[가](concept:ko-go)요](concept:ko-polite)”{label} [[했](concept:ko-do)어요](concept:ko-past)"
        errors = validate_annotation(korean.inventory, text, analysis=source, validation_closure="strict").issues
        if shown:
            assert not errors
        else:
            assert any(e.code in {"unmatched_dependency", "uncovered_text"} for e in errors)



def test_korean_agent_source_and_recipient_roles(korean):
    dog = _word("개에게", "NOUN", ("개", "NNG", 0, 1), ("에게", "JKB", 1, 3))
    friend = _word("친구에게", "NOUN", ("친구", "NNG", 0, 2), ("에게", "JKB", 2, 4))
    bite = _word("물렸다", "VERB", ("물리", "VV", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    receive = _word("받았다", "VERB", ("받", "VV", 0, 1), ("았", "EP", 1, 2), ("다", "EF", 2, 3))
    give = _word("줬다", "VERB", ("주", "VV", 0, 1), ("었", "EP", 0, 1), ("다", "EF", 1, 2))
    choices = {"ko-passive-agent", "ko-recipient", "ko-implicit-source"}
    assert choices.intersection(_skills(korean, _read(korean, dog, bite))) == {"ko-passive-agent"}
    assert choices.intersection(_skills(korean, _read(korean, friend, receive))) == {"ko-implicit-source"}
    assert choices.intersection(_skills(korean, _read(korean, dog, give))) == {"ko-recipient"}


def test_korean_nominal_derivation_does_not_reinterpret_case_or_a_verb(korean):
    profession = _word("정치가", "NOUN", ("정치가", "NNG", 0, 3))
    subject = _word("정치가", "NOUN", ("정치", "NNG", 0, 2), ("가", "JKS", 2, 3))
    japanese = _word("일어로", "NOUN", ("일어", "NNP", 0, 2), ("로", "JKB", 2, 3))
    wake = _word("일어나요", "VERB", ("일어나", "VV", 0, 3), ("어요", "EF", 2, 4))
    assert "ko-expert-suffix" in _skills(korean, _read(korean, profession))
    assert "ko-expert-suffix" not in _skills(korean, _read(korean, subject))
    assert "ko-language-suffix" in _skills(korean, _read(korean, japanese))
    assert "ko-language-suffix" not in _skills(korean, _read(korean, wake))


def test_korean_quantity_degree_and_comparison_have_different_hosts(korean):
    noun = _word("친구만큼", "NOUN", ("친구", "NNG", 0, 2), ("만큼", "JKB", 2, 4))
    amount = _word("이만큼", "ADV", ("이만큼", "MAG", 0, 3))
    bound = _word("만큼", "NOUN", ("만큼", "NNB", 0, 2))
    prospective = _word("먹을", "VERB", ("먹", "VV", 0, 1), ("을", "ETM", 1, 2))
    ongoing = _word("먹는", "VERB", ("먹", "VV", 0, 1), ("는", "ETM", 1, 2))
    take = _word("덜어요", "VERB", ("덜", "VV", 0, 1), ("어요", "EF", 1, 3))
    pay = _word("내요", "VERB", ("내", "VV", 0, 1), ("어요", "EF", 0, 2))
    choices = {"ko-limit-by-degree", "ko-benchmark", "ko-proportion"}
    assert choices.intersection(_skills(korean, _read(korean, noun, take))) == {"ko-benchmark"}
    assert choices.isdisjoint(_skills(korean, _read(korean, amount, take)))
    assert choices.intersection(_skills(korean, _read(korean, ongoing, bound, pay))) == {"ko-proportion"}
    report = _read(korean, prospective, bound, take)
    assert choices.intersection(_skills(korean, report)) == {"ko-limit-by-degree"}


def test_korean_discarding_peels_is_not_the_completion_auxiliary(korean):
    peel = _word("까서", "VERB", ("까", "VV", 0, 1), ("어서", "EC", 0, 2))
    eat = _word("먹어", "VERB", ("먹", "VV", 0, 1), ("어", "EC", 1, 2))
    discard = _word("버렸다", "VERB", ("버리", "VV", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    finish = _word("버렸다", "AUX", ("버리", "VX", 0, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    assert "ko-finished-feeling" in _skills(korean, _read(korean, eat, finish))
    for first, second in ((peel, discard), (peel, finish), (eat, discard)):
        assert "ko-finished-feeling" not in _skills(korean, _read(korean, first, second))


def test_korean_observation_and_hypothesis_respect_fused_past(korean):
    watch = _word("보더니", "VERB", ("보", "VV", 0, 1), ("더니", "EC", 1, 3))
    seen = _word("봤더니", "VERB", ("보", "VV", 0, 1), ("았", "EP", 0, 1), ("더니", "EC", 1, 3))
    if_seen = _word("본다면", "VERB", ("보", "VV", 0, 1), ("ᆫ다면", "EC", 0, 3))
    past = _word("봤다면", "VERB", ("보", "VV", 0, 1), ("았", "EP", 0, 1), ("다면", "EC", 1, 3))
    laugh = _word("웃어요", "VERB", ("웃", "VV", 0, 1), ("어요", "EF", 1, 3))
    for form, positive, negative in (("ko-observed-sequence", watch, seen), ("ko-hypothetical", if_seen, past)):
        assert form in _skills(korean, _read(korean, positive, laugh))
        assert form not in _skills(korean, _read(korean, negative, laugh))


@pytest.mark.parametrize(("form", "stem", "tag", "expected"), [
    ("그려졌어요", "그리", "VV", "ko-passive-change"),
    ("지어졌어요", "짓", "VV-I", "ko-passive-change"),
    ("느껴졌어요", "느끼", "VV", "ko-spontaneous-change"),
    ("믿어졌어요", "믿", "VV", "ko-spontaneous-change"),
    ("넓어졌어요", "넓", "VA", "ko-quality-change"),
])
def test_korean_ji_interpretations_are_distinct(korean, form, stem, tag, expected):
    split = form.index("졌")
    word = _word(
        form, "VERB", (stem, tag, 0, len(stem)),
        ("어", "EC", split - 1, split), ("지", "VX", split, split + 1),
        ("었", "EP", split, split + 1), ("어요", "EF", split + 1, len(form)),
    )
    readings = {"ko-passive-change", "ko-spontaneous-change", "ko-quality-change"}
    assert readings.intersection(_skills(korean, _read(korean, word))) == {expected}
    lexical = _word("떨어졌어요", "VERB", ("떨어지", "VV", 0, 3),
                    ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    assert readings.isdisjoint(_skills(korean, _read(korean, lexical)))


@pytest.mark.parametrize(("text", "lemma", "stem", "suffix", "tag"), [
    ("길러요", "길+러+요", "기르", "어요", "EF"),
    ("골라", "골+라", "고르", "어", "EC"),
    ("불렀어요", "불+렀+어요", "부르", "었", "EP"),
])
def test_korean_reu_contractions_require_the_full_stem_and_ending(text, lemma, stem, suffix, tag):
    tail = [("어요", "EF", 2, 4)] if tag == "EP" else []
    word = _word(text, "VERB", (stem, "VV", 0, 1), (suffix, tag, 1, 2 if tail else len(text)), *tail, lemma=lemma)
    assert korean_inflection(word, stem + "다", "verb")
    assert not korean_inflection(word, text[0] + "다", "verb")
    assert not korean_inflection(word, stem + "다", "adjective")
    assert not korean_inflection(word.model_copy(update={"morphemes": ()}), stem + "다", "verb")
    bad = word.model_copy(update={"text": text[0] + "러아", "lemma": text[0] + "+러+아"})
    assert not korean_inflection(bad, stem + "다", "verb")


@pytest.mark.parametrize(("surface", "stem", "ending", "expected"), [
    ("그러네요", "그렇", "네요", True),
    ("그렇네요", "그렇", "네요", True),
    ("파라네", "파랗", "네", True),
    ("조네요", "좋", "네요", False),
    ("그렇어요", "그렇", "어요", False),
    ("그러지만", "그렇", "지만", False),
])
def test_h_irregular_optional_loss_before_ne(surface, stem, ending, expected):
    word = _word(surface, "ADJ", (stem, "VA", 0, len(stem)), (ending, "EF", len(stem), len(surface)),
                 lemma=stem + "+" + ending)
    assert korean_inflection(word, stem + "다", "adjective") == expected


@pytest.mark.parametrize(("mark", "start", "tag", "surface", "expected"), [
    ("?", 3, "SF", "어때요?", True),
    ("!", 3, "SF", "어때요!", True),
    ("!", 3, "SF", "어때요?", False),
    ("요?", 2, "SF", "어때요?", False),
    ("도", 3, "SF", "어때요도", False),
    ("?", 3, "JX", "어때요?", False),
    ("?", 3, "SF", "어떠요?", False),
])
def test_quote_punctuation_requires_a_complete_predicate(mark, start, tag, surface, expected):
    word = _word(surface, "NOUN", ("어떻", "VA-I", 0, 2), ("어요", "EF", 1, 3), (mark, tag, start, 4))
    assert korean_inflection(word, "어떻다", "adjective") == expected


@pytest.mark.parametrize(("surface", "ending", "particle"), [
    ("읽고서야", "고서", "야"),
    ("읽고만", "고", "만"),
    ("읽고는", "고", "는"),
    ("읽는지만", "는지", "만"),
])
def test_focused_connective_keeps_its_particle(surface, ending, particle):
    def word(text, marker):
        return _word(text, "VERB", ("읽", "VV", 0, 1), (ending, "EC", 1, len(text) - 1),
                     (marker, "JX", len(text) - 1, len(text)))

    assert korean_inflection(word(surface, particle), "읽다", "verb")
    assert not korean_inflection(word(surface, "뿐"), "읽다", "verb")
    assert not korean_inflection(word(surface[:-1] + "나", particle), "읽다", "verb")


def test_elapsed_interval_requires_a_duration_and_a_bound_noun(korean):
    hour = _word("시간", "NOUN", ("시간", "NNG", 0, 2))
    day = _word("하루", "NOUN", ("하루", "NNG", 0, 2))
    attempt = _word("번", "NOUN", ("번", "NNB", 0, 1))
    elapsed = _word("만에", "ADV", ("만", "NNB", 0, 1), ("에", "JKB", 1, 2))
    particle = _word("만에", "ADV", ("만", "JX", 0, 1), ("에", "JKB", 1, 2))
    restriction = _word("하루만", "NOUN", ("하루", "NNG", 0, 2), ("만", "JX", 2, 3))
    came = _word("왔어요", "VERB", ("오", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3))

    for period in (hour, day):
        assert "ko-elapsed-interval" in _skills(korean, _read(korean, period, elapsed, came))
    for words in ((attempt, elapsed), (hour, particle), (restriction,), (elapsed,)):
        assert "ko-elapsed-interval" not in _skills(korean, _read(korean, *words, came))


def test_deadline_and_interior_have_separate_particle_roles(korean):
    within = _word("안에", "NOUN", ("안", "NNG", 0, 1), ("에", "JKB", 1, 2))
    submit = _word("제출하세요", "VERB", ("제출", "NNG", 0, 2), ("하", "XSV", 2, 3), ("세요", "EF", 3, 5))
    for boundary in ("오늘", "기한"):
        word = _word(boundary, "NOUN", (boundary, "NNG", 0, 2))
        assert "ko-time" in _skills(korean, _read(korean, word, within, submit))

    bag = _word("가방", "NOUN", ("가방", "NNG", 0, 2))
    exists = _word("있어요", "ADJ", ("있", "VA", 0, 1), ("어요", "EF", 1, 3))
    skills = _skills(korean, _read(korean, bag, within, exists))
    assert "ko-located" in skills
    assert "ko-time" not in skills


def test_paint_colour_differs_from_the_instrument(korean):
    colour = _word("흰색으로", "NOUN", ("흰색", "NNG", 0, 2), ("으로", "JKB", 2, 4))
    brush = _word("붓으로", "NOUN", ("붓", "NNG", 0, 1), ("으로", "JKB", 1, 3))
    paint = _word("칠했다", "VERB", ("칠", "NNG", 0, 1), ("하", "XSV", 1, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))
    roles = {"ko-instrument", "ko-result-ro"}
    assert roles.intersection(_skills(korean, _read(korean, colour, paint))) == {"ko-result-ro"}
    assert roles.intersection(_skills(korean, _read(korean, brush, paint))) == {"ko-instrument"}


def test_colour_in_parallel_topics_requires_a_shared_predicate(korean):
    sky = _word("하늘은", "NOUN", ("하늘", "NNG", 0, 2), ("은", "JX", 2, 3))
    colour = _word("보라색으로", "ADV", ("보라색", "NNG", 0, 3), ("으로", "JKB", 3, 5))
    flower = _word("꽃은", "NOUN", ("꽃", "NNG", 0, 1), ("은", "JX", 1, 2))
    white = _word("흰색으로", "ADV", ("흰색", "NNG", 0, 2), ("으로", "JKB", 2, 4))
    paint = _word("칠했다", "VERB", ("칠", "NNG", 0, 1), ("하", "XSV", 1, 2), ("었", "EP", 1, 2), ("다", "EF", 2, 3))

    def reading(mark, governor):
        sentence = _parsed_korean((sky, "dislocated", 5), (colour, "obl", governor), (_word(mark, "PUNCT"), "punct", 1),
                                  (flower, "dislocated", 5), (white, "obl", 5), (paint, "ROOT", 5))
        # Exercise the stated heads. KAIST attachment repair otherwise
        # connects both phrases to 칠했다 before the role check.
        sentence.analyzer = None
        return KoreanInterpretation(sentence).tokens[sentence.tokens[1].start].morphology.get("CaseRole")

    assert reading(",", 5) == "Result"
    assert reading(".", 5) is None
    assert reading(",", 0) is None


def test_spoken_topic_in_a_polite_fragment(korean):
    question = _word("?", "PUNCT")
    short = _word("건요", "VERB", ("거", "NNB", 0, 1), ("ᆫ", "JX", 0, 1), ("요", "EF", 1, 2))
    demonstrative = _word("이건요", "PRON", ("이거", "NP", 0, 2), ("ᆫ", "JX", 1, 2), ("요", "EF", 2, 3))
    assert korean_stem_evidence(short, "거", "noun", 0, 1)
    assert korean_stem_evidence(demonstrative, "이거", "pronoun", 0, 2)
    assert not korean_stem_evidence(demonstrative, "거", "noun", 0, 2)
    assert not korean_inflection(demonstrative, "이거", "pronoun")
    for token in (short, demonstrative):
        assert {"ko-topic", "ko-polite-fragment"}.issubset(_skills(korean, _read(korean, token, question)))

    split = _word("이건요", "VERB", ("이", "NP", 0, 1), ("이", "VCP", 1, 1),
                  ("건", "EC", 1, 2), ("요", "EF", 2, 3))
    source = _parsed_korean((split, "ROOT", 0), (question, "punct", 0))
    assert KoreanInterpretation(source).tokens[0].morphemes == demonstrative.morphemes
    assert source.tokens[0].morphemes == split.morphemes
    assert not korean_stem_evidence(split, "이거", "pronoun", 0, 2)


@pytest.mark.parametrize(("surface", "base", "tag", "ending", "part"), [
    ("뭘까요", "뭐", "NP", "ᆯ까요", "뭘"),
    ("누군지", "누구", "NP", "ᆫ지", "누군"),
    ("건가요", "거", "NNB", "ᆫ가요", "건"),
    ("걸까요", "거", "NNB", "ᆯ까요", "걸"),
])
def test_copula_consonant_shares_a_syllable_with_a_nominal(surface, base, tag, ending, part):
    end = len(part)
    token = _word(surface, "VERB", (base, tag, 0, end), ("이", "VCP", end, end),
                  (ending, "EF", end - 1, len(surface)))
    pos = "noun" if tag == "NNB" else "pronoun"
    assert korean_stem_evidence(token, base, pos, 0, end)
    assert not korean_stem_evidence(token, base, pos, 0, end + 1)
    assert not korean_inflection(token, base, pos)
    unrelated = _word(surface, "VERB", (base, tag, 0, end), ("이", "JKS", end, end),
                      (ending, "EF", end - 1, len(surface)))
    assert not korean_stem_evidence(unrelated, base, pos, 0, end)


def test_question_echo_distinguishes_statements_instructions_and_copulas(korean):
    statement = _word("읽는다고요", "VERB", ("읽", "VV", 0, 1), ("는다고", "EF", 1, 4), ("요", "JX", 4, 5))
    command = _word("읽으라고요", "VERB", ("읽", "VV", 0, 1), ("으라고", "EF", 1, 4), ("요", "JX", 4, 5))
    copula = _word("의사라고요", "VERB", ("의사", "NNG", 0, 2), ("이", "VCP", 2, 2),
                   ("라고", "EF", 2, 4), ("요", "JX", 4, 5))
    checks = {"ko-echo-statement", "ko-echo-instruction"}
    for word, expected in ((statement, {"ko-echo-statement"}), (command, {"ko-echo-instruction"}), (copula, set())):
        assert checks.intersection(_skills(korean, _read(korean, word, _word("?", "PUNCT")))) == expected
        assert checks.isdisjoint(_skills(korean, _read(korean, word, _word(".", "PUNCT"))))


def test_separation_identifies_a_reference_point_without_a_trip_or_a_fall(korean):
    home = _word("집에서", "NOUN", ("집", "NNG", 0, 1), ("에서", "JKB", 1, 3))
    family = _word("가족하고", "NOUN", ("가족", "NNG", 0, 2), ("하고", "JKB", 2, 4))
    degree = _word("얼마나", "ADV", ("얼마나", "MAG", 0, 3))
    far = _word("멀리", "ADV", ("멀리", "MAG", 0, 2))
    apart = _word("떨어져", "VERB", ("떨어지", "VV", 0, 3), ("어", "EC", 2, 3))
    state = _word("있어요", "AUX", ("있", "VX", 0, 1), ("어요", "EF", 1, 3))
    fall = _word("떨어졌어요", "VERB", ("떨어지", "VV", 0, 3), ("었", "EP", 2, 3), ("어요", "EF", 3, 5))
    cases = {"ko-origin", "ko-at", "ko-distance-from", "ko-comparison-hago", "ko-with-spoken"}
    assert cases.intersection(_skills(korean, _read(korean, home, degree, apart, state))) == {"ko-distance-from"}
    assert cases.intersection(_skills(korean, _read(korean, family, far, apart, state))) == {"ko-comparison-hago"}
    roof = _word("지붕에서", "NOUN", ("지붕", "NNG", 0, 2), ("에서", "JKB", 2, 4))
    assert cases.intersection(_skills(korean, _read(korean, roof, degree, fall))) == {"ko-origin"}


def test_decisions_require_a_nominalized_predicate_and_grounded_conclusions_a_connective(korean):
    open_verb = _word("열기로", "NOUN", ("열", "VV", 0, 1), ("기", "ETN", 1, 2), ("로", "JKB", 2, 3))
    heat = _word("열기로", "NOUN", ("열기", "NNG", 0, 2), ("로", "JKB", 2, 3))
    device = _word("기기로", "NOUN", ("기기", "NNG", 0, 2), ("로", "JKB", 2, 3))
    resolve = _word("했다", "VERB", ("하", "VV", 0, 1), ("었", "EP", 0, 1), ("다", "EF", 1, 2))
    for word in (open_verb, heat, device):
        assert ("ko-decision" in _skills(korean, _read(korean, word, resolve))) is (word is open_verb)
    reason = _word("늦었으므로", "ADJ", ("늦", "VA", 0, 1), ("었", "EP", 1, 2), ("으므로", "EC", 2, 5))
    therefore = _word("그러므로", "CCONJ", ("그러므로", "MAJ", 0, 4))
    stop = _word("그만합시다", "VERB", ("그만하", "VV", 0, 3), ("ᆸ시다", "EF", 2, 5))
    assert "ko-reasoned-result" in _skills(korean, _read(korean, reason, stop))
    assert "ko-reasoned-result" not in _skills(korean, _read(korean, therefore, stop))


def test_korean_nominal_suffix_and_verb_ending_are_not_interchangeable(korean):
    applicant = _word("신청자가", "NOUN", ("신청", "NNG", 0, 2), ("자", "XSN", 2, 3), ("가", "JKS", 3, 4))
    propose = _word("신청하자", "VERB", ("신청", "NNG", 0, 2), ("하", "XSV", 2, 3), ("자", "EF", 3, 4))
    drinking = _word("마실", "VERB", ("마시", "VV", 0, 2), ("ᆯ", "ETM", 1, 2))
    report = _read(korean, applicant, prepared={"ko-application", "ko-participant-suffix"})
    assert report.derived_words[0].citation == "신청자"
    derived, = report.derived_words
    assert report.text[derived.start:derived.base_end] == "신청"
    assert derived.suffix == "자"
    assert report.text[derived.start:derived.end] == "신청자가"
    for word in (propose, drinking):
        report = _read(korean, word)
        assert {"ko-participant-suffix", "ko-room-suffix"}.isdisjoint(_skills(korean, report))
        assert not any(item.pos == "noun" for item in report.derived_words)


def test_korean_daero_needs_a_model_a_trigger_or_an_attached_standard(korean):
    learned = _word("배운", "VERB", ("배우", "VV", 0, 2), ("ᆫ", "ETM", 1, 2))
    instructed = _word("시키는", "VERB", ("시키", "VV", 0, 2), ("는", "ETM", 2, 3))
    ends = _word("끝나는", "VERB", ("끝나", "VV", 0, 2), ("는", "ETM", 2, 3))
    bound = _word("대로", "NOUN", ("대로", "NNB", 0, 2))
    avenue = _word("대로", "NOUN", ("대로", "NNG", 0, 2))
    plan = _word("계획대로", "NOUN", ("계획", "NNG", 0, 2), ("대로", "JX", 2, 4))
    vehicle = _word("대로", "NOUN", ("대", "NNB", 0, 1), ("로", "JKB", 1, 2))
    verb = _word("보내세요", "VERB", ("보내", "VV", 0, 2), ("세요", "EF", 2, 4))
    choices = {"ko-as-agreed", "ko-as-demonstrated", "ko-immediate-followup"}
    for words, expected in (
        ((learned, bound), {"ko-as-demonstrated"}),
        ((instructed, bound), {"ko-as-demonstrated"}),
        ((ends, bound), {"ko-immediate-followup"}),
        ((plan,), {"ko-as-agreed"}),
        ((learned, avenue), set()),
        ((vehicle,), set()),
        ((bound,), set()),
    ):
        assert set(_skills(korean, _read(korean, *words, verb))) & choices == expected


def test_korean_channel_modifies_an_action_or_an_activity_noun(korean):
    object_ = _word("방송을", "NOUN", ("방송", "NNG", 0, 2), ("을", "JKO", 2, 3))
    subject = _word("말이", "NOUN", ("말", "NNG", 0, 1), ("이", "JKS", 1, 2))
    via = _word("통해서", "VERB", ("통하", "VV", 0, 2), ("어서", "EC", 1, 3))
    modifier = _word("통한", "VERB", ("통하", "VV", 0, 2), ("ᆫ", "ETM", 1, 2))
    announcement = _word("공지", "NOUN", ("공지", "NNG", 0, 2))
    friend = _word("친구", "NOUN", ("친구", "NNG", 0, 2))
    told = _word("알렸어요", "VERB", ("알리", "VV", 0, 2), ("었", "EP", 1, 2), ("어요", "EF", 2, 4))
    glad = _word("기뻐요", "ADJ", ("기쁘", "VA", 0, 2), ("어요", "EF", 1, 3))
    senses = {"ko-via-channel", "ko-channel-noun", "ko-done-noun", "ko-cause"}
    for words, expected in (
        ((object_, via, told), "ko-via-channel"),
        ((object_, modifier, announcement), "ko-channel-noun"),
        ((subject, modifier, friend), "ko-done-noun"),
        ((subject, via, glad), "ko-cause"),
    ):
        report = _read(korean, *words)
        assert set(_skills(korean, report)) & senses == {expected}


def test_korean_position_survives_an_attributive_adjective(korean):
    jeans = _word("바지에", "NOUN", ("바지", "NNG", 0, 2), ("에", "JKB", 2, 3))
    small = _word("작은", "ADJ", ("작", "VA", 0, 1), ("은", "ETM", 1, 2))
    hole = _word("구멍이", "NOUN", ("구멍", "NNG", 0, 2), ("이", "JKS", 2, 3))
    happened = _word("났다", "VERB", ("나", "VV", 0, 1), ("었", "EP", 0, 1), ("다", "EF", 1, 2))
    source = _parsed_korean((jeans, "obl", 1), (small, "amod", 2), (hole, "nsubj", 3), (happened, "ROOT", 3))
    assert KoreanInterpretation(source).tokens[0].morphology["CaseRole"] == "Position"
    home = _word("집에", "NOUN", ("집", "NNG", 0, 1), ("에", "JKB", 1, 2))
    going = _word("가는", "VERB", ("가", "VV", 0, 1), ("는", "ETM", 1, 2))
    road = _word("길이", "NOUN", ("길", "NNG", 0, 1), ("이", "JKS", 1, 2))
    source = _parsed_korean((home, "obl", 1), (going, "acl", 2), (road, "nsubj", 3), (happened, "ROOT", 3))
    assert KoreanInterpretation(source).tokens[0].morphology["CaseRole"] == "Destination"


def test_korean_company_allows_an_intervening_object_but_preserves_lists(korean):
    friend = _word("친구와", "NOUN", ("친구", "NNG", 0, 2), ("와", "JKB", 2, 3))
    room = _word("방을", "NOUN", ("방", "NNG", 0, 1), ("을", "JKO", 1, 2))
    together = _word("같이", "ADV", ("같이", "MAG", 0, 2))
    use = _word("써요", "VERB", ("쓰", "VV", 0, 1), ("어요", "EF", 0, 2))
    pen = _word("펜과", "NOUN", ("펜", "NNG", 0, 1), ("과", "JC", 1, 2))
    pencil = _word("연필을", "NOUN", ("연필", "NNG", 0, 2), ("을", "JKO", 2, 3))
    comparison = _word("달라요", "ADJ", ("다르", "VA", 0, 2), ("어요", "EF", 1, 3))
    readings = {"ko-with-formal", "ko-comparison-wa", "ko-formal-list"}
    for words, expected in (
        ((friend, room, together, use), "ko-with-formal"),
        ((pen, pencil, together, use), "ko-formal-list"),
        ((friend, comparison), "ko-comparison-wa"),
    ):
        assert set(_skills(korean, _read(korean, *words))) & readings == {expected}


def test_korean_spending_marks_a_target_while_travel_marks_a_destination(korean):
    trip = _word("여행에", "NOUN", ("여행", "NNG", 0, 2), ("에", "JKB", 2, 3))
    money = _word("돈을", "NOUN", ("돈", "NNG", 0, 1), ("을", "JKO", 1, 2))
    use = _word("써요", "VERB", ("쓰", "VV", 0, 1), ("어요", "EF", 0, 2))
    bank = _word("은행에", "NOUN", ("은행", "NNG", 0, 2), ("에", "JKB", 2, 3))
    deposit = _word("넣어요", "VERB", ("넣", "VV", 0, 1), ("어요", "EF", 1, 3))
    for place, action, expected in ((trip, use, "Target"), (bank, deposit, "Destination")):
        source = _parsed_korean((place, "obl", 2), (money, "obj", 2), (action, "ROOT", 2))
        assert KoreanInterpretation(source).tokens[0].morphology["CaseRole"] == expected


def test_choice_question_requires_two_independently_credited_copulas(korean):
    left = _word("학생이에요", "VERB", ("학생", "NNG", 0, 2), ("이", "VCP", 2, 3), ("에요", "EF", 3, 5))
    right = _word("선생님이에요", "VERB", ("선생님", "NNG", 0, 3), ("이", "VCP", 3, 4), ("에요", "EF", 4, 6))
    a = "[[학생](concept:ko-student)이에요](concept:ko-copula)"
    b = "[[선생님](concept:ko-teacher)이에요](concept:ko-copula)"

    def check(first=a, mark=",", stop="?"):
        source = _parsed_korean((left, "ROOT", 0), (_word(mark, "PUNCT"), "punct", 0),
                                (right, "conj", 0), (_word(stop, "PUNCT"), "punct", 2))
        result = validate_annotation(korean.inventory, first + mark + " " + b + stop, analysis=source)
        return {e.code for e in result.issues}

    assert not check()
    assert "unmatched_dependency" in check("[학생](concept:ko-student)이에요")
    assert "unmatched_dependency" in check(mark=".")
    assert "unmatched_dependency" in check(stop=".")


def test_alternative_uses_complete_questions_and_requires_the_link(korean):
    left = _word("갈까요", "VERB", ("가", "VV", 0, 1), ("ᆯ까요", "EC", 0, 3))
    link = _word("아니면", "SCONJ", ("아니", "VCN", 0, 2), ("면", "EC", 2, 3))
    right = _word("기다릴까요", "VERB", ("기다리", "VV", 0, 3), ("ᆯ까요", "EF", 2, 5))
    comma = _word(",", "PUNCT")
    stop = _word("?", "PUNCT")
    question = _parsed_korean((left, "advcl", 2), (comma, "punct", 0), (link, "advcl", 3),
                              (right, "ROOT", 3), (stop, "punct", 3))
    interpreted = KoreanInterpretation(question)
    first, _, marker, last, _ = interpreted.source.tokens
    assert first.morphemes[-1].tag == "EF" and question.tokens[0].morphemes[-1].tag == "EC"
    assert (first.dependency, marker.dependency) == ("conj", "cc")
    assert first.head_start == marker.head_start == last.start
    a = "[[갈](concept:ko-go)까요](concept:ko-suggest)"
    b = "[[기다릴](concept:ko-wait)까요](concept:ko-suggest)"
    mid = "[아니면](concept:ko-either-question)"

    def check(x=a, y=mid, z=b):
        result = validate_annotation(korean.inventory, f"{x}, {y} {z}?", analysis=question)
        return {e.code for e in result.issues}

    assert not check()
    assert "unmatched_dependency" in check(y="아니면")
    assert "unmatched_dependency" in check(x="[갈](concept:ko-go)까요")
    assert "unmatched_dependency" in check(z="[기다릴](concept:ko-wait)까요")
    paired = _parsed_korean((left, "advcl", 2), (comma, "punct", 0), (right, "ROOT", 2), (stop, "punct", 2))
    assert not validate_annotation(korean.inventory, f"{a}, {b}?", analysis=paired).issues
    condition = _word("휴일이", "NOUN", ("휴일", "NNG", 0, 2), ("이", "JKC", 2, 3))
    source = _parsed_korean((condition, "nsubj", 1), (link, "advcl", 2), (right, "ROOT", 2), (stop, "punct", 2))
    assert "ko-either-question" not in _skills(korean, analyze_passage(korean.inventory, source, graph=korean))



def test_go_itda_uses_the_object_and_auxiliary_to_distinguish_action_and_held_state(korean):
    writing = _word("쓰고", "VERB", ("쓰", "VV", 0, 1), ("고", "EC", 1, 2))
    auxiliary = _word("있어요", "AUX", ("있", "VX", 0, 1), ("어요", "EF", 1, 3))
    for noun, expected, other in [
        ("편지", "ko-progress", "ko-held-state"), ("모자", "ko-held-state", "ko-progress"),
    ]:
        obj = _word(noun + "를", "NOUN", (noun, "NNG", 0, 2), ("를", "JKO", 2, 3))
        source = _parsed_korean((obj, "obj", 1), (writing, "ROOT", 1), (auxiliary, "aux", 1))
        report = analyze_passage(korean.inventory, source, graph=korean)
        assert expected in _skills(korean, report)
        assert other not in _skills(korean, report)
    ambiguous = _read(korean, writing, auxiliary)
    assert not {"ko-held-state", "ko-progress"}.intersection(_skills(korean, ambiguous))


def test_honorific_auxiliary_is_a_separate_prerequisite_from_location_and_progress(korean):
    action = _word("읽고", "VERB", ("읽", "VV", 0, 1), ("고", "EC", 1, 2))
    tail = _word("계세요", "AUX", ("계시", "VX", 0, 2), ("어요", "EF", 1, 3))
    source = _parsed_korean((action, "ROOT", 0), (tail, "aux", 0))
    base = "[[읽](concept:ko-read)고 {}](concept:ko-progress)"
    annotated = base.format("[계세요](concept:ko-respected-auxiliary)")
    assert not validate_annotation(korean.inventory, annotated, analysis=source).issues
    incomplete = validate_annotation(korean.inventory, base.format("계세요"), analysis=source)
    assert any(issue.code == "uncovered_text" for issue in incomplete.issues)
    ref = korean.resolve_ref("ko-respected-auxiliary")
    withheld = validate_annotation(korean.inventory, annotated, analysis=source, prepared=set(korean.concepts) - {ref})
    assert any(issue.code == "unprepared_concept" and ref in issue.concept_refs for issue in withheld.issues)
    location = _word("계세요", "VERB", ("계시", "VV", 0, 2), ("어요", "EF", 1, 3))
    assert "ko-respected-auxiliary" not in _skills(korean, _read(korean, location))



@pytest.mark.parametrize(("end", "mood", "verb", "stem", "skill"), [
    ("없다고", "다고", "말했어요", "말", "report-statement"),
    ("있도록", "도록", "준비했어요", "준비", "outcome-link"),
])
def test_embedded_ability_cannot_displace_a_final_predicate(korean, end, mood, verb, stem, skill):
    action, su, _ = _ability()
    state = _word(end, "ADJ", (end[0], "VA", 0, 1), (mood, "EC", 1, 3), lemma=end[0] + "+" + mood)
    n = len(stem)
    finish = _word(verb, "VERB", (stem, "NNG", 0, n), ("하", "XSV", n, n + 1),
                   ("었", "EP", n, n + 1), ("어요", "EF", n + 1, n + 3), lemma=stem + "+하+었+어요")
    source = _parsed_korean((action, "ROOT", 0), (su, "aux", 0), (state, "fixed", 1), (finish, "conj", 0))
    read, bound, embedded, final = KoreanInterpretation(source).tokens.values()
    assert (final.dependency, final.head_start) == ("ROOT", final.start)
    assert read.head_start == final.start
    assert (bound.head_start, embedded.head_start) == (read.start, bound.start)
    called = analyze_passage(korean.inventory, source, graph=korean)
    assert {"ko-can", "ko-" + skill} <= set(_skills(korean, called))
    finish_text = ("[[말했](concept:ko-say)어요](concept:ko-past)" if stem == "말"
                   else "[[[준비](concept:ko-preparation)했어요](concept:ko-action-derive)](concept:ko-past)")
    annotated = f"[[읽](concept:ko-read)을 수 [{end}](concept:ko-{skill})](concept:ko-can) {finish_text}"
    assert not validate_annotation(korean.inventory, annotated, analysis=source, validation_closure="strict").issues
    ref = korean.resolve_ref("ko-" + skill)
    missing = validate_annotation(korean.inventory, annotated, analysis=source, prepared=set(korean.concepts) - {ref})
    assert any(i.code == "unprepared_concept" and ref in i.concept_refs for i in missing.issues)


@pytest.mark.parametrize(("focus", "skill", "other"), [
    ("만", "sole-action", "possible-case"), ("도", "possible-case", "sole-action"),
])
def test_nominalized_action_with_focus_and_auxiliary(korean, focus, skill, other):
    action = _word("쉬기" + focus, "VERB", ("쉬", "VV", 0, 1), ("기", "ETN", 1, 2), (focus, "JX", 2, 3))
    did = _word("했어요", "AUX", ("하", "VX", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3), lemma="하+었+어요")
    source = _parsed_korean((action, "ROOT", 0), (did, "aux", 0))
    report = analyze_passage(korean.inventory, source, graph=korean)
    assert "ko-" + skill in _skills(korean, report)
    assert "ko-" + other not in _skills(korean, report)
    text = f"[[쉬](concept:ko-rest)기{focus} [했어요](concept:ko-past)](concept:ko-{skill})"
    assert not validate_annotation(korean.inventory, text, analysis=source, validation_closure="strict").issues
    noun = _word("운동" + focus, "NOUN", ("운동", "NNG", 0, 2), (focus, "JX", 2, 3))
    assert "ko-" + skill not in _skills(korean, _read(korean, noun, did))


@pytest.mark.parametrize("text", ["1,200명을", "1,200,000원입니다", "25,000", "1,000만"])
def test_grouped_counts_preserve_a_single_span_for_kiwi(text):
    assert re.fullmatch(GROUPED_COUNT_TOKEN, text)
    assert [t.text for t in TextAnalyzer("ko-KR").make_doc(text)] == [text]


@pytest.mark.parametrize("text", ["3, 000", "0,200원", "3,50", "1,000.20", "1,000원,", "010-2250-1000"])
def test_grouped_counts_do_not_consume_decimals_or_list_markers(text):
    assert not re.fullmatch(GROUPED_COUNT_TOKEN, text)


def test_prospective_decision_and_possibility_have_different_prerequisites(korean):
    tomorrow = _word("내일", "NOUN", ("내일", "NNG", 0, 2))
    may = _word("올지도", "VERB", ("오", "VV", 0, 1), ("ᆯ지", "EC", 0, 2), ("도", "JX", 2, 3))
    unsure = _word("몰라요", "VERB", ("모르", "VV-I", 0, 2), ("어요", "EF", 1, 3), lemma="모르+어요")
    sentence = _parsed_korean((tomorrow, "obl:tmod", 1), (may, "advcl", 2), (unsure, "ROOT", 2))
    report = analyze_passage(korean.inventory, sentence, graph=korean)
    assert "ko-possible-guess" in _skills(korean, report)
    assert {"ko-pending-question", "ko-also"}.isdisjoint(_skills(korean, report))
    assert korean.resolve_ref("ko-not-know") not in report.matched_lexical_refs
    text = "[내일](concept:ko-tomorrow) [[올](concept:ko-come)지도 [몰라요](concept:ko-polite)](concept:ko-possible-guess)"
    assert not validate_annotation(korean.inventory, text, analysis=sentence, validation_closure="strict").issues
    ref = korean.resolve_ref("ko-possible-guess")
    missing = validate_annotation(korean.inventory, text, analysis=sentence, prepared=set(korean.concepts) - {ref})
    assert any(e.code == "unprepared_concept" and ref in e.concept_refs for e in missing.issues)
    decide = _word("정했어요", "VERB", ("정하", "VV", 0, 2), ("었", "EP", 1, 2), ("어요", "EF", 2, 4),
                   lemma="정하+었+어요")
    other = _skills(korean, _read(korean, may, decide))
    assert {"ko-pending-question", "ko-also"} <= set(other)
    assert "ko-possible-guess" not in other


def test_grouped_count_still_requires_every_pronounced_part(korean):
    people = _word("2,000명", "NUM", ("2,000", "SN", 0, 5), ("명", "NNB", 5, 6))
    source = _parsed_korean((people, "ROOT", 0))
    text = "[[2,000](concept:ko-two)](concept:ko-thousand)[명](concept:ko-people-count)"
    result = validate_annotation(korean.inventory, text, analysis=source, validation_closure="strict")
    assert not result.issues
    for key in ("ko-two", "ko-thousand", "ko-people-count"):
        ref = korean.resolve_ref(key)
        missing = validate_annotation(korean.inventory, text, analysis=source, validation_closure="strict",
                                      prepared=set(korean.concepts) - {ref})
        assert any(i.code == "unprepared_concept" and ref in i.concept_refs for i in missing.issues), (key, missing.issues)
    wrong = text.replace("ko-thousand", "ko-hundred")
    assert validate_annotation(korean.inventory, wrong, analysis=source, validation_closure="strict").issues


def test_split_predicates_keep_their_lexical_citation_and_require_the_whole_ending():
    fallen = _word("쓰러져", "VERB", ("쓰러지", "VV", 0, 3), ("어", "EC", 2, 3),
                   lemma="쓰+러+지+어", tag="pvg+ecs+px+ecx")
    assert korean_inflection(fallen, "쓰러지다", "verb")
    assert not korean_inflection(fallen.model_copy(update={"text": "쓰러질"}), "쓰러지다", "verb")
    assert not korean_inflection(fallen, "쓰다", "verb")
    assert not korean_inflection(fallen, "쓰러지다", "adjective")
    rise = _word("높아지지", "AUX", ("높", "VA", 0, 1), ("어", "EC", 1, 2),
                 ("지", "VX", 2, 3), ("지", "EC", 3, 4), lemma="높+아+지+지", tag="paa+ecx+px+ecx")
    assert korean_inflection(rise, "높아지다", "verb")
    assert not korean_inflection(rise.model_copy(update={"text": "높아지니"}), "높아지다", "verb")
    assert not korean_inflection(rise, "높이다", "verb")
    heard = _word("없다더니", "VERB", ("없", "VA", 0, 1), ("다고", "EC", 1, 2),
                  ("하", "VV", 2, 2), ("더니", "EC", 2, 4), tag="paa+ecs")
    assert korean_inflection(heard, "없다", "adjective")
    assert not korean_inflection(heard.model_copy(update={"text": "없다는데"}), "없다", "adjective")
    assert not korean_inflection(heard, "있다", "adjective")


def test_question_can_govern_a_quoted_exclamation_but_not_a_new_sentence(korean):
    who = _word("누가", "PRON", ("누구", "NP", 0, 1), ("가", "JKS", 1, 2))
    said = _word("했어요", "VERB", ("하", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3))
    stop = _word("?", "PUNCT")

    def matched(quote, verb):
        sentence = _parsed_korean((who, "nsubj", 2), (_word(quote, "INTJ"), "ccomp", 2),
                                  (verb, "ROOT", 2), (stop, "punct", 2))
        report = analyze_passage(korean.inventory, sentence, graph=korean)
        return "ko-subject" in _skills(korean, report)

    assert matched("“앗!”", said)
    assert not matched("앗!", said)
    assert not matched("“앗!”", _word("갔어요", "VERB", ("가", "VV", 0, 1), ("었", "EP", 0, 1), ("어요", "EF", 1, 3)))


def test_background_clause_requires_the_whole_modal_predicate(korean):
    source = _parsed_korean(
        (_word("늦었는데", "ADJ", ("늦", "VA", 0, 1), ("었", "EP", 1, 2), ("는데", "EC", 2, 4)), "advcl", 1),
        (_word("갈", "VERB", ("가", "VV", 0, 1), ("ᆯ", "ETM", 0, 1)), "ROOT", 1),
        (_word("수", "NOUN", ("수", "NNB", 0, 1)), "aux", 1),
        (_word("있어요", "ADJ", ("있", "VA", 0, 1), ("어요", "EF", 1, 3)), "fixed", 2),
    )
    setting = "[[[늦](concept:ko-late)었는데](concept:ko-past)](concept:ko-backdrop)"
    ability = "[[갈](concept:ko-go) 수 있어요](concept:ko-can)"
    known = {korean.resolve_ref("ko-" + k) for k in ("late", "past", "backdrop", "go", "can")}
    full = f"{setting} {ability}"
    result = validate_annotation(korean.inventory, full, analysis=source, prepared=known, validation_closure="strict")
    assert not result.issues
    withheld = korean.resolve_ref("ko-can")
    blocked = validate_annotation(korean.inventory, full, analysis=source, prepared=known - {withheld})
    assert any(e.code == "unprepared_concept" and withheld in e.concept_refs for e in blocked.issues)
    incomplete = f"{setting} [갈](concept:ko-go) 수 있어요"
    missing = validate_annotation(korean.inventory, incomplete, analysis=source, validation_closure="strict")
    assert any(e.start == 0 and e.code == "unmatched_dependency" for e in missing.issues)


@pytest.mark.parametrize("stem,skill,modifier,other", [
    ("들", "held-state", "prior-state", "unfinished"),
    ("읽", "progress", "unfinished", "prior-state"),
])
def test_recalled_state_and_interrupted_action_on_an_auxiliary(korean, stem, skill, modifier, other):
    source = _parsed_korean(
        (_word(stem + "고", "VERB", (stem, "VV", 0, 1), ("고", "EC", 1, 2)), "acl", 2),
        (_word("있던", "AUX", ("있", "VX", 0, 1), ("던", "ETM", 1, 2)), "aux", 0),
        (_word("책", "NOUN", ("책", "NNG", 0, 1)), "ROOT", 2),
    )
    skills = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    assert {"ko-" + skill, "ko-" + modifier} <= set(skills)
    assert "ko-" + other not in skills


def test_obligation_is_grounds_for_a_prohibition(korean):
    source = _sentence(
        _word("지켜야", "VERB", ("지키", "VV", 0, 2), ("어야", "EC", 1, 3)),
        _word("하니까", "AUX", ("하", "VX", 0, 1), ("니까", "EC", 1, 3)),
        _word("늦으면", "ADJ", ("늦", "VA", 0, 1), ("으면", "EC", 1, 3)),
        _word("안", "ADV", ("안", "MAG", 0, 1)),
        _word("돼요", "VERB", ("되", "VV", 0, 1), ("어요", "EF", 0, 2)),
    )
    readings = _skills(korean, analyze_passage(korean.inventory, source, graph=korean))
    assert "ko-reason-for-request" in readings and "ko-noticed-result" not in readings
