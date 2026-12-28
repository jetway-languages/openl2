"""Regressions on raw KAIST tokens, through the same definitions sent to consumers."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.dependency_patterns import match_exported_matcher_definition
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.plugins.jetway.sync import course_inventory_payload


@pytest.fixture(scope="module")
def definitions():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    manifest, source = load_library(root)
    assert (manifest.analyzer.provider, manifest.analyzer.model) == ("stanza", "ko")
    inventory = source.compile()
    payload = course_inventory_payload(SimpleNamespace(target_inventory=inventory))
    matchers = {item["key"]: item["matcher_definition"] for skill in payload["skills"] for item in skill["concepts"]}
    assert "ko-roles.ko-topic" in matchers
    return {key.split(".")[-1]: value for key, value in matchers.items()}


@pytest.mark.parametrize(
    ("text", "lemma", "expected"),
    [
        ("개방한대요", "개방+하+대요", {"ko-news-short"}),
        ("한대요", "한대+이+요", {"ko-news-short"}),
        ("온대요", "오+았+대요", {"ko-news-short"}),
        ("마셔요", "마시+어+요", {"ko-polite"}),
        ("침대요", "침대+이+요", set()),
    ],
)
def test_reported_speech_is_distinct_from_polite_present(definitions, text, lemma, expected):
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": text,
            "tokens": [{"text": text, "start": 0, "end": len(text), "pos": "VERB", "lemma": lemma, "dependency": "root", "head_start": 0}],
        }
    )
    assert {
        cid
        for cid in ("ko-polite", "ko-news-short")
        if match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
    } == expected


@pytest.mark.parametrize(
    ("form", "lemma", "expected"),
    [
        ("식중독이라고", "식중독+이+라+고", "ko-report-noun"),
        ("과로라고", "과로+이+라+고", "ko-report-noun"),
        ("쉬라고", "쉬+라+고", "ko-report-request"),
        ("마시라고", "마시+라고", "ko-report-request"),
        ("“고마워”라고", "“고마워”+라고", "ko-quote-words"),
    ],
)
def test_kaist_quotations_retain_their_function_after_export(definitions, form, lemma, expected):
    offset = len(form) + 1
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": f"{form} 했어요",
            "tokens": [
                {"text": form, "start": 0, "end": len(form), "pos": "VERB", "lemma": lemma, "dependency": "root", "head_start": 0},
                {"text": "했어요", "start": offset, "end": offset + 3, "pos": "VERB", "lemma": "하", "dependency": "aux", "head_start": 0},
            ],
        }
    )
    assert {
        cid
        for cid in ("ko-report-noun", "ko-report-request", "ko-quote-words")
        if match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
    } == {expected}


def test_connective_preserves_both_readings_for_sense_annotation(definitions):
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "가서 잤어요",
            "tokens": [
                {"text": "가서", "start": 0, "end": 2, "pos": "SCONJ", "lemma": "가+서", "dependency": "ccomp", "head_start": 3},
                {"text": "잤어요", "start": 3, "end": 6, "pos": "VERB", "lemma": "자+았+어+요", "dependency": "root", "head_start": 3},
            ],
        }
    )
    for cid in ("ko-cause", "ko-then-there"):
        assert match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")


def test_kaist_preserves_the_lexeme_inside_a_construction():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    inventory = load_library(root)[1].compile()
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "읽고 싶어요",
            "tokens": [
                {
                    "text": "읽고",
                    "start": 0,
                    "end": 2,
                    "pos": "VERB",
                    "lemma": "읽+고",
                    "tag": "pvg+ecx",
                    "dependency": "root",
                    "head_start": 0,
                },
                {"text": "싶어요", "start": 3, "end": 6, "pos": "AUX", "lemma": "싶", "tag": "px", "dependency": "aux", "head_start": 0},
            ],
        }
    )
    result = validate_annotation(inventory, "[[읽고](concept:ko-read) 싶어요](concept:ko-want)", analysis=analysis)
    assert not result.issues
    assert not result.unchecked_checks
    wrong = validate_annotation(inventory, "[[읽고](concept:ko-drink) 싶어요](concept:ko-want)", analysis=analysis)
    assert "lexical_lemma_mismatch" in {issue.code for issue in wrong.issues}


def test_kaist_irregular_predicate_keeps_the_lexeme_of_the_whole_word():
    root = Path(__file__).resolve().parents[1] / "libraries" / "ko-kr"
    inventory = load_library(root)[1].compile()
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "걸을 때 너무 고통스럽습니다.",
            "tokens": [
                {
                    "text": "걸을",
                    "start": 0,
                    "end": 2,
                    "pos": "VERB",
                    "lemma": "걷+ㄹ",
                    "tag": "pvg+etm",
                    "dependency": "acl",
                    "head_start": 3,
                },
                {"text": "때", "start": 3, "end": 4, "pos": "NOUN", "lemma": "때", "dependency": "compound", "head_start": 8},
                {"text": "너무", "start": 5, "end": 7, "pos": "ADV", "lemma": "너무", "dependency": "advmod", "head_start": 8},
                {
                    "text": "고통스럽습니다",
                    "start": 8,
                    "end": 15,
                    "pos": "VERB",
                    "lemma": "고통+스럽+습니다",
                    "tag": "ncps+xsm+ef",
                    "dependency": "root",
                    "head_start": 8,
                },
                {"text": ".", "start": 15, "end": 16, "pos": "PUNCT", "lemma": ".", "dependency": "punct", "head_start": 8},
            ],
        }
    )
    annotated = (
        "[[걸을](concept:ko-walk)](concept:ko-next-noun) [때](concept:ko-time-of) "
        "[너무](concept:ko-too) [[고통스럽](concept:ko-painful)습니다](concept:ko-formal)."
    )
    result = validate_annotation(inventory, annotated, analysis=analysis)
    assert not result.issues
    assert not result.unchecked_checks
    wrong = validate_annotation(inventory, annotated.replace("ko-walk", "ko-call-phone"), analysis=analysis)
    assert "lexical_lemma_mismatch" in {issue.code for issue in wrong.issues}
