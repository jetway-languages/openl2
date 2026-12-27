"""Regressions on raw KAIST tokens, through the same definitions sent to consumers."""

from pathlib import Path
from types import SimpleNamespace

import pytest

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
    matchers = {
        item["key"]: item["matcher_definition"]
        for skill in payload["skills"]
        for item in skill["concepts"]
    }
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
    analysis = LinguisticAnalysis.model_validate({
        "text": text,
        "tokens": [dict(text=text, start=0, end=len(text), pos="VERB", lemma=lemma, dependency="root", head_start=0)],
    })
    assert {
        cid for cid in ("ko-polite", "ko-news-short")
        if match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
    } == expected


def test_connective_preserves_both_readings_for_sense_annotation(definitions):
    analysis = LinguisticAnalysis.model_validate({
        "text": "가서 잤어요",
        "tokens": [
            dict(text="가서", start=0, end=2, pos="SCONJ", lemma="가+서", dependency="ccomp", head_start=3),
            dict(text="잤어요", start=3, end=6, pos="VERB", lemma="자+았+어+요", dependency="root", head_start=3),
        ],
    })
    for cid in ("ko-cause", "ko-then-there"):
        assert match_exported_matcher_definition(cid, definitions[cid], analysis, language="ko-kr")
