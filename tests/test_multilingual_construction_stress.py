"""Reviewed token facts isolate construction gaps from optional model accuracy."""

from functools import partial

import pytest
from tests.helpers.benchmark_multilingual_constructions import PROBES, evaluate, reviewed_analysis


# These contrasts isolate clitic placement, inflection and provider membership.
evaluate_form = partial(evaluate, validation_closure="open")


@pytest.mark.parametrize("probe", [
    pytest.param(probe, id=probe.name, marks=pytest.mark.xfail(strict=True, reason=probe.known_gap))
    if probe.known_gap else pytest.param(probe, id=probe.name)
    for probe in PROBES
])
def test_contrastive_construction_contract(probe):
    result = evaluate_form(probe, reviewed_analysis(probe))
    assert not result["search_truncated"]
    assert result["selected_valid"] == probe.should_validate, result["selected_issues"]
    if probe.should_validate:
        assert result["connected_candidates"] >= 1
        assert result["selected_in_valid_candidates"]
    else:
        assert result["connected_candidates"] == 0


def test_clitic_provider_disambiguates_article_even_without_reliable_pos():
    probe = next(p for p in PROBES if p.name == "direct-object")
    prediction = reviewed_analysis(probe)
    prediction.tokens[1].pos = "DET"
    prediction.tokens[1].morphology = {"PronType": "Art"}
    result = evaluate_form(probe, prediction)
    assert result["selected_valid"]
    assert result["connected_candidates"] == 1
    assert result["selected_in_valid_candidates"]


def test_wrong_gender_prediction_requires_review_even_for_unique_match():
    probe = next(p for p in PROBES if p.name == "wrong-gender")
    correct = reviewed_analysis(probe)
    prediction = correct.model_copy(deep=True)
    prediction.provenance = "spacy:de_core_news_sm:3.8.0"
    next(t for t in prediction.tokens if t.text == "Bahn").morphology["Gender"] = "Masc"
    result = evaluate_form(probe, prediction)
    assert result["selected_valid"]
    assert result["state"] == "unique"
    assert not evaluate_form(probe, correct)["selected_valid"]


def test_antecedent_identity_is_a_semantic_audit_boundary():
    for name in ("antecedent-agrees", "antecedent-disagrees"):
        probe = next(p for p in PROBES if p.name == name)
        result = evaluate_form(probe, reviewed_analysis(probe))
        assert result["selected_valid"]
        assert result["connected_candidates"] == 1
        assert probe.semantic_review


def test_missing_model_does_not_waive_preparation_or_verb_provider_membership():
    for name in ("unprepared-noun", "unprepared-pronoun", "wrong-verb-provider"):
        probe = next(p for p in PROBES if p.name == name)
        assert not evaluate_form(probe, None)["selected_valid"]


@pytest.mark.parametrize("name", ["direct-object", "wrong-gender"])
def test_partial_multilingual_grammar_cannot_certify_a_sentence(name):
    probe = next(p for p in PROBES if p.name == name)
    result = evaluate(probe, reviewed_analysis(probe))
    assert not result["selected_valid"]
    assert any(issue["code"] == "dependency_analysis_missing" for issue in result["selected_issues"])
