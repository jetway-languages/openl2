"""Multilingual literals and citation forms retain explicit closure contracts."""

import pytest
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.learning_units import placeholder_ranges
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.preparation import material_preparation_refs


def inventory(language, groups):
    return CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": language, "concept_sets": groups,
    }).compile()


def test_french_question_literal_ignores_analyzer_hyphen_segmentation():
    source = inventory("fr", [
        {"name": "Clause", "kind": "communicative_expression", "concepts": [{"id": "salute", "text": "tu viens", "sense": "you come"}]},
        {"name": "Question", "kind": "skill", "skill": {"type": "syntax"},
         "concepts": [{"id": "question", "text": "est-ce que/qu' <Clause>"}]},
    ])
    analysis = LinguisticAnalysis.model_validate({"text": "Est-ce que tu viens ?", "tokens": [
        {"text": word, "start": start, "end": end}
        for word, start, end in [("Est", 0, 3), ("-ce", 3, 6), ("que", 7, 10), ("tu", 11, 13), ("viens", 14, 19), ("?", 20, 21)]
    ]})
    proposed = match_template(source, analysis.text, analysis=analysis)
    assert any(not c.issues and "question" in c.annotated_text for c in proposed.candidates)


@pytest.mark.parametrize("language,citation,sentence,head", [
    ("de", "die Lehrerin", "als Lehrerin", "Lehrerin"),
    ("fr", "le café", "un café", "café"),
    ("es-mx", "el zapato", "un zapato", "zapato"),
    ("fr", "l’eau", "une eau", "eau"),
])
def test_nominal_article_omission_requires_an_explicit_bare_slot(language, citation, sentence, head):
    prefix = sentence.split()[0]
    source = inventory(language, [
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "noun", "text": citation, "sense": "test noun", "pos": "noun"}]},
        {"name": "Construction", "kind": "skill", "skill": {"type": "syntax"},
         "concepts": [{"id": "bare", "text": prefix + " <Noun, article=absent>"}, {"id": "full", "text": prefix + " <Noun>"}]},
    ])
    annotation = f"[{prefix} [{head}](concept:noun)](concept:bare)"
    result = validate_template(source, annotation)
    assert not result.issues
    assert "word_form_unchecked" not in {check.code for check in result.unchecked_checks}
    assert "feature_unchecked" in {check.code for check in result.unchecked_checks}
    assert validate_template(source, f"[{head}](concept:noun)").issues
    assert validate_template(source, annotation.replace("concept:bare", "concept:full")).issues
    expected_ref = ProviderGraph(source).resolve_ref("bare")
    assert any(not c.issues and expected_ref in c.concept_refs for c in match_template(source, sentence).candidates)


def test_substituted_article_checks_only_an_unchanged_citation_head():
    source = inventory("fr", [
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "book", "text": "un livre", "sense": "book", "pos": "noun"}]},
        {"name": "Article", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [{"id": "the", "text": "le"}]},
    ])
    analysis = LinguisticAnalysis.model_validate({"text": "Le livre", "tokens": [
        {"text": "Le", "start": 0, "end": 2, "lemma": "le", "pos": "DET"},
        {"text": "livre", "start": 3, "end": 8, "lemma": "livre", "pos": "NOUN"},
    ]})
    result = validate_template(source, "[[Le](concept:the) livre](concept:book)", analysis=analysis)
    assert not result.issues
    assert not result.unchecked_checks
    unmarked = validate_template(source, "[Le livre](concept:book)", analysis=analysis)
    assert "lexical_lemma_mismatch" in {issue.code for issue in unmarked.issues}

    analysis.tokens[0].pos = None
    unknown = validate_template(source, "[[Le](concept:the) livre](concept:book)", analysis=analysis)
    assert "word_form_unchecked" in {check.code for check in unknown.unchecked_checks}


def test_french_citation_noun_can_realize_a_licensed_regular_plural():
    source = inventory("fr", [
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "book", "text": "un livre", "sense": "book", "pos": "noun"}]},
        {"name": "Plural", "kind": "skill", "skill": {"type": "morphology"},
         "concepts": [{"id": "plural", "text": "<Noun, article=absent, number=plural, plural_class=regular_s>"}]},
    ])
    analysis = LinguisticAnalysis.model_validate({"text": "livres", "tokens": [
        {"text": "livres", "start": 0, "end": 6, "lemma": "livre", "pos": "NOUN", "morphology": {"Number": "Plur"}},
    ]})
    proposed = match_template(source, analysis.text, analysis=analysis)
    assert any(not c.issues and "plural" in c.annotated_text for c in proposed.candidates)
    assert validate_template(source, "[livres](concept:book)", analysis=analysis).issues
    analysis.tokens[0].morphology.clear()
    changed = validate_template(source, "[livres](concept:book)", analysis=analysis)
    assert "word_form_unchecked" in {check.code for check in changed.unchecked_checks}


def test_german_sharp_s_in_decomposition_preserves_the_literal_span():
    source = inventory("de", [
        {"name": "Verb", "kind": "lexical", "concepts": [{"id": "name", "text": "heißen", "sense": "be called", "pos": "verb"}]},
        {"name": "Introduction", "kind": "communicative_expression", "concepts": [{
            "id": "introduction", "text": "ich heiße", "sense": "introduce oneself",
            "decomposition": "ich [heiße](concept:name)",
        }]},
    ])
    analysis = LinguisticAnalysis.model_validate({"text": "Ich heiße", "tokens": [
        {"text": "Ich", "start": 0, "end": 3},
        {"text": "heiße", "start": 4, "end": 9, "lemma": "heißen", "pos": "VERB", "morphology": {"VerbForm": "Fin"}},
    ]})
    assert not validate_material_derivation(source, "[Ich heiße](concept:introduction)", analysis=analysis).issues


def test_french_structural_root_retains_bare_nominal_license_without_changing_sense():
    source = inventory("fr", [
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "book", "text": "un livre", "sense": "book", "pos": "noun"}]},
        {"name": "Article", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [{"id": "the", "text": "le"}]},
        {"name": "NounPhrase", "templates": [{"text": "<Article> <Noun, article=absent>"}]},
    ])
    annotation = "[Le](concept:the) [livre](concept:book)"
    validated = validate_template(source, annotation)
    assert not validated.issues
    assert material_preparation_refs(source, annotation) == set(validated.preparation_refs)
    wrong = validate_template(source, "[Le](concept:the) [chien](concept:book)", analysis=LinguisticAnalysis.model_validate({
        "text": "Le chien", "tokens": [{"text": "Le", "start": 0, "end": 2}, {"text": "chien", "start": 3, "end": 8, "lemma": "chien", "pos": "NOUN"}],
    }))
    assert wrong.issues


def test_french_wrong_person_is_rejected_and_corrected_facts_are_checked():
    source = inventory("fr", [
        {"name": "Verb", "kind": "lexical", "concepts": [{"id": "like", "text": "aimer", "sense": "like", "pos": "verb"}]},
        {"name": "FirstPerson", "kind": "skill", "skill": {"type": "morphology"},
         "concepts": [{"id": "first", "text": "j'<Verb, form=finite, person=1>"}]},
    ])
    prediction = LinguisticAnalysis.model_validate({"text": "J'aime", "tokens": [
        {"text": "J'", "start": 0, "end": 2},
        {"text": "aime", "start": 2, "end": 6, "lemma": "aimer", "pos": "VERB", "morphology": {"Person": "3", "VerbForm": "Fin"}},
    ]})
    annotation = "[J'[aime](concept:like)](concept:first)"
    assert "feature_mismatch" in {i.code for i in validate_template(source, annotation, analysis=prediction).issues}
    correction = prediction.model_copy(deep=True)
    correction.tokens[1].morphology["Person"] = "1"
    correction.provenance = "author"
    assert not validate_template(source, annotation, analysis=correction).issues


@pytest.mark.parametrize("template,surface,expected", [
    ("je/j' <Verb>", "J'ai", ((2, 4),)),
    ("je/j' <Verb>", "Je parle", ((3, 8),)),
    ("est-ce que/qu' <Clause>", "Est-ce qu'il vient", ((10, 18),)),
    ("ne/n' <Verb> pas", "n'aime pas", ((2, 6),)),
])
def test_source_projection_and_matcher_agree_on_elided_alternatives(template, surface, expected):
    assert placeholder_ranges(template, surface, language="fr") == expected


@pytest.mark.parametrize("language", ["fr", "de"])
def test_unknown_multilingual_annotation_is_a_validation_issue(language):
    source = inventory(language, [{"name": "Words", "kind": "lexical", "concepts": [
        {"id": "word", "text": "test", "sense": "test"},
    ]}])
    assert {issue.code for issue in validate_template(source, "[test](concept:missing)").issues} == {"unknown_concept"}


@pytest.mark.parametrize("language,text,policy", [
    ("fr", "Bonjour", "experimental_french_sentence_root"),
    ("de", "Hallo", "experimental_german_sentence_root"),
])
def test_multilingual_root_evidence_identifies_its_actual_policy(language, text, policy):
    source = inventory(language, [{"name": "Greeting", "kind": "communicative_expression", "concepts": [
        {"id": "greeting", "text": text, "sense": "greet someone"},
    ]}])
    proposals = propose_material_annotations(source, text)
    assert proposals.experimental_root_state == "unique"
    assert proposals.candidates[0].composition.policy == policy
    assert proposals.candidates[0].composition.state == "connected"
