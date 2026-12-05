from pathlib import Path

import pytest
import yaml
from openl2.courses.construction_matching import Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory, save_inventory
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation


@pytest.fixture
def inventory():
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Words",
                    "kind": "lexical",
                    "concepts": [{"id": "help", "text": "help", "sense": "assist"}, {"id": "how", "text": "how", "sense": "in what way"}],
                },
                {
                    "name": "Object pronouns",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "object-you", "text": "you"}],
                },
                {
                    "name": "Subject pronouns",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "subject-you", "text": "you"}],
                },
                {
                    "name": "Offering assistance",
                    "kind": "communicative_expression",
                    "concepts": [
                        {"id": "offer", "text": "can I help", "sense": "offer assistance", "decomposition": "can I [help](concept:help)"},
                        {
                            "id": "offer-you",
                            "text": "can I help you",
                            "sense": "offer assistance",
                            "decomposition": "can I [help](concept:help) [you](concept:object-you)",
                        },
                        {
                            "id": "offer-how",
                            "text": "how can I help you",
                            "sense": "offer assistance",
                            "decomposition": "[how](concept:how) can I [help](concept:help) [you](concept:object-you)",
                        },
                    ],
                },
            ],
        }
    ).compile()


@pytest.mark.parametrize("text,variant", [("Can I help you?", "offer-you"), ("How can I help you?", "offer-how")])
def test_fixed_variant_pins_object_identity_without_nlp_or_a_provider_slot(inventory, text, variant):
    graph = ProviderGraph(inventory)
    result = propose_material_annotations(inventory, text, prepared={graph.resolve_ref(variant)})
    # Lower-scoring analyses are now retained, including a split offer + you.
    # Only the whole fixed expression closes with this preparation context.
    valid = [candidate for candidate in result.candidates if not candidate.issues]
    assert len(valid) == 1
    candidate = valid[0]
    assert not candidate.issues
    assert graph.resolve_ref("object-you") in candidate.concept_refs
    assert graph.resolve_ref("subject-you") not in candidate.concept_refs
    assert candidate.preparation_refs == [graph.resolve_ref(variant)]
    assert graph.resolve_ref("offer") in propose_material_annotations(inventory, "Can I help?").candidates[0].concept_refs


def test_annotation_cannot_override_the_fixed_object_decomposition(inventory):
    result = validate_material_derivation(inventory, "[Can I help [you](concept:subject-you)](concept:offer-you)?")
    assert "fixed_component_mismatch" in {i.code for i in result.issues}


def test_fixed_component_is_not_independently_taught_by_the_chunk(inventory):
    graph = ProviderGraph(inventory)
    result = validate_material_derivation(inventory, "[you](concept:object-you)", prepared={graph.resolve_ref("offer-you")})
    assert "unprepared_concept" in {i.code for i in result.issues}


@pytest.fixture
def introduction_source():
    return CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Names", "kind": "lexical", "concepts": [{"id": "thomas", "text": "Thomas", "sense": "a person named Thomas"}]},
            {"name": "Subject", "kind": "skill", "skill": {"type": "function_words", "name": "Demonstratives"},
             "concepts": [{"id": "this", "text": "this", "sense": "a nearby referent as subject"}]},
            {"name": "Be", "kind": "skill", "skill": {"type": "morphology", "name": "Present be"},
             "concepts": [{"id": "be", "text": "<Subject> is"}]},
            {"name": "Introductions", "kind": "skill", "skill": {"type": "construction", "name": "Introductions"}, "concepts": [{
                "id": "introduction", "text": "this is <Names>", "sense": "introduce another person",
                "decomposition": "[this is](concept:be) <Names>",
            }]},
        ],
    })


def test_expression_decomposes_through_an_existing_construction(introduction_source):
    inventory = introduction_source.compile()
    graph = ProviderGraph(inventory)
    result = match_template(
        inventory, "This is Thomas.",
        prepared={graph.resolve_ref("introduction"), graph.resolve_ref("thomas")},
        required={graph.resolve_ref("be"), graph.resolve_ref("this")},
    )
    assert result.state == "unique"
    candidate = next(c for c in result.candidates if not c.issues)
    assert {graph.resolve_ref(ref) for ref in ("introduction", "be", "this", "thomas")} == set(candidate.concept_refs)
    saved = validate_template(inventory, "[This is [Thomas](concept:thomas)](concept:introduction).")
    assert not saved.issues
    assert set(saved.concept_refs) == set(candidate.concept_refs)
    independent = validate_template(inventory, "[This](concept:this)", prepared={graph.resolve_ref("introduction")})
    assert "unprepared_concept" in {issue.code for issue in independent.issues}


def test_ambiguous_construction_decomposition_requires_explicit_filler(introduction_source):
    subject = next(group for group in introduction_source.concept_sets if group.name == "Subject")
    subject.concepts.append(subject.concepts[0].model_copy(update={"id": "other-this", "sense": "a contrastive demonstrative subject"}))
    inventory = introduction_source.compile()
    implicit = validate_template(inventory, "[This is [Thomas](concept:thomas)](concept:introduction).")
    assert "fixed_component_unresolved" in {issue.code for issue in implicit.issues}
    explicit = validate_template(
        inventory, "[[[This](concept:this) is](concept:be) [Thomas](concept:thomas)](concept:introduction).", validation_closure="open",
    )
    assert not explicit.issues
    assert ProviderGraph(inventory).resolve_ref("other-this") not in explicit.concept_refs


def test_construction_decomposition_cannot_bypass_its_provider(introduction_source):
    be = next(group for group in introduction_source.concept_sets if group.name == "Be")
    be.concepts[0].text = "<Names> is"
    inventory = introduction_source.compile()
    result = validate_material_derivation(inventory, "[This is [Thomas](concept:thomas)](concept:introduction).")
    assert "fixed_component_unresolved" in {issue.code for issue in result.issues}


@pytest.fixture
def request_source():
    return CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Subject", "kind": "skill", "skill": {"type": "function_words"},
             "concepts": [{"id": "i", "text": "I"}]},
            {"name": "Verb", "kind": "lexical", "concepts": [
                {"id": "receive", "text": "have", "sense": "receive", "pos": "verb"},
                {"id": "possess", "text": "have", "sense": "possess", "pos": "verb"},
            ]},
            {"name": "Item", "kind": "lexical", "concepts": [{"id": "water", "text": "water", "sense": "a drink"}]},
            {"name": "Can questions", "kind": "skill", "skill": {"type": "syntax"},
             "concepts": [{"id": "can", "text": "can <Subject> <Verb, form=base>"}]},
            {"name": "Requests", "kind": "skill", "skill": {"type": "construction", "name": "Requests"}, "concepts": [{
                "id": "request", "text": "can I have <Item>", "sense": "request an item",
                "decomposition": "[can [I](concept:i) [have](concept:receive)](concept:can) <Item>",
            }]},
        ],
    })


@pytest.mark.parametrize("annotation", [
    "[Can I have [water](concept:water)](concept:request)",
    "[Can I [have](concept:receive) [water](concept:water)](concept:request)",
    "[[Can [I](concept:i) [have](concept:receive)](concept:can) [water](concept:water)](concept:request)",
])
def test_nested_decomposition_checks_the_question_without_repeating_markup(request_source, annotation):
    inventory = request_source.compile()
    graph = ProviderGraph(inventory)
    prepared = {graph.resolve_ref(ref) for ref in ("request", "water")}
    required = {graph.resolve_ref(ref) for ref in ("can", "i", "receive")}
    saved = validate_template(inventory, annotation, prepared=prepared, required=required)
    assert not saved.issues
    assert required <= set(saved.concept_refs)
    assert graph.resolve_ref("possess") not in saved.concept_refs
    assert set(saved.preparation_refs) == prepared  # Chunk-first remains possible.
    result = match_template(inventory, "Can I have water", prepared=prepared, required=required)
    assert result.state == "unique"
    valid = next(candidate for candidate in result.candidates if not candidate.issues)
    assert "[Can I have [water]" in valid.annotated_text
    assert required <= set(valid.concept_refs)
    assert graph.resolve_ref("possess") not in valid.concept_refs


@pytest.mark.parametrize("annotation", [
    "[Can I [have](concept:possess) [water](concept:water)](concept:request)",
    "[[Can [I](concept:i) [have](concept:possess)](concept:can) [water](concept:water)](concept:request)",
])
def test_nested_decomposition_never_overwrites_an_authored_wrong_sense(request_source, annotation):
    checked = validate_material_derivation(request_source.compile(), annotation)
    assert "fixed_component_unresolved" in {issue.code for issue in checked.issues}


def test_nested_decomposition_does_not_bypass_provider_membership(request_source):
    next(group for group in request_source.concept_sets if group.name == "Verb").concepts.pop(0)
    request_source.concept_sets.append(type(request_source.concept_sets[1]).model_validate({
        "name": "Other verbs", "kind": "lexical", "concepts": [{"id": "receive", "text": "have", "sense": "receive", "pos": "verb"}],
    }))
    inventory = request_source.compile()
    checked = validate_material_derivation(inventory, "[Can I have [water](concept:water)](concept:request)")
    assert "provider_mismatch" in {issue.code for issue in checked.issues}


def test_complete_nested_override_validates_without_candidate_generation(request_source, monkeypatch):
    def no_candidate_search(*args, **kwargs):
        pytest.fail("A complete author-supplied tree must not require candidate generation")

    monkeypatch.setattr(Resolver, "resolve", no_candidate_search)
    annotation = "[[Can [I](concept:i) [have](concept:receive)](concept:can) [water](concept:water)](concept:request)"
    assert not validate_template(request_source.compile(), annotation).issues
    # Bypassing discovery never waives the selected tree's provider checks.
    next(group for group in request_source.concept_sets if group.name == "Can questions").concepts[0].text = "can <Item> <Verb, form=base>"
    checked = validate_template(request_source.compile(), annotation)
    assert "provider_mismatch" in {issue.code for issue in checked.issues}


def test_inventory_edit_preserves_unchanged_level_spelling_and_comments(tmp_path: Path):
    for level, groups in [
        ("a1", [{"name": "Greetings", "kind": "communicative_expression", "concepts": [{"text": "hello", "sense": "greet"}]}]),
        ("a2", [
            {"name": "Base", "kind": "communicative_expression", "concepts": [{"text": "thanks", "sense": "thank"}]},
            {"name": "Later", "kind": "communicative_expression", "depends_on": ["Base"], "concepts": [{"text": "please", "sense": "request"}]},
        ]),
    ]:
        path = tmp_path / level / "concepts.yaml"
        path.parent.mkdir()
        path.write_text(
            "# Preserve this authored level.\n" + yaml.safe_dump({"course": "sample", "language": "en", "concept_sets": groups})
        )
    unchanged = tmp_path / "a2/concepts.yaml"
    before = unchanged.read_bytes()
    source = load_inventory(tmp_path)
    greeting = source.concept_sets[0].concepts[0]
    source.concept_sets[0].concepts.append(greeting.model_copy(update={"text": "hi"}))
    assert save_inventory(tmp_path, source) == [tmp_path / "a1/concepts.yaml"]
    assert unchanged.read_bytes() == before


@pytest.mark.parametrize(("surface", "subject"), [("You're", "you"), ("We’re", "we"), ("They're", "they")])
def test_contracted_variant_credits_only_its_own_pronoun(surface, subject):
    pronouns = ["you", "we", "they"]
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "contractions", "language": "en",
        "concept_sets": [
            {"name": "Subjects", "kind": "skill", "skill": {"type": "function_words"},
             "concepts": [{"id": word, "text": word} for word in pronouns]},
            {"name": "Present be", "kind": "skill", "skill": {"type": "morphology"},
             "concepts": [{"id": "are", "text": "you're/we're/they're",
                           "decomposition": "/".join(f"[{word}](concept:{word})'re" for word in pronouns)}]},
        ],
    }).compile()
    graph = ProviderGraph(inventory)
    form = graph.resolve_ref("are")
    reading = validate_material_derivation(inventory, f"[{surface}]({form}).", prepared={form})
    assert not reading.issues, reading.issues
    assert set(reading.concept_refs) == {form, graph.resolve_ref(subject)}
