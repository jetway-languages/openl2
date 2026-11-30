from copy import deepcopy

import pytest
from openl2.courses.annotation_normalization import AnnotationNormalizer
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource, course_inventory_authoring_payload
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.operations import CreateTaskOp, OperationError
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.task_files import TaskDocument
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.construction_tools import (
    apply_choose_material_annotation,
    apply_replace_construction_inventory,
    get_material_annotation_candidates,
)
from openl2.mcp.course_design import create_course
from pydantic import ValidationError


@pytest.fixture
def source():
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Drinks",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "coffee", "text": "coffee", "sense": "a drink"},
                        {"id": "water", "text": "water", "sense": "a drink", "pos": "noun"},
                    ],
                },
                {
                    "name": "Other",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "station", "text": "station", "sense": "a place", "pos": "noun"},
                        {"id": "receive", "text": "have", "sense": "receive something"},
                        {"id": "possess", "text": "have", "sense": "possess something"},
                    ],
                },
                {
                    "name": "Coordination",
                    "kind": "skill",
                    "skill": {"name": "Link alternatives", "type": "clause_linking"},
                    "concepts": [{"id": "or", "text": "<Phrase> or <Phrase>"}],
                },
                {"name": "Phrase", "concept_sets": [{"name": "Drinks"}, {"name": "Coordination"}]},
                {"name": "Item", "concept_sets": [{"name": "Drinks"}, {"name": "Coordination", "slots": {"Phrase": "Item"}}]},
                {
                    "name": "Requests",
                    "kind": "skill",
                    "skill": {"name": "Request an item", "type": "construction"},
                    "concepts": [{"id": "request", "text": "can I have <Item>", "decomposition": "can I [have](concept:receive) <Item>"}],
                },
            ],
        }
    )


def test_union_preserves_constructor_scope_and_alias_identity(source):
    graph = ProviderGraph(source.compile())
    item = graph.candidates("Item")
    assert len(item) == 3
    assert next(c for c in item if c.ref == graph.resolve_ref("or")).restrictions
    old = source.compile().concepts
    revised = source.model_copy(deep=True)
    revised.concept_sets.append(type(source.concept_sets[0]).model_validate({"name": "Alias", "concepts": ["concept:coffee"]}))
    assert revised.compile().concepts == old
    assert ProviderGraph(revised.compile()).candidates("Alias")[0].ref == graph.resolve_ref("coffee")
    assert CourseInventoryAuthoringSource.model_validate(course_inventory_authoring_payload(revised)).compile() == revised.compile()


def test_provider_references_preserve_explicit_id_precedence_over_homographic_text():
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Words",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "drink", "text": "water", "sense": "a drink"},
                        {"id": "water", "text": "river", "sense": "a watercourse"},
                    ],
                },
                {"name": "Alias", "concepts": ["concept:water"]},
            ],
        }
    )
    graph = ProviderGraph(source.compile())
    assert graph.concepts[graph.resolve_ref("concept:water")].text == "river"
    assert graph.candidates("Alias")[0].ref == graph.resolve_ref("concept:water")


@pytest.mark.parametrize("article", ["a", "an", "the"])
def test_manual_lexical_span_cannot_hide_an_analyzed_article(source, article):
    revised = source.model_dump(mode="json")
    revised["concept_sets"].append(
        {
            "name": "Articles",
            "kind": "skill",
            "skill": {"name": "Articles", "type": "function_words"},
            "concepts": [{"id": "article", "text": article + " <Drinks>"}],
        }
    )
    inventory = CourseInventoryAuthoringSource.model_validate(revised).compile()
    text = article + " coffee"
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": text,
            "tokens": [
                {"text": article, "start": 0, "end": len(article), "pos": "DET", "lemma": article},
                {"text": "coffee", "start": len(article) + 1, "end": len(text), "pos": "NOUN", "lemma": "coffee"},
            ],
        }
    )
    hidden = validate_template(inventory, f"[{text}](concept:coffee)", analysis=analysis)
    assert {issue.code for issue in hidden.issues} == {"unlicensed_article_realization"}
    explicit = validate_template(inventory, f"[{article} [coffee](concept:coffee)](concept:article)", analysis=analysis)
    assert not explicit.issues
    # Word-span shape is known without NLP; it cannot absorb an extra article.
    unchecked = validate_template(inventory, f"[{text}](concept:coffee)")
    assert {issue.code for issue in unchecked.issues} == {"lexical_span_mismatch"}


def test_manual_choice_checks_known_lemma_but_accepts_corrected_analysis(source):
    inventory = source.compile()
    facts = LinguisticAnalysis.model_validate(
        {
            "text": "water",
            "tokens": [
                {"text": "water", "start": 0, "end": 5, "pos": "NOUN", "lemma": "water"},
            ],
        }
    )
    wrong = validate_template(inventory, "[water](concept:coffee)", analysis=facts)
    assert {i.code for i in wrong.issues} == {"lexical_lemma_mismatch"}
    valid = validate_template(inventory, "[water](concept:water)", analysis=facts)
    assert not valid.issues
    # A bad model lemma can be corrected explicitly without bypassing providers.
    corrected = facts.model_copy(deep=True)
    corrected.tokens[0].lemma = "coffee"
    assert not validate_template(inventory, "[water](concept:coffee)", analysis=corrected).issues


def test_same_named_level_sets_do_not_hide_shared_support_concepts(source):
    data = course_inventory_authoring_payload(source)
    data["concept_sets"].extend(
        [
            {"name": "Names", "support_only": True, "kind": "lexical", "concepts": [{"id": "anna", "text": "Anna", "sense": "a name"}]},
            {
                "name": "Names",
                "level": "a1",
                "support_only": True,
                "kind": "lexical",
                "concepts": [{"id": "thomas", "text": "Thomas", "sense": "a name"}],
            },
        ]
    )
    inventory = CourseInventoryAuthoringSource.model_validate(data).compile()
    assert propose_material_annotations(inventory, "Anna.", level="a1").state == "unique"
    assert propose_material_annotations(inventory, "Thomas.", level="a1").state == "unique"


def test_declared_primitive_decomposition_is_expanded_without_repeated_markup(source):
    data = course_inventory_authoring_payload(source)
    data["concept_sets"][1]["concepts"].append({"id": "person", "text": "person", "sense": "a human being", "pos": "noun"})
    data["concept_sets"].append(
        {
            "name": "Irregular plurals",
            "kind": "skill",
            "skill": {"type": "morphology"},
            "concepts": [{"id": "people", "text": "people", "decomposition": "[people](concept:person)"}],
        }
    )
    inventory = CourseInventoryAuthoringSource.model_validate(data).compile()
    graph = ProviderGraph(inventory)
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "People.",
            "tokens": [
                {"text": "People", "start": 0, "end": 6, "lemma": "people", "pos": "NOUN", "morphology": {"Number": "Plur"}},
                {"text": ".", "start": 6, "end": 7},
            ],
        }
    )
    chosen = validate_material_derivation(inventory, f"[People]({graph.resolve_ref('people')}).", analysis=analysis)
    assert not chosen.issues
    assert graph.resolve_ref("person") in chosen.concept_refs
    checked = validate_material_derivation(inventory, chosen.annotated_text, analysis=analysis, prepared={graph.resolve_ref("people")})
    assert not checked.issues  # Fixed decomposition is available with the taught chunk.


def test_slash_alternatives_require_only_the_realized_fixed_component(source):
    data = course_inventory_authoring_payload(source)
    data["concept_sets"].append(
        {
            "name": "Pronouns",
            "kind": "skill",
            "skill": {"type": "function_words"},
            "concepts": [{"id": "he", "text": "he"}, {"id": "she", "text": "she"}],
        }
    )
    data["concept_sets"].append(
        {
            "name": "Be",
            "kind": "skill",
            "skill": {"type": "morphology"},
            "concepts": [{"id": "is", "text": "he/she is", "decomposition": "[he](concept:he)/[she](concept:she) is"}],
        }
    )
    inventory = CourseInventoryAuthoringSource.model_validate(data).compile()
    graph = ProviderGraph(inventory)
    for realized, absent in [("he", "she"), ("she", "he")]:
        proposal = propose_material_annotations(inventory, realized.capitalize() + " is.")
        assert proposal.state == "unique" and not proposal.candidates[0].issues
        assert graph.resolve_ref(realized) in proposal.candidates[0].concept_refs
        assert graph.resolve_ref(absent) not in proposal.candidates[0].concept_refs


def test_plain_text_coordination_and_repeated_slots(source):
    result = match_template(source.compile(), "Coffee or water?")
    assert result.state == "unique"
    assert not result.candidates[0].issues
    assert len(result.candidates[0].concept_refs) == 3
    assert "[or]" not in result.candidates[0].annotated_text
    repeated = match_template(source.compile(), "Coffee or coffee?")
    assert repeated.state == "unique"
    assert repeated.candidates[0].annotated_text.count("[Coffee]") + repeated.candidates[0].annotated_text.count("[coffee]") == 2


def test_request_uses_declared_have_sense_and_does_not_widen_nested_providers(source):
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    result = match_template(inventory, "Can I have coffee or water?")
    assert result.state == "unique" and not result.candidates[0].issues
    assert graph.resolve_ref("receive") in result.candidates[0].concept_refs
    wrong = result.candidates[0].annotated_text.replace("have ", f"[have]({graph.resolve_ref('possess')}) ")
    assert "fixed_component_mismatch" in {e.code for e in validate_template(inventory, wrong).issues}
    invalid = f"[Can I [have]({graph.resolve_ref('receive')}) [station]({graph.resolve_ref('station')})]({graph.resolve_ref('request')})"
    assert "provider_mismatch" in {e.code for e in validate_template(inventory, invalid).issues}


def test_preparation_checks_the_selected_identity_instead_of_choosing_a_known_sense(source):
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    candidate = propose_material_annotations(inventory, "Can I have coffee?").candidates[0]
    prepared = set(candidate.concept_refs) - {graph.resolve_ref("coffee")}
    checked = validate_material_derivation(inventory, candidate.annotated_text, prepared=prepared)
    assert "unprepared_concept" in {e.code for e in checked.issues}


def test_optional_pos_unknown_is_unchecked_and_known_mismatch_is_rejected(source):
    data = course_inventory_authoring_payload(source)
    data["concept_sets"].append({"name": "Typed", "concept_sets": [{"name": "Drinks", "pos": "verb"}]})
    graph = ProviderGraph(CourseInventoryAuthoringSource.model_validate(data).compile())
    assert [c.ref for c in graph.candidates("Typed")] == [graph.resolve_ref("coffee")]
    assert graph.candidates("Typed")[0].unchecked


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda d: d["concept_sets"].append({"name": "Broken", "concept_sets": [{"name": "Missing"}]}), "Unknown provider"),
        (lambda d: d["concept_sets"].append({"name": "Cycle", "concept_sets": [{"name": "Cycle"}]}), "alias cycle"),
        (lambda d: d["concept_sets"][4]["concept_sets"][1]["slots"].update({"Misspelled": "Drinks"}), "Unknown bound slot"),
    ],
)
def test_invalid_graph_is_rejected(source, change, message):
    data = course_inventory_authoring_payload(source)
    change(data)
    with pytest.raises(ValueError, match=message):
        CourseInventoryAuthoringSource.model_validate(data).compile()


def test_two_specializations_of_same_constructor_are_not_flattened(source):
    data = course_inventory_authoring_payload(source)
    data["concept_sets"].append({"name": "Places", "concepts": ["concept:station"]})
    data["concept_sets"].append(
        {
            "name": "Mixed",
            "concept_sets": [
                {"name": "Coordination", "slots": {"Phrase": "Drinks"}},
                {"name": "Coordination", "slots": {"Phrase": "Places"}},
            ],
        }
    )
    graph = ProviderGraph(CourseInventoryAuthoringSource.model_validate(data).compile())
    assert len(graph.candidates("Mixed")) == 2


def test_manual_language_fallback_and_saved_analysis_are_validated():
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "ja-jp",
            "concept_sets": [
                {"name": "Drink", "kind": "lexical", "concepts": [{"id": "tea", "text": "お茶", "sense": "tea"}]},
                {
                    "name": "Requests",
                    "kind": "skill",
                    "skill": {"type": "construction"},
                    "concepts": [{"id": "request", "text": "<Drink>をください"}],
                },
            ],
        }
    )
    graph = ProviderGraph(source.compile())
    manual = f"[[お茶]({graph.resolve_ref('tea')})をください]({graph.resolve_ref('request')})。"
    assert not validate_template(source.compile(), manual).issues
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "お茶をください。",
            "tokens": [
                {"text": "お茶", "start": 0, "end": 2, "pos": "NOUN"},
                {"text": "をください", "start": 2, "end": 7},
                {"text": "。", "start": 7, "end": 8},
            ],
        }
    )
    payload = {
        "task": "sample.test",
        "outcome": "request tea",
        "lessons": [
            {
                "type": "core",
                "title": "お茶",
                "concepts": ["concept:tea"],
                "exercises": [
                    {
                        "type": "utterance",
                        "id": "EX",
                        "text": "お茶をください。",
                        "annotated_text": manual,
                        "analysis": analysis.model_dump(),
                    }
                ],
            }
        ],
    }
    assert TaskDocument.model_validate(payload).exercises[0].analysis == analysis
    stale = deepcopy(payload)
    stale["lessons"][0]["exercises"][0]["text"] = "別の文。"
    with pytest.raises(ValidationError, match="stale"):
        TaskDocument.model_validate(stale)


def test_mcp_candidate_choice_is_revision_checked_and_preserves_text(tmp_path, monkeypatch, source):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("sample", "Sample", "en", "en", level="main")
    from openl2.mcp.course_design import update_course_metadata
    update_course_metadata("sample", {"validation": {"closure": "open"}})  # Partial template fixture.
    workspace = CourseWorkspace(tmp_path / "sample")
    apply_replace_construction_inventory("sample", "main", source, course_authoring_content_hash(workspace.course_dir))
    graph = ProviderGraph(source.compile())
    workspace.apply(
        CreateTaskOp(
            task_id="sample.choose",
            outcome="choose a drink",
            lessons=(
                {
                    "type": "core",
                    "title": "Coffee or water?",
                    "concepts": [graph.resolve_ref(x) for x in ["coffee", "water", "or", "request"]],
                    "exercises": [
                        {
                            "type": "presentation",
                            "presentation_concepts": [graph.resolve_ref(x) for x in ["coffee", "water", "or"]],
                            "id": "EX",
                            "text": "Coffee or water?",
                        }
                    ],
                },
            ),
        )
    )
    response = get_material_annotation_candidates("sample", "main", "Coffee or water?")
    chosen = response.proposals.candidates[0].annotated_text
    saved = apply_choose_material_annotation("sample", "main", "sample.choose", "core", "EX", chosen, response.content_hash)
    assert saved.changed
    assert workspace.focus_view.repository().load_task_file_document("sample.choose").exercises[0].annotated_text == chosen
    with pytest.raises(OperationError, match="revision conflict"):
        apply_choose_material_annotation("sample", "main", "sample.choose", "core", "EX", chosen, response.content_hash)
    workspace.apply(
        CreateTaskOp(
            task_id="sample.future",
            outcome="identify a station",
            lessons=(
                {
                    "type": "core",
                    "title": "Station",
                    "concepts": [graph.resolve_ref(x) for x in ["coffee", "water", "or", "station"]],
                    "exercises": [{"type": "utterance", "id": "FUTURE", "text": "station"}],
                },
            ),
        )
    )
    future = get_material_annotation_candidates("sample", "main", "station")
    # The owned lexical target has a generated introduction in the teaching
    # plan; its first authored recall example need not be a presentation.
    assert apply_choose_material_annotation(
        "sample", "main", "sample.future", "core", "FUTURE", future.proposals.candidates[0].annotated_text, future.content_hash
    ).changed
    corrected = LinguisticAnalysis.model_validate(
        {
            "text": "Coffee or water?",
            "tokens": [
                {"text": "Coffee", "start": 0, "end": 6, "pos": "NOUN"},
                {"text": "or", "start": 7, "end": 9},
                {"text": "water", "start": 10, "end": 15, "pos": "NOUN"},
                {"text": "?", "start": 15, "end": 16},
            ],
        }
    )
    monkeypatch.setenv("OPENL2_STANZA_MODELS", "{}")
    monkeypatch.setenv("OPENL2_UDPIPE_MODELS", "{}")
    monkeypatch.setenv("OPENL2_SPACY_PYTHON", "/configured/python")
    monkeypatch.setattr("openl2.courses.analysis_provider.spacy_analyses", lambda *a, **kw: [corrected])
    automatic = get_material_annotation_candidates("sample", "main", "Coffee or water?")
    assert automatic.analysis == corrected and automatic.proposals.state == "unique"
    monkeypatch.setenv("OPENL2_SPACY_MODELS", "{}")
    unsupported = get_material_annotation_candidates("sample", "main", "Coffee or water?")
    assert unsupported.analysis is None and unsupported.proposals.diagnostics
    explicit = get_material_annotation_candidates("sample", "main", "Coffee or water?", analysis=corrected)
    assert explicit.analysis == corrected


def test_redundant_fixed_markup_is_elided_but_slot_fillers_and_sense_checks_remain(source):
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    result = propose_material_annotations(inventory, "Can I have coffee?")
    selected = result.candidates[0]
    assert graph.resolve_ref("receive") in selected.concept_refs
    assert f"[have]({graph.resolve_ref('receive')})" not in selected.annotated_text
    assert f"[coffee]({graph.resolve_ref('coffee')})" in selected.annotated_text
    verbose = selected.annotated_text.replace("have ", f"[have]({graph.resolve_ref('receive')}) ")
    normalizer = AnnotationNormalizer(inventory)
    assert normalizer.normalize(verbose) == selected.annotated_text
    assert set(validate_material_derivation(inventory, verbose).concept_refs) == set(selected.concept_refs)
    assert normalizer.normalize(selected.annotated_text) == selected.annotated_text


def test_normalization_preserves_explicit_inflected_literal_alignment():
    inventory = CourseInventoryAuthoringSource.model_validate({"course": "test", "language": "de", "concept_sets": [
        {"name": "Words", "kind": "lexical", "concepts": [
            {"id": "arbeiten", "text": "arbeiten", "sense": "eine Arbeit ausüben", "pos": "verb"},
            {"id": "lehrer", "text": "Lehrer", "sense": "eine Person, die unterrichtet", "pos": "noun"}]},
        {"name": "Job", "concepts": ["concept:lehrer"]},
        {"name": "Work", "kind": "skill", "skill": {"type": "construction"}, "concepts": [
            {"id": "work-as", "text": "arbeiten als <Job>", "decomposition": "[arbeiten](concept:arbeiten) als <Job>"}]}
    ]}).compile()
    graph = ProviderGraph(inventory)
    annotated = f"[[arbeite]({graph.resolve_ref('arbeiten')}) als [Lehrer]({graph.resolve_ref('lehrer')})]({graph.resolve_ref('work-as')})"
    assert AnnotationNormalizer(inventory).normalize(annotated) == annotated


def test_minimal_fixed_markup_still_supplies_overlapping_construction_fillers():
    inventory = CourseInventoryAuthoringSource.model_validate({"course": "overlap", "language": "en", "concept_sets": [
        {"name": "Subject", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [{"id": "i", "text": "I"}]},
        {"name": "Verb", "kind": "lexical", "concepts": [{"id": "like", "text": "like", "sense": "enjoy", "pos": "verb"}]},
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "pizza", "text": "pizza", "sense": "a food", "pos": "noun"}]},
        {"name": "Forms", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [{"id": "i-verb", "text": "I <Verb>", "decomposition": "[I](concept:i) <Verb>"}]},
        {"name": "Complements", "kind": "skill", "skill": {"type": "construction"}, "concepts": [{"id": "like-noun", "text": "like <Noun>", "decomposition": "[like](concept:like) <Noun>"}]},
    ]}).compile()
    graph = ProviderGraph(inventory)
    annotated = f"[I]({graph.resolve_ref('i')}) [[like]({graph.resolve_ref('like')}) [pizza]({graph.resolve_ref('pizza')})]({graph.resolve_ref('like-noun')})."
    occurrence = ConceptOccurrence(concept_ref=graph.resolve_ref('i-verb'), segments=[{'start': 0, 'end': 6, 'text': 'I like'}])
    minimal = AnnotationNormalizer(inventory).normalize(annotated)
    assert minimal != annotated
    prepared = set(graph.concepts)
    before = validate_template(inventory, annotated, prepared=prepared, concept_occurrences=(occurrence,))
    after = validate_template(inventory, minimal, prepared=prepared, concept_occurrences=(occurrence,))
    assert not before.issues and not after.issues
    assert before.concept_refs == after.concept_refs
    assert before.preparation_refs == after.preparation_refs


# --- Merged from test_repeated_literal_components.py ---

"""Fixed decomposition occurrences must survive annotation simplification."""

import pytest
from openl2.courses.annotation_normalization import AnnotationNormalizer
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from partial_inventory import match_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation


@pytest.fixture
def naming():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "repeated",
            "language": "fr",
            "concept_sets": [
                {
                    "name": "Sujets",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "subject", "text": "vous", "sense": "personne à qui on parle"}],
                },
                {
                    "name": "Verbes",
                    "kind": "lexical",
                    "concepts": [{"id": "name", "text": "s'appeler", "sense": "porter un nom", "pos": "verb"}],
                },
                {
                    "name": "Présent",
                    "kind": "skill",
                    "skill": {"type": "morphology"},
                    "concepts": [
                        {"id": "form", "text": "vous vous appelez", "decomposition": "[vous](concept:subject) [vous appelez](concept:name)"}
                    ],
                },
                {
                    "name": "Questions",
                    "kind": "skill",
                    "skill": {"type": "word_order"},
                    "concepts": [{"id": "question", "text": "comment <Présent>"}],
                },
                {
                    "name": "Salutations",
                    "kind": "communicative_expression",
                    "concepts": [{"id": "greeting", "text": "bonjour", "sense": "saluer une personne"}],
                },
            ],
        }
    ).compile()
    return inventory, ProviderGraph(inventory)


def test_normalized_repeated_word_keeps_its_declared_subject_and_verb(naming):
    inventory, graph = naming
    form, subject, verb = (graph.resolve_ref(r) for r in ("form", "subject", "name"))
    explicit = f"[[Vous]({subject}) [vous appelez]({verb})]({form})."
    minimal = AnnotationNormalizer(inventory).normalize(explicit)
    assert minimal == f"[Vous vous appelez]({form})."
    for annotation in [explicit, minimal]:
        result = validate_material_derivation(inventory, annotation, prepared={form})
        assert not result.issues, result.issues
        assert set(result.concept_refs) == {form, subject, verb}
        assert result.preparation_refs == [form]
    assert AnnotationNormalizer(inventory).normalize(minimal) == minimal
    independent = validate_material_derivation(inventory, f"[Vous]({subject})", prepared={form})
    assert "unprepared_concept" in {issue.code for issue in independent.issues}


def test_matching_returns_a_valid_minimal_naming_form(naming):
    inventory, graph = naming
    form = graph.resolve_ref("form")
    proposals = propose_material_annotations(inventory, "Vous vous appelez.", prepared={form})
    assert proposals.state == "unique"
    (candidate,) = [c for c in proposals.candidates if not c.issues]
    assert candidate.annotated_text == f"[Vous vous appelez]({form})."
    assert candidate.composition.state == "connected"


def test_same_word_can_declare_two_different_fixed_roles():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "repeated",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Subject",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "subject", "text": "you", "sense": "the person who sees"}],
                },
                {
                    "name": "Object",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "object", "text": "you", "sense": "the person seen"}],
                },
                {"name": "Words", "kind": "lexical", "concepts": [{"id": "see", "text": "see", "sense": "perceive visually"}]},
                {
                    "name": "Echo",
                    "kind": "communicative_expression",
                    "concepts": [
                        {
                            "id": "echo",
                            "text": "you see you",
                            "sense": "point out that someone sees themselves",
                            "decomposition": "[you](concept:subject) [see](concept:see) [you](concept:object)",
                        }
                    ],
                },
            ],
        }
    ).compile()
    graph = ProviderGraph(inventory)
    parent, subject, obj = (graph.resolve_ref(r) for r in ("echo", "subject", "object"))
    correct = f"[[You]({subject}) see [you]({obj})]({parent})."
    minimal = AnnotationNormalizer(inventory).normalize(correct)
    for annotation in [correct, minimal]:
        checked = validate_material_derivation(inventory, annotation, prepared={parent})
        assert not checked.issues, checked.issues
        assert {subject, obj} <= set(checked.concept_refs)
    wrong = f"[[You]({obj}) see [you]({subject})]({parent})."
    assert AnnotationNormalizer(inventory).normalize(wrong) == wrong
    rejected = validate_material_derivation(inventory, wrong)
    assert "fixed_component_mismatch" in {issue.code for issue in rejected.issues}


@pytest.mark.parametrize("text", ["Comment vous vous appelez ?", "Bonjour. Comment vous vous appelez ?"])
def test_repeated_component_positions_are_relative_to_the_enclosing_form(naming, text):
    inventory, graph = naming
    prepared = {graph.resolve_ref(ref) for ref in ("form", "question", "greeting")}
    proposals = match_template(inventory, text, prepared=prepared)
    assert proposals.state == "unique"
    (candidate,) = [c for c in proposals.candidates if not c.issues]
    assert graph.resolve_ref("subject") in candidate.concept_refs
    assert graph.resolve_ref("name") in candidate.concept_refs
    assert candidate.composition.state == "connected"
