"""Expanded and discontinuous proofs preserve identities and preparation."""

import asyncio

import pytest
from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.german_analysis import german_alignments
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import AnalysisAlignment, LinguisticAnalysis, TextAnalyzer, project_analysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.preparation import material_preparation_refs
from pydantic import ValidationError
from tests.helpers.benchmark_multilingual_constructions import (
    PROBES,
    german_cases,
    german_separable,
    reviewed_analysis,
)


def inventory(groups, language="de"):
    return CourseInventoryAuthoringSource.model_validate({
        "course": "stress", "language": language, "concept_sets": groups,
    }).compile()


def probe(name):
    return next(p for p in PROBES if p.name == name)


def test_inherited_case_is_checked_without_repeating_it_on_im():
    p = probe("contracted-location")
    facts = reviewed_analysis(p)
    facts.tokens[-1].morphology["Case"] = "Acc"
    result = validate_material_derivation(p.inventory(), p.annotation, analysis=facts)
    assert "feature_mismatch" in {i.code for i in result.issues}
    assert "case=Dat" not in ProviderGraph(p.inventory()).definition(ProviderGraph(p.inventory()).resolve_ref("im")).text


def test_expanded_closure_is_available_to_source_only_scheduling():
    for name in ("contracted-location", "prepared-zu-infinitive"):
        p = probe(name)
        full = validate_template(p.inventory(), p.annotation, analysis=reviewed_analysis(p))
        assert not full.issues
        assert material_preparation_refs(p.inventory(), p.annotation) == set(full.preparation_refs)


def test_expanded_provider_specializations_keep_a_later_valid_branch():
    groups = german_cases()
    groups.extend([
        {"name": "BusOnly", "concepts": ["bus"]},
        {"name": "Choice", "concept_sets": [
            {"name": "Contractions", "slots": {"PlaceNoun": "BusOnly"}},
            {"name": "Contractions"},
        ]},
        {"name": "Outer", "kind": "skill", "skill": {"type": "syntax"}, "concepts": [{"id": "outer", "text": "<Choice>"}]},
    ])
    source = inventory(groups)
    p = probe("contracted-location")
    result = validate_template(source, f"[{p.annotation}](concept:outer)", analysis=reviewed_analysis(p))
    assert not result.issues


def test_aligned_infinitive_cannot_waive_a_nested_provider_restriction():
    groups = german_separable()
    groups.extend([
        {"name": "DepartOnly", "concepts": ["depart"]},
        {"name": "RestrictedZu", "concept_sets": [{"name": "ZuInfinitive", "slots": {"SeparableVerb": "DepartOnly"}}]},
        {"name": "Outer", "kind": "skill", "skill": {"type": "syntax"}, "concepts": [{"id": "outer", "text": "<RestrictedZu>"}]},
    ])
    source = inventory(groups)
    p = probe("prepared-zu-infinitive")
    result = validate_material_derivation(source, f"[{p.annotation}](concept:outer)", analysis=reviewed_analysis(p))
    assert "provider_mismatch" in {i.code for i in result.issues}


def test_split_leaf_cannot_waive_placement_by_having_it_in_the_inventory():
    p = probe("normalized-separable")
    # Keep the exact source text; omit only the placement annotation.
    annotation = "Ich [stehe](concept:get-up) [heute](concept:today) [auf](concept:get-up)."
    result = validate_material_derivation(p.inventory(), annotation, analysis=reviewed_analysis(p))
    assert "unlicensed_alignment" in {i.code for i in result.issues}


def test_unknown_reconstructed_lemma_is_not_added_to_the_provider():
    p = probe("normalized-separable")
    facts = reviewed_analysis(p)
    particle = next(t for t in facts.tokens if t.text == "auf")
    facts.text = facts.text[:particle.start] + "ab" + facts.text[particle.end:]
    particle.text, particle.end = "ab", particle.start + 2
    facts.tokens[-1].start -= 1
    facts.tokens[-1].end -= 1
    result = propose_material_annotations(p.inventory(), facts.text, analysis=LinguisticAnalysis.model_validate(facts.model_dump()))
    assert result.valid_connected_candidate_count == 0


@pytest.mark.parametrize("name", ["normalized-separable", "prepared-zu-infinitive"])
def test_aligned_lexical_senses_are_both_retained(name):
    p = probe(name)
    groups = german_separable()
    groups[0]["concepts"].append({"id": "rise", "text": "aufstehen", "pos": "verb", "sense": "sich von einem Sitz erheben"})
    source = inventory(groups)
    graph = ProviderGraph(source)
    result = match_template(source, p.text, analysis=reviewed_analysis(p))
    valid = [c for c in result.candidates if not c.issues and c.composition.state == "connected"]
    assert len(valid) == 2
    assert {ref for c in valid for ref in c.concept_refs} >= {graph.resolve_ref("get-up"), graph.resolve_ref("rise")}
    assert len({c.annotated_text for c in valid}) == 2


def test_unselected_internal_senses_require_a_choice_but_only_passing_senses_count():
    groups = german_separable()
    groups[0]["concepts"].append({"id": "rise", "text": "aufstehen", "pos": "verb", "sense": "sich von einem Sitz erheben"})
    source = inventory(groups)
    graph = ProviderGraph(source)
    facts = reviewed_analysis(probe("prepared-zu-infinitive"))
    atomic = "[aufzustehen](concept:zu-infinitive)"
    ambiguous = validate_template(source, atomic, analysis=facts)
    assert "ambiguous_alignment" in {i.code for i in ambiguous.issues}
    prepared = set(graph.concepts) - {graph.resolve_ref("rise")}
    unique = validate_template(source, atomic, analysis=facts, prepared=prepared)
    assert not unique.issues
    focused = validate_template(source, atomic, analysis=facts, required={graph.resolve_ref("rise")})
    assert not focused.issues
    assert graph.resolve_ref("rise") in focused.concept_refs


def test_new_verb_uses_the_same_constructor_without_form_or_prefix_authoring():
    groups = german_separable()
    groups[0]["concepts"].append({"id": "call", "text": "anrufen", "pos": "verb", "sense": "telefonisch Kontakt aufnehmen"})
    source = inventory(groups)
    text = "Ich rufe heute an."
    facts = LinguisticAnalysis(text=text, tokens=[t.data for t in TextAnalyzer("de").make_doc(text)])
    facts.tokens[1].lemma, facts.tokens[1].pos = "rufen", "VERB"
    facts.tokens[1].morphology = {"VerbForm": "Fin", "Person": "1", "Number": "Sing", "Tense": "Pres"}
    facts.tokens[3].dependency, facts.tokens[3].head_start = "svp", 4
    result = match_template(source, text, analysis=facts)
    valid = [c for c in result.candidates if not c.issues and c.composition.state == "connected"]
    assert len(valid) == 1
    assert ProviderGraph(source).resolve_ref("call") in valid[0].concept_refs
    leaves = valid[0].composition.roots[0].children
    assert any([(s.start, s.end) for s in leaf.segments] == [(4, 8), (15, 17)] for leaf in leaves)


def test_generic_placement_composes_with_a_separately_prepared_conjugation():
    groups = german_separable()
    next(g for g in groups if g["name"] == "Separable")["concepts"] = [
        {"id": "split", "text": "<SeparableVerb, form=finite> <Time> <SeparablePart>"},
    ]
    groups.extend([
        {"name": "Predicate", "concept_sets": [{"name": "SeparableVerb"}, {"name": "Separable"}]},
        {"name": "Conjugation", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [
            {"id": "first", "text": "ich <Predicate, form=finite, person=1, number=singular>"},
        ]},
    ])
    source = inventory(groups)
    graph = ProviderGraph(source)
    facts = reviewed_analysis(probe("normalized-separable"))
    result = match_template(source, facts.text, analysis=facts)
    valid = [c for c in result.candidates if not c.issues and c.composition.state == "connected"]
    assert len(valid) == 1
    assert {graph.resolve_ref(r) for r in ("first", "split", "get-up", "today")} <= set(valid[0].preparation_refs)
    blocked = match_template(source, facts.text, analysis=facts, prepared=set(graph.concepts) - {graph.resolve_ref("first")})
    assert blocked.valid_connected_candidate_count == 0


def test_shared_expansion_is_not_specific_to_german():
    source = inventory([
        {"name": "Noun", "kind": "lexical", "concepts": [{"id": "park", "text": "le parc", "pos": "noun", "sense": "jardin public"}]},
        {"name": "NP", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [{"id": "the", "text": "le <Noun, article=absent>"}]},
        {"name": "Location", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [{"id": "at", "text": "à <NP>"}]},
        {"name": "Contraction", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [
            {"id": "au", "text": "au <Noun>", "decomposition": "[à [le <Noun>](concept:the)](concept:at)"},
        ]},
    ], "fr")
    result = match_template(source, "au parc")
    assert result.valid_connected_candidate_count == 1
    graph = ProviderGraph(source)
    valid = next(c for c in result.candidates if not c.issues)
    assert set(valid.preparation_refs) == {graph.resolve_ref(i) for i in ("park", "the", "at", "au")}


def test_alignment_projection_and_diffable_cache_roundtrip(tmp_path):
    p = probe("normalized-separable")
    facts = german_alignments(reviewed_analysis(p))
    store = AnalysisStore(tmp_path)
    store.save_prediction("de", facts)
    restored = store.resolve("de", p.text).analysis
    assert restored == facts
    assert not store.save_prediction("de", facts)
    selected = "stehe auf"
    positions = (*range(4, 9), None, *range(16, 19))
    projected = project_analysis(facts, selected, positions)
    assert projected.alignments[0].segments() == ((0, 5), (6, 9))
    head_only = project_analysis(facts, "stehe", tuple(range(4, 9)))
    assert not head_only.alignments


def test_changed_alignment_invalidates_effective_fact_revision(tmp_path):
    p = probe("normalized-separable")
    facts = german_alignments(reviewed_analysis(p))
    facts.alignments[0].producer = None  # Explicit author-supplied evidence.
    store = AnalysisStore(tmp_path)
    store.save_prediction("de", facts)
    revision = store.resolve("de", p.text).facts_revision
    facts.alignments[0].requires_skill_type = "syntax"
    store.save_prediction("de", facts)
    assert store.resolve("de", p.text).facts_revision != revision


def test_corrected_tokens_discard_stale_derived_alignment():
    p = probe("normalized-separable")
    facts = german_alignments(reviewed_analysis(p))
    facts.tokens[1].lemma = "fahren"
    corrected = german_alignments(facts)
    assert all(a.tokens[0].lemma != "aufstehen" for a in corrected.alignments)
    result = propose_material_annotations(p.inventory(), p.text, analysis=corrected)
    assert result.valid_connected_candidate_count == 0


def test_invalid_or_stale_alignment_offsets_are_rejected():
    p = probe("normalized-separable")
    facts = german_alignments(reviewed_analysis(p))
    value = facts.model_dump()
    value["alignments"][0]["sources"][0][0]["start"] += 1
    with pytest.raises(ValidationError, match="complete source tokens"):
        LinguisticAnalysis.model_validate(value)
    with pytest.raises(ValidationError, match="source segments"):
        AnalysisAlignment(text="verb", tokens=[{"text": "verb", "start": 0, "end": 4}], sources=[])


def test_expanded_decomposition_must_preserve_slots_and_avoid_cycles():
    groups = german_cases()
    groups[-1]["concepts"][0]["decomposition"] = "[in](concept:location)"
    with pytest.raises(ValidationError, match="preserve each slot"):
        inventory(groups)
    groups[-1]["concepts"][0]["decomposition"] = "[in <PlaceNoun>](concept:im)"
    with pytest.raises(ValidationError, match="cannot decompose into itself"):
        inventory(groups)


def test_registered_mcp_inventory_and_candidate_contracts_support_expansion(tmp_path, monkeypatch, mcp_server):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    monkeypatch.delenv("OPENL2_SPACY_PYTHON", raising=False)
    manager = mcp_server._tool_manager

    def call(tool_name, **arguments):
        result = asyncio.run(manager.call_tool(tool_name, arguments, context=None, convert_result=True))
        assert not result.isError, result
        return result.structuredContent

    call("create_course", course_id="stress", name="German stress", track="de", language="de", level="main")
    call("update_course_metadata", course="stress", patch={"validation": {"closure": "open"}})
    state = call("get_course_inventory", course="stress", level="main")
    source = {"course": "stress", "language": "de", "concept_sets": german_cases()}
    saved = call("apply_replace_construction_inventory", course="stress", level="main", source=source,
                 expected_content_hash=state["content_hash"])
    assert saved["changed"]
    p = probe("contracted-location")
    response = call("get_text_annotation_candidates", course="stress", level="main", text=p.text,
                    analyzer="exact", teaching_context="inventory", analysis=reviewed_analysis(p).model_dump(mode="json"))
    assert response["proposals"]["valid_connected_candidate_count"] == 1
    assert response["review_status"] != "clean"
    valid = next(c for c in response["proposals"]["candidates"] if not c["issues"])
    assert "dem" in valid["composition"]["roots"][0]["logical_annotation"]


def test_english_ly_alignment_requires_the_prepared_derivation_and_an_eligible_adjective():
    source = inventory([
        {"name": "Adjectives", "kind": "lexical", "concepts": [
            {"id": "slow", "text": "slow", "pos": "adjective", "sense": "moving at low speed"},
            {"id": "sad", "text": "sad", "pos": "adjective", "sense": "unhappy"},
        ]},
        {"name": "Regular bases", "concepts": ["slow"]},
        {"name": "Manner", "kind": "skill", "skill": {"type": "morphology"},
         "concepts": [{"id": "regular-ly", "text": "<Regular bases>ly"}]},
    ], language="en")
    graph = ProviderGraph(source)
    base, rule = (graph.resolve_ref(r) for r in ("slow", "regular-ly"))

    def readings(word, pos, prepared):
        facts = LinguisticAnalysis(text=word, tokens=[dict(
            text=word, start=0, end=len(word), lemma=word, pos=pos, dependency="ROOT", head_start=0
        )])
        return [c for c in propose_material_annotations(source, word, analysis=facts, prepared=prepared).candidates
                if not c.issues and rule in c.concept_refs]

    found = readings("slowly", "ADV", {base, rule})
    assert any(c.annotated_text == f"[[slow]({base})ly]({rule})" for c in found)
    assert not readings("slowly", "ADV", {base})
    assert not readings("sadly", "ADV", set(graph.concepts))
    assert not readings("slowly", "ADJ", set(graph.concepts))
