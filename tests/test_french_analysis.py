"""French surface evidence keeps closure, corrections, and review separate."""

import asyncio
from dataclasses import replace

import pytest
from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.construction_matching import Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.french_analysis import french_interpretation
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import AnalysisAlignment, LinguisticAnalysis, TextAnalyzer, project_analysis
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, selected_composition, validate_material_derivation
from openl2.courses.surface_alignment import project_aligned_annotation
from pydantic import ValidationError
from tests.helpers.benchmark_multilingual_constructions import PROBES, french_clitics, french_nouns, reviewed_analysis


def probe(name):
    return next(p for p in PROBES if p.name == name)


@pytest.mark.parametrize("name", ["elided-object", "elided-article-school"])
def test_saved_composition_uses_the_same_interpreted_facts_as_candidate_search(name):
    p = probe(name)
    inventory, facts = p.inventory(), reviewed_analysis(p)
    matcher = Resolver.from_inventory(inventory, TextAnalyzer("fr", [facts]))
    proposals = match_template(inventory, facts.text, analysis=facts, _matcher=matcher)
    candidate = next(c for c in proposals.candidates if not c.issues)
    _, composition = selected_composition(inventory, candidate.annotated_text, matcher=matcher, analysis=facts)
    assert composition == candidate.composition


def test_joined_clitic_retains_original_spans_and_existing_concepts():
    p = probe("elided-object")
    raw = reviewed_analysis(p)
    facts = french_interpretation(raw)
    alignment, = facts.alignments
    assert facts.text == raw.text == "Je l’achète."
    assert facts.tokens == raw.tokens
    assert not raw.alignments
    assert alignment.text == "l’ achète"
    assert alignment.segments() == ((3, 5), (5, 11))
    assert french_interpretation(facts) == facts
    result = validate_template(p.inventory(), p.annotation, analysis=facts)
    assert not result.issues


def test_missing_elision_is_a_finding_not_a_rewritten_sentence():
    p = probe("unelided-vowel")
    raw = reviewed_analysis(p)
    facts = french_interpretation(raw)
    finding, = facts.findings
    assert finding.code == "missing_elision"
    assert facts.text == raw.text == "Je le achète."
    assert facts.tokens == raw.tokens
    assert not facts.alignments
    assert french_interpretation(facts) == facts
    assert "missing_elision" in {i.code for i in validate_material_derivation(p.inventory(), p.annotation, analysis=facts).issues}


@pytest.mark.parametrize("body", [
    "[l’](concept:buy)[achète](concept:object-elided)",
    "[l’achète](concept:buy)",
    "[l’achète](concept:object-elided)",
])
def test_aligned_override_cannot_change_explicit_concept_source_spans(body):
    p = probe("elided-object")
    annotation = f"[Je [{body}](concept:direct-finite)](concept:first)."
    result = validate_material_derivation(p.inventory(), annotation, analysis=reviewed_analysis(p))
    assert result.issues


def test_atomic_constructor_can_still_infer_unique_components_and_check_preparation():
    p = probe("elided-object")
    annotation = "[Je [l’achète](concept:direct-finite)](concept:first)."
    facts = reviewed_analysis(p)
    result = validate_template(p.inventory(), annotation, analysis=facts)
    assert not result.issues
    assert len(result.preparation_refs) == 4  # outer, placement, clitic, verb


def test_manual_annotation_needs_no_model_to_preserve_an_elided_boundary_and_closure():
    for name, withheld in [("elided-object", "object-elided"), ("elided-article-school", "article-elided")]:
        p = probe(name)
        graph = ProviderGraph(p.inventory())
        prepared = set(graph.concepts)
        complete = validate_template(p.inventory(), p.annotation, prepared=prepared)
        assert not complete.issues
        if name == "elided-object":
            assert complete.unchecked  # the boundary does not fabricate conjugation facts
        prepared.remove(graph.resolve_ref(withheld))
        missing = validate_template(p.inventory(), p.annotation, prepared=prepared)
        assert "unprepared_concept" in {i.code for i in missing.issues}


def test_elided_noun_phrase_can_be_structural_without_an_extra_learning_target():
    groups = [g for g in french_nouns() if g["name"] != "DefiniteNoun"]
    groups.append({"name": "NounPhrase", "templates": [
        {"text": "<Article> <Noun, article=absent>"},
        {"text": "<Article> <Adjective> <Noun, article=absent>"},
    ]})
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": "fr", "concept_sets": groups,
    }).compile()
    for name in ("elided-article-school", "elided-article-adjective"):
        p = probe(name)
        proposals = match_template(source, p.text, analysis=reviewed_analysis(p))
        assert proposals.valid_connected_candidate_count == 1
        valid = next(c for c in proposals.candidates if not c.issues and c.composition.state == "connected")
        assert all(not ref.startswith("structure:") for ref in valid.preparation_refs)
        assert len(valid.preparation_refs) == (2 if name == "elided-article-school" else 3)


def test_aligned_composition_exposes_projected_children_without_parsing_markup():
    p = probe("prepared-zu-infinitive")
    proposals = match_template(p.inventory(), p.text, analysis=reviewed_analysis(p))
    valid = next(c for c in proposals.candidates if not c.issues)
    root, = valid.composition.roots
    child, = root.children
    assert child.text == p.text
    assert (child.start, child.end) == (0, len(p.text))
    assert child.ref in valid.preparation_refs and child.ref != root.ref


def skipped_word_analysis():
    p = replace(probe("elided-object"), text="Je l’blorb achète.",
                annotation="[Je [[l’](concept:object-elided)blorb [achète](concept:buy)](concept:direct-finite)](concept:first).")
    facts = reviewed_analysis(p)
    clitic, verb = facts.tokens[1], facts.tokens[3]
    facts.alignments = [AnalysisAlignment(
        text="l’ achète", tokens=[
            clitic.model_copy(update={"start": 0, "end": 2}),
            verb.model_copy(update={"start": 3, "end": 9}),
        ], sources=[[{"start": clitic.start, "end": clitic.end}], [{"start": verb.start, "end": verb.end}]],
    )]
    return p, LinguisticAnalysis.model_validate(facts.model_dump())


def test_supplied_alignment_cannot_hide_unrepresented_source_text():
    p, facts = skipped_word_analysis()
    proposals = propose_material_annotations(p.inventory(), p.text, analysis=facts)
    assert proposals.valid_connected_candidate_count == 0
    assert not proposals.automatic_candidate_id
    assert any("uncovered source text" in d for d in proposals.diagnostics)
    assert validate_material_derivation(p.inventory(), p.annotation, analysis=facts).issues
    with pytest.raises(ValueError, match="uncovered source text"):
        project_aligned_annotation("[[l’](concept:object-elided) [achète](concept:buy)](concept:direct-finite)",
                                   facts.alignments[0], p.text)


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_source_spacing_check_cannot_be_disabled_using_provenance(apostrophe):
    p = replace(probe("elision-space-curly"), text=f"Je l{apostrophe} achète.",
                annotation=f"[Je [[l{apostrophe}](concept:object-elided) [achète](concept:buy)](concept:direct-finite)](concept:first).")
    facts = reviewed_analysis(p)
    facts.provenance = "alignment"  # A public caller cannot turn source into an internal proof.
    result = validate_material_derivation(p.inventory(), p.annotation, analysis=facts)
    assert "elision_spacing" in {i.code for i in result.issues}
    assert "elision_spacing" in {i.code for i in validate_material_derivation(p.inventory(), p.annotation).issues}
    split = LinguisticAnalysis(text=p.text, tokens=[t.data for t in TextAnalyzer("en").make_doc(p.text)])
    assert "elision_spacing" in {i.code for i in validate_material_derivation(p.inventory(), p.annotation, analysis=split).issues}


@pytest.mark.parametrize("text", ["le habite", "le hurle", "le yodise"])
def test_unknown_h_and_y_onsets_are_not_guessed(text):
    facts = LinguisticAnalysis(text=text, tokens=[t.data for t in TextAnalyzer("fr").make_doc(text)])
    facts.tokens[0].pos = "PRON"
    facts.tokens[1].pos = "VERB"
    assert not french_interpretation(facts).findings


def test_missing_facts_and_another_language_do_not_invent_french_rules():
    p = probe("unelided-vowel")
    facts = reviewed_analysis(p)
    facts.tokens[1].pos = None
    assert not french_interpretation(facts).findings
    source = p.inventory().model_copy(update={"language": "en"})
    result = validate_material_derivation(source, p.annotation, analysis=reviewed_analysis(p))
    assert "missing_elision" not in {i.code for i in result.issues}


def test_fact_correction_discards_stale_derived_interpretations():
    for name, field in [("elided-object", "alignments"), ("unelided-vowel", "findings")]:
        facts = french_interpretation(reviewed_analysis(probe(name)))
        assert getattr(facts, field)
        facts.tokens[1].pos = "DET"
        corrected = french_interpretation(facts)
        assert not corrected.alignments
        assert not corrected.findings


def test_findings_and_alignments_roundtrip_in_diffable_cache_and_project(tmp_path):
    store = AnalysisStore(tmp_path)
    for name in ("elided-object", "unelided-vowel"):
        p = probe(name)
        facts = french_interpretation(reviewed_analysis(p))
        store.save_prediction("fr", facts)
        assert store.resolve("fr", p.text).analysis == facts
        assert not store.save_prediction("fr", facts)
        tail = facts.tokens[1].start
        projected = project_analysis(facts, p.text[tail:-1], tuple(range(tail, len(p.text) - 1)))
        assert bool(projected.alignments) == bool(facts.alignments)
        assert bool(projected.findings) == bool(facts.findings)
        if projected.findings:
            assert projected.findings[0].start == 0
        single = project_analysis(facts, facts.tokens[1].text, tuple(range(tail, facts.tokens[1].end)))
        assert not single.alignments and not single.findings


def test_finding_changes_invalidate_effective_facts_and_invalid_offsets_fail(tmp_path):
    p = probe("unelided-vowel")
    facts = french_interpretation(reviewed_analysis(p))
    facts.findings[0] = facts.findings[0].model_copy(update={"producer": None})
    store = AnalysisStore(tmp_path)
    store.save_prediction("fr", facts)
    revision = store.resolve("fr", p.text).facts_revision
    facts.findings[0] = facts.findings[0].model_copy(update={"message": "Corrected finding"})
    store.save_prediction("fr", facts)
    assert store.resolve("fr", p.text).facts_revision != revision
    value = facts.model_dump()
    value["findings"][0]["start"] += 1
    with pytest.raises(ValidationError, match="complete source tokens"):
        LinguisticAnalysis.model_validate(value)


def test_registered_mcp_exposes_elision_evidence_without_approving_review(tmp_path, monkeypatch, mcp_server):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    monkeypatch.delenv("OPENL2_SPACY_PYTHON", raising=False)
    manager = mcp_server._tool_manager

    def call(tool_name, **arguments):
        result = asyncio.run(manager.call_tool(tool_name, arguments, context=None, convert_result=True))
        assert not result.isError, result
        return result.structuredContent

    call("create_course", course_id="stress", name="French stress", track="fr", language="fr", level="main")
    call("update_course_metadata", course="stress", patch={"validation": {"closure": "open"}})
    state = call("get_course_inventory", course="stress", level="main")
    call("apply_replace_construction_inventory", course="stress", level="main",
         source={"course": "stress", "language": "fr", "concept_sets": french_clitics()},
         expected_content_hash=state["content_hash"])
    for name, count in [("elided-object", 1), ("unelided-vowel", 0)]:
        p = probe(name)
        response = call("get_text_annotation_candidates", course="stress", level="main", text=p.text,
                        analyzer="exact", teaching_context="inventory", analysis=reviewed_analysis(p).model_dump(mode="json"))
        assert response["proposals"]["valid_connected_candidate_count"] == count
        assert response["review_status"] != "clean"
        if count:
            assert response["analysis"]["alignments"][0]["text"] == "l’ achète"
            assert response["facts"].get("analysis") is None  # supplied facts are an unsaved preview
            outer, = next(c for c in response["proposals"]["candidates"] if not c["issues"])["composition"]["roots"]
            predicate, = outer["children"]
            assert [c["text"] for c in predicate["children"]] == ["l’", "achète"]
        else:
            assert response["analysis"]["findings"][0]["code"] == "missing_elision"
            assert all(c["issues"] for c in response["proposals"]["candidates"])
    p, facts = skipped_word_analysis()
    response = call("get_text_annotation_candidates", course="stress", level="main", text=p.text,
                    analyzer="exact", teaching_context="inventory", analysis=facts.model_dump(mode="json"))
    assert response["proposals"]["valid_connected_candidate_count"] == 0
    assert any("uncovered source text" in d for d in response["proposals"]["diagnostics"])
