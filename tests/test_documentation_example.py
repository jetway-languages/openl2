"""Executable promises made by the single-task documentation course."""

from pathlib import Path

from openl2.courses import audit_checks
from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.audit_changes import current_audit_checks
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_models import CourseConceptSetInput, LexicalConceptInput
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.material_derivations import validate_material_derivation
from openl2.courses.repository import LevelRepository
from openl2.courses.target_load import lesson_target_loads
from openl2.courses.task_validation import validate_task_files
from openl2.courses.workspace import CourseWorkspace

COURSE = Path(__file__).resolve().parents[1] / "courses" / "where-are-you"


def location(graph, form="I am", place="cafe", place_ref=None):
    form_ref = graph.resolve_ref("i-am-where" if form == "I am" else "she-is-where")
    noun_ref = place_ref or graph.resolve_ref(place)
    return f"[{form}]({form_ref}) [at [the [{place}]({noun_ref})]({graph.resolve_ref('the-place')})]({graph.resolve_ref('at-place')})."


def test_demo_distinguishes_known_providers_from_taught_material_and_wrong_forms():
    source = load_inventory(COURSE / "concepts.yaml")
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    prepared = set(graph.concepts)
    for form, place in [("I am", "cafe"), ("She is", "office")]:
        facts = AnalysisStore(COURSE).resolve("en", f"{form} at the {place}.").analysis
        assert not validate_material_derivation(inventory, location(graph, form, place), analysis=facts, prepared=prepared).issues
    wrong = location(graph).replace("[I am]", "[She am]").replace(graph.resolve_ref("i-am-where"), graph.resolve_ref("she-is-where"))
    assert "literal_surface_mismatch" in {issue.code for issue in validate_material_derivation(inventory, wrong).issues}
    unknown = location(graph, place="observatory", place_ref="concept:observatory")
    assert "unknown_concept" in {issue.code for issue in validate_material_derivation(inventory, unknown).issues}
    station = LexicalConceptInput(kind="lexical", id="observatory", text="observatory", sense="an astronomical observatory", pos="noun")
    outside = source.model_copy(deep=True)
    outside.concept_sets.append(CourseConceptSetInput(name="Other places", kind="lexical", concepts=[station]))
    outside_graph = ProviderGraph(outside.compile())
    candidate = location(outside_graph, place="observatory")
    assert "provider_mismatch" in {issue.code for issue in validate_material_derivation(outside.compile(), candidate).issues}
    admitted = source.model_copy(deep=True)
    next(g for g in admitted.concept_sets if g.name == "PlaceNoun").concepts.append(station)
    admitted_graph = ProviderGraph(admitted.compile())
    candidate = location(admitted_graph, place="observatory")
    assert "unprepared_concept" in {
        issue.code for issue in validate_material_derivation(admitted.compile(), candidate, prepared=prepared).issues
    }
    facts = LinguisticAnalysis(text="I am at the observatory.", provenance="reviewed", tokens=[
        AnalysisToken(text=word, start=start, end=start+len(word), pos=pos, dependency=rel, head_start=head)
        for word, start, pos, rel, head in [("I", 0, "PRON", "nsubj", 2), ("am", 2, "AUX", "ROOT", 2),
            ("at", 5, "ADP", "prep", 2), ("the", 8, "DET", "det", 12), ("observatory", 12, "NOUN", "pobj", 5),
            (".", 23, "PUNCT", "punct", 2)]])
    assert not validate_material_derivation(
        admitted.compile(), candidate, analysis=facts, prepared=prepared | {admitted_graph.resolve_ref("observatory")}
    ).issues


def test_mixed_audit_boundaries_share_one_ordered_source_scan(monkeypatch):
    course = CourseWorkspace.from_level(COURSE)
    scopes = ("task", "task_material", "lesson", "exercise")
    expected = {scope: set(audit_checks.check_ids_for_scope(course, scope, levels=(course.focus,))) for scope in scopes}
    selected = {scope: values | {"missing-check"} for scope, values in expected.items()}
    calls = []
    original = LevelRepository.load_level_tasks

    def counted(repository, **kwargs):
        calls.append(repository.level_dir)
        return original(repository, **kwargs)

    monkeypatch.setattr(LevelRepository, "load_level_tasks", counted)
    assert current_audit_checks(course, selected) == expected
    assert len(calls) == 1
