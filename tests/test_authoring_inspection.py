"""Author-facing projections must agree without granting teaching or review by implication."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from openl2.courses import course_progress as progress_module
from openl2.courses.analysis_store import AnalysisResolution, MaterialAddress, TextLocation
from openl2.courses.audit_checks import _review_revision_content
from openl2.courses.check_findings import describe_finding
from openl2.courses.course_progress import CourseProgressSummary, course_progress
from openl2.courses.issue_set import IssueSet, issue_id
from openl2.courses.issues import Severity, ValidationIssue
from openl2.courses.linguistic_coverage import split_linguistic_coverage
from openl2.courses.material_context import MaterialContext
from openl2.courses.text_context import TextContext
from openl2.courses.viewer.builder import _workspace_from_path, build_snapshot
from openl2.courses.viewer.models import CourseViewSnapshot
from openl2.mcp import construction_tools
from pydantic import TypeAdapter

DEMO = Path(__file__).resolve().parents[1] / "courses" / "where-are-you"


def test_counts_keep_inventory_targets_background_and_teaching_separate():
    progress = course_progress(_workspace_from_path(DEMO))
    assert progress.counts.inventory_count == 8
    assert progress.counts.background_concept_count == 1
    assert progress.counts.new_target_count == progress.counts.scheduled_target_count == 7
    assert progress.counts.available_target_count == progress.counts.verified_introduction_count == 7
    assert progress.counts.unscheduled_inventory_count == progress.counts.unverified_target_count == 0
    summary = CourseProgressSummary.from_progress(progress)
    assert summary.counts == progress.counts
    assert "scheduled_target_refs" not in summary.levels[0].model_dump()
    assert all(item.status == "verified" for item in progress.introductions)
    # Jointly introduced Concepts count independently, with the same source.
    assert len([item for item in progress.introductions if item.text_location and item.text_location.exercise_id == "OWN-LOCATION"]) == 4


def test_use_edges_never_claim_incidental_background_was_introduced():
    snapshot = build_snapshot(DEMO)
    anna = next(concept for concept in snapshot.concepts if concept.text == "Anna")
    assert not anna.target_levels and not anna.introductions
    assert any(edge.target == anna.id and edge.kind == "uses" for edge in snapshot.edges)
    assert not any(edge.target == anna.id and edge.kind == "introduces" for edge in snapshot.edges)
    office = next(concept for concept in snapshot.concepts if concept.text == "office")
    assert office.target_levels == ["main"]
    assert any(edge.target == office.id and edge.kind == "introduces" for edge in snapshot.edges)
    encoded = snapshot.model_dump(mode="json")
    assert "lessons" in encoded and "materials" not in encoded
    assert "preview" in encoded["lessons"][0]["exercises"][0]
    assert CourseViewSnapshot.model_validate(encoded).progress == snapshot.progress


def test_findings_explain_unverified_targets_without_inventing_missing_markup():
    issue = ValidationIssue(Severity.ERROR, "task-derivation-focus-missing", "task.yaml", "concept:double",
        level="a2", details={"task_id": "clarify", "lesson_type": "expansion", "exercise_id": "DOUBLE", "concept_refs": ["concept:double"]})
    finding = describe_finding(issue, concept_labels={"concept:double": "double"}, task_title="Clarify a detail",
        lesson_title="Numbers", excerpt="Do you mean double five?")
    assert finding.title == "Could not verify the exercise target: double"
    assert "annotation may already be present" in finding.explanation
    assert finding.breadcrumbs == ["A2", "Clarify a detail", "Numbers", "DOUBLE"]
    assert finding.actions[0].kind == "open_text" and not finding.cause_ids
    changed = ValidationIssue(issue.severity, issue.rule, issue.location, "Different display wording", details=issue.details, level=issue.level)
    assert issue_id(issue) == issue_id(changed)
    assert finding.id == describe_finding(changed).id


def test_distinct_source_fields_and_partial_legacy_addresses_survive_projection():
    details = {"task_id": "task", "concept_ref": "concept:verb"}
    a = ValidationIssue("ERROR", "form-mismatch", "task.yaml#lessons[1].exercises[1]", "wrong form", details=details)
    b = ValidationIssue("ERROR", "form-mismatch", "task.yaml#scenarios[1].turns[1]", "wrong form", details=details)
    assert len(IssueSet.from_iterable([a, b])) == 2
    legacy = ValidationIssue("INFO", "task-derivation-unchecked", "task.yaml", "old coverage",
        details={"address": {"exercise_id": "old"}})
    assert describe_finding(legacy).subject.text_location is None


def test_coverage_uses_codes_even_when_wording_changes_or_mimics_another_code():
    issue = ValidationIssue("INFO", "task-derivation-unchecked", "task.yaml", "No saved linguistic facts",
        details={"material_key": "field", "unchecked_checks": [{"code": "pos_unchecked", "message": "Any wording"}]})
    actionable, coverage = split_linguistic_coverage([issue])
    assert not actionable and coverage.groups[0].reason == "pos_unchecked"
    assert coverage.model_dump()["unchecked_text_count"] == 1
    assert coverage.groups[0].model_dump()["text_count"] == 1


def test_renames_preserve_text_keys_and_revision_tokens():
    address = {"level": "a1", "task_id": "task", "lesson_type": "core", "exercise_id": "EX"}
    assert TextLocation(**address).key() == MaterialAddress(**address).key()
    assert TextContext is MaterialContext
    old = {"source": "unavailable", "revision": "save-token", "facts_revision": "cache-token"}
    current = AnalysisResolution.model_validate(old)
    assert current.analysis_revision == current.revision == "save-token"
    assert current.evidence_fingerprint == current.facts_revision == "cache-token"
    assert AnalysisResolution.model_validate(current.model_dump()) == current
    before = {"issues": [{"code": "bad_form", "message": "Actual evidence"}]}
    after = {"issues": [{"code": "bad_form", "message": "Actual evidence", "concept_refs": ["concept:go"], "provider": "Verb"}]}
    assert _review_revision_content(before) == _review_revision_content(after)
    assert _review_revision_content(after) != {"issues": [{"code": "bad_form", "message": "Changed evidence"}]}


def test_canonical_mcp_tools_return_bounded_counts_and_separate_review(mcp_server, monkeypatch):
    workspace = _workspace_from_path(DEMO)
    monkeypatch.setattr(construction_tools, "resolve_course", lambda *args, **kwargs: workspace)

    def call(name, **kwargs):
        return asyncio.run(mcp_server._tool_manager.call_tool(name, kwargs, context=None, convert_result=True)).structuredContent

    location = {"level":"main", "task_id":"where-are-you.location", "lesson_type":"core", "exercise_id":"OFFICE"}
    source = next(iter(workspace.focus_view.repository().load_level_tasks().tasks))
    location["task_id"] = source.task_id
    analysis_state = call("get_text_analysis_state", course="demo", level="main", location=location)
    assert analysis_state["linguistic_analysis"]["analysis_revision"] == analysis_state["facts"]["revision"]
    assert analysis_state["text_location"]["exercise_id"] == "OFFICE"
    summary = call("inspect_course_progress", course="demo", level="main")
    assert summary["counts"]["scheduled_target_count"] == 7
    assert "introductions" not in summary
    response = call("get_text_annotation_candidates", course="demo", level="main", text="I am at the office.", analyzer="exact")
    assert response["preparation_checked"] and response["teaching_context"] == "end_of_level"
    assert response["proposals"]["state"] == "unique"
    assert response["review_status"] == "not_checked"
    assert response["linguistic_analysis"]["analysis_revision"] == response["facts"]["revision"]
    assert response["returned_candidate_count"] == len(response["proposals"]["candidates"])
    parsed = TypeAdapter(construction_tools.CandidateResponse).validate_python(response)
    assert parsed.available_concept_refs == parsed.prepared
    # The same explicit inventory-only option is available through Analyze and MCP.
    inventory_only = call("get_text_annotation_candidates", course="demo", level="main", text="I am at the office.", analyzer="exact", teaching_context="inventory")
    assert not inventory_only["preparation_checked"]


def test_empty_level_stays_not_started_without_compiling_its_grammar(monkeypatch):
    workspace = _workspace_from_path(DEMO)
    monkeypatch.setattr(progress_module, "LevelRepository", lambda *args: SimpleNamespace(
        load_level_tasks=lambda **kwargs: SimpleNamespace(tasks=())))

    def unexpected_compile(*args, **kwargs):
        raise AssertionError("An empty level has no introductions to compile")

    monkeypatch.setattr(progress_module, "compile_task_teaching_plans", unexpected_compile)
    progress = progress_module.course_progress(workspace)
    assert progress.levels[0].state == "not_started"
    assert progress.counts.scheduled_target_count == progress.counts.available_target_count == 0
    assert progress.levels[0].teaching_status == "checked"
