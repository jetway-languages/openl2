from __future__ import annotations

import asyncio
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest
import yaml

from openl2.courses import audit_checks
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.courses.workspace import CourseWorkspace
from openl2.courses.gloss_sources import GlossLookupResult
from openl2.mcp import authoring_guidance, course_design
from openl2.mcp.concept_review_tools import inspect_concept, list_inventory_audit_checks
from openl2.mcp.schema_contracts import client_input_schema_size


@pytest.fixture
def course(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CourseWorkspace:
    root = tmp_path / "courses"
    track = root / "cefr" / "en"
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(root))
    files = {
        root / "cefr" / "course.yaml": {
            "course_id": "cefr", "name": "CEFR", "framework_id": "cefr", "default_track": "en", "default_level": "a1",
            "tracks": {"en": {"language": "en"}},
        },
        track / "concepts.yaml": {
            "course": "cefr", "language": "en", "concept_sets": [
                {"name": "Vocabulary", "kind": "lexical", "concepts": [
                    {"id": "enjoy", "text": "enjoy", "sense": "get pleasure from an activity"},
                    {"id": "bored", "text": "bored", "sense": "not enjoying an activity"},
                    {"id": "celebrate", "text": "celebrate", "sense": "do something enjoyable"},
                    {"id": "incidental", "text": "incidental", "sense": "mentioned in passing"},
                ]},
                {"name": "Foundations", "kind": "lexical", "concepts": [{"id": "base", "text": "base", "sense": "a foundation"}]},
                {"name": "Basics", "kind": "lexical", "depends_on": ["Foundations"], "concepts": [{"id": "basic", "text": "basic", "sense": "simple"}]},
                {"name": "verb", "concepts": ["concept:enjoy"]},
                {"name": "clause", "concepts": ["concept:enjoy"]},
                {"name": "Complements", "kind": "skill", "skill": {"type": "construction"}, "depends_on": ["Basics"], "concepts": [
                    {"id": "pattern", "text": "enjoy <verb>ing", "decomposition": "[enjoy](concept:enjoy) <verb>ing"},
                    {"id": "sibling", "text": "decide to <verb>"},
                ]},
                {"name": "Advanced", "kind": "skill", "skill": {"type": "clause_linking"}, "concepts": [{"id": "advanced", "text": "although <clause>"}]},
            ],
        },
    }
    for name, targets in (("a1", ["bored", "enjoy"]), ("a2", ["pattern"]), ("b1", ["sibling", "advanced"])):
        task_id = f"cefr.{name}.en.activity"
        files[track / name / "tasks.yaml"] = {"tasks": [task_id]}
        exercises = []
        if name == "a2":
            exercises = [
                {"id": "p", "type": "presentation", "presentation_concepts": ["pattern", "enjoy"],
                 "text": "I enjoy cooking.", "annotated_text": "I [enjoy cooking](concept:pattern).", "explanation": "Use the -ing form."},
                {"id": "u", "type": "utterance", "text": "I enjoy walking.", "annotated_text": "I [enjoy walking](concept:pattern)."},
                {"type": "utterance", "id": "e", "annotated_text": "I [enjoy walking](concept:pattern). That's [incidental](concept:incidental)."},
            ]
        files[track / name / "tasks" / "activity.yaml"] = {
            "task": task_id, "outcome": "discuss an activity", "lessons": [{"title": "Hello.", "type": "core", "concepts": targets, "exercises": exercises}],
        }
    for path, payload in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return CourseWorkspace(track, focus="a1")


def _ref(course: CourseWorkspace, selector: str) -> str:
    return CourseConceptReferenceResolver(audit_checks._inventory(course)).resolve(selector)


def test_level_selection_follows_use_components_and_transitive_dependencies(course: CourseWorkspace) -> None:
    selected = audit_checks.inventory_review_selection(course, ["a2"])
    for selector in ("pattern", "enjoy", "incidental", "basic", "base"):
        assert _ref(course, selector) in selected
    for selector in ("bored", "celebrate", "sibling", "advanced"):
        assert _ref(course, selector) not in selected
    assert {reason.kind for reason in selected[_ref(course, "enjoy")]} == {"component", "presentation_focus"}
    assert {reason.kind for reason in selected[_ref(course, "incidental")]} == {"annotation"}
    assert _ref(course, "advanced") in audit_checks.check_ids_for_scope(course, "concept")
    assert _ref(course, "advanced") not in audit_checks.check_ids_for_scope(course, "concept", levels=["a2"])
    both = audit_checks.inventory_review_selection(course, ["a1", "a2", "a1"])
    assert set(both) == set(selected) | set(audit_checks.inventory_review_selection(course, ["a1"]))
    assert audit_checks.check_ids_for_scope(course, "skill_cluster", levels=["a1"]) == audit_checks.check_ids_for_scope(course, "skill_cluster", levels=["a2"])
    with pytest.raises(KeyError, match="Unknown course levels"):
        audit_checks.inventory_review_selection(course, ["oops"])


def test_inventory_review_includes_pack_evidence_and_only_the_required_concept(course: CourseWorkspace) -> None:
    path = course.course_dir / "concepts.yaml"
    data = yaml.safe_load(path.read_text())
    basics = next(group for group in data["concept_sets"] if group["name"] == "Basics")
    basics["depends_on"].append("concept:bored")
    path.write_text(yaml.safe_dump(data))
    level = course.level("a2").level_dir
    (level / "vocab_packs.yaml").write_text("vocab_packs: [parties]\n")
    (level / "vocab_packs").mkdir()
    (level / "vocab_packs" / "parties.yaml").write_text(yaml.safe_dump({
        "pack": "parties", "title": "Celebrate", "topic": "Festivities", "category": "topical",
        "after_task": "cefr.a2.en.activity", "concepts": ["celebrate"],
        "exercises": [{
            "id": "party", "type": "presentation", "presentation_concepts": ["celebrate"],
            "annotated_text": "[Celebrate](concept:celebrate) [although](concept:advanced) ...",
            "explanation": "Use this verb for a special occasion.",
        }],
    }))
    refreshed = CourseWorkspace(course.course_dir, focus="a2")
    selected = audit_checks.inventory_review_selection(refreshed, ["a2"])
    assert {r.kind for r in selected[_ref(refreshed, "bored")]} == {"dependency"}
    assert {r.kind for r in selected[_ref(refreshed, "celebrate")]} == {
        "teaching_target", "presentation_focus", "annotation",
    }
    assert {r.source_ref for r in selected[_ref(refreshed, "advanced")]} == {"vocab_pack/parties"}
    assert _ref(refreshed, "sibling") not in selected


def test_shared_skill_retains_full_membership_revision_and_status(course: CourseWorkspace) -> None:
    a2 = list_inventory_audit_checks("cefr", ["a2"], scope="skill")
    check = a2.checks[0]
    assert len(a2.checks) == 1
    assert check.check_id in {item.check_id for item in list_inventory_audit_checks("cefr", ["b1"], scope="skill").checks}
    prepared = audit_checks.prepare_audit_check(course, check.check_id)
    skill = next(item for item in prepared.content.objects if item.object == "skill")
    assert {item["text"] for item in skill.value["concepts"]} == {"enjoy <verb>ing", "decide to <verb>"}
    audit_checks.submit_audit_result(course, audit_checks.AuditCheckResult(check_id=check.check_id, expected_revision=prepared.revision))
    assert list_inventory_audit_checks("cefr", ["a2"], scope="skill", only_needing_review=True).count == 0
    assert next(item for item in list_inventory_audit_checks("cefr", ["b1"], scope="skill").checks if item.check_id == check.check_id).status == "clean"
    assert audit_checks.prepare_audit_check(course, check.check_id).revision == prepared.revision




def test_review_selection_follows_compiled_lexical_realization_key(course: CourseWorkspace) -> None:
    lexical_ref = _ref(course, "enjoy")
    inventory_path = course.course_dir / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"].append({
        "name": "Past forms", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "enjoyed", "text": "enjoyed", "realizes_concept": lexical_ref.removeprefix("concept:")}],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_path = course.level("a1").level_dir / "tasks" / "activity.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["concepts"] = ["enjoyed"]
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    refreshed = CourseWorkspace(course.course_dir, focus="a1")

    selected = audit_checks.inventory_review_selection(refreshed, ["a1"])

    assert {reason.kind for reason in selected[lexical_ref]} == {"realization"}
    assert selected[lexical_ref][0].source_ref == _ref(refreshed, "enjoyed")
    assert _ref(refreshed, "bored") not in selected
    queue = list_inventory_audit_checks("cefr", ["a1"], scope="concept")
    assert lexical_ref in {check.check_id for check in queue.checks}


def test_inspection_and_queue_pages_are_complete_without_duplicates(course: CourseWorkspace) -> None:
    whole = inspect_concept("cefr", "pattern", ["a2"])
    pages = [inspect_concept("cefr", "pattern", ["a2"], offset=offset, limit=2) for offset in range(0, whole.evidence_count, 2)]
    assert [item for page in pages for item in page.evidence] == whole.evidence
    assert all(page.evidence_count == whole.evidence_count for page in pages)
    assert not pages[-1].has_more
    queue = list_inventory_audit_checks("cefr", ["a1", "a2"])
    page = list_inventory_audit_checks("cefr", ["a1", "a2"], limit=2, reason_limit=1)
    assert page.count == queue.count and page.returned == 2 and page.has_more
    assert all(len(item.reasons) == 1 for item in page.checks)
    assert all(item.omitted_reason_count == item.reason_count - 1 for item in page.checks)
    with pytest.raises(ValueError, match="non-empty"):
        list_inventory_audit_checks("cefr", [])


def test_search_prioritizes_exact_forms_and_includes_skill_concepts(course: CourseWorkspace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(authoring_guidance.CombinedGlossSource, "lookup", lambda self, language, text, *, pos=None: GlossLookupResult(language=language, text=text, pos=pos, sources_queried=[], candidates=[]))
    result = authoring_guidance.prepare_concept_design("en", [authoring_guidance.ConceptDesignQuery(text="enjoy", context="do something enjoyable")], course="cefr", level="a2")
    matches = result["queries"][0]["existing_concepts"]
    assert matches[0]["text"] == "enjoy"
    assert matches[1]["text"] == "enjoy <verb>ing" and matches[1]["kind"] == "skill"
    assert matches[1]["ref"] == _ref(course, "pattern")
    target = course.level("a2").level_dir / "tasks" / "activity.yaml"
    payload = yaml.safe_load(target.read_text())
    payload["lessons"][0]["concepts"] = ["bored", "celebrate", "pattern", "enjoy"]
    target.write_text(yaml.safe_dump(payload, sort_keys=False))
    found = course_design.list_level_concepts("cefr", "a2", query="enjoy", limit=2)
    assert [item["concept"] for item in found["concepts"]] == ["enjoy", "enjoy <verb>ing"]
    assert found["match_count"] == 4 and found["has_more"]
    available = course_design.find_available_concepts("cefr", "a2", course_design.LessonRefInput(task_id="cefr.a2.en.activity", type="core"), query="enjoy", limit=2)
    assert [item["concept"] for item in available["concepts"]] == ["enjoy", "enjoy <verb>ing"]
    missing = course_design.find_missing_concepts("cefr", "a1", ["celebrate", "pattern"], query="enjoy", limit=1)
    assert [item["concept"] for item in missing["concepts"]] == ["enjoy <verb>ing"]
    assert missing["has_more"]


def test_new_tools_round_trip_through_registered_mcp_contract(mcp_server, course: CourseWorkspace) -> None:
    manager = mcp_server._tool_manager
    for name, arguments in (
        ("list_inventory_audit_checks", {"course": "cefr", "levels": ["a2"], "limit": 2}),
        ("inspect_concept", {"course": "cefr", "levels": ["a2"], "concept_ref": "pattern", "limit": 20}),
    ):
        tool = manager._tools[name]
        assert client_input_schema_size(tool.parameters) < 5000
        result = asyncio.run(manager.call_tool(name, arguments, context=None, convert_result=True))
        structured = result.structuredContent
        assert not result.content
        Draft202012Validator(tool.output_schema).validate(structured)
        assert structured["levels"] == ["a2"]


def test_existing_audit_endpoints_exclude_unrelated_inventory_findings(course: CourseWorkspace) -> None:
    advanced_id = next(key for key in audit_checks.check_ids_for_scope(course, "skill") if "advanced" in key)
    prepared = audit_checks.prepare_audit_check(course, advanced_id)
    obj = next(item for item in prepared.content.objects if item.object == "skill")
    audit_checks.submit_audit_result(course, audit_checks.AuditCheckResult(
        check_id=advanced_id, expected_revision=prepared.revision,
        findings=[audit_checks.AuditFindingSubmission(rule_id="skill.name", object_ref=obj.object_ref, severity="warn", message="Unclear name")],
    ))
    assert course_design.get_audit_summary("cefr", "a2", rule="skill")["audit_findings"]["count"] == 0
    assert course_design.list_audit_findings("cefr", "a2")["count"] == 0
    assert course_design.list_audit_findings("cefr", "b1")["count"] == 1
    scoped = course_design.prepare_audit_checks("cefr", "skill", level="a2")
    assert scoped["count"] == 1
    assert scoped["checks"][0]["check_id"] != advanced_id
    assert course_design.prepare_audit_checks("cefr", "skill", level="all", only_needing_review=False)["count"] == 2
    # Explicit IDs remain direct addresses, even outside level discovery.
    assert course_design.prepare_audit_checks("cefr", "skill", level="a2", check_ids=[advanced_id])["checks"][0]["check_id"] == advanced_id


def test_inspection_includes_generated_introductions_and_perform_annotations(course: CourseWorkspace) -> None:
    target = course.level("a1").level_dir / "tasks" / "activity.yaml"
    payload = yaml.safe_load(target.read_text())
    payload["lessons"].append({"type": "perform", "scenario": {"title": "An activity", "turns": [
        {"role": "learner", "expect": "I enjoy walking.", "expect_annotated_text": "I [enjoy walking](concept:pattern)."},
    ]}})
    target.write_text(yaml.safe_dump(payload, sort_keys=False))
    result = inspect_concept("cefr", "enjoy", ["a1"])
    assert any(row.kind == "scenario" and row.component_parent_refs == [_ref(course, "pattern")] for row in result.evidence)
    assert any(row.template and row.template.type == "introduction" for row in result.evidence)
