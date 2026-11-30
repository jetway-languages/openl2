from types import SimpleNamespace
import asyncio
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from openl2.courses.exercise_review import review_integrative_lesson
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses import audit_checks
from openl2.courses.inventory_models import CourseConceptSetInput
from openl2.courses.lesson_planning import compile_lesson_schedule, lesson_annotation_refs
from openl2.courses.task_annotation_matches import task_review_units
from openl2.courses.task_files import TaskDocument, TaskSource, WritingTaskLesson, preserve_exercise_occurrences, task_document_payload
from openl2.courses.task_validation import _validate_task_document
from openl2.courses.task_material_text import build_context_concept_catalog
from openl2.courses.viewer.builder import _load_material_records
from openl2.mcp import course_design
from openl2.plugins.jetway.sync import _compile_task_lesson_payload, collect_level_learning_tasks


def writing():
    return {
        "type": "writing", "name": "reply", "title": "Confirm a meeting",
        "introduction": "Use the day shown below.",
        "prompt": "Write a short message confirming the meeting day.", "estimated_minutes": 3,
        "support_blocks": [{"id": "day", "annotated_text": "[Monday](concept:monday)."}],
    }


def test_writing_roundtrip_schedule_export_review_and_annotation_identity(tmp_path):
    document = TaskDocument.model_validate({"task": "meeting", "lessons": [
        {"type": "core", "title": "Monday."}, writing(),
        {"type": "expansion", "name": "later", "title": "Tuesday."},
    ]})
    source = TaskSource(task_id="meeting", index=1, path=tmp_path / "meeting.yaml", document=document)
    assert TaskDocument.model_validate(task_document_payload(document)) == document
    assert [item.address.key for item in compile_lesson_schedule([source])] == [
        "meeting#core", "meeting#writing:reply", "meeting#expansion:later",
    ]
    lesson = document.lessons[1]
    assert lesson_annotation_refs(lesson) == {"concept:monday"}
    units = list(task_review_units(source))
    assert units[0].unit.source.block_id == "day"
    assert units[0].unit.source.lesson_name == "reply"
    export = _compile_task_lesson_payload(SimpleNamespace(language="en"), source, lesson, {}, {}, course_order=2)
    assert export["title_language"] == "en"
    assert export["writing_prompt"] == {
        "title": "Confirm a meeting", "estimated_minutes": 3,
        "prompt": "Write a short message confirming the meeting day.\n\nMonday.",
    }
    assert export["source_key"] == "meeting#writing:reply"
    assert export["concept_keys"] == ["monday"]
    assert export["is_expansion"] is False
    assert export["course_order"] == 2
    assert [f.text for f in review_integrative_lesson(lesson).fields][-1] == "Monday."
    (tmp_path / "tasks.yaml").write_text("tasks: [meeting]\n")
    record = next(r for r in _load_material_records(tmp_path, [source]) if r["material"]["type"] == "writing")
    assert record["material_id"] == "meeting#writing:reply"
    assert record["material"]["review"].fields[1].text == lesson.prompt


@pytest.mark.parametrize("change", [
    {"prompt": " "}, {"estimated_minutes": 0},
    {"support_blocks": [{"id": "day", "text": "Monday", "annotated_text": "[Tuesday](concept:tuesday)"}]},
    {"support_blocks": [{"id": "day", "text": "Monday"}, {"id": "day", "text": "Tuesday"}]},
    {"prompt": "x" * 4000, "support_blocks": [{"id": "day", "text": "Monday"}]},
])
def test_invalid_writing_source_is_rejected(change):
    with pytest.raises(ValidationError):
        WritingTaskLesson.model_validate(writing() | change)


def test_named_writing_and_interaction_order():
    core = {"type": "core", "title": "Monday."}
    perform = {"type": "perform", "scenario": {"turns": []}}
    for lessons in ([core, writing(), perform], [core, perform, writing()]):
        assert [lesson.type for lesson in TaskDocument.model_validate({"task": "meeting", "lessons": lessons}).lessons] == [item["type"] for item in lessons]
    with pytest.raises(ValidationError, match="names must be unique"):
        TaskDocument.model_validate({"task": "meeting", "lessons": [core, writing(), writing()]})
    assert len(TaskDocument.model_validate({"task": "meeting", "lessons": [core, writing(), writing() | {"name": "second"}]}).lessons) == 3


def test_support_occurrences_survive_omission_and_reject_changed_text():
    payload = writing()
    payload["support_blocks"][0] = {"id": "day", "text": "Monday.", "concept_occurrences": [
        {"concept_ref": "concept:monday", "segments": [{"start": 0, "end": 6, "text": "Monday"}]},
    ]}
    document = TaskDocument.model_validate({"task": "meeting", "lessons": [payload]})
    replacement = deepcopy(payload)
    replacement["support_blocks"][0].pop("concept_occurrences")
    preserve_exercise_occurrences(document, [replacement])
    assert replacement["support_blocks"][0]["concept_occurrences"] == payload["support_blocks"][0]["concept_occurrences"]
    replacement["support_blocks"][0].pop("concept_occurrences")
    replacement["support_blocks"][0]["text"] = "Tuesday."
    with pytest.raises(ValueError, match="Clear or replace Writing"):
        preserve_exercise_occurrences(document, [replacement])
    replacement["support_blocks"][0]["concept_occurrences"] = []
    preserve_exercise_occurrences(document, [replacement])


def test_focused_writing_mcp_transport_preservation_validation_and_audit(mcp_server, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    course_design.create_course("writing-test", "Writing test", "en", "en", instruction_language="es-mx")
    inventory = course_design.get_course_inventory("writing-test")
    assert course_design.apply_add_course_concept_sets("writing-test", [CourseConceptSetInput.model_validate({
        "name": "Days", "kind": "lexical", "concepts": [
            {"id": day.lower(), "text": day, "sense": f"day of week: {day}", "pos": "noun"}
            for day in ("Monday", "Tuesday", "Wednesday", "Thursday")
        ],
    })], expected_content_hash=inventory["content_hash"])["ok"]
    core = {"type": "core", "title": "Monday.", "concepts": ["monday", "tuesday", "wednesday", "thursday"],
        "exercises": [{"type": "utterance", "annotated_text": f"[{day}](concept:{day.lower()})."}
            for day in ("Monday", "Tuesday", "Wednesday", "Thursday")]}
    assert course_design.apply_create_task("writing-test", "main", {"id": "meeting", "outcome": "Confirm a meeting day", "lessons": [core]})["ok"]
    manager = mcp_server._tool_manager
    def call(name, args):
        tool = manager._tools[name]
        Draft202012Validator(tool.parameters).validate(args)
        result = asyncio.run(manager.call_tool(name, args, context=None, convert_result=True))
        assert not result.isError, result
        Draft202012Validator(tool.output_schema).validate(result.structuredContent)
        return result.structuredContent
    context = {"course": "writing-test", "level": "main", "task_id": "meeting"}
    workspace, _ = course_design._resolve_focus("writing-test", "main")
    prepared_plain = call("prepare_audit_checks", {"course": "writing-test", "scope": "task_material", "level": "main"})
    plain = prepared_plain["checks"][0]
    assert not any(r["id"].startswith("course.task_material.writing_") for r in prepared_plain["rulesets"][plain["ruleset"]])
    original_preparer = audit_checks._prepared_rules
    with monkeypatch.context() as scoped:
        scoped.setattr(audit_checks, "_prepared_rules", lambda scope: [r for r in original_preparer(scope) if not r.id.startswith("course.task_material.writing_")])
        assert audit_checks.prepare_audit_check(workspace, plain["check_id"]).revision == plain["revision"]
    result = call("apply_set_writing_lesson", {**context, "lesson": writing()})
    assert result["ok"], str(result)
    result = call("apply_set_core_lesson", {**context, "lesson": core})
    assert result["ok"], str(result)
    prepared = call("prepare_audit_checks", {"course": "writing-test", "scope": "task_material", "level": "main"})
    before = prepared["checks"][0]
    assert {"course.task_material.writing_fit", "course.task_material.writing_support"} <= {r["id"] for r in prepared["rulesets"][before["ruleset"]]}
    revised = {"type": "writing", "name": "reply", "title": "Reply to Anna", "prompt": "Confirm the meeting day to Anna."}
    with monkeypatch.context() as scoped:
        validate = course_design.validate_task_files
        def with_existing_dependency_error(*args, **kwargs):
            issues = validate(*args, **kwargs)
            source = course_design._task_source_lookup(workspace.focus_level_dir, "meeting")
            exercise_id = source.document.lessons[0].exercises[0].id
            address = course_design.TextLocation(level="main", task_id="meeting", lesson_type="core",
                                                 exercise_id=exercise_id)
            return [*issues, course_design.ValidationIssue(
                rule="task-derivation-unmatched_dependency", severity=course_design.Severity.ERROR,
                level="main", location="meeting.yaml#lessons[1]", message="Uncovered subject",
                details={"task_id": "meeting", "address": address.model_dump(exclude_none=True)})]
        scoped.setattr(course_design, "validate_task_files", with_existing_dependency_error)
        repair = call("apply_set_writing_lesson", {**context, "lesson": revised})
        assert repair["ok"] and repair["validation_status"] == "existing_closure_errors", repair
        assert repair["validation_error_count"] == 1
    arc = call("inspect_task_arc", context)["document"]["lessons"]
    assert arc[0]["exercises"]
    assert arc[1]["introduction"] == writing()["introduction"]
    assert "Monday" in arc[1]["support_blocks"][0]["annotated_text"]
    assert arc[1]["estimated_minutes"] == 3
    after = call("prepare_audit_checks", {"course": "writing-test", "scope": "task_material", "level": "main"})["checks"][0]
    assert after["revision"] != before["revision"]
    bad = revised | {"support_blocks": [{"id": "day", "annotated_text": "[Friday](concept:unknown)"}]}
    rejected = call("apply_set_writing_lesson", {**context, "lesson": bad})
    assert not rejected["ok"]
    assert call("inspect_task_arc", context)["document"]["lessons"] == arc
    explicit = revised | {"support_blocks": [{"id": "day", "annotated_text": "[Monday](concept:monday).", "concept_occurrences": [
        {"concept_ref": "concept:monday", "segments": [{"start": 0, "end": 6, "text": "Monday"}]},
    ]}]}
    assert call("apply_set_writing_lesson", {**context, "lesson": explicit})["ok"]
    omitted = deepcopy(explicit)
    omitted["support_blocks"][0].pop("concept_occurrences")
    assert call("apply_set_writing_lesson", {**context, "lesson": omitted})["ok"]
    saved = call("inspect_task_arc", context)["document"]["lessons"][1]
    assert len(saved["support_blocks"][0]["concept_occurrences"]) == 1
    stale = deepcopy(explicit)
    stale["support_blocks"][0]["concept_occurrences"][0]["segments"][0]["text"] = "Friday"
    assert not call("apply_set_writing_lesson", {**context, "lesson": stale})["ok"]
    # Clear membership before removing its containing support block.
    assert call("apply_set_writing_lesson", {**context, "lesson": omitted | {"support_blocks": [{"id": "day", "annotated_text": "[Monday](concept:monday).", "concept_occurrences": []}]}})["ok"]
    assert call("apply_set_writing_lesson", {**context, "lesson": revised | {"introduction": None, "estimated_minutes": None, "support_blocks": []}})["ok"]
    cleared = call("inspect_task_arc", context)["document"]["lessons"][1]
    assert cleared.get("introduction") is None
    assert cleared.get("estimated_minutes") is None
    assert cleared["support_blocks"] == []
    # Source order alone cannot make a same-task Expansion available: the
    # scheduler places that Expansion after the task's non-expansion lessons.
    document = TaskDocument.model_validate({"task": "meeting", "lessons": [
        arc[0], arc[1], {"type": "expansion", "name": "late", "title": "Monday.",
            "concepts": [arc[0]["concepts"][0]]},
    ]})
    source = TaskSource(task_id="meeting", index=1, path=tmp_path / "meeting.yaml", document=document)
    level_context = workspace.focus_view.context()
    issues, _ = _validate_task_document(level_context, source, build_context_concept_catalog(level_context))
    assert any(issue.rule == "task-writing-uses-expansion-target" for issue in issues)
    inventory = course_design.get_course_inventory("writing-test")
    later_days = ("Friday", "Saturday", "Sunday", "weekend")
    assert course_design.apply_add_course_concept_sets("writing-test", [CourseConceptSetInput.model_validate({
        "name": "Later days", "kind": "lexical", "concepts": [
            {"id": day.lower(), "text": day, "sense": f"calendar period: {day}", "pos": "noun"}
            for day in later_days
        ],
    })], expected_content_hash=inventory["content_hash"])["ok"]
    friday = revised | {"support_blocks": [{"id": "day", "annotated_text": "[Friday](concept:friday)."}]}
    unowned = call("apply_set_writing_lesson", {**context, "lesson": friday})
    assert not unowned["ok"]
    assert any(issue["rule"] == "task-concept-unowned-use" for issue in unowned["validation_errors"])
    later_core = {"type": "core", "title": "Friday.", "concepts": [day.lower() for day in later_days],
        "exercises": [{"type": "utterance", "annotated_text": f"[{day}](concept:{day.lower()})."} for day in later_days]}
    assert course_design.apply_create_task("writing-test", "main", {"id": "later", "outcome": "Choose a weekend day", "lessons": [later_core]})["ok"]
    assert call("apply_set_writing_lesson", {**context, "task_id": "later", "lesson": revised | {"support_blocks": []}})["ok"]
    too_early = call("apply_set_writing_lesson", {**context, "lesson": friday})
    assert not too_early["ok"]
    assert any(issue["rule"] == "task-order-prerequisite" for issue in too_early["validation_errors"])
    assert call("apply_move_task", {**context, "task_id": "later", "before_task_id": "meeting"})["ok"]
    assert call("apply_set_writing_lesson", {**context, "lesson": friday})["ok"]
    uncovered = revised | {"support_blocks": [{"id": "day", "annotated_text": "[Friday](concept:friday) unknownword."}]}
    rejection = call("apply_set_writing_lesson", {**context, "lesson": uncovered})
    assert not rejection["ok"]
    assert any(issue["rule"] == "task-text-unannotated-span" for issue in rejection["validation_errors"])
    workspace, _ = course_design._resolve_focus("writing-test", "main")
    compiled = compile_level_export(workspace.focus_view.context(), required_tasks=True)
    exported = collect_level_learning_tasks(compiled)
    meeting = next(task for task in exported if task["source_key"] == "meeting")
    exported_writing = next(lesson for lesson in meeting["lessons"] if "writing_prompt" in lesson)
    assert exported_writing["source_key"] == "meeting#writing:reply"
    assert exported_writing["writing_prompt"]["prompt"] == "Confirm the meeting day to Anna.\n\nFriday."
    saved_writing = call("inspect_task_arc", context)["document"]["lessons"][1]
    expected_keys = {ref.removeprefix("concept:") for ref in lesson_annotation_refs(WritingTaskLesson.model_validate(saved_writing))}
    assert set(exported_writing["concept_keys"]) == expected_keys
    earlier = next(task for task in exported if task["source_key"] == "later")
    assert earlier["lessons"][0]["course_order"] < exported_writing["course_order"]
