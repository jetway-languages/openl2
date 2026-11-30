from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from openl2.courses.audit_checks import (
    AuditCheckResult,
    AuditFindingSubmission,
    load_findings,
    prepare_audit_check,
    submit_audit_result,
    task_material_check_id,
    upsert_override,
)
from openl2.courses import audit_checks
from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.courses.operations import ReviseCourseInventoryOp, _update_lesson_target_block
from openl2.courses.target_authoring import (
    LessonTargetsEdit,
    TargetReferenceReplacement,
    course_authoring_content_hash,
    load_course_inventory,
    render_task_authoring_payload,
)
from openl2.courses.task_files import load_level_tasks, task_document_payload
from openl2.courses.task_validation import validate_task_files
from openl2.courses.target_validation import publication_readiness_issues
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.course_design import ExpansionTaskLessonInput
from openl2.mcp.payloads import ExpansionLesson
from openl2.mcp.schema_contracts import client_input_schema_size
from openl2.plugins.jetway.sync import _validate_publication_readiness, collect_level_lessons, register_course_to_jetway


def _presentation(ref: str, text: str, explanation: str) -> dict:
    return {
        "type": "presentation",
        "id": f"p-{ref}",
        "presentation_concepts": [ref],
        "annotated_text": f"[{text}](concept:{ref})",
        "explanation": explanation,
    }


def _recall(id: str, annotated_text: str) -> dict:
    return {"type": "utterance", "id": id, "annotated_text": annotated_text}



@pytest.fixture
def expression_course(tmp_path: Path) -> Path:
    root = tmp_path / "courses" / "cefr"
    level = root / "en" / "a1"
    (level / "tasks").mkdir(parents=True)
    (root / "course.yaml").write_text(
        yaml.safe_dump(
            {
                "course_id": "cefr",
                "name": "Test",
                "framework_id": "cefr",
                "default_track": "en",
                "default_level": "a1",
                "tracks": {"en": {"language": "en"}},
                "instruction_language": "es-es",
                "validation": {"closure": "open"},
            }
        )
    )
    expressions = [
        ("sorry", "I'm sorry", "apologizing"),
        ("repair", "I'll take care of it", "offering to handle a problem"),
        ("thanks", "I appreciate it", "expressing gratitude"),
        ("my-bad", "My bad", "informally admitting a minor mistake"),
    ]
    (level.parent / "concepts.yaml").write_text(
        yaml.safe_dump(
            {
                "course": "cefr",
                "language": "en",
                "concept_sets": [
                    {
                        "name": "Expressions",
                        "kind": "communicative_expression",
                        "concepts": [{"id": ref, "text": text, "sense": sense} for ref, text, sense in expressions],
                    },
                    {
                        "name": "Cleaning",
                        "kind": "lexical",
                        "concepts": [
                            {"id": word, "text": word, "sense": sense, "pos": "noun"}
                            for word, sense in [
                                ("table", "a piece of furniture with a flat surface"),
                                ("coffee", "a drink made from roasted beans"),
                                ("water", "a clear liquid"),
                                ("cloth", "a piece of fabric"),
                            ]
                        ],
                    },
                    {"name": "Past", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [{"id": "was", "text": "was"}]},
                ],
            }
        )
    )
    core = {"title": "Hello.", "type": "core", "concepts": [*[ref for ref, _, _ in expressions[:3]], "table"], "exercises": []}
    cues = ["You spilled my drink.", "The table needs cleaning.", "I can help you clean up."]
    for (ref, text, _), cue in zip(expressions[:3], cues, strict=True):
        core["exercises"].extend(
            [_presentation(ref, text, "Usa esta frase para responder a la situación.")]
        )
    core["exercises"].append(_recall("table-recall", "[Table](concept:table)."))
    perform = {
        "type": "perform",
        "modalities": ["listening_speaking"],
        "scenario": {
            "title": "A spilled drink",
            "turns": [
                turn
                for (ref, text, _), cue in zip(expressions[:3], cues, strict=True)
                for turn in [{"role": "partner", "text": cue}, {"role": "learner", "expect_annotated_text": f"[{text}](concept:{ref})"}]
            ],
        },
    }
    expansion = {
        "title": "Hello.",
        "type": "expansion",
        "name": "Minor mistakes",
        "concepts": [{"ref": "my-bad", "extends": "sorry"}, "coffee", "water", "cloth"],
        "exercises": [
            _presentation("my-bad", "My bad", "Es una disculpa informal por un error pequeño entre amigos; no minimices un daño serio."),
            _recall("variant-1", "[My bad](concept:my-bad)."),
            _recall("variant-2", "[My bad](concept:my-bad)!"),
            *[
                {"type": "utterance", "id": word, "annotated_text": f"[{word.capitalize()}](concept:{word})."}
                for word in ("coffee", "water", "cloth")
            ],
        ],
    }
    (level / "tasks.yaml").write_text("tasks: [cefr.a1.en.spill]\n")
    (level / "tasks" / "spill.yaml").write_text(
        yaml.safe_dump(
            {"task": "cefr.a1.en.spill", "outcome": "Apologize and clean up a spilled drink", "lessons": [core, perform, expansion]},
            sort_keys=False,
        )
    )
    return level


def _read(level: Path) -> dict:
    return yaml.safe_load((level / "tasks" / "spill.yaml").read_text())


def _write(level: Path, task: dict) -> None:
    (level / "tasks" / "spill.yaml").write_text(yaml.safe_dump(task, sort_keys=False))


def _errors(level: Path) -> set[str]:
    return {issue.rule for issue in validate_task_files(resolve_level_context(level)) if issue.severity == "ERROR"}


def _review_expansion(level: Path, rule: str | None = None, severity: str = "error") -> CourseWorkspace:
    workspace = CourseWorkspace(level.parent, focus="a1")
    check = prepare_audit_check(workspace, task_material_check_id("a1", "cefr.a1.en.spill"))
    lesson = next(item for item in check.content.objects if item.object == "lesson" and item.value["type"] == "expansion")
    findings = [] if rule is None else [AuditFindingSubmission(
        rule_id=rule, object_ref=lesson.object_ref, severity=severity,
        message="The expansion does not perform the base expression's communicative move.",
    )]
    submit_audit_result(workspace, AuditCheckResult(
        check_id=check.check_id, expected_revision=check.revision, findings=findings,
    ))
    return workspace


def test_unrelated_expression_base_passes_structure_but_cannot_publish_without_review(
    expression_course: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _read(expression_course)
    task["lessons"][2]["concepts"][0]["extends"] = "thanks"
    _write(expression_course, task)
    assert _errors(expression_course) == set()

    def forbidden(*args, **kwargs):
        pytest.fail("Semantic publication preflight must run before authentication or upload")

    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", forbidden)
    monkeypatch.setattr("openl2.plugins.jetway.sync._publish_contexts_to_jetway", forbidden)
    with pytest.raises(ValueError, match="course.expression_expansion_review_required"):
        register_course_to_jetway(expression_course.parent)


def test_current_clean_expansion_review_passes_publication(expression_course: Path) -> None:
    _validate_publication_readiness(_review_expansion(expression_course))


@pytest.mark.parametrize("change", ["base", "sense", "practice", "perform", "rules"])
def test_changed_expansion_evidence_requires_new_review(
    expression_course: Path, change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _review_expansion(expression_course)
    if change == "sense":
        path = expression_course.parent / "concepts.yaml"
        inventory = yaml.safe_load(path.read_text())
        inventory["concept_sets"][0]["concepts"][0]["sense"] = "accepting an apology"
        path.write_text(yaml.safe_dump(inventory))
    elif change == "rules":
        monkeypatch.setattr(audit_checks, "CHECK_CONTRACT_VERSION", audit_checks.CHECK_CONTRACT_VERSION + 1)
    else:
        task = _read(expression_course)
        if change == "base":
            task["lessons"][2]["concepts"][0]["extends"] = "thanks"
        elif change == "practice":
            task["lessons"][2]["exercises"][1]["annotated_text"] = "[My bad](concept:my-bad). I dropped the [cloth](concept:cloth)."
        else:
            task["lessons"][1]["scenario"]["turns"][0]["text"] = "Please tell me an apology phrase."
        _write(expression_course, task)
    issues = publication_readiness_issues(workspace.course_dir)
    missing_review = next(issue for issue in issues if issue.rule == "course.expression_expansion_review_required")
    assert missing_review.details["status"] == "stale"
    with pytest.raises(ValueError, match="course.expression_expansion_review_required"):
        _validate_publication_readiness(workspace)


@pytest.mark.parametrize("rule", ["course.lesson.expression_extension", "course.lesson.expression_contrast"])
def test_expansion_semantic_errors_block_publication_even_if_overridden(expression_course: Path, rule: str) -> None:
    workspace = _review_expansion(expression_course, rule)
    with pytest.raises(ValueError, match=rule):
        _validate_publication_readiness(workspace)
    upsert_override(workspace, load_findings(workspace.course_dir)[0], note="Accept this expansion anyway")
    with pytest.raises(ValueError, match=rule):
        _validate_publication_readiness(workspace)
    _validate_publication_readiness(_review_expansion(expression_course))


def test_expansion_review_warnings_remain_visible_without_blocking(expression_course: Path) -> None:
    workspace = _review_expansion(expression_course, "course.lesson.expansion_home", "warn")
    messages: list[str] = []
    _validate_publication_readiness(workspace, progress=messages.append)
    assert any("course.lesson.expansion_home" in message for message in messages)


def test_tasks_without_expression_expansions_do_not_require_semantic_publication_gate(expression_course: Path) -> None:
    task = _read(expression_course)
    # Remove the expression expansion entirely; the unrelated inventory remains draft vocabulary.
    task["lessons"].pop()
    _write(expression_course, task)
    _validate_publication_readiness(CourseWorkspace(expression_course.parent))


def test_expression_variant_round_trips_through_authoring_mcp_audit_and_export(expression_course: Path) -> None:
    level = expression_course
    assert _errors(level) == set()
    context = resolve_level_context(level)
    source = load_level_tasks(level).tasks[0]
    expansion = source.document.expansion_lessons[0]
    assert expansion.concepts[0].extends == source.document.core_lesson.concepts[0].ref
    authored = render_task_authoring_payload(task_document_payload(source.document), context.concept_resolver)
    wire = ExpansionLesson.model_validate(authored["lessons"][2])
    assert wire.concepts[0].extends == "sorry"
    request = ExpansionTaskLessonInput.model_validate(authored["lessons"][2])
    assert request.concepts[0].extends == "sorry"
    assert request.exercises[0].root.type == "presentation"
    check = prepare_audit_check(CourseWorkspace(level.parent, focus="a1"), task_material_check_id("a1", source.task_id))
    dumped = check.model_dump_json()
    assert expansion.concepts[0].extends in dumped
    for rule in ("course.lesson.expression_extension", "course.lesson.expression_contrast", "course.task_material.capability_integration"):
        assert rule in dumped
    lessons = collect_level_lessons(context)
    assert [lesson["is_expansion"] for lesson in lessons] == [False, False, True]
    assert "Es una disculpa informal" in str(lessons[-1])




def test_target_delta_preserves_extension_metadata(expression_course: Path) -> None:
    context = resolve_level_context(expression_course)
    expansion = load_level_tasks(expression_course).tasks[0].document.expansion_lessons[0]
    ref = CourseConceptReferenceResolver(context.target_inventory).resolve("cloth")
    updated = _update_lesson_target_block(expansion, add_target_refs=(), remove_target_refs=(ref,), insert_after_ref="")
    assert updated.concepts[0].extends == expansion.concepts[0].extends


def test_expression_expansion_over_real_mcp_transport(expression_course: Path) -> None:
    async def run() -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "openl2.mcp.course_design"],
            env={
                **os.environ,
                "OPENL2_COURSES_DIR": str(expression_course.parents[2]),
                "OPENL2_MCP_AUTO_AUDIT": "0",
                "OPENL2_MCP_LOG_FILE": str(expression_course / "mcp.log"),
            },
        )
        async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            tool = tools["apply_replace_task_lessons"]
            assert client_input_schema_size(tool.inputSchema) <= 5000
            args = {
                "course": "cefr",
                "level": "a1",
                "task_id": "cefr.a1.en.spill",
                "lessons": _read(expression_course)["lessons"],
                "skip_audit": True,
            }
            # A real edit ensures the transport exercises the typed mutation path.
            args["lessons"][2]["name"] = "Everyday mistakes"
            Draft202012Validator(tool.inputSchema).validate(args)
            result = await client.call_tool(tool.name, args)
            assert not result.isError, result
            Draft202012Validator(tool.outputSchema).validate(result.structuredContent)
            assert result.structuredContent["ok"], str(result.structuredContent.get("validation_errors", result.structuredContent))

    asyncio.run(run())
    document = load_level_tasks(expression_course).tasks[0].document
    assert document.expansion_lessons[0].name == "Everyday mistakes"
    assert document.expansion_lessons[0].concepts[0].extends == document.core_lesson.concepts[0].ref


def test_inventory_revision_cascades_expression_base_and_invalidates_audit(expression_course: Path) -> None:
    workspace = CourseWorkspace(expression_course.parent, focus="a1")
    check_id = task_material_check_id("a1", "cefr.a1.en.spill")
    before = prepare_audit_check(workspace, check_id)
    source = load_course_inventory(expression_course.parent / "concepts.yaml")
    previous = CourseConceptReferenceResolver(source.compile()).resolve("sorry")
    replacement = source.model_copy(deep=True)
    replacement.concept_sets[0].concepts[0].sense = "apologizing for one's mistake"
    updated = CourseConceptReferenceResolver(replacement.compile()).resolve("sorry")
    assert updated != previous
    workspace.apply(
        ReviseCourseInventoryOp(
            expected_content_hash=course_authoring_content_hash(expression_course.parent),
            source=replacement,
            reference_replacements=(TargetReferenceReplacement(from_ref=previous, to_ref=updated),),
            lesson_target_edits=(
                LessonTargetsEdit(
                    task_id="cefr.a1.en.spill",
                    lesson_index=2,
                    concepts=["cloth", "my-bad", "water", "coffee"],
                ),
            ),
        )
    )
    document = load_level_tasks(expression_course).tasks[0].document
    assert document.expansion_lessons[0].concepts[1].extends == updated
    assert document.core_lesson.concepts[0].ref == updated
    assert prepare_audit_check(workspace, check_id).revision != before.revision
    assert _errors(expression_course) == set()
