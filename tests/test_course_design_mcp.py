from __future__ import annotations

import asyncio
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from openl2.mcp import course_design, presentation_review, review_tools
from openl2.mcp import authoring_guidance
from openl2.mcp.payloads import PreparedBatchResponse, TaskDiagnosticDetails
from openl2.courses.build_session import build_session
from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.gloss_sources import GlossCandidate, GlossLookupResult
from openl2.courses.inventory_models import CourseConceptReferenceResolver, LexicalConceptInput
from openl2.mcp.contracts import PrepareSkillDesignResponse, TaskMutationResponse
from openl2.courses.json_types import JsonValue
from openl2.mcp.schema_contracts import (
    assert_typed_schema,
    client_input_schema_size,
    compact_input_schema,
    inline_schema_refs,
    assert_inline_response_budget,
)
from openl2.mcp.course_design import (
    _logged_tool,
    _structured_tool,
    _audit_scope,
    apply_add_lesson_exercise,
    apply_audit_override,
    abandon_task_refactor,
    check_course_health,
    apply_create_task,
    apply_delete_task,
    apply_reorder_lesson_exercise,
    apply_replace_lesson_exercise,
    apply_replace_task_lessons,
    apply_set_core_lesson,
    apply_set_perform_lesson,
    apply_set_role_play_lesson,
    apply_set_integrative_lesson_modalities,
    apply_set_level_outcomes,
    apply_set_task_level_outcomes,
    apply_set_task_outcome,
    apply_move_lesson_targets,
    apply_rehome_targets,
    apply_rename_task,
    apply_update_exercise_targets,
    apply_update_lesson_targets,
    begin_task_refactor,
    find_missing_concepts,
    finalize_task_refactor,
    get_audit_summary,
    get_task_authoring_context,
    get_task_health,
    get_task_refactor_status,
    get_task_sequence,
    inspect_validation_group,
    inspect_lesson,
    inspect_task_arc,
    inspect_task_design,
    inspect_level_design,
    list_validation_groups,
    list_level_concepts,
    list_courses,
    list_audit_findings,
    list_audit_checks,
    start_authoring_session,
    clear_audit_results,
    clear_audit_override,
    update_course_metadata,
    validate_material_completeness,
    validate_task_material,
    validate_task_prerequisites,
)
from openl2.courses import audit_changes, audit_checks
from openl2.courses.analysis_store import TextLocation
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.mcp.construction_tools import apply_text_analysis_correction, get_text_analysis_state
from openl2.courses import task_material_annotation
from openl2.courses.workspace import CourseWorkspace

COURSE = "cefr"
TRACK = "en"
LEVEL = "a1"


@pytest.fixture(autouse=True)
def restore_courses_root(monkeypatch: pytest.MonkeyPatch):
    course_design._PREPARED_REFACTOR_BATCHES.clear()
    course_design._REFACTOR_PREVIEW_REPORTS.clear()
    monkeypatch.delenv("OPENL2_COURSES_DIR", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENL2_MCP_AUTO_AUDIT", raising=False)
    yield
    os.environ.pop("OPENL2_COURSES_DIR", None)


def apply_refactor_batch(*, operations: list[dict], **kwargs) -> dict:
    """Exercise preparation and the public apply API in existing refactor cases."""
    context = {key: kwargs[key] for key in ("course", "level", "track") if key in kwargs}
    batch_ids = []
    for operation in operations:
        if operation["op"] == "replace_task_lessons":
            prepare = course_design.prepare_refactor_lessons
        elif operation["op"] == "replace_media_lesson":
            prepare = course_design.prepare_refactor_media_lessons
        elif operation["op"] in {"add_lesson_exercise", "replace_lesson_exercise", "rehome_lesson_targets"}:
            prepare = course_design.prepare_refactor_exercises
        else:
            prepare = course_design.prepare_refactor_operations
        batch_ids.append(prepare(**context, operations=[operation])["batch_id"])
    return course_design.apply_refactor_batch(**kwargs, batch_ids=batch_ids)


def _schema_ref(schema: dict, node: dict) -> dict:
    return schema["$defs"][node["$ref"].split("/")[-1]] if "$ref" in node else node


def write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _task_document(task_id: str) -> dict:
    return get_task_authoring_context(
        course=COURSE,
        level=LEVEL,
        task_id=task_id,
        include_document=True,
    )["task"]["document"]


def concept_ref(level_dir: Path, selector: str) -> str:
    inventory = resolve_level_context(level_dir).target_inventory
    return CourseConceptReferenceResolver(inventory).resolve(selector)


def greeting_utterance() -> dict:
    return {"type": "utterance", "text": "Hello!", "annotated_text": "[Hello](concept:hello)!"}


def make_level(tmp_path: Path) -> Path:
    os.environ["OPENL2_COURSES_DIR"] = str(tmp_path / "courses")
    level_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        tmp_path / "courses" / "cefr" / "course.yaml",
        """course_id: cefr
name: CEFR
framework_id: cefr
default_track: en
default_level: a1
tracks:
  en:
    language: en
""",
    )
    write_yaml(
        level_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Greetings
  skill:
    type: construction
  concepts:
  - id: hello
    text: hello
    kind: skill
- name: Technology vocabulary
  concepts:
  - id: phone
    text: phone
    sense: a telephone used to communicate with someone
    pos: noun
    kind: lexical
  - id: email
    text: email
    sense: a message sent electronically over the internet
    pos: noun
    kind: lexical
  - id: mobile
    text: mobile
    sense: a mobile telephone
    pos: noun
    kind: lexical
  - id: fax
    text: fax
    sense: a document transmitted over a telephone network
    pos: noun
    kind: lexical
- name: Contact requests
  skill:
    type: construction
  concepts:
  - id: ask-phone-number
    text: What is your phone number?
    kind: skill
""",
    )
    write_yaml(
        level_dir / "tasks.yaml",
        """tasks:
  - cefr.a1.en.greet
""",
    )
    write_yaml(
        level_dir / "tasks" / "greet.yaml",
        """task: cefr.a1.en.greet
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  exercises:
  - id: EX001
    type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
  - type: utterance
    id: ex_greeting
    text: Hello?
    annotated_text: '[Hello](concept:hello)?'
- type: perform
  scenario:
    title: Greet someone
    turns:
    - role: classmate
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: classmate
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: classmate
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
""",
    )
    write_yaml(
        level_dir / "level.yaml",
        """exit_criteria:
  can_do:
    - greet people simply
""",
    )
    return level_dir


def greeting_core(lesson: dict) -> dict:
    """Keep material-edit fixtures within the instructional target range."""
    return {
        **lesson,
        "concepts": ["hello", "morning", "afternoon", "evening"],
        "exercises": [
            *lesson["exercises"],
            {
                "type": "utterance",
                "annotated_text": "[Morning](concept:morning). [Afternoon](concept:afternoon). [Evening](concept:evening).",
            },
        ],
    }


def make_valid_level(tmp_path: Path) -> Path:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"].append({
        "name": "Greeting times",
        "kind": "lexical",
        "concepts": [
            {"id": word, "text": word, "sense": f"the {word} part of a day", "pos": "noun"}
            for word in ("morning", "afternoon", "evening")
        ],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_path = level_dir / "tasks" / "greet.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0] = greeting_core(task["lessons"][0])
    task["lessons"][0]["exercises"][-1]["id"] = "ex_times001"
    # Mutation-contract tests need a valid starting point under complete-span
    # closure; incidental unannotated words belong in rejection fixtures.
    for exercise in task["lessons"][0]["exercises"]:
        for field in ("text", "annotated_text"):
            if exercise.get(field):
                exercise[field] = exercise[field].replace(" there", "").replace("Good ", "")
    task["lessons"][0]["exercises"][1].update(
        text="Morning.", annotated_text="[Morning](concept:morning).",
    )
    # The vocabulary drill contains separate one-word utterances. Its source
    # analysis records each sentence root, so the publication fixture is closed.
    from openl2.courses.analysis_store import AnalysisStore
    for words in (["Hello", "Hello"], ["Morning", "Afternoon"], ["Morning", "Afternoon", "Evening"]):
        surface = ". ".join(words) + "."
        tokens = []
        cursor = 0
        for word in words:
            start = surface.index(word, cursor)
            cursor = start + len(word)
            end = start + len(word)
            tokens.extend([
                AnalysisToken(text=word, start=start, end=end, pos="INTJ" if word == "Hello" else "NOUN", dependency="ROOT", head_start=start),
                AnalysisToken(text=".", start=end, end=end + 1, pos="PUNCT", dependency="punct", head_start=start),
            ])
        AnalysisStore(level_dir.parent).save_prediction("en", LinguisticAnalysis(text=surface, tokens=tokens))
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    return level_dir


def make_empty_target_level(tmp_path: Path) -> Path:
    level_dir = make_level(tmp_path)
    (level_dir / "tasks" / "greet.yaml").unlink()
    write_yaml(level_dir / "tasks.yaml", "tasks: []\n")
    return level_dir


def mark_audit_checks_clean(course: CourseWorkspace, checks: dict[str, set[str]]) -> None:
    for check_id in {check_id for check_ids in checks.values() for check_id in check_ids}:
        try:
            prepared = audit_checks.prepare_audit_check(course, check_id)
        except KeyError:
            continue
        audit_checks.submit_audit_result(
            course,
            audit_checks.AuditCheckResult(check_id=check_id, expected_revision=prepared.revision),
        )


def test_mcp_tool_results_are_structured_without_mirrored_json_text(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager

    result = asyncio.run(manager.call_tool("list_courses", {}, context=None, convert_result=True))

    assert isinstance(result, CallToolResult)
    assert result.content == []
    assert result.structuredContent is not None
    assert result.structuredContent["count"] == 1
    assert result.structuredContent["courses"][0]["id"] == "cefr"


def test_mcp_preflight_runtime_dependencies_rejects_missing_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(course_design, "find_spec", lambda module: None if module == "jieba" else object())

    with pytest.raises(RuntimeError, match="required Python module"):
        course_design.preflight_runtime_dependencies()




def test_level_outcomes_task_mappings_and_integrative_modalities_round_trip(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)

    level_result = apply_set_level_outcomes(
        course=COURSE,
        level=LEVEL,
        outcomes=[
            {"id": "manage-simple-exchange", "statement": "Manage a short familiar exchange."},
            {"id": "exchange-personal-information", "statement": "Exchange basic personal information."},
        ],
        skip_audit=True,
    )
    mapping_result = apply_set_task_level_outcomes(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        level_outcome_refs=["manage-simple-exchange", "exchange-personal-information"],
        skip_audit=True,
    )
    modality_result = apply_set_integrative_lesson_modalities(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        modalities=["listening_speaking", "reading_writing"],
        skip_audit=True,
    )

    assert level_result["ok"] is True
    assert mapping_result["ok"] is True
    assert modality_result["ok"] is True
    criteria = course_design.get_level_criteria(course=COURSE, level=LEVEL)["criteria"]
    assert [outcome["id"] for outcome in criteria["outcomes"]] == [
        "manage-simple-exchange",
        "exchange-personal-information",
    ]
    document = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text(encoding="utf-8"))
    assert document["level_outcome_refs"] == ["manage-simple-exchange", "exchange-personal-information"]
    assert document["lessons"][1]["modalities"] == ["listening_speaking", "reading_writing"]
    compiled = compile_level_export(level_dir, required_tasks=True)
    assert [outcome.id for outcome in compiled.level_outcomes] == [
        "manage-simple-exchange",
        "exchange-personal-information",
    ]
    assert compiled.tasks[0].level_outcome_refs == (
        "manage-simple-exchange",
        "exchange-personal-information",
    )
    assert compiled.tasks[0].integrative_modalities == ("listening_speaking", "reading_writing")

    invalid = apply_set_task_level_outcomes(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        level_outcome_refs=["missing-outcome"],
        skip_audit=True,
    )
    assert invalid["ok"] is False
    assert "Unknown Level Outcome" in invalid["validation_errors"][0]


def test_expected_tool_failures_use_mcp_error_semantics(mcp_server: FastMCP) -> None:
    manager = mcp_server._tool_manager

    with pytest.raises(ToolError, match="not-a-real-course"):
        asyncio.run(
            manager.call_tool(
                "inspect_course",
                {"course": "not-a-real-course"},
                context=None,
                convert_result=True,
            )
        )


def test_mcp_boundary_rejects_undeclared_success_fields() -> None:
    def invalid_response() -> course_design.CourseListResponse:
        return {"courses": [], "count": 0, "surprise": True}  # type: ignore[typeddict-unknown-key]

    wrapped = _structured_tool(invalid_response)

    with pytest.raises(course_design.ValidationError, match="surprise"):
        wrapped()


def test_mutation_contract_failure_warns_that_write_may_have_committed() -> None:
    def apply_invalid_response() -> course_design.InventoryMutationResponse:
        return {
            "course": COURSE,
            "track": TRACK,
            "level": LEVEL,
            "ok": True,
            "concept_resolutions": [{"concept_ref": "concept:apple", "query": {"text": "apple"}}],
        }

    wrapped = _structured_tool(apply_invalid_response)

    with pytest.raises(RuntimeError, match="write may have committed"):
        wrapped()


def test_current_authoring_workflow_responses_validate_at_mcp_boundary(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    lesson = {"task_id": "cefr.a1.en.greet", "type": "core"}
    calls = [
        ("inspect_course", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("start_authoring_session", {"course": COURSE, "track": TRACK, "level": LEVEL, "focus": "inventory"}),
        ("get_level_criteria", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("get_course_inventory", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        (
            "prepare_skill_design",
            {"language": "en", "skill_type": "construction"},
        ),
        ("list_tasks", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("inspect_task_arc", {"course": COURSE, "track": TRACK, "level": LEVEL, "task_id": "cefr.a1.en.greet"}),
        ("inspect_lesson", {"course": COURSE, "track": TRACK, "level": LEVEL, "lesson": lesson}),
        ("inspect_lesson_readiness", {"course": COURSE, "track": TRACK, "level": LEVEL, "lesson": lesson}),
        ("inspect_task_design", {"course": COURSE, "track": TRACK, "level": LEVEL, "task_id": "cefr.a1.en.greet"}),
        (
            "get_task_authoring_context",
            {"course": COURSE, "track": TRACK, "level": LEVEL, "task_id": "cefr.a1.en.greet"},
        ),
        ("get_task_health", {"course": COURSE, "track": TRACK, "level": LEVEL, "task_id": "cefr.a1.en.greet"}),
        ("validate_task_material", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("validate_task_prerequisites", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("validate_material_completeness", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("check_course_health", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("list_validation_groups", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("get_audit_summary", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("list_audit_findings", {"course": COURSE, "track": TRACK, "level": LEVEL}),
        ("list_audit_checks", {"course": COURSE, "track": TRACK, "level": LEVEL}),
    ]

    for tool_name, arguments in calls:
        result = asyncio.run(manager.call_tool(tool_name, arguments, context=None, convert_result=True))
        assert isinstance(result, CallToolResult), tool_name
        assert result.isError is not True, tool_name
        assert result.structuredContent is not None, tool_name


def test_target_inventory_mcp_write_uses_revision_checked_typed_operation(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    concept_set = course_design.CourseConceptSetInput.model_validate(
        {
            "name": "Transportation",
            "concepts": [
                {
                    "kind": "lexical",
                    "text": "bus",
                    "sense": "a large road vehicle that carries passengers",
                    "pos": "noun",
                }
            ],
        }
    )

    wire_result = _structured_tool(course_design.apply_replace_course_inventory)(
        course=COURSE,
        track=TRACK,
        language="en",
        concept_sets=[concept_set],
        expected_content_hash=before["content_hash"],
    )
    assert wire_result.structuredContent is not None
    result = wire_result.structuredContent
    inventory = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)

    assert result["ok"] is True
    assert result["audit_status"] == "stale"
    assert result["audit"]["reason"] == "client audit results required"
    assert result["changed"] == ["concepts.yaml"]
    assert inventory["source"]["concept_sets"][0]["name"] == "Transportation"
    assert inventory["compiled"]["concepts"][0]["sense"].startswith("a large road vehicle")


@pytest.mark.parametrize(
    ("language", "concept_sets", "expected_error"),
    [
        ("en", [{"name": "Broken", "depends_on": ["Missing"]}], "unknown dependency"),
        ("en", [{"name": "Duplicate"}, {"name": "Duplicate"}], "keys must be unique"),
        ("not-a-language", [], "language"),
    ],
)
def test_inventory_replacement_validation_rejection_preserves_source_and_mcp_contract(
    mcp_server: FastMCP,
    tmp_path: Path,
    language: str,
    concept_sets: list[dict[str, JsonValue]],
    expected_error: str,
) -> None:
    level_dir = make_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    track_root = level_dir.parent
    files_before = {path.relative_to(track_root): path.read_bytes() for path in track_root.rglob("*.yaml")}

    result = asyncio.run(
        mcp_server._tool_manager.call_tool(
            "apply_replace_course_inventory",
            {
                "course": COURSE,
                "track": TRACK,
                "language": language,
                "concept_sets": concept_sets,
                "expected_content_hash": before["content_hash"],
            },
            context=None,
            convert_result=True,
        )
    )

    assert isinstance(result, CallToolResult)
    assert result.isError is not True
    rejected = result.structuredContent
    assert rejected is not None
    assert rejected["ok"] is False
    assert rejected["error_kind"] == "validation"
    assert rejected["course"] == COURSE
    assert rejected["track"] == TRACK
    assert "level" in rejected
    assert rejected["changed_count"] == 0
    assert rejected["changed"] == []
    assert rejected["content_hash"] == before["content_hash"]
    assert expected_error in json.dumps(rejected["validation_errors"])
    assert "proposed_inventory_changes" not in rejected
    assert course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True) == before
    assert {path.relative_to(track_root): path.read_bytes() for path in track_root.rglob("*.yaml")} == files_before


def test_lexical_concept_creation_and_reuse_validate_at_mcp_boundary(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    manager = mcp_server._tool_manager
    before = course_design.get_course_inventory(course=COURSE, track=TRACK)
    concept_sets = [
        {
            "name": name,
            "concepts": [
                {
                    "kind": "lexical",
                    "text": "apple",
                    "sense": "the round fruit of an apple tree",
                    "pos": "noun",
                }
            ],
        }
        for name in ("Fruit", "Food")
    ]

    created = asyncio.run(
        manager.call_tool(
            "apply_add_course_concept_sets",
            {
                "course": COURSE,
                "track": TRACK,
                "concept_sets": concept_sets,
                "expected_content_hash": before["content_hash"],
            },
            context=None,
            convert_result=True,
        )
    )
    assert isinstance(created, CallToolResult)
    assert created.structuredContent is not None
    created_payload = created.structuredContent
    mappings = created_payload["concept_set_mappings"]
    assert [mapping["name"] for mapping in mappings] == ["Fruit", "Food"]
    assert mappings[0]["concept_refs"] == mappings[1]["concept_refs"]
    inventory = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    assert sum(concept["text"] == "apple" for concept in inventory["compiled"]["concepts"]) == 1


def test_unified_concept_set_input_is_validated_before_live_write(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK)

    with pytest.raises(course_design.ValidationError, match="Field required"):
        _structured_tool(course_design.apply_add_course_concept_sets)(
            course=COURSE,
            track=TRACK,
            concept_sets=[course_design.CourseConceptSetInput(name="Fruit", concepts=[{"kind": "lexical", "text": "apple"}])],
            expected_content_hash=before["content_hash"],
        )

    after = course_design.get_course_inventory(course=COURSE, track=TRACK)
    assert after["content_hash"] == before["content_hash"]
    assert all(concept_set["name"] != "Fruit" for concept_set in after["source"]["concept_sets"])


def test_target_inventory_high_level_mcp_edits_are_atomic_and_idempotent(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    replaced = course_design.apply_replace_course_inventory(
        course=COURSE,
        track=TRACK,
        language="en",
        concept_sets=[],
        expected_content_hash=before["content_hash"],
    )
    stale = course_design.apply_add_course_concept_sets(
        course=COURSE,
        track=TRACK,
        concept_sets=[course_design.CourseConceptSetInput(name="Stale write")],
        expected_content_hash=before["content_hash"],
    )

    added_sets = course_design.apply_add_course_concept_sets(
        course=COURSE,
        track=TRACK,
        concept_sets=[
            course_design.CourseConceptSetInput(
                name="Symptoms",
                concepts=[
                    {
                        "kind": "lexical",
                        "text": "nausea",
                        "sense": "a feeling of sickness with an urge to vomit",
                        "pos": "noun",
                    }
                ],
            ),
            course_design.CourseConceptSetInput(
                name="Reporting symptoms",
                skill={"type": "construction"},
                concepts=[{"kind": "skill", "text": "I have <Symptoms>"}],
            ),
        ],
        expected_content_hash=replaced["content_hash"],
    )
    repeated_concept = course_design.apply_add_course_concept_set_members(
        course=COURSE,
        track=TRACK,
        concept_set="Symptoms",
        expected_content_hash=added_sets["content_hash"],
        concepts=[
            LexicalConceptInput(
                kind="lexical",
                text="nausea",
                sense="a feeling of sickness with an urge to vomit",
                pos="noun",
            )
        ],
    )
    inventory = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)

    assert stale["ok"] is False
    assert stale["blockers"][0]["code"] == "inventory.revision_conflict"
    assert added_sets["ok"] is True
    assert len(added_sets["concept_set_mappings"]) == 2
    assert repeated_concept["ok"] is True
    assert repeated_concept["changed_count"] == 0
    assert repeated_concept["concept_resolutions"][0]["disposition"] == "reused"
    assert repeated_concept["audit_checks_to_prepare"] == []
    assert "compiled" not in added_sets
    assert added_sets["changed"] == ["concepts.yaml"]
    assert added_sets["content_hash"] == inventory["content_hash"]
    created_skill = added_sets["inventory_changes"]["created"]["skills"][0]
    assert created_skill["name"] == "Reporting symptoms"
    assert created_skill["concept_count"] == 1
    skill_set = next(item for item in added_sets["inventory_changes"]["created"]["concept_sets"] if item["name"] == "Reporting symptoms")
    assert skill_set["skill_ref"] == created_skill["ref"]
    assert "concept_resolutions" not in added_sets
    checks_to_prepare = added_sets["audit_checks_to_prepare"]
    assert {item["scope"] for item in checks_to_prepare} == {
        "concept",
        "skill",
        "concept_set",
        "course",
        "skill_cluster",
    }
    for item in checks_to_prepare:
        prepared = course_design.prepare_audit_checks(
            course=COURSE,
            track=TRACK,
            scope=item["scope"],
            check_ids=[item["check_id"]],
        )
        assert prepared["returned"] == 1
        assert prepared["checks"][0]["check_id"] == item["check_id"]
    assert added_sets["validation"]["error_count"] == 0
    assert inventory["source"]["concept_sets"][0]["concepts"][0]["text"] == "nausea"
    assert inventory["source"]["concept_sets"][1]["skill"]["type"] == "construction"
    assert inventory["source"]["concept_sets"][1]["concepts"][0]["text"] == "I have <Symptoms>"


def test_target_inventory_mutation_full_compilation_is_opt_in(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK)

    compact = course_design.apply_add_course_concept_sets(
        course=COURSE,
        track=TRACK,
        concept_sets=[course_design.CourseConceptSetInput(name="Symptoms")],
        expected_content_hash=before["content_hash"],
    )
    full = course_design.apply_add_course_concept_set_members(
        course=COURSE,
        track=TRACK,
        concept_set="Symptoms",
        expected_content_hash=compact["content_hash"],
        include_inventory=True,
        concepts=[
            LexicalConceptInput(
                kind="lexical",
                text="nausea",
                sense="a feeling of sickness with an urge to vomit",
                pos="noun",
            )
        ],
    )

    assert "compiled" not in compact
    assert any(concept["text"] == "nausea" for concept in full["compiled"]["concepts"])


def test_mcp_update_course_skill_renames_and_cascades_references(tmp_path: Path) -> None:
    make_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    current_skill = next(skill for skill in before["compiled"]["skills"] if skill["name"] == "Greetings")

    updated_wire = _structured_tool(course_design.apply_update_course_skill)(
        course=COURSE,
        track=TRACK,
        skill_ref=f"skill:{current_skill['key']}",
        expected_content_hash=before["content_hash"],
        changes={"name": "Social greetings"},
    )
    assert updated_wire.structuredContent is not None
    updated = updated_wire.structuredContent
    collision = course_design.apply_update_course_skill(
        course=COURSE,
        track=TRACK,
        skill_ref=updated["skill"]["ref"],
        expected_content_hash=updated["content_hash"],
        changes={"name": "Contact requests"},
    )
    stale = course_design.apply_update_course_skill(
        course=COURSE,
        track=TRACK,
        skill_ref=updated["skill"]["ref"],
        expected_content_hash=before["content_hash"],
        changes={"name": "Everyday greetings"},
    )
    inventory = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    task = _task_document("cefr.a1.en.greet")

    assert updated["ok"] is True
    assert updated["skill"]["previous_ref"] == f"skill:{current_skill['key']}"
    assert updated["skill"]["name"] == "Social greetings"
    assert updated["skill"]["updated_concept_reference_count"] == 1
    greetings_set = next(concept_set for concept_set in inventory["source"]["concept_sets"] if concept_set["name"] == "Greetings")
    renamed_skill = next(skill for skill in inventory["compiled"]["skills"] if skill["name"] == "Social greetings")
    assert greetings_set["skill"]["name"] == "Social greetings"
    assert renamed_skill["key"] != current_skill["key"]
    assert task["lessons"][0]["concepts"][0].startswith(f"concept:{renamed_skill['key']}.")
    assert collision["ok"] is False
    assert collision["blockers"][0]["code"] == "inventory.skill_update_invalid"
    assert stale["ok"] is False
    assert stale["blockers"][0]["code"] == "inventory.revision_conflict"


def test_mcp_replace_course_skill_concepts_is_narrow_and_returns_ref_mapping(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    greetings = next(skill for skill in before["compiled"]["skills"] if skill["name"] == "Greetings")
    old_ref = f"concept:{greetings['key']}.{greetings['concepts'][0]['key']}"

    applied_wire = _structured_tool(course_design.apply_replace_course_skill_concepts)(
        course=COURSE,
        track=TRACK,
        skill_ref=f"skill:{greetings['key']}",
        concepts=[
            course_design.SkillConceptInput(kind="skill", id="greeting-frame", text="Good morning"),
            course_design.SkillConceptInput(kind="skill", id="meeting-closing", text="Nice to meet you"),
        ],
        expected_content_hash=before["content_hash"],
        reference_replacements=[
            course_design.TargetReferenceReplacement(
                from_ref=old_ref,
                to_ref="concept:greeting-frame",
            )
        ],
    )
    assert applied_wire.structuredContent is not None
    applied = applied_wire.structuredContent
    after = course_design.get_course_inventory(course=COURSE, track=TRACK)

    assert applied["ok"] is True
    assert "compiled" not in applied
    assert applied["skill"]["name"] == "Greetings"
    assert applied["skill"]["concept_count"] == 2
    assert applied["reference_replacements"] == [
        {
            "from_ref": old_ref,
            "to_ref": applied["skill"]["concept_refs"][0],
        }
    ]
    assert len(applied["inventory_changes"]["created"]["concepts"]) == 2
    assert [item["ref"] for item in applied["inventory_changes"]["removed"]["concepts"]] == [old_ref]
    assert len(after["source"]["concept_sets"]) == len(before["source"]["concept_sets"])
    assert {item["scope"] for item in applied["audit_checks_to_prepare"]} == {
        "concept",
        "skill",
        "concept_set",
        "skill_cluster",
        "course",
    }


def test_inventory_audit_scopes_share_one_read_per_operation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    course = CourseWorkspace.from_level(make_valid_level(tmp_path))
    load = audit_checks.load_course_inventory
    select = audit_checks.inventory_review_selection
    op = course_design.ReviseCourseInventoryOp(source=load(course.course_dir / "concepts.yaml"), expected_content_hash="test")
    reads = []
    selections = []

    def count_reads(path):
        reads.append(path)
        return load(path)

    def count_selections(workspace, levels):
        selections.append(tuple(levels))
        return select(workspace, levels)

    monkeypatch.setattr(audit_checks, "load_course_inventory", count_reads)
    monkeypatch.setattr(audit_checks, "inventory_review_selection", count_selections)
    affected = audit_changes.operation_audit_checks(course, op)
    assert affected["skill"] and affected["concept_set"]
    assert len(reads) == 1
    current = audit_changes.current_audit_checks(course, affected)
    assert current["skill"] and current["concept_set"]
    assert selections == [(course.focus,)]
    assert len(reads) == 2
    assert audit_checks.check_records(course)
    assert len(reads) == 3


@pytest.mark.parametrize("change_evidence", [False, True])
def test_inventory_validation_reuses_only_an_identical_preview_in_the_same_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_evidence: bool,
) -> None:
    track = make_empty_target_level(tmp_path).parent
    validate = CourseWorkspace.issues
    validated = []

    def record(workspace, **kwargs):
        result = validate(workspace, **kwargs)
        validated.append(workspace.course_dir)
        if change_evidence and len(validated) == 1:
            # Predictions are outside the inventory hash. Simulate another
            # writer updating them while the preview is being checked.
            evidence = track / "analysis" / "predictions.jsonl"
            evidence.parent.mkdir(exist_ok=True)
            evidence.write_text("\n")
        return result

    monkeypatch.setattr(CourseWorkspace, "issues", record)
    for _ in range(2):
        before = course_design.get_course_inventory(course=COURSE, track=TRACK)
        result = course_design.apply_replace_course_inventory(
            course=COURSE, track=TRACK, language="en", concept_sets=[], expected_content_hash=before["content_hash"],
        )
        assert result["ok"] and result["validation"]["error_count"] == 0
    assert len([root for root in validated if root != track]) == 2
    assert validated.count(track) == int(change_evidence)


def test_target_inventory_mcp_revision_uses_content_hash_precondition(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    initial = course_design.get_course_inventory(course=COURSE, track=TRACK)
    course_design.apply_replace_course_inventory(
        course=COURSE,
        track=TRACK,
        language="en",
        concept_sets=[],
        expected_content_hash=initial["content_hash"],
    )
    before = course_design.get_course_inventory(course=COURSE, track=TRACK)
    source = course_design.CourseInventoryAuthoringSource.model_validate(before["source"])
    revised = source.model_copy(
        update={"concept_sets": [course_design.CourseConceptSetInput(name="Symptoms")]},
        deep=True,
    )

    applied = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=revised,
    )
    stale = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=source,
    )

    assert applied["ok"] is True
    assert applied["changed"] == ["concepts.yaml"]
    assert applied["content_hash"] != before["content_hash"]
    assert "compiled" not in applied
    created_set = applied["inventory_changes"]["created"]["concept_sets"][0]
    assert created_set == {
        "ref": created_set["ref"],
        "name": "Symptoms",
        "type": "lexical",
        "concept_count": 0,
    }
    assert applied["audit_checks_to_prepare"] == [
        {"scope": "concept_set", "check_id": created_set["ref"]},
        {"scope": "course", "check_id": "course"},
    ]
    for item in applied["audit_checks_to_prepare"]:
        prepared = course_design.prepare_audit_checks(
            course=COURSE,
            track=TRACK,
            scope=item["scope"],
            check_ids=[item["check_id"]],
        )
        assert prepared["checks"][0]["check_id"] == item["check_id"]
    assert stale["ok"] is False
    assert stale["blockers"][0]["code"] == "inventory.revision_conflict"


def test_target_inventory_reports_annotation_changes_with_an_unchanged_skill_concept_id(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    skill = next(item for item in before["compiled"]["skills"] if item["name"] == "Greetings")
    ref = f"concept:{skill['key']}.{skill['concepts'][0]['key']}"
    source = before["source"]
    source["concept_sets"][0]["concepts"][0]["explicit_annotation_required"] = True
    applied = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=course_design.CourseInventoryAuthoringSource.model_validate(source),
    )

    assert applied["ok"], applied
    updated = applied["inventory_changes"]["updated"]
    assert [item["ref"] for item in updated["concepts"]] == [ref]
    assert updated["concepts"][0]["skill_ref"] == f"skill:{skill['key']}"
    assert [item["name"] for item in updated["concept_sets"]] == ["Greetings"]
    assert {"scope": "concept", "check_id": ref} in applied["audit_checks_to_prepare"]


def test_target_inventory_mcp_revision_returns_precise_skill_delta(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    current_greetings = next(skill for skill in before["compiled"]["skills"] if skill["name"] == "Greetings")
    old_ref = f"concept:{current_greetings['key']}.{current_greetings['concepts'][0]['key']}"
    source_payload = before["source"]
    revised_greetings = {
        **source_payload["concept_sets"][0],
        "concepts": [
            {"kind": "skill", "id": "greeting-frame", "text": "Good morning"},
            {"kind": "skill", "text": "Nice to meet you"},
        ],
    }
    revised = course_design.CourseInventoryAuthoringSource.model_validate(
        {
            **source_payload,
            "concept_sets": [revised_greetings, *source_payload["concept_sets"][1:]],
        }
    )

    applied = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=revised,
        reference_replacements=[course_design.TargetReferenceReplacement(from_ref=old_ref, to_ref="concept:greeting-frame")],
    )

    assert applied["ok"] is True
    assert "compiled" not in applied
    assert [item["name"] for item in applied["inventory_changes"]["updated"]["skills"]] == ["Greetings"]
    assert [item["name"] for item in applied["inventory_changes"]["updated"]["concept_sets"]] == ["Greetings"]
    assert {item["text"] for item in applied["inventory_changes"]["created"]["concepts"]} == {
        "Good morning",
        "Nice to meet you",
    }
    assert len(applied["inventory_changes"]["removed"]["concepts"]) == 1
    greeting_frame_ref = next(
        item["ref"] for item in applied["inventory_changes"]["created"]["concepts"] if item["text"] == "Good morning"
    )
    assert applied["reference_replacements"] == [
        {
            "from_ref": old_ref,
            "to_ref": greeting_frame_ref,
        }
    ]
    assert {item["scope"] for item in applied["audit_checks_to_prepare"]} == {
        "concept",
        "skill",
        "concept_set",
        "skill_cluster",
        "course",
    }


@pytest.mark.parametrize("shared_membership", [False, True])
def test_target_inventory_mcp_revision_cascades_type_only_skill_identity_change(
    tmp_path: Path,
    shared_membership: bool,
) -> None:
    make_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    if shared_membership:
        original = before["source"]["concept_sets"][0]
        shared = {
            **original,
            "name": "Greeting reuse",
            "skill": {**original["skill"], "name": "Greetings"},
        }
        added = course_design.apply_revise_course_inventory(
            course=COURSE,
            track=TRACK,
            expected_content_hash=before["content_hash"],
            source=course_design.CourseInventoryAuthoringSource.model_validate(
                {**before["source"], "concept_sets": [*before["source"]["concept_sets"], shared]}
            ),
        )
        assert added["ok"] is True
        before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    source_payload = before["source"]
    greetings_source = source_payload["concept_sets"][0]
    greetings_before = next(skill for skill in before["compiled"]["skills"] if skill["name"] == "Greetings")
    revised = course_design.CourseInventoryAuthoringSource.model_validate(
        {
            **source_payload,
            "concept_sets": [
                {
                    **greetings_source,
                    "skill": {**greetings_source["skill"], "type": "morphology"},
                },
                *[
                    {**item, "skill": {**item["skill"], "type": "morphology"}}
                    if item["name"] == "Greeting reuse"
                    else item
                    for item in source_payload["concept_sets"][1:]
                ],
            ],
        }
    )

    applied = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=revised,
    )

    assert applied["ok"] is True
    greetings_after = applied["inventory_changes"]["created"]["skills"][0]
    assert greetings_after["name"] == "Greetings"
    assert greetings_after["type"] == "morphology"
    assert applied["inventory_changes"]["removed"]["skills"][0]["ref"] == f"skill:{greetings_before['key']}"
    assert applied["reference_replacements"] == [
        {
            "from_ref": f"concept:{greetings_before['key']}.{greetings_before['concepts'][0]['key']}",
            "to_ref": greetings_after["concept_refs"][0],
        }
    ]
    task = _task_document("cefr.a1.en.greet")
    assert task["lessons"][0]["concepts"] == [greetings_after["concept_refs"][0]]


def test_target_inventory_mcp_revision_groups_unresolved_task_references(
    tmp_path: Path,
) -> None:
    level_dir = make_level(tmp_path)
    original = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text(encoding="utf-8"))
    task_ids = []
    for index in range(12):
        task_id = f"cefr.a1.en.greet-{index + 1}"
        task_ids.append(task_id)
        document = {**original, "task": task_id}
        (level_dir / "tasks" / f"greet-{index + 1}.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False),
            encoding="utf-8",
        )
    (level_dir / "tasks" / "greet.yaml").unlink()
    (level_dir / "tasks.yaml").write_text(yaml.safe_dump({"tasks": task_ids}, sort_keys=False), encoding="utf-8")
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    source_payload = before["source"]
    greetings_before = next(skill for skill in before["compiled"]["skills"] if skill["name"] == "Greetings")
    revised = course_design.CourseInventoryAuthoringSource.model_validate(
        {**source_payload, "concept_sets": source_payload["concept_sets"][1:]}
    )

    rejected_wire = _structured_tool(course_design.apply_revise_course_inventory)(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=revised,
    )
    assert rejected_wire.structuredContent is not None
    rejected = rejected_wire.structuredContent

    assert rejected["ok"] is False
    assert rejected["blocker_count"] == 12
    assert rejected["blockers"] == [
        {
            "code": "course.target_outside_inventory",
            "occurrence_count": 12,
            "reference_count": 1,
        }
    ]
    assert rejected["invalid_reference_count"] == 1
    assert rejected["invalid_references"] == [
        {
            "ref": f"concept:{greetings_before['key']}.{greetings_before['concepts'][0]['key']}",
            "path_count": 12,
            "sample_paths": ["a1/tasks/greet-1.yaml", "a1/tasks/greet-10.yaml", "a1/tasks/greet-11.yaml"],
            "omitted_path_count": 9,
        }
    ]
    assert rejected["proposed_inventory_changes"]["removed"]["skills"][0]["name"] == "Greetings"
    assert rejected["changed_count"] == 0
    assert "apply_error" not in rejected
    assert len(json.dumps(rejected)) < 5000


def test_target_inventory_mcp_revision_can_create_task_and_lesson(tmp_path: Path) -> None:
    make_empty_target_level(tmp_path)
    initial = course_design.get_course_inventory(course=COURSE, track=TRACK)
    course_design.apply_replace_course_inventory(
        course=COURSE,
        track=TRACK,
        language="en",
        concept_sets=[
            course_design.CourseConceptSetInput.model_validate(
                {
                    "name": "Symptoms",
                    "concepts": [{"kind": "lexical", "text": "fever", "sense": "a high body temperature", "pos": "noun"}],
                }
            )
        ],
        expected_content_hash=initial["content_hash"],
    )
    before = course_design.get_course_inventory(course=COURSE, track=TRACK, include_compiled=True)
    ref = f"concept:{before['compiled']['concepts'][0]['key']}"

    result = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=course_design.CourseInventoryAuthoringSource.model_validate(before["source"]),
        task_creations=[
            course_design.TargetTaskCreate(
                task_id="cefr.a1.en.report-fever",
                outcome="report a fever",
                lessons=[{"title": "I have a fever.", "concepts": [ref]}],
            )
        ],
    )

    assert result["ok"] is True
    assert result["changed"] == ["a1/tasks.yaml", "a1/tasks/report-fever.yaml"]
    assert "compiled" not in result
    assert result["inventory_changes"] == {
        "created": {"skills": [], "concept_sets": [], "concepts": []},
        "updated": {"skills": [], "concept_sets": []},
        "removed": {"skills": [], "concept_sets": [], "concepts": []},
    }
    assert {item["scope"] for item in result["audit_checks_to_prepare"]} == {
        "task",
        "concept_set",
        "level",
        "course",
    }


def test_inventory_revision_creates_an_empty_task_outline(tmp_path: Path) -> None:
    level_dir = make_empty_target_level(tmp_path)
    before = course_design.get_course_inventory(course=COURSE, track=TRACK)
    result = course_design.apply_revise_course_inventory(
        course=COURSE,
        track=TRACK,
        expected_content_hash=before["content_hash"],
        source=course_design.CourseInventoryAuthoringSource.model_validate(before["source"]),
        task_creations=[course_design.TargetTaskCreate(task_id="cefr.a1.en.outline", outcome="report a fever", lessons=[])],
    )
    assert result["ok"] is True
    assert yaml.safe_load((level_dir / "tasks" / "outline.yaml").read_text())["lessons"] == []
    assert "cefr.a1.en.outline" in yaml.safe_load((level_dir / "tasks.yaml").read_text())["tasks"]


def test_inventory_mutation_details_are_bounded_with_exact_totals() -> None:
    concepts = [{"ref": f"concept:word-{index}", "kind": "lexical", "text": f"word {index}"} for index in range(500)]
    checks = [{"scope": "concept", "check_id": f"concept:word-{index}"} for index in range(500)]
    changes = {
        "created": {"skills": [], "concept_sets": [], "concepts": concepts},
        "updated": {"skills": [], "concept_sets": []},
        "removed": {"skills": [], "concept_sets": []},
    }
    response = {"inventory_changes": changes, "audit_checks_to_prepare": checks}
    course_design._bound_inventory_mutation_details(response)
    assert len(response["inventory_changes"]["created"]["concepts"]) == 10
    assert len(response["audit_checks_to_prepare"]) == 20
    counts = {item["field"]: item for item in response["detail_counts"]}
    assert counts["inventory_changes.created.concepts"]["total_count"] == 500
    assert counts["audit_checks_to_prepare"]["total_count"] == 500
    assert response["details_truncated"] is True
    assert "prepare_audit_checks" in response["detail_hint"]
    assert len(changes["created"]["concepts"]) == 500
    assert len(checks) == 500
    assert len(json.dumps(response)) < 5000
    course_design._INVENTORY_MUTATION_RESPONSE_ADAPTER.validate_python(
        {"course": COURSE, "track": TRACK, "level": "a1", "ok": True, **response}
    )


def test_mcp_logged_tool_returns_structured_expected_errors() -> None:
    def missing_skill(course: str, level: str, skill_name: str) -> dict:
        raise KeyError(f"Skill not found: {skill_name}")

    wrapped = _logged_tool(missing_skill)

    assert wrapped(COURSE, LEVEL, "Nope") == {
        "ok": False,
        "error_type": "KeyError",
        "error": "Skill not found: Nope",
    }

    def unsupported_language() -> dict:
        raise ValueError("Unsupported language code: 'xx'")

    assert _logged_tool(unsupported_language)() == {
        "ok": False,
        "error_type": "ValueError",
        "error": "Unsupported language code: 'xx'",
    }


def test_mcp_prepare_concept_design_accepts_base_dutch_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [
        GlossCandidate(
            source="kaikki",
            source_id=f"kaikki:nl:bank:{index}",
            source_url="https://kaikki.org/dictionary/Dutch/meaning/b/ba/bank.jsonl",
            license="Wiktionary-CC-BY-SA-4.0-or-GFDL",
            gloss_language="en",
            language="nl",
            query_text="bank",
            canonical_text="bank",
            gloss=f"candidate sense {index}",
        )
        for index in range(10)
    ]
    monkeypatch.setattr(
        authoring_guidance.CombinedGlossSource,
        "lookup",
        lambda _self, language, text, *, pos=None: GlossLookupResult(
            language=language,
            text=text,
            pos=pos,
            sources_queried=["kaikki"],
            candidates=candidates,
        ),
    )

    wire_result = _structured_tool(course_design.prepare_concept_design)(
        language=" NL ",
        queries=[authoring_guidance.ConceptDesignQuery(text="bank")],
    )
    assert wire_result.structuredContent is not None
    payload = wire_result.structuredContent

    assert payload["language"] == "nl-nl"
    assert payload["rules"]["language"] == "nl-nl"
    assert payload["rules"]["language_name"] == "Dutch"
    dictionary = payload["queries"][0]["dictionary"]
    assert dictionary["language"] == "nl-nl"
    assert dictionary["candidate_count"] == 10
    assert dictionary["returned_candidate_count"] == 8
    assert dictionary["omitted_candidate_count"] == 2
    assert len(dictionary["candidates"]) == 8
    assert payload["proposal_contract"] == {
        "tool": "apply_add_course_concept_sets",
        "argument": "concept_sets",
    }
    assert "proposal_schema" not in payload


def test_mcp_prepare_concept_design_returns_bounded_existing_course_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_level(tmp_path)
    monkeypatch.setattr(
        authoring_guidance.CombinedGlossSource,
        "lookup",
        lambda _self, language, text, *, pos=None: GlossLookupResult(
            language=language,
            text=text,
            pos=pos,
            sources_queried=[],
            candidates=[],
        ),
    )

    payload = course_design.prepare_concept_design(
        language="en",
        queries=[authoring_guidance.ConceptDesignQuery(text="phone")],
        course=COURSE,
        track=TRACK,
        level=LEVEL,
    )

    candidates = payload["queries"][0]["existing_concepts"]
    assert len(candidates) <= 5
    assert candidates[0]["text"] == "phone"
    assert candidates[0]["sense"] == "a telephone used to communicate with someone"
    assert candidates[0]["ref"].startswith("concept:")
    assert payload["course"] == COURSE


def test_mcp_lists_courses(tmp_path: Path) -> None:
    make_level(tmp_path)

    payload = list_courses()

    assert payload["courses"] == [
        {
            "id": COURSE,
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": TRACK,
            "default_level": LEVEL,
            "track_axis": "explicit",
            "level_axis": "explicit",
            "tracks": [
                {
                    "id": TRACK,
                    "language": TRACK,
                    "levels": [LEVEL],
                }
            ],
        }
    ]


def test_mcp_update_course_metadata_accepts_validation_closure(tmp_path: Path) -> None:
    make_level(tmp_path)

    payload = update_course_metadata(COURSE, {"validation": {"closure": "open"}})

    assert payload["ok"] is True, payload
    assert payload["metadata"]["validation"] == {"closure": "open"}


def test_mcp_start_authoring_session_aggregates_guidelines(tmp_path: Path) -> None:
    make_level(tmp_path)

    payload = start_authoring_session(course=COURSE, level=LEVEL, focus="tasks")

    assert payload["course"] == COURSE
    assert payload["track"] == TRACK
    assert payload["level"] == LEVEL
    assert payload["focus"] == "tasks"
    assert payload["course_context"]["language"] == "en"
    assert payload["course_context"]["focus_level"] == "a1"
    assert payload["course_context"]["available_levels"] == ["a1"]
    assert payload["level_criteria"]["can_do"] == ["greet people simply"]
    assert "exit_criteria" not in payload["course_context"]
    assert list(payload["guidelines"]) == ["tasks", "task-arc", "levels"]
    assert payload["guidelines"]["task-arc"]["title"] == "Task Arc"
    assert all("level_criteria" not in guideline for guideline in payload["guidelines"].values())
    assert all("rules" not in guideline for guideline in payload["guidelines"].values())
    assert payload["compact"] is True
    assert payload["guideline_detail"] == "summary"
    assert "decision_rules" not in payload["session_brief"]
    assert "material_constraints" not in payload["session_brief"]
    assert "apply_revise_course_inventory" in payload["tool_map"]["edit"]
    assert "apply_add_course_concept_sets" in payload["tool_map"]["edit"]
    assert "apply_update_course_skill" in payload["tool_map"]["edit"]


def test_mcp_start_authoring_session_supports_task_material_focus(tmp_path: Path) -> None:
    make_level(tmp_path)

    routed = start_authoring_session(course=COURSE, level=LEVEL, focus="task_material")
    payload = start_authoring_session(
        course=COURSE,
        level=LEVEL,
        focus="task_material",
        include_topics=["task_material"],
    )

    assert list(routed["guidelines"]) == ["task_material", "tasks", "task-arc"]
    assert routed["guidelines"]["task_material"]["title"] == "Task Material"
    assert routed["guidelines"]["task-arc"]["title"] == "Task Arc"
    assert all("rules" not in guideline for guideline in routed["guidelines"].values())
    assert list(payload["guidelines"]) == ["task_material"]
    assert "BackgroundJob" not in json.dumps(payload["guidelines"])
    assert payload["guideline_detail"] == "full"
    assert "list_tasks" in payload["tool_map"]["inspect"]
    assert "inspect_task_arc" in payload["tool_map"]["inspect"]
    assert "inspect_lesson" in payload["tool_map"]["inspect"]
    assert "inspect_lesson_readiness" in payload["tool_map"]["inspect"]
    assert "inspect_task_design" in payload["tool_map"]["inspect"]
    assert "find_available_concepts" in payload["tool_map"]["inspect"]
    assert "propose_concept_placement" in payload["tool_map"]["inspect"]
    assert "get_task_authoring_context" in payload["tool_map"]["inspect"]
    assert "get_task_health" in payload["tool_map"]["inspect"]
    assert "check_course_health" in payload["tool_map"]["check"]
    assert "list_validation_groups" in payload["tool_map"]["check"]
    assert "inspect_validation_group" in payload["tool_map"]["check"]
    assert "validate_task_material" in payload["tool_map"]["check"]
    assert "validate_task_prerequisites" in payload["tool_map"]["check"]
    assert "validate_material_completeness" in payload["tool_map"]["check"]
    assert {"prepare_audit_checks", "submit_audit_results"} <= set(payload["tool_map"]["check"])
    assert "apply_rename_task" in payload["tool_map"]["edit"]
    assert "apply_replace_task_lessons" in payload["tool_map"]["edit"]
    assert "apply_set_core_lesson" in payload["tool_map"]["edit"]
    assert "apply_set_perform_lesson" in payload["tool_map"]["edit"]
    assert "apply_set_role_play_lesson" in payload["tool_map"]["edit"]
    assert "apply_update_lesson_targets" in payload["tool_map"]["edit"]
    assert "apply_move_lesson_targets" in payload["tool_map"]["edit"]
    assert "apply_update_exercise_targets" in payload["tool_map"]["edit"]
    assert "apply_add_lesson_exercise" in payload["tool_map"]["edit"]
    assert "apply_replace_lesson_exercise" in payload["tool_map"]["edit"]
    assert "apply_reorder_lesson_exercise" in payload["tool_map"]["edit"]
    material_checks = payload["guidelines"]["task_material"]["related_checks"]
    assert "course.exercise.target_fit" in material_checks
    assert "course.task_material.dialogue_coherence" in material_checks
    assert "task-concept-not-producible" in material_checks
    exercise_rubric = payload["guidelines"]["task_material"]["rubrics"]["exercise_quality"]
    assert exercise_rubric["context_licenses"][0]["id"] == "target_license"
    assert {license["id"] for license in exercise_rubric["context_licenses"]} == {
        "target_license",
        "cue_license",
        "scenario_license",
    }
    assert {"presentation", "utterance", "perform"} <= set(exercise_rubric["by_type"])
    assert "exchange" not in exercise_rubric["by_type"]


def test_mcp_start_authoring_session_supports_topic_override_and_full_mode(tmp_path: Path) -> None:
    make_level(tmp_path)

    focused = start_authoring_session(
        course=COURSE,
        level=LEVEL,
        focus="inventory",
        include_topics=["skills", "task_material"],
    )
    full = start_authoring_session(course=COURSE, level=LEVEL, focus="inventory", compact=False)

    assert list(focused["guidelines"]) == ["skills", "task_material"]
    assert list(full["guidelines"])[:6] == [
        "course-structure",
        "concepts",
        "skills",
        "tasks",
        "task-arc",
        "task_material",
    ]
    assert set(full["guidelines"]) == {topic["topic"] for topic in course_design.load_guideline_topics()}
    assert "decision_rules" in full["session_brief"]
    assert len(json.dumps(focused)) < len(json.dumps(full))


def test_mcp_start_authoring_session_routes_descriptive_inventory_focus(tmp_path: Path) -> None:
    make_level(tmp_path)
    requested = "inventory: rename four audited Skills, then author Dutch A1 tasks 21 through 30"

    payload = start_authoring_session(course=COURSE, level=LEVEL, focus=requested)
    inventory = course_design.get_course_inventory(course=COURSE, track=TRACK)

    assert payload["focus"] == "inventory"
    assert payload["requested_focus"] == requested
    assert list(payload["guidelines"]) == [
        "course-structure",
        "concepts",
        "skills",
        "tasks",
        "task-arc",
        "task_material",
    ]
    assert payload["guideline_detail"] == "summary"
    assert payload["content_hash"] == inventory["content_hash"]
    assert "apply_delete_task" in payload["tool_map"]["edit"]


def test_mcp_prepare_skill_design_returns_only_selected_type_guidance() -> None:
    payload = course_design.prepare_skill_design(
        language="en",
        skill_type="construction",
    )

    assert payload.proposal_contract.model_dump(mode="json") == {"tool": "apply_add_course_concept_sets", "argument": "concept_sets"}
    assert "proposal_schema" not in payload
    assert "rules" not in payload
    assert "requests" not in payload
    assert "inventory" not in payload
    response = PrepareSkillDesignResponse.model_validate(payload)
    assert response.skill_type == "construction"
    assert response.guidance.concept_generation.type_guidance.type == "construction"
    assert "type_selection" not in payload["guidance"]
    assert "by_type" not in payload["guidance"]["concept_generation"]
    assert "depend on <condition>" in response.guidance.concept_generation.type_guidance.examples[0]


def test_mcp_prepare_skill_design_filters_worked_examples_by_type() -> None:
    for skill_type in ("morphology", "clause_linking"):
        payload = course_design.prepare_skill_design(
            language="en",
            skill_type=skill_type,
        )
        examples = payload["guidance"]["worked_examples"]

        assert examples
        assert all(skill["type"] == skill_type for example in examples for skill in example["skills"])


def test_mcp_task_refactor_tracks_live_operations_and_finalizes_cleanly(
    tmp_path: Path,
) -> None:
    level_dir = make_level(tmp_path)
    started_wire = _structured_tool(begin_task_refactor)(course=COURSE, track=TRACK, level=LEVEL)
    assert started_wire.structuredContent is not None
    started = started_wire.structuredContent
    refactor_id = started["refactor_id"]
    mutation_wire = _structured_tool(apply_add_lesson_exercise)(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise={
            "type": "utterance",
            "text": "Hello!",
            "annotated_text": "[Hello](concept:hello)!",
        },
        refactor_id=refactor_id,
    )
    assert mutation_wire.structuredContent is not None
    mutation = mutation_wire.structuredContent
    status_wire = _structured_tool(get_task_refactor_status)(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert status_wire.structuredContent is not None
    status = status_wire.structuredContent
    prepared_level = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        scope="level",
        refactor_id=refactor_id,
        only_needing_review=False,
    )
    assert prepared_level["refactor_id"] == refactor_id
    assert prepared_level["checks"] == []
    prepared = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        scope="task",
        refactor_id=refactor_id,
        only_needing_review=False,
    )
    assert prepared["refactor_id"] == refactor_id
    assert [c["check_id"] for c in prepared["checks"]] == ["task:a1:cefr.a1.en.greet"]
    with pytest.raises(ValueError, match="Pass only one audit selector"):
        course_design.prepare_audit_checks(
            course=COURSE,
            track=TRACK,
            level=LEVEL,
            scope="task",
            refactor_id=refactor_id,
            check_ids=["task:a1:not-part-of-this-refactor"],
        )
    with pytest.raises(ValueError, match="at least one check ID"):
        course_design.prepare_audit_checks(
            course=COURSE,
            track=TRACK,
            level=LEVEL,
            scope="task",
            check_ids=[],
        )
    pending_wire = _structured_tool(finalize_task_refactor)(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert pending_wire.structuredContent is not None
    pending_finalize = pending_wire.structuredContent
    session = course_design.task_refactors.load(CourseWorkspace.from_level(level_dir).course_dir, refactor_id)
    invalid_session = session.to_document()
    invalid_session["audit_checks"] = {"task": ["task:a1:invalid"]}
    with pytest.raises(ValueError):
        course_design.task_refactors.TaskRefactorSession.from_document(invalid_session)
    workspace = CourseWorkspace.from_level(level_dir)
    mark_audit_checks_clean(workspace, course_design._refactor_audit_checks(workspace, session))

    finalized_wire = _structured_tool(finalize_task_refactor)(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert finalized_wire.structuredContent is not None
    finalized = finalized_wire.structuredContent

    assert started["mutation_contract"] == "live_writes_no_rollback"
    assert started["refactor_id"] == started["refactor"]["refactor_id"]
    assert mutation["ok"] is True
    assert mutation["audit_status"] == "stale"
    assert mutation["refactor"]["audit_deferred"] is True
    assert status["refactor"]["operation_count"] == 1
    assert status["refactor"]["affected_task_ids"] == ["cefr.a1.en.greet"]
    assert status["refactor"]["requires_arc_audit"] is False
    required_scopes = status["required_audits"]["scopes"]
    assert "level" not in required_scopes
    assert "course" not in required_scopes
    assert required_scopes["task"]["check_count"] == 1
    assert required_scopes["task"]["required"] is True
    assert pending_finalize["ok"] is False
    assert pending_finalize["status"] == "needs_audit"
    assert pending_finalize["audits"]["execution"] == "not_run"
    assert finalized["ok"] is True
    assert finalized["status"] == "finalized"
    assert finalized["validation"]["new_error_count"] == 0
    assert finalized["audits"]["execution"] == "not_run"
    assert finalized["audits"]["status"] == "clean"
    with pytest.raises(KeyError, match="Unknown task refactor"):
        get_task_refactor_status(
            course=COURSE,
            track=TRACK,
            level=LEVEL,
            refactor_id=refactor_id,
        )


def test_mcp_task_refactor_derives_current_task_walkthrough_after_lesson_replacement(
    tmp_path: Path,
) -> None:
    level_dir = make_valid_level(tmp_path)
    workspace = CourseWorkspace.from_level(level_dir)
    old_check = audit_checks.prepare_audit_check(workspace, audit_checks.task_check_id(LEVEL, "cefr.a1.en.greet"))
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]

    replaced = apply_set_core_lesson(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lesson=greeting_core({
            "title": "Hello.",
            "type": "core",
            "concepts": ["hello"],
            "exercises": [
                {
                    "type": "presentation",
                    "presentation_concepts": ["hello"],
                    "text": "Hello!",
                    "annotated_text": "[Hello](concept:hello)!",
                    "explanation": "Use this to greet someone warmly.",
                }
            ],
        }),
        auto_annotate=False,
        refactor_id=refactor_id,
    )

    assert replaced["ok"] is True
    prepared = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        scope="task",
        refactor_id=refactor_id,
        only_needing_review=False,
    )
    assert [check["check_id"] for check in prepared["checks"]] == [old_check.check_id]
    assert prepared["checks"][0]["revision"] != old_check.revision


def test_mcp_task_refactor_blocks_new_validation_errors_and_remains_active(tmp_path: Path) -> None:
    make_level(tmp_path)
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]
    mutation = apply_update_lesson_targets(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        add_target_refs=["phone"],
        refactor_id=refactor_id,
    )

    finalized = finalize_task_refactor(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    status = get_task_refactor_status(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )

    assert mutation["ok"] is True
    assert mutation["refactor"]["requires_arc_audit"] is True
    assert finalized["ok"] is False
    assert finalized["status"] == "needs_changes"
    assert finalized["validation"]["new_error_count"] > 0
    assert finalized["audits"] == {"status": "not_run"}
    assert status["refactor"]["status"] == "active"
    abandoned = abandon_task_refactor(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert abandoned["changes_retained"] is True


def test_mcp_task_refactor_allows_core_before_perform_and_defers_completeness(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"][0].pop("skill")
    inventory["concept_sets"][0]["concepts"][0].update(kind="communicative_expression", sense="greet someone")
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_id = "cefr.a1.en.greet-formally"
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]
    created = apply_create_task(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task={"id": task_id, "outcome": "greet someone formally"},
        refactor_id=refactor_id,
    )

    core = apply_set_core_lesson(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id=task_id,
        lesson=greeting_core({
            "title": "Hello.",
            "type": "core",
            "concepts": ["hello"],
            "exercises": [
                {
                    "type": "presentation",
                    "presentation_concepts": ["hello"],
                    "text": "Hello.",
                    "annotated_text": "[Hello](concept:hello).",
                    "explanation": "Use this to greet someone.",
                }
            ],
        }),
        auto_annotate=False,
        refactor_id=refactor_id,
    )
    persisted_after_core = yaml.safe_load((level_dir / "tasks" / "greet-formally.yaml").read_text(encoding="utf-8"))
    status_after_core = get_task_refactor_status(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    premature_finalize = finalize_task_refactor(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )

    perform = course_design.apply_set_perform_lesson(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id=task_id,
        lesson={
            "type": "perform",
            "scenario": {
                "title": "Greet someone",
                "turns": [
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                ],
            },
        },
        auto_annotate=False,
        refactor_id=refactor_id,
    )
    status_after_perform = get_task_refactor_status(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )

    assert created["ok"] is True
    assert core["ok"] is True
    assert core["deferred_validation"] == {
        "issue_count": 1,
        "rule_counts": {"task-practice-missing": 1},
        "review_at": ["get_task_refactor_status", "finalize_task_refactor"],
    }
    assert persisted_after_core["lessons"][0]["type"] == "core"
    assert status_after_core["validation"]["new_error_count"] == 1
    assert status_after_core["validation"]["rule_counts"] == {"task-practice-missing": 1}
    assert premature_finalize["ok"] is False
    assert premature_finalize["status"] == "needs_changes"
    assert premature_finalize["validation"]["rule_counts"] == {"task-practice-missing": 1}
    assert perform["ok"] is True, perform
    assert status_after_perform["validation"]["rule_counts"] == {}
    exchange = apply_add_lesson_exercise(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        lesson={"task_id": task_id, "type": "core"},
        exercise=greeting_utterance(),
        refactor_id=refactor_id,
    )
    assert exchange["ok"] is True
    status_after_exchange = get_task_refactor_status(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert status_after_exchange["validation"]["new_error_count"] == 0


def test_small_target_load_is_review_advice_but_audit_is_still_required(tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]
    core = _task_document("cefr.a1.en.greet")["lessons"][0]
    original_targets = list(core["concepts"])
    core["concepts"] = original_targets[:3]
    # Isolate the target-dose error: the removed target must not remain as
    # unprepared material, which is independently rejected during a refactor.
    core["exercises"][-1]["annotated_text"] = "[Morning](concept:morning). [Afternoon](concept:afternoon)."
    core["exercises"][-1].pop("text", None)

    edited = apply_set_core_lesson(
        course=COURSE, track=TRACK, level=LEVEL, task_id="cefr.a1.en.greet",
        lesson=core, auto_annotate=False, refactor_id=refactor_id,
    )
    assert edited["ok"] is True
    assert "deferred_validation" not in edited
    finalized = finalize_task_refactor(course=COURSE, track=TRACK, level=LEVEL, refactor_id=refactor_id)
    assert finalized["ok"] is False  # Independent semantic review is still required.
    assert finalized["validation"]["new_error_count"] == 0
    assert finalized["validation"]["rule_counts"] == {}



def test_mcp_core_without_perform_still_rejects_atomically_outside_refactor(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"][0].pop("skill")
    inventory["concept_sets"][0]["concepts"][0].update(kind="communicative_expression", sense="greet someone")
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_id = "cefr.a1.en.greet-formally"
    created = apply_create_task(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task={"id": task_id, "outcome": "greet someone formally"},
    )
    task_path = level_dir / "tasks" / "greet-formally.yaml"
    before = task_path.read_bytes()

    core = apply_set_core_lesson(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id=task_id,
        lesson=greeting_core({
            "title": "Hello.",
            "type": "core",
            "concepts": ["hello"],
            "exercises": [
                {
                    "type": "presentation",
                    "presentation_concepts": ["hello"],
                    "text": "Hello.",
                    "annotated_text": "[Hello](concept:hello).",
                    "explanation": "Use this to greet someone.",
                }
            ],
        }),
        auto_annotate=False,
    )

    assert created["ok"] is True
    assert core["ok"] is False
    assert [issue["rule"] for issue in core["validation_errors"]] == ["task-practice-missing"]
    assert task_path.read_bytes() == before


@pytest.mark.parametrize("state", ["clean", "stale", "not_checked"])
def test_refactor_audit_status_uses_reviewed_revision_not_session_timestamp(tmp_path: Path, state: str) -> None:
    level_dir = make_level(tmp_path)
    workspace = CourseWorkspace.from_level(level_dir)
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    session = course_design.task_refactors.load(workspace.course_dir, started["refactor_id"])
    check_id = "task:a1:cefr.a1.en.greet"
    if state != "not_checked":
        mark_audit_checks_clean(workspace, {"task": {check_id}})
    if state == "stale":
        source = level_dir / "tasks" / "greet.yaml"
        source.write_text(source.read_text().replace("outcome: greet someone", "outcome: greet a new neighbor"))
        workspace = CourseWorkspace.from_level(level_dir)
    session = session.model_copy(update={
        "updated_at": "2099-01-01T00:00:00Z",
        "affected_task_ids": ("cefr.a1.en.greet",),
        "affected_check_ids": {"task": (check_id,)},
    })
    records = course_design._refactor_audit_status_records(workspace, session)
    assert [(record["check_id"], record["status"]) for record in records] == [(check_id, state)]
    required = course_design._refactor_required_audits(workspace, session)
    assert required["ready"] is (state == "clean")
    assert required["pending_check_count"] == (0 if state == "clean" else 1)


def test_mcp_task_refactor_begin_is_retry_safe_and_runs_arc_audit(
    tmp_path: Path,
) -> None:
    level_dir = make_level(tmp_path)
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]
    retried = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    assert retried["refactor_id"] == refactor_id
    assert retried["refactor"]["operation_count"] == 0
    assert retried["refactor"]["audit_check_counts"] == {}
    assert retried["status"] == "active"
    empty_status = get_task_refactor_status(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )
    assert empty_status["required_audits"] == {
        "ready": True,
        "pending_check_count": 0,
        "prepare_tool": "prepare_audit_checks",
        "submit_tool": "submit_audit_results",
        "scopes": {},
    }
    mutation = apply_set_task_outcome(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        outcome="greet someone warmly",
        refactor_id=refactor_id,
    )
    workspace = CourseWorkspace.from_level(level_dir)
    session = course_design.task_refactors.load(workspace.course_dir, refactor_id)
    mark_audit_checks_clean(
        workspace,
        audit_changes.task_audit_checks(workspace, session.level, set(session.affected_task_ids)),
    )
    unrelated_task_ids = (
        "cefr.a1.en.ask-and-tell-age",
        "cefr.a1.en.describe-daily-routine",
        "cefr.a1.en.describe-family-briefly",
        "cefr.a1.en.describe-home-or-room",
        "cefr.a1.en.fill-in-personal-form",
        "cefr.a1.en.talk-about-clothes-and-shopping-basics",
        "cefr.a1.en.talk-about-likes-and-dislikes",
    )
    course_check = audit_checks.prepare_audit_check(workspace, audit_checks.course_check_id())
    course_ref = next(item.object_ref for item in course_check.content.objects if item.object == "course")
    audit_checks.submit_audit_result(
        workspace,
        audit_checks.AuditCheckResult(
            check_id=course_check.check_id,
            expected_revision=course_check.revision,
            findings=[
                audit_checks.AuditFindingSubmission(
                    rule_id="course.task_placement",
                    object_ref=course_ref,
                    severity="warn",
                    message="The task is misplaced.",
                    evidence={"task_id": task_id},
                )
                for task_id in unrelated_task_ids
            ],
        ),
    )

    finalized = finalize_task_refactor(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )

    assert mutation["refactor"]["requires_arc_audit"] is True
    assert finalized["ok"] is True
    assert finalized["audits"]["execution"] == "not_run"
    assert finalized["audits"]["task_arc"]["attributable_finding_count"] == 0
    assert finalized["audits"]["task_arc"]["total_finding_count"] == 7
    assert finalized["audits"]["task_arc"]["unrelated_debt_count"] == 7


def test_mcp_task_refactor_keeps_affected_arc_findings_as_blockers(
    tmp_path: Path,
) -> None:
    level_dir = make_level(tmp_path)
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    refactor_id = started["refactor_id"]
    apply_set_task_outcome(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        outcome="greet someone warmly",
        refactor_id=refactor_id,
    )
    workspace = CourseWorkspace.from_level(level_dir)
    session = course_design.task_refactors.load(workspace.course_dir, refactor_id)
    mark_audit_checks_clean(
        workspace,
        audit_changes.task_audit_checks(workspace, session.level, set(session.affected_task_ids)),
    )
    course_check = audit_checks.prepare_audit_check(workspace, audit_checks.course_check_id())
    course_ref = next(item.object_ref for item in course_check.content.objects if item.object == "course")
    audit_checks.submit_audit_result(
        workspace,
        audit_checks.AuditCheckResult(
            check_id=course_check.check_id,
            expected_revision=course_check.revision,
            findings=[
                audit_checks.AuditFindingSubmission(
                    rule_id="course.task_placement",
                    object_ref=course_ref,
                    severity="warn",
                    message="Outcome is still too broad.",
                    evidence={"task_id": "cefr.a1.en.greet"},
                )
            ],
        ),
    )

    finalized = finalize_task_refactor(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        refactor_id=refactor_id,
    )

    assert finalized["ok"] is False
    assert finalized["status"] == "needs_changes"
    assert finalized["audits"]["task_arc"]["attributable_finding_count"] == 1
    assert finalized["audits"]["task_arc"]["unrelated_debt_count"] == 0


@pytest.mark.parametrize("title", ["Hello.", "Hello there."])
def test_mcp_inspected_lessons_round_trip_into_task_creation(tmp_path: Path, title: str) -> None:
    make_level(tmp_path)
    core = inspect_lesson(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
    )["lesson"]
    perform = inspect_lesson(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "perform"},
    )["lesson"]

    assert "null" not in json.dumps([core, perform])
    core["title"] = title
    created = apply_create_task(
        course=COURSE,
        level=LEVEL,
        task={
            "id": "cefr.a1.en.greet-again",
            "outcome": "greet another person",
            "lessons": [core, perform],
        },
        skip_audit=True,
    )

    assert created["ok"] is True
    readback = inspect_task_arc(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet-again")["document"]
    assert readback["lessons"][0]["exercises"][0]["text"] == "Hello."
    assert readback["lessons"][0].get("title") == title
    assert "title" not in readback
    assert readback["lessons"][1]["scenario"]["title"] == "Greet someone"


def test_mcp_task_creation_bounds_repetitive_schema_errors(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    invalid_exercises = [
        {
            "type": "utterance",
            "text": f"Hello {index}.",
            "presentation_concepts": [],
            "setting": "",
            "explanation": "",
            "turns": [],
        }
        for index in range(30)
    ]

    result = apply_create_task(
        course=COURSE,
        level=LEVEL,
        task={
            "id": "cefr.a1.en.invalid-bulk",
            "outcome": "produce invalid material",
            "lessons": [{"title": "Hello.", "type": "core", "concepts": [], "exercises": invalid_exercises}],
        },
        skip_audit=True,
    )

    assert result["ok"] is False
    assert result["error_kind"] == "validation"
    assert "apply_error" not in result
    assert result["validation_error_count"] == 120
    assert result["validation_errors_returned_count"] == 8
    assert result["validation_errors_omitted_count"] == 112
    assert len(result["validation_errors"]) == 8
    assert result["validation_error_groups"] == [
        {
            "type": "extra_forbidden",
            "message": "Extra inputs are not permitted",
            "count": 120,
            "sample_paths": [
                "lessons.0.core.exercises.0.utterance.presentation_concepts",
                "lessons.0.core.exercises.0.utterance.setting",
                "lessons.0.core.exercises.0.utterance.explanation",
            ],
        }
    ]
    assert len(json.dumps(result)) < 5_000
    assert not (level_dir / "tasks" / "invalid-bulk.yaml").exists()


def test_mcp_lists_scheduled_level_concepts_and_compares_explicit_requirements(tmp_path: Path) -> None:
    make_level(tmp_path)

    scheduled = list_level_concepts(course=COURSE, level=LEVEL)

    assert scheduled["concept_count"] == 1
    assert scheduled["target_occurrence_count"] == 1
    assert scheduled["concepts"][0]["concept"] == "hello"
    assert scheduled["concepts"][0]["occurrences"] == [
        {
            "task_id": "cefr.a1.en.greet",
            "task_index": 1,
            "task_outcome": "greet someone",
            "lesson": {
                "task_id": "cefr.a1.en.greet",
                "type": "core",
            },
        }
    ]

    missing = find_missing_concepts(
        course=COURSE,
        level=LEVEL,
        required_concepts=["hello", {"set": "Technology vocabulary", "text": "phone"}],
    )

    assert missing["required_count"] == 2
    assert missing["covered_count"] == 1
    assert missing["missing_count"] == 1
    assert missing["concepts"][0]["concept"] == "phone"


def test_mcp_find_missing_concepts_returns_ambiguous_and_unmatched_selectors(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
    inventory["concept_sets"].extend(
        [
            {
                "name": "Point actions",
                "concepts": [
                    {
                        "kind": "lexical",
                        "id": "point-action",
                        "text": "point",
                        "sense": "indicate a direction",
                        "pos": "verb",
                    }
                ],
            },
            {
                "name": "Point nouns",
                "concepts": [
                    {
                        "kind": "lexical",
                        "id": "point-location",
                        "text": "point",
                        "sense": "a precise location",
                        "pos": "noun",
                    }
                ],
            },
        ]
    )
    write_yaml(inventory_path, yaml.safe_dump(inventory, allow_unicode=True, sort_keys=False))

    result = find_missing_concepts(
        course=COURSE,
        level=LEVEL,
        required_concepts=["hello", "phone", {"text": "point"}, {"text": "missing-word"}],
    )

    assert result["selector_count"] == 4
    assert result["resolved_count"] == result["required_count"] == 2
    assert result["covered_count"] == 1
    assert result["missing_count"] == 1
    assert result["covered_concepts"][0]["concept"] == "hello"
    assert result["missing_concepts"][0]["concept"] == "phone"
    assert result["concepts"] == result["missing_concepts"]
    assert result["unresolved_count"] == 2
    assert result["ambiguous_count"] == 1
    assert result["no_match_count"] == 1
    ambiguous, unmatched = result["unresolved"]
    assert ambiguous["index"] == 2
    assert ambiguous["selector"] == {"text": "point"}
    assert ambiguous["reason"] == "ambiguous"
    assert {
        (candidate["concept_pos"], candidate["concept_sense"], tuple(candidate["concept_sets"])) for candidate in ambiguous["candidates"]
    } == {
        ("noun", "a precise location", ("Point nouns",)),
        ("verb", "indicate a direction", ("Point actions",)),
    }
    assert unmatched == {
        "index": 3,
        "selector": {"text": "missing-word"},
        "reason": "no_match",
        "candidates": [],
    }


def test_mcp_audit_summary_has_counts_while_audit_checks_are_paginated(tmp_path: Path) -> None:
    make_level(tmp_path)

    summary = get_audit_summary(course=COURSE, level=LEVEL)
    findings = list_audit_findings(course=COURSE, level=LEVEL)
    first_page = list_audit_checks(course=COURSE, level=LEVEL, status="needs_review", limit=1)

    assert summary["audit_checks"]["needs_review_count"] > 0
    assert findings["count"] == 0
    assert "checks" not in summary["audit_checks"]
    assert first_page["count"] > 1
    assert first_page["returned"] == 1
    assert len(first_page["checks"]) == 1
    assert first_page["has_more"] is True
    assert first_page["checks"][0]["status"] in {"not_checked", "stale"}

    second_page = list_audit_checks(course=COURSE, level=LEVEL, status="needs_review", limit=1, offset=1)

    assert second_page["checks"][0]["check_id"] != first_page["checks"][0]["check_id"]


def test_mcp_task_audit_discovery_and_preparation_are_bounded(tmp_path: Path) -> None:
    make_level(tmp_path)
    task_id = "cefr.a1.en.greet"

    health = get_task_health(course=COURSE, level=LEVEL, task_id=task_id)
    related = health["audit"]["related_check_ids"]
    related_ids = {check_id for check_ids in related.values() for check_id in check_ids}
    listed = list_audit_checks(course=COURSE, level=LEVEL, task_id=task_id)

    assert set(related) == {"task", "skill", "concept_set"}
    assert {record["check_id"] for record in listed["checks"]} == related_ids
    assert listed["count"] == len(related_ids)
    assert health["audit"]["needs_review_count"] == len(related_ids)

    task_checks = course_design.prepare_audit_checks(course=COURSE, level=LEVEL, task_id=task_id, scope="task")
    assert task_checks["count"] == 1
    assert {item["object"] for item in task_checks["checks"][0]["content"]["objects"]} == {
        "task_material",
        "task",
        "lesson",
        "exercise",
    }


def test_mcp_explicit_check_id_prepares_a_clean_related_check(tmp_path: Path) -> None:
    make_level(tmp_path)
    task_id = "cefr.a1.en.greet"
    prepared = course_design.prepare_audit_checks(
        course=COURSE,
        level=LEVEL,
        scope="task",
        check_ids=[audit_checks.task_check_id(LEVEL, task_id)],
    )
    course_design.submit_audit_results(
        course=COURSE,
        level=LEVEL,
        results=[
            audit_checks.AuditCheckResult(
                check_id=prepared["checks"][0]["check_id"],
                expected_revision=prepared["checks"][0]["revision"],
            )
        ],
    )

    health = get_task_health(course=COURSE, level=LEVEL, task_id=task_id)
    check_id = health["audit"]["related_check_ids"]["task"][0]
    assert health["audit_status"] == "not_checked"
    assert health["audit"]["needs_review_count"] > 0

    reopened = course_design.prepare_audit_checks(
        course=COURSE,
        level=LEVEL,
        scope="task",
        check_ids=[check_id],
    )
    assert reopened["count"] == reopened["returned"] == 1
    assert reopened["checks"][0]["check_id"] == check_id
    assert reopened["checks"][0]["status"] == "clean"


def test_mcp_audit_submission_is_compact_and_keeps_finding_details(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    course = CourseWorkspace.from_level(level_dir)
    skill_ids = audit_checks.check_ids_for_scope(course, "skill")
    prepared = [audit_checks.prepare_audit_check(course, check_id) for check_id in skill_ids]

    clean = course_design.submit_audit_results(
        course=COURSE,
        level=LEVEL,
        results=[audit_checks.AuditCheckResult(check_id=check.check_id, expected_revision=check.revision) for check in prepared],
    )

    assert clean.model_dump(mode="json", exclude_none=True) == {
        "ok": True,
        "course": COURSE,
        "track": TRACK,
        "level": LEVEL,
        "submitted_count": 2,
        "clean_count": 2,
        "finding_check_count": 0,
        "finding_count": 0,
        "counts_by_scope": {
            "skill": {"submitted": 2, "clean": 2, "with_findings": 0, "findings": 0},
        },
    }

    finding_check = prepared[0]
    skill_ref = next(item.object_ref for item in finding_check.content.objects if item.object == "skill")
    finding = course_design.submit_audit_results(
        course=COURSE,
        level=LEVEL,
        results=[
            audit_checks.AuditCheckResult(
                check_id=finding_check.check_id,
                expected_revision=finding_check.revision,
                findings=[
                    audit_checks.AuditFindingSubmission(
                        rule_id="skill.name",
                        object_ref=skill_ref,
                        severity="warn",
                        message="The Skill name is vague.",
                    )
                ],
            )
        ],
    )

    assert finding["submitted_count"] == 1
    assert finding["clean_count"] == 0
    assert finding["finding_check_count"] == finding["finding_count"] == 1
    assert [item.model_dump(mode="json") for item in (finding.results or [])] == [
        {
            "check_id": finding_check.check_id,
            "status": "findings",
            "finding_count": 1,
            "revision": finding_check.revision,
        }
    ]

    full = course_design.submit_audit_results(
        course=COURSE,
        level=LEVEL,
        include_results=True,
        results=[
            audit_checks.AuditCheckResult(
                check_id=prepared[1].check_id,
                expected_revision=prepared[1].revision,
            )
        ],
    )
    assert full["results"][0]["status"] == "clean"


def test_mcp_course_wide_audit_selectors_resolve_multi_level_courses(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    write_yaml(level_dir.parent / "a2" / "tasks.yaml", "tasks: []\n")
    write_yaml(
        level_dir.parent / "a2" / "level.yaml",
        "exit_criteria:\n  can_do:\n    - greet people in routine situations\n",
    )

    course_check = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level="course",
        scope="course",
        only_needing_review=False,
        limit=100,
    )
    first_level = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level="all",
        scope="level",
        only_needing_review=False,
        limit=100,
    )
    second_level = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level="all",
        scope="level",
        only_needing_review=False,
        limit=100,
        offset=1,
    )

    assert course_check["count"] == course_check["returned"] == course_check["limit"] == 1
    assert course_check["level"] == "course"
    assert course_check["checks"][0]["check_id"] == "course"
    assert first_level["count"] == 2
    assert first_level["level"] == "all"
    assert first_level["returned"] == first_level["limit"] == 1
    assert first_level["has_more"] is True
    assert {first_level["checks"][0]["check_id"], second_level["checks"][0]["check_id"]} == {
        "level:a1",
        "level:a2",
    }


def test_mcp_course_audit_uses_a_compact_progression_projection(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    original = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text(encoding="utf-8"))
    task_ids: list[str] = []
    for index in range(1, 21):
        task_id = f"cefr.a1.en.task-{index:02d}"
        task_ids.append(task_id)
        document = json.loads(json.dumps(original))
        document["task"] = task_id
        document["outcome"] = f"complete communicative outcome {index}"
        if index == 1:
            document["lessons"].append({
                "type": "writing", "name": "reply", "title": "Reply", "estimated_minutes": 3,
                "prompt": "Write a welcome message.",
                "support_blocks": [{"id": "greeting", "annotated_text": "[Hello](concept:hello)!"}],
            })
        if index == 2:
            document["lessons"][0]["concepts"] = ["phone"]
        (level_dir / "tasks" / f"task-{index:02d}.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False),
            encoding="utf-8",
        )
    (level_dir / "tasks.yaml").write_text(yaml.safe_dump({"tasks": task_ids}, sort_keys=False), encoding="utf-8")

    payload = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level="course",
        scope="course",
        only_needing_review=False,
    )

    assert payload["count"] == payload["returned"] == 1
    content = payload.checks[0].content.model_dump(mode="json", exclude_none=True)
    serialized = json.dumps(content)
    assert len(serialized) < 30_000
    assert all(forbidden not in serialized for forbidden in ('"scenario"', '"turns"', '"exercises"'))
    assert [item["object"] for item in content["objects"]] == ["course"]
    ids_by_text = {target["text"]: target["id"] for target in content["context"]["targets"]}
    hello_id = ids_by_text["hello"]
    phone_id = ids_by_text["phone"]
    assert len(content["context"]["tasks"]) == 20
    assert content["context"]["tasks"][0]["new_target_ids"] == [hello_id]
    assert content["context"]["tasks"][0]["practice_mentions"]["writing_support"] == [hello_id]
    assert content["context"]["tasks"][1]["new_target_ids"] == [phone_id]
    assert {target["id"] for target in content["context"]["targets"]} == {
        hello_id,
        phone_id,
    }


def test_mcp_level_audit_uses_a_compact_normalized_sequence_projection(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    original = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text(encoding="utf-8"))
    task_ids: list[str] = []
    for index in range(1, 31):
        task_id = f"cefr.a1.en.task-{index:02d}"
        task_ids.append(task_id)
        document = json.loads(json.dumps(original))
        document["task"] = task_id
        document["outcome"] = f"complete communicative outcome {index}"
        document["register"] = "neutral"
        if index % 2 == 0:
            document["lessons"][0]["concepts"] = ["phone"]
        (level_dir / "tasks" / f"task-{index:02d}.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False),
            encoding="utf-8",
        )
    (level_dir / "tasks.yaml").write_text(yaml.safe_dump({"tasks": task_ids}, sort_keys=False), encoding="utf-8")

    payload = course_design.prepare_audit_checks(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        scope="level",
        only_needing_review=False,
    )

    assert payload["count"] == payload["returned"] == 1
    content = payload.checks[0].content.model_dump(mode="json", exclude_none=True)
    serialized = json.dumps(content)
    # Bound the normalized projection separately from the actual lesson text.
    projection = json.loads(serialized)
    for task in projection["objects"][0]["value"]["tasks"]:
        practice, = task.pop("practice")
        assert practice["type"] == "perform"
        assert "Partner (classmate): Hello." in practice["evidence"]
        assert "concept:hello" not in practice["evidence"]
    assert len(json.dumps(projection)) < 20_000
    assert all(forbidden not in serialized for forbidden in ('"lessons"', '"scenario"', '"exercises"', '"task_ids"'))
    assert [item["object"] for item in content["objects"]] == ["task_sequence"]
    sequence = content["objects"][0]["value"]
    assert sequence["level"] == "a1"
    assert len(sequence["tasks"]) == 30
    assert [task["position"] for task in sequence["tasks"]] == list(range(1, 31))
    assert all(
        {
            "task",
            "position",
            "outcome",
            "level_outcome_refs",
            "integrative_modalities",
            "register",
            "target_ids",
            "target_count",
            "new_target_ids",
            "new_target_count",
            "concept_set_ids",
            "prerequisite_task_ids",
            "unmet_prerequisite_concept_set_ids",
            "unmet_prerequisite_target_ids",
            "practice",
        }
        == set(task)
        for task in sequence["tasks"]
    )
    assert "level_criteria" in content["context"]
    assert "exit_criteria" not in content["context"]
    assert {target["text"] for target in content["context"]["targets"]} == {"hello", "phone"}
    assert all(isinstance(target_id, int) for task in sequence["tasks"] for target_id in task["target_ids"])
    assert serialized.count('"skill": {') == 1
    assert all("key" not in target.get("skill", {}) for target in content["context"]["targets"])
    assert all(set(target) <= {"id", "text", "sense", "skill"} for target in content["context"]["targets"])
    assert [target["id"] for target in content["context"]["targets"]] == [1, 2]
    assert [concept_set["id"] for concept_set in content["context"]["concept_sets"]] == [1, 2]


def test_audit_preserves_sense_requirements_in_each_projection(tmp_path: Path) -> None:
    path = make_level(tmp_path).parent / "concepts.yaml"
    inventory = yaml.safe_load(path.read_text())
    evidence = {
        "practice": ["verb"],
        "examples": {"matches": ["Bring water."], "near_misses": ["Sit."]},
        "explicit_annotation_required": True,
    }
    inventory["concept_sets"][0]["concepts"].append({
        "id": "verb-object", "kind": "skill", "text": "Transitive use",
        "pattern": "verb -[obj]-> object", "verb": "<VERB>", "object": "<NOUN>", **evidence,
    })
    path.write_text(yaml.safe_dump(inventory, sort_keys=False))

    @build_session
    def projections():
        for scope in ("skill", "concept"):
            page = course_design.prepare_audit_checks(course=COURSE, level="all", track=TRACK, scope=scope)
            concept = next(
                obj.value for check in page.checks for obj in check.content.objects
                if getattr(obj.value, "authoring_id", None) == "verb-object"
            )
            assert concept.model_dump(mode="json", include=set(evidence)) == evidence

    projections()


def test_mcp_audit_preparation_uses_scope_aware_page_sizes(tmp_path: Path) -> None:
    make_level(tmp_path)

    skills = course_design.prepare_audit_checks(
        course=COURSE,
        level=LEVEL,
        scope="skill",
        only_needing_review=False,
        limit=100,
    )
    materials = course_design.prepare_audit_checks(
        course=COURSE,
        level=LEVEL,
        scope="task",
        only_needing_review=False,
    )

    assert skills["limit"] == 20
    assert skills["returned"] == skills["count"]
    assert materials["limit"] == 5
    assert materials["returned"] == materials["count"] == 1


@pytest.fixture
def action_complement(tmp_path: Path) -> dict:
    level = make_level(tmp_path)
    inventory_path = level.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    pattern = {"any_of": ["verb -[obj]-> object", "verb -[xcomp]-> object"]}
    roles = {"verb": "<VERB>", "object": "<NOUN|VERB>"}
    example = {
        "id": "verb-and-complement", "kind": "skill", "text": "Action Complement",
        "pattern": pattern, **roles,
        "practice": ["object"],
        "examples": {"matches": ["I read books.", "I want to read."], "near_misses": ["I sleep."]},
    }
    inventory["concept_sets"][0]["concepts"].append(example)
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    return example


def test_mcp_concept_audit_includes_dependency_evidence(action_complement: dict) -> None:
    prepared = course_design.prepare_audit_checks(course=COURSE, level="all", track=TRACK, scope="concept")
    audited = next(check.content.objects[0].value for check in prepared.checks
                   if check.content.objects[0].value.authoring_id == "verb-and-complement")
    evidence = audited.model_dump(mode="json", exclude_none=True)

    assert evidence["pattern"] == action_complement["pattern"]
    assert evidence["roles"] == {"verb": "<VERB>", "object": "<NOUN|VERB>"}


def test_mcp_batch_preparation_deduplicates_rules_and_empty_context(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
    inventory["concept_sets"].append(
        {
            "name": "Extra words",
            "kind": "lexical",
            "concepts": [
                {"id": f"word-{index}", "text": f"word-{index}", "sense": f"word sense {index}"}
                for index in range(1, 5)
            ],
        }
    )
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False), encoding="utf-8")

    payload = course_design.prepare_audit_checks(
        course=COURSE,
        level="all",
        track=TRACK,
        scope="concept",
    )

    assert payload["count"] == payload["returned"] >= 5
    assert list(payload["rulesets"]) == ["concept"]
    assert payload["evaluation"]
    for check in payload["checks"]:
        assert check["ruleset"] == "concept"
        assert "rules" not in check
        assert "evaluation" not in check
        assert "context" not in check["content"]
    serialized = payload.model_dump_json(exclude_none=True)
    assert serialized.count('"concept.sense"') == 1
    assert serialized.count(json.dumps(payload.evaluation[0])) == 1


def test_mcp_audit_summary_bounds_groups_and_omits_check_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    findings = [
        {
            "check_id": f"task:a1:cefr.a1.en.synthetic-{index:03d}",
            "rule_id": "course.task.outcome",
            "object_ref": f"task:a1:cefr.a1.en.synthetic-{index:03d}",
            "severity": "warn",
            "message": f"Finding {index}",
        }
        for index in range(12)
    ]
    records = [
        {
            "scope": "task",
            "status": "not_checked",
            "check_id": f"task:a1:cefr.a1.en.synthetic-{index:03d}",
        }
        for index in range(95)
    ]
    monkeypatch.setattr(course_design.audit_checks, "load_findings", lambda *_args, **_kwargs: findings)
    monkeypatch.setattr(course_design.audit_checks, "check_records", lambda *_args, **_kwargs: records)

    payload = get_audit_summary(course=COURSE, level=LEVEL, group_limit=3)
    serialized = json.dumps(payload)
    subjects = payload["audit_findings"]["by_subject"]

    assert payload["audit_checks"]["count"] == 95
    assert payload["audit_checks"]["needs_review_count"] == 95
    assert subjects["group_count"] == 12
    assert subjects["returned_count"] == 3
    assert subjects["omitted_count"] == 9
    assert len(subjects["groups"]) == 3
    assert "check_id" not in json.dumps(payload["audit_checks"])
    assert "synthetic-094" not in serialized


def test_mcp_list_audit_findings_distinguishes_clean_checks(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["concepts"].append("ask-phone-number")
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    course = CourseWorkspace.from_level(level_dir)
    skill_ids = audit_checks.check_ids_for_scope(course, "skill", levels=("a1",))
    greetings = next(check_id for check_id in skill_ids if "greetings" in check_id)
    contact = next(check_id for check_id in skill_ids if "contact" in check_id)
    prepared = audit_checks.prepare_audit_check(course, greetings)
    audit_checks.submit_audit_result(
        course,
        audit_checks.AuditCheckResult(check_id=greetings, expected_revision=prepared.revision),
    )
    remaining = list_audit_checks(course=COURSE, level=LEVEL, rule="skill", status="needs_review")
    assert [check["check_id"] for check in remaining["checks"]] == [contact]

    prepared = audit_checks.prepare_audit_check(course, contact)
    skill_ref = next(item.object_ref for item in prepared.content.objects if item.object == "skill")
    audit_checks.submit_audit_result(
        course,
        audit_checks.AuditCheckResult(
            check_id=contact,
            expected_revision=prepared.revision,
            findings=[
                audit_checks.AuditFindingSubmission(
                    rule_id="skill.name",
                    object_ref=skill_ref,
                    severity="warn",
                    message="Vague skill name.",
                )
            ],
        ),
    )

    payload = list_audit_findings(course=COURSE, level=LEVEL, rule="skill.name")

    assert payload["count"] == 1
    assert payload["findings"][0]["stale"] is False
    assert payload["findings"][0]["finding_id"].startswith("af_")
    assert get_audit_summary(course=COURSE, level=LEVEL, rule="skill")["audit_checks"]["needs_review_count"] == 0

    finding_id = payload["findings"][0]["finding_id"]
    override = apply_audit_override(
        course=COURSE,
        level=LEVEL,
        rule="skill.name",
        finding_id=finding_id,
        note="Accepted because this label matches the course convention.",
    )
    assert override["ok"] is True
    assert override["override"]["note"] == "Accepted because this label matches the course convention."
    assert list_audit_findings(course=COURSE, level=LEVEL, rule="skill.name")["count"] == 0
    overridden = list_audit_findings(
        course=COURSE,
        level=LEVEL,
        rule="skill.name",
        include_overridden=True,
    )
    assert overridden["count"] == 1
    assert overridden["findings"][0]["overridden"] is True
    cleared = clear_audit_override(course=COURSE, level=LEVEL, finding_id=finding_id)
    assert cleared["removed"] == 1
    assert list_audit_findings(course=COURSE, level=LEVEL, rule="skill.name")["count"] == 1


def test_mcp_list_audit_findings_caps_large_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level_dir = make_level(tmp_path)
    check_id = audit_checks.check_ids_for_scope(CourseWorkspace.from_level(level_dir), "skill", levels=(LEVEL,))[0]
    monkeypatch.setattr(
        course_design.audit_checks,
        "load_findings",
        lambda *_args, **_kwargs: [
            {
                "check_id": check_id,
                "rule_id": "skill.name",
                "object_ref": "skill:greetings",
                "severity": "warn",
                "message": f"Finding {index}",
            }
            for index in range(30)
        ],
    )

    payload = list_audit_findings(course=COURSE, level=LEVEL, rule="skill.name", limit=100)

    assert payload["count"] == 30
    assert payload["limit"] == 25
    assert payload["returned"] == 25
    assert payload["has_more"] is True


def test_mcp_audit_scope_and_selected_result_clearing_are_explicit(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    course = CourseWorkspace.from_level(level_dir)

    assert _audit_scope(course, "a1", "course") == (None, "course")
    assert _audit_scope(course, "a1", "all") == (None, "course")
    assert _audit_scope(course, "a1", "focus") == (("a1",), "focus")
    # "level" targets the focus level but is reported back honestly, not relabelled "focus".
    assert _audit_scope(course, "a1", "level") == (("a1",), "level")
    prepared = audit_checks.prepare_audit_check(course, audit_checks.course_check_id())
    audit_checks.submit_audit_result(
        course,
        audit_checks.AuditCheckResult(check_id=prepared.check_id, expected_revision=prepared.revision),
    )
    cleared_wire = _structured_tool(clear_audit_results)(
        course=COURSE,
        level=LEVEL,
        results=[audit_checks.AuditResultRevision(check_id=prepared.check_id, expected_revision=prepared.revision)],
    )
    assert cleared_wire.structuredContent is not None
    cleared = cleared_wire.structuredContent

    assert cleared["ok"] is True
    assert cleared["cleared_result_count"] == 1
    assert cleared["cleared_finding_count"] == 0
    assert cleared["cleared_override_count"] == 0
    assert list_audit_findings(course=COURSE, level=LEVEL)["count"] == 0


def test_mcp_course_health_groups_and_targeted_details(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level_dir = make_valid_level(tmp_path)
    workspace = CourseWorkspace.from_level(level_dir)
    concept_id = next(check_id for check_id in audit_checks.check_ids_for_scope(workspace, "concept") if "hello" in check_id)
    prepared = audit_checks.prepare_audit_check(workspace, concept_id)
    concept_ref = next(item.object_ref for item in prepared.content.objects if item.object == "concept")
    audit_checks.submit_audit_result(
        workspace,
        audit_checks.AuditCheckResult(
            check_id=concept_id,
            expected_revision=prepared.revision,
            findings=[
                audit_checks.AuditFindingSubmission(
                    rule_id="concept.sense",
                    object_ref=concept_ref,
                    severity="warn",
                    message="Vague greeting sense.",
                )
            ],
        ),
    )

    payload = check_course_health(course=COURSE, level=LEVEL)
    readiness_groups = list_validation_groups(
        course=COURSE,
        level=LEVEL,
        rule="course.inventory_target_missing",
    )
    readiness_group = readiness_groups["groups"][0]
    readiness_detail = inspect_validation_group(
        course=COURSE,
        level=LEVEL,
        group_id=readiness_group["group_id"],
    )

    assert payload["course"] == COURSE
    assert payload["level"] == LEVEL
    assert "issues" not in payload
    assert "offset" not in payload
    assert "rule_counts" not in payload
    assert "priority_counts" not in payload
    assert "top_issue_groups" not in payload
    assert payload["validation_status"] == "warn"
    assert payload["validation_summary"]["ERROR"] == 0
    assert payload["validation_summary"]["WARN"] > 0
    assert payload["validation_group_count"] == 1
    assert payload["audit_status"] == "has_findings"
    assert {
        "ok",
        "status",
        "publication_ready",
        "publication_readiness_status",
        "completion_status",
        "done",
        "blockers",
    }.isdisjoint(payload)
    assert readiness_group["rule"] == "course.inventory_target_missing"
    assert readiness_detail["issues"][0]["details"]["authority"] == "publication_readiness"
    assert payload["detail_tools"]["group_detail"] == "inspect_validation_group"
    assert payload["audit_debt"]["count"] > 0
    assert "units" not in payload["audit_debt"]
    assert payload["audit_finding_count"] == 1


@pytest.mark.parametrize("inventory_scope", ["concept", "skill", "concept_set"])
def test_focused_health_excludes_other_level_inventory_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inventory_scope: str
) -> None:
    workspace = CourseWorkspace.from_level(make_level(tmp_path))
    selected_id = f"{inventory_scope}:earlier-target-reused-here"
    other_id = f"{inventory_scope}:later-only-target"
    records = [
        {"check_id": check_id, "rule_id": "skill.concepts", "message": check_id, "revision": "current"}
        for check_id in (selected_id, other_id, "course", "skill_cluster:all")
    ]
    issues = [audit_checks._finding_to_issue(record, stale_reason=None) for record in records]
    monkeypatch.setattr(audit_checks, "inventory_review_selection", lambda *_args: {selected_id: []})
    monkeypatch.setattr(audit_checks, "load_issues", lambda *_args, **_kwargs: issues)

    result = course_design._audit_finding_issues(workspace, level_name="a1")

    assert [issue.details["check_id"] for issue in result] == [selected_id, "course", "skill_cluster:all"]


def test_mcp_course_health_stays_bounded_with_many_audit_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    records = [
        {
            "scope": "task",
            "status": "not_checked",
            "check_id": f"task:a1:cefr.a1.en.synthetic-{index:03d}",
        }
        for index in range(95)
    ]
    monkeypatch.setattr(course_design, "_checks_needing_audit_records", lambda *_args, **_kwargs: records)

    payload = check_course_health(course=COURSE, level=LEVEL)
    serialized = json.dumps(payload)

    assert payload["audit_debt"]["count"] == 95
    assert payload["audit_status"] == "not_checked"
    assert "units" not in payload["audit_debt"]
    assert "synthetic-000" not in serialized
    assert len(serialized) < 2500


def test_mcp_course_health_runs_static_validation_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    original_issues = CourseWorkspace.issues
    calls: list[bool] = []

    def counted_issues(self, *args, **kwargs):
        calls.append(bool(kwargs.get("include_persisted_audits", False)))
        return original_issues(self, *args, **kwargs)

    monkeypatch.setattr(CourseWorkspace, "issues", counted_issues)

    check_course_health(course=COURSE, level=LEVEL)

    assert calls == [False]


def test_task_scope_completion_batches_audit_status_and_scopes_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_level(tmp_path)
    workspace, resolved = course_design._resolve_focus(COURSE, LEVEL)
    sources = list(course_design._task_sources(resolved))
    task_check_id = audit_checks.task_check_id(LEVEL, sources[0].task_id)
    status_calls: list[dict] = []
    finding_calls: list[dict] = []

    def fake_check_records(_workspace, **kwargs):
        status_calls.append(kwargs)
        return [{"scope": "task", "check_id": task_check_id, "status": "clean"}]

    def fake_load_issues(*_args, **kwargs):
        finding_calls.append(kwargs)
        return []

    monkeypatch.setattr(audit_checks, "check_records", fake_check_records)
    monkeypatch.setattr(audit_checks, "load_issues", fake_load_issues)

    statuses = course_design._task_scope_audit_status_records(workspace, sources)
    findings = course_design._task_scope_audit_finding_issues(workspace, sources)

    assert len(status_calls) == 1
    assert [status["scope"] for status in statuses] == ["task"]
    assert findings == []
    assert finding_calls[0]["include_overridden"] is False
    assert task_check_id in finding_calls[0]["check_ids"]
    assert audit_checks.level_check_id(LEVEL) in finding_calls[0]["check_ids"]
    assert audit_checks.course_check_id() in finding_calls[0]["check_ids"]


def test_task_authoring_context_uses_canonical_validation_and_defaults_to_summary(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory_document = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
    for index in range(2, 9):
        inventory_document["concept_sets"].append(
            {
                "name": f"Owning skill {index}",
                "skill": {"type": "construction"},
                "concepts": [{"kind": "skill", "id": f"item-{index}", "text": f"item {index}"}],
            }
        )
    inventory_path.write_text(yaml.safe_dump(inventory_document, sort_keys=False), encoding="utf-8")

    task_path = level_dir / "tasks" / "greet.yaml"
    task_document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    task_document["lessons"][0]["concepts"] = [
        "hello",
        *[f"item-{index}" for index in range(2, 9)],
    ]
    task_path.write_text(yaml.safe_dump(task_document, sort_keys=False), encoding="utf-8")

    groups = list_validation_groups(
        course=COURSE,
        level=LEVEL,
        rule="task-concept-load",
    )
    group = groups["groups"][0]
    detail = inspect_validation_group(
        course=COURSE,
        level=LEVEL,
        group_id=group["group_id"],
        subject="cefr.a1.en.greet",
    )
    context = get_task_authoring_context(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet")
    health = get_task_health(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet")
    detailed_context = get_task_authoring_context(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        include_document=True,
        include_lesson_readiness=True,
        include_design=True,
        include_validation_issues=True,
        include_audit_details=True,
    )

    assert group["rule"] == "task-concept-load"
    assert detail["count"] == 1
    assert detail["issues"][0]["details"]["task_id"] == "cefr.a1.en.greet"
    assert context["validation_status"] == "fail"
    assert context["validation"]["pipeline"] == "course_workspace_static_validation"
    assert context["validation"]["rule_counts"]["task-concept-load"] == 1
    assert context["validation"]["issue_details_omitted_count"] == context["validation"]["issue_count"]
    assert health["validation_status"] == context["validation_status"]
    assert health["static_validation"]["rule_counts"]["task-concept-load"] == 1
    assert "document" not in context["task"]
    assert "lesson_readiness" not in context
    assert "design" not in context
    assert "issues" not in context["validation"]
    assert "statuses" not in context["audit"]
    assert "findings" not in context["audit"]
    assert context["audit_status"] in {"not_checked", "stale", "has_findings", "clean"}
    assert len(json.dumps(context)) < 5000
    assert detailed_context["task"]["document"]["lessons"]
    assert detailed_context["lesson_readiness"]
    assert detailed_context["design"]
    assert any(issue["rule"] == "task-concept-load" for issue in detailed_context["validation"]["issues"])
    assert "statuses" in detailed_context["audit"]
    assert "findings" in detailed_context["audit"]


def test_mcp_replace_task_lessons_rewrites_scenarios(tmp_path: Path) -> None:
    make_valid_level(tmp_path)

    payload = apply_replace_task_lessons(
        course=COURSE,
        level=LEVEL,
        task_id="greet",
        lessons=[
            greeting_core({
                "title": "Hello.",
                "type": "core",
                "concepts": ["hello"],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                        "explanation": "Use this to greet someone.",
                    },
                    greeting_utterance(),
                ],
            }),
            {
                "type": "perform",
                "scenario": {
                    "title": "Say hello",
                    "setting": "A classmate greets you.",
                    "turns": [
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                    ],
                },
            },
        ],
        skip_audit=True,
    )
    context = get_task_authoring_context(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", include_document=True)

    assert payload["ok"] is True
    assert payload["summary"] == "edit_task: 'cefr.a1.en.greet'"
    assert payload["changed_count"] == 1
    assert payload["audit_status"] == "stale"
    assert payload["audit"]["reason"] == "skip_audit=true"
    assert {"completion_status", "done", "done_blockers"}.isdisjoint(payload)
    assert context["material_summary"]["scenario_count"] == 1
    assert context["task"]["document"]["lessons"][1]["scenario"]["title"] == "Say hello"


def test_mcp_replace_task_lessons_auto_annotates_missing_fields(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)

    payload = apply_replace_task_lessons(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lessons=[
            greeting_core({
                "title": "Hello.",
                "type": "core",
                "concepts": ["hello"],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                        "explanation": "Use this to greet someone.",
                    },
                    greeting_utterance(),
                ],
            }),
            {
                "type": "perform",
                "scenario": {
                    "title": "Say hello",
                    "setting": "A classmate greets you.",
                    "turns": [
                        {"role": "classmate", "text": "Hello."},
                        {"role": "learner", "expect": "Hello."},
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                    ],
                },
            },
        ],
        skip_audit=True,
    )
    context = get_task_authoring_context(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", include_document=True)

    assert payload["ok"] is True
    assert payload["annotation_status"] == "filled"
    assert payload["annotation_report"]["filled_count"] == 2
    scenario = context["task"]["document"]["lessons"][1]["scenario"]
    hello_ref = concept_ref(level_dir, "hello")
    assert scenario["turns"][0]["annotated_text"] == f"[Hello]({hello_ref})."
    assert scenario["turns"][1]["expect_annotated_text"] == f"[Hello]({hello_ref})."


def test_task_material_annotation_fills_unambiguous_exact_matches(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)

    payload = {
        "task": "cefr.a1.en.greet",
        "outcome": "greet someone",
        "lessons": [
            {
                "title": "Hello.",
                "type": "core",
                "concepts": [{"ref": "hello"}],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "explanation": "Use this to greet someone.",
                    }
                ],
            }
        ],
    }
    updated, report = task_material_annotation.annotate_missing_task_material_fields(
        course_design.LevelView(level_dir).context(),
        payload,
    )

    assert updated is not payload
    assert "annotated_text" not in payload["lessons"][0]["exercises"][0]
    assert report["mode"] == "template_candidates"
    assert report["filled_count"] == 1
    assert report["skipped_count"] == 0
    assert report["error_count"] == 0
    hello_ref = concept_ref(level_dir, "hello")
    assert updated["lessons"][0]["exercises"][0]["annotated_text"] == f"[Hello]({hello_ref})."


def test_task_material_annotation_does_not_match_chinese_concept_inside_another_word() -> None:
    catalog = {
        "concept:bank": {"concept": "银行"},
        "concept:go": {"concept": "行"},
        "concept:drink": {"concept": "喝"},
        "concept:tea": {"concept": "茶"},
    }

    bank_text, _ = task_material_annotation._annotate_exact_matches(
        "我在银行工作。",
        frozenset({"concept:go"}),
        catalog,
        language="zh-cn",
    )
    drink_tea_text, _ = task_material_annotation._annotate_exact_matches(
        "我想喝茶。",
        frozenset({"concept:drink", "concept:tea"}),
        catalog,
        language="zh-cn",
    )

    assert bank_text == "我在银行工作。"
    assert drink_tea_text == "我想[喝](concept:drink)[茶](concept:tea)。"


def test_mcp_replace_task_lessons_rejects_unclosed_plain_text_before_save(tmp_path: Path) -> None:
    make_valid_level(tmp_path)

    payload = apply_replace_task_lessons(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lessons=[
            greeting_core({
                "title": "Hello.",
                "type": "core",
                "concepts": ["hello"],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                        "explanation": "Use this to greet someone.",
                    },
                    greeting_utterance(),
                ],
            }),
            {
                "type": "perform",
                "scenario": {
                    "title": "Say hello",
                    "setting": "A classmate greets you.",
                    "turns": [
                        {"role": "classmate", "text": "Hello."},
                        {"role": "learner", "expect": "Hello."},
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                    ],
                },
            },
        ],
        auto_annotate=False,
        skip_audit=True,
    )
    context = get_task_authoring_context(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", include_document=True)

    assert payload["ok"] is False
    assert payload["validation_status"] == "fail"
    assert payload["audit_status"] == "not_checked"
    assert {error["rule"] for error in payload["validation_errors"]} == {
        "task-sentence-unannotated", "task-text-unannotated-span",
    }
    assert context["material_summary"]["scenario_count"] == 1


def test_mcp_replace_task_lessons_auto_audit_includes_exercise_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_valid_level(tmp_path)
    calls: dict[str, object] = {}

    def fake_run_auto_audit(course, checks, *, skip_audit):
        calls["checks"] = checks
        calls["skip_audit"] = skip_audit
        return course_design.audit_changes.AuditRunResult(
            ran=tuple(f"{scope}:{key}" for scope, keys in sorted(checks.items()) for key in sorted(keys)),
        )

    monkeypatch.setattr(course_design, "_run_auto_audit", fake_run_auto_audit)

    payload = apply_replace_task_lessons(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lessons=[
            greeting_core({
                "title": "Hello.",
                "type": "core",
                "concepts": ["hello"],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                        "explanation": "Use this to greet someone.",
                    },
                    greeting_utterance(),
                ],
            }),
            {
                "type": "perform",
                "scenario": {
                    "title": "Greet someone",
                    "turns": [
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "classmate",
                            "text": "Hello.",
                            "annotated_text": "[Hello](concept:hello).",
                        },
                        {
                            "role": "learner",
                            "expect": "Hello.",
                            "expect_annotated_text": "[Hello](concept:hello).",
                        },
                    ],
                },
            },
        ],
    )

    assert payload["ok"] is True
    assert calls["skip_audit"] is False
    checks = calls["checks"]
    assert isinstance(checks, dict)
    assert set(checks) == {"course", "level", "task"}
    assert checks["course"] == {"course"}
    assert checks["level"] == {"level:a1"}
    assert checks["task"] == {"task:a1:cefr.a1.en.greet"}
    assert payload["audit"]["ran"] == [
        f"{scope}:{check_id}" for scope, check_ids in sorted(checks.items()) for check_id in sorted(check_ids)
    ]


def test_mcp_lesson_tools_replace_only_the_addressed_lesson(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    # This mutation test needs a source fixture valid under complete-span closure.
    document = yaml.safe_load(task_path.read_text())
    document["lessons"][0]["exercises"] = [
        exercise for exercise in document["lessons"][0]["exercises"]
        if exercise.get("id") != "ex_greeting"
    ]
    for exercise in document["lessons"][0]["exercises"]:
        for field in ("text", "annotated_text"):
            if exercise.get(field):
                exercise[field] = exercise[field].replace(" there", "").replace("Good ", "")
    task_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    original = _task_document("cefr.a1.en.greet")["lessons"]

    perform = apply_set_perform_lesson(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lesson={
            "type": "perform",
            "introduction": "Use a short greeting to begin the exchange.",
            "scenario": {
                "title": "Greet a new classmate",
                "turns": [
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "classmate",
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    },
                    {
                        "role": "learner",
                        "expect": "Hello.",
                        "expect_annotated_text": "[Hello](concept:hello).",
                    },
                ],
            },
        },
        auto_annotate=False,
        skip_audit=True,
    )
    inspected = inspect_lesson(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "perform"},
    )

    assert perform["ok"] is True, json.dumps(perform, ensure_ascii=False)
    assert inspected["key"] == "cefr.a1.en.greet#perform"
    assert inspected["lesson"]["scenario"]["title"] == "Greet a new classmate"
    assert inspected["lesson"]["introduction"] == "Use a short greeting to begin the exchange."
    current = _task_document("cefr.a1.en.greet")["lessons"]
    assert current[0] == original[0]

    role_play = apply_set_role_play_lesson(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lesson={
            "type": "role_play",
            "introduction": "Start by greeting your classmate.",
            "role_play": {
                "title": "Meet a new classmate",
                "setting": "You meet before class.",
                "character_name": "Maya",
                "character_role": "Classmate",
                "opening_question": "Hello.",
                "annotated_text": "[Hello](concept:hello).",
                "goals": ["Greet Maya.", "Introduce yourself."],
                "example_scenario": {
                    "id": "ex",
                    "title": "Meet Maya",
                    "turns": [
                        {"role": "interlocutor", "annotated_text": "[Hello](concept:hello)."},
                        {"role": "learner", "expect_annotated_text": "[Hello](concept:hello).", "achieved_goals": ["Greet Maya.", "Introduce yourself."]},
                    ],
                },
            },
        },
        auto_annotate=False,
        skip_audit=True,
    )
    inspected_role_play = inspect_lesson(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "role_play"},
    )

    assert role_play["ok"] is True
    assert inspected_role_play["key"] == "cefr.a1.en.greet#role_play"
    assert inspected_role_play["lesson"]["role_play"]["title"] == "Meet a new classmate"
    assert inspected_role_play["lesson"]["introduction"] == "Start by greeting your classmate."


def test_mcp_narrow_lesson_target_operations_preserve_material_and_move_atomically(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    original = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    original["lessons"][0]["exercises"][0]["id"] = "GREET-EX001"
    original["lessons"][0]["exercises"][0]["text"] = "Hello, phone."
    original["lessons"][0]["exercises"][0]["annotated_text"] = "[Hello](concept:hello), [phone](concept:phone)."
    task_path.write_text(yaml.safe_dump(original, sort_keys=False), encoding="utf-8")

    update = apply_update_lesson_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        add_target_refs=["phone", "email"],
        insert_after_ref="hello",
        skip_audit=True,
    )
    conflicting_update = apply_update_lesson_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        add_target_refs=["phone"],
        remove_target_refs=["phone"],
        skip_audit=True,
    )
    unannotated_exercise_update = apply_update_exercise_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise_id="GREET-EX001",
        add_target_refs=["email"],
        skip_audit=True,
    )
    exercise_update = apply_update_exercise_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise_id="GREET-EX001",
        add_target_refs=["phone"],
        skip_audit=True,
    )
    exercise_demote = apply_update_exercise_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise_id="GREET-EX001",
        remove_target_refs=["phone"],
        skip_audit=True,
    )

    tasks_path = level_dir / "tasks.yaml"
    tasks_document = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    tasks_document["tasks"].append("cefr.a1.en.contact")
    tasks_path.write_text(yaml.safe_dump(tasks_document, sort_keys=False), encoding="utf-8")
    write_yaml(
        level_dir / "tasks" / "contact.yaml",
        """task: cefr.a1.en.contact
outcome: give an email address
lessons:
- type: core
  title: Hello.
  concepts:
  - email
  exercises: []
""",
    )
    destination_path = level_dir / "tasks" / "contact.yaml"
    source_before_failed_move = task_path.read_text(encoding="utf-8")
    destination_before_failed_move = destination_path.read_text(encoding="utf-8")
    failed_move = apply_move_lesson_targets(
        course=COURSE,
        level=LEVEL,
        from_lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        to_lesson={"task_id": "cefr.a1.en.contact", "type": "core"},
        target_refs=["missing"],
        skip_audit=True,
    )
    assert failed_move["ok"] is False
    assert task_path.read_text(encoding="utf-8") == source_before_failed_move
    assert destination_path.read_text(encoding="utf-8") == destination_before_failed_move

    move = apply_move_lesson_targets(
        course=COURSE,
        level=LEVEL,
        from_lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        to_lesson={"task_id": "cefr.a1.en.contact", "type": "core"},
        target_refs=["phone"],
        insert_after_ref="email",
        skip_audit=True,
    )

    updated_source = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    updated_destination = yaml.safe_load(destination_path.read_text(encoding="utf-8"))
    source_exercise = updated_source["lessons"][0]["exercises"][0]
    assert update["ok"] is True
    assert update["lessons"][0]["before"] == {"target_count": 1, "owning_skill_count": 1}
    assert update["lessons"][0]["after"] == {"target_count": 3, "owning_skill_count": 1}
    assert update["validation"]["after"]["cefr.a1.en.greet"]["validation_status"] in {"pass", "warn", "fail"}
    assert "done_blockers" not in update
    assert conflicting_update["ok"] is False
    assert "both added and removed" in conflicting_update["validation_errors"][0]
    assert unannotated_exercise_update["ok"] is False
    assert "annotated in its learner text" in unannotated_exercise_update["validation_errors"][0]
    assert exercise_update["exercise"]["before"]["target_count"] == 1
    assert exercise_update["exercise"]["after"]["target_count"] == 2
    assert exercise_demote["exercise"]["after"]["target_count"] == 1
    assert move["ok"] is True
    assert move["changed_count"] == 2
    assert move["lessons"][0]["before"]["target_count"] == 3
    assert move["lessons"][0]["after"]["target_count"] == 2
    assert move["lessons"][1]["before"]["target_count"] == 1
    assert move["lessons"][1]["after"]["target_count"] == 2
    assert updated_source["lessons"][0]["concepts"] == [
        "hello",
        "email",
    ]
    assert updated_destination["lessons"][0]["concepts"] == [
        "email",
        "phone",
    ]
    assert source_exercise["presentation_concepts"] == ["hello"]
    assert "phone" in source_exercise["annotated_text"]
    assert len(json.dumps(move)) < 5000


def test_mcp_generic_exercise_operations_use_stable_task_local_ids(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    existing_document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    existing_document["lessons"][0]["exercises"][0]["id"] = "GREET-EX001"
    existing_document["lessons"][0]["exercises"][1].update(
        text="Hello. Hello. Hello.",
        annotated_text="[Hello](concept:hello). [Hello](concept:hello). [Hello](concept:hello).",
    )
    task_path.write_text(yaml.safe_dump(existing_document, sort_keys=False), encoding="utf-8")
    lesson = {"task_id": "cefr.a1.en.greet", "type": "core"}
    added = apply_add_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise={
            "type": "presentation",
            "presentation_concepts": ["hello"],
            "text": "Hello!",
            "annotated_text": "[Hello](concept:hello)!",
            "explanation": "Use this to greet someone again.",
        },
        skip_audit=True,
    )
    first_id = added["exercise"]["id"]
    second = apply_add_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise={
            "type": "utterance",
            "text": "Hello?",
            "annotated_text": "[Hello](concept:hello)?",
        },
        insert_after_exercise_id=first_id,
        skip_audit=True,
    )
    second_id = second["exercise"]["id"]
    replaced = apply_replace_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise_id=first_id,
        exercise={
            "type": "utterance",
            "text": "Hello, hello.",
            "annotated_text": "[Hello](concept:hello), [hello](concept:hello).",
        },
        skip_audit=True,
    )
    reordered = apply_reorder_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise_id=second_id,
        before_exercise_id="ex_greeting",
        skip_audit=True,
    )
    caller_assigned_id = apply_add_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise={
            "type": "utterance",
            "id": "custom-import-id",
            "text": "Hello custom.",
            "annotated_text": "[Hello](concept:hello) custom.",
        },
        skip_audit=True,
    )
    conflicting_replacement_id = apply_replace_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise_id=first_id,
        exercise={
            "type": "utterance",
            "id": "different-id",
            "text": "Hello conflict.",
            "annotated_text": "[Hello](concept:hello) conflict.",
        },
        skip_audit=True,
    )
    missing_reorder_anchor = apply_reorder_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise_id=first_id,
        skip_audit=True,
    )
    conflicting_reorder_anchors = apply_reorder_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson=lesson,
        exercise_id=first_id,
        before_exercise_id="GREET-EX001",
        after_exercise_id=second_id,
        skip_audit=True,
    )

    document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    exercises = document["lessons"][0]["exercises"]
    assert added["ok"] is True
    assert first_id.startswith("ex_") and len(first_id) == 11
    assert added["exercise"]["before"] is None
    assert added["exercise"]["after"]["position"] == 3
    assert second_id.startswith("ex_") and second_id != first_id
    assert second["exercise"]["after"]["position"] == 4
    assert replaced["exercise"]["id"] == first_id
    assert replaced["exercise"]["before"]["position"] == replaced["exercise"]["after"]["position"] == 3
    assert reordered["exercise"]["before"]["position"] == 4
    assert reordered["exercise"]["after"]["position"] == 2
    assert [exercise.get("id") for exercise in exercises] == ["GREET-EX001", second_id, "ex_greeting", first_id]
    assert next(exercise for exercise in exercises if exercise.get("id") == first_id)["text"] == "Hello, hello."
    assert caller_assigned_id["ok"] is False
    assert "does not accept caller-supplied exercise IDs" in caller_assigned_id["validation_errors"][0]
    assert conflicting_replacement_id["ok"] is False
    assert "cannot change its stable id" in conflicting_replacement_id["validation_errors"][0]
    assert missing_reorder_anchor["ok"] is False
    assert "requires exactly one" in missing_reorder_anchor["validation_errors"][0]
    assert conflicting_reorder_anchors["ok"] is False
    assert "requires exactly one" in conflicting_reorder_anchors["validation_errors"][0]


def test_mcp_replace_exercise_rejects_new_task_material_validation_error(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    document["lessons"][0]["exercises"][0]["id"] = "GREET-EX001"
    task_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    before = task_path.read_bytes()

    result = apply_replace_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise_id="GREET-EX001",
        exercise={
            "type": "presentation",
            "presentation_concepts": ["hello"],
            "text": "Goodbye.",
            "annotated_text": "[Hello](concept:hello).",
            "explanation": "Use this to greet someone.",
        },
        skip_audit=True,
    )

    assert result["ok"] is False
    assert result["validation_status"] == "fail"
    assert result["validation_errors"][0]["rule"] == "task-text-annotated-text-mismatch"
    assert task_path.read_bytes() == before


def test_mcp_add_lesson_exercise_retries_generated_id_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    existing_document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    existing_document["lessons"][0]["exercises"][0]["id"] = "ex_deadbeef"
    task_path.write_text(yaml.safe_dump(existing_document, sort_keys=False), encoding="utf-8")
    candidates = iter(("deadbeef", "cafebabe"))
    monkeypatch.setattr(course_design.secrets, "token_hex", lambda _length: next(candidates))

    added = apply_add_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise={
            "type": "utterance",
            "text": "Hello!",
            "annotated_text": "[Hello](concept:hello)!",
        },
        skip_audit=True,
    )

    assert added["ok"] is True
    assert added["exercise"]["id"] == "ex_cafebabe"


def test_mcp_whole_lesson_writes_assign_missing_task_local_exercise_ids(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    result = apply_set_core_lesson(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.greet",
        lesson=greeting_core({
            "title": "Hello.",
            "type": "core",
            "concepts": ["hello"],
            "exercises": [
                {
                    "type": "presentation",
                    "presentation_concepts": ["hello"],
                    "text": "Hello.",
                    "annotated_text": "[Hello](concept:hello).",
                    "explanation": "Use this greeting.",
                },
                {
                    "type": "utterance",
                    "text": "Hello. Hello.",
                    "annotated_text": "[Hello](concept:hello). [Hello](concept:hello).",
                },
                greeting_utterance(),
            ],
        }),
        auto_annotate=False,
        skip_audit=True,
    )

    document = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text(encoding="utf-8"))
    exercise_ids = [exercise["id"] for exercise in document["lessons"][0]["exercises"]]
    assert result["ok"] is True
    assert len(set(exercise_ids)) == 4
    assert all(exercise_id.startswith("ex_") and len(exercise_id) == 11 for exercise_id in exercise_ids)


def test_mcp_validate_task_material_task_id_reports_requested_scope(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    tasks_path = level_dir / "tasks.yaml"
    tasks_doc = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    tasks_doc["tasks"].append("cefr.a1.en.phone")
    tasks_path.write_text(yaml.safe_dump(tasks_doc, sort_keys=False), encoding="utf-8")
    write_yaml(
        level_dir / "tasks" / "phone.yaml",
        """task: cefr.a1.en.phone
outcome: say phone
lessons:
- type: core
  title: Hello.
  concepts:
  - phone
  exercises:
  - type: presentation
    presentation_concepts:
    - phone
    text: Phone.
    annotated_text: '[Phone](concept:phone).'
    explanation: Use this word for a phone.
- type: perform
  scenario:
    title: Name a phone
    turns:
    - role: teacher
      text: What is this?
    - role: learner
      expect: Phone.
      expect_annotated_text: '[Phone](concept:phone).'
""",
    )

    full = validate_task_material(course=COURSE, level=LEVEL)
    clean_task = validate_task_material(course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet")
    warning_task = validate_task_material(course=COURSE, level=LEVEL, task_id="cefr.a1.en.phone")
    batch = validate_task_material(course=COURSE, level=LEVEL, task_ids=["cefr.a1.en.greet", "cefr.a1.en.phone"])
    phone_health = get_task_health(course=COURSE, level=LEVEL, task_id="cefr.a1.en.phone")
    design = inspect_task_design(course=COURSE, level=LEVEL, task_id="cefr.a1.en.phone")
    context = get_task_authoring_context(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.phone",
        include_document=True,
        include_lesson_readiness=True,
    )

    assert full["warning_count"] > 0
    assert full["validated_task_count"] == 2
    assert "audit_status" not in full
    assert {"completion_status", "done", "done_blockers"}.isdisjoint(full)
    assert "validated_tasks" not in full
    assert "issues" not in full
    assert full["issues_omitted_count"] == full["issue_count"]
    assert clean_task["validated_tasks"] == ["cefr.a1.en.greet"]
    assert clean_task["validated_task_count"] == 1
    assert clean_task["issue_count"] == 0
    assert clean_task["validation_status"] == "pass"
    assert "audit_status" not in clean_task
    assert warning_task["validated_tasks"] == ["cefr.a1.en.phone"]
    assert warning_task["validated_task_count"] == 1
    assert batch["validated_tasks"] == ["cefr.a1.en.greet", "cefr.a1.en.phone"]
    assert batch["validated_task_count"] == 2
    assert phone_health["task"]["task_id"] == "cefr.a1.en.phone"
    assert phone_health["static_validation"]["issue_count"] > 0
    assert {issue["details"]["task_id"] for issue in phone_health["static_validation"]["issues"]} == {"cefr.a1.en.phone"}
    assert warning_task["warning_count"] > 0
    assert {issue["details"]["task_id"] for issue in warning_task["issues"]} == {"cefr.a1.en.phone"}
    assert design["design"]["material_counts"]["scenario_count"] == 1
    assert "min_exchange_exercises_for_scenario" not in design["design"]["material_counts"]
    assert design["design"]["material_counts"]["min_scenario_learner_turns"] == 1
    assert "exchange_count_ok" not in design["design"]["deterministic_signals"]
    assert design["design"]["deterministic_signals"]["scenario_learner_turns_ok"] is True
    assert "scenario_builds_from_exchanges" not in design["design"]["deterministic_signals"]
    assert "communicative_expression_practice_coverage_ok" in design["design"]["deterministic_signals"]
    assert "guidelines" not in design
    assert context["task"]["id"] == "cefr.a1.en.phone"
    assert context["task"]["material_id"] == "T002"
    assert context["task"]["document"]["task"] == "cefr.a1.en.phone"
    assert "material" not in context
    assert "state_before_task" not in context
    assert context["material_summary"]["scenario_count"] == 1
    assert context["lesson_flow"][0]["task_index"] == 2
    assert context["lesson_readiness"][0]["lesson"]["type"] == "core"
    assert context["lesson_readiness"][0]["available_before"] == []
    assert context["lesson_readiness"][1]["available_before"][0]["ref"] == concept_ref(level_dir, "phone")
    assert context["validation"]["issue_count"] > 0
    assert context["validation_status"] in {"warn", "fail"}
    assert context["audit_status"] in {"not_checked", "stale", "has_findings", "clean"}
    assert {"completion_status", "done", "done_blockers", "blockers"}.isdisjoint(context)
    assert "guidelines" not in context
    with pytest.raises(KeyError):
        validate_task_material(course=COURSE, level=LEVEL, task_id="T002")


@pytest.mark.parametrize("use_refactor_session", [False, True])
def test_staged_refactor_batch_previews_once_and_applies_with_exact_audit_impact(
    tmp_path: Path, use_refactor_session: bool,
) -> None:
    make_valid_level(tmp_path)
    apply_set_level_outcomes(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        outcomes=[{"id": "manage-simple-exchange", "statement": "Manage a short familiar exchange."}],
        skip_audit=True,
    )
    operations = [
        {
            "op": "set_task_outcome",
            "task_id": "cefr.a1.en.greet",
            "outcome": "greet and acknowledge someone",
        },
        {
            "op": "set_task_level_outcomes",
            "task_id": "cefr.a1.en.greet",
            "level_outcome_refs": ["manage-simple-exchange"],
        },
        {
            "op": "set_integrative_lesson_modalities",
            "task_id": "cefr.a1.en.greet",
            "modalities": ["listening_speaking", "reading_writing"],
        },
        {
            "op": "add_lesson_exercise",
            "lesson": {"task_id": "cefr.a1.en.greet", "type": "core"},
            "exercise": {
                "id": "ex_staged",
                "type": "utterance",
                "text": "Hello!",
                "annotated_text": "[Hello](concept:hello)!",
            },
        },
    ]

    refactor_id = (
        begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)["refactor_id"]
        if use_refactor_session else ""
    )
    preview = apply_refactor_batch(
        course=COURSE, track=TRACK, level=LEVEL, operations=operations, refactor_id=refactor_id,
    )

    assert preview["ok"] is True
    assert preview["mode"] == "preview"
    assert preview["preview_token"].startswith("preview:")
    assert _task_document("cefr.a1.en.greet")["outcome"] == "greet someone"
    assert preview["audit_impact"]["counts_by_scope"] == {
        "course": 1,
        "level": 1,
        "task": 1,
    }

    missing_token = apply_refactor_batch(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        operations=operations,
        mode="apply",
        refactor_id=refactor_id,
    )
    applied = apply_refactor_batch(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        operations=operations,
        mode="apply",
        preview_token=preview["preview_token"],
        refactor_id=refactor_id,
    )

    assert missing_token["ok"] is False
    assert applied["ok"] is True
    assert applied["changed_count"] == 1
    document = _task_document("cefr.a1.en.greet")
    assert document["level_outcome_refs"] == ["manage-simple-exchange"]
    assert document["lessons"][1]["modalities"] == ["listening_speaking", "reading_writing"]
    assert document["outcome"] == "greet and acknowledge someone"
    assert document["lessons"][0]["exercises"][-1]["id"] == "ex_staged"
    if use_refactor_session:
        assert applied["refactor"]["operation_count"] == 4
        assert applied["refactor"]["affected_task_ids"] == ["cefr.a1.en.greet"]
        assert applied["refactor"]["requires_arc_audit"] is True


def test_refactor_apply_preserves_track_when_language_code_differs(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    metadata_path = level_dir.parent.parent / "course.yaml"
    metadata = yaml.safe_load(metadata_path.read_text())
    track = "everyday"
    renamed_track = level_dir.parent.with_name(track)
    level_dir.parent.rename(renamed_track)
    level_dir = renamed_track / LEVEL
    metadata["default_track"] = track
    metadata["tracks"] = {track: {"language": "en"}}
    metadata_path.write_text(yaml.safe_dump(metadata))
    workspace = course_design._resolve_course(COURSE, LEVEL, track=track)
    assert workspace.language == "en"
    started = begin_task_refactor(course=COURSE, track=track, level=LEVEL)
    operations = [
        {"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "greet and acknowledge someone"},
        {"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "greet an acquaintance and acknowledge their news"},
    ]
    arguments = dict(course=COURSE, track=track, level=LEVEL, operations=operations, refactor_id=started["refactor_id"])
    preview = apply_refactor_batch(**arguments)
    assert preview["ok"], preview
    applied = apply_refactor_batch(**arguments, mode="apply", preview_token=preview["preview_token"])
    assert applied["ok"], str(applied)
    assert applied["track"] == track
    assert applied["refactor"]["operation_count"] == 2
    assert applied["refactor"]["affected_task_ids"] == ["cefr.a1.en.greet"]
    saved = yaml.safe_load((level_dir / "tasks" / "greet.yaml").read_text())
    assert saved["outcome"] == "greet an acquaintance and acknowledge their news"


@pytest.mark.parametrize("unavailable_schedule", [False, True])
def test_media_batch_refactor_preserves_baseline_debt_and_rejects_new_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unavailable_schedule: bool,
) -> None:
    level_dir = make_valid_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["concepts"].pop()
    listening = {
        "type": "listening", "name": "greeting", "title": "Hear a greeting",
        "speakers": [{"id": "friend", "name": "Friend", "voice_gender": "female"}],
        "cues": [{"id": "cue", "speaker": "friend", "text": "Hello!",
                  "annotated_text": f"[Hello]({concept_ref(level_dir, 'hello')})!"}],
    }
    task["lessons"].insert(1, listening)
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    original = task_path.read_bytes()
    refactor_id = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)["refactor_id"]
    replacement = deepcopy(listening)
    replacement["cues"][0]["text"] = "Hello."
    replacement["cues"][0]["annotated_text"] = f"[Hello]({concept_ref(level_dir, 'hello')})."
    operations = [{"op": "replace_media_lesson", "task_id": "cefr.a1.en.greet",
                   "lesson_index": 1, "lesson": replacement}]
    if unavailable_schedule:
        def cycle(*args, **kwargs):
            raise course_design.LessonScheduleError([("first", "second")])
        monkeypatch.setattr(course_design, "compile_lesson_schedule", cycle)
    strict = apply_refactor_batch(course=COURSE, track=TRACK, level=LEVEL, operations=operations)
    assert strict["ok"] is False
    preview = apply_refactor_batch(
        course=COURSE, track=TRACK, level=LEVEL, operations=operations, refactor_id=refactor_id,
    )
    assert preview["ok"] is True, preview
    assert preview["validation"]["new_error_count"] == 0
    assert preview["validation"]["remaining_baseline_error_count"] > 0
    assert preview["validation"]["task_material"]["error_count"] > 0
    if unavailable_schedule:
        assert "design" not in preview
    assert task_path.read_bytes() == original
    rejected = apply_refactor_batch(
        course=COURSE, track=TRACK, level=LEVEL, operations=operations,
        mode="apply", preview_token=preview["preview_token"],
    )
    assert rejected["ok"] is False  # A debt-tolerant token cannot bypass a strict apply.
    invalid = deepcopy(operations)
    invalid[0]["lesson"]["cues"][0]["text"] = "Hello mystery."
    invalid[0]["lesson"]["cues"][0]["annotated_text"] = f"[Hello]({concept_ref(level_dir, 'hello')}) mystery."
    rejected = apply_refactor_batch(
        course=COURSE, track=TRACK, level=LEVEL, operations=invalid, refactor_id=refactor_id,
    )
    assert rejected["ok"] is False
    assert rejected["validation"]["new_error_count"] > 0
    assert rejected["preview_token"] is None
    assert task_path.read_bytes() == original
    applied = apply_refactor_batch(
        course=COURSE, track=TRACK, level=LEVEL, operations=operations, refactor_id=refactor_id,
        mode="apply", preview_token=preview["preview_token"],
    )
    assert applied["ok"] is True
    assert applied["refactor"]["status"] == "active"
    saved = yaml.safe_load(task_path.read_text())
    assert saved["lessons"][0] == task["lessons"][0]
    replacement["cues"][0]["annotated_text"] = "[Hello](concept:hello)."
    replacement["comprehension_questions"] = []
    assert saved["lessons"][1] == replacement


def test_refactor_batch_rejects_stale_preview_token(tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    operations = [
        {
            "op": "set_task_outcome",
            "task_id": "cefr.a1.en.greet",
            "outcome": "greet a classmate",
        }
    ]
    preview = apply_refactor_batch(course=COURSE, track=TRACK, level=LEVEL, operations=operations)
    apply_set_level_outcomes(
        course=COURSE,
        level=LEVEL,
        outcomes=[{"id": "manage-simple-exchange", "statement": "Manage a short familiar exchange."}],
        skip_audit=True,
    )

    stale = apply_refactor_batch(
        course=COURSE,
        track=TRACK,
        level=LEVEL,
        operations=operations,
        mode="apply",
        preview_token=preview["preview_token"],
    )

    assert stale["ok"] is False
    assert "stale" in stale["validation_errors"][0].lower()


def test_refactor_batch_replaces_complete_task_lessons(tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    lessons = _task_document("cefr.a1.en.greet")["lessons"]
    lessons[0]["exercises"][0]["id"] = "ex_present"
    lessons[0]["exercises"][0]["explanation"] = "Use this greeting when you meet someone."
    operations = [
        {
            "op": "replace_task_lessons",
            "task_id": "cefr.a1.en.greet",
            "lessons": lessons,
        }
    ]

    preview = apply_refactor_batch(course=COURSE, level=LEVEL, operations=operations)
    applied = apply_refactor_batch(
        course=COURSE,
        level=LEVEL,
        operations=operations,
        mode="apply",
        preview_token=preview["preview_token"],
    )

    assert preview["ok"] is True
    assert preview["audit_impact"]["counts_by_scope"] == {
        "course": 1,
        "level": 1,
        "task": 1,
    }
    assert applied["ok"] is True
    assert _task_document("cefr.a1.en.greet")["lessons"][0]["exercises"][0]["explanation"] == ("Use this greeting when you meet someone.")


def make_media_refactor_level(tmp_path: Path) -> tuple[Path, dict]:
    level_dir = make_valid_level(tmp_path)
    path = level_dir / "tasks" / "greet.yaml"
    # Fully annotate this fixture without relaxing the production closure rule.
    task = json.loads(json.dumps(yaml.safe_load(path.read_text())).replace("Hello there.", "Hello.").replace(
        "[Hello](concept:hello) there.", "[Hello](concept:hello)."
    ).replace("Good ", ""))
    task["lessons"][0]["exercises"][1].update(text="Morning.", annotated_text="[Morning](concept:morning).")
    task["register"] = "neutral"
    task["media"] = [{"type": "youtube", "title": "Greeting practice", "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "role": "review", "match_reason": "Greeting context"}]
    for index, exercise in enumerate(task["lessons"][0]["exercises"]):
        exercise.setdefault("id", f"ex_stable_{index}")
    task["lessons"][0]["introduction"] = "Meet a classmate."
    task["lessons"][1]["introduction"] = "Take a short turn."
    task["lessons"][1]["modalities"] = ["reading_writing"]
    task["lessons"].insert(1, {
        "type": "listening", "name": "greeting", "title": "A greeting",
        "introduction": "Hear a classmate greet you.",
        "speakers": [{"id": "a", "name": "Alex", "voice_gender": "female"}],
        "cues": [{"id": "cue_a", "speaker": "a", "text": "Hello.", "annotated_text": "[Hello](concept:hello)."}],
        "comprehension_questions": [{"question": "What does Alex say?", "reference_answer": "Hello."}],
    })
    task["lessons"].append({
        "type": "video", "name": "video", "title": "Greeting context",
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "introduction": "Watch for a greeting.",
        "comprehension_questions": [{"question": "What do you hear?", "reference_answer": "A greeting."}],
    })
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    return path, _task_document(task["task"])


def test_prepared_full_task_and_media_replacement_is_atomic_and_preserves_fields(
    mcp_server: FastMCP, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, original = make_media_refactor_level(tmp_path)
    # Both lesson edits are needed: either old annotation keeps the task invalid.
    broken = json.loads(json.dumps(original))
    broken["lessons"][0]["exercises"][1].update(text="Hello stranger.", annotated_text="[Hello](concept:hello) stranger.")
    broken["lessons"][1]["cues"][0].update(text="Hello stranger.", annotated_text="[Hello](concept:hello) stranger.")
    path.write_text(yaml.safe_dump(broken, sort_keys=False))
    before = path.read_bytes()
    original["lessons"][3]["introduction"] = "Watch how the greeting starts."
    manager = mcp_server._tool_manager

    def call(name: str, **args) -> dict:
        result = asyncio.run(manager.call_tool(name, {"course": COURSE, "track": TRACK, "level": LEVEL, **args}, context=None, convert_result=True))
        assert isinstance(result, CallToolResult)
        assert not result.isError
        return result.structuredContent

    core_batch = call("prepare_refactor_lessons", operations=[{
        "op": "replace_task_lessons", "task_id": original["task"],
        "lessons": [original["lessons"][0], {"type": "existing", "index": 1}, {"type": "existing", "index": 2}, {"type": "existing", "index": 3}],
    }])["batch_id"]
    media_batch = call("prepare_refactor_media_lessons", operations=[{
        "op": "replace_media_lesson", "task_id": original["task"], "lesson_index": 1, "lesson": original["lessons"][1],
    }, {
        "op": "replace_media_lesson", "task_id": original["task"], "lesson_index": 3, "lesson": original["lessons"][3],
    }])["batch_id"]
    failed = call("apply_refactor_batch", batch_ids=[core_batch])
    assert failed["ok"] is False
    assert path.read_bytes() == before
    preview = call("apply_refactor_batch", batch_ids=[core_batch, media_batch])
    assert preview["ok"] is True, preview
    assert path.read_bytes() == before
    assert preview["audit_impact"]["counts_by_scope"]["task"] == 1
    original_filter = audit_changes.current_audit_checks
    filtered = []

    def filter_checks(workspace, checks):
        current = original_filter(workspace, checks)
        filtered.append(current)
        return current

    monkeypatch.setattr(audit_changes, "current_audit_checks", filter_checks)
    applied = call("apply_refactor_batch", batch_ids=[core_batch, media_batch], mode="apply", preview_token=preview["preview_token"])
    assert applied["ok"] is True, applied
    assert applied["changed_count"] == 1
    assert len(filtered) == 1
    assert {scope: len(ids) for scope, ids in filtered[0].items()} == preview["audit_impact"]["counts_by_scope"]
    assert _task_document(original["task"]) == original


def test_retained_lesson_keeps_earlier_exercise_edit_in_the_same_batch(tmp_path: Path) -> None:
    path, original = make_media_refactor_level(tmp_path)
    before = path.read_bytes()
    task_id = original["task"]
    example = original["lessons"][0]["exercises"][0]
    revised = {**example, "explanation": "Greet a classmate as you arrive."}
    practice = {**original["lessons"][2], "introduction": "Say hello to the new student."}
    operations = [
        {"op": "replace_lesson_exercise", "lesson": {"task_id": task_id, "type": "core"},
         "exercise_id": revised["id"], "exercise": revised},
        {"op": "replace_task_lessons", "task_id": task_id, "lessons": [
            {"type": "existing", "index": 0}, {"type": "existing", "index": 1}, practice,
            {"type": "existing", "index": 3},
        ]},
    ]
    preview = apply_refactor_batch(course=COURSE, level=LEVEL, operations=operations)
    assert preview["ok"], preview
    assert path.read_bytes() == before
    result = apply_refactor_batch(course=COURSE, level=LEVEL, operations=operations,
                                  mode="apply", preview_token=preview["preview_token"])
    assert result["ok"], result
    expected = original["lessons"]
    expected[0]["exercises"][0] = revised
    expected[2] = practice
    assert _task_document(task_id)["lessons"] == expected


def test_retaining_named_lessons_tracks_reordering_and_rejects_removal(tmp_path: Path) -> None:
    path, original = make_media_refactor_level(tmp_path)
    before = path.read_bytes()
    task_id = original["task"]
    core, listening, practice, video = original["lessons"]

    def retain(*indices):
        return {"op": "replace_task_lessons", "task_id": task_id,
                "lessons": [{"type": "existing", "index": i} for i in indices]}

    failed = apply_refactor_batch(course=COURSE, level=LEVEL, operations=[
        retain(0, 2, 3), retain(0, 1, 2, 3),
    ])
    assert not failed["ok"]
    assert "removed or renamed" in failed["validation_errors"][0]
    assert path.read_bytes() == before

    revised = {**listening, "introduction": "Listen for the greeting."}
    operations = [
        {"op": "replace_media_lesson", "task_id": task_id, "lesson_index": 1, "lesson": revised},
        retain(0, 3, 2, 1), retain(0, 3, 1, 2),
    ]
    preview = apply_refactor_batch(course=COURSE, level=LEVEL, operations=operations)
    assert preview["ok"], preview
    result = apply_refactor_batch(course=COURSE, level=LEVEL, operations=operations,
                                  mode="apply", preview_token=preview["preview_token"])
    assert result["ok"], result
    assert _task_document(task_id)["lessons"] == [core, video, revised, practice]


def test_prepared_media_rejects_invalid_final_content_and_stale_preview(tmp_path: Path) -> None:
    path, original = make_media_refactor_level(tmp_path)
    lesson = original["lessons"][1]
    lesson["cues"][0].update(text="Hello stranger.", annotated_text="[Hello](concept:hello) stranger.")
    operation = {"op": "replace_media_lesson", "task_id": original["task"], "lesson_index": 1, "lesson": lesson}
    before = path.read_bytes()
    failed = apply_refactor_batch(course=COURSE, level=LEVEL, operations=[operation])
    assert failed["ok"] is False
    assert not failed.get("preview_token")
    assert path.read_bytes() == before
    lesson["cues"][0].update(text="Hello.", annotated_text="[Hello](concept:hello).")
    preview = apply_refactor_batch(course=COURSE, level=LEVEL, operations=[operation])
    assert preview["ok"] is True, preview
    task = yaml.safe_load(path.read_text())
    task["outcome"] = "greet a new classmate"
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    changed = path.read_bytes()
    stale = apply_refactor_batch(course=COURSE, level=LEVEL, operations=[operation], mode="apply", preview_token=preview["preview_token"])
    assert stale["ok"] is False
    assert path.read_bytes() == changed


def test_prepared_media_rejects_wrong_address_and_duplicate_retained_lesson(tmp_path: Path) -> None:
    path, original = make_media_refactor_level(tmp_path)
    before = path.read_bytes()
    failed = apply_refactor_batch(course=COURSE, level=LEVEL, operations=[{
        "op": "replace_media_lesson", "task_id": original["task"], "lesson_index": 0, "lesson": original["lessons"][1],
    }])
    assert failed["ok"] is False
    assert "match" in failed["validation_errors"][0]
    with pytest.raises(ValueError, match="missing or duplicated"):
        course_design.prepare_refactor_lessons(course=COURSE, level=LEVEL, operations=[{
            "op": "replace_task_lessons", "task_id": original["task"],
            "lessons": [{"type": "existing", "index": 1}, {"type": "existing", "index": 1}],
        }])
    assert path.read_bytes() == before


def test_atomic_rehome_targets_moves_ownership_and_presentations(tmp_path: Path) -> None:
    make_level(tmp_path)
    created = apply_create_task(
        course=COURSE,
        level=LEVEL,
        task={
            "id": "cefr.a1.en.contact",
            "outcome": "identify a contact method",
            "lessons": [
                {
                    "title": "Hello.",
                    "type": "core",
                    "concepts": ["email"],
                    "exercises": [
                        {
                            "type": "presentation",
                            "presentation_concepts": ["email"],
                            "text": "Email.",
                            "annotated_text": "[Email](concept:email).",
                            "explanation": "Use this word for electronic messages.",
                        }
                    ],
                },
                {
                    "type": "perform",
                    "scenario": {
                        "title": "Name a contact method",
                        "turns": [
                            {"role": "teacher", "text": "What is it?"},
                            {
                                "role": "learner",
                                "expect": "Email.",
                                "expect_annotated_text": "[Email](concept:email).",
                            },
                            {"role": "teacher", "text": "And again?"},
                            {
                                "role": "learner",
                                "expect": "Email.",
                                "expect_annotated_text": "[Email](concept:email).",
                            },
                            {"role": "teacher", "text": "One last time?"},
                            {
                                "role": "learner",
                                "expect": "Email.",
                                "expect_annotated_text": "[Email](concept:email).",
                            },
                        ],
                    },
                },
            ],
        },
        skip_audit=True,
    )
    assert created["ok"] is True
    added_target = apply_update_lesson_targets(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        add_target_refs=["phone"],
        skip_audit=True,
    )
    assert added_target["ok"] is True
    source_presentation = apply_add_lesson_exercise(
        course=COURSE,
        level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        exercise={
            "type": "presentation",
            "presentation_concepts": ["phone"],
            "text": "Phone.",
            "annotated_text": "[Phone](concept:phone).",
            "explanation": "Use this word for a telephone.",
        },
        skip_audit=True,
    )
    assert source_presentation["ok"] is True
    source_exercise_id = source_presentation["exercise"]["id"]

    moved = apply_rehome_targets(
        course=COURSE,
        level=LEVEL,
        from_lesson={"task_id": "cefr.a1.en.greet", "type": "core"},
        to_lesson={"task_id": "cefr.a1.en.contact", "type": "core"},
        target_refs=["phone"],
        remove_source_exercise_ids=[source_exercise_id],
        destination_presentations=[
            {
                "type": "presentation",
                "presentation_concepts": ["phone"],
                "text": "Phone.",
                "annotated_text": "[Phone](concept:phone).",
                "explanation": "Use this word for a telephone.",
            }
        ],
        skip_audit=True,
    )

    assert moved["ok"] is True
    source = _task_document("cefr.a1.en.greet")["lessons"][0]
    destination = _task_document("cefr.a1.en.contact")["lessons"][0]
    assert source["concepts"] == [concept_ref(tmp_path / "courses/cefr/en/a1", "hello")]
    assert concept_ref(tmp_path / "courses/cefr/en/a1", "phone") in destination["concepts"]
    assert source_exercise_id not in {exercise.get("id") for exercise in source["exercises"]}
    assert any(
        exercise.get("presentation_concepts") == [concept_ref(tmp_path / "courses/cefr/en/a1", "phone")]
        for exercise in destination["exercises"]
    )


def test_inspect_level_design_includes_task_concept_load_errors(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    concepts_path = level_dir.parent / "concepts.yaml"
    concepts_doc = yaml.safe_load(concepts_path.read_text(encoding="utf-8"))
    concepts_doc["concept_sets"][1]["concepts"].extend(
        [
            {"kind": "lexical", "id": "tablet", "text": "tablet", "sense": "a portable touchscreen computer", "pos": "noun"},
            {"kind": "lexical", "id": "laptop", "text": "laptop", "sense": "a portable computer", "pos": "noun"},
            {"kind": "lexical", "id": "radio", "text": "radio", "sense": "a device for receiving broadcasts", "pos": "noun"},
        ]
    )
    concepts_path.write_text(yaml.safe_dump(concepts_doc, sort_keys=False), encoding="utf-8")
    task_path = level_dir / "tasks" / "greet.yaml"
    task_doc = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    task_doc["lessons"][0]["concepts"] = ["hello", "phone", "email", "mobile", "fax", "tablet", "laptop", "radio"]
    task_path.write_text(yaml.safe_dump(task_doc, sort_keys=False), encoding="utf-8")

    design = inspect_level_design(course=COURSE, level=LEVEL)["design"]

    assert design["summary"]["validation_status"] == "fail"
    assert design["summary"]["validation_error_count"] >= 1
    assert design["summary"]["validation_rule_counts"]["task-concept-load"] == 1
    assert design["tasks"][0]["validation_issue_count"] >= 1


def test_mcp_material_completeness_is_separate_from_material_validation(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    tasks_path = level_dir / "tasks.yaml"
    tasks_doc = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    tasks_doc["tasks"].append("cefr.a1.en.empty")
    tasks_path.write_text(yaml.safe_dump(tasks_doc, sort_keys=False), encoding="utf-8")
    write_yaml(
        level_dir / "tasks" / "empty.yaml",
        """task: cefr.a1.en.empty
outcome: use a phone
lessons:
- type: core
  title: Hello.
  concepts:
  - phone
  - email
  - mobile
  - fax
  exercises: []
""",
    )
    validation = validate_task_material(course=COURSE, level=LEVEL)
    completeness = validate_material_completeness(course=COURSE, level=LEVEL, sample_limit=1)
    empty_context = get_task_authoring_context(course=COURSE, level=LEVEL, task_id="cefr.a1.en.empty", include_document=True)

    assert validation["validation_status"] == "pass"
    assert validation["error_count"] == 0
    assert validation["issue_count"] == validation["warning_count"] + validation["info_count"]
    assert completeness["validation_status"] == "fail"
    assert completeness["missing_required_level_concept_count"] == 0
    assert completeness["missing_required_level_concepts"] == []
    assert completeness["missing_required_level_concept_omitted_count"] == 0
    assert completeness["missing_material_task_count"] == 1
    assert completeness["missing_material_tasks"] == [
        {
            "index": 2,
            "task_id": "cefr.a1.en.empty",
            "outcome": "use a phone",
        }
    ]
    assert completeness["missing_material_task_omitted_count"] == 0
    assert completeness["omitted_count"] == 0
    assert empty_context["material_summary"]["exercise_count"] == 0
    assert empty_context["material_summary"]["scenario_count"] == 0
    assert empty_context["task"]["document"].get("exercises") is None
    assert empty_context["task"]["document"].get("scenarios") is None


def test_focused_validation_endpoints_do_not_load_or_repeat_audit_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_level(tmp_path)

    def unexpected_audit_read(*_args, **_kwargs):
        raise AssertionError("focused validation must not load audit state")

    monkeypatch.setattr(course_design, "_task_scope_audit_status_records", unexpected_audit_read)
    monkeypatch.setattr(course_design, "_task_scope_audit_finding_issues", unexpected_audit_read)

    payloads = [
        validate_task_material(course=COURSE, level=LEVEL),
        validate_task_prerequisites(course=COURSE, level=LEVEL),
        validate_material_completeness(course=COURSE, level=LEVEL),
    ]

    for payload in payloads:
        assert payload["validation_status"] in {"pass", "warn", "fail"}
        assert {"audit_status", "completion_status", "done", "done_blockers", "blockers"}.isdisjoint(payload)


def test_mcp_edit_tools_manage_tasks(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)

    created = apply_create_task(
        course=COURSE,
        level=LEVEL,
        task={
            "id": "cefr.a1.en.ask-for-device",
            "outcome": "ask for a simple device",
            "register": "formal",
            "lessons": [
                {
                    "title": "Hello.",
                    "type": "core",
                    "concepts": ["phone", "email", "mobile", "fax"],
                    "exercises": [],
                }
            ],
        },
        after_task_id="cefr.a1.en.greet",
    )
    outcome = apply_set_task_outcome(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.ask-for-device",
        outcome="ask for a phone or email address",
    )
    concepts = apply_set_core_lesson(
        course=COURSE,
        level=LEVEL,
        task_id="cefr.a1.en.ask-for-device",
        lesson={
            "title": "Hello.",
            "type": "core",
            "concepts": [
                "phone",
                {"ref": "email"},
                "mobile",
                "fax",
            ],
            "exercises": [],
        },
        skip_audit=True,
    )
    assert created["ok"] is True
    assert yaml.safe_load((level_dir / "tasks" / "ask-for-device.yaml").read_text(encoding="utf-8"))["register"] == "formal"
    assert outcome["ok"] is True
    assert concepts["ok"] is True
    task = _task_document("cefr.a1.en.ask-for-device")
    assert task["lessons"][0]["concepts"] == [
        concept_ref(level_dir, "phone"),
        concept_ref(level_dir, "email"),
        concept_ref(level_dir, "mobile"),
        concept_ref(level_dir, "fax"),
    ]
    renamed = apply_rename_task(
        course=COURSE,
        level=LEVEL,
        old_task_id="cefr.a1.en.ask-for-device",
        new_task_id="cefr.a1.en.ask-for-contact",
        skip_audit=True,
    )
    assert renamed["ok"] is True
    assert "rename_task" in renamed["summary"]
    assert not (level_dir / "tasks" / "ask-for-device.yaml").exists()
    renamed_doc = yaml.safe_load((level_dir / "tasks" / "ask-for-contact.yaml").read_text(encoding="utf-8"))
    assert renamed_doc["task"] == "cefr.a1.en.ask-for-contact"
    assert yaml.safe_load((level_dir / "tasks.yaml").read_text(encoding="utf-8"))["tasks"] == [
        "cefr.a1.en.greet",
        "cefr.a1.en.ask-for-contact",
    ]
    with pytest.raises(KeyError):
        _task_document("cefr.a1.en.ask-for-device")
    renamed_task = _task_document("cefr.a1.en.ask-for-contact")
    assert renamed_task["outcome"] == "ask for a phone or email address"
    collision = apply_rename_task(
        course=COURSE,
        level=LEVEL,
        old_task_id="cefr.a1.en.ask-for-contact",
        new_task_id="cefr.a1.en.greet",
        skip_audit=True,
    )
    assert collision["ok"] is False
    assert "already exists" in "; ".join(collision["validation_errors"])
    deleted = apply_delete_task(course=COURSE, level=LEVEL, task_id="cefr.a1.en.ask-for-contact")
    assert deleted["ok"] is True
    sequence = get_task_sequence(course=COURSE, level=LEVEL)
    assert [task["id"] for task in sequence["tasks"]] == ["cefr.a1.en.greet"]


def test_mcp_task_mutations_resolve_short_task_ids(mcp_server: FastMCP, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    manager = mcp_server._tool_manager

    created = apply_create_task(
        course=COURSE,
        level=LEVEL,
        task={
            "id": "cefr.a1.en.ask-for-device",
            "outcome": "ask for a device",
            "lessons": [],
        },
        after_task_id="greet",
        skip_audit=True,
    )
    outcome = apply_set_task_outcome(
        course=COURSE,
        level=LEVEL,
        task_id="ask-for-device",
        outcome="ask for a phone",
        skip_audit=True,
    )
    moved_result = asyncio.run(
        manager.call_tool(
            "apply_move_task",
            {
                "course": COURSE,
                "level": LEVEL,
                "task_id": "ask-for-device",
                "before_task_id": "greet",
                "skip_audit": True,
            },
            context=None,
            convert_result=True,
        )
    )
    assert isinstance(moved_result, CallToolResult)
    assert moved_result.structuredContent is not None
    moved = moved_result.structuredContent
    renamed = apply_rename_task(
        course=COURSE,
        level=LEVEL,
        old_task_id="ask-for-device",
        new_task_id="ask-for-contact",
        skip_audit=True,
    )

    assert created["ok"] is True
    assert outcome["ok"] is True
    assert moved["ok"] is True
    assert renamed["ok"] is True
    assert renamed["summary"] == "rename_task: 'cefr.a1.en.ask-for-device' → 'cefr.a1.en.ask-for-contact'"
    assert yaml.safe_load((level_dir / "tasks.yaml").read_text(encoding="utf-8"))["tasks"] == [
        "cefr.a1.en.ask-for-contact",
        "cefr.a1.en.greet",
    ]
    assert yaml.safe_load((level_dir / "tasks" / "ask-for-contact.yaml").read_text(encoding="utf-8"))["outcome"] == ("ask for a phone")

    deleted = apply_delete_task(
        course=COURSE,
        level=LEVEL,
        task_id="ask-for-contact",
        skip_audit=True,
    )

    assert deleted["ok"] is True
    assert yaml.safe_load((level_dir / "tasks.yaml").read_text(encoding="utf-8"))["tasks"] == ["cefr.a1.en.greet"]


def test_all_advertised_schemas_are_recursively_typed(mcp_server: FastMCP) -> None:
    assert isinstance(mcp_server, FastMCP)
    manager = mcp_server._tool_manager
    checked_schemas: set[str] = set()
    for name, tool in manager._tools.items():
        assert client_input_schema_size(tool.parameters) <= 5000, name
        assert tool.output_schema["additionalProperties"] is False, name
        for direction, schema in (("input", tool.parameters), ("output", tool.output_schema)):
            assert schema is not None
            # Many tools share an identical response contract. Validate every
            # distinct schema, including any tool-specific changes, once.
            serialized = json.dumps(schema, sort_keys=True)
            if serialized in checked_schemas:
                continue
            assert_typed_schema(schema, name=f"{name} {direction}")
            Draft202012Validator.check_schema(schema)
            checked_schemas.add(serialized)


@pytest.mark.parametrize("use_refactor", [False, True])
def test_task_register_preserves_material_and_tracks_audit_boundaries(tmp_path: Path, use_refactor: bool) -> None:
    level_dir = make_level(tmp_path)
    path = level_dir / "tasks" / "greet.yaml"
    before = yaml.safe_load(path.read_text())
    order_before = (level_dir / "tasks.yaml").read_bytes()
    refactor_id = begin_task_refactor(course=COURSE, level=LEVEL)["refactor_id"] if use_refactor else ""
    result = course_design.apply_set_task_register(
        course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", register="formal",
        skip_audit=True, refactor_id=refactor_id,
    )
    assert result["ok"], result
    after = yaml.safe_load(path.read_text())
    assert after.pop("register") == "formal"
    before.pop("register", None)
    assert after == before
    assert (level_dir / "tasks.yaml").read_bytes() == order_before
    workspace = CourseWorkspace.from_level(level_dir)
    operation = course_design.SetTaskRegisterOp.from_args({"task_id": "cefr.a1.en.greet", "register": "formal"})
    assert operation.to_args() == {"task_id": "cefr.a1.en.greet", "register": "formal"}
    checks = audit_changes.operation_audit_checks(workspace, operation)
    assert set(checks) == {"task", "level", "course"}
    assert all(len(ids) == 1 for ids in checks.values())
    if use_refactor:
        session = course_design.task_refactors.load(workspace.course_dir, refactor_id)
        assert session.operation_count == 1
        assert session.affected_task_ids == ("cefr.a1.en.greet",)
        assert session.requires_arc_audit


@pytest.mark.parametrize("task_id,register", [("cefr.a1.en.greet", "casual"), ("missing", "formal"), ("", "formal")])
def test_task_register_rejects_invalid_input_without_mutation(tmp_path: Path, task_id: str, register: str) -> None:
    level_dir = make_level(tmp_path)
    before = {p: p.read_bytes() for p in level_dir.rglob("*.yaml")}
    result = course_design.apply_set_task_register(course=COURSE, level=LEVEL, task_id=task_id, register=register)
    assert result["ok"] is False
    assert result["validation_errors"]
    assert {p: p.read_bytes() for p in level_dir.rglob("*.yaml")} == before


def test_task_register_registered_transport(mcp_server: FastMCP, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    path = level_dir / "tasks" / "greet.yaml"
    manager = mcp_server._tool_manager
    arguments = {"course": COURSE, "level": LEVEL, "task_id": "cefr.a1.en.greet", "register": "formal"}
    before = path.read_bytes()
    with pytest.raises(ToolError, match="literal_error"):
        asyncio.run(manager.call_tool("apply_set_task_register", {**arguments, "register": "casual"}, context=None, convert_result=True))
    assert path.read_bytes() == before
    result = asyncio.run(manager.call_tool("apply_set_task_register", arguments, context=None, convert_result=True))
    Draft202012Validator(manager._tools["apply_set_task_register"].output_schema).validate(result.structuredContent)
    assert result.structuredContent["ok"]
    assert yaml.safe_load(path.read_text())["register"] == "formal"


@pytest.mark.parametrize("scope", ["task", "core"])
def test_concept_dose_override_transport_persistence_and_clear(mcp_server: FastMCP, tmp_path: Path, scope: str) -> None:
    level_dir = make_level(tmp_path)
    with (level_dir.parent.parent / "course.yaml").open("a") as stream:
        stream.write("validation: {closure: open}\n")
    path = level_dir / "tasks" / "greet.yaml"
    before = yaml.safe_load(path.read_text())
    before["lessons"][0]["exercises"][0]["id"] = "ex_presentation"
    path.write_text(yaml.safe_dump(before, sort_keys=False))
    manager = mcp_server._tool_manager
    arguments = {"course": COURSE, "level": LEVEL, "task_id": "cefr.a1.en.greet", "lesson_type": scope}
    override = {"minimum": 1, "maximum": 7, "reason": "A focused complete set."}
    result = asyncio.run(manager.call_tool(
        "apply_set_concept_dose_override", {**arguments, "override": override}, context=None, convert_result=True,
    ))
    assert result.structuredContent["ok"], result.structuredContent
    Draft202012Validator(manager._tools["apply_set_concept_dose_override"].output_schema).validate(result.structuredContent)
    after = yaml.safe_load(path.read_text())
    owner = after if scope == "task" else after["lessons"][0]
    assert owner.pop("concept_dose_override") == override
    assert after == before
    context = asyncio.run(manager.call_tool(
        "get_task_authoring_context", {"course": COURSE, "level": LEVEL, "task_id": arguments["task_id"], "include_document": True},
        context=None, convert_result=True,
    ))
    Draft202012Validator(manager._tools["get_task_authoring_context"].output_schema).validate(context.structuredContent)
    document = context.structuredContent["task"]["document"]
    assert (document if scope == "task" else document["lessons"][0])["concept_dose_override"] == override
    workspace = CourseWorkspace.from_level(level_dir)
    operation = course_design.SetConceptDoseOverrideOp.from_args({**arguments, "override": override})
    assert course_design.SetConceptDoseOverrideOp.from_args(operation.to_args()) == operation
    checks = audit_changes.operation_audit_checks(workspace, operation)
    assert {"task", "level", "course"} <= set(checks)
    if scope == "core":
        # Older material-edit inputs cannot erase a separately authored override.
        edited = course_design.apply_set_core_lesson(
            course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", lesson=before["lessons"][0], skip_audit=True,
        )
        assert edited["ok"], edited
        assert yaml.safe_load(path.read_text())["lessons"][0]["concept_dose_override"] == override
    cleared = asyncio.run(manager.call_tool(
        "apply_set_concept_dose_override", {**arguments, "override": None}, context=None, convert_result=True,
    ))
    assert cleared.structuredContent["ok"], cleared.structuredContent
    assert yaml.safe_load(path.read_text()) == before


@pytest.mark.parametrize("lesson_type,lesson_name", [("core", "unexpected"), ("task", "unexpected")])
def test_concept_dose_override_invalid_address_does_not_mutate(tmp_path: Path, lesson_type: str, lesson_name: str) -> None:
    level_dir = make_level(tmp_path)
    before = {p: p.read_bytes() for p in level_dir.rglob("*.yaml")}
    result = course_design.apply_set_concept_dose_override(
        course=COURSE, level=LEVEL, task_id="cefr.a1.en.greet", lesson_type=lesson_type, lesson_name=lesson_name,
        override={"minimum": 3, "reason": "A focused complete set."},
    )
    assert not result["ok"]
    assert {p: p.read_bytes() for p in level_dir.rglob("*.yaml")} == before


def test_task_mutation_schemas_fit_client_without_reference_fallbacks(mcp_server: FastMCP) -> None:
    checked = []
    for name, tool in mcp_server._tool_manager._tools.items():
        if tool.output_schema.get("title") != "TaskMutationResponse":
            continue
        checked.append(name)
        assert "$defs" not in tool.output_schema
        assert '"$ref"' not in json.dumps(tool.output_schema)
        assert_inline_response_budget(tool.output_schema, name=name)
        assert_typed_schema(tool.output_schema, name=name)
    assert "apply_replace_task_lessons" in checked
    assert "apply_update_lesson_targets" in checked
    assert "apply_set_task_register" in checked


def test_task_mutation_summaries_preserve_issue_addresses_and_mark_details_omitted() -> None:
    issue = {
        "severity": "ERROR",
        "rule": "task-practice-missing",
        "subject_type": "task",
        "subject_id": "greet",
        "message": "Missing practice",
        "level": "a1",
        "exercise_index": 2,
        "scenario_index": 1,
        "turn_index": 3,
        "details": {"exercise_index": 99, "lesson_index": 1, "exercise_id": "ex_missing", "nested": {"evidence": [1, {"deep": True}]}},
    }
    snapshot = {"validation_status": "fail", "summary": {"error_count": 1}, "rule_counts": {"task-practice-missing": 1}, "issues": [issue]}
    payload = TaskMutationResponse.model_validate(
        {
            "ok": False,
            "validation_errors": [issue],
            "cascade_issues": [issue],
        "audit": {"skipped": False, "findings": [issue], "validation_errors": [issue]},
        "validation": {"before": {"greet": snapshot}, "after": {"greet": snapshot}},
        }
    ).model_dump(exclude_unset=True)
    expected = {key: value for key, value in issue.items() if key != "details"}
    expected["details_omitted"] = True
    expected.update(lesson_index=1, exercise_id="ex_missing")
    for items in (
        payload["validation_errors"],
        payload["cascade_issues"],
        payload["audit"]["findings"],
        payload["audit"]["validation_errors"],
        payload["validation"]["before"]["greet"]["issues"],
        payload["validation"]["after"]["greet"]["issues"],
    ):
        assert items == [expected]
    assert "details" in issue  # Projection must not mutate the underlying diagnostic.
    with pytest.raises(ValueError):
        TaskMutationResponse.model_validate({"ok": False, "validation_errors": [{**issue, "surprise": True}]})


def test_replace_task_lessons_over_real_stdio_transport(tmp_path: Path) -> None:
    level = make_valid_level(tmp_path)
    lessons = _task_document("cefr.a1.en.greet")["lessons"]
    lessons[0]["exercises"][0]["explanation"] = "Greet a classmate with hello."

    async def run() -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "openl2.mcp.course_design"],
            env={**os.environ, "OPENL2_MCP_LOG_FILE": str(tmp_path / "mcp.log")},
        )
        async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

            async def call(name: str, args: dict) -> dict:
                Draft202012Validator(tools[name].inputSchema).validate(args)
                result = await client.call_tool(name, args)
                assert not result.isError, result
                Draft202012Validator(tools[name].outputSchema).validate(result.structuredContent)
                return result.structuredContent

            schema = tools["apply_replace_task_lessons"].outputSchema
            assert '"$ref"' not in json.dumps(schema)
            assert_inline_response_budget(schema, name="apply_replace_task_lessons")
            context = {"course": COURSE, "level": LEVEL, "task_id": "cefr.a1.en.greet"}
            args = {**context, "lessons": lessons, "skip_audit": True}
            applied = await call("apply_replace_task_lessons", args)
            assert applied["ok"] and applied["changed_count"] == 1
            saved = {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}
            invalid = json.loads(json.dumps(lessons))
            invalid[0]["exercises"] = []
            rejected = await call("apply_replace_task_lessons", {**args, "lessons": invalid})
            assert not rejected["ok"] and rejected["validation_errors"]
            assert any(issue.get("details_omitted") for issue in rejected["validation_errors"] if isinstance(issue, dict))
            assert saved == {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}
            refactor = await call("begin_task_refactor", {"course": COURSE, "level": LEVEL})
            updated = await call(
                "apply_update_lesson_targets",
                {
                    "course": COURSE,
                    "level": LEVEL,
                "lesson": {"task_id": context["task_id"], "type": "core"},
                    "add_target_refs": ["phone"],
                    "refactor_id": refactor["refactor_id"],
                    "skip_audit": True,
                },
            )
            assert updated["ok"]
            assert updated["lessons"][0]["after"]["target_count"] == 5
            assert updated["validation"]["after"]
            assert updated["refactor"]["refactor_id"] == refactor["refactor_id"]

    asyncio.run(run())
    assert _task_document("cefr.a1.en.greet")["lessons"][0]["exercises"][0]["explanation"] == lessons[0]["exercises"][0]["explanation"]


@pytest.mark.parametrize(
    "schema",
    [
    {"type": "object", "additionalProperties": True},
    {"type": "array", "items": {}},
    {"$ref": "#/$defs/Missing"},
    {"type": "object", "additionalProperties": False, "properties": {"nested": {}}},
    ],
)
def test_schema_guard_rejects_nested_contract_holes(schema: dict) -> None:
    with pytest.raises(TypeError):
        assert_typed_schema(schema, name="example")


def test_json_evidence_has_an_explicit_recursive_schema_and_rejects_objects() -> None:
    adapter = TypeAdapter(JsonValue)
    schema = adapter.json_schema()
    assert_typed_schema(schema, name="evidence")
    value = {"quote": "hello", "positions": [1, 2], "nested": {"checked": True, "score": None}}
    assert adapter.validate_python(value) == value
    with pytest.raises(course_design.ValidationError):
        adapter.validate_python({"not_json": object()})


def test_mcp_rejects_unknown_top_level_arguments_before_execution(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    with pytest.raises(ToolError, match="extra_forbidden"):
        asyncio.run(manager.call_tool("list_tasks", {"course": COURSE, "typo": True}, context=None, convert_result=True))


def test_detailed_authoring_responses_match_advertised_json_schema(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    context = {"course": COURSE, "track": TRACK, "level": LEVEL}
    task_id = "cefr.a1.en.greet"
    lesson = {"task_id": task_id, "type": "core"}
    calls = [
        ("start_authoring_session", {"compact": False}),
        ("list_tasks", {"compact": False}),
        ("list_level_concepts", {}),
        ("find_missing_concepts", {"required_concepts": ["hello", "unknown-word"]}),
        (
            "get_task_authoring_context",
            {
                "task_id": task_id,
                "include_document": True,
                "include_lesson_readiness": True,
                "include_design": True,
                "include_validation_issues": True,
                "include_audit_details": True,
            },
        ),
        ("inspect_task_arc", {"task_id": task_id}),
        ("inspect_lesson", {"lesson": lesson}),
        ("inspect_lesson_readiness", {"lesson": lesson}),
        ("inspect_level_design", {}),
        ("find_available_concepts", {"before_lesson": lesson}),
        ("propose_concept_placement", {"concept_refs": ["concept:greetings.hello"]}),
    ]
    for name, arguments in calls:
        result = asyncio.run(manager.call_tool(name, {**context, **arguments}, context=None, convert_result=True))
        Draft202012Validator(manager._tools[name].output_schema).validate(result.structuredContent)


def test_task_inspection_preserves_private_role_play_instructions(mcp_server: FastMCP, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    document["lessons"] = [
        document["lessons"][0],
        {
        "type": "role_play",
        "modalities": ["reading_writing"],
        "role_play": {
            "title": "Greet a colleague",
            "setting": "Meet your new colleague.",
            "character_name": "Alex",
            "character_role": "colleague",
            "partner_instructions": "Ask one short question at a time.",
            "opening_question": "Hello! What is your name?",
            "goals": ["Introduce yourself.", "Ask your colleague's name."],
            "example_scenario": {
                "id": "ex",
                "title": "Greet a colleague",
                "turns": [
                    {"role": "interlocutor", "text": "Hello! What is your name?"},
                    {"role": "learner", "expect": "Hi, I am Sam. What is your name?", "achieved_goals": ["Introduce yourself.", "Ask your colleague's name."]},
                ],
            },
        },
        },
    ]
    task_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    manager = mcp_server._tool_manager
    result = asyncio.run(
        manager.call_tool(
            "inspect_task_arc",
            {
                "course": COURSE,
                "track": TRACK,
                "level": LEVEL,
                "task_id": "cefr.a1.en.greet",
            },
            context=None,
            convert_result=True,
        )
    )
    Draft202012Validator(manager._tools["inspect_task_arc"].output_schema).validate(result.structuredContent)
    role_play = result.structuredContent["document"]["lessons"][1]["role_play"]
    assert role_play["partner_instructions"] == "Ask one short question at a time."
    assert role_play["setting"] == "Meet your new colleague."


def test_partial_annotation_warning_preserves_spans_in_mcp_response(mcp_server: FastMCP, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    document = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    document["lessons"][0]["exercises"].append(
        {
            "type": "utterance",
            "id": "partial-annotation",
        "annotated_text": "[hello](concept:hello), phone",
        }
    )
    task_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    manager = mcp_server._tool_manager
    result = asyncio.run(
        manager.call_tool(
            "validate_task_material",
            {
                "course": COURSE,
                "track": TRACK,
                "level": LEVEL,
                "task_id": "cefr.a1.en.greet",
            },
            context=None,
            convert_result=True,
        )
    )
    Draft202012Validator(manager._tools["validate_task_material"].output_schema).validate(result.structuredContent)
    warning = next(issue for issue in result.structuredContent["issues"] if issue["rule"] == "task-text-partially-annotated")
    assert warning["severity"] == "WARN"
    assert warning["details"]["annotation_gaps"] == [
        {
            "text": "phone",
            "start": 7,
            "end": 12,
        "candidate_concept_refs": [concept_ref(level_dir, "phone")],
        }
    ]
    error = next(issue for issue in result.structuredContent["issues"]
                 if issue["rule"] == "task-text-unannotated-span"
                 and issue["details"].get("exercise_index") == 3)
    assert error["severity"] == "ERROR"
    assert error["details"]["unannotated_spans"] == [{"text": "phone", "start": 7, "end": 12}]


def test_batch_round_trip_through_registered_mcp_schema(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    manager = mcp_server._tool_manager
    context = {"course": COURSE, "track": TRACK, "level": LEVEL}
    prepared = asyncio.run(
        manager.call_tool(
            "prepare_refactor_operations",
            {
                **context,
                "operations": [{"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "Greet a new colleague."}],
            },
            context=None,
            convert_result=True,
        )
    )
    Draft202012Validator(manager._tools["prepare_refactor_operations"].output_schema).validate(prepared.structuredContent)
    arguments = {**context, "batch_ids": [prepared.structuredContent["batch_id"]]}
    preview = asyncio.run(manager.call_tool("apply_refactor_batch", arguments, context=None, convert_result=True))
    payload = preview.structuredContent
    Draft202012Validator(manager._tools["apply_refactor_batch"].output_schema).validate(payload)
    assert payload["ok"] is True
    applied = asyncio.run(
        manager.call_tool(
            "apply_refactor_batch",
            {
                **arguments,
                "mode": "apply",
                "preview_token": payload["preview_token"],
            },
            context=None,
            convert_result=True,
        )
    )
    Draft202012Validator(manager._tools["apply_refactor_batch"].output_schema).validate(applied.structuredContent)
    assert applied.structuredContent["ok"] is True


def test_refactor_preview_reports_stale_annotation_ref_without_writing(mcp_server: FastMCP, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    before = {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}
    manager = mcp_server._tool_manager
    context = {"course": COURSE, "track": TRACK, "level": LEVEL}
    prepared = asyncio.run(
        manager.call_tool(
            "prepare_refactor_exercises",
            {
        **context,
                "operations": [
                    {
            "op": "add_lesson_exercise",
            "lesson": {"task_id": "cefr.a1.en.greet", "type": "core"},
            "exercise": {
                            "id": "ex_stale_ref",
                            "type": "utterance",
                            "text": "Hello.",
                "annotated_text": "[Hello](concept:obsolete-inventory-key).",
            },
                    }
                ],
            },
            context=None,
            convert_result=True,
        )
    )
    result = asyncio.run(
        manager.call_tool(
            "apply_refactor_batch",
            {
                **context,
                "batch_ids": [prepared.structuredContent["batch_id"]],
            },
            context=None,
            convert_result=True,
        )
    )
    payload = result.structuredContent
    Draft202012Validator(manager._tools["apply_refactor_batch"].output_schema).validate(payload)
    assert payload["ok"] is False
    assert not payload.get("preview_token")
    assert "obsolete-inventory-key" in payload["validation_errors"][0]
    assert "ex_stale_ref" in payload["validation_errors"][0]
    assert before == {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}


def test_prepared_audit_objects_have_typed_bodies_for_every_scope(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    tool = manager._tools["prepare_audit_checks"]
    for scope in ("concept", "skill", "concept_set", "skill_cluster", "task", "vocab_pack", "level", "course"):
        result = asyncio.run(
            manager.call_tool(
                "prepare_audit_checks",
                {
                    "course": COURSE,
                    "level": LEVEL,
                    "scope": scope,
                    "limit": 2,
                    "only_needing_review": False,
                },
                context=None,
                convert_result=True,
            )
        )
        Draft202012Validator(tool.output_schema).validate(result.structuredContent)
        if scope in {"skill", "task", "level", "course"}:
            assert result.structuredContent["checks"]


def test_input_compaction_preserves_validation_and_rejects_oversized_contracts() -> None:
    original = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "values": {
                "type": "array",
                "items": {"$ref": "#/$defs/" + "LongName" * 700},
            }
        },
        "$defs": {"LongName" * 700: {"type": "string"}},
    }
    compact = compact_input_schema(original, name="example")
    assert client_input_schema_size(compact) < 5000
    for value in ({"values": ["x"]}, {"values": [3]}, {"extra": True}):
        assert Draft202012Validator(original).is_valid(value) == Draft202012Validator(compact).is_valid(value)
    huge = {"type": "object", "additionalProperties": False, "properties": {f"property_{i}": {"type": "string"} for i in range(500)}}
    with pytest.raises(TypeError, match="split the tool"):
        compact_input_schema(huge, name="oversized")


def test_prepared_batches_are_immutable_ordered_and_do_not_write(tmp_path: Path) -> None:
    level = make_valid_level(tmp_path)
    before = {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}
    first_op = {"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "First outcome"}
    first = course_design.prepare_refactor_operations(COURSE, LEVEL, [first_op])
    first_op["outcome"] = "Mutated client input"
    second = course_design.prepare_refactor_operations(
        COURSE,
        LEVEL,
        [
        {"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "Final outcome"},
        ],
    )
    assert before == {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}
    args = {"course": COURSE, "level": LEVEL, "batch_ids": [first["batch_id"], second["batch_id"]]}
    preview = course_design.apply_refactor_batch(**args)
    assert "First outcome" in preview["summaries"][0]
    applied = course_design.apply_refactor_batch(**args, mode="apply", preview_token=preview["preview_token"])
    assert applied["ok"]
    assert _task_document("cefr.a1.en.greet")["outcome"] == "Final outcome"


def test_prepared_batches_reject_invalid_handles_and_wrong_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    prepared = course_design.prepare_refactor_operations(
        COURSE,
        LEVEL,
        [
        {"op": "set_task_outcome", "task_id": "cefr.a1.en.greet", "outcome": "Updated outcome"},
        ],
    )
    batch_id = prepared["batch_id"]
    for ids, message in (([], "at least one"), ([batch_id, batch_id], "duplicates"), (["batch:unknown"], "Unknown or expired")):
        with pytest.raises(ValueError, match=message):
            course_design.apply_refactor_batch(COURSE, LEVEL, ids)
    stored = course_design._PREPARED_REFACTOR_BATCHES[batch_id]
    with monkeypatch.context() as wrong_course:
        wrong_course.setattr(
            course_design, "_context_payload", lambda *args: {"course": "other", "level": LEVEL, "track": TRACK},
        )
        with pytest.raises(ValueError, match="different course"):
            course_design.apply_refactor_batch(COURSE, LEVEL, [batch_id])
    monkeypatch.setattr(course_design, "monotonic", lambda: stored.expires_at + 1)
    with pytest.raises(ValueError, match="Unknown or expired"):
        course_design.apply_refactor_batch(COURSE, LEVEL, [batch_id])
    assert course_design.discard_refactor_batches([batch_id])["discarded_batch_ids"] == [batch_id]


def test_batch_response_inlining_keeps_all_issue_addresses_without_recursive_evidence(mcp_server: FastMCP) -> None:
    schema = mcp_server._tool_manager._tools["apply_refactor_batch"].output_schema
    assert "$defs" not in schema
    assert '"$ref"' not in json.dumps(schema)
    assert '"details"' not in json.dumps(schema)
    result = course_design._compact_refactor_response(
        {
            "validation_errors": [
                {
                    "rule": "example",
                    "message": "Missing target",
                    "subject_id": "task",
                    "exercise_index": 2,
        "details": {"deep": {"evidence": [1, 2]}},
                }
            ]
        },
        report_context=(COURSE, TRACK, LEVEL, "/test"),
    )
    assert result["validation_errors"][0] == {
        "rule": "example",
        "message": "Missing target",
        "subject_id": "task",
        "exercise_index": 2,
    }
    recursive = {"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}
    with pytest.raises(TypeError, match="recursive"):
        inline_schema_refs(recursive)


def test_mixed_prepared_batches_over_real_stdio_transport(tmp_path: Path) -> None:
    level = make_valid_level(tmp_path)
    initial = {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}

    async def run() -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "openl2.mcp.course_design"],
            env={**os.environ, "OPENL2_MCP_LOG_FILE": str(tmp_path / "mcp.log")},
        )
        async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            listing = await client.list_tools()
            tools = {tool.name: tool for tool in listing.tools}
            for tool in tools.values():
                assert_typed_schema(tool.inputSchema, name=tool.name)
                assert client_input_schema_size(tool.inputSchema) <= 5000
                assert_typed_schema(tool.outputSchema, name=tool.name)
            context = {"course": COURSE, "level": LEVEL}

            async def call(name: str, args: dict) -> dict:
                Draft202012Validator(tools[name].inputSchema).validate(args)
                result = await client.call_tool(name, args)
                assert not result.isError, result
                Draft202012Validator(tools[name].outputSchema).validate(result.structuredContent)
                return result.structuredContent

            task = await call(
                "prepare_refactor_operations",
                {
                    **context,
                    "operations": [
                        {
                            "op": "set_task_outcome",
                            "task_id": "cefr.a1.en.greet",
                            "outcome": "Greet a colleague.",
                        }
                    ],
                },
            )
            exercise = await call(
                "prepare_refactor_exercises",
                {
                    **context,
                    "operations": [
                        {
                            "op": "add_lesson_exercise",
                            "lesson": {"task_id": "cefr.a1.en.greet", "type": "core"},
                            "exercise": {
                                "id": "ex_transport",
                                "type": "utterance",
                                "text": "Hello!",
                                "annotated_text": "[Hello](concept:hello)!",
                            },
                        }
                    ],
                },
            )
            assert initial == {str(path): path.read_bytes() for path in level.rglob("*") if path.is_file()}
            args = {**context, "batch_ids": [task["batch_id"], exercise["batch_id"]]}
            preview = await call("apply_refactor_batch", args)
            assert preview["ok"] and preview["operation_count"] == 2
            page = await call(
                "inspect_refactor_preview",
                {
                    **context,
                    "report_id": preview["report_id"],
                    "section": "audit_checks",
                    "limit": 1,
                },
            )
            assert page["count"] == preview["audit_impact"]["check_count"]
            assert page["returned_count"] == 1 and page["has_more"]
            reversed_args = {
                **args,
                "batch_ids": list(reversed(args["batch_ids"])),
                "mode": "apply",
                "preview_token": preview["preview_token"],
            }
            rejected = await call("apply_refactor_batch", reversed_args)
            assert not rejected["ok"]
            applied = await call("apply_refactor_batch", {**args, "mode": "apply", "preview_token": preview["preview_token"]})
            assert applied["ok"] and applied["changed_count"] == 1
            stale = await call("apply_refactor_batch", {**args, "mode": "apply", "preview_token": preview["preview_token"]})
            assert not stale["ok"]
            discarded = await call("discard_refactor_previews", {"report_ids": [preview["report_id"]]})
            assert discarded["discarded_report_ids"] == [preview["report_id"]]

    asyncio.run(run())
    document = _task_document("cefr.a1.en.greet")
    assert document["outcome"] == "Greet a colleague."
    assert any(exercise.get("id") == "ex_transport" for exercise in document["lessons"][0]["exercises"])


def test_response_budget_rejects_client_unknown_fallback() -> None:
    huge = {
        "type": "object",
        "additionalProperties": False,
        "properties": {f"field_{index}": {"type": "string", "description": "Long guidance " * 200} for index in range(20)},
    }
    with pytest.raises(TypeError, match="budget"):
        assert_inline_response_budget(huge, name="oversized")


def test_failed_refactor_report_is_bounded_addressable_and_immutable(mcp_server: FastMCP, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level_dir = make_level(tmp_path)
    initial = {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}
    lessons = _task_document("cefr.a1.en.greet")["lessons"]
    lessons[0]["exercises"][0]["id"] = "ex_original"
    lessons[1]["scenario"]["id"] = "scenario_original"
    for index in range(16):
        lessons[0]["exercises"].append(
            {
                "id": f"ex_missing_{index}",
                "type": "utterance",
                "text": "Hello.",
                "annotated_text": "Hello.",
            }
        )
    lessons[1]["scenario"]["turns"][0]["annotated_text"] = "Hello."
    result = apply_refactor_batch(
        course=COURSE,
        level=LEVEL,
        operations=[
            {
                "op": "replace_task_lessons",
                "task_id": "cefr.a1.en.greet",
                "lessons": lessons,
            }
            ],
    )
    assert not result["ok"]
    assert initial == {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}
    schema = mcp_server._tool_manager._tools["apply_refactor_batch"].output_schema
    Draft202012Validator(schema).validate(result)
    material = result["validation"]["task_material"]
    assert len(material["issues"]) == 5
    assert material["issues_omitted_count"] == material["issue_count"] - 5
    assert sum(material["rule_counts"].values()) == material["issue_count"]
    assert result["validation"]["prerequisites"]["issues"] == []
    assert "design" not in result and "design_summary" in result
    assert "check_ids_by_scope" not in result["audit_impact"]
    assert len(result["schedule_diff"]["changed_positions"]) <= 5
    args = dict(course=COURSE, level=LEVEL, report_id=result["report_id"])
    rows = []
    offset = 0
    while True:
        page = course_design.inspect_refactor_preview(**args, offset=offset, limit=4)
        Draft202012Validator(mcp_server._tool_manager._tools["inspect_refactor_preview"].output_schema).validate(page)
        rows.extend(page["items"])
        if not page["has_more"]:
            break
        offset = page["next_offset"]
    assert len(rows) == material["issue_count"]
    missing = [row for row in rows if row["rule"] == "task-sentence-unannotated"]
    assert len(missing) == 17
    by_exercise = {row["exercise_id"]: row for row in missing if "exercise_id" in row}
    assert by_exercise["ex_missing_0"]["source_pointer"] == "/lessons/0/exercises/2"
    scenario = next(row for row in missing if "scenario_id" in row)
    assert scenario["source_pointer"] == "/lessons/1/scenario/turns/0"
    assert scenario["lesson"]["type"] == "perform"
    filtered = course_design.inspect_refactor_preview(**args, rule="task-sentence-unannotated", task_id="cefr.a1.en.greet", limit=50)
    assert filtered["items"] == missing
    # The report retains the proposed addresses even after source changes.
    (level_dir / "tasks" / "greet.yaml").write_text("changed after preview")
    assert course_design.inspect_refactor_preview(**args, rule="task-sentence-unannotated", limit=50)["items"] == missing
    for invalid in ({"offset": -1}, {"limit": 0}, {"limit": 51}, {"section": "summaries", "rule": "example"}):
        with pytest.raises(ValueError):
            course_design.inspect_refactor_preview(**args, **invalid)
    stored = course_design._REFACTOR_PREVIEW_REPORTS[result["report_id"]]
    with monkeypatch.context() as wrong_course:
        wrong_course.setattr(
            course_design, "_context_payload", lambda *args: {"course": "other", "track": TRACK, "level": LEVEL},
        )
        with pytest.raises(ValueError, match="different course"):
            course_design.inspect_refactor_preview(**args)
    monkeypatch.setattr(course_design, "monotonic", lambda: stored.expires_at + 1)
    with pytest.raises(ValueError, match="expired"):
        course_design.inspect_refactor_preview(**args)
    assert course_design.discard_refactor_previews([result["report_id"]])["discarded_report_ids"] == [result["report_id"]]


def test_refactor_report_retains_every_omitted_section(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    issues = [
        {
            "rule": "example",
            "message": str(index),
            "subject_id": "cefr.a1.en.greet",
            "subject_type": "task",
            "severity": "WARN",
            "level": LEVEL,
        }
        for index in range(9)
    ]
    result = course_design._compact_refactor_response(
        {
            "audit": {"findings": issues, "validation_errors": issues},
            "audit_impact": {"check_count": 9, "counts_by_scope": {"task": 9}, "check_ids_by_scope": {"task": list(map(str, range(9)))}},
            "summaries": list(map(str, range(9))),
            "changed": list(map(str, range(9))),
            "validation_errors": list(map(str, range(9))),
        },
        report_context=(COURSE, TRACK, LEVEL, str(level_dir.resolve())),
    )
    for section, count in result["omitted_counts"].items():
        page = course_design.inspect_refactor_preview(COURSE, LEVEL, result["report_id"], section=section)
        assert page["count"] == 9
        assert count == (9 if section == "audit_checks" else 4)
    course_design._REFACTOR_PREVIEW_REPORTS.clear()
    with pytest.raises(ValueError, match="expired"):
        course_design.inspect_refactor_preview(COURSE, LEVEL, result["report_id"])


def test_refactor_report_capacity_rejects_before_apply_and_prunes_expired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level_dir = make_level(tmp_path)
    prepared = course_design.prepare_refactor_operations(
        COURSE,
        LEVEL,
        [
            {
                "op": "set_task_outcome",
                "task_id": "cefr.a1.en.greet",
                "outcome": "Greet a colleague.",
            }
        ],
    )
    args = dict(course=COURSE, level=LEVEL, batch_ids=[prepared["batch_id"]])
    preview = course_design.apply_refactor_batch(**args)
    before = (level_dir / "tasks" / "greet.yaml").read_bytes()
    monkeypatch.setattr(course_design, "_REFACTOR_REPORT_LIMIT", 1)
    with pytest.raises(ValueError, match="capacity"):
        course_design.apply_refactor_batch(**args, mode="apply", preview_token=preview["preview_token"])
    assert (level_dir / "tasks" / "greet.yaml").read_bytes() == before
    monkeypatch.setattr(course_design, "monotonic", lambda: course_design._REFACTOR_PREVIEW_REPORTS[preview["report_id"]].expires_at + 1)
    course_design._prune_refactor_reports()
    assert not course_design._REFACTOR_PREVIEW_REPORTS


@pytest.mark.parametrize("name", ["validate_task_material", "validate_task_prerequisites"])
def test_task_validation_diagnostics_fit_client_without_recursive_json(mcp_server: FastMCP, name: str) -> None:
    schema = mcp_server._tool_manager._tools[name].output_schema
    assert "$defs" not in schema
    assert '"$ref"' not in json.dumps(schema)
    assert_typed_schema(schema, name=name)
    assert_inline_response_budget(schema, name=name)
    issues = next(branch for branch in schema["properties"]["issues"]["anyOf"] if branch.get("type") == "array")
    details = issues["items"]["properties"]["details"]
    assert details["additionalProperties"] is False
    assert {"first_attached_task", "practice_exercises", "filler_concept_refs", "missing_slot_count", "lesson_type"} <= set(details["properties"])


@pytest.mark.parametrize(
    "details",
    [
    {"new_untyped_field": {"nested": [1, 2]}},
    {"concept_ref": {"arbitrary": "object"}},
    {"practice_exercises": [{"exercise_index": 1, "nested": {"unknown": True}}]},
    {"allowed_concept_sets": [{"not": "a string"}]},
    {"material_kind": "not_a_task_surface"},
    ],
)
def test_task_diagnostic_details_reject_unknown_fields_and_wrong_nested_types(details: dict) -> None:
    with pytest.raises(course_design.ValidationError):
        TaskDiagnosticDetails.model_validate(details)


def test_task_validation_diagnostics_over_real_stdio_preserve_nonempty_details(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    document = yaml.safe_load(task_path.read_text())
    core = document["lessons"][0]
    core["concepts"].append("phone")
    core["exercises"][0]["annotated_text"] = "Hello."
    core["exercises"].extend(
        [
        {"type": "utterance", "text": "My phone.", "annotated_text": "My [phone](concept:phone)."},
        {"type": "utterance", "text": "My email.", "annotated_text": "My [email](concept:email)."},
        ]
    )
    write_yaml(task_path, yaml.safe_dump(document))
    write_yaml(level_dir / "tasks.yaml", "tasks: [cefr.a1.en.greet, cefr.a1.en.future]\n")
    write_yaml(
        level_dir / "tasks" / "future.yaml",
        yaml.safe_dump(
            {
                "task": "cefr.a1.en.future",
                "outcome": "Share an email address.",
                "lessons": [
                    {
                        "title": "Hello.",
                        "type": "core",
                        "concepts": ["email"],
                        "exercises": [
                {"type": "utterance", "text": "Your email.", "annotated_text": "Your [email](concept:email)."},
        ],
                    },
                    document["lessons"][1],
                ],
            }
        ),
    )
    args = {"course": COURSE, "level": LEVEL, "task_id": "cefr.a1.en.greet"}
    expected = {name: getattr(course_design, name)(**args) for name in ("validate_task_material", "validate_task_prerequisites")}
    before = {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}

    async def run() -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "openl2.mcp.course_design"],
            env={**os.environ, "OPENL2_MCP_LOG_FILE": str(tmp_path / "mcp.log")},
        )
        async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            for name, original in expected.items():
                result = await client.call_tool(name, args)
                assert not result.isError, result
                payload = result.structuredContent
                Draft202012Validator(tools[name].outputSchema).validate(payload)
                assert payload == original  # No detail keys, nested values, or diagnostic counts were dropped.
                assert payload["error_count"] > 0 and payload["issues"]
                prerequisite = next(issue for issue in payload["issues"] if issue["rule"] == "task-order-prerequisite")
                assert prerequisite["details"]["first_attached_task"] == "cefr.a1.en.future"
                if name == "validate_task_material":
                    annotation = next(issue for issue in payload["issues"] if issue["rule"] == "task-sentence-unannotated")
                    assert annotation["details"]["material_kind"] == "exercise"
                    assert annotation["details"]["text_preview"] == "Hello."

    asyncio.run(run())
    assert before == {str(path): path.read_bytes() for path in level_dir.rglob("*") if path.is_file()}




def test_communicative_expression_coverage_diagnostics_report_missing_recall_models(mcp_server: FastMCP, tmp_path: Path) -> None:
    level = make_level(tmp_path)
    inventory_path = level.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    group = inventory["concept_sets"][0]
    group.pop("skill")
    group["concepts"][0].update(kind="communicative_expression", sense="greet someone")
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_path = level / "tasks" / "greet.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["exercises"] = []
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    manager = mcp_server._tool_manager
    result = asyncio.run(
        manager.call_tool(
            "validate_task_material",
            {
                "course": COURSE,
                "level": LEVEL,
                "task_id": "cefr.a1.en.greet",
            },
            context=None,
            convert_result=True,
        )
    )
    payload = result.structuredContent
    Draft202012Validator(manager._tools["validate_task_material"].output_schema).validate(payload)
    issue = next(issue for issue in payload["issues"] if issue["rule"] == "task-communicative-expression-practice-missing")
    assert issue["severity"] == "ERROR"
    assert issue["details"]["concept_ref"] == concept_ref(level, "hello")




def test_shared_concept_set_kinds_cross_mcp_schema_authoring_and_readback(mcp_server: FastMCP, tmp_path: Path) -> None:
    level = make_empty_target_level(tmp_path)
    manager = mcp_server._tool_manager

    def call(name: str, args: dict) -> dict:
        tool = manager._tools[name]
        Draft202012Validator(tool.parameters).validate(args)
        result = asyncio.run(manager.call_tool(name, args, context=None, convert_result=True))
        assert isinstance(result, CallToolResult)
        assert result.isError is not True, result
        Draft202012Validator(tool.output_schema).validate(result.structuredContent)
        return result.structuredContent

    context = {"course": COURSE, "track": TRACK}
    before = call("get_course_inventory", context)
    sets = [
        {"name": "Travel", "kind": "lexical", "concepts": [{"text": "bus", "sense": "a vehicle carrying passengers", "pos": "noun"}]},
        {"name": "Greetings", "kind": "communicative_expression", "concepts": [{"text": "hello", "sense": "greet someone"}]},
        {
            "name": "Past tense",
            "kind": "skill",
            "skill": {"name": "Form the regular past tense", "type": "morphology"},
            "concepts": [{"text": "walked"}],
        },
        {"name": "Written forms", "kind": "orthography", "concepts": [{"text": "é"}]},
    ]
    applied = call(
        "apply_replace_course_inventory",
        {**context, "language": "en", "concept_sets": sets, "expected_content_hash": before["content_hash"]},
    )
    assert applied["ok"], applied
    inventory = call("get_course_inventory", {**context, "include_compiled": True})
    assert [s["kind"] for s in inventory["source"]["concept_sets"]] == [s["kind"] for s in sets]
    assert {c["kind"] for c in inventory["compiled"]["concepts"]} == {"lexical", "communicative_expression", "orthography"}
    assert inventory["compiled"]["skills"][0]["concepts"][0]["kind"] == "skill"
    inventory_path = level.parent / "concepts.yaml"
    saved = yaml.safe_load(inventory_path.read_text())
    assert [s["kind"] for s in saved["concept_sets"]] == [s["kind"] for s in sets]
    assert all("kind" not in c for s in saved["concept_sets"] for c in s["concepts"])

    added = call(
        "apply_add_course_concept_set_members",
        {
            **context,
            "concept_set": "Travel",
            "concepts": [{"text": "train", "sense": "connected railway carriages", "pos": "noun"}],
            "expected_content_hash": inventory["content_hash"],
        },
    )
    assert added["ok"], added
    after = call("get_course_inventory", {**context, "include_compiled": True})
    assert {c["text"] for c in after["compiled"]["concepts"] if c["kind"] == "lexical"} == {"bus", "train"}
    before_invalid = inventory_path.read_bytes()
    rejected = call(
        "apply_add_course_concept_set_members",
        {
            **context,
            "concept_set": "Travel",
            "concepts": [{"kind": "communicative_expression", "text": "please", "sense": "make a polite request"}],
            "expected_content_hash": after["content_hash"],
        },
    )
    assert not rejected["ok"], rejected
    assert inventory_path.read_bytes() == before_invalid


def test_placement_recognizes_vocabulary_from_concept_kind(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    lexical = course_design.propose_concept_placement("cefr", "a1", [concept_ref(level_dir, "phone")])
    grammar = course_design.propose_concept_placement("cefr", "a1", [concept_ref(level_dir, "hello")])
    assert lexical["all_lexical"] is True
    assert grammar["all_lexical"] is False


def test_material_review_only_renders_the_requested_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    query = dict(course=COURSE, track=TRACK, level=LEVEL, task_id="cefr.a1.en.greet")
    full = review_tools.render_course_material(**query, limit=50)
    assert full.total > 1
    exercise = Mock(wraps=review_tools.preview_exercise)
    lesson = Mock(wraps=review_tools.preview_integrative_lesson)
    monkeypatch.setattr(review_tools, "preview_exercise", exercise)
    monkeypatch.setattr(review_tools, "preview_integrative_lesson", lesson)
    page = review_tools.render_course_material(**query, limit=1, offset=1)
    assert page.items == full.items[1:2]
    assert page.total == full.total
    assert page.next_offset == (2 if full.total > 2 else None)
    assert exercise.call_count + lesson.call_count == 1
    first_id = full.items[0].exercise_id
    assert first_id
    past_end = review_tools.render_course_material(**query, exercise_id=first_id, offset=1)
    assert past_end.total == 1 and past_end.items == [] and past_end.next_offset is None
    assert exercise.call_count + lesson.call_count == 1
    with pytest.raises(KeyError, match="Unknown exercise"):
        review_tools.render_course_material(**query, exercise_id="missing", offset=1)


def test_material_review_transport_and_audit_use_same_markdown(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    arguments = {"course": COURSE, "track": TRACK, "level": LEVEL, "task_id": "cefr.a1.en.greet"}
    rendered = asyncio.run(manager.call_tool("render_course_material", arguments, context=None, convert_result=True))
    payload = rendered.structuredContent
    Draft202012Validator(manager._tools["render_course_material"].output_schema).validate(payload)
    assert rendered.content == []
    assert payload["mutated"] is False
    assert payload["returned"] > 0
    first = next(item for item in payload["items"] if item.get("exercise_id"))
    prepared = asyncio.run(manager.call_tool(
        "prepare_audit_checks", {**arguments, "scope": "task"}, context=None, convert_result=True,
    ))
    Draft202012Validator(manager._tools["prepare_audit_checks"].output_schema).validate(prepared.structuredContent)
    exercise_obj = next(obj for obj in prepared.structuredContent["checks"][0]["content"]["objects"] if obj["object"] == "exercise")
    review = exercise_obj["review_markdown"]
    assert review == first["markdown"]
    assert "**Example:**" in review
    assert "**Instruction:**" not in review
    targets = first["reviewer_metadata"]["declared_teaching_targets"]
    declarations = exercise_obj["value"]["presentation_concepts"]
    assert [target["ref"] for target in targets] == declarations
    assert targets[0]["text"].lower() == "hello"
    assert targets[0]["kind"] == "skill"
    assert targets[0]["skill"] == "Greetings"
    assert all("reviewer_metadata" not in item for item in payload["items"] if item["markdown"].startswith("### Utterance"))
    schema = manager._tools["render_course_material"].parameters
    assert client_input_schema_size(schema) < 5000
    with pytest.raises(ToolError):
        asyncio.run(manager.call_tool("render_course_material", {**arguments, "limit": 51}, context=None))


def test_listening_budget_counts_both_tasks():
    lesson = dict(type="listening", title="At the café", name="order",
                  speakers=[dict(id="a", name="Alice", voice_gender="female")],
                  cues=[dict(id=str(i), speaker="a", text="A coffee, please.") for i in range(6)],
                  comprehension_questions=[dict(question="What drink?", reference_answer="Coffee")])
    with pytest.raises(ValueError, match="combined"):
        course_design.ListeningTaskLesson.model_validate(lesson)
    lesson["cues"][0]["transcribe"] = False
    assert course_design.ListeningTaskLesson.model_validate(lesson).cues[0].transcribe is False


def test_set_listening_preserves_core_and_integrative_lesson(tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    before = _task_document("cefr.a1.en.greet")["lessons"]
    result = course_design.apply_set_listening_lesson(
        course=COURSE, track=TRACK, level=LEVEL, task_id="cefr.a1.en.greet",
        lesson={"type": "listening", "name": "heard-greeting", "title": "A greeting",
            "speakers": [{"id": "a", "name": "Alex", "voice_gender": "female"},
                         {"id": "b", "name": "Sam", "voice_gender": "female"}],
            "cues": [{"id": "a-hello", "speaker": "a", "annotated_text": "[Hello](concept:hello)."},
                     {"id": "b-hello", "speaker": "b", "annotated_text": "[Hello](concept:hello)."}],
            "comprehension_questions": []}, auto_annotate=False)
    assert result["ok"], result
    after = _task_document("cefr.a1.en.greet")["lessons"]
    assert [lesson for lesson in after if lesson["type"] != "listening"] == before
    assert after[1]["name"] == "heard-greeting"
    inspected = course_design.inspect_lesson(course=COURSE, track=TRACK, level=LEVEL,
        lesson={"task_id": "cefr.a1.en.greet", "type": "listening", "name": "heard-greeting"})
    assert inspected["key"] == "cefr.a1.en.greet#listening:heard-greeting"
    assert inspected["lesson"]["speakers"][1]["voice_gender"] == "female"


def test_progression_pages_share_evidence_only_in_one_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_level(tmp_path)
    compile_level = Mock(wraps=compile_level_export)
    resolve_units = Mock(wraps=presentation_review.resolve_task_introduction_units)
    monkeypatch.setattr(presentation_review, "compile_level_export", compile_level)
    monkeypatch.setattr(presentation_review, "resolve_task_introduction_units", resolve_units)

    @build_session
    def review() -> None:
        first = presentation_review.render_presentation_progression(COURSE, TRACK, LEVEL, limit=1)
        resolutions = resolve_units.call_count
        assert resolutions > 0
        original = first.items[0].markdown
        first.items[0].markdown = "caller edit"
        reread = presentation_review.render_presentation_progression(COURSE, TRACK, LEVEL, limit=1)
        assert reread.items[0].markdown == original
        second = presentation_review.render_presentation_progression(
            COURSE, TRACK, LEVEL, offset=1, expected_content_hash=first.content_hash,
        )
        assert second.total == first.total
        assert first.returned + second.returned == first.total
        assert resolve_units.call_count == resolutions
        with pytest.raises(ValueError, match="source changed"):
            presentation_review.render_presentation_progression(COURSE, TRACK, LEVEL, expected_content_hash="stale")

    review()
    assert compile_level.call_count == 1
    review()
    assert compile_level.call_count == 2


def test_presentation_progression_transport(mcp_server: FastMCP, tmp_path: Path) -> None:
    make_level(tmp_path)
    manager = mcp_server._tool_manager
    tool = manager._tools["render_presentation_progression"]
    result = asyncio.run(manager.call_tool("render_presentation_progression", {
        "course": COURSE, "track": TRACK, "through_level": LEVEL, "limit": 1,
    }, context=None, convert_result=True))
    payload = result.structuredContent
    Draft202012Validator(tool.output_schema).validate(payload)
    assert result.content == []
    assert payload["mutated"] is False
    assert payload["levels"] == [LEVEL]
    assert payload["returned"] == 1
    assert payload["items"][0]["teaching_targets"]
    assert "instruction_language" in payload
    assert client_input_schema_size(tool.parameters) < 5000
    for invalid in ({"limit": 51}, {"expected_content_hash": "stale"}):
        with pytest.raises(ToolError):
            asyncio.run(manager.call_tool("render_presentation_progression", {
                "course": COURSE, "track": TRACK, **invalid,
            }, context=None))


def test_refactor_persisted_baseline_preserves_uncovered_span_whitespace(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    task_path = level_dir / "tasks" / "greet.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["exercises"][0].update(text="Well hello.", annotated_text="Well [hello](concept:hello).")
    listening = {
        "type": "listening", "name": "greeting", "title": "Hear a greeting",
        "speakers": [{"id": "friend", "name": "Friend", "voice_gender": "female"}],
        "cues": [{"id": "cue", "speaker": "friend", "text": "Hello!", "annotated_text": "[Hello](concept:hello)!"}],
    }
    task["lessons"].insert(1, listening)
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    started = begin_task_refactor(course=COURSE, track=TRACK, level=LEVEL)
    replacement = deepcopy(listening)
    replacement["cues"][0].update(text="Hello.", annotated_text="[Hello](concept:hello).")
    operations = [{"op": "replace_media_lesson", "task_id": "cefr.a1.en.greet", "lesson_index": 1, "lesson": replacement}]
    preview = apply_refactor_batch(course=COURSE, track=TRACK, level=LEVEL, operations=operations, refactor_id=started["refactor_id"])
    assert preview["ok"], preview
    assert preview["validation"]["new_error_count"] == 0
    assert any(issue["message"] == "Well " for issue in preview["validation"]["task_material"]["issues"])
    replacement["cues"][0].update(text="Other hello.", annotated_text="Other [hello](concept:hello).")
    rejected = apply_refactor_batch(course=COURSE, track=TRACK, level=LEVEL, operations=operations, refactor_id=started["refactor_id"])
    assert not rejected["ok"]
    assert rejected["validation"]["new_error_count"] > 0


def test_annotation_only_batch_compares_visible_text_and_exact_existing_findings():
    before = {"lessons": [{"type": "core", "annotated_text": "[Hello](concept:hello)!"}]}
    after = {"lessons": [{"type": "core", "annotated_text": "[Hello](concept:another)!"}]}
    assert course_design._same_content_without_annotations(before, after)
    assert not course_design._same_content_without_annotations(before, {"lessons": []})
    assert not course_design._same_content_without_annotations(before, {"lessons": [{"type": "core", "annotated_text": "Hello?"}]})
    assert not course_design._same_content_without_annotations(before, {"lessons": [{"type": "perform", "annotated_text": "Hello!"}]})
    occurrence = {"concept_ref": "concept:greeting", "segments": [{"start": 0, "end": 5, "text": "Hello"}]}
    explicit = {"annotated_text": "Hello!", "concept_occurrences": [occurrence]}
    nested = {"annotated_text": "[Hello](concept:greeting)!", "concept_occurrences": []}
    assert course_design._same_content_without_annotations(explicit, nested)
    assert not course_design._same_content_without_annotations(explicit, {**nested, "annotated_text": "Goodbye!"})

    def issue(field, message):
        return course_design.ValidationIssue("ERROR", "task-derivation-test", "task.yaml#" + field, message, {"task_id": "t"})

    prior = issue("turn1", "missing filler")
    moved = issue("turn2", "missing filler")
    different = issue("turn1", "wrong filler")
    assert course_design._annotation_repair_errors([prior], [prior, prior, moved, different]) == [prior, moved, different]

    def at_exercise(exercise, start):
        return course_design.ValidationIssue(
            "ERROR", "task-derivation-unmatched_dependency", "task.yaml", "missing verb",
            {"task_id": "t", "address": {"exercise_id": exercise, "field": "annotated_text"}, "start": start},
        )

    original = at_exercise("first", 0)
    elsewhere = at_exercise("second", 0)
    other_token = at_exercise("first", 5)
    assert course_design._annotation_repair_errors([original], [elsewhere, other_token]) == [elsewhere, other_token]


def test_perform_edit_only_retains_exact_closure_errors_on_unchanged_material():
    def error(lesson, turn=None, message="missing article"):
        details = {"address": {"lesson_type": lesson, "turn_index": turn}}
        return course_design.ValidationIssue("ERROR", "task-derivation-unprepared_concept", "task.yaml", message, details)

    exercise, edited, same = error("core"), error("perform", 0), error("perform", 1)
    new = error("perform", 1, "missing verb")
    task_error = course_design.ValidationIssue("ERROR", "task-practice-missing", "task.yaml", "missing practice")
    assert course_design._new_dialogue_errors(
        [exercise, edited, same, task_error], [exercise, edited, same, same, new, task_error], {1},
    ) == [edited, same, new, task_error]


def test_lesson_replacement_requires_clean_edits_and_guards_later_lessons():
    def error(task, field, message):
        return course_design.ValidationIssue(
            "ERROR", "task-derivation-unprepared_concept", f"{task}.yaml#{field}", message, {"task_id": task},
        )

    edited = error("first", "ex1", "missing verb")
    previous = error("later", "ex2", "missing noun")
    moved = error("later", "ex3", "missing noun")
    changed = error("later", "ex2", "missing verb")
    actual = course_design._downstream_lesson_errors(
        [edited, previous], [edited, previous, previous, moved, changed],
        edited=("first",), downstream=("later",),
    )
    assert actual == [edited, previous, moved, changed]

    address = course_design.TextLocation(level="a2", task_id="first", lesson_type="core", exercise_id="kept")
    old = course_design.ValidationIssue(
        "ERROR", "task-derivation-unmatched_dependency", "task.yaml", "missing modifier",
        {"task_id": "first", "address": address.model_dump()},
    )
    assert course_design._downstream_lesson_errors(
        [edited, old], [edited, old, old], edited=("first",), downstream=(), unchanged=frozenset({address}),
    ) == [edited, old]


def test_listening_repair_retains_only_identical_untouched_findings():
    def issue(address):
        return course_design.ValidationIssue("ERROR", "task-derivation-unmatched_dependency",
                                             "a.yaml", "missing object", {"address": address})
    changed = issue({"lesson_type": "listening", "lesson_name": "counter", "cue_id": "2"})
    unchanged = issue({"lesson_type": "listening", "lesson_name": "counter", "cue_id": "1"})
    other = issue({"lesson_type": "listening", "lesson_name": "platform", "cue_id": "2"})
    turn = issue({"lesson_type": "perform", "turn_index": 0})
    intro = course_design.ValidationIssue("ERROR", "task-derivation-unprepared_concept", "a.yaml",
                                         "missing verb", {"lesson_type": "core", "exercise_id": "e"})
    before = [changed, unchanged, other, turn, intro]
    assert course_design._new_dialogue_errors(before, before + [other], set(), changed_listening="counter",
                                               unchanged_cues=frozenset({"1"})) == [changed, other]


# --- Merged from test_task_diagnostic_transport.py ---

"""Negative annotation results must survive the actual typed MCP boundary."""
import asyncio
import yaml
import pytest
from jsonschema import Draft202012Validator
from openl2.mcp import course_design
from openl2.courses.inventory_models import CourseConceptSetInput


@pytest.mark.parametrize('kind', ['reading', 'writing'])
def test_annotation_failure_returns_typed_diagnostics(mcp_server, tmp_path, monkeypatch, kind):
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(tmp_path))
    course_design.create_course('diagnostic', 'Diagnostic', 'en', 'en', instruction_language='es-mx')
    inventory = course_design.get_course_inventory('diagnostic')
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday']
    assert course_design.apply_add_course_concept_sets('diagnostic', [CourseConceptSetInput.model_validate({
        'name': 'Days', 'kind': 'lexical', 'concepts': [
            {'id': day.lower(), 'text': day, 'sense': 'weekday: ' + day, 'pos': 'noun'} for day in days],
    })], expected_content_hash=inventory['content_hash'])['ok']
    core = {'type': 'core', 'title': 'Monday.', 'concepts': [day.lower() for day in days],
            'exercises': [{'type': 'utterance', 'annotated_text': f'[{day}](concept:{day.lower()}).'} for day in days]}
    assert course_design.apply_create_task('diagnostic', 'main', {'id': 'meeting', 'outcome': 'Choose a day', 'lessons': [core]})['ok']
    path = next(tmp_path.rglob('meeting.yaml'))
    document = yaml.safe_load(path.read_text())
    if kind == 'reading':
        material = {'type': kind, 'name': 'notice', 'title': 'Notice', 'instructions': 'Find the day.',
                    'passage': {'text': 'Monday.'}, 'questions': [{'id': 'day', 'question_language': 'instruction',
                    'question': {'text': 'Which day?'}, 'response_language': 'instruction',
                    'reference_answer': {'text': 'lunes'}}]}
    else:
        material = {'type': kind, 'name': 'reply', 'title': 'Reply', 'prompt': 'Confirm the day.',
                    'support_blocks': [{'id': 'day', 'text': 'Monday.'}]}
    # Invalid saved material is confined to the temporary test course.
    document['lessons'].append(material)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    manager = mcp_server._tool_manager
    result = asyncio.run(manager.call_tool('validate_task_material', {
        'course': 'diagnostic', 'level': 'main', 'task_id': 'meeting'}, context=None, convert_result=True))
    assert not result.isError
    Draft202012Validator(manager._tools['validate_task_material'].output_schema).validate(result.structuredContent)
    issues = result.structuredContent['issues']
    errors = [issue for issue in issues if issue['severity'] == 'ERROR']
    assert errors and all(issue['details']['material_kind'] == kind for issue in errors)
    assert all(issue['details']['block_id'] == ('passage' if kind == 'reading' else 'day') for issue in errors)


def test_new_task_and_pack_handles_validate_final_ownership_together(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    source = "cefr.a1.en.greet"
    destination = "cefr.a1.en.welcome"
    pack_path = level_dir / "vocab_packs" / "times.yaml"
    pack_path.parent.mkdir(exist_ok=True)
    pack = {
        "pack": "times", "title": "Other times", "topic": "Times of day",
        "category": "topical", "after_task": source, "concepts": ["morning"],
    }
    pack_path.write_text(yaml.safe_dump(pack))
    (level_dir / "vocab_packs.yaml").write_text("vocab_packs: [times]\n")
    options = {"course": COURSE, "level": LEVEL, "track": TRACK}
    new = course_design.prepare_refactor_new_tasks(**options, operations=[{
        "op": "create_task", "after_task_id": source,
        "task": {"id": destination, "outcome": "welcome someone", "lessons": []},
    }])
    remove = course_design.prepare_refactor_vocab_packs(**options, operations=[{
        "op": "remove_vocab_pack", "pack_id": "times",
    }])
    rewrite = course_design.prepare_refactor_vocab_packs(**options, operations=[{
        "op": "upsert_vocab_pack", "pack_id": "times", "after_task": destination,
        "title": "Extra times", "category": "topical", "topic": "Times",
        "concepts": ["morning"], "exercises": [],
    }])
    for response in (new, remove, rewrite):
        PreparedBatchResponse.model_validate(response)
    invalid = course_design.apply_refactor_batch(**options, batch_ids=[new["batch_id"], rewrite["batch_id"]])
    assert not invalid["ok"] and invalid["report_id"]
    batches = [new["batch_id"], remove["batch_id"]]
    preview = course_design.apply_refactor_batch(**options, batch_ids=batches)
    assert preview["ok"], preview
    assert pack_path.exists()
    assert not (level_dir / "tasks" / "welcome.yaml").exists()
    result = course_design.apply_refactor_batch(
        **options, batch_ids=batches, mode="apply", preview_token=preview["preview_token"],
    )
    assert result["ok"], result
    assert not pack_path.exists()
    assert yaml.safe_load((level_dir / "tasks.yaml").read_text())["tasks"][-1] == destination


def test_pack_analysis_is_scoped_to_the_exercise_and_invalidates_its_audit(tmp_path: Path) -> None:
    level = make_valid_level(tmp_path)
    options = {"course": COURSE, "level": LEVEL, "track": TRACK}
    pack = {
        "pack": "times", "title": "Other times", "topic": "Times of day", "category": "topical",
        "after_task": "cefr.a1.en.greet", "concepts": ["morning"],
        "exercises": [
            {"id": key, "type": "utterance", "annotated_text": "[Morning](concept:morning)."}
            for key in ("first", "second")
        ],
    }
    (level / "vocab_packs").mkdir(exist_ok=True)
    (level / "vocab_packs" / "times.yaml").write_text(yaml.safe_dump(pack))
    (level / "vocab_packs.yaml").write_text("vocab_packs: [times]\n")
    ws = course_design._resolve_course(COURSE, LEVEL, track=TRACK)
    address = TextLocation.for_pack(LEVEL, "times", "first")
    before = get_text_analysis_state(**options, location=address)
    assert before.text == "Morning."
    check_id = audit_checks.vocab_pack_check_id(LEVEL, "times")
    original = audit_checks.prepare_audit_check(ws, check_id)
    analysis = LinguisticAnalysis(text="Morning.", tokens=[
        AnalysisToken(text="Morning", lemma="morning", start=0, end=7, pos="NOUN", dependency="root", head_start=0),
        AnalysisToken(text=".", start=7, end=8, pos="PUNCT", dependency="punct", head_start=0),
    ])
    op = {"op": "set_text_analysis", "location": address.model_dump(exclude_none=True),
          "reason": "This example names a time of day.", "analysis": analysis.model_dump()}
    batch = course_design.prepare_refactor_analysis(**options, operations=[op])
    preview = course_design.apply_refactor_batch(**options, batch_ids=[batch["batch_id"]])
    assert preview["ok"], preview
    assert get_text_analysis_state(**options, location=address).facts == before.facts
    result = course_design.apply_refactor_batch(
        **options, batch_ids=[batch["batch_id"]], mode="apply", preview_token=preview["preview_token"],
    )
    assert result["ok"], result
    after = get_text_analysis_state(**options, location=address)
    assert after.facts.source == "correction"
    assert after.facts.analysis == analysis
    revised = audit_checks.prepare_audit_check(ws, check_id)
    assert revised.revision != original.revision
    reviews = revised.content.context["annotation_reviews"]
    assert reviews["first"]["facts"][0]["lemma"] == "morning"
    assert reviews["second"] == original.content.context["annotation_reviews"]["second"]
    with pytest.raises(ValueError, match="missing or ambiguous"):
        get_text_analysis_state(**options, location=TextLocation.for_pack(LEVEL, "times", "missing"))
    with pytest.raises(ValueError, match="pack_id"):
        TextLocation(level=LEVEL, task_id="greet", pack_id="times", lesson_type="core", exercise_id="first")
    apply_text_analysis_correction(
        **options, location=address, analysis=None, reason="Clear the reviewed example",
        expected_content_hash=after.content_hash, expected_analysis_revision=after.facts.analysis_revision,
    )
    assert audit_checks.prepare_audit_check(ws, check_id).revision == original.revision


def test_vocab_pack_edits_preserve_explicit_occurrences(tmp_path: Path) -> None:
    make_valid_level(tmp_path)
    workspace = course_design._resolve_course(COURSE, LEVEL, track=TRACK)
    occurrence = {"concept_ref": "concept:pick-up", "segments": [
        {"start": 0, "end": 4, "text": "Pick"}, {"start": 8, "end": 10, "text": "up"},
    ]}
    exercises = [
        {"type": "presentation", "presentation_concepts": ["pick-up"],
         "annotated_text": "Pick it up.", "concept_occurrences": [occurrence]},
        {"type": "utterance", "text": "Pick it up!", "concept_occurrences": [occurrence]},
    ]
    pack = course_design.BatchUpsertVocabPackInput.model_validate({
        "op": "upsert_vocab_pack", "pack_id": "cleaning", "after_task": "room",
        "title": "Housework", "category": "topical", "topic": "Tidying up",
        "concepts": ["pick-up"], "exercises": exercises,
    })
    operation, = course_design._compile_refactor_batch_operations(workspace, [pack])
    assert isinstance(operation, course_design.UpsertVocabPackOp)
    document = operation._build_document()
    assert [ex.concept_occurrences[0].model_dump() for ex in document.exercises] == [occurrence, occurrence]


def test_analysis_and_media_follow_task_creation_in_one_preview(tmp_path: Path) -> None:
    level_dir = make_valid_level(tmp_path)
    options = {"course": COURSE, "level": LEVEL, "track": TRACK}
    task_id = "cefr.a1.en.call"
    new = course_design.prepare_refactor_new_tasks(**options, operations=[{
        "op": "create_task", "after_task_id": "cefr.a1.en.greet",
        "task": {"id": task_id, "outcome": "ask someone to call", "lessons": [{
            "type": "core", "title": "Phone.", "concepts": ["phone"], "exercises": [
                {"type": "presentation", "id": "CALL1", "presentation_concepts": ["phone"],
                 "annotated_text": "[Phone](concept:phone).", "explanation": "Use the phone for calls."},
                {"id": "CALL2", "type": "utterance", "annotated_text": "[Phone](concept:phone)!"},
            ],
        }]},
    }])["batch_id"]
    address = TextLocation(level=LEVEL, task_id=task_id, lesson_type="core", exercise_id="CALL2")
    analysis = LinguisticAnalysis(text="Phone!", tokens=[
        AnalysisToken(text="Phone", lemma="phone", start=0, end=5, pos="NOUN", dependency="root", head_start=0),
        AnalysisToken(text="!", start=5, end=6, pos="PUNCT", dependency="punct", head_start=0),
    ])
    correction = course_design.prepare_refactor_analysis(**options, operations=[{
        "op": "set_text_analysis", "location": address.model_dump(exclude_none=True),
        "reason": "The label names an object.", "analysis": analysis.model_dump(),
    }])["batch_id"]
    media = course_design.prepare_refactor_media_lessons(**options, operations=[{
        "op": "replace_media_lesson", "task_id": task_id, "lesson_index": 1, "insert": True,
        "lesson": {"type": "writing", "name": "call-back", "title": "Call back",
                   "prompt": "Leave a note asking your roommate to call you.", "estimated_minutes": 2},
    }])["batch_id"]
    path = level_dir / "tasks" / "call.yaml"
    for ids in ([correction], [media, new], [correction, new]):
        with pytest.raises(ValueError, match="not found"):
            course_design.apply_refactor_batch(**options, batch_ids=ids)
        assert not path.exists()
    batches = [new, media, correction]
    preview = course_design.apply_refactor_batch(**options, batch_ids=batches)
    assert preview["ok"], preview
    assert not path.exists()
    result = course_design.apply_refactor_batch(
        **options, batch_ids=batches, mode="apply", preview_token=preview["preview_token"],
    )
    assert result["ok"], result
    assert yaml.safe_load(path.read_text())["lessons"][1]["name"] == "call-back"
    facts = get_text_analysis_state(**options, location=address).facts
    assert facts.source == "correction" and facts.analysis == analysis


def test_skill_walkthrough_preserves_pattern_examples_and_practice(action_complement: dict) -> None:
    page = course_design.prepare_audit_checks(
        course=COURSE, track=TRACK, scope="skill", level="all", only_needing_review=False,
    )
    concept = next(
        obj.value for check in page.checks for obj in check.content.objects[1:]
        if obj.value.authoring_id == action_complement["id"]
    )
    evidence = concept.model_dump(mode="json", exclude_none=True)
    assert evidence["practice"] == action_complement["practice"]
    assert evidence["examples"] == action_complement["examples"]
