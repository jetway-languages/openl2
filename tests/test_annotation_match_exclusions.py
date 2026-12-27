from __future__ import annotations

import asyncio
import os
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from openl2.courses.annotation_matches import AnnotationReviewUnit, AnnotationSource, ReviewText, find_annotation_matches
from openl2.courses.context import resolve_level_context
from openl2.courses.cli import collect_level_validation_issues
from openl2.plugins.jetway.sync import _validate_publication_readiness
from openl2.courses.operations import (
    ApplyAnnotationMatchExclusionOp,
    ApplyAnnotationMatchExclusionsOp,
    ClearAnnotationMatchExclusionOp,
    OperationError,
)
from openl2.courses.task_annotation_matches import EXCLUSIONS_FILENAME, inspect_annotation_matches, load_annotation_exclusions
from openl2.courses.task_validation import validate_task_files
from openl2.courses.viewer.builder import build_snapshot
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.annotation_tools import list_annotation_matches
from openl2.mcp.schema_contracts import client_input_schema_size
from test_task_material_constraints import make_course

TASK = "cefr.a1.en.review"
BODY = """task: cefr.a1.en.review
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts: [tea]
  exercises:
  - type: utterance
    id: U1
    annotated_text: '[tea](concept:tea) water water'
  - type: utterance
    id: U2
    annotated_text: '[tea](concept:tea), please'
- type: perform
  scenario:
    title: Order tea
    turns:
    - role: partner
      annotated_text: '[hello](concept:hello), water?'
    - role: learner
      expect_annotated_text: '[tea](concept:tea) and water'
"""


@pytest.fixture
def level_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    level = make_course(tmp_path, {TASK: BODY})
    (level.parent.parent / "course.yaml").write_text(
        "course_id: cefr\nname: CEFR\nframework_id: cefr\ndefault_track: en\ndefault_level: a1\n"
        "tracks:\n  en:\n    language: en\n"
    )
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path / "courses"))
    return level


def reviews(level: Path):
    return inspect_annotation_matches(resolve_level_context(level))


def apply(level: Path, review=None):
    item = review or reviews(level)[0]
    op = ApplyAnnotationMatchExclusionOp(
        match_id=item.match.match_id, expected_revision=item.match.revision, reason="different_sense", note="Reviewed a different sense."
    )
    CourseWorkspace.from_level(level).apply(op)
    return op, next(record for record in load_annotation_exclusions(level) if record.match.match_id == item.match.match_id)


def edit_task(level: Path, edit):
    path = level / "tasks" / "review.yaml"
    data = yaml.safe_load(path.read_text())
    edit(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def warning_pairs(level: Path):
    return [
        (gap["start"], ref)
        for issue in validate_task_files(resolve_level_context(level))
        if issue.rule == "task-text-partially-annotated"
        for gap in issue.details["annotation_gaps"]
        for ref in gap["candidate_concept_refs"]
    ]


def test_one_occurrence_candidate_only_and_no_other_validation_credit(level_dir: Path):
    before = validate_task_files(resolve_level_context(level_dir))
    assert len(warning_pairs(level_dir)) == 4
    apply(level_dir)
    assert len(warning_pairs(level_dir)) == 3
    after = validate_task_files(resolve_level_context(level_dir))
    assert any(issue.rule == "task-text-unannotated-span" for issue in after)
    assert [issue for issue in before if issue.rule != "task-text-partially-annotated"] == [
        issue for issue in after if issue.rule != "task-text-partially-annotated"
    ]
    assert [item.state for item in reviews(level_dir)].count("excluded") == 1
    assert not (level_dir / "audits").exists()


def test_apply_is_idempotent_and_conflicting_reviews_require_clear(level_dir: Path):
    operation, record = apply(level_dir)
    path = level_dir / EXCLUSIONS_FILENAME
    original = path.read_bytes()
    assert CourseWorkspace.from_level(level_dir).apply(operation) == []
    assert path.read_bytes() == original
    args = operation.to_args() | {"note": "Changed judgment"}
    with pytest.raises(OperationError, match="conflicts"):
        CourseWorkspace.from_level(level_dir).apply(ApplyAnnotationMatchExclusionOp.from_args(args))
    assert load_annotation_exclusions(level_dir) == [record]


def test_reordering_and_unrelated_metadata_preserve_identity_and_revision(level_dir: Path):
    original = reviews(level_dir)
    apply(level_dir, original[0])

    def edit(data):
        data["outcome"] = "Choose your drink"
        data["lessons"][0]["introduction"] = "A revised introduction"
        data["lessons"][1]["scenario"]["setting"] = "At home"
        data["lessons"][0]["exercises"].reverse()

    edit_task(level_dir, edit)
    current = reviews(level_dir)
    assert [(item.match.match_id, item.match.revision) for item in original] == [
        (item.match.match_id, item.match.revision) for item in current
    ]
    assert sum(item.state == "excluded" for item in current) == 1


def test_dialogue_context_invalidates_and_old_request_cannot_reactivate(level_dir: Path):
    item = next(item for item in reviews(level_dir) if item.match.source.lesson_type == "perform" and item.match.source.turn_index == 2)
    operation, record = apply(level_dir, item)

    def edit(data):
        data["lessons"][1]["scenario"]["turns"][0]["annotated_text"] = "[hello](concept:hello). Are you thirsty?"

    edit_task(level_dir, edit)
    current = next(item for item in reviews(level_dir) if item.match.match_id == record.match.match_id)
    assert current.state == "stale"
    assert current.match.revision != record.match.revision
    assert current.match.match_id in [
        match_id
        for issue in validate_task_files(resolve_level_context(level_dir))
        if issue.rule == "task-text-partially-annotated"
        for match_id in issue.details["annotation_match_ids"]
    ]
    with pytest.raises(OperationError, match="stale"):
        CourseWorkspace.from_level(level_dir).apply(operation)
    workspace = CourseWorkspace.from_level(level_dir)
    with pytest.raises(OperationError, match="record revision"):
        workspace.apply(ClearAnnotationMatchExclusionOp(exclusion_id=record.exclusion_id, expected_revision=current.match.revision))
    workspace.apply(ClearAnnotationMatchExclusionOp(exclusion_id=record.exclusion_id, expected_revision=record.revision))
    assert not load_annotation_exclusions(level_dir)


@pytest.mark.parametrize("delete", [False, True])
def test_annotated_or_deleted_occurrence_retains_inspectable_record(level_dir: Path, delete: bool):
    item = next(item for item in reviews(level_dir) if item.match.source.exercise_id == "U1" and item.match.occurrence == 1)
    _, record = apply(level_dir, item)

    def edit(data):
        if delete:
            del data["lessons"][0]["exercises"][0]
        else:
            data["lessons"][0]["exercises"][0]["annotated_text"] = "[tea](concept:tea) [water](concept:water) water"

    edit_task(level_dir, edit)
    retained = next(item for item in reviews(level_dir) if item.exclusion)
    assert retained.state == "no_longer_applicable"
    assert retained.exclusion == record
    CourseWorkspace.from_level(level_dir).apply(
        ClearAnnotationMatchExclusionOp(
            exclusion_id=record.exclusion_id,
            expected_revision=record.revision,
        )
    )
    assert not load_annotation_exclusions(level_dir)


def test_candidate_semantics_invalidate_but_inventory_metadata_does_not():
    content = ReviewText(role="learner", field="expect", annotated_text="[你好](concept:hello)，对，对。")
    unit = AnnotationReviewUnit(
        source=AnnotationSource(task_id="review", lesson_type="perform", scenario_id="S1", turn_index=2, field="expect"),
        content=content,
        surrounding_text=[content],
    )
    catalog = {
        "concept:hello": {"concept": "你好"},
        "concept:preposition": {"concept": "对", "concept_sense": "towards", "kind": "skill"},
        "concept:affirmation": {"concept": "对", "concept_sense": "correct", "kind": "lexical"},
    }
    original = find_annotation_matches(unit, catalog)
    assert len(original) == 4
    assert len({match.match_id for match in original}) == 4
    changed = deepcopy(catalog)
    changed["concept:preposition"]["concept_sets"] = ["Different organization"]
    changed["concept:preposition"]["support_only"] = True
    assert find_annotation_matches(unit, changed) == original
    changed["concept:preposition"]["concept_sense"] = "with regard to"
    current = find_annotation_matches(unit, changed)
    assert [match.match_id for match in current] == [match.match_id for match in original]
    assert [match.revision != old.revision for match, old in zip(current, original)] == [True, False, True, False]


def test_candidate_dependency_definition_invalidates():
    content = ReviewText(role="learner", field="text", annotated_text="[tea](concept:tea) free time")
    unit = AnnotationReviewUnit(
        source=AnnotationSource(task_id="review", lesson_type="core", exercise_id="U1", field="text"),
        content=content,
        surrounding_text=[content],
    )
    catalog = {
        "concept:tea": {"concept": "tea"},
        "concept:free": {"concept": "free", "concept_sense": "available"},
        "concept:time": {"concept": "free time", "components": [{"ref": "concept:free", "surface": "free", "start": 0, "end": 4}]},
    }
    original = find_annotation_matches(unit, catalog)[0]
    catalog["concept:free"]["concept_sense"] = "without charge"
    current = find_annotation_matches(unit, catalog)[0]
    assert original.match_id == current.match_id and original.revision != current.revision


def test_malformed_source_records_fail_closed(level_dir: Path):
    (level_dir / EXCLUSIONS_FILENAME).write_text("version: 1\nexclusions: [invalid]\n")
    issues = validate_task_files(resolve_level_context(level_dir))
    assert any(issue.rule == "annotation-exclusions-load" and issue.severity == "ERROR" for issue in issues)
    assert len(warning_pairs(level_dir)) == 4
    with pytest.raises(ValueError):
        reviews(level_dir)


def test_pagination_reaches_beyond_warning_truncation_and_rejects_changed_snapshot(level_dir: Path):
    edit_task(
        level_dir, lambda data: data["lessons"][0]["exercises"][0].update(annotated_text="[tea](concept:tea) " + " ".join(["water"] * 25))
    )
    context = {"course": "cefr", "track": "en", "level": "a1"}
    first = list_annotation_matches(**context, limit=7)
    found = list(first.matches)
    cursor = first.next_cursor
    while cursor:
        page = list_annotation_matches(**context, limit=7, cursor=cursor)
        found.extend(page.matches)
        cursor = page.next_cursor
    assert len(found) == first.total == 27
    assert len({item.match.match_id for item in found}) == 27
    apply(level_dir, first.matches[0])
    with pytest.raises(ValueError, match="restart pagination"):
        list_annotation_matches(**context, cursor=first.next_cursor)


def test_duplicate_addresses_cannot_suppress_or_be_reviewed(level_dir: Path):
    item = next(item for item in reviews(level_dir) if item.match.source.exercise_id == "U1")
    apply(level_dir, item)
    edit_task(level_dir, lambda data: data["lessons"][0]["exercises"].append(deepcopy(data["lessons"][0]["exercises"][0])))
    assert len(warning_pairs(level_dir)) == 6
    with pytest.raises(ValueError, match="ambiguous"):
        reviews(level_dir)


def test_batch_checks_every_occurrence_before_writing_and_replays_idempotently(level_dir: Path):
    workspace = CourseWorkspace.from_level(level_dir)
    items = reviews(level_dir)[:2]
    changes = tuple(
        ApplyAnnotationMatchExclusionOp(
            match_id=r.match.match_id, expected_revision=r.match.revision,
            reason="different_sense", note=f"Independent sense review of occurrence {i}.",
        )
        for i, r in enumerate(items)
    )
    first, second = changes
    invalid = ApplyAnnotationMatchExclusionsOp((first, replace(second, expected_revision="stale")))
    assert invalid.validate(workspace)
    with pytest.raises(OperationError, match="stale"):
        workspace.apply(invalid)
    assert not load_annotation_exclusions(level_dir)
    with pytest.raises(OperationError, match="once"):
        workspace.apply(ApplyAnnotationMatchExclusionsOp((first, first)))
    with pytest.raises(OperationError, match="level"):
        workspace.apply(ApplyAnnotationMatchExclusionsOp((first, replace(second, level="a2"))))
    assert not load_annotation_exclusions(level_dir)
    workspace.apply(first)
    op = ApplyAnnotationMatchExclusionsOp(changes)
    assert ApplyAnnotationMatchExclusionsOp.from_args(op.to_args()) == op
    assert workspace.apply(op)
    assert not workspace.apply(op)
    assert [r.note for r in load_annotation_exclusions(level_dir)] == [c.note for c in changes]
    with pytest.raises(OperationError, match="conflicts"):
        workspace.apply(ApplyAnnotationMatchExclusionsOp((first, replace(second, note="Conflicting review."))))
    assert [r.note for r in load_annotation_exclusions(level_dir)] == [c.note for c in changes]


def test_batch_mcp_requires_notes_and_retains_other_candidates(mcp_server, level_dir: Path):
    manager = mcp_server._tool_manager
    name = "apply_annotation_match_exclusions"
    assert client_input_schema_size(manager._tools[name].parameters) < 5000
    items = reviews(level_dir)
    requests = [
        {"match_id": r.match.match_id, "expected_revision": r.match.revision,
         "reason": "different_sense", "note": f"This occurrence has a distinct meaning in context {i}."}
        for i, r in enumerate(items[:2])
    ]
    args = {"course": "cefr", "track": "en", "level": "a1", "reviews": requests}
    for changed in (True, False):
        result = asyncio.run(manager.call_tool(name, args, context=None, convert_result=True))
        Draft202012Validator(manager._tools[name].output_schema).validate(result.structuredContent)
        assert result.structuredContent == {"ok": True, "changed": changed, "reviewed": 2}
    assert [r.match.match_id for r in reviews(level_dir) if r.state == "active"] == [r.match.match_id for r in items[2:]]



def test_registered_mcp_roundtrip_and_shared_viewer_validation(mcp_server, level_dir: Path):
    manager = mcp_server._tool_manager
    context = {"course": "cefr", "track": "en", "level": "a1"}

    def call(name, **args):
        result = asyncio.run(manager.call_tool(name, {**context, **args}, context=None, convert_result=True))
        Draft202012Validator(manager._tools[name].output_schema).validate(result.structuredContent)
        return result.structuredContent

    for name in ("list_annotation_matches", "apply_annotation_match_exclusion", "clear_annotation_match_exclusion"):
        assert client_input_schema_size(manager._tools[name].parameters) < 5000
    listing = call("list_annotation_matches")
    match = listing["matches"][0]["match"]
    result = call(
        "apply_annotation_match_exclusion",
        match_id=match["match_id"],
        expected_revision=match["revision"],
        reason="incidental_surface_match",
        note="This is an incidental surface match in a name.",
    )
    assert result["changed"] is True
    assert result["review"]["state"] == "excluded"
    assert call("list_annotation_matches")["counts"]["excluded"] == 1
    workspace_issues = CourseWorkspace.from_level(level_dir).issues(scope="focus")
    expected_ids = {
        match_id
        for issue in workspace_issues
        if issue.rule == "task-text-partially-annotated"
        for match_id in issue.details["annotation_match_ids"]
    }
    assert match["match_id"] not in expected_ids
    snapshot = build_snapshot(level_dir)
    assert len([issue for issue in snapshot.issues if issue.rule == "task-text-partially-annotated"]) == len(
        [issue for issue in workspace_issues if issue.rule == "task-text-partially-annotated"]
    )
    record = result["review"]["exclusion"]
    call("clear_annotation_match_exclusion", exclusion_id=record["exclusion_id"], expected_revision=record["revision"])
    assert call("list_annotation_matches")["counts"]["excluded"] == 0


def test_exclusion_rejects_only_one_of_two_candidates(level_dir: Path):
    path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(path.read_text())
    inventory["concept_sets"][2]["concepts"][1]["id"] = "water-noun"
    inventory["concept_sets"][2]["concepts"].append({"id": "water-verb", "text": "water", "sense": "give water to plants", "pos": "verb"})
    path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    assert len(warning_pairs(level_dir)) == 8
    item = next(item for item in reviews(level_dir) if item.match.source.exercise_id == "U1" and item.match.occurrence == 1)
    apply(level_dir, item)
    assert len(warning_pairs(level_dir)) == 7
    same_occurrence = [other for other in reviews(level_dir) if other.match.source == item.match.source and other.match.occurrence == 1]
    assert {other.state for other in same_occurrence} == {"active", "excluded"}


def test_perform_context_ignores_metadata_and_invalidates_annotation_edits(level_dir: Path):
    def add_perform(data):
        data["lessons"][1] = {
                "type": "perform",
                "introduction": "Practice ordering",
                "scenario": {
                    "id": "S1",
                    "title": "Order",
                    "setting": "At the cafe",
                    "turns": [
                        {"role": "partner", "annotated_text": "[hello](concept:hello), water?"},
                        {"role": "learner", "expect_annotated_text": "[tea](concept:tea), water."},
                    ],
                },
            }

    edit_task(level_dir, add_perform)
    item = next(item for item in reviews(level_dir) if item.match.source.scenario_id == "S1" and item.match.source.turn_index == 2)
    _, record = apply(level_dir, item)

    def change_metadata(data):
        data["lessons"][1]["introduction"] = "A different introduction"
        data["lessons"][1]["scenario"].update(title="Drinks", setting="At home")

    edit_task(level_dir, change_metadata)
    assert next(item for item in reviews(level_dir) if item.match.match_id == record.match.match_id).state == "excluded"

    # Same spoken words; only the preceding turn's annotation changes.
    def change_annotation(data):
        data["lessons"][1]["scenario"]["turns"][0]["annotated_text"] = "[hello](concept:hello), [water](concept:water)?"

    edit_task(level_dir, change_annotation)
    assert next(item for item in reviews(level_dir) if item.match.match_id == record.match.match_id).state == "stale"


def test_record_revision_changes_when_saved_note_changes(level_dir: Path):
    _, record = apply(level_dir)
    path = level_dir / EXCLUSIONS_FILENAME
    saved = yaml.safe_load(path.read_text())
    saved["exclusions"][0]["note"] = "A revised review explanation"
    path.write_text(yaml.safe_dump(saved, sort_keys=False))
    with pytest.raises(OperationError, match="record revision"):
        CourseWorkspace.from_level(level_dir).apply(
            ClearAnnotationMatchExclusionOp(
                exclusion_id=record.exclusion_id,
                expected_revision=record.revision,
            )
        )
    current = load_annotation_exclusions(level_dir)[0]
    assert current.revision != record.revision
    CourseWorkspace.from_level(level_dir).apply(
        ClearAnnotationMatchExclusionOp(
            exclusion_id=current.exclusion_id,
            expected_revision=current.revision,
        )
    )


def test_cli_and_publication_preflight_honor_exclusions(level_dir: Path):
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"].append({
        "name": "Other café items", "kind": "lexical",
        "concepts": [
            {"id": word, "text": word, "sense": sense, "pos": "noun"}
            for word, sense in (
                ("cup", "a small container for a drink"),
                ("coffee", "a drink made from roasted beans"),
                ("juice", "a drink made from fruit"),
            )
        ],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))

    def complete_instructional_lesson(data):
        core = data["lessons"][0]
        core["concepts"].extend(["cup", "coffee", "juice"])
        core["exercises"].append({
            "type": "utterance", "id": "U3",
            "annotated_text": "A [cup](concept:cup) of [coffee](concept:coffee) or [juice](concept:juice), please.",
        })

    edit_task(level_dir, complete_instructional_lesson)
    for item in reviews(level_dir):
        apply(level_dir, item)
    _, issues, _ = collect_level_validation_issues(level_dir, "tasks")
    assert not any(issue.rule == "task-text-partially-annotated" for issue in issues)
    messages = []
    # Preflight summarizes the first five blockers. Inspect the complete
    # validation for this specific rule independently of its report position.
    assert any(i.rule == "task-text-unannotated-span" for i in collect_level_validation_issues(level_dir, "tasks")[1])
    with pytest.raises(ValueError, match="Course is not publication-ready"):
        _validate_publication_readiness(CourseWorkspace.from_level(level_dir), progress=messages.append)
    assert not any("task-text-partially-annotated" in message for message in messages)
    record = load_annotation_exclusions(level_dir)[0]
    CourseWorkspace.from_level(level_dir).apply(
        ClearAnnotationMatchExclusionOp(
            exclusion_id=record.exclusion_id,
            expected_revision=record.revision,
        )
    )
    messages.clear()
    # Preflight summarizes the first five blockers. Inspect the complete
    # validation for this specific rule independently of its report position.
    assert any(i.rule == "task-text-unannotated-span" for i in collect_level_validation_issues(level_dir, "tasks")[1])
    with pytest.raises(ValueError, match="Course is not publication-ready"):
        _validate_publication_readiness(CourseWorkspace.from_level(level_dir), progress=messages.append)
    assert any("task-text-partially-annotated" in message for message in messages)


def test_annotation_tools_over_real_stdio(level_dir: Path):
    async def run():
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "openl2.mcp.course_design"], env=dict(os.environ))
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                schemas = {tool.name: tool for tool in (await session.list_tools()).tools}
                context = {"course": "cefr", "track": "en", "level": "a1"}
                listing = await session.call_tool("list_annotation_matches", context)
                assert not listing.isError
                match = listing.structuredContent["matches"][0]["match"]
                request = {
                    **context,
                    "match_id": match["match_id"],
                    "expected_revision": match["revision"],
                    "reason": "different_sense",
                    "note": "A reviewed sense mismatch.",
                }
                applied = await session.call_tool("apply_annotation_match_exclusion", request)
                assert not applied.isError
                Draft202012Validator(schemas["apply_annotation_match_exclusion"].outputSchema).validate(applied.structuredContent)
                repeated = await session.call_tool("apply_annotation_match_exclusion", request)
                assert not repeated.isError and repeated.structuredContent["changed"] is False
                record = applied.structuredContent["review"]["exclusion"]
                cleared = await session.call_tool(
                    "clear_annotation_match_exclusion",
                    {
                        **context,
                        "exclusion_id": record["exclusion_id"],
                        "expected_revision": record["revision"],
                    },
                )
                assert not cleared.isError and cleared.structuredContent["removed"] is True

    asyncio.run(run())


def test_longer_phrase_crossing_annotation_boundary_does_not_hide_uncovered_candidate():
    content = ReviewText(role="learner", field="text", annotated_text="[free](concept:free) time")
    unit = AnnotationReviewUnit(
        source=AnnotationSource(task_id="review", lesson_type="core", exercise_id="U1", field="text"),
        content=content,
        surrounding_text=[content],
    )
    catalog = {"concept:free": {"concept": "free"}, "concept:time": {"concept": "time"}, "concept:free-time": {"concept": "free time"}}
    matches = find_annotation_matches(unit, catalog)
    assert [(match.text, match.candidate.ref) for match in matches] == [("time", "concept:time")]


@pytest.mark.parametrize(
    ("annotated_text", "second_start"),
    [
        ("我[住在北京](concept:context)，我[家也在北京](concept:context)。", 6),
        ("我[想喝水](concept:context)。我[要牛奶](concept:context)。", 5),
    ],
)
def test_chinese_occurrences_have_distinct_stable_match_ids(annotated_text: str, second_start: int):
    content = ReviewText(role="learner", field="text", annotated_text=annotated_text)
    unit = AnnotationReviewUnit(
        source=AnnotationSource(task_id="review", lesson_type="core", exercise_id="U1", field="text"),
        content=content,
        surrounding_text=[content],
    )
    catalog = {"concept:context": {"concept": "context"}, "concept:我": {"concept": "我"}}
    original = find_annotation_matches(unit, catalog)
    assert [(match.start, match.occurrence) for match in original] == [(0, 1), (second_start, 2)]
    assert len({match.match_id for match in original}) == 2

    # Annotating the first occurrence must not transfer its identity to the second.
    content = content.model_copy(update={"annotated_text": annotated_text.replace("我", "[我](concept:我)", 1)})
    unit = unit.model_copy(update={"content": content, "surrounding_text": [content]})
    remaining = find_annotation_matches(unit, catalog)
    assert len(remaining) == 1
    assert remaining[0].match_id == original[1].match_id
    assert remaining[0].revision != original[1].revision


def test_realized_concept_and_skill_definition_invalidate_review():
    content = ReviewText(role="learner", field="text", annotated_text="[tea](concept:tea) can")
    unit = AnnotationReviewUnit(
        source=AnnotationSource(task_id="review", lesson_type="core", exercise_id="U1", field="text"),
        content=content,
        surrounding_text=[content],
    )
    catalog = {
        "concept:tea": {"concept": "tea"},
        "concept:ability": {"concept": "ability", "concept_sense": "capability"},
        "concept:can": {"concept": "can", "realizes_concept": "ability", "skill_description": "Express capability"},
    }
    original = find_annotation_matches(unit, catalog)[0]
    catalog["concept:ability"]["concept_sense"] = "permission"
    changed_dependency = find_annotation_matches(unit, catalog)[0]
    assert changed_dependency.revision != original.revision
    catalog["concept:can"]["skill_description"] = "Ask permission"
    assert find_annotation_matches(unit, catalog)[0].revision != changed_dependency.revision
