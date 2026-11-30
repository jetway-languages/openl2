"""Level criteria authoring through MCP using temporary course workspaces."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from openl2.courses.audit_changes import operation_audit_checks
from openl2.courses.level_files import LevelCriteriaPatch, LevelOutcome
from openl2.courses.operations import UpdateLevelCriteriaOp
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp import course_design


@pytest.fixture
def course_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    course_design.create_course("sample", "Sample", track="it", language="it")
    return tmp_path / "sample"


def test_create_level_serializes_typed_outcomes(course_root: Path) -> None:
    result = course_design.create_level("sample", "a2", criteria={
        "summary": "Handle familiar routines.",
        "outcomes": [LevelOutcome(id="handle-routines", statement="Handle familiar routines.")],
        "conditions": ["With clear support"],
        "boundaries": ["Familiar topics"],
    })
    assert result["ok"]
    criteria = yaml.safe_load((course_root / "a2" / "level.yaml").read_text())["exit_criteria"]
    assert criteria["outcomes"] == [{"id": "handle-routines", "statement": "Handle familiar routines."}]
    assert criteria["conditions"] == ["With clear support"]
    assert criteria["boundaries"] == ["Familiar topics"]


def test_invalid_create_criteria_does_not_materialize_or_create_level(course_root: Path) -> None:
    before = {path.relative_to(course_root): path.read_bytes() for path in course_root.rglob("*") if path.is_file()}
    with pytest.raises(ValueError):
        course_design.create_level("sample", "a2", criteria={"outcomes": [
            LevelOutcome(id="same", statement="One."), LevelOutcome(id="same", statement="Two."),
        ]})
    assert not (course_root / "a2").exists()
    assert before == {path.relative_to(course_root): path.read_bytes() for path in course_root.rglob("*") if path.is_file()}


def test_exposed_update_preserves_omitted_outcomes_and_metadata(course_root: Path) -> None:
    server = course_design.create_server()
    manager = server._tool_manager
    created = asyncio.run(manager.call_tool("create_level", {
        "course": "sample", "level": "a2", "criteria": {
            "summary": "Original", "conditions": ["Original condition"],
            "outcomes": [{"id": "handle-routines", "statement": "Handle familiar routines."}],
        },
    }, context=None, convert_result=True))
    assert created.structuredContent["ok"]
    path = course_root / "a2" / "level.yaml"
    original = yaml.safe_load(path.read_text())
    original["support"] = {"custom": "preserve"}
    original["exit_criteria"]["framework_extension"] = {"custom": "preserve"}
    path.write_text(yaml.safe_dump(original))

    result = asyncio.run(manager.call_tool("apply_update_level_criteria", {
        "course": "sample", "level": "a2", "criteria": {
            "summary": "Revised", "boundaries": ["Familiar topics"], "register": ["informal"],
        }, "skip_audit": True,
    }, context=None, convert_result=True))
    assert result.structuredContent["ok"]
    updated = yaml.safe_load(path.read_text())
    assert updated == {**original, "exit_criteria": {
        **original["exit_criteria"], "summary": "Revised", "boundaries": ["Familiar topics"], "register": ["informal"],
    }}
    schema = manager._tools["apply_update_level_criteria"].parameters
    assert len(json.dumps(schema)) < 5000
    assert schema["additionalProperties"] is False


def test_criteria_operation_round_trip_and_audit_invalidation(course_root: Path) -> None:
    course_design.create_level("sample", "a2")
    workspace = CourseWorkspace(course_root, focus="a2")
    operation = UpdateLevelCriteriaOp(criteria=LevelCriteriaPatch(summary="Updated"), level="a2")
    assert UpdateLevelCriteriaOp.from_args(operation.to_args()) == operation
    assert set(operation_audit_checks(workspace, operation)) == {"level", "course"}


def test_criteria_update_rejects_orphaned_task_outcomes_without_writes(course_root: Path) -> None:
    course_design.create_level("sample", "a2", criteria={
        "outcomes": [LevelOutcome(id="handle-routines", statement="Handle familiar routines.")],
    })
    level = course_root / "a2"
    (level / "tasks.yaml").write_text("tasks: [sample.a2.routines]\n")
    (level / "tasks" / "routines.yaml").write_text(yaml.safe_dump({
        "task": "sample.a2.routines", "outcome": "Handle routines", "lessons": [],
        "level_outcome_refs": ["handle-routines"],
    }))
    before = (level / "level.yaml").read_bytes()
    result = course_design.apply_update_level_criteria("sample", "a2", criteria={
        "summary": "Must not be saved", "outcomes": [LevelOutcome(id="different", statement="Different.")],
    }, skip_audit=True)
    assert result["ok"] is False
    assert "Existing task references" in str(result)
    assert (level / "level.yaml").read_bytes() == before


@pytest.mark.parametrize("patch", [{}, {"summary": None}, {"boundaries": "not a list"}, {"unknown": "field"}])
def test_invalid_update_does_not_write(course_root: Path, patch: dict) -> None:
    course_design.create_level("sample", "a2", criteria={"summary": "Original"})
    path = course_root / "a2" / "level.yaml"
    before = path.read_bytes()
    result = course_design.apply_update_level_criteria("sample", "a2", criteria=patch, skip_audit=True)
    assert result["ok"] is False
    assert path.read_bytes() == before
