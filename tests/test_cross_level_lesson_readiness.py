"""Readiness uses actual predecessor teaching and explicit support, not inventory presence."""

import asyncio
from pathlib import Path

import pytest
import yaml

from openl2.courses.context import resolve_level_context
from openl2.courses.task_validation import validate_task_files
from openl2.mcp import course_design


@pytest.fixture
def track(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    root = tmp_path / "sample"
    root.mkdir()
    (root / "course.yaml").write_text(yaml.safe_dump({
        "course_id": "sample", "default_track": "it",
        "default_level": "a1", "exercise_source": "course",
    }))
    ordinary = ["old", "advance", "late", "unowned"]
    (root / "concepts.yaml").write_text(yaml.safe_dump({
        "course": "sample", "language": "it", "concept_sets": [
            {"name": "Targets", "kind": "lexical", "concepts": [
                {"id": ref, "text": ref, "sense": f"Meaning of {ref}"} for ref in ordinary
            ]},
            {"name": "Names", "kind": "lexical", "support_only": True,
             "concepts": [{"id": "luca", "text": "Luca", "sense": "Un nome proprio"}]},
        ],
    }))
    for level, target in [("a1", "old"), ("a2", "advance"), ("b1", "late")]:
        level_dir = root / level
        (level_dir / "tasks").mkdir(parents=True)
        task_id = f"sample.{level}.task"
        (level_dir / "tasks.yaml").write_text(yaml.safe_dump({"tasks": [task_id]}))
        text = f"{target} old Luca" if level == "a2" else target
        annotated = "[advance](concept:advance) [old](concept:old) [Luca](concept:luca)" if level == "a2" else f"[{target}](concept:{target})"
        (level_dir / "tasks" / "task.yaml").write_text(yaml.safe_dump({
            "task": task_id, "outcome": "Use familiar language", "lessons": [{
                "type": "core", "title": text, "concepts": [target],
                "exercises": [{"type": "utterance", "text": text, "annotated_text": annotated}],
            }],
        }))
    return root


def test_predecessor_targets_and_support_agree_with_static_validation(track: Path) -> None:
    payload = course_design.get_task_authoring_context(
        "sample", "a2", "sample.a2.task", include_lesson_readiness=True,
    )
    readiness = payload["lesson_readiness"][0]
    assert readiness["ok"] is True
    assert [entry["concept"] for entry in readiness["available_before"]] == ["old"]
    assert [entry["concept"] for entry in readiness["support_only"]] == ["Luca"]
    assert readiness["unknown_refs"] == []
    server = course_design.create_server()
    transported = asyncio.run(server._tool_manager.call_tool("inspect_lesson_readiness", {
        "course": "sample", "level": "a2", "lesson": {"task_id": "sample.a2.task", "type": "core"},
    }, context=None, convert_result=True))
    assert transported.structuredContent["ok"] is True
    assert transported.structuredContent["support_only"][0]["concept"] == "Luca"
    issues = validate_task_files(resolve_level_context(track / "a2"))
    assert not [issue for issue in issues if issue.rule == "task-concept-unowned-use"]


def test_future_and_unowned_inventory_targets_are_not_assumed_learned(track: Path) -> None:
    available = course_design.find_available_concepts(
        "sample", "a2", {"task_id": "sample.a2.task", "type": "core"}, limit=100,
    )
    by_text = {entry["concept"]: entry for entry in available["concepts"]}
    assert by_text["old"]["availability"] == "available_before"
    assert by_text["late"]["availability"] == "unavailable"
    assert by_text["unowned"]["availability"] == "unavailable"
    assert "Luca" not in by_text  # Support is not offered as a learned teaching target.
