"""Tests for task-file concept load validation and CreateTaskOp."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openl2.courses.operations import CreateTaskOp, OperationError
from openl2.courses.validators import REGISTRY, run_validators
from openl2.courses.workspace import CourseWorkspace


def write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_course(tmp_path: Path, *, concept_count: int) -> Path:
    course_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    concept_sets = []
    concept_refs = []
    for index in range(concept_count):
        skill_name = f"Skill {index}"
        concept = f"concept {index}"
        concept_sets.append(
            {
                "name": skill_name,
                "kind": "lexical",
                "concepts": [{"id": f"concept-{index}", "text": concept, "sense": f"test meaning {index}"}],
            }
        )
        concept_refs.append(f"concept-{index}")
    write_yaml(
        course_dir.parent / "concepts.yaml",
        yaml.safe_dump(
            {
                "course": "cefr",
                "language": "en",
                "concept_sets": concept_sets,
            },
            sort_keys=False,
        ),
    )
    write_yaml(course_dir / "tasks.yaml", "tasks:\n  - cefr.a1.en.do-everything\n")
    write_yaml(
        course_dir / "tasks" / "do-everything.yaml",
        yaml.safe_dump(
            {
                "task": "cefr.a1.en.do-everything",
                "outcome": "do everything",
                "lessons": [
                    {
                        "title": "Hello.",
                        "type": "core",
                        "concepts": concept_refs,
                        "exercises": [],
                    }
                ],
            },
            sort_keys=False,
        ),
    )
    write_yaml(
        course_dir.parent.parent / "course.yaml",
        "course_id: cefr\nname: CEFR\nframework_id: cefr\ndefault_track: en\ndefault_level: a1\ntracks:\n  en:\n    language: en\n",
    )
    return course_dir


@pytest.mark.parametrize("concept_count, overloaded", [(8, True), (4, False), (3, False)])
def test_task_concept_load_threshold(tmp_path: Path, concept_count: int, overloaded: bool):
    course_dir = make_course(tmp_path, concept_count=concept_count)
    course = CourseWorkspace.from_level(course_dir)

    issues = run_validators(course, only_rules=["task-concept-load"])

    if not overloaded:
        assert issues == []
        return
    assert len(issues) == 1
    issue = issues[0]
    assert issue.rule == "task-concept-load"
    assert issue.severity == "ERROR"
    assert issue.details["new_unit_count"] == 8
    assert issue.details["task_id"] == "cefr.a1.en.do-everything"
    assert any(rec.kind == "split-task" for rec in issue.recommendations)


def test_create_task_op_appends_task_file_and_order(tmp_path: Path):
    course_dir = make_course(tmp_path, concept_count=1)
    course = CourseWorkspace.from_level(course_dir)

    op = CreateTaskOp(
        task_id="cefr.a1.en.new-task",
        outcome="greet someone new",
        lessons=({"title": "Hello.", "type": "core", "concepts": ["concept-0"], "exercises": []},),
    )
    assert op.validate(course) == []

    written = op.apply(course)
    assert written == [course_dir / "tasks.yaml", course_dir / "tasks" / "new-task.yaml"]

    order = yaml.safe_load((course_dir / "tasks.yaml").read_text(encoding="utf-8"))
    assert order["tasks"] == ["cefr.a1.en.do-everything", "cefr.a1.en.new-task"]

    new_task = yaml.safe_load((course_dir / "tasks" / "new-task.yaml").read_text(encoding="utf-8"))
    assert new_task == {
        "task": "cefr.a1.en.new-task",
        "outcome": "greet someone new",
        "lessons": [{"title": "Hello.", "type": "core", "concepts": ["concept-0"]}],
    }


def test_create_task_op_rejects_duplicate_id(tmp_path: Path):
    course_dir = make_course(tmp_path, concept_count=1)
    course = CourseWorkspace.from_level(course_dir)
    op = CreateTaskOp(
        task_id="cefr.a1.en.do-everything",
        outcome="do everything",
        lessons=({"title": "Hello.", "type": "core", "concepts": ["concept-0"], "exercises": []},),
    )
    errors = op.validate(course)
    assert errors and "already exists" in errors[0]


@pytest.mark.parametrize("location", ["task", "lesson"])
@pytest.mark.parametrize("concept_count, overloaded", [(8, False), (9, True)])
def test_concept_load_honors_explicit_dose_override_without_waiving_its_limit(tmp_path, location, concept_count, overloaded):
    level_dir = make_course(tmp_path, concept_count=concept_count)
    path = level_dir / "tasks/do-everything.yaml"
    payload = yaml.safe_load(path.read_text())
    target = payload if location == "task" else payload["lessons"][0]
    target["concept_dose_override"] = {"minimum": 4, "maximum": 8, "reason": "A coherent joint introduction"}
    path.write_text(yaml.safe_dump(payload))
    issues = run_validators(CourseWorkspace.from_level(level_dir), only_rules=["task-concept-load"])
    assert bool(issues) is overloaded
    if overloaded:
        assert issues[0].details["maximum"] == 8


def test_lesson_dose_override_takes_precedence_over_task_override_for_load(tmp_path):
    level_dir = make_course(tmp_path, concept_count=8)
    path = level_dir / "tasks/do-everything.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["concept_dose_override"] = {"minimum": 4, "maximum": 9, "reason": "Task default"}
    payload["lessons"][0]["concept_dose_override"] = {"minimum": 4, "maximum": 7, "reason": "Stricter lesson limit"}
    path.write_text(yaml.safe_dump(payload))
    issues = run_validators(CourseWorkspace.from_level(level_dir), only_rules=["task-concept-load"])
    assert issues[0].details["maximum"] == 7


@pytest.mark.parametrize("closed_count, should_warn", [(2, False), (3, True)])
def test_task_closed_class_overload_warns_above_two_and_respects_dose_override(
    tmp_path: Path, closed_count: int, should_warn: bool,
) -> None:
    level_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        level_dir.parent.parent / "course.yaml",
        "course_id: cefr\nname: CEFR\nframework_id: cefr\ndefault_track: en\ndefault_level: a1\ntracks:\n  en:\n    language: en\n",
    )
    concepts = [
        {"id": f"m-{i}", "text": f"Month{i}", "sense": f"month {i}", "features": {"closed_class": "month"}}
        for i in range(closed_count)
    ]
    write_yaml(
        level_dir.parent / "concepts.yaml",
        yaml.safe_dump(
            {
                "course": "cefr",
                "language": "en",
                "concept_sets": [{"name": "Months", "kind": "lexical", "concepts": concepts}],
            },
            sort_keys=False,
        ),
    )
    write_yaml(level_dir / "tasks.yaml", "tasks:\n  - cefr.a1.en.plan\n")
    write_yaml(
        level_dir / "tasks" / "plan.yaml",
        yaml.safe_dump(
            {
                "task": "cefr.a1.en.plan",
                "outcome": "schedule a date",
                "lessons": [{"title": "Month0.", "type": "core", "concepts": [c["id"] for c in concepts], "exercises": []}],
            },
            sort_keys=False,
        ),
    )

    ws = CourseWorkspace.from_level(level_dir)
    issues = run_validators(ws, only_rules=["task-closed-class-overload"])
    assert bool(issues) is should_warn
    if not should_warn:
        return
    assert issues[0].severity == "WARN"
    assert issues[0].details["closed_class"] == "month"
    assert issues[0].details["new_closed_class_count"] == closed_count

    # An explicit concept_dose_override suppresses the closed-class warning.
    payload = yaml.safe_load((level_dir / "tasks" / "plan.yaml").read_text())
    payload["concept_dose_override"] = {"minimum": 1, "maximum": 7, "reason": "Dedicated calendar reference lesson"}
    write_yaml(level_dir / "tasks" / "plan.yaml", yaml.safe_dump(payload, sort_keys=False))
    assert run_validators(CourseWorkspace.from_level(level_dir), only_rules=["task-closed-class-overload"]) == []


@pytest.mark.parametrize("mode, should_warn", [("tacked_on", True), ("host_frame", False), ("integrative", False)])
def test_task_closed_class_unwoven_detects_tacked_on_drills_without_false_positives(
    tmp_path: Path, mode: str, should_warn: bool,
) -> None:
    level_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        level_dir.parent.parent / "course.yaml",
        "course_id: cefr\nname: CEFR\nframework_id: cefr\ndefault_track: en\ndefault_level: a1\ntracks:\n  en:\n    language: en\n",
    )
    write_yaml(
        level_dir.parent / "concepts.yaml",
        yaml.safe_dump(
            {
                "course": "cefr",
                "language": "en",
                "concept_sets": [
                    {
                        "name": "Hotel",
                        "kind": "lexical",
                        "concepts": [
                            {"id": "room", "text": "room", "sense": "a hotel room"},
                            {"id": "dollar", "text": "dollar", "sense": "currency unit"},
                            {
                                "id": "seventeen",
                                "text": "seventeen",
                                "sense": "the number 17",
                                "features": {"closed_class": "cardinal_number"},
                            },
                        ],
                    }
                ],
            },
            sort_keys=False,
        ),
    )
    write_yaml(level_dir / "tasks.yaml", "tasks:\n  - cefr.a1.en.prices\n  - cefr.a1.en.checkin\n")
    write_yaml(
        level_dir / "tasks" / "prices.yaml",
        yaml.safe_dump(
            {
                "task": "cefr.a1.en.prices",
                "outcome": "state a price",
                "lessons": [
                    {
                        "title": "Dollar.",
                        "type": "core",
                        "concepts": ["dollar"],
                        "exercises": [
                            {
                                "id": "P1",
                                "type": "presentation",
                                "presentation_concepts": ["dollar"],
                                "annotated_text": "[Dollar](concept:dollar).",
                                "explanation": "Currency.",
                            }
                        ],
                    }
                ],
            },
            sort_keys=False,
        ),
    )
    seventeen_text = (
        "[Room](concept:room) [seventeen](concept:seventeen)."
        if mode == "host_frame"
        else "[Seventeen](concept:seventeen) [dollars](concept:dollar)."
    )
    perform_turn = (
        "[Room](concept:room) [seventeen](concept:seventeen)."
        if mode == "integrative"
        else "[Room](concept:room)."
    )
    write_yaml(
        level_dir / "tasks" / "checkin.yaml",
        yaml.safe_dump(
            {
                "task": "cefr.a1.en.checkin",
                "outcome": "check into a hotel room",
                "lessons": [
                    {
                        "title": "Room.",
                        "type": "core",
                        "concepts": ["room", "seventeen"],
                        "exercises": [
                            {
                                "id": "C1",
                                "type": "presentation",
                                "presentation_concepts": ["room"],
                                "annotated_text": "[Room](concept:room).",
                                "explanation": "Hotel room.",
                            },
                            {
                                "id": "C2",
                                "type": "presentation",
                                "presentation_concepts": ["seventeen"],
                                "annotated_text": seventeen_text,
                                "explanation": "Seventeen.",
                            },
                        ],
                    },
                    {
                        "type": "perform",
                        "scenario": {
                            "title": "Check in",
                            "turns": [
                                {"role": "clerk", "annotated_text": perform_turn},
                                {"role": "learner", "expect_annotated_text": "[Room](concept:room)."},
                            ],
                        },
                    },
                ],
            },
            sort_keys=False,
        ),
    )

    ws = CourseWorkspace.from_level(level_dir)
    issues = run_validators(ws, only_rules=["task-closed-class-unwoven"])
    assert bool(issues) is should_warn
    if should_warn:
        assert len(issues) == 1
        assert issues[0].severity == "WARN"
        assert issues[0].details["task_id"] == "cefr.a1.en.checkin"
        assert issues[0].details["closed_class"] == "cardinal_number"
