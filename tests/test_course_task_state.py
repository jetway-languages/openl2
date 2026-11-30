from __future__ import annotations

from pathlib import Path

import pytest
from openl2.courses.task_state import (
    DONE_THRESHOLDS,
    STATUS_DONE,
    STATUS_IN_PROGRESS,
    STATUS_NOT_STARTED,
    compute_level_state,
)
from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_models import CourseConceptReferenceResolver


def write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_minimal_course(tmp_path: Path) -> Path:
    course_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        course_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Greetings and goodbyes
  kind: communicative_expression
  concepts:
  - {id: hello, text: hello, sense: greet someone}
  - {id: goodbye, text: goodbye, sense: end a conversation}
- name: Polite interaction markers
  kind: communicative_expression
  concepts:
  - {id: please, text: please, sense: make a request politely}
  - {id: excuse-me, text: excuse me, sense: get someone’s attention politely}
- name: Animals
  kind: lexical
  concepts:
  - {id: cat, text: cat, sense: a small domesticated feline, pos: noun}
  - {id: dog, text: dog, sense: a domesticated canine, pos: noun}
  - {id: bird, text: bird, sense: an animal with feathers and wings, pos: noun}
  - {id: fish, text: fish, sense: an aquatic vertebrate animal, pos: noun}
  - {id: horse, text: horse, sense: a large domesticated hoofed mammal, pos: noun}
- name: Names
  kind: lexical
  concepts:
  - {id: anna, text: Anna, sense: a female given name, pos: proper_noun}
""",
    )
    write_yaml(
        course_dir / "tasks.yaml",
        """tasks:
  - cefr.a1.en.greet
  - cefr.a1.en.name-animals
  - cefr.a1.en.untouched
""",
    )
    write_yaml(
        course_dir / "tasks" / "greet.yaml",
        """task: cefr.a1.en.greet
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  - goodbye
  - please
  exercises: []
""",
    )
    write_yaml(
        course_dir / "tasks" / "name-animals.yaml",
        """task: cefr.a1.en.name-animals
outcome: name some animals
lessons:
- type: core
  title: Hello.
  concepts:
  - cat
  exercises: []
""",
    )
    write_yaml(
        course_dir / "tasks" / "untouched.yaml",
        """task: cefr.a1.en.untouched
outcome: noop
lessons:
- type: core
  title: Hello.
  concepts:
  - excuse-me
  exercises: []
""",
    )
    return course_dir


def test_thresholds_match_agreed_values():
    assert DONE_THRESHOLDS["communicative_expression"] == 1.00
    assert DONE_THRESHOLDS["construction"] == 1.00
    assert DONE_THRESHOLDS["morphology"] == 0.50
    assert DONE_THRESHOLDS["syntax"] == 0.50
    assert DONE_THRESHOLDS["function_words"] == 0.50
    assert DONE_THRESHOLDS["lexical"] == 0.20


def test_compute_course_state_with_no_tasks_marks_all_empty(tmp_path: Path):
    course_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        course_dir.parent / "concepts.yaml",
        "course: cefr\nlanguage: en\nconcept_sets: []\n",
    )
    write_yaml(course_dir / "tasks.yaml", "tasks: []\n")

    state = compute_level_state(course_dir)

    assert state.up_to_task_index is None
    assert state.task_positions_applied == ()
    assert state.tasks == ()


def test_compute_course_state_at_start_marks_all_not_started(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)

    state = compute_level_state(course_dir, up_to_task="T001")

    assert state.up_to_task_index == 1
    assert state.task_positions_applied == ()
    assert {task.task_id for task in state.tasks} == {
        "cefr.a1.en.greet",
        "cefr.a1.en.name-animals",
        "cefr.a1.en.untouched",
    }
    for task in state.tasks:
        assert task.status == STATUS_NOT_STARTED


def test_compute_course_state_marks_communicative_expression_task_done_only_at_full_coverage(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)

    state = compute_level_state(course_dir, up_to_task="T002")
    by_id = {task.task_id: task for task in state.tasks}

    greet = by_id["cefr.a1.en.greet"]
    assert greet.status == STATUS_IN_PROGRESS
    assert greet.unmet_inventory_names == ("Polite interaction markers",)

    # Later tasks are not active before their task position is reached.
    untouched = by_id["cefr.a1.en.untouched"]
    assert untouched.status == STATUS_NOT_STARTED


def test_compute_course_state_marks_lexical_task_done_at_twenty_percent(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)

    state = compute_level_state(course_dir, up_to_task="T003")
    by_id = {task.task_id: task for task in state.tasks}

    assert by_id["cefr.a1.en.name-animals"].status == STATUS_DONE


def test_compute_course_state_respects_up_to_task_cutoff(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)
    # Going into task position 2, only task 1 has been applied.
    state = compute_level_state(course_dir, up_to_task="T002")
    assert state.up_to_task_index == 2
    assert state.task_positions_applied == ("T001",)
    by_id = {task.task_id: task for task in state.tasks}
    assert by_id["cefr.a1.en.greet"].status == STATUS_IN_PROGRESS
    assert by_id["cefr.a1.en.untouched"].status == STATUS_NOT_STARTED

    # End of course (no cutoff) applies every ordered task.
    end_state = compute_level_state(course_dir)
    end_by_id = {task.task_id: task for task in end_state.tasks}
    assert end_by_id["cefr.a1.en.greet"].status == STATUS_DONE
    assert end_by_id["cefr.a1.en.untouched"].status == STATUS_DONE


def test_compute_course_state_does_not_introduce_annotation_only_concepts(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)
    write_yaml(
        course_dir / "tasks" / "untouched.yaml",
        """task: cefr.a1.en.untouched
outcome: noop
lessons:
- type: core
  title: Hello.
  concepts:
  - excuse-me
  exercises: []
- type: perform
  scenario:
    title: Meet Anna
    turns:
    - role: learner
      expect: Hello, Anna.
      expect_annotated_text: '[Hello](concept:hello), [Anna](concept:anna).'
""",
    )

    state = compute_level_state(course_dir)
    by_id = {task.task_id: task for task in state.tasks}

    assert by_id["cefr.a1.en.greet"].status == STATUS_DONE
    assert by_id["cefr.a1.en.untouched"].status == STATUS_DONE
    anna_ref = CourseConceptReferenceResolver(resolve_level_context(course_dir).target_inventory).resolve("anna")
    assert anna_ref not in state.introduced_concepts


def test_compute_course_state_rejects_invalid_task_arg(tmp_path: Path):
    course_dir = make_minimal_course(tmp_path)
    with pytest.raises(ValueError):
        compute_level_state(course_dir, up_to_task="not-a-task")
