from pathlib import Path

import pytest
import yaml

from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_layout import teaching_placements
from openl2.courses.inventory_models import CourseConceptSetInput
from openl2.courses.operations import MigrateLevelInventoryOp, MoveInventoryConceptsOp, SetExerciseSourceOp, OperationError
from openl2.courses.target_authoring import course_authoring_content_hash, load_course_inventory
from openl2.courses.target_validation import validate_target_course
from openl2.courses.task_validation import validate_task_files
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.course_design import get_level_inventory, apply_set_exercise_source, create_course, create_level, apply_add_course_concept_sets
from openl2.plugins.jetway.sync import collect_level_learning_tasks, course_inventory_payload


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


@pytest.fixture
def track(tmp_path, monkeypatch):
    root = tmp_path / "courses" / "sample"
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(root.parent))
    write(root / "course.yaml", {"course_id": "sample", "default_track": "en",
                               "default_level": "a1", "exercise_source": "runtime"})
    for level in ["a1", "a2"]:
        write(root / level / "tasks.yaml", {"tasks": []})
    write(root / "concepts.yaml", {"course": "sample", "language": "en", "concept_sets": [
        {"name": "Food", "kind": "lexical", "concepts": [
            {"text": "apple", "sense": "a fruit"}, {"text": "pear", "sense": "a fruit"}, {"text": "plum", "sense": "a fruit"},
            {"text": "banana", "sense": "a fruit"}, {"text": "orange", "sense": "a fruit"},
            {"text": "peach", "sense": "a fruit"}, {"text": "grape", "sense": "a fruit"}]},
        {"name": "Questions", "kind": "skill", "skill": {"type": "syntax"},
         "concepts": [{"text": "what <Food>"}, {"text": "why <Food>"}]},
    ]})
    for level, concepts in [("a1", ["apple", "banana", "orange", "what <Food>"]), ("a2", ["pear", "peach", "grape", "why <Food>"])]:
        write(root / level / "tasks.yaml", {"tasks": [f"sample.{level}.eat"]})
        write(root / level / "tasks" / "eat.yaml", {"task": f"sample.{level}.eat", "outcome": "ask about food",
              "lessons": [{"type": "core", "title": "I eat apples", "concepts": concepts}]})
    return root


def migrate(root):
    workspace = CourseWorkspace(root)
    workspace.apply(MigrateLevelInventoryOp(course_authoring_content_hash(root)))
    return load_course_inventory(root / "concepts.yaml")


def test_migration_preserves_identities_and_shared_skills(track):
    before = load_course_inventory(track / "concepts.yaml").compile()
    after = migrate(track).compile()
    assert not (track / "concepts.yaml").exists()
    assert (track / "concepts.unassigned.yaml").exists()
    assert before.concepts == after.concepts
    assert before.skills == after.skills
    foods = [g for g in after.concept_sets if g.name == "Food"]
    assert {g.level for g in foods} == {None, "a1", "a2"}
    assert len({g.key for g in foods}) == 3
    for level in ["a1", "a2"]:
        assert resolve_level_context(track / level).target_inventory == after
        assert not validate_task_files(resolve_level_context(track / level))


def test_move_unplaced_concept_to_level_inbox_is_revision_checked(track):
    source = migrate(track)
    token = course_authoring_content_hash(track)
    workspace = CourseWorkspace(track)
    workspace.apply(MoveInventoryConceptsOp(token, ("plum",), "a2"))
    page = get_level_inventory("sample", "a2", inbox_only=True, limit=1)
    assert [c["text"] for c in page["concepts"]] == ["plum"]
    assert page["concepts"][0]["placements"] == []
    assert page["content_hash"] != token
    with pytest.raises(OperationError, match="revision conflict"):
        workspace.apply(MoveInventoryConceptsOp(token, ("plum",), "a1"))
    assert source.compile().skills == load_course_inventory(track / "concepts.yaml").compile().skills


def test_rename_level_set_preserves_other_level_and_skill(track):
    source = migrate(track)
    old = source.compile()
    groups = [g.model_copy(update={"name": "Basic questions"}) if g.level == "a1" and g.skill else g for g in source.concept_sets]
    new = source.model_copy(update={"concept_sets": groups}).compile()
    assert old.skills == new.skills
    assert next(g for g in old.concept_sets if g.level == "a2" and g.skill) == next(g for g in new.concept_sets if g.level == "a2" and g.skill)


def test_duplicate_home_level_is_rejected(track):
    source = migrate(track)
    first = next(g for g in source.concept_sets if g.level == "a1" and g.name == "Food")
    with pytest.raises(ValueError, match="more than one home level"):
        source.model_copy(update={"concept_sets": [*source.concept_sets, first.model_copy(update={"level": "a2", "name": "Other"})]}).compile()


def test_runtime_lessons_export_explicit_policy_and_level_ownership(track):
    migrate(track)
    context = resolve_level_context(track / "a1")
    lesson = collect_level_learning_tasks(context)[0]["lessons"][0]
    assert lesson["exercise_source"] == "runtime"
    assert lesson["exercise_templates"] == []
    assert {g["level_key"] for g in course_inventory_payload(context)["concept_sets"]} == {None, "a1", "a2"}
    assert not [i for i in validate_target_course(track).readiness_issues if i.severity == "error"]
    workspace = CourseWorkspace(track)
    old_hash = course_authoring_content_hash(track)
    workspace.apply(SetExerciseSourceOp(old_hash, "course"))
    assert course_authoring_content_hash(track) != old_hash
    assert {i.code for i in validate_target_course(track).readiness_issues if i.severity == "error"} == {"course.lesson_exercises_required"}
    # Switching to authored exercises now requires a local introduction for
    # the question pattern; the lexical targets can use standalone fallbacks.
    issues = validate_task_files(resolve_level_context(track / "a1"))
    assert {issue.rule for issue in issues} == {"task-lesson-introduction-order"}
    assert len(issues[0].details["concept_refs"]) == 1


def test_inbox_ignores_incidental_annotation(track):
    source = migrate(track)
    path = track / "a1" / "tasks" / "eat.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["lessons"][0]["exercises"] = [{"type": "utterance", "id": "E1", "annotated_text": "[plum](concept:plum)"}]
    write(path, raw)
    placements = teaching_placements(track, source)
    ref = next(f"concept:{c.key}" for c in source.compile().concepts if c.text == "plum")
    assert ref not in placements
    assert "task-runtime-exercises-forbidden" in {i.rule for i in validate_task_files(resolve_level_context(track / "a1"))}


def test_scratch_preserves_policy_hash(track):
    migrate(track)
    workspace = CourseWorkspace(track)
    with workspace.scratch() as scratch:
        assert course_authoring_content_hash(track) == course_authoring_content_hash(scratch.course_dir)
        assert scratch.focus_view.context().exercise_source == "runtime"


def test_policy_tool_checks_revision_and_preserves_authored_material(track):
    migrate(track)
    token = course_authoring_content_hash(track)
    result = apply_set_exercise_source("sample", "course", token, level="a1")
    assert result["metadata"]["exercise_source"] == "course"
    with pytest.raises(OperationError, match="revision conflict"):
        apply_set_exercise_source("sample", "runtime", token, level="a1")
    path = track / "a1" / "tasks" / "eat.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["lessons"][0]["exercises"] = [{"type": "utterance", "id": "E1", "annotated_text": "[apple](concept:apple)"}]
    write(path, raw)
    with pytest.raises(OperationError, match="Remove authored exercises"):
        apply_set_exercise_source("sample", "runtime", course_authoring_content_hash(track), level="a1")
    assert yaml.safe_load(path.read_text())["lessons"][0]["exercises"]


def test_first_set_in_empty_level_is_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path / "courses"))
    create_course("fresh", "Fresh", track="en", language="en")
    create_level("fresh", "a1")
    root = tmp_path / "courses" / "fresh"
    result = apply_add_course_concept_sets(
        "fresh", [CourseConceptSetInput(name="Food", kind="lexical", concepts=[{"text": "apple", "sense": "a fruit"}])],
        course_authoring_content_hash(root), level="a1",
    )
    assert result["ok"]
    assert not (root / "concepts.yaml").exists()
    assert get_level_inventory("fresh", "a1", inbox_only=True)["total"] == 1


def test_shared_skill_dependency_resolves_locally(track):
    source = migrate(track)
    question_skill = next(skill for skill in source.compile().skills if skill.name == "Questions")
    groups = [g.model_copy(update={"prerequisites": [question_skill.key]}) if g.level == "a1" and g.name == "Food" else g
              for g in source.concept_sets]
    compiled = source.model_copy(update={"concept_sets": groups}).compile()
    question_set = next(g for g in compiled.concept_sets if g.level == "a1" and g.name == "Questions")
    assert next(g for g in compiled.concept_sets if g.level == "a1" and g.name == "Food").prerequisites == [question_set.key]


def test_inbox_only_level_requires_teaching_before_publication(track):
    migrate(track)
    write(track / "a2" / "tasks.yaml", {"tasks": []})
    issues = validate_target_course(track).readiness_issues
    assert any(i.code == "course.inventory_level_empty" and i.path == "a2/concepts.yaml" for i in issues)
