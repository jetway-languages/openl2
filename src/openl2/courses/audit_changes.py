"""Deterministic semantic-check invalidation for authored course changes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import audit_checks
from .io import concept_display_text
from .issues import ValidationIssue
from .target_authoring import load_course_inventory

if TYPE_CHECKING:
    from .operations import Operation
    from .workspace import CourseWorkspace


JSON = dict[str, Any]


@dataclass(frozen=True)
class AuditRunResult:
    skipped: bool = False
    reason: str = ""
    findings: tuple[ValidationIssue, ...] = ()
    validation_errors: tuple[ValidationIssue, ...] = ()
    ran: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        return len(self.findings)

    def to_payload(
        self,
        *,
        issue_payload: Callable[[ValidationIssue], JSON],
    ) -> JSON:
        payload: JSON = {
            "skipped": self.skipped,
            "findings": [issue_payload(issue) for issue in self.findings],
            "count": self.count,
        }
        if self.reason:
            payload["reason"] = self.reason
        if self.validation_errors:
            payload["validation_errors"] = [issue_payload(issue) for issue in self.validation_errors]
        if self.ran:
            payload["ran"] = list(self.ran)
        return payload


def resolve_scope(course: "CourseWorkspace", focus_level: str, scope: str) -> tuple[tuple[str, ...] | None, str]:
    normalized = (scope or "focus").strip().lower()
    if normalized in {"all", "course", "whole-course", "whole_course"}:
        return None, "course"
    if normalized in {"", "focus", "auto"}:
        return (focus_level.lower(),), "focus"
    if normalized == "level":
        return (focus_level.lower(),), "level"
    if normalized not in course.level_names:
        raise KeyError(f"Unknown audit scope {scope!r}")
    return (normalized,), normalized


def merge_audit_checks(
    left: audit_checks.AuditCheckIds,
    right: audit_checks.AuditCheckIds,
) -> audit_checks.AuditCheckIds:
    merged = {scope: set(check_ids) for scope, check_ids in left.items()}
    for scope, check_ids in right.items():
        merged.setdefault(scope, set()).update(check_ids)
    return merged


def _skills_containing_concept(course: "CourseWorkspace", concept: str) -> set[str]:
    target = concept.strip().casefold()
    if not target:
        return set()
    names = set()
    for view in course.levels.values():
        try:
            records = view.context().skill_records
        except (FileNotFoundError, ValueError):
            continue
        for record in records:
            if any(concept_display_text(item).strip().casefold() == target for item in record.skill.get("concepts") or []):
                names.add(record.skill_name)
    return names


def _skill_check_ids(course: "CourseWorkspace", skill_names: set[str]) -> set[str]:
    keys = set()
    wanted = {name.strip().casefold() for name in skill_names if name.strip()}
    target = getattr(course, "resolved_target", None)
    track_root = getattr(target, "track_root", course.course_dir)
    inventory = load_course_inventory(Path(track_root) / "concepts.yaml").compile()
    for skill in inventory.skills:
        if skill.name.casefold() in wanted or skill.key.casefold() in wanted:
            keys.add(audit_checks.skill_check_id(skill.key))
    return keys


def task_audit_checks(course: "CourseWorkspace", level: str, task_ids: set[str]) -> audit_checks.AuditCheckIds:
    """Return the current checks for affected tasks plus their level and course arcs."""

    if not task_ids:
        return {}
    checks: audit_checks.AuditCheckIds = {
        "level": {audit_checks.level_check_id(level)},
        "course": {audit_checks.course_check_id()},
    }
    try:
        repository = course.levels[level].repository()
    except KeyError:
        return checks
    ordered_ids = set(repository.load_task_order(required=False).tasks)
    for task_id in task_ids & ordered_ids:
        try:
            document = repository.load_task_file_document(task_id)
        except (FileNotFoundError, KeyError):
            continue
        checks.setdefault("task", set()).add(audit_checks.task_check_id(level, task_id))
        checks.setdefault("task_material", set()).add(audit_checks.task_material_check_id(level, task_id))
        checks.setdefault("lesson", set()).update(
            audit_checks.lesson_check_id(level, task_id, audit_checks.lesson_audit_key(lesson))
            for lesson in document.lessons
            if lesson.type in {"core", "expansion"}
        )
        checks.setdefault("exercise", set()).update(
            audit_checks.exercise_check_id(level, task_id, audit_checks.exercise_audit_key(lesson, exercise_index, exercise))
            for lesson in document.lessons
            if lesson.type in {"core", "expansion"}
            for exercise_index, exercise in enumerate(lesson.exercises)
        )
    return checks


def _task_boundary_checks(level: str, task_ids: set[str]) -> audit_checks.AuditCheckIds:
    return {
        "task": {audit_checks.task_check_id(level, task_id) for task_id in task_ids},
        "task_material": {audit_checks.task_material_check_id(level, task_id) for task_id in task_ids},
    }


def _lesson_boundary_check(
    level: str,
    task_id: str,
    lesson_type: str,
    lesson_name: str = "",
) -> str:
    lesson_key = f"expansion:{lesson_name}" if lesson_type == "expansion" else lesson_type
    return audit_checks.lesson_check_id(level, task_id, lesson_key)


def _material_boundary_checks(
    level: str,
    addresses: set[tuple[str, str, str]],
    *,
    exercise_ids: set[tuple[str, str]] = frozenset(),
) -> audit_checks.AuditCheckIds:
    task_ids = {task_id for task_id, _lesson_type, _lesson_name in addresses}
    checks: audit_checks.AuditCheckIds = {
        "task_material": {audit_checks.task_material_check_id(level, task_id) for task_id in task_ids},
        "lesson": {_lesson_boundary_check(level, task_id, lesson_type, lesson_name) for task_id, lesson_type, lesson_name in addresses},
    }
    if exercise_ids:
        checks["exercise"] = {audit_checks.exercise_check_id(level, task_id, exercise_id) for task_id, exercise_id in exercise_ids}
    return checks


def _lesson_exercise_ids(
    course: "CourseWorkspace",
    level: str,
    task_id: str,
    lesson_type: str,
    lesson_name: str = "",
) -> set[tuple[str, str]]:
    try:
        document = course.levels[level].repository().load_task_file_document(task_id)
    except (FileNotFoundError, KeyError, ValueError):
        return set()
    for lesson in document.lessons:
        if lesson.type != lesson_type or (lesson_type == "expansion" and lesson.name != lesson_name):
            continue
        return {(task_id, exercise.id) for exercise in lesson.exercises if exercise.id}
    return set()


def current_audit_checks(
    course: "CourseWorkspace",
    checks: audit_checks.AuditCheckIds,
) -> audit_checks.AuditCheckIds:
    """Drop affected check IDs that no longer exist in the current course."""

    current: audit_checks.AuditCheckIds = {}
    task_scopes = {"task", "task_material", "lesson", "exercise"} & checks.keys()
    available_by_scope = {scope: set() for scope in task_scopes}
    if task_scopes:
        # A mixed batch asks about these boundaries repeatedly. Resolve the
        # ordered source once, preserving the exact same stable check IDs.
        documents = course.focus_view.repository().load_level_tasks(required=False).tasks
        for source in documents:
            document = source.document
            if "task" in task_scopes:
                available_by_scope["task"].add(audit_checks.task_check_id(course.focus, document.task))
            if "task_material" in task_scopes:
                available_by_scope["task_material"].add(audit_checks.task_material_check_id(course.focus, document.task))
            for lesson in document.lessons:
                if lesson.type not in {"core", "expansion"}:
                    continue
                if "lesson" in task_scopes:
                    available_by_scope["lesson"].add(audit_checks.lesson_check_id(course.focus, document.task, audit_checks.lesson_audit_key(lesson)))
                if "exercise" in task_scopes:
                    available_by_scope["exercise"].update(audit_checks.exercise_check_id(course.focus, document.task,
                        audit_checks.exercise_audit_key(lesson, i, exercise)) for i, exercise in enumerate(lesson.exercises))
    for scope, selected_ids in checks.items():
        available_ids = available_by_scope[scope] if scope in available_by_scope else set(audit_checks.check_ids_for_scope(course, scope, levels=(course.focus,)))
        retained = selected_ids & available_ids
        if retained:
            current[scope] = retained
    return current


def operation_audit_checks(course: "CourseWorkspace", operation: "Operation") -> audit_checks.AuditCheckIds:
    """Return the check IDs whose evidence can change after one operation."""

    skills: set[str] = set()
    task_ids: set[str] = set()
    op = str(getattr(operation, "op", "") or "")
    for attr in ("skill", "skill_name", "to_skill", "source_skill", "destination_skill", "target_skill"):
        value = getattr(operation, attr, "")
        if isinstance(value, str) and value.strip():
            skills.add(value.strip())
    if not getattr(operation, "skill", "") and op in {"set_concept_pos", "set_concept_sense", "set_concept_level"}:
        concept = getattr(operation, "concept", "")
        if isinstance(concept, str):
            skills.update(_skills_containing_concept(course, concept))
    if op == "rename_skill":
        skills.update({getattr(operation, "old_name", ""), getattr(operation, "new_name", "")})
    if op == "split_skill":
        skills.add(getattr(operation, "source_skill", ""))
        skills.update(name for name, _concepts in getattr(operation, "into", ()) if name)
    inventory_changed = op in {"replace_course_inventory", "revise_course_inventory", "update_concept_glosses", "move_inventory_concepts", "migrate_level_inventory", "set_exercise_source"}
    if op in {
        "create_task",
        "rename_task",
        "delete_task",
        "set_task_outcome",
        "set_task_register",
        "set_concept_dose_override",
        "set_task_level_outcomes",
        "set_integrative_lesson_modalities",
        "add_concept_to_task",
        "remove_concept_from_task",
        "update_lesson_targets",
        "replace_task_lessons",
        "choose_material_derivation",
        "save_material_analysis",
        "set_refactor_text_analysis",
        "replace_media_lesson",
        "set_exercise_occurrences",
        "set_turn_occurrences",
        "revise_course_inventory",
    }:
        values = getattr(operation, "task_ids", ()) if op == "revise_course_inventory" else (getattr(operation, "task_id", ""),)
        task_ids.update(str(task_id).strip() for task_id in values if str(task_id).strip())
    if op in {"move_lesson_targets", "rehome_lesson_targets", "move_expansion_lesson"}:
        task_ids.update(str(task_id).strip() for task_id in getattr(operation, "task_ids", ()) if str(task_id).strip())

    checks: audit_checks.AuditCheckIds = {}
    if op in {"save_material_analysis", "set_refactor_text_analysis"}:
        address = operation.address
        if operation.prediction:
            # One shared text snapshot can affect multiple exercise boundaries.
            for scope in ("exercise", "lesson", "task_material"):
                checks[scope] = set(audit_checks.check_ids_for_scope(course, scope))
        else:
            checks = {
                "exercise": {audit_checks.exercise_check_id(address.level, address.task_id, address.exercise_id)},
                "lesson": {audit_checks.lesson_check_id(address.level, address.task_id,
                    address.lesson_type + (":" + address.lesson_name if address.lesson_name else ""))},
                "task_material": {audit_checks.task_material_check_id(address.level, address.task_id)},
            }
        return checks
    if op == "migrate_material_analysis":
        return {scope: set(audit_checks.check_ids_for_scope(course, scope))
                for scope in ("exercise", "lesson", "task_material")}
    if inventory_changed:
        for scope in ("skill", "concept_set", "skill_cluster"):
            checks[scope] = set(audit_checks.check_ids_for_scope(course, scope))
        checks["course"] = {audit_checks.course_check_id()}
    if op == "set_exercise_source":
        for scope in ("task_material", "lesson", "exercise"):
            checks[scope] = set(audit_checks.check_ids_for_scope(course, scope))
    if skills:
        checks["skill"] = _skill_check_ids(course, skills)
        checks["skill_cluster"] = {audit_checks.skill_cluster_check_id()}
    level = str(getattr(operation, "level", "") or course.focus)
    if op in {"create_task", "rename_task", "delete_task"} and task_ids:
        checks = merge_audit_checks(checks, task_audit_checks(course, level, task_ids))
    elif op in {"set_level_outcomes", "update_level_criteria"}:
        level_task_ids = {source.task_id for source in course.levels[level].repository().load_level_tasks(required=False).tasks}
        checks = merge_audit_checks(
            checks,
            task_audit_checks(course, level, level_task_ids)
            if level_task_ids
            else {
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op == "move_task":
        checks = merge_audit_checks(
            checks,
            {
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op in {"set_task_outcome", "set_task_register", "set_concept_dose_override"} and task_ids:
        checks = merge_audit_checks(
            checks,
            {
                **_task_boundary_checks(level, task_ids),
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op in {"set_task_level_outcomes", "set_integrative_lesson_modalities"} and task_ids:
        checks = merge_audit_checks(
            checks,
            {
                **_task_boundary_checks(level, task_ids),
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op == "update_lesson_targets" and task_ids:
        address = (
            str(getattr(operation, "task_id", "")),
            str(getattr(operation, "lesson_type", "")),
            str(getattr(operation, "lesson_name", "")),
        )
        checks = merge_audit_checks(
            checks,
            {
                **_task_boundary_checks(level, task_ids),
                "lesson": {_lesson_boundary_check(level, *address)},
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op in {"move_lesson_targets", "rehome_lesson_targets"} and task_ids:
        addresses = {
            (
                str(getattr(operation, "from_task_id", "")),
                str(getattr(operation, "from_lesson_type", "")),
                str(getattr(operation, "from_lesson_name", "")),
            ),
            (
                str(getattr(operation, "to_task_id", "")),
                str(getattr(operation, "to_lesson_type", "")),
                str(getattr(operation, "to_lesson_name", "")),
            ),
        }
        exercise_ids: set[tuple[str, str]] = set()
        if op == "rehome_lesson_targets":
            exercise_ids.update(
                (str(getattr(operation, "from_task_id", "")), exercise_id)
                for exercise_id in getattr(operation, "remove_source_exercise_ids", ())
            )
            exercise_ids.update(
                (str(getattr(operation, "to_task_id", "")), str(exercise.get("id") or ""))
                for exercise in getattr(operation, "destination_exercises", ())
                if str(exercise.get("id") or "")
            )
        checks = merge_audit_checks(
            checks,
            {
                **_task_boundary_checks(level, task_ids),
                **_material_boundary_checks(level, addresses, exercise_ids=exercise_ids),
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op == "move_expansion_lesson" and task_ids:
        source_name = str(getattr(operation, "expansion_name", ""))
        destination_name = str(getattr(operation, "new_name", "") or source_name)
        addresses = {
            (str(getattr(operation, "from_task_id", "")), "expansion", source_name),
            (str(getattr(operation, "to_task_id", "")), "expansion", destination_name),
        }
        exercise_ids = {
            exercise_id
            for task_id, lesson_type, lesson_name in addresses
            for exercise_id in _lesson_exercise_ids(course, level, task_id, lesson_type, lesson_name)
        }
        checks = merge_audit_checks(
            checks,
            {
                **_task_boundary_checks(level, task_ids),
                **_material_boundary_checks(level, addresses, exercise_ids=exercise_ids),
                "level": {audit_checks.level_check_id(level)},
                "course": {audit_checks.course_check_id()},
            },
        )
    elif op in {
        "update_exercise_targets",
        "add_lesson_exercise",
        "replace_lesson_exercise",
        "reorder_lesson_exercise",
    }:
        task_id = str(getattr(operation, "task_id", ""))
        address = {
            (
                task_id,
                str(getattr(operation, "lesson_type", "")),
                str(getattr(operation, "lesson_name", "")),
            )
        }
        exercise_ids = set() if op == "reorder_lesson_exercise" else {(task_id, str(getattr(operation, "exercise_id", "")))}
        checks = merge_audit_checks(
            checks,
            _material_boundary_checks(level, address, exercise_ids=exercise_ids),
        )
    elif task_ids:
        checks = merge_audit_checks(checks, task_audit_checks(course, level, task_ids))
    if op == "set_concept_dose_override" and getattr(operation, "lesson_type", "task") != "task":
        checks = merge_audit_checks(checks, {"lesson": {
            _lesson_boundary_check(level, str(getattr(operation, "task_id", "")),
                                   str(getattr(operation, "lesson_type", "")), str(getattr(operation, "lesson_name", "")))
        }})
    return checks


def client_audit_required(checks: audit_checks.AuditCheckIds, *, skip: bool = False) -> AuditRunResult:
    if skip:
        return AuditRunResult(skipped=True, reason="skip_audit=true")
    if not checks:
        return AuditRunResult(skipped=True, reason="no affected audit checks")
    return AuditRunResult(skipped=True, reason="client audit results required")
