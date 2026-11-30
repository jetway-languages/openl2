"""Structural concept-dose validation for authored lessons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from ..issues import Recommendation, Severity, ValidationIssue
from ..lesson_planning import lesson_address, prior_level_target_refs
from ..target_load import lesson_target_loads
from . import register_validator

if TYPE_CHECKING:
    from ..task_files import TaskSource
    from ..workspace import CourseWorkspace


TASK_CONCEPT_MAX = 7


@register_validator(
    "task-concept-load",
    scopes=("level",),
    description="Caps distinct newly taught Concept targets at 7; review and support do not add load.",
)
def check_task_concept_load(
    course: "CourseWorkspace",
    *,
    language: str,
) -> list[ValidationIssue]:
    del language
    issues: list[ValidationIssue] = []
    for level_name, view in course.levels.items():
        context = view.context()
        try:
            sources = view.repository().load_level_tasks(required=False).tasks
        except (FileNotFoundError, ValueError):
            continue
        issues.extend(task_concept_load_issues(level_name, sources, inventory=context.target_inventory, prior_refs=prior_level_target_refs(view.level_dir)))
    return issues


def task_concept_load_issues(level_name: str, sources: Iterable["TaskSource"], *, inventory=None, prior_refs=()) -> list[ValidationIssue]:
    """Validate the shared new-target count, including prior-level teaching."""
    sources = list(sources)
    loads = lesson_target_loads(sources, inventory=inventory, prior_refs=prior_refs)
    issues: list[ValidationIssue] = []
    for source in sources:
        for lesson in source.document.lessons:
            if lesson.type not in {"core", "expansion"}:
                continue
            load = loads[lesson_address(source, lesson).key]
            override = lesson.concept_dose_override or source.document.concept_dose_override
            issues.extend(_target_lesson_load_issues(level_name, source.task_id, lesson.type,
                getattr(lesson, "name", None), load.new_target_refs,
                maximum=override.maximum if override else TASK_CONCEPT_MAX))
    return issues


def _target_lesson_load_issues(
    level_name: str,
    task_id: str,
    lesson_type: str,
    lesson_name: str | None,
    new_refs: list[str],
    *,
    maximum: int = TASK_CONCEPT_MAX,
) -> list[ValidationIssue]:
    """Count every distinct Concept, including forms sharing a Skill."""
    units = {("concept", ref): [ref] for ref in dict.fromkeys(new_refs)}
    if len(units) <= maximum:
        return []
    lesson_id = lesson_name if lesson_type == "expansion" else lesson_type
    return [
        ValidationIssue(
            severity=Severity.ERROR,
            rule="task-concept-load",
            location=f"{level_name}/tasks.yaml::{task_id}#lesson:{lesson_id}",
            level=level_name,
            message=(
                f"Lesson '{lesson_id}' in task '{task_id}' introduces {len(units)} new pedagogical units "
                f"(overloaded; maximum {maximum})."
            ),
            details={
                "task_id": task_id,
                "lesson": lesson_id,
                "new_unit_count": len(units),
                "maximum": maximum,
                "status": "overloaded",
                "units": [
                    {"kind": kind, "identity": identity, "concept_refs": concept_refs} for (kind, identity), concept_refs in units.items()
                ],
            },
            recommendations=(
                Recommendation(
                    kind="split-task",
                    description=f"Split lesson '{lesson_id}' into multiple session-sized introductions.",
                    args={
                        "task_id": task_id,
                        "lesson": lesson_id,
                        "new_unit_count": len(units),
                        "maximum": maximum,
                    },
                ),
            ),
        )
    ]
