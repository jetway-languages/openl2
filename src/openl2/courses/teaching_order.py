"""Validate lesson boundaries and the existence of a local introduction order."""
from __future__ import annotations

from .context import LevelContext
from .exports.compiler import compile_task_teaching_plans
from .teaching_plan import resolve_task_introduction_units
from .issues import Severity, ValidationIssue
from .lesson_planning import LessonScheduleError, lesson_address
from .prerequisites import prerequisite_issues
from .task_files import TaskSource
from .task_material_text import ConceptCatalog


def teaching_order_issues(
    context: LevelContext, sources: list[TaskSource], catalog: ConceptCatalog, prior_refs: set[str],
    *, _teaching_tasks=None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    by_lesson = {lesson_address(source, lesson).key: (source, lesson)
                 for source in sources for lesson in source.document.lessons}
    try:
        tasks = _teaching_tasks if _teaching_tasks is not None else compile_task_teaching_plans(
            context, sources, concept_catalog=catalog, prior_refs=prior_refs)
    except LessonScheduleError as error:
        for cycle in error.cycles:
            # One finding per affected task, including cross-task cycles in
            # scoped MCP previews. Downstream blocked tasks are not extra errors.
            affected = dict.fromkeys(by_lesson[key][0].task_id for key in cycle)
            for task_id in affected:
                key = next(key for key in cycle if by_lesson[key][0].task_id == task_id)
                source, lesson = by_lesson[key]
                issues.append(ValidationIssue(
                    Severity.ERROR, "task-lesson-order-cycle", f"{source.path}#{lesson_address(source, lesson).key}",
                    "No valid lesson order satisfies teaching prerequisites and fixed task order: " + " -> ".join((*cycle, cycle[0])),
                    details={"task_id": task_id, "lesson_name": getattr(lesson, "name", lesson.type), "actual": " -> ".join(cycle)},
                    level=context.level,
                ))
        return issues
    except (ValueError, KeyError):
        return issues
    issues.extend(prerequisite_issues(context, sources, prior_refs, _teaching_tasks=tasks))
    if context.exercise_source != "course":
        return issues
    for task in tasks:
        source = task.task_source
        resolution = resolve_task_introduction_units(task)
        unresolved = set(resolution.unresolved_refs)
        for lesson in source.document.lessons:
            if lesson.type not in {"core", "expansion"}:
                continue
            blocked = [concept.ref for concept in lesson.concepts if concept.ref in unresolved]
            if not blocked:
                continue
            issues.append(ValidationIssue(
                Severity.ERROR, "task-lesson-introduction-order", f"{source.path}#{lesson_address(source, lesson).key}",
                "No valid introduction order for " + ", ".join(blocked)
                + ". Supply an independent introduction or a genuine joint presentation in this lesson; "
                "incidental annotation and teaching in another lesson do not introduce these targets.",
                details={"task_id": source.task_id, "lesson_name": getattr(lesson, "name", lesson.type), "concept_refs": blocked},
                level=context.level,
            ))
    return issues
