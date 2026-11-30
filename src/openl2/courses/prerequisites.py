"""Explicit teaching gates evaluated against the shared teaching plan."""

from .construction_providers import ProviderGraph
from .exports.compiler import compile_task_teaching_plans
from .issues import Severity, ValidationIssue
from .lesson_planning import lesson_address
from .teaching_plan import exercise_source_key


def prerequisite_issues(context, sources, prior_refs, *, _teaching_tasks=None):
    inventory = getattr(context, 'target_inventory', None)
    if inventory is None or not any(group.prerequisites for group in inventory.concept_sets):
        return []
    graph = ProviderGraph(inventory, context.level)
    try:
        tasks = _teaching_tasks if _teaching_tasks is not None else compile_task_teaching_plans(
            context, sources, prior_refs=prior_refs)
    except (ValueError, KeyError):
        return []  # Source and schedule validators report malformed plans.
    issues = []
    for task in tasks:
        source = task.task_source
        exercises = {exercise_source_key(source, exercise): exercise for exercise in source.document.exercises}
        source_lessons = {lesson_address(source, lesson).key: lesson for lesson in source.document.lessons}
        for lesson in task.teaching_plan.lessons:
            presented = set()
            for step in lesson.steps:
                presented.update(step.unit.introduced_refs)
                exercise = exercises.get(step.unit.source_key)
                for ref in step.unit.introduced_refs:
                    for required in sorted(graph.prerequisite_refs(ref) - step.available_before):
                        issues.append(ValidationIssue(Severity.ERROR, 'task-untaught-prerequisite', str(source.path),
                            f'{ref} requires earlier teaching of {required}; a joint presentation does not satisfy a prerequisite',
                            details={'task_id': source.task_id, 'exercise_id': exercise.id if exercise else None,
                                     'concept_ref': ref, 'prerequisite': required}, level=context.level))
            if context.exercise_source != 'course':
                for declaration in getattr(source_lessons[lesson.key], 'concepts', ()):
                    if declaration.ref in presented:
                        continue
                    for required in sorted(graph.prerequisite_refs(declaration.ref) - lesson.available_before):
                        issues.append(ValidationIssue(Severity.ERROR, 'task-untaught-prerequisite', str(source.path),
                            f'{declaration.ref} requires earlier teaching of {required}',
                            details={'task_id': source.task_id, 'concept_ref': declaration.ref,
                                     'prerequisite': required}, level=context.level))
    return issues
