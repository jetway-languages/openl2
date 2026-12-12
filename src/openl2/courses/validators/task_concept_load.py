"""Structural concept-dose validation for authored lessons."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from ..issues import Recommendation, Severity, ValidationIssue
from ..lesson_planning import lesson_address, lesson_annotation_refs, prior_level_target_refs
from ..preparation import PreparationSession
from ..target_load import lesson_target_loads
from . import register_validator

if TYPE_CHECKING:
    from ..task_files import TaskSource
    from ..workspace import CourseWorkspace


TASK_CONCEPT_MAX = 7
CLOSED_CLASS_TASK_MAX = 2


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


@register_validator(
    "task-closed-class-overload",
    scopes=("level",),
    description="Warns when a Spine Core lesson introduces more than 2 new targets from the same closed_class.",
)
def check_task_closed_class_overload(
    course: "CourseWorkspace",
    *,
    language: str,
) -> list[ValidationIssue]:
    del language
    issues: list[ValidationIssue] = []
    for level_name, view in course.levels.items():
        try:
            context = view.context()
            sources = view.repository().load_level_tasks(required=False).tasks
        except (FileNotFoundError, ValueError):
            continue
        issues.extend(
            task_closed_class_overload_issues(
                level_name,
                sources,
                inventory=context.target_inventory,
                prior_refs=prior_level_target_refs(view.level_dir),
            )
        )
    return issues


def task_closed_class_overload_issues(
    level_name: str,
    sources: Iterable["TaskSource"],
    *,
    inventory=None,
    prior_refs=(),
    maximum: int = CLOSED_CLASS_TASK_MAX,
) -> list[ValidationIssue]:
    """Warn when a Spine Core lesson introduces > maximum new targets from one closed_class."""
    if inventory is None:
        return []
    closed_class_by_ref: dict[str, str] = {}
    text_by_ref: dict[str, str] = {}
    for concept in getattr(inventory, "concepts", ()):
        feats = getattr(concept, "features", None) or {}
        closed_class = feats.get("closed_class")
        if not closed_class:
            continue
        canonical_ref = f"concept:{concept.key}"
        closed_class_by_ref[canonical_ref] = closed_class
        text_by_ref[canonical_ref] = concept.text
        if getattr(concept, "authoring_id", None):
            authoring_ref = f"concept:{concept.authoring_id}"
            closed_class_by_ref[authoring_ref] = closed_class
            text_by_ref[authoring_ref] = concept.text
    if not closed_class_by_ref:
        return []

    sources = list(sources)
    loads = lesson_target_loads(sources, inventory=inventory, prior_refs=prior_refs)
    issues: list[ValidationIssue] = []
    for source in sources:
        for lesson in source.document.lessons:
            if lesson.type != "core":
                continue
            if lesson.concept_dose_override or source.document.concept_dose_override:
                continue
            load = loads[lesson_address(source, lesson).key]
            grouped: dict[str, list[str]] = {}
            for ref in dict.fromkeys(load.new_target_refs):
                cls = closed_class_by_ref.get(ref)
                if cls:
                    grouped.setdefault(cls, []).append(ref)
            for closed_class, class_refs in sorted(grouped.items()):
                if len(class_refs) <= maximum:
                    continue
                labels = ", ".join(text_by_ref.get(r, r) for r in class_refs)
                issues.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="task-closed-class-overload",
                        location=f"{level_name}/tasks.yaml::{source.task_id}#lesson:{lesson.type}",
                        level=level_name,
                        message=(
                            f"Lesson '{lesson.type}' in task '{source.task_id}' introduces {len(class_refs)} new "
                            f"'{closed_class}' targets ({labels}); anchor 1–2 exemplars and weave remaining "
                            f"closed-class items via downstream carrier slots (maximum {maximum})."
                        ),
                        details={
                            "task_id": source.task_id,
                            "lesson": lesson.type,
                            "closed_class": closed_class,
                            "new_closed_class_count": len(class_refs),
                            "maximum": maximum,
                            "concept_refs": class_refs,
                        },
                    )
                )
    return issues


@register_validator(
    "task-closed-class-unwoven",
    scopes=("level",),
    description="Warns when a newly taught closed_class target is neither used in integrative material nor combined with non-sibling task targets in Core.",
)
def check_task_closed_class_unwoven(
    course: "CourseWorkspace",
    *,
    language: str,
) -> list[ValidationIssue]:
    del language
    issues: list[ValidationIssue] = []
    for level_name, view in course.levels.items():
        try:
            context = view.context()
            if context.exercise_source == "runtime":
                continue
            sources = view.repository().load_level_tasks(required=False).tasks
        except (FileNotFoundError, ValueError):
            continue
        issues.extend(
            task_closed_class_unwoven_issues(
                level_name,
                sources,
                inventory=context.target_inventory,
                prior_refs=prior_level_target_refs(view.level_dir),
            )
        )
    return issues


def task_closed_class_unwoven_issues(
    level_name: str,
    sources: Iterable["TaskSource"],
    *,
    inventory=None,
    prior_refs=(),
) -> list[ValidationIssue]:
    """Warn when a newly taught closed_class target sits isolated in Core without host-frame or integrative weaving."""
    if inventory is None:
        return []
    closed_class_by_ref: dict[str, str] = {}
    text_by_ref: dict[str, str] = {}
    for concept in getattr(inventory, "concepts", ()):
        feats = getattr(concept, "features", None) or {}
        closed_class = feats.get("closed_class")
        if not closed_class:
            continue
        canonical_ref = f"concept:{concept.key}"
        closed_class_by_ref[canonical_ref] = closed_class
        text_by_ref[canonical_ref] = concept.text
        if getattr(concept, "authoring_id", None):
            authoring_ref = f"concept:{concept.authoring_id}"
            closed_class_by_ref[authoring_ref] = closed_class
            text_by_ref[authoring_ref] = concept.text
    if not closed_class_by_ref:
        return []

    sources = list(sources)
    loads = lesson_target_loads(sources, inventory=inventory, prior_refs=prior_refs)
    preparation = PreparationSession(inventory, level_name)
    issues: list[ValidationIssue] = []
    for source in sources:
        document = source.document
        integrative_lessons = [les for les in document.lessons if les.type != "core"]
        integrative_refs: set[str] = set()
        for les in integrative_lessons:
            integrative_refs.update(
                lesson_annotation_refs(les, inventory, level=level_name, _preparation=preparation)
            )
        for lesson in document.lessons:
            if lesson.type != "core":
                continue
            if lesson.concept_dose_override or document.concept_dose_override:
                continue
            if not lesson.exercises and not integrative_lessons:
                continue
            load = loads[lesson_address(source, lesson).key]
            new_closed = [
                ref for ref in dict.fromkeys(load.new_target_refs) if ref in closed_class_by_ref
            ]
            if not new_closed:
                continue
            all_core_targets = set(load.new_target_refs) | set(load.review_target_refs)
            ex_ref_sets = [
                preparation.refs(ex.model_dump(mode="json", exclude_none=True))
                for ex in lesson.exercises
            ]
            for ref in new_closed:
                closed_class = closed_class_by_ref[ref]
                non_siblings = {
                    target for target in all_core_targets if closed_class_by_ref.get(target) != closed_class
                }
                if not non_siblings and not integrative_lessons:
                    continue
                in_integrative = ref in integrative_refs
                in_host_frame = any(
                    ref in ex_refs and bool(ex_refs & non_siblings)
                    for ex_refs in ex_ref_sets
                )
                if in_integrative or in_host_frame:
                    continue
                label = text_by_ref.get(ref, ref)
                issues.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="task-closed-class-unwoven",
                        location=f"{level_name}/tasks.yaml::{source.task_id}#lesson:{lesson.type}",
                        level=level_name,
                        message=(
                            f"Closed-class '{closed_class}' target '{label}' ({ref}) in task '{source.task_id}' "
                            "is neither used in the integrative activity nor practiced with any non-sibling target "
                            "of this task in Core; weave it into a natural carrier slot of the host task or re-home it."
                        ),
                        details={
                            "task_id": source.task_id,
                            "lesson": lesson.type,
                            "closed_class": closed_class,
                            "concept_ref": ref,
                            "label": label,
                        },
                    )
                )
    return issues


def task_concept_load_issues(level_name: str, sources: Iterable["TaskSource"], *, inventory=None, prior_refs=()) -> list[ValidationIssue]:
    """Validate the shared new-target count, including prior-level teaching."""
    sources = list(sources)
    loads = lesson_target_loads(sources, inventory=inventory, prior_refs=prior_refs)
    issues: list[ValidationIssue] = []
    for source in sources:
        for lesson in source.document.lessons:
            if lesson.type != "core":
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
    lesson_id = lesson_type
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
