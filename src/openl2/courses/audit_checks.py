"""Prepare, attest, and persist semantic course-quality checks.

The MCP contract deliberately exposes only stable check and object references.
Storage hashes, file names, and batching are server concerns.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Literal
from urllib.parse import quote, unquote

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from openl2.courses.json_types import JsonValue

from .analysis_store import AnalysisStore, TextLocation, address_for_material
from .build_session import build_index, build_session
from .concept_authoring_rules import ResolvedConceptAuthoringRules, load_concept_authoring_rules
from .concept_review import InclusionReason, select_review_inventory
from .course_project import OPEN_CLOSURE, find_course_root, load_course_metadata
from .course_rulebook import CourseRule, RuleObject, RuleScope, load_course_rulebook
from .derivation_validation import material_fields
from .exercise_preview import (
    ExercisePreviewContext,
    build_exercise_preview_context,
    preview_exercise,
    preview_integrative_lesson,
    preview_task_walkthrough,
    preview_vocab_pack_walkthrough,
)
from .inventory_models import GenuineSkill, TargetCourseInventory
from .issues import Severity, ValidationIssue
from .lesson_planning import annotation_refs_in_payload, compile_lesson_schedule
from .repository import LevelRepository
from .target_authoring import load_course_inventory
from .task_files import TaskDocument, TaskExercise, TaskLesson, TaskSource
from .text_context import TextContextSession, text_context_session, text_review_context
from .vocab_packs import VocabPackDocument
from .workspace import CourseWorkspace

CHECK_CONTRACT_VERSION = 1
AUDITS_DIRNAME = "audits"
CACHE_DIRNAME = ".cache"
FINDINGS_FILENAME = "findings.yaml"
CHECKS_FILENAME = "checks.yaml"
RESULTS_FILENAME = "results.jsonl"
OVERRIDES_FILENAME = "overrides.yaml"

CheckStatus = Literal["not_checked", "stale", "clean", "findings"]
FindingSeverity = Literal["error", "warn"]
AuditCheckIds = dict[RuleScope, set[str]]
DEFAULT_AUDIT_SCOPES: tuple[RuleScope, ...] = (
    "concept",
    "concept_set",
    "skill",
    "skill_cluster",
    "task",
    "vocab_pack",
    "level",
    "course",
)
RETIRED_AUDIT_SCOPES: frozenset[str] = frozenset({"exercise", "lesson", "task_material"})
OBJECT_REQUIRED_KEYS: dict[RuleObject, frozenset[str]] = {
    "concept": frozenset({"kind", "key", "text"}),
    "skill": frozenset({"key", "name", "type", "concepts"}),
    "concept_set": frozenset({"key", "name", "concepts"}),
    "skill_cluster": frozenset({"course", "skill_keys"}),
    "task": frozenset({"task", "outcome", "targets"}),
    "task_sequence": frozenset({"level", "tasks"}),
    "lesson": frozenset({"type"}),
    "exercise": frozenset({"type"}),
    "task_material": frozenset({"task", "outcome", "lesson_refs", "lesson_sequence", "exercise_refs"}),
    "vocab_pack": frozenset({"pack", "topic", "category", "after_task", "targets"}),
    "course": frozenset({"course", "language", "levels"}),
}


class AuditObject(BaseModel):
    """One addressable object supplied as evidence in a check."""

    model_config = ConfigDict(extra="forbid")

    object_ref: str = Field(min_length=1)
    object: RuleObject
    value: dict[str, JsonValue]
    review_markdown: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def require_payload_contract(self) -> "AuditObject":
        missing = OBJECT_REQUIRED_KEYS[self.object] - set(self.value)
        if missing:
            raise ValueError(f"{self.object} audit payload is missing required keys: {', '.join(sorted(missing))}")
        return self


class AuditCheckContent(BaseModel):
    """Typed envelope shared by every check scope."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(min_length=1)
    instruction_language: str | None = None
    objects: list[AuditObject] = Field(min_length=1)
    context: dict[str, JsonValue] = Field(default_factory=dict)


class PreparedRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    object: RuleObject
    applies_when: str | None = None
    requirement: str
    finding: dict[str, str]


class PreparedAuditCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: str
    scope: RuleScope
    revision: str
    status: CheckStatus
    content: AuditCheckContent
    rules: list[PreparedRule]
    evaluation: list[str]
    language_rules: ResolvedConceptAuthoringRules | None = None


class AuditFindingSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    object_ref: str = Field(min_length=1)
    severity: FindingSeverity
    message: str = Field(min_length=1)
    suggestion: str = ""
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class BackgroundSpan(BaseModel):
    """Unselected language in an open course, located in one reviewed sentence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    material: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)


class AuditCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(min_length=1)
    expected_revision: str = Field(min_length=1)
    findings: list[AuditFindingSubmission] = Field(default_factory=list)
    reviewed_background: list[BackgroundSpan] = Field(
        default_factory=list,
        description="For clean open-course results only, confirm each incidental span after checking the sentence.",
    )


class AuditResultRevision(BaseModel):
    """The identity and submitted revision of one persisted semantic result."""

    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(min_length=1)
    expected_revision: str = Field(min_length=1)


class AuditClearSummary(BaseModel):
    """Counts returned after selected semantic results are removed."""

    model_config = ConfigDict(extra="forbid")

    cleared_result_count: int = Field(ge=0)
    cleared_finding_count: int = Field(ge=0)
    cleared_override_count: int = Field(ge=0)


def _encode(value: str) -> str:
    return quote(value, safe="")


def _decode(value: str) -> str:
    return unquote(value)


def concept_check_id(concept_ref: str) -> str:
    return f"concept:{_encode(concept_ref)}"


def skill_check_id(skill_key: str) -> str:
    return f"skill:{_encode(skill_key)}"


def concept_set_check_id(concept_set_key: str) -> str:
    return f"concept_set:{_encode(concept_set_key)}"


def skill_cluster_check_id() -> str:
    return "skill_cluster"


def task_check_id(level: str, task_id: str) -> str:
    return f"task:{_encode(level)}:{_encode(task_id)}"


def vocab_pack_check_id(level: str, pack_id: str) -> str:
    return f"vocab_pack:{_encode(level)}:{_encode(pack_id)}"


def level_check_id(level: str) -> str:
    return f"level:{_encode(level)}"


def course_check_id() -> str:
    return "course"


def _is_retired_check_id(check_id: str) -> bool:
    return check_id.split(":", 1)[0] in RETIRED_AUDIT_SCOPES


def _object_ref(object_type: RuleObject, *parts: str | int) -> str:
    suffix = ":".join(_encode(str(part)) for part in parts)
    return f"{object_type}:{suffix}" if suffix else object_type


def _inventory(course: CourseWorkspace) -> TargetCourseInventory:
    target = getattr(course, "resolved_target", None)
    track_root = getattr(target, "track_root", None)
    root = Path(track_root) if track_root is not None else course.course_dir
    path = root / "concepts.yaml"
    return build_index("audit_inventory", course, lambda: load_course_inventory(path).compile())


def _language_rules(course: CourseWorkspace) -> ResolvedConceptAuthoringRules:
    root = Path(__file__).with_name("concept_authoring_rules")
    # A batch may contain thousands of concepts, all using the same rules.
    # Keep individual review payloads independent, including nested examples.
    rules = build_index("audit_language_rules", course, lambda: load_concept_authoring_rules(course.language, root=root))
    return rules.model_copy(deep=True)


def _task_documents(course: CourseWorkspace, level: str) -> list[TaskDocument]:
    view = course.levels.get(level)
    if view is None:
        raise KeyError(f"Unknown course level {level!r}")
    return [source.document for source in LevelRepository(view.level_dir).load_level_tasks(required=False).tasks]


def _task_document(course: CourseWorkspace, level: str, task_id: str) -> TaskDocument:
    try:
        return next(document for document in _task_documents(course, level) if document.task == task_id)
    except StopIteration as exc:
        raise KeyError(f"Unknown task {task_id!r} in {level!r}") from exc


def _vocab_pack_documents(course: CourseWorkspace, level: str) -> list[VocabPackDocument]:
    view = course.levels.get(level)
    if view is None:
        raise KeyError(f"Unknown course level {level!r}")
    return [source.document for source in LevelRepository(view.level_dir).load_level_vocab_packs(required=False).packs]


def _vocab_pack_object(
    level: str,
    pack: VocabPackDocument,
    inventory: TargetCourseInventory,
    *,
    analysis_store: AnalysisStore | None = None,
) -> AuditObject:
    targets = walkthrough_targets(pack, inventory)
    return AuditObject(
        object_ref=_object_ref("vocab_pack", level, pack.pack),
        object="vocab_pack",
        value={
            "pack": pack.pack,
            "title": pack.title,
            "topic": pack.topic,
            "category": pack.category,
            "priority": pack.priority,
            "after_task": pack.after_task,
            **({"introduction": pack.introduction} if pack.introduction else {}),
            "slot_refs": list(pack.slot_refs),
            "targets": targets,
            "exercises": [ex.model_dump(mode="json", exclude_none=True) for ex in pack.exercises],
        },
        review_markdown=preview_vocab_pack_walkthrough(pack, targets, inventory=inventory, analysis_store=analysis_store, level=level),
    )


def _concept_objects(inventory: TargetCourseInventory) -> list[AuditObject]:
    objects = [
        AuditObject(
            object_ref=_object_ref("concept", concept.key),
            object="concept",
            value=concept.model_dump(mode="json", exclude_none=True),
        )
        for concept in inventory.concepts
    ]
    for skill in inventory.skills:
        objects.extend(
            AuditObject(
                object_ref=_object_ref("concept", f"{skill.key}.{concept.key}"),
                object="concept",
                value={
                    "kind": "skill",
                    "owning_skill": skill.key,
                    **concept.model_dump(mode="json", exclude_none=True),
                },
            )
            for concept in skill.concepts
        )
    return objects


def _skill_object(skill: GenuineSkill) -> AuditObject:
    return AuditObject(
        object_ref=_object_ref("skill", skill.key),
        object="skill",
        value=skill.model_dump(mode="json", exclude_none=True),
    )


def lesson_audit_key(lesson: TaskLesson) -> str:
    return f"{lesson.type}:{lesson.name}" if lesson.type in {"listening", "video", "writing", "reading"} else lesson.type


def exercise_audit_key(lesson: TaskLesson, exercise_index: int, exercise: TaskExercise) -> str:
    return exercise.id or f"legacy:{lesson_audit_key(lesson)}:{exercise_index}"


def _lesson_object(level: str, task_id: str, lesson_key: str, lesson: TaskLesson) -> AuditObject:
    value = lesson.model_dump(mode="json", by_alias=True, exclude_none=True)
    # Exercises are separate addressable objects in the same scope. Keeping
    # them inside the lesson as well would duplicate the largest part of a task
    # check without adding evidence.
    value.pop("exercises", None)
    return AuditObject(
        object_ref=_object_ref("lesson", level, task_id, lesson_key),
        object="lesson",
        value=value,
        review_markdown=review.markdown(lesson_key) if (review := preview_integrative_lesson(lesson)) else None,
    )


def _exercise_object(
    level: str,
    task_id: str,
    exercise_key: str,
    exercise: TaskExercise,
    *,
    context: ExercisePreviewContext | None = None,
) -> AuditObject:
    return AuditObject(
        object_ref=_object_ref("exercise", level, task_id, exercise_key),
        object="exercise",
        value=exercise.model_dump(mode="json", by_alias=True, exclude_none=True),
        review_markdown=preview_exercise(exercise, context=context).markdown(exercise_key),
    )


def _task_concept_refs(document: TaskDocument) -> list[str]:
    return list(dict.fromkeys(concept.ref for concept in document.concepts))


def _task_lesson_refs(level: str, document: TaskDocument) -> list[str]:
    return [_object_ref("lesson", level, document.task, lesson_audit_key(lesson)) for lesson in document.lessons]


def _task_exercise_refs(level: str, document: TaskDocument) -> list[str]:
    return [
        _object_ref("exercise", level, document.task, exercise_audit_key(lesson, exercise_index, exercise))
        for lesson in document.lessons
        if lesson.type == "core"
        for exercise_index, exercise in enumerate(lesson.exercises)
    ]


def walkthrough_targets(
    document: TaskDocument | VocabPackDocument,
    inventory: TargetCourseInventory,
) -> list[dict[str, Any]]:
    """Resolve a task or pack's own targets in the order used in its walkthrough."""
    targets = _targets_by_ref(inventory)
    refs = _task_concept_refs(document) if isinstance(document, TaskDocument) else [item.ref for item in document.concepts]
    return [targets.get(ref, {"ref": ref, "kind": "unknown"}) for ref in refs]


def _targets_by_ref(inventory: TargetCourseInventory) -> dict[str, dict[str, Any]]:
    """Index the track once for all task, pack and progression checks in this build."""
    return build_index("audit_targets", inventory, lambda: _target_catalog(inventory))


def _target_catalog(inventory: TargetCourseInventory) -> dict[str, dict[str, Any]]:
    targets: dict[str, dict[str, Any]] = {
        f"concept:{concept.key}": {
            "ref": f"concept:{concept.key}",
            "kind": concept.kind,
            "text": concept.text,
            **({"sense": concept.sense} if concept.sense else {}),
            **({"pos": concept.pos} if concept.pos else {}),
        }
        for concept in inventory.concepts
    }
    for skill in inventory.skills:
        for concept in skill.concepts:
            ref = f"concept:{skill.key}.{concept.key}"
            targets[ref] = {
                "ref": ref,
                "kind": "skill",
                "text": concept.text,
                **({"sense": concept.sense} if concept.sense else {}),
                **({"pos": concept.pos} if concept.pos else {}),
                "skill": {"key": skill.key, "name": skill.name, "type": skill.type},
            }
    return targets


def _practice_mentions(document: TaskDocument, target_ids: dict[str, int]) -> dict[str, list[int]]:
    """Index explicit annotated uses, including targets taught in other levels.

    Keep illustrative Role Play answers separate from scheduled Perform turns.
    An incidental mention in a Core utterance need not become its cloze.
    """
    mentions: dict[str, set[int]] = {}

    def record(kind: str, payload: object) -> None:
        ids = {target_ids[ref] for ref in annotation_refs_in_payload(payload) if ref in target_ids}
        if ids:
            mentions.setdefault(kind, set()).update(ids)

    for lesson in document.lessons:
        if lesson.type == "core":
            for exercise in lesson.exercises:
                if exercise.type == "utterance":
                    record("core_utterance", exercise.model_dump(exclude_none=True))
        elif lesson.type == "perform":
            for turn in lesson.scenario.turns:
                record("perform_reply" if turn.role == "learner" else "partner", turn.model_dump(exclude_none=True))
        elif lesson.type == "role_play":
            role = lesson.role_play
            record("partner", {"annotated_text": role.annotated_text})
            if role.example_scenario:
                for turn in role.example_scenario.turns:
                    if turn.role == "learner":
                        record("illustrative_reply", turn.model_dump(exclude_none=True))
        elif lesson.type == "reading":
            record("passage", lesson.passage.model_dump(exclude_none=True))
            for question in lesson.questions:
                if question.question_language == "target":
                    record("reading_question", question.question.model_dump(exclude_none=True))
                if question.choices_language == "target":
                    record("reading_question", [choice.model_dump(exclude_none=True) for choice in question.choices])
        elif lesson.type == "listening":
            record("recording", [cue.model_dump(exclude_none=True) for cue in lesson.cues])
        elif lesson.type == "writing":
            record("writing_support", [block.model_dump(exclude_none=True) for block in lesson.support_blocks])
    return {key: sorted(ids) for key, ids in mentions.items()}


def _course_content(
    course: CourseWorkspace,
    inventory: TargetCourseInventory,
    documents: Callable[[str], list[TaskDocument]],
) -> AuditCheckContent:
    """Build the compact, cross-course projection needed by course rules.

    Course checks review catalog copy, progression, and placement. They do not need the
    full lesson scripts, scenarios, or exercises that task-material checks
    already review. Keeping this projection compact also makes the revision
    stable against irrelevant prose-only lesson changes.
    """

    metadata = load_course_metadata(find_course_root(course.course_dir), required=False)
    target_catalog = _targets_by_ref(inventory)
    target_sets: dict[str, set[str]] = {}
    concept_sets = {concept_set.key: concept_set for concept_set in inventory.concept_sets}
    for concept_set in inventory.concept_sets:
        for concept_key in concept_set.concepts:
            target_sets.setdefault(f"concept:{concept_key}", set()).add(concept_set.key)

    # A prerequisite can name a single concept. Its first teaching may differ
    # from the first task that teaches any member of the containing set.
    set_dependencies = {
        key: [ref for ref in group.prerequisites if not ref.startswith("concept:")]
        for key, group in concept_sets.items()
    }
    concept_dependencies = {
        key: [ref for ref in group.prerequisites if ref.startswith("concept:")]
        for key, group in concept_sets.items()
    }
    ordered: list[dict[str, Any]] = []
    level_criteria: list[dict[str, Any]] = []
    compiled_positions: dict[tuple[str, str, str], int] = {}
    course_lesson_offset = 0
    prior_level_refs: set[str] = set()
    for level in course.level_names:
        level_documents = documents(level)
        level_criteria.append(
            {
                "level": level,
                "exit_criteria": LevelRepository(course.levels[level].level_dir).load_exit_criteria(),
            }
        )
        sources = [
            TaskSource(
                task_id=document.task,
                index=position,
                path=course.levels[level].level_dir / "tasks" / f"{document.task}.yaml",
                document=document,
            )
            for position, document in enumerate(level_documents, start=1)
        ]
        # Audit sources use synthetic paths. Carry actual earlier teaching from
        # these documents instead of relying on filesystem path inference.
        schedule = compile_lesson_schedule(sources, prior_refs=prior_level_refs)
        prior_level_refs.update(concept.ref for document in level_documents for concept in document.concepts)
        for scheduled in schedule:
            compiled_positions[(level, scheduled.address.task_id, scheduled.address.key)] = course_lesson_offset + scheduled.course_order
        course_lesson_offset += len(schedule)
        for level_position, document in enumerate(level_documents, start=1):
            core_targets = [concept.ref for lesson in document.lessons if lesson.type == "core" for concept in lesson.concepts]
            target_refs = list(dict.fromkeys(core_targets))
            ordered.append(
                {
                    "document": document,
                    "level": level,
                    "level_position": level_position,
                    "course_position": len(ordered) + 1,
                    "core_target_refs": target_refs,
                    "target_refs": target_refs,
                    "concept_set_refs": sorted({key for ref in target_refs for key in target_sets.get(ref, set())}),
                }
            )

    first_task_by_set: dict[str, str] = {}
    first_task_by_concept: dict[str, str] = {}
    for task in ordered:
        for ref in task["target_refs"]:
            first_task_by_concept.setdefault(ref, task["document"].task)
        for concept_set_ref in task["concept_set_refs"]:
            first_task_by_set.setdefault(concept_set_ref, task["document"].task)

    relevant_set_refs = {key for task in ordered for key in task["concept_set_refs"]}
    pending_set_refs = list(relevant_set_refs)
    while pending_set_refs:
        concept_set_ref = pending_set_refs.pop()
        for dependency in set_dependencies[concept_set_ref]:
            if dependency not in relevant_set_refs:
                relevant_set_refs.add(dependency)
                pending_set_refs.append(dependency)
    used_target_refs = sorted(
        {ref for task in ordered for ref in task["target_refs"]}
        | {ref for key in relevant_set_refs for ref in concept_dependencies[key]}
    )
    target_ids = {ref: index for index, ref in enumerate(used_target_refs, start=1)}
    set_ids = {key: index for index, key in enumerate(sorted(relevant_set_refs), start=1)}

    seen_targets: set[str] = set()
    task_summaries: list[dict[str, Any]] = []
    for task in ordered:
        new_target_refs = [ref for ref in task["target_refs"] if ref not in seen_targets]
        required = sorted({ref for key in task["concept_set_refs"] for ref in concept_dependencies[key]})
        unmet = [target_ids[ref] for ref in required if ref not in seen_targets]
        prerequisite_task_ids = [first_task_by_concept[ref] for ref in required if ref in seen_targets]
        seen_targets.update(task["target_refs"])
        prerequisite_set_refs = sorted(
            {dependency for concept_set_ref in task["concept_set_refs"] for dependency in set_dependencies[concept_set_ref]}
        )
        unmet_prerequisite_set_refs: list[str] = []
        for concept_set_ref in prerequisite_set_refs:
            owner_id = first_task_by_set.get(concept_set_ref)
            owner = next((candidate for candidate in ordered if candidate["document"].task == owner_id), None)
            if owner is not None and owner["course_position"] < task["course_position"]:
                prerequisite_task_ids.append(owner_id)
            else:
                unmet_prerequisite_set_refs.append(concept_set_ref)
        document = task["document"]
        task_summaries.append(
            {
                "task": document.task,
                "level": task["level"],
                "level_position": task["level_position"],
                "course_position": task["course_position"],
                "outcome": document.outcome,
                "level_outcome_refs": list(document.level_outcome_refs),
                "integrative_modalities": list(document.practice_lesson.modalities) if document.practice_lesson else [],
                "register": document.register_,
                "target_ids": [target_ids[ref] for ref in task["target_refs"]],
                "target_count": len(task["target_refs"]),
                "new_target_ids": [target_ids[ref] for ref in new_target_refs],
                "new_target_count": len(new_target_refs),
                "core_target_ids": [target_ids[ref] for ref in task["core_target_refs"]],
                "practice_mentions": _practice_mentions(document, target_ids),
                "concept_set_ids": [set_ids[key] for key in task["concept_set_refs"]],
                "prerequisite_task_ids": list(dict.fromkeys(prerequisite_task_ids)),
                "unmet_prerequisite_target_ids": unmet,
                "unmet_prerequisite_concept_set_ids": [set_ids[key] for key in unmet_prerequisite_set_refs],
            }
        )

    return AuditCheckContent(
        language=inventory.language,
        objects=[
            AuditObject(
                object_ref=_object_ref("course"),
                object="course",
                value={
                    "course": inventory.course,
                    "language": inventory.language,
                    "levels": list(course.level_names),
                    "title": metadata.name,
                    "description": metadata.description,
                    "track_axis": metadata.track_axis,
                    "level_axis": metadata.level_axis,
                },
            ),
        ],
        context={
            "level_criteria": level_criteria,
            "tasks": task_summaries,
            "targets": [
                {
                    "id": target_ids[ref],
                    **{key: value for key, value in target_catalog.get(ref, {"kind": "unknown"}).items() if key != "ref"},
                }
                for ref in used_target_refs
            ],
            "concept_sets": [
                {
                    "id": set_ids[key],
                    "name": concept_sets[key].name,
                    "depends_on_target_ids": [target_ids[ref] for ref in concept_dependencies[key]],
                    "depends_on_ids": [set_ids[dependency] for dependency in set_dependencies[key]],
                    **({"first_task_id": first_task_by_set[key]} if key in first_task_by_set else {}),
                }
                for key in sorted(relevant_set_refs)
            ],
        },
    )


def _level_practice(document: TaskDocument) -> list[dict[str, JsonValue]]:
    """Keep the input, directions and expected action together in lesson order."""
    practice: list[dict[str, JsonValue]] = []
    for lesson in document.lessons:
        preview = preview_integrative_lesson(lesson)
        if preview is None:
            continue
        # A reference dialogue is one possible path, not a requirement of a live interaction.
        # Annotation spans and alternative examples remain in the task walkthrough.
        lines = [
            f"{field.display_label}: {field.text}"
            for field in preview.fields
            if not field.source_path.startswith("role_play.example_scenario")
            and not field.source_path.endswith("annotated_text")
        ]
        if lesson.type == "perform":
            title = lesson.scenario.title
        elif lesson.type == "role_play":
            title = lesson.role_play.title
        else:
            title = lesson.title
        practice.append({
            "type": lesson.type,
            "title": title,
            **({"name": lesson.name} if lesson.type in {"listening", "reading", "writing", "video"} else {}),
            "evidence": "\n".join(lines),
        })
    return practice


def _level_content(
    course: CourseWorkspace,
    inventory: TargetCourseInventory,
    level: str,
    documents: Callable[[str], list[TaskDocument]],
) -> AuditCheckContent:
    """Include outcome evidence while leaving Core exercises and annotations to task review."""
    by_task = {document.task: document for document in documents(level)}
    progression = _course_content(course, inventory, documents).context
    tasks = [task for task in progression["tasks"] if task["level"] == level]
    target_ids = {target_id for task in tasks for target_id in task["target_ids"]}
    concept_set_ids = {concept_set_id for task in tasks for concept_set_id in task["concept_set_ids"]}
    concept_set_ids.update(concept_set_id for task in tasks for concept_set_id in task["unmet_prerequisite_concept_set_ids"])
    concept_sets_by_id = {concept_set["id"]: concept_set for concept_set in progression["concept_sets"]}
    pending_concept_set_ids = list(concept_set_ids)
    while pending_concept_set_ids:
        concept_set_id = pending_concept_set_ids.pop()
        for dependency_id in concept_sets_by_id[concept_set_id]["depends_on_ids"]:
            if dependency_id not in concept_set_ids:
                concept_set_ids.add(dependency_id)
                pending_concept_set_ids.append(dependency_id)
    target_ids.update(
        target_id for key in concept_set_ids for target_id in concept_sets_by_id[key]["depends_on_target_ids"]
    )
    selected_targets = [target for target in progression["targets"] if target["id"] in target_ids]
    local_target_ids = {target["id"]: index for index, target in enumerate(selected_targets, start=1)}
    selected_concept_sets = [concept_set for concept_set in progression["concept_sets"] if concept_set["id"] in concept_set_ids]
    local_concept_set_ids = {concept_set["id"]: index for index, concept_set in enumerate(selected_concept_sets, start=1)}

    compact_tasks = [
        {
            "task": task["task"],
            "position": task["level_position"],
            "outcome": task["outcome"],
            "level_outcome_refs": task["level_outcome_refs"],
            "integrative_modalities": task["integrative_modalities"],
            "practice": _level_practice(by_task[task["task"]]),
            "register": task["register"],
            "target_ids": [local_target_ids[target_id] for target_id in task["target_ids"]],
            "target_count": task["target_count"],
            "new_target_ids": [local_target_ids[target_id] for target_id in task["new_target_ids"]],
            "new_target_count": task["new_target_count"],
            "concept_set_ids": [local_concept_set_ids[concept_set_id] for concept_set_id in task["concept_set_ids"]],
            "prerequisite_task_ids": task["prerequisite_task_ids"],
            "unmet_prerequisite_target_ids": [
                local_target_ids[ref] for ref in task["unmet_prerequisite_target_ids"]
            ],
            "unmet_prerequisite_concept_set_ids": [
                local_concept_set_ids[concept_set_id] for concept_set_id in task["unmet_prerequisite_concept_set_ids"]
            ],
        }
        for task in tasks
    ]
    level_criteria = next(item["exit_criteria"] for item in progression["level_criteria"] if item["level"] == level)
    return AuditCheckContent(
        language=inventory.language,
        objects=[
            AuditObject(
                object_ref=_object_ref("task_sequence", level),
                object="task_sequence",
                value={"level": level, "tasks": compact_tasks},
            )
        ],
        context={
            "level_criteria": level_criteria,
            "targets": [
                {
                    "id": local_target_ids[target["id"]],
                    **{key: target[key] for key in ("text", "sense") if key in target},
                    **({"skill": {key: value for key, value in target["skill"].items() if key != "key"}} if "skill" in target else {}),
                }
                for target in selected_targets
            ],
            "concept_sets": [
                {
                    **{key: value for key, value in concept_set.items() if key not in {"id", "depends_on_ids", "depends_on_target_ids"}},
                    "id": local_concept_set_ids[concept_set["id"]],
                    "depends_on_target_ids": [local_target_ids[ref] for ref in concept_set["depends_on_target_ids"]],
                    "depends_on_ids": [local_concept_set_ids[dependency_id] for dependency_id in concept_set["depends_on_ids"]],
                }
                for concept_set in selected_concept_sets
            ],
        },
    )


def _task_object(
    level: str,
    document: TaskDocument,
    inventory: TargetCourseInventory,
    *,
    analysis_store: AnalysisStore | None = None,
) -> AuditObject:
    targets = walkthrough_targets(document, inventory)
    return AuditObject(
        object_ref=_object_ref("task", level, document.task),
        object="task",
        value={
            "task": document.task,
            "outcome": document.outcome,
            "level_outcome_refs": list(document.level_outcome_refs),
            "register": document.register_,
            **({"concept_dose_override": document.concept_dose_override.model_dump()} if document.concept_dose_override is not None else {}),
            "targets": targets,
        },
        review_markdown=preview_task_walkthrough(document, targets, inventory=inventory, analysis_store=analysis_store, level=level),
    )


def _task_walkthrough_objects(
    level: str,
    document: TaskDocument,
    inventory: TargetCourseInventory,
    *,
    analysis_store: AnalysisStore | None = None,
) -> list[AuditObject]:
    lesson_refs = _task_lesson_refs(level, document)
    objects: list[AuditObject] = [
        _task_object(level, document, inventory, analysis_store=analysis_store),
        AuditObject(
            object_ref=_object_ref("task_material", level, document.task),
            object="task_material",
            value={
                "task": document.task,
                "outcome": document.outcome,
                "level_outcome_refs": list(document.level_outcome_refs),
                "register": document.register_,
                **({"concept_dose_override": document.concept_dose_override.model_dump()} if document.concept_dose_override is not None else {}),
                "media": [item.model_dump(mode="json", exclude_none=True) for item in document.media],
                "lesson_refs": lesson_refs,
                "lesson_sequence": [
                    {
                        "position": position,
                        "ref": lesson_ref,
                        "type": lesson.type,
                        **({"concept_dose_override": lesson.concept_dose_override.model_dump()}
                           if lesson.type == "core" and lesson.concept_dose_override is not None else {}),
                        **({"modalities": list(lesson.modalities)} if lesson.type in {"perform", "role_play"} else {}),
                        **({"name": lesson.name} if lesson.type in {"listening", "video", "writing", "reading"} else {}),
                    }
                    for position, (lesson_ref, lesson) in enumerate(zip(lesson_refs, document.lessons, strict=True), start=1)
                ],
                "exercise_refs": _task_exercise_refs(level, document),
            },
        ),
    ]
    targets = walkthrough_targets(document, inventory)
    core_exercises = [ex for lesson in document.lessons if lesson.type == "core" for ex in lesson.exercises]
    preview_ctx = build_exercise_preview_context(
        targets, core_exercises, inventory=inventory, analysis_store=analysis_store, level=level, task_id=document.task,
    )
    for lesson in document.lessons:
        lesson_key = lesson_audit_key(lesson)
        objects.append(_lesson_object(level, document.task, lesson_key, lesson))
        if lesson.type != "core":
            continue
        objects.extend(
            _exercise_object(level, document.task, exercise_audit_key(lesson, exercise_index, exercise), exercise, context=preview_ctx)
            for exercise_index, exercise in enumerate(lesson.exercises)
        )
    return objects


def task_review_locations(level: str, task: TaskDocument) -> Iterable[tuple[str, TextLocation]]:
    """Share the walkthrough's material keys with cross-task linguistic review."""
    for lesson in task.lessons:
        if lesson.type != "core":
            continue
        for index, exercise in enumerate(lesson.exercises):
            key = exercise_audit_key(lesson, index, exercise)
            yield key, TextLocation(
                level=level, task_id=task.task, lesson_type=lesson.type, lesson_name=getattr(lesson, "name", ""), exercise_id=key
            )
    for lesson in task.lessons:
        if lesson.type not in {"perform", "listening", "reading", "writing", "role_play"}:
            continue
        payload = lesson.model_dump(mode="json", exclude_none=True)
        for field, _, container in material_fields(payload, include_unannotated_opening=True):
            address = address_for_material(level, task.task, payload, field, container)
            key = f"{lesson_audit_key(lesson)}:{address.cue_id or address.block_id or address.turn_index}:{field}"
            yield key, address


def _background_spans(reviews: dict) -> list[dict]:
    """Keep all diagnostics. Only uncovered text outside selected targets is reviewable."""
    spans: list[dict] = []
    for key, review in reviews.items():
        if review.get("selection") != "authored":
            continue
        # Pack focus stores IDs, while prepared task focus uses qualified refs.
        selected = {ref.removeprefix("concept:") for ref in review.get("concepts", {})}
        if any(ref.removeprefix("concept:") not in selected for ref in review.get("focus", ())):
            continue
        for issue in review.get("validation_issues", ()):
            if issue.get("code") != "uncovered_text":
                continue
            start, end, text = issue.get("start"), issue.get("end"), issue["message"]
            if isinstance(start, int) and isinstance(end, int) and end - start == len(text) and text:
                spans.append(BackgroundSpan(material=key, start=start, end=end, text=text).model_dump())
    return spans


def _content_for_check(
    course: CourseWorkspace,
    check_id: str,
    *,
    inventory: TargetCourseInventory | None = None,
    documents_by_level: dict[str, list[TaskDocument]] | None = None,
    concept_objects_by_ref: dict[str, AuditObject] | None = None,
    material_sessions: dict[str, TextContextSession] | None = None,
) -> tuple[RuleScope, AuditCheckContent]:
    inventory = _inventory(course) if inventory is None else inventory
    language = inventory.language

    sessions = material_sessions if material_sessions is not None else {}

    def material_session(level):
        if level not in sessions:
            sessions[level] = text_context_session(course, level)
        return sessions[level]

    def documents(level: str) -> list[TaskDocument]:
        if documents_by_level is None:
            return _task_documents(course, level)
        if level not in documents_by_level:
            documents_by_level[level] = _task_documents(course, level)
        return documents_by_level[level]

    def document(level: str, task_id: str) -> TaskDocument:
        try:
            return next(item for item in documents(level) if item.task == task_id)
        except StopIteration as exc:
            raise KeyError(f"Unknown task {task_id!r} in {level!r}") from exc

    if check_id == "course":
        return "course", _course_content(course, inventory, documents)

    parts = check_id.split(":")
    kind = parts[0]
    if kind in {"concept", "skill", "concept_set"} and concept_objects_by_ref is None:
        concept_objects_by_ref = {item.object_ref: item for item in _concept_objects(inventory)}
    known_concepts = concept_objects_by_ref or {}
    if kind == "concept" and len(parts) == 2:
        wanted = _decode(parts[1])
        concept = known_concepts.get(_object_ref("concept", wanted))
        if concept is None:
            raise KeyError(f"Unknown Concept check {check_id!r}")
        return "concept", AuditCheckContent(language=language, objects=[concept.model_copy(deep=True)])

    if kind == "skill" and len(parts) == 2:
        key = _decode(parts[1])
        skill = next((item for item in inventory.skills if item.key == key), None)
        if skill is None:
            raise KeyError(f"Unknown Skill check {check_id!r}")
        concepts = [
            item.model_copy(deep=True)
            for item in known_concepts.values()
            if item.value.get("kind") == "skill" and item.value.get("owning_skill") == skill.key
        ]
        sets = [item.model_dump(mode="json", exclude_none=True) for item in inventory.concept_sets if item.skill == skill.key]
        return "skill", AuditCheckContent(
            language=language,
            objects=[_skill_object(skill), *concepts],
            context={"concept_sets": sets},
        )

    if kind == "concept_set" and len(parts) == 2:
        key = _decode(parts[1])
        concept_set = next((item for item in inventory.concept_sets if item.key == key), None)
        if concept_set is None:
            raise KeyError(f"Unknown Concept Set check {check_id!r}")
        members = [
            known_concepts[ref].model_copy(deep=True)
            for key in concept_set.concepts
            if (ref := _object_ref("concept", key)) in known_concepts
        ]
        objects = [
            AuditObject(
                object_ref=_object_ref("concept_set", concept_set.key),
                object="concept_set",
                value=concept_set.model_dump(mode="json", exclude_none=True),
            ),
            *members,
        ]
        return "concept_set", AuditCheckContent(language=language, objects=objects)

    if kind == "skill_cluster" and len(parts) == 1:
        skills = list(inventory.skills)
        return "skill_cluster", AuditCheckContent(
            language=language,
            objects=[
                AuditObject(
                    object_ref=_object_ref("skill_cluster"),
                    object="skill_cluster",
                    value={"course": inventory.course, "skill_keys": [skill.key for skill in skills]},
                ),
                *[_skill_object(skill) for skill in skills],
            ],
        )

    if kind == "level" and len(parts) == 2:
        level = _decode(parts[1])
        return "level", _level_content(course, inventory, level, documents)

    if kind == "task" and len(parts) == 3:
        level, task_id = _decode(parts[1]), _decode(parts[2])
        task = document(level, task_id)
        session = material_session(level)
        analysis_store = AnalysisStore(course.course_dir)
        return "task", AuditCheckContent(
            language=language,
            objects=_task_walkthrough_objects(level, task, inventory, analysis_store=analysis_store),
            context={
                "level": level,
                "level_criteria": LevelRepository(course.levels[level].level_dir).load_exit_criteria(),
                "annotation_reviews": {
                    key: text_review_context(course, address, _session=session)
                    for key, address in task_review_locations(level, task)
                },
            },
        )

    if kind == "vocab_pack" and len(parts) == 3:
        level, pack_id = _decode(parts[1]), _decode(parts[2])
        session = material_session(level)
        try:
            pack_doc = session.packs[pack_id]
        except KeyError as exc:
            raise KeyError(f"Unknown Vocab Pack {pack_id!r} in {level!r}") from exc
        analysis_store = AnalysisStore(course.course_dir)
        return "vocab_pack", AuditCheckContent(
            language=language,
            objects=[_vocab_pack_object(level, pack_doc, inventory, analysis_store=analysis_store)],
            context={
                "level": level,
                "annotation_reviews": {
                    ex.id: text_review_context(course, TextLocation.for_pack(level, pack_id, ex.id), _session=session)
                    for ex in pack_doc.exercises if ex.id
                },
            },
        )

    raise KeyError(f"Unknown audit check {check_id!r}")


def inventory_review_selection(course: CourseWorkspace, levels: Iterable[str]) -> dict[str, list[InclusionReason]]:
    """Map level-relevant inventory to canonical, track-wide audit addresses."""
    names = tuple(dict.fromkeys(levels))
    unknown = set(names) - set(course.level_names)
    if unknown:
        raise KeyError(f"Unknown course levels: {sorted(unknown)}")
    selected = select_review_inventory(
        _inventory(course),
        ((level, document) for level in names for document in _task_documents(course, level)),
        ((level, pack) for level in names for pack in _vocab_pack_documents(course, level)),
    )
    ids = {}
    for ref, reasons in selected.items():
        scope, key = ref.split(":", 1)
        make_id = {"concept": concept_check_id, "skill": skill_check_id, "concept_set": concept_set_check_id}[scope]
        ids[make_id(key)] = reasons
    return ids


def check_ids_for_scope(
    course: CourseWorkspace,
    scope: RuleScope,
    *,
    levels: Iterable[str] | None = None,
) -> list[str]:
    level_names = tuple(course.level_names if levels is None else levels)
    if levels is not None and scope in {"concept", "skill", "concept_set"}:
        selected = build_index(("audit_selection", level_names), course, lambda: inventory_review_selection(course, level_names))
        return sorted(check_id for check_id in selected if check_id.split(":", 1)[0] == scope)
    if scope in {"concept", "skill", "concept_set"}:
        inventory = _inventory(course)
    if scope == "concept":
        return [
            *[concept_check_id(concept.key) for concept in inventory.concepts],
            *[concept_check_id(f"{skill.key}.{concept.key}") for skill in inventory.skills for concept in skill.concepts],
        ]
    if scope == "skill":
        return [skill_check_id(skill.key) for skill in inventory.skills]
    if scope == "concept_set":
        return [concept_set_check_id(item.key) for item in inventory.concept_sets]
    if scope == "skill_cluster":
        return [skill_cluster_check_id()]
    if scope == "level":
        return [level_check_id(level) for level in level_names]
    if scope == "task":
        return [task_check_id(level, document.task) for level in level_names for document in _task_documents(course, level)]
    if scope == "vocab_pack":
        return [vocab_pack_check_id(level, pack.pack) for level in level_names for pack in _vocab_pack_documents(course, level)]
    if scope == "course":
        return [course_check_id()]
    return []


def check_ids_for_task(course: CourseWorkspace, level: str, task_id: str) -> dict[RuleScope, list[str]]:
    """Return the independently reviewable checks directly related to one task."""

    document = _task_document(course, level, task_id)
    inventory = _inventory(course)
    concept_refs = set(_task_concept_refs(document))
    skill_keys = {
        skill.key for skill in inventory.skills if concept_refs & {f"concept:{skill.key}.{concept.key}" for concept in skill.concepts}
    }
    concept_set_keys = {
        concept_set.key
        for concept_set in inventory.concept_sets
        if concept_refs & {f"concept:{concept_key}" for concept_key in concept_set.concepts}
    }
    return {
        "task": [task_check_id(level, task_id)],
        "skill": [skill_check_id(key) for key in sorted(skill_keys)],
        "concept_set": [concept_set_check_id(key) for key in sorted(concept_set_keys)],
    }


def _prepared_rules(scope: RuleScope) -> list[PreparedRule]:
    rulebook = load_course_rulebook()
    return [
        PreparedRule(
            id=rule.id,
            object=rulebook.object_for_rule(rule.id),
            applies_when=rule.applies_when,
            requirement=rule.requirement,
            finding=rule.finding.model_dump(exclude_none=True),
        )
        for rule in rulebook.rules_for_scope(scope)
    ]


def _review_revision_content(value):
    """Diagnostic subjects are derived indexes, not new reviewed course content."""
    if isinstance(value, list):
        return [_review_revision_content(item) for item in value]
    if isinstance(value, dict):
        diagnostic = "code" in value and "message" in value and set(value) <= {"code", "message", "concept_refs", "provider", "start", "end"}
        return {key: _review_revision_content(item) for key, item in value.items()
                if not diagnostic or key in {"code", "message"}}
    return value


def _revision(
    check_id: str,
    content: AuditCheckContent,
    rules: list[PreparedRule],
    language_rules: ResolvedConceptAuthoringRules | None,
) -> str:
    rulebook = load_course_rulebook()
    payload = {
        "contract_version": CHECK_CONTRACT_VERSION,
        "check_id": check_id,
        "content": _review_revision_content(content.model_dump(mode="json")),
        "rules": [rule.model_dump(mode="json", exclude_none=True) for rule in rules],
        "evaluation": rulebook.evaluation.model_dump(mode="json"),
        "language_rules": language_rules.model_dump(mode="json") if language_rules is not None else None,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "rev_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _yaml_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(value, list):
        raise ValueError(f"Audit state {path} must contain a YAML list")
    return [item for item in value if isinstance(item, dict)]


def _write_yaml_list(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(records, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _findings_path(course_dir: Path) -> Path:
    return course_dir / AUDITS_DIRNAME / FINDINGS_FILENAME


def _checks_path(course_dir: Path) -> Path:
    return course_dir / AUDITS_DIRNAME / CACHE_DIRNAME / CHECKS_FILENAME


def _overrides_path(course_dir: Path) -> Path:
    return course_dir / AUDITS_DIRNAME / OVERRIDES_FILENAME


def load_findings(course_dir: Path) -> list[dict[str, Any]]:
    return [
        item for item in _yaml_list(_findings_path(course_dir))
        if not _is_retired_check_id(str(item.get("check_id") or ""))
    ]


def _results_path(course_dir: Path) -> Path:
    return course_dir / AUDITS_DIRNAME / RESULTS_FILENAME


def load_check_records(course_dir: Path) -> list[dict[str, Any]]:
    # Legacy local results remain readable until the next explicit audit write.
    records = {
        str(row["check_id"]): row
        for row in _yaml_list(_checks_path(course_dir))
        if not _is_retired_check_id(str(row.get("check_id") or ""))
    }
    results_path = _results_path(course_dir)
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            check_id = str(row["check_id"])
            if not _is_retired_check_id(check_id):
                records[check_id] = row
    return [records[key] for key in sorted(records)]


def _write_check_records(course_dir: Path, records: list[dict[str, Any]]) -> None:
    by_id = {str(record["check_id"]): record for record in records}
    results_path = _results_path(course_dir)
    if not by_id:
        if results_path.exists():
            results_path.unlink()
    else:
        lines = [
            json.dumps(
                {"schema_version": 1, **by_id[key]},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for key in sorted(by_id)
        ]
        content = "\n".join(lines) + "\n"
        if not results_path.exists() or results_path.read_text(encoding="utf-8") != content:
            results_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = results_path.with_suffix(".jsonl.tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(results_path)
    legacy = _checks_path(course_dir)
    if legacy.exists():
        legacy.unlink()


def load_overrides(course_dir: Path) -> list[dict[str, Any]]:
    return _yaml_list(_overrides_path(course_dir))


def _status(
    course: CourseWorkspace,
    check_id: str,
    revision: str,
    records: dict[str, dict[str, Any]] | None = None,
) -> CheckStatus:
    if records is None:
        records = {str(item.get("check_id") or ""): item for item in load_check_records(course.course_dir)}
    record = records.get(check_id)
    if record is None:
        return "not_checked"
    if record.get("revision") != revision:
        return "stale"
    return "findings" if int(record.get("finding_count", 0) or 0) else "clean"


@build_session
def prepare_audit_check(
    course: CourseWorkspace,
    check_id: str,
    *,
    _inventory_value: TargetCourseInventory | None = None,
    _documents_by_level: dict[str, list[TaskDocument]] | None = None,
    _instruction_language: str | None = None,
    _saved_records: dict[str, dict[str, Any]] | None = None,
    _concept_objects_by_ref: dict[str, AuditObject] | None = None,
    _material_sessions: dict[str, TextContextSession] | None = None,
) -> PreparedAuditCheck:
    scope, content = _content_for_check(
        course,
        check_id,
        inventory=_inventory_value,
        documents_by_level=_documents_by_level,
        concept_objects_by_ref=_concept_objects_by_ref,
        material_sessions=_material_sessions,
    )
    reviews = content.context.get("annotation_reviews")
    if (
        isinstance(reviews, dict)
        and course.focus_view.context().validation_closure == OPEN_CLOSURE
        and (background := _background_spans(reviews))
    ):
        content = content.model_copy(update={"context": {**content.context, "open_background": background}})
    instruction_language = course.instruction_language if _instruction_language is None else _instruction_language
    content = content.model_copy(update={"instruction_language": instruction_language})
    if scope in {"course", "task"}:
        content = content.model_copy(update={"context": {**content.context,
            "exercise_source": course.focus_view.context().exercise_source}})
    present_objects = {item.object for item in content.objects}
    rulebook = load_course_rulebook()
    exercise_types = {item.value.get("type") for item in content.objects if item.object == "exercise"}
    lesson_types = {item.value.get("type") for item in content.objects if item.object == "lesson"}
    vocab_pack_has_exercises = any(
        item.object == "vocab_pack" and bool(item.value.get("exercises"))
        for item in content.objects
    )
    rules = [
        rule
        for rule in _prepared_rules(scope)
        if rule.object in present_objects
        and (rulebook.rule(rule.id).exercise_types is None or exercise_types.intersection(rulebook.rule(rule.id).exercise_types))
        and (rulebook.rule(rule.id).lesson_types is None or lesson_types.intersection(rulebook.rule(rule.id).lesson_types))
        and (rule.id != "course.vocab_pack.exercise_quality" or vocab_pack_has_exercises)
    ]
    if not rules:
        raise ValueError(f"No course rules use audit scope {scope!r}")
    overlays = _language_rules(course) if any(rule.object == "concept" for rule in rules) else None
    revision = _revision(check_id, content, rules, overlays)
    return PreparedAuditCheck(
        check_id=check_id,
        scope=scope,
        revision=revision,
        status=_status(course, check_id, revision, _saved_records),
        content=content,
        rules=rules,
        evaluation=load_course_rulebook().evaluation.instructions,
        language_rules=overlays,
    )


@build_session
def prepare_audit_checks(
    course: CourseWorkspace,
    check_ids: Iterable[str],
    *,
    allow_missing: bool = False,
) -> list[PreparedAuditCheck]:
    """Prepare one evidence snapshot, optionally retaining only resolvable checks.

    Saved findings may reference removed objects. Skipping those checks must not
    discard the shared snapshot and reload the course for each remaining ID.
    Explicit authoring and submission requests stay strict by default.
    """
    ids = list(dict.fromkeys(check_ids))
    if not ids:
        return []
    inventory = _inventory(course)
    # Resolving instruction language builds a level context and compiles the
    # inventory. Share that metadata, like the evidence, across the batch.
    instruction_language = course.instruction_language
    saved_records = {str(item.get("check_id") or ""): item for item in load_check_records(course.course_dir)}
    documents_by_level: dict[str, list[TaskDocument]] = {}
    concept_objects_by_ref = (
        {item.object_ref: item for item in _concept_objects(inventory)}
        if any(check_id.split(":", 1)[0] in {"concept", "skill", "concept_set"} for check_id in ids)
        else None
    )
    material_sessions: dict[str, TextContextSession] = {}
    prepared: list[PreparedAuditCheck] = []
    for check_id in ids:
        try:
            prepared.append(
                prepare_audit_check(
                    course,
                    check_id,
                    _inventory_value=inventory,
                    _documents_by_level=documents_by_level,
                    _instruction_language=instruction_language,
                    _saved_records=saved_records,
                    _concept_objects_by_ref=concept_objects_by_ref,
                    _material_sessions=material_sessions,
                )
            )
        except (KeyError, ValueError):
            if not allow_missing:
                raise
    return prepared


def _allowed_severity(rule: CourseRule, severity: FindingSeverity) -> bool:
    if severity == "error":
        return rule.finding.error_when is not None
    return rule.finding.warn_when is not None


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validated_submission(
    course: CourseWorkspace,
    result: AuditCheckResult,
    *,
    timestamp: str,
    prepared: PreparedAuditCheck | None = None,
) -> tuple[PreparedAuditCheck, list[dict[str, Any]]]:
    prepared = prepare_audit_check(course, result.check_id) if prepared is None else prepared
    if result.expected_revision != prepared.revision:
        raise ValueError("Audit result is stale because the check content or rules changed")
    annotations = [prepared.content.context.get("annotation_review")]
    related = prepared.content.context.get("annotation_reviews")
    if isinstance(related, dict):
        annotations.extend(related.values())
    # Acknowledgements are per field and span. The revision binds the text to
    # its sentence, analysis, target definitions, preparation and closure mode.
    background = [BackgroundSpan.model_validate(span) for span in prepared.content.context.get("open_background", ())]
    acknowledged = result.reviewed_background
    if acknowledged and (result.findings or Counter(acknowledged) != Counter(background)):
        raise ValueError("Reviewed background must match every open-course span in a clean review")
    if not result.findings:
        issues = [issue for annotation in annotations if isinstance(annotation, dict)
                  for issue in annotation.get("validation_issues", ())]
        if (
            any(isinstance(a, dict) and a.get("facts_status") == "stale" for a in annotations)
            or len(issues) != len(acknowledged)
            or any(issue.get("code") != "uncovered_text" for issue in issues)
        ):
            raise ValueError("A clean review requires a valid selected annotation and no stale fact corrections")

    rulebook = load_course_rulebook()
    rules = {rule.id: rulebook.rule(rule.id) for rule in prepared.rules}
    refs = {item.object_ref: item.object for item in prepared.content.objects}
    finding_targets: set[tuple[str, str, str]] = set()
    for finding in result.findings:
        rule = rules.get(finding.rule_id)
        if rule is None:
            raise ValueError(f"Rule {finding.rule_id!r} is not part of check {result.check_id!r}")
        if refs.get(finding.object_ref) != rulebook.object_for_rule(finding.rule_id):
            raise ValueError(f"Object reference {finding.object_ref!r} is not a valid target for {finding.rule_id!r}")
        if not _allowed_severity(rule, finding.severity):
            raise ValueError(f"Rule {finding.rule_id!r} does not define a {finding.severity} threshold")
        evidence_key = json.dumps(finding.evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        target = (finding.rule_id, finding.object_ref, evidence_key)
        if target in finding_targets:
            raise ValueError("A check result may contain only one finding per rule_id, object_ref, and evidence")
        finding_targets.add(target)

    fresh_findings = [
        {
            "check_id": result.check_id,
            "revision": prepared.revision,
            "scope": prepared.scope,
            **finding.model_dump(mode="json", exclude_defaults=True),
            "audited_at": timestamp,
        }
        for finding in result.findings
    ]
    return prepared, fresh_findings


def submit_audit_result(course: CourseWorkspace, result: AuditCheckResult) -> dict[str, Any]:
    return submit_audit_results(course, [result])[0]


def submit_audit_results(course: CourseWorkspace, results: Iterable[AuditCheckResult]) -> list[dict[str, Any]]:
    submitted = list(results)
    check_ids = [result.check_id for result in submitted]
    if len(check_ids) != len(set(check_ids)):
        raise ValueError("Each check_id may appear only once in an audit-result batch")

    timestamp = _utc_now()
    # Validate the entire batch before changing either persistence file. A bad
    # later result must not leave earlier checks partially accepted.
    prepared_by_id = {prepared.check_id: prepared for prepared in prepare_audit_checks(course, check_ids)} if check_ids else {}
    validated = [
        _validated_submission(course, result, timestamp=timestamp, prepared=prepared_by_id[result.check_id]) for result in submitted
    ]
    replaced = set(check_ids)
    findings = [item for item in load_findings(course.course_dir) if item.get("check_id") not in replaced]
    existing_checks = load_check_records(course.course_dir)
    existing_by_id = {str(item.get("check_id") or ""): item for item in existing_checks}
    checks = [item for item in existing_checks if item.get("check_id") not in replaced]
    responses: list[dict[str, Any]] = []
    for result, (prepared, fresh_findings) in zip(submitted, validated, strict=True):
        findings.extend(fresh_findings)
        previous = existing_by_id.get(result.check_id)
        audited_at = timestamp
        if (
            previous is not None
            and previous.get("revision") == prepared.revision
            and previous.get("scope") == prepared.scope
            and int(previous.get("finding_count", 0) or 0) == len(fresh_findings)
            and previous.get("audited_at")
        ):
            audited_at = str(previous["audited_at"])
        checks.append(
            {
                "check_id": result.check_id,
                "scope": prepared.scope,
                "revision": prepared.revision,
                "audited_at": audited_at,
                "finding_count": len(fresh_findings),
                **({"reviewed_background_count": len(result.reviewed_background)} if result.reviewed_background else {}),
            }
        )
        responses.append(
            {
                "check_id": result.check_id,
                "status": "findings" if fresh_findings else "clean",
                "finding_count": len(fresh_findings),
                "revision": prepared.revision,
            }
        )
    if submitted:
        _write_yaml_list(_findings_path(course.course_dir), findings)
        _write_check_records(course.course_dir, checks)
    return responses


def clear_audit_results(course_dir: Path, results: Iterable[AuditResultRevision]) -> AuditClearSummary:
    """Remove selected persisted results only when their submitted revisions still match."""

    selected = list(results)
    check_ids = [item.check_id for item in selected]
    if not selected:
        raise ValueError("At least one audit result is required")
    if len(check_ids) != len(set(check_ids)):
        raise ValueError("Each check_id may appear only once in an audit-result clear request")

    checks = load_check_records(course_dir)
    checks_by_id = {str(item.get("check_id") or ""): item for item in checks}
    findings = load_findings(course_dir)
    # Older inventory migrations sometimes removed the result row but left
    # findings. Only allow these to be retired when their whole identity has
    # disappeared from the track and every finding has the requested revision.
    orphan_ids = {item.check_id for item in selected if item.check_id not in checks_by_id}
    if orphan_ids:
        workspace = CourseWorkspace(course_dir)
        for scope in ("concept", "concept_set", "skill"):
            missing = {key for key in orphan_ids if key.startswith(f"{scope}:")}
            if not missing:
                continue
            for key in missing.difference(check_ids_for_scope(workspace, scope)):
                rows = [finding for finding in findings if finding.get("check_id") == key]
                if rows and len({row.get("revision") for row in rows}) == 1:
                    checks_by_id[key] = rows[0]
    for item in selected:
        persisted = checks_by_id.get(item.check_id)
        if persisted is None:
            raise ValueError(f"No persisted audit result exists for check {item.check_id!r}")
        if str(persisted.get("revision") or "") != item.expected_revision:
            raise ValueError(f"Audit result {item.check_id!r} has changed since the requested revision")

    revisions_by_id = {item.check_id: item.expected_revision for item in selected}
    removed_findings = [
        finding for finding in findings if revisions_by_id.get(str(finding.get("check_id") or "")) == str(finding.get("revision") or "")
    ]
    removed_finding_addresses = {(finding_id(finding), str(finding.get("revision") or "")) for finding in removed_findings}
    overrides = load_overrides(course_dir)
    removed_overrides = [
        override
        for override in overrides
        if (str(override.get("finding_id") or ""), str(override.get("revision") or "")) in removed_finding_addresses
    ]

    selected_ids = set(check_ids)
    _write_check_records(course_dir, [item for item in checks if item.get("check_id") not in selected_ids])
    if removed_findings:
        _write_yaml_list(_findings_path(course_dir), [item for item in findings if item not in removed_findings])
    if removed_overrides:
        _write_yaml_list(_overrides_path(course_dir), [item for item in overrides if item not in removed_overrides])
    return AuditClearSummary(
        cleared_result_count=len(selected),
        cleared_finding_count=len(removed_findings),
        cleared_override_count=len(removed_overrides),
    )


@build_session
def check_records(
    course: CourseWorkspace,
    *,
    scopes: Iterable[RuleScope] | None = None,
    levels: Iterable[str] | None = None,
    check_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    selected_scopes = tuple(scopes or DEFAULT_AUDIT_SCOPES)
    saved = {str(item.get("check_id") or ""): item for item in load_check_records(course.course_dir)}
    findings = load_findings(course.course_dir)
    finding_counts: dict[str, int] = {}
    for finding in findings:
        check_id = str(finding.get("check_id") or "")
        finding_counts[check_id] = finding_counts.get(check_id, 0) + 1

    if check_ids is not None:
        candidates = [("course" if check_id == "course" else check_id.split(":", 1)[0], check_id) for check_id in dict.fromkeys(check_ids)]
        candidates = [(scope, check_id) for scope, check_id in candidates if scope in selected_scopes]
    else:
        level_names = None if levels is None else tuple(levels)
        inventory_ids = (
            inventory_review_selection(course, level_names)
            if level_names is not None and set(selected_scopes) & {"concept", "skill", "concept_set"}
            else None
        )
        candidates = [
            (scope, check_id)
            for scope in selected_scopes
            for check_id in (
                sorted(key for key in inventory_ids if key.split(":", 1)[0] == scope)
                if inventory_ids is not None and scope in {"concept", "skill", "concept_set"}
                else check_ids_for_scope(course, scope, levels=level_names)
            )
        ]

    # A never-checked object is known to be not_checked without building its
    # evidence payload. Build all saved checks against one shared evidence
    # snapshot so a bounded status request does not reload the course per ID.
    saved_ids = [check_id for _scope, check_id in candidates if check_id in saved]
    current_statuses = {prepared.check_id: prepared.status for prepared in prepare_audit_checks(course, saved_ids)} if saved_ids else {}
    return [
        {
            "check_id": check_id,
            "scope": scope,
            "status": current_statuses.get(check_id, "not_checked"),
            "finding_count": finding_counts.get(check_id, 0),
        }
        for scope, check_id in candidates
    ]


def finding_id(finding: dict[str, Any]) -> str:
    payload = {
        **{key: finding.get(key, "") for key in ("check_id", "rule_id", "object_ref")},
        "evidence": finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "af_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def finding_is_overridden(course_dir: Path, finding: dict[str, Any]) -> bool:
    target = finding_id(finding)
    revision = finding.get("revision")
    return any(item.get("finding_id") == target and item.get("revision") == revision for item in load_overrides(course_dir))


def finding_staleness_reason(course: CourseWorkspace, finding: dict[str, Any]) -> str | None:
    return finding_staleness_reasons(course, [finding])[_finding_revision_key(finding)]


def _finding_revision_key(finding: dict[str, Any]) -> tuple[str, str]:
    return str(finding.get("check_id") or ""), str(finding.get("revision") or "")


def finding_staleness_reasons(
    course: CourseWorkspace,
    findings: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], str | None]:
    """Resolve finding freshness once per distinct check and submitted revision."""

    submitted = list(findings)
    if not submitted:
        return {}
    check_ids = list(dict.fromkeys(str(finding.get("check_id") or "") for finding in submitted))
    prepared_by_id = {
        prepared.check_id: prepared for prepared in prepare_audit_checks(course, check_ids, allow_missing=True)
    }
    return {
        _finding_revision_key(finding): (
            "check_missing"
            if (prepared := prepared_by_id.get(str(finding.get("check_id") or ""))) is None
            else None
            if str(finding.get("revision") or "") == prepared.revision
            else "revision_changed"
        )
        for finding in submitted
    }


def finding_to_issue(course: CourseWorkspace, finding: dict[str, Any]) -> ValidationIssue:
    stale_reason = finding_staleness_reason(course, finding)
    return _finding_to_issue(finding, stale_reason=stale_reason)


def _finding_to_issue(finding: dict[str, Any], *, stale_reason: str | None) -> ValidationIssue:
    severity = Severity.ERROR if finding.get("severity") == "error" else Severity.WARN
    message = str(finding.get("message") or "")
    suggestion = str(finding.get("suggestion") or "")
    if suggestion:
        message = f"{message} → {suggestion}"
    if stale_reason:
        message = f"{message} (stale)"
    check_id = str(finding.get("check_id") or "")
    parts = check_id.split(":")
    level = _decode(parts[1]) if parts[0] in {"task", "vocab_pack", "level"} and len(parts) > 1 else ""
    details = {
        "finding_id": finding_id(finding),
        "check_id": check_id,
        "object_ref": finding.get("object_ref", ""),
        "revision": finding.get("revision", ""),
        "audited_at": finding.get("audited_at", ""),
        "evidence": finding.get("evidence", {}),
        "stale": stale_reason is not None,
        **({"stale_reason": stale_reason} if stale_reason else {}),
    }
    evidence = finding.get("evidence")
    if isinstance(evidence, dict):
        for key, value in evidence.items():
            details.setdefault(str(key), value)
    return ValidationIssue(
        severity=severity,
        rule=str(finding.get("rule_id") or ""),
        location=str(finding.get("object_ref") or ""),
        message=message,
        details=details,
        level=level,
    )


def load_issues(
    course: CourseWorkspace,
    *,
    include_overridden: bool = False,
    check_ids: Iterable[str] | None = None,
) -> list[ValidationIssue]:
    overrides = {item.get("finding_id"): item for item in load_overrides(course.course_dir)}
    findings = load_findings(course.course_dir)
    if check_ids is not None:
        selected = set(check_ids)
        findings = [finding for finding in findings if finding.get("check_id") in selected]
    staleness = finding_staleness_reasons(course, findings)
    issues: list[ValidationIssue] = []
    for finding in findings:
        override = overrides.get(finding_id(finding))
        if override and override.get("revision") == finding.get("revision") and not include_overridden:
            continue
        issues.append(_finding_to_issue(finding, stale_reason=staleness[_finding_revision_key(finding)]))
    return issues


def audit_freshness_issues(
    course: CourseWorkspace,
    *,
    levels: Iterable[str] | None = None,
    pending_severity: Severity = Severity.WARN,
    rule_prefix: str = "audit-check-",
    authority: str | None = None,
) -> list[ValidationIssue]:
    """Return freshness issues for unchecked or stale task and vocab_pack walkthrough audits."""
    selected_levels = None if levels is None else tuple(levels)
    records = check_records(course, scopes=("task", "vocab_pack"), levels=selected_levels)
    issues: list[ValidationIssue] = []
    for record in records:
        status = str(record.get("status") or "")
        if status not in {"not_checked", "stale"}:
            continue
        check_id = str(record.get("check_id") or "")
        parts = check_id.split(":")
        kind = parts[0]
        level_slug = _decode(parts[1]) if len(parts) > 1 else ""
        subject_id = _decode(parts[2]) if len(parts) > 2 else check_id
        rule = f"{rule_prefix}pending" if status == "not_checked" else f"{rule_prefix}stale"
        label = "Vocab Pack" if kind == "vocab_pack" else "Task"
        message = (
            f"Semantic walkthrough audit has not been run for {label} '{subject_id}' ({check_id})."
            if status == "not_checked"
            else f"Semantic walkthrough audit is stale for {label} '{subject_id}' ({check_id}); re-audit after recent changes."
        )
        details: dict[str, Any] = {
            "check_id": check_id,
            "scope": kind,
            "status": status,
            **({"task_id": subject_id} if kind == "task" else {"pack_id": subject_id}),
            **({"authority": authority} if authority else {}),
        }
        issues.append(
            ValidationIssue(
                severity=pending_severity,
                rule=rule,
                location=check_id,
                message=message,
                details=details,
                level=level_slug,
            )
        )
    return issues


def upsert_override(course: CourseWorkspace, finding: dict[str, Any], *, note: str) -> dict[str, Any]:
    note = note.strip()
    if not note:
        raise ValueError("An audit override requires a note")
    stale_reason = finding_staleness_reason(course, finding)
    if stale_reason:
        raise ValueError(f"Cannot override a stale audit finding ({stale_reason})")
    record = {
        "finding_id": finding_id(finding),
        "revision": finding.get("revision", ""),
        "note": note,
        "accepted_at": _utc_now(),
    }
    existing = [item for item in _yaml_list(_overrides_path(course.course_dir)) if item.get("finding_id") != record["finding_id"]]
    _write_yaml_list(_overrides_path(course.course_dir), [*existing, record])
    return record


def clear_override(course_dir: Path, finding_id_value: str) -> int:
    finding_id_value = finding_id_value.strip()
    existing = _yaml_list(_overrides_path(course_dir))
    kept = [item for item in existing if item.get("finding_id") != finding_id_value]
    if len(kept) != len(existing):
        _write_yaml_list(_overrides_path(course_dir), kept)
    return len(existing) - len(kept)


def clear_audit_state(course_dir: Path) -> list[Path]:
    removed: list[Path] = []
    for path in (_findings_path(course_dir), _checks_path(course_dir), _overrides_path(course_dir), _results_path(course_dir)):
        if path.is_file():
            path.unlink()
            removed.append(path)
    return removed


__all__ = [
    "AuditCheckResult",
    "BackgroundSpan",
    "AuditCheckIds",
    "AuditClearSummary",
    "AuditFindingSubmission",
    "AuditResultRevision",
    "DEFAULT_AUDIT_SCOPES",
    "PreparedAuditCheck",
    "audit_freshness_issues",
    "check_ids_for_task",
    "check_ids_for_scope",
    "check_records",
    "clear_override",
    "clear_audit_results",
    "clear_audit_state",
    "course_check_id",
    "exercise_audit_key",
    "finding_id",
    "finding_is_overridden",
    "finding_staleness_reason",
    "finding_staleness_reasons",
    "finding_to_issue",
    "level_check_id",
    "load_findings",
    "load_check_records",
    "load_issues",
    "load_overrides",
    "lesson_audit_key",
    "prepare_audit_check",
    "prepare_audit_checks",
    "submit_audit_result",
    "submit_audit_results",
    "task_check_id",
    "task_review_locations",
    "upsert_override",
    "vocab_pack_check_id",
    "walkthrough_targets",
]
