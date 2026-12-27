"""Operation primitives for course inventory mutations.

An ``Operation`` is the only thing that mutates course inventory YAML.
MCP tools and focused CLI workflows compile requests into operations and apply
them through :class:`~openl2.courses.workspace.CourseWorkspace`.

Operations are *course-aware*: they execute against a
:class:`~openl2.courses.workspace.CourseWorkspace`, not a single level
directory. Per-level ops carry an optional ``level`` field; when empty it
resolves to ``course.focus``. Skill identity refactors (rename, split, merge,
delete, and moving concepts between skills) apply across the course inventory
because skills are multi-level entities. Cross-level ops carry their own
source/target level info.

New mutation primitives should live here and expose explicit ``validate`` and
``apply`` methods.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast
from uuid import uuid4

from pydantic import TypeAdapter

from .analysis_store import AnalysisStore, CorrectionRecord, SelectionRecord, TextLocation
from .annotation_matches import AnnotationExclusion, AnnotationMatchReview, ExclusionReason, exclusion_record_revision
from .annotation_validation import propose_annotations, validate_annotation
from .build_session import build_session
from .concept_occurrences import ConceptOccurrence
from .context import resolve_level_context
from .course_project import CourseMetadata, find_course_root, infer_target_from_path, load_course_metadata, write_course_metadata
from .inventory_layout import plan_level_migration, teaching_placements
from .inventory_models import (
    CourseConceptReferenceResolver,
    CourseInventoryAuthoringSource,
    PartOfSpeech,
    course_inventory_authoring_payload,
    normalize_identity_part,
    validate_pos,
)
from .inventory_storage import inventory_paths, save_inventory
from .io import load_yaml
from .issues import ValidationIssue
from .lesson_planning import annotation_refs_in_payload, prior_level_target_refs
from .level_files import LevelCriteriaPatch, LevelOutcome
from .linguistic_analysis import LinguisticAnalysis
from .repository import LevelRepository, write_yaml_atomic
from .target_authoring import (
    LessonTargetsEdit,
    TargetReferenceReplacement,
    TargetTaskCreate,
    TargetTaskEdit,
    course_authoring_content_hash,
    load_course_inventory,
    revise_course_inventory,
)
from .task_annotation_matches import (
    EXCLUSIONS_FILENAME,
    AnnotationExclusionFile,
    annotation_exclusion_lock,
    inspect_annotation_matches,
    load_annotation_exclusions,
)
from .task_files import (
    ConceptDoseOverride,
    CoreTaskLesson,
    IntegrativeLessonModality,
    PresentationExercise,
    TaskConceptDeclaration,
    TaskDocument,
    TaskExercise,
    TaskLesson,
    TaskRegister,
    preserve_exercise_occurrences,
    preserve_lesson_overrides,
    task_document_payload,
)
from .task_material_text import normalize_course_concept_ref, resolve_task_material_text_fields
from .text_context import text_context, text_context_session
from .vocab_packs import (
    VocabPackCategory,
    VocabPackDocument,
    earliest_valid_after_task,
)

if TYPE_CHECKING:
    from .workspace import CourseWorkspace

VALID_POS_VALUES = {item.value for item in PartOfSpeech}

VALID_FEATURE_VALUES = {"formula", "non_compositional", "irregular_morphology"}

VALID_SKILL_TYPE_VALUES = {"function_words", "morphology", "syntax", "clause_linking", "word_order", "construction"}

_TASK_EXERCISE_ADAPTER = TypeAdapter(TaskExercise)
_INTEGRATIVE_MODALITY_ADAPTER = TypeAdapter(list[IntegrativeLessonModality])


class OperationError(ValueError):
    """Raised when an operation fails preflight validation or apply."""


@dataclass(frozen=True)
class Operation:
    """Base class for course inventory operations.

    Subclasses define a stable ``op`` name for summaries and an ``args`` payload
    via fields. ``validate`` performs cheap preflight checks without mutating
    anything; ``apply`` performs the rewrite and returns the touched files.

    All entry points take a :class:`CourseWorkspace`; per-level ops resolve
    their target level via the course (defaulting to ``course.focus``).
    """

    op: ClassVar[str] = ""

    def to_args(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "Operation":
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    def validate(self, course: "CourseWorkspace") -> list[str]:
        """Return a list of preflight errors. Empty list means OK."""
        raise NotImplementedError

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        """Apply the operation and return the list of rewritten files."""
        raise NotImplementedError

    def cascade_issues(self, course: "CourseWorkspace") -> list[ValidationIssue]:
        """Return follow-up issues created by this op that producers should
        address on the next iteration. Default: no cascades.
        """
        return []


@dataclass(frozen=True)
class ReplaceCourseInventoryOp(Operation):
    """Replace the target-model authoring source after a revision check.

    ``expected_content_hash`` is required for public authoring mutations.  It
    may be omitted only while bootstrapping a brand-new workspace whose
    inventory file does not exist yet.
    """

    op: ClassVar[str] = "replace_course_inventory"

    source: CourseInventoryAuthoringSource
    expected_content_hash: str | None = None

    def to_args(self) -> dict[str, Any]:
        return {
            "source": course_inventory_authoring_payload(self.source),
            **({"expected_content_hash": self.expected_content_hash} if self.expected_content_hash is not None else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReplaceCourseInventoryOp":
        try:
            source = args.get("source", args)
            expected_content_hash = args.get("expected_content_hash")
            return cls(
                source=CourseInventoryAuthoringSource.model_validate(source),
                expected_content_hash=str(expected_content_hash).strip() if expected_content_hash is not None else None,
            )
        except ValueError as exc:
            raise OperationError(str(exc)) from exc

    def describe(self) -> str:
        return f"replace_course_inventory: {len(self.source.concept_sets)} Concept Set(s)"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        course_id = load_course_metadata(find_course_root(course.course_dir), required=False).course_id
        if self.source.course != course_id:
            return [f"Inventory course {self.source.course!r} does not match workspace course {course_id!r}"]
        if self.expected_content_hash is not None:
            if not self.expected_content_hash:
                return ["replace_course_inventory requires expected_content_hash"]
            if not inventory_paths(course.course_dir):
                return ["Course inventory does not exist; revision-checked replacement cannot continue"]
        elif inventory_paths(course.course_dir):
            return ["Replacing an existing course inventory requires expected_content_hash"]
        try:
            self.source.compile()
        except ValueError as exc:
            return [str(exc)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        if self.expected_content_hash is None:
            return save_inventory(course.course_dir, self.source)
        result = revise_course_inventory(
            course.course_dir,
            expected_content_hash=self.expected_content_hash,
            source=self.source,
        )
        if not result.accepted:
            raise OperationError(json.dumps(result.blockers, ensure_ascii=False, sort_keys=True))
        return [course.course_dir / changed for changed in result.changed]


@dataclass(frozen=True)
class ReviseCourseInventoryOp(Operation):
    """Apply one revision-checked inventory and explicit reference cascade."""

    op: ClassVar[str] = "revise_course_inventory"

    expected_content_hash: str
    source: CourseInventoryAuthoringSource
    reference_replacements: tuple[TargetReferenceReplacement, ...] = ()
    lesson_target_edits: tuple[LessonTargetsEdit, ...] = ()
    task_creations: tuple[TargetTaskCreate, ...] = ()
    task_edits: tuple[TargetTaskEdit, ...] = ()
    task_order: tuple[str, ...] | None = None
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "expected_content_hash": self.expected_content_hash,
            "source": course_inventory_authoring_payload(self.source),
            "reference_replacements": [item.model_dump(exclude_none=True) for item in self.reference_replacements],
            "lesson_target_edits": [item.model_dump(exclude_none=True) for item in self.lesson_target_edits],
            "task_creations": [item.model_dump(exclude_none=True) for item in self.task_creations],
            "task_edits": [item.model_dump(exclude_none=True) for item in self.task_edits],
            "task_order": list(self.task_order) if self.task_order is not None else None,
            "level": self.level,
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReviseCourseInventoryOp":
        expected_content_hash = str(args.get("expected_content_hash", "")).strip()
        if not expected_content_hash:
            raise OperationError("revise_course_inventory requires expected_content_hash")
        try:
            task_order = args.get("task_order")
            return cls(
                expected_content_hash=expected_content_hash,
                source=CourseInventoryAuthoringSource.model_validate(args.get("source")),
                reference_replacements=tuple(
                    TargetReferenceReplacement.model_validate(item) for item in args.get("reference_replacements", [])
                ),
                lesson_target_edits=tuple(LessonTargetsEdit.model_validate(item) for item in args.get("lesson_target_edits", [])),
                task_creations=tuple(TargetTaskCreate.model_validate(item) for item in args.get("task_creations", [])),
                task_edits=tuple(TargetTaskEdit.model_validate(item) for item in args.get("task_edits", [])),
                task_order=tuple(_strings_from_args(task_order, "task_order")) if task_order is not None else None,
                level=str(args.get("level", "")).strip(),
            )
        except (TypeError, ValueError) as exc:
            raise OperationError(str(exc)) from exc

    def describe(self) -> str:
        return f"revise_course_inventory: {len(self.source.concept_sets)} Concept Set(s)"

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                [
                    *(item.task_id for item in self.lesson_target_edits),
                    *(item.task_id for item in self.task_creations),
                    *(item.task_id for item in self.task_edits),
                ]
            )
        )

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if not self.expected_content_hash:
            return ["revise_course_inventory requires expected_content_hash"]
        try:
            self.source.compile()
        except ValueError as exc:
            return [str(exc)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        result = revise_course_inventory(
            course.course_dir,
            expected_content_hash=self.expected_content_hash,
            source=self.source,
            reference_replacements=list(self.reference_replacements),
            lesson_target_edits=list(self.lesson_target_edits),
            task_root=course.level(self.level or course.focus).level_dir,
            task_creations=list(self.task_creations),
            task_edits=list(self.task_edits),
            task_order=list(self.task_order) if self.task_order is not None else None,
        )
        if not result.accepted:
            raise OperationError(json.dumps(result.blockers, ensure_ascii=False, sort_keys=True))
        return [course.course_dir / changed for changed in result.changed]


@dataclass(frozen=True)
class ConceptGlossUpdate:
    """One source-addressed lexical Concept sense replacement."""

    concept_set: str
    text: str
    old_sense: str
    new_sense: str
    pos: str | None = None
    concept_id: str | None = None

    def to_args(self) -> dict[str, Any]:
        return {
            "concept_set": self.concept_set,
            "text": self.text,
            "old_sense": self.old_sense,
            "new_sense": self.new_sense,
            **({"pos": self.pos} if self.pos is not None else {}),
            **({"concept_id": self.concept_id} if self.concept_id is not None else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ConceptGlossUpdate":
        required = ("concept_set", "text", "old_sense", "new_sense")
        values = {field: str(args.get(field, "")).strip() for field in required}
        missing = [field for field, value in values.items() if not value]
        if missing:
            raise OperationError(f"Concept gloss update requires: {', '.join(missing)}")
        pos = validate_pos(args.get("pos"))
        concept_id = str(args.get("concept_id", "")).strip() or None
        return cls(
            concept_set=values["concept_set"],
            text=values["text"],
            old_sense=values["old_sense"],
            new_sense=values["new_sense"],
            pos=pos.value if pos is not None else None,
            concept_id=concept_id,
        )


@dataclass(frozen=True)
class UpdateConceptGlossesOp(Operation):
    """Replace lexical glosses and atomically cascade changed Concept refs."""

    op: ClassVar[str] = "update_concept_glosses"

    expected_content_hash: str
    updates: tuple[ConceptGlossUpdate, ...]

    def to_args(self) -> dict[str, Any]:
        return {
            "expected_content_hash": self.expected_content_hash,
            "updates": [update.to_args() for update in self.updates],
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "UpdateConceptGlossesOp":
        expected = str(args.get("expected_content_hash", "")).strip()
        if not expected:
            raise OperationError("update_concept_glosses requires expected_content_hash")
        raw_updates = args.get("updates")
        if not isinstance(raw_updates, list) or not raw_updates:
            raise OperationError("update_concept_glosses requires at least one update")
        if any(not isinstance(update, dict) for update in raw_updates):
            raise OperationError("update_concept_glosses updates must be objects")
        return cls(
            expected_content_hash=expected,
            updates=tuple(ConceptGlossUpdate.from_args(cast(dict[str, Any], update)) for update in raw_updates),
        )

    def describe(self) -> str:
        return f"update_concept_glosses: {len(self.updates)} lexical Concept occurrence(s)"

    @staticmethod
    def _matches(update: ConceptGlossUpdate, concept) -> bool:
        if update.concept_id is not None:
            return concept.id == update.concept_id
        return (
            normalize_identity_part(concept.text) == normalize_identity_part(update.text)
            and normalize_identity_part(concept.pos) == normalize_identity_part(update.pos)
            and normalize_identity_part(concept.sense)
            in {normalize_identity_part(update.old_sense), normalize_identity_part(update.new_sense)}
        )

    def _revision_plan(
        self,
        course: "CourseWorkspace",
    ) -> tuple[CourseInventoryAuthoringSource, list[TargetReferenceReplacement]]:
        source = load_course_inventory(course.course_dir / "concepts.yaml")
        sets = list(source.concept_sets)
        replacements: dict[str, str] = {}
        seen_addresses: set[tuple[str, str, str, str, str]] = set()
        for update in self.updates:
            address = (
                normalize_identity_part(update.concept_set),
                normalize_identity_part(update.concept_id),
                normalize_identity_part(update.text),
                normalize_identity_part(update.old_sense),
                normalize_identity_part(update.pos),
            )
            if address in seen_addresses:
                raise OperationError(f"Duplicate gloss update for {update.concept_set!r} {update.text!r}")
            seen_addresses.add(address)
            set_matches = [
                (index, concept_set)
                for index, concept_set in enumerate(sets)
                if normalize_identity_part(concept_set.name) == normalize_identity_part(update.concept_set)
            ]
            if len(set_matches) != 1:
                raise OperationError(f"Expected one Concept Set {update.concept_set!r}; found {len(set_matches)}")
            set_index, concept_set = set_matches[0]
            if concept_set.skill is not None:
                raise OperationError(f"Concept Set {update.concept_set!r} is Skill-backed, not lexical")
            concept_matches = [
                (index, concept)
                for index, concept in enumerate(concept_set.concepts)
                if concept.kind in {"lexical", "communicative_expression"} and self._matches(update, concept)
            ]
            if len(concept_matches) != 1:
                raise OperationError(
                    f"Expected one lexical Concept {update.text!r} in {update.concept_set!r}; found {len(concept_matches)}"
                )
            concept_index, concept = concept_matches[0]
            if normalize_identity_part(concept.sense) == normalize_identity_part(update.new_sense):
                continue
            if normalize_identity_part(concept.sense) != normalize_identity_part(update.old_sense):
                raise OperationError(
                    f"Lexical Concept {update.text!r} in {update.concept_set!r} no longer has expected sense {update.old_sense!r}"
                )
            old_key = concept.resolve(source.language).key
            updated_concept = concept.model_copy(update={"sense": update.new_sense}, deep=True)
            new_key = updated_concept.resolve(source.language).key
            existing_target = replacements.setdefault(old_key, new_key)
            if existing_target != new_key:
                raise OperationError(f"Conflicting replacement glosses for lexical Concept {old_key!r}")
            concepts = list(concept_set.concepts)
            concepts[concept_index] = updated_concept
            sets[set_index] = concept_set.model_copy(update={"concepts": concepts}, deep=True)

        if not replacements:
            return source, []

        remapped_sets = []
        for concept_set in sets:
            if concept_set.skill is None:
                remapped_sets.append(concept_set)
                continue
            concepts = [
                concept.model_copy(
                    update={"realizes_concept": replacements.get(concept.realizes_concept, concept.realizes_concept)},
                    deep=True,
                )
                if concept.realizes_concept is not None
                else concept
                for concept in concept_set.concepts
            ]
            remapped_sets.append(concept_set.model_copy(update={"concepts": concepts}, deep=True))
        updated_source = source.model_copy(update={"concept_sets": remapped_sets}, deep=True)
        updated_source.compile()
        return updated_source, [
            TargetReferenceReplacement(from_ref=f"concept:{old_key}", to_ref=f"concept:{new_key}")
            for old_key, new_key in sorted(replacements.items())
        ]

    def validate(self, course: "CourseWorkspace") -> list[str]:
        actual_hash = course_authoring_content_hash(course.course_dir)
        if actual_hash != self.expected_content_hash:
            return [f"Course content hash changed: expected {self.expected_content_hash}, found {actual_hash}"]
        try:
            self._revision_plan(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        source, replacements = self._revision_plan(course)
        if not replacements:
            return []
        result = revise_course_inventory(
            course.course_dir,
            expected_content_hash=self.expected_content_hash,
            source=source,
            reference_replacements=replacements,
        )
        if not result.accepted:
            raise OperationError(json.dumps(result.blockers, ensure_ascii=False, sort_keys=True))
        return [course.course_dir / changed for changed in result.changed]


def _resolve_level(course, level: str) -> Path:
    """Per-level helper: return the level dir for ``level`` (or focus if empty).

    Accepts a :class:`CourseWorkspace` or a path (which is coerced via
    :func:`as_course`).
    """
    course = _coerce_course(course)
    return course.level(level or course.focus).level_dir


def _course_level_dirs(course: "CourseWorkspace") -> list[Path]:
    course = _coerce_course(course)
    return [view.level_dir for view in course.levels.values()]


def _normalize_lesson_address(lesson_type: str, lesson_name: str) -> tuple[str, str]:
    normalized_type = lesson_type.strip()
    normalized_name = lesson_name.strip()
    if normalized_type != "core":
        raise OperationError("lesson target operations require type 'core'")
    if normalized_name:
        raise OperationError("core lesson addresses may not include a name")
    return normalized_type, normalized_name


def _resolve_target_lesson(document: TaskDocument, lesson_type: str, lesson_name: str) -> tuple[int, CoreTaskLesson]:
    normalized_type, normalized_name = _normalize_lesson_address(lesson_type, lesson_name)
    matches = [
        (index, lesson)
        for index, lesson in enumerate(document.lessons)
        if lesson.type == normalized_type
    ]
    if not matches:
        raise OperationError(f"Lesson '{document.task}#{normalized_type}' not found")
    if len(matches) != 1:
        raise OperationError(f"Lesson address '{document.task}#{normalized_type}' is ambiguous")
    index, lesson = matches[0]
    if not isinstance(lesson, CoreTaskLesson):
        raise OperationError("lesson target operations require a core lesson")
    return index, lesson


def _normalized_ref_block(refs: tuple[str, ...], label: str) -> tuple[str, ...]:
    normalized = tuple(normalize_course_concept_ref(ref) for ref in refs)
    duplicates = sorted({ref for ref in normalized if normalized.count(ref) > 1})
    if duplicates:
        raise OperationError(f"{label} contains duplicate ref(s): {', '.join(duplicates)}")
    return normalized


def _update_lesson_target_block(
    lesson: CoreTaskLesson,
    *,
    add_target_refs: tuple[str, ...],
    remove_target_refs: tuple[str, ...],
    insert_after_ref: str,
) -> CoreTaskLesson:
    additions = _normalized_ref_block(add_target_refs, "add_target_refs")
    removals = _normalized_ref_block(remove_target_refs, "remove_target_refs")
    conflicts = sorted(set(additions) & set(removals))
    if conflicts:
        raise OperationError(f"refs cannot be both added and removed: {', '.join(conflicts)}")
    if not additions and not removals:
        raise OperationError("at least one target ref must be added or removed")

    existing = [concept.ref for concept in lesson.concepts]
    missing = [ref for ref in removals if ref not in existing]
    if missing:
        raise OperationError(f"remove_target_refs not owned by lesson: {', '.join(missing)}")
    already_owned = [ref for ref in additions if ref in existing]
    if already_owned:
        raise OperationError(f"add_target_refs already owned by lesson: {', '.join(already_owned)}")

    retained = [ref for ref in existing if ref not in set(removals)]
    anchor = normalize_course_concept_ref(insert_after_ref) if insert_after_ref.strip() else ""
    if anchor:
        if anchor in additions or anchor in removals:
            raise OperationError("insert_after_ref must identify a retained target")
        if anchor not in retained:
            raise OperationError(f"insert_after_ref is not a retained lesson target: {anchor}")
        insertion_index = retained.index(anchor) + 1
    else:
        insertion_index = len(retained)
    updated_refs = [*retained[:insertion_index], *additions, *retained[insertion_index:]]
    existing_declarations = {concept.ref: concept for concept in lesson.concepts}
    declarations = [existing_declarations.get(ref, TaskConceptDeclaration(ref=ref)) for ref in updated_refs]
    return lesson.model_copy(update={"concepts": declarations}, deep=True)


def _replace_task_lesson(document: TaskDocument, lesson_index: int, lesson: TaskLesson) -> TaskDocument:
    lessons = list(document.lessons)
    lessons[lesson_index] = lesson
    return document.model_copy(update={"lessons": lessons}, deep=True)


def _task_exercise_locations(document: TaskDocument, exercise_id: str) -> list[tuple[int, int]]:
    return [
        (lesson_index, exercise_index)
        for lesson_index, lesson in enumerate(document.lessons)
        if lesson.type == "core"
        for exercise_index, exercise in enumerate(lesson.exercises)
        if exercise.id == exercise_id
    ]


def _parse_lesson_exercise(lesson: CoreTaskLesson, payload: dict[str, Any]):
    return _TASK_EXERCISE_ADAPTER.validate_python(payload)


def _strings_from_args(values: list[Any], field: str) -> tuple[str, ...]:
    texts: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise OperationError(f"{field} must contain only strings")
        text = value.strip()
        if text:
            texts.append(text)
    return tuple(texts)


def _coerce_course(target):
    """Coerce ``target`` (Path | str | CourseWorkspace) to a CourseWorkspace.

    Imported lazily to avoid circular import with workspace.py.
    """
    from .workspace import CourseWorkspace as _CW
    from .workspace import as_course

    if isinstance(target, _CW):
        return target
    return as_course(target)


@dataclass(frozen=True)
class UpdateLessonTargetsOp(Operation):
    """Apply an ordered target delta to one addressed core lesson."""

    op: ClassVar[str] = "update_lesson_targets"

    task_id: str
    lesson_type: str
    lesson_name: str = ""
    add_target_refs: tuple[str, ...] = ()
    remove_target_refs: tuple[str, ...] = ()
    insert_after_ref: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            "add_target_refs": list(self.add_target_refs),
            "remove_target_refs": list(self.remove_target_refs),
            "insert_after_ref": self.insert_after_ref,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "UpdateLessonTargetsOp":
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lesson_type=str(args.get("lesson_type", "")).strip(),
            lesson_name=str(args.get("lesson_name", "")).strip(),
            add_target_refs=tuple(_strings_from_args(args.get("add_target_refs", []), "add_target_refs")),
            remove_target_refs=tuple(_strings_from_args(args.get("remove_target_refs", []), "remove_target_refs")),
            insert_after_ref=str(args.get("insert_after_ref", "")).strip(),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        suffix = f":{self.lesson_name}" if self.lesson_name else ""
        return (
            f"update_lesson_targets: {self.task_id}#{self.lesson_type}{suffix} "
            f"(+{len(self.add_target_refs)} -{len(self.remove_target_refs)})"
        )

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument, TaskDocument]:
        if not self.task_id.strip():
            raise OperationError("update_lesson_targets requires task_id")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        lesson_index, lesson = _resolve_target_lesson(document, self.lesson_type, self.lesson_name)
        updated_lesson = _update_lesson_target_block(
            lesson,
            add_target_refs=self.add_target_refs,
            remove_target_refs=self.remove_target_refs,
            insert_after_ref=self.insert_after_ref,
        )
        return repository, document, _replace_task_lesson(document, lesson_index, updated_lesson)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, _document, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class MoveLessonTargetsOp(Operation):
    """Move target ownership between two lessons as one course operation."""

    op: ClassVar[str] = "move_lesson_targets"

    from_task_id: str
    from_lesson_type: str
    to_task_id: str
    to_lesson_type: str
    target_refs: tuple[str, ...]
    from_lesson_name: str = ""
    to_lesson_name: str = ""
    insert_after_ref: str = ""
    level: str = ""

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.from_task_id, self.to_task_id)))

    def to_args(self) -> dict[str, Any]:
        return {
            "from_task_id": self.from_task_id,
            "from_lesson_type": self.from_lesson_type,
            "from_lesson_name": self.from_lesson_name,
            "to_task_id": self.to_task_id,
            "to_lesson_type": self.to_lesson_type,
            "to_lesson_name": self.to_lesson_name,
            "target_refs": list(self.target_refs),
            "insert_after_ref": self.insert_after_ref,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "MoveLessonTargetsOp":
        return cls(
            from_task_id=str(args.get("from_task_id", "")).strip(),
            from_lesson_type=str(args.get("from_lesson_type", "")).strip(),
            from_lesson_name=str(args.get("from_lesson_name", "")).strip(),
            to_task_id=str(args.get("to_task_id", "")).strip(),
            to_lesson_type=str(args.get("to_lesson_type", "")).strip(),
            to_lesson_name=str(args.get("to_lesson_name", "")).strip(),
            target_refs=tuple(_strings_from_args(args.get("target_refs", []), "target_refs")),
            insert_after_ref=str(args.get("insert_after_ref", "")).strip(),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        from_suffix = f":{self.from_lesson_name}" if self.from_lesson_name else ""
        to_suffix = f":{self.to_lesson_name}" if self.to_lesson_name else ""
        return (
            f"move_lesson_targets: {len(self.target_refs)} target(s) "
            f"{self.from_task_id}#{self.from_lesson_type}{from_suffix} → "
            f"{self.to_task_id}#{self.to_lesson_type}{to_suffix}"
        )

    def _updated_documents(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument, TaskDocument | None]:
        if not self.from_task_id.strip() or not self.to_task_id.strip():
            raise OperationError("move_lesson_targets requires from_task_id and to_task_id")
        if not self.target_refs:
            raise OperationError("move_lesson_targets requires at least one target ref")
        from_address = (self.from_task_id, self.from_lesson_type, self.from_lesson_name)
        to_address = (self.to_task_id, self.to_lesson_type, self.to_lesson_name)
        if from_address == to_address:
            raise OperationError("from_lesson and to_lesson must be different")

        repository = LevelRepository(_resolve_level(course, self.level))
        source_document = repository.load_task_file_document(self.from_task_id)
        destination_document = (
            source_document if self.to_task_id == self.from_task_id else repository.load_task_file_document(self.to_task_id)
        )
        source_index, source_lesson = _resolve_target_lesson(source_document, self.from_lesson_type, self.from_lesson_name)
        updated_source_lesson = _update_lesson_target_block(
            source_lesson,
            add_target_refs=(),
            remove_target_refs=self.target_refs,
            insert_after_ref="",
        )
        updated_source = _replace_task_lesson(source_document, source_index, updated_source_lesson)

        destination_base = updated_source if self.to_task_id == self.from_task_id else destination_document
        destination_index, destination_lesson = _resolve_target_lesson(destination_base, self.to_lesson_type, self.to_lesson_name)
        updated_destination_lesson = _update_lesson_target_block(
            destination_lesson,
            add_target_refs=self.target_refs,
            remove_target_refs=(),
            insert_after_ref=self.insert_after_ref,
        )
        updated_destination = _replace_task_lesson(destination_base, destination_index, updated_destination_lesson)
        if self.to_task_id == self.from_task_id:
            return repository, updated_destination, None
        return repository, updated_source, updated_destination

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated_documents(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated_source, updated_destination = self._updated_documents(course)
        changed = [repository.save_task_file_document(updated_source)]
        if updated_destination is not None:
            changed.append(repository.save_task_file_document(updated_destination))
        return changed


@dataclass(frozen=True)
class RehomeLessonTargetsOp(Operation):
    """Move target ownership and its explicitly selected teaching material.

    This is intentionally narrower than a generic lesson rewrite.  It removes
    whole, ID-addressed presentation exercises from the source lesson and adds
    typed presentation exercises to the destination lesson in the same
    operation.  The normal task validator remains responsible for proving that
    no source material still presents a moved target.
    """

    op: ClassVar[str] = "rehome_lesson_targets"

    from_task_id: str
    from_lesson_type: str
    to_task_id: str
    to_lesson_type: str
    target_refs: tuple[str, ...]
    destination_exercises: tuple[dict[str, Any], ...]
    remove_source_exercise_ids: tuple[str, ...] = ()
    from_lesson_name: str = ""
    to_lesson_name: str = ""
    insert_after_ref: str = ""
    level: str = ""

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.from_task_id, self.to_task_id)))

    def to_args(self) -> dict[str, Any]:
        return {
            "from_task_id": self.from_task_id,
            "from_lesson_type": self.from_lesson_type,
            "from_lesson_name": self.from_lesson_name,
            "to_task_id": self.to_task_id,
            "to_lesson_type": self.to_lesson_type,
            "to_lesson_name": self.to_lesson_name,
            "target_refs": list(self.target_refs),
            "destination_exercises": list(self.destination_exercises),
            "remove_source_exercise_ids": list(self.remove_source_exercise_ids),
            "insert_after_ref": self.insert_after_ref,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "RehomeLessonTargetsOp":
        raw_exercises = args.get("destination_exercises", [])
        if not isinstance(raw_exercises, list) or any(not isinstance(item, dict) for item in raw_exercises):
            raise OperationError("destination_exercises must be a list of exercise mappings")
        return cls(
            from_task_id=str(args.get("from_task_id", "")).strip(),
            from_lesson_type=str(args.get("from_lesson_type", "")).strip(),
            from_lesson_name=str(args.get("from_lesson_name", "")).strip(),
            to_task_id=str(args.get("to_task_id", "")).strip(),
            to_lesson_type=str(args.get("to_lesson_type", "")).strip(),
            to_lesson_name=str(args.get("to_lesson_name", "")).strip(),
            target_refs=tuple(_strings_from_args(args.get("target_refs", []), "target_refs")),
            destination_exercises=tuple(dict(item) for item in raw_exercises),
            remove_source_exercise_ids=tuple(_strings_from_args(args.get("remove_source_exercise_ids", []), "remove_source_exercise_ids")),
            insert_after_ref=str(args.get("insert_after_ref", "")).strip(),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return (
            f"rehome_lesson_targets: {len(self.target_refs)} target(s) and "
            f"{len(self.destination_exercises)} presentation(s) "
            f"{self.from_task_id} → {self.to_task_id}"
        )

    def _updated_documents(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument, TaskDocument | None]:
        if not self.target_refs:
            raise OperationError("rehome_lesson_targets requires at least one target ref")
        if not self.destination_exercises:
            raise OperationError("rehome_lesson_targets requires at least one destination presentation")
        move = MoveLessonTargetsOp(
            from_task_id=self.from_task_id,
            from_lesson_type=self.from_lesson_type,
            from_lesson_name=self.from_lesson_name,
            to_task_id=self.to_task_id,
            to_lesson_type=self.to_lesson_type,
            to_lesson_name=self.to_lesson_name,
            target_refs=self.target_refs,
            insert_after_ref=self.insert_after_ref,
            level=self.level,
        )
        repository, updated_source, updated_destination = move._updated_documents(course)
        same_task = updated_destination is None
        destination_document = updated_source if same_task else updated_destination
        assert destination_document is not None

        source_index, source_lesson = _resolve_target_lesson(
            updated_source,
            self.from_lesson_type,
            self.from_lesson_name,
        )
        removal_ids = set(self.remove_source_exercise_ids)
        missing_ids = removal_ids - {exercise.id for exercise in source_lesson.exercises}
        if missing_ids:
            raise OperationError(f"source exercise id(s) not found: {', '.join(sorted(missing_ids))}")
        for exercise in source_lesson.exercises:
            if exercise.id not in removal_ids:
                continue
            if not isinstance(exercise, PresentationExercise):
                raise OperationError("rehome_lesson_targets may only remove presentation exercises")
            if not set(exercise.presentation_concepts) <= set(self.target_refs):
                raise OperationError(f"source presentation '{exercise.id}' also teaches targets that are not being moved")
        retained_source_exercises = [exercise for exercise in source_lesson.exercises if exercise.id not in removal_ids]
        updated_source_lesson = source_lesson.model_copy(update={"exercises": retained_source_exercises}, deep=True)
        updated_source = _replace_task_lesson(updated_source, source_index, updated_source_lesson)

        destination_document = updated_source if same_task else destination_document
        destination_index, destination_lesson = _resolve_target_lesson(
            destination_document,
            self.to_lesson_type,
            self.to_lesson_name,
        )
        known_ids = {
            exercise.id
            for lesson in destination_document.lessons
            if lesson.type == "core"
            for exercise in lesson.exercises
            if exercise.id
        }
        additions = []
        for payload in self.destination_exercises:
            exercise = _parse_lesson_exercise(destination_lesson, payload)
            if not isinstance(exercise, PresentationExercise):
                raise OperationError("destination_exercises must contain only presentation exercises")
            if not exercise.id:
                raise OperationError("destination presentations require stable exercise ids")
            if exercise.id in known_ids:
                raise OperationError(f"Exercise id '{exercise.id}' already exists in destination task")
            if not set(exercise.presentation_concepts) <= set(self.target_refs):
                raise OperationError("destination presentations may only teach the rehomed targets")
            known_ids.add(exercise.id)
            additions.append(exercise)
        updated_destination_lesson = destination_lesson.model_copy(
            update={"exercises": [*destination_lesson.exercises, *additions]},
            deep=True,
        )
        updated_destination = _replace_task_lesson(destination_document, destination_index, updated_destination_lesson)
        if same_task:
            return repository, updated_destination, None
        return repository, updated_source, updated_destination

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated_documents(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated_source, updated_destination = self._updated_documents(course)
        changed = [repository.save_task_file_document(updated_source)]
        if updated_destination is not None:
            changed.append(repository.save_task_file_document(updated_destination))
        return changed


@dataclass(frozen=True)
class UpdateExerciseTargetsOp(Operation):
    """Update one presentation exercise's target refs without changing its text."""

    op: ClassVar[str] = "update_exercise_targets"

    task_id: str
    lesson_type: str
    exercise_id: str
    lesson_name: str = ""
    add_target_refs: tuple[str, ...] = ()
    remove_target_refs: tuple[str, ...] = ()
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            "exercise_id": self.exercise_id,
            "add_target_refs": list(self.add_target_refs),
            "remove_target_refs": list(self.remove_target_refs),
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "UpdateExerciseTargetsOp":
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lesson_type=str(args.get("lesson_type", "")).strip(),
            lesson_name=str(args.get("lesson_name", "")).strip(),
            exercise_id=str(args.get("exercise_id", "")).strip(),
            add_target_refs=tuple(_strings_from_args(args.get("add_target_refs", []), "add_target_refs")),
            remove_target_refs=tuple(_strings_from_args(args.get("remove_target_refs", []), "remove_target_refs")),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return (
            f"update_exercise_targets: {self.task_id}#{self.lesson_type}/{self.exercise_id} "
            f"(+{len(self.add_target_refs)} -{len(self.remove_target_refs)})"
        )

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument, TaskDocument]:
        if not self.task_id.strip() or not self.exercise_id.strip():
            raise OperationError("update_exercise_targets requires task_id and exercise_id")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        lesson_index, lesson = _resolve_target_lesson(document, self.lesson_type, self.lesson_name)
        task_locations = _task_exercise_locations(document, self.exercise_id)
        if len(task_locations) > 1:
            raise OperationError(f"Exercise id '{self.exercise_id}' is ambiguous within task '{self.task_id}'")
        matches = [(index, exercise) for index, exercise in enumerate(lesson.exercises) if exercise.id == self.exercise_id]
        if not matches:
            raise OperationError(f"Exercise id '{self.exercise_id}' not found in the addressed lesson")
        if len(matches) != 1:
            raise OperationError(f"Exercise id '{self.exercise_id}' is ambiguous in the addressed lesson")
        exercise_index, exercise = matches[0]
        if not isinstance(exercise, PresentationExercise):
            raise OperationError("exercise target updates require a presentation exercise")

        additions = _normalized_ref_block(self.add_target_refs, "add_target_refs")
        removals = _normalized_ref_block(self.remove_target_refs, "remove_target_refs")
        conflicts = sorted(set(additions) & set(removals))
        if conflicts:
            raise OperationError(f"refs cannot be both added and removed: {', '.join(conflicts)}")
        if not additions and not removals:
            raise OperationError("at least one exercise target ref must be added or removed")
        existing = list(exercise.presentation_concepts)
        missing = [ref for ref in removals if ref not in existing]
        if missing:
            raise OperationError(f"remove_target_refs not targeted by exercise: {', '.join(missing)}")
        already_targeted = [ref for ref in additions if ref in existing]
        if already_targeted:
            raise OperationError(f"add_target_refs already targeted by exercise: {', '.join(already_targeted)}")

        lesson_targets = {concept.ref for concept in lesson.concepts}
        not_owned = [ref for ref in additions if ref not in lesson_targets]
        if not_owned:
            raise OperationError(f"exercise targets must be owned by the addressed lesson: {', '.join(not_owned)}")
        annotated_refs = annotation_refs_in_payload({"annotated_text": exercise.annotated_text})
        not_annotated = [ref for ref in additions if ref not in annotated_refs]
        if not_annotated:
            raise OperationError(f"exercise targets must be annotated in its learner text: {', '.join(not_annotated)}")

        updated_refs = [ref for ref in existing if ref not in set(removals)] + list(additions)
        if not updated_refs:
            raise OperationError("a presentation exercise must retain at least one target ref")
        updated_exercise = exercise.model_copy(update={"presentation_concepts": updated_refs}, deep=True)
        exercises = list(lesson.exercises)
        exercises[exercise_index] = updated_exercise
        updated_lesson = lesson.model_copy(update={"exercises": exercises}, deep=True)
        return repository, document, _replace_task_lesson(document, lesson_index, updated_lesson)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, _document, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class AddLessonExerciseOp(Operation):
    """Insert one typed exercise into an addressed lesson."""

    op: ClassVar[str] = "add_lesson_exercise"

    task_id: str
    lesson_type: str
    exercise: dict[str, Any]
    lesson_name: str = ""
    insert_after_exercise_id: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            "exercise": self.exercise,
            "insert_after_exercise_id": self.insert_after_exercise_id,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "AddLessonExerciseOp":
        exercise = args.get("exercise")
        if not isinstance(exercise, dict):
            raise OperationError("add_lesson_exercise requires an exercise mapping")
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lesson_type=str(args.get("lesson_type", "")).strip(),
            lesson_name=str(args.get("lesson_name", "")).strip(),
            exercise=dict(exercise),
            insert_after_exercise_id=str(args.get("insert_after_exercise_id", "")).strip(),
            level=str(args.get("level", "")).strip(),
        )

    @property
    def exercise_id(self) -> str:
        return str(self.exercise.get("id") or "").strip()

    def describe(self) -> str:
        return f"add_lesson_exercise: {self.exercise_id} → {self.task_id}#{self.lesson_type}"

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        if not self.task_id.strip() or not self.exercise_id:
            raise OperationError("add_lesson_exercise requires task_id and a stable exercise id")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        if _task_exercise_locations(document, self.exercise_id):
            raise OperationError(f"Exercise id '{self.exercise_id}' already exists in task '{self.task_id}'")
        lesson_index, lesson = _resolve_target_lesson(document, self.lesson_type, self.lesson_name)
        exercise = _parse_lesson_exercise(lesson, self.exercise)
        exercises = list(lesson.exercises)
        anchor = self.insert_after_exercise_id.strip()
        if anchor:
            locations = _task_exercise_locations(document, anchor)
            if len(locations) != 1:
                raise OperationError(f"insert_after_exercise_id '{anchor}' is missing or ambiguous within the task")
            anchor_lesson_index, anchor_exercise_index = locations[0]
            if anchor_lesson_index != lesson_index:
                raise OperationError("insert_after_exercise_id must identify an exercise in the addressed lesson")
            insertion_index = anchor_exercise_index + 1
        else:
            insertion_index = len(exercises)
        exercises.insert(insertion_index, exercise)
        updated_lesson = lesson.model_copy(update={"exercises": exercises}, deep=True)
        return repository, _replace_task_lesson(document, lesson_index, updated_lesson)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class ReplaceLessonExerciseOp(Operation):
    """Replace one task-local ID-addressed exercise without moving it."""

    op: ClassVar[str] = "replace_lesson_exercise"

    task_id: str
    lesson_type: str
    exercise_id: str
    exercise: dict[str, Any]
    lesson_name: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            "exercise_id": self.exercise_id,
            "exercise": self.exercise,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReplaceLessonExerciseOp":
        exercise = args.get("exercise")
        if not isinstance(exercise, dict):
            raise OperationError("replace_lesson_exercise requires an exercise mapping")
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lesson_type=str(args.get("lesson_type", "")).strip(),
            lesson_name=str(args.get("lesson_name", "")).strip(),
            exercise_id=str(args.get("exercise_id", "")).strip(),
            exercise=dict(exercise),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"replace_lesson_exercise: {self.task_id}/{self.exercise_id}"

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        if not self.task_id.strip() or not self.exercise_id:
            raise OperationError("replace_lesson_exercise requires task_id and exercise_id")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        locations = _task_exercise_locations(document, self.exercise_id)
        if len(locations) != 1:
            raise OperationError(f"Exercise id '{self.exercise_id}' is missing or ambiguous within task '{self.task_id}'")
        lesson_index, addressed_lesson = _resolve_target_lesson(document, self.lesson_type, self.lesson_name)
        exercise_lesson_index, exercise_index = locations[0]
        if exercise_lesson_index != lesson_index:
            raise OperationError(f"Exercise id '{self.exercise_id}' does not belong to the addressed lesson")
        payload = dict(self.exercise)
        replacement_id = str(payload.get("id") or self.exercise_id).strip()
        if replacement_id != self.exercise_id:
            raise OperationError("replacing an exercise cannot change its stable id")
        payload["id"] = self.exercise_id
        if "concept_occurrences" not in payload:
            payload["concept_occurrences"] = [item.model_dump(mode="json") for item in addressed_lesson.exercises[exercise_index].concept_occurrences]
        replacement = _parse_lesson_exercise(addressed_lesson, payload)
        exercises = list(addressed_lesson.exercises)
        exercises[exercise_index] = replacement
        updated_lesson = addressed_lesson.model_copy(update={"exercises": exercises}, deep=True)
        return repository, _replace_task_lesson(document, lesson_index, updated_lesson)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class ReorderLessonExerciseOp(Operation):
    """Move one task-local ID-addressed exercise within its lesson."""

    op: ClassVar[str] = "reorder_lesson_exercise"

    task_id: str
    lesson_type: str
    exercise_id: str
    lesson_name: str = ""
    before_exercise_id: str = ""
    after_exercise_id: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            "exercise_id": self.exercise_id,
            "before_exercise_id": self.before_exercise_id,
            "after_exercise_id": self.after_exercise_id,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReorderLessonExerciseOp":
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lesson_type=str(args.get("lesson_type", "")).strip(),
            lesson_name=str(args.get("lesson_name", "")).strip(),
            exercise_id=str(args.get("exercise_id", "")).strip(),
            before_exercise_id=str(args.get("before_exercise_id", "")).strip(),
            after_exercise_id=str(args.get("after_exercise_id", "")).strip(),
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"reorder_lesson_exercise: {self.task_id}/{self.exercise_id}"

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        if not self.task_id.strip() or not self.exercise_id:
            raise OperationError("reorder_lesson_exercise requires task_id and exercise_id")
        before_anchor = self.before_exercise_id.strip()
        after_anchor = self.after_exercise_id.strip()
        if bool(before_anchor) == bool(after_anchor):
            raise OperationError("reorder_lesson_exercise requires exactly one of before_exercise_id or after_exercise_id")
        anchor = before_anchor or after_anchor
        if anchor == self.exercise_id:
            raise OperationError("exercise_id and the reorder anchor must be different")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        locations = _task_exercise_locations(document, self.exercise_id)
        if len(locations) != 1:
            raise OperationError(f"Exercise id '{self.exercise_id}' is missing or ambiguous within task '{self.task_id}'")
        lesson_index, lesson = _resolve_target_lesson(document, self.lesson_type, self.lesson_name)
        exercise_lesson_index, exercise_index = locations[0]
        if exercise_lesson_index != lesson_index:
            raise OperationError(f"Exercise id '{self.exercise_id}' does not belong to the addressed lesson")
        anchor_locations = _task_exercise_locations(document, anchor)
        if len(anchor_locations) != 1:
            raise OperationError(f"Reorder anchor exercise id '{anchor}' is missing or ambiguous within the task")
        anchor_lesson_index, _anchor_index = anchor_locations[0]
        if anchor_lesson_index != lesson_index:
            raise OperationError("The reorder anchor must identify an exercise in the addressed lesson")
        exercises = list(lesson.exercises)
        exercise = exercises.pop(exercise_index)
        anchor_index = next(index for index, item in enumerate(exercises) if item.id == anchor)
        insertion_index = anchor_index if before_anchor else anchor_index + 1
        exercises.insert(insertion_index, exercise)
        updated_lesson = lesson.model_copy(update={"exercises": exercises}, deep=True)
        return repository, _replace_task_lesson(document, lesson_index, updated_lesson)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError, StopIteration) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class ReplaceTaskLessonsOp(Operation):
    """Replace one task's complete typed lesson sequence as one operation."""

    op: ClassVar[str] = "replace_task_lessons"

    task_id: str
    lessons: tuple[dict[str, Any], ...]
    level: str = ""
    # Destination slots whose identity was resolved against the pre-batch task.
    retained_indices: tuple[int, ...] = ()

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "lessons": list(self.lessons),
            **({"level": self.level} if self.level else {}),
            **({"retained_indices": list(self.retained_indices)} if self.retained_indices else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReplaceTaskLessonsOp":
        lessons = args.get("lessons")
        if not isinstance(lessons, list) or any(not isinstance(lesson, dict) for lesson in lessons):
            raise OperationError("replace_task_lessons requires a list of lesson mappings")
        retained = args.get("retained_indices", [])
        if (not isinstance(retained, list)
                or any(type(i) is not int or not 0 <= i < len(lessons) for i in retained)
                or len(set(retained)) != len(retained)):
            raise OperationError("retained_indices must be distinct lesson indices")
        return cls(
            task_id=str(args.get("task_id", "")).strip(),
            lessons=tuple(dict(lesson) for lesson in lessons),
            level=str(args.get("level", "")).strip(),
            retained_indices=tuple(retained),
        )

    def describe(self) -> str:
        return f"replace_task_lessons: {self.task_id} ({len(self.lessons)} lesson(s))"

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        if not self.task_id:
            raise OperationError("replace_task_lessons requires task_id")
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        payload = task_document_payload(document)
        # Earlier operations can edit or reorder the retained lessons. Read
        # their latest content using TaskDocument's unique (type, name) keys.
        current = {(item["type"], item.get("name")): item for item in payload["lessons"]}
        lessons = list(self.lessons)
        for index in self.retained_indices:
            original = self.lessons[index]
            identity = original.get("type"), original.get("name")
            if identity not in current:
                raise OperationError(f"Retained lesson {identity} was removed or renamed in this batch")
            lessons[index] = current[identity]
        payload["lessons"] = deepcopy(lessons)
        preserve_lesson_overrides(document, payload["lessons"])
        preserve_exercise_occurrences(document, payload["lessons"])
        return repository, TaskDocument.model_validate(payload)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class SaveMaterialPredictionsOp(Operation):
    """Batch prediction-only cache writes; corrections and review are untouched."""

    op: ClassVar[str] = "save_material_predictions"
    predictions: tuple[tuple[LinguisticAnalysis, str], ...]
    expected_content_hash: str

    def to_args(self):
        return {"predictions": [{"analysis": a.model_dump(mode="json"), "expected_revision": r}
                                for a, r in self.predictions], "expected_content_hash": self.expected_content_hash}

    @classmethod
    def from_args(cls, args):
        return cls(tuple((LinguisticAnalysis.model_validate(p["analysis"]), p["expected_revision"])
                         for p in args["predictions"]), args["expected_content_hash"])

    def describe(self):
        return f"save_material_predictions: {len(self.predictions)} text(s)"

    def validate(self, course):
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            return ["Course revision conflict; refresh before saving predictions"]
        if not self.predictions or len({a.text for a, _ in self.predictions}) != len(self.predictions):
            return ["Supply distinct, nonempty prediction texts"]
        store = AnalysisStore(course.course_dir)
        language = course.focus_view.context().language
        return [f"Prediction revision conflict: {a.text}" for a, revision in self.predictions
                if store.resolve(language, a.text).revision != revision]

    def apply(self, course):
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        store = AnalysisStore(course.course_dir)
        language = course.focus_view.context().language
        return store.save_predictions(language, (analysis for analysis, _ in self.predictions))


@dataclass(frozen=True)
class SetRefactorTextAnalysisOp(Operation):
    """Set addressed evidence after a text edit inside a pinned refactor batch.

    The batch preview token covers both source and saved analysis revisions.
    Keeping this operation after text edits allows scratch validation to inspect
    the complete proposed state without discarding the original prediction.
    """

    op: ClassVar[str] = "set_refactor_text_analysis"
    prediction: ClassVar[bool] = False
    address: TextLocation
    analysis: LinguisticAnalysis
    reason: str

    @property
    def task_id(self):
        return self.address.task_id

    def to_args(self):
        return {"address": self.address.model_dump(), "analysis": self.analysis.model_dump(mode="json"), "reason": self.reason}

    @classmethod
    def from_args(cls, args):
        return cls(TextLocation.model_validate(args["address"]), LinguisticAnalysis.model_validate(args["analysis"]), args["reason"])

    def describe(self):
        return f"set_refactor_text_analysis: {self.address.pack_id or self.address.task_id}/{self.address.exercise_id or self.address.lesson_type}"

    def _source_session(self, course):
        # Analysis edits do not change source. Share source-derived lookup data
        # across a batch, but resolve saved evidence afresh for every location.
        source = sha256()
        paths = {path for path in course.course_dir.rglob("*.yaml")
                 if path.relative_to(course.course_dir).parts[0] not in {"audits", "analysis", ".cache"}}
        paths.add(find_course_root(course.course_dir) / "course.yaml")
        for path in sorted(paths):
            if path.is_file():
                source.update(str(path).encode())
                source.update(b"\0")
                source.update(path.read_bytes())
                source.update(b"\0")
        key = (course.focus, source.hexdigest())
        cached = getattr(course, "_refactor_analysis_context", None)
        if cached is None or cached[0] != key:
            cached = (key, text_context_session(course, course.focus, include_preparation=False))
            course._refactor_analysis_context = cached
        return cached[1]

    def _correction(self, course, session=None):
        if not self.reason.strip():
            raise OperationError("An analysis correction requires a reason")
        if self.address.level != course.focus:
            raise OperationError("Text location level differs from the refactor level")
        try:
            session = session or self._source_session(course)
            material = text_context(course, self.address, _session=session)
        except (ValueError, KeyError, FileNotFoundError) as error:
            raise OperationError(str(error)) from error
        if material.text != self.analysis.text:
            raise OperationError("Analysis text differs from proposed text")
        return CorrectionRecord(
            address=self.address, language=session.context.language, analysis=self.analysis,
            reason=self.reason, baseline_revision=material.linguistic_analysis.analysis_revision,
        )

    def validate(self, course):
        try:
            self._correction(course)
        except OperationError as error:
            return [str(error)]
        return []

    def apply(self, course):
        return AnalysisStore(course.course_dir).save_correction(self._correction(course))


@dataclass(frozen=True)
class SetRefactorTextAnalysesOp(Operation):
    """Execute consecutive edits to distinct locations against one unchanged source.

    A second edit of the same location needs the first edit's saved revision.
    Source edits likewise end the run, so the next lookup sees the new text.
    """

    op: ClassVar[str] = "set_refactor_text_analyses"
    edits: tuple[SetRefactorTextAnalysisOp, ...]

    def __post_init__(self):
        if not self.edits or len({edit.address for edit in self.edits}) != len(self.edits):
            raise ValueError("An analysis run needs distinct text locations")

    @property
    def task_ids(self):
        return tuple(edit.task_id for edit in self.edits if edit.task_id)

    def to_args(self):
        return {"edits": [edit.to_args() for edit in self.edits]}

    @classmethod
    def from_args(cls, args):
        return cls(tuple(SetRefactorTextAnalysisOp.from_args(edit) for edit in args["edits"]))

    def describe(self):
        return "; ".join(edit.describe() for edit in self.edits)

    def _corrections(self, course) -> tuple[CorrectionRecord, ...]:
        session = self.edits[0]._source_session(course)
        return tuple(edit._correction(course, session) for edit in self.edits)

    def validate(self, course):
        try:
            self._corrections(course)
        except OperationError as error:
            return [str(error)]
        return []

    def apply(self, course):
        return AnalysisStore(course.course_dir).save_corrections(self._corrections(course))


def group_refactor_analyses(operations: list[Operation]) -> list[Operation]:
    """Group for execution only. Keep the original operations for preview tokens and reports."""
    grouped: list[Operation] = []
    pending: list[SetRefactorTextAnalysisOp] = []
    addresses: set[TextLocation] = set()

    def flush():
        if pending:
            grouped.append(pending[0] if len(pending) == 1 else SetRefactorTextAnalysesOp(tuple(pending)))
            pending.clear()
            addresses.clear()

    for operation in operations:
        if not isinstance(operation, SetRefactorTextAnalysisOp):
            flush()
            grouped.append(operation)
            continue
        if operation.address in addresses:
            flush()
        pending.append(operation)
        addresses.add(operation.address)
    flush()
    return grouped


@dataclass(frozen=True)
class SaveMaterialAnalysisOp(Operation):
    """Save facts or explicitly clear a correction with separate evidence CAS."""

    op: ClassVar[str] = "save_material_analysis"
    address: TextLocation
    analysis: LinguisticAnalysis | None
    expected_content_hash: str
    expected_analysis_revision: str
    prediction: bool = False
    reason: str = "Author/LLM fact correction"

    def to_args(self):
        return {
            "address": self.address.model_dump(),
            "analysis": self.analysis.model_dump(mode="json") if self.analysis is not None else None,
            "expected_content_hash": self.expected_content_hash,
            "expected_analysis_revision": self.expected_analysis_revision,
            "prediction": self.prediction,
            "reason": self.reason,
        }

    @classmethod
    def from_args(cls, args):
        return cls(
            **{
                **args,
                "address": TextLocation.model_validate(args["address"]),
                "analysis": LinguisticAnalysis.model_validate(args["analysis"]) if args["analysis"] is not None else None,
            }
        )

    def describe(self):
        return f"save_material_analysis: {self.address.pack_id or self.address.task_id}/{self.address.exercise_id}"

    def _context(self, course):
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            raise OperationError("Course revision conflict; refresh before saving facts")
        # Fact repair needs an exact source address and evidence CAS, not a
        # valid teaching schedule. It grants neither closure nor approval.
        material = text_context(course, self.address, _include_preparation=False)
        if material.linguistic_analysis.revision != self.expected_analysis_revision:
            raise OperationError("Analysis revision conflict; refresh before saving facts")
        if self.analysis is None and self.prediction:
            raise OperationError("Prediction refresh requires analysis; only corrections may be explicitly cleared")
        if self.analysis is not None and material.text != self.analysis.text:
            raise OperationError("Analysis text differs from material")
        if not self.prediction and not self.reason.strip():
            raise OperationError("A fact correction requires a reason")
        return material

    def validate(self, course):
        try:
            self._context(course)
        except (ValueError, KeyError, FileNotFoundError) as error:
            return [str(error)]
        return []

    def apply(self, course):
        self._context(course)
        store = AnalysisStore(course.course_dir)
        language = course.level(self.address.level).context().language
        if self.analysis is None:
            return store.clear_correction(self.address)
        if self.prediction:
            return store.save_prediction(language, self.analysis)
        return store.save_correction(
            CorrectionRecord(
                address=self.address,
                language=language,
                analysis=self.analysis,
                reason=self.reason,
                baseline_revision=self.expected_analysis_revision,
            )
        )


@dataclass(frozen=True)
class MigrateMaterialAnalysisOp(Operation):
    """Losslessly externalize old inline facts; never infer audit approval."""

    op: ClassVar[str] = "migrate_material_analysis"
    expected_content_hash: str

    def to_args(self):
        return {"expected_content_hash": self.expected_content_hash}

    @classmethod
    def from_args(cls, args):
        return cls(**args)

    def describe(self):
        return "migrate_material_analysis"

    def validate(self, course):
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            return ["Course revision conflict; refresh before migrating"]
        return []

    def apply(self, course):
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        store = AnalysisStore(course.course_dir)
        pending = []
        # Preflight all conflicts before writing anything. Conflicting legacy
        # predictions become material corrections instead of losing either row.
        predictions = {}
        for level, view in course.levels.items():
            for source in view.repository().load_level_tasks().tasks:
                lessons = task_document_payload(source.document)["lessons"]
                migrated = False
                for lesson in lessons:
                    for exercise in lesson.get("exercises", []):
                        if not exercise.get("analysis"):
                            continue
                        if not exercise.get("id"):
                            raise OperationError("Save stable exercise IDs before migrating analysis")
                        address = TextLocation(
                            level=level,
                            task_id=source.task_id,
                            lesson_type=lesson["type"],
                            lesson_name=lesson.get("name", ""),
                            exercise_id=exercise["id"],
                        )
                        analysis = LinguisticAnalysis.model_validate(exercise.pop("analysis"))
                        current = store.resolve(view.language, analysis.text, address)
                        if current.source == "correction" and current.analysis != analysis:
                            raise OperationError(
                                "Existing correction conflicts with inline analysis; resolve explicitly"
                            )
                        key = (view.language, analysis.text)
                        raw = analysis.provenance.startswith("spacy:") and current.source != "correction"
                        baseline = predictions.get(key, current.analysis if current.source == "prediction" else None)
                        if baseline is not None and baseline != analysis:
                            raw = False
                        if raw:
                            predictions[key] = analysis
                        pending.append(
                            (address, view.language, analysis, raw, exercise.get("annotated_text"), current.revision)
                        )
                        migrated = True
                if migrated:
                    pending.append(ReplaceTaskLessonsOp(source.task_id, tuple(lessons), level=level))
        changed = []
        for row in pending:
            if isinstance(row, Operation):
                # Explicit null prevents the legacy preservation shim from
                # copying analysis back into the authored task.
                lessons = deepcopy(list(row.lessons))
                for lesson in lessons:
                    for exercise in lesson.get("exercises", []):
                        exercise["analysis"] = None
                changed.extend(ReplaceTaskLessonsOp(row.task_id, tuple(lessons), level=row.level).apply(course))
                continue
            address, language, analysis, raw, annotation, revision = row
            if raw:
                changed.extend(store.save_prediction(language, analysis))
            else:
                changed.extend(
                    store.save_correction(
                        CorrectionRecord(
                            address=address,
                            language=language,
                            analysis=analysis,
                            reason="Lossless migration of inline facts; provenance is not audit approval",
                            baseline_revision=revision,
                        )
                    )
                )
            if annotation:
                effective = store.resolve(language, analysis.text, address)
                changed.extend(
                    store.save_selection(
                        SelectionRecord(
                            address=address,
                            text=analysis.text,
                            annotated_text=annotation,
                            method="legacy",
                            analysis_revision=effective.revision,
                        )
                    )
                )
        return list(dict.fromkeys(changed))


@dataclass(frozen=True)
class ChooseMaterialDerivationOp(Operation):
    """Select a derivation. Selection is independent from semantic audit."""

    op: ClassVar[str] = "choose_material_derivation"
    task_id: str
    lesson_type: str
    exercise_id: str
    annotated_text: str | None
    expected_content_hash: str
    analysis: LinguisticAnalysis | None = None
    lesson_name: str = ""
    level: str = ""
    expected_analysis_revision: str | None = None
    candidate_id: str | None = None
    automatic: bool = False
    address: TextLocation | None = None

    def to_args(self):
        return {
            "task_id": self.task_id,
            "lesson_type": self.lesson_type,
            "exercise_id": self.exercise_id,
            "annotated_text": self.annotated_text,
            "expected_content_hash": self.expected_content_hash,
            "analysis": self.analysis.model_dump(mode="json") if self.analysis else None,
            "lesson_name": self.lesson_name,
            "level": self.level,
            "expected_analysis_revision": self.expected_analysis_revision,
            "candidate_id": self.candidate_id,
            "automatic": self.automatic,
            "address": self.address.model_dump(exclude_none=True) if self.address else None,
        }

    @classmethod
    def from_args(cls, args):
        return cls(
            **{
                **args,
                "analysis": LinguisticAnalysis.model_validate(args["analysis"]) if args.get("analysis") else None,
                "address": TextLocation.model_validate(args["address"]) if args.get("address") else None,
            }
        )

    def describe(self):
        return f"choose_material_derivation: {self.task_id}/{self.exercise_id}"

    @build_session
    def _replacement(self, course):
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            raise OperationError("Course revision conflict; refresh candidates before saving")
        level = self.level or course.focus
        address = self.address or TextLocation(
            level=level,
            task_id=self.task_id,
            lesson_type=self.lesson_type,
            lesson_name=self.lesson_name,
            exercise_id=self.exercise_id,
        )
        if (address.level, address.task_id, address.lesson_type) != (level, self.task_id, self.lesson_type):
            raise OperationError("Material address differs from operation scope")
        material = text_context(course, address)
        if self.expected_analysis_revision != material.linguistic_analysis.revision and (
            self.expected_analysis_revision is not None or material.linguistic_analysis.source not in {"legacy", "unavailable"}
        ):
            raise OperationError("Analysis revision conflict; refresh candidates before saving")
        if material.linguistic_analysis.source == "stale" and self.analysis is None:
            raise OperationError("Stale fact correction must be replaced explicitly")
        context = course.level(level).context()
        inventory = context.target_inventory
        effective = self.analysis or material.linguistic_analysis.analysis
        annotation = self.annotated_text
        if self.candidate_id or self.automatic:
            proposals = propose_annotations(
                inventory,
                material.text,
                level=level, validation_closure=context.validation_closure,
                analysis=effective,
                prepared=material.available_concept_refs | material.presentation_target_refs,
                required=material.presentation_target_refs,
                previously_taught=material.available_concept_refs,
                concept_occurrences=material.occurrences,
            )
            if self.automatic and proposals.state != "unique":
                raise OperationError("Automatic selection requires a single nontruncated valid match")
            matches = [
                c
                for c in proposals.candidates
                if (annotation is None or annotation == c.annotated_text or annotation in c.equivalent_annotations)
                and (not self.candidate_id or c.candidate_id == self.candidate_id)
                and (not self.automatic or not c.issues)
            ]
            if len(matches) != 1:
                raise OperationError("Candidate is no longer available; refresh or submit an explicit override")
            annotation = annotation or matches[0].annotated_text
        if annotation is None:
            raise OperationError("Supply an annotation, a candidate ID, or automatic selection")
        resolved = resolve_task_material_text_fields(None, annotation, context="chosen annotation")
        if resolved.plain_text != material.text:
            raise OperationError("Chosen annotation must preserve the exercise text")
        result = validate_annotation(
            inventory,
            annotation,
            level=level, validation_closure=context.validation_closure,
            analysis=effective,
            prepared=material.available_concept_refs | material.presentation_target_refs,
            required=material.presentation_target_refs,
            previously_taught=material.available_concept_refs,
            concept_occurrences=material.occurrences,
        )
        if result.issues:
            raise OperationError("; ".join(f"{e.code}: {e.message}" for e in result.issues))
        material.content[address.field] = annotation
        # All newly saved facts go to the sidecar, including migrated legacy.
        if address.exercise_id:
            material.content["analysis"] = None
        return ReplaceTaskLessonsOp(self.task_id, tuple(material.lessons), level=level), material

    def validate(self, course):
        try:
            self._replacement(course)
        except (ValueError, KeyError, FileNotFoundError) as error:
            return [str(error)]
        return []

    def apply(self, course):
        replacement, material = self._replacement(course)
        store = AnalysisStore(course.course_dir)
        language = course.level(material.address.level).context().language
        changed = []
        if self.analysis or material.linguistic_analysis.source == "legacy":
            analysis = self.analysis or material.linguistic_analysis.analysis
            changed.extend(
                store.save_correction(
                    CorrectionRecord(
                        address=material.address,
                        language=language,
                        analysis=analysis,
                        reason="Author/LLM supplied facts" if self.analysis else "Preserved legacy facts",
                        baseline_revision=material.linguistic_analysis.revision,
                    )
                )
            )
        changed.extend(replacement.apply(course))
        current = text_context(course, material.address, _include_preparation=False)
        facts = current.facts
        changed.extend(
            store.save_selection(
                SelectionRecord(
                    address=material.address,
                    text=material.text,
                    annotated_text=current.exercise[material.address.field],
                    method="automatic" if self.automatic else "candidate" if self.candidate_id else "override",
                    candidate_id=self.candidate_id or (
                        sha256(current.exercise[material.address.field].encode()).hexdigest()[:24] if self.automatic else None
                    ),
                    analysis_revision=facts.revision,
                )
            )
        )
        return changed


@dataclass(frozen=True)
class SetExerciseOccurrencesOp(Operation):
    """Set exact occurrence membership while preserving the complete exercise."""

    op: ClassVar[str] = "set_exercise_occurrences"
    task_id: str
    lesson_type: str
    exercise_id: str
    concept_occurrences: tuple[ConceptOccurrence, ...]
    lesson_name: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "lesson_type": self.lesson_type, "exercise_id": self.exercise_id,
                "lesson_name": self.lesson_name, "level": self.level,
                "concept_occurrences": [item.model_dump(mode="json") for item in self.concept_occurrences]}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetExerciseOccurrencesOp":
        return cls(task_id=args["task_id"], lesson_type=args["lesson_type"], exercise_id=args["exercise_id"],
                   concept_occurrences=tuple(ConceptOccurrence.model_validate(item) for item in args["concept_occurrences"]),
                   lesson_name=args.get("lesson_name", ""), level=args.get("level", ""))

    def describe(self) -> str:
        return f"set_exercise_occurrences: {self.task_id}/{self.exercise_id}"

    def _replacement(self, course: "CourseWorkspace") -> ReplaceLessonExerciseOp:
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        locations = _task_exercise_locations(document, self.exercise_id)
        if len(locations) != 1:
            raise OperationError("Exercise ID is missing or ambiguous")
        lesson_index, exercise_index = locations[0]
        payload = task_document_payload(document)["lessons"][lesson_index]["exercises"][exercise_index]
        payload["concept_occurrences"] = [item.model_dump(mode="json") for item in self.concept_occurrences]
        return ReplaceLessonExerciseOp(task_id=self.task_id, lesson_type=self.lesson_type,
                                       lesson_name=self.lesson_name, exercise_id=self.exercise_id, exercise=payload, level=self.level)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            return self._replacement(course).validate(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        return self._replacement(course).apply(course)


@dataclass(frozen=True)
class SetTurnOccurrencesOp(Operation):
    """Set Perform membership with guards against changed or reordered turns."""

    op: ClassVar[str] = "set_turn_occurrences"
    task_id: str
    turn_index: int
    field: str
    expected_text: str
    concept_occurrences: tuple[ConceptOccurrence, ...]
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "turn_index": self.turn_index, "field": self.field,
                "expected_text": self.expected_text, "level": self.level,
                "concept_occurrences": [item.model_dump(mode="json") for item in self.concept_occurrences]}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetTurnOccurrencesOp":
        return cls(task_id=args["task_id"], turn_index=args["turn_index"], field=args["field"],
                   expected_text=args["expected_text"], level=args.get("level", ""),
                   concept_occurrences=tuple(ConceptOccurrence.model_validate(item) for item in args["concept_occurrences"]))

    def describe(self) -> str:
        return f"set_turn_occurrences: {self.task_id}/turn[{self.turn_index}].{self.field}"

    def _replacement(self, course: "CourseWorkspace") -> ReplaceTaskLessonsOp:
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        lessons = task_document_payload(document)["lessons"]
        performs = [lesson for lesson in lessons if lesson["type"] == "perform"]
        if len(performs) != 1:
            raise OperationError("Expected exactly one Perform lesson")
        turns = performs[0]["scenario"]["turns"]
        if self.turn_index < 0 or self.turn_index >= len(turns):
            raise OperationError("Perform turn index is out of range")
        turn = turns[self.turn_index]
        expected_field = "expect" if turn["role"].strip().lower() == "learner" else "text"
        if self.field != expected_field:
            raise OperationError(f"Turn role requires field '{expected_field}'")
        annotation_field = "expect_annotated_text" if self.field == "expect" else "annotated_text"
        resolved = resolve_task_material_text_fields(text_value=turn.get(self.field), annotated_text_value=turn.get(annotation_field), context=self.describe())
        if not resolved.ok:
            raise OperationError("Perform turn has inconsistent text and annotation")
        if not self.expected_text or resolved.plain_text != self.expected_text:
            raise OperationError("Perform turn text changed; refresh its index and expected_text")
        turn["concept_occurrences"] = [item.model_dump(mode="json") for item in self.concept_occurrences]
        return ReplaceTaskLessonsOp(task_id=self.task_id, lessons=tuple(lessons), level=self.level)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            return self._replacement(course).validate(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        return self._replacement(course).apply(course)


@dataclass(frozen=True)
class ReplaceMediaLessonOp(Operation):
    """Replace a media lesson, or explicitly insert one during a refactor."""

    op: ClassVar[str] = "replace_media_lesson"
    task_id: str
    lesson_index: int
    lesson: dict[str, Any]
    level: str = ""
    insert: bool = False

    def to_args(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "lesson_index": self.lesson_index, "lesson": self.lesson,
                **({"level": self.level} if self.level else {}), **({"insert": True} if self.insert else {})}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReplaceMediaLessonOp":
        if not isinstance(args.get("lesson"), dict) or type(args.get("lesson_index")) is not int:
            raise OperationError("replace_media_lesson requires a lesson mapping and integer lesson_index")
        if "insert" in args and type(args["insert"]) is not bool:
            raise OperationError("replace_media_lesson insert must be a boolean")
        return cls(task_id=str(args.get("task_id", "")).strip(), lesson_index=args["lesson_index"],
                   lesson=dict(args["lesson"]), level=str(args.get("level", "")).strip(), insert=bool(args.get("insert", False)))

    def describe(self) -> str:
        action = "insert_media_lesson" if self.insert else self.op
        return f"{action}: {self.task_id} lesson {self.lesson_index}"

    def _updated(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        repository = LevelRepository(_resolve_level(course, self.level))
        document = repository.load_task_file_document(self.task_id)
        if not 0 <= self.lesson_index <= len(document.lessons) or (not self.insert and self.lesson_index == len(document.lessons)):
            raise OperationError("Media lesson index is missing")
        if self.lesson.get("type") not in {"listening", "video", "reading", "writing"}:
            raise OperationError("Only Listening, Video, Reading or Writing lessons can be inserted or replaced")
        if not self.insert and document.lessons[self.lesson_index].type != self.lesson.get("type"):
            raise OperationError("Media replacement must match the existing lesson type")
        payload = task_document_payload(document)
        if self.insert:
            payload["lessons"].insert(self.lesson_index, dict(self.lesson))
        else:
            payload["lessons"][self.lesson_index] = dict(self.lesson)
        preserve_lesson_overrides(document, payload["lessons"])
        preserve_exercise_occurrences(document, payload["lessons"])
        return repository, TaskDocument.model_validate(payload)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            self._updated(course)
        except (FileNotFoundError, ValueError, OperationError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, updated = self._updated(course)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class CreateTaskOp(Operation):
    """Create a new task file and append it to the level order."""

    op: ClassVar[str] = "create_task"

    task_id: str
    outcome: str
    level_outcome_refs: tuple[str, ...] = ()
    register: TaskRegister = "neutral"
    lessons: tuple[dict[str, Any], ...] = ()
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "outcome": self.outcome,
            "level_outcome_refs": list(self.level_outcome_refs),
        }
        if self.register != "neutral":
            payload["register"] = self.register
        payload["lessons"] = list(self.lessons)
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "CreateTaskOp":
        task_id = args.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("create_task requires 'task_id'")
        if not isinstance(args.get("outcome"), str) or not str(args.get("outcome")).strip():
            raise OperationError("create_task requires 'outcome'")
        raw_lessons = args.get("lessons") or []
        if not isinstance(raw_lessons, list):
            raise OperationError("create_task 'lessons' must be a list")
        raw_register = str(args.get("register") or "neutral").strip().lower()
        if raw_register not in {"informal", "neutral", "formal"}:
            raise OperationError("create_task 'register' must be one of: informal, neutral, formal")
        return cls(
            task_id=task_id.strip(),
            outcome=str(args.get("outcome", "")).strip(),
            level_outcome_refs=tuple(_strings_from_args(args.get("level_outcome_refs", []), "level_outcome_refs")),
            register=cast(TaskRegister, raw_register),
            lessons=tuple(raw_lessons),
            level=str(args.get("level", "")),
        )

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        lesson_suffix = f" with {len(self.lessons)} lesson(s)" if self.lessons else ""
        return f"create_task{suffix}: '{self.task_id}'{lesson_suffix}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=False)
        if self.task_id in order.tasks:
            return [f"BackgroundJob '{self.task_id}' already exists in {level_dir.name}/tasks.yaml"]
        if repository.task_file_path(self.task_id).exists():
            return [f"BackgroundJob file already exists: {repository.task_file_path(self.task_id)}"]
        known_outcomes = {outcome["id"] for outcome in repository.load_exit_criteria().get("outcomes", [])}
        missing_outcomes = sorted(set(self.level_outcome_refs) - known_outcomes)
        if missing_outcomes:
            return [f"Unknown Level Outcome ref(s): {', '.join(missing_outcomes)}"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=False)
        document = TaskDocument.model_validate(
            {
                "task": self.task_id,
                "outcome": self.outcome,
                "level_outcome_refs": list(self.level_outcome_refs),
                "register": self.register,
                "lessons": list(self.lessons),
            }
        )
        task_path = repository.save_task_file_document(document)
        repository.save_task_order([*order.tasks, self.task_id])
        return [repository.tasks_path, task_path]


@dataclass(frozen=True)
class RenameTaskOp(Operation):
    """Rename a task id in ``tasks.yaml`` and its backing task file."""

    op: ClassVar[str] = "rename_task"

    old_task_id: str
    new_task_id: str
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"old_task_id": self.old_task_id, "new_task_id": self.new_task_id}
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "RenameTaskOp":
        old_task_id = args.get("old_task_id")
        new_task_id = args.get("new_task_id")
        if not isinstance(old_task_id, str) or not old_task_id.strip():
            raise OperationError("rename_task requires 'old_task_id'")
        if not isinstance(new_task_id, str) or not new_task_id.strip():
            raise OperationError("rename_task requires 'new_task_id'")
        return cls(
            old_task_id=old_task_id.strip(),
            new_task_id=new_task_id.strip(),
            level=str(args.get("level", "")),
        )

    @property
    def task_id(self) -> str:
        return self.new_task_id

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"rename_task{suffix}: '{self.old_task_id}' → '{self.new_task_id}'"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=False)
        old_path = repository.task_file_path(self.old_task_id)
        new_path = repository.task_file_path(self.new_task_id)
        errors: list[str] = []
        if self.old_task_id == self.new_task_id:
            errors.append("rename_task requires distinct old and new task ids")
        if self.old_task_id not in order.tasks:
            errors.append(f"BackgroundJob '{self.old_task_id}' not found in {level_dir.name}/tasks.yaml")
        if self.new_task_id in order.tasks:
            errors.append(f"BackgroundJob '{self.new_task_id}' already exists in {level_dir.name}/tasks.yaml")
        if not old_path.is_file():
            errors.append(f"BackgroundJob file not found: {old_path}")
        if new_path != old_path and new_path.exists():
            errors.append(f"BackgroundJob file already exists: {new_path}")
        return errors

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=True)
        task = repository.load_task_file_document(self.old_task_id)
        updated = task.model_copy(update={"task": self.new_task_id}, deep=True)
        new_path = repository.save_task_file_document(updated)
        old_path = repository.task_file_path(self.old_task_id)
        touched = [repository.tasks_path, new_path]
        if old_path != new_path:
            deleted = repository.delete_task_file(self.old_task_id)
            if deleted is not None:
                touched.append(deleted)
        repository.save_task_order([self.new_task_id if task_id == self.old_task_id else task_id for task_id in order.tasks])
        touched.extend(
            _reconcile_level_vocab_pack_anchors(
                course,
                level_dir,
                repository,
                renamed_from_to=(self.old_task_id, self.new_task_id),
            )
        )
        return touched


@dataclass(frozen=True)
class SetTaskOutcomeOp(Operation):
    """Replace a task's ``outcome`` string in place.

    Used to fix vague, generic, or mismatched outcomes flagged by
    the task and level semantic checks. Other task fields are untouched.
    """

    op: ClassVar[str] = "set_task_outcome"

    task_id: str
    outcome: str
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"task_id": self.task_id, "outcome": self.outcome}
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetTaskOutcomeOp":
        task_id = args.get("task_id")
        outcome = args.get("outcome")
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("set_task_outcome requires 'task_id'")
        if not isinstance(outcome, str) or not outcome.strip():
            raise OperationError("set_task_outcome requires non-empty 'outcome'")
        return cls(task_id=task_id.strip(), outcome=outcome.strip(), level=str(args.get("level", "")))

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"set_task_outcome{suffix}: '{self.task_id}' → {self.outcome[:60]!r}"

    def _resolve(self, level_dir: Path):
        repository = LevelRepository(level_dir)
        try:
            task = repository.load_task_file_document(self.task_id)
        except FileNotFoundError:
            task = None
        return repository, task

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            _, task = self._resolve(_resolve_level(course, self.level))
        except ValueError as error:
            return [str(error)]
        if task is None:
            return [f"BackgroundJob '{self.task_id}' not found"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        repository, task = self._resolve(_resolve_level(course, self.level))
        if task is None:
            raise OperationError(f"BackgroundJob '{self.task_id}' not found")
        updated = task.model_copy(update={"outcome": self.outcome}, deep=True)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class SetConceptDoseOverrideOp(Operation):
    """Set or clear reasoned target-count bounds on one task or instructional lesson."""

    op: ClassVar[str] = "set_concept_dose_override"

    task_id: str
    override: ConceptDoseOverride | None
    lesson_type: str = "task"
    lesson_name: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "override": self.override.model_dump() if self.override is not None else None,
            "lesson_type": self.lesson_type,
            "lesson_name": self.lesson_name,
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetConceptDoseOverrideOp":
        task_id = args.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("set_concept_dose_override requires 'task_id'")
        override = args.get("override")
        return cls(
            task_id=task_id.strip(),
            override=ConceptDoseOverride.model_validate(override) if override is not None else None,
            lesson_type=str(args.get("lesson_type", "task")),
            lesson_name=str(args.get("lesson_name", "")),
            level=str(args.get("level", "")),
        )

    def describe(self) -> str:
        return f"set_concept_dose_override: '{self.task_id}#{self.lesson_type}'"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            if self.override is not None:
                ConceptDoseOverride.model_validate(self.override.model_dump())
            task = LevelRepository(_resolve_level(course, self.level)).load_task_file_document(self.task_id)
            if self.lesson_type == "task":
                if self.lesson_name:
                    raise OperationError("task addresses cannot include a lesson name")
            else:
                _resolve_target_lesson(task, self.lesson_type, self.lesson_name)
        except (ValueError, FileNotFoundError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        repository = LevelRepository(_resolve_level(course, self.level))
        task = repository.load_task_file_document(self.task_id)
        if self.lesson_type == "task":
            updated = task.model_copy(update={"concept_dose_override": self.override}, deep=True)
        else:
            index, lesson = _resolve_target_lesson(task, self.lesson_type, self.lesson_name)
            updated = _replace_task_lesson(task, index, lesson.model_copy(update={"concept_dose_override": self.override}, deep=True))
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class SetTaskRegisterOp(Operation):
    """Update only task register metadata, preserving every lesson field."""

    op: ClassVar[str] = "set_task_register"

    task_id: str
    register: TaskRegister
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "register": self.register, **({"level": self.level} if self.level else {})}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetTaskRegisterOp":
        task_id = args.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("set_task_register requires 'task_id'")
        try:
            register = TypeAdapter(TaskRegister).validate_python(args.get("register"))
        except ValueError as error:
            raise OperationError(str(error)) from error
        return cls(task_id=task_id.strip(), register=register, level=str(args.get("level", "")))

    def describe(self) -> str:
        return f"set_task_register: '{self.task_id}' → {self.register}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            TypeAdapter(TaskRegister).validate_python(self.register)
            LevelRepository(_resolve_level(course, self.level)).load_task_file_document(self.task_id)
        except (ValueError, FileNotFoundError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        register = TypeAdapter(TaskRegister).validate_python(self.register)
        repository = LevelRepository(_resolve_level(course, self.level))
        task = repository.load_task_file_document(self.task_id)
        updated = task.model_copy(update={"register_": register}, deep=True)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class SetLevelOutcomesOp(Operation):
    """Replace one level's typed Outcomes while preserving other criteria."""

    op: ClassVar[str] = "set_level_outcomes"

    outcomes: tuple[LevelOutcome, ...]
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "outcomes": [outcome.model_dump(mode="python") for outcome in self.outcomes],
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetLevelOutcomesOp":
        raw_outcomes = args.get("outcomes")
        if not isinstance(raw_outcomes, list) or not raw_outcomes:
            raise OperationError("set_level_outcomes requires a non-empty outcomes list")
        try:
            outcomes = tuple(LevelOutcome.model_validate(outcome) for outcome in raw_outcomes)
        except (TypeError, ValueError) as error:
            raise OperationError(str(error)) from error
        return cls(outcomes=outcomes, level=str(args.get("level", "")).strip())

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"set_level_outcomes{suffix}: {len(self.outcomes)} outcome(s)"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if not self.outcomes:
            return ["set_level_outcomes requires at least one Level Outcome"]
        ids = [outcome.id for outcome in self.outcomes]
        if len(ids) != len(set(ids)):
            return ["Level Outcome ids must be unique"]
        try:
            repository = LevelRepository(_resolve_level(course, self.level))
            task_refs = {ref for source in repository.load_level_tasks(required=False).tasks for ref in source.document.level_outcome_refs}
        except (FileNotFoundError, ValueError) as error:
            return [str(error)]
        missing = sorted(task_refs - set(ids))
        return [f"Existing task references would become invalid: {', '.join(missing)}"] if missing else []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        repository = LevelRepository(_resolve_level(course, self.level))
        return [repository.save_level_outcomes(self.outcomes)]


@dataclass(frozen=True)
class UpdateLevelCriteriaOp(Operation):
    """Merge supplied common criteria fields without replacing other level data."""

    op: ClassVar[str] = "update_level_criteria"

    criteria: LevelCriteriaPatch
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "criteria": self.criteria.model_dump(mode="python", exclude_unset=True, by_alias=True),
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "UpdateLevelCriteriaOp":
        try:
            criteria = LevelCriteriaPatch.model_validate(args.get("criteria"))
        except (TypeError, ValueError) as error:
            raise OperationError(str(error)) from error
        return cls(criteria=criteria, level=str(args.get("level", "")).strip())

    def describe(self) -> str:
        return f"update_level_criteria @{self.level}: {', '.join(sorted(self.criteria.model_fields_set))}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if not self.criteria.model_fields_set:
            return ["update_level_criteria requires at least one field"]
        if "outcomes" in self.criteria.model_fields_set:
            return SetLevelOutcomesOp(tuple(self.criteria.outcomes), self.level).validate(course)
        try:
            LevelRepository(_resolve_level(course, self.level)).load_exit_criteria()
        except (FileNotFoundError, ValueError) as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        repository = LevelRepository(_resolve_level(course, self.level))
        return [repository.update_level_criteria(self.criteria)]


@dataclass(frozen=True)
class SetTaskLevelOutcomesOp(Operation):
    """Replace one task's references to Outcomes defined by its level."""

    op: ClassVar[str] = "set_task_level_outcomes"

    task_id: str
    level_outcome_refs: tuple[str, ...]
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "level_outcome_refs": list(self.level_outcome_refs),
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetTaskLevelOutcomesOp":
        task_id = str(args.get("task_id", "")).strip()
        if not task_id:
            raise OperationError("set_task_level_outcomes requires task_id")
        refs = _strings_from_args(args.get("level_outcome_refs", []), "level_outcome_refs")
        return cls(task_id=task_id, level_outcome_refs=refs, level=str(args.get("level", "")).strip())

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"set_task_level_outcomes{suffix}: '{self.task_id}' → {len(self.level_outcome_refs)} outcome(s)"

    def _resolve(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        repository = LevelRepository(_resolve_level(course, self.level))
        return repository, repository.load_task_file_document(self.task_id)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if len(self.level_outcome_refs) != len(set(self.level_outcome_refs)):
            return ["level_outcome_refs must not contain duplicates"]
        try:
            repository, _task = self._resolve(course)
            criteria = repository.load_exit_criteria()
        except (FileNotFoundError, ValueError) as error:
            return [str(error)]
        known = {outcome["id"] for outcome in criteria.get("outcomes", [])}
        missing = sorted(set(self.level_outcome_refs) - known)
        return [f"Unknown Level Outcome ref(s): {', '.join(missing)}"] if missing else []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        repository, task = self._resolve(course)
        updated = task.model_copy(update={"level_outcome_refs": list(self.level_outcome_refs)}, deep=True)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class SetIntegrativeLessonModalitiesOp(Operation):
    """Replace the valid modality realizations of Perform or Role Play."""

    op: ClassVar[str] = "set_integrative_lesson_modalities"

    task_id: str
    modalities: tuple[IntegrativeLessonModality, ...]
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "modalities": list(self.modalities),
            **({"level": self.level} if self.level else {}),
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "SetIntegrativeLessonModalitiesOp":
        task_id = str(args.get("task_id", "")).strip()
        if not task_id:
            raise OperationError("set_integrative_lesson_modalities requires task_id")
        try:
            modalities = tuple(_INTEGRATIVE_MODALITY_ADAPTER.validate_python(args.get("modalities")))
        except (TypeError, ValueError) as error:
            raise OperationError(str(error)) from error
        return cls(task_id=task_id, modalities=modalities, level=str(args.get("level", "")).strip())

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"set_integrative_lesson_modalities{suffix}: '{self.task_id}' → {', '.join(self.modalities)}"

    def _resolve(self, course: "CourseWorkspace") -> tuple[LevelRepository, TaskDocument]:
        repository = LevelRepository(_resolve_level(course, self.level))
        return repository, repository.load_task_file_document(self.task_id)

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if not self.modalities:
            return ["set_integrative_lesson_modalities requires at least one modality"]
        if len(self.modalities) != len(set(self.modalities)):
            return ["modalities must not contain duplicates"]
        try:
            _INTEGRATIVE_MODALITY_ADAPTER.validate_python(list(self.modalities))
        except ValueError as error:
            return [str(error)]
        try:
            _repository, task = self._resolve(course)
        except (FileNotFoundError, ValueError) as error:
            return [str(error)]
        if task.practice_lesson is None:
            return [f"BackgroundJob '{self.task_id}' has no Perform or Role Play lesson"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        repository, task = self._resolve(course)
        lessons = [
            lesson.model_copy(update={"modalities": list(self.modalities)}, deep=True)
            if lesson.type in {"perform", "role_play"}
            else lesson
            for lesson in task.lessons
        ]
        updated = task.model_copy(update={"lessons": lessons}, deep=True)
        return [repository.save_task_file_document(updated)]


@dataclass(frozen=True)
class DeleteTaskOp(Operation):
    """Remove a task from the level's ``tasks.yaml`` entirely.

    Used to resolve duplication findings (after links have been moved
    to the surviving sibling) or to drop tasks that no longer fit. The
    task must currently exist; this op never silently no-ops.
    """

    op: ClassVar[str] = "delete_task"

    task_id: str
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"task_id": self.task_id}
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "DeleteTaskOp":
        task_id = args.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("delete_task requires 'task_id'")
        return cls(task_id=task_id.strip(), level=str(args.get("level", "")))

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        return f"delete_task{suffix}: '{self.task_id}'"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=False)
        if self.task_id not in order.tasks:
            return [f"BackgroundJob '{self.task_id}' not found in {level_dir.name}/tasks.yaml"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=True)
        repository.save_task_order([task_id for task_id in order.tasks if task_id != self.task_id])
        deleted = repository.delete_task_file(self.task_id)
        reconciled = _reconcile_level_vocab_pack_anchors(course, level_dir, repository)
        return [repository.tasks_path, *([deleted] if deleted is not None else []), *reconciled]


@dataclass(frozen=True)
class MoveTaskOp(Operation):
    """Reorder a task within its level's ``tasks.yaml``.

    Exactly one of ``before`` or ``after`` must be set, naming a sibling
    task id. The moved task ends up immediately before or immediately
    after that anchor. Used to resolve intra-level ``arc`` findings.
    """

    op: ClassVar[str] = "move_task"

    task_id: str
    before: str = ""
    after: str = ""
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"task_id": self.task_id}
        if self.before:
            payload["before"] = self.before
        if self.after:
            payload["after"] = self.after
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "MoveTaskOp":
        task_id = args.get("task_id")
        before = str(args.get("before", "") or "").strip()
        after = str(args.get("after", "") or "").strip()
        if not isinstance(task_id, str) or not task_id.strip():
            raise OperationError("move_task requires 'task_id'")
        if bool(before) == bool(after):
            raise OperationError("move_task requires exactly one of 'before' or 'after'")
        return cls(
            task_id=task_id.strip(),
            before=before,
            after=after,
            level=str(args.get("level", "")),
        )

    def describe(self) -> str:
        suffix = f" @{self.level}" if self.level else ""
        anchor = f"before {self.before}" if self.before else f"after {self.after}"
        return f"move_task{suffix}: '{self.task_id}' {anchor}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=False)
        ids = list(order.tasks)
        anchor = self.before or self.after
        errors: list[str] = []
        if self.task_id not in ids:
            errors.append(f"BackgroundJob '{self.task_id}' not found in {level_dir.name}/tasks.yaml")
        if anchor not in ids:
            errors.append(f"Anchor task '{anchor}' not found in {level_dir.name}/tasks.yaml")
        if self.task_id == anchor:
            errors.append("move_task anchor must be a different task")
        return errors

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        messages = self.validate(course)
        if messages:
            raise OperationError("; ".join(messages))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        order = repository.load_task_order(required=True)
        moving = self.task_id
        remaining = [task_id for task_id in order.tasks if task_id != self.task_id]
        anchor_id = self.before or self.after
        anchor_index = remaining.index(anchor_id)
        insert_at = anchor_index if self.before else anchor_index + 1
        remaining.insert(insert_at, moving)
        repository.save_task_order(remaining)
        reconciled = _reconcile_level_vocab_pack_anchors(course, level_dir, repository)
        return [repository.tasks_path, *reconciled]


@dataclass(frozen=True)
class ApplyAnnotationMatchExclusionOp(Operation):
    """Reject one surface occurrence/candidate pair without granting any coverage."""

    op: ClassVar[str] = "apply_annotation_match_exclusion"
    match_id: str
    expected_revision: str
    reason: ExclusionReason
    note: str
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "expected_revision": self.expected_revision,
            "reason": self.reason,
            "note": self.note,
            "level": self.level,
        }

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> ApplyAnnotationMatchExclusionOp:
        return cls(**args)

    def describe(self) -> str:
        return f"{self.op}: {self.match_id}"

    def _record(self, course: CourseWorkspace) -> AnnotationExclusion:
        context = resolve_level_context(_resolve_level(course, self.level))
        review = next((item for item in inspect_annotation_matches(context) if item.match.match_id == self.match_id), None)
        return self.record_for(review)

    def record_for(self, review: AnnotationMatchReview | None) -> AnnotationExclusion:
        if self.reason not in ("different_sense", "incidental_surface_match") or not self.note.strip():
            raise OperationError("An annotation exclusion requires a supported reason and a non-empty note")
        if review is None or review.match.match_id != self.match_id or review.state == "no_longer_applicable":
            raise OperationError("Annotation match is no longer applicable; inspect annotation matches again")
        if review.match.revision != self.expected_revision:
            raise OperationError("Annotation match revision is stale; inspect annotation matches again")
        if review.exclusion is not None:
            record = review.exclusion
            if record.match.revision == self.expected_revision and record.reason == self.reason and record.note == self.note.strip():
                return record
            raise OperationError("Annotation exclusion conflicts with an existing record; clear it before applying another review")
        exclusion_id = "ae_" + uuid4().hex
        record = AnnotationExclusion(
            exclusion_id=exclusion_id,
            revision="",
            match=review.match,
            reason=self.reason,
            note=self.note.strip(),
        )
        return record.model_copy(update={"revision": exclusion_record_revision(record)})

    def validate(self, course: CourseWorkspace) -> list[str]:
        try:
            self._record(course)
        except ValueError as error:
            return [str(error)]
        return []

    def apply(self, course: CourseWorkspace) -> list[Path]:
        # Serialize review writes; reread both the match and record under the lock.
        level_dir = _resolve_level(course, self.level)
        with annotation_exclusion_lock(level_dir):
            record = self._record(course)
            records = load_annotation_exclusions(level_dir)
            if any(item.exclusion_id == record.exclusion_id for item in records):
                return []
            path = level_dir / EXCLUSIONS_FILENAME
            write_yaml_atomic(path, AnnotationExclusionFile(exclusions=[*records, record]).model_dump(mode="json"))
            return [path]


@dataclass(frozen=True)
class ApplyAnnotationMatchExclusionsOp(Operation):
    """Review several individual occurrence/candidate pairs at one revision per match."""

    op: ClassVar[str] = "apply_annotation_match_exclusions"
    reviews: tuple[ApplyAnnotationMatchExclusionOp, ...]
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {"level": self.level, "reviews": [review.to_args() for review in self.reviews]}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> ApplyAnnotationMatchExclusionsOp:
        return cls(tuple(ApplyAnnotationMatchExclusionOp.from_args(row) for row in args["reviews"]), args.get("level", ""))

    def describe(self) -> str:
        return f"{self.op}: {len(self.reviews)} occurrences"

    def _new_records(self, level_dir: Path) -> list[AnnotationExclusion]:
        if not self.reviews:
            raise OperationError("An annotation review batch cannot be empty")
        if len({r.match_id for r in self.reviews}) != len(self.reviews):
            raise OperationError("Each annotation match can be reviewed only once in a batch")
        if any(r.level and r.level != level_dir.name for r in self.reviews):
            raise OperationError("All annotation reviews must refer to the same level")
        current = {r.match.match_id: r for r in inspect_annotation_matches(resolve_level_context(level_dir))}
        records = []
        for request in self.reviews:
            review = current.get(request.match_id)
            record = request.record_for(review)
            if review is not None and review.exclusion is None:
                records.append(record)
        return records

    def validate(self, course: CourseWorkspace) -> list[str]:
        try:
            self._new_records(_resolve_level(course, self.level))
        except ValueError as error:
            return [str(error)]
        return []

    def apply(self, course: CourseWorkspace) -> list[Path]:
        level_dir = _resolve_level(course, self.level)
        with annotation_exclusion_lock(level_dir):
            additions = self._new_records(level_dir)
            if not additions:
                return []
            records = load_annotation_exclusions(level_dir)
            path = level_dir / EXCLUSIONS_FILENAME
            write_yaml_atomic(path, AnnotationExclusionFile(exclusions=[*records, *additions]).model_dump(mode="json"))
            return [path]



@dataclass(frozen=True)
class ClearAnnotationMatchExclusionOp(Operation):
    """Clear by record revision even when the underlying match is stale or gone."""

    op: ClassVar[str] = "clear_annotation_match_exclusion"
    exclusion_id: str
    expected_revision: str
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        return {"exclusion_id": self.exclusion_id, "expected_revision": self.expected_revision, "level": self.level}

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> ClearAnnotationMatchExclusionOp:
        return cls(**args)

    def describe(self) -> str:
        return f"{self.op}: {self.exclusion_id}"

    def _records(self, course: CourseWorkspace) -> list[AnnotationExclusion]:
        records = load_annotation_exclusions(_resolve_level(course, self.level))
        record = next((item for item in records if item.exclusion_id == self.exclusion_id), None)
        if record is None:
            raise OperationError("Annotation exclusion not found")
        if record.revision != self.expected_revision:
            raise OperationError("Annotation exclusion record revision is stale")
        return [item for item in records if item.exclusion_id != self.exclusion_id]

    def validate(self, course: CourseWorkspace) -> list[str]:
        try:
            self._records(course)
        except ValueError as error:
            return [str(error)]
        return []

    def apply(self, course: CourseWorkspace) -> list[Path]:
        level_dir = _resolve_level(course, self.level)
        with annotation_exclusion_lock(level_dir):
            records = self._records(course)
            path = level_dir / EXCLUSIONS_FILENAME
            write_yaml_atomic(path, AnnotationExclusionFile(exclusions=records).model_dump(mode="json"))
            return [path]


@dataclass(frozen=True)
class MigrateLevelInventoryOp(Operation):
    """Split legacy inventory by first teaching placement; preserve unresolved homes in staging."""

    op: ClassVar[str] = "migrate_level_inventory"
    expected_content_hash: str

    def describe(self) -> str:
        return "Migrate inventory to level-local Concept Sets"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            return ["Inventory revision conflict; read the latest content_hash"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        source = load_course_inventory(course.course_dir / "concepts.yaml")
        proposed = plan_level_migration(course.course_dir, source)
        return save_inventory(course.course_dir, proposed, force_split=True)


@dataclass(frozen=True)
class MoveInventoryConceptsOp(Operation):
    """Move selected definitions to another level without changing learning identities."""

    op: ClassVar[str] = "move_inventory_concepts"
    expected_content_hash: str
    concept_refs: tuple[str, ...]
    destination_level: str

    def describe(self) -> str:
        return f"Move {len(self.concept_refs)} inventory Concepts to {self.destination_level}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            return ["Inventory revision conflict; read the latest content_hash"]
        if self.destination_level not in course.level_names:
            return [f"Unknown destination level {self.destination_level!r}"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        source = load_course_inventory(course.course_dir / "concepts.yaml")
        inventory = source.compile()
        resolver = CourseConceptReferenceResolver(inventory)
        refs = {resolver.resolve(ref) for ref in self.concept_refs}
        placements = teaching_placements(course.course_dir, source)
        for ref in refs:
            if placements.get(ref) and placements[ref][0]["level"] != self.destination_level:
                raise OperationError(f"Move the teaching placement with {ref} before changing its home level")
        groups = list(source.concept_sets)
        for index, (group, compiled) in enumerate(zip(source.concept_sets, inventory.concept_sets, strict=True)):
            if group.level == self.destination_level:
                continue
            moving = [c for c, key in zip((c for c in group.concepts if not isinstance(c, str)), compiled.concepts, strict=True) if f"concept:{key}" in refs]
            if not moving:
                continue
            groups[index] = group.model_copy(update={"concepts": [c for c in group.concepts if c not in moving]})
            destination = next((i for i, other in enumerate(groups) if other.level == self.destination_level and other.name == group.name), None)
            if destination is None:
                skill = group.skill.model_copy(update={"name": group.skill.name or group.name}) if group.skill else None
                groups.append(group.model_copy(update={"level": self.destination_level, "concepts": moving, "skill": skill,
                                                       "prerequisites": list(compiled.prerequisites), "concept_sets": [], "templates": []}))
            else:
                other = groups[destination]
                if other.skill != group.skill or other.kind != group.kind:
                    raise OperationError("Destination Concept Set has incompatible metadata")
                groups[destination] = other.model_copy(update={"concepts": [*other.concepts, *moving]})
        proposed = source.model_copy(update={"concept_sets": groups})
        result = revise_course_inventory(course.course_dir, expected_content_hash=self.expected_content_hash, source=proposed)
        if not result.accepted:
            raise OperationError(str(result.blockers))
        return [course.course_dir / path for path in result.changed]


@dataclass(frozen=True)
class SetExerciseSourceOp(Operation):
    op: ClassVar[str] = "set_exercise_source"
    expected_content_hash: str
    exercise_source: str

    def describe(self) -> str:
        return f"Set course exercise source to {self.exercise_source}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if course_authoring_content_hash(course.course_dir) != self.expected_content_hash:
            return ["Inventory revision conflict; read the latest content_hash"]
        if self.exercise_source not in {"course", "runtime"}:
            return ["exercise_source must be course or runtime"]
        if self.exercise_source == "runtime":
            for view in course.levels.values():
                if any(task.document.exercises for task in view.repository().load_level_tasks().tasks):
                    return ["Remove authored exercises before selecting runtime-provided exercises"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        root = find_course_root(course.course_dir)
        metadata = load_course_metadata(root)
        data = metadata.to_dict()
        if metadata.track_axis == "explicit":
            tracks = data.setdefault("tracks", {})
            track = infer_target_from_path(course.focus_level_dir).track
            config = tracks.setdefault(track, {})
            config.setdefault("language", metadata.language_for_track(track))
            config["exercise_source"] = self.exercise_source
        else:
            data["exercise_source"] = self.exercise_source
        write_course_metadata(root, CourseMetadata.from_dict(data, course_id=metadata.course_id))
        return [root / "course.yaml"]


def _reconcile_level_vocab_pack_anchors(
    course: "CourseWorkspace",
    level_dir: Path,
    repository: LevelRepository,
    *,
    renamed_from_to: tuple[str, str] | None = None,
) -> list[Path]:
    """Update vocab_packs after_task anchors when tasks are renamed, moved, or deleted."""
    order = repository.load_vocab_pack_order(required=False)
    if not order.vocab_packs:
        return []
    tasks = repository.load_level_tasks(required=False).tasks
    if not tasks:
        return []
    level_slug = next((name for name, view in course.levels.items() if view.level_dir == level_dir), level_dir.name.lower())
    inventory = course.level(level_slug).context().target_inventory
    prior_refs = prior_level_target_refs(level_dir)
    touched: list[Path] = []
    for pack_id in order.vocab_packs:
        pack_path = repository.vocab_pack_file_path(pack_id)
        if not pack_path.is_file():
            continue
        doc = repository.load_vocab_pack_file_document(pack_id)
        candidate_doc = doc
        if renamed_from_to and doc.after_task == renamed_from_to[0]:
            candidate_doc = doc.model_copy(update={"after_task": renamed_from_to[1]})
        recomputed = earliest_valid_after_task(
            candidate_doc,
            tasks,
            inventory=inventory,
            level=level_slug,
            prior_refs=prior_refs,
            preserve_current_anchor=True,
        )
        new_anchor = recomputed or candidate_doc.after_task
        if new_anchor != doc.after_task:
            updated = candidate_doc.model_copy(update={"after_task": new_anchor})
            touched.append(repository.save_vocab_pack_file_document(updated))
    return touched


@dataclass(frozen=True)
class UpsertVocabPackOp(Operation):
    """Create or replace a level-scoped optional Vocab Pack."""

    op: ClassVar[str] = "upsert_vocab_pack"

    pack_id: str
    title: str
    topic: str
    category: VocabPackCategory
    after_task: str
    concepts: tuple[str, ...]
    priority: Literal["high", "normal"] = "normal"
    exercises: tuple[dict[str, Any], ...] = ()
    introduction: str | None = None
    slot_refs: tuple[str, ...] = ()
    concept_dose_override: dict[str, Any] | None = None
    expected_content_hash: str | None = None
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pack_id": self.pack_id,
            "title": self.title,
            "topic": self.topic,
            "category": self.category,
            "after_task": self.after_task,
            "concepts": list(self.concepts),
            "exercises": [dict(item) for item in self.exercises],
        }
        if self.priority != "normal":
            payload["priority"] = self.priority
        if self.introduction:
            payload["introduction"] = self.introduction
        if self.slot_refs:
            payload["slot_refs"] = list(self.slot_refs)
        if self.concept_dose_override is not None:
            payload["concept_dose_override"] = dict(self.concept_dose_override)
        if self.expected_content_hash is not None:
            payload["expected_content_hash"] = self.expected_content_hash
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "UpsertVocabPackOp":
        raw_category = str(args.get("category", "topical")).strip()
        if raw_category not in {"topical", "exam"}:
            raise OperationError("category must be 'topical' or 'exam'")
        raw_priority = str(args.get("priority", "normal")).strip()
        if raw_priority not in {"high", "normal"}:
            raise OperationError("priority must be 'high' or 'normal'")
        return cls(
            pack_id=str(args.get("pack_id", "")).strip(),
            title=str(args.get("title", "")).strip(),
            topic=str(args.get("topic", "")).strip(),
            category=cast(VocabPackCategory, raw_category),
            priority=cast(Literal["high", "normal"], raw_priority),
            after_task=str(args.get("after_task", "")).strip(),
            concepts=tuple(str(c).strip() for c in (args.get("concepts") or ())),
            exercises=tuple(dict(ex) for ex in (args.get("exercises") or ())),
            introduction=str(args["introduction"]).strip() if args.get("introduction") else None,
            slot_refs=tuple(str(s).strip() for s in (args.get("slot_refs") or ())),
            concept_dose_override=dict(args["concept_dose_override"]) if args.get("concept_dose_override") else None,
            expected_content_hash=str(args["expected_content_hash"]).strip() if args.get("expected_content_hash") is not None else None,
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"upsert_vocab_pack: {self.pack_id} ({self.category}, after {self.after_task})"

    def _build_document(self) -> VocabPackDocument:
        return VocabPackDocument.model_validate(
            {
                "pack": self.pack_id,
                "title": self.title,
                "topic": self.topic,
                "category": self.category,
                "priority": self.priority,
                "after_task": self.after_task,
                "introduction": self.introduction,
                "slot_refs": list(self.slot_refs),
                "concept_dose_override": self.concept_dose_override,
                "concepts": list(self.concepts),
                "exercises": [dict(item) for item in self.exercises],
            }
        )

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if self.expected_content_hash is not None:
            actual = course_authoring_content_hash(course.course_dir)
            if actual != self.expected_content_hash:
                return [f"Course content hash changed: expected {self.expected_content_hash}, found {actual}"]
        try:
            level_dir = _resolve_level(course, self.level)
            doc = self._build_document()
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        task_order = repository.load_task_order(required=False)
        if doc.after_task not in task_order.tasks:
            return [f"after_task '{doc.after_task}' not found in {level_dir.name}/tasks.yaml"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        doc = self._build_document()
        pack_path = repository.save_vocab_pack_file_document(doc)
        order = repository.load_vocab_pack_order(required=False)
        touched = [pack_path]
        if doc.pack not in order.vocab_packs:
            repository.save_vocab_pack_order([*order.vocab_packs, doc.pack])
            touched.insert(0, repository.vocab_packs_path)
        return touched


@dataclass(frozen=True)
class RemoveVocabPackOp(Operation):
    """Delete one Vocab Pack from a level."""

    op: ClassVar[str] = "remove_vocab_pack"

    pack_id: str
    expected_content_hash: str | None = None
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"pack_id": self.pack_id}
        if self.expected_content_hash is not None:
            payload["expected_content_hash"] = self.expected_content_hash
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "RemoveVocabPackOp":
        return cls(
            pack_id=str(args.get("pack_id", "")).strip(),
            expected_content_hash=str(args["expected_content_hash"]).strip() if args.get("expected_content_hash") is not None else None,
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"remove_vocab_pack: {self.pack_id}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if self.expected_content_hash is not None:
            actual = course_authoring_content_hash(course.course_dir)
            if actual != self.expected_content_hash:
                return [f"Course content hash changed: expected {self.expected_content_hash}, found {actual}"]
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        order = repository.load_vocab_pack_order(required=False)
        if self.pack_id not in order.vocab_packs:
            return [f"Vocab pack '{self.pack_id}' not found in {level_dir.name}/vocab_packs.yaml"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        order = repository.load_vocab_pack_order(required=False)
        repository.save_vocab_pack_order([pid for pid in order.vocab_packs if pid != self.pack_id])
        deleted = repository.delete_vocab_pack_file(self.pack_id)
        return [repository.vocab_packs_path, *([deleted] if deleted is not None else [])]


@dataclass(frozen=True)
class ReorderVocabPacksOp(Operation):
    """Replace the ordered pack list in ``vocab_packs.yaml``."""

    op: ClassVar[str] = "reorder_vocab_packs"

    pack_ids: tuple[str, ...]
    expected_content_hash: str | None = None
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"pack_ids": list(self.pack_ids)}
        if self.expected_content_hash is not None:
            payload["expected_content_hash"] = self.expected_content_hash
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "ReorderVocabPacksOp":
        return cls(
            pack_ids=tuple(str(pid).strip() for pid in (args.get("pack_ids") or ())),
            expected_content_hash=str(args["expected_content_hash"]).strip() if args.get("expected_content_hash") is not None else None,
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"reorder_vocab_packs ({len(self.pack_ids)} packs)"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if self.expected_content_hash is not None:
            actual = course_authoring_content_hash(course.course_dir)
            if actual != self.expected_content_hash:
                return [f"Course content hash changed: expected {self.expected_content_hash}, found {actual}"]
        try:
            level_dir = _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        repository = LevelRepository(level_dir)
        current = repository.load_vocab_pack_order(required=False).vocab_packs
        if sorted(current) != sorted(self.pack_ids) or len(self.pack_ids) != len(set(self.pack_ids)):
            return ["pack_ids must be a permutation of existing vocab_packs.yaml entries"]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        repository.save_vocab_pack_order(list(self.pack_ids))
        return [repository.vocab_packs_path]


@dataclass(frozen=True)
class RecomputeVocabPackAnchorsOp(Operation):
    """Advance invalidated ``after_task`` anchors on a level's Vocab Packs."""

    op: ClassVar[str] = "recompute_vocab_pack_anchors"

    expected_content_hash: str | None = None
    level: str = ""

    def to_args(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self.expected_content_hash is not None:
            payload["expected_content_hash"] = self.expected_content_hash
        if self.level:
            payload["level"] = self.level
        return payload

    @classmethod
    def from_args(cls, args: dict[str, Any]) -> "RecomputeVocabPackAnchorsOp":
        return cls(
            expected_content_hash=str(args["expected_content_hash"]).strip() if args.get("expected_content_hash") is not None else None,
            level=str(args.get("level", "")).strip(),
        )

    def describe(self) -> str:
        return f"recompute_vocab_pack_anchors @{self.level or 'focus'}"

    def validate(self, course: "CourseWorkspace") -> list[str]:
        if self.expected_content_hash is not None:
            actual = course_authoring_content_hash(course.course_dir)
            if actual != self.expected_content_hash:
                return [f"Course content hash changed: expected {self.expected_content_hash}, found {actual}"]
        try:
            _resolve_level(course, self.level)
        except ValueError as error:
            return [str(error)]
        return []

    def apply(self, course: "CourseWorkspace") -> list[Path]:
        errors = self.validate(course)
        if errors:
            raise OperationError("; ".join(errors))
        level_dir = _resolve_level(course, self.level)
        repository = LevelRepository(level_dir)
        return _reconcile_level_vocab_pack_anchors(course, level_dir, repository)
