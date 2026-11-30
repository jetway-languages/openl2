from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from .concept_proposals import ConceptQuery, ConceptSuggestionResult
from .inventory_models import (
    IndependentConceptInput,
    InheritedConceptInput,
    CourseConceptReferenceResolver,
    CourseConceptSetInput,
    CourseInventoryAuthoringSource,
    LexicalConceptInput,
    CommunicativeExpressionConceptInput,
    course_concept_set_key,
    course_inventory_authoring_payload,
    explicit_support_only_concept_refs,
    normalize_identity_part,
)
from .inventory_storage import course_owned_inventory_paths, inventory_documents, inventory_paths, load_inventory, save_inventory
from .course_project import find_course_root
from .repository import write_yaml_atomic
from .task_files import InstructionalLessonTitle, TaskOrderFile, task_file_path


ConceptResolver = Callable[[list[ConceptQuery]], list[ConceptSuggestionResult]]
_TARGET_REF_RE = re.compile(r"concept:[\w-]+(?:\.[\w-]+)?", re.UNICODE)
_ANNOTATION_DESTINATION_RE = re.compile(r"(?<=\]\()([^)]*)(?=\))")


class TargetReferenceReplacement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_ref: str
    to_ref: str


class LessonTargetsEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    lesson_index: int = Field(ge=0)
    concepts: list[str]

    @model_validator(mode="after")
    def validate_unique_concepts(self) -> "LessonTargetsEdit":
        if len(self.concepts) != len(set(self.concepts)):
            raise ValueError("Lesson target Concepts must be unique")
        return self


class TargetLessonCreate(BaseModel):
    """The target-bearing Learn lesson created with a new task."""

    model_config = ConfigDict(extra="forbid")

    title: InstructionalLessonTitle
    concepts: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_concepts(self) -> "TargetLessonCreate":
        self.concepts = [concept.strip() for concept in self.concepts]
        if any(not concept for concept in self.concepts):
            raise ValueError("Lesson target Concepts must be non-empty")
        if len(self.concepts) != len(set(self.concepts)):
            raise ValueError("Lesson target Concepts must be unique")
        return self


class TargetTaskCreate(BaseModel):
    """Create an ordered task outline, optionally with one target-bearing Core lesson."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    outcome: str
    lessons: list[TargetLessonCreate] = Field(default_factory=list, max_length=1)

    @model_validator(mode="after")
    def validate_text(self) -> "TargetTaskCreate":
        self.task_id = self.task_id.strip()
        self.outcome = self.outcome.strip()
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        if not self.outcome:
            raise ValueError("outcome must be non-empty")
        return self


class TargetTaskEdit(BaseModel):
    """Edit the learner outcome of one existing ordered task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    outcome: str

    @model_validator(mode="after")
    def validate_text(self) -> "TargetTaskEdit":
        self.task_id = self.task_id.strip()
        self.outcome = self.outcome.strip()
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        if not self.outcome:
            raise ValueError("outcome must be non-empty")
        return self


@dataclass(frozen=True)
class InventoryRevisionResult:
    source: CourseInventoryAuthoringSource | None
    content_hash: str | None
    changed: list[str]
    blockers: list[dict]

    @property
    def accepted(self) -> bool:
        return self.source is not None and self.content_hash is not None and not self.blockers


@dataclass(frozen=True)
class InventoryMutationResult:
    source: CourseInventoryAuthoringSource | None
    mappings: list[dict]
    blockers: list[dict]

    @property
    def accepted(self) -> bool:
        return self.source is not None and not self.blockers


def load_course_inventory(path: Path) -> CourseInventoryAuthoringSource:
    return load_inventory(path)


def infer_skill_type_reference_replacements(
    current: CourseInventoryAuthoringSource,
    proposed: CourseInventoryAuthoringSource,
) -> list[TargetReferenceReplacement]:
    """Map unchanged Skill Concepts when only their owning Skill type changed."""

    current_inventory = current.compile()
    proposed_inventory = proposed.compile()
    current_skills = {skill.key: skill for skill in current_inventory.skills}
    proposed_skills = {skill.key: skill for skill in proposed_inventory.skills}
    current_sets = {concept_set.key: concept_set for concept_set in current_inventory.concept_sets}
    proposed_sets = {concept_set.key: concept_set for concept_set in proposed_inventory.concept_sets}
    replacements: list[TargetReferenceReplacement] = []
    seen_skill_pairs: set[tuple[str, str]] = set()
    for set_key in sorted(current_sets.keys() & proposed_sets.keys()):
        current_set = current_sets[set_key]
        proposed_set = proposed_sets[set_key]
        if current_set.skill is None or proposed_set.skill is None or current_set.skill == proposed_set.skill:
            continue
        current_skill = current_skills[current_set.skill]
        proposed_skill = proposed_skills[proposed_set.skill]
        if normalize_identity_part(current_skill.name) != normalize_identity_part(proposed_skill.name):
            continue
        current_concepts = {concept.key for concept in current_skill.concepts}
        proposed_concepts = {concept.key for concept in proposed_skill.concepts}
        if current_concepts != proposed_concepts:
            continue
        # A shared Skill can belong to several sets, including across levels.
        # Its merged members need one cascade, not one cascade per membership.
        skill_pair = (current_skill.key, proposed_skill.key)
        if skill_pair in seen_skill_pairs:
            continue
        seen_skill_pairs.add(skill_pair)
        replacements.extend(
            TargetReferenceReplacement(
                from_ref=f"concept:{current_skill.key}.{concept_key}",
                to_ref=f"concept:{proposed_skill.key}.{concept_key}",
            )
            for concept_key in sorted(current_concepts)
        )
    return replacements


def save_course_inventory(path: Path, source: CourseInventoryAuthoringSource) -> None:
    # Compile first so no invalid authoring source can be promoted.
    source.compile()
    save_inventory(path.parent, source)


def course_authoring_content_hash(
    course_dir: Path,
    source: CourseInventoryAuthoringSource | None = None,
) -> str:
    """Hash the complete target authoring projection used by revision checks."""

    course_dir = Path(course_dir).resolve()
    inventory = source or load_course_inventory(course_dir / "concepts.yaml")
    documents: dict[str, Any] = {}
    paths = [*course_dir.rglob("tasks.yaml"), *course_dir.rglob("tasks/*.yaml")]
    for path in sorted(set(paths)):
        documents[str(path.relative_to(course_dir))] = yaml.safe_load(path.read_text(encoding="utf-8"))
    policy_paths = [*course_dir.rglob("level.yaml")]
    try:
        policy_paths.append(find_course_root(course_dir) / "course.yaml")
    except ValueError:
        pass
    for path in policy_paths:
        if path.is_file():
            documents[os.path.relpath(path, course_dir)] = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload = json.dumps(
        {
            "inventory": course_inventory_authoring_payload(inventory),
            "documents": documents,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + sha256(payload.encode("utf-8")).hexdigest()


def target_inventory_refs(source: CourseInventoryAuthoringSource) -> set[str]:
    inventory = source.compile()
    refs = {f"concept:{concept.key}" for concept in inventory.concepts} - explicit_support_only_concept_refs(inventory)
    refs.update(f"concept:{skill.key}.{concept.key}" for skill in inventory.skills for concept in skill.concepts)
    return refs


def course_inventory_refs(source: CourseInventoryAuthoringSource) -> set[str]:
    """Return every resolvable course ref, including non-target example support."""

    inventory = source.compile()
    refs = {f"concept:{concept.key}" for concept in inventory.concepts}
    refs.update(f"concept:{skill.key}.{concept.key}" for skill in inventory.skills for concept in skill.concepts)
    return refs


def course_concept_reference_resolver(source: CourseInventoryAuthoringSource) -> CourseConceptReferenceResolver:
    return CourseConceptReferenceResolver(source.compile())


def _reference_resolver(
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> CourseConceptReferenceResolver:
    return source if isinstance(source, CourseConceptReferenceResolver) else course_concept_reference_resolver(source)


def _resolve_annotation_destinations(text: str, resolver: CourseConceptReferenceResolver) -> str:
    def replace(match: re.Match[str]) -> str:
        destination = match.group(0).strip()
        if not destination.startswith("concept:"):
            return destination
        return resolver.resolve(destination)

    return _ANNOTATION_DESTINATION_RE.sub(replace, text)


def _author_annotation_destinations(text: str, resolver: CourseConceptReferenceResolver) -> str:
    def replace(match: re.Match[str]) -> str:
        destination = match.group(0).strip()
        if not destination.startswith("concept:"):
            return destination
        value = resolver.authoring_value(destination, annotation=True)
        if not isinstance(value, str):
            raise ValueError("Annotated Concept references require a scalar text or id")
        return value if value.startswith("concept:") else f"concept:{value}"

    return _ANNOTATION_DESTINATION_RE.sub(replace, text)


def resolve_task_authoring_payload(
    payload: dict[str, Any],
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> dict[str, Any]:
    """Compile friendly task selectors without changing the checked-in source."""

    resolver = _reference_resolver(source)

    def visit(value: Any, *, key: str | None = None) -> Any:
        if key in {"concepts", "presentation_concepts"} and isinstance(value, list):
            return [
                {
                    **item,
                    "ref": resolver.resolve(item["ref"]),
                    **({"extends": resolver.resolve(item["extends"])} if item.get("extends") else {}),
                }
                if key == "concepts" and isinstance(item, dict) and "ref" in item
                else resolver.resolve(item["ref"] if isinstance(item, dict) and set(item) == {"ref"} else item)
                for item in value
            ]
        if key == "concept_occurrences" and isinstance(value, list):
            return [{**item, "concept_ref": resolver.resolve(item["concept_ref"])} for item in value]
        if isinstance(value, str) and key in {"annotated_text", "expect_annotated_text"}:
            return _resolve_annotation_destinations(value, resolver)
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {child_key: visit(item, key=child_key) for child_key, item in value.items()}
        return value

    return visit(payload)


def render_task_authoring_payload(
    payload: dict[str, Any],
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> dict[str, Any]:
    """Render canonical task refs back to concise author-facing selectors."""

    resolver = _reference_resolver(source)

    def visit(value: Any, *, key: str | None = None) -> Any:
        if key in {"concepts", "presentation_concepts"} and isinstance(value, list):
            rendered = []
            for item in value:
                if isinstance(item, dict) and "ref" in item:
                    ref = resolver.authoring_value(item["ref"])
                    base = resolver.authoring_value(item["extends"]) if item.get("extends") else None
                    rendered.append({
                        **item,
                        "ref": ref if isinstance(ref, str) else item["ref"],
                        **({"extends": base if isinstance(base, str) else item["extends"]} if base is not None else {}),
                    })
                else:
                    rendered.append(resolver.authoring_value(str(item)))
            return rendered
        if key == "concept_occurrences" and isinstance(value, list):
            rendered = []
            for item in value:
                ref = resolver.authoring_value(item["concept_ref"])
                rendered.append({**item, "concept_ref": ref if isinstance(ref, str) else item["concept_ref"]})
            return rendered
        if isinstance(value, str) and key in {"annotated_text", "expect_annotated_text"}:
            return _author_annotation_destinations(value, resolver)
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {child_key: visit(item, key=child_key) for child_key, item in value.items()}
        return value

    return visit(payload)


def _rewrite_target_refs(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _TARGET_REF_RE.sub(lambda match: replacements.get(match.group(0), match.group(0)), value)
    if isinstance(value, list):
        return [_rewrite_target_refs(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_target_refs(item, replacements) for key, item in value.items()}
    return value


def document_target_refs(value: Any) -> set[str]:
    if isinstance(value, str):
        return set(_TARGET_REF_RE.findall(value))
    if isinstance(value, list):
        return set().union(*(document_target_refs(item) for item in value), set())
    if isinstance(value, dict):
        return set().union(*(document_target_refs(item) for item in value.values()), set())
    return set()


def _task_documents(course_dir: Path) -> dict[Path, dict[str, Any]]:
    documents: dict[Path, dict[str, Any]] = {}
    for path in sorted(course_dir.rglob("tasks/*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(payload, dict):
            documents[path] = payload
    return documents


def _restore_bytes_atomic(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    temporary.replace(path)


def revise_course_inventory(
    course_dir: Path,
    *,
    expected_content_hash: str,
    source: CourseInventoryAuthoringSource,
    reference_replacements: list[TargetReferenceReplacement] | None = None,
    lesson_target_edits: list[LessonTargetsEdit] | None = None,
    task_root: Path | None = None,
    task_creations: list[TargetTaskCreate] | None = None,
    task_edits: list[TargetTaskEdit] | None = None,
    task_order: list[str] | None = None,
) -> InventoryRevisionResult:
    """Apply one revision-checked target inventory and reference refactor batch."""

    course_dir = Path(course_dir).resolve()
    task_root = Path(task_root or course_dir).resolve()
    if task_root != course_dir and course_dir not in task_root.parents:
        raise ValueError("task_root must be within course_dir")
    inventory_path = course_dir / "concepts.yaml"
    current = load_course_inventory(inventory_path)
    current_hash = course_authoring_content_hash(course_dir, current)
    if expected_content_hash != current_hash:
        return InventoryRevisionResult(
            source=None,
            content_hash=current_hash,
            changed=[],
            blockers=[
                {
                    "code": "inventory.revision_conflict",
                    "expected_content_hash": expected_content_hash,
                    "actual_content_hash": current_hash,
                }
            ],
        )
    if (source.course, source.language) != (current.course, current.language):
        return InventoryRevisionResult(
            source=None,
            content_hash=current_hash,
            changed=[],
            blockers=[
                {
                    "code": "inventory.identity_mismatch",
                    "message": "Course and language cannot change through an inventory revision",
                }
            ],
        )

    try:
        current_inventory = current.compile()
        proposed_inventory = source.compile()
    except ValueError as exc:
        return InventoryRevisionResult(
            source=None,
            content_hash=current_hash,
            changed=[],
            blockers=[{"code": "inventory.schema_invalid", "message": str(exc)}],
        )

    replacements = reference_replacements or []
    current_resolver = CourseConceptReferenceResolver(current_inventory)
    proposed_resolver = CourseConceptReferenceResolver(proposed_inventory)
    proposed_refs = course_inventory_refs(source)
    replacement_map: dict[str, str] = {}
    blockers: list[dict] = []
    for replacement in replacements:
        try:
            old_ref = current_resolver.resolve(replacement.from_ref)
        except ValueError as exc:
            blockers.append(
                {
                    "code": "inventory.reference_replacement_source_unknown",
                    "ref": replacement.from_ref,
                    "message": str(exc),
                }
            )
            continue
        try:
            new_ref = proposed_resolver.resolve(replacement.to_ref)
        except ValueError as exc:
            blockers.append(
                {
                    "code": "inventory.reference_replacement_target_unknown",
                    "ref": replacement.to_ref,
                    "message": str(exc),
                }
            )
            continue
        if old_ref in replacement_map:
            blockers.append({"code": "inventory.reference_replacement_duplicate", "ref": replacement.from_ref})
            continue
        replacement_map[old_ref] = new_ref
    for replacement in infer_skill_type_reference_replacements(current, source):
        replacement_map.setdefault(replacement.from_ref, replacement.to_ref)
    if blockers:
        return InventoryRevisionResult(source=None, content_hash=current_hash, changed=[], blockers=blockers)

    original_documents = _task_documents(course_dir)
    try:
        candidate_documents = {
            path: _rewrite_target_refs(resolve_task_authoring_payload(payload, current_resolver), replacement_map)
            for path, payload in original_documents.items()
        }
    except ValueError as exc:
        return InventoryRevisionResult(
            source=None,
            content_hash=current_hash,
            changed=[],
            blockers=[{"code": "course.concept_selector_invalid", "message": str(exc)}],
        )
    tasks_by_id: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path, payload in candidate_documents.items():
        task_id = payload.get("task")
        if isinstance(task_id, str):
            tasks_by_id[task_id] = (path, payload)

    order_path = task_root / "tasks.yaml"
    raw_order = yaml.safe_load(order_path.read_text(encoding="utf-8")) if order_path.is_file() else {}
    try:
        current_task_order = TaskOrderFile.model_validate(raw_order or {})
    except ValueError as exc:
        return InventoryRevisionResult(
            source=None,
            content_hash=current_hash,
            changed=[],
            blockers=[{"code": "course.task_order_invalid", "message": str(exc)}],
        )
    proposed_task_ids = list(current_task_order.tasks)
    seen_creations: set[str] = set()
    for creation in task_creations or []:
        if creation.task_id in seen_creations:
            blockers.append({"code": "course.task_creation_duplicate", "task_id": creation.task_id})
            continue
        seen_creations.add(creation.task_id)
        if creation.task_id in tasks_by_id or creation.task_id in proposed_task_ids:
            blockers.append({"code": "course.task_already_exists", "task_id": creation.task_id})
            continue
        path = task_file_path(task_root, creation.task_id)
        if path in candidate_documents or path.is_file():
            blockers.append(
                {
                    "code": "course.task_file_collision",
                    "task_id": creation.task_id,
                    "path": str(path.relative_to(course_dir)),
                }
            )
            continue
        payload = {
            "task": creation.task_id,
            "outcome": creation.outcome,
            "lessons": [
                {
                    "type": "core",
                    "title": lesson.title,
                    "concepts": lesson.concepts,
                }
                for lesson in creation.lessons
            ],
        }
        candidate_documents[path] = payload
        tasks_by_id[creation.task_id] = (path, payload)
        proposed_task_ids.append(creation.task_id)

    seen_task_edits: set[str] = set()
    for edit in task_edits or []:
        if edit.task_id in seen_task_edits:
            blockers.append({"code": "course.task_edit_duplicate", "task_id": edit.task_id})
            continue
        seen_task_edits.add(edit.task_id)
        target = tasks_by_id.get(edit.task_id)
        if target is None:
            blockers.append({"code": "course.task_not_found", "task_id": edit.task_id})
            continue
        target[1]["outcome"] = edit.outcome

    seen_edits: set[tuple[str, int]] = set()
    for edit in lesson_target_edits or []:
        identity = (edit.task_id, edit.lesson_index)
        if identity in seen_edits:
            blockers.append({"code": "course.lesson_target_edit_duplicate", "task_id": edit.task_id, "lesson_index": edit.lesson_index})
            continue
        seen_edits.add(identity)
        target = tasks_by_id.get(edit.task_id)
        if target is None:
            blockers.append({"code": "course.task_not_found", "task_id": edit.task_id})
            continue
        _, payload = target
        lessons = payload.get("lessons")
        if not isinstance(lessons, list) or edit.lesson_index >= len(lessons) or not isinstance(lessons[edit.lesson_index], dict):
            blockers.append({"code": "course.lesson_not_found", "task_id": edit.task_id, "lesson_index": edit.lesson_index})
            continue
        declarations = {
            item["ref"]: item
            for item in lessons[edit.lesson_index].get("concepts", [])
            if isinstance(item, dict) and "ref" in item
        }
        try:
            lessons[edit.lesson_index]["concepts"] = [
                declarations.get(proposed_resolver.resolve(ref), ref) for ref in edit.concepts
            ]
        except ValueError as exc:
            blockers.append({"code": "course.concept_selector_invalid", "message": str(exc)})

    if task_order is not None:
        normalized_order = [task_id.strip() for task_id in task_order]
        if any(not task_id for task_id in normalized_order):
            blockers.append({"code": "course.task_order_empty_id"})
        elif len(normalized_order) != len(set(normalized_order)):
            blockers.append({"code": "course.task_order_duplicate"})
        else:
            known = {task_id for task_id, (path, _) in tasks_by_id.items() if path.is_relative_to(task_root)}
            requested = set(normalized_order)
            if known != requested:
                blockers.append(
                    {
                        "code": "course.task_order_mismatch",
                        "missing": sorted(known - requested),
                        "unknown": sorted(requested - known),
                    }
                )
            else:
                proposed_task_ids = normalized_order

    rendered_documents: dict[Path, dict[str, Any]] = {}
    for path, payload in candidate_documents.items():
        outside_refs = document_target_refs(payload) - proposed_refs
        if outside_refs:
            for ref in sorted(outside_refs):
                blockers.append(
                    {
                        "code": "course.target_outside_inventory",
                        "path": str(path.relative_to(course_dir)),
                        "ref": ref,
                    }
                )
            continue
        try:
            canonical_payload = resolve_task_authoring_payload(payload, proposed_resolver)
            rendered_documents[path] = render_task_authoring_payload(canonical_payload, proposed_resolver)
        except ValueError as exc:
            blockers.append(
                {
                    "code": "course.concept_selector_invalid",
                    "path": str(path.relative_to(course_dir)),
                    "message": str(exc),
                }
            )
            continue
    if blockers:
        return InventoryRevisionResult(source=None, content_hash=current_hash, changed=[], blockers=blockers)

    inventory_changed = source.model_dump(exclude_none=True) != current.model_dump(exclude_none=True)
    changed_documents = {path: payload for path, payload in rendered_documents.items() if payload != original_documents.get(path)}
    order_payload = TaskOrderFile(tasks=proposed_task_ids).model_dump(exclude_none=True)
    original_order_payload = current_task_order.model_dump(exclude_none=True)
    order_changed = order_payload != original_order_payload
    write_paths = [
        *(set(course_owned_inventory_paths(course_dir)) | set(inventory_documents(course_dir, source)) if inventory_changed else []),
        *([order_path] if order_changed else []),
        *changed_documents,
    ]
    snapshots = {path: path.read_bytes() for path in write_paths if path.is_file()}
    changed: list[str] = []
    try:
        if inventory_changed:
            changed.extend(str(path.relative_to(course_dir)) for path in save_inventory(course_dir, source))
        if order_changed:
            write_yaml_atomic(order_path, order_payload)
            changed.append(str(order_path.relative_to(course_dir)))
        for path, payload in changed_documents.items():
            write_yaml_atomic(path, payload)
            changed.append(str(path.relative_to(course_dir)))
    except Exception:
        for path in write_paths:
            if path in snapshots:
                _restore_bytes_atomic(path, snapshots[path])
            elif path.exists():
                path.unlink()
        raise
    return InventoryRevisionResult(
        source=source,
        content_hash=course_authoring_content_hash(course_dir, source),
        changed=sorted(changed),
        blockers=[],
    )


def _set_index(source: CourseInventoryAuthoringSource, name: str) -> int | None:
    wanted = normalize_identity_part(name)
    matches = [index for index, group in enumerate(source.concept_sets) if wanted in {
        normalize_identity_part(group.name),
        normalize_identity_part(f"{group.level}/{group.name}"),
        course_concept_set_key(source.course, group.name, group.level).casefold(),
    }]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous Concept Set {name!r}; use level/name or its key")
    return matches[0] if matches else None


def _resolution_blocker(result: ConceptSuggestionResult) -> dict:
    payload = result.model_dump(exclude_none=True)
    if len(result.suggestions) > 1:
        code = "concept.selection_required"
    elif result.suggestions and result.suggestions[0].concept.kind == "skill":
        code = "concept.independent_operation_selected_skill"
    else:
        code = "concept.suggestion_failed"
    return {"code": code, "index": result.index, **payload}


def _resolve_independent_members(
    source: CourseInventoryAuthoringSource,
    expressions: list[ConceptQuery],
    resolver: ConceptResolver,
) -> tuple[list[LexicalConceptInput | CommunicativeExpressionConceptInput], list[dict], list[dict]]:
    if not expressions:
        return [], [], []
    results = resolver(expressions)
    expected = list(range(len(expressions)))
    actual = [result.index for result in results]
    if actual != expected:
        raise ValueError(f"Concept resolver returned indexes {actual}; expected {expected}")

    blockers = []
    for result in results:
        if len(result.suggestions) != 1:
            blockers.append(_resolution_blocker(result))
            continue
        if result.suggestions[0].concept.kind == "skill":
            blockers.append(_resolution_blocker(result))
    if blockers:
        return [], [], blockers

    existing_keys = {concept.key.casefold() for concept in source.compile().concepts}
    concepts: list[LexicalConceptInput | CommunicativeExpressionConceptInput] = []
    mappings: list[dict] = []
    for expression, result in zip(expressions, results, strict=True):
        candidate = result.suggestions[0]
        concept = candidate.concept
        concept_class = LexicalConceptInput if concept.kind == "lexical" else CommunicativeExpressionConceptInput
        member = concept_class(kind=concept.kind, text=concept.text, sense=concept.sense, pos=concept.pos)
        concepts.append(member)
        resolved_key = member.resolve(source.language).key
        mappings.append(
            {
                "index": result.index,
                "query": expression.query,
                "disposition": "reused" if resolved_key.casefold() in existing_keys else "created",
                "source_key": resolved_key,
                "kind": concept.kind,
                "text": concept.text,
                "sense": concept.sense,
                **({"pos": concept.pos} if concept.pos else {}),
            }
        )
    return concepts, mappings, []


def add_course_concept_sets(
    source: CourseInventoryAuthoringSource,
    *,
    concept_sets: list[CourseConceptSetInput],
) -> InventoryMutationResult:
    if not concept_sets:
        return InventoryMutationResult(
            source=None,
            mappings=[],
            blockers=[{"code": "concept_set.empty_batch"}],
        )

    existing = source.compile()
    updated = source.model_copy(
        update={"concept_sets": [*source.concept_sets, *concept_sets]},
        deep=True,
    )
    try:
        compiled = updated.compile()
    except ValueError as error:
        return InventoryMutationResult(
            source=None,
            mappings=[],
            blockers=[{"code": "concept_set.invalid", "message": str(error)}],
        )

    existing_set_keys = {concept_set.key.casefold() for concept_set in existing.concept_sets}
    skills_by_key = {skill.key: skill for skill in compiled.skills}
    mappings = []
    for concept_set_input in concept_sets:
        concept_set_key = course_concept_set_key(source.course, concept_set_input.name, concept_set_input.level)
        concept_set = next(item for item in compiled.concept_sets if item.key.casefold() == concept_set_key.casefold())
        if concept_set.key.casefold() in existing_set_keys:
            continue
        skill = skills_by_key.get(concept_set.skill or "")
        mappings.append(
            {
                "disposition": "created",
                "concept_set_ref": f"concept_set:{concept_set.key}",
                "name": concept_set.name,
                "concept_refs": [f"concept:{concept_key}" for concept_key in concept_set.concepts],
                **(
                    {
                        "skill_ref": f"skill:{skill.key}",
                        "skill_type": skill.type,
                    }
                    if skill is not None
                    else {}
                ),
            }
        )
    return InventoryMutationResult(source=updated, mappings=mappings, blockers=[])


def add_course_concept_set_expressions(
    source: CourseInventoryAuthoringSource,
    *,
    concept_set_name: str,
    expressions: list[ConceptQuery],
    resolver: ConceptResolver,
) -> InventoryMutationResult:
    index = _set_index(source, concept_set_name)
    if index is None:
        return InventoryMutationResult(
            source=None,
            mappings=[],
            blockers=[{"code": "concept_set.not_found", "name": concept_set_name}],
        )
    concepts, mappings, blockers = _resolve_independent_members(source, expressions, resolver)
    if blockers:
        return InventoryMutationResult(source=None, mappings=[], blockers=blockers)

    result = add_course_concept_set_members(source, concept_set_name=concept_set_name, concepts=concepts)
    return InventoryMutationResult(source=result.source, mappings=mappings if result.accepted else [], blockers=result.blockers)


def add_course_concept_set_members(
    source: CourseInventoryAuthoringSource,
    *,
    concept_set_name: str,
    concepts: list[IndependentConceptInput | InheritedConceptInput],
) -> InventoryMutationResult:
    index = _set_index(source, concept_set_name)
    if index is None:
        return InventoryMutationResult(source=None, mappings=[], blockers=[{"code": "concept_set.not_found", "name": concept_set_name}])
    mappings = []
    target = source.concept_sets[index]
    if target.skill is not None:
        return InventoryMutationResult(
            source=None,
            mappings=[],
            blockers=[{"code": "concept_set.skill_backed", "name": concept_set_name}],
        )
    known = {concept.resolve(source.language).key for concept in target.concepts}
    additions = []
    for member_index, concept in enumerate(concepts):
        try:
            concept = CourseConceptSetInput.model_validate(
                {**target.model_dump(exclude={"concepts"}), "concepts": [concept.model_dump(exclude_none=True)]}
            ).concepts[0]
        except ValueError as error:
            return InventoryMutationResult(
                source=None,
                mappings=[],
                blockers=[{"code": "concept_set.invalid", "message": f"Member {member_index + 1}: {error}"}],
            )
        key = concept.resolve(source.language).key
        mappings.append(
            {
                "source_key": key,
                "index": member_index,
                "sense": getattr(concept, "sense", None),
                "pos": getattr(concept, "pos", None),
                "disposition": "reused" if key in known else "created",
                "text": concept.text,
                "kind": concept.kind,
            }
        )
        if key not in known:
            additions.append(concept)
            known.add(key)
    updated_set = target.model_copy(update={"concepts": [*target.concepts, *additions]}, deep=True)
    sets = list(source.concept_sets)
    sets[index] = updated_set
    updated = source.model_copy(update={"concept_sets": sets}, deep=True)
    updated.compile()
    return InventoryMutationResult(source=updated, mappings=mappings, blockers=[])
