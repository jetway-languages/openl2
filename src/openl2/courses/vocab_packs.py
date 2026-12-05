"""Level-scoped optional Vocab Packs (topical and exam vocabulary breadth)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .build_session import build_read
from .construction_providers import ProviderGraph
from .course_project import infer_target_from_path
from .inventory_models import explicit_support_only_concept_refs
from .inventory_storage import inventory_paths
from .io import load_yaml
from .preparation import PreparationSession, payload_preparation_refs
from .target_authoring import (
    course_concept_reference_resolver,
    load_course_inventory,
    resolve_task_authoring_payload,
)
from .task_files import (
    ConceptDoseOverride,
    InstructionalLessonTitle,
    TaskConceptDeclaration,
    TaskExercise,
    TaskSource,
    _TARGET_REFERENCE_CACHE,
    _exercise_payload,
    _normalize_concept_declarations,
)
from .task_material_text import collect_annotations, normalize_course_concept_ref, parse_annotated_text

VocabPackCategory = Literal["topical", "exam"]
VocabPackPriority = Literal["high", "normal"]

VOCAB_PACK_CONCEPT_MIN = 4
VOCAB_PACK_CONCEPT_MAX = 8


class VocabPackOrderFile(BaseModel):
    """Canonical vocab_packs.yaml: one ordered pack id per entry."""

    model_config = ConfigDict(extra="forbid")

    vocab_packs: list[str] = Field(default_factory=list)

    @field_validator("vocab_packs", mode="before")
    @classmethod
    def _packs_must_be_strings(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("vocab_packs must be a list of pack id strings")
        for index, item in enumerate(value, start=1):
            if not isinstance(item, str):
                raise ValueError(f"vocab_packs[{index}] must be a pack id string")
        return value

    @field_validator("vocab_packs")
    @classmethod
    def _normalize_pack_ids(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for index, item in enumerate(value, start=1):
            pack_id = item.strip()
            if not pack_id:
                raise ValueError(f"vocab_packs[{index}] must be non-empty")
            if pack_id in seen:
                raise ValueError(f"duplicate pack id in vocab_packs.yaml: {pack_id}")
            seen.add(pack_id)
            normalized.append(pack_id)
        return normalized


class VocabPackDocument(BaseModel):
    """Authored source for one off-spine level Vocab Pack."""

    model_config = ConfigDict(extra="forbid")

    pack: str
    title: InstructionalLessonTitle
    topic: str
    category: VocabPackCategory
    priority: VocabPackPriority = "normal"
    after_task: str
    introduction: str | None = None
    slot_refs: list[str] = Field(default_factory=list)
    concept_dose_override: ConceptDoseOverride | None = None
    concepts: list[TaskConceptDeclaration] = Field(default_factory=list)
    exercises: list[TaskExercise] = Field(default_factory=list)

    @field_validator("pack", "topic", "after_task")
    @classmethod
    def _normalize_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("required vocab pack text field must be non-empty")
        return normalized

    @field_validator("introduction")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @field_validator("slot_refs")
    @classmethod
    def _normalize_slot_refs(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(item.strip() for item in value if item and item.strip()))

    @field_validator("concepts", mode="before")
    @classmethod
    def _normalize_concepts(cls, value: object) -> object:
        return _normalize_concept_declarations(value)


@dataclass(frozen=True)
class VocabPackSource:
    pack_id: str
    index: int
    path: Path
    document: VocabPackDocument


@dataclass(frozen=True)
class LevelVocabPacks:
    level_dir: Path
    order_path: Path
    order: VocabPackOrderFile
    packs: tuple[VocabPackSource, ...]

    @property
    def pack_ids(self) -> list[str]:
        return list(self.order.vocab_packs)

    @property
    def by_id(self) -> dict[str, VocabPackSource]:
        return {source.pack_id: source for source in self.packs}


def vocab_packs_dir(level_dir: Path) -> Path:
    return level_dir / "vocab_packs"


def vocab_pack_slug(pack_id: str) -> str:
    tail = pack_id.strip().split(".")[-1].strip()
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", tail.lower()).strip("-")
    return slug or "pack"


def vocab_pack_file_path(level_dir: Path, pack_id: str) -> Path:
    return vocab_packs_dir(level_dir) / f"{vocab_pack_slug(pack_id)}.yaml"


def vocab_pack_document_payload(document: VocabPackDocument) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pack": document.pack,
        "title": document.title,
        "topic": document.topic,
        "category": document.category,
        "after_task": document.after_task,
    }
    if document.priority != "normal":
        payload["priority"] = document.priority
    if document.introduction:
        payload["introduction"] = document.introduction
    if document.slot_refs:
        payload["slot_refs"] = list(document.slot_refs)
    if document.concept_dose_override is not None:
        payload["concept_dose_override"] = document.concept_dose_override.model_dump()
    payload["concepts"] = [concept.ref for concept in document.concepts]
    if document.exercises:
        payload["exercises"] = [_exercise_payload(exercise) for exercise in document.exercises]
    return payload


def load_vocab_pack_order(level_dir: Path, *, required: bool = False) -> VocabPackOrderFile:
    path = level_dir / "vocab_packs.yaml"
    if not path.is_file():
        if required:
            raise ValueError(f"No vocab_packs.yaml found in {level_dir}")
        return VocabPackOrderFile()
    raw_document = load_yaml(path) or {}
    return VocabPackOrderFile.model_validate(raw_document)


def load_vocab_pack_file(path: Path) -> VocabPackDocument:
    raw_document = load_yaml(path) or {}
    try:
        target = infer_target_from_path(path)
    except ValueError:
        target = None
    if target is not None:
        inventory_path = target.track_root / "concepts.yaml"

        def load_resolver():
            paths = inventory_paths(target.track_root)
            if not paths:
                return None
            modified = hash(tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths))
            cached = _TARGET_REFERENCE_CACHE.get(inventory_path)
            if cached is None or cached[0] != modified:
                cached = (modified, course_concept_reference_resolver(load_course_inventory(inventory_path)))
                _TARGET_REFERENCE_CACHE[inventory_path] = cached
            return cached[1]

        resolver = build_read("inventory_reference_resolver", inventory_path, load_resolver)
        if resolver is not None:
            raw_document = resolve_task_authoring_payload(raw_document, resolver)
    return VocabPackDocument.model_validate(raw_document)


def iter_vocab_pack_file_paths(level_dir: Path) -> list[Path]:
    directory = vocab_packs_dir(level_dir)
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.yaml") if path.is_file())


def load_level_vocab_packs(level_dir: Path, *, required: bool = False) -> LevelVocabPacks:
    order_path = level_dir / "vocab_packs.yaml"
    order = load_vocab_pack_order(level_dir, required=required)
    packs: list[VocabPackSource] = []
    for index, pack_id in enumerate(order.vocab_packs, start=1):
        path = vocab_pack_file_path(level_dir, pack_id)
        if not path.is_file():
            raise FileNotFoundError(f"Missing vocab pack file for '{pack_id}': {path}")
        document = load_vocab_pack_file(path)
        packs.append(VocabPackSource(pack_id=pack_id, index=index, path=path, document=document))
    return LevelVocabPacks(level_dir=level_dir, order_path=order_path, order=order, packs=tuple(packs))


def _payload_annotation_refs(value: object) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, list):
        for item in value:
            refs.update(_payload_annotation_refs(item))
        return refs
    if not isinstance(value, dict):
        return refs
    for key, item in value.items():
        if key == "concept_occurrences" and isinstance(item, list):
            refs.update(normalize_course_concept_ref(occ["concept_ref"]) for occ in item)
        if key in {"annotated_text", "expect_annotated_text"} and isinstance(item, str):
            try:
                nodes = parse_annotated_text(item)
            except ValueError:
                continue
            for annotation in collect_annotations(nodes):
                try:
                    refs.add(normalize_course_concept_ref(annotation["ref"]))
                except ValueError:
                    continue
            continue
        refs.update(_payload_annotation_refs(item))
    return refs


def vocab_pack_annotation_refs(
    document: VocabPackDocument,
    inventory=None,
    *,
    level: str | None = None,
    _preparation: PreparationSession | None = None,
) -> set[str]:
    payload = {"exercises": [exercise.model_dump(mode="json", exclude_none=True) for exercise in document.exercises]}
    if inventory is not None:
        if _preparation is not None:
            return _preparation.refs(payload)
        return payload_preparation_refs(inventory, payload, level=level)
    return _payload_annotation_refs(payload)


def spine_taught_refs_by_task(
    ordered_tasks: Iterable[TaskSource],
    *,
    inventory=None,
) -> dict[str, set[str]]:
    """Return cumulative Spine-taught Concept refs after each Task in ``ordered_tasks``."""
    graph = ProviderGraph(inventory) if inventory is not None else None

    def canonical(ref: str) -> str:
        if graph is not None:
            try:
                return graph.resolve_ref(ref)
            except ValueError:
                pass
        return normalize_course_concept_ref(ref)

    cumulative: set[str] = set()
    by_task: dict[str, set[str]] = {}
    for source in ordered_tasks:
        for lesson in source.document.lessons:
            if lesson.type == "core":
                for concept in lesson.concepts:
                    cumulative.add(canonical(concept.ref))
        by_task[source.task_id] = set(cumulative)
    return by_task


def earliest_valid_after_task(
    document: VocabPackDocument,
    ordered_tasks: Iterable[TaskSource],
    *,
    inventory=None,
    level: str | None = None,
    prior_refs: Iterable[str] = (),
    preserve_current_anchor: bool = False,
) -> str | None:
    """Compute the earliest Spine task that satisfies all prerequisites of ``document``.

    When ``preserve_current_anchor`` is True and ``document.after_task`` exists in
    ``ordered_tasks``, returns the later of ``document.after_task`` and the
    earliest prerequisite-satisfying Spine task. Returns ``None`` if a required
    prerequisite is never taught on the Spine.
    """
    tasks = list(ordered_tasks)
    if not tasks:
        return None
    graph = ProviderGraph(inventory, level) if inventory is not None else None
    preparation = PreparationSession(inventory, level) if inventory is not None else None

    def canonical(ref: str) -> str:
        if graph is not None:
            try:
                return graph.resolve_ref(ref)
            except ValueError:
                pass
        return normalize_course_concept_ref(ref)

    support = {canonical(ref) for ref in explicit_support_only_concept_refs(inventory)} if inventory is not None else set()
    baseline = {canonical(ref) for ref in prior_refs} | support
    pack_targets = {canonical(concept.ref) for concept in document.concepts}

    required = {
        canonical(ref)
        for ref in vocab_pack_annotation_refs(document, inventory, level=level, _preparation=preparation)
    }
    if graph is not None:
        for target_ref in pack_targets:
            required.update(canonical(req) for req in graph.prerequisite_refs(target_ref))
    needed_from_spine = required - baseline - pack_targets

    task_index_by_id = {source.task_id: idx for idx, source in enumerate(tasks)}
    min_index = 0
    if preserve_current_anchor and document.after_task in task_index_by_id:
        min_index = task_index_by_id[document.after_task]

    if not needed_from_spine:
        return tasks[min_index].task_id

    cumulative_by_task = spine_taught_refs_by_task(tasks, inventory=inventory)
    for idx, source in enumerate(tasks):
        if idx < min_index:
            continue
        if needed_from_spine <= cumulative_by_task[source.task_id]:
            return source.task_id
    return None


def task_spine_annotation_refs(
    source: TaskSource,
    inventory=None,
    *,
    level: str | None = None,
    _preparation: PreparationSession | None = None,
) -> set[str]:
    refs: set[str] = set()
    for lesson in source.document.lessons:
        if lesson.type in {"perform", "role_play", "listening", "video", "writing", "reading"}:
            payload = lesson.model_dump(mode="json", exclude_none=True)
        else:
            payload = {"exercises": [exercise.model_dump(mode="json", exclude_none=True) for exercise in lesson.exercises]}
        if inventory is not None:
            if _preparation is not None:
                refs.update(_preparation.refs(payload))
            else:
                refs.update(payload_preparation_refs(inventory, payload, level=level))
        else:
            refs.update(_payload_annotation_refs(payload))
    return refs
