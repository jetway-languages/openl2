"""Lesson-addressing and deterministic course schedule planning.

Tasks are the capability spine; lessons are the authored and scheduled units.
This module is deliberately runtime-neutral so MCP authoring, audits, exports,
and Jetway sync can agree on lesson identity and order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from pathlib import Path
from typing import Literal

from .construction_providers import ProviderGraph
from .course_project import explicit_levels, infer_target_from_path
from .inventory_storage import load_inventory
from .preparation import PreparationSession, payload_preparation_refs
from .repository import LevelRepository
from .task_files import TaskLesson, TaskSource
from .task_material_text import collect_annotations, normalize_course_concept_ref, parse_annotated_text

LessonType = Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"]


def prior_level_target_refs(level_dir: Path) -> set[str]:
    """Declared earlier targets for scheduling/counting, never evidence of teaching."""
    target = infer_target_from_path(level_dir)
    refs: set[str] = set()
    for level in explicit_levels(target.track_root, target.metadata):
        if level == target.level:
            break
        for source in LevelRepository(target.track_root / level).load_level_tasks().tasks:
            refs.update(concept.ref for concept in source.document.concepts)
    return refs


@dataclass(frozen=True)
class LessonAddress:
    task_id: str
    type: LessonType
    name: str = ""

    @property
    def key(self) -> str:
        return (
            f"{self.task_id}#{self.type}:{self.name}"
            if self.type in {"listening", "video", "writing", "reading"}
            else f"{self.task_id}#{self.type}"
        )


@dataclass(frozen=True)
class ScheduledLesson:
    source: TaskSource
    lesson: TaskLesson
    address: LessonAddress
    course_order: int


def lesson_address(source: TaskSource, lesson: TaskLesson) -> LessonAddress:
    return LessonAddress(
        task_id=source.task_id,
        type=lesson.type,
        name=lesson.name if lesson.type in {"listening", "video", "writing", "reading"} else "",
    )


def resolve_lesson(sources: Iterable[TaskSource], address: LessonAddress) -> tuple[TaskSource, TaskLesson]:
    for source in sources:
        if source.task_id != address.task_id:
            continue
        for lesson in source.document.lessons:
            candidate = lesson_address(source, lesson)
            if candidate.type == address.type and candidate.name == address.name:
                return source, lesson
        raise KeyError(f"Lesson not found: {address.key}")
    raise KeyError(f"BackgroundJob not found: {address.task_id}")


def annotation_refs_in_payload(value: object) -> set[str]:
    refs: set[str] = set()
    if isinstance(value, list):
        for item in value:
            refs.update(annotation_refs_in_payload(item))
        return refs
    if not isinstance(value, dict):
        return refs
    for key, item in value.items():
        if key == "concept_occurrences" and isinstance(item, list):
            refs.update(normalize_course_concept_ref(occurrence["concept_ref"]) for occurrence in item)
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
        refs.update(annotation_refs_in_payload(item))
    return refs


def lesson_annotation_refs(lesson: TaskLesson, inventory=None, *, level=None, _preparation=None) -> set[str]:
    if lesson.type in {"perform", "role_play", "listening", "video", "writing", "reading"}:
        payload = lesson.model_dump(mode="json", exclude_none=True)
    else:
        payload = {"exercises": [exercise.model_dump(mode="json", exclude_none=True) for exercise in lesson.exercises]}
    if inventory is not None:
        if _preparation is not None:
            return _preparation.refs(payload)
        return payload_preparation_refs(inventory, payload, level=level)
    return annotation_refs_in_payload(payload)


def task_annotation_refs(source: TaskSource, inventory=None, *, level=None, _preparation=None) -> set[str]:
    return set().union(*(lesson_annotation_refs(lesson, inventory, level=level, _preparation=_preparation) for lesson in source.document.lessons))


def compile_lesson_schedule(
    sources: Iterable[TaskSource],
    *,
    prior_refs: Iterable[str] | None = None,
    inventory=None,
) -> list[ScheduledLesson]:
    ordered_sources = list(sources)
    level = None
    if ordered_sources and ordered_sources[0].path.is_file():
        target = infer_target_from_path(ordered_sources[0].path.parent.parent)
        level = target.level
        if inventory is None:
            inventory = load_inventory(target.track_root).compile()
    if prior_refs is None:
        prior_refs = _earlier_level_refs(ordered_sources)
    preparation = PreparationSession(inventory, level) if inventory is not None else None
    scheduled_pairs: list[tuple[TaskSource, TaskLesson]] = [
        (source, lesson)
        for source in ordered_sources
        for lesson in source.document.lessons
    ]
    scheduled_pairs = _order_by_lesson_dependencies(scheduled_pairs, set(prior_refs), inventory=inventory, level=level, _preparation=preparation)
    return [
        ScheduledLesson(
            source=source,
            lesson=lesson,
            address=lesson_address(source, lesson),
            course_order=index,
        )
        for index, (source, lesson) in enumerate(scheduled_pairs, start=1)
    ]


class LessonScheduleError(ValueError):
    def __init__(self, cycles: list[tuple[str, ...]]) -> None:
        self.cycles = cycles
        super().__init__("Lesson prerequisite cycle: " + "; ".join(" -> ".join(cycle) for cycle in cycles))


def _order_by_lesson_dependencies(
    pairs: list[tuple[TaskSource, TaskLesson]], prior_refs: set[str], *, inventory=None, level=None, _preparation=None,
) -> list[tuple[TaskSource, TaskLesson]]:
    """Preserve authored lesson order and verify prerequisite edges have no cycles."""
    keys = [lesson_address(source, lesson).key for source, lesson in pairs]
    predecessors: dict[str, set[str]] = {key: set() for key in keys}
    providers: dict[str, str] = {}
    graph = ProviderGraph(inventory, level) if inventory is not None else None
    previous_main: str | None = None
    for key, (_source, lesson) in zip(keys, pairs, strict=True):
        if previous_main is not None:
            predecessors[key].add(previous_main)
        previous_main = key
        if lesson.type == "core":
            for concept in lesson.concepts:
                providers.setdefault(normalize_course_concept_ref(concept.ref), key)
    for key, (_source, lesson) in zip(keys, pairs, strict=True):
        required = lesson_annotation_refs(lesson, inventory, level=level, _preparation=_preparation)
        if graph and lesson.type == "core":
            for concept in lesson.concepts:
                required.update(graph.prerequisite_refs(normalize_course_concept_ref(concept.ref)))
        for ref in required:
            provider = providers.get(ref)
            if ref not in prior_refs and provider is not None and provider != key:
                predecessors[key].add(provider)

    remaining = {key: set(refs) for key, refs in predecessors.items()}
    cycles: list[tuple[str, ...]] = []
    while remaining:
        try:
            TopologicalSorter({key: sorted(refs) for key, refs in remaining.items()}).prepare()
            break
        except CycleError as error:
            cycle = tuple(error.args[1][:-1])
            cycles.append(cycle)
            removed = set(cycle)
            remaining = {key: refs - removed for key, refs in remaining.items() if key not in removed}
    if cycles:
        raise LessonScheduleError(cycles)

    positions = {key: index for index, key in enumerate(keys)}
    dependents: dict[str, list[str]] = {key: [] for key in keys}
    for key, refs in predecessors.items():
        for ref in refs:
            dependents[ref].append(key)
    ready: list[int] = []
    for key, refs in predecessors.items():
        if not refs:
            heappush(ready, positions[key])
    result = []
    while ready:
        index = heappop(ready)
        result.append(pairs[index])
        for key in dependents[keys[index]]:
            predecessors[key].remove(keys[index])
            if not predecessors[key]:
                heappush(ready, positions[key])
    return result


def _earlier_level_refs(sources: list[TaskSource]) -> set[str]:
    if not sources or not sources[0].path.is_file():
        return set()
    return prior_level_target_refs(sources[0].path.parent.parent)


def prior_teaching_by_lesson(
    sources: Iterable[TaskSource],
    *,
    prior_refs: Iterable[str] | None = None,
    inventory=None,
) -> dict[str, frozenset[str]]:
    sources = list(sources)
    learned = set(_earlier_level_refs(sources) if prior_refs is None else prior_refs)
    result: dict[str, frozenset[str]] = {}
    for scheduled in compile_lesson_schedule(sources, prior_refs=learned, inventory=inventory):
        result[scheduled.address.key] = frozenset(learned)
        if scheduled.lesson.type == "core":
            learned.update(concept.ref for concept in scheduled.lesson.concepts)
    return result
