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

LessonType = Literal["core", "perform", "role_play", "expansion", "listening", "video", "writing", "reading"]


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
            if self.type in {"expansion", "listening", "video", "writing", "reading"}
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
        name=lesson.name if lesson.type in {"expansion", "listening", "video", "writing", "reading"} else "",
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


def expansion_recruitment_context(source: TaskSource, downstream_sources: Iterable[TaskSource]) -> list[dict]:
    downstream = list(downstream_sources)
    context: list[dict] = []
    for lesson_index, expansion in enumerate(source.document.lessons, start=1):
        if expansion.type != "expansion":
            continue
        target_refs = {normalize_course_concept_ref(concept.ref) for concept in expansion.concepts}
        downstream_uses: list[dict] = []
        recruited_refs: set[str] = set()
        for candidate in downstream:
            for downstream_lesson_index, lesson in enumerate(candidate.document.lessons, start=1):
                used_refs = target_refs & lesson_annotation_refs(lesson)
                if not used_refs:
                    continue
                recruited_refs.update(used_refs)
                downstream_uses.append(
                    {
                        "task_id": candidate.task_id,
                        "lesson_index": downstream_lesson_index,
                        "lesson_type": lesson.type,
                        "concept_refs": sorted(used_refs),
                    }
                )
        context.append(
            {
                "lesson_index": lesson_index,
                "name": expansion.name,
                "concept_refs": sorted(target_refs),
                "has_downstream_recruitment": bool(downstream_uses),
                "concepts_without_downstream_recruitment": sorted(target_refs - recruited_refs),
                "downstream_uses": downstream_uses,
            }
        )
    return context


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
    annotation_refs_by_task = {source.task_id: task_annotation_refs(source, inventory, level=level, _preparation=preparation) for source in ordered_sources}
    task_positions = {source.task_id: position for position, source in enumerate(ordered_sources)}
    gap_loads = [0] * len(ordered_sources)
    placements: list[tuple[int, int, TaskSource, TaskLesson]] = []
    expansions: list[tuple[int, int, TaskSource, TaskLesson]] = []
    for source in ordered_sources:
        release_position = task_positions[source.task_id]
        for expansion in source.document.expansion_lessons:
            target_refs = {normalize_course_concept_ref(concept.ref) for concept in expansion.concepts}
            deadline_position = next(
                (
                    position
                    for position, candidate in enumerate(ordered_sources)
                    if position > release_position and target_refs & annotation_refs_by_task[candidate.task_id]
                ),
                len(ordered_sources),
            )
            expansions.append((deadline_position, release_position, source, expansion))

    # Assign each expansion to the least-loaded legal gap. Processing the
    # earliest downstream-use deadlines first preserves hard prerequisites;
    # balancing the remaining legal gaps prevents unrecruited expansions from
    # collapsing into a level-end tail when earlier positions are available.
    for deadline_position, release_position, source, expansion in sorted(
        expansions,
        key=lambda item: (item[0], item[2].index, item[3].name),
    ):
        gap_position = min(
            range(release_position, deadline_position),
            key=lambda position: (gap_loads[position], position),
        )
        gap_loads[gap_position] += 1
        placements.append((gap_position, deadline_position, source, expansion))

    expansions_by_gap: dict[int, list[tuple[int, TaskSource, TaskLesson]]] = {}
    for gap_position, deadline_position, source, expansion in placements:
        expansions_by_gap.setdefault(gap_position, []).append((deadline_position, source, expansion))

    scheduled_pairs: list[tuple[TaskSource, TaskLesson]] = []
    for task_position, source in enumerate(ordered_sources):
        scheduled_pairs.extend((source, lesson) for lesson in source.document.lessons if lesson.type != "expansion")
        scheduled_pairs.extend(
            (expansion_source, expansion)
            for _deadline, expansion_source, expansion in sorted(
                expansions_by_gap.get(task_position, []),
                key=lambda item: (item[0], item[1].index, item[2].name),
            )
        )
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
    """Preserve the preferred spacing wherever prerequisite edges permit it.

    Core/practice order is fixed. Expansions may move, but stay after their own
    task's main lessons and before every lesson which consumes their targets.
    """
    keys = [lesson_address(source, lesson).key for source, lesson in pairs]
    predecessors: dict[str, set[str]] = {key: set() for key in keys}
    providers: dict[str, str] = {}
    graph = ProviderGraph(inventory, level) if inventory is not None else None
    last_main: dict[str, str] = {}
    previous_main: str | None = None
    for key, (source, lesson) in zip(keys, pairs, strict=True):
        if lesson.type != "expansion":
            if previous_main is not None:
                predecessors[key].add(previous_main)
            previous_main = key
            last_main[source.task_id] = key
        if lesson.type in {"core", "expansion"}:
            for concept in lesson.concepts:
                providers.setdefault(normalize_course_concept_ref(concept.ref), key)
    for key, (source, lesson) in zip(keys, pairs, strict=True):
        if lesson.type == "expansion" and source.task_id in last_main:
            predecessors[key].add(last_main[source.task_id])
        required = lesson_annotation_refs(lesson, inventory, level=level, _preparation=_preparation)
        if graph and lesson.type in {"core", "expansion"}:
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
        if scheduled.lesson.type in {"core", "expansion"}:
            learned.update(concept.ref for concept in scheduled.lesson.concepts)
    return result
