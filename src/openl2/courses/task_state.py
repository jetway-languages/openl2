from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .course_project import infer_target_from_path
from .target_authoring import load_course_inventory
from .task_material_text import normalize_course_concept_ref, skill_identity_for_ref
from .repository import LevelRepository
from .task_files import TaskSource


STATUS_DONE = "done"
STATUS_IN_PROGRESS = "in-progress"
STATUS_NOT_STARTED = "not-started"

DONE_THRESHOLDS = {
    "communicative_expression": 1.00,
    "construction": 1.00,
    "morphology": 0.50,
    "syntax": 0.50,
    "clause_linking": 0.50,
    "word_order": 0.50,
    "function_words": 0.50,
    "lexical": 0.20,
}


@dataclass(frozen=True)
class InventoryCoverage:
    name: str
    kind: str
    introduced_count: int
    total_count: int
    fraction: float
    threshold: float
    meets_threshold: bool


@dataclass(frozen=True)
class TaskState:
    task_id: str
    status: str
    unmet_inventory_names: tuple[str, ...]
    inventory_coverage: tuple[InventoryCoverage, ...]


@dataclass(frozen=True)
class LevelState:
    up_to_task_index: int | None
    task_positions_applied: tuple[str, ...]
    introduced_concepts: tuple[str, ...]
    introduced_skills: tuple[str, ...]
    tasks: tuple[TaskState, ...]


def parse_task_position(value: str | int) -> int:
    raw = str(value).strip()
    if raw.isdigit():
        index = int(raw)
    elif len(raw) >= 2 and raw[0].casefold() == "t" and raw[1:].isdigit():
        index = int(raw[1:])
    else:
        raise ValueError(f"Invalid task position: {value}")
    if index <= 0:
        raise ValueError(f"Invalid task position: {value}")
    return index


def _task_summary_records(level_dir: Path) -> list[dict[str, Any]]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return []
    return [
        {
            "id": summary.task_id,
            "outcome": summary.outcome,
            "register": summary.register,
            "concept_refs": list(summary.concept_refs),
        }
        for summary in repository.task_summaries(required=False)
    ]


def _inventory_groups(level_dir: Path) -> list[dict[str, Any]]:
    target = infer_target_from_path(level_dir)
    inventory = load_course_inventory(target.track_root / "concepts.yaml").compile()
    groups: list[dict[str, Any]] = []
    for skill in inventory.skills:
        groups.append(
            {
                "name": skill.name,
                "kind": skill.type,
                "refs": [f"concept:{skill.key}.{concept.key}" for concept in skill.concepts],
            }
        )
    for concept_set in inventory.concept_sets:
        if concept_set.skill is not None:
            continue
        concepts_by_key = {concept.key: concept for concept in inventory.concepts}
        refs_by_kind: dict[str, list[str]] = {}
        for key in concept_set.concepts:
            kind = concepts_by_key[key].kind
            refs_by_kind.setdefault(kind, []).append(f"concept:{key}")
        for kind, refs in refs_by_kind.items():
            groups.append({"name": concept_set.name, "kind": kind, "refs": refs})
    return groups


def _task_sources(level_dir: Path) -> tuple[TaskSource, ...]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return ()
    return repository.load_level_tasks(required=False).tasks


def _introduced_from_tasks(
    task_sources: tuple[TaskSource, ...],
    up_to_task_index: int | None,
) -> tuple[tuple[str, ...], tuple[str, ...], set[str], bool]:
    applied: list[str] = []
    concepts: list[str] = []
    framed_task_ids: set[str] = set()
    for source in task_sources:
        if up_to_task_index is not None and source.index >= up_to_task_index:
            continue
        applied.append(f"T{source.index:03d}")
        framed_task_ids.add(source.task_id)
        for concept in source.document.concepts:
            try:
                concepts.append(normalize_course_concept_ref(concept.ref))
            except ValueError:
                continue
    return tuple(applied), tuple(dict.fromkeys(concepts)), framed_task_ids, bool(framed_task_ids)


def _inventory_coverage(
    group: dict[str, Any],
    introduced_concepts: set[str],
) -> InventoryCoverage:
    name = str(group["name"])
    kind = str(group["kind"])
    refs = list(group["refs"])
    total = len(refs)
    introduced = sum(1 for ref in refs if ref in introduced_concepts)
    fraction = introduced / total if total else 0.0
    threshold = DONE_THRESHOLDS.get(kind, 1.0)
    meets_threshold = total > 0 and fraction >= threshold
    return InventoryCoverage(
        name=name,
        kind=kind,
        introduced_count=introduced,
        total_count=total,
        fraction=fraction,
        threshold=threshold,
        meets_threshold=meets_threshold,
    )


def _task_state(
    task: dict[str, Any],
    inventory_groups: list[dict[str, Any]],
    introduced_concepts: set[str],
    framed_task_ids: set[str],
    has_explicit_task_frame: bool,
) -> TaskState:
    task_id = str(task.get("id") or "")
    task_refs = set(task.get("concept_refs") or [])
    coverages = tuple(
        _inventory_coverage(group, introduced_concepts) for group in inventory_groups if task_refs.intersection(group["refs"])
    )
    unmet = tuple(coverage.name for coverage in coverages if not coverage.meets_threshold)
    implicitly_framed = not has_explicit_task_frame and bool(coverages) and any(coverage.introduced_count > 0 for coverage in coverages)
    if task_id not in framed_task_ids and not implicitly_framed:
        status = STATUS_NOT_STARTED
    elif not unmet and coverages:
        status = STATUS_DONE
    else:
        status = STATUS_IN_PROGRESS
    return TaskState(
        task_id=task_id,
        status=status,
        unmet_inventory_names=unmet,
        inventory_coverage=coverages,
    )


def compute_level_state(level_dir: Path, up_to_task: str | int | None = None) -> LevelState:
    up_to_task_index = parse_task_position(up_to_task) if up_to_task is not None else None
    task_positions_applied, introduced_concepts, framed_task_ids, has_explicit_task_frame = _introduced_from_tasks(
        _task_sources(level_dir),
        up_to_task_index,
    )
    introduced_concept_set = set(introduced_concepts)
    introduced_skills = tuple(dict.fromkeys(skill for ref in introduced_concepts if (skill := skill_identity_for_ref(ref)) is not None))
    groups = _inventory_groups(level_dir)
    tasks = tuple(
        _task_state(task, groups, introduced_concept_set, framed_task_ids, has_explicit_task_frame)
        for task in _task_summary_records(level_dir)
    )
    return LevelState(
        up_to_task_index=up_to_task_index,
        task_positions_applied=task_positions_applied,
        introduced_concepts=introduced_concepts,
        introduced_skills=introduced_skills,
        tasks=tasks,
    )
