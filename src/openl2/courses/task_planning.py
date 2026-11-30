from __future__ import annotations

from pathlib import Path
from typing import Any

from .context import resolve_level_context
from .task_state import STATUS_DONE, STATUS_IN_PROGRESS, STATUS_NOT_STARTED
from .models import OpenTaskCandidate, TaskContext
from .repository import LevelRepository


MAX_CANDIDATE_CONCEPTS = 50


def _task_summary_records(level_dir: Path) -> list[dict[str, Any]]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return []
    return [
        {
            "id": summary.task_id,
            "outcome": summary.outcome,
            "register": summary.register,
            "concept_skill_names": list(summary.concept_skill_names),
            "concept_refs": list(summary.concept_refs),
        }
        for summary in repository.task_summaries(required=False)
    ]


def _skill_index(level_dir: Path) -> dict[str, dict[str, Any]]:
    return {record.skill_name: record.skill for record in resolve_level_context(level_dir).skill_records if record.skill_name}


def _task_context(task: dict[str, Any], skill_index: dict[str, dict[str, Any]]) -> TaskContext:
    concept_skills = [skill_index[name] for name in task.get("concept_skill_names") or [] if isinstance(name, str) and name in skill_index]
    return TaskContext(
        task_id=str(task.get("id") or ""),
        task_record=task,
        concept_skills=concept_skills,
    )


def open_task_window(
    tasks: list[dict[str, Any]],
    skill_index: dict[str, dict[str, Any]],
    introduced_concepts: set[str],
    introduced_skills: set[str],
    prior_sources: list[Any],
    max_open: int = 5,
    excluded_task_ids: set[str] | None = None,
) -> list[OpenTaskCandidate]:
    excluded = excluded_task_ids or set()
    open_tasks: list[OpenTaskCandidate] = []
    for task in tasks:
        task_id = str(task.get("id") or "")
        if not task_id or task_id in excluded:
            continue
        context = _task_context(task, skill_index)
        task_refs = [ref for ref in task.get("concept_refs") or [] if isinstance(ref, str)]
        candidates = [ref for ref in task_refs if ref not in introduced_concepts]
        if not candidates:
            continue
        open_tasks.append(OpenTaskCandidate(task_context=context, candidate_concepts=candidates))
        if len(open_tasks) >= max_open:
            break
    return open_tasks


def minimum_new_concepts_for_open_tasks(open_tasks: list[OpenTaskCandidate]) -> int:
    if not open_tasks:
        return 0
    return max(1, min(3, len(open_tasks[0].candidate_concepts)))


def _task_status(candidate: OpenTaskCandidate, introduced_concepts: set[str]) -> str:
    all_refs = [ref for ref in candidate.task_context.task_record.get("concept_refs") or [] if isinstance(ref, str)]
    if all_refs and all(ref in introduced_concepts for ref in all_refs):
        return STATUS_DONE
    if any(ref in introduced_concepts for ref in all_refs):
        return STATUS_IN_PROGRESS
    return STATUS_NOT_STARTED


def describe_task_material_candidates(
    level_dir: Path,
    task_position: int,
    introduced_concepts: set[str],
    introduced_skills: set[str],
) -> dict[str, Any]:
    tasks = _task_summary_records(level_dir)
    skills = _skill_index(level_dir)
    open_tasks = open_task_window(tasks, skills, introduced_concepts, introduced_skills, prior_sources=[], max_open=10)
    if not open_tasks:
        raise ValueError("No open task candidates for this material slot")
    selected = next(
        (candidate for candidate in open_tasks if _task_status(candidate, introduced_concepts) == STATUS_NOT_STARTED),
        open_tasks[0],
    )
    concept_skill_names = [str(skill.get("name") or "") for skill in selected.task_context.concept_skills]
    candidates = list(selected.candidate_concepts)
    capped = candidates[:MAX_CANDIDATE_CONCEPTS]
    return {
        "material_id": f"T{task_position:03d}",
        "task_id": selected.task_context.task_id,
        "concept_skill_names": concept_skill_names,
        "eligible_skill_names": concept_skill_names,
        "candidate_skill_names": concept_skill_names,
        "candidate_concepts": capped,
        "total_unique_candidate_concepts": len(candidates),
        "max_candidate_concepts": MAX_CANDIDATE_CONCEPTS,
        "was_limited": len(candidates) > len(capped),
    }


def describe_task_selection_pool(
    level_dir: Path,
    task_position: int,
    introduced_concepts: set[str],
    introduced_skills: set[str],
) -> dict[str, Any]:
    tasks = _task_summary_records(level_dir)
    skills = _skill_index(level_dir)
    open_tasks = open_task_window(tasks, skills, introduced_concepts, introduced_skills, prior_sources=[], max_open=10)
    candidate_tasks = []
    for candidate in open_tasks:
        concepts = list(candidate.candidate_concepts)
        capped = concepts[:MAX_CANDIDATE_CONCEPTS]
        candidate_tasks.append(
            {
                "task_id": candidate.task_context.task_id,
                "status": _task_status(candidate, introduced_concepts),
                "candidate_concepts": capped,
                "candidate_concept_count": len(capped),
                "total_unique_candidate_concepts": len(concepts),
            }
        )
    return {"pool_kind": "open", "candidate_tasks": candidate_tasks}
