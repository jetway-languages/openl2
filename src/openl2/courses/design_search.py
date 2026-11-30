"""Search helpers used by the MCP course-design surface."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .context import resolve_level_context
from .inventory_models import normalize_identity_part
from .repository import LevelRepository


def get_text(concept: object) -> str:
    if isinstance(concept, str):
        return concept
    if isinstance(concept, dict):
        return str(concept.get("text") or "")
    return ""


def tokenize(value: str) -> set[str]:
    return {token.casefold() for token in re.findall(r"[\w']+", value, flags=re.UNICODE) if token}


def concept_match_priority(query: str, text: str, ref: str = "") -> int:
    """Rank identity/form matches ahead of incidental matches in metadata."""
    needle = " ".join(query.split()).casefold()
    form = " ".join(text.split()).casefold()
    identity = ref.strip().casefold()
    if not needle:
        return 4
    if needle in {form, identity, identity.removeprefix("concept:")}:
        return 0
    if form.startswith(needle):
        return 1
    if needle in form:
        return 2
    return 3


def find_dependents(level_dir: Path, skill_name: str) -> dict[str, Any]:
    return {
        "tasks": _tasks_linking(level_dir, skill_name),
    }


def candidate_tasks_for_skill(level_dir: Path, skill_name: str, k: int) -> list[dict[str, Any]]:
    skill = _skill_lookup_raw(level_dir, skill_name)
    if skill is None:
        return []
    repo = LevelRepository(level_dir)
    tasks = [
        {
            "id": summary.task_id,
            "outcome": summary.outcome,
            "register": summary.register,
            "concept_refs": list(summary.concept_refs),
            "concept_skill_names": list(summary.concept_skill_names),
        }
        for summary in repo.task_summaries(required=False)
    ]
    if not tasks:
        return []
    scored = [(task, _score_task_for_skill(skill, task)) for task in tasks if isinstance(task, dict)]
    scored.sort(key=lambda item: (-item[1], str(item[0].get("id") or "")))
    out: list[dict[str, Any]] = []
    for task, score in scored[:k]:
        linked = [name for name in task.get("concept_skill_names") or [] if isinstance(name, str)]
        out.append(
            {
                "task_id": str(task.get("id") or ""),
                "outcome": str(task.get("outcome") or ""),
                "concept_refs": task.get("concept_refs") or [],
                "current_skills": linked,
                "skill_count": len(linked),
                "score": round(score, 2),
            }
        )
    return out


def _tasks_linking(level_dir: Path, skill_name: str) -> list[dict[str, Any]]:
    target = skill_name.strip().casefold()
    repo = LevelRepository(level_dir)
    results: list[dict[str, Any]] = []
    for summary in repo.task_summaries():
        linked = list(summary.concept_skill_names)
        if any(name.strip().casefold() == target for name in linked):
            results.append(
                {
                    "id": summary.task_id,
                    "outcome": summary.outcome,
                    "register": summary.register,
                    "concept_refs": list(summary.concept_refs),
                    "skills": linked,
                }
            )
    return results


def _score_task_for_skill(skill: dict[str, Any], task_record: dict[str, Any]) -> float:
    skill_text = " ".join(
        [
            str(skill.get("name", "")),
            *(get_text(concept) for concept in skill.get("concepts") or []),
        ]
    )
    skill_tokens = tokenize(skill_text)
    skill_text_cf = skill_text.casefold()
    task_text = " ".join(str(task_record.get(field) or "") for field in ("id", "outcome", "concept_refs"))
    task_tokens = tokenize(task_text)
    score = float(len(skill_tokens & task_tokens))
    skill_name = str(skill.get("name", "")).casefold()
    if skill_name and skill_name in task_text.casefold():
        score += 12.0
    if skill_text_cf and str(task_record.get("outcome") or "").casefold() in skill_text_cf:
        score += 4.0
    return score


def _skill_lookup_raw(level_dir: Path, name: str) -> dict[str, Any] | None:
    target = name.strip().casefold()
    context = resolve_level_context(level_dir)
    for record in context.skill_records:
        if record.skill_name.strip().casefold() == target:
            return record.skill if isinstance(record.skill, dict) else None
    return None
