"""Persistent coordination state for live task-refactor sessions."""

from __future__ import annotations

import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import audit_checks
from .repository import write_yaml_atomic

SESSION_VERSION = 3
SESSION_ID_RE = re.compile(r"^tr_[0-9a-f]{12}$")
TASK_OPERATION_NAMES = frozenset(
    {
        "create_task",
        "rename_task",
        "set_task_outcome",
        "set_task_register",
        "set_task_level_outcomes",
        "set_integrative_lesson_modalities",
        "delete_task",
        "move_task",
        "update_lesson_targets",
        "move_lesson_targets",
        "update_exercise_targets",
        "add_lesson_exercise",
        "replace_lesson_exercise",
        "reorder_lesson_exercise",
        "replace_task_lessons",
        "replace_media_lesson",
        "set_exercise_occurrences",
        "set_turn_occurrences",
        "set_refactor_text_analysis",
        "move_expansion_lesson",
        "rehome_lesson_targets",
    }
)
ARC_OPERATION_NAMES = frozenset(
    {
        "create_task",
        "rename_task",
        "set_task_outcome",
        "set_task_register",
        "set_task_level_outcomes",
        "set_integrative_lesson_modalities",
        "delete_task",
        "move_task",
        "update_lesson_targets",
        "move_lesson_targets",
        "replace_task_lessons",
        "replace_media_lesson",
        "set_exercise_occurrences",
        "set_turn_occurrences",
        "set_core_lesson",
        "set_perform_lesson",
        "set_role_play_lesson",
        "add_expansion_lesson",
        "edit_expansion_lesson",
        "remove_expansion_lesson",
        "move_expansion_lesson",
        "rehome_lesson_targets",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_dir(course_dir: Path) -> Path:
    return course_dir / audit_checks.AUDITS_DIRNAME / audit_checks.CACHE_DIRNAME / "task_refactors"


def _session_path(course_dir: Path, refactor_id: str) -> Path:
    if not SESSION_ID_RE.fullmatch(refactor_id.strip()):
        raise ValueError("Invalid task refactor id")
    return _session_dir(course_dir) / f"{refactor_id.strip()}.yaml"


class TaskRefactorSession(BaseModel):
    """Strongly typed persisted state for one active coordinated refactor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[SESSION_VERSION] = SESSION_VERSION
    refactor_id: str = Field(pattern=SESSION_ID_RE.pattern)
    course: str = Field(min_length=1)
    track: str = Field(min_length=1)
    level: str = Field(min_length=1)
    status: Literal["active"]
    started_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)
    operation_count: int = Field(ge=0)
    affected_task_ids: tuple[str, ...] = ()
    affected_check_ids: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    requires_arc_audit: bool = False
    baseline_error_keys: tuple[str, ...] = ()
    last_operation: str = ""

    @field_validator("refactor_id", "course", "track", "level", "started_at", "updated_at", "last_operation")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("affected_task_ids")
    @classmethod
    def normalize_string_set(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted({value.strip() for value in values if value.strip()}))

    @field_validator("baseline_error_keys")
    @classmethod
    def preserve_error_identity(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        # An uncovered span's whitespace is source evidence. Trimming the key
        # turns unchanged debt into a new error after session persistence.
        return tuple(sorted({value for value in values if value.strip()}))

    @field_validator("affected_check_ids")
    @classmethod
    def normalize_check_ids(cls, value: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        return {
            scope.strip(): tuple(sorted({check_id.strip() for check_id in check_ids if check_id.strip()}))
            for scope, check_ids in sorted(value.items())
            if scope.strip() and check_ids
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "TaskRefactorSession":
        if document.get("version") != SESSION_VERSION:
            raise ValueError("Unsupported task refactor session version")
        return cls.model_validate(document)

    def to_document(self) -> dict[str, Any]:
        document = self.model_dump(mode="json")
        if not self.last_operation:
            document.pop("last_operation")
        return document


def _load_path(path: Path) -> TaskRefactorSession:
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError(f"BackgroundJob refactor session must be a mapping: {path}")
    session = TaskRefactorSession.from_document(document)
    if session.refactor_id != path.stem:
        raise ValueError(f"BackgroundJob refactor id does not match its filename: {path}")
    return session


def load(course_dir: Path, refactor_id: str) -> TaskRefactorSession:
    path = _session_path(course_dir, refactor_id)
    if not path.is_file():
        raise KeyError(f"Unknown task refactor id '{refactor_id}'")
    return _load_path(path)


def begin(
    course_dir: Path,
    *,
    course: str,
    track: str,
    level: str,
    baseline_error_keys: list[str],
) -> TaskRefactorSession:
    directory = _session_dir(course_dir)
    if directory.is_dir():
        for path in sorted(directory.glob("tr_*.yaml")):
            active = _load_path(path)
            if active.status == "active" and active.level == level and active.track == track:
                return active
    for _attempt in range(100):
        refactor_id = f"tr_{secrets.token_hex(6)}"
        path = _session_path(course_dir, refactor_id)
        if not path.exists():
            break
    else:
        raise RuntimeError("Could not generate a unique task refactor id")
    now = _utc_now()
    session = TaskRefactorSession(
        refactor_id=refactor_id,
        course=course,
        track=track,
        level=level,
        status="active",
        started_at=now,
        updated_at=now,
        operation_count=0,
        affected_task_ids=(),
        affected_check_ids={},
        requires_arc_audit=False,
        baseline_error_keys=tuple(sorted(set(baseline_error_keys))),
    )
    write_yaml_atomic(path, session.to_document())
    return session


def require_active(
    course_dir: Path,
    refactor_id: str,
    *,
    course: str,
    track: str,
    level: str,
) -> TaskRefactorSession:
    session = load(course_dir, refactor_id)
    if session.status != "active":
        raise ValueError(f"BackgroundJob refactor '{refactor_id}' is not active")
    expected = (course or session.course, track, level)
    actual = (session.course, session.track, session.level)
    if actual != expected:
        raise ValueError(
            f"BackgroundJob refactor '{refactor_id}' belongs to course='{session.course}', track='{session.track}', level='{session.level}'"
        )
    return session


def record_operation(
    course_dir: Path,
    session: TaskRefactorSession,
    *,
    operation_name: str,
    task_ids: set[str],
    requires_arc_audit: bool | None = None,
    affected_checks: audit_checks.AuditCheckIds | None = None,
    operation_count: int = 1,
) -> TaskRefactorSession:
    merged_checks = {scope: set(check_ids) for scope, check_ids in session.affected_check_ids.items()}
    for scope, check_ids in (affected_checks or {}).items():
        merged_checks.setdefault(scope, set()).update(check_ids)
    updated = TaskRefactorSession(
        refactor_id=session.refactor_id,
        course=session.course,
        track=session.track,
        level=session.level,
        status="active",
        started_at=session.started_at,
        updated_at=_utc_now(),
        operation_count=session.operation_count + operation_count,
        affected_task_ids=tuple(sorted(set(session.affected_task_ids) | {task_id for task_id in task_ids if task_id})),
        affected_check_ids={scope: tuple(sorted(check_ids)) for scope, check_ids in sorted(merged_checks.items()) if check_ids},
        requires_arc_audit=(session.requires_arc_audit or operation_name in ARC_OPERATION_NAMES or bool(requires_arc_audit)),
        baseline_error_keys=session.baseline_error_keys,
        last_operation=operation_name,
    )
    write_yaml_atomic(_session_path(course_dir, session.refactor_id), updated.to_document())
    return updated


def close(course_dir: Path, refactor_id: str) -> None:
    path = _session_path(course_dir, refactor_id)
    if path.is_file():
        path.unlink()
    directory = path.parent
    if directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
