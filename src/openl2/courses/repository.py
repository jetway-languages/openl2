from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import yaml

from .build_session import build_read
from .course_project import infer_target_from_path
from .io import invalidate_yaml_cache, load_yaml, write_yaml_atomic
from .level_files import LevelCriteriaPatch, LevelExitCriteria, LevelOutcome, level_exit_criteria_payload
from .proficiency_scale import validate_proficiency_range
from .support import (
    PROGRESSION_SUPPORT_MODES,
    PROGRESSION_SUPPORT_STAGES,
    SOURCE_SUPPORT_SURFACES,
    TRANSLATION_SUPPORT_VALUES,
)
from .target_authoring import (
    load_course_inventory,
    render_task_authoring_payload,
    resolve_task_authoring_payload,
)
from .task_files import (
    LevelTasks,
    TaskDocument,
    TaskOrderFile,
    load_level_tasks,
    load_task_file,
    load_task_order,
    task_document_payload,
    task_file_path,
)
from .vocab_packs import (
    LevelVocabPacks,
    VocabPackDocument,
    VocabPackOrderFile,
    load_level_vocab_packs,
    load_vocab_pack_file,
    load_vocab_pack_order,
    vocab_pack_document_payload,
    vocab_pack_file_path,
)


class LevelRepository:
    def __init__(self, level_dir: Path) -> None:
        self.level_dir = Path(level_dir).resolve()

    @property
    def tasks_path(self) -> Path:
        return self.level_dir / "tasks.yaml"

    @property
    def level_path(self) -> Path:
        return self.level_dir / "level.yaml"

    def load_task_order(self, *, required: bool = False) -> TaskOrderFile:
        return load_task_order(self.level_dir, required=required)

    def load_level_tasks(self, *, required: bool = False) -> LevelTasks:
        return build_read("level_tasks", (self.level_dir, required),
                          lambda: load_level_tasks(self.level_dir, required=required))

    def task_summaries(self, *, required: bool = False):
        return self.load_level_tasks(required=required).summaries()

    def save_task_order(self, task_ids: list[str]) -> None:
        order = TaskOrderFile.model_validate({"tasks": task_ids})
        write_yaml_atomic(self.tasks_path, order.model_dump(exclude_none=True))

    def task_file_path(self, task_id: str) -> Path:
        return task_file_path(self.level_dir, task_id)

    def load_task_file_document(self, task_id: str) -> TaskDocument:
        return load_task_file(self.task_file_path(task_id))

    def save_task_file_document(self, document: TaskDocument | dict[str, Any]) -> Path:
        task_document = TaskDocument.model_validate(document) if isinstance(document, dict) else document
        path = self.task_file_path(task_document.task)
        payload = task_document_payload(task_document)
        from .target_authoring import (
            load_course_inventory,
            render_task_authoring_payload,
            resolve_task_authoring_payload,
        )

        target = infer_target_from_path(self.level_dir)
        source = load_course_inventory(target.track_root / "concepts.yaml")
        previous = self.load_task_file_document(task_document.task) if path.exists() else None
        legacy = {e.id: e.analysis for e in previous.exercises} if previous else {}
        if any(e.analysis is not None and e.analysis != legacy.get(e.id) for e in task_document.exercises):
            raise ValueError("New linguistic facts must use apply_text_analysis_correction; inline analysis is legacy read compatibility only")
        payload = render_task_authoring_payload(resolve_task_authoring_payload(payload, source), source)
        write_yaml_atomic(path, payload)
        return path

    def delete_task_file(self, task_id: str) -> Path | None:
        path = self.task_file_path(task_id)
        if not path.is_file():
            return None
        path.unlink()
        invalidate_yaml_cache(path)
        return path

    @property
    def vocab_packs_path(self) -> Path:
        return self.level_dir / "vocab_packs.yaml"

    def load_vocab_pack_order(self, *, required: bool = False) -> VocabPackOrderFile:
        return load_vocab_pack_order(self.level_dir, required=required)

    def load_level_vocab_packs(self, *, required: bool = False) -> LevelVocabPacks:
        return build_read(
            "level_vocab_packs",
            (self.level_dir, required),
            lambda: load_level_vocab_packs(self.level_dir, required=required),
        )

    def save_vocab_pack_order(self, pack_ids: list[str]) -> None:
        if not pack_ids:
            if self.vocab_packs_path.is_file():
                self.vocab_packs_path.unlink()
                invalidate_yaml_cache(self.vocab_packs_path)
            return
        order = VocabPackOrderFile.model_validate({"vocab_packs": pack_ids})
        write_yaml_atomic(self.vocab_packs_path, order.model_dump(exclude_none=True))

    def vocab_pack_file_path(self, pack_id: str) -> Path:
        return vocab_pack_file_path(self.level_dir, pack_id)

    def load_vocab_pack_file_document(self, pack_id: str) -> VocabPackDocument:
        return load_vocab_pack_file(self.vocab_pack_file_path(pack_id))

    def save_vocab_pack_file_document(self, document: VocabPackDocument | dict[str, Any]) -> Path:
        pack_document = VocabPackDocument.model_validate(document) if isinstance(document, dict) else document
        path = self.vocab_pack_file_path(pack_document.pack)
        payload = vocab_pack_document_payload(pack_document)
        target = infer_target_from_path(self.level_dir)
        source = load_course_inventory(target.track_root / "concepts.yaml")
        payload = render_task_authoring_payload(resolve_task_authoring_payload(payload, source), source)
        write_yaml_atomic(path, payload)
        return path

    def delete_vocab_pack_file(self, pack_id: str) -> Path | None:
        path = self.vocab_pack_file_path(pack_id)
        if not path.is_file():
            return None
        path.unlink()
        invalidate_yaml_cache(path)
        return path

    def load_exit_criteria(self) -> dict[str, Any]:
        raw_document = self.load_level_document()
        criteria = raw_document.get("exit_criteria")
        if criteria is None:
            return {}
        if not isinstance(criteria, dict):
            raise ValueError(f"{self.level_path}: exit_criteria must be a mapping")
        return level_exit_criteria_payload(LevelExitCriteria.model_validate(criteria))

    def save_level_outcomes(self, outcomes: list[LevelOutcome] | tuple[LevelOutcome, ...]) -> Path:
        raw_document = self.load_level_document()
        criteria = raw_document.get("exit_criteria")
        if criteria is None:
            criteria = {}
        if not isinstance(criteria, dict):
            raise ValueError(f"{self.level_path}: exit_criteria must be a mapping")
        updated_criteria = dict(criteria)
        updated_criteria.pop("can_do", None)
        updated_criteria["outcomes"] = [outcome.model_dump(mode="python") for outcome in outcomes]
        raw_document["exit_criteria"] = level_exit_criteria_payload(LevelExitCriteria.model_validate(updated_criteria))
        write_yaml_atomic(self.level_path, raw_document)
        return self.level_path

    def update_level_criteria(self, patch: LevelCriteriaPatch) -> Path:
        raw_document = self.load_level_document()
        criteria = self.load_exit_criteria()
        criteria.update(patch.model_dump(mode="python", exclude_unset=True, by_alias=True))
        raw_document["exit_criteria"] = level_exit_criteria_payload(LevelExitCriteria.model_validate(criteria))
        write_yaml_atomic(self.level_path, raw_document)
        return self.level_path

    def load_level_document(self) -> dict[str, Any]:
        if not self.level_path.is_file():
            return {}
        raw_document = load_yaml(self.level_path) or {}
        return raw_document if isinstance(raw_document, dict) else {}

    def load_proficiency_range(self) -> tuple[float, float] | None:
        raw_range = self.load_level_document().get("proficiency_range")
        if raw_range is None:
            return None
        return validate_proficiency_range(raw_range, source=f"{self.level_path}: proficiency_range")

    def load_support_policy(self) -> dict[str, dict[str, str]]:
        raw_support = self.load_level_document().get("support")
        if raw_support is None:
            return {}
        if not isinstance(raw_support, dict):
            raise ValueError(f"{self.level_path}: support must be a mapping")

        support: dict[str, dict[str, str]] = {}
        for policy_key, raw_policy in raw_support.items():
            if not isinstance(raw_policy, dict):
                raise ValueError(f"{self.level_path}: support.{policy_key} must be a mapping")
            if policy_key in SOURCE_SUPPORT_SURFACES:
                translation = raw_policy.get("translation")
                if translation is None:
                    continue
                self._validate_translation_support(translation, f"support.{policy_key}.translation")
                support[policy_key] = {"translation": translation}
                continue
            if policy_key in PROGRESSION_SUPPORT_STAGES:
                resolved_modes: dict[str, str] = {}
                for mode, translation in raw_policy.items():
                    if mode not in PROGRESSION_SUPPORT_MODES:
                        allowed_modes = ", ".join(sorted(PROGRESSION_SUPPORT_MODES))
                        raise ValueError(
                            f"{self.level_path}: support.{policy_key}.{mode} is not supported; expected one of: {allowed_modes}"
                        )
                    self._validate_translation_support(translation, f"support.{policy_key}.{mode}")
                    resolved_modes[mode] = translation
                support[policy_key] = resolved_modes
                continue
            allowed_keys = ", ".join(sorted((*SOURCE_SUPPORT_SURFACES, *PROGRESSION_SUPPORT_STAGES)))
            raise ValueError(f"{self.level_path}: support.{policy_key} is not supported; expected one of: {allowed_keys}")
        return support

    def _validate_translation_support(self, value: object, field: str) -> None:
        if value not in TRANSLATION_SUPPORT_VALUES:
            allowed_values = ", ".join(sorted(TRANSLATION_SUPPORT_VALUES))
            raise ValueError(f"{self.level_path}: {field} must be one of: {allowed_values}")
