from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..concept_occurrences import ConceptOccurrence
from ..context import SkillRecord
from ..inventory_models import TargetCourseInventory
from ..level_files import LevelOutcome
from ..task_files import IntegrativeLessonModality, TaskMedia, TaskRegister, TaskSource
from ..task_material_text import ConceptCatalog

if TYPE_CHECKING:
    from ..teaching_plan import TaskTeachingPlan


@dataclass(frozen=True)
class ExportAnnotation:
    ref: str
    surface: str


@dataclass(frozen=True)
class ExportMaterial:
    text: str
    annotated_text: str
    annotations: tuple[ExportAnnotation, ...]
    concept_occurrences: tuple[ConceptOccurrence, ...] = ()


@dataclass(frozen=True)
class ConceptSource:
    source_kind: str
    source_key: str
    text: str
    annotated_text: str
    surface: str
    all_refs: tuple[str, ...]
    explanation: str = ""
    setting: str = ""
    cue: str = ""
    prompt: str = ""
    response: str = ""
    concept_occurrences: tuple[ConceptOccurrence, ...] = ()

    @property
    def has_roleplay(self) -> bool:
        return bool(self.prompt or self.cue)


@dataclass(frozen=True)
class CompiledConcept:
    ref: str
    skill: str
    concept: str
    skill_type: str
    support_only: bool
    teaching: str
    kind: str
    sources: tuple[ConceptSource, ...] = ()
    concept_key: str = ""
    skill_key: str | None = None
    sense: str | None = None
    pos: str | None = None
    realizes_concept: str | None = None

    @property
    def source_keys(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(source.source_key for source in self.sources))


@dataclass(frozen=True)
class CompiledTask:
    task_id: str
    index: int
    outcome: str
    register: TaskRegister
    source_path: Path
    task_source: TaskSource
    concepts: tuple[CompiledConcept, ...]
    media: tuple[TaskMedia, ...] = ()
    level_outcome_refs: tuple[str, ...] = ()
    integrative_modalities: tuple[IntegrativeLessonModality, ...] = ()
    prior_teaching: dict[str, frozenset[str]] = field(default_factory=dict)
    preparation_by_source: dict[str, frozenset[str]] = field(default_factory=dict)
    prerequisites_by_ref: dict[str, frozenset[str]] = field(default_factory=dict)
    teaching_plan: TaskTeachingPlan | None = None

    @property
    def concept_refs(self) -> tuple[str, ...]:
        return tuple(concept.ref for concept in self.concepts)

    @property
    def concept_by_ref(self) -> dict[str, CompiledConcept]:
        return {concept.ref: concept for concept in self.concepts}


@dataclass(frozen=True)
class CompiledLevel:
    level_dir: Path
    framework: str
    language: str
    level: str
    validation_closure: str
    skills: tuple[dict[str, Any], ...]
    skill_records: tuple[SkillRecord, ...]
    shard_paths: tuple[Path, ...]
    concept_catalog: ConceptCatalog
    support_policy: dict[str, dict[str, str]]
    tasks: tuple[CompiledTask, ...]
    target_inventory: TargetCourseInventory
    level_outcomes: tuple[LevelOutcome, ...] = ()
    exercise_source: str = "course"
    proficiency_range: tuple[float, float] | None = None

    @property
    def task_by_id(self) -> dict[str, CompiledTask]:
        return {task.task_id: task for task in self.tasks}
