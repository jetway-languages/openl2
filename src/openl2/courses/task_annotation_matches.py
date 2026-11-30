"""Task adapters and persisted source records for annotation-match review."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from pathlib import Path
from typing import Iterator, Literal

from pydantic import Field, model_validator
from yaml import YAMLError

from .annotation_matches import (
    AnnotationExclusion,
    AnnotationMatch,
    AnnotationMatchReview,
    AnnotationReviewUnit,
    AnnotationSource,
    ReviewModel,
    ReviewText,
    exclusion_record_revision,
    find_annotation_matches,
    reviewed_matches,
)
from .context import LevelContext
from .io import load_yaml
from .task_files import TaskScriptTurn, TaskSource, load_level_tasks
from .task_material_text import ConceptCatalog, build_context_concept_catalog

EXCLUSIONS_FILENAME = "annotation_exclusions.yaml"


class AnnotationExclusionFile(ReviewModel):
    version: Literal[1] = 1
    exclusions: list[AnnotationExclusion] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_records(self) -> AnnotationExclusionFile:
        if len({record.exclusion_id for record in self.exclusions}) != len(self.exclusions):
            raise ValueError("Duplicate annotation exclusion ID")
        if len({record.match.match_id for record in self.exclusions}) != len(self.exclusions):
            raise ValueError("Duplicate annotation exclusion for one match")
        return self


def load_annotation_exclusions(level_dir: Path) -> list[AnnotationExclusion]:
    path = level_dir / EXCLUSIONS_FILENAME
    if not path.exists():
        return []
    try:
        records = AnnotationExclusionFile.model_validate(load_yaml(path)).exclusions
    except YAMLError as error:
        raise ValueError(f"Invalid annotation exclusion source: {error}") from error
    # Source is version-controlled and may be edited outside this process. Derive
    # the record revision from its contents instead of trusting a saved hash.
    return [record.model_copy(update={"revision": exclusion_record_revision(record)}) for record in records]


@dataclass(frozen=True)
class TaskReviewUnit:
    unit: AnnotationReviewUnit
    location: str
    details: dict[str, object]


def _turn_content(turn: TaskScriptTurn) -> ReviewText:
    learner = turn.role.strip().casefold() == "learner"
    return ReviewText(
        role=turn.role,
        field="expect" if learner else "text",
        text=turn.expect if learner else turn.text,
        annotated_text=turn.expect_annotated_text if learner else turn.annotated_text,
        concept_occurrences=turn.concept_occurrences,
    )


def task_review_units(source: TaskSource) -> Iterator[TaskReviewUnit]:
    for lesson_index, lesson in enumerate(source.document.lessons, start=1):
        if lesson.type in {"role_play", "video"}:
            continue  # Role Play has no scripted target-language turn fields.
        if lesson.type == "reading":
            fields = lesson.annotated_fields()
            blocks = [ReviewText(role="reading", field="text", text=block.text, annotated_text=block.validation_annotated_text(),
                concept_occurrences=block.concept_occurrences) for _, block in fields]
            for (key, block), content in zip(fields, blocks, strict=True):
                yield _review_unit(
                    AnnotationSource(task_id=source.task_id, lesson_type="reading", lesson_name=lesson.name, block_id=key, field="text"),
                    content, blocks, f"{source.path}#reading:{lesson.name}.{key}",
                    {"material_kind": "reading", "lesson_name": lesson.name, "block_id": key},
                )
            continue
        if lesson.type == "writing":
            blocks = [ReviewText(role="support", field="text", text=block.text, annotated_text=block.annotated_text,
                                 concept_occurrences=block.concept_occurrences) for block in lesson.support_blocks]
            for block, content in zip(lesson.support_blocks, blocks, strict=True):
                yield _review_unit(
                    AnnotationSource(task_id=source.task_id, lesson_type="writing", lesson_name=lesson.name, block_id=block.id, field="text"),
                    content, blocks, f"{source.path}#writing:{lesson.name}.support_blocks[{block.id}]",
                    {"material_kind": "writing", "lesson_name": lesson.name, "block_id": block.id},
                )
            continue
        if lesson.type == "listening":
            dialogue = [ReviewText(role=cue.speaker, field="text", text=cue.text, annotated_text=cue.annotated_text,
                                  concept_occurrences=cue.concept_occurrences) for cue in lesson.cues]
            for cue, content in zip(lesson.cues, dialogue, strict=True):
                yield _review_unit(
                    AnnotationSource(task_id=source.task_id, lesson_type="listening", lesson_name=lesson.name, cue_id=cue.id, field="text"),
                    content, dialogue, f"{source.path}#listening:{lesson.name}.cues[{cue.id}]",
                    {"material_kind": "listening", "lesson_name": lesson.name, "cue_id": cue.id},
                )
            continue
        name = lesson.name if lesson.type == "expansion" else None
        if lesson.type == "perform":
            scenario = lesson.scenario
            dialogue = [_turn_content(turn) for turn in scenario.turns]
            for turn_index, content in enumerate(dialogue, start=1):
                address = AnnotationSource(
                    task_id=source.task_id,
                    lesson_type="perform",
                    scenario_id=scenario.id,
                    fallback_index=None if scenario.id else 1,
                    turn_index=turn_index,
                    field=content.field,
                )
                location = f"{source.path}#scenarios[1].turns[{turn_index}]"
                if content.field == "expect":
                    location += ".expect"
                yield _review_unit(
                    address,
                    content,
                    dialogue,
                    location,
                    {
                        "material_kind": "scenario",
                        "scenario_index": 1,
                        "turn_index": turn_index,
                    },
                )
            continue
        for exercise_index, exercise in enumerate(lesson.exercises, start=1):
            base_location = f"{source.path}#lessons[{lesson_index}].exercises[{exercise_index}]"
            details = {"exercise_type": exercise.type, "exercise_index": exercise_index}
            content = ReviewText(
                role="learner", field="text", text=exercise.text, annotated_text=exercise.annotated_text,
                concept_occurrences=exercise.concept_occurrences,
            )
            address = AnnotationSource(
                task_id=source.task_id,
                lesson_type=lesson.type,
                lesson_name=name,
                exercise_id=exercise.id,
                fallback_index=None if exercise.id else exercise_index,
                field="text",
            )
            yield _review_unit(address, content, [content], base_location, {**details, "material_kind": "exercise"})


def _review_unit(
    address: AnnotationSource, content: ReviewText, surrounding: list[ReviewText], location: str, details: dict[str, object]
) -> TaskReviewUnit:
    learner = content.role.strip().casefold() == "learner"
    return TaskReviewUnit(
        unit=AnnotationReviewUnit(source=address, content=content, surrounding_text=surrounding),
        location=location,
        details={
            **details,
            "task_id": address.task_id,
            "role": "learner" if learner else "nonlearner",
            "field": content.field,
            "closure_role": "learner_target" if learner else "partner_context",
            "text_preview": (content.text or content.annotated_text or "")[:160],
        },
    )


def collect_task_annotation_matches(sources: list[TaskSource], catalog: ConceptCatalog) -> list[AnnotationMatch]:
    matches = [
        match for source in sources for adapter in task_review_units(source) for match in find_annotation_matches(adapter.unit, catalog)
    ]
    if len({match.match_id for match in matches}) != len(matches):
        raise ValueError("Annotation match source is ambiguous; fix duplicate task, lesson, exercise, or scenario IDs first")
    return matches


def inspect_annotation_matches(context: LevelContext) -> list[AnnotationMatchReview]:
    sources = list(load_level_tasks(context.level_dir, required=True).tasks)
    matches = collect_task_annotation_matches(sources, build_context_concept_catalog(context))
    return reviewed_matches(matches, load_annotation_exclusions(context.level_dir))


@contextmanager
def annotation_exclusion_lock(level_dir: Path) -> Iterator[None]:
    lock_dir = level_dir / ".cache"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / "annotation-exclusions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
