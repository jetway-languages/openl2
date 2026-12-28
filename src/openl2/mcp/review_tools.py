"""Read-only, bounded material review using the local viewer's representation."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.audit_checks import walkthrough_targets
from openl2.courses.exercise_preview import (
    REVIEW_BOUNDARY,
    build_exercise_preview_context,
    preview_exercise,
    preview_integrative_lesson,
)
from openl2.courses.inventory_models import ConceptKind
from openl2.courses.repository import LevelRepository
from openl2.courses.task_material_text import build_context_concept_catalog
from openl2.mcp.audit_tools import _context, _workspace
from openl2.mcp.payloads import WireModel


class DeclaredTeachingTarget(WireModel):
    ref: str
    text: str | None = None
    kind: ConceptKind | None = None
    sense: str | None = None
    skill: str | None = None


class MaterialReviewerMetadata(WireModel):
    declared_teaching_targets: list[DeclaredTeachingTarget]


class MaterialReviewItem(WireModel):
    level: str
    task_id: str
    pack_id: str | None = None
    lesson: str
    exercise_id: str | None = None
    lesson_introduction: str | None = None
    markdown: str
    reviewer_metadata: MaterialReviewerMetadata | None = None


class MaterialReviewResponse(WireModel):
    course: str
    track: str
    levels: list[str]
    boundary: str
    items: list[MaterialReviewItem]
    total: int
    offset: int
    limit: int
    returned: int
    next_offset: int | None = None
    mutated: Literal[False] = False


def render_course_material(
    course: str,
    level: str = "",
    track: str = "",
    task_id: str = "",
    exercise_id: str = "",
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=50)] = 20,
    pack_id: str = "",
) -> MaterialReviewResponse:
    """Review authored exercises and integrative lessons as functional Markdown.

    Uses the same rendering as the local viewer. Pass level='all' for a track,
    task_id for one task or pack_id for one optional vocabulary pack.
    Add exercise_id for one exercise. Pages
    follow authored order. Reviewers can distinguish authored and inferred
    spans from projected blanks, where an application may choose other words.
    Try a short meaning cue and check which form the learner must supply.
    """
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("offset must be nonnegative and limit must be between 1 and 50")
    if task_id and pack_id:
        raise ValueError("Choose a task or a vocabulary pack")
    if exercise_id and not (task_id or pack_id):
        raise ValueError("exercise_id requires task_id or pack_id")
    workspace = _workspace(course, level, track)
    context = _context(course, workspace, level)
    focus_context = workspace.level(workspace.focus).context()
    inventory = focus_context.target_inventory
    analysis_store = AnalysisStore(workspace.course_dir)
    catalog = build_context_concept_catalog(focus_context)
    levels = list(workspace.level_names) if level.strip().lower() in {"all", "course"} else [workspace.focus]
    items: list[MaterialReviewItem] = []
    total = 0

    def on_page() -> bool:
        # Count every match for pagination and lookup errors. Building a preview
        # can require analysis of the owner's full lesson, so defer it until here.
        nonlocal total
        total += 1
        return offset < total <= offset + limit

    def metadata(refs: list[str]) -> MaterialReviewerMetadata:
        return MaterialReviewerMetadata(declared_teaching_targets=[
            DeclaredTeachingTarget(
                ref=ref, text=catalog.get(ref, {}).get("concept"),
                kind=catalog.get(ref, {}).get("kind"),
                sense=catalog.get(ref, {}).get("concept_sense") or None,
                skill=catalog.get(ref, {}).get("skill") or None,
            ) for ref in refs
        ])

    matched_owners = 0
    for level_name in levels:
        repo = LevelRepository(workspace.level(level_name).level_dir)
        if pack_id:
            for pack in repo.load_level_vocab_packs().packs:
                if pack_id != pack.pack_id:
                    continue
                matched_owners += 1
                doc = pack.document
                pack_ctx = None
                for index, exercise in enumerate(doc.exercises):
                    key = exercise.id or f"legacy:vocab_pack:{index}"
                    if (not exercise_id or exercise_id == key) and on_page():
                        if pack_ctx is None:
                            pack_ctx = build_exercise_preview_context(
                                walkthrough_targets(doc, inventory), doc.exercises, inventory=inventory,
                                analysis_store=analysis_store, level=level_name, pack_id=pack_id,
                            )
                        items.append(MaterialReviewItem(
                            level=level_name, task_id="", pack_id=pack_id, lesson="vocab_pack",
                            exercise_id=key, lesson_introduction=doc.introduction,
                            markdown=preview_exercise(exercise, context=pack_ctx).markdown(key),
                            reviewer_metadata=metadata(exercise.presentation_concepts) if exercise.type == "presentation" else None,
                        ))
            continue
        sources = repo.load_level_tasks(required=False).tasks
        for source in sources:
            if task_id and task_id not in {source.task_id, source.task_id.rsplit(".", 1)[-1]}:
                continue
            matched_owners += 1
            preview_ctx = None
            for lesson in source.document.lessons:
                lesson_key = f"{lesson.type}:{lesson.name}" if lesson.type in {"listening", "video", "writing", "reading"} else lesson.type
                if lesson.type == "core":
                    for index, exercise in enumerate(lesson.exercises):
                        key = exercise.id or f"legacy:{lesson_key}:{index}"
                        if exercise_id and key != exercise_id:
                            continue
                        if not on_page():
                            continue
                        if preview_ctx is None:
                            core_exercises = [
                                ex for ls in source.document.lessons if ls.type == "core" for ex in ls.exercises
                            ]
                            preview_ctx = build_exercise_preview_context(
                                [{"ref": c.ref} for c in source.document.concepts],
                                core_exercises,
                                inventory=inventory,
                                analysis_store=analysis_store,
                                level=level_name, task_id=source.task_id,
                            )
                        items.append(MaterialReviewItem(
                            level=level_name, task_id=source.task_id, lesson=lesson_key,
                            exercise_id=key, lesson_introduction=lesson.introduction,
                            markdown=preview_exercise(exercise, context=preview_ctx).markdown(key),
                            reviewer_metadata=metadata(exercise.presentation_concepts) if exercise.type == "presentation" else None,
                        ))
                elif not exercise_id and on_page():
                    review = preview_integrative_lesson(lesson)
                    assert review is not None
                    items.append(MaterialReviewItem(
                        level=level_name, task_id=source.task_id, lesson=lesson_key,
                        markdown=review.markdown(lesson_key),
                    ))
    if pack_id and matched_owners != 1:
        raise KeyError(f"Expected one pack {pack_id!r}, found {matched_owners}. Specify the level and full ID.")
    if task_id and not matched_owners:
        raise KeyError(f"Unknown task {task_id!r}")
    if task_id and matched_owners > 1:
        raise ValueError(f"Task {task_id!r} is ambiguous; specify its level or full ID")
    if exercise_id and not total:
        raise KeyError(f"Unknown exercise {exercise_id!r} in {task_id or pack_id!r}")
    return MaterialReviewResponse(
        course=context["course"], track=context["track"], levels=levels, boundary=REVIEW_BOUNDARY,
        items=items, total=total, offset=offset, limit=limit, returned=len(items),
        next_offset=offset + len(items) if offset + len(items) < total else None,
    )
