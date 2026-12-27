"""Read-only, cross-Skill review of compiled introduction evidence."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from openl2.courses.build_session import build_read
from openl2.courses.exercise_preview import ExercisePreview, PreviewField, preview_exercise
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.lesson_planning import annotation_refs_in_payload, compile_lesson_schedule
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.teaching_plan import resolve_task_introduction_units
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.audit_tools import _context, _workspace
from openl2.mcp.payloads import WireModel
from openl2.mcp.review_tools import DeclaredTeachingTarget

PROGRESSION_BOUNDARY = (
    "Whole-track introduction evidence in compiled lesson order; resolved units within each lesson, "
    "followed by any additional authored presentations. Includes lexical and utterance/scenario fallbacks. "
    "This is not an individual learner session or proof of mastery. Earlier introduction means an earlier "
    "source exists, not that its explanation adequately teaches the dependency. Surface annotations cannot "
    "identify every assumption in prose. Explanations remain in the authored instruction language; no "
    "L1 adaptation, sentence translation, cloze prompts or missing explanations are generated. "
    "Read pages in order and retain cross-Skill findings; use prior_item_offset to reread earlier evidence."
)


class PriorIntroduction(WireModel):
    ref: str
    text: str | None = None
    status: Literal["earlier_introduction", "support_only", "no_earlier_introduction"]
    prior_item_offset: int | None = None
    source_key: str | None = None


class PresentationProgressionItem(WireModel):
    offset: int
    level: str
    lesson_order: int
    lesson_id: str
    title: str
    outcome: str
    source_path: str
    source_key: str
    origin: Literal["presentation", "utterance", "learner scenario", "lexical fallback", "additional presentation", "unresolved"]
    lesson_introduction: str | None = None
    markdown: str
    teaching_targets: list[DeclaredTeachingTarget]
    assumed_concepts: list[PriorIntroduction]


class PresentationProgressionResponse(WireModel):
    course: str
    track: str
    levels: list[str]
    instruction_language: str
    content_hash: str
    boundary: str
    items: list[PresentationProgressionItem]
    total: int
    offset: int
    limit: int
    returned: int
    next_offset: int | None = None
    mutated: Literal[False] = False


def render_presentation_progression(
    course: str,
    track: str = "",
    through_level: str = "",
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=50)] = 20,
    expected_content_hash: str = "",
) -> PresentationProgressionResponse:
    """Review teaching across all Skills in compiled course lesson order.

    Defaults to the whole track. through_level includes that level and every
    earlier declared level. Includes resolved fallbacks, extra presentations
    and unresolved targets. Read every page in order; retain prior findings.
    On subsequent pages pass content_hash as expected_content_hash to reject
    changed source. Prior-source offsets support rereading, not mastery claims.
    No learner translations, new prose or semantic passing verdicts are generated.
    """
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("offset must be nonnegative and limit must be between 1 and 50")
    workspace = _workspace(course, "all", track)
    context = _context(course, workspace, "all")
    content_hash = course_authoring_content_hash(workspace.course_dir)
    if expected_content_hash and expected_content_hash != content_hash:
        raise ValueError("Course source changed; restart progression review at offset 0")
    levels = list(workspace.level_names)
    through = through_level.strip().lower()
    if through:
        if through not in levels:
            raise ValueError(f"Unknown through_level {through_level!r}; available levels: {levels}")
        levels = levels[:levels.index(through) + 1]

    # Resolution and prior-introduction tracking depend on all earlier items.
    # Compute them once per read-only snapshot, including when requesting the last page.
    items = build_read(
        "presentation_progression", (workspace.course_dir, content_hash, tuple(levels)),
        lambda: _progression_items(workspace, levels, content_hash),
    )
    if course_authoring_content_hash(workspace.course_dir) != content_hash:
        raise ValueError("Course source changed during rendering; retry progression review")
    page = [item.model_copy(deep=True) for item in items[offset:offset + limit]]
    return PresentationProgressionResponse(
        course=context["course"], track=context["track"], levels=levels,
        instruction_language=workspace.instruction_language, content_hash=content_hash,
        boundary=PROGRESSION_BOUNDARY, items=page, total=len(items), offset=offset, limit=limit,
        returned=len(page), next_offset=offset + len(page) if offset + len(page) < len(items) else None,
    )


def _progression_items(
    workspace: CourseWorkspace, levels: list[str], content_hash: str,
) -> list[PresentationProgressionItem]:
    items: list[PresentationProgressionItem] = []
    earlier: dict[str, tuple[int, str]] = {}
    lesson_base = 0
    for level in levels:
        # Pages in the same read-only build must refer to the same evidence.
        # Rebuilding per page retains a separate set of indexes for each copy.
        compiled = build_read(
            "presentation_level_export", (workspace.course_dir, content_hash, level),
            lambda level=level: compile_level_export(workspace.level(level).context()),
        )
        catalog = compiled.concept_catalog
        resolutions = {task.task_id: resolve_task_introduction_units(task) for task in compiled.tasks}
        schedule = compile_lesson_schedule(task.task_source for task in compiled.tasks)
        for scheduled in schedule:
            lesson = scheduled.lesson
            if lesson.type != "core":
                continue
            source = scheduled.source
            lesson_refs = {concept.ref for concept in lesson.concepts}
            resolution = resolutions[source.task_id]
            represented: set[str] = set()

            def append_item(
                source_key: str, origin: str, refs: list[str], surface_refs: list[str], markdown: str,
            ) -> None:
                targets = [DeclaredTeachingTarget(
                    ref=ref, text=catalog.get(ref, {}).get("concept"),
                    kind=catalog.get(ref, {}).get("kind"),
                    sense=catalog.get(ref, {}).get("concept_sense") or None,
                    skill=catalog.get(ref, {}).get("skill") or None,
                ) for ref in refs]
                assumed = []
                for ref in dict.fromkeys(surface_refs):
                    if ref in refs:
                        continue
                    previous = earlier.get(ref)
                    assumed.append(PriorIntroduction(
                        ref=ref, text=catalog.get(ref, {}).get("concept"),
                        status="earlier_introduction" if previous else (
                            "support_only" if catalog.get(ref, {}).get("support_only") else "no_earlier_introduction"
                        ),
                        prior_item_offset=previous[0] if previous else None,
                        source_key=previous[1] if previous else None,
                    ))
                item = PresentationProgressionItem(
                    offset=len(items), level=level, lesson_order=lesson_base + scheduled.course_order,
                    lesson_id=scheduled.address.key, title=lesson.title, outcome=source.document.outcome,
                    source_path=str(source.path), source_key=source_key, origin=origin,
                    lesson_introduction=lesson.introduction, markdown=markdown,
                    teaching_targets=targets, assumed_concepts=assumed,
                )
                items.append(item)
                if origin != "unresolved":
                    for ref in refs:
                        earlier.setdefault(ref, (item.offset, source_key))

            for unit in resolution.units:
                refs = [ref for ref in unit.introduced_refs if ref in lesson_refs]
                if not refs:
                    continue
                represented.add(unit.source_key)
                fields = [PreviewField(label="Example", text=unit.text)]
                if unit.explanation:
                    fields.append(PreviewField(label="Explanation", text=unit.explanation, format="inline_code"))
                else:
                    fields.append(PreviewField(label="Explanation", text="Not authored.", source="unavailable"))
                for label, value in (("Setting", unit.setting), ("Cue", unit.cue), ("Prompt", unit.prompt), ("Response", unit.response)):
                    if value:
                        fields.append(PreviewField(label=label, text=value, audience="reviewer"))
                # Explicit occurrences may describe prior teaching rather than
                # this task's targets, so they need not be in unit.surface_refs.
                surface_refs = [*unit.surface_refs, *unit.prerequisite_refs,
                                *(occurrence.concept_ref for occurrence in unit.concept_occurrences)]
                append_item(unit.source_key, unit.origin.value, refs, surface_refs,
                            ExercisePreview(title="Introduction", fields=fields).markdown(unit.source_key))

            # Keep repeated/unselected presentations visible: the resolver picks
            # first teaching sources, whereas the exporter retains these too.
            exercise_indexes = {id(exercise): index for index, exercise in enumerate(source.document.exercises, start=1)}
            for exercise in lesson.exercises:
                if exercise.type != "presentation":
                    continue
                key = f"{source.task_id}:exercises:{exercise.id or f'E{exercise_indexes[id(exercise)]:03d}'}"
                if key in represented:
                    continue
                append_item(key, "additional presentation", list(exercise.presentation_concepts),
                            sorted(annotation_refs_in_payload(exercise.model_dump(mode="json"))),
                            preview_exercise(exercise).markdown(key))
            unresolved = [ref for ref in resolution.unresolved_refs if ref in lesson_refs]
            if unresolved:
                append_item(f"{scheduled.address.key}:unresolved", "unresolved", unresolved, [],
                            "### Missing introduction\n\nNo introduction source resolved for these teaching targets.")
        lesson_base += len(schedule)
    return items
