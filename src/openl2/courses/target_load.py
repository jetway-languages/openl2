"""One definition of lesson load for validation and authoring surfaces."""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from .construction_providers import ProviderGraph
from .inventory_models import explicit_support_only_concept_refs
from .lesson_planning import LessonScheduleError, compile_lesson_schedule, lesson_address
from .task_material_text import normalize_course_concept_ref


class JointIntroduction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exercise_id: str
    target_refs: list[str]


class LessonTargetLoad(BaseModel):
    model_config = ConfigDict(extra="forbid")
    new_target_refs: list[str] = Field(default_factory=list)
    review_target_refs: list[str] = Field(default_factory=list)
    support_target_refs: list[str] = Field(default_factory=list)
    joint_introductions: list[JointIntroduction] = Field(default_factory=list)

    @property
    def new_target_count(self) -> int:
        return len(self.new_target_refs)

    @property
    def review_target_count(self) -> int:
        return len(self.review_target_refs)


def lesson_target_loads(sources, *, inventory=None, prior_refs: Iterable[str] = ()) -> dict[str, LessonTargetLoad]:
    """Count explicit Concept targets once; decomposition never creates targets.

    Joint presentations describe teaching evidence, not a discount on load.
    Invalid schedules retain authored-order diagnostics; schedule validation
    remains responsible for reporting their prerequisite cycles.
    """
    sources = list(sources)
    graph = ProviderGraph(inventory) if inventory is not None else None

    def canonical(ref: str) -> str:
        if graph is not None:
            try:
                return graph.resolve_ref(ref)
            except ValueError:
                pass  # Unknown refs are independently rejected by source validation.
        return normalize_course_concept_ref(ref)

    support = (
        {canonical(ref) for ref in explicit_support_only_concept_refs(inventory)}
        if inventory
        else set()
    )
    learned = {canonical(ref) for ref in prior_refs}
    try:
        ordered = [(item.source, item.lesson) for item in compile_lesson_schedule(sources, prior_refs=learned, inventory=inventory)]
    except LessonScheduleError:
        ordered = [(source, lesson) for source in sources for lesson in source.document.lessons]
    result = {}
    for source, lesson in ordered:
        load = LessonTargetLoad()
        if lesson.type in {"core", "expansion"}:
            refs = list(dict.fromkeys(canonical(concept.ref) for concept in lesson.concepts))
            load.support_target_refs = [ref for ref in refs if ref in support]
            load.review_target_refs = [ref for ref in refs if ref not in support and ref in learned]
            load.new_target_refs = [ref for ref in refs if ref not in support and ref not in learned]
            presented: set[str] = set()
            for index, exercise in enumerate(lesson.exercises, 1):
                targets = list(dict.fromkeys(canonical(ref) for ref in getattr(exercise, "presentation_concepts", ())))
                introduced = [ref for ref in targets if ref in load.new_target_refs and ref not in presented]
                presented.update(introduced)
                if len(introduced) > 1:
                    load.joint_introductions.append(JointIntroduction(exercise_id=exercise.id or f"E{index:03d}", target_refs=introduced))
            learned.update(load.new_target_refs)
        result[lesson_address(source, lesson).key] = load
    return result
