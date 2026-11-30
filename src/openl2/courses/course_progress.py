"""Shared inventory, scheduled-target, and verified-introduction projections.

Counts describe authored course plans, never learner attainment. Structural
Concept Sets are composition infrastructure and do not add study targets.
"""
from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, computed_field, model_validator

from .analysis_store import TextLocation
from .compatibility import merge_aliases
from .construction_providers import ProviderGraph
from .exports.compiler import compile_task_teaching_plans
from .inventory_models import explicit_support_only_concept_refs
from .lesson_planning import lesson_address
from .repository import LevelRepository
from .target_load import lesson_target_loads


class ConceptCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inventory_count: int = 0
    background_concept_count: int = 0
    verified_target_count: int | None = Field(default=None, validation_alias=AliasChoices("verified_target_count", "verified_introduction_count"),
        description="Distinct learning targets with compiler-verified introductions, not introduction events.")

    @model_validator(mode="before")
    @classmethod
    def accept_count_alias(cls, value):
        return merge_aliases(value, {"verified_introduction_count": "verified_target_count"})

    @computed_field
    @property
    def verified_introduction_count(self) -> int | None:
        """Deprecated compatibility name; the unit is targets, not teaching events."""
        return self.verified_target_count

    scheduled_target_count: int = 0
    new_target_count: int = 0
    cumulative_target_count: int = 0
    available_target_count: int | None = None
    unscheduled_inventory_count: int = 0
    unverified_target_count: int | None = None
    vocabulary_target_count: int = 0
    expression_target_count: int = 0
    grammar_target_count: int = 0
    other_target_count: int = 0


class ConceptIntroduction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept_ref: str
    level: str
    task_id: str
    lesson_key: str
    lesson_type: str
    lesson_name: str = ""
    title: str
    source_key: str
    origin: str
    status: Literal["verified", "failed", "unresolved"]
    text_location: TextLocation | None = None
    issue_codes: list[str] = Field(default_factory=list)


class LevelProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: str
    state: Literal["not_started", "draft"]
    task_count: int
    lesson_count: int
    counts: ConceptCounts
    scheduled_target_refs: list[str]
    new_target_refs: list[str]
    cumulative_target_refs: list[str]
    available_target_refs: list[str] | None = None
    teaching_status: Literal["not_checked", "checked", "blocked"] = "not_checked"
    diagnostics: list[str] = Field(default_factory=list)


class CourseProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")
    counts: ConceptCounts
    levels: list[LevelProgress]
    introductions: list[ConceptIntroduction] = Field(default_factory=list)
    unscheduled_concept_refs: list[str] = Field(default_factory=list)
    counting_basis: str = "Distinct explicit learning targets; structural templates and incidental decomposition components do not add targets. Available means a compiler-verified introduction, not a semantic review or learner attainment."


def course_progress(course, *, verify_introductions: bool = True, through_level: str | None = None) -> CourseProgress:
    context = course.focus_view.context()
    inventory = context.target_inventory
    graph = ProviderGraph(inventory)
    definitions = {"concept:" + concept.key: concept for concept in inventory.concepts}
    definitions.update({f"concept:{skill.key}.{concept.key}": concept for skill in inventory.skills for concept in skill.concepts})
    support = explicit_support_only_concept_refs(inventory)
    targeted, cumulative, known = set(), set(), set()
    introductions, levels = [], []

    def canonical(ref):
        try:
            return graph.resolve_ref(ref)
        except ValueError:
            return ref

    def counts(refs, *, new, cumulative_refs, available):
        return ConceptCounts(inventory_count=len(definitions), scheduled_target_count=len(refs),
            new_target_count=len(new), cumulative_target_count=len(cumulative_refs),
            available_target_count=len(available) if available is not None else None,
            unverified_target_count=len(set(cumulative_refs) - available) if available is not None else None,
            vocabulary_target_count=sum(getattr(definitions.get(ref), "kind", None) == "lexical" for ref in refs),
            expression_target_count=sum(getattr(definitions.get(ref), "kind", None) == "communicative_expression" for ref in refs),
            grammar_target_count=sum(getattr(definitions.get(ref), "kind", None) == "skill" for ref in refs),
            other_target_count=sum(getattr(definitions.get(ref), "kind", None) not in {"lexical", "communicative_expression", "skill"} for ref in refs))

    chain_blocked = False
    for level in course.level_names:
        level_view = course.level(level)
        sources = LevelRepository(level_view.level_dir).load_level_tasks(required=False).tasks
        loads = lesson_target_loads(sources, inventory=inventory, prior_refs=cumulative)
        refs = {canonical(c.ref) for source in sources for lesson in source.document.lessons
                if lesson.type in {"core", "expansion"} for c in lesson.concepts} - support
        new = refs - cumulative
        cumulative.update(refs)
        targeted.update(refs)
        status, diagnostics = "not_checked", []
        if verify_introductions:
            try:
                compiled = (compile_task_teaching_plans(level_view.context(), sources, prior_refs=frozenset(known))
                    if any(lesson.type in {"core", "expansion"} for source in sources for lesson in source.document.lessons) else ())
                for task in compiled:
                    for lesson in task.task_source.document.lessons:
                        key = lesson_address(task.task_source, lesson).key
                        plan = task.teaching_plan.lesson(key)
                        for step in plan.steps:
                            location = None
                            exercise = next((e for e in getattr(lesson, "exercises", ())
                                if step.unit.source_key == f"{task.task_id}:exercises:{e.id}"), None)
                            if exercise:
                                location = TextLocation(level=level, task_id=task.task_id, lesson_type=lesson.type,
                                    lesson_name=getattr(lesson, "name", ""), exercise_id=exercise.id)
                            for ref in step.unit.introduced_refs:
                                introductions.append(ConceptIntroduction(concept_ref=ref, level=level, task_id=task.task_id,
                                    lesson_key=key, lesson_type=lesson.type, lesson_name=getattr(lesson, "name", ""), title=lesson.title,
                                    source_key=step.unit.source_key, origin=step.unit.origin.value,
                                    status="failed" if step.issues else "verified", text_location=location,
                                    issue_codes=[issue.code for issue in step.issues]))
                        for ref in plan.unresolved_refs:
                            introductions.append(ConceptIntroduction(concept_ref=ref, level=level, task_id=task.task_id,
                                lesson_key=key, lesson_type=lesson.type, lesson_name=getattr(lesson, "name", ""),
                                title=lesson.title, source_key="", origin="unresolved", status="unresolved"))
                        known.update(plan.available_after)
                status = "blocked" if chain_blocked else "checked"
            except (ValueError, KeyError) as error:
                chain_blocked, status = True, "blocked"
                diagnostics.append(str(error))
        available = known & cumulative if verify_introductions else None
        level_inventory = {ref for group in inventory.concept_sets if group.level == level for ref in ("concept:" + key for key in group.concepts)}
        level_counts = counts(refs, new=new, cumulative_refs=cumulative, available=available)
        level_counts.inventory_count = len(level_inventory)
        level_counts.unscheduled_inventory_count = len(level_inventory - targeted - support)
        levels.append(LevelProgress(level=level, state="draft" if sources else "not_started", task_count=len(sources),
            lesson_count=len(loads), counts=level_counts, scheduled_target_refs=sorted(refs), new_target_refs=sorted(new),
            cumulative_target_refs=sorted(cumulative), available_target_refs=sorted(available) if available is not None else None,
            teaching_status=status, diagnostics=diagnostics))
        if level == through_level:
            break
    verified = {item.concept_ref for item in introductions if item.status == "verified"}
    checked_levels = set()
    for row in levels:
        checked_levels.add(row.level)
        verified_here = {item.concept_ref for item in introductions if item.level in checked_levels and item.status == "verified"}
        row.counts.verified_target_count = len(set(row.cumulative_target_refs) & verified_here) if verify_introductions else None
        row.counts.unverified_target_count = len(set(row.cumulative_target_refs) - verified_here) if verify_introductions else None
        local = {"concept:" + key for group in inventory.concept_sets if group.level == row.level for key in group.concepts}
        row.counts.unscheduled_inventory_count = len(local - targeted - support)
        row.counts.background_concept_count = len(local & support)
    scoped_definitions = (
        {
            ref: defn
            for ref, defn in definitions.items()
            if ref in inventory.concept_levels or ref in targeted or ref in support
        }
        if inventory.concept_levels is not None
        else definitions
    )
    unscheduled = set(scoped_definitions) - targeted - support
    overall = counts(targeted, new=targeted, cumulative_refs=targeted, available=known & targeted if verify_introductions else None)
    overall.inventory_count = len(scoped_definitions)
    overall.unscheduled_inventory_count = len(unscheduled)
    overall.background_concept_count = len(support)
    overall.verified_target_count = len(targeted & verified) if verify_introductions else None
    overall.unverified_target_count = len(targeted - verified) if verify_introductions else None
    return CourseProgress(counts=overall, levels=levels, introductions=introductions, unscheduled_concept_refs=sorted(unscheduled))


class LevelProgressSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: str
    state: Literal["not_started", "draft"]
    task_count: int
    lesson_count: int
    counts: ConceptCounts
    teaching_status: Literal["not_checked", "checked", "blocked"]
    diagnostics: list[str] = Field(default_factory=list)


class CourseProgressSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    counts: ConceptCounts
    levels: list[LevelProgressSummary]
    counting_basis: str

    @classmethod
    def from_progress(cls, progress: CourseProgress) -> CourseProgressSummary:
        return cls(counts=progress.counts, counting_basis=progress.counting_basis,
            levels=[LevelProgressSummary.model_validate(row.model_dump(exclude={"scheduled_target_refs", "new_target_refs", "cumulative_target_refs", "available_target_refs"})) for row in progress.levels])
