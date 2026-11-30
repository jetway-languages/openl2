"""Shared introduction sources, teaching order, and validated preparation.

Draft plans retain invalid sources for inspection. Only successful teaching
steps establish preparation; publication validation remains a separate gate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from .analysis_store import AnalysisStore, TextLocation
from .annotation_validation import AnnotationIssue, validate_annotation
from .concept_occurrences import ConceptOccurrence
from .construction_matching import Resolver
from .context import resolve_course_root
from .course_project import STRICT_CLOSURE
from .lesson_planning import compile_lesson_schedule, lesson_address, prior_level_target_refs
from .linguistic_analysis import TextAnalyzer
from .task_files import PresentationExercise
from .task_material_text import collect_annotations, normalize_course_concept_ref, parse_annotated_text

if TYPE_CHECKING:
    from .exports.models import CompiledConcept, CompiledLevel, CompiledTask, ConceptSource


class IntroductionOrigin(str, Enum):
    PRESENTATION = "presentation"
    UTTERANCE = "utterance"
    SCENARIO = "learner scenario"
    LEXICAL = "lexical fallback"


@dataclass(frozen=True)
class IntroductionUnit:
    source_key: str
    text: str
    introduced_refs: tuple[str, ...]
    surface_refs: tuple[str, ...]
    origin: IntroductionOrigin
    annotated_text: str = ""
    explanation: str = ""
    setting: str = ""
    cue: str = ""
    prompt: str = ""
    response: str = ""
    concept_occurrences: tuple[ConceptOccurrence, ...] = ()
    prerequisite_refs: tuple[str, ...] = ()

    @property
    def assumed_refs(self) -> tuple[str, ...]:
        introduced = set(self.introduced_refs)
        return tuple(dict.fromkeys([*(ref for ref in self.surface_refs if ref not in introduced), *self.prerequisite_refs]))


@dataclass(frozen=True)
class IntroductionResolution:
    units: tuple[IntroductionUnit, ...]
    unresolved_refs: tuple[str, ...]


@dataclass(frozen=True)
class _SourceCandidate:
    source_key: str
    text: str
    annotated_text: str
    source_kind: str
    surface_refs: tuple[str, ...]
    explanation: str
    setting: str
    cue: str
    prompt: str
    response: str
    concept_occurrences: tuple[ConceptOccurrence, ...] = ()


def resolve_introduction_units(level: CompiledLevel, task: CompiledTask) -> IntroductionResolution:
    return resolve_task_introduction_units(task)


def resolve_task_introduction_units(task: CompiledTask) -> IntroductionResolution:
    if task.teaching_plan is not None:
        return task.teaching_plan.resolution
    return _resolve_task_introduction_units(task)


def _resolve_task_introduction_units(task: CompiledTask) -> IntroductionResolution:
    # A source in another lesson cannot serve as this lesson's introduction.
    exercises = {id(exercise): index for index, exercise in enumerate(task.task_source.document.exercises, start=1)}
    units: list[IntroductionUnit] = []
    unresolved: list[str] = []
    owned: set[str] = set()
    for lesson in task.task_source.document.lessons:
        if lesson.type not in {"core", "expansion"}:
            continue
        refs = {concept.ref for concept in lesson.concepts}
        concepts = tuple(concept for concept in task.concepts if concept.ref in refs)
        if not concepts:
            continue
        keys = {f"{task.task_id}:exercises:{exercise.id or f'E{exercises[id(exercise)]:03d}'}" for exercise in lesson.exercises}
        scoped = replace(task, concepts=tuple(replace(concept, sources=tuple(
            source for source in concept.sources
            if source.source_key in keys or (lesson.type == "core" and source.source_kind == "scenario")
        )) for concept in concepts))
        resolution = _resolve_owned_introduction_units(scoped, task.prior_teaching.get(lesson_address(task.task_source, lesson).key, frozenset()))
        units.extend(resolution.units)
        unresolved.extend(resolution.unresolved_refs)
        owned.update(refs)
    # Compiled standalone fixtures/clients may not carry lesson ownership.
    if not owned:
        return _resolve_owned_introduction_units(task)
    unresolved.extend(ref for ref in task.concept_refs if ref not in owned)
    return IntroductionResolution(tuple(units), tuple(unresolved))


def _resolve_owned_introduction_units(task: CompiledTask, prior_refs: frozenset[str] = frozenset()) -> IntroductionResolution:
    task_ref_order = {ref: index for index, ref in enumerate(task.concept_refs)}
    candidates = _source_candidates(task)
    candidates_by_key = {(candidate.source_key, candidate.source_kind): candidate for candidate in candidates}
    explicitly_introduced: set[str] = set()
    units: list[IntroductionUnit] = []

    for exercise_index, exercise in enumerate(task.task_source.document.exercises, start=1):
        if not isinstance(exercise, PresentationExercise):
            continue
        source_key = f"{task.task_id}:exercises:{exercise.id or f'E{exercise_index:03d}'}"
        candidate = candidates_by_key.get((source_key, "presentation"))
        declared_introductions = {normalize_course_concept_ref(raw_ref) for raw_ref in exercise.presentation_concepts}
        # Joint teaching must be declared. Other linked concepts remain
        # prerequisites, with independent lexical introductions where supported.
        introduced_refs = tuple(ref for ref in task.concept_refs if ref not in explicitly_introduced and ref in declared_introductions)
        if not introduced_refs or candidate is None:
            continue
        units.append(_unit_from_candidate(candidate, introduced_refs, IntroductionOrigin.PRESENTATION))
        explicitly_introduced.update(introduced_refs)

    concepts_by_ref = task.concept_by_ref
    fallback_units: list[IntroductionUnit] = []
    fallback_covered: set[str] = set(explicitly_introduced)
    for ref in task.concept_refs:
        if ref in fallback_covered:
            continue
        candidate = _best_authored_candidate(ref, candidates, fallback_covered, task_ref_order)
        if candidate is not None:
            introduced_refs = (ref,)
            fallback_units.append(_unit_from_candidate(candidate, introduced_refs, _origin_for(candidate.source_kind)))
            fallback_covered.update(introduced_refs)
            continue

        concept = concepts_by_ref[ref]
        if _supports_lexical_fallback(concept):
            fallback_units.append(_lexical_introduction(task, concept))
            fallback_covered.add(ref)
            continue

    units = _merge_equivalent_units([*units, *fallback_units], task_ref_order)
    alternatives: list[IntroductionUnit] = []
    for exercise_index, exercise in enumerate(task.task_source.document.exercises, start=1):
        if not isinstance(exercise, PresentationExercise):
            continue
        key = f"{task.task_id}:exercises:{exercise.id or f'E{exercise_index:03d}'}"
        candidate = candidates_by_key.get((key, "presentation"))
        refs = tuple(ref for ref in task.concept_refs if ref in exercise.presentation_concepts)
        if candidate is not None and refs:
            alternatives.append(_unit_from_candidate(candidate, refs, IntroductionOrigin.PRESENTATION))
    for ref in task.concept_refs:
        if ref not in explicitly_introduced:
            for candidate in candidates:
                if candidate.source_kind in {"utterance", "scenario"} and ref in candidate.surface_refs:
                    alternatives.append(_unit_from_candidate(candidate, (ref,), _origin_for(candidate.source_kind)))
        # A word can be introduced independently even when its richer authored
        # presentation depends on another new concept. That presentation remains
        # authored practice; the fallback supplies actual earlier word teaching.
        concept = concepts_by_ref[ref]
        if _supports_lexical_fallback(concept):
            alternatives.append(_lexical_introduction(task, concept))
    def with_prerequisites(unit):
        required = {ref for introduced in unit.introduced_refs for ref in task.prerequisites_by_ref.get(introduced, ())}
        return replace(unit, prerequisite_refs=tuple(sorted(required)))

    units = _order_units([with_prerequisites(unit) for unit in units], task.concept_refs,
                         [with_prerequisites(unit) for unit in alternatives], prior_refs)
    resolved_refs = {ref for unit in units for ref in unit.introduced_refs}
    unresolved_refs = tuple(ref for ref in task.concept_refs if ref not in resolved_refs)
    return IntroductionResolution(units=tuple(units), unresolved_refs=unresolved_refs)


def _source_candidates(task: CompiledTask) -> list[_SourceCandidate]:
    grouped: dict[tuple[str, str, str, str], list[ConceptSource]] = {}
    for concept in task.concepts:
        for source in concept.sources:
            key = (source.source_key, source.source_kind, source.text, source.annotated_text)
            grouped.setdefault(key, []).append(source)

    candidates: list[_SourceCandidate] = []
    for (source_key, source_kind, text, annotated_text), sources in grouped.items():
        refs: list[str] = []
        if annotated_text:
            refs.extend(
                normalize_course_concept_ref(annotation["ref"]) for annotation in collect_annotations(parse_annotated_text(annotated_text))
            )
        for source in sources:
            refs.extend(source.all_refs)
        if source_key in task.preparation_by_source:
            refs = sorted(task.preparation_by_source[source_key])
        representative = next(
            (source for source in sources if source.prompt or source.cue or source.explanation),
            sources[0],
        )
        candidates.append(
            _SourceCandidate(
                source_key=source_key,
                text=text,
                annotated_text=annotated_text,
                source_kind=source_kind,
                surface_refs=tuple(dict.fromkeys(refs)),
                explanation=representative.explanation,
                setting=representative.setting,
                cue=representative.cue,
                prompt=representative.prompt,
                response=representative.response,
                concept_occurrences=representative.concept_occurrences,
            )
        )
    return candidates


def _best_authored_candidate(
    ref: str,
    candidates: list[_SourceCandidate],
    covered: set[str],
    task_ref_order: dict[str, int],
) -> _SourceCandidate | None:
    usable = [
        candidate
        for candidate in candidates
        if candidate.source_kind in {"utterance", "scenario"} and ref in candidate.surface_refs and candidate.text
    ]
    if not usable:
        return None

    def sort_key(candidate: _SourceCandidate) -> tuple[int, int, int, int, str]:
        newly_introduced = {
            candidate_ref for candidate_ref in candidate.surface_refs if candidate_ref in task_ref_order and candidate_ref not in covered
        }
        source_priority = {"utterance": 0, "scenario": 1}
        question_penalty = int(candidate.text.rstrip().endswith("?"))
        return (
            len(newly_introduced),
            source_priority[candidate.source_kind],
            question_penalty,
            len(candidate.text),
            candidate.source_key,
        )

    return min(usable, key=sort_key)


def _unit_from_candidate(
    candidate: _SourceCandidate,
    introduced_refs: tuple[str, ...],
    origin: IntroductionOrigin,
) -> IntroductionUnit:
    return IntroductionUnit(
        source_key=candidate.source_key,
        text=candidate.text,
        introduced_refs=introduced_refs,
        surface_refs=candidate.surface_refs,
        origin=origin,
        annotated_text=candidate.annotated_text,
        explanation=candidate.explanation,
        setting=candidate.setting,
        cue=candidate.cue,
        prompt=candidate.prompt,
        response=candidate.response,
        concept_occurrences=candidate.concept_occurrences,
    )


def _merge_equivalent_units(
    units: list[IntroductionUnit],
    task_ref_order: dict[str, int],
) -> list[IntroductionUnit]:
    merged: list[IntroductionUnit] = []
    index_by_surface: dict[tuple[str, str, tuple[str, ...]], int] = {}
    for unit in units:
        key = (unit.source_key if unit.origin == IntroductionOrigin.PRESENTATION else "", unit.text, unit.surface_refs)
        existing_index = index_by_surface.get(key)
        if existing_index is None:
            index_by_surface[key] = len(merged)
            merged.append(unit)
            continue
        existing = merged[existing_index]
        introduced_refs = tuple(
            sorted(
                {*existing.introduced_refs, *unit.introduced_refs},
                key=task_ref_order.__getitem__,
            )
        )
        if existing.origin == IntroductionOrigin.PRESENTATION:
            merged[existing_index] = replace(existing, introduced_refs=introduced_refs)
        elif unit.origin == IntroductionOrigin.PRESENTATION:
            merged[existing_index] = replace(unit, introduced_refs=introduced_refs)
        else:
            merged[existing_index] = replace(existing, introduced_refs=introduced_refs)
    return merged


def _order_units(
    units: list[IntroductionUnit], task_refs: tuple[str, ...], alternatives: list[IntroductionUnit], prior_refs: frozenset[str],
) -> list[IntroductionUnit]:
    task_ref_set = set(task_refs)
    pending = list(units)
    ordered: list[IntroductionUnit] = []
    introduced: set[str] = set(prior_refs)
    delivered: set[str] = set()

    while pending:
        ready_index = next(
            (index for index, unit in enumerate(pending) if not ((set(unit.assumed_refs) & task_ref_set) - introduced)),
            None,
        )
        if ready_index is not None:
            unit = pending.pop(ready_index)
            ordered.append(unit)
            introduced.update(unit.introduced_refs)
            delivered.update(unit.introduced_refs)
            continue

        # A different authored example can make an otherwise blocked selection
        # valid. Only its real teaching targets count; never absorb incidental refs.
        alternative = next((
            replace(unit, introduced_refs=tuple(ref for ref in unit.introduced_refs if ref not in delivered))
            for unit in alternatives
            if set(unit.introduced_refs) - delivered
            and not ((set(unit.assumed_refs) & task_ref_set) - introduced)
        ), None)
        if alternative is None:
            break
        ordered.append(alternative)
        introduced.update(alternative.introduced_refs)
        delivered.update(alternative.introduced_refs)
        pending = [
            replace(unit, introduced_refs=tuple(ref for ref in unit.introduced_refs if ref not in delivered))
            for unit in pending if set(unit.introduced_refs) - delivered
        ]

    return ordered


def _origin_for(source_kind: str) -> IntroductionOrigin:
    return {
        "utterance": IntroductionOrigin.UTTERANCE,
        "scenario": IntroductionOrigin.SCENARIO,
    }[source_kind]


def _supports_lexical_fallback(concept: CompiledConcept) -> bool:
    return concept.kind == "lexical" and "<" not in concept.concept and ">" not in concept.concept


def _lexical_introduction(task: CompiledTask, concept: CompiledConcept) -> IntroductionUnit:
    source_key = f"{task.task_id}:introduction:lexical:{concept.ref}"
    return IntroductionUnit(source_key=source_key, text=concept.concept,
        annotated_text=f"[{concept.concept}]({concept.ref})", introduced_refs=(concept.ref,),
        surface_refs=tuple(sorted(task.preparation_by_source.get(source_key, (concept.ref,)))),
        origin=IntroductionOrigin.LEXICAL)


@dataclass(frozen=True)
class MaterialTeachingState:
    available: frozenset[str]
    focus: frozenset[str]
    declared_focus: frozenset[str]
    introduction: TeachingStep | None = None
    source_introductions: tuple[TeachingStep, ...] = ()

    @property
    def evidence(self) -> MaterialTeachingEvidence:
        step = self.introduction
        return MaterialTeachingEvidence(
            phase='introduction' if step else 'practice',
            declared_refs=sorted(self.declared_focus),
            introduced_refs=list(step.unit.introduced_refs) if step else [],
            required_refs=sorted(step.required_refs) if step else [],
            source_key=step.unit.source_key if step else None,
            origin=step.unit.origin if step else None,
            issues=list(step.issues) if step else [],
            source_introductions=[ResolvedIntroductionEvidence(
                source_key=item.unit.source_key, origin=item.unit.origin,
                introduced_refs=list(item.unit.introduced_refs), required_refs=sorted(item.required_refs),
                issues=list(item.issues),
            ) for item in self.source_introductions],
        )


class ResolvedIntroductionEvidence(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source_key: str
    origin: IntroductionOrigin
    introduced_refs: list[str]
    required_refs: list[str]
    issues: list[AnnotationIssue] = Field(default_factory=list)


class MaterialTeachingEvidence(BaseModel):
    model_config = ConfigDict(extra='forbid')
    phase: Literal['introduction', 'practice']
    declared_refs: list[str]
    introduced_refs: list[str]
    required_refs: list[str]
    source_key: str | None = None
    origin: IntroductionOrigin | None = None
    issues: list[AnnotationIssue] = Field(default_factory=list)
    source_introductions: list[ResolvedIntroductionEvidence] = Field(default_factory=list)


@dataclass(frozen=True)
class TeachingStep:
    unit: IntroductionUnit
    available_before: frozenset[str]
    issues: tuple[AnnotationIssue, ...] = ()
    required_refs: frozenset[str] = frozenset()


@dataclass(frozen=True)
class LessonTeachingPlan:
    key: str
    available_before: frozenset[str]
    available_after: frozenset[str]
    steps: tuple[TeachingStep, ...] = ()
    unresolved_refs: tuple[str, ...] = ()

    def material_state(self, source_key: str = "", declared_focus=()) -> MaterialTeachingState:
        # Explicit presentations are the teaching step itself. An utterance
        # reused for an introduction produces a separate teaching copy; its
        # authored occurrence remains recall after the valid introductions.
        matches = tuple(step for step in self.steps if step.unit.source_key == source_key)
        step = next((step for step in matches if step.unit.origin == IntroductionOrigin.PRESENTATION), None)
        focus = frozenset(declared_focus)
        return MaterialTeachingState(
            step.available_before if step else self.available_after,
            focus | frozenset(step.unit.introduced_refs) if step else focus,
            focus,
            step,
            tuple(item for item in matches if item.unit.origin != IntroductionOrigin.PRESENTATION),
        )


@dataclass(frozen=True)
class TaskTeachingPlan:
    lessons: tuple[LessonTeachingPlan, ...]

    @property
    def resolution(self) -> IntroductionResolution:
        return IntroductionResolution(
            # Keep invalid authored sources inspectable in draft exports.
            # Validated preparation below never credits failed teaching.
            tuple(step.unit for lesson in self.lessons for step in lesson.steps),
            tuple(dict.fromkeys(ref for lesson in self.lessons for ref in lesson.unresolved_refs)),
        )

    def lesson(self, key: str) -> LessonTeachingPlan:
        return next(lesson for lesson in self.lessons if lesson.key == key)


def exercise_source_key(source, exercise) -> str:
    """Stable identity shared by introduction sources and material consumers."""
    index = next(i for i, item in enumerate(source.document.exercises, start=1) if item is exercise)
    return f"{source.task_id}:exercises:{exercise.id or f'E{index:03d}'}"


def _introduction_facts(store, context, task, lesson, unit):
    address, legacy = None, None
    for exercise in getattr(lesson, 'exercises', ()):
        if exercise_source_key(task.task_source, exercise) == unit.source_key:
            address = TextLocation(level=context.level, task_id=task.task_id,
                lesson_type=lesson.type, lesson_name=getattr(lesson, 'name', ''),
                exercise_id=exercise.id or '', field='annotated_text')
            legacy = exercise.analysis
            break
    if unit.origin == IntroductionOrigin.SCENARIO:
        turn = re.search(r':T(\d+)$', unit.source_key)
        if turn:
            address = TextLocation(level=context.level, task_id=task.task_id,
                lesson_type='perform', turn_index=int(turn[1]) - 1, field='expect_annotated_text')
    return store.resolve(context.language, unit.text, address, legacy if legacy and legacy.text == unit.text else None)


def build_teaching_plans(context, tasks, *, prior_refs=(), matcher=None) -> dict[str, TaskTeachingPlan]:
    """Plan actual introductions once; failed teaching never establishes preparation.

    Inputs are resolved course content, rather than an export format. The
    returned steps serve delivery, source validation and addressed MCP material.
    All introduction checks are deterministic; none constitute semantic audit.
    """
    tasks = tuple(tasks)
    by_id = {task.task_id: task for task in tasks}
    sources = [task.task_source for task in tasks]
    known = set(prior_refs)
    # Only supplied prior-level preparation and successful steps establish
    # availability. Coarse scheduling metadata is never teaching evidence.
    scheduled_prior = known | prior_level_target_refs(context.level_dir)
    schedule = compile_lesson_schedule(sources, prior_refs=scheduled_prior, inventory=context.target_inventory)
    store = AnalysisStore(resolve_course_root(context.level_dir))
    matcher = matcher or Resolver.from_inventory(context.target_inventory, TextAnalyzer(context.language), context.level)
    lessons = {task.task_id: [] for task in tasks}
    for scheduled in schedule:
        source, lesson = scheduled.source, scheduled.lesson
        task = by_id[source.task_id]
        key = scheduled.address.key
        before = frozenset(known)
        steps = []
        unresolved = ()
        if lesson.type in {'core', 'expansion'}:
            refs = {concept.ref for concept in lesson.concepts}
            keys = {exercise_source_key(source, exercise) for exercise in lesson.exercises}
            scoped = replace(task, concepts=tuple(replace(concept, sources=tuple(
                item for item in concept.sources
                if item.source_key in keys or (lesson.type == 'core' and item.source_kind == 'scenario')
            )) for concept in task.concepts if concept.ref in refs), teaching_plan=None)
            resolution = _resolve_owned_introduction_units(scoped, before)
            for unit in resolution.units:
                issues = ()
                required = set(unit.assumed_refs)
                if context.validation_closure == STRICT_CLOSURE:
                    for ref in unit.introduced_refs:
                        required.update(matcher.graph.prerequisite_refs(ref))
                    try:
                        facts = _introduction_facts(store, context, task, lesson, unit)
                        if facts.source == 'stale':
                            issues = (AnnotationIssue(code='stale_analysis', message='; '.join(facts.diagnostics)),)
                        else:
                            result = validate_annotation(
                                context.target_inventory, unit.annotated_text, level=context.level, validation_closure=context.validation_closure,
                                analysis=facts.analysis, prepared=known | set(unit.introduced_refs),
                                required=set(unit.introduced_refs), previously_taught=known,
                                concept_occurrences=unit.concept_occurrences,
                                _matcher=matcher.with_analyzer(TextAnalyzer(context.language, [facts.analysis] if facts.analysis else [])),
                            )
                            issues = tuple(result.issues)
                            required.update(set(result.preparation_refs) - set(unit.introduced_refs))
                    except ValueError as error:
                        issues = (AnnotationIssue(code='invalid_annotation', message=str(error)),)
                # Supplied background must be covered, but is not prior teaching.
                required.difference_update(matcher.support)
                steps.append(TeachingStep(unit, frozenset(known), issues, frozenset(required)))
                if not issues:
                    known.update(unit.introduced_refs)
            unresolved = resolution.unresolved_refs
            if context.exercise_source != 'course':
                # Runtime-generated courses declare instruction through targets;
                # missing authored models are not missing runtime teaching.
                failed = {ref for step in steps if step.issues for ref in step.unit.introduced_refs}
                known.update(refs - failed if context.validation_closure == STRICT_CLOSURE else refs)
        lessons[task.task_id].append(LessonTeachingPlan(key, before, frozenset(known), tuple(steps), unresolved))
    return {task_id: TaskTeachingPlan(tuple(items)) for task_id, items in lessons.items()}
