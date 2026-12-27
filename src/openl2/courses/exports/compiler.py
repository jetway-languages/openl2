from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from ..analysis_store import TextLocation
from ..build_session import build_read, build_session
from ..concept_occurrences import ConceptOccurrence, resolve_occurrence
from ..context import LevelContext, resolve_level_context
from ..course_project import explicit_levels, infer_target_from_path
from ..learning_units import project_literal_range
from ..lesson_planning import prior_level_target_refs, prior_teaching_by_lesson
from ..level_files import LevelOutcome
from ..preparation import PreparationSession, dependency_evidence
from ..repository import LevelRepository
from ..task_files import (
    PresentationExercise,
    TaskExercise,
    TaskScenario,
    TaskScriptTurn,
    TaskSource,
    UtteranceExercise,
)
from ..task_material_text import (
    ConceptCatalog,
    build_context_concept_catalog,
    build_target_concept_catalog,
    collect_annotations,
    normalize_course_concept_ref,
    resolve_task_material_text_fields,
)
from ..teaching_plan import build_teaching_plans
from .models import (
    CompiledConcept,
    CompiledLevel,
    CompiledTask,
    ConceptSource,
    ExportAnnotation,
    ExportMaterial,
)


def compile_level_export(
    level: Path | LevelContext,
    *,
    required_tasks: bool = False,
) -> CompiledLevel:
    context = level if isinstance(level, LevelContext) else resolve_level_context(level)
    repository = LevelRepository(context.level_dir)
    tasks = repository.load_level_tasks(required=required_tasks).tasks if repository.tasks_path.is_file() or required_tasks else ()
    target_inventory = context.target_inventory
    concept_catalog = build_target_concept_catalog(target_inventory, context.target_teaching_refs)
    support_policy = repository.load_support_policy()
    exit_criteria = repository.load_exit_criteria()
    compiled_tasks = compile_task_teaching_plans(context, tasks, concept_catalog=concept_catalog)
    return CompiledLevel(
        level_dir=context.level_dir,
        framework=context.framework,
        language=context.language,
        level=context.level,
        validation_closure=context.validation_closure,
        exercise_source=context.exercise_source,
        skills=tuple(context.skills),
        skill_records=context.skill_records,
        shard_paths=context.shard_paths,
        concept_catalog=concept_catalog,
        support_policy=support_policy,
        tasks=compiled_tasks,
        target_inventory=target_inventory,
        level_outcomes=tuple(LevelOutcome.model_validate(outcome) for outcome in exit_criteria.get("outcomes", [])),
        proficiency_range=context.proficiency_range,
    )


def compile_task_export(
    context: LevelContext,
    source: TaskSource,
    concept_catalog: ConceptCatalog | None = None,
    *, prior_teaching: dict[str, frozenset[str]] | None = None, _preparation=None, _resolve_teaching_plan=True,
) -> CompiledTask:
    if _resolve_teaching_plan:
        # A task's preparation depends on successful introductions throughout
        # the level. Declared targets (including caller-supplied scheduling
        # hints) cannot establish that preparation on their own.
        sources = list(LevelRepository(context.level_dir).load_level_tasks().tasks)
        if any(item.task_id == source.task_id for item in sources):
            sources = [source if item.task_id == source.task_id else item for item in sources]
        else:
            sources.append(source)
        tasks = compile_task_teaching_plans(context, sources, concept_catalog=concept_catalog)
        return next(task for task in tasks if task.task_id == source.task_id)
    concept_catalog = concept_catalog or build_context_concept_catalog(context)
    declared_refs = tuple(
        ref
        for ref in (normalize_course_concept_ref(concept.ref) for concept in source.document.concepts)
        if not concept_catalog.get(ref, {}).get("support_only")
    )
    sources_by_ref = _collect_sources_by_ref(context, source, set(declared_refs), concept_catalog)
    compiled_concepts: list[CompiledConcept] = []
    for ref in declared_refs:
        entry = concept_catalog.get(ref)
        if entry is None:
            raise ValueError(f"Task {source.task_id!r} references unknown Concept {ref!r}")
        compiled_concepts.append(
            CompiledConcept(
                ref=ref,
                skill=str(entry.get("skill") or ""),
                concept=str(entry.get("concept") or ""),
                skill_type=str(entry.get("skill_type", "")),
                support_only=bool(entry.get("support_only")),
                teaching=str(entry.get("teaching", "")),
                sources=tuple(sources_by_ref.get(ref, ())),
                kind=entry["kind"],
                concept_key=str(entry.get("concept_key") or ""),
                skill_key=str(entry["skill_key"]) if entry.get("skill_key") else None,
                sense=str(entry["concept_sense"]) if entry.get("concept_sense") else None,
                pos=str(entry["concept_pos"]) if entry.get("concept_pos") else None,
                realizes_concept=str(entry["realizes_concept"]) if entry.get("realizes_concept") else None,
            )
        )
    preparation_by_source = {}
    prerequisites_by_ref = {}
    preparation = _preparation or PreparationSession(context.target_inventory, context.level)
    for concept in compiled_concepts:
        prerequisites_by_ref[concept.ref] = frozenset(preparation.matcher.graph.prerequisite_refs(concept.ref))
        if concept.kind == "lexical" and "<" not in concept.concept and ">" not in concept.concept:
            key = f"{source.task_id}:introduction:lexical:{concept.ref}"
            preparation_by_source[key] = frozenset(preparation.refs({
                "annotated_text": f"[{concept.concept}]({concept.ref})",
            }))
        for material in concept.sources:
            if material.annotated_text and material.source_key not in preparation_by_source:
                preparation_by_source[material.source_key] = frozenset(preparation.refs({
                    "annotated_text": material.annotated_text, "concept_occurrences": material.concept_occurrences,
                }))
    task = CompiledTask(
        task_id=source.task_id,
        prior_teaching=prior_teaching or {},
        preparation_by_source=preparation_by_source,
        prerequisites_by_ref=prerequisites_by_ref,
        index=source.index,
        outcome=source.document.outcome,
        register=source.document.register_,
        source_path=source.path,
        task_source=source,
        concepts=tuple(compiled_concepts),
        media=tuple(source.document.media),
        level_outcome_refs=tuple(source.document.level_outcome_refs),
        integrative_modalities=(tuple(source.document.practice_lesson.modalities) if source.document.practice_lesson is not None else ()),
    )
    return task


def verified_prior_level_teaching_refs(context: LevelContext) -> frozenset[str]:
    """Earlier availability from successful teaching steps, shared by all clients.

    Explicit prior_refs terminate the fold; scheduling never calls back into this
    verifier. Build-scoped reuse keeps repeated addressed inspection inexpensive.
    """
    target = infer_target_from_path(context.level_dir)

    def compile_history():
        known = frozenset()
        shared_inventories = {}
        for level in explicit_levels(target.track_root, target.metadata):
            if level == target.level:
                break
            earlier_path = target.track_root / level

            def after_level(earlier_path=earlier_path, known=known):
                earlier = resolve_level_context(earlier_path, shared_inventories=shared_inventories)
                sources = LevelRepository(earlier.level_dir).load_level_tasks(required=False).tasks
                if not any(lesson.type == "core" for source in sources for lesson in source.document.lessons):
                    return known
                try:
                    tasks = compile_task_teaching_plans(earlier, sources, prior_refs=known)
                except (ValueError, KeyError):
                    # The earlier level reports its invalid plan. It establishes
                    # no new teaching, but later drafts remain inspectable.
                    return known
                return known | frozenset(ref for task in tasks for lesson in task.teaching_plan.lessons
                    for ref in lesson.available_after)

            known = build_read("verified_level_availability", str(earlier_path), after_level)
        return frozenset(known)

    return build_read("verified_prior_teaching", str(context.level_dir), compile_history)


@build_session
def compile_task_teaching_plans(context, sources, *, concept_catalog=None, prior_refs=None):
    """Reuse an identical resolved teaching plan within a read-only build session."""
    sources = tuple(sources)
    prior_refs = frozenset(verified_prior_level_teaching_refs(context) if prior_refs is None else prior_refs)
    key = (str(context.level_dir), context.validation_closure, id(context.target_inventory),
        tuple((source.task_id, id(source.document)) for source in sources), prior_refs,
        id(concept_catalog) if concept_catalog is not None else None)
    return build_read("teaching_plans", key, lambda: _compile_task_teaching_plans(
        context, sources, concept_catalog=concept_catalog, prior_refs=prior_refs))


def _compile_task_teaching_plans(context, sources, *, concept_catalog=None, prior_refs=None):
    """Resolve content and teaching once for every consumer of a level snapshot."""
    sources = tuple(sources)
    prior_refs = verified_prior_level_teaching_refs(context) if prior_refs is None else set(prior_refs)
    scheduled_prior = set(prior_refs) | prior_level_target_refs(context.level_dir)
    prior = prior_teaching_by_lesson(sources, prior_refs=scheduled_prior, inventory=context.target_inventory)
    catalog = concept_catalog or build_context_concept_catalog(context)
    preparation = PreparationSession(context.target_inventory, context.level)
    tasks = tuple(compile_task_export(context, source, catalog, prior_teaching=prior,
        _preparation=preparation, _resolve_teaching_plan=False) for source in sources)
    plans = build_teaching_plans(context, tasks, prior_refs=prior_refs,
        matcher=preparation.matcher if preparation else None)
    return tuple(replace(task, teaching_plan=plans[task.task_id]) for task in tasks)


def compile_task_export_by_id(
    level_dir: Path,
    task_id: str,
) -> tuple[CompiledLevel, CompiledTask]:
    compiled_level = compile_level_export(level_dir, required_tasks=True)
    task = compiled_level.task_by_id.get(task_id)
    if task is None:
        raise ValueError(f"BackgroundJob {task_id!r} not found in {compiled_level.level_dir / 'tasks.yaml'}")
    return compiled_level, task


def _collect_sources_by_ref(
    context: LevelContext,
    source: TaskSource,
    declared_refs: set[str],
    concept_catalog: ConceptCatalog,
) -> dict[str, list[ConceptSource]]:
    sources_by_ref: dict[str, list[ConceptSource]] = {ref: [] for ref in declared_refs}
    for exercise_index, exercise in enumerate(source.document.exercises, start=1):
        source_key = _exercise_source_key(source, exercise, exercise_index)
        if isinstance(exercise, PresentationExercise):
            material = _with_decomposition_annotations(_resolve_exercise_text(exercise, f"{source_key}.text"), concept_catalog)
            presentation_refs = {normalize_course_concept_ref(ref) for ref in exercise.presentation_concepts}
            _add_material_sources(
                sources_by_ref,
                material,
                source_kind="presentation",
                source_key=source_key,
                declared_refs=declared_refs,
                explanation=exercise.explanation or "",
                prefer_refs=presentation_refs,
            )
            annotated_refs = {a.ref for a in material.annotations}
            all_refs = tuple(dict.fromkeys([*(a.ref for a in material.annotations if a.ref in declared_refs), *sorted(presentation_refs & declared_refs)]))
            # A function word selected by a dependency pattern (for example,
            # a determiner before a noun) can be the only new target here.
            # Its supporting noun may already have been introduced elsewhere.
            derived: dict[str, str] = {}
            missing = (presentation_refs & declared_refs) - annotated_refs
            if any(concept_catalog.get(ref, {}).get("skill_type") == "function_words" for ref in missing):
                lesson = next(lesson for lesson in source.document.lessons if any(
                    item is exercise for item in getattr(lesson, "exercises", ())
                ))
                address = TextLocation(
                    level=context.level, task_id=source.task_id, lesson_type=lesson.type,
                    lesson_name=getattr(lesson, "name", "") or "", exercise_id=exercise.id or "", field="annotated_text",
                )
                derived, _ = dependency_evidence(
                    context, address=address, text=material.text, annotated_text=exercise.annotated_text,
                    concept_occurrences=exercise.concept_occurrences, required=presentation_refs,
                )
            for ref in sorted(missing):
                entry = concept_catalog.get(ref, {})
                if entry.get("kind") == "skill" and (entry.get("skill_type") != "function_words" or ref in derived):
                    sources_by_ref[ref].append(
                        ConceptSource(
                            surface=derived.get(ref) or material.text,
                            source_kind="presentation",
                            source_key=source_key,
                            text=material.text,
                            annotated_text=material.annotated_text,
                            all_refs=all_refs,
                            concept_occurrences=material.concept_occurrences,
                            explanation=exercise.explanation or "",
                        )
                    )
        elif isinstance(exercise, UtteranceExercise):
            material = _with_decomposition_annotations(_resolve_exercise_text(exercise, f"{source_key}.text"), concept_catalog)
            _add_material_sources(
                sources_by_ref,
                material,
                source_kind="utterance",
                source_key=source_key,
                declared_refs=declared_refs,
            )

    for scenario_index, scenario in enumerate(source.document.scenarios, start=1):
        _add_scenario_sources(sources_by_ref, source, scenario, scenario_index, declared_refs, concept_catalog)

    for ref in list(sources_by_ref):
        sources_by_ref[ref] = _dedupe_sources(sources_by_ref[ref])
        if concept_catalog.get(ref, {}).get("support_only"):
            sources_by_ref[ref] = []
    return sources_by_ref


def _with_decomposition_annotations(material: ExportMaterial, catalog: ConceptCatalog) -> ExportMaterial:
    """Index realized components once declared on the Concept, without extra markup.

    Project each literal through its actual surface. Only the realized branch
    of a citation such as he/she/it is can supply joint teaching evidence.
    """
    annotations = list(material.annotations)
    known = {(a.ref, a.surface) for a in annotations}
    pending = list(annotations)
    while pending:
        parent = pending.pop()
        entry = catalog.get(parent.ref, {})
        for component in entry.get("components", ()):
            span = project_literal_range(entry.get("concept", ""), parent.surface, component["start"], component["end"],
                language=entry.get("language", ""))
            if span is None:
                continue
            annotation = ExportAnnotation(ref=component["ref"], surface=parent.surface[slice(*span)])
            key = (annotation.ref, annotation.surface)
            if key not in known:
                known.add(key)
                annotations.append(annotation)
                pending.append(annotation)
    return replace(material, annotations=tuple(annotations))


def _add_material_sources(
    sources_by_ref: dict[str, list[ConceptSource]],
    material: ExportMaterial,
    *,
    source_kind: str,
    source_key: str,
    declared_refs: set[str],
    explanation: str = "",
    prefer_refs: set[str] | None = None,
) -> None:
    all_refs = tuple(dict.fromkeys(annotation.ref for annotation in material.annotations if annotation.ref in declared_refs))
    prefer_refs = prefer_refs or set()
    for annotation in material.annotations:
        if annotation.ref not in declared_refs:
            continue
        kind = "presentation" if annotation.ref in prefer_refs else source_kind
        sources_by_ref.setdefault(annotation.ref, []).append(
            ConceptSource(
                source_kind=kind,
                source_key=source_key,
                text=material.text,
                annotated_text=material.annotated_text,
                surface=annotation.surface,
                all_refs=all_refs,
                concept_occurrences=material.concept_occurrences,
                explanation=explanation if annotation.ref in prefer_refs else "",
            )
        )




def _add_scenario_sources(
    sources_by_ref: dict[str, list[ConceptSource]],
    source: TaskSource,
    scenario: TaskScenario,
    scenario_index: int,
    declared_refs: set[str],
    concept_catalog: ConceptCatalog,
) -> None:
    scenario_id = scenario.id or f"S{scenario_index:03d}"
    source_prefix = f"{source.task_id}:scenarios:{scenario_id}"
    for turn_index, turn in enumerate(scenario.turns, start=1):
        if not _is_learner_turn(turn):
            continue
        source_key = f"{source_prefix}:T{turn_index:03d}"
        expected = _with_decomposition_annotations(_resolve_turn_expect(turn, f"{source_key}.expect"), concept_catalog)
        cue = _nearest_previous_non_learner_text(scenario.turns, turn_index - 1, f"{source_key}.cue")
        response = _nearest_next_non_learner_text(scenario.turns, turn_index - 1, f"{source_key}.response")
        _add_roleplay_sources(
            sources_by_ref,
            expected,
            source_kind="scenario",
            source_key=source_key,
            declared_refs=declared_refs,
            setting=scenario.setting or scenario.title,
            cue=cue,
            prompt="",
            response=response,
        )


def _add_roleplay_sources(
    sources_by_ref: dict[str, list[ConceptSource]],
    material: ExportMaterial,
    *,
    source_kind: str,
    source_key: str,
    declared_refs: set[str],
    setting: str,
    cue: str,
    prompt: str,
    response: str,
) -> None:
    all_refs = tuple(dict.fromkeys(annotation.ref for annotation in material.annotations if annotation.ref in declared_refs))
    for annotation in material.annotations:
        if annotation.ref not in declared_refs:
            continue
        is_primary_roleplay_ref = bool(all_refs) and annotation.ref == all_refs[0]
        sources_by_ref.setdefault(annotation.ref, []).append(
            ConceptSource(
                source_kind=source_kind,
                source_key=source_key,
                text=material.text,
                annotated_text=material.annotated_text,
                surface=annotation.surface,
                all_refs=all_refs,
                concept_occurrences=material.concept_occurrences,
                setting=setting if is_primary_roleplay_ref else "",
                cue=cue if is_primary_roleplay_ref else "",
                prompt=prompt if is_primary_roleplay_ref else "",
                response=response if is_primary_roleplay_ref else "",
            )
        )


def _resolve_exercise_text(exercise: PresentationExercise | UtteranceExercise, context: str) -> ExportMaterial:
    material = _resolve_material_text(exercise.text, exercise.annotated_text, context)
    resolved = resolve_task_material_text_fields(exercise.text, exercise.annotated_text, context=context)
    occurrences = tuple(
        ExportAnnotation(ref=occurrence.concept_ref, surface=resolve_occurrence(resolved.nodes, occurrence)[1].text)
        for occurrence in exercise.concept_occurrences
    )
    return ExportMaterial(text=material.text, annotated_text=material.annotated_text, annotations=(*material.annotations, *occurrences), concept_occurrences=tuple(exercise.concept_occurrences))


def _resolve_turn_expect(turn: TaskScriptTurn, context: str) -> ExportMaterial:
    return _resolve_material_text(turn.expect, turn.expect_annotated_text, context, turn.concept_occurrences)


def _turn_text(turn: TaskScriptTurn, context: str) -> str:
    if turn.expect is not None or turn.expect_annotated_text is not None:
        return _resolve_material_text(turn.expect, turn.expect_annotated_text, f"{context}.expect", turn.concept_occurrences).text
    return _resolve_material_text(turn.text, turn.annotated_text, f"{context}.text", turn.concept_occurrences).text


def _resolve_material_text(text: str | None, annotated_text: str | None, context: str,
                           concept_occurrences: list[ConceptOccurrence] | None = None) -> ExportMaterial:
    if annotated_text is not None or _looks_like_annotated_text(text) or concept_occurrences:
        resolved = resolve_task_material_text_fields(text, annotated_text, context=context)
        if not resolved.ok:
            messages = "; ".join(error.message for error in resolved.errors)
            raise ValueError(messages)
        annotations = tuple(
            ExportAnnotation(ref=normalize_course_concept_ref(annotation["ref"]), surface=annotation["surface"])
            for annotation in collect_annotations(resolved.nodes)
        )
        annotations += tuple(
            ExportAnnotation(ref=occurrence.concept_ref, surface=resolve_occurrence(resolved.nodes, occurrence)[1].text)
            for occurrence in concept_occurrences or []
        )
        return ExportMaterial(
            text=_clean_text(resolved.plain_text),
            annotated_text=resolved.annotated_text,
            annotations=annotations,
            concept_occurrences=tuple(concept_occurrences or []),
        )
    return ExportMaterial(text=_clean_text(text or ""), annotated_text="", annotations=())


def _nearest_previous_non_learner_text(turns: list[TaskScriptTurn], start_index: int, context: str) -> str:
    for turn in reversed(turns[:start_index]):
        if not _is_learner_turn(turn):
            return _turn_text(turn, context)
    return ""


def _nearest_next_non_learner_text(turns: list[TaskScriptTurn], start_index: int, context: str) -> str:
    for turn in turns[start_index + 1 :]:
        if not _is_learner_turn(turn):
            return _turn_text(turn, context)
    return ""


def _is_learner_turn(turn: TaskScriptTurn) -> bool:
    return turn.role.strip().lower() == "learner"


def _looks_like_annotated_text(text: object) -> bool:
    return isinstance(text, str) and "](concept:" in text


def _exercise_source_key(source: TaskSource, exercise: TaskExercise, exercise_index: int) -> str:
    exercise_id = exercise.id or f"E{exercise_index:03d}"
    return f"{source.task_id}:exercises:{exercise_id}"


def _dedupe_sources(sources: list[ConceptSource]) -> list[ConceptSource]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[ConceptSource] = []
    for source in sources:
        key = (source.source_key, source.text, source.surface)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(source)
    return deduped


def _clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
