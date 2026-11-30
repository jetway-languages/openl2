from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from pydantic import ValidationError

from .analysis_store import AnalysisStore, TextLocation
from .annotation_matches import (
    annotation_gaps,
    annotation_literal_realizations,
    find_annotation_matches,
    unannotated_content_spans,
)
from .annotation_matches import (
    annotation_placeholder_ranges as _annotation_placeholder_ranges,
)
from .annotation_normalization import literal_component_evidence
from .annotation_validation import validate_annotation
from .concept_occurrences import ConceptOccurrence, resolve_occurrence
from .construction_matching import Resolver
from .construction_providers import ProviderGraph
from .context import LevelContext, resolve_course_root
from .course_project import OPEN_CLOSURE
from .derivation_validation import derivation_issues
from .exports.compiler import compile_task_teaching_plans, verified_prior_level_teaching_refs
from .inventory_models import normalize_identity_part
from .issues import Severity, ValidationIssue, issue_details_match_task
from .learning_units import LiteralAlignment, contracted_fixed_positions, placeholder_ranges, project_literal_range
from .lesson_planning import lesson_address, lesson_annotation_refs, prior_level_target_refs, task_annotation_refs
from .linguistic_analysis import TextAnalyzer
from .preparation import PreparationSession
from .repository import LevelRepository
from .target_load import lesson_target_loads
from .task_annotation_matches import load_annotation_exclusions, task_review_units
from .task_design import MIN_SCENARIO_LEARNER_TURNS, communicative_expression_practice_gaps, expression_recall_examples
from .task_files import (
    ExpansionTaskLesson,
    TaskConceptDeclaration,
    TaskDocument,
    TaskExercise,
    TaskScriptTurn,
    TaskSource,
    iter_task_file_paths,
    load_task_file,
    load_task_order,
    task_file_path,
)
from .task_material_text import (
    AnnotationNode,
    ConceptCatalog,
    build_target_concept_catalog,
    collect_annotations,
    normalize_course_concept_ref,
    render_nodes,
    resolve_task_material_text_fields,
)
from .teaching_order import teaching_order_issues

_PLACEHOLDER_RE = re.compile(r"<[^<>]+>")
_ALTERNATIVE_VARIABLE_RE = re.compile(
    r"(?<![\w])[^\s/<>]+(?:/[^\s/<>]+)+(?![\w])",
    flags=re.UNICODE,
)
_GENERIC_NONLEARNER_ACKNOWLEDGEMENTS = {
    "ah ok",
    "ah okay",
    "great",
    "nice",
    "oh nice",
    "oh ok",
    "oh okay",
    "ok",
    "okay",
}


def _entry_is_lexical(entry: dict) -> bool:
    return entry.get("kind") == "lexical"


@dataclass(frozen=True)
class _LoadedTask:
    source: TaskSource
    declared_refs: set[str]
    taught_refs: set[str]
    annotation_refs: set[str]


def validate_task_files(
    context: LevelContext,
    *,
    task_ids: Iterable[str] | None = None,
    task_document_overrides: Mapping[str, TaskDocument] | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    task_scope = _normalize_task_scope(task_ids)
    level_dir = context.level_dir
    order_path = level_dir / "tasks.yaml"
    task_paths = iter_task_file_paths(level_dir)
    if not order_path.is_file() and not task_paths:
        return issues
    if not order_path.is_file() and task_paths:
        return [
            *issues,
            _issue(
                context,
                Severity.ERROR,
                "task-order-missing",
                str(order_path),
                "BackgroundJob files exist but tasks.yaml is missing.",
            ),
        ]

    try:
        order = load_task_order(level_dir, required=True)
    except (ValueError, ValidationError) as error:
        return [
            *issues,
            _issue(
                context,
                Severity.ERROR,
                "task-order-load",
                str(order_path),
                str(error),
            ),
        ]

    loaded_by_id: dict[str, tuple[Path, TaskDocument]] = {}
    for path in task_paths:
        try:
            document = load_task_file(path)
        except (ValueError, ValidationError) as error:
            issues.append(_issue(context, Severity.ERROR, "task-file-load", str(path), str(error)))
            continue
        if document.task in loaded_by_id:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-file-duplicate",
                    str(path),
                    f"Duplicate task id '{document.task}' also appears in {loaded_by_id[document.task][0]}",
                    details={"task_id": document.task},
                )
            )
            continue
        expected_path = task_file_path(level_dir, document.task)
        if path != expected_path:
            issues.append(
                _issue(
                    context,
                    Severity.WARN,
                    "task-file-name",
                    str(path),
                    f"BackgroundJob file should be named {expected_path.name} for task id '{document.task}'.",
                    details={"task_id": document.task, "expected": str(expected_path)},
                )
            )
        loaded_by_id[document.task] = (path, document)

    for override_task_id, document in (task_document_overrides or {}).items():
        task_id = str(override_task_id).strip()
        if not task_id:
            continue
        loaded_by_id[task_id] = (task_file_path(level_dir, task_id), document)

    ordered_sources: list[TaskSource] = []
    for index, task_id in enumerate(order.tasks, start=1):
        if task_id not in loaded_by_id:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-file-missing",
                    str(task_file_path(level_dir, task_id)),
                    f"tasks.yaml lists '{task_id}' but its task file is missing.",
                    details={"task_id": task_id, "index": index},
                )
            )
            continue
        path, document = loaded_by_id[task_id]
        ordered_sources.append(TaskSource(task_id=task_id, index=index, path=path, document=document))

    ordered_ids = set(order.tasks)
    for task_id, (path, _) in loaded_by_id.items():
        if task_id not in ordered_ids:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-file-orphan",
                    str(path),
                    f"BackgroundJob file '{task_id}' is not listed in tasks.yaml.",
                    details={"task_id": task_id},
                )
            )

    try:
        criteria = LevelRepository(level_dir).load_exit_criteria()
    except (ValueError, ValidationError) as error:
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "level-outcomes-load",
                str(level_dir / "level.yaml"),
                str(error),
            )
        )
        criteria = {}
    known_outcome_ids = {outcome["id"] for outcome in criteria.get("outcomes", [])}
    for source in ordered_sources:
        missing = [ref for ref in source.document.level_outcome_refs if ref not in known_outcome_ids]
        if missing:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-level-outcome-ref",
                    str(source.path),
                    f"BackgroundJob references unknown Level Outcome(s): {', '.join(missing)}.",
                    details={"task_id": source.task_id, "level_outcome_refs": missing},
                )
            )

    proposed_teaching_refs = {concept.ref for source in ordered_sources for concept in source.document.concepts}
    catalog = build_target_concept_catalog(context.target_inventory, proposed_teaching_refs)
    preparation = (
        PreparationSession(context.target_inventory, context.level)
        if context.validation_closure != OPEN_CLOSURE
        else None
    )
    loaded_tasks: list[_LoadedTask] = []
    for source in ordered_sources:
        task_issues, loaded = _validate_task_document(context, source, catalog, _preparation=preparation)
        issues.extend(task_issues)
        loaded_tasks.append(loaded)

    first_attachment: dict[str, TaskSource] = {}
    for loaded in loaded_tasks:
        for ref in loaded.declared_refs:
            first_attachment.setdefault(ref, loaded.source)
    index_by_task_id = {source.task_id: source.index for source in ordered_sources}
    try:
        prior_refs = verified_prior_level_teaching_refs(context)
    except (ValueError, ValidationError) as error:
        prior_refs = set()
        issues.append(_issue(context, Severity.ERROR, "task-prior-level-load", str(level_dir), str(error)))
    for loaded in loaded_tasks:
        for ref in loaded.annotation_refs:
            if ref not in catalog:
                continue
            if catalog[ref].get("support_only"):
                continue
            if ref in loaded.declared_refs:
                continue
            if ref in prior_refs:
                continue
            first_task = first_attachment.get(ref)
            if first_task is None:
                issues.append(
                    _issue(
                        context,
                        Severity.WARN if context.validation_closure == OPEN_CLOSURE else Severity.ERROR,
                        "task-concept-unowned-use",
                        str(loaded.source.path),
                        f"Task uses Concept '{ref}' without teaching in this or a preceding level. "
                        "Prepare the required language; incidental background must be explicitly support-only.",
                        details={"task_id": loaded.source.task_id, "concept_ref": ref},
                    )
                )
                continue
            if index_by_task_id[first_task.task_id] > loaded.source.index:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-order-prerequisite",
                        str(loaded.source.path),
                        f"BackgroundJob '{loaded.source.task_id}' uses '{ref}' before its first attached task '{first_task.task_id}' appears in tasks.yaml.",
                        details={
                            "task_id": loaded.source.task_id,
                            "concept_ref": ref,
                            "first_attached_task": first_task.task_id,
                        },
                    )
                )

    loads = lesson_target_loads(ordered_sources, inventory=context.target_inventory, prior_refs=prior_level_target_refs(context.level_dir))
    for source in ordered_sources:
        for lesson in source.document.lessons:
            if lesson.type not in {"core", "expansion"}:
                continue
            load = loads[lesson_address(source, lesson).key]
            override = lesson.concept_dose_override or source.document.concept_dose_override
            maximum = override.maximum if override else 7
            below_explicit_minimum = override is not None and load.new_target_count < override.minimum
            if load.new_target_count > maximum or load.new_target_count < 4 or below_explicit_minimum:
                issues.append(_issue(context, Severity.ERROR if load.new_target_count > maximum or below_explicit_minimum else Severity.WARN,
                    f"task-{lesson.type}-concept-dose", f"{source.path}#{lesson.type}" + (f":{lesson.name}" if lesson.type == "expansion" else ""),
                    f"Lesson introduces {load.new_target_count} new targets and reviews {load.review_target_count}; "
                    + (f"maximum is {maximum}." if load.new_target_count > maximum else "review the small teaching load; do not add filler targets.")
                    + (f" Authored bounds {override.minimum}-{override.maximum}: {override.reason}" if override else ""),
                    details={"task_id": source.task_id, "lesson_name": getattr(lesson, "name", "core"),
                             "new_target_count": load.new_target_count, "review_target_count": load.review_target_count,
                             "target_load": load.model_dump(mode="json")}))

    try:
        teaching_tasks = compile_task_teaching_plans(context, ordered_sources, concept_catalog=catalog, prior_refs=prior_refs)
    except (ValueError, KeyError):
        # Derivation validation reports blocked checks for every affected task,
        # even when the original source/schedule error is outside an MCP scope.
        teaching_tasks = None
    issues.extend(teaching_order_issues(context, ordered_sources, catalog, prior_refs, _teaching_tasks=teaching_tasks))
    issues.extend(_annotation_review_issues(context, ordered_sources, catalog))
    issues.extend(derivation_issues(context, ordered_sources, prior_refs, task_ids=task_scope, _teaching_tasks=teaching_tasks))
    return _filter_task_issues(level_dir, issues, task_scope)


def _normalize_task_scope(task_ids: Iterable[str] | None) -> set[str] | None:
    if task_ids is None:
        return None
    normalized = {str(task_id).strip() for task_id in task_ids if str(task_id).strip()}
    return normalized or None


def _filter_task_issues(level_dir: Path, issues: list[ValidationIssue], task_scope: set[str] | None) -> list[ValidationIssue]:
    if task_scope is None:
        return issues
    folded_scope = {task_id.casefold() for task_id in task_scope}
    scoped_paths = {str(task_file_path(level_dir, task_id)) for task_id in task_scope}
    return [issue for issue in issues if _issue_matches_task_scope(issue, folded_scope, scoped_paths)]


def _issue_matches_task_scope(issue: ValidationIssue, folded_scope: set[str], scoped_paths: set[str]) -> bool:
    if issue_details_match_task(issue.details or {}, folded_scope):
        return True
    location = str(issue.location or "")
    return any(location == path or location.startswith(f"{path}#") for path in scoped_paths)


def _validate_task_document(
    context: LevelContext,
    source: TaskSource,
    catalog: ConceptCatalog,
    *, _preparation=None,
) -> tuple[list[ValidationIssue], _LoadedTask]:
    issues: list[ValidationIssue] = []
    document = source.document
    issues.extend(_validate_task_lesson_contract(context, source, catalog))
    declared_refs = {concept.ref for concept in document.concepts}
    support_only_refs = {ref for ref, entry in catalog.items() if entry.get("support_only")}
    taught_refs = declared_refs - support_only_refs
    annotation_refs: set[str] = set().union(*(lesson_annotation_refs(lesson) for lesson in document.lessons if lesson.type in {"listening", "writing", "reading"}))
    producible_refs: set[str] = set()

    if source.task_id != document.task:
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-id-mismatch",
                str(source.path),
                f"tasks.yaml lists '{source.task_id}' but the task file declares '{document.task}'.",
                details={"expected": source.task_id, "actual": document.task},
            )
        )

    for ref in declared_refs:
        if ref not in catalog:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-concept-unknown",
                    str(source.path),
                    f"BackgroundJob declares unknown concept '{ref}'.",
                    details={"task_id": source.task_id, "concept_ref": ref},
                )
            )
        elif catalog[ref].get("support_only"):
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-concept-support-only-target",
                    str(source.path),
                    f"BackgroundJob declares support-only concept '{ref}' as a teaching target.",
                    details={"task_id": source.task_id, "concept_ref": ref},
                )
            )

    if not document.exercises and not document.scenarios and not any(lesson.type in {"listening", "video", "writing", "reading"} for lesson in document.lessons):
        return issues, _LoadedTask(source=source, declared_refs=declared_refs, taught_refs=taught_refs, annotation_refs=set())

    for gap in (communicative_expression_practice_gaps(source, catalog=catalog) if context.exercise_source == "course" else []):
        issues.append(
            _issue(
            context,
            Severity.ERROR,
            "task-communicative-expression-practice-missing",
            str(source.path),
                f"Communicative expression '{gap['concept_ref']}' needs an annotated recall example in its owning lesson.",
            details={"task_id": source.task_id, **gap},
            )
        )

    production_locations: dict[str, list[dict[str, int]]] = {}
    presentation_locations: dict[str, list[dict[str, int]]] = {}
    core_production_refs: set[str] = set()
    issues.extend(_validate_task_exercise_ids(context, source))
    for lesson_index, lesson in enumerate(document.lessons, start=1):
        if lesson.type == "reading":
            for key, block in lesson.annotated_fields():
                annotation_refs.update(_annotation_refs_from_text_fields(
                    context, location=f"{source.path}#reading:{lesson.name}.{key}",
                    text=block.text, annotated_text=block.validation_annotated_text(),
                    concept_occurrences=block.concept_occurrences, catalog=catalog, issues=issues,
                    task_id=source.task_id, issue_details={"task_id": source.task_id,
                        "material_kind": "reading", "lesson_name": lesson.name, "block_id": key},
                ))
            continue
        if lesson.type == "writing":
            for block in lesson.support_blocks:
                annotation_refs.update(_annotation_refs_from_text_fields(
                    context, location=f"{source.path}#writing:{lesson.name}.support_blocks[{block.id}]",
                    text=block.text, annotated_text=block.annotated_text,
                    concept_occurrences=block.concept_occurrences, catalog=catalog, issues=issues,
                    task_id=source.task_id, issue_details={"task_id": source.task_id,
                        "material_kind": "writing", "lesson_name": lesson.name, "block_id": block.id},
                ))
            continue
        if lesson.type == "listening":
            for cue in lesson.cues:
                annotation_refs.update(_annotation_refs_from_text_fields(
                    context,
                    location=f"{source.path}#listening:{lesson.name}.cues[{cue.id}]",
                    text=cue.text,
                    annotated_text=cue.annotated_text,
                    concept_occurrences=cue.concept_occurrences,
                    catalog=catalog,
                    issues=issues,
                    task_id=source.task_id,
                    issue_details={"task_id": source.task_id, "material_kind": "listening",
                                   "lesson_name": lesson.name, "cue_id": cue.id},
                ))
            continue
        if lesson.type not in {"core", "expansion"}:
            continue
        (
            exercise_issues,
            exercise_annotation_refs,
            exercise_producible_refs,
            lesson_production_locations,
            lesson_presentation_locations,
        ) = _validate_task_exercises(
            context,
            source,
            list(lesson.exercises),
            lesson_index,
            catalog,
            support_only_refs,
        )
        issues.extend(exercise_issues)
        annotation_refs.update(exercise_annotation_refs)
        producible_refs.update(exercise_producible_refs)
        if lesson.type == "core":
            core_production_refs.update(lesson_production_locations)
        for ref, locations in lesson_production_locations.items():
            production_locations.setdefault(ref, []).extend(locations)
        for ref, locations in lesson_presentation_locations.items():
            presentation_locations.setdefault(ref, []).extend(locations)

    core_taught_refs = (
        {concept.ref for concept in document.core_lesson.concepts} - support_only_refs if document.core_lesson is not None else set()
    )
    scenario_issues, scenario_annotation_refs, scenario_producible_refs = _validate_task_scenarios(
        context,
        source,
        catalog,
        core_taught_refs,
        core_production_refs,
    )
    issues.extend(scenario_issues)
    expansion_refs = {concept.ref for lesson in document.expansion_lessons for concept in lesson.concepts}
    reading_refs = set().union(*(lesson_annotation_refs(lesson) for lesson in document.lessons if lesson.type == "reading"))
    for ref in sorted(reading_refs & expansion_refs):
        issues.append(_issue(context, Severity.ERROR, "task-reading-uses-expansion-target", str(source.path),
            f"Reading uses expansion target '{ref}' before that expansion is scheduled.",
            details={"task_id": source.task_id, "concept_ref": ref}))
    writing_refs = set().union(*(lesson_annotation_refs(lesson) for lesson in document.lessons if lesson.type == "writing"))
    for ref in sorted(writing_refs & expansion_refs):
        issues.append(_issue(context, Severity.ERROR, "task-writing-uses-expansion-target", str(source.path),
            f"Writing support uses expansion target '{ref}' before that expansion is scheduled.",
            details={"task_id": source.task_id, "concept_ref": ref}))
    for ref in sorted(scenario_annotation_refs & expansion_refs):
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-perform-uses-expansion-target",
                str(source.path),
                f"Perform lesson uses expansion target '{ref}' before that expansion is available.",
                details={"task_id": source.task_id, "concept_ref": ref},
            )
        )
    annotation_refs.update(scenario_annotation_refs)
    producible_refs.update(scenario_producible_refs)

    for ref in sorted(taught_refs - producible_refs) if context.exercise_source == "course" else ():
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-concept-not-producible",
                str(source.path),
                f"BackgroundJob declares '{ref}' as taught, but it never appears in learner-producible content.",
                details={"task_id": source.task_id, "concept_ref": ref},
            )
        )
    for ref in sorted(annotation_refs):
        if ref not in catalog:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-concept-unknown",
                    str(source.path),
                    f"BackgroundJob content references unknown concept '{ref}'.",
                    details={"task_id": source.task_id, "concept_ref": ref},
                )
            )
    if context.exercise_source == "course":
        _add_nonlexical_presentation_errors(context, source, catalog, presentation_locations, issues)

    if context.validation_closure != OPEN_CLOSURE:
        annotation_refs = task_annotation_refs(source, context.target_inventory, level=context.level, _preparation=_preparation)
    return issues, _LoadedTask(source=source, declared_refs=declared_refs, taught_refs=taught_refs, annotation_refs=annotation_refs)


def _validate_task_lesson_contract(
    context: LevelContext,
    source: TaskSource,
    catalog: ConceptCatalog,
) -> list[ValidationIssue]:
    document = source.document
    if not document.lessons:
        return []
    issues: list[ValidationIssue] = []
    if context.exercise_source == "runtime" and document.exercises:
        issues.append(_issue(context, Severity.ERROR, "task-runtime-exercises-forbidden", str(source.path),
                             "Runtime-provided lessons cannot contain authored exercises.", details={"task_id": source.task_id}))
    core = document.core_lesson
    practice = document.practice_lesson
    if core is None:
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-core-missing",
                str(source.path),
                "BackgroundJob material must contain exactly one core lesson.",
                details={"task_id": source.task_id},
            )
        )
        return issues
    assessed_listening = any(
        lesson.type == "listening" and lesson.comprehension_questions for lesson in document.lessons
    )
    if core.exercises and practice is None and not assessed_listening and not any(lesson.type in {"writing", "reading"} for lesson in document.lessons):
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-practice-missing",
                str(source.path),
                "A task with authored instructional material must include Perform, Role Play, Writing, Reading, or Listening with comprehension questions.",
                details={"task_id": source.task_id},
            )
        )
    for lesson in document.lessons:
        if lesson.type == "role_play" and lesson.role_play.example_scenario is not None:
            issues.extend(_validate_role_play_example_scenario(context, source, lesson.role_play))
    seen_refs: dict[str, str] = {}
    for lesson in [core, *document.expansion_lessons]:
        lesson_name = "core" if lesson.type == "core" else f"expansion:{lesson.name}"
        for concept in lesson.concepts:
            if concept.extends and (lesson.type != "expansion" or catalog.get(concept.ref, {}).get("kind") != "communicative_expression"):
                issues.append(_issue(
                    context, Severity.ERROR, "task-expansion-invalid-extension", str(source.path),
                    "Only expansion expression targets may declare extends.",
                    details={"task_id": source.task_id, "concept_ref": concept.ref},
                ))
            previous = seen_refs.get(concept.ref)
            if previous is not None:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-lesson-concept-duplicate-owner",
                        str(source.path),
                        f"Concept '{concept.ref}' is targeted by both {previous} and {lesson_name} lessons.",
                        details={"task_id": source.task_id, "concept_ref": concept.ref},
                    )
                )
            else:
                seen_refs[concept.ref] = lesson_name

    for expansion in document.expansion_lessons:
        location = f"{source.path}#expansion:{expansion.name}"
        for concept in expansion.concepts:
            entry = catalog.get(concept.ref)
            if entry is not None and entry.get("kind") not in {"lexical", "communicative_expression"}:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-expansion-nonlexical-target",
                        location,
                        f"Expansion target '{concept.ref}' is neither lexical nor an expression variant and belongs in a core lesson.",
                        details={"task_id": source.task_id, "lesson_name": expansion.name, "concept_ref": concept.ref},
                    )
                )
            if entry is not None and entry.get("kind") == "communicative_expression":
                issues.extend(_validate_expression_extension(context, source, expansion, concept, catalog))
    return issues


def _validate_role_play_example_scenario(
    context: LevelContext,
    source: TaskSource,
    role_play,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    scenario = role_play.example_scenario
    turns = scenario.turns
    location = f"{source.path}#role_play.example_scenario"
    details = {"task_id": source.task_id}
    if len(turns) < 2 or turns[0].role != "interlocutor" or any(
        turns[i].role not in {"interlocutor", "learner"} or (i > 0 and turns[i].role == turns[i - 1].role)
        for i in range(len(turns))
    ):
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-role-play-example-turn-order",
                location,
                "Role-play example_scenario must have at least 2 alternating interlocutor/learner turns starting with interlocutor.",
                details=details,
            )
        )
    if turns:
        t0 = turns[0]
        t0_text = (
            t0.text or ""
            if t0.annotated_text is None
            else resolve_task_material_text_fields(t0.text, t0.annotated_text, context="role_play.example_scenario.turns[0]").plain_text
        )
        if t0_text.strip() != role_play.opening_question.strip():
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-role-play-example-opening-mismatch",
                    location,
                    f"Role-play example_scenario turn 0 ({t0_text!r}) must match role_play.opening_question ({role_play.opening_question!r}).",
                    details=details,
                )
            )
    declared_goals = set(role_play.goals)
    achieved: set[str] = set()
    for idx, turn in enumerate(turns):
        if turn.achieved_goals:
            if turn.role != "learner":
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-role-play-interlocutor-achieved-goal",
                        f"{location}.turns[{idx}]",
                        "Only learner turns in role_play.example_scenario may declare achieved_goals.",
                        details={**details, "turn_index": idx},
                    )
                )
            for goal in turn.achieved_goals:
                if goal not in declared_goals:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-role-play-unknown-achieved-goal",
                            f"{location}.turns[{idx}]",
                            f"achieved_goals references goal {goal!r} not declared in role_play.goals.",
                            details={**details, "turn_index": idx, "goal": goal},
                        )
                    )
                else:
                    achieved.add(goal)
        raw_text = turn.text if turn.role == "interlocutor" else turn.expect
        raw_ann = turn.annotated_text if turn.role == "interlocutor" else turn.expect_annotated_text
        if context.validation_closure != OPEN_CLOSURE and not raw_ann:
            expected_field = "annotated_text" if turn.role == "interlocutor" else "expect_annotated_text"
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-role-play-example-turn-unannotated",
                    f"{location}.turns[{idx}]",
                    f"Strict closure requires {expected_field} on role_play.example_scenario turn {idx}.",
                    details={**details, "turn_index": idx, "field": expected_field},
                )
            )
        if raw_text is not None or raw_ann is not None:
            plain = (
                raw_text or ""
                if raw_ann is None
                else resolve_task_material_text_fields(raw_text, raw_ann, context=f"role_play.example_scenario.turns[{idx}]").plain_text
            )
            sentences = [s for s in re.split(r"[.!?。！？]+", plain.strip()) if s.strip()]
            if len(sentences) >= 3:
                issues.append(
                    _issue(
                        context,
                        Severity.WARN,
                        "task-role-play-example-turn-dense",
                        f"{location}.turns[{idx}]",
                        f"Role-play example_scenario turn {idx} has {len(sentences)} sentences; prefer 1-2 short spoken sentences per turn.",
                        details={**details, "turn_index": idx, "sentence_count": len(sentences)},
                    )
                )
    missing_goals = [g for g in role_play.goals if g not in achieved]
    if missing_goals:
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-role-play-uncovered-goal",
                location,
                f"Role-play example_scenario must achieve all declared goals; missing: {missing_goals}",
                details={**details, "missing_goals": missing_goals},
            )
        )
    return issues


def _validate_expression_extension(
    context: LevelContext,
    source: TaskSource,
    expansion: ExpansionTaskLesson,
    concept: TaskConceptDeclaration,
    catalog: ConceptCatalog,
) -> list[ValidationIssue]:
    """Check evidence exists; semantic audits judge equivalence and useful contrast."""
    issues: list[ValidationIssue] = []
    core = source.document.core_lesson
    core_refs = {item.ref for item in core.concepts} if core else set()
    base = concept.extends
    details = {"task_id": source.task_id, "lesson_name": expansion.name, "concept_ref": concept.ref}
    location = f"{source.path}#expansion:{expansion.name}"
    if base not in core_refs or catalog.get(base, {}).get("kind") != "communicative_expression":
        issues.append(_issue(
            context, Severity.ERROR, "task-expansion-extension-base", location,
            f"Expression '{concept.ref}' must extend a communicative expression taught in this task's core.", details=details,
        ))
    elif context.exercise_source == "course" and not expression_recall_examples(core.exercises, base):
        issues.append(_issue(
            context, Severity.ERROR, "task-expansion-extension-base-unpracticed", location,
            f"Core expression '{base}' needs focused recall material before its variants.", details=details,
        ))
    if context.exercise_source == "runtime":
        return issues
    if not any(
        exercise.type == "presentation" and concept.ref in exercise.presentation_concepts and (exercise.explanation or "").strip()
        for exercise in expansion.exercises
    ):
        issues.append(_issue(
            context, Severity.ERROR, "task-expansion-expression-presentation", location,
            f"Expression '{concept.ref}' needs its own lesson's presentation explaining use and register.", details=details,
        ))
    if not expression_recall_examples(expansion.exercises, concept.ref):
        issues.append(_issue(
            context, Severity.ERROR, "task-expansion-expression-contrast", location,
            f"Expression '{concept.ref}' needs an annotated recall example in this expansion.",
            details=details,
        ))
    return issues


def _add_nonlexical_presentation_errors(
    context: LevelContext,
    source: TaskSource,
    catalog: ConceptCatalog,
    presentation_locations: dict[str, list[dict[str, int]]],
    issues: list[ValidationIssue],
) -> None:
    for concept in source.document.concepts:
        catalog_entry = catalog.get(concept.ref)
        if catalog_entry is None or catalog_entry.get("support_only") or _entry_is_lexical(catalog_entry):
            continue
        if presentation_locations.get(concept.ref):
            continue
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-presentation-missing",
                str(source.path),
                f"Non-lexical concept '{concept.ref}' must have a presentation exercise.",
                details={"task_id": source.task_id, "concept_ref": concept.ref},
            )
        )


_DEPENDENCY_EVIDENCE_CACHE: dict[tuple[int, str | None, str], tuple[ProviderGraph, Resolver, AnalysisStore]] = {}


def _dependency_evidence(
    context: LevelContext,
    *,
    address: TextLocation | None,
    text: str,
    annotated_text: str | None,
    concept_occurrences: list[ConceptOccurrence] | None = None,
    required: set[str] | None = None,
) -> tuple[set[str], set[int]]:
    if context.target_inventory is None or not annotated_text or not text:
        return set(), set()
    course_root = resolve_course_root(context.level_dir)
    cache_key = (id(context.target_inventory), context.level, str(course_root))
    cached = _DEPENDENCY_EVIDENCE_CACHE.get(cache_key)
    if cached is None:
        if len(_DEPENDENCY_EVIDENCE_CACHE) > 8:
            _DEPENDENCY_EVIDENCE_CACHE.clear()
        graph = ProviderGraph(context.target_inventory, context.level)
        base_matcher = Resolver.from_inventory(
            context.target_inventory,
            TextAnalyzer(context.language),
            context.level,
        )
        store = AnalysisStore(course_root)
        cached = (graph, base_matcher, store)
        _DEPENDENCY_EVIDENCE_CACHE[cache_key] = cached
    graph, base_matcher, store = cached
    if not graph.dependency_definitions:
        return set(), set()
    analysis = store.resolve(context.language, text, address).analysis
    if analysis is None:
        return set(), set()
    try:
        result = validate_annotation(
            context.target_inventory,
            annotated_text,
            level=context.level,
            validation_closure=context.validation_closure,
            analysis=analysis,
            required=required,
            concept_occurrences=concept_occurrences,
            _matcher=base_matcher.with_analyzer(TextAnalyzer(context.language, [analysis])),
        )
    except ValueError:
        return set(), set()
    matched_refs = {match.concept_ref for match in result.dependency_matches}
    literal_offsets: set[int] = set()
    for match in result.dependency_matches:
        defn = graph.definition(match.concept_ref)
        if not defn.roles:
            continue
        for binding in match.bindings:
            if binding.concept_ref is None and not defn.roles.get(binding.role, "").startswith("<"):
                literal_offsets.update(range(binding.start, binding.end))
    return matched_refs, literal_offsets


def _validate_task_exercises(
    context: LevelContext,
    source: TaskSource,
    exercises: list[TaskExercise],
    lesson_index: int,
    catalog: ConceptCatalog,
    support_only_refs: set[str],
) -> tuple[
    list[ValidationIssue],
    set[str],
    set[str],
    dict[str, list[dict[str, int]]],
    dict[str, list[dict[str, int]]],
]:
    issues: list[ValidationIssue] = []
    annotation_refs: set[str] = set()
    producible_refs: set[str] = set()
    production_locations: dict[str, list[dict[str, int]]] = {}
    presentation_locations: dict[str, list[dict[str, int]]] = {}
    target_locations: dict[str, int] = {}
    lesson = source.document.lessons[lesson_index - 1]
    lesson_refs = {concept.ref for concept in lesson.concepts} if lesson.type in {"core", "expansion"} else set()
    for exercise_index, exercise in enumerate(exercises, start=1):
        exercise_location = f"{source.path}#lessons[{lesson_index}].exercises[{exercise_index}]"
        text_refs = _annotation_refs_from_text_fields(
            context,
            location=exercise_location,
            text=exercise.text,
            annotated_text=exercise.annotated_text,
            concept_occurrences=exercise.concept_occurrences,
            catalog=catalog,
            issues=issues,
            task_id=source.task_id,
            issue_details={
                "task_id": source.task_id,
                "material_kind": "exercise",
                "exercise_type": exercise.type,
                "exercise_index": exercise_index,
                "role": "learner",
                "field": "text",
                "closure_role": "learner_target",
                "text_preview": _text_preview(exercise.text, exercise.annotated_text),
            },
        )
        target_text = _resolved_plain_text(context, exercise_location, exercise.text, exercise.annotated_text)
        exercise_address = TextLocation(
            level=context.level,
            task_id=source.task_id,
            lesson_type=lesson.type,
            lesson_name=getattr(lesson, "name", "") or "",
            exercise_id=exercise.id or "",
            field="annotated_text",
        )
        dep_refs, _ = _dependency_evidence(
            context,
            address=exercise_address,
            text=target_text,
            annotated_text=exercise.annotated_text,
            concept_occurrences=exercise.concept_occurrences,
            required=set(exercise.presentation_concepts) if exercise.type == "presentation" else None,
        )
        text_refs.update(dep_refs)
        producible_text_refs = text_refs
        duplicate_key = _duplicate_surface_key(target_text)

        selected_component_refs = set(exercise.presentation_concepts) if exercise.type == "presentation" else lesson_refs
        text_refs.update(_selected_decomposition_components(text_refs, selected_component_refs, catalog))
        producible_text_refs.update(
            _selected_decomposition_components(
                producible_text_refs,
                selected_component_refs,
                catalog,
            )
        )

        annotation_refs.update(text_refs)
        producible_refs.update(producible_text_refs)

        # Only presentations carry authored presentation_concepts (the concepts
        # the introduction explains). Utterances have none; their
        # reinforced concepts are whatever the learner produces.
        if exercise.type == "presentation":
            for concept_ref in exercise.presentation_concepts:
                annotation_refs.add(concept_ref)
                if concept_ref not in lesson_refs:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-presentation-target-outside-lesson",
                            exercise_location,
                            f"Presentation teaching target '{concept_ref}' is not a target of this lesson. "
                            "Keep reviewed language in annotations and explanations without declaring it as a new presentation target.",
                            details={"task_id": source.task_id, "exercise_index": exercise_index, "concept_ref": concept_ref},
                        )
                    )
                if concept_ref in support_only_refs:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-exercise-primary-support-only",
                            exercise_location,
                            f"Presentation concept '{concept_ref}' is support-only in the inventory.",
                            details={"task_id": source.task_id, "exercise_index": exercise_index, "concept_ref": concept_ref},
                        )
                    )
                catalog_entry = catalog.get(concept_ref)
                if catalog_entry is None:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-concept-unknown",
                            exercise_location,
                            f"Presentation concept is unknown: '{concept_ref}'.",
                            details={"task_id": source.task_id, "concept_ref": concept_ref},
                        )
                    )
                if concept_ref not in producible_text_refs:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-exercise-primary-not-in-text",
                            exercise_location,
                            f"Presentation concept '{concept_ref}' is not annotated in the learner target.",
                            details={"task_id": source.task_id, "exercise_index": exercise_index, "concept_ref": concept_ref},
                        )
                    )
                else:
                    presentation_locations.setdefault(concept_ref, []).append({"exercise_index": exercise_index})
            if not exercise.explanation:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-presentation-explanation",
                        exercise_location,
                        "Presentation must include an explanation in the course instruction language.",
                        details={
                            "task_id": source.task_id,
                            "exercise_index": exercise_index,
                            "concept_refs": list(exercise.presentation_concepts),
                        },
                    )
                )

        # Reinforcement counts by production: any concept the learner produces
        # in this exercise's target gets a practice location, regardless of any
        # authored primary.
        for ref in sorted(producible_text_refs):
            production_locations.setdefault(ref, []).append({"exercise_index": exercise_index})

        if duplicate_key:
            previous_index = target_locations.get(duplicate_key)
            if previous_index is not None:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-exercise-duplicate-target",
                        exercise_location,
                        f"Exercise duplicates the learner target of exercises[{previous_index}].",
                        details={
                            "task_id": source.task_id,
                            "exercise_index": exercise_index,
                            "previous_exercise_index": previous_index,
                            "target_text": target_text,
                        },
                    )
                )
            else:
                target_locations[duplicate_key] = exercise_index

    return (
        issues,
        annotation_refs,
        producible_refs,
        production_locations,
        presentation_locations,
    )


def _validate_task_exercise_ids(context: LevelContext, source: TaskSource) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen: dict[str, tuple[int, int]] = {}
    for lesson_index, lesson in enumerate(source.document.lessons, start=1):
        if lesson.type not in {"core", "expansion"}:
            continue
        for exercise_index, exercise in enumerate(lesson.exercises, start=1):
            if not exercise.id:
                continue
            previous = seen.get(exercise.id)
            if previous is None:
                seen[exercise.id] = (lesson_index, exercise_index)
                continue
            previous_lesson_index, previous_exercise_index = previous
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-exercise-duplicate-id",
                    f"{source.path}#lessons[{lesson_index}].exercises[{exercise_index}]",
                    (f"Exercise id '{exercise.id}' duplicates lessons[{previous_lesson_index}].exercises[{previous_exercise_index}]."),
                    details={
                        "task_id": source.task_id,
                        "lesson_index": lesson_index,
                        "exercise_index": exercise_index,
                        "previous_lesson_index": previous_lesson_index,
                        "previous_exercise_index": previous_exercise_index,
                        "exercise_id": exercise.id,
                    },
                )
            )
    return issues




def _validate_task_scenarios(
    context: LevelContext,
    source: TaskSource,
    catalog: ConceptCatalog,
    taught_refs: set[str],
    practiced_primary_refs: set[str],
) -> tuple[list[ValidationIssue], set[str], set[str]]:
    issues: list[ValidationIssue] = []
    annotation_refs: set[str] = set()
    producible_refs: set[str] = set()
    id_locations: dict[str, int] = {}

    for scenario_index, scenario in enumerate(source.document.scenarios, start=1):
        scenario_location = f"{source.path}#scenarios[{scenario_index}]"
        if scenario.id:
            previous_index = id_locations.get(scenario.id)
            if previous_index is not None:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-scenario-duplicate-id",
                        scenario_location,
                        f"Scenario id '{scenario.id}' duplicates scenarios[{previous_index}].",
                        details={
                            "task_id": source.task_id,
                            "scenario_index": scenario_index,
                            "previous_scenario_index": previous_index,
                            "scenario_id": scenario.id,
                        },
                    )
                )
            else:
                id_locations[scenario.id] = scenario_index
        if not scenario.turns:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-scenario-shape",
                    scenario_location,
                    "Scenario must include non-empty turns.",
                    details={"task_id": source.task_id, "scenario_index": scenario_index},
                )
            )
        learner_turn_count = sum(1 for turn in scenario.turns if _is_learner_authored_turn(turn))
        if scenario.turns and learner_turn_count < MIN_SCENARIO_LEARNER_TURNS:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-scenario-learner-turns",
                    scenario_location,
                    (
                        "Perform scenario must include a learner response. Judge whether the connected "
                        "exchange fulfills the task outcome in semantic review; do not pad it to a turn count."
                    ),
                    details={
                        "task_id": source.task_id,
                        "scenario_index": scenario_index,
                        "learner_turn_count": learner_turn_count,
                        "minimum_learner_turn_count": MIN_SCENARIO_LEARNER_TURNS,
                    },
                )
            )
        previous_speaker_role: str | None = None
        non_speaker_roles = {
            "visitor notice", "programme guide", "cafe menu", "notice",
            "sign", "menu", "schedule", "timetable", "email", "message",
        }
        for turn_index, turn in enumerate(scenario.turns, start=1):
            turn_location = f"{scenario_location}.turns[{turn_index}]"
            role_label = (turn.role or "").strip()
            if role_label.lower() in non_speaker_roles:
                previous_speaker_role = None
            else:
                if previous_speaker_role and role_label == previous_speaker_role:
                    issues.append(
                        _issue(
                            context,
                            Severity.WARN,
                            "task-scenario-consecutive-speaker",
                            turn_location,
                            f"Consecutive scenario turns repeat speaker '{role_label}'.",
                            details={
                                "task_id": source.task_id,
                                "scenario_index": scenario_index,
                                "turn_index": turn_index,
                                "role": role_label,
                            },
                        )
                    )
                previous_speaker_role = role_label or None
            if _is_learner_authored_turn(turn):
                if turn.expect is None and turn.expect_annotated_text is None:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-scenario-expect",
                            turn_location,
                            "Scenario learner turn must declare expect or expect_annotated_text.",
                            details={"task_id": source.task_id, "scenario_index": scenario_index, "turn_index": turn_index},
                        )
                    )
                expect_refs = _annotation_refs_from_text_fields(
                    context,
                    location=f"{turn_location}.expect",
                    text=turn.expect,
                    annotated_text=turn.expect_annotated_text,
                    concept_occurrences=turn.concept_occurrences,
                    catalog=catalog,
                    issues=issues,
                    optional=context.validation_closure == OPEN_CLOSURE,
                    task_id=source.task_id,
                    issue_details={
                        "task_id": source.task_id,
                        "material_kind": "scenario",
                        "scenario_index": scenario_index,
                        "turn_index": turn_index,
                        "role": "learner",
                        "field": "expect",
                        "closure_role": "learner_target",
                        "text_preview": _text_preview(turn.expect, turn.expect_annotated_text),
                    },
                )
                annotation_refs.update(expect_refs)
                producible_refs.update(expect_refs)
                for ref in sorted((expect_refs & taught_refs) - practiced_primary_refs):
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-scenario-unpracticed-concept",
                            turn_location,
                            f"Scenario uses task concept '{ref}' before any exercise targets it as primary.",
                            details={
                                "task_id": source.task_id,
                                "scenario_index": scenario_index,
                                "turn_index": turn_index,
                                "concept_ref": ref,
                            },
                        )
                    )
            else:
                if turn.text is None and turn.annotated_text is None:
                    issues.append(
                        _issue(
                            context,
                            Severity.ERROR,
                            "task-scenario-turn-text",
                            turn_location,
                            "Scenario non-learner turn must declare text or annotated_text.",
                            details={"task_id": source.task_id, "scenario_index": scenario_index, "turn_index": turn_index},
                        )
                    )
                text_refs = _annotation_refs_from_text_fields(
                    context,
                    location=turn_location,
                    text=turn.text,
                    annotated_text=turn.annotated_text,
                    concept_occurrences=turn.concept_occurrences,
                    catalog=catalog,
                    issues=issues,
                    optional=True,
                    task_id=source.task_id,
                    issue_details={
                        "task_id": source.task_id,
                        "material_kind": "scenario",
                        "scenario_index": scenario_index,
                        "turn_index": turn_index,
                        "role": "nonlearner",
                        "field": "text",
                        "closure_role": "partner_context",
                        "text_preview": _text_preview(turn.text, turn.annotated_text),
                    },
                )
                annotation_refs.update(text_refs)
                _add_nonlearner_unannotated_issue(
                    context,
                    source,
                    issues,
                    location=turn_location,
                    text=turn.text,
                    annotated_text=turn.annotated_text,
                    catalog=catalog,
                    material_kind="scenario",
                    indexes={"scenario_index": scenario_index, "turn_index": turn_index},
                    concept_occurrences=turn.concept_occurrences,
                )

    annotation_refs.update(_selected_decomposition_components(annotation_refs, taught_refs, catalog))
    producible_refs.update(_selected_decomposition_components(producible_refs, taught_refs, catalog))
    return issues, annotation_refs, producible_refs


def _selected_decomposition_components(
    parent_refs: set[str],
    selected_refs: set[str],
    catalog: ConceptCatalog,
) -> set[str]:
    projected: set[str] = set()
    pending = list(parent_refs)
    while pending:
        parent_ref = pending.pop()
        entry = catalog.get(parent_ref, {})
        component_refs = [str(component["ref"]) for component in entry.get("components") or []]
        component_refs.extend(entry.get("expanded_component_refs") or [])
        for component_ref in component_refs:
            if component_ref not in selected_refs or component_ref in projected:
                continue
            projected.add(component_ref)
            pending.append(component_ref)
    return projected


def _is_learner_authored_turn(turn: TaskScriptTurn) -> bool:
    return turn.role.strip().lower() == "learner"


def _add_nonlearner_unannotated_issue(
    context: LevelContext,
    source: TaskSource,
    issues: list[ValidationIssue],
    *,
    location: str,
    text: str | None,
    annotated_text: str | None,
    catalog: ConceptCatalog,
    material_kind: str,
    indexes: dict[str, int],
    concept_occurrences: list[ConceptOccurrence] | None = None,
) -> None:
    if context.validation_closure == OPEN_CLOSURE:
        return
    if concept_occurrences:
        return  # Occurrence validity and remaining gaps are checked separately.
    if _has_annotated_surface(text, annotated_text):
        return
    if not isinstance(text, str) or not text.strip():
        return
    if not _plain_nonlearner_text_needs_annotation(text, catalog):
        return
    issues.append(
        _issue(
            context,
            Severity.ERROR,
            "task-sentence-unannotated",
            location,
            "Non-learner turn uses closure-relevant plain text without annotations; strict closure cannot verify its concept prerequisites.",
            details={
                "task_id": source.task_id,
                "material_kind": material_kind,
                "role": "nonlearner",
                "field": "text",
                "closure_role": "partner_context",
                "text_preview": _text_preview(text, annotated_text),
                **indexes,
            },
        )
    )


def _plain_nonlearner_text_needs_annotation(text: str, catalog: ConceptCatalog) -> bool:
    if _is_generic_nonlearner_acknowledgement(text):
        return False
    if "?" in text or "？" in text:
        return True
    for entry in catalog.values():
        if entry.get("support_only"):
            continue
        if entry.get("skill_type") == "function_words":
            continue
        concept = str(entry.get("concept", "")).strip()
        if not concept or "<" in concept:
            continue
        if concept.isascii() and len(concept) < 3:
            continue
        if _surface_contains_concept(text, concept):
            return True
    return False


def _is_generic_nonlearner_acknowledgement(text: str) -> bool:
    normalized = " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())
    return normalized in _GENERIC_NONLEARNER_ACKNOWLEDGEMENTS


def _surface_contains_concept(text: str, concept: str) -> bool:
    if concept.isascii():
        return re.search(rf"(?<!\w){re.escape(concept.casefold())}(?!\w)", text.casefold()) is not None
    return concept in text


def _text_preview(text: str | None, annotated_text: str | None, *, limit: int = 160) -> str:
    source = text if isinstance(text, str) and text.strip() else annotated_text
    preview = " ".join(str(source or "").split())
    if len(preview) <= limit:
        return preview
    return f"{preview[: limit - 1].rstrip()}..."


def _resolved_plain_text(context: LevelContext, location: str, text: str | None, annotated_text: str | None) -> str:
    if text is None and annotated_text is None:
        return ""
    resolved = resolve_task_material_text_fields(text, annotated_text, context=location)
    if _is_open_plain_surface(context, text=text, annotated_text=annotated_text, errors=resolved.errors):
        return str(text or "").strip()
    if resolved.errors:
        return ""
    return resolved.plain_text.strip()


def _duplicate_surface_key(text: str) -> str:
    return " ".join(text.split()).casefold()


def _annotation_refs_from_text_fields(
    context: LevelContext,
    *,
    location: str,
    text: str | None,
    annotated_text: str | None,
    catalog: ConceptCatalog,
    issues: list[ValidationIssue],
    optional: bool = False,
    task_id: str = "",
    issue_details: dict[str, object] | None = None,
    concept_occurrences: list[ConceptOccurrence] | None = None,
) -> set[str]:
    if optional and not _has_annotated_surface(text, annotated_text) and not concept_occurrences:
        return set()
    if text is None and annotated_text is None:
        return set()
    resolved = resolve_task_material_text_fields(text, annotated_text, context=location)
    if not concept_occurrences and _is_open_plain_surface(context, text=text, annotated_text=annotated_text, errors=resolved.errors):
        return set()
    for error in resolved.errors:
        issues.append(_task_material_text_error_issue(context, location, error, issue_details=issue_details))
    occurrence_nodes = []
    occurrence_surfaces = []
    if not resolved.errors:
        for occurrence in concept_occurrences or []:
            try:
                node, surface = resolve_occurrence(literal_component_evidence(resolved.nodes, catalog), occurrence)
                occurrence_nodes.append(node)
                occurrence_surfaces.append(surface)
            except ValueError as error:
                issues.append(_issue(context, Severity.ERROR, "task-concept-occurrence-invalid", location, str(error),
                                     details={"task_id": task_id, "concept_ref": occurrence.concept_ref}))
        occurrence_evidence = [
            (node.ref, frozenset(position for position in surface.positions if position is not None))
            for node, surface in zip(occurrence_nodes, occurrence_surfaces)
        ]
        pattern_literals = []
        for node, surface in zip(occurrence_nodes, occurrence_surfaces):
            entry = catalog.get(node.ref, {})
            if entry.get("kind") != "skill":
                continue
            template = str(entry.get("concept") or "")
            if not _PLACEHOLDER_RE.search(template):
                continue
            slots = placeholder_ranges(
                template, render_nodes(node.children), language=entry.get("language", ""),
                literal_realizations=annotation_literal_realizations(node, catalog),
            )
            if slots is None:
                continue
            filler_positions = {position for start, end in slots for position in range(start, end)}
            membership = frozenset(position for position in surface.positions if position is not None)
            literals = frozenset(position for index, position in enumerate(surface.positions)
                                 if position is not None and index not in filler_positions)
            pattern_literals.append((node.ref, membership, literals))
        _add_pattern_slot_annotation_issues(
            context, location=location, task_id=task_id, nodes=resolved.nodes, catalog=catalog,
            issues=issues, occurrence_evidence=occurrence_evidence, pattern_literals=pattern_literals,
        )
        for node, surface in zip(occurrence_nodes, occurrence_surfaces):
            _add_pattern_slot_annotation_issues(
                context, location=location, task_id=task_id, nodes=[node], catalog=catalog,
                issues=issues, report_redundant_nesting=False,
                occurrence_evidence=occurrence_evidence, source_positions=surface.positions,
                pattern_literals=pattern_literals,
            )
    refs: set[str] = set()
    for annotation in collect_annotations([*resolved.nodes, *occurrence_nodes]):
        try:
            refs.add(normalize_course_concept_ref(annotation["ref"]))
        except ValueError:
            issues.append(
                _issue(
                    context,
                    Severity.ERROR,
                    "task-concept-ref",
                    location,
                    f"Invalid concept reference '{annotation['ref']}'.",
                    details={"concept_ref": annotation["ref"]},
                )
            )
    if not refs and not resolved.errors and not optional:
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-sentence-unannotated",
                location,
                "BackgroundJob material sentence must include at least one Concept annotation.",
                details={
                    **(issue_details or {}),
                    "severity_reason": "strict_closure",
                },
            )
        )
    return refs


def _annotation_review_issues(
    context: LevelContext,
    sources: list[TaskSource],
    catalog: ConceptCatalog,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    try:
        exclusions = {record.match.match_id: record for record in load_annotation_exclusions(context.level_dir)}
    except (ValueError, OSError) as error:
        issues.append(
            _issue(context, Severity.ERROR, "annotation-exclusions-load", str(context.level_dir / "annotation_exclusions.yaml"), str(error))
        )
        exclusions = {}
    units = [(source, adapter, find_annotation_matches(adapter.unit, catalog)) for source in sources for adapter in task_review_units(source)]
    counts = Counter(match.match_id for _, _, matches in units for match in matches)
    for source, adapter, matches in units:
        if context.validation_closure != OPEN_CLOSURE:
            content = adapter.unit.content
            resolved = resolve_task_material_text_fields(content.text, content.annotated_text, context=adapter.location)
            nodes = resolved.nodes
            if resolved.errors and all(error.code == "annotated_text_required" for error in resolved.errors):
                nodes = [content.text or ""]
            elif resolved.errors:
                nodes = []  # Syntax and text/annotation mismatches have their own errors.
            uncovered = unannotated_content_spans(nodes, catalog, concept_occurrences=content.concept_occurrences)
            if uncovered and content.annotated_text:
                plain_text = render_nodes(nodes)
                details = adapter.details
                address = None
                task_id = details.get("task_id")
                if isinstance(task_id, str):
                    is_scenario = details.get("material_kind") in {"scenario", "scenario_turn"}
                    lesson_type = str(details.get("lesson_type") or ("perform" if is_scenario else "core"))
                    field_name = "expect_annotated_text" if details.get("field") == "expect" else "annotated_text"
                    ex_id = str(details.get("exercise_id") or "")
                    ex_idx = details.get("exercise_index")
                    if not ex_id and isinstance(ex_idx, int) and 1 <= ex_idx <= len(source.document.exercises):
                        ex_id = source.document.exercises[ex_idx - 1].id or ""
                    raw_turn = details.get("turn_index")
                    turn_index = (raw_turn - 1) if is_scenario and isinstance(raw_turn, int) and raw_turn >= 1 else None
                    address = TextLocation(
                        level=context.level,
                        task_id=task_id,
                        lesson_type=lesson_type,
                        lesson_name=str(details.get("lesson_name") or ""),
                        exercise_id=ex_id,
                        field=field_name,
                        turn_index=turn_index,
                    )
                _, literal_offsets = _dependency_evidence(
                    context,
                    address=address,
                    text=plain_text,
                    annotated_text=content.annotated_text,
                    concept_occurrences=content.concept_occurrences,
                )
                if literal_offsets:
                    uncovered = [
                        span
                        for span in uncovered
                        if not all(
                            idx in literal_offsets or unicodedata.category(plain_text[idx])[0] not in "LMNS"
                            for idx in range(span.start, span.end)
                        )
                    ]
            if uncovered:
                issues.append(
                    _issue(
                        context,
                        Severity.ERROR,
                        "task-text-unannotated-span",
                        adapter.location,
                        "Strict closure requires every content span to be covered by a Concept annotation: "
                        + ", ".join(repr(span.text) for span in uncovered)
                        + ". Use the correct realized Concept or prepare missing language; an inventory-match exclusion does not supply coverage.",
                        details={
                            **adapter.details,
                            "severity_reason": "strict_closure",
                            "unannotated_spans": [span.model_dump() for span in uncovered],
                        },
                    )
                )
        active = [
            match
            for match in matches
            if counts[match.match_id] != 1
            or match.match_id not in exclusions
            or exclusions[match.match_id].match.revision != match.revision
        ]
        gaps: dict[tuple[int, int], dict[str, object]] = {}
        for match in active:
            gap = gaps.setdefault(
                (match.start, match.end),
                {
                    "text": match.text,
                    "start": match.start,
                    "end": match.end,
                    "candidate_concept_refs": [],
                },
            )
            gap["candidate_concept_refs"].append(match.candidate.ref)
        _add_partial_annotation_issues(
            context,
            location=adapter.location,
            nodes=[],
            catalog=catalog,
            issues=issues,
            task_id=adapter.unit.source.task_id,
            issue_details={**adapter.details, "annotation_match_ids": [match.match_id for match in active[:20]]},
            gaps=list(gaps.values()),
        )
    return issues


def _add_partial_annotation_issues(
    context: LevelContext,
    *,
    location: str,
    nodes: list[str | AnnotationNode],
    catalog: ConceptCatalog,
    issues: list[ValidationIssue],
    issue_details: dict[str, object] | None,
    task_id: str,
    gaps: list[dict[str, object]] | None = None,
) -> None:
    if gaps is None:
        gaps = [gap.model_dump(exclude={"occurrence"}) for gap in annotation_gaps(nodes, catalog)]
    if not gaps:
        return
    issues.append(
        _issue(
            context,
            Severity.WARN,
            "task-text-partially-annotated",
            location,
            "Unannotated text matches inventory Concepts: "
            + ", ".join(repr(gap["text"]) for gap in gaps[:20])
            + ". Review each occurrence and annotate the appropriate meaning or construction; surface matching does not establish its sense.",
            details={
                **(issue_details or {}),
                "task_id": task_id,
                "annotation_gaps": gaps[:20],
                "annotation_gaps_omitted_count": max(0, len(gaps) - 20),
            },
        )
    )


def _task_material_text_error_issue(
    context: LevelContext,
    location: str,
    error: object,
    *,
    issue_details: dict[str, object] | None,
) -> ValidationIssue:
    code = str(getattr(error, "code", ""))
    if code == "annotated_text_required":
        return _issue(
            context,
            Severity.ERROR,
            "task-sentence-unannotated",
            location,
            str(getattr(error, "message", "")),
            details={
                **(issue_details or {}),
                "severity_reason": "strict_closure",
            },
        )
    return _issue(
        context,
        Severity.ERROR,
        f"task-{code.replace('_', '-')}",
        location,
        str(getattr(error, "message", "")),
        details=issue_details,
    )


def _add_pattern_slot_annotation_issues(
    context: LevelContext,
    *,
    location: str,
    task_id: str,
    nodes: list[str | AnnotationNode],
    catalog: ConceptCatalog,
    issues: list[ValidationIssue],
    report_redundant_nesting: bool = True,
    occurrence_evidence: list[tuple[str, frozenset[int]]] | None = None,
    source_positions: tuple[int | None, ...] | None = None,
    pattern_literals: list[tuple[str, frozenset[int], frozenset[int]]] | None = None,
) -> None:
    if source_positions is None:
        source_positions = tuple(range(len(render_nodes(nodes))))
    for node, node_start, node_end in _annotation_nodes_with_ranges(nodes):
        entry = catalog.get(node.ref)
        if entry is None:
            continue
        concept_text = str(entry.get("concept") or "")
        language = entry.get("language", "")
        parent_surface = render_nodes(node.children)
        direct_children = list(_direct_annotation_children_with_ranges(node))
        protected_ranges = tuple((start, end) for _, start, end in direct_children)
        literal_realizations = annotation_literal_realizations(node, catalog)
        # Import projects every authored template onto its actual occurrence.
        # A failed projection is invalid material, not an abstract citation
        # exemption. Plain lexical citations have no slots and remain free to
        # realize inflected forms (e.g. cucinare -> cucin- in cucinato).
        if _PLACEHOLDER_RE.search(concept_text) and placeholder_ranges(
            concept_text, parent_surface, protected_ranges=protected_ranges, language=language,
            literal_realizations=literal_realizations,
        ) is None:
            issues.append(_issue(
                context,
                Severity.ERROR,
                "task-pattern-realization-mismatch",
                location,
                f"Surface {parent_surface!r} does not realize template {concept_text!r} for '{node.ref}'.",
                details={"task_id": task_id, "concept_ref": node.ref, "expected": concept_text, "actual": parent_surface},
            ))
            continue
        realized_placeholder_ranges = _annotation_placeholder_ranges(
            concept_text, parent_surface, protected_ranges=protected_ranges, language=language,
            literal_realizations=literal_realizations,
        )
        parent_positions = source_positions[node_start:node_end]
        parent_membership = frozenset(position for position in parent_positions if position is not None)
        # A separately declared, validated occurrence can fill a slot without
        # becoming an inline child. Count only its actual selected characters,
        # never its bounding box or gaps. Requiring containment in one slot and
        # a proper subset of the parent prevents self/circular wrapper credit.
        slot_evidence = {}
        for slot_start, slot_end in realized_placeholder_ranges or ():
            slot_membership = frozenset(position for position in parent_positions[slot_start:slot_end] if position is not None)
            slot_evidence[(slot_start, slot_end)] = [
                (ref, positions) for ref, positions in occurrence_evidence or []
                if ref != node.ref and catalog.get(ref) is not None and positions
                and positions < parent_membership and positions <= slot_membership
            ]
        for child, child_start, child_end in direct_children:
            child_entry = catalog.get(child.ref)
            if child_entry is None:
                continue
            # Only diagnose redundant nesting when projection establishes the
            # child's position. Template mismatches were rejected above.
            if realized_placeholder_ranges is None:
                continue
            is_slot_filler = any(child_start < slot_end and child_end > slot_start for slot_start, slot_end in realized_placeholder_ranges)
            if is_slot_filler:
                continue
            child_surface = render_nodes(child.children)
            if any(
                (part.surface_start, part.surface_end) == (child_start, child_end)
                and concept_text[part.citation_start:part.citation_end].casefold() != child_surface.casefold()
                for part in literal_realizations
            ):
                # This annotation establishes the non-literal lexical
                # realization; removing it would lose the alignment evidence.
                continue
            declared_literal = any(
                component["ref"] == child.ref
                and project_literal_range(concept_text, parent_surface, component["start"], component["end"], language=language,
                                          literal_realizations=literal_realizations) == (child_start, child_end)
                for component in entry.get("components") or []
            )
            if not declared_literal and not _is_exact_literal_component_candidate(
                parent_text=concept_text,
                child_text=str(child_entry.get("concept") or ""),
                child_surface=child_surface,
            ):
                continue
            if not report_redundant_nesting:
                continue
            details: dict[str, object] = {
                "parent_concept_ref": node.ref,
                "child_concept_ref": child.ref,
                "child_surface": child_surface,
            }
            if task_id:
                details["task_id"] = task_id
            issues.append(
                _issue(
                    context,
                    Severity.WARN,
                    "task-annotation-nesting-non-slot",
                    location,
                    f"Concept '{child.ref}' is nested inside '{node.ref}' but does not realize one of its template placeholders. "
                    "Declare reusable literal components once in the parent Concept's decomposition and remove the redundant inner annotation; retain inner annotations for template fillers.",
                    details=details,
                )
            )
        placeholders = _PLACEHOLDER_RE.findall(concept_text)
        if not placeholders:
            continue
        # Count covered slot regions, not child nodes. A person-associated
        # conjugation can span both the subject and finite-verb slots of a
        # word-order pattern. Conversely, two annotations inside one slot do
        # not prepare a different, bare slot.
        covered_positions = {
            position
            for child, start, end in direct_children if catalog.get(child.ref) is not None
            for position in range(start, end)
        }
        selected_filler_positions = {
            position for evidence in slot_evidence.values() for _, positions in evidence for position in positions
        }
        covered_positions.update(
            index for index, position in enumerate(parent_positions) if position in selected_filler_positions
        )
        covered_positions.update(contracted_fixed_positions(
            concept_text, parent_surface, language=language, literal_realizations=literal_realizations,
        ))
        if entry.get("kind") == "skill":
            # Overlapping grammar may supply a fixed head: heb from a Dutch
            # compound fills a finite-verb slot, while have from have to <verb>
            # fills the verb slot of We <verb>. Skill type does not determine
            # whether literal coverage is valid. Never credit template fillers,
            # omitted gaps or a coextensive/self wrapper. Provider constraints
            # above still require actual Concept identities, not these letters.
            literal_positions = {
                position for ref, membership, literals in pattern_literals or []
                if ref != node.ref and membership != parent_membership
                for position in literals
            }
            covered_positions.update(
                index for index, position in enumerate(parent_positions) if position in literal_positions
            )
        annotated_slot_count = sum(
            all(position in covered_positions for position in range(start, end) if parent_surface[position].isalnum())
            for start, end in realized_placeholder_ranges or ()
        )
        background_slot_count = 0
        placeholder_count = len(placeholders)
        if annotated_slot_count + background_slot_count >= placeholder_count:
            continue
        details: dict[str, object] = {
            "concept_ref": node.ref,
            "placeholders": [placeholder.strip("<>") for placeholder in placeholders],
            "placeholder_count": placeholder_count,
            "annotated_slot_count": annotated_slot_count,
            "background_slot_count": background_slot_count,
            "missing_slot_count": placeholder_count - annotated_slot_count - background_slot_count,
        }
        if task_id:
            details["task_id"] = task_id
        issues.append(
            _issue(
                context,
                Severity.ERROR,
                "task-pattern-slot-unannotated",
                location,
                f"Pattern concept '{node.ref}' has {placeholder_count} placeholder slot(s), but nested annotations cover only {annotated_slot_count} complete slot filler(s). Annotate each slot filler inside the pattern span.",
                details=details,
            )
        )


def _annotation_nodes_with_ranges(
    nodes: list[str | AnnotationNode], offset: int = 0,
) -> Iterable[tuple[AnnotationNode, int, int]]:
    cursor = offset
    for node in nodes:
        if isinstance(node, str):
            cursor += len(node)
            continue
        end = cursor + len(render_nodes(node.children))
        yield node, cursor, end
        yield from _annotation_nodes_with_ranges(node.children, cursor)
        cursor = end


def _direct_annotation_children_with_ranges(
    node: AnnotationNode,
) -> Iterable[tuple[AnnotationNode, int, int]]:
    cursor = 0
    for child in node.children:
        if isinstance(child, str):
            cursor += len(child)
            continue
        surface = render_nodes(child.children)
        end = cursor + len(surface)
        yield child, cursor, end
        cursor = end


def _named_annotation_placeholder_ranges(
    concept_text: str,
    annotated_surface: str,
    *,
    protected_ranges: tuple[tuple[int, int], ...] = (),
    language: str = "",
    literal_realizations: tuple[LiteralAlignment, ...] = (),
) -> tuple[tuple[str, int, int], ...] | None:
    """Project named placeholders while accepting slash-listed fixed alternatives."""

    placeholders = list(_PLACEHOLDER_RE.finditer(concept_text))
    if not placeholders:
        return ()
    ranges = placeholder_ranges(concept_text, annotated_surface, protected_ranges=protected_ranges, language=language,
                                literal_realizations=literal_realizations)
    if ranges is None:
        without_terminal_punctuation = concept_text.rstrip(" \t\r\n.!?…。！？")
        if without_terminal_punctuation != concept_text:
            return _named_annotation_placeholder_ranges(
                without_terminal_punctuation, annotated_surface, protected_ranges=protected_ranges, language=language,
                literal_realizations=literal_realizations,
            )
        return None
    return tuple(
        (placeholder.group().strip("<>").strip(), *span)
        for placeholder, span in zip(placeholders, ranges, strict=True)
    )


def _is_exact_literal_component_candidate(
    *,
    parent_text: str,
    child_text: str,
    child_surface: str,
) -> bool:
    """Return true only for a high-confidence reusable literal occurrence."""

    if not child_text or _PLACEHOLDER_RE.search(child_text) or _ALTERNATIVE_VARIABLE_RE.search(child_text):
        return False
    normalized_child_text = child_text.strip().rstrip(".!?…。！？").casefold()
    normalized_child_surface = child_surface.strip().rstrip(".!?…。！？").casefold()
    if not normalized_child_text or normalized_child_text != normalized_child_surface:
        return False
    literal_parent = _PLACEHOLDER_RE.sub(" ", parent_text)
    literal_parent = _ALTERNATIVE_VARIABLE_RE.sub(" ", literal_parent)
    return normalized_child_surface in literal_parent.casefold()


def _has_annotated_surface(*values: str | None) -> bool:
    return any(isinstance(value, str) and "](concept:" in value for value in values)


def _is_open_plain_surface(
    context: LevelContext,
    *,
    text: str | None,
    annotated_text: str | None,
    errors: tuple[object, ...],
) -> bool:
    if context.validation_closure != OPEN_CLOSURE:
        return False
    if not isinstance(text, str) or "](concept:" in text:
        return False
    if annotated_text is not None:
        # Open courses may spell out unchanged background text in either field.
        # Preserve validation of mismatches and actual Concept annotations.
        return annotated_text == text and bool(text.strip()) and not errors
    return len(errors) == 1 and getattr(errors[0], "code", "") == "annotated_text_required"


def _issue(
    context: LevelContext,
    severity: str,
    rule: str,
    location: str,
    message: str,
    *,
    details: dict[str, object] | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        severity=severity,
        rule=rule,
        location=location,
        message=message,
        details=details or {},
        level=context.level,
    )
