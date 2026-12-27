"""Exercise-level preparation and saved derivations in Concept Set template courses."""

from __future__ import annotations

from .analysis_store import AnalysisStore, TextLocation, address_for_material
from .annotation_validation import AnnotationCandidate, AnnotationIssue, propose_annotations, validate_annotation
from .concept_occurrences import ConceptOccurrence
from .construction_matching import Resolver
from .context import LevelContext, resolve_course_root
from .course_project import OPEN_CLOSURE, STRICT_CLOSURE
from .exports.compiler import compile_task_teaching_plans
from .issues import Severity, ValidationIssue
from .lesson_planning import lesson_address
from .linguistic_analysis import TextAnalyzer
from .linguistic_coverage import PACK_UNCHECKED_RULE
from .task_files import TaskExercise, task_document_payload
from .task_material_text import ResolvedTaskMaterialText, parse_annotated_text, render_nodes
from .teaching_plan import exercise_source_key


def material_fields(value, *, include_unannotated_opening=False):
    if isinstance(value, dict):
        opening = value.get("role_play")
        if include_unannotated_opening and isinstance(opening, dict) and not opening.get("annotated_text"):
            yield "annotated_text", None, opening
        for field, item in value.items():
            if field in {"annotated_text", "expect_annotated_text"} and item:
                yield field, item, value
            elif isinstance(item, (dict, list)):
                yield from material_fields(item, include_unannotated_opening=include_unannotated_opening)
    elif isinstance(value, list):
        for item in value:
            yield from material_fields(item, include_unannotated_opening=include_unannotated_opening)


def _match_opening(inventory, text, **context):
    proposals = propose_annotations(inventory, text, **context)
    if proposals.automatic_candidate_id is not None:
        return next(candidate for candidate in proposals.candidates if candidate.candidate_id == proposals.automatic_candidate_id)
    count = proposals.valid_candidate_count
    if proposals.search_truncated:
        message = "The candidate search for the role-play opening reached its limit. Inspect the readings and select or supply the intended one."
    elif count:
        message = f"The role-play opening has {count} valid readings. Select the one the partner means in this situation."
    else:
        message = "The role-play opening has no valid reading at this lesson. Inspect its vocabulary, grammar and preparation."
    return AnnotationCandidate(annotated_text=text, concept_refs=[], issues=[
        AnnotationIssue(code="opening_reading_required", message=message),
    ])


def pack_derivation_issues(
    context: LevelContext, store: AnalysisStore, grammar: Resolver, pack_id: str,
    exercise: TaskExercise, pair: ResolvedTaskMaterialText, location: str,
) -> list[ValidationIssue]:
    """Check a parsed pack exercise with its own saved evidence, outside the task schedule."""
    address = TextLocation.for_pack(context.level, pack_id, exercise.id) if exercise.id else None
    details = {
        "object_ref": f"vocab_pack:{pack_id}",
        "pack_id": pack_id, "exercise_id": exercise.id, "text_preview": pair.plain_text,
        "address": address.model_dump(mode="json") if address else None,
        "material_key": address.key() if address else location,
    }
    issues = []
    try:
        facts = store.resolve(context.language, pair.plain_text, address, legacy=exercise.analysis)
        if facts.source == "stale":
            raise ValueError("; ".join(facts.diagnostics))
        unchecked = list(facts.diagnostics)
        checks = [{"code": "analysis_unavailable", "message": message} for message in facts.diagnostics]
        errors = []
        if facts.analysis:
            result = validate_annotation(
                context.target_inventory, pair.annotated_text,
                validation_closure=context.validation_closure, level=context.level,
                analysis=facts.analysis, concept_occurrences=tuple(exercise.concept_occurrences),
                _matcher=grammar.with_analyzer(TextAnalyzer(context.language, [facts.analysis])),
            )
            errors = result.issues
            unchecked.extend(result.unchecked)
            checks.extend(check.model_dump(mode="json") for check in result.unchecked_checks)
        if unchecked:
            issues.append(ValidationIssue(
                Severity.INFO, PACK_UNCHECKED_RULE, location, "; ".join(unchecked),
                details={**details, "unchecked": unchecked, "unchecked_checks": checks}, level=context.level,
            ))
    except ValueError as error:
        errors = [AnnotationIssue(code="invalid_annotation", message=str(error))]
    for error in errors:
        issues.append(ValidationIssue(
            Severity.ERROR, "vocab-pack-derivation-" + error.code, location, error.message,
            details={**details, "concept_refs": error.concept_refs, "provider": error.provider,
                     "concept_labels": {ref: grammar.graph.definition(ref).text for ref in error.concept_refs
                                        if ref in grammar.graph.concepts},
                     "start": error.start, "end": error.end}, level=context.level,
        ))
    return issues


def derivation_issues(context, sources, prior_refs, *, task_ids=None, _teaching_tasks=None):
    if context.validation_closure == OPEN_CLOSURE:
        return []
    sources = tuple(sources)
    issues = []
    store = AnalysisStore(resolve_course_root(context.level_dir))
    try:
        tasks = _teaching_tasks if _teaching_tasks is not None else compile_task_teaching_plans(
            context, sources, prior_refs=prior_refs,
        )
        plans = {task.task_id: task.teaching_plan for task in tasks}
    except (ValueError, KeyError) as error:
        # A source error elsewhere in the level can prevent this task's plan
        # from compiling. Scoped clients must not mistake that for valid
        # closure merely because the original source error is out of scope.
        return [ValidationIssue(
            Severity.ERROR, "task-derivation-blocked", str(source.path),
            f"Closure validation could not run because the level teaching plan failed: {error}. "
            "Repair the source or schedule error and rerun validation.",
            details={"task_id": source.task_id}, level=context.level,
        ) for source in sources if task_ids is None or source.task_id in task_ids]
    grammar = Resolver.from_inventory(context.target_inventory, TextAnalyzer(context.language), context.level)
    for source in sources:
        if task_ids is not None and source.task_id not in task_ids:
            continue
        task_start = len(issues)
        payload = task_document_payload(source.document)
        for lesson, lesson_payload in zip(source.document.lessons, payload["lessons"], strict=True):
            plan = plans[source.task_id].lesson(lesson_address(source, lesson).key)
            items = lesson_payload.get("exercises", [lesson_payload])
            for item in items:
                source_exercise = next((exercise for exercise in getattr(lesson, "exercises", ()) if exercise.id == item.get("id")), None)
                state = plan.material_state(exercise_source_key(source, source_exercise) if source_exercise else "",
                    item.get("presentation_concepts", ()) if item.get("type") == "presentation" else ())
                available, focus = set(state.available), set(state.focus)
                seen = set()
                for field, annotated, container in material_fields(
                    item, include_unannotated_opening=context.validation_closure == STRICT_CLOSURE,
                ):
                    address = None
                    try:
                        legacy = getattr(
                            next(
                                (e for e in getattr(lesson, "exercises", []) if e.id == item.get("id")),
                                None,
                            ),
                            "analysis",
                            None,
                        )
                        text = render_nodes(parse_annotated_text(annotated)) if annotated is not None else container["opening_question"]
                        address = address_for_material(context.level, source.task_id, lesson_payload, field, container, item.get("id") or "")
                        facts = store.resolve(context.language, text, address, legacy if legacy and legacy.text == text else None)
                        if facts.source == "stale":
                            raise ValueError("; ".join(facts.diagnostics))
                        validate = validate_annotation if annotated is not None else _match_opening
                        result = validate(
                            context.target_inventory,
                            annotated if annotated is not None else text,
                            level=context.level, validation_closure=context.validation_closure,
                            analysis=facts.analysis,
                            prepared=available | focus,
                            required=focus,
                            previously_taught=available,
                            concept_occurrences=tuple(ConceptOccurrence.model_validate(value) for value in container.get("concept_occurrences", ())),
                            _matcher=grammar.with_analyzer(TextAnalyzer(context.language, [facts.analysis] if facts.analysis else [])),
                        )
                        seen.update(result.concept_refs)
                        errors = result.issues
                        unchecked = result.unchecked + facts.diagnostics
                        if unchecked:
                            issues.append(
                                ValidationIssue(
                                    Severity.INFO,
                                    "task-derivation-unchecked",
                                    str(source.path),
                                    "; ".join(unchecked),
                                    details={"task_id": source.task_id, "exercise_id": item.get("id"),
                                             "material_key": address.key(), "address": address.model_dump(mode="json"),
                                             "unchecked": unchecked, "unchecked_checks": [check.model_dump(mode="json") for check in result.unchecked_checks] + ([{"code": "analysis_unavailable", "message": message} for message in facts.diagnostics] if facts.source in {"unavailable", "stale"} else [])},
                                    level=context.level,
                                )
                            )
                    except ValueError as error:
                        errors = [AnnotationIssue(code="invalid_annotation", message=str(error))]
                    for error in errors:
                        issues.append(
                            ValidationIssue(
                                Severity.ERROR,
                                "task-derivation-" + error.code,
                                str(source.path),
                                error.message,
                                details={
                                    "task_id": source.task_id,
                                    "exercise_id": item.get("id"),
                                    "lesson_type": lesson.type,
                                    "lesson_name": getattr(lesson, "name", ""),
                                    "address": address.model_dump(mode="json") if address else None,
                                    "concept_refs": error.concept_refs,
                                    "provider": error.provider,
                                    "start": error.start, "end": error.end,
                                    "concept_labels": {ref: grammar.graph.definition(ref).text for ref in error.concept_refs if ref in grammar.graph.concepts},
                                    "task_outcome": source.document.outcome,
                                    "lesson_title": getattr(lesson, "title", lesson.type.replace("_", " ").title()),
                                    "text_preview": text if address else None,
                                },
                                level=context.level,
                            )
                        )
                if focus - seen:
                    issues.append(
                        ValidationIssue(
                            Severity.ERROR,
                            "task-derivation-focus-missing",
                            str(source.path),
                            ", ".join(sorted(focus - seen)),
                            details={
                                "task_id": source.task_id,
                                "exercise_id": item.get("id"),
                                "lesson_type": lesson.type,
                                "lesson_name": getattr(lesson, "name", ""),
                                "concept_refs": sorted(focus - seen),
                                "concept_labels": {ref: grammar.graph.definition(ref).text for ref in focus - seen if ref in grammar.graph.concepts},
                                "task_outcome": source.document.outcome,
                                "lesson_title": getattr(lesson, "title", lesson.type.replace("_", " ").title()),
                                "text_preview": item.get("text"),
                            },
                            level=context.level,
                        )
                    )
            # Generated teaching has no mandatory authored exercise. Its own
            # failure must still block validation, even if later recall passes.
            exercises = {exercise_source_key(source, exercise): exercise for exercise in getattr(lesson, "exercises", ())}
            existing = {
                (issue.rule, issue.message, issue.details.get("exercise_id"))
                for issue in issues[task_start:] if issue.details.get("task_id") == source.task_id
            }
            for step in plan.steps:
                exercise = exercises.get(step.unit.source_key)
                exercise_id = exercise.id if exercise else None
                for error in step.issues:
                    rule = "task-derivation-" + error.code
                    if (rule, error.message, exercise_id) in existing:
                        continue
                    issues.append(ValidationIssue(Severity.ERROR, rule, str(source.path),
                        f"Introduction {step.unit.source_key}: {error.message}",
                        details={"task_id": source.task_id, "lesson_type": lesson.type,
                                 "exercise_id": exercise_id, "concept_refs": list(step.unit.introduced_refs),
                                 "text_preview": step.unit.text}, level=context.level))
                    existing.add((rule, issues[-1].message, exercise_id))
    return issues
