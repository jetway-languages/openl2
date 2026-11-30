"""Shared task coverage checks and deterministic authoring signals.

Communicative expression recall coverage and the minimum Perform learner-turn threshold
are static requirements. Scenario counts remain authoring signals.
"""

from __future__ import annotations

from typing import TypedDict

from .task_files import TaskExercise, TaskSource
from .task_material_text import (
    ConceptCatalog,
    collect_annotations,
    normalize_course_concept_ref,
    parse_annotated_text,
    render_nodes,
    resolve_task_material_text_fields,
)


# Shared authoring thresholds. The learner-turn minimum is a validation rule;
# the other thresholds remain deterministic design signals.
MAX_SCENARIOS_PER_TASK = 1
MIN_SCENARIO_LEARNER_TURNS = 1


def _annotation_refs(text: str | None, annotated_text: str | None) -> set[str]:
    if text is None and annotated_text is None:
        return set()
    resolved = resolve_task_material_text_fields(text, annotated_text, context="task-design")
    if resolved.errors:
        return set()
    refs: set[str] = set()
    for annotation in collect_annotations(resolved.nodes):
        try:
            refs.add(normalize_course_concept_ref(annotation["ref"]))
        except ValueError:
            continue
    return refs


def expression_recall_examples(exercises: list[TaskExercise], target_ref: str) -> set[str]:
    """Authored models that can support focused recall of the target span."""
    return {
        render_nodes(parse_annotated_text(exercise.annotated_text or exercise.text or ""))
        for exercise in exercises
        if target_ref in _annotation_refs(exercise.text, exercise.annotated_text)
    }


class CommunicativeExpressionPracticeGap(TypedDict):
    concept_ref: str




def communicative_expression_practice_gaps(source: TaskSource, *, catalog: ConceptCatalog) -> list[CommunicativeExpressionPracticeGap]:
    """Require an annotated recall model for each taught communicative expression.

    Prior/support-only targets and scenario-only annotations cannot satisfy it.
    Fixed components are inferred from inventory decomposition, never repeated
    in lesson annotations. Dialogue integration belongs to the final activity.
    """
    gaps: list[CommunicativeExpressionPracticeGap] = []
    for lesson in source.document.lessons:
        if lesson.type not in {"core", "expansion"}:
            continue
        targets = {
            concept.ref for concept in lesson.concepts
            if catalog.get(concept.ref, {}).get("kind") == "communicative_expression"
            and not catalog.get(concept.ref, {}).get("support_only")
        }

        produced: set[str] = set()
        for exercise in lesson.exercises:
            produced.update(_annotation_refs(exercise.text, exercise.annotated_text))
        pending = list(produced)
        while pending:
            ref = pending.pop()
            for component in catalog.get(ref, {}).get("components", []):
                if component["ref"] not in produced:
                    produced.add(component["ref"])
                    pending.append(component["ref"])

        gaps.extend(CommunicativeExpressionPracticeGap(concept_ref=ref)
                    for ref in sorted(targets - produced))
    return gaps
