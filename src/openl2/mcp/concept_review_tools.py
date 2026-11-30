"""Bounded inventory review and authored-to-compiled Concept evidence."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import Field

from openl2.courses import audit_checks
from openl2.courses.concept_review import InclusionReason
from openl2.courses.concept_occurrences import ConceptOccurrence, resolve_occurrence
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.courses.lesson_planning import annotation_refs_in_payload
from openl2.courses.learning_units import project_literal_range
from openl2.courses.task_files import TaskExercise, TaskScenario
from openl2.courses.task_material_text import ConceptCatalog, build_target_concept_catalog, collect_annotations, parse_annotated_text
from openl2.mcp.audit_tools import _context, _workspace
from openl2.mcp.payloads import AuditCheck, LessonAddress, WireModel
from openl2.plugins.jetway.sync import collect_level_lessons


class InventoryReviewCheck(AuditCheck):
    reasons: list[InclusionReason]
    reason_count: int
    omitted_reason_count: int


class InventoryReviewPage(WireModel):
    course: str
    track: str
    levels: list[str]
    scope: Literal["all", "concept", "skill", "concept_set"]
    count: int
    checks: list[InventoryReviewCheck]
    offset: int
    limit: int
    returned: int
    has_more: bool
    reason_offset: int
    reason_limit: int
    audit_identity: Literal["track_wide"] = "track_wide"


def _review_workspace(course: str, levels: list[str] | None, track: str):
    if levels is not None and not levels:
        raise ValueError("levels must be non-empty when provided")
    names = list(dict.fromkeys(name.strip().lower() for name in levels)) if levels else []
    workspace = _workspace(course, names[0] if names else "", track)
    names = names or [workspace.focus]
    unknown = set(names) - set(workspace.level_names)
    if unknown:
        raise ValueError(f"Unknown course levels: {sorted(unknown)}")
    return workspace, names


def list_inventory_audit_checks(
    course: str,
    levels: list[str],
    track: str = "",
    scope: Literal["all", "concept", "skill", "concept_set"] = "all",
    only_needing_review: bool = False,
    limit: int = 20,
    offset: int = 0,
    reason_limit: int = 10,
    reason_offset: int = 0,
) -> InventoryReviewPage:
    """List level-used inventory, components and prerequisites with inclusion reasons.

    Shared checks retain track-wide identity and full object content. Use the
    returned IDs with prepare_audit_checks; selection is not a partial attestation.
    reason_offset/reason_limit paginate each check's traceable inclusion edges.
    """
    workspace, names = _review_workspace(course, levels, track)
    selected = audit_checks.inventory_review_selection(workspace, names)
    scopes = ("concept", "skill", "concept_set") if scope == "all" else (scope,)
    ids = sorted(key for key in selected if key.split(":", 1)[0] in scopes)
    records = audit_checks.check_records(workspace, scopes=scopes, check_ids=ids)
    if only_needing_review:
        records = [item for item in records if item["status"] in {"not_checked", "stale"}]
    start, size = max(0, offset), min(100, max(1, limit))
    reason_start, reason_size = max(0, reason_offset), min(100, max(1, reason_limit))
    page = []
    for record in records[start:start + size]:
        reasons = selected[record["check_id"]]
        sample = reasons[reason_start:reason_start + reason_size]
        page.append(InventoryReviewCheck(**record, reasons=sample, reason_count=len(reasons), omitted_reason_count=len(reasons) - len(sample)))
    context = _context(course, workspace, names[0])
    return InventoryReviewPage(
        course=context["course"], track=context["track"], levels=names, scope=scope,
        count=len(records), checks=page, offset=start, limit=size, returned=len(page),
        has_more=start + len(page) < len(records), reason_offset=reason_start, reason_limit=reason_size,
    )


class ReviewConcept(WireModel):
    ref: str
    text: str
    kind: str
    sense: str
    pos: str
    decomposition: str | None = None
    realizes_concept: str | None = None
    skill_key: str | None = None
    skill_name: str | None = None
    skill_type: str | None = None
    skill_member_count: int = 0
    concept_set_keys: list[str]
    check_id: str


class ResolvedComponent(WireModel):
    parent_ref: str
    surface: str
    start: int
    end: int
    concept: ReviewConcept


class CompiledTemplate(WireModel):
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)
    source_key: str
    text: str
    annotated_text: str | None = None
    type: Literal["introduction"] | None = None
    cue_text: str | None = None
    explanation: str | None = None
    presentation_concept_keys: list[str] = Field(default_factory=list)
    learning_unit_source_key: str | None = None
    translation_support: str | None = None


class ConceptEvidence(WireModel):
    level: str
    task_id: str
    task_index: int
    task_outcome: str
    lesson: LessonAddress
    kind: Literal["teaching_target", "presentation", "utterance", "scenario", "compiled_template"]
    address: str
    direct_annotation_refs: list[str] = Field(default_factory=list)
    component_parent_refs: list[str] = Field(default_factory=list)
    presentation_focus: bool = False
    exercise: TaskExercise | None = None
    scenario: TaskScenario | None = None
    template: CompiledTemplate | None = None


class ConceptInspection(WireModel):
    course: str
    track: str
    levels: list[str]
    language: str
    instruction_language: str | None = None
    concept: ReviewConcept
    components: list[ResolvedComponent]
    component_count: int
    component_offset: int
    component_limit: int
    omitted_component_count: int
    evidence: list[ConceptEvidence]
    evidence_count: int
    evidence_counts: dict[str, int]
    offset: int
    limit: int
    returned: int
    has_more: bool
    omitted_evidence_count: int
    compiled_included: bool
    runtime_boundary: str = "Compiled templates are the content sent to Jetway; Jetway selects modalities and schedules exercises."


def _component_ancestors(ref: str, catalog: ConceptCatalog) -> set[str]:
    parents = {ref}
    while True:
        additions = {key for key, entry in catalog.items() if any(part["ref"] in parents for part in entry.get("components", []))}
        if additions <= parents:
            return parents - {ref}
        parents.update(additions)


def _realized_component_parents(value: object, ref: str, parents: set[str], catalog: ConceptCatalog) -> set[str]:
    """Inventory ancestry alone is not evidence of a spoken component."""
    if isinstance(value, list):
        return set().union(*(_realized_component_parents(item, ref, parents, catalog) for item in value))
    if not isinstance(value, dict):
        return set()
    found: set[str] = set()
    for field in ("annotated_text", "expect_annotated_text"):
        if not isinstance(value.get(field), str):
            continue
        try:
            nodes = parse_annotated_text(value[field])
            annotations = collect_annotations(nodes)
            if field == ("expect_annotated_text" if value.get("role") == "learner" else "annotated_text"):
                for occurrence in value.get("concept_occurrences") or []:
                    node, _ = resolve_occurrence(nodes, ConceptOccurrence.model_validate(occurrence))
                    annotations.extend(collect_annotations([node]))
        except ValueError:
            continue  # Invalid authored text is diagnosed by source validation.
        for annotation in annotations:
            root = annotation["ref"]
            if root not in parents:
                continue
            pending = [(root, annotation["surface"])]
            visited = set()
            while pending:
                key, surface = pending.pop()
                if (key, surface) in visited:
                    continue
                visited.add((key, surface))
                entry = catalog.get(key, {})
                for part in entry.get("components", []):
                    span = project_literal_range(entry.get("concept", ""), surface, part["start"], part["end"], language=entry.get("language", ""))
                    if span is None:
                        continue
                    if part["ref"] == ref:
                        found.add(root)
                    else:
                        pending.append((part["ref"], surface[span[0]:span[1]]))
    for item in value.values():
        if isinstance(item, (dict, list)):
            found.update(_realized_component_parents(item, ref, parents, catalog))
    return found


def inspect_concept(
    course: str,
    concept_ref: str,
    levels: list[str] | None = None,
    track: str = "",
    include_compiled: bool = True,
    limit: int = 20,
    offset: int = 0,
    component_limit: int = 50,
    component_offset: int = 0,
) -> ConceptInspection:
    """Join Concept senses/decomposition to teaching, annotated use and Jetway templates.

    Accepts a canonical ref or unambiguous friendly selector. Evidence includes
    component uses inside parent annotations, and distinguishes explicit focus.
    Authored scenarios preserve all roles; compiled material exposes the actual
    cue and expected learner text. Pagination totals cover the selected levels.
    """
    workspace, names = _review_workspace(course, levels, track)
    inventory = audit_checks._inventory(workspace)
    resolver = CourseConceptReferenceResolver(inventory)
    ref = resolver.resolve(concept_ref)
    catalog = build_target_concept_catalog(inventory)
    objects = {f"concept:{item.key}": item for item in inventory.concepts}
    skills = {skill.key: skill for skill in inventory.skills}
    objects.update({f"concept:{skill.key}.{item.key}": item for skill in inventory.skills for item in skill.concepts})

    def detail(key: str) -> ReviewConcept:
        entry, obj = catalog[key], objects[key]
        skill = skills.get(entry.get("skill_key", ""))
        return ReviewConcept(
            ref=key, text=entry["concept"], kind=entry["kind"], sense=entry.get("concept_sense") or "",
            pos=entry.get("concept_pos", ""), decomposition=obj.decomposition,
            realizes_concept=entry.get("realizes_concept") or None,
            skill_key=skill.key if skill else None, skill_name=skill.name if skill else None,
            skill_type=skill.type if skill else None, skill_member_count=len(skill.concepts) if skill else 0,
            concept_set_keys=[item.key for item in inventory.concept_sets if key.removeprefix("concept:") in item.concepts],
            check_id=audit_checks.concept_check_id(key.removeprefix("concept:")),
        )

    components = []
    pending, visited = [ref], set()
    while pending:
        parent = pending.pop(0)
        if parent in visited:
            continue
        visited.add(parent)
        for part in catalog[parent].get("components", []):
            components.append(ResolvedComponent(parent_ref=parent, surface=part["surface"], start=part["start"], end=part["end"], concept=detail(part["ref"])))
            pending.append(part["ref"])

    parents = _component_ancestors(ref, catalog)
    evidence: list[ConceptEvidence] = []
    for name in names:
        compiled = compile_level_export(workspace.level(name).level_dir)
        matched_sources: set[str] = set()
        lesson_addresses: dict[str, LessonAddress] = {}
        for task in compiled.tasks:
            source = task.task_source
            for lesson in source.document.lessons:
                address = LessonAddress(task_id=task.task_id, type=lesson.type, name=lesson.name if lesson.type == "expansion" else None)
                lesson_key = f"{task.task_id}#expansion:{lesson.name}" if lesson.type == "expansion" else f"{task.task_id}#{lesson.type}"
                lesson_addresses[lesson_key] = address
                base = dict(level=name, task_id=task.task_id, task_index=task.index, task_outcome=task.outcome, lesson=address)
                if lesson.type in {"core", "expansion"}:
                    if ref in {item.ref for item in lesson.concepts}:
                        evidence.append(ConceptEvidence(**base, kind="teaching_target", address=lesson_key))
                    for index, exercise in enumerate(lesson.exercises, 1):
                        annotations = annotation_refs_in_payload(exercise.model_dump(mode="json"))
                        realized_parents = _realized_component_parents(exercise.model_dump(mode="json"), ref, parents, catalog)
                        focus = exercise.type == "presentation" and ref in exercise.presentation_concepts
                        if ref not in annotations and not realized_parents and not focus:
                            continue
                        prefix = lesson_key if lesson.type == "expansion" else task.task_id
                        key = f"{prefix}:exercises:{exercise.id or f'EX{index:03d}'}"
                        matched_sources.add(key)
                        evidence.append(ConceptEvidence(
                            **base, kind=exercise.type, address=key, exercise=exercise,
                            direct_annotation_refs=sorted(annotations & {ref}), component_parent_refs=sorted(realized_parents),
                            presentation_focus=focus,
                        ))
                elif lesson.type == "perform":
                    for index, scenario in enumerate([lesson.scenario], 1):
                        annotations = annotation_refs_in_payload(scenario.model_dump(mode="json"))
                        realized_parents = _realized_component_parents(scenario.model_dump(mode="json"), ref, parents, catalog)
                        if ref in annotations or realized_parents:
                            evidence.append(ConceptEvidence(
                                **base, kind="scenario", address=f"{lesson_key}/{scenario.id or f'S{index:03d}'}", scenario=scenario,
                                direct_annotation_refs=sorted(annotations & {ref}), component_parent_refs=sorted(realized_parents),
                            ))
        if include_compiled:
            tasks = compiled.task_by_id
            for lesson in collect_level_lessons(compiled):
                task = tasks[lesson["learning_task_source_key"]]
                for template in lesson.get("exercise_templates", []):
                    annotations = annotation_refs_in_payload(template)
                    realized_parents = _realized_component_parents(template, ref, parents, catalog)
                    focus = ref.removeprefix("concept:") in template.get("presentation_concept_keys", [])
                    if template["source_key"] not in matched_sources and ref not in annotations and not realized_parents and not focus:
                        continue
                    evidence.append(ConceptEvidence(
                        level=name, task_id=task.task_id, task_index=task.index, task_outcome=task.outcome,
                        lesson=lesson_addresses[lesson["source_key"]], kind="compiled_template", address=template["source_key"],
                        direct_annotation_refs=sorted(annotations & {ref}), component_parent_refs=sorted(realized_parents),
                        presentation_focus=focus, template=CompiledTemplate.model_validate(template),
                    ))
    # Keep authored/compiled counterparts adjacent, so a small first page can
    # expose what the learner receives alongside what the author supplied.
    evidence_order: dict[tuple[str, str], int] = {}
    for index, item in enumerate(evidence):
        evidence_order.setdefault((item.level, item.address), index)
    evidence.sort(key=lambda item: (evidence_order[item.level, item.address], item.kind == "compiled_template"))
    start, size = max(0, offset), min(100, max(1, limit))
    component_start, component_size = max(0, component_offset), min(100, max(1, component_limit))
    page = evidence[start:start + size]
    component_page = components[component_start:component_start + component_size]
    context = _context(course, workspace, names[0])
    return ConceptInspection(
        course=context["course"], track=context["track"], levels=names, language=inventory.language,
        instruction_language=workspace.instruction_language, concept=detail(ref),
        components=component_page, component_count=len(components), component_offset=component_start, component_limit=component_size,
        omitted_component_count=len(components) - len(component_page), evidence=page, evidence_count=len(evidence),
        evidence_counts=dict(Counter(item.kind for item in evidence)), offset=start, limit=size, returned=len(page),
        has_more=start + len(page) < len(evidence), omitted_evidence_count=len(evidence) - len(page), compiled_included=include_compiled,
    )
