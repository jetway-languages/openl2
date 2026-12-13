"""Reference-based inventory selection for level review, without changing audit identity."""

from __future__ import annotations

from collections import deque
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict

from .inventory_models import CourseConceptReferenceResolver, TargetCourseInventory
from .lesson_planning import annotation_refs_in_payload, lesson_annotation_refs
from .task_files import CoreTaskLesson, TaskDocument
from .task_material_text import build_target_concept_catalog
from .vocab_packs import VocabPackDocument


class InclusionReason(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["teaching_target", "presentation_focus", "annotation", "component", "realization", "membership", "dependency", "owning_skill"]
    source_ref: str
    level: str = ""


def select_review_inventory(
    inventory: TargetCourseInventory,
    documents: Iterable[tuple[str, TaskDocument]],
    packs: Iterable[tuple[str, VocabPackDocument]] = (),
) -> dict[str, list[InclusionReason]]:
    """Select references, component closure, owning sets/skills and prerequisite sets.

    An owning set selects its check, not every sibling Concept. A prerequisite
    set selects all its members. A direct prerequisite selects one Concept.
    Skill checks still review the entire Skill.
    Reasons form traceable edges back to authored use; cycles are visited once.
    """
    catalog = build_target_concept_catalog(inventory)
    resolver = CourseConceptReferenceResolver(inventory)
    sets = {f"concept_set:{item.key}": item for item in inventory.concept_sets}
    memberships: dict[str, list[str]] = {}
    for set_ref, item in sets.items():
        for key in item.concepts:
            memberships.setdefault(f"concept:{key}", []).append(set_ref)
    selected: dict[str, list[InclusionReason]] = {}
    pending: deque[str] = deque()
    expanded_dependencies: set[str] = set()

    def add(ref: str, kind: str, source: str, level: str = "") -> None:
        reason = InclusionReason(kind=kind, source_ref=source, level=level)
        if ref not in selected:
            selected[ref] = []
            pending.append(ref)
        if reason not in selected[ref]:
            selected[ref].append(reason)

    def add_exercises(source: CoreTaskLesson | VocabPackDocument, address: str, level: str) -> None:
        for concept in source.concepts:
            add(resolver.resolve(concept.ref), "teaching_target", address, level)
        for index, exercise in enumerate(source.exercises, 1):
            if exercise.type == "presentation":
                for ref in exercise.presentation_concepts:
                    add(resolver.resolve(ref), "presentation_focus", f"{address}/{exercise.id or f'EX{index:03d}'}", level)

    for level, document in documents:
        for lesson in document.lessons:
            address = f"{document.task}/{lesson.type}"
            if lesson.type in {"listening", "video", "writing", "reading"}:
                address += f"/{lesson.name}"
            if lesson.type == "core":
                add_exercises(lesson, address, level)
            for ref in sorted(lesson_annotation_refs(lesson)):
                add(resolver.resolve(ref), "annotation", address, level)

    for level, pack in packs:
        address = f"vocab_pack/{pack.pack}"
        add_exercises(pack, address, level)
        for ref in sorted(annotation_refs_in_payload(pack.model_dump(mode="json", exclude_none=True)["exercises"])):
            add(resolver.resolve(ref), "annotation", address, level)

    while pending:
        ref = pending.popleft()
        if ref in catalog:
            entry = catalog[ref]
            for part in entry.get("components", []):
                add(part["ref"], "component", ref)
            if entry.get("realizes_concept"):
                add(resolver.resolve(f"concept:{entry['realizes_concept']}"), "realization", ref)
            if entry.get("skill_key"):
                add(f"skill:{entry['skill_key']}", "owning_skill", ref)
            for set_ref in memberships.get(ref, []):
                add(set_ref, "membership", ref)
        elif ref in sets:
            item = sets[ref]
            if item.skill:
                add(f"skill:{item.skill}", "owning_skill", ref)
            for key in item.prerequisites:
                if key.startswith("concept:"):
                    add(key, "dependency", ref)
                    continue
                dependency = f"concept_set:{key}"
                add(dependency, "dependency", ref)
                if dependency not in expanded_dependencies:
                    expanded_dependencies.add(dependency)
                    for member in sets[dependency].concepts:
                        add(f"concept:{member}", "dependency", dependency)
    return selected
