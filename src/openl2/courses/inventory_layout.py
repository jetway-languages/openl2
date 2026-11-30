"""Level ownership, placement, and lossless migration planning."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .course_project import explicit_levels, find_course_root, load_course_metadata
from .inventory_models import CourseConceptReferenceResolver, CourseInventoryAuthoringSource, course_concept_set_key
from .io import load_yaml


def teaching_placements(track_root: Path, source: CourseInventoryAuthoringSource) -> dict[str, list[dict[str, str]]]:
    resolver = CourseConceptReferenceResolver(source.compile())
    placements: dict[str, list[dict[str, str]]] = defaultdict(list)
    for order_path in sorted(track_root.rglob("tasks.yaml")):
        level = order_path.parent.name if order_path.parent != track_root else load_course_metadata(find_course_root(track_root)).default_level
        by_id = {load_yaml(p).get("task"): p for p in (order_path.parent / "tasks").glob("*.yaml")}
        for task_id in load_yaml(order_path).get("tasks", []):
            path = by_id.get(task_id)
            if path is None:
                continue
            for lesson in load_yaml(path).get("lessons", []):
                if lesson.get("type") not in {"core", "expansion"}:
                    continue
                for concept in lesson.get("concepts", []):
                    ref = resolver.resolve(concept.get("ref", concept) if isinstance(concept, dict) else concept)
                    placements[ref].append({"level": level, "task_id": task_id, "lesson": lesson.get("name", lesson["type"])})
    return dict(placements)


def plan_level_migration(track_root: Path, source: CourseInventoryAuthoringSource) -> CourseInventoryAuthoringSource:
    metadata = load_course_metadata(find_course_root(track_root))
    if metadata.level_axis == "implicit" or any(group.level for group in source.concept_sets):
        return source
    levels = explicit_levels(track_root, metadata)
    positions = {level: index for index, level in enumerate(levels)}
    placements = teaching_placements(track_root, source)
    homes = {ref: min((p["level"] for p in rows), key=positions.__getitem__) for ref, rows in placements.items()}
    groups = []
    fragments: dict[str, list[str]] = defaultdict(list)
    original = source.compile()
    for group, compiled in zip(source.concept_sets, original.concept_sets, strict=True):
        members = defaultdict(list)
        for concept, key in zip(group.concepts, compiled.concepts, strict=True):
            members[homes.get(f"concept:{key}")].append(concept)
        if not members:
            members[None] = []
        skill = group.skill
        if skill and not skill.name:
            skill = skill.model_copy(update={"name": group.name})
        for level, concepts in members.items():
            updated = group.model_copy(update={"level": level, "concepts": concepts, "skill": skill})
            groups.append((updated, compiled.prerequisites))
            fragments[compiled.key].append(course_concept_set_key(source.course, group.name, level))
    result = source.model_copy(update={"concept_sets": [
        group.model_copy(update={"prerequisites": [selector for dependency in deps for selector in fragments[dependency]]})
        for group, deps in groups
    ]})
    compiled = result.compile()
    # Never change learning identities as a side effect of reorganizing files.
    assert {c.key for c in original.concepts} == {c.key for c in compiled.concepts}
    assert {s.key: {c.key for c in s.concepts} for s in original.skills} == {s.key: {c.key for c in s.concepts} for s in compiled.skills}
    return result
