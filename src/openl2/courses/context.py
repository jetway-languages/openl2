from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .build_session import build_read
from .course_project import explicit_levels, explicit_tracks, find_course_root, infer_target_from_path, level_asset_names, load_course_metadata
from .inventory_models import CourseConceptReferenceResolver, CourseInventoryAuthoringSource, TargetCourseInventory
from .inventory_storage import inventory_paths, load_inventory
from .io import load_yaml
from .proficiency_scale import validate_proficiency_range

RESERVED_COURSE_DIR_NAMES = {"audits", "analysis", ".cache"}
CORE_FUNCTIONAL_FILE = "core_functional.yaml"
CORE_GRAMMAR_FILE = "core_grammar.yaml"


@dataclass(frozen=True)
class SkillRecord:
    shard_path: Path
    shard_name: str
    skill: dict

    @property
    def skill_name(self) -> str:
        return str(self.skill.get("name", "")).strip()

    @property
    def skill_type(self) -> str:
        return str(self.skill.get("type", "")).strip()

    @property
    def location(self) -> str:
        return f"{self.shard_name}::{self.skill_name}"


@dataclass(frozen=True)
class LevelContext:
    level_dir: Path
    framework: str
    level: str
    language: str
    instruction_language: str
    skills_dir: Path
    shard_paths: tuple[Path, ...]
    skills: tuple[dict, ...]
    skill_records: tuple[SkillRecord, ...]
    validation_closure: str
    target_inventory: TargetCourseInventory
    target_inventory_source: CourseInventoryAuthoringSource
    concept_resolver: CourseConceptReferenceResolver
    target_teaching_refs: frozenset[str] = frozenset()
    exercise_source: str = "course"
    proficiency_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class SharedInventoryContext:
    source: CourseInventoryAuthoringSource
    inventory: TargetCourseInventory
    resolver: CourseConceptReferenceResolver
    teaching_refs: frozenset[str]


def ordered_curriculum_placements(
    track_root: Path,
    resolver: CourseConceptReferenceResolver,
    *,
    default_level: str | None = None,
) -> tuple[frozenset[str], dict[str, str]]:
    """Derive targetable concepts and earliest teaching level from ordered tasks.yaml."""

    by_level_and_id: dict[tuple[str | None, str], Path] = {}
    by_id: dict[str, Path] = {}
    for path in sorted(track_root.rglob("tasks/*.yaml")):
        rel = path.relative_to(track_root)
        if "audits" in rel.parts:
            continue
        raw = load_yaml(path)
        if not isinstance(raw, dict):
            continue
        task_id = raw.get("task")
        if isinstance(task_id, str):
            file_level = rel.parts[0] if len(rel.parts) >= 3 else default_level
            by_level_and_id[(file_level, task_id)] = path
            by_id.setdefault(task_id, path)

    ordered_entries: list[tuple[str | None, Path]] = []
    order_files = [
        p for p in sorted(track_root.rglob("tasks.yaml"))
        if "audits" not in p.relative_to(track_root).parts
    ]
    for order_path in order_files:
        rel = order_path.relative_to(track_root)
        order_level = rel.parts[0] if len(rel.parts) >= 2 else default_level
        payload = load_yaml(order_path)
        if not isinstance(payload, dict):
            continue
        for task_id in payload.get("tasks") or []:
            if not isinstance(task_id, str):
                continue
            task_path = by_level_and_id.get((order_level, task_id)) or by_id.get(task_id)
            if task_path is not None:
                ordered_entries.append((order_level, task_path))

    # Fallback only when no tasks.yaml index exists (minimal test fixtures).
    # An explicit empty tasks.yaml (tasks: []) prepares zero concepts.
    if not order_files:
        for path in sorted(track_root.rglob("tasks/*.yaml")):
            rel = path.relative_to(track_root)
            if "audits" in rel.parts:
                continue
            file_level = rel.parts[0] if len(rel.parts) >= 3 else default_level
            ordered_entries.append((file_level, path))

    refs: set[str] = set()
    concept_levels: dict[str, str] = {}
    for file_level, path in ordered_entries:
        raw = load_yaml(path)
        if not isinstance(raw, dict):
            continue
        for lesson in raw.get("lessons") or []:
            if not isinstance(lesson, dict):
                continue
            for selector in lesson.get("concepts") or []:
                try:
                    resolved = resolver.resolve(selector.get("ref", selector) if isinstance(selector, dict) else selector)
                except (TypeError, ValueError):
                    continue
                refs.add(resolved)
                if file_level is not None:
                    concept_levels.setdefault(resolved, file_level)
    for path in sorted(track_root.rglob("vocab_packs/*.yaml")):
        rel = path.relative_to(track_root)
        if "audits" in rel.parts:
            continue
        raw = load_yaml(path)
        if not isinstance(raw, dict):
            continue
        pack_level = rel.parts[0] if len(rel.parts) >= 3 else default_level
        for selector in raw.get("concepts") or []:
            try:
                resolved = resolver.resolve(selector.get("ref", selector) if isinstance(selector, dict) else selector)
            except (TypeError, ValueError):
                continue
            refs.add(resolved)
            if pack_level is not None:
                concept_levels.setdefault(resolved, pack_level)
    return frozenset(refs), concept_levels


_target_teaching_refs = ordered_curriculum_placements


def resolve_level_context(
    level_dir: Path,
    *,
    shared_inventories: dict[Path, SharedInventoryContext] | None = None,
) -> LevelContext:
    target = infer_target_from_path(level_dir)
    resolved_dir = target.level_root.resolve()
    skills_dir = resolved_dir / "skills"
    framework = target.metadata.framework_id
    level = target.level
    language = target.language
    instruction_language = target.instruction_language

    inventory_path = target.track_root / "concepts.yaml"
    inventory_path = inventory_path.resolve()
    shared = shared_inventories.get(inventory_path) if shared_inventories is not None else None
    if shared is None:
        source = load_inventory(inventory_path)
        target_inventory = source.compile()
        resolver = build_read("inventory_reference_resolver", inventory_path, lambda: CourseConceptReferenceResolver(target_inventory))
        teaching_refs, concept_levels = _target_teaching_refs(
            target.track_root,
            resolver,
            default_level=target.metadata.default_level,
        )
        if target.metadata.uses_library_for_track(target.track):
            target_inventory = target_inventory.model_copy(update={"concept_levels": concept_levels})
        shared = SharedInventoryContext(
            source=source,
            inventory=target_inventory,
            resolver=resolver,
            teaching_refs=teaching_refs,
        )
        if shared_inventories is not None:
            shared_inventories[inventory_path] = shared
    source = shared.source
    if source.language != language:
        raise ValueError(f"Course inventory language {source.language!r} does not match track language {language!r}: {inventory_path}")
    target_inventory = shared.inventory
    target_teaching_refs = shared.teaching_refs
    skills = tuple(skill.model_dump(exclude_none=True) for skill in target_inventory.skills)
    shard_paths = inventory_paths(target.track_root)
    skill_sources = {}
    for skill in skills:
        group = next((g for g in target_inventory.concept_sets if g.skill == skill["key"]), None)
        source_path = (target.track_root / group.level / "concepts.yaml") if group and group.level else next(
            (p for p in shard_paths if p.parent == target.track_root), shard_paths[0])
        skill_sources[id(skill)] = source_path

    skill_records: list[SkillRecord] = []
    for skill in skills:
        shard_path = skill_sources[id(skill)]
        shard_name = shard_path.name
        skill_records.append(SkillRecord(shard_path=shard_path, shard_name=shard_name, skill=skill))

    proficiency_range: tuple[float, float] | None = None
    level_yaml_path = resolved_dir / "level.yaml"
    if level_yaml_path.is_file():
        raw_level_doc = load_yaml(level_yaml_path) or {}
        if isinstance(raw_level_doc, dict) and raw_level_doc.get("proficiency_range") is not None:
            proficiency_range = validate_proficiency_range(
                raw_level_doc["proficiency_range"],
                source=f"{level_yaml_path}: proficiency_range",
            )

    return LevelContext(
        level_dir=resolved_dir,
        framework=framework,
        level=level,
        language=language,
        instruction_language=instruction_language,
        skills_dir=skills_dir,
        shard_paths=shard_paths,
        skills=tuple(skills),
        skill_records=tuple(skill_records),
        validation_closure=target.metadata.validation_closure,
        exercise_source=target.metadata.exercise_source_for_track(target.track),
        target_inventory=target_inventory,
        target_inventory_source=source,
        concept_resolver=shared.resolver,
        target_teaching_refs=target_teaching_refs,
        proficiency_range=proficiency_range,
    )


def resolve_course_root(path: Path) -> Path:
    try:
        return infer_target_from_path(path).track_root
    except ValueError:
        course_root = find_course_root(path)
        metadata = load_course_metadata(course_root, required=False)
        relative = Path(path).resolve().relative_to(course_root)
        if metadata.track_axis == "implicit":
            return course_root
        if relative.parts:
            return course_root / relative.parts[0]
        raise


def resolve_course_contexts(course_dir: Path) -> tuple[LevelContext, ...]:
    resolved_dir = Path(course_dir).resolve()
    try:
        course_root = resolve_course_root(resolved_dir)
    except ValueError:
        owning_course_root = find_course_root(resolved_dir)
        metadata = load_course_metadata(owning_course_root, required=False)
        if resolved_dir != owning_course_root or metadata.track_axis != "explicit":
            raise
        contexts: list[LevelContext] = []
        for track in explicit_tracks(owning_course_root, metadata):
            contexts.extend(resolve_course_contexts(owning_course_root / track))
        if not contexts:
            raise ValueError(f"No level directories found in course: {owning_course_root}")
        return tuple(contexts)

    contexts: list[LevelContext] = []
    if _looks_like_level_root(course_root):
        return (resolve_level_context(course_root),)

    owning_course_root = find_course_root(course_root)
    metadata = load_course_metadata(owning_course_root, required=False)
    ordered_names = explicit_levels(course_root, metadata)
    shared_inventories: dict[Path, SharedInventoryContext] = {}
    for level_name in ordered_names:
        level_dir = course_root / level_name
        if not level_dir.is_dir():
            continue
        if level_dir.name in RESERVED_COURSE_DIR_NAMES:
            continue
        if not _looks_like_level_root(level_dir):
            continue
        contexts.append(resolve_level_context(level_dir, shared_inventories=shared_inventories))

    if not contexts:
        raise ValueError(f"No level directories found in course: {course_root}")

    return tuple(contexts)


def infer_level_identity(level_dir: Path) -> tuple[str, str, str]:
    target = infer_target_from_path(level_dir)
    return target.metadata.framework_id, target.level, target.language


def _looks_like_level_root(path: Path) -> bool:
    return any((path / name).exists() for name in level_asset_names())
