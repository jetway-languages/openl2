from __future__ import annotations

from pathlib import Path

from .course_project import EXPLICIT_AXIS, explicit_levels, find_course_root, load_course_metadata
from .inventory_models import CourseInventoryAuthoringSource, course_inventory_authoring_payload
from .io import load_yaml, write_yaml_atomic
from .libraries import (
    LIBRARY_CONSTRUCTIONS_FILENAME,
    LIBRARY_MANIFEST_FILENAME,
    library_concept_files,
    load_library,
    resolve_library_dir,
    validate_authoring_lexical_features,
)


def _resolve_track_library(track_root: Path) -> tuple[str, Path, Path] | None:
    """Return ``(course_id, course_root, library_dir)`` if track declares ``uses_library``."""
    resolved = Path(track_root).resolve()
    try:
        course_root = find_course_root(resolved)
        metadata = load_course_metadata(course_root, required=False)
    except (FileNotFoundError, ValueError):
        return None
    if metadata is None:
        return None
    if metadata.track_axis == EXPLICIT_AXIS and resolved != course_root:
        track = resolved.name
    else:
        track = metadata.default_track
    spec = metadata.uses_library_for_track(track)
    if not spec:
        return None
    library_dir, _ = resolve_library_dir(spec, course_root=course_root)
    return metadata.course_id, course_root, library_dir


def _local_concept_paths(track_root: Path) -> tuple[Path, ...]:
    root = Path(track_root)
    paths = [root / "local_concepts.yaml"]
    paths.extend(sorted(root.glob("*/local_concepts.yaml")))
    return tuple(path for path in paths if path.is_file())


def course_owned_inventory_paths(track_root: Path) -> tuple[Path, ...]:
    """Enumerate ONLY course-owned inventory files (never shared library shards)."""
    root = Path(track_root)
    if _resolve_track_library(root) is not None:
        return _local_concept_paths(root)
    paths = [root / "concepts.yaml", root / "concepts.unassigned.yaml"]
    paths.extend(sorted(root.glob("*/concepts.yaml")))
    return tuple(path for path in paths if path.is_file())


def inventory_paths(track_root: Path, *, include_metadata: bool = False) -> tuple[Path, ...]:
    """Enumerate inventory source, including shared library shards and local overlays."""
    root = Path(track_root)
    lib_info = _resolve_track_library(root)
    if lib_info is not None:
        _, course_root, library_dir = lib_info
        paths = (*library_concept_files(library_dir), *_local_concept_paths(root))
        if include_metadata:
            metadata = (course_root / "course.yaml", library_dir / LIBRARY_MANIFEST_FILENAME,
                        library_dir / LIBRARY_CONSTRUCTIONS_FILENAME)
            return (*paths, *(path for path in metadata if path.is_file()))
        return paths
    return course_owned_inventory_paths(root)


def _load_inventory_file(path: Path) -> CourseInventoryAuthoringSource:
    data = load_yaml(path)
    if isinstance(data, dict) and "require_dependency_coverage" in data:
        # Older inventory files can still be read. Closure belongs to course.yaml.
        data = {key: value for key, value in data.items() if key != "require_dependency_coverage"}
    return CourseInventoryAuthoringSource.model_validate(data)


def load_inventory(path: Path) -> CourseInventoryAuthoringSource:
    """Read a track inventory, shared language library + local overlay, or level file."""
    path = Path(path)
    root = path if path.is_dir() else path.parent
    lib_info = _resolve_track_library(root)
    if lib_info is not None:
        course_id, _, library_dir = lib_info
        manifest, lib_source = load_library(library_dir, course=course_id)
        concept_sets = list(lib_source.concept_sets)
        for local_path in _local_concept_paths(root):
            local_raw = load_yaml(local_path) or {}
            if not isinstance(local_raw, dict):
                raise ValueError(f"{local_path}: expected a YAML mapping")
            local_source = CourseInventoryAuthoringSource.model_validate(
                {
                    "course": course_id,
                    "language": manifest.language,
                    "concept_sets": local_raw.get("concept_sets") or [],
                }
            )
            feature_issues = validate_authoring_lexical_features(local_path, manifest, local_source)
            if feature_issues:
                raise ValueError("; ".join(issue.message for issue in feature_issues))
            level = local_path.parent.name if local_path.parent != root else None
            if level:
                for group in local_source.concept_sets:
                    if group.level not in {None, level}:
                        raise ValueError(f"Concept Set level conflicts with its source file: {local_path}")
                    group.level = level
            concept_sets.extend(local_source.concept_sets)
        return CourseInventoryAuthoringSource(
            course=course_id,
            language=manifest.language,
            stable_ids=True,
            closure_baseline_edges=lib_source.closure_baseline_edges,
            concept_sets=concept_sets,
        )
    paths = inventory_paths(root)
    if not paths:
        raise FileNotFoundError(f"Target course inventory not found: {path}")
    sources = []
    for source_path in paths:
        source = _load_inventory_file(source_path)
        level = source_path.parent.name if source_path.parent != root else None
        if level:
            for group in source.concept_sets:
                if group.level not in {None, level}:
                    raise ValueError(f"Concept Set level conflicts with its source file: {source_path}")
                group.level = level
                if group.skill and not group.skill.name:
                    raise ValueError(f"Level-local Skill sets require an explicit skill.name: {source_path}")
        sources.append(source)
    identity = (sources[0].course, sources[0].language)
    if any((source.course, source.language) != identity for source in sources):
        raise ValueError("All inventory files in a track must declare the same course and language")
    if (root / "concepts.yaml").is_file() and any(p.parent != root for p in paths):
        raise ValueError("Track-wide concepts.yaml cannot coexist with level inventory files; migrate it first")
    return CourseInventoryAuthoringSource(course=identity[0], language=identity[1], concept_sets=[
        group for source in sources for group in source.concept_sets
    ])


def _load_local_overlay_file(path: Path, *, course_id: str, language: str) -> CourseInventoryAuthoringSource:
    local_raw = load_yaml(path) or {}
    if not isinstance(local_raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": course_id,
            "language": language,
            "concept_sets": local_raw.get("concept_sets") or [],
        }
    )


def inventory_documents(track_root: Path, source: CourseInventoryAuthoringSource, *, force_split: bool = False) -> dict[Path, dict]:
    """Plan every course-owned inventory write before changing any source file."""
    root = Path(track_root)
    source.compile()
    lib_info = _resolve_track_library(root)
    if lib_info is not None:
        course_id, _, library_dir = lib_info
        _, lib_source = load_library(library_dir, course=course_id)
        lib_payloads = {
            (group.get("name", "").casefold(), group.get("level")): group
            for group in course_inventory_authoring_payload(lib_source)["concept_sets"]
        }
        full_payload = course_inventory_authoring_payload(source)
        local_groups: list[tuple[str | None, dict]] = []
        for group_model, group_payload in zip(source.concept_sets, full_payload["concept_sets"], strict=True):
            key = (group_payload.get("name", "").casefold(), group_model.level)
            if group_model.level is None and key in lib_payloads:
                if lib_payloads[key] != group_payload:
                    raise ValueError(
                        f"Cannot overwrite shared language library Concept Set {group_model.name!r} "
                        f"via course save_inventory; edit {library_dir} directly."
                    )
                continue
            local_groups.append((group_model.level, group_payload))
        documents: dict[Path, dict] = {}
        by_level: dict[str | None, list[dict]] = {}
        for level, group_payload in local_groups:
            cleaned = dict(group_payload)
            cleaned.pop("level", None)
            by_level.setdefault(level, []).append(cleaned)
        for level, groups in sorted(by_level.items(), key=lambda item: item[0] or ""):
            target_path = (root / level / "local_concepts.yaml") if level else (root / "local_concepts.yaml")
            documents[target_path] = {"concept_sets": groups}
        return documents
    try:
        metadata = load_course_metadata(find_course_root(root))
    except (FileNotFoundError, ValueError):
        metadata = None
    split = (
        force_split or any(group.level for group in source.concept_sets)
        or any(p.parent != root for p in course_owned_inventory_paths(root))
        or (metadata is not None and metadata.level_axis == "explicit" and not (root / "concepts.yaml").exists())
    )
    if not split or (metadata and metadata.level_axis == "implicit"):
        return {root / "concepts.yaml": course_inventory_authoring_payload(source)}
    levels = set(explicit_levels(root, metadata)) if metadata else {p.parent.name for p in course_owned_inventory_paths(root) if p.parent != root}
    documents = {}
    for level in sorted(levels):
        groups = [group for group in source.concept_sets if group.level == level]
        payload = course_inventory_authoring_payload(source.model_copy(update={"concept_sets": groups}))
        for group in payload["concept_sets"]:
            group.pop("level", None)
        documents[root / level / "concepts.yaml"] = payload
    unknown = {group.level for group in source.concept_sets if group.level is not None} - levels
    if unknown:
        raise ValueError(f"Unknown inventory levels: {sorted(unknown)}")
    unassigned = [group for group in source.concept_sets if group.level is None]
    if unassigned:
        documents[root / "concepts.unassigned.yaml"] = course_inventory_authoring_payload(source.model_copy(update={"concept_sets": unassigned}))
    return documents


def save_inventory(track_root: Path, source: CourseInventoryAuthoringSource, *, force_split: bool = False) -> list[Path]:
    root = Path(track_root)
    lib_info = _resolve_track_library(root)
    documents = inventory_documents(root, source, force_split=force_split)
    changed = []
    for path, payload in documents.items():
        if lib_info is not None:
            course_id, _, _ = lib_info
            if path.is_file():
                existing_local = _load_local_overlay_file(path, course_id=course_id, language=source.language)
                existing_sets = course_inventory_authoring_payload(existing_local)["concept_sets"]
                if existing_sets == payload["concept_sets"]:
                    continue
            write_yaml_atomic(path, payload)
            changed.append(path)
            continue
        # A track mutation must not rewrite unchanged levels just because a
        # read alias (e.g. depends_on) has a newer canonical spelling.
        existing = _load_inventory_file(path) if path.is_file() else None
        proposed = CourseInventoryAuthoringSource.model_validate(payload)
        # Models with inferred surface templates can compare equal even when
        # the author explicitly removed a redundant text field.
        if existing is None or course_inventory_authoring_payload(existing) != course_inventory_authoring_payload(proposed):
            write_yaml_atomic(path, payload)
            changed.append(path)
    for path in course_owned_inventory_paths(root):
        if path not in documents:
            path.unlink()
            changed.append(path)
    return changed
