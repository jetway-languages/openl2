"""Typed cross-course refactoring operations for shared language libraries.

Single-course mutations go through ``CourseWorkspace`` / ``operations.py``, which
intentionally refuses to mutate shared ``libraries/<lang>/`` shards. This module
provides the complementary typed operations for refactoring a shared library and
updating all dependent courses (``uses_library``) atomically and safely.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .course_project import EXPLICIT_AXIS, explicit_tracks, load_course_metadata
from .inventory_models import (
    CourseConceptSetInput,
    CourseInventoryAuthoringSource,
    course_inventory_authoring_payload,
    normalize_identity_part,
)
from .inventory_storage import _local_concept_paths
from .io import load_yaml
from .libraries import (
    LIBRARY_CONSTRUCTIONS_FILENAME,
    ConstructionTemplate,
    LibraryManifest,
    library_concept_files,
    load_library_manifest,
    parse_library_spec,
    scaffold_library,
    validate_library,
)


class CreateLibraryOp(BaseModel):
    """Scaffold a new library with its initial reusable construction templates."""

    model_config = ConfigDict(extra="forbid")

    manifest: LibraryManifest
    constructions: tuple[ConstructionTemplate, ...] = ()


class CreateLibraryShardOp(BaseModel):
    """Add complete Concept Sets in a new library shard without replacing existing content."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["create_library_shard"] = "create_library_shard"
    section: Literal["skills", "lexicon", "expressions"]
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    concept_sets: tuple[CourseConceptSetInput, ...] = Field(min_length=1)


class RenameLibraryConceptOp(BaseModel):
    """Rename a library concept ID and rewrite all references across library shards and dependent courses."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["rename_library_concept"] = "rename_library_concept"
    old_id: str = Field(min_length=1)
    new_id: str = Field(min_length=1)


class MergeLibraryConceptsOp(BaseModel):
    """Merge ``source_id`` into ``target_id`` in the library and update all dependent courses safely.

    Automatically prevents self-nested duplicate annotations and avoids introducing
    ``target_id`` twice in the same course level.
    """

    model_config = ConfigDict(extra="forbid")

    op: Literal["merge_library_concepts"] = "merge_library_concepts"
    source_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    updated_sense: str | None = None
    updated_text: str | None = None


class MoveLibrarySkillToLocalOp(BaseModel):
    """Move a shared library skill set out of ``libraries/<lang>/`` into target course ``local_concepts.yaml`` files."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["move_library_skill_to_local"] = "move_library_skill_to_local"
    skill_name: str = Field(min_length=1)
    target_course_dirs: tuple[str, ...] = Field(min_length=1)


class UpdateLibraryConceptOp(BaseModel):
    """Update display text, sense, lexical features, practice/slots, examples, or UD pattern fields on a shared library concept."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["update_library_concept"] = "update_library_concept"
    concept_id: str = Field(min_length=1)
    text: str | None = None
    sense: str | None = None
    pattern: str | dict[str, list[str]] | None = None
    roles: dict[str, str] | None = None
    features: dict[str, str] | None = None
    practice: list[str] | None = None
    slots: dict[str, str] | None = None
    examples: dict[str, list[str]] | None = None
    specializes: list[str] | None = None


LibraryOperation = Annotated[
    CreateLibraryShardOp | RenameLibraryConceptOp | MergeLibraryConceptsOp | MoveLibrarySkillToLocalOp | UpdateLibraryConceptOp,
    Field(discriminator="op"),
]


class LibraryOperationResult(BaseModel):
    """Structured report returned after applying one or more library refactor operations."""

    model_config = ConfigDict(extra="forbid")

    language: str
    changed_files: tuple[str, ...] = ()
    updated_courses: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _dump_yaml(path: Path, data: dict) -> None:
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )


def _collapse_self_nested(text: str, concept_id: str) -> str:
    """Collapse ``[[inner](concept:X)](concept:X)`` into ``[inner](concept:X)``."""
    marker = f"](concept:{concept_id})"
    changed = True
    while changed:
        changed = False
        idx = text.find(marker)
        while idx != -1:
            depth = 0
            start = -1
            for pos in range(idx - 1, -1, -1):
                ch = text[pos]
                if ch == "]":
                    depth += 1
                elif ch == "[":
                    if depth == 0:
                        start = pos
                        break
                    depth -= 1
            if start != -1:
                inner = text[start + 1 : idx]
                if inner.startswith("[") and inner.endswith(marker):
                    # Verify inner's leading '[' matches inner's trailing marker
                    inner_depth = 0
                    matches_outer = True
                    for pos, ch in enumerate(inner[: -len(marker)]):
                        if ch == "[":
                            inner_depth += 1
                        elif ch == "]":
                            inner_depth -= 1
                            if inner_depth == 0 and pos < len(inner) - len(marker) - 1:
                                matches_outer = False
                                break
                    if matches_outer and inner_depth == 1:
                        text = text[:start] + inner + text[idx + len(marker) :]
                        changed = True
                        break
            idx = text.find(marker, idx + len(marker))
    return text


def _discover_dependent_courses(courses_root: Path, language: str) -> list[Path]:
    """Return all course directories under ``courses_root`` whose ``course.yaml`` declares ``uses_library`` for ``language``."""
    found: list[Path] = []
    for manifest in sorted(courses_root.rglob("course.yaml")):
        root = manifest.parent
        metadata = load_course_metadata(root)
        for track in explicit_tracks(root, metadata):
            spec = metadata.uses_library_for_track(track)
            if spec and parse_library_spec(spec)[0] == language:
                track_root = root / track if metadata.track_axis == EXPLICIT_AXIS else root
                found.append(track_root)
    return found


def _rewrite_specializations(concept: dict, old: str, new: str) -> bool:
    parents = concept.get("specializes", ())
    if old not in parents:
        return False
    replacements = dict.fromkeys(new if parent == old else parent for parent in parents)
    replacements.pop(concept.get("id"), None)
    if replacements:
        concept["specializes"] = list(replacements)
    else:
        del concept["specializes"]
    return True


def _course_level_roots(course_dir: Path) -> list[Path]:
    """Return level directories inside a course (or ``[course_dir]`` for single-level courses)."""
    if (course_dir / "tasks.yaml").is_file():
        return [course_dir]
    levels = [p.parent for p in sorted(course_dir.glob("*/tasks.yaml"))]
    return levels or [course_dir]


def _rewrite_inline_refs(raw: str, old_id: str, new_id: str) -> str:
    # Rewrite both bare `concept:<old_id>` and qualified `concept:<set-slug>.<old_id>`
    updated = re.sub(
        rf"(concept:(?:[A-Za-z0-9_-]+\.)?){re.escape(old_id)}(?=[)\s\"']|$)",
        rf"\g<1>{new_id}",
        raw,
    )
    return _collapse_self_nested(updated, new_id)


def _ordered_task_files(level_root: Path) -> list[Path]:
    """Return task files in ``tasks.yaml`` curriculum order, followed by any unlisted task files."""
    ordered: list[Path] = []
    seen: set[Path] = set()
    tasks_yaml = level_root / "tasks.yaml"
    if tasks_yaml.is_file():
        tdata = load_yaml(tasks_yaml) or {}
        for entry in tdata.get("tasks") or []:
            slug = entry if isinstance(entry, str) else (entry.get("slug") or entry.get("file") or "")
            if slug:
                path = level_root / "tasks" / (slug if slug.endswith(".yaml") else f"{slug}.yaml")
                if path.is_file() and path not in seen:
                    ordered.append(path)
                    seen.add(path)
    tasks_dir = level_root / "tasks"
    if tasks_dir.is_dir():
        for path in sorted(tasks_dir.glob("*.yaml")):
            if path not in seen:
                ordered.append(path)
                seen.add(path)
    return ordered


def _find_references_in_dir(directory: Path, concept_ids: set[str]) -> list[Path]:
    if not concept_ids or not directory.is_dir():
        return []
    pattern = re.compile(
        r"(?:concept:|^\s*-\s+)(?:" + "|".join(re.escape(cid) for cid in sorted(concept_ids)) + r")(?:[)\s\"']|$)",
        re.MULTILINE,
    )
    return [
        path
        for path in sorted(directory.rglob("*.yaml"))
        if pattern.search(path.read_text(encoding="utf-8"))
    ]


class LibraryWorkspace:
    """Coordinate typed refactors across a shared language library and all dependent courses."""

    @classmethod
    def create(cls, library_dir: Path, courses_root: Path, op: CreateLibraryOp) -> LibraryWorkspace:
        if library_dir.exists() and any(library_dir.iterdir()):
            raise FileExistsError(f"Non-empty library directory: {library_dir}")
        if len({template.id for template in op.constructions}) != len(op.constructions):
            raise ValueError("Duplicate construction id")
        manifest = op.manifest
        if manifest.closure_baseline_edges:
            raise ValueError("A new library cannot have baseline edges")
        scaffold_library(library_dir, manifest)
        if op.constructions:
            _dump_yaml(
                library_dir / LIBRARY_CONSTRUCTIONS_FILENAME,
                op.model_dump(mode="json", include={"constructions"}, exclude_defaults=True),
            )
        return cls(library_dir, courses_root)

    def __init__(self, library_dir: Path, courses_root: Path) -> None:
        self.library_dir = Path(library_dir).resolve()
        self.courses_root = Path(courses_root).resolve()
        self.manifest = load_library_manifest(self.library_dir)

    @property
    def dependent_courses(self) -> list[Path]:
        return _discover_dependent_courses(self.courses_root, self.manifest.language)

    def apply(self, operation: LibraryOperation) -> LibraryOperationResult:
        return self.apply_all([operation])

    def apply_all(self, operations: list[LibraryOperation]) -> LibraryOperationResult:
        changed_files: list[str] = []
        updated_courses: set[str] = set()
        warnings: list[str] = []

        for op in operations:
            if isinstance(op, CreateLibraryShardOp):
                self._apply_create_shard(op, changed_files)
            elif isinstance(op, RenameLibraryConceptOp):
                self._apply_rename(op, changed_files, updated_courses)
            elif isinstance(op, MergeLibraryConceptsOp):
                self._apply_merge(op, changed_files, updated_courses, warnings)
            elif isinstance(op, MoveLibrarySkillToLocalOp):
                self._apply_move_to_local(op, changed_files, updated_courses)
            elif isinstance(op, UpdateLibraryConceptOp):
                self._apply_update(op, changed_files)

        _, issues = validate_library(self.library_dir)
        errors = [i for i in issues if i.severity == "ERROR"]
        if errors:
            raise ValueError(f"Library validation failed after refactor: {errors[0].message}")

        return LibraryOperationResult(
            language=self.manifest.language,
            changed_files=tuple(dict.fromkeys(changed_files)),
            updated_courses=tuple(sorted(updated_courses)),
            warnings=tuple(warnings),
        )

    def _apply_create_shard(self, op: CreateLibraryShardOp, changed_files: list[str]) -> None:
        directory = self.library_dir / op.section
        shard = directory / f"{op.name}.yaml"
        if shard.exists():
            raise FileExistsError(shard)
        overlays = [path for root in self.dependent_courses for path in _local_concept_paths(root)]
        paths = (*library_concept_files(self.library_dir), *overlays)
        reserved = {normalize_identity_part(key) for key in self._inventory_ids(paths, include_aliases=True)}
        for group in op.concept_sets:
            if not group.concepts:
                raise ValueError("A new library Concept Set needs at least one definition")
            for concept in group.concepts:
                if isinstance(concept, str) or not concept.id:
                    raise ValueError("Library shards require Concept definitions with stable IDs")
                for key in (concept.id, *concept.aliases):
                    if normalize_identity_part(key) in reserved:
                        raise ValueError(f"Duplicate library concept ID or alias: {key!r}")
                    reserved.add(normalize_identity_part(key))
        source = CourseInventoryAuthoringSource(
            course=f"library:{self.manifest.language}",
            language=self.manifest.language,
            stable_ids=True,
            concept_sets=list(op.concept_sets),
        )
        sets = course_inventory_authoring_payload(source)["concept_sets"]
        directory.mkdir(exist_ok=True)
        with shard.open("x", encoding="utf-8") as output:
            yaml.safe_dump({"concept_sets": sets}, output, sort_keys=False, allow_unicode=True, width=100)
        changed_files.append(str(shard))

    @staticmethod
    def _inventory_ids(paths: tuple[Path, ...], *, include_aliases: bool = False) -> set[str]:
        ids: set[str] = set()
        for shard in paths:
            data = load_yaml(shard) or {}
            for cs in data.get("concept_sets") or []:
                for c in cs.get("concepts") or []:
                    if isinstance(c, dict):
                        if c.get("id"):
                            ids.add(str(c["id"]))
                        if include_aliases:
                            ids.update(c.get("aliases") or ())
        return ids

    def _apply_rename(
        self,
        op: RenameLibraryConceptOp,
        changed_files: list[str],
        updated_courses: set[str],
    ) -> None:
        all_ids = self._inventory_ids(library_concept_files(self.library_dir))
        if op.old_id not in all_ids:
            raise ValueError(f"Concept id {op.old_id!r} not found in library {self.manifest.language!r}")
        if op.new_id in all_ids:
            raise ValueError(f"Target concept id {op.new_id!r} already exists in library {self.manifest.language!r}")

        for shard in library_concept_files(self.library_dir):
            raw = shard.read_text(encoding="utf-8")
            data = yaml.safe_load(raw) or {}
            modified = False
            for cs in data.get("concept_sets") or []:
                for c in cs.get("concepts") or []:
                    if isinstance(c, dict):
                        if c.get("id") == op.old_id:
                            c["id"] = op.new_id
                            modified = True
                        if _rewrite_specializations(c, op.old_id, op.new_id):
                            modified = True
                        if c.get("realizes_concept") == op.old_id:
                            c["realizes_concept"] = op.new_id
                            modified = True
                        if isinstance(c.get("decomposition"), str) and f"concept:{op.old_id}" in c["decomposition"]:
                            c["decomposition"] = _rewrite_inline_refs(c["decomposition"], op.old_id, op.new_id)
                            modified = True
                if isinstance(cs.get("concepts"), list):
                    for idx, item in enumerate(cs["concepts"]):
                        if item == f"concept:{op.old_id}":
                            cs["concepts"][idx] = f"concept:{op.new_id}"
                            modified = True
            if modified:
                _dump_yaml(shard, data)
                changed_files.append(str(shard))

        for course_dir in self.dependent_courses:
            self._rewrite_course_concept_id(course_dir, op.old_id, op.new_id, changed_files, updated_courses, merge=False, warnings=[])

    def _apply_merge(
        self,
        op: MergeLibraryConceptsOp,
        changed_files: list[str],
        updated_courses: set[str],
        warnings: list[str],
    ) -> None:
        all_ids = self._inventory_ids(library_concept_files(self.library_dir))
        if op.source_id not in all_ids:
            raise ValueError(f"Source concept id {op.source_id!r} not found in library {self.manifest.language!r}")
        if op.target_id not in all_ids:
            raise ValueError(f"Target concept id {op.target_id!r} not found in library {self.manifest.language!r}")
        if op.source_id == op.target_id:
            raise ValueError("source_id and target_id must be distinct")

        for shard in library_concept_files(self.library_dir):
            data = load_yaml(shard) or {}
            modified = False
            kept_sets = []
            for cs in data.get("concept_sets") or []:
                concepts = cs.get("concepts") or []
                new_concepts = []
                for c in concepts:
                    if isinstance(c, dict):
                        if c.get("id") == op.source_id:
                            modified = True
                            continue
                        if c.get("id") == op.target_id:
                            if op.updated_sense is not None:
                                c["sense"] = op.updated_sense
                                modified = True
                            if op.updated_text is not None:
                                c["text"] = op.updated_text
                                modified = True
                        if _rewrite_specializations(c, op.source_id, op.target_id):
                            modified = True
                        if c.get("realizes_concept") == op.source_id:
                            c["realizes_concept"] = op.target_id
                            modified = True
                        if isinstance(c.get("decomposition"), str) and f"concept:{op.source_id}" in c["decomposition"]:
                            c["decomposition"] = _rewrite_inline_refs(c["decomposition"], op.source_id, op.target_id)
                            modified = True
                        new_concepts.append(c)
                    elif c == f"concept:{op.source_id}":
                        modified = True
                        if f"concept:{op.target_id}" not in new_concepts:
                            new_concepts.append(f"concept:{op.target_id}")
                    else:
                        new_concepts.append(c)
                if not new_concepts and concepts:
                    modified = True
                    continue
                cs["concepts"] = new_concepts
                kept_sets.append(cs)
            if modified:
                data["concept_sets"] = kept_sets
                _dump_yaml(shard, data)
                changed_files.append(str(shard))

        for course_dir in self.dependent_courses:
            self._rewrite_course_concept_id(
                course_dir, op.source_id, op.target_id, changed_files, updated_courses, merge=True, warnings=warnings
            )

    def _apply_move_to_local(
        self,
        op: MoveLibrarySkillToLocalOp,
        changed_files: list[str],
        updated_courses: set[str],
    ) -> None:
        target_paths = [Path(p).resolve() for p in op.target_course_dirs]
        extracted_set: dict | None = None
        source_shard: Path | None = None

        for shard in library_concept_files(self.library_dir):
            data = load_yaml(shard) or {}
            for cs in data.get("concept_sets") or []:
                if isinstance(cs, dict) and cs.get("name") == op.skill_name:
                    extracted_set = cs
                    source_shard = shard
                    break
            if extracted_set is not None:
                break

        if extracted_set is None or source_shard is None:
            raise ValueError(f"Skill set {op.skill_name!r} not found in library {self.manifest.language!r}")

        moved_ids = {
            str(c["id"])
            for c in extracted_set.get("concepts") or []
            if isinstance(c, dict) and c.get("id")
        }
        # Guard: ensure no non-target dependent course still references moved IDs.
        target_set = set(target_paths)
        for course_dir in self.dependent_courses:
            if course_dir.resolve() in target_set:
                continue
            stray = _find_references_in_dir(course_dir, moved_ids)
            if stray:
                raise ValueError(
                    f"Cannot move skill {op.skill_name!r}: non-target course {course_dir} "
                    f"still references moved concept(s) in {stray[0]}"
                )

        # Remove from source library shard
        src_data = load_yaml(source_shard) or {}
        src_data["concept_sets"] = [
            cs for cs in src_data.get("concept_sets") or [] if not (isinstance(cs, dict) and cs.get("name") == op.skill_name)
        ]
        _dump_yaml(source_shard, src_data)
        changed_files.append(str(source_shard))

        # Append to each target course's local_concepts.yaml
        for course_dir in target_paths:
            local_path = course_dir / "local_concepts.yaml"
            local_data = load_yaml(local_path) if local_path.is_file() else {"concept_sets": []}
            if not isinstance(local_data, dict):
                local_data = {"concept_sets": []}
            sets = list(local_data.get("concept_sets") or [])
            if not any(isinstance(cs, dict) and cs.get("name") == op.skill_name for cs in sets):
                sets.append(extracted_set)
            local_data["concept_sets"] = sets
            _dump_yaml(local_path, local_data)
            changed_files.append(str(local_path))
            updated_courses.add(str(course_dir))

    def _apply_update(self, op: UpdateLibraryConceptOp, changed_files: list[str]) -> None:
        found = False
        for shard in library_concept_files(self.library_dir):
            data = load_yaml(shard) or {}
            modified = False
            for cs in data.get("concept_sets") or []:
                for c in cs.get("concepts") or []:
                    if isinstance(c, dict) and c.get("id") == op.concept_id:
                        found = True
                        if op.text is not None:
                            c["text"] = op.text
                            modified = True
                        if op.sense is not None:
                            c["sense"] = op.sense
                            modified = True
                        if op.pattern is not None:
                            c["pattern"] = op.pattern
                            modified = True
                        if op.roles is not None:
                            for role_name, role_spec in op.roles.items():
                                c[role_name] = role_spec
                            modified = True
                        if op.features is not None:
                            if op.features:
                                c["features"] = dict(op.features)
                            else:
                                c.pop("features", None)
                            modified = True
                        if op.practice is not None:
                            if op.practice:
                                c["practice"] = list(op.practice)
                            else:
                                c.pop("practice", None)
                            modified = True
                        if op.slots is not None:
                            if op.slots:
                                c["slots"] = dict(op.slots)
                            else:
                                c.pop("slots", None)
                            modified = True
                        if op.specializes is not None:
                            if op.specializes:
                                c["specializes"] = list(dict.fromkeys(op.specializes))
                            else:
                                c.pop("specializes", None)
                            modified = True
                        if op.examples is not None:
                            if op.examples:
                                c["examples"] = dict(op.examples)
                            else:
                                c.pop("examples", None)
                            modified = True
            if modified:
                _dump_yaml(shard, data)
                changed_files.append(str(shard))
        if not found:
            raise ValueError(f"Concept id {op.concept_id!r} not found in library {self.manifest.language!r}")

    def _rewrite_course_concept_id(
        self,
        course_dir: Path,
        old_id: str,
        new_id: str,
        changed_files: list[str],
        updated_courses: set[str],
        *,
        merge: bool,
        warnings: list[str],
    ) -> None:
        for overlay in _local_concept_paths(course_dir):
            data = load_yaml(overlay) or {}
            modified = False
            for group in data.get("concept_sets") or []:
                for concept in group.get("concepts") or []:
                    if isinstance(concept, dict) and _rewrite_specializations(concept, old_id, new_id):
                        modified = True
            if modified:
                _dump_yaml(overlay, data)
                changed_files.append(str(overlay))
                updated_courses.add(str(course_dir))

        # Also rewrite course-root files (e.g. local_concepts.yaml, inventory.yaml) for multi-level courses.
        for root_file in (course_dir / "local_concepts.yaml", course_dir / "inventory.yaml"):
            if root_file.is_file():
                raw = root_file.read_text(encoding="utf-8")
                if old_id in raw:
                    updated_raw = _rewrite_inline_refs(raw, old_id, new_id)
                    if updated_raw != raw:
                        root_file.write_text(updated_raw, encoding="utf-8")
                        changed_files.append(str(root_file))
                        updated_courses.add(str(course_dir))

        for level_root in _course_level_roots(course_dir):
            # Walk tasks in tasks.yaml curriculum order and track introduced IDs progressively
            # so merging an earlier source_id into a later target_id preserves earliest teaching ownership.
            introduced_so_far: set[str] = set()
            ordered_tasks = _ordered_task_files(level_root)
            seen_files: set[Path] = set(ordered_tasks)

            for path in ordered_tasks:
                raw = path.read_text(encoding="utf-8")
                tdata = yaml.safe_load(raw) or {}
                has_old = old_id in raw
                has_new = new_id in raw
                if not has_old and not (merge and has_new and new_id in introduced_so_far):
                    for lesson in tdata.get("lessons") or []:
                        for cid in lesson.get("concepts") or []:
                            if isinstance(cid, str):
                                introduced_so_far.add(cid)
                    continue

                updated_raw = _rewrite_inline_refs(raw, old_id, new_id)
                tdata = yaml.safe_load(updated_raw)
                if isinstance(tdata, dict) and isinstance(tdata.get("lessons"), list):
                    for lesson in tdata["lessons"]:
                        if isinstance(lesson.get("concepts"), list):
                            new_list: list = []
                            for cid in lesson["concepts"]:
                                if not isinstance(cid, str):
                                    new_list.append(cid)
                                    continue
                                mapped = new_id if cid == old_id else cid
                                if merge and mapped == new_id and new_id in introduced_so_far:
                                    continue
                                if mapped not in new_list:
                                    new_list.append(mapped)
                                    introduced_so_far.add(mapped)
                            lesson["concepts"] = new_list
                        presented_in_lesson: set[str] = set()
                        for ex in lesson.get("exercises") or []:
                            if isinstance(ex.get("presentation_concepts"), list):
                                new_pc: list = []
                                for cid in ex["presentation_concepts"]:
                                    if not isinstance(cid, str):
                                        new_pc.append(cid)
                                        continue
                                    mapped = new_id if cid == old_id else cid
                                    if merge and mapped in presented_in_lesson:
                                        continue
                                    if mapped in (lesson.get("concepts") or []) and mapped not in new_pc:
                                        new_pc.append(mapped)
                                        presented_in_lesson.add(mapped)
                                if not new_pc and ex["presentation_concepts"]:
                                    warnings.append(
                                        f"{path}: presentation exercise {ex.get('id')!r} lost all targets "
                                        f"when merging {old_id!r} -> {new_id!r}; review lesson ownership."
                                    )
                                ex["presentation_concepts"] = new_pc
                    _dump_yaml(path, tdata)
                    changed_files.append(str(path))
                    updated_courses.add(str(course_dir))

            for path in sorted(level_root.rglob("*.yaml")):
                if path in seen_files:
                    continue
                raw = path.read_text(encoding="utf-8")
                if old_id not in raw:
                    continue
                updated_raw = _rewrite_inline_refs(raw, old_id, new_id)
                if updated_raw != raw:
                    path.write_text(updated_raw, encoding="utf-8")
                    changed_files.append(str(path))
                    updated_courses.add(str(course_dir))
