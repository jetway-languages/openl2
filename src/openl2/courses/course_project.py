from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

import yaml

from openl2.languages import require_canonical_study_language_code

from .build_session import build_read
from .proficiency_scale import get_framework_scale

COURSE_METADATA_FILENAME = "course.yaml"
EXPLICIT_AXIS = "explicit"
IMPLICIT_AXIS = "implicit"
STRICT_CLOSURE = "strict"
OPEN_CLOSURE = "open"

RESERVED_COURSE_DIRS = {
    ".cache",
    ".mcp-audit",
    "analysis",
    "audits",
    "lexical",
    "__pycache__",
}

LEVEL_ASSET_NAMES = {
    "tasks",
    "tasks.yaml",
    "level.yaml",
    "limits.yaml",
}


@dataclass(frozen=True)
class CourseMetadata:
    course_id: str
    name: str
    framework_id: str
    default_track: str
    default_level: str
    track_axis: str
    level_axis: str
    description: str = ""
    exercise_source: Literal["course", "runtime"] = "course"
    validation_closure: str = STRICT_CLOSURE
    uses_library: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def uses_library_for_track(self, track: str) -> str | None:
        tracks = self.raw.get("tracks") or {}
        track_config = tracks.get(track) if isinstance(tracks, dict) else None
        if isinstance(track_config, dict) and track_config.get("uses_library"):
            return str(track_config["uses_library"]).strip()
        return self.uses_library

    def exercise_source_for_track(self, track: str) -> Literal["course", "runtime"]:
        config = (self.raw.get("tracks") or {}).get(track) or {}
        value = config.get("exercise_source", self.exercise_source)
        if value not in {"course", "runtime"}:
            raise ValueError("exercise_source must be course or runtime")
        return value

    def language_for_track(self, track: str) -> str:
        tracks = self.raw.get("tracks") or {}
        track_config = tracks.get(track) if isinstance(tracks, dict) else None
        language = (
            track_config.get("language")
            if isinstance(track_config, dict) and track_config.get("language")
            else (self.raw.get("language") or track)
        )
        return require_canonical_study_language_code(str(language or track))

    def instruction_language_for_track(self, track: str) -> str:
        tracks = self.raw.get("tracks") or {}
        track_config = tracks.get(track) if isinstance(tracks, dict) else None
        configured = track_config.get("instruction_language") if isinstance(track_config, dict) else None
        if configured is None:
            configured = self.raw.get("instruction_language")
        study_language = self.language_for_track(track)
        # Keep unmanaged and older fixture courses readable while authored
        # courses migrate to an explicit declaration.
        instruction_language = str(configured or ("fr" if study_language == "en" else "en"))
        instruction_language = require_canonical_study_language_code(instruction_language)
        if instruction_language == study_language:
            raise ValueError(f"Course instruction_language {instruction_language!r} must differ from track language {study_language!r}")
        return instruction_language

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        course_id: str,
        course_root: Path | None = None,
    ) -> "CourseMetadata":
        resolved_course_id = str(data.get("course_id") or course_id)
        for deprecated in ("track_axis", "level_axis"):
            if deprecated in data:
                raise ValueError(
                    f"{COURSE_METADATA_FILENAME} for {resolved_course_id!r} must not declare {deprecated!r}; "
                    "course structure is inferred from 'tracks', 'levels', and directory layout."
                )
        default_level = data.get("default_level")
        if default_level is None or str(default_level).strip() == "":
            default_level = "main"
        default_track = data.get("default_track")
        if default_track is None or str(default_track).strip() == "":
            default_track = data.get("language") or ""

        tracks_cfg = data.get("tracks")
        has_tracks = isinstance(tracks_cfg, dict) and len(tracks_cfg) > 0
        levels_cfg = data.get("levels")
        has_levels = isinstance(levels_cfg, list) and len(levels_cfg) > 0

        if course_root is not None and course_root.is_dir():
            if _is_level_root(course_root):
                track_axis = IMPLICIT_AXIS
                level_axis = IMPLICIT_AXIS
            else:
                children = _candidate_dirs(course_root)
                track_names = set(tracks_cfg.keys()) if has_tracks else set()
                has_track_subdirs = bool(track_names and any((course_root / t).is_dir() for t in track_names))
                if has_track_subdirs or (has_tracks and len(tracks_cfg) > 1):
                    track_axis = EXPLICIT_AXIS
                    track_dirs = [course_root / t for t in track_names if (course_root / t).is_dir()] or children
                    level_axis = (
                        IMPLICIT_AXIS
                        if (track_dirs and all(_is_level_root(tr) for tr in track_dirs))
                        else EXPLICIT_AXIS
                    )
                elif has_levels or any(_is_level_root(child) for child in children):
                    track_axis = IMPLICIT_AXIS
                    level_axis = EXPLICIT_AXIS
                elif has_tracks:
                    track_axis = EXPLICIT_AXIS
                    level_axis = EXPLICIT_AXIS
                else:
                    track_axis = IMPLICIT_AXIS
                    level_axis = EXPLICIT_AXIS if str(default_level) != "main" else IMPLICIT_AXIS
        else:
            track_axis = EXPLICIT_AXIS if has_tracks else IMPLICIT_AXIS
            level_axis = EXPLICIT_AXIS if (has_levels or str(default_level) != "main") else IMPLICIT_AXIS
        validation = data.get("validation")
        if validation is None:
            validation = {}
        if not isinstance(validation, dict):
            raise ValueError(f"{COURSE_METADATA_FILENAME} for {resolved_course_id!r} has invalid validation block")
        validation_closure = str(validation.get("closure") or STRICT_CLOSURE).strip()
        if validation_closure not in {STRICT_CLOSURE, OPEN_CLOSURE}:
            raise ValueError(f"{COURSE_METADATA_FILENAME} for {resolved_course_id!r} has invalid validation.closure {validation_closure!r}")

        exercise_source = data.get("exercise_source", "course")
        if exercise_source not in {"course", "runtime"}:
            raise ValueError("exercise_source must be course or runtime")
        for config in (data.get("tracks") or {}).values():
            if isinstance(config, dict) and config.get("exercise_source", exercise_source) not in {"course", "runtime"}:
                raise ValueError("track exercise_source must be course or runtime")
        raw_uses_library = data.get("uses_library")
        uses_library = str(raw_uses_library).strip() if isinstance(raw_uses_library, str) and raw_uses_library.strip() else None
        return cls(
            exercise_source=exercise_source,
            course_id=resolved_course_id,
            name=str(data.get("name") or resolved_course_id),
            framework_id=str(data.get("framework_id") or resolved_course_id),
            default_track=str(default_track),
            default_level=str(default_level),
            track_axis=track_axis,
            level_axis=level_axis,
            description=str(data.get("description") or ""),
            validation_closure=validation_closure,
            uses_library=uses_library,
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in self.raw.items() if k not in {"track_axis", "level_axis"}}
        data.update(
            {
                "exercise_source": self.exercise_source,
                "course_id": self.course_id,
                "name": self.name,
                "framework_id": self.framework_id,
                "default_track": self.default_track,
                "default_level": self.default_level,
            }
        )
        if self.description:
            data["description"] = self.description
        elif "description" in data:
            data.pop("description")
        validation = data.get("validation")
        if not isinstance(validation, dict):
            validation = {}
        if self.validation_closure != STRICT_CLOSURE or validation:
            validation["closure"] = self.validation_closure
            data["validation"] = validation
        else:
            data.pop("validation", None)
        return data


@dataclass(frozen=True)
class CourseTarget:
    workspace_root: Path
    course: str
    track: str
    level: str
    course_root: Path
    track_root: Path
    level_root: Path
    metadata: CourseMetadata

    @property
    def language(self) -> str:
        return self.metadata.language_for_track(self.track)

    @property
    def instruction_language(self) -> str:
        return self.metadata.instruction_language_for_track(self.track)

    def context(self) -> dict[str, str]:
        return {
            "workspace_root": str(self.workspace_root),
            "course": self.course,
            "track": self.track,
            "language": self.language,
            "instruction_language": self.instruction_language,
            "level": self.level,
            "course_root": str(self.course_root),
            "track_root": str(self.track_root),
            "level_root": str(self.level_root),
        }


def default_courses_root(start: Path | None = None) -> Path:
    env = os.environ.get("OPENL2_COURSES_DIR")
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"OPENL2_COURSES_DIR does not exist: {root}")
        return root

    cursor = Path(start or Path.cwd()).resolve()
    for candidate in [cursor, *cursor.parents]:
        direct = candidate / "courses"
        nested = candidate / "openl2" / "courses"
        if direct.exists():
            return direct
        if nested.exists():
            return nested

    return (Path(__file__).resolve().parents[3] / "courses").resolve()


def metadata_path(course_root: Path) -> Path:
    return course_root / COURSE_METADATA_FILENAME


def load_course_metadata(course_root: Path, *, required: bool = True) -> CourseMetadata:
    root = Path(course_root)
    return build_read("course_metadata", (root.absolute(), required), lambda: _load_course_metadata(root, required=required))


def _load_course_metadata(course_root: Path, *, required: bool = True) -> CourseMetadata:
    course_root = Path(course_root)
    path = metadata_path(course_root)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"missing required {COURSE_METADATA_FILENAME}: {path}")
        return infer_unmanaged_metadata(course_root)

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return CourseMetadata.from_dict(raw, course_id=course_root.name, course_root=course_root)


def write_course_metadata(course_root: Path, metadata: CourseMetadata | dict[str, Any]) -> None:
    course_root.mkdir(parents=True, exist_ok=True)
    data = metadata.to_dict() if isinstance(metadata, CourseMetadata) else dict(metadata)
    path = metadata_path(course_root)
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8")


def validate_course_id(course_id: str) -> str:
    value = str(course_id).strip()
    if not value:
        raise ValueError("course is required")
    if "/" in value or "\\" in value:
        raise ValueError("course must be a course id; pass track separately")
    if value in {".", ".."}:
        raise ValueError("course must be a course id")
    return value


def course_root_for_id(course_id: str, courses_root: Path | None = None) -> Path:
    root = Path(courses_root or default_courses_root()).resolve()
    cid = validate_course_id(course_id)
    direct = root / cid
    if direct.exists():
        return direct
    for candidate in iter_course_roots(root):
        try:
            meta = load_course_metadata(candidate)
        except Exception:
            continue
        if meta.course_id == cid:
            return candidate
    return direct


def _is_level_root(path: Path) -> bool:
    return any((path / name).exists() for name in LEVEL_ASSET_NAMES)


def _candidate_dirs(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [
        child
        for child in sorted(path.iterdir(), key=lambda item: item.name)
        if child.is_dir() and child.name not in RESERVED_COURSE_DIRS and not child.name.startswith(".")
    ]


def explicit_tracks(course_root: Path, metadata: CourseMetadata) -> list[str]:
    if metadata.track_axis == IMPLICIT_AXIS:
        return [metadata.default_track]
    return [child.name for child in _candidate_dirs(course_root)]


def explicit_levels(track_root: Path, metadata: CourseMetadata) -> list[str]:
    if metadata.level_axis == IMPLICIT_AXIS:
        return [metadata.default_level]
    discovered = [child.name for child in _candidate_dirs(track_root) if _is_level_root(child)]
    return order_levels(discovered, metadata)


def order_levels(discovered: list[str], metadata: CourseMetadata) -> list[str]:
    """Follow the author's sequence, then the framework order when no sequence is declared."""
    declared = metadata.raw.get("levels")
    if isinstance(declared, list) and declared:
        declared_strs = [str(item).strip() for item in declared if str(item).strip()]
        discovered_by_fold = {name.casefold(): name for name in discovered}
        ordered = [discovered_by_fold[key.casefold()] for key in declared_strs if key.casefold() in discovered_by_fold]
        seen = {name.casefold() for name in ordered}
        ordered.extend(name for name in discovered if name.casefold() not in seen)
        return ordered
    scale = get_framework_scale(metadata.framework_id)
    if scale is not None and discovered:
        band_pos = {name: scale.level_to_band(name) for name in discovered}
        if all(band is not None for band in band_pos.values()):
            return sorted(discovered, key=lambda name: (band_pos[name].min_score, name.lower()))
    return discovered


def resolve_course_target(
    course: str,
    *,
    track: str = "",
    level: str = "",
    courses_root: Path | None = None,
) -> CourseTarget:
    workspace_root = Path(courses_root or default_courses_root()).resolve()
    course_root = course_root_for_id(course, workspace_root)
    metadata = load_course_metadata(course_root)

    requested_track = str(track or "").strip()
    requested_level = str(level or "").strip()

    if metadata.track_axis == IMPLICIT_AXIS:
        if requested_track:
            raise ValueError(f"course {metadata.course_id!r} has an implicit track; omit track")
        resolved_track = metadata.default_track
        track_root = course_root
    else:
        tracks = explicit_tracks(course_root, metadata)
        if requested_track:
            if requested_track not in tracks:
                raise ValueError(
                    f"unknown track {requested_track!r} for course {metadata.course_id!r}; valid tracks: {', '.join(tracks) or '(none)'}"
                )
            resolved_track = requested_track
        elif len(tracks) == 1:
            resolved_track = tracks[0]
        else:
            raise ValueError(f"track is required for course {metadata.course_id!r}; valid tracks: {', '.join(tracks) or '(none)'}")
        track_root = course_root / resolved_track

    if metadata.level_axis == IMPLICIT_AXIS:
        if requested_level and requested_level != metadata.default_level:
            raise ValueError(f"course {metadata.course_id!r} has an implicit level; omit level")
        resolved_level = metadata.default_level
        level_root = track_root
    else:
        levels = explicit_levels(track_root, metadata)
        if requested_level:
            if requested_level not in levels:
                raise ValueError(
                    f"unknown level {requested_level!r} for course {metadata.course_id!r}; valid levels: {', '.join(levels) or '(none)'}"
                )
            resolved_level = requested_level
        elif len(levels) == 1:
            resolved_level = levels[0]
        else:
            raise ValueError(f"level is required for course {metadata.course_id!r}; valid levels: {', '.join(levels) or '(none)'}")
        level_root = track_root / resolved_level

    return CourseTarget(
        workspace_root=workspace_root,
        course=metadata.course_id,
        track=resolved_track,
        level=resolved_level,
        course_root=course_root,
        track_root=track_root,
        level_root=level_root,
        metadata=metadata,
    )


def iter_course_roots(courses_root: Path | None = None) -> Iterable[Path]:
    root = Path(courses_root or default_courses_root()).resolve()
    if not root.exists():
        return []
    found: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if not child.is_dir() or child.name in RESERVED_COURSE_DIRS or child.name.startswith("."):
            continue
        if metadata_path(child).exists():
            found.append(child)
        else:
            for sub in sorted(child.iterdir(), key=lambda item: item.name):
                if sub.is_dir() and sub.name not in RESERVED_COURSE_DIRS and not sub.name.startswith(".") and metadata_path(sub).exists():
                    found.append(sub)
    return found


def find_courses_root(path: Path) -> Path | None:
    resolved = Path(path).resolve()
    candidates = [resolved, *resolved.parents]
    for candidate in candidates:
        if candidate.name == "courses":
            return candidate
    return None


def find_course_root(path: Path) -> Path:
    resolved = Path(path).resolve()
    cursor = resolved if resolved.is_dir() else resolved.parent
    for candidate in [cursor, *cursor.parents]:
        if metadata_path(candidate).exists():
            return candidate

    courses_root = find_courses_root(resolved)
    if courses_root is None:
        raise ValueError(f"{path} is not inside a courses workspace")
    try:
        relative = resolved.relative_to(courses_root)
    except ValueError as exc:
        raise ValueError(f"{path} is not inside {courses_root}") from exc
    if not relative.parts:
        raise ValueError(f"{path} does not identify a course")
    return courses_root / relative.parts[0]


def infer_unmanaged_metadata(course_root: Path) -> CourseMetadata:
    course_id = course_root.name
    children = _candidate_dirs(course_root)
    if _is_level_root(course_root):
        track_axis = IMPLICIT_AXIS
        level_axis = IMPLICIT_AXIS
        default_track = ""
        default_level = "main"
    elif any(_is_level_root(child) for child in children):
        track_axis = IMPLICIT_AXIS
        level_axis = EXPLICIT_AXIS
        default_track = "zh-cn" if course_id == "hsk" else ""
        default_level = children[0].name if children else "main"
    else:
        track_axis = EXPLICIT_AXIS
        level_axis = EXPLICIT_AXIS
        default_track = children[0].name if len(children) == 1 else ""
        default_level = "main"

    return CourseMetadata(
        course_id=course_id,
        name=course_id,
        framework_id=course_id,
        default_track=default_track,
        default_level=default_level,
        track_axis=track_axis,
        level_axis=level_axis,
    )


def infer_target_from_path(path: Path) -> CourseTarget:
    resolved = Path(path).resolve()
    course_root = find_course_root(resolved)
    workspace_root = course_root.parent
    metadata = load_course_metadata(course_root, required=False)
    relative = resolved.relative_to(course_root)
    parts = relative.parts

    if metadata.track_axis == EXPLICIT_AXIS:
        if not parts:
            raise ValueError(f"{path} does not identify a track or level")
        track = parts[0]
        track_root = course_root / track
        remainder = parts[1:]
    else:
        track = metadata.default_track
        track_root = course_root
        remainder = parts

    if metadata.level_axis == EXPLICIT_AXIS:
        if not remainder:
            raise ValueError(f"{path} does not identify a level")
        level = remainder[0]
        level_root = track_root / level
    else:
        level = metadata.default_level
        level_root = track_root

    return CourseTarget(
        workspace_root=workspace_root,
        course=metadata.course_id,
        track=track,
        level=level,
        course_root=course_root,
        track_root=track_root,
        level_root=level_root,
        metadata=metadata,
    )


def level_asset_names() -> set[str]:
    return set(LEVEL_ASSET_NAMES)


def init_course(
    course_dir: Path,
    *,
    language: str = "en",
    instruction_language: str | None = None,
    name: str = "",
    framework_id: str = "",
    description: str = "",
    uses_library: str | None = None,
    levels: list[str] | tuple[str, ...] | None = None,
    closure: str = OPEN_CLOSURE,
    overwrite: bool = False,
) -> CourseMetadata:
    """Scaffold a valid OpenL2 course directory (single-level or multi-level)."""
    root = Path(course_dir).resolve()
    course_yaml = metadata_path(root)
    if course_yaml.exists() and not overwrite:
        raise FileExistsError(f"Course already exists at {root}")

    study_lang = require_canonical_study_language_code(language)
    instr_lang = require_canonical_study_language_code(
        instruction_language or ("fr" if study_lang == "en" else "en")
    )
    if instr_lang == study_lang:
        raise ValueError(
            f"instruction_language {instr_lang!r} must differ from study language {study_lang!r}"
        )
    if closure not in {STRICT_CLOSURE, OPEN_CLOSURE}:
        raise ValueError(f"closure must be {OPEN_CLOSURE!r} or {STRICT_CLOSURE!r}")

    course_id = validate_course_id(root.name)
    cleaned_levels = [str(lv).strip() for lv in (levels or []) if str(lv).strip()]
    multi_level = len(cleaned_levels) > 0
    default_level = cleaned_levels[0] if multi_level else "main"
    resolved_lib = uses_library.strip() if isinstance(uses_library, str) and uses_library.strip() else f"{study_lang}@^1.0"

    payload: dict[str, Any] = {
        "course_id": course_id,
        "name": name.strip() or course_id.replace("-", " ").title(),
        "framework_id": framework_id.strip() or course_id,
        "description": description.strip() or f"OpenL2 course for {study_lang}.",
        "language": study_lang,
        "instruction_language": instr_lang,
        "default_level": default_level,
        "validation": {"closure": closure},
        "exercise_source": "course",
        "uses_library": resolved_lib,
    }
    if multi_level:
        payload["levels"] = cleaned_levels
    metadata = CourseMetadata.from_dict(payload, course_id=course_id)
    write_course_metadata(root, metadata)

    target_levels = cleaned_levels if multi_level else ["main"]
    for lv in target_levels:
        lv_dir = root / lv if multi_level else root
        (lv_dir / "tasks").mkdir(parents=True, exist_ok=True)
        level_yaml = lv_dir / "level.yaml"
        if overwrite or not level_yaml.exists():
            level_doc = {
                "exit_criteria": {
                    "summary": f"Core communicative goals for {metadata.name}"
                    + (f" ({lv.upper()})" if multi_level else "")
                    + ".",
                    "outcomes": [
                        {
                            "id": "core-goal",
                            "statement": "Complete the core real-world task for this level.",
                        }
                    ],
                }
            }
            level_yaml.write_text(
                yaml.safe_dump(level_doc, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        tasks_yaml = lv_dir / "tasks.yaml"
        if overwrite or not tasks_yaml.exists():
            tasks_yaml.write_text("tasks: []\n", encoding="utf-8")

    return metadata
