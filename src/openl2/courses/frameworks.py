from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from .course_project import default_courses_root
from .course_project import explicit_levels
from .course_project import load_course_metadata


@dataclass(frozen=True)
class Framework:
    id: str
    root: Path
    raw: dict = field(default_factory=dict)

    @property
    def single_language(self) -> str | None:
        if self.raw.get("track_axis") == "implicit":
            return self.raw.get("default_track")
        return self.raw.get("single_language")

    def course_root(self, language: str) -> Path:
        if self.single_language is not None:
            return self.root
        return self.root / language

    def levels(self, language: str) -> list[str]:
        base = self.course_root(language)
        if not base.is_dir():
            return []
        try:
            metadata = load_course_metadata(self.root)
        except FileNotFoundError:
            return sorted(entry.name for entry in base.iterdir() if entry.is_dir())
        return explicit_levels(base, metadata)


@cache
def _get_framework_cached(framework_id: str, courses_root: str) -> Framework:
    courses_path = Path(courses_root)
    root = courses_path / framework_id
    if not root.is_dir():
        matches: list[Path] = []
        candidates = courses_path.iterdir() if courses_path.is_dir() else ()
        for candidate in sorted((path for path in candidates if path.is_dir()), key=lambda path: path.name):
            try:
                metadata = load_course_metadata(candidate)
            except (FileNotFoundError, ValueError):
                continue
            if metadata.framework_id == framework_id:
                matches.append(candidate)
        if len(matches) == 1:
            root = matches[0]
        elif len(matches) > 1:
            raise ValueError(f"Framework id {framework_id!r} is ambiguous across courses: {', '.join(path.name for path in matches)}")
        else:
            raise ValueError(f"Unknown framework: {framework_id}")
    metadata = load_course_metadata(root)
    return Framework(id=framework_id, root=root, raw=metadata.to_dict())


def get_framework(framework_id: str, *, courses_root: Path | None = None) -> Framework:
    root = Path(courses_root or default_courses_root()).resolve()
    return _get_framework_cached(framework_id, str(root))


def list_frameworks() -> list[str]:
    root = default_courses_root()
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith((".", "_")) and (entry / "course.yaml").exists()
    )
