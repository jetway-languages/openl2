"""Course target resolution for author-facing APIs.

Authoring tools should talk about course ids and level slugs, not filesystem
layout. This module is the boundary where those ids become paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .course_project import CourseTarget
from .course_project import default_courses_root
from .course_project import explicit_levels
from .course_project import explicit_tracks
from .course_project import iter_course_roots
from .course_project import load_course_metadata
from .course_project import resolve_course_target as resolve_project_target
from .workspace import CourseWorkspace

__all__ = [
    "CourseListing",
    "TrackListing",
    "default_courses_root",
    "list_courses",
    "resolve_course",
    "resolve_course_target",
]


@dataclass(frozen=True)
class TrackListing:
    id: str
    language: str
    levels: list[str]
    track_root: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "language": self.language,
            "levels": self.levels,
            "track_root": self.track_root,
        }


@dataclass(frozen=True)
class CourseListing:
    id: str
    name: str
    framework_id: str
    default_track: str
    default_level: str
    track_axis: str
    level_axis: str
    course_root: str
    tracks: list[TrackListing]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "framework_id": self.framework_id,
            "default_track": self.default_track,
            "default_level": self.default_level,
            "track_axis": self.track_axis,
            "level_axis": self.level_axis,
            "course_root": self.course_root,
            "tracks": [track.to_dict() for track in self.tracks],
        }


def resolve_course_target(
    course: str,
    level: str = "",
    *,
    courses_root: Path | None = None,
    track: str = "",
) -> CourseTarget:
    """Resolve an author-facing course/track/level tuple."""

    return resolve_project_target(course, track=track, level=level, courses_root=courses_root)


def resolve_course(
    course: str,
    level: str = "",
    *,
    courses_root: Path | None = None,
    language: str | None = None,
    track: str = "",
) -> CourseWorkspace:
    """Resolve an author-facing course id and optional focus level."""

    target = resolve_course_target(course, level, courses_root=courses_root, track=track)
    workspace = CourseWorkspace(target.track_root, focus=target.level, language=language or target.language)
    workspace.resolved_target = target
    return workspace


def list_courses(*, courses_root: Path | None = None) -> list[CourseListing]:
    """Discover course ids available under the courses root."""

    listings: list[CourseListing] = []
    for course_root in iter_course_roots(courses_root):
        metadata = load_course_metadata(course_root)
        tracks: list[TrackListing] = []
        for track_id in explicit_tracks(course_root, metadata):
            track_root = course_root if metadata.track_axis == "implicit" else course_root / track_id
            tracks.append(
                TrackListing(
                    id=track_id,
                    language=metadata.language_for_track(track_id),
                    levels=explicit_levels(track_root, metadata),
                    track_root=str(track_root),
                )
            )
        listings.append(
            CourseListing(
                id=metadata.course_id,
                name=metadata.name,
                framework_id=metadata.framework_id,
                default_track=metadata.default_track,
                default_level=metadata.default_level,
                track_axis=metadata.track_axis,
                level_axis=metadata.level_axis,
                course_root=str(course_root),
                tracks=tracks,
            )
        )
    return listings
