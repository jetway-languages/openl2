from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import tempfile
from typing import Any

import yaml

from .course_project import infer_target_from_path


TEACHING_TARGETABLE = "targetable"
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
FileSignature = tuple[int, int, int, int, int]


def file_signature(path: Path) -> FileSignature:
    """Detect atomic replacements even when a copy preserves size and mtime."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size


def load_yaml_document(path: Path) -> object:
    """Reuse identical YAML across authoring, revision checks and isolated previews."""
    # Always read the current file. An edit under the same path changes the
    # cache key, while a scratch copy can reuse the original parse.
    return deepcopy(_load_yaml_cached(path.read_text(encoding="utf-8")))


def load_yaml(path: Path) -> dict:
    data = load_yaml_document(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def invalidate_yaml_cache(_path: Path | None = None) -> None:
    _load_yaml_cached.cache_clear()


def write_yaml_atomic(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=1000)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(serialized)
        temp_path = Path(handle.name)
    temp_path.replace(path)


@lru_cache(maxsize=512)
def _load_yaml_cached(text: str) -> object:
    return yaml.load(text, Loader=_YAML_LOADER)


def concept_display_text(concept: str | dict) -> str:
    if isinstance(concept, str):
        return concept.strip()
    if isinstance(concept, dict):
        return str(concept.get("text", "")).strip()
    return ""


def concept_sense(concept: str | dict) -> str:
    if isinstance(concept, dict):
        return str(concept.get("sense", "")).strip()
    return ""


def concept_pos(concept: str | dict, skill: dict | None = None) -> str:
    if isinstance(concept, dict):
        pos = str(concept.get("pos", "")).strip()
        if pos:
            return pos
    if skill is not None:
        return str(skill.get("pos", "")).strip()
    return ""


def teaching_status(value: object) -> str:
    if value is None:
        return TEACHING_TARGETABLE
    text = str(value).strip()
    return text or TEACHING_TARGETABLE


def skill_teaching(skill: dict | None) -> str:
    if not isinstance(skill, dict):
        return TEACHING_TARGETABLE
    return teaching_status(skill.get("teaching"))


def concept_teaching(concept: str | dict, skill: dict | None = None) -> str:
    if isinstance(concept, dict) and concept.get("teaching") is not None:
        return teaching_status(concept.get("teaching"))
    return skill_teaching(skill)


def normalize_concept_key(concept: str | dict) -> str:
    return concept_display_text(concept).casefold()


def normalize_concept_identity_key(concept: str | dict, skill: dict | None = None) -> str:
    """Return the course-level study identity key for a concept.

    Skill membership is intentionally not part of identity. A concept repeated
    across multiple skills with the same normalized text, sense, and grammatical
    role resolves to the same study concept.
    """

    text = normalize_concept_key(concept)
    sense = concept_sense(concept).casefold()
    pos = concept_pos(concept, skill).casefold()
    return f"{text}\0{sense}\0{pos}"
