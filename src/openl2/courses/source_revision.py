"""Read-only source fingerprints covering inventory, text, analysis, and reviews."""
from __future__ import annotations

from pathlib import Path

from .compiler_cache import compiler_revision, fingerprint


def course_source_revision(root: Path, *, scope: Path | None = None, exclude=()) -> str:
    root = root.resolve()
    excluded = [Path(path).resolve() for path in exclude]
    paths = [path for path in root.rglob('*') if path.is_file() and path.suffix in {'.yaml', '.yml', '.json', '.jsonl', '.md', '.csv'}
             and not any(part in {'.openl2', '.git', '__pycache__'} for part in path.relative_to(root).parts)
             and not any(path.resolve().is_relative_to(parent) for parent in excluded)]
    paths.extend(parent / 'course.yaml' for parent in root.parents if (parent / 'course.yaml').is_file())
    return fingerprint([compiler_revision(), str((scope or root).resolve()),
        [(str(path.relative_to(root)) if path.is_relative_to(root) else str(path), path.read_text(encoding='utf-8'))
         for path in sorted(set(paths))]])


def ensure_source_revision(root: Path, revision: str, *, scope: Path | None = None) -> None:
    if course_source_revision(root, scope=scope) != revision:
        raise ValueError("Course source, language analysis, or review changed during inspection; refresh and retry")
