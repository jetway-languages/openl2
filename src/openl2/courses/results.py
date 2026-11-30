from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RegroupApplyResult:
    remaining_inbox_count: int
    remaining_staging_skills: tuple[str, ...]


@dataclass(frozen=True)
class RegroupLevelInboxResult:
    level_dir: Path
    proposal_path: Path
    applied: bool
    generated: bool
    decision_count: int
    inbox_count: int
    summary: Counter[str]
    fallback_count: int
    remaining_inbox_count: int = 0
    remaining_staging_skills: tuple[str, ...] = field(default_factory=tuple)
