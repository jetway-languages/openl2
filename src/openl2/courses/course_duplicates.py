"""Cross-level inventory consistency."""

from __future__ import annotations

from .context import LevelContext
from .issues import ValidationIssue


def validate_level_duplicates_across_course(
    contexts: tuple[LevelContext, ...],
) -> list[ValidationIssue]:
    del contexts
    return []
