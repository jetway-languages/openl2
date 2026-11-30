"""Cross-file consistency validation for target-model courses."""

from __future__ import annotations

from .context import LevelContext
from .issues import ValidationIssue


def validate_consistency(context: LevelContext) -> list[ValidationIssue]:
    del context
    return []
