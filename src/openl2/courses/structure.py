from __future__ import annotations

from .context import LevelContext
from .issues import ValidationIssue


def validate_structure(context: LevelContext) -> list[ValidationIssue]:
    """Return checks not already guaranteed by target-model parsing.

    Loading ``LevelContext`` compiles concepts.yaml and rejects invalid Concept,
    Concept Set, Skill, dependency, and realization graphs. Task/reference
    structure is validated separately by ``validate_task_files``.
    """

    del context
    return []
