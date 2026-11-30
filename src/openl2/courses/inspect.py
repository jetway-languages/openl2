"""JSON-friendly summaries for the MCP course-design surface."""

from __future__ import annotations

from .context import SkillRecord
from .io import concept_display_text


def skill_summary(record: SkillRecord) -> dict[str, object]:
    concepts = record.skill.get("concepts") or []
    return {
        "name": record.skill_name,
        "type": record.skill_type,
        "shard": record.shard_name,
        "concept_count": len(concepts),
        "concepts": [concept_display_text(concept) for concept in concepts],
        "provides": list(record.skill.get("provides") or []),
    }
