from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


LEVEL_OUTCOME_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class LevelOutcome(BaseModel):
    """One stable, framework-neutral capability promised by a level."""

    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str
    evidence_any: list[Literal["listening", "reading", "writing", "speaking", "interaction", "read_to_write"]] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="Alternative ways to demonstrate this outcome. Check the learner action in each mapped task.",
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        value = value.strip()
        if not LEVEL_OUTCOME_ID_PATTERN.fullmatch(value):
            raise ValueError("id must use lowercase kebab-case")
        return value

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("statement must be non-empty")
        return value


class LevelExitCriteria(BaseModel):
    """Typed common criteria with framework-specific extensions preserved."""

    model_config = ConfigDict(extra="allow")

    outcomes: list[LevelOutcome] = Field(default_factory=list)

    @model_validator(mode="after")
    def _outcome_ids_must_be_unique(self) -> "LevelExitCriteria":
        ids = [outcome.id for outcome in self.outcomes]
        duplicates = sorted({outcome_id for outcome_id in ids if ids.count(outcome_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate Level Outcome id(s): {', '.join(duplicates)}")
        return self


class LevelCriteriaPatch(LevelExitCriteria):
    """Explicitly supplied common criteria fields; omitted fields are preserved."""

    model_config = ConfigDict(extra="forbid")

    title: str = ""
    summary: str = ""
    can_do: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    boundaries: list[str] = Field(default_factory=list)
    register_: list[str] = Field(default_factory=list, alias="register")
    success_signals: list[str] = Field(default_factory=list)


def level_exit_criteria_payload(criteria: LevelExitCriteria) -> dict[str, Any]:
    """Preserve framework fields while emitting compact typed Outcomes."""

    return criteria.model_dump(mode="python", exclude_unset=True, exclude_none=True)
