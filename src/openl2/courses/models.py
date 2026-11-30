from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Concept(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str
    feature: str | None = None
    pos: str | None = None
    sense: str | None = None
    teaching: str | None = None
    decomposes: dict[str, list[str]] | None = None


class Skill(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    type: str = ""
    pos: str | None = None
    teaching: str | None = None
    concepts: list[str | Concept] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class SkillsDocument(BaseModel):
    model_config = ConfigDict(extra="allow")

    skills: list[Skill] = Field(default_factory=list)


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    task_record: dict[str, Any]
    concept_skills: list[dict[str, Any]]


@dataclass(frozen=True)
class OpenTaskCandidate:
    task_context: TaskContext
    candidate_concepts: list[str]
