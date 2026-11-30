"""Host-neutral proposal DTOs accepted by deterministic Concept authoring operations."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .inventory_models import PartOfSpeech, SkillType


class ConceptProposalContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_set: str | None = None
    course: str | None = None
    task_outcome: str | None = None
    sentence: str | None = None
    source_context: str | None = None
    author_intent: str | None = None
    provisional_sense: str | None = None


class ConceptQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    sense: str | None = None
    pos: PartOfSpeech | None = None
    context: ConceptProposalContext = Field(default_factory=ConceptProposalContext)


class ProposedSkillIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    type: SkillType


class ProposedMeaning(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    sense: str = Field(min_length=1)
    pos: PartOfSpeech | None = None


class ProposedLexicalConcept(ProposedMeaning):
    kind: Literal["lexical"]


class ProposedCommunicativeExpressionConcept(ProposedMeaning):
    kind: Literal["communicative_expression"]


class ProposedSkillConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["skill"]
    text: str = Field(min_length=1)
    sense: str | None = None
    pos: PartOfSpeech | None = None
    skill: ProposedSkillIdentity


class ConceptSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    concept: Annotated[ProposedLexicalConcept | ProposedCommunicativeExpressionConcept | ProposedSkillConcept, Field(discriminator="kind")]
    realizes_concept_index: int | None = Field(default=None, ge=0)


class ConceptSuggestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    suggestions: list[ConceptSuggestion] = Field(default_factory=list)
