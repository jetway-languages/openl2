"""Read-only provider inspection shared by MCP, CLI and viewer."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from .check_findings import UncheckedCheck
from .compatibility import check_derived_count, merge_aliases
from .construction_providers import ProviderGraph
from .inventory_models import ConceptSetSelection, StructuralTemplateInput


class ProviderConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: str


class ProviderOption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str
    restrictions: list[ProviderConstraint] = Field(default_factory=list)
    requirements: list[ProviderConstraint] = Field(default_factory=list)
    unchecked: list[str] = Field(default_factory=list)
    unchecked_checks: list[UncheckedCheck] = Field(default_factory=list)


class ProviderInspection(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def accept_canonical_projection(cls, value):
        value = merge_aliases(value, {"defined_concept_refs": "owned_concept_refs"})
        if isinstance(value, dict):
            check_derived_count(value, "returned_option_count", len(value.get("options", ())))
        return value

    model_config = ConfigDict(extra="forbid")
    key: str
    name: str
    owned_concept_refs: list[str]
    references: list[str]
    selections: list[ConceptSetSelection]
    templates: list[StructuralTemplateInput]
    prerequisites: list[str]
    resolved_option_count: int
    options: list[ProviderOption]
    offset: int = 0
    next_offset: int | None = None

    @computed_field
    @property
    def defined_concept_refs(self) -> list[str]:
        return self.owned_concept_refs

    @computed_field
    @property
    def returned_option_count(self) -> int:
        return len(self.options)


def inspect_provider(inventory, name: str, *, level=None, offset=0, limit=None, graph=None) -> ProviderInspection:
    graph = graph or ProviderGraph(inventory, level)
    key = graph.group_key(name, level)
    group = graph.groups[key]
    candidates = graph.candidates(key)
    page = candidates[offset:] if limit is None else candidates[offset : offset + limit]
    return ProviderInspection(
        key=key,
        name=group.name,
        owned_concept_refs=["concept:" + ref for ref in group.concepts],
        references=list(group.references),
        selections=list(group.concept_sets),
        templates=list(group.templates),
        prerequisites=list(group.prerequisites),
        resolved_option_count=len(candidates),
        offset=offset,
        next_offset=offset + limit if limit is not None and offset + limit < len(candidates) else None,
        options=[
            ProviderOption(
                ref=c.ref,
                restrictions=[ProviderConstraint(name=name, value=value) for name, value in c.restrictions],
                requirements=[ProviderConstraint(name=name, value=value) for name, value in c.requirements],
                unchecked=[check.message for check in c.unchecked],
                unchecked_checks=list(c.unchecked),
            )
            for c in page
        ],
    )
