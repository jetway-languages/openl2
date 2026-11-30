from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


class IncorrectConceptExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: str
    output: str | None = None
    reason: str


class ConceptAuthoringExamples(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correct: list[str] = Field(default_factory=list)
    incorrect: list[IncorrectConceptExample] = Field(default_factory=list)


class ConceptAuthoringRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    applies_to: list[str] = Field(min_length=1)
    instruction: str
    examples: ConceptAuthoringExamples | None = None


class ConceptAuthoringRuleSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    language: str
    language_name: str
    rules: list[ConceptAuthoringRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_rule_ids(self) -> "ConceptAuthoringRuleSource":
        rule_ids = [rule.id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("concept authoring rule ids must be unique within one source")
        return self


class ResolvedConceptAuthoringRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    language: str
    language_name: str
    sources: list[str]
    rules: list[ConceptAuthoringRule] = Field(min_length=1)


def _load_source(path: Path) -> ConceptAuthoringRuleSource:
    return ConceptAuthoringRuleSource.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_concept_authoring_rules(
    language: str,
    *,
    root: Path,
    language_name: str | None = None,
) -> ResolvedConceptAuthoringRules:
    """Merge common Concept authoring rules with target-language overrides."""

    common = _load_source(root / "common.yaml")
    localized_path = root / f"{language}.yaml"
    if not localized_path.exists() and "-" in language:
        localized_path = root / f"{language.split('-', 1)[0]}.yaml"
    localized = _load_source(localized_path) if localized_path.exists() else None

    ordered_ids: list[str] = []
    rules_by_id: dict[str, ConceptAuthoringRule] = {}
    for source in (common, localized):
        if source is None:
            continue
        for rule in source.rules:
            if rule.id not in rules_by_id:
                ordered_ids.append(rule.id)
            rules_by_id[rule.id] = rule

    sources = [common.language]
    if localized is not None:
        sources.append(localized.language)
    return ResolvedConceptAuthoringRules(
        version=max(common.version, localized.version if localized is not None else common.version),
        language=language,
        language_name=language_name or (localized.language_name if localized is not None else language),
        sources=sources,
        rules=[rules_by_id[rule_id] for rule_id in ordered_ids],
    )
