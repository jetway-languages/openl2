"""Canonical rulebook for authored course quality."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


RuleObject = Literal[
    "concept",
    "skill",
    "concept_set",
    "skill_cluster",
    "task",
    "task_sequence",
    "lesson",
    "exercise",
    "task_material",
    "vocab_pack",
    "course",
]
RULE_OBJECTS = {
    "concept",
    "skill",
    "concept_set",
    "skill_cluster",
    "task",
    "task_sequence",
    "lesson",
    "exercise",
    "task_material",
    "vocab_pack",
    "course",
}
RuleScope = Literal[
    "concept",
    "skill",
    "concept_set",
    "skill_cluster",
    "task",
    "vocab_pack",
    "level",
    "course",
]


class RuleFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    warn_when: str | None = Field(default=None, min_length=1)
    error_when: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_threshold(self) -> "RuleFinding":
        if self.warn_when is None and self.error_when is None:
            raise ValueError("a course rule must define a warning or error finding threshold")
        return self


class CourseRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    scope: RuleScope | None = None
    exercise_types: list[Literal["presentation", "utterance"]] | None = None
    lesson_types: list[Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"]] | None = None
    applies_when: str | None = Field(default=None, min_length=1)
    requirement: str = Field(min_length=1)
    finding: RuleFinding


class CourseRuleFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object: RuleObject
    rules: list[CourseRule] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_ids(self) -> "CourseRuleFile":
        rule_ids = [rule.id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError(f"course rule ids must be unique within {self.object!r}")
        return self


class EvaluationProtocol(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instructions: list[str] = Field(min_length=1)


class CourseRulebookManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: Literal["draft", "active", "retired"]
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    language_rules: str = Field(min_length=1)
    evaluation: EvaluationProtocol
    rule_files: list[str] = Field(min_length=1)


class CourseRulebook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    status: Literal["draft", "active", "retired"]
    title: str
    description: str
    language_rules: str
    evaluation: EvaluationProtocol
    rules: list[CourseRule]
    rule_objects: dict[str, RuleObject]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "CourseRulebook":
        rule_ids = [rule.id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("course rule ids must be unique")
        if set(rule_ids) != set(self.rule_objects):
            raise ValueError("every course rule must have exactly one object")
        return self

    def rule(self, rule_id: str) -> CourseRule:
        try:
            return next(rule for rule in self.rules if rule.id == rule_id)
        except StopIteration as exc:
            raise KeyError(f"Unknown course rule {rule_id!r}") from exc

    def rules_for_object(self, object_type: RuleObject) -> tuple[CourseRule, ...]:
        return tuple(rule for rule in self.rules if self.rule_objects[rule.id] == object_type)

    def rules_for_scope(self, scope: RuleScope) -> tuple[CourseRule, ...]:
        return tuple(rule for rule in self.rules if self.scope_for_rule(rule.id) == scope)

    def object_for_rule(self, rule_id: str) -> RuleObject:
        try:
            return self.rule_objects[rule_id]
        except KeyError as exc:
            raise KeyError(f"Unknown course rule {rule_id!r}") from exc

    def scope_for_rule(self, rule_id: str) -> RuleScope:
        rule = self.rule(rule_id)
        if rule.scope is not None:
            return rule.scope
        obj = self.object_for_rule(rule_id)
        if obj in {"task", "task_material", "lesson", "exercise"}:
            return "task"
        if obj == "task_sequence":
            return "level"
        return obj


def _load_yaml(resource) -> dict:  # noqa: ANN001
    return yaml.safe_load(resource.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_course_rulebook() -> CourseRulebook:
    root = files("openl2.courses.course_rulebook")
    manifest = CourseRulebookManifest.model_validate(_load_yaml(root.joinpath("manifest.yaml")))
    rules: list[CourseRule] = []
    rule_objects: dict[str, RuleObject] = {}
    for filename in manifest.rule_files:
        rule_file = CourseRuleFile.model_validate(_load_yaml(root.joinpath(filename)))
        rules.extend(rule_file.rules)
        rule_objects.update({rule.id: rule_file.object for rule in rule_file.rules})
    return CourseRulebook(
        version=manifest.version,
        status=manifest.status,
        title=manifest.title,
        description=manifest.description,
        language_rules=manifest.language_rules,
        evaluation=manifest.evaluation,
        rules=rules,
        rule_objects=rule_objects,
    )


__all__ = [
    "CourseRule",
    "CourseRulebook",
    "RULE_OBJECTS",
    "RuleObject",
    "RuleScope",
    "load_course_rulebook",
]
