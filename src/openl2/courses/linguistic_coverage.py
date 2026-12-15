"""Optional linguistic evidence coverage, independent of validation and review."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .issues import Severity, ValidationIssue

UNCHECKED_RULE = "task-derivation-unchecked"
COVERAGE_GROUP_ID = "validation|INFO|task-derivation-unchecked|task"
PACK_UNCHECKED_RULE = "vocab-pack-derivation-unchecked"
PACK_COVERAGE_GROUP_ID = f"validation|INFO|{PACK_UNCHECKED_RULE}|vocab_pack"


CoverageReason = Literal["analysis_unavailable", "pos_unchecked", "feature_unchecked", "word_form_unchecked", "other"]


class CoverageGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: CoverageReason
    text_count: int = Field(validation_alias=AliasChoices("text_count", "material_count"))

    @property
    def material_count(self) -> int:
        return self.text_count



class LinguisticCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unchecked_text_count: int = Field(default=0, validation_alias=AliasChoices("unchecked_text_count", "unchecked_material_count"))

    @property
    def unchecked_material_count(self) -> int:
        return self.unchecked_text_count

    affected_task_count: int = 0
    affected_pack_count: int = 0
    groups: list[CoverageGroup] = Field(default_factory=list)
    detail_group_id: str = COVERAGE_GROUP_ID
    pack_detail_group_id: str = PACK_COVERAGE_GROUP_ID


def is_coverage_notice(issue: ValidationIssue) -> bool:
    return issue.rule in {UNCHECKED_RULE, PACK_UNCHECKED_RULE} and issue.severity == Severity.INFO



def split_linguistic_coverage(issues: Iterable[ValidationIssue]) -> tuple[list[ValidationIssue], LinguisticCoverage]:
    """Count affected material fields, not reasons, and preserve real findings.

    One field can occur in multiple groups. Full addresses and exact reasons
    remain available through the existing validation-group inspector.
    """
    actionable: list[ValidationIssue] = []
    materials: set[str] = set()
    tasks: set[tuple[str, str]] = set()
    packs: set[tuple[str, str]] = set()
    groups: dict[CoverageReason, set[str]] = {}
    for index, issue in enumerate(issues):
        if not is_coverage_notice(issue):
            actionable.append(issue)
            continue
        details = issue.details or {}
        material = str(details.get("material_key") or f"legacy-{index}")
        materials.add(material)
        if issue.rule == PACK_UNCHECKED_RULE:
            packs.add((issue.level, str(details.get("pack_id") or issue.location)))
        else:
            tasks.add((issue.level, str(details.get("task_id") or issue.location)))
        checks = details.get("unchecked_checks") or [{"code": "other"}]
        for check in checks:
            code = check.get("code", "other")
            groups.setdefault(code if code in {"analysis_unavailable", "pos_unchecked", "feature_unchecked", "word_form_unchecked"} else "other", set()).add(material)
    return actionable, LinguisticCoverage(
        unchecked_material_count=len(materials),
        affected_task_count=len(tasks),
        affected_pack_count=len(packs),
        groups=[CoverageGroup(reason=reason, material_count=len(items)) for reason, items in sorted(groups.items())],
    )
