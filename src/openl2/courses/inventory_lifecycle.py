from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .inventory_models import TargetCourseInventory, normalize_identity_part, normalize_sense


IssueAuthority = Literal["mutation_validation", "publication_readiness", "semantic_audit"]
IssueSeverity = Literal["error", "warn", "info"]


class InventoryLifecycleIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    authority: IssueAuthority
    severity: IssueSeverity
    path: str
    message: str


class InventoryValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    inventory: TargetCourseInventory | None = None
    issues: list[InventoryLifecycleIssue] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.inventory is not None and not any(issue.severity == "error" for issue in self.issues)


class CourseTargetCoverage(BaseModel):
    """Compiled course targeting facts used only for publication readiness."""

    model_config = ConfigDict(extra="forbid")

    inventory_refs: set[str] = Field(default_factory=set)
    task_targets: set[str] = Field(default_factory=set)
    lesson_targets: set[str] = Field(default_factory=set)
    primary_payload_targets: set[str] = Field(default_factory=set)


def _issue(code: str, path: str, message: str) -> InventoryLifecycleIssue:
    return InventoryLifecycleIssue(
        code=code,
        authority="mutation_validation",
        severity="error",
        path=path,
        message=message,
    )


def _concept_rows(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for index, concept in enumerate(payload.get("concepts") or []):
        if isinstance(concept, dict):
            rows.append((f"concepts[{index}]", concept))
    for skill_index, skill in enumerate(payload.get("skills") or []):
        if not isinstance(skill, dict):
            continue
        for concept_index, concept in enumerate(skill.get("concepts") or []):
            if isinstance(concept, dict):
                rows.append((f"skills[{skill_index}].concepts[{concept_index}]", concept))
    return rows


def _raw_identity_issues(payload: dict[str, Any]) -> list[InventoryLifecycleIssue]:
    issues: list[InventoryLifecycleIssue] = []
    lexical_rows = [row for row in payload.get("concepts") or [] if isinstance(row, dict)]
    language = str(payload.get("language") or "")
    lexical_identities: dict[tuple[str, str, str, str, str], list[int]] = defaultdict(list)

    for index, concept in enumerate(lexical_rows):
        path = f"concepts[{index}]"
        if concept.get("kind") not in {"lexical", "communicative_expression"}:
            continue
        sense = concept.get("sense")
        if not isinstance(sense, str) or not sense.strip():
            issues.append(
                _issue(
                    f"concept.{concept['kind']}_sense_required",
                    f"{path}.sense",
                    "Meaning Concept requires a non-empty canonical sense in the Concept language",
                )
            )
        text = concept.get("text")
        if isinstance(text, str) and isinstance(sense, str) and text.strip() and sense.strip():
            identity = (
                concept["kind"],
                normalize_identity_part(language),
                normalize_identity_part(text),
                normalize_identity_part(normalize_sense(sense)),
                normalize_identity_part(str(concept.get("pos") or "")),
            )
            lexical_identities[identity].append(index)

    for indexes in lexical_identities.values():
        if len(indexes) > 1:
            issues.append(
                _issue(
                    "concept.identity_duplicate",
                    f"concepts[{indexes[1]}]",
                    f"Lexical Concept duplicates concepts[{indexes[0]}] after identity normalization",
                )
            )

    for skill_index, skill in enumerate(payload.get("skills") or []):
        if not isinstance(skill, dict):
            continue
        variants: dict[tuple[str, str], list[tuple[int, str | None]]] = defaultdict(list)
        for concept_index, concept in enumerate(skill.get("concepts") or []):
            if not isinstance(concept, dict):
                continue
            text = concept.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            sense = concept.get("sense")
            variants[(normalize_identity_part(text), normalize_identity_part(str(concept.get("pos") or "")))].append(
                (concept_index, sense if isinstance(sense, str) and sense.strip() else None)
            )
            realizes = concept.get("realizes_concept")
            if realizes is not None:
                lexical_keys = {str(row.get("key") or "").casefold() for row in lexical_rows if row.get("kind") == "lexical"}
                if not isinstance(realizes, str) or realizes.casefold() not in lexical_keys:
                    issues.append(
                        _issue(
                            "concept.realization_invalid",
                            f"skills[{skill_index}].concepts[{concept_index}].realizes_concept",
                            "Skill Concept realization must target a Lexical Concept in this language inventory",
                        )
                    )
        for members in variants.values():
            if len(members) < 2:
                continue
            missing = [index for index, sense in members if sense is None]
            if missing:
                issues.append(
                    _issue(
                        "concept.skill_variant_sense_required",
                        f"skills[{skill_index}].concepts[{missing[0]}].sense",
                        "Same-Skill, same-Phrase, same-POS variants require distinct non-empty senses",
                    )
                )
            normalized_senses = [normalize_identity_part(normalize_sense(sense)) for _, sense in members if sense is not None]
            if len(normalized_senses) != len(set(normalized_senses)):
                issues.append(
                    _issue(
                        "concept.skill_variant_sense_duplicate",
                        f"skills[{skill_index}].concepts",
                        "Same-Skill, same-Phrase, same-POS variants contain duplicate normalized senses",
                    )
                )

    for path, concept in _concept_rows(payload):
        if "feature" in concept:
            issues.append(
                _issue(
                    "concept.legacy_feature_forbidden",
                    f"{path}.feature",
                    "The removed feature field cannot be persisted in course source",
                )
            )
        text = concept.get("text")
        if isinstance(text, str) and any(character in text for character in "()[]"):
            issues.append(
                _issue(
                    "concept.phrase_delimiter_forbidden",
                    f"{path}.text",
                    "Concept Phrase cannot contain parentheses or square brackets",
                )
            )
    return issues


def validate_inventory_payload(payload: dict[str, Any]) -> InventoryValidationResult:
    """Run target mutation validation without invoking readiness or audit."""

    issues = _raw_identity_issues(payload)
    inventory = None
    try:
        inventory = TargetCourseInventory.model_validate(payload)
    except ValidationError as exc:
        stable_paths = {issue.path for issue in issues}
        for error in exc.errors(include_url=False):
            path = ".".join(str(part) for part in error["loc"])
            if any(path.startswith(stable_path.replace("[", ".").replace("]", "")) for stable_path in stable_paths):
                continue
            issues.append(
                _issue(
                    "inventory.schema_invalid",
                    path or "inventory",
                    str(error["msg"]),
                )
            )
    deduplicated = {(issue.code, issue.path): issue for issue in issues}
    ordered = sorted(deduplicated.values(), key=lambda issue: (issue.code, issue.path))
    if ordered:
        inventory = None
    return InventoryValidationResult(inventory=inventory, issues=ordered)


def check_publication_readiness(coverage: CourseTargetCoverage) -> list[InventoryLifecycleIssue]:
    """Evaluate complete-course gaps that are valid while editing a draft."""

    issues: list[InventoryLifecycleIssue] = []
    for ref in sorted(coverage.inventory_refs - coverage.task_targets):
        issues.append(
            InventoryLifecycleIssue(
                code="course.inventory_target_missing",
                authority="publication_readiness",
                severity="warn",
                path=ref,
                message="Inventory Concept is not targeted by a task",
            )
        )
    for ref in sorted(coverage.task_targets - coverage.lesson_targets):
        issues.append(
            InventoryLifecycleIssue(
                code="course.lesson_target_required",
                authority="publication_readiness",
                severity="error",
                path=ref,
                message="Task target has no lesson target",
            )
        )
    return issues


def validate_target_associations(coverage: CourseTargetCoverage) -> list[InventoryLifecycleIssue]:
    """Reject invalid references immediately, even while a course is a draft."""

    issues: list[InventoryLifecycleIssue] = []
    for ref in sorted(coverage.lesson_targets - coverage.task_targets):
        issues.append(
            _issue(
                "course.lesson_target_not_in_task",
                ref,
                "Lesson target is not a target of its containing task",
            )
        )
    for ref in sorted(coverage.primary_payload_targets - coverage.lesson_targets):
        issues.append(
            _issue(
                "course.payload_target_not_in_lesson",
                ref,
                "Primary payload target is not a target of its containing lesson",
            )
        )
    for ref in sorted((coverage.task_targets | coverage.lesson_targets) - coverage.inventory_refs):
        issues.append(
            _issue(
                "course.target_outside_inventory",
                ref,
                "Course target references a Concept outside the revision inventory",
            )
        )
    return issues
