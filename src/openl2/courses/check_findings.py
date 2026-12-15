"""Shared, actionable check records for the CLI, MCP, and viewer.

Codes and subjects carry meaning. Display wording never chooses a category,
associates a finding with content, or grants a review approval.
"""
from __future__ import annotations

import json
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .analysis_store import TextLocation
from .linguistic_coverage import PACK_UNCHECKED_RULE, UNCHECKED_RULE


class UncheckedCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    code: Literal["analysis_unavailable", "pos_unchecked", "feature_unchecked", "word_form_unchecked", "other"]
    message: str
    concept_ref: str | None = None
    provider: str | None = None
    feature: str | None = None


class FindingSubject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: str = ""
    task_id: str | None = None
    lesson_type: str | None = None
    lesson_name: str = ""
    exercise_id: str | None = None
    concept_refs: list[str] = Field(default_factory=list)
    text_location: TextLocation | None = None
    source: str = ""


class FindingAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["open_text", "open_task", "inspect_concept", "inspect_details"]
    label: str
    concept_ref: str | None = None


class CheckFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    code: str
    severity: Literal["ERROR", "WARN", "INFO"]
    category: Literal["authoring", "planning", "export", "review", "coverage"]
    title: str
    explanation: str
    subject: FindingSubject
    breadcrumbs: list[str] = Field(default_factory=list)
    excerpt: str | None = None
    expected: str | None = None
    observed: str | None = None
    evidence: dict[str, str] = Field(default_factory=dict)
    cause_ids: list[str] = Field(default_factory=list, description="Only populated for demonstrated causal dependencies.")
    actions: list[FindingAction] = Field(default_factory=list)
    stale: bool = False


_TITLES = {
    "task-derivation-focus-missing": "Could not verify the exercise target",
    "task-derivation-required_construction_missing": "Could not verify a required Concept",
    "task-derivation-unprepared_concept": "A Concept is used before it is introduced",
    "task-derivation-untaught_prerequisite": "A prerequisite has not been introduced",
    "task-derivation-provider_mismatch": "A filler is not allowed by its slot",
    "task-derivation-lexical_span_mismatch": "Text does not match the annotated Concept",
    "task-derivation-template_binding": "The text does not fit this template",
    "task-derivation-uncovered_text": "Part of the text has no annotation",
    "task-derivation-feature_mismatch": "A grammatical feature conflicts with the template",
    "task-derivation-blocked": "Composition checks could not run",
    UNCHECKED_RULE: "Some automatic language checks were unavailable",
    PACK_UNCHECKED_RULE: "Some pack language checks were unavailable",
    "course.inventory_target_missing": "Concept has not been scheduled for teaching",
    "course-construction-transport-unsupported": "Jetway export does not support this course format",
    "task-text-unannotated-span": "Some text has no Concept annotation",
    "task-pattern-slot-unannotated": "A template slot needs an annotated filler",
    "task-concept-load": "Review the number of new learning targets",
}


def finding_category(code: str, details: dict) -> str:
    if code == "course.inventory_target_missing":
        return "planning"
    if code == "course-construction-transport-unsupported":
        return "export"
    if code in {UNCHECKED_RULE, PACK_UNCHECKED_RULE}:
        return "coverage"
    if details.get("check_id") or details.get("finding_id") or details.get("authority") == "audit":
        return "review"
    return "authoring"


def semantic_issue_key(issue) -> tuple[str, str, str, str]:
    """Known subjects use typed evidence; legacy diagnostics retain a safe fallback.

    This is a display/deduplication identity, never a persisted audit check ID.
    """
    details = issue.details or {}
    subject = {key: details[key] for key in (
        "task_id", "lesson_type", "lesson_name", "exercise_id", "address", "material_key",
        "concept_refs", "concept_ref", "provider", "feature", "expected", "actual", "finding_id",
        "field", "turn_index", "cue_id", "block_id", "source_key",
        "exercise_index", "scenario_index", "role", "exercise_type", "material_kind", "start", "end", "occurrence",
    ) if details.get(key) is not None}
    location = issue.location
    owner = subject.get("task_id") or details.get("pack_id")
    if owner:
        location = str(owner) + ("#" + issue.location.partition("#")[2] if "#" in issue.location else "")
    # Do not collapse multiple unknown failures in one old record.
    if issue.rule not in {"course.inventory_target_missing", "course-construction-transport-unsupported"} and not any(key in subject for key in ("finding_id", "occurrence")) and not (subject.get("start") is not None and subject.get("end") is not None) and not subject.get("concept_refs") and not subject.get("concept_ref"):
        subject["legacy_discriminator"] = issue.message.removesuffix(" (stale)")
    return (issue.level, issue.rule, location, json.dumps(subject, sort_keys=True, ensure_ascii=False))


def describe_finding(issue, *, concept_labels: dict[str, str] | None = None,
                     task_title: str = "", lesson_title: str = "", excerpt: str | None = None) -> CheckFinding:
    details = dict(issue.details or {})
    labels = {**(details.get("concept_labels") or {}), **(concept_labels or {})}
    task_title = task_title or details.get("task_outcome") or ""
    lesson_title = lesson_title or details.get("lesson_title") or ""
    excerpt = excerpt or details.get("text_preview")
    refs = list(details.get("concept_refs") or [])
    if details.get("concept_ref") and details["concept_ref"] not in refs:
        refs.append(details["concept_ref"])
    if issue.location.startswith("concept:") and issue.location not in refs:
        refs.append(issue.location)
    names = [labels.get(ref, ref) for ref in refs]
    try:
        address = TextLocation.model_validate(details["address"]) if details.get("address") else None
    except ValidationError:
        address = None  # Older diagnostics may contain only a partial lesson address.
    subject = FindingSubject(level=issue.level, task_id=details.get("task_id"),
        lesson_type=details.get("lesson_type"), lesson_name=details.get("lesson_name") or "",
        exercise_id=details.get("exercise_id"), concept_refs=refs, text_location=address, source=issue.location)
    title = _TITLES.get(issue.rule, issue.rule.replace("-", " ").replace("_", " ").replace(".", " › ").capitalize())
    if names:
        title += ": " + ", ".join(names)
    explanation = issue.message.removesuffix(" (stale)").replace("BackgroundJob", "Task")
    if issue.rule in {"task-derivation-focus-missing", "task-derivation-required_construction_missing"}:
        explanation = "Validation did not establish this Concept as satisfying the exercise target. Inspect the annotation and other composition checks; an annotation may already be present."
    elif issue.rule == "course-construction-transport-unsupported":
        explanation = "OpenL2 can inspect and author this course. Export to Jetway is blocked until its transport preserves allowed fillers and composition templates."
    elif issue.rule == "course.inventory_target_missing":
        explanation = "This inventory Concept is not a learning target in any lesson. Schedule it when appropriate; no acknowledgement is required."
    for ref in sorted(refs, key=len, reverse=True):
        if ref in labels:
            explanation = explanation.replace(ref, '“' + labels[ref] + '”')
    breadcrumbs = [item for item in (issue.level.upper(), task_title or subject.task_id or details.get("pack_id"),
        lesson_title or subject.lesson_name or subject.lesson_type, subject.exercise_id) if item]
    actions = []
    if address or subject.exercise_id:
        actions.append(FindingAction(kind="open_text", label="Open example"))
    elif subject.task_id:
        actions.append(FindingAction(kind="open_task", label="Open task"))
    actions.extend(FindingAction(kind="inspect_concept", label="Inspect " + labels.get(ref, ref), concept_ref=ref) for ref in refs)
    actions.append(FindingAction(kind="inspect_details", label="Validation details"))
    identity = sha256(json.dumps(semantic_issue_key(issue), ensure_ascii=False).encode()).hexdigest()[:20]
    return CheckFinding(id="finding:" + identity, code=issue.rule, severity=issue.severity,
        category=finding_category(issue.rule, details), title=title, explanation=explanation,
        subject=subject, breadcrumbs=breadcrumbs, excerpt=excerpt,
        expected=details.get("expected_description") or (str(details["expected"]) if isinstance(details.get("expected"), (str, int, float)) else None),
        observed=details.get("observed_description") or (str(details["actual"]) if isinstance(details.get("actual"), (str, int, float)) else None),
        evidence={key: json.dumps(value, ensure_ascii=False) for key, value in details.items()}, actions=actions, stale=bool(details.get("stale")))
