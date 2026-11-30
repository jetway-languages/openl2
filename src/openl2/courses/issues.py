from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from .operations import Operation


class Severity:
    ERROR = "ERROR"
    WARN = "WARN"
    INFO = "INFO"


TASK_ISSUE_DETAIL_KEYS = ("task_id", "first_task", "second_task", "owner_task", "expected", "actual")


def issue_details_match_task(details: dict[str, Any], task_ids: Iterable[str]) -> bool:
    folded = {task_id.strip().casefold() for task_id in task_ids if task_id.strip()}
    for key in TASK_ISSUE_DETAIL_KEYS:
        value = details.get(key)
        if isinstance(value, str) and value.strip().casefold() in folded:
            return True
    return False


@dataclass(frozen=True)
class Recommendation:
    kind: str
    description: str
    args: dict[str, Any] = field(default_factory=dict)
    ops: tuple["Operation", ...] = field(default_factory=tuple)

    @property
    def supported(self) -> bool:
        return bool(self.ops)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    rule: str
    location: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    recommendations: tuple[Recommendation, ...] = field(default_factory=tuple)
    # The level slug this issue lives in (e.g. "a1", "a2"). Empty for
    # course-wide issues that don't belong to any single level.
    level: str = ""

    def format(self) -> str:
        prefix = f"[{self.severity:5}]"
        if self.level:
            prefix += f" {{{self.level}}}"
        return f"{prefix} ({self.rule}) {self.location}: {self.message}"

    def format_recommendations(self) -> list[str]:
        return [f"  -> {recommendation.description}" for recommendation in self.recommendations]

    def __str__(self) -> str:
        return self.format()


def sort_issues(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    severity_order = {Severity.ERROR: 0, Severity.WARN: 1, Severity.INFO: 2}
    return sorted(
        issues,
        key=lambda issue: (
            severity_order.get(issue.severity, 99),
            issue.level,
            issue.rule,
            issue.location.casefold(),
            issue.message.casefold(),
        ),
    )


# ── Review priority classes ─────────────────────────────────────────
#
# Issues fall into four priority buckets. Review ERROR-grade blockers first:
# P0 before P1, P1 before P2, etc. P3 issues can't be fixed from a
# single-level focus and are filtered out by default at focus scope.

PRIORITY_LABELS = ("P0", "P1", "P2", "P3")

# P0 — right tasks exist + every required concept is reachable
# P1 — skill / task quality (structure, naming, types, outcome wording)
# P2 — concept-level fit and local nits
# P3 — cross-level coherence (whole-course arc)


def priority_for_issue(issue: ValidationIssue) -> int:
    """Return 0-3, lowest = highest priority. See PRIORITY_LABELS."""
    rule = issue.rule
    # P3 — cross-level / whole-course arc concerns
    if rule in {
        "course.progression",
        "course.communicative_priority",
        "course.task_duplication",
        "course.task_placement",
        "course.concept_load",
    }:
        return 3

    # P0 — reachability + task inventory correctness
    if rule == "skill-reachability":
        return 0
    if rule == "course.tasks.duplication":
        return 0

    # P1 — skill / task quality
    if rule.startswith("skill.") or rule.startswith("course.skills."):
        return 1
    if rule.startswith("course.task"):
        return 1
    if rule in ("slot-resolution", "task-concept-load"):
        return 1

    # P2 — local deterministic nits
    if rule in (
        "no-comma-list",
        "duplicate",
        "inlined-vocabulary",
        "concept-count",
    ):
        return 2

    # Anything unmatched defaults to P1 so it surfaces above local nits
    # but below reachability.
    return 1


def priority_label(issue: ValidationIssue) -> str:
    return PRIORITY_LABELS[priority_for_issue(issue)]


def sort_issues_by_priority(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    """Sort by review priority first, then by severity / level / rule."""
    severity_order = {Severity.ERROR: 0, Severity.WARN: 1, Severity.INFO: 2}
    return sorted(
        issues,
        key=lambda issue: (
            priority_for_issue(issue),
            severity_order.get(issue.severity, 99),
            issue.level,
            issue.rule,
            issue.location.casefold(),
            issue.message.casefold(),
        ),
    )
