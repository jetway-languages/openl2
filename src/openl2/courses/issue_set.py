"""Workspace-scoped issue collection with stable IDs and set algebra.

Wraps a list of :class:`ValidationIssue` to support diffing across applies
("which issues were resolved, which were introduced") and ad-hoc grouping
for review planning.

Issue identity is the tuple ``(rule, location, message)``. That is stable
across re-validates as long as no field of the underlying state changes the
message text. This is good enough for v1; refine per-rule if needed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from .check_findings import semantic_issue_key
from .issues import (
    PRIORITY_LABELS,
    Severity,
    ValidationIssue,
    priority_label,
    sort_issues,
    sort_issues_by_priority,
)

IssueID = tuple[str, str, str, str]


def issue_id(issue: ValidationIssue) -> IssueID:
    return semantic_issue_key(issue)


@dataclass(frozen=True)
class IssueSet:
    """Immutable, set-algebra-friendly bag of validation issues.

    Identity is by ``(rule, location, message)``. Construct via the
    constructor or :meth:`from_iterable`. Use the bitwise operators to diff
    against another :class:`IssueSet`.
    """

    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)

    @classmethod
    def from_iterable(cls, items: Iterable[ValidationIssue]) -> "IssueSet":
        seen: dict[IssueID, ValidationIssue] = {}
        for item in items:
            key = issue_id(item)
            if key not in seen:
                seen[key] = item
        return cls(tuple(seen.values()))

    # --- mapping-ish helpers ---

    def __iter__(self) -> Iterator[ValidationIssue]:
        return iter(self.issues)

    def __len__(self) -> int:
        return len(self.issues)

    def __bool__(self) -> bool:
        return bool(self.issues)

    def __contains__(self, item: ValidationIssue | IssueID) -> bool:
        if isinstance(item, ValidationIssue):
            return issue_id(item) in self._ids
        return item in self._ids

    @property
    def _ids(self) -> set[IssueID]:
        return {issue_id(issue) for issue in self.issues}

    @property
    def _by_id(self) -> dict[IssueID, ValidationIssue]:
        return {issue_id(issue): issue for issue in self.issues}

    # --- set algebra ---

    def __sub__(self, other: "IssueSet") -> "IssueSet":
        other_ids = other._ids
        return IssueSet(tuple(i for i in self.issues if issue_id(i) not in other_ids))

    def __and__(self, other: "IssueSet") -> "IssueSet":
        other_ids = other._ids
        return IssueSet(tuple(i for i in self.issues if issue_id(i) in other_ids))

    def __or__(self, other: "IssueSet") -> "IssueSet":
        merged: dict[IssueID, ValidationIssue] = self._by_id
        for issue in other.issues:
            merged.setdefault(issue_id(issue), issue)
        return IssueSet(tuple(merged.values()))

    # --- queries ---

    def filter(
        self,
        *,
        rule: str | Iterable[str] | None = None,
        severity: str | Iterable[str] | None = None,
        location_contains: str | None = None,
        message_contains: str | None = None,
        predicate: Callable[[ValidationIssue], bool] | None = None,
    ) -> "IssueSet":
        rules = {rule} if isinstance(rule, str) else (set(rule) if rule is not None else None)
        severities = {severity} if isinstance(severity, str) else (set(severity) if severity is not None else None)

        def keep(issue: ValidationIssue) -> bool:
            if rules is not None and issue.rule not in rules:
                return False
            if severities is not None and issue.severity not in severities:
                return False
            if location_contains is not None and location_contains not in issue.location:
                return False
            if message_contains is not None and message_contains not in issue.message:
                return False
            if predicate is not None and not predicate(issue):
                return False
            return True

        return IssueSet(tuple(i for i in self.issues if keep(i)))

    def group_by(self, key: str | Callable[[ValidationIssue], Any]) -> dict[Any, "IssueSet"]:
        """Group issues by a field name (``rule``, ``severity``, ``location``)
        or a callable returning the bucket key."""
        if isinstance(key, str):
            attr = key

            def keyfn(issue: ValidationIssue) -> Any:
                return getattr(issue, attr)
        else:
            keyfn = key

        buckets: dict[Any, list[ValidationIssue]] = {}
        for issue in self.issues:
            buckets.setdefault(keyfn(issue), []).append(issue)
        return {k: IssueSet(tuple(v)) for k, v in buckets.items()}

    def by_rule(self) -> dict[str, "IssueSet"]:
        return self.group_by("rule")

    def by_severity(self) -> dict[str, "IssueSet"]:
        return self.group_by("severity")

    def by_location(self) -> dict[str, "IssueSet"]:
        return self.group_by("location")

    def errors(self) -> "IssueSet":
        return self.filter(severity=Severity.ERROR)

    def warnings(self) -> "IssueSet":
        return self.filter(severity=Severity.WARN)

    def infos(self) -> "IssueSet":
        return self.filter(severity=Severity.INFO)

    # --- diff + summary ---

    def diff(self, after: "IssueSet") -> "IssueDelta":
        """Treat ``self`` as the *before* state and ``after`` as the new state.
        Returns the resolved/introduced/unchanged delta."""
        return IssueDelta(
            resolved=self - after,
            introduced=after - self,
            unchanged=self & after,
        )

    def summary(self) -> dict[str, int]:
        counts = Counter(issue.severity for issue in self.issues)
        return {
            "total": len(self.issues),
            Severity.ERROR: counts.get(Severity.ERROR, 0),
            Severity.WARN: counts.get(Severity.WARN, 0),
            Severity.INFO: counts.get(Severity.INFO, 0),
        }

    def rule_counts(self) -> dict[str, int]:
        return dict(Counter(issue.rule for issue in self.issues).most_common())

    def sorted(self) -> list[ValidationIssue]:
        return sort_issues(list(self.issues))

    def sorted_by_priority(self) -> list[ValidationIssue]:
        """Sort by priority class (P0→P3) first, then severity/level/rule."""
        return sort_issues_by_priority(list(self.issues))

    def by_priority(self) -> dict[str, "IssueSet"]:
        """Group issues into P0..P3 buckets. Missing buckets are omitted."""
        return self.group_by(lambda issue: priority_label(issue))

    def priority_counts(self) -> dict[str, int]:
        """Counts of issues per priority label, in P0→P3 order."""
        buckets = self.by_priority()
        return {label: len(buckets[label]) for label in PRIORITY_LABELS if label in buckets}

    def format(self, *, limit: int | None = None) -> str:
        items = self.sorted()
        if limit is not None:
            items = items[:limit]
        return "\n".join(item.format() for item in items)

    def __repr__(self) -> str:  # nice REPL output
        s = self.summary()
        return f"<IssueSet total={s['total']} ERROR={s[Severity.ERROR]} WARN={s[Severity.WARN]} INFO={s[Severity.INFO]}>"


@dataclass(frozen=True)
class IssueDelta:
    resolved: IssueSet
    introduced: IssueSet
    unchanged: IssueSet

    @property
    def net(self) -> int:
        """Positive = made things worse, negative = made things better."""
        return len(self.introduced) - len(self.resolved)

    def __repr__(self) -> str:
        return (
            f"<IssueDelta resolved={len(self.resolved)} "
            f"introduced={len(self.introduced)} unchanged={len(self.unchanged)} "
            f"net={self.net:+d}>"
        )

    def format(self) -> str:
        lines = [repr(self)]
        if self.resolved:
            lines.append("\nResolved:")
            for issue in self.resolved.sorted():
                lines.append(f"  - {issue.format()}")
        if self.introduced:
            lines.append("\nIntroduced:")
            for issue in self.introduced.sorted():
                lines.append(f"  + {issue.format()}")
        return "\n".join(lines)
