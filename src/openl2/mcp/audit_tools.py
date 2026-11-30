"""MCP adapters for client-executed semantic course checks."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, cast

from pydantic import Field

from openl2.courses.audit_checks import (
    AuditCheckResult,
    AuditResultRevision,
    check_ids_for_scope,
    check_ids_for_task,
    check_records,
    clear_audit_results as clear_results,
    prepare_audit_checks as prepare_checks,
    submit_audit_results as submit_results,
)
from openl2.courses import audit_changes, task_refactors
from openl2.courses.course_rulebook import RuleScope
from openl2.courses.course_rulebook import load_course_rulebook
from openl2.courses.targets import list_courses, resolve_course
from openl2.mcp.contracts import (
    AuditScopeCounts,
    ClearAuditResultsResponse,
    PrepareAuditChecksResponse,
    SubmitAuditResultsResponse,
)


JSON = dict[str, Any]
_PAGE_DEFAULTS: dict[RuleScope, int] = {
    "concept": 20,
    "skill": 10,
    "concept_set": 20,
    "skill_cluster": 1,
    "exercise": 20,
    "lesson": 10,
    "task": 20,
    "task_material": 5,
    "level": 1,
    "course": 1,
}
_PAGE_MAXIMUMS: dict[RuleScope, int] = {
    "concept": 50,
    "skill": 20,
    "concept_set": 50,
    "skill_cluster": 1,
    "exercise": 50,
    "lesson": 20,
    "task": 50,
    "task_material": 10,
    "level": 1,
    "course": 1,
}


def _context(course_id: str, workspace, requested_level: str) -> JSON:  # noqa: ANN001
    target = getattr(workspace, "resolved_target", None)
    if target is not None:
        normalized = requested_level.strip().lower()
        return {
            "course": target.course,
            "track": target.track,
            "level": normalized if normalized in {"all", "course"} else target.level,
        }
    return {"course": course_id, "track": workspace.language, "level": workspace.focus}


def _levels(workspace, level: str) -> tuple[str, ...] | None:  # noqa: ANN001
    normalized = level.strip().lower()
    if not normalized:
        return (workspace.focus,)
    if normalized in {"all", "course"}:
        return None
    if normalized not in workspace.level_names:
        raise KeyError(f"Unknown course level {level!r}")
    return (normalized,)


def _workspace(course: str, level: str, track: str):  # noqa: ANN201
    normalized = level.strip().lower()
    if normalized not in {"", "all", "course"}:
        return resolve_course(course, normalized, track=track)
    listing = next((item for item in list_courses() if item.id == course), None)
    if listing is None:
        raise KeyError(f"Unknown course {course!r}")
    selected_track = track.strip().lower() or listing.default_track
    track_listing = next((item for item in listing.tracks if item.id.lower() == selected_track), None)
    if track_listing is None:
        raise KeyError(f"Unknown track {track!r} for course {course!r}")
    if not track_listing.levels:
        raise ValueError(f"Course {course!r} track {track_listing.id!r} has no levels")
    focus = listing.default_level if listing.default_level in track_listing.levels else track_listing.levels[0]
    # An implicit track is resolved internally, not a caller-supplied selector.
    # Preserve the caller's value so resolve_course still rejects explicit tracks.
    resolved_track = track if listing.track_axis == "implicit" else track_listing.id
    return resolve_course(course, focus, track=resolved_track)


def _page_limit(scope: RuleScope, requested: int) -> int:
    return min(_PAGE_MAXIMUMS[scope], max(1, int(requested) if int(requested) > 0 else _PAGE_DEFAULTS[scope]))


def _task_check_ids(workspace, levels: tuple[str, ...] | None, task_id: str) -> dict[RuleScope, list[str]]:  # noqa: ANN001
    matches: list[dict[RuleScope, list[str]]] = []
    for level_name in workspace.level_names if levels is None else levels:
        try:
            matches.append(check_ids_for_task(workspace, level_name, task_id))
        except KeyError:
            continue
    if not matches:
        raise KeyError(f"Unknown task {task_id!r}")
    if len(matches) > 1:
        raise ValueError(f"Task {task_id!r} exists in more than one level; pass level to disambiguate")
    return matches[0]


def _prepared_payload(checks, scope: RuleScope) -> JSON:  # noqa: ANN001
    """Deduplicate check-definition metadata from an MCP preparation page."""

    evaluation = list(load_course_rulebook().evaluation.instructions)
    rules_by_fingerprint: dict[str, list[JSON]] = {}
    fingerprint_by_check_id: dict[str, str] = {}
    language_rules: JSON | None = None
    for check in checks:
        if check.evaluation != evaluation:
            raise ValueError("Prepared checks do not share the canonical evaluation protocol")
        rules = [rule.model_dump(mode="json", exclude_none=True) for rule in check.rules]
        canonical = json.dumps(rules, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        rules_by_fingerprint.setdefault(fingerprint, rules)
        fingerprint_by_check_id[check.check_id] = fingerprint
        overlay = check.language_rules.model_dump(mode="json") if check.language_rules is not None else None
        if overlay is not None:
            if language_rules is not None and overlay != language_rules:
                raise ValueError("Prepared checks do not share one language-rule overlay")
            language_rules = overlay

    ordered_fingerprints = list(rules_by_fingerprint)
    ruleset_ids = {
        fingerprint: scope if len(ordered_fingerprints) == 1 else f"{scope}:{fingerprint[:12]}" for fingerprint in ordered_fingerprints
    }
    serialized_checks: list[JSON] = []
    for check in checks:
        payload = check.model_dump(
            mode="json",
            exclude={"rules", "evaluation", "language_rules"},
            exclude_none=True,
        )
        if not payload["content"].get("context"):
            payload["content"].pop("context", None)
        payload["ruleset"] = ruleset_ids[fingerprint_by_check_id[check.check_id]]
        serialized_checks.append(payload)
    return {
        "evaluation": evaluation,
        "rulesets": {ruleset_ids[fingerprint]: rules_by_fingerprint[fingerprint] for fingerprint in ordered_fingerprints},
        **({"language_rules": language_rules} if language_rules is not None else {}),
        "checks": serialized_checks,
    }


def prepare_audit_checks(
    course: str,
    scope: RuleScope,
    level: str = "",
    track: str = "",
    task_id: str = "",
    refactor_id: str = "",
    check_ids: Annotated[list[str], Field(min_length=1)] | None = None,
    only_needing_review: bool = True,
    limit: int = 0,
    offset: int = 0,
) -> PrepareAuditChecksResponse:
    """Return typed content and applicable rules for independently versioned checks."""

    workspace = _workspace(course, level, track)
    levels = _levels(workspace, level)
    context = _context(course, workspace, level)
    normalized_task_id = task_id.strip()
    normalized_refactor_id = refactor_id.strip()
    if check_ids is not None and not check_ids:
        raise ValueError("check_ids must contain at least one check ID when provided")
    selector_count = sum((bool(normalized_task_id), bool(normalized_refactor_id), check_ids is not None))
    if selector_count > 1:
        raise ValueError("Pass only one audit selector: task_id, refactor_id, or check_ids")

    session = None
    if normalized_refactor_id:
        session = task_refactors.require_active(
            workspace.course_dir,
            normalized_refactor_id,
            course=context["course"],
            track=context["track"],
            level=context["level"],
        )
    related = _task_check_ids(workspace, levels, normalized_task_id) if normalized_task_id else None
    if session is not None:
        required = (
            audit_changes.current_audit_checks(
                workspace,
                {scope_name: set(scope_ids) for scope_name, scope_ids in session.affected_check_ids.items()},
            )
            if session.affected_check_ids
            else audit_changes.task_audit_checks(
                workspace,
                session.level,
                set(session.affected_task_ids),
            )
        )
        ids = sorted(required.get(scope, set()))
    elif related is not None:
        ids = related.get(scope, [])
    elif check_ids is not None:
        ids = list(dict.fromkeys(check_ids))
    else:
        ids = check_ids_for_scope(workspace, scope, levels=levels)
    mismatched = [check_id for check_id in ids if check_id.split(":", 1)[0] != scope]
    if mismatched:
        raise ValueError(f"Check {mismatched[0]!r} does not belong to scope {scope!r}")
    # Explicit IDs are direct addresses, not discovery candidates. Always
    # prepare them so a client can re-open a clean check advertised by a
    # health endpoint. The review-state filter applies only to discovery by
    # scope, task, or refactor.
    if only_needing_review and check_ids is None:
        statuses = {
            str(record["check_id"]): str(record["status"])
            for record in check_records(workspace, scopes=(scope,), levels=levels, check_ids=ids)
        }
        ids = [check_id for check_id in ids if statuses.get(check_id, "not_checked") in {"not_checked", "stale"}]
    start = max(0, int(offset))
    bounded_limit = _page_limit(scope, limit)
    page_ids = ids[start : start + bounded_limit]
    prepared = prepare_checks(workspace, page_ids)
    prepared_payload = _prepared_payload(prepared, scope)
    return PrepareAuditChecksResponse.model_validate(
        {
            "ok": True,
            **context,
            "scope": scope,
            **({"task_id": normalized_task_id} if normalized_task_id else {}),
            **({"refactor_id": normalized_refactor_id} if normalized_refactor_id else {}),
            "count": len(ids),
            **prepared_payload,
            "offset": start,
            "limit": bounded_limit,
            "returned": len(prepared),
            "has_more": start + len(prepared) < len(ids),
        }
    )


def submit_audit_results(
    course: str,
    results: list[AuditCheckResult],
    include_results: bool = False,
    level: str = "",
    track: str = "",
) -> SubmitAuditResultsResponse:
    """Atomically persist a batch and return compact counts unless details are requested."""

    workspace = _workspace(course, level, track)
    submitted = submit_results(workspace, results)
    counts_by_scope: dict[RuleScope, AuditScopeCounts] = {}
    clean_count = 0
    finding_check_count = 0
    finding_count = 0
    for result in submitted:
        scope = cast(RuleScope, str(result["check_id"]).split(":", 1)[0])
        counts = counts_by_scope.setdefault(
            scope,
            {"submitted": 0, "clean": 0, "with_findings": 0, "findings": 0},
        )
        counts["submitted"] += 1
        if result["status"] == "clean":
            clean_count += 1
            counts["clean"] += 1
        else:
            finding_check_count += 1
            findings = int(result["finding_count"])
            finding_count += findings
            counts["with_findings"] += 1
            counts["findings"] += findings
    response: JSON = {
        "ok": True,
        **_context(course, workspace, level),
        "submitted_count": len(submitted),
        "clean_count": clean_count,
        "finding_check_count": finding_check_count,
        "finding_count": finding_count,
        "counts_by_scope": counts_by_scope,
    }
    detailed = submitted if include_results else [result for result in submitted if result["status"] != "clean"]
    if detailed:
        response["results"] = detailed
    return SubmitAuditResultsResponse.model_validate(response)


def clear_audit_results(
    course: str,
    results: Annotated[list[AuditResultRevision], Field(min_length=1)],
    level: str = "",
    track: str = "",
) -> ClearAuditResultsResponse:
    """Remove selected semantic results only if their submitted revisions still match."""

    workspace = _workspace(course, level, track)
    cleared = clear_results(workspace.course_dir, results)
    return ClearAuditResultsResponse.model_validate(
        {
            "ok": True,
            **_context(course, workspace, level),
            **cleared.model_dump(mode="json"),
        }
    )


__all__ = ["clear_audit_results", "prepare_audit_checks", "submit_audit_results"]
