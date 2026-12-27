"""Typed MCP endpoints for occurrence/candidate exclusions."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from openl2.courses.annotation_matches import AnnotationMatchReview, ExclusionReason, MatchState, ReviewModel, revision_hash
from openl2.courses.context import resolve_level_context
from openl2.courses.operations import (
    ApplyAnnotationMatchExclusionOp,
    ApplyAnnotationMatchExclusionsOp,
    ClearAnnotationMatchExclusionOp,
)
from openl2.courses.task_annotation_matches import inspect_annotation_matches
from openl2.courses.targets import resolve_course


class AnnotationMatchCounts(ReviewModel):
    active: int
    excluded: int
    stale: int
    no_longer_applicable: int


class AnnotationMatchesResponse(ReviewModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str
    revision: str
    total: int
    counts: AnnotationMatchCounts
    matches: list[AnnotationMatchReview]
    next_cursor: str | None = None


class ApplyAnnotationExclusionResponse(ReviewModel):
    ok: Literal[True] = True
    review: AnnotationMatchReview
    changed: bool


class ClearAnnotationExclusionResponse(ReviewModel):
    ok: Literal[True] = True
    exclusion_id: str
    removed: Literal[True] = True


def list_annotation_matches(
    course: str,
    level: str,
    track: str = "",
    task_id: str = "",
    state: MatchState | None = None,
    cursor: str = "",
    limit: Annotated[int, Field(ge=1, le=100)] = 20,
) -> AnnotationMatchesResponse:
    """Inspect every occurrence/candidate and retained exclusion with revision-bound pagination.

    Exclusions reject candidate applicability only. Stale records stop suppressing
    matches; deleted or annotated occurrences remain no_longer_applicable.
    Restart without cursor if relevant content changed between pages.
    """
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    workspace = resolve_course(course, level, track=track)
    reviews = inspect_annotation_matches(resolve_level_context(workspace.focus_level_dir))
    if task_id:
        reviews = [review for review in reviews if review.match.source.task_id == task_id]
    counts = AnnotationMatchCounts(
        **{name: sum(review.state == name for review in reviews) for name in ("active", "excluded", "stale", "no_longer_applicable")}
    )
    if state is not None:
        reviews = [review for review in reviews if review.state == state]
    revision = revision_hash(
        {
            "course": course,
            "track": track,
            "level": level,
            "task_id": task_id,
            "state": state,
            "reviews": [review.model_dump() for review in reviews],
        }
    )
    offset = 0
    if cursor:
        try:
            previous_revision, offset_text = cursor.split(":", 1)
            offset = int(offset_text)
        except ValueError as error:
            raise ValueError("Invalid annotation match cursor") from error
        if previous_revision != revision:
            raise ValueError("Annotation match listing changed; restart pagination without cursor")
        if not 0 <= offset <= len(reviews):
            raise ValueError("Invalid annotation match cursor offset")
    target = workspace.resolved_target
    end = min(offset + limit, len(reviews))
    return AnnotationMatchesResponse(
        course=target.course,
        track=target.track,
        level=target.level,
        revision=revision,
        total=len(reviews),
        counts=counts,
        matches=reviews[offset:end],
        next_cursor=f"{revision}:{end}" if end < len(reviews) else None,
    )


def apply_annotation_match_exclusion(
    course: str,
    level: str,
    match_id: str,
    expected_revision: str,
    reason: ExclusionReason,
    note: Annotated[str, Field(min_length=1)],
    track: str = "",
) -> ApplyAnnotationExclusionResponse:
    """Reject one candidate at one occurrence after semantic review.

    different_sense means a different meaning; incidental_surface_match means
    incidental characters in a name/expression that do not instantiate the candidate.
    Familiarity, teaching ownership, and annotation inconvenience are not reasons.
    Grants no prerequisite, teaching coverage, or audit approval. Identical current
    requests are idempotent; conflicting records must be cleared first.
    """
    workspace = resolve_course(course, level, track=track)
    changed = workspace.apply(
        ApplyAnnotationMatchExclusionOp(
            match_id=match_id,
            expected_revision=expected_revision,
            reason=reason,
            note=note,
            level=workspace.focus,
        )
    )
    review = next(
        item for item in inspect_annotation_matches(resolve_level_context(workspace.focus_level_dir)) if item.match.match_id == match_id
    )
    return ApplyAnnotationExclusionResponse(review=review, changed=bool(changed))


class AnnotationExclusionRequest(ReviewModel):
    match_id: str
    expected_revision: str
    reason: ExclusionReason
    note: str = Field(min_length=1)


class ApplyAnnotationExclusionsResponse(ReviewModel):
    ok: Literal[True] = True
    changed: bool
    reviewed: int


def apply_annotation_match_exclusions(
    course: str,
    level: str,
    reviews: Annotated[list[AnnotationExclusionRequest], Field(min_length=1, max_length=100)],
    track: str = "",
) -> ApplyAnnotationExclusionsResponse:
    """Atomically reject individually reviewed candidates at occurrences in one level.

    Provide the exact match ID, expected revision, semantic reason and explanatory
    note for each item, just as for apply_annotation_match_exclusion. Any duplicate,
    stale or conflicting item prevents the entire batch. Identical retries are safe.
    This cannot license a provider, award teaching credit or approve an audit.
    """
    workspace = resolve_course(course, level, track=track)
    requests = tuple(
        ApplyAnnotationMatchExclusionOp(
            match_id=row.match_id, expected_revision=row.expected_revision, reason=row.reason, note=row.note,
        )
        for row in reviews
    )
    changed = workspace.apply(ApplyAnnotationMatchExclusionsOp(requests, level=workspace.focus))
    return ApplyAnnotationExclusionsResponse(changed=bool(changed), reviewed=len(requests))



def clear_annotation_match_exclusion(
    course: str,
    level: str,
    exclusion_id: str,
    expected_revision: str,
    track: str = "",
) -> ClearAnnotationExclusionResponse:
    """Remove an exclusion using its record revision, even when its match is stale or gone."""
    workspace = resolve_course(course, level, track=track)
    workspace.apply(
        ClearAnnotationMatchExclusionOp(
            exclusion_id=exclusion_id,
            expected_revision=expected_revision,
            level=workspace.focus,
        )
    )
    return ClearAnnotationExclusionResponse(exclusion_id=exclusion_id)
