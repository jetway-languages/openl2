"""Surface-match review, independent of tasks, lessons, and scenario structure.

Adapters provide a source address and linguistic context. An exclusion rejects
one candidate at one occurrence; it never contributes annotated Concept refs.
"""

from __future__ import annotations

import json
import re
import unicodedata
from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .concept_occurrences import ConceptOccurrence, SelectedSurface, resolve_occurrence
from .learning_units import LiteralAlignment, contracted_fixed_positions, lexical_literal_realizations, placeholder_ranges
from .task_material_text import AnnotationNode, ConceptCatalog, render_nodes, resolve_task_material_text_fields

ExclusionReason = Literal["different_sense", "incidental_surface_match"]
MatchState = Literal["active", "excluded", "stale", "no_longer_applicable"]
_ALTERNATIVE_VARIABLE_RE = re.compile(r"(?<![\w])[^\s/<>]+(?:/[^\s/<>]+)+(?![\w])", flags=re.UNICODE)


class ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AnnotationSource(ReviewModel):
    task_id: str
    lesson_type: Literal["core", "perform", "listening", "writing", "reading"]
    lesson_name: str | None = None
    exercise_id: str | None = None
    scenario_id: str | None = None
    cue_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    block_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # Used only when an authored ID is missing; never used for ID-addressed material.
    fallback_index: int | None = None
    turn_index: int | None = None
    field: Literal["text", "expect"]


class ReviewText(ReviewModel):
    role: str
    field: Literal["text", "expect"]
    text: str | None = None
    annotated_text: str | None = None
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list, exclude_if=lambda value: not value)


class AnnotationReviewUnit(ReviewModel):
    source: AnnotationSource
    content: ReviewText
    surrounding_text: list[ReviewText]


class CandidateComponent(ReviewModel):
    ref: str
    surface: str
    start: int
    end: int


class AnnotationCandidate(ReviewModel):
    ref: str
    text: str
    kind: str
    pos: str
    sense: str
    skill: str
    skill_type: str
    skill_description: str
    realizes_concept: str
    components: list[CandidateComponent]


class AnnotationMatch(ReviewModel):
    match_id: str
    revision: str
    source: AnnotationSource
    candidate: AnnotationCandidate
    text: str
    start: int
    end: int
    occurrence: int
    content: ReviewText
    surrounding_text: list[ReviewText]


class AnnotationExclusion(ReviewModel):
    exclusion_id: str
    revision: str
    match: AnnotationMatch
    reason: ExclusionReason
    note: str = Field(min_length=1)


class AnnotationMatchReview(ReviewModel):
    match: AnnotationMatch
    state: MatchState
    exclusion: AnnotationExclusion | None = None


def revision_hash(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exclusion_record_revision(record: AnnotationExclusion) -> str:
    """Revision of the complete saved decision, independent of current source freshness."""
    return revision_hash(record.model_dump(exclude={"revision"}))


def candidate_definition(ref: str, catalog: ConceptCatalog) -> AnnotationCandidate:
    entry = catalog[ref]
    return AnnotationCandidate(
        ref=ref,
        text=entry.get("concept", ""),
        kind=entry.get("kind", ""),
        pos=entry.get("concept_pos", ""),
        sense=entry.get("concept_sense") or "",
        skill=entry.get("skill", ""),
        skill_type=entry.get("skill_type", ""),
        skill_description=entry.get("skill_description", ""),
        realizes_concept=entry.get("realizes_concept", ""),
        components=[CandidateComponent(**part) for part in entry.get("components", [])],
    )


def semantic_dependencies(refs: Iterable[str], catalog: ConceptCatalog) -> list[AnnotationCandidate]:
    pending = list(refs)
    seen: set[str] = set()
    definitions = []
    while pending:
        ref = pending.pop()
        if ref in seen or ref not in catalog:
            continue
        seen.add(ref)
        definition = candidate_definition(ref, catalog)
        definitions.append(definition)
        pending.extend(part.ref for part in definition.components)
        if definition.realizes_concept:
            realized = definition.realizes_concept
            pending.append(realized if realized.startswith("concept:") else f"concept:{realized}")
    return sorted(definitions, key=lambda definition: definition.ref)


@lru_cache(maxsize=4)
def _literal_annotation_candidates(entries: tuple[tuple[str, str], ...]) -> tuple[re.Pattern[str], dict[str, list[str]]]:
    candidates: dict[str, list[str]] = {}
    for surface, ref in entries:
        if "<" in surface or "/" in surface or not any(char.isalpha() for char in surface):
            continue
        candidates.setdefault(surface.casefold(), []).append(ref)
    alternatives = "|".join(re.escape(surface) for surface in sorted(candidates, key=lambda value: (-len(value), value)))
    pattern = re.compile(rf"(?<![\w'’\-])(?:{alternatives})(?![\w'’\-])" if alternatives else r"(?!)", re.IGNORECASE)
    return pattern, candidates


def _flexible_literal_pattern(text: str) -> str:
    return "".join(r"\s+" if part.isspace() else re.escape(part) for part in re.split(r"(\s+)", text) if part)


def _alternative_variable_ranges(concept_text: str, annotated_surface: str) -> tuple[tuple[int, int], ...] | None:
    alternatives = list(_ALTERNATIVE_VARIABLE_RE.finditer(concept_text))
    if not alternatives:
        return None
    pattern_parts: list[str] = []
    cursor = 0
    for index, alternative in enumerate(alternatives):
        pattern_parts.append(_flexible_literal_pattern(concept_text[cursor : alternative.start()]))
        choices = "|".join(_flexible_literal_pattern(choice) for choice in alternative.group().split("/"))
        pattern_parts.append(f"(?P<alternative_{index}>{choices})")
        cursor = alternative.end()
    pattern_parts.append(_flexible_literal_pattern(concept_text[cursor:]))
    match = re.fullmatch("".join(pattern_parts), annotated_surface, flags=re.IGNORECASE)
    if match is None:
        return None
    return tuple(match.span(f"alternative_{index}") for index in range(len(alternatives)))


def annotation_literal_realizations(node: AnnotationNode, catalog: ConceptCatalog) -> tuple[LiteralAlignment, ...]:
    annotations: list[tuple[str, int, int]] = []

    def visit(children: list[str | AnnotationNode], offset: int = 0) -> None:
        for child in children:
            surface = child if isinstance(child, str) else render_nodes(child.children)
            if isinstance(child, AnnotationNode):
                annotations.append((child.ref, offset, offset + len(surface)))
                visit(child.children, offset)
            offset += len(surface)

    visit(node.children)
    return lexical_literal_realizations(
        tuple((part["ref"], part["start"], part["end"]) for part in catalog.get(node.ref, {}).get("components", [])),
        tuple(annotations),
        frozenset(ref for ref, _, _ in annotations if catalog.get(ref, {}).get("kind") == "lexical"),
    )


def annotation_placeholder_ranges(
    concept_text: str, annotated_surface: str, *, protected_ranges: tuple[tuple[int, int], ...] = (), language: str = "",
    literal_realizations: tuple[LiteralAlignment, ...] = (),
) -> tuple[tuple[int, int], ...] | None:
    for pattern in (concept_text, concept_text.rstrip(" \t\r\n.!?…。！？")):
        alternatives = _alternative_variable_ranges(pattern, annotated_surface)
        if alternatives is not None:
            return alternatives
        ranges = placeholder_ranges(pattern, annotated_surface, protected_ranges=protected_ranges, language=language,
                                    literal_realizations=literal_realizations)
        if ranges is not None:
            return ranges
    return None


def _unannotated_ranges(nodes: list[str | AnnotationNode], catalog: ConceptCatalog, *, offset: int = 0) -> Iterable[tuple[int, int]]:
    for node in nodes:
        surface = node if isinstance(node, str) else render_nodes(node.children)
        if isinstance(node, str):
            yield offset, offset + len(surface)
        else:
            pattern = str(catalog.get(node.ref, {}).get("concept") or "")
            child_ranges = []
            child_offset = 0
            for child in node.children:
                child_length = len(child) if isinstance(child, str) else len(render_nodes(child.children))
                if isinstance(child, AnnotationNode):
                    child_ranges.append((child_offset, child_offset + child_length))
                child_offset += child_length
            slots = annotation_placeholder_ranges(
                pattern, surface, protected_ranges=tuple(child_ranges), language=catalog.get(node.ref, {}).get("language", ""),
                literal_realizations=annotation_literal_realizations(node, catalog),
            ) if "<" in pattern else []
            if slots is not None:
                fixed = contracted_fixed_positions(
                    pattern, surface, language=catalog.get(node.ref, {}).get("language", ""),
                    literal_realizations=annotation_literal_realizations(node, catalog),
                )
                for start, end in _unannotated_ranges(node.children, catalog, offset=offset):
                    for slot_start, slot_end in slots:
                        left, right = max(start, offset + slot_start), min(end, offset + slot_end)
                        segment = left
                        for position in range(left, right):
                            if position - offset in fixed:
                                if segment < position:
                                    yield segment, position
                                segment = position + 1
                        if segment < right:
                            yield segment, right
        offset += len(surface)


class SurfaceGap(ReviewModel):
    text: str
    start: int
    end: int
    occurrence: int
    candidate_concept_refs: list[str]


class UnannotatedSpan(ReviewModel):
    text: str
    start: int
    end: int


def occurrence_coverage(node: AnnotationNode, surface: SelectedSurface, catalog: ConceptCatalog) -> set[int]:
    """Project fixed words and annotated fillers back onto their selected source characters."""
    if node.ref not in catalog:
        return set()
    virtual_gaps = {
        position for start, end in _unannotated_ranges([node], catalog) for position in range(start, end)
    }
    return {
        source_position for position, source_position in enumerate(surface.positions)
        if source_position is not None and position not in virtual_gaps
    }


def _uncovered_ranges(
    nodes: list[str | AnnotationNode], catalog: ConceptCatalog, occurrences: Iterable[ConceptOccurrence],
) -> Iterable[tuple[int, int]]:
    """Combine inline and explicit membership without covering omitted text or bare fillers."""
    uncovered = {position for start, end in _unannotated_ranges(nodes, catalog) for position in range(start, end)}
    for occurrence in occurrences:
        if occurrence.concept_ref not in catalog:
            continue
        try:
            node, surface = resolve_occurrence(nodes, occurrence)
        except ValueError:
            continue  # Invalid occurrences have their own diagnostic and supply no coverage.
        uncovered.difference_update(occurrence_coverage(node, surface, catalog))
    start = previous = None
    for position in sorted(uncovered):
        if previous is not None and position != previous + 1:
            yield start, previous + 1
            start = None
        if start is None:
            start = position
        previous = position
    if start is not None:
        yield start, previous + 1


def unannotated_content_spans(
    nodes: list[str | AnnotationNode], catalog: ConceptCatalog, *, concept_occurrences: Iterable[ConceptOccurrence] = (),
) -> list[UnannotatedSpan]:
    """Find uncovered content independently of inventory vocabulary or exclusions.

    Enclosing Concepts cover their fixed wording, but not unannotated template
    fillers. Letters, marks, numbers and symbols carry content; punctuation and
    whitespace alone do not require a Concept.
    """
    text = render_nodes(nodes)
    spans = []
    for start, end in _uncovered_ranges(nodes, catalog, concept_occurrences):
        content = [index for index in range(start, end) if unicodedata.category(text[index])[0] in "LMNS"]
        if content:
            left, right = content[0], content[-1] + 1
            spans.append(UnannotatedSpan(text=text[left:right], start=left, end=right))
    return spans


def annotation_gaps(
    nodes: list[str | AnnotationNode], catalog: ConceptCatalog, *, concept_occurrences: Iterable[ConceptOccurrence] = (),
) -> list[SurfaceGap]:
    occurrences = tuple(concept_occurrences)
    if not any(isinstance(node, AnnotationNode) for node in nodes) and not occurrences:
        return []  # Completely unannotated material has its own closure diagnostic.
    text = render_nodes(nodes)
    # Literal candidates, by definition, include at least one letter.
    ranges = [
        (a, b) for a, b in _uncovered_ranges(nodes, catalog, occurrences)
        if any(char.isalpha() for char in text[a:b])
    ]
    if not ranges:
        return []
    pattern, candidates = _literal_annotation_candidates(
        tuple((str(entry.get("concept") or "").strip(), ref) for ref, entry in catalog.items())
    )
    email_ranges = [match.span() for match in re.finditer(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)]
    occurrence_starts: dict[str, list[int]] = {}
    gaps = []
    # Match within each uncovered range: a longer phrase crossing an annotation
    # boundary must not hide an uncovered candidate inside that phrase.
    for start, end in ranges:
        for match in pattern.finditer(text, start, end):
            surface = match.group().casefold()
            if any(left <= match.start() and match.end() <= right for left, right in email_ranges):
                continue
            refs = candidates.get(surface)
            if not refs:
                continue
            if surface not in occurrence_starts:
                # Number literal occurrences independently of annotation and word
                # boundaries. Range-limited matching can find a Chinese word just
                # before an annotation even when whole-text word boundaries cannot.
                # Include overlaps so every possible match start has its own ordinal.
                literal_pattern = re.compile(rf"(?={re.escape(surface)})", re.IGNORECASE)
                occurrence_starts[surface] = [occurrence.start() for occurrence in literal_pattern.finditer(text)]
            # Count annotated occurrences as well, independently of longer
            # inventory phrases, so annotation cannot transfer an exclusion.
            occurrence = bisect_left(occurrence_starts[surface], match.start()) + 1
            gaps.append(
                SurfaceGap(
                    text=match.group(),
                    start=match.start(),
                    end=match.end(),
                    occurrence=occurrence,
                    candidate_concept_refs=refs,
                )
            )
    return gaps


def find_annotation_matches(unit: AnnotationReviewUnit, catalog: ConceptCatalog) -> list[AnnotationMatch]:
    resolved = resolve_task_material_text_fields(unit.content.text, unit.content.annotated_text, context="annotation review")
    if resolved.errors:
        return []
    matches = []
    for gap in annotation_gaps(resolved.nodes, catalog, concept_occurrences=unit.content.concept_occurrences):
        for ref in gap.candidate_concept_refs:
            identity = {
                "source": unit.source.model_dump(),
                "surface": gap.text.casefold(),
                "occurrence": gap.occurrence,
                "candidate_ref": ref,
            }
            matches.append(
                AnnotationMatch(
                    match_id="am_" + revision_hash(identity),
                    revision=revision_hash(
                        {
                            "version": 2,
                            "unit": unit.model_dump(),
                            "candidate": [item.model_dump() for item in semantic_dependencies([ref], catalog)],
                        }
                    ),
                    source=unit.source,
                    candidate=candidate_definition(ref, catalog),
                    text=gap.text,
                    start=gap.start,
                    end=gap.end,
                    occurrence=gap.occurrence,
                    content=unit.content,
                    surrounding_text=unit.surrounding_text,
                )
            )
    return matches


def reviewed_matches(matches: list[AnnotationMatch], exclusions: list[AnnotationExclusion]) -> list[AnnotationMatchReview]:
    by_id = {match.match_id: match for match in matches}
    records = {record.match.match_id: record for record in exclusions}
    reviews = []
    for match in matches:
        record = records.get(match.match_id)
        state: MatchState = "active" if record is None else ("excluded" if record.match.revision == match.revision else "stale")
        reviews.append(AnnotationMatchReview(match=match, state=state, exclusion=record))
    for record in exclusions:
        if record.match.match_id not in by_id:
            reviews.append(AnnotationMatchReview(match=record.match, state="no_longer_applicable", exclusion=record))
    return sorted(reviews, key=lambda review: review.match.match_id)
