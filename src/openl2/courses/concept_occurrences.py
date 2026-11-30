"""Explicit occurrence membership, independent of a Concept's citation identity."""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .task_material_text import AnnotationNode, normalize_course_concept_ref, render_nodes


class OccurrenceSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: int = Field(ge=0, description="Inclusive Unicode character offset in rendered text.")
    end: int = Field(gt=0, description="Exclusive Unicode character offset in rendered text.")
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_range(self) -> OccurrenceSegment:
        if self.end <= self.start:
            raise ValueError("Occurrence segment end must follow start")
        return self


class ConceptOccurrence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concept_ref: str
    segments: list[OccurrenceSegment] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_membership(self) -> ConceptOccurrence:
        self.concept_ref = normalize_course_concept_ref(self.concept_ref)
        if any(left.end > right.start for left, right in zip(self.segments, self.segments[1:])):
            raise ValueError("Occurrence segments must be ordered and nonoverlapping")
        return self


@dataclass(frozen=True)
class SelectedSurface:
    text: str
    positions: tuple[int | None, ...]

    def source_ranges(self, start: int, end: int) -> tuple[tuple[int, int], ...]:
        """Map a virtual range without including omitted text or join whitespace."""
        ranges: list[tuple[int, int]] = []
        for position in self.positions[start:end]:
            if position is None:
                continue
            if ranges and ranges[-1][1] == position:
                ranges[-1] = (ranges[-1][0], position + 1)
            else:
                ranges.append((position, position + 1))
        return tuple(ranges)


def select_surface(text: str, ranges: tuple[tuple[int, int], ...]) -> SelectedSurface:
    parts: list[str] = []
    positions: list[int | None] = []
    previous_end: int | None = None
    for start, end in ranges:
        if previous_end is not None and previous_end < start:
            parts.append(" ")
            positions.append(None)
        parts.append(text[start:end])
        positions.extend(range(start, end))
        previous_end = end
    return SelectedSurface("".join(parts), tuple(positions))


def _segment_nodes(nodes: list[str | AnnotationNode], start: int, end: int) -> list[str | AnnotationNode]:
    result: list[str | AnnotationNode] = []
    cursor = 0
    for node in nodes:
        text = node if isinstance(node, str) else render_nodes(node.children)
        node_end = cursor + len(text)
        if cursor < end and node_end > start:
            if isinstance(node, str):
                result.append(text[max(start - cursor, 0):min(end - cursor, len(text))])
            elif start <= cursor and node_end <= end:
                result.append(node)
            elif any(isinstance(child, AnnotationNode) for child in node.children):
                # An independent occurrence can select complete constituents
                # inside a larger construction. Drop the partially selected
                # ancestor, retaining and validating its selected children.
                result.extend(_segment_nodes(node.children, max(0, start - cursor), min(len(text), end - cursor)))
            else:
                raise ValueError("Occurrence segment must not cut an inline Concept annotation")
        cursor = node_end
    return result


def resolve_occurrence(nodes: list[str | AnnotationNode], occurrence: ConceptOccurrence) -> tuple[AnnotationNode, SelectedSurface]:
    """Validate authored offsets and expose only explicitly selected constituents."""
    plain = render_nodes(nodes)
    children: list[str | AnnotationNode] = []
    previous_end: int | None = None
    for segment in occurrence.segments:
        if plain[segment.start:segment.end] != segment.text or segment.end > len(plain):
            raise ValueError("Occurrence segment text does not match its source range")
        if not segment.text.strip() or segment.text != segment.text.strip():
            raise ValueError("Occurrence segments must exclude surrounding whitespace")
        if previous_end is not None and previous_end < segment.start:
            children.append(" ")
        children.extend(_segment_nodes(nodes, segment.start, segment.end))
        previous_end = segment.end
    surface = select_surface(plain, tuple((segment.start, segment.end) for segment in occurrence.segments))
    return AnnotationNode(ref=occurrence.concept_ref, children=children), surface
