"""Advisory composition evidence; never an annotation selection or save gate."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .annotation_syntax import parse_annotated_text, render_nodes
from .linguistic_analysis import SurfaceSegment
from .surface_alignment import project_aligned_annotation


class CompositionNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str
    text: str
    start: int
    end: int
    kind: Literal["concept", "structure"]
    slot: str | None = None
    occurrence: int | None = None
    children: list[CompositionNode] = Field(default_factory=list)
    segments: list[SurfaceSegment] = Field(default_factory=list, exclude_if=lambda value: not value)
    logical_annotation: str | None = Field(default=None, exclude_if=lambda value: value is None)


class DisconnectedSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    start: int
    end: int


class CompositionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["experimental_english_sentence_root", "experimental_french_sentence_root", "experimental_german_sentence_root", "experimental_chinese_sentence_root"] = "experimental_english_sentence_root"
    state: Literal["connected", "disconnected", "not_checked"]
    roots: list[CompositionNode] = Field(default_factory=list)
    disconnected_sentences: list[DisconnectedSentence] = Field(default_factory=list)
    parse_count: int = Field(default=1, description="Retained parses for this annotation, not exhaustive search or a confidence score.")
    connected_parse_count: int = Field(default=0, description="Retained parses with a complete root for each sentence.")


def sentence_spans(tokens):
    """Bounded punctuation diagnostic for the enabled language pilots."""
    spans = []
    words = []
    for index, token in enumerate(tokens):
        if token["text"] in {".", "?", "!", "。", "？", "！"}:
            if words:
                spans.append((words[0], words[-1] + 1))
                words = []
        elif any(character.isalnum() for character in token["text"]):
            words.append(index)
    if words:
        spans.append((words[0], words[-1] + 1))
    return spans


def root_gaps(tokens, nodes):
    return [(start, end) for start, end in sentence_spans(tokens)
            if not any(node.start <= start and end <= node.end for node in nodes)]


def composition_evidence(text, tokens, nodes, language, analysis=None):
    def projected_node(part, start):
        surface = render_nodes(part.children)
        children, cursor = [], start
        for child in part.children:
            if isinstance(child, str):
                cursor += len(child)
            else:
                children.append(projected_node(child, cursor))
                cursor += len(render_nodes(child.children))
        return CompositionNode(ref=part.ref, text=surface, start=start, end=start + len(surface),
                               kind="structure" if part.ref.startswith("structure:") else "concept",
                               children=children, segments=[SurfaceSegment(start=start, end=start + len(surface))])

    def describe(node, slot=None, occurrence=None):
        start, end = tokens[node.start]["start"], tokens[node.end - 1]["end"]
        children = [describe(child, name, number) for name, number, child in node.bindings] + [describe(child) for child in node.fixed]
        if analysis and node.alignment is not None and node.logical_annotation:
            projected = project_aligned_annotation(node.logical_annotation, analysis.alignments[node.alignment], text)
            root = next(part for part in parse_annotated_text(projected) if not isinstance(part, str))
            children = projected_node(root, start).children
        return CompositionNode(
            ref=node.ref, text=text[start:end], start=start, end=end,
            kind="structure" if node.ref.startswith("structure:") else "concept", slot=slot, occurrence=occurrence,
            children=children,
            segments=[SurfaceSegment(start=a, end=b) for a, b in analysis.alignments[node.alignment].segments()]
                     if analysis and node.alignment is not None else [SurfaceSegment(start=start, end=end)] if node.logical_annotation else [],
            logical_annotation=node.logical_annotation,
        )

    base_language = language.split("-")[0]
    supported = base_language in {"en", "fr", "de", "zh"}
    gaps = root_gaps(tokens, nodes) if supported else []
    return CompositionEvidence(
        policy={"fr": "experimental_french_sentence_root", "de": "experimental_german_sentence_root", "zh": "experimental_chinese_sentence_root"}.get(base_language, "experimental_english_sentence_root"),
        state=("disconnected" if gaps else "connected") if supported else "not_checked",
        roots=[describe(node) for node in nodes],
        connected_parse_count=int(supported and not gaps),
        disconnected_sentences=[DisconnectedSentence(text=text[tokens[a]["start"]:tokens[b - 1]["end"]],
                                                     start=tokens[a]["start"], end=tokens[b - 1]["end"]) for a, b in gaps],
    )


def merge_composition_evidence(previous, new):
    """Retain a connected proof when structural wrappers flatten identically."""
    best = new if previous.state != "connected" and new.state == "connected" else previous
    return best.model_copy(update={"parse_count": previous.parse_count + new.parse_count,
                                   "connected_parse_count": previous.connected_parse_count + new.connected_parse_count})
