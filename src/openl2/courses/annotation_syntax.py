"""Annotation and decomposition syntax without inventory dependencies."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

CONCEPT_REF_PREFIX = "concept:"

_TARGET_CONCEPT_KEY_RE = re.compile(r"^[\w-]+(?:\.[\w-]+)?$", re.UNICODE)


@dataclass(frozen=True)
class AnnotationNode:
    ref: str
    children: list[str | AnnotationNode]


@dataclass(frozen=True)
class ConceptDecompositionPart:
    """One literal Concept occurrence declared by a parent Concept."""

    ref: str
    surface: str
    start: int
    end: int
    expanded: bool = False


def normalize_course_concept_ref(ref: str) -> str:
    """Normalize a target-model Concept ref or friendly selector."""

    value = ref.strip()
    if not value:
        raise ValueError("Concept references must be non-empty")
    if value.startswith(CONCEPT_REF_PREFIX):
        key = value[len(CONCEPT_REF_PREFIX) :]
        if _TARGET_CONCEPT_KEY_RE.fullmatch(key):
            return f"{CONCEPT_REF_PREFIX}{key}"
        raise ValueError("Concept refs must use 'concept:<id-or-text>' or a canonical Concept key")
    return value


def is_target_concept_ref(ref: str) -> bool:
    try:
        return normalize_course_concept_ref(ref).startswith(CONCEPT_REF_PREFIX)
    except ValueError:
        return False


def skill_identity_for_ref(ref: str) -> str | None:
    """Return the owning Skill identity, or None for a Lexical Concept."""

    normalized = normalize_course_concept_ref(ref)
    if normalized.startswith(CONCEPT_REF_PREFIX):
        payload = normalized[len(CONCEPT_REF_PREFIX) :]
        return payload.split(".", 1)[0] if "." in payload else None
    return None


def decomposition_parts(
    text: str,
    decomposition: str | None,
    resolve_ref: Callable[[str], str],
    owner_ref: str,
) -> tuple[ConceptDecompositionPart, ...]:
    """Shared decomposition syntax, including nested construction components."""
    if decomposition is None:
        return ()

    try:
        nodes = parse_annotated_text(decomposition)
    except ValueError as error:
        raise ValueError(f"Concept {owner_ref!r} has invalid decomposition annotation: {error}") from error
    plain_text = render_nodes(nodes)
    expanded = plain_text != text
    if expanded:
        def slots(value):
            return [m[1].split(",")[0].strip() for m in re.finditer(r"<([^<>]+)>", value)]
        source_slots, target_slots = slots(text), slots(plain_text)
        if sorted(source_slots) != sorted(target_slots) or len(source_slots) != len(set(source_slots)):
            raise ValueError(f"Concept {owner_ref!r} expanded decomposition must preserve each slot exactly once")
    parts: list[ConceptDecompositionPart] = []
    for start, end, node in annotation_spans(nodes):
        surface = render_nodes(node.children)
        resolved_ref = resolve_ref(node.ref)
        if resolved_ref == owner_ref:
            raise ValueError(f"Concept {owner_ref!r} cannot decompose into itself")
        if not expanded and any(start < match.end() and end > match.start() for match in re.finditer(r"<[^<>]+>", text)):
            raise ValueError(f"Concept {owner_ref!r} decomposition cannot annotate placeholder text")
        parts.append(
            ConceptDecompositionPart(
                ref=resolved_ref,
                surface=surface,
                start=start,
                end=end,
                expanded=expanded,
            )
        )
    if not parts:
        raise ValueError(f"Concept {owner_ref!r} decomposition must annotate at least one component")
    refs = [part.ref for part in parts]
    if len(refs) != len(set(refs)):
        raise ValueError(f"Concept {owner_ref!r} decomposition cannot repeat a component Concept")
    return tuple(parts)


def annotation_spans(nodes: list[str | AnnotationNode], start: int = 0) -> Iterator[tuple[int, int, AnnotationNode]]:
    """Yield every declared annotation with its exact rendered character span."""
    cursor = start
    for node in nodes:
        if isinstance(node, str):
            cursor += len(node)
            continue
        end = cursor + len(render_nodes(node.children))
        yield cursor, end, node
        yield from annotation_spans(node.children, cursor)
        cursor = end


def render_nodes(nodes: list[str | AnnotationNode]) -> str:
    rendered_parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            rendered_parts.append(node)
        else:
            rendered_parts.append(render_nodes(node.children))
    return "".join(rendered_parts)


def render_annotated_nodes(nodes: list[str | AnnotationNode]) -> str:
    """Serialize a selected tree while retaining its Concept identities."""
    return "".join(node if isinstance(node, str) else f"[{render_annotated_nodes(node.children)}]({node.ref})" for node in nodes)


def parse_annotated_text(text: str) -> list[str | AnnotationNode]:
    nodes, end_index = _parse_nodes(text, 0, stop_char=None)
    if end_index != len(text):
        raise ValueError("Unexpected trailing content after annotation parsing")
    return nodes


def _parse_nodes(text: str, start_index: int, stop_char: str | None) -> tuple[list[str | AnnotationNode], int]:
    nodes: list[str | AnnotationNode] = []
    buffer: list[str] = []
    index = start_index
    while index < len(text):
        current_char = text[index]
        if stop_char is not None and current_char == stop_char:
            if buffer:
                nodes.append("".join(buffer))
            return nodes, index + 1
        if current_char == "[":
            if buffer:
                nodes.append("".join(buffer))
                buffer = []
            annotation_node, index = _parse_annotation(text, index + 1)
            nodes.append(annotation_node)
            continue
        buffer.append(current_char)
        index += 1
    if stop_char is not None:
        raise ValueError(f"Unclosed annotation, expected '{stop_char}'")
    if buffer:
        nodes.append("".join(buffer))
    return nodes, index


def _parse_annotation(text: str, start_index: int) -> tuple[AnnotationNode, int]:
    children, index = _parse_nodes(text, start_index, stop_char="]")
    if index >= len(text) or text[index] != "(":
        raise ValueError("Expected '(' after annotation body")
    end_index = text.find(")", index)
    if end_index == -1:
        raise ValueError("Unclosed annotation payload")
    payload = text[index + 1 : end_index]
    if ":" not in payload:
        raise ValueError("Annotation payload must contain a typed Concept reference")
    annotation_ref = normalize_course_concept_ref(payload.strip())
    return AnnotationNode(annotation_ref, children), end_index + 1
