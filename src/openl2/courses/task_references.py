"""Resolve and render course concept references in tasks and vocabulary packs."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from .build_session import build_read
from .inventory_models import CourseConceptReferenceResolver, CourseInventoryAuthoringSource
from .inventory_storage import inventory_paths, load_inventory
from .io import file_signature

_ANNOTATION_DESTINATION_RE = re.compile(r"(?<=\]\()([^)]*)(?=\))")


@lru_cache(maxsize=12)
def _compiled_resolver(path: Path, revision: tuple) -> CourseConceptReferenceResolver:
    # Only an immutable resolver survives between reads. The signature covers
    # the course, shared library and local overlays, including file additions.
    del revision
    return course_concept_reference_resolver(load_inventory(path))


def task_reference_resolver(track_root: Path, *, required: bool = False) -> CourseConceptReferenceResolver | None:
    path = track_root / "concepts.yaml"

    def load():
        sources = inventory_paths(track_root, include_metadata=True)
        if not sources:
            return None
        revision = tuple((source, file_signature(source)) for source in sources)
        return _compiled_resolver(path, revision)

    resolver = build_read("inventory_reference_resolver", path, load)
    if resolver is None and required:
        raise FileNotFoundError(f"Target course inventory not found: {path}")
    return resolver


def course_concept_reference_resolver(source: CourseInventoryAuthoringSource) -> CourseConceptReferenceResolver:
    return CourseConceptReferenceResolver(source.compile())


def _reference_resolver(
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> CourseConceptReferenceResolver:
    return source if isinstance(source, CourseConceptReferenceResolver) else course_concept_reference_resolver(source)


def _resolve_annotation_destinations(text: str, resolver: CourseConceptReferenceResolver) -> str:
    def replace(match: re.Match[str]) -> str:
        destination = match.group(0).strip()
        if not destination.startswith("concept:"):
            return destination
        return resolver.resolve(destination)

    return _ANNOTATION_DESTINATION_RE.sub(replace, text)


def _author_annotation_destinations(text: str, resolver: CourseConceptReferenceResolver) -> str:
    def replace(match: re.Match[str]) -> str:
        destination = match.group(0).strip()
        if not destination.startswith("concept:"):
            return destination
        value = resolver.authoring_value(destination, annotation=True)
        if not isinstance(value, str):
            raise ValueError("Annotated Concept references require a scalar text or id")
        return value if value.startswith("concept:") else f"concept:{value}"

    return _ANNOTATION_DESTINATION_RE.sub(replace, text)


def resolve_task_authoring_payload(
    payload: dict[str, Any],
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> dict[str, Any]:
    """Compile friendly task selectors without changing the checked-in source."""

    resolver = _reference_resolver(source)

    def visit(value: Any, *, key: str | None = None) -> Any:
        if key in {"concepts", "presentation_concepts"} and isinstance(value, list):
            return [
                {
                    **item,
                    "ref": resolver.resolve(item["ref"]),
                }
                if key == "concepts" and isinstance(item, dict) and "ref" in item
                else resolver.resolve(item["ref"] if isinstance(item, dict) and set(item) == {"ref"} else item)
                for item in value
            ]
        if key == "concept_occurrences" and isinstance(value, list):
            return [{**item, "concept_ref": resolver.resolve(item["concept_ref"])} for item in value]
        if isinstance(value, str) and key in {"annotated_text", "expect_annotated_text"}:
            return _resolve_annotation_destinations(value, resolver)
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {child_key: visit(item, key=child_key) for child_key, item in value.items()}
        return value

    return visit(payload)


def render_task_authoring_payload(
    payload: dict[str, Any],
    source: CourseInventoryAuthoringSource | CourseConceptReferenceResolver,
) -> dict[str, Any]:
    """Render canonical task refs back to concise author-facing selectors."""

    resolver = _reference_resolver(source)

    def visit(value: Any, *, key: str | None = None) -> Any:
        if key in {"concepts", "presentation_concepts"} and isinstance(value, list):
            rendered = []
            for item in value:
                if isinstance(item, dict) and "ref" in item:
                    ref = resolver.authoring_value(item["ref"])
                    rendered.append({
                        **item,
                        "ref": ref if isinstance(ref, str) else item["ref"],
                    })
                else:
                    rendered.append(resolver.authoring_value(str(item)))
            return rendered
        if key == "concept_occurrences" and isinstance(value, list):
            rendered = []
            for item in value:
                ref = resolver.authoring_value(item["concept_ref"])
                rendered.append({**item, "concept_ref": ref if isinstance(ref, str) else item["concept_ref"]})
            return rendered
        if isinstance(value, str) and key in {"annotated_text", "expect_annotated_text"}:
            return _author_annotation_destinations(value, resolver)
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return {child_key: visit(item, key=child_key) for child_key, item in value.items()}
        return value

    return visit(payload)
