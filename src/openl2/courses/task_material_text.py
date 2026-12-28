from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from .annotation_syntax import (
    CONCEPT_REF_PREFIX,
    AnnotationNode,
    ConceptDecompositionPart,
    decomposition_parts,
    is_target_concept_ref,
    normalize_course_concept_ref,
    parse_annotated_text,
    render_nodes,
    skill_identity_for_ref,
)
from .inventory_models import CourseConceptReferenceResolver, TargetCourseInventory, explicit_support_only_concept_refs

__all__ = [
    "CONCEPT_REF_PREFIX",
    "AnnotationNode",
    "ConceptCatalog",
    "ConceptCatalogEntry",
    "ConceptComponentCatalogEntry",
    "ConceptDecompositionPart",
    "ResolvedTaskMaterialText",
    "TaskMaterialTextError",
    "build_context_concept_catalog",
    "build_target_concept_catalog",
    "collect_annotations",
    "concept_audit_payload",
    "concept_decomposition_parts",
    "expand_same_identity_refs",
    "find_repo_root",
    "is_target_concept_ref",
    "normalize_course_concept_ref",
    "parse_annotated_text",
    "render_nodes",
    "resolve_task_material_text_fields",
    "skill_identity_for_ref",
]


class ConceptComponentCatalogEntry(TypedDict):
    ref: str
    surface: str
    start: int
    end: int


class ConceptCatalogEntry(TypedDict, total=False):
    language: str
    kind: str
    concept_key: str
    skill_key: str
    skill: str
    concept: str
    skill_type: str
    skill_description: str
    concept_form: str
    concept_level: str
    concept_pos: str
    concept_sense: str
    teaching: str
    support_only: bool
    decomposes: dict[str, list[str]]
    identity_key: str
    inventory_owned: bool
    concept_sets: list[str]
    realizes_concept: str
    components: list[ConceptComponentCatalogEntry]
    expanded_component_refs: list[str]


ConceptCatalog = dict[str, ConceptCatalogEntry]


@dataclass(frozen=True)
class TaskMaterialTextError:
    code: str
    message: str


@dataclass(frozen=True)
class ResolvedTaskMaterialText:
    plain_text: str
    annotated_text: str
    nodes: list[str | AnnotationNode]
    errors: tuple[TaskMaterialTextError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


def build_target_concept_catalog(
    inventory: TargetCourseInventory,
    teaching_refs: frozenset[str] | None = None,
) -> ConceptCatalog:
    """Build the runtime catalog directly from immutable target identities."""

    concept_catalog: ConceptCatalog = {}
    decompositions: dict[str, str] = {}
    support_only_refs = explicit_support_only_concept_refs(inventory)
    set_names_by_ref: dict[str, list[str]] = {}
    for concept_set in inventory.concept_sets:
        for concept_key in concept_set.concepts:
            names = [concept_set.name]
            if concept_set.level:
                names.extend([concept_set.key, f"{concept_set.level}/{concept_set.name}"])
            set_names_by_ref.setdefault(f"concept:{concept_key}", []).extend(names)
    for concept in inventory.concepts:
        ref = f"{CONCEPT_REF_PREFIX}{concept.key}"
        if concept.decomposition is not None:
            decompositions[ref] = concept.decomposition
        support_only = ref in support_only_refs
        teaching = "targetable" if teaching_refs is None or ref in teaching_refs else "unassigned"
        kind = concept.kind
        concept_catalog[ref] = {
            "language": inventory.language,
            "kind": kind,
            "concept_key": concept.key,
            "skill": "",
            "skill_type": "",
            "concept": concept.text,
            "concept_pos": concept.pos or "",
            "concept_sense": concept.sense,
            "teaching": "support_only" if support_only else teaching,
            "support_only": support_only,
            "identity_key": "\0".join((concept.kind, *concept.identity)),
            "inventory_owned": True,
            "concept_sets": list(set_names_by_ref.get(ref, ())),
        }
    for skill in inventory.skills:
        for concept in skill.concepts:
            ref = f"{CONCEPT_REF_PREFIX}{skill.key}.{concept.key}"
            if concept.decomposition is not None:
                decompositions[ref] = concept.decomposition
            teaching = "targetable" if teaching_refs is None or ref in teaching_refs else "unassigned"
            concept_catalog[ref] = {
                "language": inventory.language,
                "kind": "skill",
                "concept_key": concept.key,
                "skill_key": skill.key,
                "skill": skill.name,
                "concept": concept.text,
                "skill_type": skill.type,
                "skill_description": skill.description or "",
                "concept_pos": concept.pos or "",
                "concept_sense": concept.sense or "",
                "teaching": teaching,
                "support_only": False,
                "identity_key": "\0".join((concept.kind, *concept.identity)),
                "inventory_owned": True,
                "realizes_concept": concept.realizes_concept or "",
                "concept_sets": list(set_names_by_ref.get(ref, ())),
            }
    if not decompositions:
        return concept_catalog
    resolver = CourseConceptReferenceResolver(inventory)
    for ref, decomposition in decompositions.items():
        entry = concept_catalog[ref]
        parts = decomposition_parts(entry["concept"], decomposition, resolver.resolve, ref)
        if parts:
            entry["components"] = [
                {
                    "ref": part.ref,
                    "surface": part.surface,
                    "start": part.start,
                    "end": part.end,
                }
                for part in parts if not part.expanded
            ]
            # Expanded parts have logical offsets, never source offsets. Keep
            # their identities separate for explicit teaching-target evidence.
            expanded = list(dict.fromkeys(part.ref for part in parts if part.expanded))
            if expanded:
                entry["expanded_component_refs"] = expanded
    return concept_catalog


def concept_decomposition_parts(
    inventory: TargetCourseInventory,
    concept_ref: str,
    resolver: CourseConceptReferenceResolver | None = None,
) -> tuple[ConceptDecompositionPart, ...]:
    """Resolve all components, including nested construction annotations.

    Ordinary parts use literal source offsets. Expanded decompositions preserve
    the named fillers and return logical offsets marked ``expanded``; catalog
    consumers must not interpret those offsets as source positions.
    """

    normalized_ref = normalize_course_concept_ref(concept_ref)
    concept = None
    if normalized_ref.startswith(CONCEPT_REF_PREFIX):
        key = normalized_ref.removeprefix(CONCEPT_REF_PREFIX)
        concept = next((item for item in inventory.concepts if item.key == key), None)
        if concept is None and "." in key:
            skill_key, concept_key = key.split(".", 1)
            skill = next((item for item in inventory.skills if item.key == skill_key), None)
            if skill is not None:
                concept = next((item for item in skill.concepts if item.key == concept_key), None)
    if concept is None:
        raise ValueError(f"Unknown Concept decomposition owner {concept_ref!r}")
    if resolver is None:
        resolver = CourseConceptReferenceResolver(inventory)
    return decomposition_parts(concept.text, concept.decomposition, resolver.resolve, normalized_ref)


def build_context_concept_catalog(context: Any) -> ConceptCatalog:
    return build_target_concept_catalog(context.target_inventory, context.target_teaching_refs)


def concept_audit_payload(ref: str, catalog: ConceptCatalog) -> str | dict[str, str]:
    """Render a human-readable target for semantic task and arc audits."""

    entry = catalog.get(ref)
    if entry is None or not ref.startswith(CONCEPT_REF_PREFIX):
        return ref
    payload = {
        "ref": ref,
        "kind": entry["kind"],
        "text": str(entry.get("concept") or ""),
    }
    for source, target in (("concept_sense", "sense"), ("concept_pos", "pos"), ("skill", "skill"), ("skill_type", "skill_type")):
        if entry.get(source):
            payload[target] = str(entry[source])
    return payload


def expand_same_identity_refs(refs: set[str], concept_catalog: ConceptCatalog) -> set[str]:
    expanded = set(refs)
    identity_keys = {concept_catalog[ref].get("identity_key", "") for ref in refs if ref in concept_catalog}
    if not identity_keys:
        return expanded
    for candidate_ref, entry in concept_catalog.items():
        if entry.get("identity_key", "") in identity_keys:
            expanded.add(candidate_ref)
    return expanded


def collect_annotations(nodes: list[str | AnnotationNode]) -> list[dict[str, str]]:
    annotations: list[dict[str, str]] = []
    for node in nodes:
        if isinstance(node, str):
            continue
        annotations.append(
            {
                "ref": node.ref,
                "surface": render_nodes(node.children),
            }
        )
        annotations.extend(collect_annotations(node.children))
    return annotations


def resolve_task_material_text_fields(
    text_value: object,
    annotated_text_value: object | None = None,
    *,
    context: str,
) -> ResolvedTaskMaterialText:
    """Resolve task material text fields to plain text plus annotation nodes."""

    errors: list[TaskMaterialTextError] = []
    has_annotated_text = isinstance(annotated_text_value, str) and bool(annotated_text_value.strip())
    has_text = isinstance(text_value, str) and bool(text_value.strip())

    if annotated_text_value is not None and not isinstance(annotated_text_value, str):
        return ResolvedTaskMaterialText(
            "",
            "",
            [],
            (TaskMaterialTextError("annotated_text_not_string", f"{context}.annotated_text must be a string when present"),),
        )

    if has_annotated_text:
        assert isinstance(annotated_text_value, str)
        try:
            parsed_nodes = parse_annotated_text(annotated_text_value)
        except ValueError as error:
            return ResolvedTaskMaterialText("", "", [], (TaskMaterialTextError("annotation_parse_error", str(error)),))
        plain_text = render_nodes(parsed_nodes)
        if text_value is not None:
            if not isinstance(text_value, str):
                errors.append(TaskMaterialTextError("text_not_string", f"{context}.text must be a string when present"))
            elif text_value != plain_text:
                errors.append(
                    TaskMaterialTextError(
                        "text_annotated_text_mismatch",
                        f"{context}.text must match {context}.annotated_text after stripping annotations",
                    )
                )
        return ResolvedTaskMaterialText(plain_text, annotated_text_value, parsed_nodes, tuple(errors))

    if not has_text:
        return ResolvedTaskMaterialText(
            "",
            "",
            [],
            (TaskMaterialTextError("text_empty", f"{context}.text or {context}.annotated_text must be a non-empty string"),),
        )

    assert isinstance(text_value, str)
    try:
        parsed_nodes = parse_annotated_text(text_value)
    except ValueError:
        return ResolvedTaskMaterialText(
            "",
            "",
            [],
            (
                TaskMaterialTextError(
                    "annotated_text_required",
                    f"{context}.text is plain learner-facing text; provide {context}.annotated_text or use an authoring tool that auto-annotates it",
                ),
            ),
        )

    annotations = collect_annotations(parsed_nodes)
    if not annotations:
        return ResolvedTaskMaterialText(
            "",
            "",
            [],
            (
                TaskMaterialTextError(
                    "annotated_text_required",
                    f"{context}.text is plain learner-facing text; provide {context}.annotated_text or use an authoring tool that auto-annotates it",
                ),
            ),
        )
    return ResolvedTaskMaterialText(render_nodes(parsed_nodes), text_value, parsed_nodes)


def find_repo_root(start_path: Path) -> Path:
    current = start_path.resolve()
    for path in (current, *current.parents):
        if (path / ".git").exists() or (path / "pyproject.toml").exists():
            return path
    return current
