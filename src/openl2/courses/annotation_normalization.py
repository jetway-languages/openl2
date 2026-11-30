"""Elide literal children already declared by a Concept's decomposition.

Keep slot fillers and explicit nonliteral realizations. This changes annotation
spelling, never the represented text or the Concept's decomposition contract.
"""

from __future__ import annotations

from .annotation_matches import annotation_literal_realizations, annotation_placeholder_ranges
from .annotation_syntax import AnnotationNode, parse_annotated_text, render_annotated_nodes, render_nodes
from .learning_units import project_literal_range
from .task_material_text import build_target_concept_catalog


class AnnotationNormalizer:
    def __init__(self, inventory):
        self.catalog = build_target_concept_catalog(inventory, set())

    def normalize(self, annotation: str) -> str:
        def visit(nodes):
            result = []
            for node in nodes:
                if isinstance(node, str):
                    result.append(node)
                    continue
                entry = self.catalog.get(node.ref, {})
                citation = entry.get("concept", "")
                surface = render_nodes(node.children)
                literal_realizations = annotation_literal_realizations(node, self.catalog)
                protected = []
                cursor = 0
                for child in node.children:
                    end = cursor + len(render_nodes([child]))
                    if isinstance(child, AnnotationNode):
                        protected.append((cursor, end))
                    cursor = end
                slots = annotation_placeholder_ranges(
                    citation,
                    surface,
                    protected_ranges=tuple(protected),
                    language=entry.get("language", ""),
                    literal_realizations=literal_realizations,
                )
                children = []
                cursor = 0
                for child in node.children:
                    end = cursor + len(render_nodes([child]))
                    replacement = visit([child]) if isinstance(child, AnnotationNode) else [child]
                    removable = False
                    if isinstance(child, AnnotationNode) and slots is not None:
                        in_slot = any(cursor < b and end > a for a, b in slots)
                        changed_literal = any(
                            (part.surface_start, part.surface_end) == (cursor, end)
                            and citation[part.citation_start : part.citation_end].casefold() != render_nodes(child.children).casefold()
                            for part in literal_realizations
                        )
                        removable = (
                            not in_slot
                            and not changed_literal
                            and any(
                                component["ref"] == child.ref
                                and project_literal_range(
                                    citation,
                                    surface,
                                    component["start"],
                                    component["end"],
                                    language=entry.get("language", ""),
                                    literal_realizations=literal_realizations,
                                )
                                == (cursor, end)
                                for component in entry.get("components", ())
                            )
                        )
                    if removable:
                        children.extend(replacement[0].children)
                    else:
                        children.extend(replacement)
                    cursor = end
                result.append(AnnotationNode(node.ref, children))
            return result

        previous = annotation
        while True:
            current = render_annotated_nodes(visit(parse_annotated_text(previous)))
            if current == previous:
                return current
            previous = current


def literal_component_evidence(nodes, catalog):
    """Expose declared literal leaves to occurrence and dependency matching.

    These nodes are validation evidence, never newly authored annotations or
    independent teaching credit. Constructors still need their own full checks.
    """

    def insert(nodes, start, end, ref):
        cursor = 0
        result = []
        for node in nodes:
            text = render_nodes([node])
            stop = cursor + len(text)
            if cursor <= start and end <= stop:
                if isinstance(node, str):
                    result.extend(
                        [text[: start - cursor], AnnotationNode(ref, [text[start - cursor : end - cursor]]), text[end - cursor :]]
                    )
                elif cursor == start and stop == end:
                    result.append(node)  # Never replace an author's selected identity.
                else:
                    result.append(AnnotationNode(node.ref, insert(node.children, start - cursor, end - cursor, ref)))
            else:
                result.append(node)
            cursor = stop
        return result

    result = []
    for node in nodes:
        if isinstance(node, str):
            result.append(node)
            continue
        children = literal_component_evidence(node.children, catalog)
        entry = catalog.get(node.ref, {})
        surface = render_nodes(node.children)
        realizations = annotation_literal_realizations(node, catalog)
        for component in entry.get("components", ()):
            if "<" in catalog.get(component["ref"], {}).get("concept", ""):
                continue
            projected = project_literal_range(
                entry.get("concept", ""),
                surface,
                component["start"],
                component["end"],
                language=entry.get("language", ""),
                literal_realizations=realizations,
            )
            if projected:
                children = insert(children, *projected, component["ref"])
        result.append(AnnotationNode(node.ref, children))
    return result
