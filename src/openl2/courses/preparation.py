"""Separate prior teaching requirements from fixed-component decomposition."""

from .annotation_syntax import parse_annotated_text, render_annotated_nodes
from .annotation_validation import validate_annotation
from .concept_occurrences import ConceptOccurrence, resolve_occurrence
from .construction_matching import Resolver
from .linguistic_analysis import TextAnalyzer


class PreparationSession:
    """Reuse one immutable inventory snapshot while planning a level."""

    def __init__(self, inventory, level=None):
        self.inventory = inventory
        self.level = level
        self.matcher = Resolver.from_inventory(inventory, TextAnalyzer(inventory.language), level)
        self.cache = {}

    def refs(self, payload):
        return payload_preparation_refs(
            self.inventory, payload, level=self.level, _matcher=self.matcher, _cache=self.cache,
        )


def material_preparation_refs(inventory, annotation, *, level=None, _matcher=None):
    return set(validate_annotation(inventory, annotation, level=level, _matcher=_matcher, _preparation_only=True).preparation_refs)


def payload_preparation_refs(inventory, payload, *, level=None, _matcher=None, _cache=None):
    # One lesson/payload shares immutable definitions. Do not rebuild the whole
    # track's chart grammar for each sentence or cache it across source edits.
    if _matcher is None:
        _matcher = Resolver.from_inventory(inventory, TextAnalyzer(inventory.language), level)
    if _cache is None:
        _cache = {}
    refs = set()
    if isinstance(payload, list):
        for value in payload:
            refs.update(payload_preparation_refs(inventory, value, level=level, _matcher=_matcher, _cache=_cache))
    elif isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"annotated_text", "expect_annotated_text"} and value:
                try:
                    if value not in _cache:
                        _cache[value] = frozenset(material_preparation_refs(inventory, value, level=level, _matcher=_matcher))
                    refs.update(_cache[value])
                except ValueError:
                    continue  # Source validators report malformed material.
            elif key == "concept_occurrences":
                annotation = payload.get("expect_annotated_text") or payload.get("annotated_text")
                if annotation:
                    for record in value:
                        try:
                            selected, _ = resolve_occurrence(parse_annotated_text(annotation), ConceptOccurrence.model_validate(record))
                            selected_annotation = render_annotated_nodes([selected])
                            if selected_annotation not in _cache:
                                _cache[selected_annotation] = frozenset(material_preparation_refs(
                                    inventory, selected_annotation, level=level, _matcher=_matcher))
                            refs.update(_cache[selected_annotation])
                        except ValueError:
                            continue  # Full source validation reports invalid selections.
            elif isinstance(value, (dict, list)):
                refs.update(payload_preparation_refs(inventory, value, level=level, _matcher=_matcher, _cache=_cache))
    return refs
