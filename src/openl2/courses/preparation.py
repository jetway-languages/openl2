"""Separate prior teaching requirements from fixed-component decomposition."""

from .analysis_store import AnalysisStore, TextLocation
from .annotation_syntax import parse_annotated_text, render_annotated_nodes
from .annotation_validation import validate_annotation
from .build_session import build_read
from .concept_occurrences import ConceptOccurrence, resolve_occurrence
from .construction_matching import Resolver
from .construction_providers import ProviderGraph
from .context import LevelContext, resolve_course_root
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


def dependency_evidence(
    context: LevelContext,
    *,
    address: TextLocation | None,
    text: str,
    annotated_text: str | None,
    concept_occurrences: list[ConceptOccurrence] | None = None,
    required: set[str] | None = None,
) -> tuple[dict[str, str], set[int]]:
    """Get verified skill surfaces and covered literal offsets for this occurrence.

    The compiler and the exercise validator must use the same addressed facts.
    Declaring a target alone is insufficient to establish a pattern match.
    """
    if context.target_inventory is None or not annotated_text or not text:
        return {}, set()
    def load_evidence():
        graph = ProviderGraph(context.target_inventory, context.level)
        base_matcher = Resolver.from_inventory(
            context.target_inventory,
            TextAnalyzer(context.language),
            context.level,
            _graph=graph,
        )
        return graph, base_matcher, AnalysisStore(resolve_course_root(context.level_dir))

    graph, base_matcher, store = build_read(
        "dependency_evidence", (context.level_dir, context.level, id(context.target_inventory)), load_evidence,
    )
    if not graph.dependency_definitions:
        return {}, set()
    analysis = store.resolve(context.language, text, address).analysis
    if analysis is None:
        return {}, set()
    try:
        result = validate_annotation(
            context.target_inventory,
            annotated_text,
            level=context.level,
            validation_closure=context.validation_closure,
            analysis=analysis,
            required=required,
            concept_occurrences=concept_occurrences,
            _matcher=base_matcher.with_analyzer(TextAnalyzer(context.language, [analysis])),
        )
    except ValueError:
        return {}, set()
    surfaces: dict[str, str] = {}
    literal_offsets: set[int] = set()
    for match in result.dependency_matches:
        defn = graph.definition(match.concept_ref)
        selected = [b for b in match.bindings if b.role in defn.practice]
        surface = " ".join(b.text for b in sorted(selected, key=lambda item: item.start))
        surfaces.setdefault(match.concept_ref, surface)
        if not defn.roles:
            continue
        for binding in match.bindings:
            if binding.concept_ref is None and not defn.roles.get(binding.role, "").startswith("<"):
                literal_offsets.update(range(binding.start, binding.end))
    return surfaces, literal_offsets
