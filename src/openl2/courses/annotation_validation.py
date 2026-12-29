"""Typed annotation proposals and validation share one language-independent tree."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Collection
from functools import lru_cache
from hashlib import sha256
from itertools import product
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .annotation_matches import occurrence_coverage
from .annotation_normalization import AnnotationNormalizer, literal_component_evidence
from .annotation_syntax import AnnotationNode, annotation_spans, render_annotated_nodes
from .check_findings import UncheckedCheck
from .compiler_cache import compiler_revision, fingerprint
from .composition_diagnostics import CompositionEvidence, composition_evidence, merge_composition_evidence
from .concept_occurrences import ConceptOccurrence, resolve_occurrence
from .construction_matching import (
    CHART_ITERATION_LIMIT,
    CHART_SPAN_LIMIT,
    POS,
    SOLUTION_LIMIT,
    Node,
    Resolver,
    dependency_head,
    lexical_citation_head,
    literal_key,
    node_annotation_spans,
)
from .construction_providers import QUOTATION_PAIRS, SLOTS, ProviderGraph, quotation_marks
from .course_project import OPEN_CLOSURE, STRICT_CLOSURE
from .dependency_patterns import (
    DependencyMatch,
    StructuralDependencyMatch,
    agrees_with_selected_frame,
    dependency_coverage_issues,
    explain_dependency_failure,
    match_covered_edges,
    match_dependencies,
    requires_external_attachment,
    structural_dependency_matches,
    supports_occurrence,
    ud_pos_constraint,
    uses_ud_pos_roles,
)
from .inventory_models import TargetCourseInventory
from .japanese_word_forms import japanese_inflection
from .kaist import predicate_citation
from .learning_units import english_literal_pattern, is_unrealized_literal_alternative, literal_spelling_pattern, project_literal_range
from .linguistic_analysis import AnalysisToken, LinguisticAnalysis, TextAnalyzer, project_analysis, transcription_pauses
from .matching_diagnostics import MatchDiagnostic, explain_no_match, explain_teaching
from .surface_alignment import (
    chart_markup,
    expand_decomposition,
    expanded_analysis,
    interpreted_analysis,
    project_aligned_annotation,
    surface_findings,
    surface_space_boundaries,
)
from .task_material_text import parse_annotated_text, render_nodes
from .word_form_evidence import (
    annotated_stem_evidence,
    declension_evidence,
    french_determined_noun,
    italian_cardinal_evidence,
    portuguese_agreement_evidence,
    portuguese_feminine_modifier,
    portuguese_pronominal_head,
    separable_evidence,
    spanish_ordinal_evidence,
    spanish_pronominal_evidence,
    verb_phrase_evidence,
)


class AnnotationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    message: str
    concept_refs: list[str] = Field(default_factory=list)
    provider: str | None = None
    start: int | None = None
    end: int | None = None


class AnnotationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dependency_matches: list[DependencyMatch] = Field(default_factory=list)
    structural_matches: list[StructuralDependencyMatch] = Field(default_factory=list, exclude_if=lambda v: not v)
    annotated_text: str
    concept_refs: list[str]
    issues: list[AnnotationIssue] = Field(default_factory=list)
    unchecked: list[str] = Field(default_factory=list, description="Compatibility display strings; use unchecked_checks for classification.")
    unchecked_checks: list[UncheckedCheck] = Field(default_factory=list)
    preparation_refs: list[str] = Field(default_factory=list)
    equivalent_annotations: list[str] = Field(default_factory=list, exclude_if=lambda v: not v,
        description="Other validated bracket spellings of this same reading.")
    candidate_id: str = ""
    score: int = 0
    composition: CompositionEvidence | None = None

    def dependency_issues(self) -> list[AnnotationIssue]:
        """Dependency proof added to courses whose slot/preparation checks use the legacy validator."""
        matched = {match.concept_ref for match in self.dependency_matches}
        return [issue for issue in self.issues if
                issue.code in {"dependency_analysis_missing", "unmatched_dependency", "dependency_pattern_unresolved"}
                or (issue.code in {"unprepared_concept", "untaught_prerequisite"} and matched.intersection(issue.concept_refs))]


class AnnotationProposals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    inventory_revision: str
    state: Literal["unique", "ambiguous", "unresolved"]
    candidates: list[AnnotationCandidate]
    valid_candidate_count: int = Field(default=0, ge=0)
    rejected_candidate_count: int = Field(default=0, ge=0)
    automatic_candidate_id: str | None = None
    diagnostics: list[str] = Field(default_factory=list)
    partial_dependency_matches: list[DependencyMatch] = Field(default_factory=list, description=(
        "Possible local role bindings when no whole reading exists. Alternatives may use different senses. "
        "These cannot be selected as a sentence or establish preparation."
    ))
    match_diagnostics: list[MatchDiagnostic] = Field(default_factory=list)
    search_truncated: bool = False
    search_limit: int = SOLUTION_LIMIT
    chart_span_limit: int = CHART_SPAN_LIMIT
    chart_iteration_limit: int = CHART_ITERATION_LIMIT
    experimental_root_state: Literal["unique", "ambiguous", "unresolved", "not_checked"] = "not_checked"
    valid_connected_candidate_count: int = Field(default=0, ge=0)



def reject_stale_analysis(proposals: AnnotationProposals) -> None:
    """Stale addressed corrections cannot supply valid candidates on any surface."""
    for candidate in proposals.candidates:
        candidate.issues.append(AnnotationIssue(code="stale_analysis", message="Replace the stale fact correction explicitly"))
    proposals.partial_dependency_matches.clear()
    proposals.state = "unresolved"
    proposals.valid_candidate_count = 0
    proposals.rejected_candidate_count = len(proposals.candidates)
    proposals.automatic_candidate_id = None
    proposals.experimental_root_state = "unresolved"
    proposals.valid_connected_candidate_count = 0

def classify_annotation_candidates(
    candidates: list[AnnotationCandidate],
    *,
    search_truncated: bool = False,
) -> Literal["unique", "ambiguous", "unresolved"]:
    """Classify passing annotations; retain rejected alternatives for inspection.

    Missing optional facts are unchecked, not rejection. Ranking has no vote.
    A bounded search cannot certify that its sole passing candidate is unique.
    """
    count = sum(not candidate.issues for candidate in candidates)
    if not count:
        return "unresolved"
    return "unique" if count == 1 and not search_truncated else "ambiguous"


def inventory_revision(inventory: TargetCourseInventory) -> str:
    return sha256(json.dumps(inventory.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=24)
def _teaching_digest(refs: frozenset[str]) -> str:
    # One lesson can check hundreds of sentences against the same vocabulary.
    # Cache by value because preparation sets may grow between exercises.
    return fingerprint(sorted(refs))


def validation_context(analysis, prepared, required, previously_taught, occurrences):
    return fingerprint([analysis.model_dump(mode="json") if analysis else None,
                        *(_teaching_digest(frozenset(refs)) if refs is not None else None
                          for refs in (prepared, required, previously_taught)),
                        [c.model_dump(mode="json") for c in occurrences]])


def _markup(text, tokens, nodes, analysis=None):
    return chart_markup(text, tokens, nodes, analysis)


def selected_composition(inventory, annotated_text, *, matcher, analysis=None):
    """Recover the authored proof without validating unrelated interpretations.

    The chart/search limits stay identical to proposal generation. Missing
    retained evidence is still unresolved; this never substitutes another tree.
    """
    analysis = interpreted_analysis(inventory.language, analysis)
    normalizer = getattr(matcher.graph, "_annotation_normalizer", None)
    if normalizer is None:
        normalizer = AnnotationNormalizer(inventory)
        matcher.graph._annotation_normalizer = normalizer
    selected = normalizer.normalize(annotated_text)
    text = render_nodes(parse_annotated_text(annotated_text))
    result = matcher.resolve(text, include_chart=True)
    evidence = None
    for roots in result["solutions"]:
        if normalizer.normalize(_markup(text, result["tokens"], roots, analysis)) != selected:
            continue
        current = composition_evidence(text, result["tokens"], roots, inventory.language, analysis)
        evidence = merge_composition_evidence(evidence, current) if evidence else current
    return selected, evidence


def _distinct_readings(candidates):
    """Ignore a wrapper only when the same local role bindings independently recover it."""
    readings = {}
    for candidate in candidates:
        matches = candidate.dependency_matches
        if candidate.issues or not matches:
            readings[candidate.candidate_id] = candidate
            continue
        tree = parse_annotated_text(candidate.annotated_text)
        wrappers = set()
        for start, end, node in annotation_spans(tree):
            if not any(isinstance(child, AnnotationNode) for child in node.children):
                continue
            bindings = [m.bindings for m in matches if m.concept_ref == node.ref and
                        min(b.start for b in m.bindings) == start and max(b.end for b in m.bindings) == end]
            if len(bindings) != 1:
                continue
            roles = bindings[0]
            direct_children = {id(child) for child in node.children if isinstance(child, AnnotationNode)}
            bound = {(b.start, b.end, b.concept_ref) for b in roles}
            if any((a, b, c.ref) not in bound for a, b, c in annotation_spans(node.children, start)
                   if id(c) in direct_children):
                continue
            # Keep fixed material, attachments and nested choices that the roles cannot explain.
            if all(ch.isspace() or any(b.start <= i < b.end for b in roles)
                   for i, ch in enumerate(render_nodes(node.children), start)):
                wrappers.add(id(node))

        def residual(nodes):
            parts = []
            for node in nodes:
                if isinstance(node, str):
                    parts.append(node)
                elif id(node) in wrappers:
                    parts.extend(residual(node.children))
                else:
                    parts.append(AnnotationNode(node.ref, residual(node.children)))
            return parts

        key = (render_annotated_nodes(residual(tree)), tuple(sorted(m.model_dump_json() for m in matches)),
               tuple(candidate.concept_refs), tuple(candidate.preparation_refs), tuple(candidate.unchecked_checks))
        previous = readings.get(key)
        if previous is None:
            readings[key] = candidate
        else:
            # Keep a connected representative, then prefer the explicitly credited construction.
            best, other = sorted((previous, candidate), key=lambda c: (
                c.composition.state != "connected", -c.annotated_text.count("](concept:"), c.annotated_text))
            best.equivalent_annotations.extend([other.annotated_text, *other.equivalent_annotations])
            best.composition = merge_composition_evidence(best.composition, other.composition)
            readings[key] = best
    return list(readings.values())


def _partial_dependency_matches(matcher, analysis, chart):
    """Inspect a locally composed phrase against the original sentence's dependency edges."""
    if not analysis or not matcher.graph.dependency_definitions:
        return []
    found = {}
    doc = matcher.nlp(analysis.text)
    token_spans = {(chart["tokens"][a]["start"], chart["tokens"][b - 1]["end"]): (a, b)
                   for (a, b), bucket in chart["chart"].items() if bucket}
    for (a, b), nodes in chart["chart"].items():
        for node in nodes:
            definition = matcher.graph.dependency_definitions.get(node.ref)
            if not definition or not node.bindings:
                continue
            occurrences = set(node_annotation_spans(node, doc))
            # Limit provider lookups to the local derivation. Token indices and
            # dependency heads still refer to the full, unmodified sentence.
            spans = {(start, end) for start, end, _ in occurrences}
            indices = [token_spans[span] for span in spans if span in token_spans]
            local = {"tokens": chart["tokens"], "chart": {k: chart["chart"][k] for k in indices}}
            for match in match_dependencies(node.ref, definition, matcher, analysis, local, occurrences):
                if all(doc[a].idx <= role.start and role.end <= doc[b - 1].idx + len(doc[b - 1].text) for role in match.bindings):
                    found[match.model_dump_json()] = match
    # Also run chart-free UD-POS-backed dependency definitions against leaf lexical occurrences.
    leaf_occurrences: set[tuple[int, int, str]] = set()
    for (a, b), nodes in chart["chart"].items():
        if b - a == 1:
            for node in nodes:
                if node.ref in matcher.graph.concepts:
                    leaf_occurrences.add((doc[a].idx, doc[b - 1].idx + len(doc[b - 1].text), node.ref))
    for ref, definition in matcher.graph.dependency_definitions.items():
        if uses_ud_pos_roles(definition):
            for match in match_dependencies(ref, definition, matcher, analysis, None, leaf_occurrences):
                found[match.model_dump_json()] = match
    return [found[key] for key in sorted(found)]


def _dependency_literal_words(matcher) -> set[str]:
    literals: set[str] = set()
    for defn in matcher.graph.dependency_definitions.values():
        for value in (defn.roles or {}).values():
            if not value.startswith("<"):
                for word in value.casefold().replace("’", "'").split("/"):
                    if word:
                        literals.add(word)
    return literals


_OPEN_WORLD_POS_MAP = {
    "noun": frozenset({"NOUN"}),
    "proper_noun": frozenset({"PROPN"}),
    "verb": frozenset({"VERB", "AUX"}),
    "auxiliary": frozenset({"AUX", "VERB"}),
    "adjective": frozenset({"ADJ"}),
    "adverb": frozenset({"ADV", "SCONJ"}),
    "pronoun": frozenset({"PRON", "DET"}),
    "determiner": frozenset({"DET"}),
    "preposition": frozenset({"ADP"}),
    "conjunction": frozenset({"CCONJ", "SCONJ"}),
    "interjection": frozenset({"INTJ"}),
    "numeral": frozenset({"NUM"}),
    "particle": frozenset({"PART"}),
}


def _open_world_ud_candidate_sets(result, matcher, analysis=None, *, max_combinations: int = 32):
    """Build bounded lexical/chunk node combinations, preserving multi-sense and bare-literal readings."""
    spans: list[tuple[int, int, list]] = []
    pos_by_start = {t.start: t.pos for t in analysis.tokens} if analysis else {}
    tokens = result["tokens"]
    for (start, end), nodes in sorted(result["chart"].items(), key=lambda item: (item[0][0], -(item[0][1] - item[0][0]))):
        if any(start < prev_end and prev_start < end for prev_start, prev_end, _ in spans):
            continue
        tok_pos = pos_by_start.get(tokens[start]["start"]) if end - start == 1 else None
        eligible = []
        seen_refs: set[str] = set()
        for node in nodes:
            defn = matcher.graph.concepts.get(node.ref)
            is_bare_word_skill = (
                defn is not None
                and defn.kind == "skill"
                and not SLOTS.search(defn.text)
                and getattr(defn, "pattern", None) is None
                and " " not in defn.text.strip()
            )
            is_morphology_wrapper = (
                defn is not None
                and defn.kind == "skill"
                and getattr(defn, "pattern", None) is None
                and len(getattr(node, "bindings", ())) == 1
                and node.bindings[0][2].start == node.start
                and node.bindings[0][2].end == node.end
                and matcher.graph.concepts.get(node.bindings[0][2].ref) is not None
                and matcher.graph.concepts[node.bindings[0][2].ref].kind == "lexical"
            )
            if (
                defn is not None
                and (defn.kind in {"lexical", "communicative_expression"} or is_bare_word_skill or is_morphology_wrapper)
                and node.ref not in seen_refs
            ):
                pos_defn = matcher.graph.concepts[node.bindings[0][2].ref] if is_morphology_wrapper else defn
                c_pos = getattr(pos_defn, "pos", None)
                allowed = _OPEN_WORLD_POS_MAP.get(str(getattr(c_pos, "value", c_pos)).casefold()) if c_pos else None
                if tok_pos and allowed is not None and tok_pos not in allowed:
                    continue
                seen_refs.add(node.ref)
                eligible.append(node)
        if eligible:
            spans.append((start, end, eligible))
    if not spans:
        return []
    spans.sort(key=lambda item: (item[0], item[1]))
    literal_words = _dependency_literal_words(matcher)
    choices = []
    for start, end, eligible in spans:
        span_choices: list = list(eligible)
        if (
            end - start == 1
            and tokens[start]["text"].casefold().replace("’", "'") in literal_words
            and not any(
                matcher.graph.concepts.get(n.ref) is not None
                and matcher.graph.concepts[n.ref].kind == "skill"
                for n in eligible
            )
        ):
            span_choices.append(None)
        choices.append(span_choices)
    combos = []
    for combo in product(*choices):
        picked = [node for node in combo if node is not None]
        if picked:
            combos.append(picked)
        if len(combos) >= max_combinations:
            break
    return combos


def _markup_open_world(text: str, tokens: list[dict], nodes, normalizer) -> str:
    """Render bracket annotations for lexical/chunk/morphology nodes, leaving UD literals bare."""
    pieces = []
    cursor = 0
    for node in nodes:
        start = tokens[node.start]["start"]
        end = tokens[node.end - 1]["end"]
        if start < cursor:
            continue
        pieces.append(text[cursor:start])
        bindings = getattr(node, "bindings", ())
        if len(bindings) == 1 and bindings[0][2].start == node.start and bindings[0][2].end == node.end:
            child = bindings[0][2]
            pieces.append(f"[[{text[start:end]}]({child.ref})]({node.ref})")
        else:
            pieces.append(f"[{text[start:end]}]({node.ref})")
        cursor = end
    pieces.append(text[cursor:])
    return normalizer.normalize("".join(pieces))


def propose_annotations(
    inventory: TargetCourseInventory,
    text: str,
    *,
    validation_closure: Literal["strict", "open"] = STRICT_CLOSURE,
    level: str | None = None,
    analysis: LinguisticAnalysis | None = None,
    prepared: set[str] | None = None,
    required: set[str] | None = None,
    previously_taught: set[str] | None = None,
    concept_occurrences: tuple[ConceptOccurrence, ...] = (),
    _matcher: Resolver | None = None,
) -> AnnotationProposals:
    analysis = interpreted_analysis(inventory.language, analysis)
    if analysis is not None and analysis.text != text:
        raise ValueError("Analysis text differs from requested material")
    analyzer = TextAnalyzer(inventory.language, [analysis] if analysis else [])
    matcher = _matcher or Resolver.from_inventory(inventory, analyzer, level)
    result = matcher.resolve(text, include_chart=True)
    normalizer = getattr(matcher.graph, "_annotation_normalizer", None)
    if normalizer is None:
        normalizer = AnnotationNormalizer(inventory)
        matcher.graph._annotation_normalizer = normalizer
    candidates = []
    context_fingerprint = validation_context(analysis, prepared, required, previously_taught, concept_occurrences)
    seen = {}
    alignment_diagnostics = set()
    for nodes in result["solutions"]:
        try:
            annotated = normalizer.normalize(_markup(text, result["tokens"], nodes, analysis))
        except ValueError as error:
            alignment_diagnostics.add(f"Alignment requires explicit occurrence annotations: {error}")
            continue
        evidence = composition_evidence(text, result["tokens"], nodes, inventory.language, analysis)
        if annotated in seen:
            previous = seen[annotated]
            previous.composition = merge_composition_evidence(previous.composition, evidence)
            continue
        candidate = validate_annotation(
            inventory,
            annotated,
            validation_closure=validation_closure,
            level=level,
            analysis=analysis,
            prepared=prepared,
            required=required,
            previously_taught=previously_taught,
            concept_occurrences=concept_occurrences,
            _matcher=matcher,
            _component_chart=result,
            _context_fingerprint=context_fingerprint,
        )
        candidate.candidate_id = sha256(annotated.encode()).hexdigest()[:24]
        candidate.score = sum((node.end - node.start) ** 2 + (2 if node.bindings else 0) for node in nodes)
        candidate.composition = evidence
        seen[annotated] = candidate
        candidates.append(candidate)
    if not candidates and analysis is not None and matcher.graph.dependency_definitions:
        any_complete = False
        for ud_nodes in _open_world_ud_candidate_sets(result, matcher, analysis):
            annotated = _markup_open_world(text, result["tokens"], ud_nodes, normalizer)
            if annotated in seen:
                continue
            candidate = validate_annotation(
                inventory,
                annotated,
                validation_closure=validation_closure,
                level=level,
                analysis=analysis,
                prepared=prepared,
                required=required,
                previously_taught=previously_taught,
                concept_occurrences=concept_occurrences,
                _matcher=matcher,
                _component_chart=result,
                _context_fingerprint=context_fingerprint,
            )
            if candidate.dependency_matches or not candidate.issues:
                has_unexplained = any(
                    i.code in {"uncovered_text", "unmatched_dependency", "dependency_analysis_missing"}
                    for i in candidate.issues
                )
                evidence = composition_evidence(text, result["tokens"], ud_nodes, inventory.language, analysis)
                if not has_unexplained and candidate.dependency_matches:
                    evidence = evidence.model_copy(
                        update={"state": "connected", "disconnected_sentences": [], "connected_parse_count": 1}
                    )
                    any_complete = True
                candidate.candidate_id = sha256(annotated.encode()).hexdigest()[:24]
                candidate.score = sum((node.end - node.start) ** 2 for node in ud_nodes) + len(candidate.dependency_matches) * 4
                candidate.composition = evidence
                seen[annotated] = candidate
                candidates.append(candidate)
        if any_complete:
            result["uncovered"] = []
    diagnostics = [f"Uncovered: {t['text']}" for t in result["uncovered"]]
    diagnostics.extend(result["diagnostics"].get("alignment_errors", ()))
    diagnostics.extend(sorted(alignment_diagnostics))
    provider_errors = set()
    for template_ref, parts in matcher.templates.items():
        for part in parts:
            if part[0] == "slot":
                try:
                    matcher.candidates(matcher.slot_provider(template_ref, part[1]))
                except ValueError as error:
                    provider_errors.add(str(error))
    diagnostics.extend(sorted(provider_errors)[:10])
    if len(provider_errors) > 10:
        diagnostics.append(f"{len(provider_errors) - 10} further provider defects; inspect inventory validation")
    if result["diagnostics"]["truncated"]:
        diagnostics.append("Candidate search reached a limit; manual/LLM annotation required")
    candidates = _distinct_readings(candidates)
    valid = [candidate for candidate in candidates if not candidate.issues]
    state = classify_annotation_candidates(candidates, search_truncated=result["diagnostics"]["truncated"])
    connected = [candidate for candidate in valid if candidate.composition.state == "connected"]
    supported = inventory.language.split("-")[0] in {"en", "fr", "de", "zh"}
    root_state = ("unresolved" if not connected else "unique" if len(connected) == 1 and not result["diagnostics"]["truncated"]
                  else "ambiguous") if supported else "not_checked"
    return AnnotationProposals(
        text=text,
        inventory_revision=matcher.inventory_revision,
        state=state,
        candidates=candidates,
        valid_candidate_count=len(valid),
        rejected_candidate_count=len(candidates) - len(valid),
        automatic_candidate_id=valid[0].candidate_id if state == "unique" else None,
        diagnostics=diagnostics,
        partial_dependency_matches=[] if valid else _partial_dependency_matches(matcher, analysis, result),
        match_diagnostics=(explain_no_match(matcher, result, prepared) if not candidates else
                           explain_teaching(matcher.graph, candidates) if not valid else []),
        search_truncated=result["diagnostics"]["truncated"],
        experimental_root_state=root_state,
        valid_connected_candidate_count=len(connected),
    )


def validate_annotation(
    inventory: TargetCourseInventory,
    annotated_text: str,
    *,
    validation_closure: Literal["strict", "open"] = STRICT_CLOSURE,
    level: str | None = None,
    analysis: LinguisticAnalysis | None = None,
    prepared: set[str] | None = None,
    required: set[str] | None = None,
    previously_taught: set[str] | None = None,
    _matcher: Resolver | None = None,
    _component_chart: dict | None = None,
    _preparation_only: bool = False,
    concept_occurrences: tuple[ConceptOccurrence, ...] = (),
    _realization_context: tuple[str, ...] = (),
    _root_expected: tuple[str, ...] = (),
    _reflexive_heads: tuple[tuple[int, int], ...] = (),
    _logical_analysis: bool = False,
    _context_fingerprint: str | None = None,
    _fragment: bool = False,
) -> AnnotationCandidate:
    matcher = _matcher or Resolver.from_inventory(inventory, TextAnalyzer(inventory.language, [analysis] if analysis else [], logical=_logical_analysis), level)
    chart_key = getattr(_component_chart, "cache_key", None) if _component_chart is not None and "chart" in _component_chart else None
    cacheable = _component_chart is None or chart_key is not None
    matcher_context = chart_key or fingerprint([matcher.linguistic, matcher.use_decomposition,
        getattr(matcher.nlp, "language", ""), getattr(matcher.nlp, "logical", False),
        {text: facts.model_dump(mode="json") for text, facts in getattr(matcher.nlp, "analyses", {}).items()}]) if cacheable else None
    if validation_closure not in {STRICT_CLOSURE, OPEN_CLOSURE}:
        raise ValueError(f"Unknown course closure policy: {validation_closure!r}")
    check_dependencies = validation_closure == STRICT_CLOSURE and not _fragment and not _preparation_only
    key = fingerprint([compiler_revision(), matcher.cache_namespace, annotated_text, matcher_context,
                       _context_fingerprint or validation_context(analysis, prepared, required, previously_taught, concept_occurrences),
                       _preparation_only, _realization_context, _root_expected, _logical_analysis, check_dependencies,
                       _fragment]) if cacheable else None
    if cacheable and _reflexive_heads:
        key = fingerprint([key, _reflexive_heads])
    cached = matcher.compiler_cache.get("validation", key) if cacheable else None
    if cached is not None:
        try:
            return AnnotationCandidate.model_validate(cached)
        except ValidationError:
            # An unreadable optional artifact must never block a fresh proof.
            pass
    result = _validate_annotation(
        inventory, annotated_text, level=level, analysis=analysis, prepared=prepared, required=required,
        previously_taught=previously_taught, _matcher=matcher, _component_chart=_component_chart,
        _preparation_only=_preparation_only, concept_occurrences=concept_occurrences,
        _realization_context=_realization_context, _root_expected=_root_expected, _logical_analysis=_logical_analysis,
        _check_dependencies=check_dependencies, _fragment=_fragment, _reflexive_heads=_reflexive_heads,
    )
    if cacheable:
        matcher.compiler_cache.put("validation", key, result.model_dump(mode="json"))
    return result


def _has_inflection_evidence(token: AnalysisToken, lemmas: Collection[str], pos: str | None, language: str = "") -> bool:
    """A lemma identifies the lexeme. A form feature must also explain the change."""
    if not token.lemma or literal_key(token.lemma) not in lemmas:
        return False
    # Dutch omits the stress mark on the initial capital of één. The
    # remaining accent and numeral analysis distinguish Eén from the article.
    if language == "nl" and pos == "numeral" and token.pos == "NUM":
        return token.text == "Eén" and literal_key(token.lemma) == "één"
    if pos and POS.get(token.pos) != pos and not (token.pos == "AUX" and pos == "auxiliary"):
        return False
    if (
        language == "ru"
        and token.pos in {"NOUN", "ADJ", "PRON", "DET", "NUM"}
        and token.morphology.get("Case") in {"Nom", "Gen", "Dat", "Acc", "Ins", "Loc", "Voc", "Par"}
    ):
        return True
    if language in {"nl", "de", "it", "es", "fr"} and declension_evidence(token, language):
        return True
    if token.pos == "NOUN":
        return token.morphology.get("Number") == "Plur"
    if token.pos in {"VERB", "AUX"}:
        return token.morphology.get("VerbForm") in {"Fin", "Part", "Ger"}
    if token.pos in {"ADJ", "ADV"}:
        return token.morphology.get("Degree") in {"Cmp", "Sup"}
    return False


def _validate_annotation(
    inventory: TargetCourseInventory,
    annotated_text: str,
    *,
    level: str | None = None,
    analysis: LinguisticAnalysis | None = None,
    prepared: set[str] | None = None,
    required: set[str] | None = None,
    previously_taught: set[str] | None = None,
    _matcher: Resolver | None = None,
    _component_chart: dict | None = None,
    _preparation_only: bool = False,
    concept_occurrences: tuple[ConceptOccurrence, ...] = (),
    _realization_context: tuple[str, ...] = (),
    _root_expected: tuple[str, ...] = (),
    _reflexive_heads: tuple[tuple[int, int], ...] = (),
    _logical_analysis: bool = False,
    _check_dependencies: bool = False,
    _fragment: bool = False,
) -> AnnotationCandidate:
    """Validate the chosen tree, not whichever alternative is easiest to close.

    Existing annotations are the override. Predicted facts can be replaced by
    author/LLM analyses, but neither path can waive provider or preparation rules.
    Missing facts are reported as unchecked, never invented.
    """
    analysis = interpreted_analysis(inventory.language, analysis, logical=_logical_analysis)
    issues = []
    unchecked = []
    refs = set()
    preparation_refs = set()
    nodes = parse_annotated_text(annotated_text)
    plain = render_nodes(nodes)
    if analysis and analysis.text != plain:
        raise ValueError("Analysis text differs from annotation")
    if not _logical_analysis:
        issues.extend(AnnotationIssue(code=f.code, message=f.message) for f in surface_findings(inventory.language, plain, analysis))
    analyzer = TextAnalyzer(inventory.language, [analysis] if analysis else [], logical=_logical_analysis)
    matcher = _matcher or Resolver.from_inventory(inventory, analyzer, level)
    graph = matcher.graph or ProviderGraph(inventory, level)
    doc = analyzer(plain)
    pause_boundaries = {
        (doc[token.i - 1].idx + len(doc[token.i - 1].text), doc[token.i + 1].idx)
        for token in transcription_pauses(doc) if 0 < token.i < len(doc) - 1
    }
    component_chart = _component_chart
    joined_boundaries = surface_space_boundaries(analysis, language=inventory.language, text=plain)

    language = inventory.language.split("-")[0]
    compound_spans = None

    def split_verb_checked(fact, ref, lemmas):
        # A parser's particle relation is only evidence for this reading if
        # both ends explicitly select the same lexical Concept.
        selected = set()
        for a, b, part in annotation_spans(nodes):
            try:
                if graph.resolve_ref(part.ref) == ref:
                    selected.add((a, b))
            except ValueError:
                continue
        for tok in doc:
            if (tok.idx, tok.idx + len(tok.text)) not in selected:
                continue
            if separable_evidence(fact.data, tok.data, lemmas) or separable_evidence(tok.data, fact.data, lemmas):
                return True
        return False

    def matched_compounds():
        """Index the matched span and its head evidence separately from the grammar license."""
        nonlocal compound_spans
        if compound_spans is None:
            compound_spans = {}
            for ref, a, b, phrase in matcher.inflected_dictionary_phrases(doc):
                head = dependency_head(doc[a:b])
                span = (ref, doc[a].idx, doc[b - 1].idx + len(doc[b - 1].text))
                compound_spans[span] = head is not None and _has_inflection_evidence(
                    head.data, {phrase.split()[head.i - a]}, getattr(graph.definition(ref), "pos", None)
                )
        return compound_spans

    diagnostic_ranges = []

    def issue(code, message, *, concept_ref=None, provider=None, start=None, end=None):
        if start is None and diagnostic_ranges:
            start, end = diagnostic_ranges[-1]
        issues.append(AnnotationIssue(code=code, message=message, concept_refs=[concept_ref] if concept_ref else [], provider=provider, start=start, end=end))

    def literal_regex(pattern):
        pattern = literal_key(pattern)
        if inventory.language.startswith("en"):
            return english_literal_pattern(pattern)
        return " ".join("(?:" + "|".join(re.escape(form) for form in word.split("/")) + ")"
                        for word in pattern.split(" "))

    def literal(pattern, surface, *, at=None):
        if pattern.isspace() and not surface and at in joined_boundaries:
            return True
        if inventory.language.startswith("fr"):
            # The existing literal-alternative syntax can spell je/j' and ne/n'.
            # Elided alternatives join the next word; unelided ones keep a space.
            variants = [""]
            for part in pattern.split(" "):
                variants = [prefix + option + " " for prefix in variants for option in part.split("/")]
            surface = re.sub(r"(['’])\s+", r"\1", literal_key(surface))
            return any(re.sub(r"(['’])\s+", r"\1", literal_key(variant[:-1])) == surface for variant in variants)
        return re.fullmatch(literal_regex(pattern), literal_key(surface), re.IGNORECASE) is not None

    def output_features(ref, bindings, start, end):
        tokens = [t for t in doc if start <= t.idx and t.idx + len(t.text) <= end]
        return dict(matcher.output_features(ref, bindings, tokens, character_offsets=True))

    structural_shapes = {}
    structural_suffixes = {}

    def structural_shape_matches(ref, surface):
        if ref not in structural_shapes:
            text = graph.definition(ref).text
            parts = []
            cursor = 0
            for slot in SLOTS.finditer(text):
                parts.extend((literal_regex(text[cursor:slot.start()]), ".+?"))
                cursor = slot.end()
            parts.append(literal_regex(text[cursor:]))
            structural_shapes[ref] = re.compile("".join(parts), re.IGNORECASE)
        return structural_shapes[ref].fullmatch(literal_key(surface)) is not None

    def infer_component(target, start, end, anchors=()):
        """Expand a declared construction without choosing between its senses."""
        nonlocal component_chart
        if component_chart is None:
            component_chart = matcher.resolve(plain, include_chart=True)
        indexes = [i for i, token in enumerate(doc) if start <= token.idx and token.idx + len(token.text) <= end]
        matches = {}
        if indexes:
            for candidate in component_chart["chart"].get((indexes[0], indexes[-1] + 1), ()):
                if candidate.ref == target and set(anchors) <= set(node_annotation_spans(candidate, doc)):
                    annotation = _markup(plain, component_chart["tokens"], [candidate], analysis)
                    matches[annotation] = next(n for n in parse_annotated_text(annotation) if not isinstance(n, str))
        if len(matches) != 1 or component_chart["diagnostics"]["truncated"]:
            issue("fixed_component_unresolved", f"{target}: supply an explicit component annotation; no unique complete derivation")
            return None
        return next(iter(matches.values()))

    active_walks = set()
    preparation_walks = {}
    active_ranges = {}
    skill_types = {f"concept:{skill.key}.{c.key}": skill.type for skill in inventory.skills for c in skill.concepts}

    def walk(node, start, expected=(), ancestors=(), require_prepared=True, internal=False):
        state = (repr(node), start, tuple(expected), require_prepared, internal)
        memo_key = (state, frozenset(refs), frozenset(preparation_refs))
        memoize = _preparation_only and analysis is None and not matcher.linguistic
        if memoize and memo_key in preparation_walks:
            result, saved_errors, saved_unchecked, added_refs, added_preparation = preparation_walks[memo_key]
            issues.extend(saved_errors)
            unchecked.extend(saved_unchecked)
            refs.update(added_refs)
            preparation_refs.update(added_preparation)
            return result
        if state in active_walks:
            issue("recursive_structure", f"{node.ref}: structural expansion made no surface progress")
            return {}, None
        active_walks.add(state)
        try:
            range_ref = node.ref if node.ref in graph.structures else graph.resolve_ref(node.ref)
        except ValueError:
            range_ref = node.ref
        old_range = active_ranges.get(range_ref)
        active_ranges[range_ref] = (start, start + len(render_nodes(node.children)))
        diagnostic_ranges.append(active_ranges[range_ref])
        try:
            issue_start, unchecked_start = len(issues), len(unchecked)
            result = walk_node(node, start, expected, ancestors, require_prepared, internal)
            if memoize:
                preparation_walks[memo_key] = (result, list(issues[issue_start:]), list(unchecked[unchecked_start:]),
                    refs - memo_key[1], preparation_refs - memo_key[2])
            return result
        finally:
            diagnostic_ranges.pop()
            active_walks.remove(state)
            if old_range is None:
                active_ranges.pop(range_ref, None)
            else:
                active_ranges[range_ref] = old_range

    def walk_node(node, start, expected=(), ancestors=(), require_prepared=True, internal=False):
        if internal and node.ref in graph.structures:
            ref = node.ref
        else:
            try:
                ref = graph.resolve_ref(node.ref)
            except ValueError as error:
                issue("unknown_concept", str(error))
                return {}, None
            refs.add(ref)
            if require_prepared:
                preparation_refs.add(ref)
        concept = graph.definition(ref)
        surface = render_nodes(node.children)
        if ref in graph.concepts and require_prepared and prepared is not None and ref not in prepared and ref not in matcher.support:
            issue("unprepared_concept", ref, concept_ref=ref)
        choices = []
        for name in expected:
            try:
                matches = [c for c in graph.candidates(name) if c.ref == ref]
            except ValueError as error:
                issue("unknown_provider", str(error))
                matches = []
            if not matches:
                label = graph.groups[name].name if name in graph.groups else name
                issue("provider_mismatch", f"{ref} is not supplied by {label}", concept_ref=ref, provider=label)
            choices.append(matches)
        # Test specializations separately. A failing first branch must not hide
        # a later valid branch of the same constructor.
        variants = list(product(*choices)) if choices and all(choices) else [()]
        saved_issues = len(issues)
        saved_unchecked = len(unchecked)
        saved_refs, saved_preparation = set(refs), set(preparation_refs)
        best = None
        best_rank = None

        def error_rank(errors):
            return (sum(error.code not in {"unprepared_concept", "untaught_prerequisite"} for error in errors), len(errors))

        for selected in variants:
            del issues[saved_issues:]
            del unchecked[saved_unchecked:]
            refs.intersection_update(saved_refs)
            preparation_refs.intersection_update(saved_preparation)
            restrictions = [r for c in selected for r in c.restrictions]
            unchecked.extend(u for c in selected for u in c.unchecked)
            slots = list(SLOTS.finditer(concept.text))
            children = []
            cursor = 0
            features = {}
            bindings = []
            fixed = []
            chosen_alignment = []
            omitted_article = None
            for child in node.children:
                width = len(child if isinstance(child, str) else render_nodes(child.children))
                if not isinstance(child, str):
                    children.append((cursor, cursor + width, child))
                cursor += width
            if (
                getattr(concept, "pattern", None) is not None
                and (
                    uses_ud_pos_roles(concept)
                    or not slots
                    or (
                        bool(getattr(concept, "roles", None))
                        and not any(
                            isinstance(v, str)
                            and v.strip().startswith("<")
                            and v.strip().endswith(">")
                            and ud_pos_constraint(v.strip()[1:-1].split(",", 1)[0].strip()) is None
                            for v in (getattr(concept, "roles", None) or {}).values()
                        )
                    )
                )
                and ref not in matcher.expanded
            ):
                # Native UD-POS-backed Concepts are validated by their UD dependency pattern
                # and role constraints, not legacy surface wrapper slots in concept.text.
                child_bindings = []
                for idx, (child_start, _child_end, child) in enumerate(children):
                    _, child_node = walk(child, start + child_start, (), (*ancestors, ref), require_prepared, internal=False)
                    if child_node is not None:
                        child_bindings.append((f"child_{idx}", idx, child_node))
                if getattr(concept, "decomposition", None):
                    for _, _, decomp_node in annotation_spans(parse_annotated_text(concept.decomposition)):
                        try:
                            decomp_ref = graph.resolve_ref(decomp_node.ref)
                            refs.add(decomp_ref)
                        except ValueError:
                            continue
                derived = Node(ref, start, start + len(surface), tuple(child_bindings))
                if len(issues) == saved_issues:
                    return features, derived
                rank = error_rank(issues[saved_issues:])
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best = (
                        features,
                        derived,
                        list(issues[saved_issues:]),
                        list(unchecked[saved_unchecked:]),
                        set(refs),
                        set(preparation_refs),
                    )
                continue
            if ref in matcher.expanded:
                pattern = []
                cursor = 0
                for slot in slots:
                    pattern.extend([literal_regex(concept.text[cursor:slot.start()]), "(.+?)"])
                    cursor = slot.end()
                pattern.append(literal_regex(concept.text[cursor:]))
                match = re.fullmatch("".join(pattern), literal_key(surface), re.IGNORECASE)
                fillers, placements = {}, []
                if match is None:
                    issue("template_binding", f"{ref}: expanded decomposition does not bind its surface slots", concept_ref=ref)
                    continue
                complete = True
                for index, slot in enumerate(slots, 1):
                    a, b = match.span(index)
                    parts = [child for x, y, child in children if a <= x and y <= b]
                    if len(parts) != 1 or render_nodes(parts[0].children) != surface[a:b]:
                        issue("template_binding", f"{ref}: supply an exact annotated filler for {slot[1]}", concept_ref=ref)
                        complete = False
                        break
                    name = slot[1].split(",")[0].strip()
                    fillers[name] = parts
                    placements.append((surface[a:b], start + a))
                if not complete:
                    continue
                expanded_annotation = expand_decomposition(concept.decomposition, fillers, graph.resolve_ref)
                expanded_text = render_nodes(parse_annotated_text(expanded_annotation))
                facts = expanded_analysis(expanded_text, inventory.language, analysis, placements)
                outcome = validate_annotation(
                    inventory, expanded_annotation, level=level, analysis=facts, prepared=prepared,
                    previously_taught=previously_taught, _fragment=True, _preparation_only=_preparation_only,
                    _matcher=matcher.with_analyzer(TextAnalyzer(inventory.language, [facts] if facts else [], logical=True)),
                    # Preserve the declaring Concept's explicit component realizations.
                    _realization_context=(*ancestors, ref),
                    _logical_analysis=True,
                )
                issues.extend(outcome.issues)
                unchecked.extend(outcome.unchecked_checks)
                refs.update(outcome.concept_refs)
                preparation_refs.update(outcome.preparation_refs)
                for index, slot in enumerate(slots, 1):
                    name = slot[1].split(",")[0].strip()
                    child = fillers[name][0]
                    features, derived = walk(child, start + match.start(index),
                        [graph.slot_provider(ref, name), *[provider for bound, provider in restrictions if bound == name]],
                        (*ancestors, ref, *outcome.concept_refs), require_prepared, internal=True)
                    bindings.append((name, index - 1, derived))
                    for requirement in slot[1].split(",")[1:]:
                        key, value = requirement.strip().split("=", 1)
                        if key in features and str(features[key]) != value:
                            issue("feature_mismatch", requirement)
                features = output_features(ref, bindings, start, start + len(surface)) if bindings and all(n for _, _, n in bindings) else {}
                for candidate in selected:
                    for key, value in candidate.requirements:
                        if key in features and str(features[key]) != value:
                            issue("feature_mismatch", f"{ref}: provider {key} expected {value}", concept_ref=ref)
                        elif key not in features:
                            unchecked.append(UncheckedCheck(code="pos_unchecked" if key == "pos" else "feature_unchecked", message=f"{ref}: provider {key}={value} not checked", concept_ref=ref, feature=key))
                derived = Node(ref, start, start + len(surface), tuple(bindings), features=tuple(sorted(features.items())),
                               logical_annotation=expanded_annotation)
                if len(issues) == saved_issues:
                    return features, derived
                rank = error_rank(issues[saved_issues:])
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best = (features, derived, list(issues[saved_issues:]), list(unchecked[saved_unchecked:]),
                            set(refs), set(preparation_refs))
                continue

            # A mapped multi-token expansion is a proof for this exact selected
            # constructor, not a permission to pick a different candidate/sense.
            if analysis and ref in matcher.templates and component_chart is not None:
                indexes = [i for i, token in enumerate(doc) if start <= token.idx and token.idx + len(token.text) <= start + len(surface)]
                mapped = [candidate for candidate in component_chart.get("chart", {}).get((indexes[0], indexes[-1] + 1), ())
                          if candidate.ref == ref and candidate.logical_annotation and candidate.alignment is not None] if indexes else []
                if mapped:
                    authored_anchors = {(start + a, start + b, graph.resolve_ref(part.ref))
                                        for a, b, part in annotation_spans(node.children)}
                    matching = []
                    for candidate in mapped:
                        alignment = analysis.alignments[candidate.alignment]
                        try:
                            projected = project_aligned_annotation(candidate.logical_annotation, alignment, plain)
                        except ValueError:
                            continue
                        offset = alignment.segments()[0][0]
                        anchors = {(offset + a, offset + b, graph.resolve_ref(part.ref))
                                   for a, b, part in annotation_spans(parse_annotated_text(projected))}
                        if authored_anchors <= anchors:
                            matching.append(candidate)
                    if not matching:
                        issue("fixed_component_mismatch", f"{ref}: selected component source spans disagree with the aligned decomposition", concept_ref=ref)
                    proofs = sorted(matching or mapped, key=lambda candidate: candidate.logical_annotation)
                    represented = {graph.resolve_ref(part.ref) for candidate in proofs
                                   for _, _, part in annotation_spans(parse_annotated_text(candidate.logical_annotation))}
                    local_required = {graph.resolve_ref(r) for r in required or ()} & represented
                    outcomes = []
                    for proof in proofs:
                        alignment = analysis.alignments[proof.alignment]
                        logical = LinguisticAnalysis(text=alignment.text, tokens=alignment.tokens, provenance="alignment")
                        outcome = validate_annotation(
                            inventory, proof.logical_annotation, level=level, analysis=logical, prepared=prepared, required=local_required,
                            previously_taught=previously_taught, _fragment=True, _preparation_only=_preparation_only,
                            _matcher=matcher.with_analyzer(TextAnalyzer(inventory.language, [logical], logical=True)),
                            _root_expected=tuple(expected),
                            _logical_analysis=True,
                        )
                        outcomes.append((proof, outcome))
                    passing = [(p, o) for p, o in outcomes if not o.issues]
                    if len({p.logical_annotation for p, _ in passing}) > 1:
                        issue("ambiguous_alignment", f"{ref}: select the lexical components of the aligned construction", concept_ref=ref)
                    proof, outcome = passing[0] if passing else min(outcomes, key=lambda item: error_rank(item[1].issues))
                    issues.extend(outcome.issues)
                    unchecked.extend(outcome.unchecked_checks)
                    refs.update(outcome.concept_refs)
                    preparation_refs.update(outcome.preparation_refs)
                    if len(issues) == saved_issues:
                        return dict(proof.features), proof
                    rank = error_rank(issues[saved_issues:])
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best = (dict(proof.features), proof, list(issues[saved_issues:]), list(unchecked[saved_unchecked:]),
                                set(refs), set(preparation_refs))
                    # An analysis alternative must not suppress an independently
                    # valid surface template (for example an authored adjacent
                    # clitic variant). Retain the failed proof for diagnostics,
                    # then apply the ordinary checks to the selected source.
                    del issues[saved_issues:]
                    del unchecked[saved_unchecked:]
                    refs.intersection_update(saved_refs)
                    preparation_refs.intersection_update(saved_preparation)
            if not slots:
                indexes = [i for i, t in enumerate(doc) if start <= t.idx and t.idx + len(t.text) <= start + len(surface)]
                if analysis and indexes:
                    features = dict(matcher.leaf_features(doc, indexes[0], indexes[-1] + 1, ref))
                if concept.kind != "lexical" and not literal(concept.text, surface):
                    issue("literal_surface_mismatch", f"{ref}: expected {concept.text!r}, got {surface!r}", concept_ref=ref)
                if concept.kind == "lexical" and not literal(concept.text, surface):
                    alignments = []
                    if analysis:
                        for alignment in analysis.alignments:
                            if alignment.evidence_only:
                                continue
                            a, b = alignment.segments()[0]
                            selected_surface = " ".join(plain[x:y] for x, y in alignment.segments())
                            if ((start, start + len(surface)) in alignment.segments()
                                or (alignment.segments()[0][0] == start and alignment.segments()[-1][1] == start + len(surface)
                                    and selected_surface == surface)):
                                alignments.append(alignment)
                    lexical_alignment = next((a for a in alignments if len(a.tokens) == 1 and a.tokens[0].lemma
                                              and literal_key(a.tokens[0].lemma) == literal_key(concept.text)), None)
                    if any(len(a.tokens) > 1 and start <= a.segments()[0][0]
                           and a.segments()[-1][1] <= start + len(surface) for a in alignments):
                        issue("unlicensed_expansion", f"{ref}: an expanded form requires its prepared construction", concept_ref=ref)
                    if lexical_alignment is not None:
                        requirement = lexical_alignment.requires_skill_type
                        first, last = lexical_alignment.segments()[0][0], lexical_alignment.segments()[-1][1]
                        def licenses_alignment(ancestor, requirement=requirement, first=first, last=last):
                            if skill_types.get(ancestor) != requirement:
                                return False
                            if ancestor in _realization_context:
                                return True
                            bounds = active_ranges.get(ancestor)
                            return bool(bounds and bounds[0] <= first and last <= bounds[1])
                        if requirement and not any(licenses_alignment(a) for a in ancestors):
                            issue("unlicensed_alignment", f"{ref}: separated spans require a prepared {requirement} construction", concept_ref=ref)
                        facts = LinguisticAnalysis(text=lexical_alignment.text, tokens=lexical_alignment.tokens)
                        logical_matcher = matcher.with_analyzer(TextAnalyzer(inventory.language, [facts]))
                        features = dict(logical_matcher.leaf_features(logical_matcher.nlp(facts.text), 0, len(facts.tokens), ref))
                        segments = lexical_alignment.segments()
                        features = matcher.aligned_lexical_features(doc, ref, segments, features)
                        features["alignment_part"] = "head" if (start, start + len(surface)) == segments[0] else "tail"
                        if (start, start + len(surface)) in segments[1:]:
                            features["form"] = "component"
                    # An alignment or an exact dictionary mapping establishes the
                    # form directly. A general morphology license alone cannot.
                    form_checked = lexical_alignment is not None or graph.licenses_exact_realization(ancestors, ref, surface)
                    if (
                        not form_checked and analysis and language == "pt" and len(indexes) == 1
                        and getattr(concept, "pos", None) == "verb" and concept.text.casefold().endswith("-se")
                    ):
                        form_checked = portuguese_pronominal_head(
                            doc[indexes[0]].data, concept.text, analysis.tokens,
                        )
                    if not form_checked:
                        expected_text = concept.text
                        alternatives = matcher.lexical_lemmas.get(ref, ())
                        if len(alternatives) > 1 and len(indexes) == 1:
                            observed_lemma = literal_key(doc[indexes[0]].lemma_)
                            expected_text = observed_lemma if observed_lemma in alternatives else concept.text.split("/")[0]
                        citation = lexical_citation_head(concept.text, inventory.language, getattr(concept, "pos", None))
                        if citation:
                            actual_words = analyzer.make_doc(surface)
                            if len(actual_words) == len(analyzer.make_doc(citation[1])):
                                # Allow stripping the dictionary citation article (e.g. German der/die/das)
                                # when licensed by a surrounding construction OR when the surface span itself
                                # is a bare nominal (no determiner token inside the lexical span).
                                has_inner_det = bool(
                                    analysis
                                    and any(doc[i].pos_ == "DET" for i in indexes)
                                )
                                if graph.licenses_bare_nominal(ancestors, ref) or (analysis and not has_inner_det):
                                    omitted_article, expected_text = citation
                        # Allow stripping a reflexive citation pronoun (e.g. German 'sich interessieren',
                        # French 'se lever' / "s'appeler", Dutch 'zich ...') when the verb span is annotated
                        # separately from the reflexive pronoun.
                        low_exp = expected_text.casefold()
                        for refl_prefix in ("sich ", "se ", "zich "):
                            if low_exp.startswith(refl_prefix) and len(analyzer.make_doc(surface)) == len(analyzer.make_doc(expected_text[len(refl_prefix):])):
                                expected_text = expected_text[len(refl_prefix):]
                                break
                        else:
                            if low_exp.startswith("s'") and len(analyzer.make_doc(surface)) == 1:
                                expected_text = expected_text[2:]
                        expected_tokens = analyzer.make_doc(expected_text)
                        surface_tokens = analyzer.make_doc(surface)
                        if len(expected_tokens) != len(surface_tokens):
                            hidden_article = (
                                analysis and inventory.language.startswith("en")
                                and len(expected_tokens) == 1 and len(indexes) == 2
                                and doc[indexes[0]].text.casefold() in {"a", "an", "the"} and doc[indexes[0]].pos_ == "DET"
                                and doc[indexes[1]].lemma_.casefold() == concept.text.casefold()
                            )
                            issue("unlicensed_article_realization" if hidden_article else "lexical_span_mismatch",
                                  f"{ref}: expected a realization of {concept.text!r}, got {surface!r}", concept_ref=ref)
                        elif omitted_article is not None and literal(citation[1], surface):
                            # Only the citation article was removed. The noun itself
                            # is an exact match, even without inflection evidence.
                            form_checked = True
                        elif analysis:
                            if len(surface_tokens) > 1 and matcher.compound_heads_by_lemma:
                                form_checked = matched_compounds().get((ref, start, start + len(surface)), False)
                            # Compare each lexical part, using character offsets
                            # so analyzer tokenization cannot silently drop words.
                            token_facts = {(token.idx, token.idx + len(token.text)): token for token in doc}
                            # Collect child-annotated spans inside this lexical node (e.g. French
                            # '[[Mon](concept:mon) anniversaire](concept:un anniversaire)') so an explicitly
                            # substituted determiner is not compared against the dictionary citation article.
                            child_det_ends: dict[int, int] = {}
                            if citation and any(not isinstance(ch, str) for ch in node.children):
                                cpos = start
                                for ch in node.children:
                                    if isinstance(ch, str):
                                        cpos += len(ch)
                                    else:
                                        end = cpos + len(render_nodes(ch.children))
                                        child_det_ends[cpos] = end
                                        cpos = end
                            for tok_idx, (expected_token, realized) in enumerate(zip(expected_tokens, surface_tokens)):
                                left = start + realized.idx
                                right = left + len(realized.text)
                                fact = token_facts.get((left, right))
                                if tok_idx == 0 and citation and left in child_det_ends:
                                    if (language == "fr" and fact is not None and child_det_ends[left] == right
                                            and len(surface_tokens) == 2 and getattr(concept, "pos", None) == "noun"):
                                        noun = token_facts.get((start + surface_tokens[1].idx, start + len(surface)))
                                        if noun and french_determined_noun(fact.data, noun.data, citation[1]):
                                            form_checked = True
                                    # A separately annotated determiner can replace
                                    # the citation article while leaving the head intact.
                                    if (fact is not None and fact.pos_ == "DET"
                                            and child_det_ends[left] == right
                                            and literal(citation[1], surface[right - start:].lstrip())):
                                        form_checked = True
                                    continue
                                variant_lemma = False
                                if (language == "pt" and omitted_article == "a" and tok_idx == 1
                                        and len(indexes) == len(surface_tokens) == 2 and fact is not None):
                                    agreement = portuguese_feminine_modifier(doc[indexes[0]].data, fact.data, expected_text)
                                    if agreement is False:
                                        issue("lexical_lemma_mismatch", ref)
                                        break
                                    if agreement:
                                        form_checked = True
                                        continue
                                if len(surface_tokens) == 1:
                                    pos = getattr(concept, "pos", None)
                                    if fact is not None:
                                        if language == "ru" and "ё" in expected_text.casefold():
                                            # SynTagRus can omit the dots in the lemma. Require them
                                            # in the authored stem to keep е and ё senses distinct.
                                            citation = expected_text.casefold()
                                            variant_lemma = (
                                                fact.lemma_.casefold() == citation.replace("ё", "е")
                                                and fact.text.casefold().startswith(citation[:citation.rindex("ё") + 1])
                                                and _has_inflection_evidence(fact.data, {literal_key(fact.lemma_)}, pos, language)
                                            )
                                        if language == "ko" and pos in {"verb", "adjective", "auxiliary"} and ancestors:
                                            variant_lemma = predicate_citation(fact.data) == expected_text
                                        if language == "ja":
                                            following = doc[fact.i + 1].data if fact.i + 1 < len(doc) else None
                                            variant_lemma = japanese_inflection(fact.data, expected_text, pos, following)
                                        if language == "es" and pos == "verb" and expected_text.lower().endswith("se"):
                                            variant_lemma = spanish_pronominal_evidence(fact.data, expected_text, analysis.tokens)
                                        if language == "pt" and literal_key(fact.lemma_) in alternatives:
                                            variant_lemma = portuguese_agreement_evidence(
                                                fact.data, pos, person_noun=concept.features.get("noun_class") == "person",
                                            )
                                        form_checked = variant_lemma or _has_inflection_evidence(fact.data, alternatives, pos, language)
                                        if not form_checked and language == "es" and pos == "numeral":
                                            form_checked = spanish_ordinal_evidence(fact.data, alternatives, analysis.tokens)
                                        if not form_checked and language in {"de", "nl"} and pos == "verb":
                                            form_checked = split_verb_checked(fact, ref, alternatives)
                                    elif language == "ko" and ancestors and pos in {"verb", "adjective", "auxiliary"}:
                                        form_checked = any(
                                            t.idx == left and t.text.startswith(realized.text)
                                            and realized.text + "다" == expected_text == predicate_citation(t.data)
                                            for t in doc
                                        )
                                    elif language in {"de", "nl", "it", "fr"} and any(skill_types.get(a) == "morphology" for a in ancestors):
                                        form_checked = any(
                                            annotated_stem_evidence(t.data, language, alternatives, left, right, pos) for t in doc
                                        )
                                    if (not form_checked and language == "it" and pos is None
                                            and getattr(concept, "features", {}).get("closed_class") == "cardinal_number"):
                                        form_checked = italian_cardinal_evidence(analysis.tokens, alternatives, left, right)
                                if (not variant_lemma and literal_key(expected_token.text) != literal_key(realized.text)
                                        and fact is not None
                                        and fact.data.lemma and literal_key(fact.lemma_) != literal_key(expected_token.text)):
                                    # German/Dutch separable verbs: Stanza may lemmatize the finite stem without
                                    # its separated particle (e.g. 'kommt ... an' -> lemma 'kommen' + compound:prt 'an').
                                    has_separable_prt = any(
                                        tok.data.dependency == "compound:prt"
                                        and tok.data.head_start == fact.idx
                                        and literal_key(tok.text + fact.lemma_) == literal_key(expected_token.text)
                                        for tok in doc
                                    ) or (
                                        fact.data.dependency == "compound:prt"
                                        and any(
                                            tok.idx == fact.data.head_start
                                            and literal_key(fact.text + tok.lemma_) == literal_key(expected_token.text)
                                            for tok in doc
                                        )
                                    )
                                    if not has_separable_prt:
                                        issue("lexical_lemma_mismatch", ref)
                                        break
                    if (not form_checked and analysis and language in {"de", "it", "fr"}
                            and getattr(concept, "pos", None) == "verb" and " " in concept.text):
                        form_checked = verb_phrase_evidence(
                            analysis.tokens, language, concept.text, start, start + len(surface),
                            projected_reflexive=(start, start + len(surface)) in _reflexive_heads,
                        )
                    if not form_checked:
                        unchecked.append(UncheckedCheck(code="word_form_unchecked", message=f"{ref}: lexical realization {surface!r} is supplied by annotation", concept_ref=ref))
                    citation_for_plural = lexical_citation_head(concept.text, inventory.language, getattr(concept, "pos", None))
                    canonical_noun_head = citation_for_plural[1] if citation_for_plural else concept.text
                    if (
                        analysis
                        and features.get("number") == "plural"
                        and (getattr(concept, "pos", None) == "noun" or not any(doc[i].pos_ in {"VERB", "AUX"} for i in indexes))
                        and literal_key(surface) != literal_key(canonical_noun_head)
                        and not graph.licenses_realization(ancestors, ref, surface)
                    ):
                        issue("unlicensed_plural_realization", ref)
                    if (
                        analysis
                        and features.get("pos") == "verb"
                        and (
                            features.get("form") in {"finite", "participle"}
                            or language == "pt" and features.get("form") == "base" and features.get("number") == "plural"
                        )
                        and not graph.licenses_realization(ancestors, ref, surface)
                        and not (lexical_alignment is not None and graph.licenses_exact_realization(
                            ancestors, ref, plain[lexical_alignment.segments()[0][0]:lexical_alignment.segments()[0][1]]))
                    ):
                        issue("unlicensed_verb_realization", ref)
            else:
                literals = []
                cursor = 0
                for slot in slots:
                    literals.append(concept.text[cursor : slot.start()])
                    cursor = slot.end()
                literals.append(concept.text[cursor:])
                alignments = []

                def subchildren(a, b):
                    result = []
                    offset = 0
                    for child in node.children:
                        width = len(child if isinstance(child, str) else render_nodes(child.children))
                        if isinstance(child, str):
                            if max(a, offset) < min(b, offset + width):
                                result.append(child[max(a, offset) - offset : min(b, offset + width) - offset])
                        elif a <= offset and offset + width <= b:
                            result.append(child)
                        offset += width
                    return result

                def quoted_fillers(provider, index, left, opening):
                    closing = QUOTATION_PAIRS[opening]
                    try:
                        candidates = graph.candidates(graph.slot_provider(ref, provider))
                    except ValueError:
                        return
                    structures = sorted({c.ref for c in candidates if c.ref in graph.structures
                                         and quotation_marks(graph.definition(c.ref).text) == (opening, closing)})
                    if not structures:
                        return
                    for last in range(index, len(children)):
                        tail = surface[children[last][1]:]
                        if tail.lstrip().startswith(closing):
                            right = len(surface) - len(tail.lstrip()) + 1
                            for structure in structures:
                                group = type(node)(ref=structure, children=subchildren(left, right))
                                yield (tuple(range(index, last + 1)), left, right, group)

                def align(i, cursor, chosen, slots=slots, literals=literals, alignments=alignments, children=children):
                    if i == len(slots):
                        if literal(literals[i], surface[cursor:]):
                            alignments.append(chosen)
                        return
                    for index, (a, b, child) in enumerate(children):
                        # Annotations identify the term inside the quotation marks.
                        prefix = surface[cursor:a].rstrip()
                        if prefix and prefix[-1] in QUOTATION_PAIRS and literal(literals[i], prefix[:-1]):
                            provider = slots[i].group(1).split(",")[0].strip()
                            for filler in quoted_fillers(provider, index, cursor + len(prefix) - 1, prefix[-1]):
                                align(i + 1, filler[2], [*chosen, filler])
                        separator = surface[cursor:a]
                        is_pause = i > 0 and literals[i].isspace() and (start + cursor, start + a) in pause_boundaries
                        if a >= cursor and (is_pause or literal(literals[i], separator, at=start + a)):
                            align(i + 1, b, [*chosen, ((index,), a, b, child)])
                            provider = slots[i].group(1).split(",")[0].strip()
                            try:
                                structures = [c.ref for c in graph.candidates(graph.slot_provider(ref, provider)) if c.ref in graph.structures]
                            except ValueError:
                                structures = []
                            for structural_ref in dict.fromkeys(structures):
                                if structural_ref not in structural_suffixes:
                                    suffix = graph.definition(structural_ref).text.rpartition(">")[2]
                                    structural_suffixes[structural_ref] = suffix if re.fullmatch(r"[^\w\s]+", suffix) else ""
                                suffix = structural_suffixes[structural_ref]
                                # Structural fillers have no brackets of their own. Include
                                # declared closing punctuation after the last annotated child.
                                for last in range(index + 1, len(children)):
                                    end = children[last][1]
                                    if suffix:
                                        if not surface.startswith(suffix, end):
                                            continue
                                        end += len(suffix)
                                    if not structural_shape_matches(structural_ref, surface[a:end]):
                                        continue
                                    group = type(node)(ref=structural_ref, children=subchildren(a, end))
                                    align(i + 1, end, [*chosen, (tuple(range(index, last + 1)), a, end, group)])

                align(0, 0, [])
                if not alignments:
                    if _preparation_only:
                        # An authored expanded surface can need addressed facts
                        # to align, but its explicitly selected fillers still
                        # count as preparation during source-only scheduling.
                        for a, _, child in children:
                            walk(child, start + a, ancestors=(*ancestors, ref), require_prepared=require_prepared)
                    issue(
                        "template_binding",
                        f"{ref}: expected a complete typed filler per slot",
                     concept_ref=ref)
                    continue
                chosen_alignment = alignments[0]
                if len(alignments) > 1:
                    # Structural alternatives have no learning identity. Find
                    # one valid parse of the author's selected Concept spans.
                    alignment_rank = None
                    trials = {}
                    for alignment in alignments:
                        before_issues, before_unchecked = len(issues), len(unchecked)
                        before_refs, before_preparation = set(refs), set(preparation_refs)
                        for slot, (_, a, _, child) in zip(slots, alignment, strict=True):
                            fields = [field.strip() for field in slot.group(1).split(",")]
                            name = fields[0]
                            providers = (graph.slot_provider(ref, name), *[p for s, p in restrictions if s == name])
                            # Alternative partitions often share an entire clause. Trial
                            # results are local to this parent, ancestor chain and reading.
                            inputs = (a, repr(child), providers, frozenset(refs), frozenset(preparation_refs), id(component_chart))
                            if inputs not in trials:
                                offset = len(issues)
                                child_features, _ = walk(child, start + a, providers, (*ancestors, ref),
                                                         require_prepared, internal=True)
                                trials[inputs] = (child_features, issues[offset:], refs - inputs[3], preparation_refs - inputs[4])
                            else:
                                child_features, child_issues, additions, prepared_additions = trials[inputs]
                                issues.extend(child_issues)
                                refs.update(additions)
                                preparation_refs.update(prepared_additions)
                            for requirement in fields[1:]:
                                feature, value = requirement.split("=", 1)
                                if feature in child_features and str(child_features[feature]) != value:
                                    issue("feature_mismatch", requirement)
                            if alignment_rank is not None and error_rank(issues[before_issues:]) >= alignment_rank:
                                break
                        rank = error_rank(issues[before_issues:])
                        del issues[before_issues:]
                        del unchecked[before_unchecked:]
                        refs.intersection_update(before_refs)
                        preparation_refs.intersection_update(before_preparation)
                        if alignment_rank is None or rank < alignment_rank:
                            alignment_rank = rank
                            chosen_alignment = alignment
                        if rank == (0, 0):
                            break
                consumed = set()
                for occurrence, (slot, (indexes_used, a, b, child)) in enumerate(zip(slots, chosen_alignment, strict=True)):
                    consumed.update(indexes_used)
                    fields = [f.strip() for f in slot.group(1).split(",")]
                    name = fields[0]
                    providers = [
                        graph.slot_provider(ref, name),
                        *[provider for bound, provider in restrictions if bound == name],
                    ]
                    f, n = walk(child, start + a, providers, (*ancestors, ref), require_prepared, internal=True)
                    bindings.append((name, occurrence, n))
                    for requirement in fields[1:]:
                        key, value = requirement.split("=", 1)
                        if key not in f:
                            unchecked.append(UncheckedCheck(code="pos_unchecked" if key == "pos" else "feature_unchecked", message=f"{ref}: {name}.{key}={value} not checked", concept_ref=ref, provider=name, feature=key))
                        elif str(f[key]) != value:
                            issue(
                                "feature_mismatch",
                                f"{ref}: {name}.{key} expected {value}, got {f[key]}",
                             concept_ref=ref)
                if all(n for _, _, n in bindings):
                    heads = {n.feature("alignment_key") for _, _, n in bindings if n.feature("alignment_part") == "head"}
                    tails = {n.feature("alignment_key") for _, _, n in bindings if n.feature("alignment_part") == "tail"}
                    if tails and heads != tails:
                        issue("alignment_binding", f"{ref}: components must belong to the same lexical occurrence", concept_ref=ref)
                    features = output_features(ref, bindings, start, start + len(surface))
                children = [row for i, row in enumerate(children) if i not in consumed]
            # An author can select a known Concept outside the generated chart
            # (including an unavailable later-level Concept). Validate its own
            # definition; preparation still decides whether it may be used.
            if _preparation_only and ref not in graph.structures:
                # Fixed material inside a taught Concept is shared content,
                # not an independent teaching prerequisite. Its correctness is
                # checked by full derivation validation, not by the scheduler.
                children = []
                decomposition = []
            else:
                decomposition = matcher.decompositions.get(ref)
            if decomposition is None:
                decomposition = parse_annotated_text(getattr(concept, "decomposition", None) or "")
            declarations = []
            cursor = 0
            for part in decomposition:
                end = cursor + len(render_nodes([part]))
                if isinstance(part, AnnotationNode) and (
                    omitted_article is None or literal_key(render_nodes(part.children)) != literal_key(omitted_article)
                ):
                    # A fixed citation declares occurrences, not a bag of words.
                    # Use the same position projection as normalization so two
                    # identical words can retain different grammatical roles.
                    projected = project_literal_range(concept.text, surface, cursor, end, language=inventory.language) if not slots else None
                    if (not slots and projected is None and "/" in concept.text
                            and is_unrealized_literal_alternative(concept.text, surface, cursor, end, language=inventory.language)):
                        cursor = end
                        continue
                    declarations.append((part, projected))
                cursor = end
            declared = [(render_nodes(part.children), graph.resolve_ref(part.ref), projected)
                        for part, projected in declarations]
            for declaration, projected in declarations:
                if not any(isinstance(child, AnnotationNode) for child in declaration.children):
                    continue
                word = render_nodes(declaration.children)
                # A nested declaration pins the intended construction and senses.
                # Existing leaf annotations remain evidence; regroup them only
                # when the chart derives a unique tree containing every anchor.
                realized = [m for m in re.finditer(literal_spelling_pattern(word), surface, re.IGNORECASE)
                            if (projected is None or m.span() == projected)
                            and not any(a < m.end() and b > m.start() for _, a, b, _ in chosen_alignment)]
                if len(realized) != 1:
                    issue("fixed_component_unresolved", f"{ref}: no unique nested component {word!r}", concept_ref=ref)
                    continue
                match = realized[0]
                contained = [(a, b, child) for a, b, child in children if match.start() <= a and b <= match.end()]
                anchors = {(a, b, graph.resolve_ref(child.ref))
                           for a, b, child in annotation_spans([declaration], start + match.start())}
                supplied = set()
                for a, _, child in contained:
                    supplied.update((x, y, graph.resolve_ref(part.ref)) for x, y, part in annotation_spans([child], start + a))
                if anchors <= supplied and any(a == match.start() and b == match.end()
                                               and graph.resolve_ref(child.ref) == graph.resolve_ref(declaration.ref)
                                               for a, b, child in contained):
                    # A complete authored tree is an override, even if chart
                    # search misses it. Validate its own bindings below.
                    continue
                # A nested decomposition is already an explicit authored tree.
                # Realize its literal text directly when all selected anchors
                # agree; validate its own providers below instead of requiring
                # it to survive an unrelated bounded chart search.
                if supplied <= anchors and len(word) == len(match.group()):
                    realized_surface = match.group()

                    def realize(parts, offset=0, realized_surface=realized_surface):
                        realized_parts = []
                        for part in parts:
                            length = len(render_nodes([part]))
                            if isinstance(part, str):
                                realized_parts.append(realized_surface[offset:offset + length])
                            else:
                                realized_parts.append(AnnotationNode(graph.resolve_ref(part.ref), realize(part.children, offset, realized_surface)))
                            offset += length
                        return realized_parts
                    component = AnnotationNode(graph.resolve_ref(declaration.ref), realize(declaration.children))
                    children = [row for row in children if row not in contained]
                    children.append((match.start(), match.end(), component))
                    continue
                anchors.update(supplied)
                component = infer_component(graph.resolve_ref(declaration.ref), start + match.start(), start + match.end(), anchors)
                if component is not None:
                    children = [row for row in children if row not in contained]
                    children.append((match.start(), match.end(), component))
            for a, b, child in children:
                child_surface = literal_key(render_nodes(child.children))
                expected_components = {target for word, target, projected in declared
                                       if child_surface == literal_key(word) and (projected is None or projected == (a, b))}
                if expected_components and graph.resolve_ref(child.ref) not in expected_components:
                    issue(
                        "fixed_component_mismatch",
                        f"{ref}: expected {', '.join(sorted(expected_components))}",
                     concept_ref=ref)
                _, n = walk(child, start + a, (), (*ancestors, ref), require_prepared=require_prepared if ref in graph.structures else False)
                if n:
                    fixed.append(n)
            for word, target, projected in declared:
                left_wb = word[0].isalnum() and not ("\u3040" <= word[0] <= "\u30ff" or "\u3400" <= word[0] <= "\u9fff")
                right_wb = word[-1].isalnum() and not ("\u3040" <= word[-1] <= "\u30ff" or "\u3400" <= word[-1] <= "\u9fff")
                word_pattern = (r"(?<!\w)" if left_wb else "") + literal_spelling_pattern(word) + (r"(?!\w)" if right_wb else "")
                realized = [match for match in re.finditer(word_pattern, surface, re.IGNORECASE)
                            if projected is None or match.span() == projected]
                alternatives = {
                    literal_key(alternative) for token in concept.text.split() if "/" in token for alternative in token.split("/")
                }
                if literal_key(word) in alternatives and not realized:
                    continue
                if not any(graph.resolve_ref(c.ref) == target and literal_key(render_nodes(c.children)) == literal_key(word)
                           and (projected is None or projected == (a, b)) for a, b, c in children):
                    # Authored decompositions are reusable evidence. Expand a
                    # missing literal component internally rather than forcing
                    # the author to duplicate nested markup in every example.
                    matches = (
                        [m for m in realized if not any(a < m.end() and b > m.start() for i, a, b, _ in chosen_alignment)]
                        if slots
                        else realized
                    )
                    if len(matches) == 1:
                        match = matches[0]
                        component = type(node)(ref=target, children=[surface[match.start() : match.end()]])
                        if SLOTS.search(graph.definition(target).text):
                            component = infer_component(target, start + match.start(), start + match.end())
                            if component is None:
                                continue
                        _, derived = walk(component, start + match.start(), (), (*ancestors, ref),
                                          require_prepared=require_prepared if ref in graph.structures else False)
                        if derived:
                            fixed.append(derived)
                    else:
                        # If a lexical noun's dictionary citation article (e.g. 'un' in 'un anniversaire')
                        # was explicitly substituted by a nested determiner ('[[Mon](concept:mon) anniversaire]'),
                        # do not demand the omitted citation article as a fixed component.
                        cit_art = lexical_citation_head(concept.text, inventory.language, getattr(concept, "pos", None))
                        target_def = graph.definition(target) if target in graph.concepts else None
                        substituted_det = bool(
                            cit_art
                            and target_def is not None
                            and literal_key(target_def.text) == literal_key(cit_art[0])
                            and any(not isinstance(ch, str) for ch in node.children)
                        )
                        if not substituted_det:
                            issue("missing_fixed_component", f"{ref}: missing {target}", concept_ref=ref)
            for candidate in selected:
                for key, value in candidate.requirements:
                    if key not in features:
                        unchecked.append(UncheckedCheck(code="pos_unchecked" if key == "pos" else "feature_unchecked", message=f"{ref}: provider {key}={value} not checked", concept_ref=ref, feature=key))
                    elif str(features[key]) != str(value):
                        issue(
                            "feature_mismatch",
                            f"{ref}: provider {key} expected {value}",
                         concept_ref=ref)
            n = Node(
                ref,
                start,
                start + len(surface),
                tuple(bindings),
                tuple(fixed),
                tuple(sorted(features.items())),
            )
            outcome = (
                features,
                n,
                list(issues[saved_issues:]),
                list(unchecked[saved_unchecked:]),
                set(refs), set(preparation_refs),
            )
            rank = error_rank(outcome[2])
            if best_rank is None or rank < best_rank:
                best, best_rank = outcome, rank
            if len(issues) == saved_issues:
                return features, n
        if best:
            del issues[saved_issues:]
            issues.extend(best[2])
            del unchecked[saved_unchecked:]
            unchecked.extend(best[3])
            refs.intersection_update(best[4])
            refs.update(best[4])
            preparation_refs.intersection_update(best[5])
            preparation_refs.update(best[5])
            return best[0], best[1]
        return {}, None

    def canonical_annotation():
        def canonical_ref(match):
            try:
                return "](" + graph.resolve_ref(match[1]) + ")"
            except ValueError:
                return match[0]  # The ordinary tree walk reports unknown Concepts.

        return re.sub(r"\]\((concept:[^)]+)\)", canonical_ref, annotated_text)

    plans = [nodes]
    # Structural roots have no authored learning identity. Recover their typed
    # context only when they render exactly the author's selected annotation;
    # neither another sense nor another taught construction may be substituted.
    if not _preparation_only and inventory.language.split("-")[0] in {"fr", "de", "zh"}:
        if component_chart is None:
            component_chart = matcher.resolve(plain, include_chart=True)
        normalizer = getattr(graph, "_annotation_normalizer", None)
        if normalizer is None:
            normalizer = AnnotationNormalizer(inventory)
            graph._annotation_normalizer = normalizer
        selected_annotation = normalizer.normalize(canonical_annotation())

        def retain_structure(node):
            start = component_chart["tokens"][node.start]["start"]
            end = component_chart["tokens"][node.end - 1]["end"]
            cursor = start
            children = []
            for child in sorted([c for _, _, c in node.bindings] + list(node.fixed), key=lambda c: c.start):
                child_start = component_chart["tokens"][child.start]["start"]
                child_end = component_chart["tokens"][child.end - 1]["end"]
                children.extend([plain[cursor:child_start], retain_structure(child)])
                cursor = child_end
            children.append(plain[cursor:end])
            return AnnotationNode(node.ref, children)

        for roots in component_chart["solutions"]:
            if not any(root.ref in graph.structures for root in roots):
                continue
            if normalizer.normalize(_markup(plain, component_chart["tokens"], roots, analysis)) != selected_annotation:
                continue
            plan, cursor = [], 0
            for root in roots:
                start = component_chart["tokens"][root.start]["start"]
                end = component_chart["tokens"][root.end - 1]["end"]
                plan.extend([plain[cursor:start], retain_structure(root)])
                cursor = end
            plan.append(plain[cursor:])
            plans.append(plan)

    def fixed_literal_spans(derived):
        """Use the chosen slot boundaries so an exemption never crosses a filler."""
        definition = graph.definition(derived.ref)
        slots = list(SLOTS.finditer(definition.text))
        if definition.kind == "lexical" and " " in definition.text and plain[derived.start:derived.end].casefold() != definition.text.casefold():
            # Inflection changes the head's spelling. Internal dependencies still
            # belong to the selected lexical Concept, as in its citation form.
            if (derived.ref, derived.start, derived.end) in matched_compounds():
                yield derived.start, derived.end
        is_verbal_skill = (
            definition.kind == "skill"
            and bool(definition.pattern)
            and any(r in {"verb", "be", "modal", "auxiliary"} for r in (definition.roles or ()))
        )
        if not getattr(definition, "dependency_only", False) and not is_verbal_skill and len(slots) == len(derived.bindings):
            source_cursor, surface_cursor = 0, derived.start
            for slot, (_, _, child) in zip(slots, derived.bindings):
                if child is None:
                    break
                if literal(definition.text[source_cursor:slot.start()], plain[surface_cursor:child.start], at=surface_cursor):
                    yield surface_cursor, child.start
                source_cursor, surface_cursor = slot.end(), child.end
            else:
                if literal(definition.text[source_cursor:], plain[surface_cursor:derived.end], at=surface_cursor):
                    yield surface_cursor, derived.end
        for _, _, child in derived.bindings:
            if child is not None:
                yield from fixed_literal_spans(child)
        for child in derived.fixed:
            yield from fixed_literal_spans(child)

    initial = (list(issues), list(unchecked), set(refs), set(preparation_refs))
    best_plan = None
    for plan in plans:
        fixed_spans = set()
        issues[:], unchecked[:] = initial[0], initial[1]
        refs.clear()
        refs.update(initial[2])
        preparation_refs.clear()
        preparation_refs.update(initial[3])
        cursor = 0
        for node in plan:
            if isinstance(node, str):
                if any(unicodedata.category(character)[0] in "LMNS" for character in node):
                    issue("uncovered_text", node, start=cursor, end=cursor + len(node))
                cursor += len(node)
            else:
                _, derived = walk(node, cursor, expected=_root_expected, ancestors=_realization_context, internal=node.ref in graph.structures)
                if derived is not None and not _preparation_only and (_check_dependencies or graph.dependency_definitions):
                    fixed_spans.update((a, b) for a, b in fixed_literal_spans(derived) if a < b)
                cursor += len(render_nodes(node.children))
        if best_plan is None or len(issues) < len(best_plan[0]):
            best_plan = (list(issues), list(unchecked), set(refs), set(preparation_refs), fixed_spans)
        if not issues:
            break
    issues[:], unchecked[:] = best_plan[0], best_plan[1]
    refs.clear()
    refs.update(best_plan[2])
    preparation_refs.clear()
    preparation_refs.update(best_plan[3])
    # Additional memberships may overlap the primary tree. They retain their
    # own provider/preparation contracts and the facts of the selected tokens.
    # Only a passing primary tree can supply external realization licenses.
    primary_context = (*_realization_context, *sorted(refs)) if not issues else ()
    occurrence_nodes = nodes
    if concept_occurrences or (graph.dependency_definitions and not _preparation_only):
        normalizer = getattr(graph, "_annotation_normalizer", None)
        if normalizer is None:
            normalizer = AnnotationNormalizer(inventory)
            graph._annotation_normalizer = normalizer
        occurrence_nodes = literal_component_evidence(parse_annotated_text(canonical_annotation()), normalizer.catalog)
    fixed_spans = best_plan[4]
    primary_issue_count = len(issues)
    covered_by_occurrences: set[int] = set()
    for occurrence in concept_occurrences:
        try:
            selected, surface = resolve_occurrence(occurrence_nodes, occurrence)
            projected = project_analysis(analysis, surface.text, surface.positions) if analysis else None
            scoped_context = []
            for ref in primary_context:
                if skill_types.get(ref) != "word_order" or ref in _realization_context:
                    scoped_context.append(ref)
                    continue
                if any(graph.resolve_ref(part.ref) == ref and all(a <= segment.start and segment.end <= b for segment in occurrence.segments)
                       for a, b, part in annotation_spans(nodes)):
                    scoped_context.append(ref)
            # A person/number occurrence such as “Ich interessiere” can end
            # before the reflexive pronoun. Carry only the exact finite head's
            # observed relation, never a license for a different token or use.
            reflexive_heads = ()
            if language == "de" and analysis and projected:
                reflexive_heads = tuple(
                    (head.start, head.end)
                    for head in projected.tokens
                    if head.pos == "VERB" and head.lemma
                    if len(ranges := surface.source_ranges(head.start, head.end)) == 1 and verb_phrase_evidence(
                        analysis.tokens, language, "sich " + head.lemma, *ranges[0],
                    )
                )
            outcome = validate_annotation(
                inventory, render_annotated_nodes([selected]), level=level, analysis=projected,
                prepared=prepared, previously_taught=previously_taught,
                _matcher=matcher.with_analyzer(TextAnalyzer(inventory.language, [projected] if projected else [])),
                _fragment=True, _preparation_only=_preparation_only, _realization_context=tuple(scoped_context),
                _reflexive_heads=reflexive_heads,
            )
            if not outcome.issues:
                covered_by_occurrences.update(occurrence_coverage(selected, surface, normalizer.catalog))
            if not outcome.issues and len(occurrence.segments) == 1 and (_check_dependencies or graph.dependency_definitions):
                # A fixed Concept selected by offsets owns the same internal
                # edges as its bracketed spelling. Never bridge disjoint spans.
                definition = graph.definition(graph.resolve_ref(occurrence.concept_ref))
                is_verbal_skill = (
                    definition.kind == "skill"
                    and bool(definition.pattern)
                    and any(r in {"verb", "be", "modal", "auxiliary"} for r in (definition.roles or ()))
                )
                if not getattr(definition, "dependency_only", False) and not is_verbal_skill and not SLOTS.search(definition.text) and literal(definition.text, surface.text):
                    segment = occurrence.segments[0]
                    fixed_spans.add((segment.start, segment.end))
            refs.update(outcome.concept_refs)
            preparation_refs.update(outcome.preparation_refs)
            issues.extend(outcome.issues)
            unchecked.extend(outcome.unchecked_checks)
        except ValueError as error:
            issue("invalid_occurrence", str(error))
    if covered_by_occurrences:
        # Fragment issues have fragment-relative offsets. Compare only issues
        # from the primary pass, whose positions address the complete sentence.
        issues[:primary_issue_count] = [
            item for item in issues[:primary_issue_count]
            if not (
                item.code == "uncovered_text" and item.start is not None and item.end is not None
                and all(
                    idx in covered_by_occurrences or unicodedata.category(plain[idx])[0] not in "LMNS"
                    for idx in range(item.start, item.end)
                )
            )
        ]
    dependency_matches = []
    structural_matches = []
    if not _preparation_only and not _fragment and (graph.dependency_definitions or _check_dependencies):
        def concept_spans(tree):
            spans = set()
            for start, end, node in annotation_spans(tree):
                try:
                    spans.add((start, end, graph.resolve_ref(node.ref)))
                except ValueError:
                    continue
            return spans

        occurrences = concept_spans(nodes)
        # A declared component may fill a role. Only an explicitly chosen
        # occurrence can assert its own construction or fixed-expression credit.
        role_evidence = concept_spans(occurrence_nodes) if occurrence_nodes is not nodes else occurrences
        # A complete literal utterance cannot have a lexical attachment outside it.
        wholly_fixed = any(
            all(ch.isspace() or unicodedata.category(ch).startswith("P") for ch in plain[:start] + plain[end:])
            for start, end in fixed_spans
        )
        if component_chart is None and graph.dependency_definitions:
            component_chart = matcher.resolve(plain, include_chart=True)
        if not wholly_fixed and (not analysis or not any(t.dependency and t.head_start is not None for t in analysis.tokens)):
            unchecked.append(UncheckedCheck(code="analysis_unavailable",
                message="Dependency heads and labels are unavailable. Additional grammar Concepts may apply."))
        targets = {graph.resolve_ref(r) for r in required or ()}

        # A literal frame such as "from <place>" may have several taught
        # senses. The selected occurrence determines which one is in use.
        selected_frames: dict[str, list[tuple[int, int, str]]] = {}
        for left, right, selected_ref in role_evidence:
            template = graph.definition(selected_ref).text
            if SLOTS.search(template) and SLOTS.sub("", template).strip():
                selected_frames.setdefault(SLOTS.sub("<>", template), []).append((left, right, selected_ref))

        def belongs_to_reading(ref, definition, match):
            start = min(binding.start for binding in match.bindings)
            end = max(binding.end for binding in match.bindings)
            frame = SLOTS.sub("<>", definition.text)
            chosen = {other for left, right, other in selected_frames.get(frame, ())
                      if agrees_with_selected_frame(definition, match, left, right)}
            if chosen and ref not in chosen:
                return False
            inside_fixed = any(left <= start and end <= right for left, right in fixed_spans)
            if not inside_fixed and definition.kind == "skill" and definition.roles:
                # Only multi-word fixed communicative/idiomatic frames (e.g. 'My name is', 'How many')
                # suppress overlapping Skills; single-token pronouns ('I') and article+noun lexical
                # citation spans (e.g. German 'Der Termin', 'Die Tasche') must not block clause skills.
                citation_noun_spans = {
                    (a, b)
                    for a, b, r in occurrences
                    if graph.definition(r).kind == "lexical"
                    and lexical_citation_head(
                        graph.definition(r).text,
                        inventory.language,
                        getattr(graph.definition(r), "pos", None),
                    )
                    is not None
                }
                multi_word_fixed = [
                    (left, right)
                    for left, right in fixed_spans
                    if (" " in plain[left:right].strip() and (left, right) not in citation_noun_spans)
                    or "-" in plain[left:right].strip()
                ]
                if multi_word_fixed and not (
                    prepared is not None
                    and ref in prepared
                    and any(b.features.get("VerbForm") in {"Part", "Ger"} for b in match.bindings)
                ):
                    literal_bindings = [
                        b for b in match.bindings
                        if not (definition.roles.get(b.role, "").strip().startswith("<"))
                    ]
                    if literal_bindings and all(
                        any(left <= b.start and b.end <= right for left, right in multi_word_fixed)
                        for b in literal_bindings
                    ):
                        inside_fixed = True
                    elif not literal_bindings and (
                        any(
                            all(left <= b.start and b.end <= right for b in match.bindings)
                            for left, right in multi_word_fixed
                        )
                        or (
                            prepared is not None
                            and ref not in prepared
                            and any(
                                any(left <= b.start and b.end <= right for left, right in multi_word_fixed)
                                for b in match.bindings
                            )
                        )
                    ):
                        inside_fixed = True
            if not inside_fixed:
                return True
            # Inside a fixed phrase, the lesson may explicitly teach the
            # grammar, or its decomposition may already identify that Concept.
            return ref in targets or any(
                r == ref and supports_occurrence(definition, match, left, right)
                for left, right, r in role_evidence
            )

        annotated_refs = {r for _, _, r in occurrences}
        pending_matches: list[tuple[str, list[DependencyMatch]]] = []
        annotated_covered_edges: set[tuple[int | None, str, int | None]] = set()
        for ref, definition in graph.dependency_definitions.items():
            # An explicit sense has no possible binding without a selected span.
            if ref not in annotated_refs and getattr(definition, "explicit_annotation_required", False):
                continue
            matches = [
                match
                for match in match_dependencies(
                    ref, definition, matcher, analysis, component_chart, role_evidence, language=inventory.language
                )
                if belongs_to_reading(ref, definition, match)
            ]
            has_bracketed_ref = ref in annotated_refs
            if not matches and not has_bracketed_ref:
                continue
            all_slot_roles = bool(definition.roles) and all(
                str(role_value).strip().startswith("<") for role_value in definition.roles.values()
            )
            literal_no_slot = (
                not getattr(definition, "dependency_only", False)
                and not SLOTS.search(definition.text)
                and not (definition.kind == "skill" and (uses_ud_pos_roles(definition) or all_slot_roles))
            )
            fixed_expression = (
                literal_no_slot
                and not (
                    definition.kind == "skill"
                    and (
                        str(getattr(skill_types.get(ref), "value", skill_types.get(ref))) == "morphology"
                        or (
                            bool(definition.pattern)
                            and any(r in {"verb", "be", "modal", "auxiliary"} for r in (definition.roles or ()))
                        )
                    )
                )
            )
            punctuation_only_construction = (
                definition.kind == "skill"
                and str(getattr(skill_types.get(ref), "value", skill_types.get(ref))) == "construction"
                and bool(definition.roles)
                and not all_slot_roles
                and not any(
                    not str(v).strip().startswith("<") and any(ch.isalnum() for ch in str(v))
                    for v in definition.roles.values()
                )
            )
            explicit_annotation_required = bool(getattr(definition, "explicit_annotation_required", False))
            if (
                fixed_expression
                or punctuation_only_construction
                or explicit_annotation_required
                or (literal_no_slot and has_bracketed_ref)
            ):
                # An expression may explain how its own occurrence attaches.
                # Its token pattern in a different reading cannot teach the chunk.
                matches = [m for m in matches if any(
                    r == ref and supports_occurrence(definition, m, a, b) for a, b, r in occurrences)]
            # A fixed phrase owns its internal edges. A declared external governor still selects its sense.
            exempt = literal_no_slot and _check_dependencies and not requires_external_attachment(definition)
            for start, end, annotated_ref in sorted(occurrences):
                if annotated_ref == ref and not exempt and not any(
                    supports_occurrence(definition, match, start, end) for match in matches
                ):
                    issue("dependency_pattern_unresolved",
                          explain_dependency_failure(ref, definition, matcher, analysis, component_chart, role_evidence, start, end),
                          concept_ref=ref, start=start, end=end)
            if matches:
                pending_matches.append((ref, matches))
                if has_bracketed_ref:
                    for m in matches:
                        annotated_covered_edges.update(match_covered_edges(m, graph, analysis))
        fixed_lexical_spans = {
            (s, e)
            for s, e, r in occurrences
            if (defn := graph.concepts.get(r)) is not None and defn.kind in {"lexical", "communicative_expression"}
        }
        # Course-scoped polysemy closure: when an unannotated Skill Concept match
        # shares its exact covered dependency edges (or binding span) AND its
        # canonical UD pattern with another Skill Concept in the course's full
        # inventory that has a distinct sense, require explicit inline annotation
        # rather than silently auto-crediting.
        def _polysemy_pattern_key(defn: object) -> tuple[str, ...]:
            raw_pat = getattr(defn, "pattern", None)
            roles = getattr(defn, "roles", None) or {}
            branches = (
                list(raw_pat.any_of)
                if hasattr(raw_pat, "any_of")
                else ([raw_pat] if isinstance(raw_pat, str) else [])
            )
            norm_branches: list[str] = []
            for branch in branches:
                clauses = [c.strip() for c in str(branch).split(";") if c.strip()]
                mapped: list[str] = []
                for clause in clauses:
                    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|-\[[^\]]+\]->|<<|<|!|_", clause)
                    mapped.append(" ".join(str(roles.get(t, t)).strip() for t in toks))
                norm_branches.append("; ".join(sorted(mapped)))
            return tuple(sorted(norm_branches))

        pending_skill_sigs: list[
            tuple[
                str,
                str,
                tuple[str, ...],
                frozenset[tuple[int | None, str, int | None]],
                tuple[int, int] | None,
            ]
        ] = []
        for ref, matches in pending_matches:
            defn = graph.definition(ref)
            sense = (defn.sense or "").strip()
            if defn.kind != "skill" or not sense or not getattr(defn, "pattern", None):
                continue
            pat_key = _polysemy_pattern_key(defn)
            for m in matches:
                if m.bindings and any(
                    f_start <= min(b.start for b in m.bindings) and max(b.end for b in m.bindings) <= f_end
                    for f_start, f_end in fixed_lexical_spans
                ):
                    continue
                edges = frozenset(match_covered_edges(m, graph, analysis))
                span = (min(b.start for b in m.bindings), max(b.end for b in m.bindings)) if m.bindings else None
                pending_skill_sigs.append((ref, sense, pat_key, edges, span))
        reported_polysemy: set[tuple[tuple[str, ...], tuple[int, int] | None]] = set()
        for idx, (ref, sense, pat_key, edges, span) in enumerate(pending_skill_sigs):
            if ref in annotated_refs:
                continue
            if edges and edges <= annotated_covered_edges:
                continue
            for other_ref, other_sense, other_pat_key, other_edges, other_span in pending_skill_sigs[idx + 1 :]:
                if other_ref == ref or other_ref in annotated_refs:
                    continue
                if other_sense.casefold() == sense.casefold() or other_pat_key != pat_key:
                    continue
                if prepared is not None and ref not in prepared and other_ref not in prepared:
                    continue
                same_target = (bool(edges) and edges == other_edges) or (not edges and not other_edges and span is not None and span == other_span)
                if not same_target:
                    continue
                key = (pat_key, span)
                if key in reported_polysemy:
                    continue
                reported_polysemy.add(key)
                issue(
                    "ambiguous_dependency_sense",
                    f"Unannotated match is ambiguous between distinct senses: {ref} ({sense}) vs {other_ref} ({other_sense}); annotate the intended concept explicitly",
                    concept_ref=ref,
                    start=span[0] if span else None,
                    end=span[1] if span else None,
                )
        for ref, matches in pending_matches:
            if ref not in annotated_refs and ref not in targets and (prepared is None or ref not in prepared):
                matches = [
                    m for m in matches
                    if not (
                        (edges := match_covered_edges(m, graph, analysis))
                        and edges <= annotated_covered_edges
                    )
                    and not (
                        m.bindings
                        and any(
                            f_start <= min(b.start for b in m.bindings) and max(b.end for b in m.bindings) <= f_end
                            for f_start, f_end in fixed_lexical_spans
                        )
                    )
                ]
            if matches:
                dependency_matches.extend(matches)
                refs.add(ref)
                if ref not in preparation_refs and prepared is not None and ref not in prepared and ref not in matcher.support:
                    issue("unprepared_concept", ref, concept_ref=ref)
                preparation_refs.add(ref)
        # The exact bound occurrence can get its inflection from an overlapping
        # construction, just as it can from a surrounding template.
        licensed = {(b.start, b.end, b.concept_ref) for match in dependency_matches
                    if graph.definition(match.concept_ref).kind == "skill" for b in match.bindings
                    if b.features.get("form") in {"finite", "participle"}}
        tok_by_start = {t.start: t for t in analysis.tokens} if analysis else {}
        licensed_spans = {
            (b.start, b.end)
            for match in dependency_matches
            if graph.definition(match.concept_ref).kind == "skill"
            and str(getattr(skill_types.get(match.concept_ref), "value", skill_types.get(match.concept_ref))) != "word_order"
            for b in match.bindings
            if b.features.get("VerbForm") in {"Fin", "Part", "Ger"}
            or (
                language == "pt" and b.features.get("VerbForm") == "Inf"
                and b.features.get("Number") == "Plur" and b.features.get("Person") in {"1", "3"}
            )
            or (
                b.start in tok_by_start
                and tok_by_start[b.start].pos in {"VERB", "AUX"}
                and tok_by_start[b.start].morphology.get("VerbForm") in {"Fin", "Part", "Ger"}
                and (
                    str(getattr(skill_types.get(match.concept_ref), "value", skill_types.get(match.concept_ref))) == "morphology"
                    or not (graph.definition(match.concept_ref).roles or {}).get(b.role, "").startswith("<")
                    or "VerbForm=" in (graph.definition(match.concept_ref).roles or {}).get(b.role, "")
                )
            )
        }
        word_order_spans = {
            (b.start, b.end)
            for match in dependency_matches
            if str(getattr(skill_types.get(match.concept_ref), "value", skill_types.get(match.concept_ref))) == "word_order"
            and (prepared is None or match.concept_ref in prepared)
            for b in match.bindings
        }
        has_prepared_word_order = bool(word_order_spans)
        licensed_plural_spans = {
            (b.start, b.end)
            for match in dependency_matches
            if graph.definition(match.concept_ref).kind == "skill"
            and str(getattr(skill_types.get(match.concept_ref), "value", skill_types.get(match.concept_ref))) == "morphology"
            and (prepared is None or match.concept_ref in prepared)
            for b in match.bindings
            if "Number=Plur" in (graph.definition(match.concept_ref).roles or {}).get(b.role, "")
        }
        # Map licensed verb spans to their lexical concept_refs so disjoint/fragment
        # verb occurrences (e.g. German separable verbs "fährt ... ab") also receive credit.
        licensed_verb_refs = {
            occ_ref
            for occ_start, occ_end, occ_ref in occurrences
            if (occ_start, occ_end) in licensed_spans
        }
        issues[:] = [i for i in issues if not (
            (
                i.code == "unlicensed_verb_realization"
                and (
                    (i.start, i.end, i.message) in licensed
                    or (i.start, i.end) in licensed_spans
                    or i.message in licensed_verb_refs
                )
            )
            or (
                i.code == "unlicensed_plural_realization"
                and (
                    (i.start, i.end) in licensed_plural_spans
                    or (
                        i.start is not None
                        and i.end is not None
                        and any(i.start <= s and e <= i.end for s, e in licensed_plural_spans)
                    )
                )
            )
            or (
                i.code == "unlicensed_alignment"
                and (has_prepared_word_order or (i.start, i.end) in word_order_spans)
            )
        )]
        literal_covered: set[int] = set()
        for match in dependency_matches:
            defn = graph.definition(match.concept_ref)
            if not defn.roles:
                continue
            for binding in match.bindings:
                if binding.concept_ref is None and (
                    not defn.roles.get(binding.role, "").startswith("<")
                    or (
                        "PRON" in defn.roles.get(binding.role, "")
                        and tok_by_start.get(binding.start) is not None
                        and tok_by_start[binding.start].pos == "PRON"
                        and not any(
                            graph.definition(r).kind == "lexical"
                            and (graph.definition(r).text or "").casefold() == tok_by_start[binding.start].text.casefold()
                            for r in graph.concepts
                        )
                    )
                ):
                    literal_covered.update(range(binding.start, binding.end))
        if literal_covered:
            issues[:] = [
                i for i in issues
                if not (
                    i.code == "uncovered_text"
                    and i.start is not None
                    and i.end is not None
                    and all(
                        idx in literal_covered or unicodedata.category(plain[idx])[0] not in "LMNS"
                        for idx in range(i.start, i.end)
                    )
                )
            ]
        if _check_dependencies and not wholly_fixed:
            if graph.has_structural_patterns:
                if component_chart is None:
                    component_chart = matcher.resolve(plain, include_chart=True)
                structural_matches = structural_dependency_matches(graph, analysis, component_chart, role_evidence)
            # Prepared dependency-only Skills (e.g. direct-object-after-verb) have no
            # surface text to bracket; evaluate them automatically when prepared.
            coverage_matches = list(dependency_matches)
            if prepared is not None:
                already_matched = {m.concept_ref for m in coverage_matches}
                for dep_ref, dep_def in graph.dependency_definitions.items():
                    if dep_ref in prepared and dep_ref not in already_matched and getattr(dep_def, "dependency_only", False):
                        coverage_matches.extend(
                            match_dependencies(
                                dep_ref,
                                dep_def,
                                matcher,
                                analysis,
                                component_chart,
                                role_evidence,
                                language=inventory.language,
                            )
                        )
            lexical_spans = {
                (start, end)
                for start, end, occ_ref in occurrences
                if occ_ref in graph.concepts
                and (
                    graph.definition(occ_ref).kind == "lexical"
                    or not getattr(graph.definition(occ_ref), "pattern", None)
                )
            }
            explicit_det_spans = {
                (start, end)
                for start, end, occ_ref in occurrences
                if occ_ref in graph.concepts
                and not SLOTS.search(graph.definition(occ_ref).text)
                and graph.definition(occ_ref).text.strip().casefold()
                in {"this", "that", "these", "those", "some", "any", "every", "all", "both", "each", "many", "much", "more"}
            }
            for code, message, start, end in dependency_coverage_issues(
                analysis,
                coverage_matches,
                graph,
                fixed_spans,
                structural_matches,
                lexical_spans=lexical_spans,
                explicit_det_spans=explicit_det_spans,
                baseline_edges=getattr(inventory, "closure_baseline_edges", ()),
            ):
                issue(code, message, start=start, end=end)
    for ref in required or set():
        resolved_ref = graph.resolve_ref(ref)
        if resolved_ref not in refs:
            issue("required_construction_missing", ref, concept_ref=resolved_ref)
        if prepared is not None:
            prior = previously_taught if previously_taught is not None else prepared - {graph.resolve_ref(r) for r in required or ()}
            for prerequisite in sorted(graph.prerequisite_refs(resolved_ref) - prior):
                issue("untaught_prerequisite", f"{resolved_ref} requires earlier teaching of {prerequisite}", concept_ref=prerequisite)
    return AnnotationCandidate(
        dependency_matches=dependency_matches,
        structural_matches=structural_matches,
        annotated_text=annotated_text,
        concept_refs=sorted(refs),
        issues=issues,
        unchecked=sorted({check.message for check in unchecked}),
        unchecked_checks=sorted(set(unchecked), key=lambda check: (check.code, check.message)),
        preparation_refs=sorted(preparation_refs),
    )
