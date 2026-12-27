"""Open-world UD v2 text profiling for content leveling and learner overlap.

Runs lexical matching, fixed-chunk matching, and Grew-style UD dependency
pattern detection directly over a LinguisticAnalysis without requiring
annotations or a closed surface chart.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .construction_matching import lexical_citation_head
from .construction_providers import ProviderGraph, cumulative_levels
from .dependency_patterns import (
    DependencyMatch,
    dependency_coverage_issues,
    match_dependencies,
    prune_shadowed_matches,
)
from .inventory_models import SkillConcept, TargetCourseInventory, explicit_support_only_concept_refs
from .korean_analysis import AmbiguousSkill, KoreanInterpretation, WordEnding, derivation_pos
from .korean_numbers import number_reading
from .korean_word_forms import korean_derivation, korean_lexical_choices, korean_lexical_head, nominal_boundary
from .linguistic_analysis import LinguisticAnalysis
from .spanish_analysis import spanish_interpretation
from .ud_enrichment import UD_PERIPHERAL_RELATIONS, is_peripheral_ud_relation

OPENL2_POS_TO_UD: dict[str, frozenset[str]] = {
    "noun": frozenset({"NOUN"}),
    "proper_noun": frozenset({"PROPN"}),
    "verb": frozenset({"VERB", "AUX"}),
    "auxiliary": frozenset({"AUX", "VERB"}),
    "adjective": frozenset({"ADJ"}),
    "adverb": frozenset({"ADV"}),
    "pronoun": frozenset({"PRON", "DET"}),
    "determiner": frozenset({"DET"}),
    "preposition": frozenset({"ADP"}),
    "conjunction": frozenset({"CCONJ", "SCONJ"}),
    "interjection": frozenset({"INTJ"}),
    "numeral": frozenset({"NUM"}),
    "particle": frozenset({"PART"}),
}


class LexicalOccurrence(BaseModel):
    """Exact lexical evidence, which can be a subspan of the displayed word."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    concept_ref: str
    start: int
    end: int


class ChunkMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    concept_ref: str
    text: str
    start: int
    end: int
    level: str | None = None


class PolysemousToken(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str
    lemma: str | None = None
    start: int
    end: int
    candidate_refs: tuple[str, ...]


class DerivedWord(BaseModel):
    """A recognized base and productive suffix without a whole-word entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str
    start: int
    end: int
    base_end: int
    base_refs: tuple[str, ...]
    citation: str
    suffix: str
    pos: str

    def licensed_by(self, definition: SkillConcept) -> bool:
        """Both the suffix and the resulting part of speech must agree."""
        return definition.text == "-" + self.suffix and self.pos == derivation_pos(definition)


class UnmatchedToken(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str
    lemma: str | None = None
    pos: str | None = None
    start: int
    end: int


class UnexplainedEdge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    code: str
    message: str
    start: int | None = None
    end: int | None = None


class PassageAnalysisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    language: str
    level: str | None = None
    content_token_count: int
    matched_token_count: int
    lexical_coverage: float
    grammar_only_token_count: int = 0
    prepared_token_count: int | None = None
    prepared_coverage: float | None = None
    lexical_by_level: dict[str, int] = Field(default_factory=dict)
    matched_lexical_refs: list[str] = Field(default_factory=list)
    lexical_occurrences: list[LexicalOccurrence] = Field(default_factory=list, exclude_if=lambda v: not v)
    matched_chunks: list[ChunkMatch] = Field(default_factory=list)
    matched_skills: list[DependencyMatch] = Field(default_factory=list)
    skills_by_level: dict[str, int] = Field(default_factory=dict)
    polysemous_tokens: list[PolysemousToken] = Field(default_factory=list)
    word_endings: list[WordEnding] = Field(default_factory=list, exclude_if=lambda v: not v)
    derived_words: list[DerivedWord] = Field(default_factory=list, exclude_if=lambda v: not v)
    ambiguous_skills: list[AmbiguousSkill] = Field(default_factory=list, exclude_if=lambda v: not v)
    unmatched_tokens: list[UnmatchedToken] = Field(default_factory=list)
    later_level_tokens: list[UnmatchedToken] = Field(default_factory=list)
    unexplained_core_edges: list[UnexplainedEdge] = Field(default_factory=list)
    peripheral_edges: list[UnexplainedEdge] = Field(default_factory=list)
    peripheral_edges_ignored: int = 0


class _GraphMatcherAdapter:
    """Minimal adapter so match_dependencies can resolve Concept Sets without a chart."""

    def __init__(self, graph: ProviderGraph):
        self.graph = graph

    def slot_provider(self, _ref: str, name: str) -> str:
        return name


_APOSTROPHES = ("'", "\u2019")


def _normalize_apostrophes(text: str) -> str:
    return text.replace("\u2019", "'")


def _adjacent_apostrophe_spans(analysis: LinguisticAnalysis) -> list[tuple[tuple, str]]:
    """Return candidate adjacent token spans joined by an apostrophe without mutating UD token indices.

    Handles Stanza splits like ``aujourd`` + ``'hui``, ``quelqu'`` + ``un``,
    ``d'`` + ``accord``, and chained ``d'`` + ``aujourd`` + ``'hui`` while leaving
    elided definite articles (``l'`` + ``NOUN|ADJ|PROPN``) for standard single-token
    matching. Candidates are emitted in left-to-right order without greedily skipping
    overlapping pairs so callers can match the valid lexical span first.
    """
    tokens = analysis.tokens
    n = len(tokens)
    spans: list[tuple[tuple, str]] = []
    for i in range(n - 1):
        t0 = tokens[i]
        t1 = tokens[i + 1]
        cand_tokens: tuple | None = None
        if (
            i + 2 < n
            and t0.end == t1.start
            and t1.end == tokens[i + 2].start
            and t1.text in _APOSTROPHES
            and any(c.isalpha() for c in t0.text)
            and any(c.isalpha() for c in tokens[i + 2].text)
        ):
            cand_tokens = (t0, t1, tokens[i + 2])
        elif (
            t0.end == t1.start
            and any(c.isalpha() for c in t0.text)
            and any(c.isalpha() for c in t1.text)
        ):
            raw_pair = analysis.text[t0.start : t1.end]
            if any(ch in raw_pair for ch in _APOSTROPHES) and not any(c.isspace() for c in raw_pair):
                cand_tokens = (t0, t1)

        if cand_tokens is not None:
            first, last = cand_tokens[0], cand_tokens[-1]
            # Skip elided definite article + noun/adj/propn (e.g., l'eau, l'ancien, l'Europe, or 3-token l + ' + eau).
            if (
                first.pos == "DET"
                and _normalize_apostrophes(first.text).rstrip("'").casefold() == "l"
                and last.pos in {"NOUN", "ADJ", "PROPN"}
            ):
                continue
            raw_joined = analysis.text[first.start : last.end]
            norm_joined = _normalize_apostrophes(raw_joined).casefold()
            spans.append((cand_tokens, norm_joined))
    return spans


def _lexical_keys(concept, language: str) -> set[str]:
    keys = set()
    raw = concept.text.strip()
    if not raw or "<" in raw:
        return keys
    keys.add(_normalize_apostrophes(raw).casefold())
    head = lexical_citation_head(raw, language, getattr(concept, "pos", None))
    if head:
        keys.add(_normalize_apostrophes(head[1].strip()).casefold())
    return keys


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

_ZH_POS_OVERRIDES: dict[str, frozenset[str]] = {
    "adverb": frozenset({"ADV", "SCONJ", "NOUN"}),
    "noun": frozenset({"NOUN", "ADP", "PART"}),
    "adjective": frozenset({"ADJ", "PART"}),
}


def _pos_compatible(concept_pos: object | None, token_pos: str | None, language: str = "") -> bool:
    if not concept_pos or not token_pos:
        return True
    raw = str(getattr(concept_pos, "value", concept_pos)).casefold()
    if language.startswith("zh") and raw in _ZH_POS_OVERRIDES:
        return token_pos in _ZH_POS_OVERRIDES[raw]
    allowed = OPENL2_POS_TO_UD.get(raw)
    return True if allowed is None else token_pos in allowed


def _chunk_pattern(phrase: str, *, optional_period: bool = False, legacy: bool = False) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    if _CJK_CHAR_RE.search(phrase):
        return re.compile(words, re.IGNORECASE)
    if legacy:
        return re.compile(r"\b" + words + r"\b", re.IGNORECASE)
    if optional_period and phrase.endswith(".") and re.search(r"\w\.$", phrase):
        words = words.removesuffix(r"\.") + r"(?!\w)\.?"
    elif re.match(r"\w", phrase[-1]):
        words += r"(?!\w)"
    if re.match(r"\w", phrase[0]):
        words = r"(?<!\w)" + words
    return re.compile(words, re.IGNORECASE)


def _decompose_cjk_token(
    text: str,
    lexical_index: dict[str, list[tuple[str, object]]],
) -> list[tuple[int, int, str]] | None:
    """Partition an unspaced CJK compound token into 2+ known inventory concepts."""
    n = len(text)
    if n < 2:
        return None
    dp: list[list[tuple[int, int, str]] | None] = [None] * (n + 1)
    dp[0] = []
    for i in range(n):
        if dp[i] is None:
            continue
        for j in range(min(n, i + 4), i, -1):
            if i == 0 and j == n:
                continue
            sub = text[i:j].casefold()
            entries = lexical_index.get(sub)
            if entries:
                cand = dp[i] + [(i, j, entries[0][0])]
                if dp[j] is None or len(cand) < len(dp[j]):
                    dp[j] = cand
    return dp[n] if dp[n] and len(dp[n]) >= 2 else None


_DEFAULT_LEVEL_ORDER: dict[str, int] = {
    "a1": 1,
    "a2": 2,
    "b1": 3,
    "b2": 4,
    "c1": 5,
    "c2": 6,
}


def _level_rank(level: str | None) -> tuple[int, str]:
    if not level:
        return (999, "")
    norm = level.casefold()
    if norm in _DEFAULT_LEVEL_ORDER:
        return (_DEFAULT_LEVEL_ORDER[norm], norm)
    if norm.isdigit():
        return (int(norm), norm)
    return (500, norm)


def _deduplicate_skills_by_level(
    matched_skills: list[DependencyMatch],
    graph: ProviderGraph,
    *,
    preserve_morphology_matches: bool = False,
) -> list[DependencyMatch]:
    """Shadow higher-level semantic sub-senses that add no new token span over an earlier level,
    and collapse duplicate same-level matches with identical token footprints."""
    def _footprint(match: DependencyMatch) -> frozenset[tuple[int, int]]:
        return frozenset((b.start, b.end) for b in match.bindings)

    ordered = sorted(
        matched_skills,
        key=lambda m: (_level_rank(graph.definition_levels.get(m.concept_ref)), -len(_footprint(m))),
    )
    kept: list[tuple[DependencyMatch, tuple[int, str], frozenset[tuple[int, int]]]] = []
    seen_level_fp: set[tuple[str, frozenset[tuple[int, int]]]] = set()
    for m in ordered:
        fp = _footprint(m)
        lvl = graph.definition_levels.get(m.concept_ref) or "unassigned"
        rank = _level_rank(graph.definition_levels.get(m.concept_ref))
        morphology = preserve_morphology_matches and m.concept_ref in graph.morphology_refs
        # A construction may span an inflected verb without teaching that inflection.
        if fp and any(
            k_rank < rank and fp.issubset(k_fp)
            and (not morphology or km.concept_ref in graph.morphology_refs)
            for km, k_rank, k_fp in kept
        ):
            continue
        if fp and (lvl, fp) in seen_level_fp:
            continue
        if fp:
            seen_level_fp.add((lvl, fp))
        kept.append((m, rank, fp))
    return [m for m, _r, _fp in kept]


def _passage_graph(inventory: TargetCourseInventory) -> ProviderGraph:
    levels = {group.level for group in inventory.concept_sets if group.level is not None}
    levels.update((inventory.concept_levels or {}).values())
    return ProviderGraph(inventory, max(levels, default=None))


def analyze_passage(
    inventory: TargetCourseInventory,
    analysis: LinguisticAnalysis,
    *,
    level: str | None = None,
    prepared: set[str] | None = None,
    peripheral_relations: frozenset[str] = UD_PERIPHERAL_RELATIONS,
    graph: ProviderGraph | None = None,
    legacy_coverage: bool = False,
) -> PassageAnalysisReport:
    """Profile raw text against an inventory using open-world UD v2 matching."""
    is_spanish = inventory.language.split("-")[0] == "es"
    if is_spanish and not legacy_coverage:
        analysis = spanish_interpretation(analysis)
    korean = KoreanInterpretation(analysis) if inventory.language.split("-")[0] == "ko" and not legacy_coverage else None
    graph = graph or _passage_graph(inventory)
    adapter = _GraphMatcherAdapter(graph)
    support_refs = explicit_support_only_concept_refs(inventory)
    if prepared is not None:
        prepared_refs: set[str] | None = set(prepared) | support_refs
    elif level is not None:
        allowed_levels = cumulative_levels(inventory, level)
        prepared_refs = {
            ref for ref in graph.concepts
            if (
                ref in support_refs
                or (
                    graph.definition_levels.get(ref) in allowed_levels
                    and (inventory.concept_levels is None or ref in inventory.concept_levels or graph.definition_levels.get(ref) is not None)
                )
            )
        }
    else:
        prepared_refs = None

    # Index lexical Concepts and fixed multi-word / communicative chunks.
    lexical_index: dict[str, list[tuple[str, object]]] = {}
    chunk_patterns: list[tuple[str, str, re.Pattern[str]]] = []
    for ref, concept in graph.concepts.items():
        if concept.kind == "lexical" and "<" not in concept.text:
            for key in _lexical_keys(concept, inventory.language):
                if " " in key:
                    pattern = _chunk_pattern(key, legacy=legacy_coverage)
                    chunk_patterns.append((ref, concept.text, pattern))
                else:
                    lexical_index.setdefault(key, []).append((ref, concept))
        elif concept.kind == "skill" and "<" not in concept.text:
            raw_word = concept.text.strip()
            if raw_word and " " not in raw_word and "/" not in raw_word and any(c.isalpha() for c in raw_word):
                lexical_index.setdefault(_normalize_apostrophes(raw_word).casefold(), []).append((ref, concept))
            elif (
                not legacy_coverage and not getattr(concept, "pattern", None)
                and ref in graph.definition_levels
                # Literal lowercase multi-word forms (e.g. por eso, à quelle heure), excluding slot captions such as Duración.
                and len(raw_word.split()) > 1 and raw_word.islower()
                and all(word.isalpha() for word in raw_word.split())
            ):
                chunk_patterns.append((ref, concept.text, _chunk_pattern(raw_word)))
        elif concept.kind == "communicative_expression" and "<" not in concept.text:
            phrase = concept.text.strip()
            if phrase:
                pattern = _chunk_pattern(phrase, optional_period=True, legacy=legacy_coverage)
                chunk_patterns.append((ref, concept.text, pattern))

    # 1. Match fixed chunks / communicative expressions.
    matched_chunks: list[ChunkMatch] = []
    fixed_spans: set[tuple[int, int]] = set()
    occurrences: set[tuple[int, int, str]] = set()
    for ref, _text, pattern in chunk_patterns:
        for match in pattern.finditer(analysis.text):
            span = (match.start(), match.end())
            if korean and not korean.whole_expression(*span):
                continue
            fixed_spans.add(span)
            occurrences.add((span[0], span[1], ref))
            matched_chunks.append(
                ChunkMatch(
                    concept_ref=ref,
                    text=analysis.text[span[0]:span[1]],
                    start=span[0],
                    end=span[1],
                    level=graph.definition_levels.get(ref),
                )
            )

    # 2. Match lexical tokens deterministically (flagging multi-sense ambiguity).
    content_tokens = [
        tok for tok in analysis.tokens
        if not (tok.pos in {"PUNCT", "SYM"} and not any(c.isalnum() for c in tok.text))
    ]
    matched_token_starts: set[int] = set()
    matched_lexical_refs: set[str] = set()
    lexical_by_level: Counter[str] = Counter()
    polysemous_tokens: list[PolysemousToken] = []
    derived_words: dict[int, DerivedWord] = {}
    numeric_requirements: dict[int, list[set[str]]] = {}
    native_counts: set[int] = set()

    # 2a. Match adjacent apostrophe-joined spans before single-token fallback.
    for span_tokens, norm_joined in _adjacent_apostrophe_spans(analysis):
        span_content = [
            tok for tok in span_tokens
            if not (tok.pos in {"PUNCT", "SYM"} and not any(c.isalnum() for c in tok.text))
        ]
        if not span_content:
            continue
        if any(
            tok.start in matched_token_starts
            or any(start <= tok.start and tok.end <= end for start, end in fixed_spans)
            for tok in span_content
        ):
            continue
        entries = lexical_index.get(norm_joined, ())
        if not entries:
            continue
        candidates = []
        seen_refs: set[str] = set()
        for ref, concept in entries:
            if ref not in seen_refs and any(
                _pos_compatible(getattr(concept, "pos", None), tok.pos, inventory.language)
                for tok in span_content
            ):
                seen_refs.add(ref)
                candidates.append(ref)
        if not candidates:
            for ref, _concept in entries:
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    candidates.append(ref)
        if candidates:
            span_start, span_end = span_tokens[0].start, span_tokens[-1].end
            for tok in span_content:
                matched_token_starts.add(tok.start)
            for ref in candidates:
                occurrences.add((span_start, span_end, ref))
                for tok in span_content:
                    occurrences.add((tok.start, tok.end, ref))
                matched_lexical_refs.add(ref)
            if len(candidates) == 1:
                lvl = graph.definition_levels.get(candidates[0]) or "unassigned"
                lexical_by_level[lvl] += len(span_content)
            else:
                polysemous_tokens.append(
                    PolysemousToken(
                        text=analysis.text[span_start:span_end],
                        lemma=norm_joined,
                        start=span_start,
                        end=span_end,
                        candidate_refs=tuple(sorted(candidates)),
                    )
                )
                levels = {graph.definition_levels.get(ref) or "unassigned" for ref in candidates}
                lexical_by_level[next(iter(levels)) if len(levels) == 1 else "multi-level"] += len(span_content)

    # 2b. Single-token lexical fallback.
    for tok in content_tokens:
        if tok.start in matched_token_starts:
            continue
        if any(start <= tok.start and tok.end <= end for start, end in fixed_spans):
            matched_token_starts.add(tok.start)
            continue
        if korean and tok.start in korean.functional:
            continue
        if korean and (number := number_reading(tok)):
            # All parts of a written number are needed, not alternative
            # senses of a single word. 200미터 needs 이, 백 and 미터.
            requirements: list[set[str]] = []
            for left, right, text, pos in number.lexemes():
                choices = {
                    ref for ref, item in lexical_index.get(text, ())
                    if item.kind == "lexical" and item.pos == pos
                }
                if not choices and pos == "classifier":
                    # Some units are ordinary nouns (e.g. 곳 or 상자).
                    choices = {
                        ref for ref, item in lexical_index.get(text, ())
                        if item.kind == "lexical" and item.pos == "noun"
                    }
                requirements.append(choices)
                if len(choices) > 1:
                    polysemous_tokens.append(PolysemousToken(
                        text=analysis.text[left:right], lemma=text, start=left, end=right,
                        candidate_refs=tuple(sorted(choices)),
                    ))
                occurrences.update((left, right, ref) for ref in choices)
                matched_lexical_refs.update(choices)
            numeric_requirements[tok.start] = requirements
            if number.native:
                native_counts.add(tok.start)
            if all(requirements):
                matched_token_starts.add(tok.start)
                # A requirement may have alternative readings. Count the
                # latest of the first available levels for the components.
                levels = (min((graph.definition_levels.get(ref) or "unassigned" for ref in options), key=_level_rank)
                          for options in requirements)
                lexical_by_level[max(levels, key=_level_rank)] += 1
            continue
        candidates = []
        seen_refs: set[str] = set()
        surface_key = _normalize_apostrophes(tok.text).casefold()
        lemma_key = _normalize_apostrophes(tok.lemma or "").casefold()
        probes = [surface_key] if surface_key else []
        if lemma_key and lemma_key != surface_key:
            probes.append(lemma_key)
        korean_head = korean_lexical_head(tok) if korean else None
        # In inflected Korean the whole surface can itself be a different
        # headword (e.g. 살). Prefer the anchored morphological analysis.
        if korean_head and tok.morphemes:
            probes = []
        for probe in probes:
            for ref, concept in lexical_index.get(probe, ()):
                if ref not in seen_refs and _pos_compatible(getattr(concept, "pos", None), tok.pos, inventory.language):
                    seen_refs.add(ref)
                    candidates.append(ref)
            if candidates:
                break
        if not candidates and korean_head:
            for key, allowed_pos in korean_lexical_choices(tok, korean_head):
                candidates = [
                    ref for ref, concept in lexical_index.get(key, ())
                    if concept.kind == "lexical" and concept.pos in allowed_pos
                ]
                if candidates:
                    break
        if not candidates and korean and (derived := korean_derivation(tok)):
            candidates = [
                ref for ref, concept in lexical_index.get(derived.base, ())
                if concept.kind == "lexical" and concept.pos == "noun"
            ]
            if candidates:
                derived_words[tok.start] = DerivedWord(
                    text=tok.text, start=tok.start, end=tok.end, base_end=tok.start + len(derived.base),
                    base_refs=tuple(sorted(candidates)), citation=derived.citation, suffix=derived.suffix, pos=derived.pos,
                )
        if not candidates and inventory.language.startswith(("zh", "ja")) and _CJK_CHAR_RE.search(tok.text):
            parts = _decompose_cjk_token(tok.text, lexical_index)
            if parts:
                matched_token_starts.add(tok.start)
                for p_start, p_end, ref in parts:
                    occurrences.add((tok.start + p_start, tok.start + p_end, ref))
                    matched_lexical_refs.add(ref)
                part_levels = [graph.definition_levels.get(ref) or "unassigned" for _, _, ref in parts]
                max_lvl = max(part_levels, key=_level_rank)
                lexical_by_level[max_lvl] += 1
                continue
        if candidates:
            matched_token_starts.add(tok.start)
            word = derived_words.get(tok.start)
            for ref in candidates:
                occurrences.add((tok.start, word.base_end if word else tok.end, ref))
                matched_lexical_refs.add(ref)
            if len(candidates) == 1:
                lvl = graph.definition_levels.get(candidates[0]) or "unassigned"
                lexical_by_level[lvl] += 1
            else:
                polysemous_tokens.append(
                    PolysemousToken(
                        text=tok.text,
                        lemma=tok.lemma,
                        start=tok.start,
                        end=tok.end,
                        candidate_refs=tuple(sorted(candidates)),
                    )
                )
                levels = {graph.definition_levels.get(ref) or "unassigned" for ref in candidates}
                lexical_by_level[next(iter(levels)) if len(levels) == 1 else "multi-level"] += 1

    # 3. Run open-world UD dependency pattern detectors.
    matched_skills: list[DependencyMatch] = []
    skills_by_level: Counter[str] = Counter()
    for ref, definition in graph.dependency_definitions.items():
        matches = match_dependencies(
            ref,
            definition,
            adapter,
            korean.for_form(definition.text) if korean else analysis,
            None,
            occurrences,
            language=inventory.language,
            supports=korean.supports if korean else None,
        )
        if matches:
            matched_skills.extend(matches)
    ambiguous_skills = []
    if korean:
        matched_skills, ambiguous_skills = korean.resolve_senses(matched_skills, graph)
    # Collect literal / lemma-constrained anchor token coverage BEFORE shadowing prunes narrower matches
    # (so e.g. `put <noun> <place>` shadowing `in <place>` does not strip coverage from `in`).
    grammar_starts: dict[str, set[int]] = defaultdict(set)
    for m in matched_skills:
        definition = graph.definition(m.concept_ref)
        roles = definition.roles or {}
        anchors = () if legacy_coverage else getattr(definition, "coverage_anchors", ())
        for binding in m.bindings:
            role_spec = roles.get(binding.role, "<")
            is_anchor = not legacy_coverage and (
                binding.role in anchors
                or not role_spec.startswith("<")
                or "lemma=" in role_spec
            )
            if binding.concept_ref is None and is_anchor:
                grammar_starts[m.concept_ref].add(binding.start)
            if korean and korean.owns_function_word(definition, m, binding):
                grammar_starts[m.concept_ref].add(binding.start)

    matched_skills = prune_shadowed_matches(matched_skills, graph, analysis)
    if korean:
        # A whole-word entry takes priority. For other nouns require
        # both a lexical base and a suffix rule on the same word. A
        # bare spelling match could treat 수도 (capital city) as the
        # base of 수도원 (monastery).
        for match in matched_skills:
            definition = graph.definition(match.concept_ref)
            if derivation_pos(definition) != "noun":
                continue
            for binding in match.bindings:
                if binding.role not in definition.practice or binding.start in matched_token_starts:
                    continue
                tok = korean.tokens[binding.start]
                boundary = nominal_boundary(tok)
                if not boundary or definition.text != "-" + boundary.suffix:
                    continue
                bases = tuple(sorted(
                    ref for ref, concept in lexical_index.get(boundary.base, ())
                    if concept.kind == "lexical" and concept.pos == "noun"
                ))
                if not bases:
                    continue
                end = tok.start + len(boundary.base)
                derived_words[tok.start] = DerivedWord(
                    text=tok.text, start=tok.start, end=tok.end, base_end=end, base_refs=bases,
                    citation=boundary.citation, suffix=boundary.suffix, pos="noun",
                )
                occurrences.update((tok.start, end, ref) for ref in bases)
                matched_lexical_refs.update(bases)
                matched_token_starts.add(tok.start)
                levels = {graph.definition_levels.get(r) or "unassigned" for r in bases}
                lexical_by_level[next(iter(levels)) if len(levels) == 1 else "multi-level"] += 1
                if len(bases) > 1:
                    polysemous_tokens.append(PolysemousToken(
                        text=boundary.base, lemma=boundary.base, start=tok.start, end=end, candidate_refs=bases,
                    ))
    for m in _deduplicate_skills_by_level(
        matched_skills, graph, preserve_morphology_matches=is_spanish and not legacy_coverage,
    ):
        lvl = graph.definition_levels.get(m.concept_ref) or "unassigned"
        skills_by_level[lvl] += 1
    for chunk in matched_chunks:
        if graph.concepts[chunk.concept_ref].kind == "skill":
            skills_by_level[chunk.level or "unassigned"] += 1

    # An anchor can explain a function word without matching a lexical sense or its open slots.
    grammar_only_starts = {start for starts in grammar_starts.values() for start in starts} - matched_token_starts
    matched_token_starts.update(grammar_only_starts)
    unmatched_tokens = [
        UnmatchedToken(text=tok.text, lemma=tok.lemma, pos=tok.pos, start=tok.start, end=tok.end)
        for tok in content_tokens
        if tok.start not in matched_token_starts
    ]

    # Compute checkpoint/level-prepared coverage separately from course-wide recognition.
    prepared_token_count: int | None = None
    prepared_coverage: float | None = None
    later_level_tokens: list[UnmatchedToken] = []
    if prepared_refs is not None:
        prepared_starts: set[int] = set()
        for chunk in matched_chunks:
            if chunk.concept_ref in prepared_refs:
                for tok in content_tokens:
                    if chunk.start <= tok.start and tok.end <= chunk.end:
                        prepared_starts.add(tok.start)
        for ref in grammar_starts.keys() & prepared_refs:
            prepared_starts.update(grammar_starts[ref])
        for start, _end, ref in occurrences:
            if ref in prepared_refs and start not in derived_words:
                prepared_starts.add(start)
        # Knowing a base noun alone does not establish the derived word.
        for match in matched_skills if derived_words else ():
            if match.concept_ref not in prepared_refs:
                continue
            definition = graph.definition(match.concept_ref)
            for b in match.bindings:
                word = derived_words.get(b.start)
                if (word and b.role in definition.practice and word.licensed_by(definition)
                        and prepared_refs.intersection(word.base_refs)):
                    prepared_starts.add(word.start)
        if numeric_requirements:
            for match in matched_skills:
                if graph.definition(match.concept_ref).text == "고유어 수 + 단위 명사":
                    for binding in match.bindings:
                        if binding.start in native_counts:
                            numeric_requirements[binding.start].append({match.concept_ref})
                            native_counts.remove(binding.start)
            for start, requirements in numeric_requirements.items():
                if start in native_counts or not all(options & prepared_refs for options in requirements):
                    prepared_starts.discard(start)
                else:
                    prepared_starts.add(start)
        for tok in content_tokens:
            if tok.start in matched_token_starts and tok.start not in prepared_starts:
                later_level_tokens.append(
                    UnmatchedToken(text=tok.text, lemma=tok.lemma, pos=tok.pos, start=tok.start, end=tok.end)
                )
        prepared_token_count = sum(1 for tok in content_tokens if tok.start in prepared_starts)
        prepared_coverage = round(prepared_token_count / len(content_tokens), 4) if content_tokens else 1.0

    # 4. Evaluate tiered UD edge coverage (keeping peripheral edges visible).
    unexplained_core_edges = [
        UnexplainedEdge(code=code, message=message, start=start, end=end)
        for code, message, start, end in dependency_coverage_issues(
            korean.source if korean else analysis,
            matched_skills,
            graph,
            fixed_spans,
            peripheral_relations=peripheral_relations,
            occurrences=occurrences,
            baseline_edges=getattr(inventory, "closure_baseline_edges", ()),
        )
    ]
    by_start = {tok.start: tok for tok in analysis.tokens}
    peripheral_edges = [
        UnexplainedEdge(
            code="peripheral_dependency",
            message=f"{by_start[tok.head_start].text} -[{tok.dependency}]-> {tok.text}",
            start=tok.start,
            end=tok.end,
        )
        for tok in content_tokens
        if tok.dependency
        and tok.dependency.lower() != "root"
        and tok.head_start in by_start
        and is_peripheral_ud_relation(tok.dependency, peripheral_relations)
        and not any(
            start <= min(by_start[tok.head_start].start, tok.start)
            and max(by_start[tok.head_start].end, tok.end) <= end
            for start, end in fixed_spans
        )
    ]

    total = len(content_tokens)
    covered = total - len(unmatched_tokens)
    unleveled_covered = max(0, covered - sum(lexical_by_level.values()))
    if unleveled_covered > 0:
        lexical_by_level["other"] += unleveled_covered
    return PassageAnalysisReport(
        text=analysis.text,
        language=inventory.language,
        level=level,
        content_token_count=total,
        matched_token_count=covered,
        lexical_coverage=round(covered / total, 4) if total else 1.0,
        grammar_only_token_count=sum(tok.start in grammar_only_starts for tok in content_tokens),
        prepared_token_count=prepared_token_count,
        prepared_coverage=prepared_coverage,
        lexical_by_level=dict(sorted(lexical_by_level.items())),
        matched_lexical_refs=sorted(matched_lexical_refs),
        lexical_occurrences=[
            LexicalOccurrence(concept_ref=ref, start=start, end=end)
            for start, end, ref in sorted(occurrences) if ref in matched_lexical_refs
        ] if korean else [],
        matched_chunks=matched_chunks,
        matched_skills=matched_skills,
        skills_by_level=dict(sorted(skills_by_level.items())),
        polysemous_tokens=polysemous_tokens,
        word_endings=korean.endings if korean else [],
        derived_words=list(derived_words.values()),
        ambiguous_skills=ambiguous_skills,
        unmatched_tokens=unmatched_tokens,
        later_level_tokens=later_level_tokens,
        unexplained_core_edges=unexplained_core_edges,
        peripheral_edges=peripheral_edges,
        peripheral_edges_ignored=len(peripheral_edges),
    )


class NamedPassage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    source: str
    sentences: tuple[str, ...]


class PassageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    source: str
    sentence_count: int
    content_token_count: int
    matched_token_count: int
    lexical_coverage: float
    grammar_only_token_count: int = 0
    prepared_token_count: int | None = None
    prepared_coverage: float | None = None
    closed_sentence_count: int
    sentence_closure_rate: float
    matched_skill_count: int
    matched_chunk_count: int
    unexplained_core_edge_count: int


class LemmaCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    lemma: str
    pos: str | None = None
    count: int
    examples: tuple[str, ...] = ()


class EdgePatternCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    pattern: str
    count: int
    examples: tuple[str, ...] = ()


class SkillCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    concept_ref: str
    count: int


class PassageCorpusReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: str
    level: str | None = None
    passage_count: int
    sentence_count: int
    content_token_count: int
    matched_token_count: int
    lexical_coverage: float
    grammar_only_token_count: int = 0
    prepared_token_count: int | None = None
    prepared_coverage: float | None = None
    closed_sentence_count: int
    sentence_closure_rate: float
    total_matched_skills: int
    total_matched_chunks: int
    total_unexplained_core_edges: int
    lexical_by_level: dict[str, int] = Field(default_factory=dict)
    skills_by_level: dict[str, int] = Field(default_factory=dict)
    passages: list[PassageSummary] = Field(default_factory=list)
    top_missing_lemmas: list[LemmaCount] = Field(default_factory=list)
    top_later_level_lemmas: list[LemmaCount] = Field(default_factory=list)
    top_unexplained_edges: list[EdgePatternCount] = Field(default_factory=list)
    top_matched_skills: list[SkillCount] = Field(default_factory=list)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def _split_text_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        for part in _SENTENCE_SPLIT_RE.split(line):
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _load_json_passages(file_path: Path) -> list[NamedPassage]:
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    source = file_path.name
    if isinstance(raw, dict):
        passages: list[NamedPassage] = []
        for name, value in raw.items():
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                sents = tuple(s.strip() for s in value if s.strip())
                if sents:
                    passages.append(NamedPassage(name=str(name), source=source, sentences=sents))
            elif isinstance(value, str) and value.strip():
                sents = tuple(_split_text_sentences(value))
                if sents:
                    passages.append(NamedPassage(name=str(name), source=source, sentences=sents))
        return passages
    if isinstance(raw, list) and raw:
        if all(isinstance(item, str) for item in raw):
            sents = tuple(s.strip() for s in raw if s.strip())
            return [NamedPassage(name=file_path.stem, source=source, sentences=sents)] if sents else []
        if all(isinstance(item, list) and len(item) >= 2 and isinstance(item[-1], str) for item in raw):
            grouped: dict[str, list[str]] = defaultdict(list)
            for item in raw:
                text = item[-1].strip()
                if text:
                    grouped[str(item[0])].append(text)
            return [
                NamedPassage(name=name, source=source, sentences=tuple(sents))
                for name, sents in grouped.items()
                if sents
            ]
    return []


def _load_markdown_passages(file_path: Path) -> list[NamedPassage]:
    text = file_path.read_text(encoding="utf-8")
    sections: list[tuple[str, list[str]]] = []
    current_name: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_name is not None:
                sections.append((current_name, current_lines))
            current_name = line[3:].strip()
            current_lines = []
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        sections.append((current_name, current_lines))
    if sections:
        passages: list[NamedPassage] = []
        for name, lines in sections:
            sents = tuple(_split_text_sentences("\n".join(lines)))
            if sents:
                passages.append(NamedPassage(name=name, source=file_path.name, sentences=sents))
        return passages
    sents = tuple(_split_text_sentences(text))
    return [NamedPassage(name=file_path.stem, source=file_path.name, sentences=sents)] if sents else []


def load_passages_from_path(path: Path) -> list[NamedPassage]:
    """Load named passages from a file (.json, .md, .txt) or directory."""
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".json":
            return _load_json_passages(path)
        if suffix == ".md":
            return _load_markdown_passages(path)
        sents = tuple(_split_text_sentences(path.read_text(encoding="utf-8")))
        return [NamedPassage(name=path.stem, source=path.name, sentences=sents)] if sents else []

    if not path.is_dir():
        return []

    # Prefer source-data/ when pointed at a report bundle directory containing analysis/ outputs.
    search_root = path / "source-data" if (path / "source-data").is_dir() else path
    passages: list[NamedPassage] = []
    for candidate in sorted(search_root.rglob("*")):
        if not candidate.is_file():
            continue
        if "analysis" in candidate.relative_to(search_root).parts:
            continue
        if candidate.suffix.lower() not in {".json", ".md", ".txt"}:
            continue
        passages.extend(load_passages_from_path(candidate))
    return passages


def analyze_passage_corpus(
    inventory: TargetCourseInventory,
    passages: list[NamedPassage],
    analyze_fn: Callable[[str], LinguisticAnalysis | None],
    *,
    level: str | None = None,
    top_n: int = 15,
) -> PassageCorpusReport:
    """Profile a corpus of named passages and aggregate coverage & UD gap statistics."""
    graph = _passage_graph(inventory)
    summaries: list[PassageSummary] = []

    total_sentences = 0
    total_tokens = 0
    total_matched = 0
    total_grammar_only = 0
    total_prepared = 0
    total_closed = 0
    total_skills = 0
    total_chunks = 0
    total_unexplained = 0

    lexical_by_level: Counter[str] = Counter()
    skills_by_level: Counter[str] = Counter()
    missing_counts: Counter[tuple[str, str | None]] = Counter()
    missing_examples: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    later_counts: Counter[tuple[str, str | None]] = Counter()
    later_examples: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    edge_counts: Counter[str] = Counter()
    edge_examples: dict[str, list[str]] = defaultdict(list)
    skill_counts: Counter[str] = Counter()

    for passage in passages:
        p_sents = 0
        p_tokens = 0
        p_matched = 0
        p_grammar_only = 0
        p_prepared = 0
        p_closed = 0
        p_skills = 0
        p_chunks = 0
        p_unexplained = 0

        for sentence in passage.sentences:
            analysis = analyze_fn(sentence)
            if analysis is None:
                continue
            report = analyze_passage(inventory, analysis, level=level, graph=graph)
            p_sents += 1
            p_tokens += report.content_token_count
            p_matched += report.matched_token_count
            p_grammar_only += report.grammar_only_token_count
            if report.prepared_token_count is not None:
                p_prepared += report.prepared_token_count
            if not report.unexplained_core_edges:
                p_closed += 1
            fixed_skills = [chunk for chunk in report.matched_chunks if graph.concepts[chunk.concept_ref].kind == "skill"]
            p_skills += len(report.matched_skills) + len(fixed_skills)
            p_chunks += len(report.matched_chunks)
            p_unexplained += len(report.unexplained_core_edges)

            lexical_by_level.update(report.lexical_by_level)
            skills_by_level.update(report.skills_by_level)
            for match in report.matched_skills:
                skill_counts[match.concept_ref] += 1
            for chunk in fixed_skills:
                skill_counts[chunk.concept_ref] += 1
            for tok in report.unmatched_tokens:
                key = ((tok.lemma or tok.text).casefold(), tok.pos)
                missing_counts[key] += 1
                if len(missing_examples[key]) < 3 and tok.text not in missing_examples[key]:
                    missing_examples[key].append(tok.text)
            for tok in report.later_level_tokens:
                key = ((tok.lemma or tok.text).casefold(), tok.pos)
                later_counts[key] += 1
                if len(later_examples[key]) < 3 and tok.text not in later_examples[key]:
                    later_examples[key].append(tok.text)

            by_start = {t.start: t for t in analysis.tokens}
            for edge in report.unexplained_core_edges:
                tok = by_start.get(edge.start) if edge.start is not None else None
                head = by_start.get(tok.head_start) if tok is not None else None
                if tok is not None and head is not None and tok.dependency:
                    pat = f"{head.pos} -[{tok.dependency}]-> {tok.pos}"
                    ex = f"{head.text} -[{tok.dependency}]-> {tok.text}"
                else:
                    pat = edge.code
                    ex = edge.message
                edge_counts[pat] += 1
                if len(edge_examples[pat]) < 4 and ex not in edge_examples[pat]:
                    edge_examples[pat].append(ex)

        summaries.append(
            PassageSummary(
                name=passage.name,
                source=passage.source,
                sentence_count=p_sents,
                content_token_count=p_tokens,
                matched_token_count=p_matched,
                lexical_coverage=round(p_matched / p_tokens, 4) if p_tokens else 1.0,
                grammar_only_token_count=p_grammar_only,
                prepared_token_count=p_prepared if level is not None else None,
                prepared_coverage=(round(p_prepared / p_tokens, 4) if p_tokens else 1.0) if level is not None else None,
                closed_sentence_count=p_closed,
                sentence_closure_rate=round(p_closed / p_sents, 4) if p_sents else 1.0,
                matched_skill_count=p_skills,
                matched_chunk_count=p_chunks,
                unexplained_core_edge_count=p_unexplained,
            )
        )
        total_sentences += p_sents
        total_tokens += p_tokens
        total_matched += p_matched
        total_grammar_only += p_grammar_only
        total_prepared += p_prepared
        total_closed += p_closed
        total_skills += p_skills
        total_chunks += p_chunks
        total_unexplained += p_unexplained

    return PassageCorpusReport(
        language=inventory.language,
        level=level,
        passage_count=len(summaries),
        sentence_count=total_sentences,
        content_token_count=total_tokens,
        matched_token_count=total_matched,
        lexical_coverage=round(total_matched / total_tokens, 4) if total_tokens else 1.0,
        grammar_only_token_count=total_grammar_only,
        prepared_token_count=total_prepared if level is not None else None,
        prepared_coverage=(round(total_prepared / total_tokens, 4) if total_tokens else 1.0) if level is not None else None,
        closed_sentence_count=total_closed,
        sentence_closure_rate=round(total_closed / total_sentences, 4) if total_sentences else 1.0,
        total_matched_skills=total_skills,
        total_matched_chunks=total_chunks,
        total_unexplained_core_edges=total_unexplained,
        lexical_by_level=dict(sorted(lexical_by_level.items())),
        skills_by_level=dict(sorted(skills_by_level.items())),
        passages=summaries,
        top_missing_lemmas=[
            LemmaCount(lemma=lemma, pos=pos, count=cnt, examples=tuple(missing_examples[(lemma, pos)]))
            for (lemma, pos), cnt in missing_counts.most_common(top_n)
        ],
        top_later_level_lemmas=[
            LemmaCount(lemma=lemma, pos=pos, count=cnt, examples=tuple(later_examples[(lemma, pos)]))
            for (lemma, pos), cnt in later_counts.most_common(top_n)
        ],
        top_unexplained_edges=[
            EdgePatternCount(pattern=pat, count=cnt, examples=tuple(edge_examples[pat]))
            for pat, cnt in edge_counts.most_common(top_n)
        ],
        top_matched_skills=[
            SkillCount(concept_ref=ref, count=cnt)
            for ref, cnt in skill_counts.most_common(top_n)
        ],
    )
