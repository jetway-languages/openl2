"""One authored-material review representation for the viewer and MCP.

This is not an exercise generator: prompts, modalities and answer acceptance
that the source does not define remain unspecified.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .analysis_store import AnalysisStore, TextLocation
from .annotation_syntax import AnnotationNode, decomposition_parts
from .build_session import build_index
from .concept_occurrences import ConceptOccurrence, resolve_occurrence, select_surface
from .dependency_patterns import match_dependencies
from .inventory_models import CourseConceptReferenceResolver, TargetCourseInventory, explicit_support_only_concept_refs
from .learning_units import lexical_literal_realizations, project_literal_range
from .linguistic_analysis import LinguisticAnalysis
from .surface_alignment import interpreted_analysis
from .task_files import QuestionResponseSettings, TaskDocument, TaskExercise, TaskLesson, TaskScriptTurn
from .task_material_text import normalize_course_concept_ref, parse_annotated_text, render_nodes
from .vocab_packs import VocabPackDocument

REVIEW_BOUNDARY = (
    "This preview follows the order of the course material. "
    "The application schedules practice, chooses among the allowed modes and decides when to show hints "
    "and which replies to accept."
)

REALIZATION_WALKTHROUGH_NOTE = (
    "> " + REVIEW_BOUNDARY + " "
    "Try the blanks before reading the answers. Authored spans come from annotations. "
    "Inferred spans rely on analysis or matching. For a projected blank, the application can choose other words. "
    "Try a short meaning cue in the learner’s language. What must the learner work out? "
    "Hint inputs and expected replies are shown for review."
)

_HAN_KANA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_WRITTEN_CUE_NOTE = "The same characters appear elsewhere. Check whether they give away the answer"
_WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)
_SPACE_DELIMITED_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\u0100-\u024F\u0370-\u03FF\u0400-\u04FF\u0620-\u065F\u0660-\u0669\u066E-\u06D3\u06F0-\u06F90-9]")


@dataclass(frozen=True)
class ExercisePreviewContext:
    focus_targets: dict[str, dict[str, Any]] = dc_field(default_factory=dict)
    catalog: dict[str, dict[str, Any]] = dc_field(default_factory=dict)
    presentation_explanations: dict[str, str] = dc_field(default_factory=dict)
    presentation_explanation_ids: dict[str, str] = dc_field(default_factory=dict)
    ud_pattern_refs: frozenset[str] = dc_field(default_factory=frozenset)
    support_only_refs: frozenset[str] = dc_field(default_factory=frozenset)
    skill_definitions: dict[str, Any] = dc_field(default_factory=dict)
    decomposition_children: dict[str, frozenset[str]] = dc_field(default_factory=dict)
    analysis_store: AnalysisStore | None = None
    language: str = "en"
    resolve_ref: Callable[[str], str] = normalize_course_concept_ref
    location: TextLocation | None = None

    def for_exercise(self, exercise_id: str | None) -> ExercisePreviewContext:
        if self.location is None or not exercise_id:
            return self
        return replace(self, location=self.location.model_copy(update={"exercise_id": exercise_id}))

    def analysis_for(self, text: str) -> LinguisticAnalysis | None:
        if not self.analysis_store or not text:
            return None
        return self.analysis_store.resolve(self.language, text, self.location).analysis


class PreviewField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    text: str
    format: Literal["plain", "inline_code"] = "plain"
    audience: Literal["learner", "reviewer"] = "learner"
    source: Literal["authored", "unavailable", "projected", "inferred"] = "authored"
    source_path: str = ""

    @property
    def display_label(self) -> str:
        return self.label + (" — reviewer only" if self.audience == "reviewer" else "")


class ExercisePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    fields: list[PreviewField] = Field(default_factory=list)

    def markdown(self, reference: str = "") -> str:
        heading = self.title + (f" · {reference}" if reference else "")
        lines = [f"### {_markdown_text(heading)}"]
        for field in self.fields:
            parts = re.split(r"(`[^`]+`)", field.text) if field.format == "inline_code" else [field.text]
            text = "".join(
                part if field.format == "inline_code" and part.startswith("`") and part.endswith("`")
                else _markdown_text(part)
                for part in parts
            )
            lines.append(f"**{_markdown_text(field.display_label)}:** {text}")
        return "\n\n".join(lines)


def _markdown_text(text: str) -> str:
    # Source text must not become headings, links, HTML or reviewer markup.
    escaped = re.sub(r"([\\`*_\[\]<>|])", r"\\\1", text)
    escaped = re.sub(r"(?m)^([ \t]*)([#+~\-])", r"\1\\\2", escaped)
    escaped = re.sub(r"(?m)^([ \t]*\d+)([.)])(?=\s)", r"\1\\\2", escaped)
    return escaped.replace("\n", "  \n")


def _plain(text: str | None, annotated: str | None) -> str:
    if text is not None:
        return text
    return render_nodes(parse_annotated_text(annotated)) if annotated else ""


def _build_ref_resolver(
    inventory: TargetCourseInventory | None, targets: Sequence[dict[str, Any]],
) -> Callable[[str], str]:
    if inventory is None:
        # A standalone preview can match an explicit target ID to the bare
        # selector in presentation_concepts. Leave other aliases unresolved.
        refs = {t.get("ref") for t in targets}

        def _standalone(raw_ref: str) -> str:
            ref = normalize_course_concept_ref(raw_ref)
            if ref not in refs and not ref.startswith("concept:") and f"concept:{ref}" in refs:
                return f"concept:{ref}"
            return ref

        return _standalone
    resolver = CourseConceptReferenceResolver(inventory)

    def _resolve(raw_ref: str) -> str:
        try:
            return resolver.resolve(raw_ref)
        except (KeyError, ValueError):
            return normalize_course_concept_ref(raw_ref)

    return _resolve


def _inventory_catalog(
    inventory: TargetCourseInventory | None,
    resolve_ref: Callable[[str], str],
) -> tuple[dict[str, dict[str, Any]], frozenset[str], dict[str, Any], dict[str, frozenset[str]]]:
    if inventory is None:
        return {}, frozenset(), {}, {}
    catalog: dict[str, dict[str, Any]] = {}
    ud_refs: set[str] = set()
    skill_defs: dict[str, Any] = {}
    decomp_children: dict[str, frozenset[str]] = {}

    def record_parts(ref: str, text: str, decomposition: str | None) -> None:
        try:
            parts = decomposition_parts(text, decomposition, resolve_ref, ref)
        except ValueError:
            # Invalid decompositions belong in validation, never as evidence for a blank.
            return
        if parts:
            catalog[ref]["parts"] = tuple(part for part in parts if not part.expanded)
            decomp_children[ref] = frozenset(part.ref for part in parts)

    for concept in inventory.concepts:
        ref = f"concept:{concept.key}"
        catalog[ref] = {
            "ref": ref,
            "kind": concept.kind,
            "text": concept.text,
            **({"features": concept.features} if getattr(concept, "features", None) else {}),
            **({"sense": concept.sense} if concept.sense else {}),
            **({"pos": str(concept.pos.value if hasattr(concept.pos, "value") else concept.pos)} if concept.pos else {}),
        }
        record_parts(ref, concept.text, concept.decomposition)
    for skill in inventory.skills:
        for skill_concept in skill.concepts:
            ref = f"concept:{skill.key}.{skill_concept.key}"
            catalog[ref] = {
                "ref": ref,
                "kind": "skill",
                "text": skill_concept.text,
                **({"sense": skill_concept.sense} if skill_concept.sense else {}),
                **({"pos": str(skill_concept.pos.value if hasattr(skill_concept.pos, "value") else skill_concept.pos)} if skill_concept.pos else {}),
                "skill": {"key": skill.key, "name": skill.name, "type": skill.type},
            }
            if skill_concept.pattern:
                skill_defs[ref] = skill_concept
                if not skill_concept.explicit_annotation_required:
                    ud_refs.add(ref)
            record_parts(ref, skill_concept.text, skill_concept.decomposition)
    return catalog, frozenset(ud_refs), skill_defs, decomp_children


def build_exercise_preview_context(
    targets: Sequence[dict[str, Any]],
    exercises: Sequence[TaskExercise],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    language: str | None = None,
    level: str = "",
    task_id: str = "",
    pack_id: str = "",
) -> ExercisePreviewContext:
    def index():
        resolve = _build_ref_resolver(inventory, targets)
        support = frozenset(explicit_support_only_concept_refs(inventory)) if inventory else frozenset()
        return resolve, _inventory_catalog(inventory, resolve), support

    # A standalone preview depends on the task's targets, even without an inventory.
    resolve_ref, catalog_parts, support_only_refs = (
        index() if inventory is None else build_index("exercise_preview", inventory, index)
    )
    catalog, ud_refs, skill_defs, decomp_children = catalog_parts
    resolved_lang = language or (getattr(inventory, "language", None) or "en")
    focus_targets: dict[str, dict[str, Any]] = {}
    for target in targets:
        raw_ref = str(target.get("ref") or "")
        if not raw_ref:
            continue
        resolved = resolve_ref(raw_ref)
        merged = {**catalog.get(resolved, {}), **target, "ref": resolved}
        focus_targets[resolved] = merged
    explanations: dict[str, str] = {}
    explanation_ids: dict[str, str] = {}
    for index, exercise in enumerate(exercises):
        if exercise.type != "presentation" or not exercise.explanation:
            continue
        ex_id = exercise.id or f"P{index + 1}"
        introduced = [resolve_ref(ref) for ref in exercise.presentation_concepts]
        if not introduced and exercise.annotated_text:
            introduced = list(_resolved_refs_in_annotated(exercise.annotated_text, resolve_ref))
        for ref in introduced:
            if ref not in explanations:
                explanations[ref] = exercise.explanation
                explanation_ids[ref] = ex_id
    location = None
    if level and pack_id:
        location = TextLocation.for_pack(level, pack_id)
    elif level and task_id:
        location = TextLocation(level=level, task_id=task_id, lesson_type="core")
    return ExercisePreviewContext(
        focus_targets=focus_targets,
        catalog=catalog,
        presentation_explanations=explanations,
        presentation_explanation_ids=explanation_ids,
        ud_pattern_refs=ud_refs,
        support_only_refs=support_only_refs,
        skill_definitions=skill_defs,
        decomposition_children=decomp_children,
        analysis_store=analysis_store,
        language=resolved_lang,
        location=location,
        resolve_ref=resolve_ref,
    )


def _collect_positioned_spans(
    nodes: list[str | AnnotationNode],
    resolve_ref: Callable[[str], str],
    offset: int = 0,
) -> tuple[int, list[tuple[int, int, str, str, str]]]:
    spans: list[tuple[int, int, str, str, str]] = []
    cursor = offset
    for node in nodes:
        if isinstance(node, str):
            cursor += len(node)
            continue
        start = cursor
        end, child_spans = _collect_positioned_spans(node.children, resolve_ref, cursor)
        surface = render_nodes(node.children)
        spans.append((start, end, surface, node.ref, resolve_ref(node.ref)))
        spans.extend(child_spans)
        cursor = end
    return cursor, spans


def _resolved_refs_in_annotated(annotated: str | None, resolve_ref: Callable[[str], str]) -> set[str]:
    if not annotated:
        return set()
    try:
        nodes = parse_annotated_text(annotated)
    except ValueError:
        return set()
    _, spans = _collect_positioned_spans(nodes, resolve_ref)
    return {resolved for _, _, _, _, resolved in spans}


RecallSource = Literal["annotation", "component", "occurrence", "analysis", "presentation"]


@dataclass(frozen=True)
class RecallOpportunity:
    ref: str
    segments: tuple[tuple[int, int], ...]
    prompt: str
    answer: str
    whole_response: bool
    source: RecallSource
    blank_source: Literal["authored", "projected", "inferred"]
    repeated_surface: bool = False

    @property
    def variable_answer(self) -> bool:
        return self.blank_source == "projected"

    @property
    def visible_answer(self) -> bool:
        # A second occurrence may model a response deliberately. Flag it for review.
        if self.repeated_surface:
            return True
        return len(self.segments) == 1 and bool(
            re.search(r"(?<!\w)" + re.escape(self.answer) + r"(?!\w)", self.prompt, re.IGNORECASE)
        )

    @property
    def written_cue(self) -> bool:
        # 电 in 电脑 can supply the spelling of 电. Kanji in a compound
        # may have a different reading, so this isn't a second realization.
        return (
            len(self.segments) == 1
            and self.answer in self.prompt
            and bool(_HAN_RE.search(self.answer))
            and not self.visible_answer
        )


def _realized_spans(
    nodes: list[str | AnnotationNode],
    occurrences: Sequence[ConceptOccurrence],
    context: ExercisePreviewContext | None,
) -> list[tuple[str, tuple[tuple[int, int], ...], RecallSource]]:
    """Only credit components whose literal actually occurs on this branch."""
    resolve = context.resolve_ref if context else normalize_course_concept_ref
    text = render_nodes(nodes)
    _, spans = _collect_positioned_spans(nodes, resolve)
    result: list[tuple[str, tuple[tuple[int, int], ...], RecallSource]] = [
        (ref, ((start, end),), "annotation") for start, end, _, _, ref in spans
    ]
    for occurrence in occurrences:
        try:
            node, selected = resolve_occurrence(nodes, occurrence)
        except ValueError:
            # Validation reports stale offsets. Never mask unrelated words in their place.
            continue
        result.append((resolve(node.ref), selected.source_ranges(0, len(selected.text)), "occurrence"))
    if not context:
        return result

    seen = {(ref, ranges) for ref, ranges, _ in result}
    # Iterating the appended components also projects nested decompositions.
    for ref, ranges, _ in result:
        entry = context.catalog.get(ref, {})
        parts = entry.get("parts")
        if not parts:
            continue
        surface = select_surface(text, ranges)
        positions = {pos: i for i, pos in enumerate(surface.positions) if pos is not None}
        children = tuple(
            (child, positions[start], positions[end - 1] + 1)
            for start, end, _, _, child in spans
            if start < end and all(pos in positions for pos in range(start, end))
        )
        alignments = lexical_literal_realizations(
            tuple((p.ref, p.start, p.end) for p in parts), children,
            frozenset(child for child, _, _ in children if context.catalog.get(child, {}).get("kind") == "lexical"),
        )
        for part in parts:
            projected = project_literal_range(
                entry["text"], surface.text, part.start, part.end,
                language=context.language, literal_realizations=alignments,
            )
            if projected is None:
                continue
            child_ranges = surface.source_ranges(*projected)
            if child_ranges and (part.ref, child_ranges) not in seen:
                seen.add((part.ref, child_ranges))
                result.append((part.ref, child_ranges, "component"))
    return result


def _merge_adjacent_segments(plain_text: str, segments: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((s, e) for s, e in segments if 0 <= s < e <= len(plain_text))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end or not plain_text[prev_end:start].strip():
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def snap_segments_to_word_boundaries(
    plain_text: str,
    segments: Sequence[tuple[int, int]],
    *,
    analysis: Any = None,
) -> list[tuple[int, int]]:
    """Expand partial-word segments to whole words for the cloze preview."""
    tokens = getattr(analysis, "tokens", None) if analysis is not None else None
    snapped: list[tuple[int, int]] = []
    text_len = len(plain_text)
    for raw_start, raw_end in segments:
        start = max(0, min(raw_start, text_len))
        end = max(0, min(raw_end, text_len))
        if start >= end:
            continue
        if tokens:
            overlapping = [tok for tok in tokens if tok.end > start and tok.start < end]
            if overlapping:
                start = min(start, min(tok.start for tok in overlapping))
                end = max(end, max(tok.end for tok in overlapping))
        else:
            while start > 0 and _SPACE_DELIMITED_WORD_RE.fullmatch(plain_text[start - 1]) and _SPACE_DELIMITED_WORD_RE.fullmatch(plain_text[start]):
                start -= 1
            while end < text_len and _SPACE_DELIMITED_WORD_RE.fullmatch(plain_text[end - 1]) and _SPACE_DELIMITED_WORD_RE.fullmatch(plain_text[end]):
                end += 1
        snapped.append((start, end))
    return _merge_adjacent_segments(plain_text, snapped)


def is_full_utterance_blank(plain_text: str, segments: Sequence[tuple[int, int]]) -> bool:
    """Return True if blanking segments leaves zero word characters (punctuation alone is not context)."""
    if not segments:
        return False
    merged = _merge_adjacent_segments(plain_text, segments)
    cursor = 0
    remaining_parts: list[str] = []
    for start, end in merged:
        remaining_parts.append(plain_text[cursor:start])
        cursor = end
    remaining_parts.append(plain_text[cursor:])
    remaining = "".join(remaining_parts)
    return _WORD_CHAR_RE.search(remaining) is None


def _explanation_excerpt(text: str, limit: int = 120) -> str:
    """End between words or inline examples so later hints still render as Markdown."""
    if len(text) <= limit:
        return text
    end = 0
    for token in re.finditer(r"(?:`[^`]*`|[^\s`]+)+", text):
        if token.end() > limit - 3:
            break
        end = token.end()
    return text[:end] + "..."


def _render_segmented_cloze(plain_text: str, segments: Sequence[tuple[int, int]]) -> tuple[str, str]:
    merged = _merge_adjacent_segments(plain_text, segments)
    cursor = 0
    cloze_chunks: list[str] = []
    answer_chunks: list[str] = []
    for start, end in merged:
        cloze_chunks.append(plain_text[cursor:start])
        cloze_chunks.append("_____")
        answer_chunks.append(plain_text[start:end])
        cursor = end
    cloze_chunks.append(plain_text[cursor:])
    return "".join(cloze_chunks), " / ".join(answer_chunks)


def _include_bound_endings(
    segments: list[tuple[int, int]], analysis: LinguisticAnalysis,
    span: tuple[int, int], heads: set[int],
) -> list[tuple[int, int]]:
    """Keep bound inflections, pronouns and fixed expressions inside their authored span."""
    # Practice roles can leave the stem visible (読ん in 読んでいます).
    # A role may also stop mid-expression (にとっ in にとって). Follow only
    # adjacent dependents of this match, never past the authored end.
    tails = {end for _, end in segments if span[0] < end < span[1]}
    if not tails:
        return segments
    extra = []
    # Some analyzers split a single written word into verb and pronoun
    # (ocupar + se). Keep the pronoun with the verb that governs it.
    verbs = {t.end: t.start for t in analysis.tokens if t.pos in {"VERB", "AUX"} and t.start in heads}
    for token in analysis.tokens:
        if token.start not in tails or token.end > span[1] or token.head_start not in heads:
            continue
        attached_pronoun = (
            token.pos == "PRON" and verbs.get(token.start) == token.head_start
            and token.dependency in {"expl", "expl:pv", "obj", "iobj", "obl:arg"}
            and token.text.isalpha() and _SPACE_DELIMITED_WORD_RE.fullmatch(token.text[0])
        )
        if attached_pronoun:
            verbs[token.end] = token.head_start  # More than one can attach to a verb, as in dárselo.
        if attached_pronoun or token.dependency == "fixed" or (token.pos == "AUX" and token.dependency == "aux"):
            extra.append((token.start, token.end))
            heads.add(token.start)
            tails.add(token.end)
    return _merge_adjacent_segments(analysis.text, [*segments, *extra]) if extra else segments


def resolve_practice_segments_for_ref(
    plain_text: str,
    resolved_ref: str,
    context: ExercisePreviewContext | None,
    *,
    hint_span: tuple[int, int] | None = None,
    competing_spans: Sequence[tuple[int, int, str, str, str]] = (),
    lexical_occurrences: set[tuple[int, int, str]] | None = None,
) -> list[tuple[int, int]]:
    """Return character spans for a UD Skill Concept’s practice roles when analysis is available."""
    if context is None or context.analysis_store is None:
        return []
    definition = context.skill_definitions.get(resolved_ref)
    if definition is None or not getattr(definition, "pattern", None):
        return []
    # Use the same interpretation as annotation validation. Raw parser
    # predictions remain available to the author in the analysis store.
    analysis = context.analysis_for(plain_text)
    if analysis is None:
        return []
    if isinstance(analysis, LinguisticAnalysis):
        analysis = interpreted_analysis(context.language, analysis)
    # A lexical slot must use the selected sense, including on a presentation
    # where overlapping annotations are allowed to share a practice role.
    if lexical_occurrences is None:
        lexical_occurrences = {
            (start, end, ref) for start, end, _, _, ref in competing_spans
            if context.catalog.get(ref, {}).get("kind") == "lexical"
        }
    try:
        matches = match_dependencies(
            resolved_ref,
            definition,
            None,
            analysis,
            None,
            lexical_occurrences,
            language=context.language,
            lexical_features={ref: context.catalog[ref].get("features", {}) for _, _, ref in lexical_occurrences},
        )
    except ValueError:
        return []
    practice_roles = set(getattr(definition, "practice", ()) or ())
    for match in matches:
        if hint_span is not None:
            start, end = hint_span
            if max(b.end for b in match.bindings) <= start or min(b.start for b in match.bindings) >= end:
                continue
        chosen = [b for b in match.bindings if b.role in practice_roles] or match.bindings
        # A noisy parse can attach a greeting to the next verb as its object
        # ("Hoi. Spreek je Nederlands?"). Do not infer a practice span across
        # a sentence break. An explicit annotation can still join the parts.
        if hint_span is None and len(chosen) > 1:
            phrase = plain_text[min(b.start for b in chosen):max(b.end for b in chosen)]
            if re.search(r"[。！？]|[.!?]\s+", phrase):
                continue
        segments = _merge_adjacent_segments(plain_text, [(b.start, b.end) for b in chosen])
        if hint_span is not None:
            segments = _include_bound_endings(segments, analysis, hint_span, {b.start for b in match.bindings})
        if not _span_covered_by_competing_explicit_annotation(segments, resolved_ref, competing_spans, context):
            return segments
    return []


def _expand_decompositions(refs: set[str], decomposition_children: dict[str, frozenset[str]]) -> set[str]:
    if not decomposition_children or not refs:
        return refs
    expanded = set(refs)
    stack = list(refs)
    while stack:
        current = stack.pop()
        for child in decomposition_children.get(current, ()):
            if child not in expanded:
                expanded.add(child)
                stack.append(child)
    return expanded


def _span_covered_by_competing_explicit_annotation(
    practice_segs: Sequence[tuple[int, int]],
    resolved_ref: str,
    spans: Sequence[tuple[int, int, str, str, str]],
    context: ExercisePreviewContext | None,
) -> bool:
    """Return True if an unbracketed UD match's practice span is already claimed by a competing explicit annotation."""
    if not practice_segs or not spans:
        return False
    decomp = context.decomposition_children if context is not None else {}
    target_skill = ""
    if context is not None:
        info = context.focus_targets.get(resolved_ref) or context.catalog.get(resolved_ref) or {}
        sk = info.get("skill")
        target_skill = str(sk.get("key") or sk.get("name") or "") if isinstance(sk, dict) else ""
    for p_start, p_end in practice_segs:
        for s_start, s_end, _surface, _raw, s_ref in spans:
            # Inferred occurrences must respect the same constituent boundaries
            # as resolve_occurrence. A learner can retrieve a complete nested
            # constituent, but not "meia" inside an atomic [meia hora]. A
            # library decomposition by itself creates no inline boundary.
            if s_start < p_start < s_end or s_start < p_end < s_end:
                has_children = any(
                    s_start <= left and right <= s_end and (left, right) != (s_start, s_end)
                    for left, right, *_ in spans
                )
                if not has_children:
                    return True
            if s_ref == resolved_ref or resolved_ref in _expand_decompositions({s_ref}, decomp):
                continue
            # Check if explicit annotation covers the practice span (e.g. [in Paris](concept:in-spatial-location)
            # covering 'in' of unbracketed 'in-time-period', or [It is](concept:present-be-third-person) covering 'is').
            if context is not None and s_start <= p_start and s_end >= p_end:
                s_info = context.catalog.get(s_ref) or {}
                # A formula can contain a verb or a pronoun without providing
                # independent practice of the grammar inside it.
                if s_info.get("kind") == "communicative_expression" and all(
                    s_start <= start and end <= s_end for start, end in practice_segs
                ):
                    return True
                s_sk = s_info.get("skill")
                s_skill = str(s_sk.get("key") or s_sk.get("name") or "") if isinstance(s_sk, dict) else ""
                if s_info.get("kind") == "skill" and (s_skill == target_skill or s_ref in context.skill_definitions):
                    return True
    return False


def _matched_focus_ud_refs(
    plain_text: str,
    context: ExercisePreviewContext | None,
    *,
    explicit_spans: Sequence[tuple[int, int, str, str, str]] = (),
) -> set[str]:
    if context is None or not plain_text:
        return set()
    return {
        ref for ref in context.focus_targets
        if ref in context.ud_pattern_refs
        and resolve_practice_segments_for_ref(plain_text, ref, context, competing_spans=explicit_spans)
    }


def recall_opportunities(
    exercise: TaskExercise, context: ExercisePreviewContext | None,
) -> list[RecallOpportunity]:
    """Project each independent answer without choosing a schedule or generating an L1 cue."""
    if context:
        context = context.for_exercise(exercise.id)
    resolve = context.resolve_ref if context else normalize_course_concept_ref
    targets = context.focus_targets if context else {}
    text = _plain(exercise.text, exercise.annotated_text)
    nodes = parse_annotated_text(exercise.annotated_text) if exercise.annotated_text else [text]
    spans = _realized_spans(nodes, exercise.concept_occurrences or (), context)
    selected = set(targets)
    if exercise.type == "presentation":
        declared = {resolve(r) for r in exercise.presentation_concepts}
        selected = declared & selected if selected else declared
        if not spans and len(declared) == 1:
            ref = next(iter(declared))
            label = (targets.get(ref) or {}).get("text")
            if label and text.strip(" .!?。？！").casefold() == label.casefold():
                spans.append((ref, ((0, len(text)),), "presentation"))

    authored_spans = {(ref, ranges) for ref, ranges, source in spans if source in {"annotation", "occurrence"}}
    lexical = {
        (start, end, ref) for ref, ranges in authored_spans for start, end in ranges
        if context and context.catalog.get(ref, {}).get("kind") == "lexical"
    }
    candidates = []
    for ref, ranges, source in spans:
        if (selected or targets) and ref not in selected:
            continue
        if context and ref in context.support_only_refs:
            continue
        practice = resolve_practice_segments_for_ref(
            text, ref, context, hint_span=(ranges[0][0], ranges[-1][1]), lexical_occurrences=lexical,
        ) if len(ranges) == 1 else []
        candidates.append((ref, tuple(practice) or ranges, source))
    if context and selected:
        explicit = _collect_positioned_spans(nodes, resolve)[1]
        found = {ref for ref, _, _ in candidates}
        for ref in targets:
            if ref not in selected or ref in found or ref not in context.ud_pattern_refs:
                continue
            # A declared presentation target can overlap a different construction
            # (e.g. adverb placement inside the present perfect).
            segments = resolve_practice_segments_for_ref(
                text, ref, context, competing_spans=() if exercise.type == "presentation" else explicit,
                lexical_occurrences=lexical,
            )
            if segments:
                candidates.append((ref, tuple(segments), "analysis"))

    analysis = context.analysis_for(text) if context else None
    # Tokenizers may group adjacent words in unspaced text (e.g. 考汉 in 考汉语).
    # Preserve both annotations and literal decompositions there. A single
    # 房子 token must still allow recall of 子. For repeats, compare other
    # realized spans or whole tokens so は in はじめまして isn't a second particle.
    unspaced = bool(_HAN_KANA_RE.search(text))
    boundaries = set()
    if unspaced:
        boundaries.update(ranges[0] for _, ranges, _ in spans if len(ranges) == 1)
        boundaries.update((tok.start, tok.end) for tok in getattr(analysis, "tokens", ()))
    result = []
    seen = set()
    for ref, ranges, source in candidates:
        exact = unspaced and (source == "component" or (ref, ranges) in authored_spans) and any(
            _HAN_KANA_RE.search(text, start, end) for start, end in ranges
        )
        segments = tuple(snap_segments_to_word_boundaries(text, ranges, analysis=None if exact else analysis))
        if not segments or (ref, segments) in seen or not any(_WORD_CHAR_RE.search(text[a:b]) for a, b in segments):
            continue
        seen.add((ref, segments))
        prompt, answer = _render_segmented_cloze(text, segments)
        target = targets.get(ref) or (context.catalog.get(ref, {}) if context else {})
        skill = target.get("skill")
        skill_type = skill.get("type") if isinstance(skill, dict) else target.get("skill_type")
        if skill_type in {"syntax", "clause_linking"}:
            blank_source = "projected"
        elif (ref, segments) in authored_spans:
            blank_source = "authored"
        else:
            blank_source = "inferred"
        result.append(RecallOpportunity(
            ref, segments, prompt, answer, is_full_utterance_blank(text, segments), source, blank_source,
            repeated_surface=len(segments) == 1 and any(
                (b <= segments[0][0] or a >= segments[0][1]) and text[a:b] == answer
                for a, b in boundaries
            ),
        ))
    return result


def _covering_answer(part: RecallOpportunity, options: Sequence[RecallOpportunity]) -> str | None:
    """Find a usable parent blank for a repeated inferred word, e.g. vous vous appelez."""
    if part.source != "component" or not part.visible_answer or len(part.segments) != 1:
        return None
    left, right = part.segments[0]
    for parent in options:
        if parent.variable_answer or parent.visible_answer or len(parent.segments) != 1:
            continue
        a, b = parent.segments[0]
        if a <= left and right <= b and parent.answer.casefold().count(part.answer.casefold()) > 1:
            return parent.answer
    return None


def _recall_fields(exercise: TaskExercise, context: ExercisePreviewContext | None) -> list[PreviewField]:
    opportunities = recall_opportunities(exercise, context)
    fields: list[PreviewField] = []
    if context and exercise.type == "presentation":
        declared = {context.resolve_ref(ref) for ref in exercise.presentation_concepts}
        missing = declared - {option.ref for option in opportunities}
        if missing:
            fields.append(PreviewField(
                label="Missing target span", text=", ".join(sorted(missing)),
                audience="reviewer", source_path="presentation_concepts",
            ))
    if not opportunities:
        return fields
    focus_targets = context.focus_targets if context else {}
    catalog = context.catalog if context else {}
    explanations = context.presentation_explanations if context else {}
    explanation_ids = context.presentation_explanation_ids if context else {}
    cloze_parts: dict[str, list[str]] = {"authored": [], "inferred": [], "projected": []}
    hint_parts: list[str] = []
    for option in opportunities:
        if parent := _covering_answer(option, opportunities):
            fields.append(PreviewField(
                label="Repeated component", audience="reviewer", source_path="annotated_text", format="inline_code",
                text=f"Keep `{parent}` together. Blanking `{option.answer}` alone leaves a copy visible. "
                "Check its recall in another sentence.",
            ))
            continue
        resolved_ref = option.ref
        target_info = focus_targets.get(resolved_ref) or catalog.get(resolved_ref) or {}
        concept_label = str(target_info.get("text") or resolved_ref)
        sense = str(target_info.get("sense") or "")
        skill_info = target_info.get("skill")
        skill_name = str(skill_info.get("name") or "") if isinstance(skill_info, dict) else ""
        cloze_sentence, answer_text = option.prompt, option.answer

        if option.variable_answer:
            sample = f"`{concept_label}` → `{cloze_sentence}` (`{answer_text}`)"
            if option.whole_response:
                sample += ". This projection hides every word. Try a smaller blank"
            elif option.visible_answer:
                sample += ". This projection leaves the answer visible"
        elif option.whole_response:
            sample = f"Full-utterance production (`{answer_text}` covers all word tokens)"
        else:
            sample = f"`{cloze_sentence}` (blanked target: `{answer_text}`)"
        if option.written_cue:
            sample += f". {_WRITTEN_CUE_NOTE}"
        group = cloze_parts[option.blank_source]
        if sample not in group:
            group.append(sample)

        concept_desc = f"Concept `{concept_label}`"
        if sense:
            concept_desc += f' (sense/gloss: "{sense}")'
        elif skill_name:
            concept_desc += f" (skill: {skill_name})"
        else:
            concept_desc += " (Concept sense/gloss)"

        if option.source in {"component", "analysis", "occurrence"}:
            concept_desc += f" ({option.source})"
        if option.visible_answer and not option.variable_answer:
            concept_desc += " (answer also visible in the prompt)"
        expl_text = explanations.get(resolved_ref)
        if context is not None and expl_text:
            ex_id = explanation_ids.get(resolved_ref, "presentation")
            snippet = _explanation_excerpt(expl_text)
            explanation_desc = f'presentation {ex_id}: "{snippet}"'
        elif context is not None:
            explanation_desc = "presentation explanation (none in this lesson)"
        else:
            explanation_desc = "presentation explanation"

        answer = "" if option.variable_answer else f"blanked `{answer_text}` + "
        hint_parts.append(f"{answer}{concept_desc} + {explanation_desc} + optional sentence translation")

    for source, label in (
        ("authored", "Authored span"),
        ("inferred", "Inferred span"),
        ("projected", "Projected blank"),
    ):
        if not cloze_parts[source]:
            continue
        text = " · ".join(cloze_parts[source])
        if source == "projected":
            text += ". The application may choose other words. What must the learner work out with a short L1 cue?"
        fields.append(PreviewField(
            label=label, text=text, format="inline_code", audience="reviewer", source=source,
            source_path="annotated_text",
        ))
    fields.append(PreviewField(
        label="Possible hint inputs", text=" | ".join(hint_parts), format="inline_code",
        audience="reviewer", source_path="annotated_text",
    ))
    by_mask: dict[tuple[tuple[int, int], ...], list[str]] = {}
    for option in opportunities:
        if not option.variable_answer:
            by_mask.setdefault(option.segments, []).append(option.ref)
    for refs in by_mask.values():
        if len(refs) > 1:
            fields.append(PreviewField(
                label="Shared blank", audience="reviewer", source_path="annotated_text",
                text=f"{', '.join(refs)}. Check that each target can be cued and reviewed separately.",
            ))
    return fields


def _turn_fields(turns: list[TaskScriptTurn], prefix: str = "", *, is_perform: bool = False) -> list[PreviewField]:
    fields: list[PreviewField] = []
    preceding_partner: list[str] = []
    for index, turn in enumerate(turns):
        path = f"{prefix}turns.{index}"
        learner = turn.role.casefold() == "learner" or turn.expect is not None or turn.expect_annotated_text is not None
        if learner:
            has_expect = turn.expect is not None or turn.expect_annotated_text is not None
            reply_text = _plain(turn.expect, turn.expect_annotated_text) if has_expect else _plain(turn.text, turn.annotated_text)
            fields.append(PreviewField(
                label="Expected target reply" if is_perform else "Illustrative learner turn",
                audience="reviewer",
                text=reply_text,
                source_path=f"{path}.expect",
            ))
            if preceding_partner and re.findall(r"\w+", reply_text.casefold()) == preceding_partner:
                fields.append(PreviewField(
                    label="Repeated reply", audience="reviewer", source_path=f"{path}.expect",
                    text="What does repeating the partner’s words accomplish here? Check for confirmation or repair.",
                ))
            preceding_partner = []
            learner_annotated = turn.expect_annotated_text if has_expect else turn.annotated_text
            if learner_annotated:
                fields.append(PreviewField(
                    label="Learner turn spans" if is_perform else "Illustrative learner turn spans",
                    text=learner_annotated,
                    audience="reviewer",
                    source_path=f"{path}.{'expect_annotated_text' if has_expect else 'annotated_text'}",
                ))
        else:
            preceding_partner = re.findall(r"\w+", _plain(turn.text, turn.annotated_text).casefold())
            role_lower = turn.role.casefold()
            if is_perform:
                speaker_label = "Partner" if role_lower == "partner" else f"Partner ({turn.role})"
                spans_label = "Partner spans"
            else:
                speaker_label = (
                    "Illustrative partner turn"
                    if role_lower in {"partner", "interlocutor"}
                    else f"Illustrative partner turn ({turn.role})"
                )
                spans_label = "Illustrative partner spans"
            fields.append(PreviewField(
                label=speaker_label,
                audience="learner" if is_perform else "reviewer",
                text=_plain(turn.text, turn.annotated_text), source_path=f"{path}.text",
            ))
            if turn.annotated_text:
                fields.append(PreviewField(
                    label=spans_label,
                    text=turn.annotated_text,
                    audience="reviewer",
                    source_path=f"{path}.annotated_text",
                ))
    return fields


def preview_exercise(
    exercise: TaskExercise,
    *,
    context: ExercisePreviewContext | None = None,
) -> ExercisePreview:
    fields = [PreviewField(label="Example", text=_plain(exercise.text, exercise.annotated_text), source_path="text")]
    if exercise.type == "presentation":
        fields.append(PreviewField(
            label="Explanation", text=exercise.explanation or "Not authored.", format="inline_code",
            source="authored" if exercise.explanation else "unavailable", source_path="explanation",
        ))
    if exercise.annotated_text:
        fields.append(PreviewField(
            label="Annotated spans", text=exercise.annotated_text,
            audience="reviewer", source_path="annotated_text",
        ))
    if exercise.type == "utterance" or context:
        fields.extend(_recall_fields(exercise, context))
    return ExercisePreview(title="Presentation" if exercise.type == "presentation" else "Utterance", fields=fields)


def _response_fields(question: QuestionResponseSettings, choices: list[str], path: str) -> list[PreviewField]:
    return [
        PreviewField(label="Response format", text="Multiple choice" if question.response_format == "multiple_choice" else "Short answer",
            audience="reviewer", source_path=f"{path}.response_format"),
        PreviewField(label="Response language", text=question.response_language,
            audience="reviewer", source_path=f"{path}.response_language"),
        *[PreviewField(label=f"Choice {j + 1} ({question.choices_language})", text=choice,
            source_path=f"{path}.choices.{j}") for j, choice in enumerate(choices)],
    ]


def preview_integrative_lesson(lesson: TaskLesson) -> ExercisePreview | None:
    if lesson.type == "reading":
        fields = [PreviewField(label="Instructions", text=lesson.instructions, source_path="instructions"),
            PreviewField(label="Passage", text=lesson.passage.plain_text(), source_path="passage.text")]
        if lesson.introduction:
            fields.insert(0, PreviewField(label="Introduction", text=lesson.introduction, source_path="introduction"))
        for i, question in enumerate(lesson.questions):
            fields.append(PreviewField(label=f"Question ({question.question_language})", text=question.question.plain_text(), source_path=f"questions.{i}.question.text"))
            response_fields = _response_fields(question, [choice.plain_text() for choice in question.choices], f"questions.{i}")
            for field in response_fields:
                if ".choices." in field.source_path:
                    field.source_path += ".text"
            fields.extend(response_fields)
            fields.append(PreviewField(label=f"Reference answer ({question.response_language})", text=question.reference_answer.plain_text(),
                audience="reviewer", source_path=f"questions.{i}.reference_answer.text"))
        return ExercisePreview(title="Reading", fields=fields)
    if lesson.type == "writing":
        fields = [PreviewField(label="Assignment", text=lesson.prompt, source_path="prompt")]
        if lesson.introduction:
            fields.insert(0, PreviewField(label="Introduction", text=lesson.introduction, source_path="introduction"))
        fields.extend(PreviewField(label=f"Support ({block.id})", text=_plain(block.text, block.annotated_text),
            source_path=f"support_blocks.{index}.text") for index, block in enumerate(lesson.support_blocks))
        return ExercisePreview(title="Writing", fields=fields)
    if lesson.type == "video":
        fields = [PreviewField(label="Video URL", text=lesson.url, source_path="url")]
        if lesson.introduction:
            fields.append(PreviewField(label="Introduction", text=lesson.introduction, source_path="introduction"))
        for i, question in enumerate(lesson.comprehension_questions):
            fields.append(PreviewField(label=f"Question ({question.question_language})", text=question.question, source_path=f"comprehension_questions.{i}.question"))
            fields.extend(_response_fields(question, question.choices, f"comprehension_questions.{i}"))
            fields.append(PreviewField(label="Reference answer", text=question.reference_answer, audience="reviewer",
                source_path=f"comprehension_questions.{i}.reference_answer"))
        return ExercisePreview(title="Video", fields=fields)
    if lesson.type == "listening":
        speakers = {speaker.id: speaker for speaker in lesson.speakers}
        fields = [PreviewField(label="Introduction", text=lesson.introduction, source_path="introduction")] if lesson.introduction else []
        fields.extend(PreviewField(label=f"{speakers[cue.speaker].name} ({speakers[cue.speaker].voice_gender} voice)",
            text=_plain(cue.text, cue.annotated_text), source_path=f"cues.{i}.text") for i, cue in enumerate(lesson.cues))
        for i, question in enumerate(lesson.comprehension_questions):
            fields.append(PreviewField(label=f"Question ({question.question_language})", text=question.question, source_path=f"comprehension_questions.{i}.question"))
            fields.extend(_response_fields(question, question.choices, f"comprehension_questions.{i}"))
            fields.append(PreviewField(label="Reference answer", text=question.reference_answer, audience="reviewer",
                source_path=f"comprehension_questions.{i}.reference_answer"))
        return ExercisePreview(title="Listening", fields=fields)
    if lesson.type not in {"perform", "role_play"}:
        return None
    fields = [PreviewField(label="Introduction", text=lesson.introduction, source_path="introduction")] if lesson.introduction else []
    if lesson.modalities:
        names = {"listening_speaking": "Listening and speaking", "reading_writing": "Reading and writing"}
        fields.append(PreviewField(
            label="Allowed modes", text=" or ".join(names[mode] for mode in lesson.modalities),
            audience="reviewer", source_path="modalities",
        ))
    if lesson.type == "perform":
        if lesson.scenario.setting:
            fields.append(PreviewField(label="Situation", text=lesson.scenario.setting, source_path="scenario.setting"))
        fields.extend(_turn_fields(lesson.scenario.turns, "scenario.", is_perform=True))
        return ExercisePreview(title="Perform", fields=fields)
    role_play = lesson.role_play
    fields.append(PreviewField(label="Situation", text=role_play.setting, source_path="role_play.setting"))
    fields.extend(PreviewField(label="Goal", text=goal, source_path=f"role_play.goals.{index}")
                  for index, goal in enumerate(role_play.goals))
    fields.append(PreviewField(
        label=f"Partner ({role_play.character_name} / {role_play.character_role})",
        text=role_play.opening_question, source_path="role_play.opening_question",
    ))
    if role_play.partner_instructions:
        fields.append(PreviewField(
            label="Private partner instructions", text=role_play.partner_instructions,
            audience="reviewer", source_path="role_play.partner_instructions",
        ))
    if role_play.example_scenario:
        fields.append(PreviewField(
            label="Example dialogue note",
            text="The example shows one way to meet the goals. The learner and partner may take a different path.",
            audience="reviewer",
            source_path="role_play.example_scenario",
        ))
        fields.extend(_turn_fields(role_play.example_scenario.turns, "role_play.example_scenario.", is_perform=False))
    return ExercisePreview(title="Role play", fields=fields)


def _format_target_line(target: dict[str, Any]) -> str:
    text = str(target.get("text") or target.get("ref") or "")
    sense = str(target.get("sense") or "")
    skill = target.get("skill")
    skill_name = str(skill.get("name") or "") if isinstance(skill, dict) else ""
    parts = [f"`{text}`" if text else str(target.get("ref") or "")]
    if sense:
        parts.append(_markdown_text(sense))
    if skill_name:
        parts.append(f"({_markdown_text(skill_name)})")
    return "- " + " — ".join(parts[:2]) + (f" {parts[2]}" if len(parts) > 2 else "")


@dataclass
class _IntegrativeCoverage:
    input_counts: dict[str, int]
    scripted_production_counts: dict[str, int]
    role_play_example_counts: dict[str, int]
    has_role_play: bool
    has_productive_integrative: bool


def _collect_integrative_coverage(
    lessons: Sequence[TaskLesson],
    context: ExercisePreviewContext,
) -> _IntegrativeCoverage:
    resolve_ref = context.resolve_ref
    input_counts: dict[str, int] = {}
    scripted_production_counts: dict[str, int] = {}
    role_play_example_counts: dict[str, int] = {}
    has_role_play = False
    has_productive_integrative = False

    def refs(block, *, learner_turn=False, **parts) -> set[str]:
        annotated = getattr(block, "annotated_text", None)
        plain = getattr(block, "text", None) or getattr(block, "opening_question", None)
        if learner_turn:
            annotated = block.expect_annotated_text or annotated
            plain = block.expect or plain
        resolved_plain = _plain(plain, annotated)
        nodes = parse_annotated_text(annotated) if annotated else [resolved_plain]
        _, explicit_spans = _collect_positioned_spans(nodes, resolve_ref)
        occurrences = getattr(block, "concept_occurrences", None) or ()
        found = {ref for ref, _, _ in _realized_spans(nodes, occurrences, context)}
        scoped = context
        if context.location:
            address = TextLocation(
                level=context.location.level, task_id=context.location.task_id,
                lesson_type=lesson.type, lesson_name=getattr(lesson, "name", ""),
                field="expect_annotated_text" if learner_turn and block.expect_annotated_text else "annotated_text",
                **parts,
            )
            scoped = replace(context, location=address)
        return found | _matched_focus_ud_refs(resolved_plain, scoped, explicit_spans=explicit_spans)

    def _bump(bucket: dict[str, int], assignments: set[str]) -> None:
        for ref in assignments:
            bucket[ref] = bucket.get(ref, 0) + 1

    for lesson in lessons:
        if lesson.type in {"perform", "role_play"}:
            if lesson.type == "perform":
                has_productive_integrative = True
                turns = lesson.scenario.turns
                bucket = scripted_production_counts
            else:
                has_role_play = True
                rp = lesson.role_play
                _bump(input_counts, refs(rp, block_id="opening_question"))
                turns = rp.example_scenario.turns if rp.example_scenario else []
                bucket = role_play_example_counts
            for index, turn in enumerate(turns):
                learner = turn.role.casefold() == "learner" or turn.expect is not None or turn.expect_annotated_text is not None
                # Only the opening line is fixed in an open exchange. An
                # example may repeat it or invent a different partner reply.
                if lesson.type == "role_play" and not learner:
                    continue
                parts = {"turn_index": index} if lesson.type == "perform" else {"block_id": f"example_turn:{index}"}
                _bump(bucket if learner else input_counts, refs(turn, learner_turn=learner, **parts))
        elif lesson.type == "listening":
            for cue in lesson.cues:
                _bump(input_counts, refs(cue, cue_id=cue.id))
        elif lesson.type == "reading":
            _bump(input_counts, refs(lesson.passage, block_id="passage"))
            for q in lesson.questions:
                q_refs = refs(q.question, block_id=f"question:{q.id}") if q.question_language == "target" else set()
                if q.choices_language == "target":
                    for index, choice in enumerate(q.choices):
                        q_refs |= refs(choice, block_id=f"choice:{q.id}:{index}")
                _bump(input_counts, q_refs)
                if q.response_language == "target" and not q.choices:
                    _bump(scripted_production_counts, refs(q.reference_answer, block_id=f"answer:{q.id}"))
        elif lesson.type == "writing":
            has_productive_integrative = True
            for block in lesson.support_blocks:
                _bump(input_counts, refs(block, block_id=block.id))
    return _IntegrativeCoverage(
        input_counts=input_counts,
        scripted_production_counts=scripted_production_counts,
        role_play_example_counts=role_play_example_counts,
        has_role_play=has_role_play,
        has_productive_integrative=has_productive_integrative,
    )


_RecallExample = tuple[TaskExercise, str, RecallOpportunity]


def _recall_words(text: str) -> str:
    """Keep the blank and the words. A change of punctuation can just be an echo."""
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def _practice_words(row: _RecallExample) -> str:
    exercise = row[0]
    return _recall_words(_plain(exercise.text, exercise.annotated_text))


def _practice_examples(
    evidence: dict[str, list[_RecallExample]],
    intro_texts: dict[str, set[str]],
    before_intro: dict[str, list[str]],
) -> tuple[dict[str, _RecallExample], set[str]]:
    """Choose a distinct transfer prompt and answer per target where possible."""
    selected: dict[str, _RecallExample] = {}
    choices: dict[str, dict[tuple[str, str], _RecallExample]] = {}

    def limitations(row: _RecallExample) -> tuple[bool, ...]:
        exercise, key, option = row
        words = _practice_words(row)
        return (
            exercise.type == "presentation", key in before_intro.get(option.ref, []),
            words in intro_texts.get(option.ref, set()), option.visible_answer,
            option.whole_response, option.written_cue,
        )

    for ref, options in evidence.items():
        ranked = [(limitations(row), row) for row in options]
        ranked.sort(key=lambda pair: (pair[0], pair[1][2].source == "analysis"))
        selected[ref] = ranked[0][1]
        for risks, row in ranked:
            if any(risks):
                break
            option = row[2]
            blank = (_recall_words(option.prompt), _recall_words(option.answer))
            choices.setdefault(ref, {}).setdefault(blank, row)

    # A single "two _____" → "dollars" can stand for the noun or the plural.
    # Reassign an earlier example if another target needs its only usable blank.
    owners: dict[tuple[str, str], str] = {}

    def assign(ref: str, seen: set[tuple[str, str]]) -> bool:
        for blank in sorted(choices[ref], key=owners.__contains__):
            if blank in seen:
                continue
            seen.add(blank)
            if blank not in owners or assign(owners[blank], seen):
                owners[blank] = ref
                selected[ref] = choices[ref][blank]
                return True
        return False

    shared = set()
    for ref in sorted(choices, key=lambda k: len(choices[k])):
        if not assign(ref, set()):
            shared.add(ref)
    if not shared:
        _spread_practice(choices, selected, set(owners), evidence)
    return selected, shared


def _spread_practice(
    choices: dict[str, dict[tuple[str, str], _RecallExample]],
    selected: dict[str, _RecallExample],
    taken: set[tuple[str, str]],
    evidence: dict[str, list[_RecallExample]],
) -> None:
    """Keep useful pairs. Look for another context when a third target uses the same sentence."""
    uses = Counter(_practice_words(selected[ref]) for ref in choices)
    if max(uses.values(), default=0) < 3:
        return
    answers: dict[str, set[str]] = defaultdict(set)
    for rows in evidence.values():
        for _, _, option in rows:
            if not option.variable_answer and not option.whole_response:
                answers[_recall_words(option.prompt)].add(_recall_words(option.answer))

    # Try targets with more options first. Never take another target's blank,
    # trade an explicit link for an inferred one or introduce a competing answer.
    for ref in sorted(choices, key=lambda key: -len(choices[key])):
        current = selected[ref]
        source = _practice_words(current)
        if uses[source] < 3:
            continue
        for blank, row in choices[ref].items():
            if blank in taken or uses[_practice_words(row)] >= 2:
                continue
            option = row[2]
            if option.source != current[2].source or option.blank_source != current[2].blank_source:
                continue
            if not option.variable_answer and len(answers[blank[0]]) > 1:
                continue
            taken.add(blank)
            selected[ref] = row
            uses[source] -= 1
            uses[_practice_words(row)] += 1
            break


@dataclass(frozen=True, kw_only=True)
class PracticeCoverage:
    """The evidence behind a task or pack's selected practice blanks."""

    intros: dict[str, int]
    utterances: dict[str, int]
    transfers: dict[str, int]
    missing_spans: dict[str, list[str]]
    before_intro: dict[str, list[str]]
    earlier_models: dict[str, list[str]]
    selected: dict[str, _RecallExample]
    shared: set[str]
    answers: dict[str, set[str]]

    def alternatives(self, example: RecallOpportunity) -> list[str]:
        if example.variable_answer or example.whole_response:
            return []
        return sorted(self.answers[example.prompt.casefold()] - {example.answer.casefold()})

    def gaps(self, ref: str) -> list[str]:
        """Flag missing evidence separately from prompts that need a meaning cue."""
        gaps = []
        if not self.intros.get(ref):
            gaps.append("no introduction")
        if ref in self.missing_spans:
            gaps.append("missing presentation span")
        if not self.utterances.get(ref):
            gaps.append("no practice")
        elif not self.transfers.get(ref):
            gaps.append("no transfer")
        if ref in self.before_intro and self.intros.get(ref):
            gaps.append("practice before introduction")
        if ref in self.shared:
            gaps.append("shared blank")
        if ref in self.selected and self.selected[ref][2].visible_answer:
            gaps.append("visible answer")
        return gaps


def practice_coverage(exercises: Sequence[TaskExercise], context: ExercisePreviewContext) -> PracticeCoverage:
    """Select the same recall opportunities for quick checks and full walkthroughs."""
    resolve_ref = context.resolve_ref
    intro_counts: dict[str, int] = {}
    utterance_counts: dict[str, int] = {}
    intro_texts: dict[str, set[str]] = {}
    distinct_utterance_texts: dict[str, set[str]] = {}
    before_intro: dict[str, list[str]] = {}
    earlier_models: dict[str, list[str]] = {}
    evidence: dict[str, list[_RecallExample]] = {}
    answers: dict[str, set[str]] = {}
    missing: dict[str, list[str]] = {}
    for index, exercise in enumerate(exercises):
        plain = _recall_words(_plain(exercise.text, exercise.annotated_text))
        options = recall_opportunities(exercise, context)
        key = exercise.id or str(index + 1)
        # An example can introduce a word even when another copy gives away
        # the answer. Such prompts cannot prove independent retrieval.
        present = {o.ref for o in options}
        if exercise.type == "presentation":
            declared = {resolve_ref(raw) for raw in exercise.presentation_concepts}
            for ref in declared - present:
                missing.setdefault(ref, []).append(key)
            # A model can use a second target as context. It can be helpful
            # to show a phrase before explaining its parts, but the author
            # should check what the learner needs to understand it.
            modeled = _resolved_refs_in_annotated(exercise.annotated_text, resolve_ref)
            modeled.update(resolve_ref(item.concept_ref) for item in exercise.concept_occurrences or ())
            for ref in modeled - declared:
                if ref in context.focus_targets and ref not in intro_counts:
                    earlier_models.setdefault(ref, []).append(key)
        usable = [o for o in options if o.variable_answer or not o.visible_answer]
        refs = present if exercise.type == "presentation" else {o.ref for o in usable}
        for option in usable:
            evidence.setdefault(option.ref, []).append((exercise, key, option))
            if not option.whole_response and not option.variable_answer:
                answers.setdefault(option.prompt.casefold(), set()).add(option.answer.casefold())
        for ref in refs:
            if exercise.type == "presentation":
                intro_counts[ref] = intro_counts.get(ref, 0) + 1
                intro_texts.setdefault(ref, set()).add(plain)
            else:
                utterance_counts[ref] = utterance_counts.get(ref, 0) + 1
                distinct_utterance_texts.setdefault(ref, set()).add(plain)
                if not intro_counts.get(ref):
                    before_intro.setdefault(ref, []).append(key)

    transfers = {ref: len(texts - intro_texts.get(ref, set())) for ref, texts in distinct_utterance_texts.items()}
    selected, shared = _practice_examples(evidence, intro_texts, before_intro)
    return PracticeCoverage(
        intros=intro_counts,
        utterances=utterance_counts,
        transfers=transfers,
        missing_spans=missing,
        before_intro=before_intro,
        earlier_models=earlier_models,
        selected=selected,
        shared=shared,
        answers=answers,
    )


def _format_surface_coverage_section(
    targets: Sequence[dict[str, Any]],
    exercises: Sequence[TaskExercise],
    context: ExercisePreviewContext,
    *,
    integrative: _IntegrativeCoverage | None = None,
) -> str:
    coverage = practice_coverage(exercises, context)
    lines: list[str] = []
    prompts: list[str] = []
    for target in targets:
        raw_ref = str(target.get("ref") or "")
        resolved = context.resolve_ref(raw_ref) if raw_ref else ""
        label = str(target.get("text") or raw_ref)
        intros = coverage.intros.get(resolved, 0)
        utterances = coverage.utterances.get(resolved, 0)
        transfer_count = coverage.transfers.get(resolved, 0)
        is_ud = resolved in context.ud_pattern_refs

        if utterances == 0:
            practice_part = "0 authored practice utterances"
        elif transfer_count == 0:
            practice_part = f"{utterances} practice utterance{'s' if utterances != 1 else ''} (0 transfer)"
        else:
            practice_part = f"{utterances} practice ({transfer_count} transfer)"

        parts = [f"{intros} intro", practice_part]
        flags: list[str] = []
        if integrative is not None:
            inp = integrative.input_counts.get(resolved, 0)
            prod = integrative.scripted_production_counts.get(resolved, 0)
            parts.append(f"input: {inp}")
            if integrative.has_role_play:
                rp_ex = integrative.role_play_example_counts.get(resolved, 0)
                parts.append(f"role play: open ({rp_ex} in illustrative example)" if rp_ex else "role play: open")
            elif not integrative.has_productive_integrative:
                if not is_ud and inp == 0:
                    flags.append("0 integrative uses")
            else:
                parts.append(f"learner prod: {prod}")
                if not is_ud and prod == 0 and inp > 0:
                    flags.append("integrative input only (0 learner production)")
                elif not is_ud and prod == 0 and inp == 0:
                    flags.append("0 integrative uses")

        if utterances and not transfer_count:
            flags.append("practice repeats the words of the introduction (0 transfer utterances)")
        if resolved in coverage.shared:
            flags.append("Shared practice blank. Check whether each target has a separate recall opportunity")
        early = coverage.before_intro.get(resolved, []) if intros else []
        if early:
            flags.append("practice before introduction in " + ", ".join(f"`{key}`" for key in early))
        note = " — ⚠️ " + ", ".join(flags) if flags else ""
        lines.append(f"- `{label}`: {' · '.join(parts)}{note}")
        if intros and resolved in coverage.earlier_models:
            models = ", ".join(f"`{key}`" for key in coverage.earlier_models[resolved])
            lines.append(f"  - Used before its introduction in presentation {models}. Can the learner follow the example?")
        if resolved in coverage.missing_spans:
            lines.append(f"  - Missing target span in presentation {', '.join(coverage.missing_spans[resolved])}.")
        if resolved not in coverage.selected:
            lines.append("  - No independent cloze found. Check the target span and any required runtime generation.")
            continue
        exercise, key, example = coverage.selected[resolved]
        origin = "Reuse presentation" if exercise.type == "presentation" else "Practice"
        if example.variable_answer:
            # Use the same proposed mask as the exercise. Do not treat it as
            # a fixed answer when comparing prompts shared by other targets.
            if example.whole_response:
                sentence = _plain(exercise.text, exercise.annotated_text)
                cue = f"Projected blank · `{sentence}`. This projection hides every word. Try a smaller blank"
            else:
                cue = f"Projected blank · `{example.prompt}` → `{example.answer}`"
                if example.visible_answer:
                    cue += ". This projection leaves the answer visible"
                elif not example.written_cue and example.prompt not in prompts:
                    prompts.append(example.prompt)
        elif example.whole_response:
            cue = f"whole response `{example.answer}` needs a meaning cue or a partner turn"
        else:
            if not example.written_cue and example.prompt not in prompts:
                prompts.append(example.prompt)
            cue = f"`{example.prompt}` → `{example.answer}`"
            others = coverage.alternatives(example)
            if others:
                cue += ". Same prompt also takes " + ", ".join(f"`{a}`" for a in others)
                cue += ". Give a meaning cue or accept alternatives"
            if example.visible_answer:
                cue += ". Answer also visible in the prompt"
        if example.written_cue:
            cue += f". {_WRITTEN_CUE_NOTE}"
        skill = context.focus_targets.get(resolved, {}).get("skill")
        if isinstance(skill, dict) and skill.get("type") == "word_order":
            cue += ". Check whether the activity asks for ordering or recall"
        if not example.variable_answer:
            cue += f" ({example.blank_source} span)"
        if example.source == "component":
            cue += " (nested component)"
        if example.source == "analysis":
            cue += ". Inferred from analysis, verify the runtime target link"
        lines.append(f"  - {origin} `{key}` · {cue}")

    # One good example can illustrate several targets. Show concentrations
    # only in the answer key so reviewers can try the blanks without hints.
    sources: dict[str, list[TaskExercise]] = defaultdict(list)
    for row in coverage.selected.values():
        if row[0].type == "utterance":
            sources[_practice_words(row)].append(row[0])
    for group in sources.values():
        if len(group) >= 3:
            text = _plain(group[0].text, group[0].annotated_text)
            lines.append(
                f"- {len(group)} targets draw on `{text}`. "
                "Can the learner recall them in another situation?"
            )

    sections = []
    if prompts:
        sections.append("**Try the blanks before checking the targets (reviewer only)**\n" + "\n".join(
            "- " + _markdown_text(prompt).replace(r"\_", "_") for prompt in prompts
        ))
    target_lines = "\n".join(_format_target_line(t) for t in targets)
    sections.append(f"**Targets ({len(targets)}):**\n{target_lines}")
    sections.append("**Target progression & surface coverage (reviewer only):**\n" + "\n".join(lines))
    return "\n\n".join(sections)


def preview_task_walkthrough(
    document: TaskDocument,
    targets: list[dict[str, Any]],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    level: str = "",
) -> str:
    """Render the complete learner-ordered task walkthrough as Markdown."""
    core_exercises = [ex for lesson in document.lessons if lesson.type == "core" for ex in lesson.exercises]
    context = build_exercise_preview_context(
        targets,
        core_exercises,
        inventory=inventory,
        analysis_store=analysis_store,
        level=level, task_id=document.task,
    )
    sections = [
        f"# Task · {_markdown_text(document.task)}",
        f"**Outcome:** {_markdown_text(document.outcome)}",
        REALIZATION_WALKTHROUGH_NOTE,
    ]
    if document.register_ != "neutral":
        sections.append(f"**Register:** {_markdown_text(document.register_)}")
    if targets:
        integrative = _collect_integrative_coverage(
            [lesson for lesson in document.lessons if lesson.type != "core"],
            context,
        )
        sections.append(
            _format_surface_coverage_section(targets, core_exercises, context, integrative=integrative)
        )
    for lesson in document.lessons:
        if lesson.type == "core":
            heading = f"## Core · {_markdown_text(lesson.title)}" if lesson.title else "## Core"
            sections.append(heading)
            if lesson.introduction:
                sections.append(f"**Introduction:** {_markdown_text(lesson.introduction)}")
            for index, exercise in enumerate(lesson.exercises):
                ref = exercise.id or f"legacy:core:{index}"
                sections.append(preview_exercise(exercise, context=context).markdown(ref))
        elif (integrative := preview_integrative_lesson(lesson)) is not None:
            lesson_key = f"{lesson.type}:{lesson.name}" if getattr(lesson, "name", None) else lesson.type
            sections.append("## " + integrative.markdown(lesson_key).removeprefix("### "))
    return "\n\n".join(sections)


def preview_vocab_pack_walkthrough(
    pack: VocabPackDocument,
    targets: list[dict[str, Any]],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    level: str = "",
) -> str:
    """Render a complete learner-facing Vocab Pack walkthrough as Markdown."""
    context = build_exercise_preview_context(
        targets,
        pack.exercises,
        level=level,
        pack_id=pack.pack,
        inventory=inventory,
        analysis_store=analysis_store,
    )
    sections = [
        f"# Vocab Pack · {_markdown_text(pack.pack)}",
        f"**Title:** {_markdown_text(pack.title)}",
        f"**Topic:** {_markdown_text(pack.topic)}",
        f"**Category:** {_markdown_text(pack.category)} · **Priority:** {_markdown_text(pack.priority)} · **After task:** {_markdown_text(pack.after_task)}",
        REALIZATION_WALKTHROUGH_NOTE,
    ]
    if targets:
        sections.append(_format_surface_coverage_section(targets, pack.exercises, context))
    for index, exercise in enumerate(pack.exercises):
        ref = exercise.id or f"legacy:vocab_pack:{index}"
        sections.append(preview_exercise(exercise, context=context).markdown(ref))
    return "\n\n".join(sections)
