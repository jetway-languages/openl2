"""One authored-material review representation for the viewer and MCP.

This is not an exercise generator: prompts, modalities and answer acceptance
that the source does not define remain unspecified.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .analysis_store import AnalysisStore
from .annotation_syntax import AnnotationNode
from .dependency_patterns import match_dependencies
from .inventory_models import CourseConceptReferenceResolver, TargetCourseInventory
from .task_files import QuestionResponseSettings, TaskDocument, TaskExercise, TaskLesson, TaskScriptTurn
from .task_material_text import normalize_course_concept_ref, parse_annotated_text, render_nodes
from .vocab_packs import VocabPackDocument

REVIEW_BOUNDARY = (
    "Authored material in source order, not a scheduled learner session. "
    "Jetway controls practice instructions, modality, answer visibility and acceptance. "
    "Reviewer-only fields show deterministic practice-role/span cloze realizations and the Concept, "
    "presentation explanation, and sentence-translation inputs that drive downstream generated L1 hints."
)

REALIZATION_WALKTHROUGH_NOTE = (
    "> **Downstream realization note:** `Presentation` exercises introduce new Concepts with an example "
    "and explanation. `Utterance` exercises become recognition, partial-span cloze (`_____`), and production "
    "practice; Jetway blanks the Skill's `practice:` role token(s) (or lexical span) and generates each L1 hint "
    "from the **blanked span(s)**, **Concept (text + sense/gloss + cue)**, and **generated L1 sentence translation** "
    "(while workbooks generate hint + sentence translation together from the cloze + Concept sense). "
    "In `Perform`, the learner is cued by a generated L1 *'Try to say'* translation of their expected "
    "turn, so preceding partner context must make referents recoverable."
)

_WRITTEN_INPUT_ROLE_MARKERS = ("notice", "sign", "board", "schedule", "menu", "announcement")
_WORD_CHAR_RE = re.compile(r"\w", re.UNICODE)


@dataclass(frozen=True)
class ExercisePreviewContext:
    focus_targets: dict[str, dict[str, Any]] = dc_field(default_factory=dict)
    catalog: dict[str, dict[str, Any]] = dc_field(default_factory=dict)
    presentation_explanations: dict[str, str] = dc_field(default_factory=dict)
    presentation_explanation_ids: dict[str, str] = dc_field(default_factory=dict)
    ud_pattern_refs: frozenset[str] = dc_field(default_factory=frozenset)
    skill_definitions: dict[str, Any] = dc_field(default_factory=dict)
    decomposition_children: dict[str, frozenset[str]] = dc_field(default_factory=dict)
    analysis_store: AnalysisStore | None = None
    language: str = "en"
    resolve_ref: Callable[[str], str] = normalize_course_concept_ref


class PreviewField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    text: str
    format: Literal["plain", "inline_code"] = "plain"
    audience: Literal["learner", "reviewer"] = "learner"
    source: Literal["authored", "unavailable"] = "authored"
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


def _build_ref_resolver(inventory: TargetCourseInventory | None) -> Callable[[str], str]:
    if inventory is None:
        return normalize_course_concept_ref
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
    for concept in inventory.concepts:
        ref = f"concept:{concept.key}"
        catalog[ref] = {
            "ref": ref,
            "kind": concept.kind,
            "text": concept.text,
            **({"sense": concept.sense} if concept.sense else {}),
            **({"pos": str(concept.pos.value if hasattr(concept.pos, "value") else concept.pos)} if concept.pos else {}),
        }
        decomp = getattr(concept, "decomposition", None)
        if isinstance(decomp, str) and decomp.strip():
            children = _resolved_refs_in_annotated(decomp, resolve_ref) - {ref}
            if children:
                decomp_children[ref] = frozenset(children)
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
            decomp = getattr(skill_concept, "decomposition", None)
            if isinstance(decomp, str) and decomp.strip():
                children = _resolved_refs_in_annotated(decomp, resolve_ref) - {ref}
                if children:
                    decomp_children[ref] = frozenset(children)
    return catalog, frozenset(ud_refs), skill_defs, decomp_children


def build_exercise_preview_context(
    targets: Sequence[dict[str, Any]],
    exercises: Sequence[TaskExercise],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    language: str | None = None,
) -> ExercisePreviewContext:
    resolve_ref = _build_ref_resolver(inventory)
    catalog, ud_refs, skill_defs, decomp_children = _inventory_catalog(inventory, resolve_ref)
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
    return ExercisePreviewContext(
        focus_targets=focus_targets,
        catalog=catalog,
        presentation_explanations=explanations,
        presentation_explanation_ids=explanation_ids,
        ud_pattern_refs=ud_refs,
        skill_definitions=skill_defs,
        decomposition_children=decomp_children,
        analysis_store=analysis_store,
        language=resolved_lang,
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


def _resolved_refs_in_occurrences(occurrences: Any, resolve_ref: Callable[[str], str]) -> set[str]:
    if not occurrences:
        return set()
    refs: set[str] = set()
    for item in occurrences:
        raw_ref = getattr(item, "concept_ref", None)
        if isinstance(raw_ref, str) and raw_ref:
            refs.add(resolve_ref(raw_ref))
    return refs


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


def resolve_practice_segments_for_ref(
    plain_text: str,
    resolved_ref: str,
    context: ExercisePreviewContext | None,
) -> list[tuple[int, int]]:
    """Return Jetway-faithful practice-role character segments for a UD Skill Concept when analysis is available."""
    if context is None or context.analysis_store is None:
        return []
    definition = context.skill_definitions.get(resolved_ref)
    if definition is None or not getattr(definition, "pattern", None):
        return []
    resolution = context.analysis_store.resolve(context.language, plain_text)
    if resolution.analysis is None:
        return []
    try:
        matches = match_dependencies(
            resolved_ref,
            definition,
            None,
            resolution.analysis,
            None,
            set(),
            language=context.language,
        )
    except Exception:
        return []
    if not matches:
        return []
    practice_roles = set(getattr(definition, "practice", ()) or ())
    match = matches[0]
    chosen_bindings = [b for b in match.bindings if b.role in practice_roles] if practice_roles else list(match.bindings)
    if not chosen_bindings:
        chosen_bindings = list(match.bindings)
    return _merge_adjacent_segments(plain_text, [(b.start, b.end) for b in chosen_bindings])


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


def _matched_focus_ud_refs(plain_text: str, context: ExercisePreviewContext | None) -> set[str]:
    if context is None or context.analysis_store is None or not plain_text:
        return set()
    resolution = context.analysis_store.resolve(context.language, plain_text)
    if resolution.analysis is None:
        return set()
    matched: set[str] = set()
    for ref in context.focus_targets:
        definition = context.skill_definitions.get(ref)
        if definition is None or not getattr(definition, "pattern", None):
            continue
        try:
            if match_dependencies(ref, definition, None, resolution.analysis, None, set(), language=context.language):
                matched.add(ref)
        except Exception:
            continue
    return matched


def _derive_utterance_realization_fields(
    annotated_text: str,
    context: ExercisePreviewContext | None,
    *,
    concept_occurrences: Any = None,
) -> list[PreviewField]:
    resolve_ref = context.resolve_ref if context is not None else normalize_course_concept_ref
    try:
        nodes = parse_annotated_text(annotated_text)
    except ValueError:
        return []
    plain_text = render_nodes(nodes)
    _, spans = _collect_positioned_spans(nodes, resolve_ref)

    focus_targets = context.focus_targets if context is not None else {}
    catalog = context.catalog if context is not None else {}
    explanations = context.presentation_explanations if context is not None else {}
    explanation_ids = context.presentation_explanation_ids if context is not None else {}

    # Build candidate (segments, raw_ref, resolved_ref, source_kind) tuples.
    candidates: list[tuple[list[tuple[int, int]], str, str]] = []
    seen_refs: set[str] = set()

    # 1. Focus targets matched via explicit brackets (refined by Skill practice: roles when available)
    if focus_targets:
        for start, end, _surface, raw_ref, resolved_ref in spans:
            if resolved_ref not in focus_targets:
                continue
            practice_segs = resolve_practice_segments_for_ref(plain_text, resolved_ref, context)
            segs = practice_segs if practice_segs else [(start, end)]
            candidates.append((segs, raw_ref, resolved_ref))
            seen_refs.add(resolved_ref)

        # 2. Unbracketed UD-pattern focus targets matched via saved analysis + practice: roles
        for resolved_ref in focus_targets:
            if resolved_ref in seen_refs:
                continue
            practice_segs = resolve_practice_segments_for_ref(plain_text, resolved_ref, context)
            if practice_segs:
                candidates.append((practice_segs, resolved_ref, resolved_ref))
                seen_refs.add(resolved_ref)

        # 3. Explicit concept_occurrences segments for focus targets if still not found
        if concept_occurrences:
            for occ in concept_occurrences:
                raw_ref = getattr(occ, "concept_ref", None)
                if not isinstance(raw_ref, str) or not raw_ref:
                    continue
                resolved_ref = resolve_ref(raw_ref)
                if resolved_ref not in focus_targets or resolved_ref in seen_refs:
                    continue
                occ_segs = [(s.start, s.end) for s in (getattr(occ, "segments", None) or [])]
                if occ_segs:
                    candidates.append((_merge_adjacent_segments(plain_text, occ_segs), raw_ref, resolved_ref))
                    seen_refs.add(resolved_ref)

    # 4. Fallback when no focus target matched: non-full-utterance inline spans (refined by practice: roles)
    if not candidates and spans:
        fallback_all: list[tuple[list[tuple[int, int]], str, str]] = []
        for start, end, _surface, raw_ref, resolved_ref in spans:
            practice_segs = resolve_practice_segments_for_ref(plain_text, resolved_ref, context)
            segs = practice_segs if practice_segs else [(start, end)]
            fallback_all.append((segs, raw_ref, resolved_ref))
        partial = [item for item in fallback_all if not is_full_utterance_blank(plain_text, item[0])]
        candidates = partial[:2] if partial else fallback_all[:1]

    if not candidates:
        return []

    deduped: list[tuple[list[tuple[int, int]], str, str]] = []
    seen_keys: set[tuple[tuple[tuple[int, int], ...], str]] = set()
    for segs, raw_ref, resolved_ref in candidates:
        key = (tuple(segs), resolved_ref)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((segs, raw_ref, resolved_ref))

    cloze_parts: list[str] = []
    hint_parts: list[str] = []
    for segs, raw_ref, resolved_ref in deduped:
        target_info = focus_targets.get(resolved_ref) or catalog.get(resolved_ref) or {}
        concept_label = str(target_info.get("text") or raw_ref)
        sense = str(target_info.get("sense") or "")
        skill_info = target_info.get("skill")
        skill_name = str(skill_info.get("name") or "") if isinstance(skill_info, dict) else ""
        cloze_sentence, answer_text = _render_segmented_cloze(plain_text, segs)

        if is_full_utterance_blank(plain_text, segs):
            cloze_parts.append(
                f"Full-utterance production (`{answer_text}` covers all word tokens; cued by generated L1 prompt rather than partial cloze)"
            )
        else:
            cloze_parts.append(f"`{cloze_sentence}` (blanked target: `{answer_text}`)")

        concept_desc = f"Concept `{concept_label}`"
        if sense:
            concept_desc += f' (sense/gloss: "{sense}")'
        elif skill_name:
            concept_desc += f" (skill: {skill_name})"
        else:
            concept_desc += " (Concept sense/gloss)"

        expl_text = explanations.get(resolved_ref)
        if context is not None and expl_text:
            ex_id = explanation_ids.get(resolved_ref, "presentation")
            snippet = expl_text if len(expl_text) <= 120 else expl_text[:117].rstrip() + "..."
            explanation_desc = f'presentation {ex_id}: "{snippet}"'
        elif context is not None:
            explanation_desc = "presentation explanation (none in this lesson)"
        else:
            explanation_desc = "presentation explanation"

        hint_parts.append(
            f"blanked `{answer_text}` + {concept_desc} + {explanation_desc} + generated sentence L1 translation"
        )

    return [
        PreviewField(
            label="Derived cloze",
            text=" · ".join(cloze_parts),
            format="inline_code",
            audience="reviewer",
            source_path="annotated_text",
        ),
        PreviewField(
            label="Generated hint inputs",
            text="Downstream generated L1 hint inputs: " + " | ".join(hint_parts),
            format="inline_code",
            audience="reviewer",
            source_path="annotated_text",
        ),
    ]


def _turn_fields(turns: list[TaskScriptTurn], prefix: str = "", *, is_perform: bool = False) -> list[PreviewField]:
    fields: list[PreviewField] = []
    learner_label = (
        "Learner turn (cued by generated L1 'Try to say' translation)"
        if is_perform
        else "Expected answer"
    )
    for index, turn in enumerate(turns):
        path = f"{prefix}turns.{index}"
        learner = turn.role.casefold() == "learner" or turn.expect is not None or turn.expect_annotated_text is not None
        if learner:
            has_expect = turn.expect is not None or turn.expect_annotated_text is not None
            fields.append(PreviewField(
                label=learner_label, audience="reviewer",
                text=_plain(turn.expect, turn.expect_annotated_text) if has_expect else _plain(turn.text, turn.annotated_text),
                source_path=f"{path}.expect",
            ))
            learner_annotated = turn.expect_annotated_text if has_expect else turn.annotated_text
            if learner_annotated:
                fields.append(PreviewField(
                    label="Learner turn spans",
                    text=learner_annotated,
                    audience="reviewer",
                    source_path=f"{path}.{'expect_annotated_text' if has_expect else 'annotated_text'}",
                ))
        else:
            role_lower = turn.role.casefold()
            is_written = any(marker in role_lower for marker in _WRITTEN_INPUT_ROLE_MARKERS)
            if is_written:
                speaker_label = f"Written input ({turn.role})"
                spans_label = "Written input spans"
            else:
                speaker_label = "Partner" if role_lower == "partner" else f"Partner ({turn.role})"
                spans_label = "Partner spans"
            fields.append(PreviewField(
                label=speaker_label,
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
                label="Annotated spans",
                text=exercise.annotated_text,
                audience="reviewer",
                source_path="annotated_text",
            ))
    else:
        if exercise.annotated_text:
            fields.append(PreviewField(
                label="Annotated spans",
                text=exercise.annotated_text,
                audience="reviewer",
                source_path="annotated_text",
            ))
            fields.extend(
                _derive_utterance_realization_fields(
                    exercise.annotated_text,
                    context,
                    concept_occurrences=getattr(exercise, "concept_occurrences", None),
                )
            )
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
        fields.extend(_turn_fields(role_play.example_scenario.turns, "role_play.example_scenario."))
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


def _count_integrative_uses(
    lessons: Sequence[TaskLesson],
    context: ExercisePreviewContext,
) -> dict[str, int]:
    resolve_ref = context.resolve_ref
    decomp = context.decomposition_children
    counts: dict[str, int] = {}

    def _collect_text_refs(annotated: str | None, plain: str | None, occurrences: Any = None) -> set[str]:
        refs = _resolved_refs_in_annotated(annotated, resolve_ref) | _resolved_refs_in_occurrences(occurrences, resolve_ref)
        resolved_plain = _plain(plain, annotated)
        if resolved_plain:
            refs |= _matched_focus_ud_refs(resolved_plain, context)
        return _expand_decompositions(refs, decomp)

    def _bump(refs: set[str]) -> None:
        for ref in refs:
            counts[ref] = counts.get(ref, 0) + 1

    for lesson in lessons:
        if lesson.type == "perform":
            for turn in lesson.scenario.turns:
                refs = _collect_text_refs(turn.annotated_text, turn.text, getattr(turn, "concept_occurrences", None))
                refs |= _collect_text_refs(turn.expect_annotated_text, turn.expect, getattr(turn, "concept_occurrences", None))
                _bump(refs)
        elif lesson.type == "role_play":
            rp = lesson.role_play
            _bump(_collect_text_refs(getattr(rp, "opening_question_annotated_text", None), getattr(rp, "opening_question", None)))
            if rp.example_scenario:
                for turn in rp.example_scenario.turns:
                    refs = _collect_text_refs(turn.annotated_text, turn.text, getattr(turn, "concept_occurrences", None))
                    refs |= _collect_text_refs(turn.expect_annotated_text, turn.expect, getattr(turn, "concept_occurrences", None))
                    _bump(refs)
        elif lesson.type == "listening":
            for cue in lesson.cues:
                _bump(_collect_text_refs(cue.annotated_text, cue.text, getattr(cue, "concept_occurrences", None)))
        elif lesson.type == "reading":
            _bump(_collect_text_refs(lesson.passage.annotated_text, lesson.passage.text))
            for q in lesson.questions:
                q_refs = _collect_text_refs(q.question.annotated_text, q.question.text) | _collect_text_refs(
                    q.reference_answer.annotated_text, q.reference_answer.text
                )
                for choice in q.choices:
                    q_refs |= _collect_text_refs(choice.annotated_text, choice.text)
                _bump(q_refs)
        elif lesson.type == "writing":
            for block in lesson.support_blocks:
                _bump(_collect_text_refs(block.annotated_text, block.text, getattr(block, "concept_occurrences", None)))
    return counts


def _format_surface_coverage_section(
    targets: Sequence[dict[str, Any]],
    exercises: Sequence[TaskExercise],
    context: ExercisePreviewContext,
    *,
    integrative_counts: dict[str, int] | None = None,
) -> str:
    resolve_ref = context.resolve_ref
    decomp = context.decomposition_children
    intro_counts: dict[str, int] = {}
    utterance_counts: dict[str, int] = {}
    intro_texts: dict[str, set[str]] = {}
    distinct_utterance_texts: dict[str, set[str]] = {}
    for exercise in exercises:
        plain = _plain(exercise.text, exercise.annotated_text).strip().casefold()
        annotated_refs = _resolved_refs_in_annotated(exercise.annotated_text, resolve_ref) | _resolved_refs_in_occurrences(
            getattr(exercise, "concept_occurrences", None), resolve_ref
        )
        if plain:
            annotated_refs |= _matched_focus_ud_refs(
                _plain(exercise.text, exercise.annotated_text), context
            )
        expanded_refs = _expand_decompositions(annotated_refs, decomp)
        if exercise.type == "presentation":
            declared = {resolve_ref(ref) for ref in exercise.presentation_concepts}
            counted_intros = declared if declared else expanded_refs
            for ref in counted_intros:
                intro_counts[ref] = intro_counts.get(ref, 0) + 1
                if plain:
                    intro_texts.setdefault(ref, set()).add(plain)
        else:
            for ref in expanded_refs:
                utterance_counts[ref] = utterance_counts.get(ref, 0) + 1
                if plain:
                    distinct_utterance_texts.setdefault(ref, set()).add(plain)

    lines: list[str] = []
    for target in targets:
        raw_ref = str(target.get("ref") or "")
        resolved = resolve_ref(raw_ref) if raw_ref else ""
        label = str(target.get("text") or raw_ref)
        intros = intro_counts.get(resolved, 0)
        utterances = utterance_counts.get(resolved, 0)
        is_ud = resolved in context.ud_pattern_refs
        parts = [f"{intros} intro", f"{utterances} practice utterance{'s' if utterances != 1 else ''}"]
        flags: list[str] = []
        if integrative_counts is not None:
            integ = integrative_counts.get(resolved, 0)
            parts.append(f"{integ} integrative use{'s' if integ != 1 else ''}")
            if not is_ud and integ == 0:
                flags.append("0 integrative uses")
        has_distinct_utterance = bool(distinct_utterance_texts.get(resolved, set()) - intro_texts.get(resolved, set()))
        if is_ud:
            note = " (UD-pattern Concept; unbracketed realizations also resolve via dependency parse)" if context.analysis_store is None else ""
        else:
            if utterances == 0 or not has_distinct_utterance:
                flags.append("0 distinct practice utterances — intro repeats verbatim downstream")
            note = f" — ⚠️ {'; '.join(flags)}" if flags else ""
        lines.append(f"- `{label}`: {' · '.join(parts)}{note}")
    return "**Target practice & surface coverage (reviewer only):**\n" + "\n".join(lines)


def preview_task_walkthrough(
    document: TaskDocument,
    targets: list[dict[str, Any]],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
) -> str:
    """Render the complete learner-ordered task walkthrough as Markdown."""
    core_exercises = [ex for lesson in document.lessons if lesson.type == "core" for ex in lesson.exercises]
    context = build_exercise_preview_context(
        targets,
        core_exercises,
        inventory=inventory,
        analysis_store=analysis_store,
    )
    sections = [
        f"# Task · {_markdown_text(document.task)}",
        f"**Outcome:** {_markdown_text(document.outcome)}",
        REALIZATION_WALKTHROUGH_NOTE,
    ]
    if document.register_ != "neutral":
        sections.append(f"**Register:** {_markdown_text(document.register_)}")
    if targets:
        target_lines = "\n".join(_format_target_line(t) for t in targets)
        sections.append(f"**Targets ({len(targets)}):**\n{target_lines}")
        integrative_counts = _count_integrative_uses(
            [lesson for lesson in document.lessons if lesson.type != "core"],
            context,
        )
        sections.append(
            _format_surface_coverage_section(targets, core_exercises, context, integrative_counts=integrative_counts)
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
) -> str:
    """Render a complete learner-facing Vocab Pack walkthrough as Markdown."""
    context = build_exercise_preview_context(
        targets,
        pack.exercises,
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
        target_lines = "\n".join(_format_target_line(t) for t in targets)
        sections.append(f"**Targets ({len(targets)}):**\n{target_lines}")
        sections.append(_format_surface_coverage_section(targets, pack.exercises, context))
    for index, exercise in enumerate(pack.exercises):
        ref = exercise.id or f"legacy:vocab_pack:{index}"
        sections.append(preview_exercise(exercise, context=context).markdown(ref))
    return "\n\n".join(sections)
