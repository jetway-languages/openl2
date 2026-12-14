from __future__ import annotations

import re

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.annotation_syntax import AnnotationNode
from openl2.courses.course_project import find_course_root
from openl2.courses.exercise_preview import (
    ExercisePreviewContext,
    build_exercise_preview_context,
    is_full_utterance_blank,
    resolve_practice_segments_for_ref,
    snap_segments_to_word_boundaries,
)
from openl2.courses.exports.models import CompiledConcept, CompiledLevel, CompiledTask
from openl2.courses.task_files import (
    CoreTaskLesson,
    PerformTaskLesson,
    PresentationExercise,
    ReadingTaskLesson,
    RolePlayTaskLesson,
    TaskScriptTurn,
    WritingTaskLesson,
)
from openl2.courses.task_material_text import normalize_course_concept_ref, resolve_task_material_text_fields

from .models import (
    BookClozeExercise,
    BookConceptItem,
    BookDialogueTurn,
    BookRolePlayInfo,
    TaskBookContext,
)


def _plain_text(text: str | None, annotated_text: str | None, *, context: str) -> str:
    resolved = resolve_task_material_text_fields(text, annotated_text, context=context)
    return (resolved.plain_text or text or "").strip()


def _node_surface(node: AnnotationNode) -> str:
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            parts.append(child)
        else:
            parts.append(_node_surface(child))
    return "".join(parts)


def _collect_annotation_spans(
    nodes: list[str | AnnotationNode],
    spans: list[tuple[str, str]],
) -> None:
    for node in nodes:
        if isinstance(node, AnnotationNode):
            ref = normalize_course_concept_ref(node.ref)
            surface = _node_surface(node).strip()
            if ref and surface:
                spans.append((ref, surface))
            _collect_annotation_spans(node.children, spans)


def _annotation_spans(text: str | None, annotated_text: str | None, *, context: str) -> list[tuple[str, str]]:
    resolved = resolve_task_material_text_fields(text, annotated_text, context=context)
    spans: list[tuple[str, str]] = []
    _collect_annotation_spans(resolved.nodes, spans)
    return spans


def _display_for_concept(concept: CompiledConcept) -> str:
    if concept.concept:
        return concept.concept
    return concept.ref.split(".")[-1]


def _display_for_catalog_ref(compiled_level: CompiledLevel, ref: str) -> str:
    entry = compiled_level.concept_catalog.get(ref)
    if isinstance(entry, dict):
        for key in ("text", "concept", "label", "name"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ref.split(".")[-1]


def _sense_for_ref(compiled_level: CompiledLevel, compiled_task: CompiledTask, ref: str) -> str:
    concept = compiled_task.concept_by_ref.get(ref)
    if concept is not None and concept.sense:
        return concept.sense.strip()
    entry = compiled_level.concept_catalog.get(ref)
    if isinstance(entry, dict):
        sense = entry.get("sense")
        if isinstance(sense, str) and sense.strip():
            return sense.strip()
    return ""


def _is_human_readable_label(label: str) -> bool:
    """Filter internal grammar slot labels like 'a <article complement>' or 'the Nominal'."""
    if not label or "<" in label or ">" in label:
        return False
    if any(token in label for token in ("Nominal", "Request,", "Pronoun", "Determiner")):
        return False
    return True


def _blank_surface(full_text: str, surface: str) -> str | None:
    if not surface or not full_text:
        return None
    pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE)
    match = pattern.search(full_text)
    if match:
        return full_text[: match.start()] + "_____" + full_text[match.end() :]
    idx = full_text.lower().find(surface.lower())
    if idx >= 0:
        return full_text[:idx] + "_____" + full_text[idx + len(surface) :]
    return None


def _is_full_utterance_surface(full_text: str, surface: str) -> bool:
    """Return True if blanking surface leaves zero word characters (ignoring punctuation)."""
    return re.sub(r"[^\w]+", "", surface).casefold() == re.sub(r"[^\w]+", "", full_text).casefold()


def _blank_segments(full_text: str, segments: list[tuple[int, int]]) -> tuple[str, str]:
    cursor = 0
    prompt_parts: list[str] = []
    answer_parts: list[str] = []
    for start, end in segments:
        prompt_parts.append(full_text[cursor:start])
        prompt_parts.append("_____")
        answer_parts.append(full_text[start:end])
        cursor = end
    prompt_parts.append(full_text[cursor:])
    return "".join(prompt_parts), " / ".join(answer_parts)


def _refine_cloze_choice(
    full_text: str,
    ref: str,
    surface: str,
    preview_ctx: ExercisePreviewContext | None,
) -> tuple[str, str, bool]:
    """Return (cloze_prompt, answer, is_partial) preferring Skill practice: roles over full-clause spans."""
    analysis = None
    if preview_ctx is not None and preview_ctx.analysis_store is not None and full_text:
        analysis = preview_ctx.analysis_for(full_text)
    if preview_ctx is not None:
        resolved = preview_ctx.resolve_ref(ref)
        segs = resolve_practice_segments_for_ref(full_text, resolved, preview_ctx)
        if segs:
            segs = snap_segments_to_word_boundaries(full_text, segs, analysis=analysis)
        if segs and not is_full_utterance_blank(full_text, segs):
            prompt, ans = _blank_segments(full_text, segs)
            return prompt, ans, True
    if not _is_full_utterance_surface(full_text, surface):
        idx = full_text.find(surface)
        if idx >= 0:
            snapped = snap_segments_to_word_boundaries(full_text, [(idx, idx + len(surface))], analysis=analysis)
            if snapped and not is_full_utterance_blank(full_text, snapped):
                prompt, ans = _blank_segments(full_text, snapped)
                return prompt, ans, True
        prompt = _blank_surface(full_text, surface) or "_____"
        return prompt, surface, True
    return "_____", surface, False


def _build_cloze_exercise(
    *,
    exercise_id: str,
    lesson_kind: str,
    text: str | None,
    annotated_text: str | None,
    preferred_refs: set[str],
    new_concept_refs: set[str],
    compiled_level: CompiledLevel,
    compiled_task: CompiledTask,
    ctx_label: str,
    preview_ctx: ExercisePreviewContext | None = None,
) -> BookClozeExercise | None:
    full_text = _plain_text(text, annotated_text, context=ctx_label)
    if not full_text:
        return None
    spans = _annotation_spans(text, annotated_text, context=ctx_label)
    if not spans:
        return None

    chosen: tuple[str, str, str] | None = None  # (ref, cloze_prompt, answer)
    # 1. Explicit presentation_concepts (prefer partial / practice-role spans)
    for ref, surface in spans:
        if ref in preferred_refs:
            prompt, ans, is_partial = _refine_cloze_choice(full_text, ref, surface, preview_ctx)
            if is_partial:
                chosen = (ref, prompt, ans)
                break
    # 2. Any new concept introduced by this task (prefer partial / practice-role spans)
    if chosen is None:
        for ref, surface in spans:
            if ref in new_concept_refs:
                prompt, ans, is_partial = _refine_cloze_choice(full_text, ref, surface, preview_ctx)
                if is_partial:
                    chosen = (ref, prompt, ans)
                    break
    # 3. Fallback: most specific non-support-only annotated span that leaves word context
    if chosen is None:
        candidates: list[tuple[str, str, str]] = []
        for ref, surface in spans:
            entry = compiled_level.concept_catalog.get(ref, {})
            if isinstance(entry, dict) and entry.get("support_only"):
                continue
            prompt, ans, is_partial = _refine_cloze_choice(full_text, ref, surface, preview_ctx)
            if not is_partial:
                continue
            candidates.append((ref, prompt, ans))
        if candidates:
            candidates.sort(key=lambda item: (len(item[2].split()) > 3, -len(item[2])))
            chosen = candidates[0]
    # 4. Last resort: first span even if it covers all word tokens
    if chosen is None:
        ref, surface = spans[0]
        prompt, ans, _ = _refine_cloze_choice(full_text, ref, surface, preview_ctx)
        chosen = (ref, prompt, ans)

    ref, cloze_prompt, surface = chosen
    display = _display_for_catalog_ref(compiled_level, ref)
    sense = _sense_for_ref(compiled_level, compiled_task, ref)
    return BookClozeExercise(
        exercise_id=exercise_id,
        lesson_kind=lesson_kind,
        full_text=full_text,
        cloze_prompt=cloze_prompt,
        answer=surface,
        target_concept_ref=ref,
        target_concept_display=display,
        target_concept_sense=sense,
    )


def _extract_turns(turns: list[TaskScriptTurn], *, interlocutor_name: str, context_prefix: str) -> tuple[BookDialogueTurn, ...]:
    extracted: list[BookDialogueTurn] = []
    for idx, turn in enumerate(turns, start=1):
        is_learner = turn.role.strip().lower() == "learner"
        if is_learner:
            line = _plain_text(turn.expect, turn.expect_annotated_text, context=f"{context_prefix}.turn[{idx}]")
            speaker = "Learner"
        else:
            line = _plain_text(turn.text, turn.annotated_text, context=f"{context_prefix}.turn[{idx}]")
            speaker = interlocutor_name if turn.role.strip().lower() == "interlocutor" and interlocutor_name else turn.role.strip()
        if not line:
            continue
        extracted.append(
            BookDialogueTurn(
                speaker=speaker,
                text=line,
                is_learner=is_learner,
                achieved_goals=tuple(turn.achieved_goals),
            )
        )
    return tuple(extracted)


def extract_task_book_context(
    compiled_level: CompiledLevel,
    compiled_task: CompiledTask,
    *,
    l1: str,
) -> TaskBookContext:
    """Build a deterministic, learner-safe task context for textbook/workbook rendering."""
    doc = compiled_task.task_source.document
    new_concept_refs = {concept.ref for concept in compiled_task.concepts}

    lesson_title = ""
    cloze_exercises: list[BookClozeExercise] = []
    recycled_refs: list[str] = []
    dialogue_title = ""
    dialogue_setting = ""
    dialogue_turns: tuple[BookDialogueTurn, ...] = ()
    role_play_info: BookRolePlayInfo | None = None
    reading_passages: list[str] = []
    writing_prompts: list[str] = []
    extra_notes: list[str] = []

    def _record_recycled(text: str | None, annotated_text: str | None, ctx: str) -> None:
        for ref, _ in _annotation_spans(text, annotated_text, context=ctx):
            if ref in new_concept_refs or ref in recycled_refs:
                continue
            entry = compiled_level.concept_catalog.get(ref, {})
            if isinstance(entry, dict) and entry.get("support_only"):
                continue
            recycled_refs.append(ref)

    level_ctx = getattr(compiled_level, "context", None)
    level_inventory = getattr(level_ctx, "target_inventory", None) if level_ctx is not None else None
    level_dir = getattr(level_ctx, "level_dir", None) if level_ctx is not None else None
    book_analysis_store = AnalysisStore(find_course_root(level_dir)) if level_dir is not None else None
    for lesson_idx, lesson in enumerate(doc.lessons, start=1):
        if isinstance(lesson, CoreTaskLesson):
            if not lesson_title:
                lesson_title = lesson.title
            if lesson.introduction:
                extra_notes.append(lesson.introduction)
            lesson_preview_ctx = (
                build_exercise_preview_context(
                    [{"ref": r} for r in new_concept_refs],
                    lesson.exercises,
                    inventory=level_inventory,
                    analysis_store=book_analysis_store,
                    level=compiled_level.level, task_id=doc.task,
                )
                if level_inventory is not None
                else None
            )
            for ex_idx, ex in enumerate(lesson.exercises, start=1):
                ctx = f"core[{lesson_idx}].ex[{ex_idx}]"
                ex_id = ex.id or f"CORE-{lesson_idx}-{ex_idx}"
                preferred = (
                    {normalize_course_concept_ref(r) for r in ex.presentation_concepts}
                    if isinstance(ex, PresentationExercise)
                    else set()
                )
                cloze = _build_cloze_exercise(
                    exercise_id=ex_id,
                    lesson_kind="core",
                    text=ex.text,
                    annotated_text=ex.annotated_text,
                    preferred_refs=preferred,
                    new_concept_refs=new_concept_refs,
                    compiled_level=compiled_level,
                    compiled_task=compiled_task,
                    ctx_label=ctx,
                    preview_ctx=lesson_preview_ctx.for_exercise(ex.id) if lesson_preview_ctx else None,
                )
                if cloze is not None:
                    cloze_exercises.append(cloze)
                _record_recycled(ex.text, ex.annotated_text, ctx)
        elif isinstance(lesson, PerformTaskLesson):
            if not dialogue_turns:
                dialogue_title = lesson.scenario.title
                dialogue_setting = lesson.scenario.setting or ""
                dialogue_turns = _extract_turns(
                    lesson.scenario.turns,
                    interlocutor_name="",
                    context_prefix=f"perform[{lesson_idx}]",
                )
            for t_idx, turn in enumerate(lesson.scenario.turns, start=1):
                _record_recycled(turn.text, turn.annotated_text, f"perform[{lesson_idx}].t[{t_idx}]")
                _record_recycled(turn.expect, turn.expect_annotated_text, f"perform[{lesson_idx}].e[{t_idx}]")
        elif isinstance(lesson, RolePlayTaskLesson):
            rp = lesson.role_play
            role_play_info = BookRolePlayInfo(
                title=rp.title,
                setting=rp.setting,
                character_name=rp.character_name,
                character_role=rp.character_role,
                opening_question=rp.opening_question,
                goals=tuple(rp.goals),
                partner_summary=rp.partner_instructions or "",
            )
            if not dialogue_turns and rp.example_scenario.turns:
                dialogue_title = rp.title
                dialogue_setting = rp.example_scenario.setting or rp.setting
                dialogue_turns = _extract_turns(
                    rp.example_scenario.turns,
                    interlocutor_name=rp.character_name,
                    context_prefix=f"role_play[{lesson_idx}]",
                )
            for t_idx, turn in enumerate(rp.example_scenario.turns, start=1):
                _record_recycled(turn.text, turn.annotated_text, f"rp[{lesson_idx}].t[{t_idx}]")
                _record_recycled(turn.expect, turn.expect_annotated_text, f"rp[{lesson_idx}].e[{t_idx}]")
        elif isinstance(lesson, ReadingTaskLesson):
            passage = getattr(lesson, "passage", None)
            if passage is not None:
                text = _plain_text(getattr(passage, "text", None), getattr(passage, "annotated_text", None), context=f"reading[{lesson_idx}]")
                if text:
                    reading_passages.append(text)
        elif isinstance(lesson, WritingTaskLesson):
            prompt = getattr(lesson, "prompt", None)
            if isinstance(prompt, str) and prompt.strip():
                writing_prompts.append(prompt.strip())

    presentations_by_ref: dict[str, list[tuple[str, str]]] = {}
    for lesson in doc.lessons:
        if isinstance(lesson, CoreTaskLesson):
            for ex_idx, ex in enumerate(lesson.exercises, start=1):
                if isinstance(ex, PresentationExercise):
                    line = _plain_text(ex.text, ex.annotated_text, context=f"pres[{ex_idx}]")
                    for raw_ref in ex.presentation_concepts:
                        ref = normalize_course_concept_ref(raw_ref)
                        presentations_by_ref.setdefault(ref, []).append((ex.explanation or "", line))

    new_concepts: list[BookConceptItem] = []
    for concept in compiled_task.concepts:
        examples: list[str] = []
        explanation = ""
        for pres_expl, pres_line in presentations_by_ref.get(concept.ref, ()):
            if pres_expl and not explanation:
                explanation = pres_expl
            if pres_line and pres_line not in examples:
                examples.append(pres_line)
        for src in concept.sources:
            if src.explanation and not explanation:
                explanation = src.explanation
            if src.text and src.text not in examples:
                examples.append(src.text)
        pos_value = concept.pos.value if hasattr(concept.pos, "value") else concept.pos
        new_concepts.append(
            BookConceptItem(
                ref=concept.ref,
                display=_display_for_concept(concept),
                skill=concept.skill,
                kind=concept.kind,
                pos=str(pos_value) if pos_value else None,
                sense=concept.sense,
                explanation=explanation,
                examples=tuple(examples[:4]),
            )
        )

    recycled_displays: list[str] = []
    for ref in recycled_refs:
        label = _display_for_catalog_ref(compiled_level, ref)
        if _is_human_readable_label(label) and label not in recycled_displays:
            recycled_displays.append(label)

    return TaskBookContext(
        unit_number=compiled_task.index,
        task_id=compiled_task.task_id,
        framework=compiled_level.framework,
        level=compiled_level.level,
        language=compiled_level.language,
        l1=l1,
        outcome=compiled_task.outcome,
        register=compiled_task.register,
        lesson_title=lesson_title or compiled_task.outcome,
        level_outcome_refs=compiled_task.level_outcome_refs,
        new_concepts=tuple(new_concepts),
        recycled_concepts=tuple(recycled_displays[:10]),
        cloze_exercises=tuple(cloze_exercises),
        dialogue_title=dialogue_title,
        dialogue_setting=dialogue_setting,
        dialogue_turns=dialogue_turns,
        role_play=role_play_info,
        reading_passages=tuple(reading_passages),
        writing_prompts=tuple(writing_prompts),
        extra_notes=tuple(extra_notes),
    )
