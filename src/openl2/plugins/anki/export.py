from __future__ import annotations

import csv
import html
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from openl2.courses.context import LevelContext, resolve_level_context
from openl2.courses.exports.compiler import (
    compile_level_export,
    compile_task_export,
    compile_task_export_by_id,
)
from openl2.courses.exports.models import CompiledConcept, CompiledLevel, CompiledTask, ConceptSource
from openl2.courses.task_files import TaskSource
from openl2.courses.task_material_text import build_context_concept_catalog
from openl2.languages import LANGUAGE_NAMES

from .llm import (
    DEFAULT_ANKI_CACHE_DIR,
    AnkiEnrichmentGenerator,
    enrichment_map_from_generated,
    format_pos_label,
    generate_task_enrichment,
    resolve_anki_generator,
)
from .models import (
    AnkiAudioAsset,
    AnkiConceptEnrichment,
    AnkiDeckNote,
    AnkiDeckPackage,
    AnkiTaskConceptInput,
    AnkiTaskEnrichmentContext,
    AnkiTTSProviderName,
)
from .templates import OPENL2_NOTE_FIELDS, OPENL2_NOTE_TYPE_NAME
from .tts import DEFAULT_TTS_CACHE_DIR, TTSProvider, resolve_tts_provider, synthesize_cached_audio


ANKI_NOTE_COLUMNS = (
    "OpenL2NoteId",
    "ConceptRef",
    "Skill",
    "Concept",
    "SkillType",
    "Language",
    "NativeLanguage",
    "Level",
    "TaskId",
    "PrimarySourceKey",
    "SourceKeys",
    "ExampleText",
    "FocusedExample",
    "TargetSurface",
    "NativeMeaning",
    "LiteralGloss",
    "UsageNote",
    "RecognitionPrompt",
    "RecognitionAnswer",
    "ProductionPrompt",
    "ProductionAnswer",
    "ClozePrompt",
    "ClozeAnswer",
    "RoleplayPrompt",
    "RoleplayAnswer",
    "Explanation",
    "Tags",
)

ANKI_PREVIEW_COLUMNS = (
    "OpenL2CardId",
    "Front",
    "Back",
    "Tags",
    "OpenL2NoteId",
    "CardType",
    "ConceptRef",
    "Skill",
    "Concept",
    "TaskId",
    "SourceKey",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
VALID_ANKI_CARD_TYPES: tuple[str, ...] = ("recognition", "cloze", "production", "listening")


def parse_card_types(raw: str | tuple[str, ...] | None) -> tuple[str, ...]:
    if raw is None:
        return VALID_ANKI_CARD_TYPES
    items = [part.strip().lower() for part in (raw.split(",") if isinstance(raw, str) else raw) if part.strip()]
    if not items:
        return VALID_ANKI_CARD_TYPES
    invalid = [item for item in items if item not in VALID_ANKI_CARD_TYPES]
    if invalid:
        raise ValueError(
            f"Unsupported Anki card type(s): {', '.join(invalid)}. Choose from: {', '.join(VALID_ANKI_CARD_TYPES)}."
        )
    return tuple(dict.fromkeys(items))


def _is_proper_noun(concept: CompiledConcept) -> bool:
    raw = getattr(concept.pos, "value", concept.pos)
    if not isinstance(raw, str):
        return False
    norm = raw.rsplit(".", 1)[-1].strip().lower()
    return norm == "proper_noun"


def _hierarchical_tags_for_note(
    level: CompiledLevel,
    task: CompiledTask,
    skill_name: str,
    concept_kind: str,
) -> tuple[str, ...]:
    tags = [
        "openl2",
        f"openl2::course::{_tag(level.framework)}",
        f"openl2::lang::{_tag(level.language)}",
        f"openl2::level::{_tag(level.level)}",
        f"openl2::task::{task.index:02d}_{_tag(task.task_id)}",
    ]
    if concept_kind:
        tags.append(f"openl2::kind::{_tag(concept_kind)}")
    if skill_name:
        tags.append(f"openl2::skill::{_tag(skill_name)}")
    return tuple(dict.fromkeys(tags))


def _norm_key(text: str) -> str:
    return re.sub(r"[¿?¡!.,;:]+", "", _clean_text(text)).strip().casefold()


def _dedupe_listening_audio(notes: list[AnkiDeckNote]) -> list[AnkiDeckNote]:
    """Ensure each unique sentence generates at most one Listening card across the deck."""
    seen_sentences: set[str] = set()
    updated: list[AnkiDeckNote] = []
    for note in notes:
        if not note.audio_tag:
            updated.append(note)
            continue
        sentence_key = _norm_key(note.example_plain)
        if sentence_key in seen_sentences:
            updated.append(
                AnkiDeckNote(
                    **{**asdict(note), "listening_audio_tag": "", "audio_asset": note.audio_asset}
                )
            )
        else:
            seen_sentences.add(sentence_key)
            updated.append(note)
    return updated


@dataclass(frozen=True)
class AnkiConceptNote:
    note_id: str
    concept_ref: str
    skill: str
    concept: str
    skill_type: str
    language: str
    native_language: str
    level: str
    task_id: str
    primary_source_key: str
    source_keys: tuple[str, ...]
    example_text: str
    focused_example: str
    target_surface: str
    native_meaning: str
    literal_gloss: str
    usage_note: str
    recognition_prompt: str
    recognition_answer: str
    production_prompt: str
    production_answer: str
    cloze_prompt: str
    cloze_answer: str
    roleplay_prompt: str = ""
    roleplay_answer: str = ""
    explanation: str = ""
    tags: tuple[str, ...] = ()

    def to_note_row(self) -> dict[str, str]:
        return {
            "OpenL2NoteId": self.note_id,
            "ConceptRef": self.concept_ref,
            "Skill": self.skill,
            "Concept": self.concept,
            "SkillType": self.skill_type,
            "Language": self.language,
            "NativeLanguage": self.native_language,
            "Level": self.level,
            "TaskId": self.task_id,
            "PrimarySourceKey": self.primary_source_key,
            "SourceKeys": "; ".join(self.source_keys),
            "ExampleText": self.example_text,
            "FocusedExample": self.focused_example,
            "TargetSurface": self.target_surface,
            "NativeMeaning": self.native_meaning,
            "LiteralGloss": self.literal_gloss,
            "UsageNote": self.usage_note,
            "RecognitionPrompt": self.recognition_prompt,
            "RecognitionAnswer": self.recognition_answer,
            "ProductionPrompt": self.production_prompt,
            "ProductionAnswer": self.production_answer,
            "ClozePrompt": self.cloze_prompt,
            "ClozeAnswer": self.cloze_answer,
            "RoleplayPrompt": self.roleplay_prompt,
            "RoleplayAnswer": self.roleplay_answer,
            "Explanation": self.explanation,
            "Tags": " ".join(self.tags),
        }

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AnkiPreviewCard:
    card_id: str
    note_id: str
    card_type: str
    concept_ref: str
    skill: str
    concept: str
    task_id: str
    source_key: str
    front: str
    back: str
    tags: tuple[str, ...]

    def to_preview_row(self) -> dict[str, str]:
        return {
            "OpenL2CardId": self.card_id,
            "Front": self.front,
            "Back": self.back,
            "Tags": " ".join(self.tags),
            "OpenL2NoteId": self.note_id,
            "CardType": self.card_type,
            "ConceptRef": self.concept_ref,
            "Skill": self.skill,
            "Concept": self.concept,
            "TaskId": self.task_id,
            "SourceKey": self.source_key,
        }

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AnkiTaskExport:
    notes: tuple[AnkiConceptNote, ...]
    preview_cards: tuple[AnkiPreviewCard, ...]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "notes": [note.to_json_dict() for note in self.notes],
            "preview_cards": [card.to_json_dict() for card in self.preview_cards],
        }


# ---------------------------------------------------------------------------
# Modern package builder (APKG, HTML preview, AnkiConnect)
# ---------------------------------------------------------------------------


def _root_deck_name(level: CompiledLevel) -> str:
    lang_label = LANGUAGE_NAMES.get(level.language, level.language.upper())
    return f"OpenL2::{lang_label} ({level.framework.upper()} {level.level.upper()})"


def _task_lesson_title(task: CompiledTask) -> str:
    document = getattr(task.task_source, "document", task.task_source)
    for lesson in getattr(document, "lessons", ()) or ():
        title = getattr(lesson, "title", None)
        if isinstance(title, str) and title.strip():
            return title.strip()
    return task.outcome or task.task_id


def _extract_atomic_sentence(text: str, surface: str) -> str:
    """If a presentation packs multiple sentences (e.g. 'El café. El jugo.'), isolate the one containing surface."""
    cleaned = _clean_text(text)
    if not cleaned or not surface:
        return cleaned
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    if len(sentences) <= 1:
        return cleaned
    surface_lower = surface.casefold()
    for sentence in sentences:
        if surface_lower in sentence.casefold():
            return sentence
    return cleaned


def _find_surface_span(text: str, surface: str) -> tuple[int, int] | None:
    if not text or not surface:
        return None
    pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return match.start(), match.end()
    idx = text.casefold().find(surface.casefold())
    if idx >= 0:
        return idx, idx + len(surface)
    return None


def _highlight_surface_html(text: str, surface: str) -> str:
    span = _find_surface_span(text, surface)
    if span is None:
        return html.escape(text)
    start, end = span
    return (
        html.escape(text[:start])
        + '<span class="ol2-hl">'
        + html.escape(text[start:end])
        + "</span>"
        + html.escape(text[end:])
    )


def _cloze_sentence_html(text: str, surface: str) -> str:
    """Return an HTML cloze sentence only when surface is a genuine sub-span of a multi-word sentence."""
    span = _find_surface_span(text, surface)
    if span is None:
        return ""
    start, end = span
    remaining = (text[:start] + " " + text[end:]).strip()
    # Strip punctuation to verify meaningful surrounding context exists
    remaining_words = re.findall(r"\w+", remaining)
    if not remaining_words:
        return ""
    if len(surface) / max(len(text), 1) > 0.78 and len(remaining_words) < 2:
        return ""
    return (
        html.escape(text[:start])
        + '<span class="ol2-blank">...</span>'
        + html.escape(text[end:])
    )


def _select_best_deck_source(sources: list[ConceptSource]) -> ConceptSource:
    """Prefer a natural sentence where the target appears in context over bare single-word utterances."""
    def _rank(source: ConceptSource) -> tuple[int, int, int, str]:
        sentence = _extract_atomic_sentence(source.text, source.surface)
        words = len(re.findall(r"\w+", sentence))
        in_context = 0 if (source.surface and words > len(re.findall(r"\w+", source.surface))) else 1
        kind_rank = {"utterance": 0, "presentation": 1, "scenario": 2}.get(source.source_kind, 5)
        return (in_context, kind_rank, abs(words - 5), source.source_key)

    return sorted(sources, key=_rank)[0]


def _extract_task_enrichment_context(
    compiled_level: CompiledLevel,
    compiled_task: CompiledTask,
    *,
    l1: str,
    include_proper_nouns: bool = False,
) -> AnkiTaskEnrichmentContext:
    concept_inputs: list[AnkiTaskConceptInput] = []
    for concept in compiled_task.concepts:
        if not concept.sources:
            continue
        if not include_proper_nouns and _is_proper_noun(concept):
            continue
        sources = list(concept.sources)
        primary = _select_best_deck_source(sources)
        cloze_source = _best_cloze_source(sources, primary)
        roleplay = _best_roleplay_source(sources)
        example_sentence = _extract_atomic_sentence(primary.text, primary.surface)
        cloze_sentence = _extract_atomic_sentence(cloze_source.text, cloze_source.surface)
        explanation = primary.explanation or next((s.explanation for s in sources if s.explanation), "")
        concept_inputs.append(
            AnkiTaskConceptInput(
                concept_ref=concept.ref,
                concept=concept.concept,
                kind=concept.kind,
                skill=concept.skill,
                skill_type=concept.skill_type,
                pos=concept.pos,
                sense=concept.sense,
                example_text=example_sentence,
                target_surface=primary.surface or concept.concept,
                cloze_text=cloze_sentence,
                cloze_surface=cloze_source.surface or primary.surface or concept.concept,
                explanation=explanation,
                roleplay_setting=roleplay.setting if roleplay else "",
                roleplay_prompt=_roleplay_prompt(roleplay) if roleplay else "",
            )
        )

    return AnkiTaskEnrichmentContext(
        task_id=compiled_task.task_id,
        framework=compiled_level.framework,
        level=compiled_level.level,
        language=compiled_level.language,
        l1=l1,
        outcome=compiled_task.outcome,
        register=str(compiled_task.register),
        lesson_title=_task_lesson_title(compiled_task),
        concepts=tuple(concept_inputs),
    )


def _build_deck_notes_for_task(
    compiled_level: CompiledLevel,
    compiled_task: CompiledTask,
    *,
    root_deck: str,
    task_title: str,
    l1: str,
    enrichments: dict[str, AnkiConceptEnrichment],
    tts: TTSProvider | None,
    tts_voice: str | None,
    tts_cache_dir: Path,
    subdecks: bool = False,
    include_proper_nouns: bool = False,
) -> tuple[list[AnkiDeckNote], list[AnkiAudioAsset]]:
    deck_name = f"{root_deck}::{compiled_task.index:02d} {task_title}" if subdecks else root_deck
    notes: list[AnkiDeckNote] = []
    assets: list[AnkiAudioAsset] = []
    # Dedupe overlapping notes within the same task (e.g. lexical 'ser' + morphology 'soy' on the exact same sentence)
    by_surface_example: dict[tuple[str, str], tuple[int, str]] = {}

    for concept in compiled_task.concepts:
        if not concept.sources:
            continue
        if not include_proper_nouns and _is_proper_noun(concept):
            continue
        sources = list(concept.sources)
        primary = _select_best_deck_source(sources)
        roleplay = _best_roleplay_source(sources)

        example_plain = _extract_atomic_sentence(primary.text, primary.surface)
        target_surface = primary.surface or concept.concept
        dedupe_key = (_norm_key(target_surface), _norm_key(example_plain))

        enrichment = enrichments.get(concept.ref) or AnkiConceptEnrichment()
        meaning = enrichment.native_meaning or (concept.sense or "").strip() or concept.concept
        pos = enrichment.part_of_speech or format_pos_label(
            concept.pos, kind=concept.kind, skill_type=concept.skill_type
        )
        # Avoid repeating the exact Meaning sentence inside UsageNote.
        explanation = primary.explanation or next((s.explanation for s in sources if s.explanation), "")
        usage_note = enrichment.usage_note
        if not usage_note and explanation and explanation.casefold() != meaning.casefold():
            if explanation.startswith(meaning):
                usage_note = explanation[len(meaning) :].strip()
            else:
                usage_note = explanation
        if enrichment.literal_gloss:
            literal_prefix = f"Lit. “{enrichment.literal_gloss}”."
            usage_note = f"{literal_prefix} {usage_note}".strip() if usage_note else literal_prefix

        # Always derive Cloze from the exact same primary sentence so Front and Back match 100%,
        # and only emit a Cloze card when a specific, non-leaking ClozeHint is available.
        raw_cloze_html = _cloze_sentence_html(example_plain, target_surface)
        clean_target_cmp = _norm_key(target_surface)
        clean_hint_cmp = _norm_key(enrichment.cloze_hint)
        hint_leaks_target = bool(clean_target_cmp and clean_hint_cmp == clean_target_cmp)
        if raw_cloze_html and enrichment.cloze_hint and not hint_leaks_target:
            cloze_html = raw_cloze_html
            cloze_hint = enrichment.cloze_hint
            cloze_answer = target_surface
        else:
            cloze_html = ""
            cloze_hint = ""
            cloze_answer = ""

        example_html = _highlight_surface_html(example_plain, target_surface)
        # Only show ExampleContext on Production Back when the sentence adds context beyond Target.
        norm_example = _norm_key(example_plain)
        norm_target = _norm_key(target_surface)
        example_context_html = example_html if norm_example != norm_target else ""

        # Keep ContextCue strictly to non-leaking roleplay setting when the card's example matches the scenario turn.
        context_cue = ""
        if roleplay and _clean_text(roleplay.setting):
            setting = _clean_text(roleplay.setting)
            norm_roleplay_text = _norm_key(roleplay.text)
            same_surface_in_roleplay = norm_target in norm_roleplay_text if norm_target else False
            if same_surface_in_roleplay and not (len(norm_target) >= 3 and norm_target in setting.casefold()):
                context_cue = setting

        production_prompt = ""
        if not cloze_html and enrichment.production_cue:
            production_prompt = enrichment.production_cue
            # Only append register tag for communicative expressions/patterns, not plain lexical nouns/adjectives.
            if (
                concept.kind != "lexical"
                and str(compiled_task.register) not in {"", "neutral"}
                and str(compiled_task.register) not in production_prompt.casefold()
            ):
                production_prompt = f"{production_prompt} ({compiled_task.register})"
            if context_cue and context_cue.casefold() in production_prompt.casefold():
                context_cue = ""

        audio_asset: AnkiAudioAsset | None = None
        audio_tag = ""
        if tts is not None and example_plain:
            audio_asset = synthesize_cached_audio(
                example_plain,
                language=compiled_level.language,
                provider=tts,
                voice=tts_voice,
                cache_dir=tts_cache_dir,
            )
            audio_tag = f"[sound:{audio_asset.filename}]"
            assets.append(audio_asset)

        meta_parts = [
            compiled_level.language.upper(),
            compiled_level.level.upper(),
            f"T{compiled_task.index:02d}",
        ]
        if str(compiled_task.register) not in {"", "neutral"}:
            meta_parts.append(str(compiled_task.register))
        meta = " · ".join(meta_parts)

        note_id = _stable_id("note", compiled_level.framework, compiled_level.language, compiled_level.level, compiled_task.task_id, concept.ref)
        tags = _hierarchical_tags_for_note(compiled_level, compiled_task, concept.skill, concept.kind)

        candidate_note = AnkiDeckNote(
            note_id=note_id,
            deck_name=deck_name,
            concept_ref=concept.ref,
            task_id=compiled_task.task_id,
            task_index=compiled_task.index,
            language=compiled_level.language,
            native_language=l1,
            target=target_surface,
            part_of_speech=pos,
            meaning=meaning,
            example_html=example_html,
            example_plain=example_plain,
            example_context_html=example_context_html,
            example_translation=enrichment.example_translation,
            cloze_sentence=cloze_html,
            cloze_hint=cloze_hint,
            cloze_answer=cloze_answer,
            production_prompt=production_prompt,
            context_cue=context_cue,
            audio_tag=audio_tag,
            listening_audio_tag=audio_tag,
            usage_note=usage_note,
            meta=meta,
            tags=tags,
            audio_asset=audio_asset,
        )

        if dedupe_key in by_surface_example:
            existing_idx, existing_kind = by_surface_example[dedupe_key]
            existing_note = notes[existing_idx]
            merged_tags = tuple(dict.fromkeys((*existing_note.tags, *candidate_note.tags)))
            # Prefer skill over lexical when both target the exact same inflected form in the same sentence.
            if existing_kind == "lexical" and concept.kind == "skill":
                notes[existing_idx] = AnkiDeckNote(
                    **{**asdict(candidate_note), "tags": merged_tags, "audio_asset": candidate_note.audio_asset}
                )
                by_surface_example[dedupe_key] = (existing_idx, concept.kind)
            else:
                notes[existing_idx] = AnkiDeckNote(
                    **{**asdict(existing_note), "tags": merged_tags, "audio_asset": existing_note.audio_asset}
                )
            continue

        by_surface_example[dedupe_key] = (len(notes), concept.kind)
        notes.append(candidate_note)

    return notes, assets


def build_task_anki_package(
    level_dir: Path,
    task_id: str,
    *,
    l1: str | None = None,
    generator: AnkiEnrichmentGenerator | None = None,
    model: str | None = None,
    no_llm: bool = False,
    cache_dir: Path | None = DEFAULT_ANKI_CACHE_DIR,
    use_cache: bool = True,
    tts_provider: AnkiTTSProviderName | str = "none",
    tts_voice: str | None = None,
    tts_cache_dir: Path = DEFAULT_TTS_CACHE_DIR,
    subdecks: bool = False,
    include_proper_nouns: bool = False,
    card_types: str | tuple[str, ...] | None = None,
) -> AnkiDeckPackage:
    level_context = resolve_level_context(level_dir)
    compiled_level, compiled_task = compile_task_export_by_id(level_dir, task_id)
    resolved_l1 = l1 or level_context.instruction_language
    active_generator = resolve_anki_generator(generator, model=model, no_llm=no_llm)
    active_tts = resolve_tts_provider(tts_provider, voice=tts_voice)
    enabled_cards = parse_card_types(card_types)
    root_deck = _root_deck_name(compiled_level)

    ctx = _extract_task_enrichment_context(
        compiled_level,
        compiled_task,
        l1=resolved_l1,
        include_proper_nouns=include_proper_nouns,
    )
    generated, cached = generate_task_enrichment(
        ctx,
        generator=active_generator,
        cache_dir=None if no_llm else cache_dir,
        use_cache=False if no_llm else use_cache,
    )
    enrichments = enrichment_map_from_generated(generated)
    notes, assets = _build_deck_notes_for_task(
        compiled_level,
        compiled_task,
        root_deck=root_deck,
        task_title=generated.task_title_l1 or _task_lesson_title(compiled_task),
        l1=resolved_l1,
        enrichments=enrichments,
        tts=active_tts,
        tts_voice=tts_voice,
        tts_cache_dir=tts_cache_dir,
        subdecks=subdecks,
        include_proper_nouns=include_proper_nouns,
    )
    deduped_notes = _dedupe_listening_audio(notes)
    return AnkiDeckPackage(
        root_deck_name=root_deck,
        framework=compiled_level.framework,
        language=compiled_level.language,
        native_language=resolved_l1,
        level=compiled_level.level,
        notes=tuple(deduped_notes),
        media_assets=tuple(assets),
        enabled_card_types=enabled_cards,
        model_name=active_generator.model_name,
        cached_tasks=1 if cached else 0,
        total_tasks=1,
    )


def build_level_anki_package(
    level_dir: Path,
    *,
    l1: str | None = None,
    limit: int | None = None,
    task_ids: tuple[str, ...] | None = None,
    generator: AnkiEnrichmentGenerator | None = None,
    model: str | None = None,
    no_llm: bool = False,
    cache_dir: Path | None = DEFAULT_ANKI_CACHE_DIR,
    use_cache: bool = True,
    tts_provider: AnkiTTSProviderName | str = "none",
    tts_voice: str | None = None,
    tts_cache_dir: Path = DEFAULT_TTS_CACHE_DIR,
    subdecks: bool = False,
    include_proper_nouns: bool = False,
    card_types: str | tuple[str, ...] | None = None,
) -> AnkiDeckPackage:
    level_context = resolve_level_context(level_dir)
    compiled_level = compile_level_export(level_dir, required_tasks=True)
    resolved_l1 = l1 or level_context.instruction_language
    active_generator = resolve_anki_generator(generator, model=model, no_llm=no_llm)
    active_tts = resolve_tts_provider(tts_provider, voice=tts_voice)
    enabled_cards = parse_card_types(card_types)
    root_deck = _root_deck_name(compiled_level)

    tasks = list(compiled_level.tasks)
    if task_ids:
        wanted = set(task_ids)
        tasks = [task for task in tasks if task.task_id in wanted]
    if limit is not None:
        tasks = tasks[:limit]

    all_notes: list[AnkiDeckNote] = []
    all_assets: list[AnkiAudioAsset] = []
    cached_count = 0

    for compiled_task in tasks:
        ctx = _extract_task_enrichment_context(
            compiled_level,
            compiled_task,
            l1=resolved_l1,
            include_proper_nouns=include_proper_nouns,
        )
        generated, cached = generate_task_enrichment(
            ctx,
            generator=active_generator,
            cache_dir=None if no_llm else cache_dir,
            use_cache=False if no_llm else use_cache,
        )
        if cached:
            cached_count += 1
        enrichments = enrichment_map_from_generated(generated)
        notes, assets = _build_deck_notes_for_task(
            compiled_level,
            compiled_task,
            root_deck=root_deck,
            task_title=generated.task_title_l1 or _task_lesson_title(compiled_task),
            l1=resolved_l1,
            enrichments=enrichments,
            tts=active_tts,
            tts_voice=tts_voice,
            tts_cache_dir=tts_cache_dir,
            subdecks=subdecks,
            include_proper_nouns=include_proper_nouns,
        )
        all_notes.extend(notes)
        all_assets.extend(assets)

    deduped_notes = _dedupe_listening_audio(all_notes)
    return AnkiDeckPackage(
        root_deck_name=root_deck,
        framework=compiled_level.framework,
        language=compiled_level.language,
        native_language=resolved_l1,
        level=compiled_level.level,
        notes=tuple(deduped_notes),
        media_assets=tuple(all_assets),
        enabled_card_types=enabled_cards,
        model_name=active_generator.model_name,
        cached_tasks=cached_count,
        total_tasks=len(tasks),
    )


# ---------------------------------------------------------------------------
# Legacy TSV / JSON exports (preserved for backwards compatibility)
# ---------------------------------------------------------------------------


def export_task_anki(
    level_dir: Path,
    task_id: str,
    *,
    native_language: str = "en",
    enrichments: dict[str, AnkiConceptEnrichment] | None = None,
) -> AnkiTaskExport:
    compiled_level, compiled_task = compile_task_export_by_id(level_dir, task_id)
    notes = build_task_anki_notes(
        compiled_level,
        compiled_task,
        native_language=native_language,
        enrichments=enrichments or {},
    )
    return AnkiTaskExport(notes=tuple(notes), preview_cards=tuple(build_preview_cards(notes)))


def export_task_anki_notes(
    level_dir: Path,
    task_id: str,
    *,
    native_language: str = "en",
    enrichments: dict[str, AnkiConceptEnrichment] | None = None,
) -> list[AnkiConceptNote]:
    return list(
        export_task_anki(
            level_dir,
            task_id,
            native_language=native_language,
            enrichments=enrichments,
        ).notes
    )


def build_task_anki_notes(
    level: CompiledLevel | LevelContext,
    task: CompiledTask | TaskSource,
    *,
    native_language: str = "en",
    enrichments: dict[str, AnkiConceptEnrichment] | None = None,
) -> list[AnkiConceptNote]:
    compiled_level, compiled_task = _ensure_compiled_task(level, task)
    enrichments = enrichments or {}
    if not compiled_task.concepts:
        return []

    notes: list[AnkiConceptNote] = []
    for concept in compiled_task.concepts:
        if not concept.sources:
            notes.append(_missing_source_note(compiled_level, compiled_task, concept, native_language))
            continue
        notes.append(
            _make_concept_note(
                compiled_level,
                compiled_task,
                concept,
                native_language=native_language,
                enrichment=enrichments.get(concept.ref),
            )
        )
    return notes


def build_preview_cards(notes: list[AnkiConceptNote] | tuple[AnkiConceptNote, ...]) -> list[AnkiPreviewCard]:
    cards: list[AnkiPreviewCard] = []
    for note in notes:
        cards.append(_preview_card(note, "recognition", note.recognition_prompt, note.recognition_answer))
        if note.production_prompt and note.production_answer:
            cards.append(_preview_card(note, "production", note.production_prompt, note.production_answer))
        if note.cloze_prompt and note.cloze_answer:
            cards.append(_preview_card(note, "cloze", note.cloze_prompt, note.cloze_answer))
        if note.roleplay_prompt and note.roleplay_answer:
            cards.append(_preview_card(note, "roleplay", note.roleplay_prompt, note.roleplay_answer))
    return cards


def anki_notes_tsv_text(notes: list[AnkiConceptNote] | tuple[AnkiConceptNote, ...]) -> str:
    return _tsv_text(
        ANKI_NOTE_COLUMNS,
        [note.to_note_row() for note in notes],
        tags_column=27,
        notetype="OpenL2 Concept",
    )


def anki_preview_tsv_text(cards: list[AnkiPreviewCard] | tuple[AnkiPreviewCard, ...]) -> str:
    return _tsv_text(ANKI_PREVIEW_COLUMNS, [card.to_preview_row() for card in cards], tags_column=4)


def anki_json_text(export: AnkiTaskExport) -> str:
    return json.dumps(export.to_json_dict(), ensure_ascii=False, indent=2) + "\n"


def write_anki_notes_tsv(notes: list[AnkiConceptNote] | tuple[AnkiConceptNote, ...], path: Path) -> None:
    _write_text(path, anki_notes_tsv_text(notes))


def write_anki_preview_tsv(cards: list[AnkiPreviewCard] | tuple[AnkiPreviewCard, ...], path: Path) -> None:
    _write_text(path, anki_preview_tsv_text(cards))


def write_anki_json(export: AnkiTaskExport, path: Path) -> None:
    _write_text(path, anki_json_text(export))


def anki_note_type_template_text() -> str:
    fields_block = "\n".join(OPENL2_NOTE_FIELDS)
    return f"""OpenL2 Concept note type

Recommended: export a self-contained .apkg file (`--format apkg`) or sync via
AnkiConnect (`openl2 anki sync`), which installs the `{OPENL2_NOTE_TYPE_NAME}` note
type, HTML/CSS templates, subdecks, and audio automatically.

`{OPENL2_NOTE_TYPE_NAME}` fields:
{fields_block}

Legacy TSV setup:
Create a note type named: OpenL2 Concept

Fields, in this exact order:
{chr(10).join(ANKI_NOTE_COLUMNS)}

Recognition card front:
{{{{RecognitionPrompt}}}}

Recognition card back:
{{{{FrontSide}}}}
<hr id=answer>
{{{{RecognitionAnswer}}}}

Production card front:
{{{{ProductionPrompt}}}}

Production card back:
{{{{FrontSide}}}}
<hr id=answer>
{{{{ProductionAnswer}}}}
{{{{#UsageNote}}}}<br><br><small>{{{{UsageNote}}}}</small>{{{{/UsageNote}}}}

Cloze card front:
{{{{#ClozePrompt}}}}{{{{ClozePrompt}}}}{{{{/ClozePrompt}}}}

Cloze card back:
{{{{FrontSide}}}}
<hr id=answer>
{{{{ClozeAnswer}}}}
<br><br>{{{{ExampleText}}}}

Roleplay card front:
{{{{#RoleplayPrompt}}}}{{{{RoleplayPrompt}}}}{{{{/RoleplayPrompt}}}}

Roleplay card back:
{{{{FrontSide}}}}
<hr id=answer>
{{{{RoleplayAnswer}}}}

After creating the note type, import the notes TSV and map columns by name.
"""


def _ensure_compiled_task(
    level: CompiledLevel | LevelContext,
    task: CompiledTask | TaskSource,
) -> tuple[CompiledLevel, CompiledTask]:
    if isinstance(level, CompiledLevel) and isinstance(task, CompiledTask):
        return level, task
    if isinstance(level, LevelContext) and isinstance(task, TaskSource):
        concept_catalog = build_context_concept_catalog(level)
        compiled_task = compile_task_export(level, task, concept_catalog)
        return CompiledLevel(
            level_dir=level.level_dir,
            framework=level.framework,
            language=level.language,
            level=level.level,
            validation_closure=level.validation_closure,
            skills=tuple(level.skills),
            skill_records=level.skill_records,
            shard_paths=level.shard_paths,
            concept_catalog=concept_catalog,
            support_policy={},
            tasks=(compiled_task,),
            target_inventory=level.target_inventory,
        ), compiled_task
    raise TypeError("build_task_anki_notes expects a CompiledLevel/CompiledTask or LevelContext/TaskSource pair")


def _make_concept_note(
    level: CompiledLevel,
    task: CompiledTask,
    concept: CompiledConcept,
    *,
    native_language: str,
    enrichment: AnkiConceptEnrichment | None,
) -> AnkiConceptNote:
    sources = list(concept.sources)
    primary = _best_example_source(sources)
    cloze_source = _best_cloze_source(sources, primary)
    roleplay = _best_roleplay_source(sources)
    fallback = _fallback_enrichment(concept, primary, roleplay)
    enrichment = _merge_enrichment(fallback, enrichment)
    note_id = _stable_id("note", level.framework, level.language, level.level, task.task_id, concept.ref)
    focused_example = _focus_surface(primary.text, primary.surface)
    cloze_prompt = _blank_first_surface(cloze_source.text, cloze_source.surface)
    recognition_prompt = f"What does the highlighted language mean or do?\n{focused_example}"
    recognition_answer = _join_unique_lines(
        enrichment.native_meaning,
        f"Literal: {enrichment.literal_gloss}" if enrichment.literal_gloss else "",
        f"Use: {enrichment.usage_note}" if enrichment.usage_note else "",
        f"Example: {primary.text}",
    )
    production_prompt = _production_prompt(enrichment, roleplay, cloze_prompt)
    production_answer = primary.text if production_prompt else ""
    roleplay_prompt = _roleplay_prompt(roleplay) if roleplay else ""
    roleplay_answer = _roleplay_answer(roleplay) if roleplay else ""
    tags = _tags_for_note(level, task, concept.skill, concept.concept, concept.skill_type)
    return AnkiConceptNote(
        note_id=note_id,
        concept_ref=concept.ref,
        skill=concept.skill,
        concept=concept.concept,
        skill_type=concept.skill_type,
        language=level.language,
        native_language=native_language,
        level=level.level,
        task_id=task.task_id,
        primary_source_key=primary.source_key,
        source_keys=concept.source_keys,
        example_text=primary.text,
        focused_example=focused_example,
        target_surface=primary.surface,
        native_meaning=enrichment.native_meaning,
        literal_gloss=enrichment.literal_gloss,
        usage_note=enrichment.usage_note,
        recognition_prompt=recognition_prompt,
        recognition_answer=recognition_answer,
        production_prompt=production_prompt,
        production_answer=production_answer,
        cloze_prompt=cloze_prompt,
        cloze_answer=cloze_source.surface,
        roleplay_prompt=roleplay_prompt,
        roleplay_answer=roleplay_answer,
        explanation=primary.explanation,
        tags=tags,
    )


def _missing_source_note(
    level: CompiledLevel,
    task: CompiledTask,
    concept: CompiledConcept,
    native_language: str,
) -> AnkiConceptNote:
    note_id = _stable_id("note", level.framework, level.language, level.level, task.task_id, concept.ref)
    tags = _tags_for_note(level, task, concept.skill, concept.concept, concept.skill_type)
    return AnkiConceptNote(
        note_id=note_id,
        concept_ref=concept.ref,
        skill=concept.skill,
        concept=concept.concept,
        skill_type=concept.skill_type,
        language=level.language,
        native_language=native_language,
        level=level.level,
        task_id=task.task_id,
        primary_source_key="",
        source_keys=(),
        example_text=concept.concept,
        focused_example=f"[{concept.concept}]",
        target_surface=concept.concept,
        native_meaning=concept.sense or concept.concept,
        literal_gloss=concept.concept,
        usage_note="No producible task material was found for this concept.",
        recognition_prompt=f"What does this concept mean or do?\n[{concept.concept}]",
        recognition_answer=f"{concept.sense or concept.concept}\nNo producible task material was found for this concept.",
        production_prompt=f"Produce this concept: {concept.concept}",
        production_answer=concept.concept,
        cloze_prompt="",
        cloze_answer="",
        tags=tags,
    )


def _preview_card(note: AnkiConceptNote, card_type: str, front: str, back: str) -> AnkiPreviewCard:
    return AnkiPreviewCard(
        card_id=_stable_id("card", note.note_id, card_type),
        note_id=note.note_id,
        card_type=card_type,
        concept_ref=note.concept_ref,
        skill=note.skill,
        concept=note.concept,
        task_id=note.task_id,
        source_key=note.primary_source_key,
        front=front,
        back=back,
        tags=(*note.tags, _tag(f"openl2_card_{card_type}")),
    )


def _best_example_source(sources: list[ConceptSource]) -> ConceptSource:
    return sorted(sources, key=_source_priority)[0]


def _best_cloze_source(sources: list[ConceptSource], fallback: ConceptSource) -> ConceptSource:
    for source in sorted(sources, key=_source_priority):
        if source.surface and source.surface.casefold() in source.text.casefold():
            return source
    return fallback


def _best_roleplay_source(sources: list[ConceptSource]) -> ConceptSource | None:
    roleplay_sources = [source for source in sources if source.has_roleplay]
    if not roleplay_sources:
        return None
    return sorted(roleplay_sources, key=_source_priority)[0]


def _source_priority(source: ConceptSource) -> tuple[int, int, str]:
    kind_priority = {
        "presentation": 0,
        "scenario": 2,
        "utterance": 3,
    }
    return (kind_priority.get(source.source_kind, 9), len(source.text), source.source_key)


def _fallback_enrichment(
    concept: CompiledConcept,
    primary: ConceptSource,
    roleplay: ConceptSource | None,
) -> AnkiConceptEnrichment:
    native_meaning = _fallback_meaning(concept, primary)
    literal_gloss = primary.surface or concept.concept
    usage_note = _fallback_usage_note(concept, primary)
    production_cue = _roleplay_prompt(roleplay) if roleplay else _fallback_production_cue(native_meaning, primary)
    return AnkiConceptEnrichment(
        native_meaning=native_meaning,
        literal_gloss=literal_gloss,
        usage_note=usage_note,
        production_cue=production_cue,
    )


def _merge_enrichment(
    fallback: AnkiConceptEnrichment,
    enrichment: AnkiConceptEnrichment | None,
) -> AnkiConceptEnrichment:
    if enrichment is None:
        return fallback
    return AnkiConceptEnrichment(
        native_meaning=enrichment.native_meaning or fallback.native_meaning,
        literal_gloss=enrichment.literal_gloss or fallback.literal_gloss,
        usage_note=enrichment.usage_note or fallback.usage_note,
        production_cue=enrichment.production_cue or fallback.production_cue,
        example_translation=enrichment.example_translation or fallback.example_translation,
        cloze_hint=enrichment.cloze_hint or fallback.cloze_hint,
        part_of_speech=enrichment.part_of_speech or fallback.part_of_speech,
    )


def _fallback_meaning(concept: CompiledConcept, primary: ConceptSource) -> str:
    if primary.explanation:
        return _first_sentence(primary.explanation)
    if concept.kind == "lexical":
        return concept.concept
    if concept.sense and concept.sense.strip():
        return concept.sense.strip()
    if "<" in concept.concept and ">" in concept.concept:
        return f"a reusable pattern for {primary.text}"
    return concept.concept


def _fallback_usage_note(concept: CompiledConcept, primary: ConceptSource) -> str:
    if primary.explanation:
        return primary.explanation
    if primary.source_kind == "presentation":
        return f"Introduced in: {primary.text}"
    if concept.kind == "lexical":
        return f"Use it in a natural learner phrase, such as: {primary.text}"
    return f"Use it when this learner move fits the situation: {primary.text}"


def _fallback_production_cue(native_meaning: str, primary: ConceptSource) -> str:
    if primary.surface and primary.surface in primary.text:
        return f"Complete the example: {_blank_first_surface(primary.text, primary.surface)}"
    if native_meaning and native_meaning != primary.text:
        return f"Say this in the target language: {native_meaning}"
    return f"Produce the highlighted language from the example: {_focus_surface(primary.text, primary.surface)}"


def _production_prompt(enrichment: AnkiConceptEnrichment, roleplay: ConceptSource | None, cloze_prompt: str) -> str:
    if roleplay:
        return ""
    if cloze_prompt:
        return ""
    if enrichment.production_cue:
        return enrichment.production_cue
    return f"Produce this in the target language: {enrichment.native_meaning}"


def _roleplay_prompt(source: ConceptSource | None) -> str:
    if source is None:
        return ""
    parts = [_clean_text(part) for part in (source.setting, source.cue, source.prompt) if _clean_text(part)]
    return " | ".join(parts)


def _roleplay_answer(source: ConceptSource | None) -> str:
    if source is None:
        return ""
    if source.response:
        return f"{source.text} | Response: {source.response}"
    return source.text


def _focus_surface(text: str, surface: str) -> str:
    if not surface:
        return text
    index = text.find(surface)
    if index < 0:
        index = text.lower().find(surface.lower())
    if index < 0:
        return f"{text} [{surface}]"
    return text[:index] + "[" + text[index : index + len(surface)] + "]" + text[index + len(surface) :]


def _blank_first_surface(text: str, surface: str) -> str:
    if not surface:
        return ""
    index = text.find(surface)
    if index < 0:
        index = text.lower().find(surface.lower())
    if index < 0:
        return ""
    return text[:index] + "____" + text[index + len(surface) :]


def _tags_for_note(
    level: CompiledLevel,
    task: CompiledTask,
    skill_name: str,
    concept_text: str,
    concept_kind: str,
) -> tuple[str, ...]:
    raw_tags = [
        "openl2",
        _tag(f"openl2_course_{level.framework}"),
        _tag(f"openl2_lang_{level.language}"),
        _tag(f"openl2_level_{level.level}"),
        _tag(f"openl2_task_{task.task_id}"),
    ]
    if skill_name:
        raw_tags.append(_tag(f"openl2_skill_{skill_name}"))
    raw_tags.append(_tag(f"openl2_concept_{concept_text}"))
    if concept_kind:
        raw_tags.append(_tag(f"openl2_concept_kind_{concept_kind}"))
    return tuple(dict.fromkeys(t for t in raw_tags if t))


def _tsv_text(
    columns: tuple[str, ...],
    rows: list[dict[str, str]],
    *,
    tags_column: int,
    guid_column: int | None = None,
    notetype: str | None = None,
) -> str:
    buffer = io.StringIO(newline="")
    buffer.write("#separator:Tab\n")
    buffer.write("#html:false\n")
    if notetype:
        buffer.write(f"#notetype:{notetype}\n")
    buffer.write("#columns:" + "\t".join(columns) + "\n")
    buffer.write(f"#tags column:{tags_column}\n")
    if guid_column is not None:
        buffer.write(f"#guid column:{guid_column}\n")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), delimiter="\t", lineterminator="\n")
    for row in rows:
        writer.writerow(_clean_row(row))
    return buffer.getvalue()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _first_sentence(text: str) -> str:
    match = re.search(r"^(.+?[.!?])(?:\s|$)", text.strip())
    return match.group(1).strip() if match else text.strip()


def _join_unique_lines(*parts: str) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    for part in (_clean_text(part) for part in parts):
        if not part:
            continue
        key = part.casefold()
        if key in seen:
            continue
        seen.add(key)
        lines.append(part)
    return "\n".join(lines)


def _tag(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value.strip()).strip("_").lower()


def _stable_id(*parts: str) -> str:
    cleaned = [re.sub(r"\s+", "_", str(part).strip()) for part in parts if str(part).strip()]
    return "openl2:" + ":".join(cleaned)


def _clean_row(row: dict[str, str]) -> dict[str, str]:
    return {key: _clean_text(value) for key, value in row.items()}


def _clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
