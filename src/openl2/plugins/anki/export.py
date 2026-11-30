from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from openl2.courses.context import LevelContext
from openl2.courses.exports.compiler import compile_task_export, compile_task_export_by_id
from openl2.courses.exports.models import CompiledConcept, CompiledLevel, CompiledTask, ConceptSource
from openl2.courses.task_files import TaskSource
from openl2.courses.task_material_text import build_context_concept_catalog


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


@dataclass(frozen=True)
class AnkiConceptEnrichment:
    native_meaning: str = ""
    literal_gloss: str = ""
    usage_note: str = ""
    production_cue: str = ""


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
    return """OpenL2 Concept note type

Create a note type named: OpenL2 Concept

Fields, in this exact order:
OpenL2NoteId
ConceptRef
Skill
Concept
SkillType
Language
NativeLanguage
Level
TaskId
PrimarySourceKey
SourceKeys
ExampleText
FocusedExample
TargetSurface
NativeMeaning
LiteralGloss
UsageNote
RecognitionPrompt
RecognitionAnswer
ProductionPrompt
ProductionAnswer
ClozePrompt
ClozeAnswer
RoleplayPrompt
RoleplayAnswer
Explanation
Tags

Recognition card front:
{{RecognitionPrompt}}

Recognition card back:
{{FrontSide}}
<hr id=answer>
{{RecognitionAnswer}}

Production card front:
{{ProductionPrompt}}

Production card back:
{{FrontSide}}
<hr id=answer>
{{ProductionAnswer}}
{{#UsageNote}}<br><br><small>{{UsageNote}}</small>{{/UsageNote}}

Cloze card front:
{{#ClozePrompt}}{{ClozePrompt}}{{/ClozePrompt}}

Cloze card back:
{{FrontSide}}
<hr id=answer>
{{ClozeAnswer}}
<br><br>{{ExampleText}}

Roleplay card front:
{{#RoleplayPrompt}}{{RoleplayPrompt}}{{/RoleplayPrompt}}

Roleplay card back:
{{FrontSide}}
<hr id=answer>
{{RoleplayAnswer}}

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
    fallback = _fallback_enrichment(concept.concept, concept.kind, primary, roleplay)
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
        native_meaning=concept.concept,
        literal_gloss=concept.concept,
        usage_note="No producible task material was found for this concept.",
        recognition_prompt=f"What does this concept mean or do?\n[{concept.concept}]",
        recognition_answer=f"{concept.concept}\nNo producible task material was found for this concept.",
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
        if source.surface and source.surface in source.text:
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
    concept_text: str,
    concept_kind: str,
    primary: ConceptSource,
    roleplay: ConceptSource | None,
) -> AnkiConceptEnrichment:
    native_meaning = _fallback_meaning(concept_text, concept_kind, primary)
    literal_gloss = _fallback_literal_gloss(concept_text, primary)
    usage_note = _fallback_usage_note(concept_text, concept_kind, primary)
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
    )


def _fallback_meaning(concept_text: str, concept_kind: str, primary: ConceptSource) -> str:
    concept_meaning = _meaning_from_concept(concept_text, concept_kind)
    if concept_meaning:
        return concept_meaning
    if primary.explanation:
        return _first_sentence(primary.explanation)
    if concept_kind == "lexical":
        return concept_text
    if "<" in concept_text and ">" in concept_text:
        return f"a reusable pattern for {primary.text}"
    return concept_text


def _fallback_literal_gloss(concept_text: str, primary: ConceptSource) -> str:
    text = concept_text.casefold()
    if text.startswith("a <consonant"):
        return "a + singular noun"
    if "can i have" in text and "<item>" in text:
        return "Can I have + item"
    return primary.surface or concept_text


def _fallback_usage_note(concept_text: str, concept_kind: str, primary: ConceptSource) -> str:
    concept_note = _usage_from_concept(concept_text, concept_kind)
    if concept_note:
        return concept_note
    if primary.explanation:
        return primary.explanation
    if primary.source_kind == "presentation":
        return f"Introduced in: {primary.text}"
    if concept_kind == "lexical":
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
    return enrichment.production_cue or f"Produce this in the target language: {enrichment.native_meaning}"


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
    return (
        "openl2",
        _tag(f"openl2_course_{level.framework}"),
        _tag(f"openl2_lang_{level.language}"),
        _tag(f"openl2_level_{level.level}"),
        _tag(f"openl2_task_{task.task_id}"),
        _tag(f"openl2_skill_{skill_name}"),
        _tag(f"openl2_concept_{concept_text}"),
        _tag(f"openl2_concept_kind_{concept_kind}"),
    )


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


def _meaning_from_concept(concept_text: str, concept_kind: str) -> str:
    text = concept_text.casefold()
    if concept_kind == "lexical":
        return concept_text
    if text.startswith("a <consonant"):
        return "the article 'a' before a singular noun that starts with a consonant sound"
    if text == "please":
        return "a polite word that softens a request"
    if text == "thank you":
        return "thanks someone"
    if text == "or":
        return "shows a choice between alternatives"
    if "can i have" in text and "<item>" in text:
        return "a polite request frame for asking for an item"
    return ""


def _usage_from_concept(concept_text: str, concept_kind: str) -> str:
    text = concept_text.casefold()
    if concept_kind == "lexical":
        return ""
    if text.startswith("a <consonant"):
        return "Use 'a' with one countable item before words like coffee or water."
    if text == "please":
        return "Place it at the end of a request to make the request polite."
    if text == "thank you":
        return "Use it after someone helps you or gives you something."
    if text == "or":
        return "Put it between two options."
    if "can i have" in text and "<item>" in text:
        return "Use it before the thing you want; add please for politeness."
    return ""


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
