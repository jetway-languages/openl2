from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


AnkiOutputFormat = Literal["apkg", "preview-html", "notes-tsv", "preview-tsv", "json", "template"]
AnkiTTSProviderName = Literal["none", "openai", "macos", "edge"]


@dataclass(frozen=True)
class AnkiConceptEnrichment:
    native_meaning: str = ""
    literal_gloss: str = ""
    usage_note: str = ""
    production_cue: str = ""
    example_translation: str = ""
    cloze_hint: str = ""
    part_of_speech: str = ""


@dataclass(frozen=True)
class AnkiAudioAsset:
    filename: str
    text: str
    language: str
    provider: str
    voice: str
    path: Path


@dataclass(frozen=True)
class AnkiTaskConceptInput:
    concept_ref: str
    concept: str
    kind: str
    skill: str
    skill_type: str
    pos: str | None = None
    sense: str | None = None
    example_text: str = ""
    target_surface: str = ""
    cloze_text: str = ""
    cloze_surface: str = ""
    explanation: str = ""
    roleplay_setting: str = ""
    roleplay_prompt: str = ""


@dataclass(frozen=True)
class AnkiTaskEnrichmentContext:
    task_id: str
    framework: str
    level: str
    language: str
    l1: str
    outcome: str
    register: str
    lesson_title: str
    concepts: tuple[AnkiTaskConceptInput, ...] = ()


class GeneratedAnkiConceptEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_ref: str = Field(description="Exact concept_ref from the input concepts list.")
    native_meaning: str = Field(description="Concise, natural L1 meaning/gloss of the target expression in context.")
    part_of_speech: str = Field(
        default="",
        description="Short compact label in L1, e.g. 'n. (m.)', 'v.', 'phrase', 'pattern', 'greeting'.",
    )
    literal_gloss: str = Field(
        default="",
        description="Optional short literal word-for-word gloss in L1 only when it genuinely illuminates structure.",
    )
    example_translation: str = Field(
        default="",
        description="Natural L1 translation of example_text.",
    )
    cloze_hint: str = Field(
        default="",
        description="Direct L1 cue for the blanked cloze_surface in context (never a vague riddle).",
    )
    usage_note: str = Field(
        default="",
        description="Optional 1-sentence practical usage or register note in L1. Empty string if nothing useful to add.",
    )
    production_cue: str = Field(
        default="",
        description="Concise L1 prompt asking the learner to produce the target expression in a natural situation.",
    )


class GeneratedAnkiTaskEnrichment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_title_l1: str = Field(description="Short, natural task/subdeck title in L1 (3-7 words).")
    concepts: list[GeneratedAnkiConceptEnrichment] = Field(default_factory=list)


@dataclass(frozen=True)
class AnkiDeckNote:
    """Clean, card-focused note record for .apkg, AnkiConnect, and HTML preview."""

    note_id: str
    deck_name: str
    concept_ref: str
    task_id: str
    task_index: int
    language: str
    native_language: str
    target: str
    part_of_speech: str
    meaning: str
    example_html: str
    example_plain: str
    example_context_html: str
    example_translation: str
    cloze_sentence: str
    cloze_hint: str
    cloze_answer: str
    production_prompt: str
    context_cue: str
    audio_tag: str
    listening_audio_tag: str
    usage_note: str
    meta: str
    tags: tuple[str, ...] = ()
    audio_asset: AnkiAudioAsset | None = None

    def fields_dict(self) -> dict[str, str]:
        return {
            "OpenL2NoteId": self.note_id,
            "Target": self.target,
            "PartOfSpeech": self.part_of_speech,
            "Meaning": self.meaning,
            "Example": self.example_html,
            "ExamplePlain": self.example_plain,
            "ExampleContext": self.example_context_html,
            "ExampleTranslation": self.example_translation,
            "ClozeSentence": self.cloze_sentence,
            "ClozeHint": self.cloze_hint,
            "ClozeAnswer": self.cloze_answer,
            "ProductionPrompt": self.production_prompt,
            "ContextCue": self.context_cue,
            "Audio": self.audio_tag,
            "ListeningAudio": self.listening_audio_tag,
            "UsageNote": self.usage_note,
            "Meta": self.meta,
        }


@dataclass(frozen=True)
class AnkiDeckPackage:
    root_deck_name: str
    framework: str
    language: str
    native_language: str
    level: str
    notes: tuple[AnkiDeckNote, ...] = field(default_factory=tuple)
    media_assets: tuple[AnkiAudioAsset, ...] = field(default_factory=tuple)
    enabled_card_types: tuple[str, ...] = ("recognition", "cloze", "production", "listening")
    model_name: str = ""
    cached_tasks: int = 0
    total_tasks: int = 0
