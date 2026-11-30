from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


BookOutputFormat = Literal["markdown", "html"]


@dataclass(frozen=True)
class BookConceptItem:
    ref: str
    display: str
    skill: str
    kind: str
    pos: str | None = None
    sense: str | None = None
    explanation: str = ""
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class BookClozeExercise:
    exercise_id: str
    lesson_kind: str
    full_text: str
    cloze_prompt: str
    answer: str
    target_concept_ref: str
    target_concept_display: str
    target_concept_sense: str = ""


@dataclass(frozen=True)
class BookDialogueTurn:
    speaker: str
    text: str
    is_learner: bool = False
    achieved_goals: tuple[str, ...] = ()


@dataclass(frozen=True)
class BookRolePlayInfo:
    title: str
    setting: str
    character_name: str
    character_role: str
    opening_question: str
    goals: tuple[str, ...] = ()
    partner_summary: str = ""


@dataclass(frozen=True)
class TaskBookContext:
    unit_number: int
    task_id: str
    framework: str
    level: str
    language: str
    l1: str
    outcome: str
    register: str
    lesson_title: str
    level_outcome_refs: tuple[str, ...] = ()
    new_concepts: tuple[BookConceptItem, ...] = ()
    recycled_concepts: tuple[str, ...] = ()
    cloze_exercises: tuple[BookClozeExercise, ...] = ()
    dialogue_title: str = ""
    dialogue_setting: str = ""
    dialogue_turns: tuple[BookDialogueTurn, ...] = ()
    role_play: BookRolePlayInfo | None = None
    reading_passages: tuple[str, ...] = ()
    writing_prompts: tuple[str, ...] = ()
    extra_notes: tuple[str, ...] = ()


class GeneratedConceptNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_ref: str = Field(description="Exact concept ref from new_concepts.")
    headword: str = Field(description="Target-language word or phrase as shown to the learner.")
    part_of_speech: str = Field(description="Short POS label in l1, e.g. 'n.', 'v.', 'adj.', 'phrase'.")
    gloss: str = Field(description="Clear, concise 1-sentence explanation in l1.")
    watch_out: str | None = Field(
        default=None,
        description="Optional short usage or grammar warning in l1 (only when genuinely helpful).",
    )


class GeneratedUsefulFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(description="Reusable target-language frame, e.g. 'I need [adjective] help.'")
    example: str = Field(description="Concrete target-language example grounded in the unit.")


class GeneratedClozeHint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exercise_id: str = Field(description="Exact exercise_id from cloze_exercises.")
    hint: str = Field(
        description="Direct L1 translation of the blanked span in context (e.g. 'farmacéutico', 'explicar', 'ayuda'). Never a vague riddle."
    )
    translation: str = Field(description="Natural l1 translation of the full sentence.")


class GeneratedDialogueTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker: str
    text: str


class GeneratedUnitContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unit_title: str = Field(description="Short, natural unit title in l1.")
    goal_l1: str = Field(description="The task outcome expressed naturally in l1.")
    context_lead: str = Field(default="", description="1-2 plain sentences in l1 introducing the situation. No motivational filler.")
    concept_notes: list[GeneratedConceptNote] = Field(default_factory=list)
    useful_frames: list[GeneratedUsefulFrame] = Field(default_factory=list, max_length=5)
    cloze_hints: list[GeneratedClozeHint] = Field(default_factory=list)
    dialogue_note: str | None = Field(
        default=None,
        description="Optional 1-sentence practical observation about the model dialogue in l1.",
    )
    role_play_setting_l1: str | None = Field(
        default=None,
        description="The role-play setting rendered naturally in l1 (if role_play is present).",
    )
    role_play_goals_l1: list[str] = Field(
        default_factory=list,
        description="The role-play goals rendered naturally in l1 (if role_play is present).",
    )
    practice_writing_prompt: str = Field(default="", description="Concise writing task in l1 for the 'Your Turn' section.")
    practice_speaking_prompt: str | None = Field(
        default=None,
        description="Optional concise partner speaking prompt in l1.",
    )
    sample_practice_dialogue: list[GeneratedDialogueTurn] = Field(
        default_factory=list,
        description="Short, natural target-language sample answer for the 'Your Turn' task.",
    )


@dataclass(frozen=True)
class RenderedUnit:
    context: TaskBookContext
    content: GeneratedUnitContent
    model: str = ""
    cached: bool = False


@dataclass(frozen=True)
class RenderedBook:
    title: str
    framework: str
    level: str
    language: str
    l1: str
    units: tuple[RenderedUnit, ...] = field(default_factory=tuple)
