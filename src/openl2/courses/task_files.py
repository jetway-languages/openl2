from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from .build_session import build_read
from .concept_occurrences import ConceptOccurrence
from .io import load_yaml
from .linguistic_analysis import LinguisticAnalysis
from .task_material_text import normalize_course_concept_ref, resolve_task_material_text_fields, skill_identity_for_ref

TaskExerciseType = Literal["presentation", "utterance"]
TaskRegister = Literal["informal", "neutral", "formal"]
TaskMediaRole = Literal["primary_input", "example", "review"]
IntegrativeLessonModality = Literal["listening_speaking", "reading_writing"]
InstructionalLessonTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


YOUTUBE_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def youtube_video_id(value: str) -> str | None:
    """Extract a v1 YouTube id without making a network request."""
    try:
        parsed = urlparse(value.strip())
    except ValueError:
        return None
    hostname = (parsed.hostname or "").lower()
    path_segments = [segment for segment in (parsed.path or "").split("/") if segment]
    candidate: str | None = None
    if hostname == "youtu.be" and path_segments:
        candidate = path_segments[0]
    elif hostname in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"} or hostname.endswith(".youtube.com"):
        if parsed.path == "/watch":
            candidate = (parse_qs(parsed.query).get("v") or [None])[0]
        elif len(path_segments) >= 2 and path_segments[0] in {"shorts", "embed", "live", "v"}:
            candidate = path_segments[1]
    return candidate if candidate and YOUTUBE_VIDEO_ID_PATTERN.fullmatch(candidate) else None


class YouTubeTaskMedia(BaseModel):
    """Portable YouTube media authored for a task."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["youtube"]
    url: str
    title: InstructionalLessonTitle = Field(description="A concise title in the target language.")
    role: TaskMediaRole = "primary_input"
    match_reason: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        value = value.strip()
        if youtube_video_id(value) is None:
            raise ValueError("url must be a supported YouTube URL containing a valid 11-character video id")
        return value

    @field_validator("match_reason")
    @classmethod
    def _normalize_match_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


TaskMedia = Annotated[YouTubeTaskMedia, Field(discriminator="type")]


_TARGET_REFERENCE_CACHE: dict[Path, tuple[int, object]] = {}


class TaskOrderFile(BaseModel):
    """Canonical tasks.yaml: one ordered task id per entry."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[str] = Field(default_factory=list)

    @field_validator("tasks", mode="before")
    @classmethod
    def _tasks_must_be_strings(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("tasks must be a list of task id strings")
        for index, item in enumerate(value, start=1):
            if not isinstance(item, str):
                raise ValueError(f"tasks[{index}] must be a task id string")
        return value

    @field_validator("tasks")
    @classmethod
    def _normalize_task_ids(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for index, item in enumerate(value, start=1):
            task_id = item.strip()
            if not task_id:
                raise ValueError(f"tasks[{index}] must be non-empty")
            if task_id in seen:
                raise ValueError(f"duplicate task id in tasks.yaml: {task_id}")
            seen.add(task_id)
            normalized.append(task_id)
        return normalized


class TaskConceptDeclaration(BaseModel):
    """A concept the task is responsible for teaching."""

    model_config = ConfigDict(extra="forbid")

    ref: str

    extends: str | None = Field(
        default=None,
        description="For an expansion expression, the core expression whose already-practiced communicative move it varies.",
    )

    @field_validator("extends")
    @classmethod
    def _normalize_extends(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("extends must name a core expression")
        return normalize_course_concept_ref(value.strip())

    @field_validator("ref")
    @classmethod
    def _normalize_ref(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("concept ref must be non-empty")
        return normalize_course_concept_ref(value)


class TaskScriptTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    text: str | None = None
    annotated_text: str | None = None
    expect: str | None = None
    expect_annotated_text: str | None = None
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)
    achieved_goals: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)

    @field_validator("achieved_goals")
    @classmethod
    def _normalize_achieved_goals(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(goal.strip() for goal in value if goal and goal.strip()))


class _BaseTaskExercise(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None

    @field_validator("id")
    @classmethod
    def _normalize_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class _TextTargetExercise(_BaseTaskExercise):
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)
    text: str | None = None
    annotated_text: str | None = None
    analysis: LinguisticAnalysis | None = None

    @model_validator(mode="after")
    def _requires_text_target(self) -> "_TextTargetExercise":
        if self.text is None and self.annotated_text is None:
            raise ValueError(f"{self.type} exercise must declare text or annotated_text")
        if self.analysis is not None:
            plain = (
                self.text
                if self.text is not None
                else resolve_task_material_text_fields(None, self.annotated_text, context="analysis").plain_text
            )
            if self.analysis.text != plain:
                raise ValueError("Saved linguistic analysis is stale: exercise text changed")
        return self


class PresentationExercise(_TextTargetExercise):
    type: Literal["presentation"]
    presentation_concepts: list[str] = Field(min_length=1)
    explanation: str | None = None

    @field_validator("presentation_concepts")
    @classmethod
    def _normalize_presentation_concepts(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            item = (item or "").strip()
            if not item:
                raise ValueError("presentation_concepts entries must be non-empty")
            ref = normalize_course_concept_ref(item)
            if ref not in normalized:
                normalized.append(ref)
        if not normalized:
            raise ValueError("presentation_concepts must declare at least one concept")
        return normalized

    @field_validator("explanation")
    @classmethod
    def _normalize_explanation(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class UtteranceExercise(_TextTargetExercise):
    type: Literal["utterance"]




TaskExercise = Annotated[PresentationExercise | UtteranceExercise, Field(discriminator="type")]
TaskExpansionExercise = TaskExercise


class TaskScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    title: str = ""
    setting: str | None = None
    turns: list[TaskScriptTurn] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _normalize_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("setting")
    @classmethod
    def _normalize_setting(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


def _normalize_concept_declarations(value: object) -> object:
    if value is None:
        return []
    if not isinstance(value, list):
        return value
    return [{"ref": item} if isinstance(item, str) else item for item in value]


class ConceptDoseOverride(BaseModel):
    """Reasoned replacement for the default instructional target-count bounds."""

    model_config = ConfigDict(extra="forbid")

    minimum: int = Field(default=4, ge=1, strict=True)
    maximum: int = Field(default=7, ge=1, strict=True)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    @model_validator(mode="after")
    def _ordered_bounds(self) -> "ConceptDoseOverride":
        if self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        return self


class CoreTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["core"]
    title: InstructionalLessonTitle
    introduction: str | None = None
    concept_dose_override: ConceptDoseOverride | None = None
    concepts: list[TaskConceptDeclaration] = Field(default_factory=list)
    exercises: list[TaskExercise] = Field(default_factory=list)

    @field_validator("concepts", mode="before")
    @classmethod
    def _normalize_concepts(cls, value: object) -> object:
        return _normalize_concept_declarations(value)


class PerformTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["perform"]
    introduction: str | None = None
    modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    scenario: TaskScenario

    @field_validator("modalities")
    @classmethod
    def _modalities_must_be_unique(cls, value: list[IntegrativeLessonModality]) -> list[IntegrativeLessonModality]:
        if len(value) != len(set(value)):
            raise ValueError("modalities must not contain duplicates")
        return value


class TaskRolePlay(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    title: str
    emoji: str | None = None
    setting: str
    character_name: str
    character_role: str
    partner_instructions: str | None = Field(
        default=None, description="Private directions and facts for the simulated partner; never part of the learner's setting."
    )
    character_gender: str | None = None
    role_play_register: TaskRegister | None = Field(default=None, alias="register", serialization_alias="register")
    opening_question: str
    annotated_text: str | None = Field(default=None, description="Selected reading of the partner’s opening line.")
    goals: list[str] = Field(min_length=2, max_length=4)
    example_scenario: TaskScenario = Field(
        description="Annotated reference dialogue proving the role-play goals are achievable and supplying turns for audio lessons.",
    )

    @field_validator(
        "title", "emoji", "setting", "character_name", "character_role", "partner_instructions", "character_gender", "opening_question"
    )
    @classmethod
    def _normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("role play text fields must be non-empty")
        return value

    @model_validator(mode="after")
    def _check_opening_annotation(self):
        if self.annotated_text is not None:
            pair = resolve_task_material_text_fields(self.opening_question, self.annotated_text, context="role_play.opening_question")
            if pair.errors or not self.annotated_text.strip():
                raise ValueError("Role-play annotation must preserve the opening question text")
        return self

    @field_validator("goals")
    @classmethod
    def _normalize_goals(cls, value: list[str]) -> list[str]:
        goals = list(dict.fromkeys(goal.strip() for goal in value if goal.strip()))
        if len(goals) < 2:
            raise ValueError("role play requires at least two distinct goals")
        return goals


class RolePlayTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["role_play"]
    introduction: str | None = None
    modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    role_play: TaskRolePlay

    @field_validator("modalities")
    @classmethod
    def _modalities_must_be_unique(cls, value: list[IntegrativeLessonModality]) -> list[IntegrativeLessonModality]:
        if len(value) != len(set(value)):
            raise ValueError("modalities must not contain duplicates")
        return value


class ExpansionTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["expansion"]
    name: str
    title: InstructionalLessonTitle
    introduction: str | None = None
    concept_dose_override: ConceptDoseOverride | None = None
    concepts: list[TaskConceptDeclaration] = Field(default_factory=list)
    exercises: list[TaskExpansionExercise] = Field(default_factory=list)
    media: list[TaskMedia] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("expansion lesson name must be non-empty")
        return value

    @field_validator("concepts", mode="before")
    @classmethod
    def _normalize_concepts(cls, value: object) -> object:
        return _normalize_concept_declarations(value)


class ListeningSpeaker(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=100)
    voice_gender: Literal["male", "female"]


class ListeningCue(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=100)
    speaker: str = Field(min_length=1, max_length=100)
    text: str | None = None
    annotated_text: str | None = None
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_text(self) -> "ListeningCue":
        resolved = resolve_task_material_text_fields(self.text, self.annotated_text, context="listening cue")
        text = self.text if self.annotated_text is None else resolved.plain_text
        if (self.annotated_text is not None and resolved.errors) or not text or not any(c.isalnum() for c in text) or len(text) > 1000:
            raise ValueError("Listening cue requires matching text/annotations and 1-1000 characters of spoken text")
        return self


class QuestionResponseSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question_language: Literal["instruction", "target"] = Field(default="target", exclude_if=lambda v: v == "target")
    response_format: Literal["short_answer", "multiple_choice"] = Field(default="short_answer", exclude_if=lambda v: v == "short_answer")
    response_language: Literal["instruction", "target"] = Field(default="target", exclude_if=lambda v: v == "target")
    choices_language: Literal["instruction", "target"] = Field(default="target", exclude_if=lambda v: v == "target")

    def check_choices(self, choices: list[str], reference: str) -> None:
        if self.response_format == "multiple_choice":
            if not 2 <= len(choices) <= 6 or len(set(choices)) != len(choices):
                raise ValueError("Multiple choice requires 2-6 distinct choices")
            if any(not choice.strip() or len(choice) > 1000 for choice in choices):
                raise ValueError("Choices must contain 1-1000 characters")
            if reference not in choices:
                raise ValueError("The reference answer must exactly match one choice")
            if self.response_language != self.choices_language:
                raise ValueError("Response and choices must use the same language")
        elif choices:
            raise ValueError("Short answers cannot contain choices")


class ComprehensionQuestion(QuestionResponseSettings):
    question: str = Field(min_length=1, max_length=1000)
    reference_answer: str = Field(min_length=1, max_length=1000)
    choices: list[str] = Field(default_factory=list, max_length=6, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def validate_choices(self) -> "ComprehensionQuestion":
        self.check_choices(self.choices, self.reference_answer)
        return self


class ReadingText(BaseModel):
    """Exact displayed text with optional source annotations; preserve offsets."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    text: str | None = None
    annotated_text: str | None = None
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)

    def plain_text(self) -> str:
        return self.text if self.annotated_text is None else resolve_task_material_text_fields(self.text, self.annotated_text, context="reading").plain_text

    def validation_annotated_text(self) -> str | None:
        return self.annotated_text if self.annotated_text is not None else self.text if self.concept_occurrences else None

    @model_validator(mode="after")
    def validate_text(self) -> "ReadingText":
        resolved = resolve_task_material_text_fields(self.text, self.annotated_text, context="reading")
        plain = self.plain_text()
        if (self.annotated_text is not None and resolved.errors) or not plain or not plain.strip() or len(plain) > 12000:
            raise ValueError("Reading text requires matching annotations and 1-12000 characters")
        return self


class ReadingQuestion(QuestionResponseSettings):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=100)
    question_language: Literal["instruction", "target"]
    question: ReadingText
    reference_answer: ReadingText
    choices: list[ReadingText] = Field(default_factory=list, max_length=6, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def validate_languages(self) -> "ReadingQuestion":
        self.check_choices([choice.plain_text() for choice in self.choices], self.reference_answer.plain_text())
        for language, content in [(self.question_language, self.question), (self.response_language, self.reference_answer),
                                  *[(self.choices_language, choice) for choice in self.choices]]:
            if len(content.plain_text()) > 1000:
                raise ValueError("Reading questions and reference answers must be at most 1000 characters")
            if language == "instruction" and (content.annotated_text is not None or content.concept_occurrences):
                raise ValueError("Instruction-language Reading fields cannot carry target-language annotations")
        return self


class ReadingTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    type: Literal["reading"]
    name: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=255)
    introduction: str | None = None
    instructions: str = Field(min_length=1, max_length=2000)
    passage: ReadingText
    questions: list[ReadingQuestion] = Field(min_length=1, max_length=10)

    def annotated_fields(self) -> list[tuple[str, ReadingText]]:
        fields = [("passage", self.passage)]
        for question in self.questions:
            if question.question_language == "target":
                fields.append((f"question:{question.id}", question.question))
            if question.response_language == "target":
                fields.append((f"answer:{question.id}", question.reference_answer))
            if question.choices_language == "target":
                fields.extend((f"choice:{question.id}:{i}", choice) for i, choice in enumerate(question.choices))
        return fields

    def runtime_definition(self) -> dict[str, Any]:
        return {"instructions": self.instructions, "passage": self.passage.plain_text(), "questions": [
            {"id": q.id, "question": q.question.plain_text(), "question_language": q.question_language,
             "reference_answer": q.reference_answer.plain_text(),
             **q.model_dump(exclude={"id", "question", "question_language", "reference_answer", "choices"}),
             **({"choices": [choice.plain_text() for choice in q.choices]} if q.choices else {})} for q in self.questions]}

    @model_validator(mode="after")
    def validate_question_ids(self) -> "ReadingTaskLesson":
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Reading question IDs must be unique")
        return self


class WritingSupportBlock(BaseModel):
    """A displayed target-language source or scaffold, not an expected answer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=100)
    text: str | None = None
    annotated_text: str | None = None
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_text(self) -> "WritingSupportBlock":
        resolved = resolve_task_material_text_fields(self.text, self.annotated_text, context="writing support")
        text = self.text if self.annotated_text is None else resolved.plain_text
        if (self.annotated_text is not None and resolved.errors) or not text or not text.strip():
            raise ValueError("Writing support requires nonempty, matching text and annotations")
        return self


class WritingTaskLesson(BaseModel):
    """A named writing assignment using previously prepared language."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    type: Literal["writing"]
    name: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=255)
    introduction: str | None = None
    prompt: str = Field(min_length=1, max_length=4000,
        description="Instruction-language audience, purpose, facts and response scope. Put target-language source/scaffolds in support_blocks.")
    support_blocks: list[WritingSupportBlock] = Field(default_factory=list, max_length=10)
    estimated_minutes: int | None = Field(default=None, ge=1, le=240)

    def runtime_prompt(self) -> str:
        return "\n\n".join([self.prompt, *[
            block.text if block.annotated_text is None else resolve_task_material_text_fields(block.text, block.annotated_text, context="writing support").plain_text
            for block in self.support_blocks
        ]])

    @model_validator(mode="after")
    def validate_prompt(self) -> "WritingTaskLesson":
        if len({block.id for block in self.support_blocks}) != len(self.support_blocks):
            raise ValueError("Writing support block IDs must be unique")
        if len(self.runtime_prompt()) > 4000:
            raise ValueError("Complete Writing prompt including support must be at most 4000 characters")
        return self


class VideoTaskLesson(BaseModel):
    """A named, ordered YouTube lesson; questions and Concept targets are not required."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    type: Literal["video"]
    name: str = Field(min_length=1, max_length=100)
    url: str
    title: InstructionalLessonTitle
    introduction: str | None = None
    comprehension_questions: list[ComprehensionQuestion] = Field(default_factory=list, max_length=10)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if youtube_video_id(value) is None:
            raise ValueError("url must be a supported YouTube URL containing a valid 11-character video id")
        return value


class ListeningTaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    type: Literal["listening"]
    name: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=255)
    introduction: str | None = None
    speakers: list[ListeningSpeaker] = Field(min_length=1, max_length=2)
    cues: list[ListeningCue] = Field(min_length=1, max_length=20)
    comprehension_questions: list[ComprehensionQuestion] = Field(
        default_factory=list, max_length=10,
        description="Use accessible L2 questions and reference answers by default. Questions use question_language; "
        "reference answers share response_language with learner responses. "
        "Each item asks exactly one independently answerable question.",
    )

    @model_validator(mode="after")
    def validate_script(self) -> "ListeningTaskLesson":
        speakers = [speaker.id for speaker in self.speakers]
        cues = [cue.id for cue in self.cues]
        if len(set(speakers)) != len(speakers) or len(set(cues)) != len(cues):
            raise ValueError("Listening speaker and cue IDs must be unique")
        if {cue.speaker for cue in self.cues} != set(speakers):
            raise ValueError("Every cue must reference a declared speaker and every speaker must speak")
        if sum(len(cue.text if cue.annotated_text is None else resolve_task_material_text_fields(cue.text, cue.annotated_text, context="listening cue").plain_text) for cue in self.cues) > 6000:
            raise ValueError("Listening script must be at most 6000 characters")
        return self


TaskLesson = Annotated[
    CoreTaskLesson | PerformTaskLesson | RolePlayTaskLesson | ExpansionTaskLesson | ListeningTaskLesson | VideoTaskLesson | WritingTaskLesson | ReadingTaskLesson,
    Field(discriminator="type"),
]


class TaskDocument(BaseModel):
    """Canonical authoring document for a single task file."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    task: str
    concept_dose_override: ConceptDoseOverride | None = None
    outcome: str = ""
    level_outcome_refs: list[str] = Field(default_factory=list)
    register_: TaskRegister = Field(default="neutral", alias="register", serialization_alias="register")
    media: list[TaskMedia] = Field(default_factory=list)
    lessons: list[TaskLesson] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_lesson_shape(self) -> "TaskDocument":
        core_indexes = [index for index, lesson in enumerate(self.lessons) if lesson.type == "core"]
        practice_indexes = [index for index, lesson in enumerate(self.lessons) if lesson.type in {"perform", "role_play"}]
        if len(core_indexes) > 1:
            raise ValueError("task may contain at most one core lesson")
        if len(practice_indexes) > 1:
            raise ValueError("task may contain at most one Perform or Role Play lesson")
        if core_indexes and core_indexes[0] != 0:
            raise ValueError("core lesson must be first")
        if practice_indexes and (not core_indexes or any(
            lesson.type not in {"listening", "video", "writing", "reading"} for lesson in self.lessons[core_indexes[0] + 1:practice_indexes[0]]
        )):
            raise ValueError("Only listening, video, writing or reading lessons may appear between Core and Perform or Role Play")
        listening_names = [lesson.name for lesson in self.lessons if lesson.type == "listening"]
        if len(set(listening_names)) != len(listening_names):
            raise ValueError("Listening lesson names must be unique within a task")
        video_names = [lesson.name for lesson in self.lessons if lesson.type == "video"]
        if len(set(video_names)) != len(video_names):
            raise ValueError("Video lesson names must be unique within a task")
        writing_names = [lesson.name for lesson in self.lessons if lesson.type == "writing"]
        if len(set(writing_names)) != len(writing_names):
            raise ValueError("Writing lesson names must be unique within a task")
        reading_names = [lesson.name for lesson in self.lessons if lesson.type == "reading"]
        if len(set(reading_names)) != len(reading_names):
            raise ValueError("Reading lesson names must be unique within a task")
        expansion_practice_indexes = [i for i, lesson in enumerate(self.lessons) if lesson.type in {"perform", "role_play", "writing", "reading"}]
        expansion_names: set[str] = set()
        for index, lesson in enumerate(self.lessons):
            if lesson.type != "expansion":
                continue
            if not expansion_practice_indexes or index <= expansion_practice_indexes[0]:
                raise ValueError("expansion lessons must appear after a Perform, Role Play, Writing or Reading lesson")
            if lesson.name in expansion_names:
                raise ValueError(f"duplicate expansion lesson name: {lesson.name}")
            expansion_names.add(lesson.name)
        return self

    @model_validator(mode="after")
    def _media_ids_must_be_unique(self) -> "TaskDocument":
        seen: dict[str, int] = {}
        for index, item in enumerate(self.media, start=1):
            video_id = youtube_video_id(item.url)
            if video_id in seen:
                raise ValueError(f"media[{index}] duplicates YouTube video id {video_id!r} from media[{seen[video_id]}]")
            seen[video_id] = index
        return self

    @field_validator("task")
    @classmethod
    def _task_must_be_non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("task id must be non-empty")
        return value

    @field_validator("level_outcome_refs")
    @classmethod
    def _normalize_level_outcome_refs(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value]
        if any(not item for item in normalized):
            raise ValueError("level_outcome_refs entries must be non-empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("level_outcome_refs must not contain duplicates")
        return normalized

    @field_validator("register_", mode="before")
    @classmethod
    def _normalize_register(cls, value: object) -> object:
        if value is None:
            return "neutral"
        if not isinstance(value, str):
            return value
        return value.strip().lower() or "neutral"

    @property
    def core_lesson(self) -> CoreTaskLesson | None:
        return next((lesson for lesson in self.lessons if lesson.type == "core"), None)

    @property
    def practice_lesson(self) -> PerformTaskLesson | RolePlayTaskLesson | None:
        return next((lesson for lesson in self.lessons if lesson.type in {"perform", "role_play"}), None)

    @property
    def expansion_lessons(self) -> list[ExpansionTaskLesson]:
        return [lesson for lesson in self.lessons if lesson.type == "expansion"]

    @property
    def concepts(self) -> list[TaskConceptDeclaration]:
        return [concept for lesson in self.lessons if lesson.type in {"core", "expansion"} for concept in lesson.concepts]

    @property
    def exercises(self) -> list[TaskExercise]:
        return [exercise for lesson in self.lessons if lesson.type in {"core", "expansion"} for exercise in lesson.exercises]

    @property
    def scenarios(self) -> list[TaskScenario]:
        practice = self.practice_lesson
        if practice is None or practice.type == "role_play":
            return []
        return [practice.scenario]

    @property
    def role_plays(self) -> list[TaskRolePlay]:
        practice = self.practice_lesson
        if practice is None or practice.type == "perform":
            return []
        return [practice.role_play]


@dataclass(frozen=True)
class TaskSource:
    task_id: str
    index: int
    path: Path
    document: TaskDocument


@dataclass(frozen=True)
class TaskSummary:
    task_id: str
    index: int
    outcome: str
    register: TaskRegister
    concept_refs: tuple[str, ...]
    concept_skill_names: tuple[str, ...]
    lesson_concept_skill_names: tuple[tuple[str, ...], ...]
    source_path: Path

    def reachability_record(self) -> dict[str, object]:
        return {
            "id": self.task_id,
            "concept_skill_names": list(self.concept_skill_names),
            "lesson_concept_skill_names": [list(names) for names in self.lesson_concept_skill_names],
        }


@dataclass(frozen=True)
class LevelTasks:
    level_dir: Path
    order_path: Path
    order: TaskOrderFile
    tasks: tuple[TaskSource, ...]

    @property
    def task_ids(self) -> list[str]:
        return list(self.order.tasks)

    @property
    def by_id(self) -> dict[str, TaskSource]:
        return {source.task_id: source for source in self.tasks}

    def summaries(self) -> list[TaskSummary]:
        return [summarize_task(source) for source in self.tasks]


def task_document_payload(document: TaskDocument) -> dict[str, Any]:
    """Return the canonical YAML payload for a task file.

    Pydantic's generic dump is useful for APIs, but it is noisy for authoring:
    it expands every concept ref into ``{ref: ...}`` and emits empty material
    fields. Keep the on-disk form compact and stable.
    """

    payload: dict[str, Any] = {"task": document.task}
    if document.concept_dose_override is not None:
        payload["concept_dose_override"] = document.concept_dose_override.model_dump()
    if document.outcome:
        payload["outcome"] = document.outcome
    if document.level_outcome_refs:
        payload["level_outcome_refs"] = list(document.level_outcome_refs)
    if document.register_ != "neutral":
        payload["register"] = document.register_
    if document.media:
        payload["media"] = [item.model_dump(exclude_none=True) for item in document.media]
    payload["lessons"] = [_lesson_payload(lesson) for lesson in document.lessons]
    return payload


def _script_turn_payload(turn: TaskScriptTurn) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": turn.role}
    for key in ("text", "annotated_text", "expect", "expect_annotated_text"):
        value = getattr(turn, key)
        if value is not None:
            payload[key] = value
    if turn.concept_occurrences:
        payload["concept_occurrences"] = [item.model_dump(mode="json") for item in turn.concept_occurrences]
    return payload


def preserve_lesson_overrides(document: TaskDocument, lessons: list[dict[str, Any]]) -> None:
    """Keep separately authored bounds when material-edit inputs omit them."""
    existing = {
        (lesson.type, getattr(lesson, "name", "")): lesson.concept_dose_override
        for lesson in document.lessons if isinstance(lesson, (CoreTaskLesson, ExpansionTaskLesson))
    }
    for lesson in lessons:
        override = existing.get((lesson.get("type"), lesson.get("name", "")))
        if override is not None and "concept_dose_override" not in lesson:
            lesson["concept_dose_override"] = override.model_dump()


def preserve_exercise_occurrences(document: TaskDocument, lessons: list[dict[str, Any]]) -> None:
    """Keep membership when older authoring inputs omit it; [] clears explicitly."""
    existing = {exercise.id: exercise.concept_occurrences for exercise in document.exercises if exercise.id and exercise.concept_occurrences}
    analyses = {exercise.id: exercise.analysis for exercise in document.exercises if exercise.id and exercise.analysis}
    for lesson in lessons:
        for exercise in lesson.get("exercises", []):
            previous = analyses.get(exercise.get("id"))
            if previous and "analysis" not in exercise and exercise.get("text") == previous.text:
                exercise['analysis']=previous.model_dump(mode='json')
            if "concept_occurrences" not in exercise and exercise.get("id") in existing:
                exercise["concept_occurrences"] = [item.model_dump(mode="json") for item in existing[exercise["id"]]]

    for previous in document.lessons:
        if previous.type == "reading":
            replacement = next((item for item in lessons if item.get("type") == "reading" and item.get("name") == previous.name), None)
            fields = {"passage": (replacement or {}).get("passage")}
            for question in (replacement or {}).get("questions", []):
                fields[f"question:{question['id']}"] = question.get("question")
                fields[f"answer:{question['id']}"] = question.get("reference_answer")
            for key, old in previous.annotated_fields():
                if not old.concept_occurrences:
                    continue
                block = fields.get(key)
                if block is None:
                    raise ValueError("Clear Reading occurrences explicitly before removing their field")
                if "concept_occurrences" in block:
                    continue
                if ReadingText.model_validate(block).plain_text() != old.plain_text():
                    raise ValueError("Clear or replace Reading occurrences explicitly before changing their text")
                block["concept_occurrences"] = [item.model_dump(mode="json") for item in old.concept_occurrences]
        if previous.type == "writing":
            replacement = next((lesson for lesson in lessons if lesson.get("type") == "writing" and lesson.get("name") == previous.name), None)
            for old_block in previous.support_blocks:
                if not old_block.concept_occurrences:
                    continue
                block = next((item for item in (replacement or {}).get("support_blocks", []) if item.get("id") == old_block.id), None)
                if block is None:
                    raise ValueError("Clear Writing occurrences explicitly before removing their support block")
                if "concept_occurrences" in block:
                    continue
                old_text = old_block.text if old_block.annotated_text is None else resolve_task_material_text_fields(old_block.text, old_block.annotated_text, context="existing Writing support").plain_text
                new_text = block.get("text") if block.get("annotated_text") is None else resolve_task_material_text_fields(block.get("text"), block.get("annotated_text"), context="replacement Writing support").plain_text
                if new_text != old_text:
                    raise ValueError("Clear or replace Writing occurrences explicitly before changing their support block")
                block["concept_occurrences"] = [item.model_dump(mode="json") for item in old_block.concept_occurrences]
        if previous.type != "listening":
            continue
        replacement = next((lesson for lesson in lessons if lesson.get("type") == "listening" and lesson.get("name") == previous.name), None)
        for old_cue in previous.cues:
            if not old_cue.concept_occurrences:
                continue
            cue = next((cue for cue in (replacement or {}).get("cues", []) if cue.get("id") == old_cue.id), None)
            if cue is None:
                raise ValueError("Clear Listening occurrences explicitly before removing their cue")
            if "concept_occurrences" in cue:
                continue
            old_text = resolve_task_material_text_fields(old_cue.text, old_cue.annotated_text, context="existing Listening cue").plain_text
            new_text = resolve_task_material_text_fields(cue.get("text"), cue.get("annotated_text"), context="replacement Listening cue").plain_text
            if cue.get("speaker") != old_cue.speaker or new_text != old_text:
                raise ValueError("Clear or replace Listening occurrences explicitly before changing their cue")
            cue["concept_occurrences"] = [item.model_dump(mode="json") for item in old_cue.concept_occurrences]

    # Old full-lesson clients cannot send this metadata. Keep it only for an
    # unchanged scenario/turn; require explicit clearing before changing text.
    previous_performs = [lesson for lesson in document.lessons if lesson.type == "perform"]
    for lesson in lessons:
        if lesson.get("type") != "perform" or len(previous_performs) != 1:
            continue
        previous = previous_performs[0].scenario
        scenario = lesson.get("scenario") or {}
        old_turns = previous.turns
        new_turns = scenario.get("turns") or []
        for index, old_turn in enumerate(old_turns):
            if not old_turn.concept_occurrences:
                continue
            if index >= len(new_turns):
                raise ValueError("Clear Perform occurrences explicitly before removing their turn")
            turn = new_turns[index]
            if "concept_occurrences" in turn:
                continue
            field = "expect" if old_turn.role.strip().lower() == "learner" else "text"
            annotation_field = "expect_annotated_text" if field == "expect" else "annotated_text"
            old_text = resolve_task_material_text_fields(text_value=getattr(old_turn, field), annotated_text_value=getattr(old_turn, annotation_field), context="existing Perform turn").plain_text
            new_text = resolve_task_material_text_fields(text_value=turn.get(field), annotated_text_value=turn.get(annotation_field), context="replacement Perform turn").plain_text
            if turn.get("role") != old_turn.role or new_text != old_text:
                raise ValueError("Clear or replace Perform occurrences explicitly before changing their turn")
            turn["concept_occurrences"] = [item.model_dump(mode="json") for item in old_turn.concept_occurrences]


def _exercise_payload(exercise: TaskExercise) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": exercise.type}
    for key in ("presentation_concepts", "setting", "id", "explanation", "text", "annotated_text"):
        value = getattr(exercise, key, None)
        if value is not None:
            payload[key] = value
    if exercise.concept_occurrences:
        payload["concept_occurrences"] = [occurrence.model_dump(mode="json") for occurrence in exercise.concept_occurrences]
    if exercise.analysis is not None:
        payload['analysis']=exercise.analysis.model_dump(mode='json')
    turns = getattr(exercise, "turns", None)
    if turns:
        payload["turns"] = [_script_turn_payload(turn) for turn in turns]
    return payload


def _scenario_payload(scenario: TaskScenario) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if scenario.id:
        payload["id"] = scenario.id
    if scenario.title:
        payload["title"] = scenario.title
    if scenario.setting:
        payload["setting"] = scenario.setting
    if scenario.turns:
        payload["turns"] = [_script_turn_payload(turn) for turn in scenario.turns]
    return payload


def _lesson_payload(lesson: TaskLesson) -> dict[str, Any]:
    if lesson.type in {"listening", "video", "writing", "reading"}:
        payload = lesson.model_dump(exclude_none=True)
        for cue in payload.get("cues", []):
            if not cue.get("concept_occurrences"):
                cue.pop("concept_occurrences", None)
        return payload
    if lesson.type == "perform":
        payload: dict[str, Any] = {"type": "perform"}
        if lesson.introduction:
            payload["introduction"] = lesson.introduction
        if lesson.modalities:
            payload["modalities"] = list(lesson.modalities)
        payload["scenario"] = _scenario_payload(lesson.scenario)
        return payload

    if lesson.type == "role_play":
        payload = {"type": "role_play"}
        if lesson.introduction:
            payload["introduction"] = lesson.introduction
        if lesson.modalities:
            payload["modalities"] = list(lesson.modalities)
        payload["role_play"] = lesson.role_play.model_dump(exclude_none=True, by_alias=True)
        return payload

    payload: dict[str, Any] = {"type": lesson.type}
    if lesson.concept_dose_override is not None:
        payload["concept_dose_override"] = lesson.concept_dose_override.model_dump()
    if lesson.title is not None:
        payload["title"] = lesson.title
    if lesson.introduction:
        payload["introduction"] = lesson.introduction
    if lesson.type == "expansion":
        payload["name"] = lesson.name
    if lesson.concepts:
        payload["concepts"] = [
            concept.model_dump(exclude_none=True) if concept.extends else concept.ref for concept in lesson.concepts
        ]
    if lesson.exercises:
        payload["exercises"] = [_exercise_payload(exercise) for exercise in lesson.exercises]
    if lesson.type == "expansion" and lesson.media:
        payload["media"] = [item.model_dump(exclude_none=True) for item in lesson.media]
    return payload


def tasks_dir(level_dir: Path) -> Path:
    return level_dir / "tasks"


def task_slug(task_id: str) -> str:
    tail = task_id.strip().split(".")[-1].strip()
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", tail.lower()).strip("-")
    return slug or "task"


def task_file_path(level_dir: Path, task_id: str) -> Path:
    return tasks_dir(level_dir) / f"{task_slug(task_id)}.yaml"


def load_task_order(level_dir: Path, *, required: bool = False) -> TaskOrderFile:
    path = level_dir / "tasks.yaml"
    if not path.is_file():
        if required:
            raise ValueError(f"No tasks.yaml found in {level_dir}")
        return TaskOrderFile()
    raw_document = load_yaml(path) or {}
    return TaskOrderFile.model_validate(raw_document)


def load_task_file(path: Path) -> TaskDocument:
    raw_document = load_yaml(path) or {}
    from .course_project import infer_target_from_path
    from .target_authoring import course_concept_reference_resolver, load_course_inventory, resolve_task_authoring_payload

    try:
        target = infer_target_from_path(path)
    except ValueError:
        target = None
    if target is not None:
        inventory_path = target.track_root / "concepts.yaml"

        from .inventory_storage import inventory_paths

        def load_resolver():
            paths = inventory_paths(target.track_root)
            if not paths:
                return None
            modified = hash(tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths))
            cached = _TARGET_REFERENCE_CACHE.get(inventory_path)
            if cached is None or cached[0] != modified:
                cached = (modified, course_concept_reference_resolver(load_course_inventory(inventory_path)))
                _TARGET_REFERENCE_CACHE[inventory_path] = cached
            return cached[1]

        resolver = build_read("inventory_reference_resolver", inventory_path, load_resolver)
        if resolver is not None:
            raw_document = resolve_task_authoring_payload(raw_document, resolver)
    return TaskDocument.model_validate(raw_document)


def iter_task_file_paths(level_dir: Path) -> list[Path]:
    directory = tasks_dir(level_dir)
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.yaml") if path.is_file())


def load_task_file_index(level_dir: Path) -> dict[str, tuple[Path, TaskDocument]]:
    index: dict[str, tuple[Path, TaskDocument]] = {}
    for path in iter_task_file_paths(level_dir):
        document = load_task_file(path)
        if document.task in index:
            raise ValueError(f"Duplicate task id {document.task!r} in {path} and {index[document.task][0]}")
        index[document.task] = (path, document)
    return index


def load_level_tasks(level_dir: Path, *, required: bool = False) -> LevelTasks:
    order = load_task_order(level_dir, required=required)
    file_index = load_task_file_index(level_dir)
    sources: list[TaskSource] = []
    for index, task_id in enumerate(order.tasks, start=1):
        if task_id not in file_index:
            raise ValueError(f"{level_dir / 'tasks.yaml'}: task {task_id!r} is missing {task_file_path(level_dir, task_id)}")
        path, document = file_index[task_id]
        sources.append(TaskSource(task_id=task_id, index=index, path=path, document=document))
    return LevelTasks(
        level_dir=level_dir,
        order_path=level_dir / "tasks.yaml",
        order=order,
        tasks=tuple(sources),
    )


def concept_refs_for_task(document: TaskDocument) -> list[str]:
    return [concept.ref for concept in document.concepts]


def concept_skill_names_for_task(document: TaskDocument) -> list[str]:
    names = [skill for concept in document.concepts if (skill := skill_identity_for_ref(concept.ref)) is not None]
    return list(dict.fromkeys(names))


def summarize_task(source: TaskSource) -> TaskSummary:
    concept_refs = tuple(concept_refs_for_task(source.document))
    return TaskSummary(
        task_id=source.task_id,
        index=source.index,
        outcome=source.document.outcome,
        register=source.document.register_,
        concept_refs=concept_refs,
        concept_skill_names=tuple(concept_skill_names_for_task(source.document)),
        lesson_concept_skill_names=tuple(
            tuple(dict.fromkeys(skill for concept in lesson.concepts if (skill := skill_identity_for_ref(concept.ref)) is not None))
            for lesson in source.document.lessons
            if lesson.type in {"core", "expansion"}
        ),
        source_path=source.path,
    )
