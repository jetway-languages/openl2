"""One authored-material review representation for the viewer and MCP.

This is not an exercise generator: prompts, modalities and answer acceptance
that the source does not define remain unspecified.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .task_files import QuestionResponseSettings, TaskExercise, TaskLesson, TaskScriptTurn
from .task_material_text import parse_annotated_text, render_nodes

REVIEW_BOUNDARY = (
    "Authored material in source order, not a scheduled learner session. "
    "Jetway controls practice instructions, modality, answer visibility and acceptance. "
    "Reviewer-only fields are not learner prompts. Missing instructions are not generated."
)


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


def _turn_fields(turns: list[TaskScriptTurn], prefix: str = "") -> list[PreviewField]:
    fields: list[PreviewField] = []
    for index, turn in enumerate(turns):
        path = f"{prefix}turns.{index}"
        learner = turn.role.casefold() == "learner" or turn.expect is not None or turn.expect_annotated_text is not None
        if learner:
            fields.append(PreviewField(
                label="Expected answer", audience="reviewer",
                text=_plain(turn.expect if turn.expect is not None else turn.text,
                            turn.expect_annotated_text or turn.annotated_text),
                source_path=f"{path}.expect",
            ))
        else:
            fields.append(PreviewField(
                label="Partner" if turn.role.casefold() == "partner" else f"Partner ({turn.role})",
                text=_plain(turn.text, turn.annotated_text), source_path=f"{path}.text",
            ))
    return fields


def preview_exercise(exercise: TaskExercise) -> ExercisePreview:
    fields = [PreviewField(label="Example", text=_plain(exercise.text, exercise.annotated_text), source_path="text")]
    if exercise.type == "presentation":
        fields.append(PreviewField(
            label="Explanation", text=exercise.explanation or "Not authored.", format="inline_code",
            source="authored" if exercise.explanation else "unavailable", source_path="explanation",
        ))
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
        fields.extend(_turn_fields(lesson.scenario.turns, "scenario."))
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
