from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from openl2.courses.cli import app
from openl2.courses.exports.compiler import compile_task_export_by_id
from openl2.plugins.book import (
    GeneratedUnitContent,
    TaskBookContext,
    TemplateBookGenerator,
    build_level_book,
    build_task_book_unit,
    extract_task_book_context,
    render_level_book_text,
    render_task_book_text,
)
from openl2.plugins.book.models import (
    GeneratedClozeHint,
    GeneratedConceptNote,
    GeneratedDialogueTurn,
    GeneratedUsefulFrame,
)
from openl2.plugins.registry import list_plugins


runner = CliRunner()


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _make_sample_course(tmp_path: Path) -> Path:
    level_dir = tmp_path / "courses" / "cefr" / "en" / "a2"
    _write_yaml(
        level_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Health
  kind: lexical
  concepts:
  - {id: pharmacist, text: pharmacist, sense: pharmacy professional, pos: noun}
  - {id: urgent, text: urgent, sense: needing immediate action, pos: adjective}
- name: Polite
  kind: communicative_expression
  concepts:
  - {id: could-you, text: could you, sense: polite request}
""",
    )
    _write_yaml(
        level_dir / "tasks.yaml",
        """tasks:
  - cefr.a2.en.ask-pharmacist
""",
    )
    _write_yaml(
        level_dir / "tasks" / "ask-pharmacist.yaml",
        """task: cefr.a2.en.ask-pharmacist
outcome: ask a pharmacist for urgent help
lessons:
- type: core
  title: I need a pharmacist.
  concepts:
  - pharmacist
  - urgent
  exercises:
  - type: presentation
    id: P-PHARM
    presentation_concepts:
    - pharmacist
    text: I need a pharmacist.
    annotated_text: 'I need a [pharmacist](concept:pharmacist).'
    explanation: Use pharmacist for the trained person at the pharmacy.
  - type: presentation
    id: P-URGENT
    presentation_concepts:
    - urgent
    text: The problem is urgent.
    annotated_text: 'The problem is [urgent](concept:urgent).'
    explanation: Use urgent when something cannot wait.
  - type: utterance
    id: U-CALL
    text: Could you call the pharmacist?
    annotated_text: '[Could you](concept:could-you) call the [pharmacist](concept:pharmacist)?'
- type: role_play
  modalities:
  - listening_speaking
  role_play:
    title: At the pharmacy
    setting: You need to speak to a doctor today.
    character_name: Alex
    character_role: pharmacist
    partner_instructions: Private secret prompt for the partner only.
    opening_question: Hello. How can I help?
    goals:
    - Ask the pharmacist for help.
    - Confirm the next step.
    example_scenario:
      turns:
      - role: interlocutor
        text: Hello. How can I help?
      - role: learner
        expect: I need a pharmacist. The problem is urgent.
        achieved_goals:
        - Ask the pharmacist for help.
      - role: interlocutor
        text: You can use the phone here now.
      - role: learner
        expect: Thank you, I will call now.
        achieved_goals:
        - Confirm the next step.
""",
    )
    return level_dir


class _CountingStubGenerator:
    model_name = "stub-model"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, context: TaskBookContext) -> GeneratedUnitContent:
        self.calls += 1
        return GeneratedUnitContent(
            unit_title="Pedir ayuda en la farmacia",
            goal_l1="Pedir ayuda urgente a un farmacéutico.",
            context_lead="En una farmacia, usa frases cortas para pedir ayuda.",
            concept_notes=[
                GeneratedConceptNote(
                    concept_ref=c.ref,
                    headword=c.display,
                    part_of_speech="n." if c.pos == "noun" else "adj.",
                    gloss=f"Significado en {context.l1}: {c.display}.",
                    watch_out=None,
                )
                for c in context.new_concepts
            ],
            useful_frames=[
                GeneratedUsefulFrame(pattern="I need a [person].", example="I need a pharmacist."),
                GeneratedUsefulFrame(pattern="Could you [verb] ...?", example="Could you call the pharmacist?"),
            ],
            cloze_hints=[
                GeneratedClozeHint(
                    exercise_id=ex.exercise_id,
                    hint=f"pista:{ex.target_concept_display}",
                    translation=f"Traducción ({context.l1}): {ex.full_text}",
                )
                for ex in context.cloze_exercises
            ],
            dialogue_note="El cliente indica que el problema es urgente.",
            role_play_setting_l1="Necesitas hablar con un médico hoy.",
            role_play_goals_l1=["Pedir ayuda al farmacéutico.", "Confirmar el siguiente paso."],
            practice_writing_prompt="Escribe un diálogo corto con Alex.",
            practice_speaking_prompt="Practica el diálogo con otra persona.",
            sample_practice_dialogue=[
                GeneratedDialogueTurn(speaker="Alex", text="Hello. How can I help?"),
                GeneratedDialogueTurn(speaker="You", text="I need a pharmacist. The problem is urgent."),
            ],
        )


def test_book_plugin_is_registered() -> None:
    names = {p.name for p in list_plugins()}
    assert "book" in names


def test_extract_task_book_context_builds_cloze_for_all_exercises(tmp_path: Path) -> None:
    level_dir = _make_sample_course(tmp_path)
    compiled_level, compiled_task = compile_task_export_by_id(level_dir, "cefr.a2.en.ask-pharmacist")
    ctx = extract_task_book_context(compiled_level, compiled_task, l1="es")

    assert ctx.unit_number == 1
    assert ctx.l1 == "es"
    assert [c.display for c in ctx.new_concepts] == ["pharmacist", "urgent"]
    assert "could you" in ctx.recycled_concepts
    assert len(ctx.cloze_exercises) == 3
    assert ctx.cloze_exercises[0].cloze_prompt == "I need a _____."
    assert ctx.cloze_exercises[0].answer == "pharmacist"
    assert ctx.cloze_exercises[1].cloze_prompt == "The problem is _____."
    assert ctx.cloze_exercises[1].answer == "urgent"
    assert ctx.cloze_exercises[2].cloze_prompt == "Could you call the _____?"
    assert ctx.cloze_exercises[2].answer == "pharmacist"


def test_template_mode_renders_all_cloze_exercises_without_llm(tmp_path: Path) -> None:
    level_dir = _make_sample_course(tmp_path)
    unit = build_task_book_unit(level_dir, "cefr.a2.en.ask-pharmacist", l1="en", no_llm=True)

    assert unit.model == TemplateBookGenerator.model_name
    assert unit.cached is False

    md = render_task_book_text(unit, output_format="markdown")
    assert "# Unit 1: I need a pharmacist." in md
    assert "Private secret prompt" not in md
    assert "I need a _____ *(pharmacy professional)*." in md
    assert "The problem is _____ *(needing immediate action)*." in md
    assert "Could you call the _____ *(pharmacy professional)*?" in md
    assert "## 3. Model Dialogue" in md
    assert "## Answer Key" in md

    html = render_task_book_text(unit, output_format="html")
    assert "<!DOCTYPE html>" in html
    assert "Private secret prompt" not in html
    assert "cloze-hint" in html


def test_generator_caching_and_l1_localization(tmp_path: Path) -> None:
    level_dir = _make_sample_course(tmp_path)
    cache_dir = tmp_path / "cache"
    stub = _CountingStubGenerator()

    first = build_task_book_unit(level_dir, "cefr.a2.en.ask-pharmacist", l1="es", generator=stub, cache_dir=cache_dir)
    second = build_task_book_unit(level_dir, "cefr.a2.en.ask-pharmacist", l1="es", generator=stub, cache_dir=cache_dir)

    assert stub.calls == 1
    assert first.cached is False
    assert second.cached is True

    md = render_task_book_text(first, output_format="markdown")
    assert "# Unidad 1: Pedir ayuda en la farmacia" in md
    assert "pista:pharmacist" in md
    assert "Necesitas hablar con un médico hoy." in md
    assert "Traducción (es): I need a pharmacist." in md


def test_cli_book_render_task_with_l1_flag(tmp_path: Path) -> None:
    level_dir = _make_sample_course(tmp_path)
    out_md = tmp_path / "unit.md"
    result = runner.invoke(
        app,
        [
            "book",
            "render-task",
            str(level_dir),
            "cefr.a2.en.ask-pharmacist",
            "--no-llm",
            "--l1",
            "fr",
            "--out",
            str(out_md),
        ],
    )
    assert result.exit_code == 0, result.output
    text = out_md.read_text(encoding="utf-8")
    assert "# Unité 1:" in text
    assert "## 2. Exercices : Textes à trous" in text
    assert "## Corrigé" in text

    book = build_level_book(level_dir, l1="en", no_llm=True, limit=1)
    book_html = render_level_book_text(book, output_format="html")
    assert "Course Book" in book_html
    assert "Unit 1:" in book_html
