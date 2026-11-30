from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from openl2.courses.exports.compiler import compile_task_export_by_id
from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.plugins.anki.export import (
    AnkiConceptEnrichment,
    anki_note_type_template_text,
    anki_notes_tsv_text,
    anki_preview_tsv_text,
    export_task_anki,
)
from openl2.courses.cli import app
from openl2.plugins.anki import export_task_anki as plugin_export_task_anki
from openl2.plugins.registry import list_plugins


runner = CliRunner()


def write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_anki_course(tmp_path: Path) -> Path:
    level_dir = tmp_path / "courses" / "cefr" / "en" / "a1"
    write_yaml(
        level_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Ordering
  kind: communicative_expression
  concepts:
  - {id: order-tea, text: order tea, sense: request tea}
  - {id: finished, text: finished, sense: say that you do not want anything more}
- name: Drinks
  kind: lexical
  concepts:
  - {id: tea, text: tea, sense: a hot drink made by infusing leaves, pos: noun}
  - {id: water, text: water, sense: the clear liquid people drink, pos: noun}
- name: Greetings
  kind: communicative_expression
  concepts:
  - {id: hello, text: hello, sense: greet someone}
  - {id: hi, text: hi, sense: greet someone informally}
  - {id: server-name, text: server name, sense: ask a server their name}
""",
    )
    write_yaml(
        level_dir / "tasks.yaml",
        """tasks:
  - cefr.a1.en.order-tea
""",
    )
    write_yaml(
        level_dir / "tasks" / "order-tea.yaml",
        """task: cefr.a1.en.order-tea
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - finished
  - tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
    explanation: Use this to ask for tea.
  - type: utterance
    text: tea
    annotated_text: '[tea](concept:tea)'
  - type: utterance
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
  - type: utterance
    text: That's all.
    annotated_text: '[That''s all](concept:finished).'
- type: perform
  scenario:
    title: Order tea
    setting: You are at a cafe.
    turns:
    - role: server
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hi.
      expect_annotated_text: '[Hi](concept:hi).'
    - role: server
      text: What would you like?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
    - role: server
      text: Anything else?
    - role: learner
      expect_annotated_text: '[That''s all](concept:finished).'

""",
    )
    return level_dir


def refs_for(level_dir: Path) -> dict[str, str]:
    inventory = resolve_level_context(level_dir).target_inventory
    resolver = CourseConceptReferenceResolver(inventory)
    return {name: resolver.resolve(name) for name in ("order-tea", "finished", "tea", "hi")}


def test_export_task_anki_notes_are_concept_centered_and_roleplay_aware(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    refs = refs_for(level_dir)

    export = export_task_anki(level_dir, "cefr.a1.en.order-tea")
    notes = list(export.notes)

    assert {note.concept_ref for note in notes} == {refs["order-tea"], refs["finished"], refs["tea"]}
    assert not any(note.concept_ref == refs["hi"] for note in notes)

    prompts = [note.recognition_prompt for note in notes]
    assert len(prompts) == len(set(prompts))
    assert not any(prompt == "I would like tea." for prompt in prompts)

    order_note = next(note for note in notes if note.concept_ref == refs["order-tea"])
    assert order_note.focused_example == "[I would like tea]."
    assert order_note.native_meaning == "Use this to ask for tea."
    assert order_note.production_prompt == ""
    assert order_note.roleplay_prompt == "You are at a cafe. | What would you like?"
    assert order_note.roleplay_answer == "I would like tea. | Response: Anything else?"

    finished_note = next(note for note in notes if note.concept_ref == refs["finished"])
    assert finished_note.cloze_prompt == "____."
    assert finished_note.production_prompt == ""
    assert finished_note.roleplay_prompt == "You are at a cafe. | Anything else?"

    tea_note = next(note for note in notes if note.concept_ref == refs["tea"])
    assert tea_note.native_meaning == "tea"
    assert tea_note.cloze_prompt == "____"
    assert tea_note.usage_note == "Use it in a natural learner phrase, such as: tea"

    assert {card.card_type for card in export.preview_cards} == {"recognition", "cloze", "roleplay"}


def test_compiled_task_collects_concept_sources_once_for_plugins(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    refs = refs_for(level_dir)

    compiled_level, compiled_task = compile_task_export_by_id(level_dir, "cefr.a1.en.order-tea")

    assert compiled_level.language == "en"
    assert compiled_task.concept_refs == (refs["order-tea"], refs["finished"], refs["tea"])
    order_concept = compiled_task.concept_by_ref[refs["order-tea"]]
    assert order_concept.kind == "communicative_expression"
    assert order_concept.skill_type == ""
    assert [source.source_kind for source in order_concept.sources] == [
        "presentation",
        "utterance",
        "scenario",
    ]
    assert order_concept.sources[0].surface == "I would like tea"


def test_anki_plugin_is_discoverable_and_exports_from_plugin_package(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    refs = refs_for(level_dir)

    plugins = {plugin.name: plugin for plugin in list_plugins()}
    export = plugin_export_task_anki(level_dir, "cefr.a1.en.order-tea")

    assert {"anki", "jetway"}.issubset(plugins)
    assert plugins["anki"].package == "openl2.plugins.anki"
    assert export.notes[0].concept_ref == refs["order-tea"]


def test_plugins_list_cli_shows_builtin_targets() -> None:
    result = runner.invoke(app, ["plugins", "list"])

    assert result.exit_code == 0
    assert "anki\topenl2.plugins.anki" in result.output
    assert "jetway\topenl2.plugins.jetway" in result.output


def test_anki_notes_tsv_text_uses_note_type_headers_and_stable_ids(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    refs = refs_for(level_dir)
    export = export_task_anki(level_dir, "cefr.a1.en.order-tea")

    payload = anki_notes_tsv_text(export.notes)

    assert payload.startswith("#separator:Tab\n#html:false\n#notetype:OpenL2 Concept\n")
    assert "#tags column:27\n" in payload
    assert "#guid column" not in payload
    assert "#columns:OpenL2NoteId\tConceptRef\tSkill\tConcept" in payload
    assert f"openl2:note:cefr:en:a1:cefr.a1.en.order-tea:{refs['order-tea']}" in payload
    assert "What does the highlighted language mean or do?" in payload

    preview_payload = anki_preview_tsv_text(export.preview_cards)
    assert "#columns:OpenL2CardId\tFront\tBack\tTags" in preview_payload
    assert "openl2_card_roleplay" in preview_payload


def test_export_applies_llm_enrichment_fields(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    refs = refs_for(level_dir)

    export = export_task_anki(
        level_dir,
        "cefr.a1.en.order-tea",
        enrichments={
            refs["order-tea"]: AnkiConceptEnrichment(
                native_meaning="politely ask for tea",
                literal_gloss="I would like tea",
                usage_note="Use this at a cafe counter.",
                production_cue="Ask the server for tea politely.",
            )
        },
    )

    order_note = next(note for note in export.notes if note.concept_ref == refs["order-tea"])
    assert order_note.native_meaning == "politely ask for tea"
    assert "Use this at a cafe counter." in order_note.recognition_answer
    assert order_note.literal_gloss == "I would like tea"


def test_anki_note_type_template_mentions_conditional_cards() -> None:
    template = anki_note_type_template_text()

    assert "Create a note type named: OpenL2 Concept" in template
    assert "{{#RoleplayPrompt}}" in template
    assert "{{ClozePrompt}}" in template


def test_anki_export_task_cli_writes_tsv(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    output = tmp_path / "anki" / "order-tea.tsv"

    result = runner.invoke(
        app,
        ["anki", "export-task", str(level_dir), "cefr.a1.en.order-tea", "--out", str(output)],
    )

    assert result.exit_code == 0
    assert "Wrote" in result.output
    payload = output.read_text(encoding="utf-8")
    assert "#notetype:OpenL2 Concept" in payload
    assert "#columns:OpenL2NoteId\tConceptRef\tSkill\tConcept" in payload
    assert "I would like tea." in payload


def test_anki_export_task_cli_writes_preview_tsv(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    output = tmp_path / "anki" / "order-tea-preview.tsv"

    result = runner.invoke(
        app,
        [
            "anki",
            "export-task",
            str(level_dir),
            "cefr.a1.en.order-tea",
            "--format",
            "preview-tsv",
            "--out",
            str(output),
        ],
    )

    assert result.exit_code == 0
    payload = output.read_text(encoding="utf-8")
    assert "#columns:OpenL2CardId\tFront\tBack\tTags" in payload
    assert "What does the highlighted language mean or do?" in payload
