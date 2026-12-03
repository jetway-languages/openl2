from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from openl2.courses.exports.compiler import compile_task_export_by_id
from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.plugins.anki import (
    AnkiConceptEnrichment,
    GeneratedAnkiConceptEnrichment,
    GeneratedAnkiTaskEnrichment,
    OPENL2_NOTE_TYPE_NAME,
    anki_note_type_template_text,
    anki_notes_tsv_text,
    anki_preview_tsv_text,
    build_level_anki_package,
    build_task_anki_package,
    export_task_anki,
    render_anki_preview_html,
    sync_package_to_ankiconnect,
    write_apkg,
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


class _FakeAnkiGenerator:
    model_name = "fake-llm"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, context: Any) -> GeneratedAnkiTaskEnrichment:
        self.calls += 1
        return GeneratedAnkiTaskEnrichment(
            task_title_l1="Ordering Tea at a Cafe",
            concepts=[
                GeneratedAnkiConceptEnrichment(
                    concept_ref=item.concept_ref,
                    native_meaning=f"Meaning of {item.concept}",
                    part_of_speech="phrase",
                    literal_gloss="",
                    example_translation=f"Translated: {item.example_text}",
                    cloze_hint=item.concept,
                    usage_note=f"Use {item.concept} politely.",
                    production_cue=f"Say {item.concept}",
                )
                for item in context.concepts
            ],
        )


class _FakeTTSProvider:
    provider_name = "fake-tts"

    def __init__(self) -> None:
        self.calls = 0

    def default_voice(self, language: str) -> str:
        return f"voice-{language}"

    def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path:
        self.calls += 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"ID3FAKEAUDIO" + text.encode("utf-8"))
        return out_path


class _FakeAnkiConnectClient:
    def __init__(self, *, existing_notes: list[int] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._existing_notes = existing_notes or []

    def invoke(self, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        if action in {"deckNames", "modelNames"}:
            return []
        if action == "findNotes":
            return list(self._existing_notes)
        return 1


def test_build_level_anki_package_caches_llm_and_tts_and_writes_valid_apkg(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    llm_cache = tmp_path / "llm-cache"
    tts_cache = tmp_path / "tts-cache"
    generator = _FakeAnkiGenerator()
    tts = _FakeTTSProvider()

    package1 = build_level_anki_package(
        level_dir,
        generator=generator,
        cache_dir=llm_cache,
        use_cache=True,
        tts_provider="none",
        tts_cache_dir=tts_cache,
    )
    assert generator.calls == 1
    assert package1.cached_tasks == 0
    assert len(package1.notes) == 3

    # Second build hits LLM disk cache
    package2 = build_level_anki_package(
        level_dir,
        generator=generator,
        cache_dir=llm_cache,
        use_cache=True,
        tts_provider="none",
        tts_cache_dir=tts_cache,
    )
    assert generator.calls == 1
    assert package2.cached_tasks == 1

    # Build with fake TTS + write .apkg and inspect SQLite + media archive
    from openl2.plugins.anki.export import _build_deck_notes_for_task, _extract_task_enrichment_context
    from openl2.plugins.anki.llm import enrichment_map_from_generated

    compiled_level, compiled_task = compile_task_export_by_id(level_dir, "cefr.a1.en.order-tea")
    ctx = _extract_task_enrichment_context(compiled_level, compiled_task, l1="en")
    generated = generator.generate(ctx)
    notes, assets = _build_deck_notes_for_task(
        compiled_level,
        compiled_task,
        root_deck=package1.root_deck_name,
        task_title=generated.task_title_l1,
        l1="en",
        enrichments=enrichment_map_from_generated(generated),
        tts=tts,
        tts_voice=None,
        tts_cache_dir=tts_cache,
    )
    assert tts.calls == len(notes)
    assert all(note.audio_tag.startswith("[sound:openl2_") for note in notes)

    package_with_audio = package1.__class__(
        root_deck_name=package1.root_deck_name,
        framework=package1.framework,
        language=package1.language,
        native_language=package1.native_language,
        level=package1.level,
        notes=tuple(notes),
        media_assets=tuple(assets),
        model_name=package1.model_name,
        cached_tasks=1,
        total_tasks=1,
    )

    apkg_path = tmp_path / "out" / "english-a1.apkg"
    write_apkg(package_with_audio, apkg_path)
    assert apkg_path.is_file()

    with zipfile.ZipFile(apkg_path, "r") as zf:
        names = set(zf.namelist())
        assert "collection.anki2" in names
        assert "media" in names
        media_map = json.loads(zf.read("media").decode("utf-8"))
        assert len(media_map) == len({a.filename for a in assets})
        for idx_key in media_map:
            assert idx_key in names

        extracted_db = tmp_path / "extracted.anki2"
        extracted_db.write_bytes(zf.read("collection.anki2"))

    conn = sqlite3.connect(extracted_db)
    try:
        note_rows = conn.execute("SELECT guid, flds, sfld, tags FROM notes").fetchall()
        card_rows = conn.execute("SELECT ord, due FROM cards ORDER BY due").fetchall()
        models_raw = conn.execute("SELECT models FROM col").fetchone()[0]
    finally:
        conn.close()

    assert len(note_rows) == 3
    assert len({row[0] for row in note_rows}) == 3  # distinct deterministic GUIDs
    assert len(card_rows) >= 6  # Recognition + Production/Cloze + Listening per note
    assert [row[1] for row in card_rows] == list(range(1, len(card_rows) + 1))
    models = json.loads(models_raw)
    assert any(m["name"] == OPENL2_NOTE_TYPE_NAME for m in models.values())

    preview_html = render_anki_preview_html(package_with_audio)
    assert "data:audio/mpeg;base64," in preview_html
    assert "Toggle Dark Mode" in preview_html


def test_sync_package_to_ankiconnect_creates_and_updates_idempotently(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    package = build_task_anki_package(level_dir, "cefr.a1.en.order-tea", no_llm=True)

    add_client = _FakeAnkiConnectClient(existing_notes=[])
    add_summary = sync_package_to_ankiconnect(package, client=add_client)  # type: ignore[arg-type]
    assert add_summary.model_created is True
    assert add_summary.notes_added == len(package.notes)
    assert add_summary.notes_updated == 0

    update_client = _FakeAnkiConnectClient(existing_notes=[999])
    update_summary = sync_package_to_ankiconnect(package, client=update_client)  # type: ignore[arg-type]
    assert update_summary.notes_added == 0
    assert update_summary.notes_updated == len(package.notes)


def test_anki_cli_export_level_apkg_preview_sync_and_templates(tmp_path: Path) -> None:
    level_dir = make_anki_course(tmp_path)
    apkg_out = tmp_path / "deck.apkg"
    html_out = tmp_path / "preview.html"
    tmpl_dir = tmp_path / "templates"

    res_apkg = runner.invoke(
        app,
        ["anki", "export-level", str(level_dir), "--no-llm", "--out", str(apkg_out)],
    )
    assert res_apkg.exit_code == 0, res_apkg.output
    assert apkg_out.is_file()

    res_html = runner.invoke(
        app,
        ["anki", "export-level", str(level_dir), "--no-llm", "--format", "preview-html", "--out", str(html_out)],
    )
    assert res_html.exit_code == 0, res_html.output
    assert "OpenL2::English" in html_out.read_text(encoding="utf-8")

    res_sync = runner.invoke(
        app,
        ["anki", "sync", str(level_dir), "--no-llm", "--dry-run"],
    )
    assert res_sync.exit_code == 0, res_sync.output
    assert "[dry-run]" in res_sync.output

    res_tmpl = runner.invoke(app, ["anki", "export-templates", str(tmpl_dir)])
    assert res_tmpl.exit_code == 0, res_tmpl.output
    assert (tmpl_dir / "style.css").is_file()
    assert (tmpl_dir / "recognition_front.html").is_file()
