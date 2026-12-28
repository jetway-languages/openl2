from pathlib import Path
import json

import yaml

import httpx
import pytest

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.audit_checks import (
    AuditCheckResult,
    check_ids_for_scope,
    clear_audit_state,
    prepare_audit_check,
    submit_audit_result,
)
from openl2.courses.concept_occurrences import ConceptOccurrence, resolve_occurrence
from openl2.courses.exercise_preview import _span_covered_by_competing_explicit_annotation
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.task_material_text import collect_annotations, parse_annotated_text, render_nodes
from openl2.courses.workspace import CourseWorkspace
from openl2.plugins.jetway.sync import (
    JetwayCourseRegistrationResult,
    SKILL_TYPE_MAP,
    _headers,
    _merge_course_inventory_payloads,
    _raise_for_status,
    collect_level_concepts,
    collect_level_learning_tasks,
    collect_level_lessons,
    course_inventory_payload,
    publish_course_source,
    register_course_to_jetway,
)


def write_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def make_level(tmp_path: Path) -> Path:
    course_root = tmp_path / "courses" / "cefr"
    track_root = course_root / "en"
    level_dir = track_root / "a1"
    write_yaml(
        course_root / "course.yaml",
        """course_id: cefr
name: CEFR
description: CEFR-aligned courses.
framework_id: cefr
default_track: en
default_level: a1
tracks:
  en:
    language: en
""",
    )
    write_yaml(
        track_root / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Greetings
  kind: communicative_expression
  concepts:
  - text: hello
    sense: greet someone
- name: Numbers
  kind: lexical
  concepts:
  - text: one
    sense: the cardinal number one
    pos: numeral
""",
    )
    write_yaml(level_dir / "tasks.yaml", "tasks:\n- cefr.a1.en.first-greetings\n")
    write_yaml(
        level_dir / "level.yaml",
        """exit_criteria:
  summary: Learner can exchange a simple greeting.
support:
  presentation:
    translation: full_sentence
  utterance:
    translation: concept_hint
""",
    )
    write_yaml(
        level_dir / "tasks" / "first-greetings.yaml",
        """task: cefr.a1.en.first-greetings
outcome: greet someone
lessons:
- type: core
  title: Hello.
  introduction: Notice the greeting before you practice it.
  concepts:
  - hello
  exercises:
  - id: EX001
    type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
""",
    )
    return level_dir


def test_generated_lexical_introduction_exports_its_concept_span(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    write_yaml(
        level_dir / "tasks" / "first-greetings.yaml",
        """task: cefr.a1.en.first-greetings
outcome: identify the number one
lessons:
- type: core
  title: One.
  concepts:
  - one
  exercises: []
""",
    )
    tasks = collect_level_learning_tasks(compile_level_export(level_dir, required_tasks=True))
    templates = tasks[0]["lessons"][0]["exercise_templates"]
    assert len(templates) == 1
    template = templates[0]
    assert template["type"] == "introduction"
    nodes = parse_annotated_text(template["annotated_text"])
    assert render_nodes(nodes) == template["text"] == "one"
    assert collect_annotations(nodes) == [
        {"ref": f"concept:{template['presentation_concept_keys'][0]}", "surface": "one"}
    ]


def make_publishable_level(tmp_path: Path) -> Path:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    with task_path.open("a", encoding="utf-8") as stream:
        stream.write(
            """- type: perform
  scenario:
    title: Greet someone
    setting: You meet a neighbor outside your building.
    turns:
    - role: neighbor
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: neighbor
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: neighbor
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
"""
        )
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    task = yaml.safe_load(task_path.read_text())
    inventory["concept_sets"].insert(1, {
        "name": "Background names", "kind": "lexical", "support_only": True,
        "concepts": [{"text": "Alex", "sense": "a person's given name", "pos": "proper noun"}],
    })
    for index, (text, sense) in enumerate((
        ("Good morning", "greet someone in the morning"),
        ("How are you?", "ask about someone's wellbeing"),
        ("See you later", "say goodbye expecting to meet again"),
    ), start=1):
        inventory["concept_sets"][0]["concepts"].append({"text": text, "sense": sense})
        core = task["lessons"][0]
        core["concepts"].append(text)
        core["exercises"].extend([
            {"id": f"pres-{index}", "type": "presentation", "presentation_concepts": [text],
             "annotated_text": f"[{text}](concept:{text})", "explanation": sense.capitalize() + "."},
            {"id": f"utt-{index}", "type": "utterance", "annotated_text": f"[Alex](concept:Alex)? [{text}](concept:{text})" + ("" if text.endswith("?") else ".")},
        ])
    # The caller first checks the listener's name, then greets them. Each
    # utterance is a prepared fixed expression with its own sentence root.
    for greeting, rows in [
        ("Good morning.", [("Good", "ADJ", "amod", 11), ("morning", "NOUN", "ROOT", 11)]),
        ("How are you?", [("How", "ADV", "advmod", 10), ("are", "AUX", "ROOT", 10), ("you", "PRON", "nsubj", 10)]),
        ("See you later.", [("See", "VERB", "ROOT", 6), ("you", "PRON", "dobj", 6), ("later", "ADV", "advmod", 6)]),
    ]:
        surface = "Alex? " + greeting
        head = next(head for word, pos, rel, head in rows if rel == "ROOT")
        tokens = []
        for word, pos, rel, governor in [("Alex", "PROPN", "ROOT", 0), ("?", "PUNCT", "punct", 0),
                                        *rows, (greeting[-1], "PUNCT", "punct", head)]:
            start = surface.index(word, tokens[-1]["end"] if tokens else 0)
            tokens.append(dict(text=word, start=start, end=start + len(word), pos=pos, dependency=rel, head_start=governor))
        AnalysisStore(level_dir.parent).save_prediction("en", LinguisticAnalysis(text=surface, tokens=tokens))
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    _attest_task_audits(level_dir.parent)
    return level_dir


def _attest_task_audits(course_dir: Path) -> None:
    ws = CourseWorkspace(course_dir)
    for scope in ("task", "vocab_pack"):
        for cid in check_ids_for_scope(ws, scope):
            prepared = prepare_audit_check(ws, cid)
            submit_audit_result(ws, AuditCheckResult(check_id=cid, expected_revision=prepared.revision))


@pytest.mark.parametrize("target_count", [8])
def test_publication_rejects_core_target_dose_before_authentication(monkeypatch, tmp_path: Path, target_count: int) -> None:
    level_dir = make_publishable_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    words = [f"item-{index}" for index in range(target_count - 1)]
    inventory["concept_sets"].append({
        "name": "Items", "kind": "lexical",
        "concepts": [{"id": word, "text": word, "sense": "a test item", "pos": "noun"} for word in words],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    task = yaml.safe_load(task_path.read_text())
    task["lessons"][0]["concepts"] = ["hello", *words]
    task["lessons"][0]["exercises"].append({
        "type": "utterance", "annotated_text": " ".join(f"[{word}](concept:{word})" for word in words),
    })
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))

    def unexpected_auth(*args, **kwargs):
        raise AssertionError("Invalid material must be rejected before authentication or network writes")

    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", unexpected_auth)
    monkeypatch.setattr("openl2.plugins.jetway.sync._publish_contexts_to_jetway", unexpected_auth)
    with pytest.raises(ValueError, match="task-core-concept-dose"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://api.test")


@pytest.mark.parametrize("scope", ["task", "lesson"])
def test_publication_accepts_reasoned_concept_dose_override(monkeypatch, tmp_path: Path, scope: str) -> None:
    level_dir = make_publishable_level(tmp_path)
    path = level_dir / "tasks" / "first-greetings.yaml"
    task = yaml.safe_load(path.read_text())
    core = task["lessons"][0]
    core["concepts"].pop()
    del core["exercises"][-2:]
    owner = task if scope == "task" else core
    owner["concept_dose_override"] = {"minimum": 3, "reason": "A complete focused greeting set."}
    path.write_text(yaml.safe_dump(task, sort_keys=False))
    _attest_task_audits(level_dir.parent)

    def stop_at_auth(*args, **kwargs):
        raise RuntimeError("publication-ready")

    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", stop_at_auth)
    messages = []
    with pytest.raises(RuntimeError, match="publication-ready"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://api.test", progress=messages.append)
    assert any("Authored bounds" in message and "A complete focused greeting set." in message for message in messages)


def make_decomposed_level(tmp_path: Path) -> Path:
    level_dir = make_level(tmp_path)
    write_yaml(
        level_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Requests
  kind: skill
  skill:
    type: construction
  concepts:
  - id: request-frame
    text: I would like <item>
    decomposition: '[I](concept:i) [would like](concept:would-like) <item>'
  - id: i
    text: I
  - id: would-like
    text: would like
- name: Drinks
  kind: lexical
  concepts:
  - text: coffee
    sense: a brewed drink made from coffee beans
    pos: noun
- name: item
  concept_sets:
  - name: Drinks
""",
    )
    write_yaml(
        level_dir / "tasks" / "first-greetings.yaml",
        """task: cefr.a1.en.first-greetings
outcome: order coffee
lessons:
- type: core
  title: Hello.
  concepts:
  - I would like <item>
  - I
  - would like
  exercises:
  - type: presentation
    presentation_concepts:
    - I would like <item>
    - I
    - would like
    text: I would like coffee.
    annotated_text: '[I would like [coffee](concept:coffee)](concept:I would like <item>).'
    explanation: You use I for yourself and would like to make a polite request.
  - type: utterance
    annotated_text: '[I would like [coffee](concept:coffee)](concept:I would like <item>), please.'
""",
    )
    return level_dir


def test_target_inventory_serializes_lexical_and_expression_concepts(tmp_path: Path) -> None:
    context = resolve_level_context(make_level(tmp_path))
    payload = course_inventory_payload(context)

    assert payload["lexical_concepts"] == [
        {
            "key": next(c.key for c in context.target_inventory.concepts if c.text == "one"),
            "phrase": "one",
            "sense": "the cardinal number one",
            "pos": "numeral",
        }
    ]
    assert payload["skills"] == []
    expression = payload["communicative_expression_concepts"][0]
    assert expression["phrase"] == "hello"
    assert expression["sense"] == "greet someone"
    assert payload["concept_sets"][0]["concept_keys"] == [expression["key"]]


def test_course_inventory_merge_preserves_expression_members(tmp_path: Path) -> None:
    payload = course_inventory_payload(resolve_level_context(make_level(tmp_path)))
    merged = _merge_course_inventory_payloads([payload, payload])

    assert merged["communicative_expression_concepts"] == payload["communicative_expression_concepts"]
    expression_keys = {item["key"] for item in merged["communicative_expression_concepts"]}
    assert set(merged["concept_sets"][0]["concept_keys"]) <= expression_keys


def test_support_only_sets_sync_definitions_without_course_membership(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    with inventory_path.open("a", encoding="utf-8") as stream:
        stream.write(
            """- name: Context verbs
  kind: lexical
  support_only: true
  concepts:
  - text: finish
    sense: bring an action to an end
    pos: verb
"""
        )

    context = resolve_level_context(level_dir)
    payload = course_inventory_payload(context)

    assert any(concept["phrase"] == "finish" for concept in payload["lexical_concepts"])
    support_set = next(concept_set for concept_set in payload["concept_sets"] if concept_set["name"] == "Context verbs")
    assert support_set["support_only"] is True
    assert all(concept.get("phrase") != "finish" for concept in collect_level_concepts(context))


def test_target_inventory_serializes_only_explicit_orthography_concepts(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    write_yaml(
        level_dir.parent / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Written forms
  kind: orthography
  concepts:
  - kind: orthography
    text: A
""",
    )
    write_yaml(
        level_dir / "tasks" / "first-greetings.yaml",
        """task: cefr.a1.en.first-greetings
outcome: recognize the written form A
lessons:
- type: core
  title: Hello.
  concepts:
  - A
  exercises:
  - type: presentation
    presentation_concepts:
    - A
    text: A
    annotated_text: '[A](concept:A)'
    explanation: This is the written form A.
""",
    )

    payload = course_inventory_payload(resolve_level_context(level_dir))

    assert payload["lexical_concepts"] == []
    assert payload["orthography_concepts"] == [{"key": payload["concept_sets"][0]["concept_keys"][0], "phrase": "A"}]


def test_target_inventory_compiles_concept_level_decomposition(tmp_path: Path) -> None:
    context = resolve_level_context(make_decomposed_level(tmp_path))

    payload = course_inventory_payload(context)
    concepts = {concept["phrase"]: concept for skill in payload["skills"] for concept in skill["concepts"]}

    assert concepts["I would like <item>"]["components"] == [
        {"key": concepts["I"]["key"], "start": 0, "end": 1},
        {"key": concepts["would like"]["key"], "start": 2, "end": 12},
    ]
    assert "components" not in next(concept for concept in payload["lexical_concepts"] if concept["phrase"] == "coffee")


def test_concept_level_decomposition_stays_semantic_at_the_jetway_boundary(tmp_path: Path) -> None:
    context = resolve_level_context(make_decomposed_level(tmp_path))
    template = collect_level_lessons(context)[0]["exercise_templates"][0]

    assert template["text"] == "I would like coffee."
    assert template["annotated_text"].startswith("[I would like [coffee](concept:")
    assert template["annotated_text"].count("concept:") == 2
    assert len(template["presentation_concept_keys"]) == 3
    assert "phrase_id" not in template
    assert "concept_links" not in template


def test_semantic_practice_associates_with_its_presentation(tmp_path: Path) -> None:
    context = resolve_level_context(make_decomposed_level(tmp_path))
    templates = collect_level_lessons(context)[0]["exercise_templates"]

    assert templates[1]["learning_unit_source_key"] == templates[0]["source_key"]
    assert templates[1]["annotated_text"].endswith(", please.")
    assert "phrase_id" not in templates[1]
    assert "concept_links" not in templates[1]


def test_collect_level_concepts_uses_lesson_attachments_as_targets(tmp_path: Path) -> None:
    context = resolve_level_context(make_level(tmp_path))

    assert collect_level_concepts(context) == [{"kind": "communicative_expression", "phrase": "hello", "sense": "greet someone"}]


def test_task_collection_observes_metadata_changes_between_exports(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    compiled = compile_level_export(level_dir, required_tasks=True)
    assert {task["level"] for task in collect_level_learning_tasks(compiled)} == {"A1"}

    (level_dir.parent / "tasks.yaml").write_text("tasks: []\n")
    assert all(task["level"] is None for task in collect_level_learning_tasks(compiled))


def test_collect_level_learning_tasks_builds_target_payload(tmp_path: Path) -> None:
    context = resolve_level_context(make_level(tmp_path))

    learning_task = collect_level_learning_tasks(context)[0]
    greeting_key = course_inventory_payload(context)["communicative_expression_concepts"][0]["key"]

    assert learning_task["source_key"] == "cefr.a1.en.first-greetings"
    assert learning_task["concept_keys"] == [greeting_key]
    assert learning_task["lessons"] == [
        {
            "title": "Hello.",
            "title_language": "en",
            "source_key": "cefr.a1.en.first-greetings#core",
            "learning_task_source_key": "cefr.a1.en.first-greetings",
            "course_order": 1,
            "introduction": "Notice the greeting before you practice it.",
            "concept_keys": [greeting_key],
            "exercise_source": "course",
            "exercise_templates": [
                {
                    "source_key": "cefr.a1.en.first-greetings:exercises:EX001",
                    "text": "Hello.",
                    "annotated_text": f"[Hello](concept:{greeting_key}).",
                    "presentation_concept_keys": [greeting_key],
                    "type": "introduction",
                    "explanation": "Use this to greet someone.",
                    "translation_support": "full_sentence",
                }
            ],
        }
    ]


def test_instructional_titles_export_without_changing_task_outcome(tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    context = resolve_level_context(level_dir)
    task = collect_level_learning_tasks(context)[0]
    assert task["title"] == "greet someone"
    lessons = collect_level_lessons(context)
    assert lessons[0]["title"] == "Hello."
    assert [lesson["title"] for lesson in task["lessons"]] == [lesson["title"] for lesson in lessons]
    assert lessons[0]["source_key"] == "cefr.a1.en.first-greetings#core"


def test_collect_level_lessons_builds_semantic_exercise_annotations(tmp_path: Path) -> None:
    context = resolve_level_context(make_level(tmp_path))

    lesson = collect_level_lessons(context)[0]
    greeting_key = course_inventory_payload(context)["communicative_expression_concepts"][0]["key"]

    assert lesson["exercise_templates"] == [
        {
            "source_key": "cefr.a1.en.first-greetings:exercises:EX001",
            "text": "Hello.",
            "annotated_text": f"[Hello](concept:{greeting_key}).",
            "presentation_concept_keys": [greeting_key],
            "type": "introduction",
            "translation_support": "full_sentence",
            "explanation": "Use this to greet someone.",
        }
    ]


def test_collect_level_lessons_associates_practice_with_its_presentation(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    with task_path.open("a", encoding="utf-8") as stream:
        stream.write(
            """  - type: utterance
    annotated_text: '[Hello](concept:hello).'
"""
        )
    context = resolve_level_context(level_dir)
    templates = collect_level_lessons(context)[0]["exercise_templates"]

    assert templates[1]["learning_unit_source_key"] == templates[0]["source_key"]
    assert templates[1]["text"] == "Hello."
    assert "phrase_id" not in templates[1]
    assert "concept_links" not in templates[1]




@pytest.mark.parametrize("level_title", [None, "Showing Appreciation"])
def test_register_course_to_jetway_uploads_complete_semantic_source(monkeypatch, tmp_path: Path, level_title: str | None) -> None:
    level_dir = make_publishable_level(tmp_path)
    if level_title:
        write_yaml(level_dir / "level.yaml", f"exit_criteria:\n  title: {level_title}\n")
        _attest_task_audits(level_dir.parent)
    source_imports: list[dict] = []
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")

    def fake_publish_course_source(
        api_base_url: str,
        token: str,
        source_system: str,
        source_key: str,
        payload: dict,
        *,
        token_prefix: str = "Token",
        progress=None,
    ) -> dict:
        source_imports.append({"source_system": source_system, "source_key": source_key, "payload": payload})
        return {"course": {"id": 123, "title": "CEFR English", "slug": "cefr-english"}}

    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", fake_publish_course_source)

    result = register_course_to_jetway(
        level_dir.parent,
        course_title="CEFR English",
        api_base_url="http://api",
        official=True,
        visibility="public",
    )

    assert result.course_id == 123
    assert source_imports[0]["source_system"] == "openl2"
    assert source_imports[0]["source_key"] == "cefr.en"
    payload = source_imports[0]["payload"]
    assert payload["title"] == "CEFR English"
    assert payload["levels"][0]["title"] == (level_title or "A1")
    assert payload["levels"][0]["key"] == "a1"
    assert payload["levels"][0]["level"] == "A1"
    assert payload["level"] == "A1"
    assert payload["levels"][0]["learning_tasks"][0]["level"] == "A1"
    assert any(concept["phrase"] == "one" for concept in payload["inventory"]["lexical_concepts"])
    template = payload["levels"][0]["learning_tasks"][0]["lessons"][0]["exercise_templates"][0]
    assert template["text"] == "Hello."
    assert "phrase_id" not in template
    assert "word_ids" not in template


@pytest.mark.parametrize("level_title", [None, "Everyday greetings"])
def test_implicit_level_is_not_published_as_a_learner_level(monkeypatch, tmp_path: Path, level_title: str | None) -> None:
    level_dir = make_publishable_level(tmp_path)
    track_root = level_dir.parent
    metadata_path = track_root.parent / "course.yaml"
    metadata_path.write_text(
        metadata_path.read_text().replace("default_level: a1", "default_level: main")
    )
    for child in level_dir.iterdir():
        child.rename(track_root / child.name)
    level_dir.rmdir()
    if level_title:
        write_yaml(track_root / "level.yaml", f"exit_criteria:\n  title: {level_title}\n")
    _attest_task_audits(track_root)
    payloads: list[dict] = []

    def capture(*args, **kwargs) -> dict:
        payloads.append(args[4])
        return {"course": {"id": 123, "title": "Greetings", "slug": "greetings"}}

    monkeypatch.setenv("JETWAY_API_TOKEN", "token")
    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", capture)
    register_course_to_jetway(track_root, course_title="Greetings", api_base_url="http://api.test")

    payload = payloads[0]
    assert payload["level"] is None
    assert payload["levels"][0]["key"] == "main"
    assert payload["levels"][0]["title"] == (level_title or "Greetings")
    assert payload["levels"][0]["level"] is None
    assert payload["levels"][0]["learning_tasks"][0]["level"] is None


def test_register_course_to_jetway_accepts_track_root_and_rejects_level_path(monkeypatch, tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    calls: list[list[Path]] = []
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")

    def fake_publish_contexts(contexts, **kwargs) -> tuple[JetwayCourseRegistrationResult, ...]:
        calls.append([context.level_dir for context in contexts])
        return (
            JetwayCourseRegistrationResult(
                course_id=123,
                course_title="CEFR English",
                course_level_title="A1",
                course_level_order=0,
                concept_count=1,
                lesson_count=1,
                lesson_introduction_count=0,
            ),
        )

    monkeypatch.setattr("openl2.plugins.jetway.sync._publish_contexts_to_jetway", fake_publish_contexts)

    result = register_course_to_jetway(level_dir.parent, course_title="CEFR English", api_base_url="http://api")

    assert result.level_count == 1
    assert calls == [[level_dir.resolve()]]
    with pytest.raises(ValueError, match="identifies a level"):
        register_course_to_jetway(level_dir, api_base_url="http://api")


def test_register_course_to_jetway_blocks_invalid_course_before_network(monkeypatch, tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")

    def unexpected_publish(*args, **kwargs):
        pytest.fail("publication must not start when preflight validation fails")

    monkeypatch.setattr("openl2.plugins.jetway.sync._publish_contexts_to_jetway", unexpected_publish)

    with pytest.raises(ValueError, match="task-practice-missing"):
        register_course_to_jetway(level_dir.parent, course_title="CEFR English", api_base_url="http://api")


@pytest.mark.parametrize("url", ["https://jetway.app", "http://localhost.example.com", "http://192.168.1.2:8000"])
def test_level_preview_rejects_nonlocal_destinations_before_auth(monkeypatch, tmp_path: Path, url: str) -> None:
    level_dir = make_publishable_level(tmp_path)
    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", lambda *a, **k: pytest.fail("must not authenticate"))
    with pytest.raises(ValueError, match="localhost"):
        register_course_to_jetway(level_dir.parent, api_base_url=url, local_preview_through="a1")


def test_level_preview_is_separate_private_and_excludes_unfinished_future_levels(monkeypatch, tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"].append({
        "name": "Draft years", "kind": "orthography", "level": "a2", "concepts": [{"text": "2000"}],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    future = level_dir.parent / "a2"
    write_yaml(future / "tasks.yaml", "tasks: [cefr.a2.en.draft]\n")
    write_yaml(future / "tasks/draft.yaml", """task: cefr.a2.en.draft
outcome: give a year
lessons:
- type: core
  title: '2000'
  concepts: ['2000']
  exercises:
  - type: utterance
    id: draft-year
    text: '2000'
    annotated_text: '[2000](concept:2000)'
""")
    captured = []
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")

    def capture(*args, **kwargs):
        captured.append(args)
        return {"course": {"id": 123, "title": args[4]["title"], "slug": "preview"}}

    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", capture)
    with pytest.raises(ValueError, match="not publication-ready"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://localhost:8000")
    assert captured == []
    result = register_course_to_jetway(
        level_dir.parent, api_base_url="http://localhost:8000", local_preview_through="a1",
    )
    assert result.level_count == 1
    assert captured[0][2] == "openl2-local-preview:cefr.en"
    assert captured[0][3] == "cefr.en.local-preview-through-a1"
    payload = captured[0][4]
    assert payload["visibility"] == "private"
    assert payload["official"] is False
    assert [level["key"] for level in payload["levels"]] == ["a1"]
    assert all(group.get("level_key") in {None, "a1"} for group in payload["inventory"]["concept_sets"])
    assert yaml.safe_load(inventory_path.read_text())["concept_sets"][-1]["level"] == "a2"
    with pytest.raises(ValueError, match="not publication-ready"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://localhost:8000", local_preview_through="a2")
    assert len(captured) == 1


def test_jetway_auth_headers_and_http_errors() -> None:
    assert _headers("abc") == {"Authorization": "Token abc"}
    assert _headers("abc", token_prefix="Bearer") == {"Authorization": "Bearer abc"}

    request = httpx.Request("POST", "http://api.test/api/course-imports")
    response = httpx.Response(403, json={"detail": "Malformed JWT token."}, request=request)
    with pytest.raises(ValueError, match="Malformed JWT token"):
        _raise_for_status(response, action="Register Jetway course")


def test_role_play_exports_as_jetway_practice_with_matching_definition(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    with task_path.open("a", encoding="utf-8") as stream:
        stream.write(
            """- type: role_play
  modalities:
  - listening_speaking
  - reading_writing
  role_play:
    title: Meet a classmate
    setting: You are classmates meeting for the first time.
    partner_instructions: Your name is Alex. Ask one short follow-up about their class.
    character_name: Alex
    character_role: classmate
    opening_question: Hello. What is your name?
    goals:
    - Greet your classmate.
    - Say your name.
    example_scenario:
      id: ex
      title: Meet a classmate
      turns:
      - role: interlocutor
        text: Hello. What is your name?
      - role: learner
        expect: Hello. I am Sam.
        achieved_goals:
        - Greet your classmate.
        - Say your name.
"""
        )

    compiled = compile_level_export(level_dir)
    tasks = collect_level_learning_tasks(compiled)
    lesson = collect_level_lessons(compiled)[1]

    # Jetway's perform role requires a scripted scenario; open chats use practice.
    assert "is_expansion" not in lesson
    assert "scenario_source_key" not in lesson
    assert lesson["role_play_source_key"] == tasks[0]["role_plays"][0]["source_key"]
    assert tasks[0]["lessons"][1] == lesson
    assert tasks[0]["role_plays"][0]["opening_question"] == "Hello. What is your name?"
    assert tasks[0]["role_plays"][0]["setting"] == "You are classmates meeting for the first time."
    assert tasks[0]["role_plays"][0]["partner_instructions"] == "Your name is Alex. Ask one short follow-up about their class."
    assert tasks[0]["role_plays"][0]["cefr_level"] == "A1"
    assert tasks[0]["role_plays"][0]["minimum_turns"] is None
    assert tasks[0]["role_plays"][0]["modalities"] == ["listening_speaking", "reading_writing"]


def test_perform_export_preserves_authored_written_channel(tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    task_path.write_text(task_path.read_text().replace(
        "- type: perform\n", "- type: perform\n  modalities: [reading_writing]\n"
    ))
    task = collect_level_learning_tasks(compile_level_export(level_dir))[0]
    assert task["scenarios"][0]["modalities"] == ["reading_writing"]


def test_listening_review_concepts_are_included_in_exported_task(tmp_path: Path) -> None:
    level_dir = make_level(tmp_path)
    inventory_path = level_dir.parent / "concepts.yaml"
    with inventory_path.open("a", encoding="utf-8") as stream:
        stream.write("""- name: Background names
  kind: lexical
  support_only: true
  concepts:
  - text: Alex
    sense: a person's first name
""")
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    with task_path.open("a", encoding="utf-8") as stream:
        stream.write("""- type: listening
  name: review
  title: Listen again
  speakers:
  - id: a
    name: Alex
    voice_gender: female
  cues:
  - id: greeting
    speaker: a
    annotated_text: '[Hello](concept:hello).'
  - id: number
    speaker: a
    annotated_text: '[One](concept:one).'
  - id: name
    speaker: a
    transcribe: false
    annotated_text: '[Alex](concept:Alex).'
""")
    context = resolve_level_context(level_dir)
    keys = {concept.text: concept.key for concept in context.target_inventory.concepts}
    tasks = collect_level_learning_tasks(compile_level_export(level_dir))
    assert tasks[0]["concept_keys"] == [keys["hello"], keys["one"]]
    assert tasks[0]["lessons"][0]["concept_keys"] == [keys["hello"]]
    assert tasks[0]["lessons"][1]["concept_keys"] == [keys["hello"], keys["one"]]
    assert tasks[0]["lessons"][1]["listening"]["cues"][-1]["text"] == "Alex."
    assert tasks[0]["lessons"][1]["listening"]["cues"][-1]["transcribe"] is False
    inventory = course_inventory_payload(compile_level_export(level_dir))
    assert any(concept["key"] == keys["Alex"] for concept in inventory["lexical_concepts"])


def test_publish_course_source_waits_for_job_and_retries_same_submission(monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(504)
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": 42, "status": "QUEUED"})
        if len(requests) == 3:
            return httpx.Response(200, json={"job_id": 42, "status": "RUNNING"})
        return httpx.Response(
            200,
            json={
                "job_id": 42,
                "status": "COMPLETED",
                "result": {"course": {"id": 2, "title": "HSK", "slug": "hsk"}, "media_warnings": []},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("openl2.plugins.jetway.sync.httpx.Client", lambda **kwargs: client)
    monkeypatch.setattr("openl2.plugins.jetway.sync.time.sleep", lambda seconds: None)
    messages: list[str] = []
    result = publish_course_source("https://api.test", "token", "openl2", "hsk.zh-cn", {"title": "HSK"}, progress=messages.append)
    assert result["course"]["id"] == 2
    assert requests[0].headers["Idempotency-Key"] == requests[1].headers["Idempotency-Key"]
    assert json.loads(requests[0].content) == {"title": "HSK"}
    assert [request.method for request in requests] == ["POST", "POST", "GET", "GET"]
    assert str(requests[-1].url) == "https://api.test/api/course-import-jobs/42"
    assert any("running" in message for message in messages)


@pytest.mark.parametrize(
    "status_code,body,message",
    [
        (404, {}, "Deploy the API update"),
        (202, {"job_id": 42, "status": "FAILED", "error": "Bad annotation"}, "Bad annotation"),
        (202, {"job_id": 42, "status": "COMPLETED"}, "without a publication result"),
    ],
)
def test_publish_course_source_surfaces_job_failures(monkeypatch, status_code, body, message) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status_code, json=body)))
    monkeypatch.setattr("openl2.plugins.jetway.sync.httpx.Client", lambda **kwargs: client)
    with pytest.raises(ValueError, match=message):
        publish_course_source("https://api.test", "token", "openl2", "hsk.zh-cn", {})


def test_course_publish_omits_future_levels_without_tasks(monkeypatch, tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    write_yaml(level_dir.parent / "a2" / "level.yaml", "summary: Future level\n")
    write_yaml(level_dir.parent / "a2" / "tasks.yaml", "tasks: []\n")
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")
    payloads: list[dict] = []

    def capture(*args, **kwargs) -> dict:
        payloads.append(args[4])
        return {"course": {"id": 2, "title": "CEFR English", "slug": "cefr-english"}}

    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", capture)
    result = register_course_to_jetway(level_dir.parent, api_base_url="http://api.test")
    assert result.level_count == 1
    assert [level["key"] for level in payloads[0]["levels"]] == ["a1"]


def test_publication_rejects_unaudited_or_stale_task_before_authentication(monkeypatch, tmp_path: Path) -> None:
    level_dir = make_publishable_level(tmp_path)
    clear_audit_state(level_dir.parent)
    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", lambda *a, **k: pytest.fail("must not authenticate"))
    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", lambda *a, **k: pytest.fail("must not publish"))
    with pytest.raises(ValueError, match="course.audit_check_pending"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://api.test")

    _attest_task_audits(level_dir.parent)
    task_path = level_dir / "tasks" / "first-greetings.yaml"
    task_path.write_text(task_path.read_text().replace("greet someone", "greet a neighbor"))
    with pytest.raises(ValueError, match="course.audit_check_stale"):
        register_course_to_jetway(level_dir.parent, api_base_url="http://api.test")


@pytest.mark.parametrize("options", [
    {"visibility": "private"},
    {"local_preview_through": "a1", "visibility": "public"},
    {"local_preview_through": "a1", "visibility": "unlisted"},
    {"local_preview_through": "a1", "visibility": "private", "api_base_url": "https://jetway.app"},
    {"local_preview_through": "a1", "visibility": "private", "api_base_url": "http://localhost.example.com"},
    {"local_preview_through": "a1", "visibility": "private", "official": True},
])
def test_isolated_inventory_rejects_invalid_destination_before_auth(monkeypatch, tmp_path: Path, options: dict) -> None:
    level = make_publishable_level(tmp_path)
    monkeypatch.setattr("openl2.plugins.jetway.sync._resolve_jetway_auth", lambda *a, **k: pytest.fail("must not authenticate"))
    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", lambda *a, **k: pytest.fail("must not publish"))
    with pytest.raises(ValueError):
        register_course_to_jetway(level.parent, isolate_preview_inventory=True,
                                 **{"api_base_url": "http://127.0.0.1:8107", **options})


def test_isolated_inventory_preserves_source_refs_and_reuses_only_same_inventory(monkeypatch, tmp_path: Path) -> None:
    level = make_publishable_level(tmp_path)
    inventory_path = level.parent / "concepts.yaml"
    task_path = level / "tasks/first-greetings.yaml"
    inventory = yaml.safe_load(inventory_path.read_text())
    inventory["concept_sets"].append({
        "name": "Personal pronouns", "kind": "skill", "skill": {"name": "Personal pronouns", "type": "function_words"},
        "concepts": [{"id": "she", "text": "she", "sense": "third person singular feminine"}],
    })
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    before = {path: path.read_bytes() for path in level.parent.rglob("*.yaml")}
    captured = []
    monkeypatch.setenv("JETWAY_API_TOKEN", "token")
    def capture(*args, **kwargs):
        captured.append(args)
        return {"course": {"id": 123, "title": args[4]["title"], "slug": "preview"}}
    monkeypatch.setattr("openl2.plugins.jetway.sync.publish_course_source", capture)
    options = {"api_base_url": "http://127.0.0.1:8107", "visibility": "private", "local_preview_through": "a1"}
    register_course_to_jetway(level.parent, **options)
    register_course_to_jetway(level.parent, isolate_preview_inventory=True, **options)
    register_course_to_jetway(level.parent, isolate_preview_inventory=True, **options)
    normal, isolated, repeated = captured
    assert isolated[4] == normal[4]  # Every authored identity, teaching field and linked reference survives.
    assert repeated[2:5] == isolated[2:5]
    assert isolated[2].startswith(normal[2] + ":inventory:")
    digest = isolated[2].rsplit(":", 1)[1]
    assert len(digest) == 64
    assert isolated[3] == normal[3] + ".inventory-" + digest
    assert {path: path.read_bytes() for path in before} == before

    task = yaml.safe_load(task_path.read_text())
    task["lessons"][1]["scenario"]["setting"] = "You meet a neighbor at the door."
    task_path.write_text(yaml.safe_dump(task, sort_keys=False))
    register_course_to_jetway(level.parent, isolate_preview_inventory=True, **options)
    assert captured[-1][2:4] == isolated[2:4]
    assert captured[-1][4]["levels"] != isolated[4]["levels"]

    inventory["concept_sets"][-1]["concepts"][0]["sense"] = "third person singular feminine subject"
    inventory_path.write_text(yaml.safe_dump(inventory, sort_keys=False))
    register_course_to_jetway(level.parent, isolate_preview_inventory=True, **options)
    assert captured[-1][2] != isolated[2]
    assert captured[-1][3] != isolated[3]
    assert captured[-1][4]["levels"] == captured[-2][4]["levels"]


def test_concept_sets_inventory_exports_without_slot_types_and_cleans_typed_patterns(tmp_path: Path) -> None:
    course_root = tmp_path / "courses" / "cefr"
    track_root = course_root / "en"
    level_dir = track_root / "a1"
    write_yaml(
        course_root / "course.yaml",
        """course_id: cefr
name: CEFR
framework_id: cefr
default_track: en
default_level: a1
tracks:
  en:
    language: en
""",
    )
    write_yaml(
        level_dir / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Modal can
  kind: skill
  skill:
    type: construction
    name: Using can for ability
  concepts:
  - id: can-verb
    text: can <a1/VerbPhrase, form=base>
    pattern: action -[aux]-> modal; modal << action
    without: action -[advmod]-> not/n't
    modal: can
    action: <VERB, VerbForm=Inf>
- name: Direct object order
  kind: skill
  skill:
    type: word_order
    name: Placing a direct object after its verb
  concepts:
  - id: direct-object-after-verb
    pattern: verb -[obj]-> object; verb << object
    verb: <VERB>
    object: <NOUN|PROPN|PRON>
""",
    )
    write_yaml(level_dir / "tasks.yaml", "tasks: []\n")
    write_yaml(level_dir / "level.yaml", "exit_criteria:\n  summary: Basic English.\n")

    payload = course_inventory_payload(resolve_level_context(level_dir))

    assert "slot_types" not in payload
    concepts_by_phrase = {c["phrase"]: c for skill in payload["skills"] for c in skill["concepts"]}
    assert "can <VerbPhrase, form=base>" in concepts_by_phrase
    assert concepts_by_phrase["can <VerbPhrase, form=base>"]["sense"] == "without not/n't"
    assert "<Verb> <Object>" in concepts_by_phrase


def test_unordered_dependency_only_concept_falls_back_to_skill_name(tmp_path: Path) -> None:
    course_root = tmp_path / "courses" / "cefr"
    track_root = course_root / "de"
    level_dir = track_root / "a1"
    write_yaml(
        course_root / "course.yaml",
        """course_id: cefr
name: CEFR
framework_id: cefr
default_track: de
default_level: a1
tracks:
  de:
    language: de
""",
    )
    write_yaml(
        level_dir / "concepts.yaml",
        """course: cefr
language: de
concept_sets:
- name: Causal clauses with weil
  kind: skill
  skill:
    type: clause_linking
    name: Causal clauses with weil
  concepts:
  - id: weil-clause
    pattern: main -[advcl]-> sub; sub -[mark]-> subordinator; subordinator << sub; subordinator << main
    subordinator: weil
    main: <VERB>
    sub: <VERB>
""",
    )
    write_yaml(level_dir / "tasks.yaml", "tasks: []\n")
    write_yaml(level_dir / "level.yaml", "exit_criteria:\n  summary: Basic German.\n")

    payload = course_inventory_payload(resolve_level_context(level_dir))
    exported = payload["skills"][0]["concepts"][0]
    assert exported["phrase"] == "Causal clauses with weil"


def test_jetway_export_carries_lexical_features_explicit_practice_and_recognition_evidence() -> None:
    openl2_root = Path(__file__).resolve().parents[1]
    ctx = resolve_level_context(openl2_root / "courses" / "cefr" / "en" / "a2")
    payload = course_inventory_payload(ctx)

    lexical_by_key = {item["key"]: item for item in payload["lexical_concepts"]}
    assert lexical_by_key["rice"]["features"] == {"countability": "uncountable"}
    assert lexical_by_key["apple"]["features"] == {"countability": "countable"}

    # Explicit practice & slots on a-little-more-quantifiers bypass display_text alignment
    a_little = next(
        c
        for s in payload["skills"]
        for c in s["concepts"]
        if c["key"].endswith(".a-little-more-quantifiers")
    )
    assert a_little["matcher_definition"]["surface_roles"] == ["art", "quant"]
    assert a_little["matcher_definition"]["slot_roles"] == {"noun": "noun"}

    # Recognition lexical evidence is exported for untaught featured nouns (e.g., if any are untaught)
    if "recognition_lexical_concepts" in payload:
        taught_keys = set(lexical_by_key)
        for rec in payload["recognition_lexical_concepts"]:
            assert rec["key"] not in taught_keys
            assert rec["features"]


def test_inferred_practice_respects_atomic_lexical_boundaries() -> None:
    phrase = (6, 15, "meia hora", "concept:meia-hora", "concept:meia-hora")
    unit = (11, 15, "hora", "concept:hora", "concept:hora")
    ref = "concept:medida.meia-n"
    assert _span_covered_by_competing_explicit_annotation([(6, 10)], ref, [phrase], None)
    assert _span_covered_by_competing_explicit_annotation([(0, 10)], ref, [phrase], None)
    assert not _span_covered_by_competing_explicit_annotation([(6, 15)], ref, [phrase], None)
    assert not _span_covered_by_competing_explicit_annotation([(6, 10)], ref, [phrase, unit], None)


def test_export_projects_practice_roles_in_presentations_and_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep this exercise export independent of the order and wording of the live course.
    monkeypatch.delenv("OPENL2_LIBRARIES_DIR", raising=False)
    track = tmp_path / "courses" / "cefr" / "pt-br"
    level = track / "a1"
    task_id = "cefr.a1.pt-br.planos"
    write_yaml(track / "course.yaml", """course_id: pt-br
name: Test CEFR
framework_id: cefr
default_level: a1
language: pt-br
instruction_language: en
uses_library: pt-br@^1.0
levels: [a1]
""")
    write_yaml(level / "level.yaml", "exit_criteria: {summary: Make plans.}\n")
    library = tmp_path / "libraries" / "pt-br"
    write_yaml(library / "library.yaml", "language: pt-br\nversion: 1.0.0\n")
    write_yaml(library / "skills" / "construction.yaml", """concept_sets:
- name: Choices
  kind: skill
  skill: {type: construction}
  concepts:
  - id: nao-verbo
    text: não <verbo>
    pattern: v -[advmod]-> n; n < v
    v: <VERB>
    n: não
    practice: [n]
  - id: gente
    text: a gente <verbo>
    pattern: v -[nsubj]-> s; s -[det]-> a; a < s; s < v
    a: a
    s: gente
    v: <VERB>
    practice: [v]
  - id: meia-n
    text: meia <unidade>
    pattern: n -[amod]-> m; m < n
    n: <NOUN>
    m: meia
    practice: [m]
- name: Contractions
  kind: skill
  skill: {type: function_words}
  concepts:
  - id: ao
    text: ao <lugar>
    pattern: n -[case]-> p; p < n
    p: ao
    n: <NOUN>
    practice: [p]
- name: Routines
  kind: communicative_expression
  concepts:
  - {id: meia-hora, text: meia hora, sense: trinta minutos}
  - {id: reparo, text: não entendi, sense: pedir esclarecimento}
""")
    write_yaml(library / "lexicon" / "places.yaml", """concept_sets:
- name: Places
  kind: lexical
  concepts:
  - {id: parque, text: o parque, sense: área verde, pos: noun}
""")
    write_yaml(level / "tasks.yaml", f"tasks: [{task_id}]\n")
    examples = [
        ("A gente volta", "gente", "DET:det:1 NOUN:nsubj:2 VERB:root:2"),
        ("[A gente chega](concept:gente)", "", "DET:det:1 NOUN:nsubj:2 VERB:root:2"),
        ("Volto [ao [parque](concept:parque)](concept:ao)", "ao", "VERB:root:0 ADP:case:2 NOUN:obl:0"),
        ("Vou ao banco", "", "VERB:root:0 ADP:case:2 NOUN:obl:0"),
        ("Vou ao cinema", "", "VERB:root:0 ADP:case:2 NOUN:obl:0"),
        ("Vou [ao](concept:ao) teatro", "", "VERB:root:0 ADP:case:2 NOUN:obl:0"),
        ("Vou [ao banco](concept:ao) e [ao parque](concept:ao)", "",
         "VERB:root:0 ADP:case:2 NOUN:obl:0 CCONJ:cc:5 ADP:case:5 NOUN:conj:2"),
        ("Não vou", "nao-verbo", "ADV:advmod:1 VERB:root:1"),
        ("Eu não moro aqui", "", "PRON:nsubj:2 ADV:advmod:2 VERB:root:2 ADV:advmod:2"),
        ("[Não entendi](concept:reparo)", "reparo", "ADV:advmod:1 VERB:root:1"),
        ("Meia garrafa", "meia-n", "ADJ:amod:1 NOUN:root:1"),
        ("Tenho [meia hora](concept:meia-hora)", "meia-hora", "VERB:root:0 ADJ:amod:2 NOUN:obj:0"),
    ]
    exercises = []
    for i, (markup, target, tree) in enumerate(examples):
        text = render_nodes(parse_annotated_text(markup))
        starts = [0]
        tokens = []
        for word, arc in zip(text.split(), tree.split(), strict=True):
            pos, dependency, head = arc.split(":")
            start = starts[-1]
            starts.append(start + len(word) + 1)
            tokens.append({"text": word, "start": start, "end": start + len(word), "lemma": word.lower(),
                           "pos": pos, "dependency": dependency, "head_start": int(head)})
        for token in tokens:
            token["head_start"] = starts[token["head_start"]]
        AnalysisStore(track).save_prediction("pt-br", LinguisticAnalysis(text=text, tokens=tokens))
        item = {"id": f"ex{i}", "type": "utterance", "text": text, "annotated_text": markup}
        if text == "Vou ao cinema":
            item["concept_occurrences"] = [
                {"concept_ref": "concept:ao", "segments": [{"start": 4, "end": 13, "text": "ao cinema"}]}
            ]
        if target:
            item.update(type="presentation", presentation_concepts=[target], explanation="Compare the forms.")
        exercises.append(item)
    lesson = {"type": "core", "title": "Planos", "concepts": [t for _, t, _ in examples if t], "exercises": exercises}
    write_yaml(level / "tasks" / "planos.yaml", yaml.safe_dump({"task": task_id, "outcome": "Make plans.", "lessons": [lesson]}))
    lessons = collect_level_lessons(compile_level_export(level, required_tasks=True))
    templates = [t for lesson in lessons for t in lesson.get("exercise_templates", [])]
    assert {t["text"] for t in templates} == {item["text"] for item in exercises}
    introductions = {t["text"]: t for t in templates if t.get("type") == "introduction"}
    assert set(introductions) == {item["text"] for item in exercises if item["type"] == "presentation"}
    assert introductions["Volto ao parque"]["annotated_text"] == "Volto ao [parque](concept:parque)"
    assert next(t for t in templates if t["text"] == "A gente chega")["annotated_text"] == "A gente chega"
    for text, count in (("Vou ao teatro", 1), ("Vou ao banco e ao parque", 2)):
        template = next(t for t in templates if t["text"] == text)
        assert template["annotated_text"].count(".ao)") == count
        assert not template.get("concept_occurrences")
    actual = {}
    for template in templates:
        nodes = parse_annotated_text(template.get("annotated_text") or template["text"])
        for data in template.get("concept_occurrences", []):
            occurrence = ConceptOccurrence.model_validate(data)
            resolve_occurrence(nodes, occurrence)
            target = occurrence.concept_ref.rsplit(".", 1)[-1]
            actual[template["text"], target] = [s.text for s in occurrence.segments]
    assert ("Não entendi", "nao-verbo") not in actual
    assert ("Tenho meia hora", "meia-n") not in actual
    assert actual["Eu não moro aqui", "nao-verbo"] == ["não"]
    assert actual["A gente volta", "gente"] == ["volta"]
    assert actual["A gente chega", "gente"] == ["chega"]
    assert actual["Volto ao parque", "ao"] == ["ao"]
    assert actual["Vou ao banco", "ao"] == ["ao"]
    assert actual["Vou ao cinema", "ao"] == ["ao cinema"]
