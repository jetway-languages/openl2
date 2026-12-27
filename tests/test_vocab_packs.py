from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from openl2.courses.analysis_store import AnalysisStore, CorrectionRecord, TextLocation
from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result, vocab_pack_check_id
from openl2.courses.cli import app
from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.operations import (
    MoveTaskOp,
    RecomputeVocabPackAnchorsOp,
    RemoveVocabPackOp,
    RenameTaskOp,
    ReorderVocabPacksOp,
    UpsertVocabPackOp,
)
from openl2.courses.preparation import PreparationSession
from openl2.courses.repository import LevelRepository
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.vocab_packs import (
    earliest_valid_after_task,
    load_level_vocab_packs,
    spine_taught_refs_by_task,
)
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp import course_design
from openl2.plugins.jetway.sync import collect_level_vocab_packs, course_inventory_payload


def _write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _make_course_with_packs(tmp_path: Path) -> Path:
    course_dir = tmp_path / "courses" / "demo-en"
    level_dir = course_dir / "a1"
    _write_yaml(
        course_dir / "course.yaml",
        """course: demo-en
title: Demo English
language: en
instruction_language: es-mx
exercise_source: course
levels:
  - a1
""",
    )
    _write_yaml(
        level_dir / "level.yaml",
        """level: A1
title: Beginner
""",
    )
    _write_yaml(
        course_dir / "concepts.yaml",
        """course: demo-en
language: en
concept_sets:
- name: Ordering
  kind: skill
  skill:
    type: construction
    name: Polite request with I want
  concepts:
  - id: i-want-item
    text: I want <item>
    sense: state a desired item
    pattern: verb -[obj]-> item; verb << item
    verb: want
    item: <NOUN>
- name: Greetings
  kind: communicative_expression
  concepts:
  - {id: hello, text: hello, sense: greet someone}
  - {id: hi-there, text: hi there, sense: greet someone casually}
  - {id: i-want-water-scaffold, text: I want water, sense: early pre-grammatical request, graduated_by_skill: polite-request-with-i-want}
- name: Drinks
  kind: lexical
  concepts:
  - {id: water, text: water, sense: clear drinking liquid, pos: noun}
  - {id: coffee, text: coffee, sense: brewed coffee drink, pos: noun}
  - {id: tea, text: tea, sense: brewed tea drink, pos: noun}
  - {id: a-little-bit, text: a little, sense: a small quantity, pos: adverb, idiomatic: true}
- name: Bakery extras
  kind: lexical
  concepts:
  - {id: bread, text: bread, sense: baked loaf, pos: noun}
  - {id: butter, text: butter, sense: churned dairy spread, pos: noun}
  - {id: cheese, text: cheese, sense: aged dairy food, pos: noun}
  - {id: milk, text: milk, sense: liquid dairy drink, pos: noun}
""",
    )
    _write_yaml(
        level_dir / "tasks.yaml",
        """tasks:
  - greet
  - order-drink
""",
    )
    _write_yaml(
        level_dir / "tasks" / "greet.yaml",
        """task: greet
outcome: Greet another person politely.
lessons:
  - type: core
    title: Hello!
    concepts:
      - hello
      - hi-there
      - water
      - coffee
    exercises:
      - id: ex-hello
        type: presentation
        presentation_concepts: [hello, hi-there]
        text: Hello! Hi there.
        annotated_text: "[Hello](concept:hello)! [Hi there](concept:hi-there)."
        explanation: Use hello or hi there to greet someone.
      - id: ex-water
        type: presentation
        presentation_concepts: [water, coffee]
        text: Water, coffee.
        annotated_text: "[Water](concept:water), [coffee](concept:coffee)."
        explanation: Common drinks.
  - type: perform
    scenario:
      title: Say hello
      setting: Meeting a neighbor.
      turns:
        - role: neighbor
          text: Hello!
          annotated_text: "[Hello](concept:hello)!"
        - role: learner
          expect: Hi there!
          expect_annotated_text: "[Hi there](concept:hi-there)!"
""",
    )
    _write_yaml(
        level_dir / "tasks" / "order-drink.yaml",
        """task: order-drink
outcome: Order a drink at a counter.
lessons:
  - type: core
    title: I want tea.
    concepts:
      - i-want-item
      - tea
      - i-want-water-scaffold
      - a-little-bit
    exercises:
      - id: ex-want
        type: presentation
        presentation_concepts: [i-want-item, tea]
        text: I want tea.
        annotated_text: "[I want [tea](concept:tea)](concept:i-want-item)."
        explanation: Use I want before the item.
      - id: ex-scaffold
        type: presentation
        presentation_concepts: [i-want-water-scaffold, a-little-bit]
        text: I want water, a little.
        annotated_text: "[I want water](concept:i-want-water-scaffold), [a little](concept:a-little-bit)."
        explanation: Use a little for small amounts.
  - type: perform
    scenario:
      title: At the cafe
      setting: Ordering at a cafe counter.
      turns:
        - role: server
          text: Hello!
          annotated_text: "[Hello](concept:hello)!"
        - role: learner
          expect: I want coffee.
          expect_annotated_text: "[I want [coffee](concept:coffee)](concept:i-want-item)."
""",
    )
    return level_dir


def test_recompute_shares_preparation_across_packs_for_one_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    level = _make_course_with_packs(tmp_path)
    ws = CourseWorkspace(level.parent)
    for word, prerequisite in (("bread", "coffee"), ("milk", "tea")):
        ws.apply(UpsertVocabPackOp(
            level="a1", pack_id=word, title=word.title(), topic="Food", category="topical",
            after_task="greet", concepts=(word,),
            exercises=({
                "id": "order", "type": "utterance",
                "annotated_text": f"[{word}](concept:{word}) and [{prerequisite}](concept:{prerequisite})",
            },),
        ))

    sessions = []
    refs = PreparationSession.refs

    def record(session, payload):
        sessions.append(session)
        return refs(session, payload)

    monkeypatch.setattr(PreparationSession, "refs", record)
    ws.apply(RecomputeVocabPackAnchorsOp(level="a1"))
    first = set(sessions)
    assert len(first) == 1
    assert [p.document.after_task for p in load_level_vocab_packs(level).packs] == ["greet", "order-drink"]

    sessions.clear()
    ws.apply(MoveTaskOp(level="a1", task_id="order-drink", before="greet"))
    assert len(set(sessions)) == 1 and first.isdisjoint(sessions)
    assert [p.document.after_task for p in load_level_vocab_packs(level).packs] == ["greet", "order-drink"]


def test_vocab_pack_operations_anchors_validation_mcp_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path / "courses"))
    level_dir = _make_course_with_packs(tmp_path)
    ws = CourseWorkspace(level_dir.parent)

    exercises = (
        {
            "id": "vp-1",
            "type": "presentation",
            "presentation_concepts": ["bread", "butter"],
            "text": "I want bread, butter.",
            "annotated_text": "[I want [bread](concept:bread)](concept:i-want-item), [butter](concept:butter).",
            "explanation": "Bread and butter.",
        },
        {
            "id": "vp-2",
            "type": "presentation",
            "presentation_concepts": ["cheese", "milk"],
            "text": "I want cheese, milk.",
            "annotated_text": "[I want [cheese](concept:cheese)](concept:i-want-item), [milk](concept:milk).",
            "explanation": "Cheese and milk.",
        },
    )
    ws.apply(
        UpsertVocabPackOp(
            pack_id="bakery-and-dairy",
            title="I want bread.",
            topic="Everyday bakery and dairy items",
            category="topical",
            after_task="order-drink",
            concepts=("bread", "butter", "cheese", "milk"),
            exercises=exercises,
            level="a1",
        )
    )

    loaded = load_level_vocab_packs(level_dir)
    assert loaded.pack_ids == ["bakery-and-dairy"]
    task_sources = LevelRepository(level_dir).load_level_tasks(required=False).tasks
    assert earliest_valid_after_task(
        loaded.packs[0].document,
        task_sources,
        inventory=ws.level("a1").context().target_inventory,
        level="a1",
    ) == "order-drink"

    codes = {issue.rule for issue in ws.issues(scope="all")}
    assert "vocab-pack-unintroduced-prerequisite" not in codes
    assert "task-uses-vocab-pack-target" not in codes

    # Anchoring before order-drink flags unintroduced prerequisite (concept:i-want-item) with autofix
    ws.apply(
        UpsertVocabPackOp(
            pack_id="bakery-and-dairy",
            title="I want bread.",
            topic="Everyday bakery and dairy items",
            category="topical",
            after_task="greet",
            concepts=("bread", "butter", "cheese", "milk"),
            exercises=exercises,
            level="a1",
        )
    )
    prereq_issues = [i for i in ws.issues(scope="all") if i.rule == "vocab-pack-unintroduced-prerequisite"]
    assert prereq_issues and prereq_issues[0].recommendations[0].args["after_task"] == "order-drink"

    # RecomputeVocabPackAnchorsOp repairs after_task automatically to order-drink
    ws.apply(RecomputeVocabPackAnchorsOp(level="a1"))
    assert load_level_vocab_packs(level_dir).packs[0].document.after_task == "order-drink"
    assert not [i for i in ws.issues(scope="all") if i.rule == "vocab-pack-unintroduced-prerequisite"]

    # Renaming and reordering Spine tasks automatically maintains after_task
    ws.apply(RenameTaskOp(old_task_id="order-drink", new_task_id="request-drink", level="a1"))
    assert load_level_vocab_packs(level_dir).packs[0].document.after_task == "request-drink"
    ws.apply(MoveTaskOp(task_id="request-drink", before="greet", level="a1"))
    assert load_level_vocab_packs(level_dir).packs[0].document.after_task == "request-drink"
    ws.apply(MoveTaskOp(task_id="greet", before="request-drink", level="a1"))
    assert load_level_vocab_packs(level_dir).packs[0].document.after_task == "request-drink"

    # MCP read/upsert and duplicate/skill target validation
    mcp_packs = course_design.get_vocab_packs("demo-en", level="a1")
    assert len(mcp_packs["vocab_packs"]) == 1
    assert mcp_packs["vocab_packs"][0]["pack"] == "bakery-and-dairy"

    content_hash = course_authoring_content_hash(level_dir.parent)
    course_design.apply_upsert_vocab_pack(
        course="demo-en",
        level="a1",
        expected_content_hash=content_hash,
        pack_id="exam-drinks",
        title="I want milk.",
        topic="Exam drink review",
        priority="high",
        category="exam",
        after_task="greet",
        concepts=["bread", "butter", "cheese", "i-want-item"],
        exercises=[],
        skip_audit=True,
    )
    ws = CourseWorkspace(level_dir.parent)
    assert load_level_vocab_packs(level_dir).packs[-1].document.priority == "high"
    pack_codes = {i.rule for i in ws.issues(scope="all")}
    assert "vocab-pack-duplicate-target" in pack_codes
    assert "vocab-pack-target-kind" in pack_codes

    ws.apply(ReorderVocabPacksOp(pack_ids=("exam-drinks", "bakery-and-dairy"), level="a1"))
    assert load_level_vocab_packs(level_dir).pack_ids == ["exam-drinks", "bakery-and-dairy"]
    ws.apply(RemoveVocabPackOp(pack_id="exam-drinks", level="a1"))
    assert load_level_vocab_packs(level_dir).pack_ids == ["bakery-and-dairy"]

    compiled = compile_level_export(resolve_level_context(level_dir))
    exported_packs = collect_level_vocab_packs(compiled)
    assert len(exported_packs) == 1
    assert exported_packs[0]["source_key"] == "bakery-and-dairy"
    assert exported_packs[0]["category"] == "topical"
    assert exported_packs[0]["after_task_source_key"] == "request-drink"
    inv = course_inventory_payload(compiled)
    exprs = inv["communicative_expression_concepts"]
    scaffold = next(item for item in exprs if item["phrase"] == "I want water")
    assert scaffold["graduated_by_skill_key"] == "polite-request-with-i-want"


@pytest.mark.parametrize(
    "word,with_facts,expected",
    [
        ("bread", True, "0 need review"),
        ("bread", False, "No saved linguistic facts"),
        ("butter", True, "lexical_lemma_mismatch"),
    ],
)
def test_pack_annotation_check(tmp_path: Path, monkeypatch, word: str, with_facts: bool, expected: str) -> None:
    level = _make_course_with_packs(tmp_path)
    _write_yaml(level / "vocab_packs.yaml", "vocab_packs: [bakery]")
    body = f"""pack: bakery
title: Bakery
category: topical
topic: Shopping
after_task: order-drink
concepts: [bread]
exercises:
- type: utterance
  id: loaf
  annotated_text: '[{word}](concept:bread)'
"""
    if with_facts:
        body += f"""  analysis:
    text: {word}
    tokens: [{{text: {word}, start: 0, end: {len(word)}, lemma: {word}, pos: NOUN}}]
"""
    _write_yaml(level / "vocab_packs" / "bakery.yaml", body)
    result = CliRunner().invoke(app, ["level", "check-pack-annotations", str(level)])
    assert expected in result.output, (result.output, result.exception)
    assert result.exit_code == (0 if word == "bread" and with_facts else 1)
    if result.exit_code:
        assert "bakery/loaf" in result.output
    issues = [
        issue for issue in CourseWorkspace.from_level(level).issues(scope="all")
        if issue.rule.startswith("vocab-pack-derivation-")
    ]
    if word == "butter":
        mismatch, = [i for i in issues if i.rule == "vocab-pack-derivation-lexical_lemma_mismatch"]
        assert mismatch.severity == "ERROR"
        assert mismatch.details["address"]["pack_id"] == "bakery"
        assert mismatch.details["exercise_id"] == "loaf"
        assert mismatch.details["text_preview"] == "butter"
    elif not with_facts:
        assert any(i.rule == "vocab-pack-derivation-unchecked" and i.severity == "INFO" for i in issues)
        monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path / "courses"))
        groups = course_design.list_validation_groups("demo-en", "a1")
        assert "vocab-pack-derivation-unchecked" not in groups["rule_counts"]
        coverage = groups["linguistic_coverage"]
        assert coverage["affected_pack_count"] == 1
        detail = course_design.inspect_validation_group("demo-en", "a1", coverage["pack_detail_group_id"], "bakery")
        notice, = detail["issues"]
        assert notice["finding"]["category"] == "coverage"
        assert notice["details"]["unchecked_checks"][0]["code"] == "analysis_unavailable"
        assert notice["details"]["address"]["exercise_id"] == "loaf"
    else:
        assert not issues


def test_pack_preview_rejects_a_wrong_sense_with_saved_facts(tmp_path, monkeypatch):
    level = _make_course_with_packs(tmp_path)
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path / "courses"))
    _write_yaml(level / "tasks.yaml", "tasks: [greet]")
    (level / "tasks" / "order-drink.yaml").unlink()
    _write_yaml(level / "tasks" / "greet.yaml", """task: greet
outcome: Greet a friend.
lessons:
  - type: core
    title: Say hello
    concepts: [hello]
    exercises:
      - id: hello
        type: presentation
        presentation_concepts: [hello]
        annotated_text: '[Hello](concept:hello)'
        explanation: Greet someone.
  - type: perform
    scenario:
      title: Greet someone
      setting: Meeting a friend outside.
      turns:
        - {role: friend, text: Hello, annotated_text: '[Hello](concept:hello)'}
        - {role: learner, expect: Hello, expect_annotated_text: '[Hello](concept:hello)'}
""")
    options = {"course": "demo-en", "level": "a1"}
    AnalysisStore(level.parent).save_predictions("en", [
        LinguisticAnalysis(text=word, tokens=[
            AnalysisToken(text=word, start=0, end=len(word), lemma=word.lower(), dependency="root",
                          head_start=0, pos="INTJ" if word == "Hello" else "NOUN"),
        ]) for word in ("bread", "butter", "Hello")
    ])
    before = course_authoring_content_hash(level.parent)

    def preview(word):
        op = {
            "op": "upsert_vocab_pack", "pack_id": "bakery", "after_task": "greet",
            "title": "Bakery", "topic": "Shopping", "category": "topical", "concepts": ["bread"],
            "exercises": [{
                "type": "utterance", "id": "loaf", "annotated_text": f"[{word}](concept:bread)",
            }],
        }
        handle = course_design.prepare_refactor_vocab_packs(**options, operations=[op])
        return course_design.apply_refactor_batch(**options, batch_ids=[handle["batch_id"]])

    good = preview("bread")
    assert good["ok"], good["validation"]["new_errors"]
    bad = preview("butter")
    assert not bad["ok"]
    mismatch, = bad["validation"]["new_errors"]
    assert mismatch["rule"] == "vocab-pack-derivation-lexical_lemma_mismatch"
    assert (mismatch["subject_type"], mismatch["subject_id"]) == ("vocab_pack", "bakery")
    assert course_authoring_content_hash(level.parent) == before

    # A correction for previous text at this exact address takes precedence
    # over a matching prediction. The author must replace it explicitly.
    store = AnalysisStore(level.parent)
    store.save_correction(CorrectionRecord(
        address=TextLocation.for_pack("a1", "bakery", "loaf"), language="en",
        analysis=store.resolve("en", "butter").analysis, reason="The earlier version used butter.",
    ))
    stale = preview("bread")
    assert not stale["ok"]
    error, = stale["validation"]["new_errors"]
    assert error["rule"] == "vocab-pack-derivation-invalid_annotation"
    assert "stale" in error["message"]


def test_open_pack_check_counts_exact_reviewed_background_until_edit(tmp_path: Path) -> None:
    level = _make_course_with_packs(tmp_path)
    metadata = level.parent / "course.yaml"
    metadata.write_text(metadata.read_text() + "validation: {closure: open}\n")
    _write_yaml(level / "vocab_packs.yaml", "vocab_packs: [bakery]")
    path = level / "vocab_packs" / "bakery.yaml"
    _write_yaml(path, """pack: bakery
title: Bakery
category: topical
topic: Shopping
after_task: order-drink
concepts: [bread]
exercises:
- type: utterance
  id: loaf
  annotated_text: 'More [bread](concept:bread)'
  analysis:
    text: More bread
    tokens:
    - {text: More, start: 0, end: 4, lemma: more, pos: ADJ, dependency: amod, head_start: 5}
    - {text: bread, start: 5, end: 10, lemma: bread, pos: NOUN, dependency: root, head_start: 5}
""")

    def verify():
        return CliRunner().invoke(app, ["level", "check-pack-annotations", str(level)])

    before = verify()
    assert before.exit_code == 1 and "uncovered_text" in before.output, (before.output, before.exception)
    course = CourseWorkspace(level.parent, focus="a1")
    check = prepare_audit_check(course, vocab_pack_check_id("a1", "bakery"))
    submit_audit_result(course, AuditCheckResult(
        check_id=check.check_id, expected_revision=check.revision, reviewed_background=check.content.context["open_background"],
    ))
    after = verify()
    assert after.exit_code == 0 and "1 incidental" in after.output, (after.output, after.exception)
    path.write_text(path.read_text().replace("More", "Some").replace("lemma: more", "lemma: some"))
    stale = verify()
    assert stale.exit_code == 1 and "uncovered_text" in stale.output, (stale.output, stale.exception)
