from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.annotation_matches import unannotated_content_spans
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.context import resolve_level_context
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.courses.issues import Severity
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.task_design import communicative_expression_practice_gaps
from openl2.courses.task_files import ConceptDoseOverride, CoreTaskLesson, ListeningTaskLesson, TaskDocument, load_level_tasks, task_document_payload
from openl2.courses.task_material_text import build_context_concept_catalog, parse_annotated_text
from openl2.courses.task_validation import (
    _add_partial_annotation_issues,
    _add_pattern_slot_annotation_issues,
    _annotation_refs_from_text_fields,
    _is_exact_literal_component_candidate,
    validate_task_files,
)
from openl2.courses.validators import REGISTRY, run_validators
from openl2.courses.validators.task_weaving import (
    analyze_task_weaving,
    course_weaving_report,
    level_weaving_summary,
)
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.course_design import _task_material_issue_payload
from openl2.mcp.payloads import TaskValidationIssue


def test_instructional_titles_are_required_and_reject_blank_labels() -> None:
    lesson = {"type": "core"}
    with pytest.raises(ValueError, match="Field required"):
        CoreTaskLesson.model_validate(lesson)
    assert CoreTaskLesson.model_validate({**lesson, "title": "  Hello.  "}).title == "Hello."
    for invalid in (None, "", " \n ", "x" * 256):
        with pytest.raises(ValueError):
            CoreTaskLesson.model_validate({**lesson, "title": invalid})


def test_instructional_titles_survive_compact_task_serialization() -> None:
    document = TaskDocument.model_validate({
        "task": "greet", "outcome": "greet someone",
        "lessons": [
            {"type": "core", "title": "Hello."},
            {"type": "perform", "scenario": {"title": "Meet a neighbor"}},
        ],
    })
    payload = task_document_payload(document)
    assert "title" not in payload
    assert payload["lessons"][0]["title"] == "Hello."
    assert TaskDocument.model_validate(payload) == document


def recall_gap_refs(level_dir: Path, task_id: str) -> set[str]:
    context = resolve_level_context(level_dir)
    catalog = build_context_concept_catalog(context)
    resolver = CourseConceptReferenceResolver(context.target_inventory)
    source = load_level_tasks(level_dir, required=True).by_id[task_id]
    return {str(resolver.authoring_value(ref)) for gap in communicative_expression_practice_gaps(source, catalog=catalog) for ref in [gap["concept_ref"]]}


def write_yaml(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_course(
    tmp_path: Path,
    task_bodies: dict[str, str],
    *,
    order: list[str] | None = None,
) -> Path:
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
  - {id: ask-order-tea, text: do you order tea, sense: ask whether someone wants tea}
  - {id: anything-else, text: anything else, sense: ask whether someone wants something more}
  - {id: finished, text: finished, sense: say that you do not want anything more}
- name: Greetings
  kind: communicative_expression
  concepts:
  - {id: hello, text: hello, sense: greet someone}
- name: Drinks
  kind: lexical
  concepts:
  - {id: tea, text: tea, sense: a hot drink made by infusing leaves, pos: noun}
  - {id: water, text: water, sense: the clear liquid people drink, pos: noun}
- name: Questions
  kind: skill
  skill: {type: syntax}
  concepts:
  - {id: question-pattern, text: 'do <subject> <verb>'}
- name: Subject pronouns
  kind: skill
  skill: {type: function_words}
  concepts:
  - {id: you, text: you}
  - {id: he, text: he}
- name: subject
  concept_sets:
  - name: Subject pronouns
- name: verb
  concept_sets:
  - name: Ordering
- name: Using be in the present
  kind: skill
  skill: {type: morphology}
  concepts:
  - {id: third-person-be, text: he/she/it is}
- name: Positive acknowledgements
  kind: communicative_expression
  concepts:
  - {id: great, text: great, sense: respond positively to news}
""",
    )
    task_order = order or list(task_bodies)
    write_yaml(level_dir / "tasks.yaml", "tasks:\n" + "\n".join(f"  - {task_id}" for task_id in task_order) + "\n")
    for task_id, body in task_bodies.items():
        write_yaml(level_dir / "tasks" / f"{task_id.split('.')[-1]}.yaml", body)
    return level_dir


def issues_for(level_dir: Path) -> list:
    return validate_task_files(resolve_level_context(level_dir))


@pytest.mark.parametrize("closure", ["open", "strict"])
@pytest.mark.parametrize("explicit_plain", [False, True])
def test_open_background_text_accepts_equivalent_explicit_plain_annotation(
    tmp_path: Path, closure: str, explicit_plain: bool,
) -> None:
    level_dir = make_course(tmp_path, {})
    context = replace(resolve_level_context(level_dir), validation_closure=closure)
    issues = []
    refs = _annotation_refs_from_text_fields(
        context, location="listening:background.cues[reply]", text="What do you need?",
        annotated_text="What do you need?" if explicit_plain else None,
        catalog=build_context_concept_catalog(context), issues=issues,
    )
    assert refs == set()
    assert bool(issues) is (closure == "strict")
    assert all(issue.rule == "task-sentence-unannotated" for issue in issues)


def test_open_explicit_annotations_still_validate_text_and_resolve_references(tmp_path: Path) -> None:
    level_dir = make_course(tmp_path, {})
    context = replace(resolve_level_context(level_dir), validation_closure="open")
    catalog = build_context_concept_catalog(context)
    issues = []
    refs = _annotation_refs_from_text_fields(
        context, location="listening:background.cues[reply]", text="hello",
        annotated_text="[hello](concept:hello)", catalog=catalog, issues=issues,
    )
    assert refs
    assert issues == []
    issues = []
    _annotation_refs_from_text_fields(
        context, location="listening:background.cues[reply]", text="hello",
        annotated_text="a different sentence", catalog=catalog, issues=issues,
    )
    assert any(issue.rule == "task-text-annotated-text-mismatch" for issue in issues)


@pytest.mark.parametrize("complete_pattern", [False, True])
def test_listening_cues_validate_pattern_realization_and_filler_coverage(tmp_path: Path, complete_pattern: bool) -> None:
    annotated = (
        '[Do [you](concept:you) [order tea](concept:order-tea)](concept:question-pattern)?'
        if complete_pattern else
        '[Do](concept:question-pattern) [you](concept:you) [order tea](concept:order-tea)?'
    )
    level_dir = make_course(tmp_path, {"cefr.a1.en.order": f"""task: cefr.a1.en.order
outcome: Understand a drink order.
lessons:
- type: core
  title: Order tea.
  concepts: [order-tea, ask-order-tea, anything-else, finished]
  exercises: []
- type: listening
  name: order-audio
  title: A drink order
  speakers:
  - {{id: a, name: Alex, voice_gender: female}}
  cues:
  - id: question
    speaker: a
    text: Do you order tea?
    annotated_text: '{annotated}'
  comprehension_questions:
  - {{question: What is the drink?, reference_answer: Tea.}}
"""})
    issues = [issue for issue in issues_for(level_dir)
              if '#listening:order-audio.cues[question]' in str(issue.location)
              and issue.severity == Severity.ERROR and 'pattern' in issue.rule]
    assert bool(issues) is not complete_pattern
    for issue in issues:
        TaskValidationIssue.model_validate(_task_material_issue_payload(issue))


@pytest.mark.parametrize("declare_review_as_target", [False, True])
def test_presentation_can_use_but_not_teach_concepts_outside_its_lesson(
    tmp_path: Path, declare_review_as_target: bool,
) -> None:
    targets = ["order-tea", "hello"] if declare_review_as_target else ["order-tea"]
    level_dir = make_course(tmp_path, {"cefr.a1.en.order": f"""task: cefr.a1.en.order
outcome: Order a drink.
lessons:
- type: core
  title: Order tea.
  concepts: [order-tea, ask-order-tea, anything-else, finished]
  exercises:
  - type: presentation
    presentation_concepts: {targets!r}
    text: Hello. Order tea.
    annotated_text: '[Hello](concept:hello). [Order tea](concept:order-tea).'
    explanation: Greet the server, then ask for tea.
"""})
    issues = [issue for issue in issues_for(level_dir) if issue.rule == "task-presentation-target-outside-lesson"]
    assert bool(issues) is declare_review_as_target
    if issues:
        assert issues[0].severity == Severity.ERROR


@pytest.mark.parametrize("count", [0, 1, 3, 4, 7, 8])
def test_core_concept_dose_enforces_both_bounds(tmp_path: Path, count: int) -> None:
    targets = ["hello", "tea", "water", "order-tea", "ask-order-tea", "anything-else", "finished", "great"][:count]
    body = f"""task: cefr.a1.en.greet
outcome: Greet someone.
lessons:
- type: core
  title: Hello.
  concepts: {targets!r}
  exercises: []
"""
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": body})
    dose = [issue for issue in issues_for(level_dir) if issue.rule == "task-core-concept-dose"]
    assert bool(dose) == (count < 4 or count > 7)
    if dose:
        assert dose[0].severity == (Severity.ERROR if count > 7 else Severity.WARN)
        assert dose[0].location.endswith("#core")
        assert dose[0].details["lesson_name"] == "core"


def test_repeating_one_core_target_does_not_satisfy_concept_dose(tmp_path: Path) -> None:
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": """task: cefr.a1.en.greet
outcome: Greet someone.
lessons:
- type: core
  title: Hello.
  concepts: [hello, hello, hello, hello]
  exercises: []
"""})
    assert "task-core-concept-dose" in rules(level_dir)
    assert "task-lesson-concept-duplicate-owner" in rules(level_dir)


def test_task_draft_without_lessons_has_no_concept_dose_error(tmp_path: Path) -> None:
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": """task: cefr.a1.en.greet
outcome: Greet someone.
lessons: []
"""})
    assert "task-core-concept-dose" not in rules(level_dir)


@pytest.mark.parametrize("scope", ["task", "lesson"])
@pytest.mark.parametrize("count,expected", [(2, Severity.ERROR), (3, Severity.WARN), (4, None), (8, Severity.ERROR)])
def test_concept_dose_override_changes_only_the_scoped_bounds(tmp_path: Path, scope: str, count: int, expected) -> None:
    targets = ["hello", "tea", "water", "order-tea", "ask-order-tea", "anything-else", "finished", "great"][:count]
    document = {
        "task": "cefr.a1.en.greet", "lessons": [{"type": "core", "title": "Hello.", "concepts": targets}],
    }
    owner = document if scope == "task" else document["lessons"][0]
    owner["concept_dose_override"] = {"minimum": 3, "maximum": 7, "reason": "A complete focused set."}
    level_dir = make_course(tmp_path, {document["task"]: yaml.safe_dump(document)})
    dose = [issue for issue in issues_for(level_dir) if issue.rule == "task-core-concept-dose"]
    assert [issue.severity for issue in dose] == ([] if expected is None else [expected])
    if expected == Severity.WARN:
        assert "A complete focused set." in dose[0].message
    parsed = load_level_tasks(level_dir, required=True).tasks[0].document
    saved = task_document_payload(parsed)
    saved_owner = saved if scope == "task" else saved["lessons"][0]
    assert saved_owner["concept_dose_override"] == owner["concept_dose_override"]


def test_lesson_bounds_supersede_task_bounds_without_hiding_duplicate_ownership(tmp_path: Path) -> None:
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": """task: cefr.a1.en.greet
concept_dose_override: {minimum: 1, maximum: 8, reason: Task default.}
lessons:
- type: core
  title: Hello.
  concept_dose_override: {minimum: 3, maximum: 7, reason: Focused lesson.}
  concepts: [hello, hello]
"""})
    issues = issues_for(level_dir)
    assert any(i.rule == "task-core-concept-dose" and i.severity == Severity.ERROR for i in issues)
    assert any(i.rule == "task-lesson-concept-duplicate-owner" for i in issues)


@pytest.mark.parametrize("override", [
    {"reason": " "}, {"minimum": 0, "reason": "Empty."}, {"minimum": 8, "maximum": 3, "reason": "Reversed."},
    {"minimum": True, "reason": "Boolean."}, {"minimum": "3", "reason": "String."},
    {"minimum": 3, "reason": "Valid.", "ignore_all_rules": True},
])
def test_concept_dose_override_rejects_invalid_bounds_and_reasons(override: dict) -> None:
    with pytest.raises(ValueError):
        ConceptDoseOverride.model_validate(override)


@pytest.mark.parametrize("ref", ["tea", "you"])
def test_unassigned_lexical_and_skill_concepts_do_not_bypass_closure(tmp_path: Path, ref: str) -> None:
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": f"""task: cefr.a1.en.greet
lessons:
- type: core
  title: Hello.
  concepts: [hello]
  exercises:
  - type: utterance
    annotated_text: '[Hello](concept:hello), [{ref}](concept:{ref}).'
"""})
    issues = [issue for issue in issues_for(level_dir) if issue.rule == "task-concept-unowned-use"]
    assert len(issues) == 1
    assert issues[0].severity == Severity.ERROR


def test_closure_accepts_prior_level_teaching_but_not_future_or_orphan_teaching(tmp_path: Path) -> None:
    a1 = make_course(tmp_path, {"cefr.a1.en.tea": """task: cefr.a1.en.tea
lessons:
- type: core
  title: Tea.
  concepts: [tea]
  exercises: []
"""})
    write_yaml(a1 / "tasks" / "unlisted.yaml", """task: cefr.a1.en.unlisted
lessons:
- type: core
  title: You.
  concepts: [you]
  exercises: []
""")
    a2 = a1.parent / "a2"
    write_yaml(a2 / "tasks.yaml", "tasks: [cefr.a2.en.review]\n")
    write_yaml(a2 / "tasks" / "review.yaml", """task: cefr.a2.en.review
lessons:
- type: core
  title: Hello.
  concepts: [hello]
  exercises:
  - type: utterance
    annotated_text: '[Tea](concept:tea), [water](concept:water), [you](concept:you).'
""")
    a3 = a1.parent / "a3"
    write_yaml(a3 / "tasks.yaml", "tasks: [cefr.a3.en.water]\n")
    write_yaml(a3 / "tasks" / "water.yaml", """task: cefr.a3.en.water
lessons:
- type: core
  title: Water.
  concepts: [water]
  exercises: []
""")
    context = resolve_level_context(a2)
    unowned = {issue.details["concept_ref"] for issue in validate_task_files(context) if issue.rule == "task-concept-unowned-use"}
    assert unowned == {context.concept_resolver.resolve("water"), context.concept_resolver.resolve("you")}


@pytest.mark.parametrize(("activity", "questions", "missing"), [
    (None, False, True),
    ("listening", False, True),
    ("listening", True, False),
    ("video", True, True),
])
def test_receptive_task_requires_assessed_listening(
    tmp_path: Path, activity: str | None, questions: bool, missing: bool,
) -> None:
    body = """task: cefr.a1.en.greet
outcome: Identify the greeting in a short recording.
lessons:
- type: core
  title: Hello.
  concepts: [hello]
  exercises:
  - type: presentation
    presentation_concepts: [hello]
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
"""
    if activity == "listening":
        body += """- type: listening
  name: greeting
  title: A greeting
  speakers: [{id: a, name: Alex, voice_gender: male}]
  cues: [{id: c1, speaker: a, text: Hello.}]
"""
    elif activity == "video":
        body += """- type: video
  name: greeting
  title: A greeting
  url: https://www.youtube.com/watch?v=abcdefghijk
"""
    if questions:
        body += """  comprehension_questions:
  - question: What greeting do you hear?
    reference_answer: Hello.
"""
    level_dir = make_course(tmp_path, {"cefr.a1.en.greet": body})
    assert ("task-practice-missing" in rules(level_dir)) is missing


def test_context_only_recording_keeps_audio_and_needs_an_independent_question() -> None:
    recording = {
        "type": "listening", "name": "first-train", "title": "At the station",
        "speakers": [{"id": "a", "name": "Alex", "voice_gender": "male"}],
        "cues": [{"id": "when", "speaker": "a", "text": "We leave at seven.", "transcribe": False}],
    }
    with pytest.raises(ValueError, match="comprehension question"):
        ListeningTaskLesson.model_validate(recording)
    lesson = ListeningTaskLesson.model_validate({
        **recording,
        "comprehension_questions": [{"question": "When do they leave?", "reference_answer": "Seven."}],
    })
    assert lesson.model_dump(exclude_none=True)["cues"][0]["transcribe"] is False
    assert ListeningTaskLesson.model_validate(lesson.model_dump()) == lesson


@pytest.mark.parametrize("source", [True, False])
def test_notice_requires_printed_information_when_writing(tmp_path, source):
    level = make_course(tmp_path, {"cefr.a1.en.greet": f"""task: cefr.a1.en.greet
outcome: Write to a friend after checking the new hours.
level_outcome_refs: [hours]
lessons:
- type: core
  title: At the shop
- type: writing
  name: arrange
  title: A visit
  prompt: Tell your friend which day to visit.
  support_blocks:
  - id: sign
    text: Closed on Monday.
    is_source: {str(source).lower()}
"""})
    write_yaml(level / "level.yaml", """exit_criteria:
  outcomes:
  - id: hours
    statement: Check opening days.
    evidence_any: [reading, read_to_write]
""")
    assert ("task-outcome-evidence" in rules(level)) is not source


def scoped_issues_for(level_dir: Path, *task_ids: str) -> list:
    return validate_task_files(resolve_level_context(level_dir), task_ids=task_ids)


def rules(level_dir: Path) -> list[str]:
    return [issue.rule for issue in issues_for(level_dir)]


@pytest.mark.parametrize(("annotated", "missing"), [
    ("[Hello](concept:hello). Tea and tea, please.", ["Tea", "tea"]),
    ("[Hello](concept:hello). Free time!", ["Free time"]),
    ("[Hello](concept:hello). Can you help?", ["Can"]),
    ("[Hello](concept:hello). Teapot, teas, can't.", []),
    ("[Hello](concept:hello), Anna 12, 1990.", []),
    ("[Hello](concept:hello). tea@example.com", []),
    ("[Hello](concept:hello). water+tea@free-time.example.com. Tea.", ["Tea"]),
    ("[Hello](concept:hello). Tea @ water", ["Tea", "water"]),
    ("[I enjoy tea](concept:enjoy-tea)", []),
    ("[Enjoy [tea](concept:tea)](concept:enjoy-pattern)", []),
    ("[Enjoy tea](concept:enjoy-pattern)", ["tea"]),
    ("[Enjoy [tea](concept:tea) and water](concept:enjoy-pattern)", ["water"]),
])
def test_partial_annotations_report_literal_candidates_without_guessing_senses(
    tmp_path: Path, annotated: str, missing: list[str],
) -> None:
    level_dir = make_course(tmp_path, {})
    context = resolve_level_context(level_dir)
    catalog = {
        "concept:hello": {"concept": "hello"},
        "concept:tea": {"concept": "tea"},
        "concept:water": {"concept": "water"},
        "concept:free": {"concept": "free"},
        "concept:free-time": {"concept": "free time"},
        "concept:can-container": {"concept": "can"},
        "concept:can-modal": {"concept": "can"},
        "concept:enjoy-tea": {"concept": "I enjoy tea"},
        "concept:enjoy-pattern": {"concept": "enjoy <activity>"},
    }
    issues = []
    _add_partial_annotation_issues(
        context, location="exercise", nodes=parse_annotated_text(annotated),
        catalog=catalog, issues=issues, issue_details=None, task_id="example",
    )
    gaps = [gap for issue in issues for gap in issue.details["annotation_gaps"]]
    assert [gap["text"] for gap in gaps] == missing
    for gap in gaps:
        if gap["text"] == "Can":
            assert gap["candidate_concept_refs"] == ["concept:can-container", "concept:can-modal"]


def test_partial_annotation_warnings_cover_learner_and_partner_material(tmp_path: Path) -> None:
    level_dir = make_course(tmp_path, {
        "cefr.a1.en.partial": """task: cefr.a1.en.partial
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts: [tea]
  exercises:
  - type: utterance
    id: U1
    annotated_text: '[tea](concept:tea) and water'
- type: perform
  scenario:
    title: Order tea
    turns:
    - role: server
      annotated_text: 'Tea or [water](concept:water)? More water?'
    - role: learner
      expect_annotated_text: '[tea](concept:tea) and water'
""",
    })
    warnings = [issue for issue in issues_for(level_dir) if issue.rule == "task-text-partially-annotated"]
    assert len(warnings) == 3
    assert all(issue.severity == Severity.WARN for issue in warnings)
    assert {issue.details["role"] for issue in warnings} == {"learner", "nonlearner"}
    assert [gap["text"] for issue in warnings for gap in issue.details["annotation_gaps"]] == ["water", "Tea", "water", "water"]


def test_canonical_exercises_and_scenarios_have_no_material_constraint_issues(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.canonical": """task: cefr.a1.en.canonical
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
    text: That's all.
    annotated_text: '[That''s all](concept:finished).'
- type: perform
  scenario:
    title: Order tea
    setting: You are at a cafe.
    turns:
    - role: server
      text: What would you like?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
    - role: server
      text: Sorry, can you repeat?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
    - role: server
      text: Anything else?
    - role: learner
      expect: That's all.
      expect_annotated_text: '[That''s all](concept:finished).'
""",
        },
    )

    material_rules = {
        rule
        for rule in rules(level_dir)
        if rule.startswith(("task-exercise", "task-exchange", "task-scenario"))
    }
    assert material_rules == set()


def test_single_lexical_model_supports_focused_recall(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.component": """task: cefr.a1.en.component
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    - tea
    text: Order tea.
    annotated_text: '[Order [tea](concept:tea)](concept:order-tea).'
    explanation: Tea is the drink in this complete request.
"""
        },
    )

    assert "task-concept-not-producible" not in rules(level_dir)


def test_declared_component_is_inferred_from_parent_occurrences(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.component": """task: cefr.a1.en.component
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    - tea
    text: Order tea.
    annotated_text: '[Order tea](concept:order-tea).'
    explanation: You use tea for the drink in this complete request.
  - type: utterance
    text: Please order tea.
    annotated_text: 'Please [order tea](concept:order-tea).'
  - type: utterance
    text: Order tea now.
    annotated_text: '[Order tea](concept:order-tea) now.'
""",
        },
    )
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory_path.write_text(
        inventory_path.read_text(encoding="utf-8").replace(
            "  - {id: order-tea, text: order tea, sense: request tea}",
            "  - id: order-tea\n    text: order tea\n    sense: request tea\n    decomposition: 'order [tea](concept:tea)'",
        ),
        encoding="utf-8",
    )

    task_rules = rules(level_dir)
    assert "task-concept-not-producible" not in task_rules
    assert "task-concept-not-producible" not in task_rules


def test_task_validation_scope_filters_inside_validator(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.clean": """task: cefr.a1.en.clean
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  - tea
  - water
  - great
  exercises:
  - id: hello-presentation
    type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
  - id: tea-utterance
    type: utterance
    text: Tea?
    annotated_text: '[Tea](concept:tea)?'
  - id: water-utterance
    type: utterance
    text: Water?
    annotated_text: '[Water](concept:water)?'
  - id: great-presentation
    type: presentation
    presentation_concepts: [great]
    text: Great!
    annotated_text: '[Great](concept:great)!'
    explanation: Use this to respond positively to news.
- type: perform
  scenario:
    title: Greet someone
    turns:
    - role: friend
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: friend
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: friend
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
    - role: tutor
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
""",
            "cefr.a1.en.weak-scenario": """task: cefr.a1.en.weak-scenario
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - anything-else
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
    explanation: Use this to ask for tea.
- type: perform
  scenario:
    title: Order tea
    turns:
    - role: server
      text: Hello.
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
    - role: server
      text: Anything else?
    - role: learner
      expect: Anything else?
      expect_annotated_text: '[Anything else](concept:anything-else)?'
""",
        },
    )

    clean_issues = scoped_issues_for(level_dir, "cefr.a1.en.clean")
    assert [issue for issue in clean_issues if issue.severity != Severity.INFO] == []
    assert {issue.details["task_id"] for issue in clean_issues} <= {"cefr.a1.en.clean"}
    weak_issues = scoped_issues_for(level_dir, "cefr.a1.en.weak-scenario")

    assert {issue.details["task_id"] for issue in weak_issues} == {"cefr.a1.en.weak-scenario"}
    found = {issue.rule for issue in weak_issues}
    # "anything else" is performed in the scenario but no exercise practices it.
    assert "task-scenario-unpracticed-concept" in found
    assert "task-scenario-exchange-count" not in found
    assert "task-scenario-learner-turns" not in found
    assert "task-communicative-expression-practice-missing" in found
    # The old per-concept exchange rule is gone.
    assert "task-scenario-unpracticed-exchange-concept" not in found
    # The presentation supplies the recall model for "order tea".
    assert recall_gap_refs(level_dir, "cefr.a1.en.weak-scenario") == {"anything-else"}


def test_task_without_exercises_or_scenarios_is_not_material_integrity_error(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.empty": """task: cefr.a1.en.empty
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises: []
""",
        },
    )

    assert "task-material-missing" not in rules(level_dir)


@pytest.mark.parametrize("learner_turns", [0, 1, 2])
def test_perform_requires_a_response_without_a_padding_quota(tmp_path: Path, learner_turns: int) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.short-scenarios": """task: cefr.a1.en.short-scenarios
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
    explanation: Use this to order tea.
- type: perform
  scenario:
    title: Order tea
    turns:
    - role: server
      text: What would you like?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
    - role: server
      text: Anything else?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
""",
        },
    )

    task_path = level_dir / "tasks/short-scenarios.yaml"
    data = yaml.safe_load(task_path.read_text())
    scenario = data["lessons"][1]["scenario"]
    scenario["turns"] = [turn for index, turn in enumerate(scenario["turns"])
                         if turn["role"] != "learner" or index // 2 < learner_turns]
    task_path.write_text(yaml.safe_dump(data))
    turn_issues = [issue for issue in scoped_issues_for(level_dir, "cefr.a1.en.short-scenarios")
                   if issue.rule == "task-scenario-learner-turns"]
    assert len(turn_issues) == (1 if learner_turns == 0 else 0)
    if turn_issues:
        assert turn_issues[0].severity == Severity.ERROR
        assert turn_issues[0].details["learner_turn_count"] == 0
        assert turn_issues[0].details["minimum_learner_turn_count"] == 1


def test_legacy_task_level_concepts_are_a_schema_error(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.unsupported": """task: cefr.a1.en.unsupported
outcome: order tea
concepts:
  - order-tea
lessons: []
""",
        },
    )

    found = issues_for(level_dir)
    assert found[0].rule == "task-file-load"
    assert "concepts" in found[0].message


def test_utterance_explanation_is_a_schema_error(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.unsupported-explanation": """task: cefr.a1.en.unsupported-explanation
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  exercises:
    explanation: Use this to greet someone.
""",
        },
    )

    found = issues_for(level_dir)
    assert found[0].rule == "task-file-load"
    assert "explanation" in found[0].message


def test_canonical_exercises_reject_duplicate_targets(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.duplicate-target": """task: cefr.a1.en.duplicate-target
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
  - type: utterance
    annotated_text: '[I would like tea](concept:order-tea).'
""",
        },
    )

    assert "task-exercise-duplicate-target" in rules(level_dir)


def test_nonlexical_concepts_require_presentation(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.missing-presentation": """task: cefr.a1.en.missing-presentation
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises:
  - type: utterance
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
""",
        },
    )

    assert "task-presentation-missing" in rules(level_dir)


def test_presentations_require_explanation(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.missing-presentation-explanation": """task: cefr.a1.en.missing-presentation-explanation
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
""",
        },
    )

    assert "task-presentation-explanation" in rules(level_dir)


def test_canonical_exercises_reject_same_target_regardless_of_concept(tmp_path: Path) -> None:
    # Utterances carry no primary concept, so an identical learner target is a
    # duplicate regardless of which concepts it annotates.
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.shared-target": """task: cefr.a1.en.shared-target
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: utterance
    text: I would like tea.
    annotated_text: '[I would like [tea](concept:tea)](concept:order-tea).'
  - type: utterance
    text: I would like tea.
    annotated_text: '[I would like [tea](concept:tea)](concept:order-tea).'
""",
        },
    )

    assert "task-exercise-duplicate-target" in rules(level_dir)


def test_canonical_exercises_reject_duplicate_ids(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.duplicate-id": """task: cefr.a1.en.duplicate-id
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: presentation
    id: EX001
    presentation_concepts:
    - order-tea
    text: I would like tea.
    annotated_text: '[I would like tea](concept:order-tea).'
  - type: utterance
    id: EX001
    text: tea
    annotated_text: '[tea](concept:tea)'
- type: perform
  scenario:
    title: Order tea
    turns: []
""",
        },
    )

    assert "task-exercise-duplicate-id" in rules(level_dir)








def test_scenarios_cannot_use_current_task_concepts_before_exercise_coverage(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.early-scenario": """task: cefr.a1.en.early-scenario
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  exercises: []
- type: perform
  scenario:
    title: Order tea
    turns:
    - role: server
      text: What would you like?
    - role: learner
      expect: I would like tea.
      expect_annotated_text: '[I would like tea](concept:order-tea).'
""",
        },
    )

    assert "task-scenario-unpracticed-concept" in rules(level_dir)




def test_scenario_learner_turn_detection_uses_role_only(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.role-explicit-scenario": """task: cefr.a1.en.role-explicit-scenario
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  exercises:
  - type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
- type: perform
  scenario:
    title: Greet a friend
    setting: You meet a friend.
    turns:
    - role: friend
      text: Hi there.
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
""",
        },
    )

    found = rules(level_dir)
    assert "task-scenario-prompt" not in found
    assert "task-scenario-expect" not in found


def test_strict_closure_warns_on_unannotated_nonlearner_turns(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.unannotated-partner-turns": """task: cefr.a1.en.unannotated-partner-turns
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  exercises:
  - type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
- type: perform
  scenario:
    title: Greet a tutor
    turns:
    - role: tutor
      text: Hello.
    - role: learner
      expect: Hello.
      expect_annotated_text: '[Hello](concept:hello).'
""",
        },
    )

    closure_issues = [issue for issue in issues_for(level_dir) if issue.rule == "task-sentence-unannotated"]

    assert [issue.severity for issue in closure_issues] == ["ERROR"]
    assert {issue.details["material_kind"] for issue in closure_issues} == {"scenario"}
    assert {issue.details["role"] for issue in closure_issues} == {"nonlearner"}
    assert {issue.details["field"] for issue in closure_issues} == {"text"}
    assert {issue.details["text_preview"] for issue in closure_issues} == {"Hello."}


def test_strict_closure_ignores_generic_unannotated_nonlearner_acknowledgements(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.generic-partner-acknowledgement": """task: cefr.a1.en.generic-partner-acknowledgement
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts:
  - hello
  exercises:
  - type: presentation
    presentation_concepts:
    - hello
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this to greet someone.
""",
        },
    )

    assert "task-sentence-unannotated" not in rules(level_dir)


def test_pattern_annotations_require_nested_slot_fillers(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.hidden-subject-slot": """task: cefr.a1.en.hidden-subject-slot
outcome: ask a yes-no question
lessons:
- type: core
  title: Hello.
  concepts:
  - question-pattern
  exercises:
  - type: presentation
    presentation_concepts:
    - question-pattern
    text: Do you order tea?
    annotated_text: '[Do you [order tea](concept:order-tea)](concept:question-pattern)?'
    explanation: Use do before the subject to ask a yes-no question.
""",
        },
    )

    found = [issue for issue in issues_for(level_dir) if issue.rule == "task-pattern-slot-unannotated"]

    assert len(found) == 1
    resolver = CourseConceptReferenceResolver(resolve_level_context(level_dir).target_inventory)
    assert found[0].details["concept_ref"] == resolver.resolve("question-pattern")
    assert found[0].details["placeholder_count"] == 2
    assert found[0].details["annotated_slot_count"] == 1
    diagnostic = TaskValidationIssue.model_validate(_task_material_issue_payload(found[0]))
    assert diagnostic.details.background_slot_count == 0


def test_pattern_annotations_accept_nested_slot_fillers(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.visible-subject-slot": """task: cefr.a1.en.visible-subject-slot
outcome: ask a yes-no question
lessons:
- type: core
  title: Hello.
  concepts:
  - question-pattern
  exercises:
  - type: presentation
    presentation_concepts:
    - question-pattern
    text: Do you order tea?
    annotated_text: '[Do [you](concept:you) [order tea](concept:order-tea)](concept:question-pattern)?'
    explanation: Use do before the subject to ask a yes-no question.
""",
        },
    )

    task_rules = rules(level_dir)
    assert "task-pattern-slot-unannotated" not in task_rules
    assert "task-annotation-nesting-non-slot" not in task_rules


@pytest.mark.parametrize(
    ("annotation", "missing"),
    [
        ("[[I [work](concept:work)](concept:person) gladly](concept:order)", False),
        ("[[I [work](concept:work)](concept:person), gladly](concept:order)", False),
        ("[I [work](concept:work) [gladly](concept:gladly)](concept:order)", True),
        ("[I [work](concept:work) gladly](concept:order)", True),
        ("[[I](concept:subject) work [gladly](concept:gladly)](concept:order)", True),
    ],
)
def test_pattern_slot_coverage_uses_regions_not_child_counts(tmp_path: Path, annotation: str, missing: bool) -> None:
    level_dir = make_course(tmp_path, {})
    context = resolve_level_context(level_dir)
    catalog = {
        "concept:order": {"concept": "<subject> <finite verb> gladly", "language": "en"},
        "concept:person": {"concept": "I <verb>", "language": "en"},
        "concept:work": {"concept": "work", "language": "en"},
        "concept:subject": {"concept": "I", "language": "en"},
        "concept:gladly": {"concept": "gladly", "language": "en"},
    }
    issues = []
    _add_pattern_slot_annotation_issues(
        context, location="test", task_id="test", nodes=parse_annotated_text(annotation), catalog=catalog, issues=issues,
    )
    assert any(issue.rule == "task-pattern-slot-unannotated" for issue in issues) is missing


@pytest.fixture(scope="module")
def empty_course_context(tmp_path_factory: pytest.TempPathFactory):
    return resolve_level_context(make_course(tmp_path_factory.mktemp("empty_course"), {}))


@pytest.mark.parametrize("variant", ["valid", "shifted", "bare-modifier", "missing-article", "unknown", "stale", "coextensive"])
def test_slot_filler_can_combine_inline_modifier_and_discontinuous_occurrence(empty_course_context, variant: str) -> None:
    context = empty_course_context
    prefix = "Sorry. " if variant == "shifted" else ""
    text = prefix + "Wat is het laatste cijfer?"
    annotation = prefix + "Wat is het " + ("laatste" if variant == "bare-modifier" else "[laatste](concept:last)") + " [cijfer](concept:digit)?"
    offset = len(prefix)
    catalog = {
        "concept:question": {"concept": "Wat is <field>?", "language": "nl"},
        "concept:digit": {"concept": "het cijfer", "language": "nl", "concept_sets": ["Fields"]},
        "concept:last": {"concept": "laatste", "language": "nl"},
        "concept:wrapper": {"concept": "Wat is het laatste cijfer?", "language": "nl"},
    }
    noun = {
        "concept_ref": "concept:unknown" if variant == "unknown" else "concept:digit",
        "segments": [
            {"start": offset + 7, "end": offset + 10, "text": "dat" if variant == "stale" else "het"},
            {"start": offset + 19, "end": offset + 25, "text": "cijfer"},
        ],
    }
    if variant == "missing-article":
        noun["segments"] = noun["segments"][1:]
    if variant == "coextensive":
        noun = {"concept_ref": "concept:wrapper", "segments": [{"start": offset, "end": len(text), "text": text[offset:]}]}
    question = {"concept_ref": "concept:question", "segments": [{"start": offset, "end": len(text), "text": text[offset:]}]}
    issues = []
    _annotation_refs_from_text_fields(
        context, location="test", text=text, annotated_text=annotation, catalog=catalog, issues=issues,
        concept_occurrences=[ConceptOccurrence.model_validate(question), ConceptOccurrence.model_validate(noun)],
    )
    rules_found = {issue.rule for issue in issues}
    if variant in {"valid", "shifted"}:
        assert not rules_found
    else:
        assert "task-pattern-slot-unannotated" in rules_found
        if variant == "stale":
            assert "task-concept-occurrence-invalid" in rules_found

@pytest.mark.parametrize('variant', ['zum', 'zur', 'explicit', 'missing-noun', 'unknown-noun', 'bare-determiner', 'bare-modifier', 'wrong-preposition', 'wrong-language'])
def test_contracted_fixed_preposition_does_not_require_noun_to_swallow_it(empty_course_context, variant: str) -> None:
    context = empty_course_context
    place = 'Wohnung' if variant == 'zur' else 'Bahnhof'
    prep = 'zur' if variant == 'zur' else 'zum'
    if variant == 'bare-determiner':
        prep = 'zu dem'
    if variant == 'wrong-preposition':
        prep = 'am'
    modifier = 'neuen ' if variant == 'bare-modifier' else ''
    text = f'Wie komme ich {prep} {modifier}{place}?'
    noun = place if variant == 'missing-noun' else f'[{place}](concept:{"unknown" if variant == "unknown-noun" else "noun"})'
    annotation = f'[Wie komme ich {prep} {modifier}{noun}](concept:route)?'
    occurrences = []
    if variant == 'explicit':
        annotation = f'Wie komme ich {prep} {noun}?'
        occurrences = [ConceptOccurrence.model_validate({'concept_ref': 'concept:route', 'segments': [{'start': 0, 'end': len(text) - 1, 'text': text[:-1]}]})]
    catalog = {
        'concept:route': {'concept': 'wie komme ich zu <Ziel im Dativ>', 'language': 'fr' if variant == 'wrong-language' else 'de', 'kind': 'communicative_expression'},
        'concept:noun': {'concept': f'die {place}' if variant == 'zur' else f'der {place}', 'language': 'de', 'kind': 'lexical', 'concept_sets': ['Places']},
    }
    issues = []
    _annotation_refs_from_text_fields(context, location='test', text=text, annotated_text=annotation,
                                     catalog=catalog, issues=issues, concept_occurrences=occurrences)
    found = {issue.rule for issue in issues}
    gaps = unannotated_content_spans(parse_annotated_text(annotation), catalog, concept_occurrences=occurrences)
    if variant in {'zum', 'zur', 'explicit'}:
        assert not found
        assert not gaps
    elif variant in {'wrong-preposition', 'wrong-language'}:
        assert 'task-pattern-realization-mismatch' in found
    else:
        assert 'task-pattern-slot-unannotated' in found
        if variant != 'unknown-noun':
            assert gaps


@pytest.mark.parametrize('variant', [
    'valid', 'unknown', 'stale', 'wrong-order', 'bare-verb',
    'construction-donor', 'construction-recipient', 'non-skill-donor', 'non-skill-recipient', 'coextensive', 'bare-participle',
])
def test_word_order_slot_accepts_matched_literal_of_overlapping_morphology(empty_course_context, variant: str) -> None:
    context = empty_course_context
    catalog = {
        'concept:order': {'concept': '<time> <finite> <subject>', 'language': 'nl', 'kind': 'skill', 'skill_type': 'word_order'},
        'concept:perfect': {'concept': 'heb ik <participle>', 'language': 'nl', 'kind': 'skill', 'skill_type': 'morphology'},
        'concept:first': {'concept': 'eerst', 'language': 'nl'},
        'concept:subject': {'concept': 'ik', 'language': 'nl'},
        'concept:worked': {'concept': 'gewerkt', 'language': 'nl'},
    }
    if variant == 'wrong-order':
        catalog['concept:perfect']['concept'] = 'ik heb <participle>'
    if variant == 'bare-verb':
        catalog['concept:perfect']['concept'] = '<finite> ik <participle>'
    if variant == 'construction-donor':
        catalog['concept:perfect']['skill_type'] = 'construction'
    if variant == 'construction-recipient':
        catalog['concept:order']['skill_type'] = 'construction'
    if variant == 'non-skill-donor':
        catalog['concept:perfect']['kind'] = 'lexical'
    if variant == 'non-skill-recipient':
        catalog['concept:order']['kind'] = 'lexical'
    occurrences = [
        {'concept_ref': 'concept:order', 'segments': [{'start': 0, 'end': 12, 'text': 'Eerst heb ik'}]},
        {'concept_ref': 'concept:unknown' if variant == 'unknown' else 'concept:perfect', 'segments': [
            {'start': 6, 'end': 12, 'text': 'heb je' if variant == 'stale' else 'heb ik'},
            {'start': 13, 'end': 20, 'text': 'gewerkt'},
        ]},
    ]
    if variant == 'coextensive':
        catalog['concept:perfect']['concept'] = '<time> heb ik'
        occurrences[1]['segments'] = occurrences[0]['segments']
    annotated = '[Eerst](concept:first) heb [ik](concept:subject) [gewerkt](concept:worked).'
    if variant == 'bare-participle':
        annotated = annotated.replace('[gewerkt](concept:worked)', 'gewerkt')
    issues = []
    _annotation_refs_from_text_fields(
        context, location='test', text='Eerst heb ik gewerkt.',
        annotated_text=annotated,
        catalog=catalog, issues=issues,
        concept_occurrences=[ConceptOccurrence.model_validate(value) for value in occurrences],
    )
    found = {issue.rule for issue in issues}
    if variant in {'valid', 'construction-donor', 'construction-recipient'}:
        assert not found
    else:
        assert 'task-pattern-slot-unannotated' in found


@pytest.mark.parametrize('frame', ['We <verb>', "don't <verb>", 'do <subject> <verb>'])
@pytest.mark.parametrize('variant', ['valid', 'missing-action', 'unknown', 'stale', 'wrong-head', 'bare-head'])
def test_overlapping_obligation_supplies_fixed_head_to_person_and_auxiliary_frames(empty_course_context, frame: str, variant: str) -> None:
    context = empty_course_context
    prefix = {'We <verb>': 'We', "don't <verb>": "don't", 'do <subject> <verb>': 'Do you'}[frame]
    text = f'{prefix} have to work.'
    start = len(prefix) + 1
    end = start + 4
    catalog = {
        'concept:frame': {'concept': frame, 'language': 'en', 'kind': 'skill', 'skill_type': 'morphology' if frame.startswith('We') else 'syntax'},
        'concept:obligation': {'concept': 'have to <action>', 'language': 'en', 'kind': 'skill', 'skill_type': 'function_words'},
        'concept:you': {'concept': 'you', 'language': 'en'},
        'concept:work': {'concept': 'work', 'language': 'en'},
    }
    if variant == 'wrong-head':
        catalog['concept:obligation']['concept'] = 'has to <action>'
    if variant == 'bare-head':
        catalog['concept:obligation']['concept'] = '<head> to <action>'
    occurrences = [
        {'concept_ref': 'concept:frame', 'segments': [{'start': 0, 'end': end, 'text': text[:end]}]},
        {'concept_ref': 'concept:unknown' if variant == 'unknown' else 'concept:obligation', 'segments': [
            {'start': start, 'end': len(text) - 1, 'text': 'have to cook' if variant == 'stale' else 'have to work'},
        ]},
    ]
    annotated = text.replace('you', '[you](concept:you)')
    if variant != 'missing-action':
        annotated = annotated.replace('work', '[work](concept:work)')
    issues = []
    _annotation_refs_from_text_fields(
        context, location='test', text=text, annotated_text=annotated,
        catalog=catalog, issues=issues,
        concept_occurrences=[ConceptOccurrence.model_validate(value) for value in occurrences],
    )
    found = {issue.rule for issue in issues}
    if variant == 'valid':
        assert not found
    else:
        assert 'task-pattern-slot-unannotated' in found


@pytest.mark.parametrize(
    "language,parent,child,expected",
    [
        ("en", "Subject were Verb", "we", False),
        ("en", "Subject Adverb before a main verb", "I", False),
        ("en", "turn item off", "it", False),
        ("fr", "été", "t", False),
        ("en", "I Verb", "i", True),
        ("en", "<request>, please.", "Please", True),
        ("en", "turn <item> off", "item", False),
        ("zh", "早上好", "好", True),
    ],
)
def test_implicit_literal_components_require_whole_words_in_spaced_languages(
    language: str, parent: str, child: str, expected: bool,
) -> None:
    assert _is_exact_literal_component_candidate(
        language=language, parent_text=parent, child_text=child, child_surface=child,
    ) is expected


def test_fixed_concept_nesting_warns_and_points_to_decomposition(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.fixed-overlap": """task: cefr.a1.en.fixed-overlap
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    - tea
    text: Order tea.
    annotated_text: '[Order [tea](concept:tea)](concept:order-tea).'
    explanation: You use this expression to order tea.
""",
        },
    )

    found = [issue for issue in issues_for(level_dir) if issue.rule == "task-annotation-nesting-non-slot"]

    assert len(found) == 1
    resolver = CourseConceptReferenceResolver(resolve_level_context(level_dir).target_inventory)
    assert found[0].severity == "WARN"
    assert found[0].details == {
        "parent_concept_ref": resolver.resolve("order-tea"),
        "child_concept_ref": resolver.resolve("tea"),
        "child_surface": "tea",
        "task_id": "cefr.a1.en.fixed-overlap",
    }


def test_declared_component_still_warns_about_redundant_fixed_nesting(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.fixed-overlap": """task: cefr.a1.en.fixed-overlap
outcome: order tea
lessons:
- type: core
  title: Hello.
  concepts:
  - order-tea
  - tea
  exercises:
  - type: presentation
    presentation_concepts:
    - order-tea
    - tea
    text: Order tea.
    annotated_text: '[Order [tea](concept:tea)](concept:order-tea).'
    explanation: You use this expression to order tea.
""",
        },
    )
    inventory_path = level_dir.parent / "concepts.yaml"
    inventory_path.write_text(
        inventory_path.read_text(encoding="utf-8").replace(
            "  - {id: order-tea, text: order tea, sense: request tea}",
            "  - id: order-tea\n    text: order tea\n    sense: request tea\n    decomposition: 'order [tea](concept:tea)'",
        ),
        encoding="utf-8",
    )

    found = [issue for issue in issues_for(level_dir) if issue.rule == "task-annotation-nesting-non-slot"]
    assert len(found) == 1
    assert "remove the redundant inner annotation" in found[0].message


def test_slash_listed_alternative_is_a_valid_nested_template_variable(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.alternative-variable": """task: cefr.a1.en.alternative-variable
outcome: identify a man
lessons:
- type: core
  title: Hello.
  concepts:
  - third-person-be
  - he
  exercises:
  - type: presentation
    presentation_concepts:
    - third-person-be
    - he
    text: He is Thomas.
    annotated_text: '[[He](concept:he) is](concept:third-person-be) Thomas.'
    explanation: You use he for a man or boy and he is to identify him.
""",
        },
    )

    assert "task-annotation-nesting-non-slot" not in rules(level_dir)


def test_overlapping_grammatical_template_does_not_trigger_literal_nesting_warning(tmp_path: Path) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.grammar-overlap": """task: cefr.a1.en.grammar-overlap
outcome: ask whether someone orders tea
lessons:
- type: core
  title: Hello.
  concepts:
  - ask-order-tea
  - question-pattern
  - you
  - order-tea
  exercises:
  - type: presentation
    presentation_concepts:
    - ask-order-tea
    - question-pattern
    - you
    - order-tea
    text: Do you order tea?
    annotated_text: '[[Do [you](concept:you) [order tea](concept:order-tea)](concept:question-pattern)](concept:ask-order-tea)?'
    explanation: You put do before you and the verb phrase to ask this question.
""",
        },
    )

    assert "task-annotation-nesting-non-slot" not in rules(level_dir)


def _i_want_noun_analysis(noun: str) -> LinguisticAnalysis:
    text = f"I want {noun}."
    noun_start = len("I want ")
    noun_end = noun_start + len(noun)
    return LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text="I", start=0, end=1, lemma="I", pos="PRON", dependency="nsubj", head_start=2),
            AnalysisToken(text="want", start=2, end=6, lemma="want", pos="VERB", dependency="root"),
            AnalysisToken(text=noun, start=noun_start, end=noun_end, lemma=noun, pos="NOUN", dependency="obj", head_start=2),
            AnalysisToken(text=".", start=noun_end, end=noun_end + 1, lemma=".", pos="PUNCT", dependency="punct", head_start=2),
        ],
    )


def _single_word_analysis(word: str, pos: str, punct: str = ".") -> LinguisticAnalysis:
    text = f"{word}{punct}"
    end = len(word)
    return LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text=word, start=0, end=end, lemma=word.lower(), pos=pos, dependency="root"),
            AnalysisToken(text=punct, start=end, end=end + 1, lemma=punct, pos="PUNCT", dependency="punct", head_start=0),
        ],
    )


def test_task_weaving_triage_inspector_uses_analysis_store_roles_and_is_not_registered_validator(
    tmp_path: Path,
) -> None:
    level_dir = make_course(
        tmp_path,
        {
            "cefr.a1.en.t1-intro": """task: cefr.a1.en.t1-intro
outcome: request a drink
lessons:
- type: core
  title: I want tea.
  concepts:
  - i-want-item
  - hello
  - tea
  - water
  - milk
  exercises:
  - id: ex-tea
    type: presentation
    presentation_concepts: [i-want-item, tea]
    text: I want tea.
    annotated_text: 'I want [tea](concept:tea).'
    explanation: Use I want before a drink to request it.
  - id: ex-hello
    type: presentation
    presentation_concepts: [hello]
    text: Hello.
    annotated_text: '[Hello](concept:hello).'
    explanation: Use hello to greet someone.
  - id: ex-water
    type: utterance
    text: I want water.
    annotated_text: 'I want [water](concept:water).'
  - id: ex-milk
    type: presentation
    presentation_concepts: [milk]
    text: Milk.
    annotated_text: '[Milk](concept:milk).'
    explanation: Milk is a dairy drink.
- type: perform
  scenario:
    title: Cafe counter
    turns:
    - role: server
      text: Hello.
      annotated_text: '[Hello](concept:hello).'
    - role: learner
      expect: I want tea.
      expect_annotated_text: 'I want [tea](concept:tea).'
""",
            "cefr.a1.en.t2-followup": """task: cefr.a1.en.t2-followup
outcome: respond to a follow-up offer
lessons:
- type: core
  title: Anything else?
  concepts:
  - anything-else
  exercises:
  - id: ex-followup
    type: presentation
    presentation_concepts: [anything-else]
    text: Anything else? Water.
    annotated_text: '[Anything else](concept:anything-else)? [Water](concept:water).'
    explanation: Ask whether someone wants something more.
- type: perform
  scenario:
    title: Follow-up drink
    turns:
    - role: server
      text: Anything else?
      annotated_text: '[Anything else](concept:anything-else)?'
    - role: learner
      expect: Milk.
      expect_annotated_text: '[Milk](concept:milk).'
""",
        },
        order=["cefr.a1.en.t1-intro", "cefr.a1.en.t2-followup"],
    )
    concepts_path = level_dir.parent / "concepts.yaml"
    concepts_path.write_text(
        concepts_path.read_text(encoding="utf-8")
        + """- name: Requests
  kind: skill
  skill:
    type: construction
    name: Request with I want
  concepts:
  - id: i-want-item
    text: I want <item>
    sense: state a desired item
    pattern: verb -[obj]-> item; verb << item
    verb: want
    item: <NOUN>
- name: Dairy
  kind: lexical
  concepts:
  - {id: milk, text: milk, sense: white dairy drink, pos: noun}
""",
        encoding="utf-8",
    )

    ws = CourseWorkspace.from_level(level_dir)
    ctx = resolve_level_context(level_dir)
    resolver = CourseConceptReferenceResolver(ctx.target_inventory)
    i_want_ref = resolver.resolve("i-want-item")
    hello_ref = resolver.resolve("hello")
    tea_ref = resolver.resolve("tea")
    water_ref = resolver.resolve("water")
    milk_ref = resolver.resolve("milk")

    # 1. task-weaving is NOT a default registered validator (avoid Goodharting).
    assert REGISTRY.get("task-weaving") is None
    assert "task-weaving" not in {issue.rule for issue in run_validators(ws)}
    assert "task-weaving" not in {issue.rule for issue in ws.issues(scope="all")}

    # 2. Before saving LinguisticAnalysis predictions, missing_analysis_count > 0
    # and the unbracketed UD-backed skill in perform is not resolved.
    report_before = course_weaving_report(ws)
    t1_before = report_before.all_tasks[0]
    assert t1_before.missing_analysis_count == 6
    assert report_before.missing_analysis_count > 0
    assert i_want_ref not in t1_before.learner_production_refs
    assert i_want_ref not in t1_before.skill_in_current_integrative

    # Save LinguisticAnalysis predictions into AnalysisStore.
    store = AnalysisStore(ws.course_dir)
    store.save_predictions(
        "en",
        [
            _i_want_noun_analysis("tea"),
            _i_want_noun_analysis("water"),
            _single_word_analysis("Hello", "INTJ"),
            _single_word_analysis("Milk", "NOUN"),
            LinguisticAnalysis(
                text="Anything else?",
                tokens=[
                    AnalysisToken(text="Anything", start=0, end=8, lemma="anything", pos="PRON", dependency="root"),
                    AnalysisToken(text="else", start=9, end=13, lemma="else", pos="ADV", dependency="advmod", head_start=0),
                    AnalysisToken(text="?", start=13, end=14, lemma="?", pos="PUNCT", dependency="punct", head_start=0),
                ],
            ),
            LinguisticAnalysis(
                text="Anything else? Water.",
                tokens=[
                    AnalysisToken(text="Anything", start=0, end=8, lemma="anything", pos="PRON", dependency="root"),
                    AnalysisToken(text="else", start=9, end=13, lemma="else", pos="ADV", dependency="advmod", head_start=0),
                    AnalysisToken(text="?", start=13, end=14, lemma="?", pos="PUNCT", dependency="punct", head_start=0),
                    AnalysisToken(text="Water", start=15, end=20, lemma="water", pos="NOUN", dependency="parataxis", head_start=0),
                    AnalysisToken(text=".", start=20, end=21, lemma=".", pos="PUNCT", dependency="punct", head_start=15),
                ],
            ),
        ],
    )

    report = course_weaving_report(ws)
    assert report.missing_analysis_count == 0
    t1, t2 = report.all_tasks
    assert t1.missing_analysis_count == 0
    assert t2.missing_analysis_count == 0

    # Unbracketed UD-matched Skill in perform learner turn is now detected.
    assert i_want_ref in t1.learner_production_refs
    assert i_want_ref in t1.integrative_used_targets
    assert i_want_ref in t1.skill_in_current_integrative
    assert i_want_ref in t1.skill_in_learner_production

    # 3. Learner production vs partner input roles are distinguished.
    assert hello_ref in t1.partner_or_input_refs
    assert hello_ref not in t1.learner_production_refs
    assert hello_ref in t1.skill_in_current_integrative
    assert hello_ref not in t1.skill_in_learner_production
    assert tea_ref in t1.learner_production_refs
    assert tea_ref not in t1.partner_or_input_refs

    # Lexical triage candidates distinguish skill co-occurrence in core and downstream Spine uses.
    cands = {c.concept_ref: c for c in t1.lexical_triage_candidates}
    assert set(cands) == {water_ref, milk_ref}

    water_cand = cands[water_ref]
    assert water_cand.shares_task_skill_in_core is True
    assert water_cand.shares_integrative_target_in_core is True
    assert water_cand.downstream_exercise_uses == 1
    assert water_cand.downstream_integrative_uses == 0
    assert water_cand.sample_core_texts == ("I want water.",)
    assert water_cand.reason == "absent_from_integrative"

    milk_cand = cands[milk_ref]
    assert milk_cand.shares_task_skill_in_core is False
    assert milk_cand.shares_integrative_target_in_core is False
    assert milk_cand.downstream_exercise_uses == 0
    assert milk_cand.downstream_integrative_uses == 1
    assert milk_cand.sample_core_texts == ("Milk.",)
    assert milk_cand.reason == "isolated_in_core_and_absent_from_integrative"

    assert t1.isolated_lexical_candidates == (milk_cand,)

    # Single-task and level entrypoints honor explicit analysis_store.
    sources = load_level_tasks(level_dir).tasks
    lvl_summary = level_weaving_summary("a1", sources, inventory=ctx.target_inventory, analysis_store=store)
    assert lvl_summary.missing_analysis_count == 0
    assert lvl_summary.isolated_lexical_candidate_count == 1
    single = analyze_task_weaving(
        "a1",
        sources[0],
        inventory=ctx.target_inventory,
        analysis_store=store,
        downstream_sources=sources[1:],
    )
    assert single == t1
