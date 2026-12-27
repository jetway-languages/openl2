from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openl2.courses import audit_checks as audit_checks_module
from openl2.courses import workspace as workspace_module
from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.audit_checks import (
    DEFAULT_AUDIT_SCOPES,
    AuditCheckResult,
    AuditFindingSubmission,
    AuditResultRevision,
    audit_freshness_issues,
    check_ids_for_scope,
    check_ids_for_task,
    clear_audit_results,
    finding_id,
    finding_staleness_reasons,
    load_check_records,
    load_findings,
    prepare_audit_check,
    submit_audit_result,
    submit_audit_results,
    task_check_id,
    vocab_pack_check_id,
)
from openl2.courses.lesson_planning import LessonScheduleError
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.course_design import check_course_health
from openl2.mcp.payloads import AuditContext, AuditSequenceValue, VocabPackAuditObject


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _course(tmp_path: Path) -> CourseWorkspace:
    track = tmp_path / "courses" / "cefr" / "en"
    level = track / "a1"
    _write(
        tmp_path / "courses" / "cefr" / "course.yaml",
        "course_id: cefr\nname: CEFR\nframework_id: cefr\ndefault_track: en\ndefault_level: a1\ntracks:\n  en:\n    language: en\n",
    )
    _write(
        track / "concepts.yaml",
        """course: cefr
language: en
concept_sets:
- name: Using be in the first person
  kind: skill
  skill: {type: morphology}
  concepts:
  - {id: hello, text: I am}
""",
    )
    _write(level / "tasks.yaml", "tasks:\n- cefr.a1.en.greet\n")
    _write(
        level / "tasks" / "greet.yaml",
        """task: cefr.a1.en.greet
outcome: introduce yourself
lessons:
- type: core
  title: Hello.
  concepts: [hello]
  exercises:
  - id: hello-presentation
    type: presentation
    presentation_concepts: [hello]
    text: I am.
    annotated_text: '[I am](concept:hello).'
    explanation: Use this to introduce yourself.
""",
    )
    _write(level / "vocab_packs.yaml", "vocab_packs:\n- extra-words\n")
    _write(
        level / "vocab_packs" / "extra-words.yaml",
        """pack: extra-words
title: Extra words.
topic: Everyday words
category: topical
after_task: cefr.a1.en.greet
concepts: [hello]
exercises:
- id: pack-presentation
  type: presentation
  presentation_concepts: [hello]
  text: I am.
  annotated_text: '[I am](concept:hello).'
  explanation: Practice the phrase.
""",
    )
    return CourseWorkspace(track, focus="a1")


def test_course_evidence_and_default_focus_follow_declared_level_order(tmp_path: Path) -> None:
    track = tmp_path / "courses" / "jlpt"
    _write(
        track / "course.yaml",
        "course_id: jlpt\nname: JLPT\nframework_id: jlpt\ndefault_track: ja-jp\nlanguage: ja-jp\n"
        "default_level: n5\nlevels: [N5, N4, N3, N2, N1]\n",
    )
    _write(track / "concepts.yaml", "course: jlpt\nlanguage: ja-jp\nconcept_sets: []\n")
    for level in ("n1", "n4", "n5"):
        _write(track / level / "tasks.yaml", "tasks: []\n")
    course = CourseWorkspace(track)
    assert course.focus == "n5"
    assert course.level_names == ["n5", "n4", "n1"]
    evidence = prepare_audit_check(course, "course").content
    assert evidence.objects[0].value["levels"] == ["n5", "n4", "n1"]
    assert [item["level"] for item in evidence.context["level_criteria"]] == course.level_names


@pytest.mark.parametrize("field,value", [("name", "Being Yourself"), ("description", "Go beyond small talk.")])
def test_catalog_copy_is_audited_and_invalidates_only_course_evidence(
    tmp_path: Path, field: str, value: str,
) -> None:
    course = _course(tmp_path)
    course_id = audit_checks_module.course_check_id()
    task_id = task_check_id("a1", "cefr.a1.en.greet")
    pack_id = vocab_pack_check_id("a1", "extra-words")
    before = {check_id: prepare_audit_check(course, check_id) for check_id in (course_id, task_id, pack_id)}
    evidence = before[course_id].content.objects[0].value
    assert evidence["title"] == "CEFR"
    assert evidence["description"] == ""
    assert {rule.id for rule in before[course_id].rules} >= {"course.title", "course.description"}
    submit_audit_result(course, AuditCheckResult(check_id=course_id, expected_revision=before[course_id].revision))

    path = course.course_dir.parent / "course.yaml"
    text = path.read_text()
    text = text.replace("name: CEFR", f"name: {value}") if field == "name" else text + f"description: {value}\n"
    path.write_text(text)

    after = prepare_audit_check(course, course_id)
    assert after.content.objects[0].value["title" if field == "name" else "description"] == value
    assert after.revision != before[course_id].revision
    assert after.status == "stale"
    assert prepare_audit_check(course, task_id).revision == before[task_id].revision
    assert prepare_audit_check(course, pack_id).revision == before[pack_id].revision


def test_batch_shares_instruction_language_and_saved_status_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    course = _course(tmp_path)
    ids = [check_ids_for_scope(course, scope)[0] for scope in ("skill", "concept")]
    first = prepare_audit_check(course, ids[0])
    submit_audit_result(course, AuditCheckResult(check_id=first.check_id, expected_revision=first.revision))
    expected = [prepare_audit_check(course, check_id) for check_id in ids]
    calls = {"language": 0, "records": 0}
    get_language = CourseWorkspace.instruction_language.fget
    get_records = audit_checks_module.load_check_records

    def language(workspace: CourseWorkspace) -> str:
        calls["language"] += 1
        return get_language(workspace)

    def records(path: Path) -> list[dict]:
        calls["records"] += 1
        return get_records(path)

    monkeypatch.setattr(CourseWorkspace, "instruction_language", property(language))
    monkeypatch.setattr(audit_checks_module, "load_check_records", records)
    actual = audit_checks_module.prepare_audit_checks(course, ids)

    assert actual == expected
    assert [check.status for check in actual] == ["clean", "not_checked"]
    assert calls == {"language": 1, "records": 1}


def test_concept_rules_load_once_per_batch_without_sharing_mutable_results(tmp_path, monkeypatch):
    course = _course(tmp_path)
    path = course.course_dir / "concepts.yaml"
    _write(path, path.read_text() + "  - {id: plural, text: we are}\n")
    ids = check_ids_for_scope(course, "concept")
    assert len(ids) == 2
    load = audit_checks_module.load_concept_authoring_rules
    calls = []

    def revised_rules(language, *, root):
        calls.append(language)
        rules = load(language, root=root)
        rules.version += len(calls)
        return rules

    monkeypatch.setattr(audit_checks_module, "load_concept_authoring_rules", revised_rules)
    first, second = audit_checks_module.prepare_audit_checks(course, ids)
    assert calls == ["en"]
    assert first.language_rules == second.language_rules
    first.language_rules.rules[0].applies_to.clear()
    assert second.language_rules.rules[0].applies_to
    refreshed = prepare_audit_check(course, second.check_id)
    assert calls == ["en", "en"]
    assert refreshed.revision != second.revision


def test_task_and_pack_share_context_and_facts_only_until_the_next_batch(tmp_path, monkeypatch):
    course = _course(tmp_path)
    ids = [check_ids_for_scope(course, scope)[0] for scope in ("task", "vocab_pack", "course")]
    expected = [prepare_audit_check(course, check_id) for check_id in ids]
    reads = []
    resolve = workspace_module.resolve_level_context
    predictions = AnalysisStore._load_predictions
    records = AnalysisStore._load_yaml_records
    catalog = audit_checks_module._target_catalog

    def count_catalog(inventory):
        reads.append("targets")
        return catalog(inventory)

    def resolve_once(path):
        reads.append("context")
        return resolve(path)

    def load_predictions(store):
        reads.append("predictions")
        return predictions(store)

    def load_records(store, path, model):
        reads.append(path.name)
        return records(store, path, model)

    monkeypatch.setattr(workspace_module, "resolve_level_context", resolve_once)
    monkeypatch.setattr(AnalysisStore, "_load_predictions", load_predictions)
    monkeypatch.setattr(AnalysisStore, "_load_yaml_records", load_records)
    monkeypatch.setattr(audit_checks_module, "_target_catalog", count_catalog)
    assert audit_checks_module.prepare_audit_checks(course, ids) == expected
    assert sorted(reads) == ["context", "corrections.yaml", "predictions", "targets"]

    reads.clear()
    path = course.focus_level_dir / "tasks" / "greet.yaml"
    _write(path, path.read_text().replace("introduce yourself", "say who you are"))
    updated = audit_checks_module.prepare_audit_checks(course, ids)
    assert sorted(reads) == ["context", "corrections.yaml", "predictions", "targets"]
    assert updated[0].revision != expected[0].revision
    assert updated[1].revision == expected[1].revision


def test_lesson_title_review_has_the_named_lesson_material_as_evidence(tmp_path: Path) -> None:
    course = _course(tmp_path)
    path = course.course_dir / "a1" / "tasks" / "greet.yaml"
    with path.open("a") as file:
        file.write("- type: video\n  name: greetings\n  title: Meeting someone new\n  url: https://www.youtube.com/watch?v=abcdefghijk\n")

    prepared = prepare_audit_check(course, task_check_id("a1", "cefr.a1.en.greet"))

    assert "course.lesson.title" in {rule.id for rule in prepared.rules}
    lesson = next(item for item in prepared.content.objects if item.object == "lesson" and item.value["type"] == "video")
    assert lesson.value["title"] == "Meeting someone new"


def test_new_echo_rule_reaches_material_audit_and_invalidates_older_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    course = _course(tmp_path)
    path = course.course_dir / "a1" / "tasks" / "greet.yaml"
    with path.open("a") as file:
        file.write(
            "- type: perform\n"
            "  modalities: [listening_speaking]\n"
            "  scenario:\n"
            "    setting: Greeting a classmate.\n"
            "    turns:\n"
            "    - role: partner\n"
            "      text: Hello.\n"
            "    - role: learner\n"
            "      expect: I am.\n"
            "      expect_annotated_text: '[I am](concept:hello).'\n"
        )
    current_rulebook = audit_checks_module.load_course_rulebook()
    previous_rulebook = current_rulebook.model_copy(deep=True)
    previous_rulebook.rules = [rule for rule in previous_rulebook.rules if rule.id != "course.task_material.echo_purpose"]
    monkeypatch.setattr(audit_checks_module, "load_course_rulebook", lambda: previous_rulebook)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    before = prepare_audit_check(course, check_id)
    submit_audit_result(course, AuditCheckResult(check_id=check_id, expected_revision=before.revision))
    assert prepare_audit_check(course, check_id).status == "clean"
    monkeypatch.setattr(audit_checks_module, "load_course_rulebook", lambda: current_rulebook)
    after = prepare_audit_check(course, check_id)
    rule = next(rule for rule in after.rules if rule.id == "course.task_material.echo_purpose")
    assert rule.finding["error_when"]
    assert after.status == "stale"
    assert after.revision != before.revision


def test_core_title_is_audit_evidence_on_holistic_task_walkthrough(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_id = "cefr.a1.en.greet"
    related = check_ids_for_task(course, "a1", task_id)
    before = prepare_audit_check(course, related["task"][0]).revision
    path = course.focus_level_dir / "tasks" / "greet.yaml"
    path.write_text(path.read_text().replace("  title: Hello.\n", "  title: I am.\n"))
    prepared = prepare_audit_check(course, related["task"][0])
    assert prepared.revision != before
    assert "course.lesson.title" in {rule.id for rule in prepared.rules}
    lesson = next(item for item in prepared.content.objects if item.object == "lesson")
    assert lesson.value["title"] == "I am."
    assert "## Core · I am." in (prepared.content.objects[0].review_markdown or "")


def test_default_health_keeps_individual_concept_review_debt(tmp_path: Path) -> None:
    course = _course(tmp_path)
    skill_id = check_ids_for_scope(course, "skill")[0]
    skill = prepare_audit_check(course, skill_id)
    submit_audit_result(course, AuditCheckResult(check_id=skill_id, expected_revision=skill.revision))

    records = audit_checks_module.check_records(course, levels=("a1",))
    concept_records = [record for record in records if record["scope"] == "concept"]
    assert len(concept_records) == 1
    assert concept_records[0]["status"] == "not_checked"
    assert next(record for record in records if record["check_id"] == skill_id)["status"] == "clean"


def test_prepare_and_submit_clean_check(tmp_path: Path) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)

    assert prepared.status == "not_checked"
    assert prepared.scope == "task"
    assert {item.object for item in prepared.content.objects} == {"task", "task_material", "lesson", "exercise"}
    task = prepared.content.objects[0]
    assert task.object == "task"
    assert "# Task · cefr.a1.en.greet" in (task.review_markdown or "")
    assert "lessons" not in task.value
    assert "exercises" not in task.value
    assert task.value["targets"][0]["text"] == "I am"
    assert task.value["targets"][0]["skill"]["name"] == "Using be in the first person"
    lesson = next(item for item in prepared.content.objects if item.object == "lesson")
    assert "exercises" not in lesson.value
    task_material = next(item for item in prepared.content.objects if item.object == "task_material")
    assert "lessons" not in task_material.value
    assert task_material.value["lesson_refs"] == [lesson.object_ref]
    assert task_material.value["lesson_sequence"] == [{"position": 1, "ref": lesson.object_ref, "type": "core"}]
    assert {rule.object for rule in prepared.rules} == {"task", "task_material", "lesson", "exercise"}
    assert any(rule.id == "course.exercise.target_fit" for rule in prepared.rules)

    result = submit_audit_result(
        course,
        AuditCheckResult(check_id=check_id, expected_revision=prepared.revision),
    )

    assert result["status"] == "clean"
    assert prepare_audit_check(course, check_id).status == "clean"


def test_every_default_scope_builds_a_complete_payload_contract(tmp_path: Path) -> None:
    course = _course(tmp_path)

    for scope in DEFAULT_AUDIT_SCOPES:
        check_ids = check_ids_for_scope(course, scope, levels=("a1",))
        assert check_ids, scope
        for check_id in check_ids:
            prepared = prepare_audit_check(course, check_id)
            assert prepared.scope == scope
            assert prepared.rules


def test_explanation_rule_change_only_stales_checks_that_include_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    course = _course(tmp_path)
    path = course.levels["a1"].level_dir / "tasks" / "greet.yaml"
    path.write_text(path.read_text() + """  - id: hello-utterance
    type: utterance
    text: I am.
    annotated_text: '[I am](concept:hello).'
""")
    course = CourseWorkspace(course.course_dir, focus="a1")
    check_ids = list(dict.fromkeys(
        check_id
        for scope in DEFAULT_AUDIT_SCOPES
        for check_id in check_ids_for_scope(course, scope, levels=("a1",))
    ))
    original = {check_id: prepare_audit_check(course, check_id) for check_id in check_ids}
    submit_audit_results(course, [
        AuditCheckResult(check_id=check.check_id, expected_revision=check.revision)
        for check in original.values()
    ])

    changed_rulebook = audit_checks_module.load_course_rulebook().model_copy(deep=True)
    changed_rulebook.rule("course.exercise.explanation").requirement += " Clearly label a useful literal rendering."
    monkeypatch.setattr(audit_checks_module, "load_course_rulebook", lambda: changed_rulebook)

    changed = {check_id: prepare_audit_check(course, check_id) for check_id in check_ids}
    affected = {
        task_check_id("a1", "cefr.a1.en.greet"),
    }
    assert {check_id for check_id, check in changed.items() if check.status == "stale"} == affected
    for check_id, check in changed.items():
        assert (check.revision != original[check_id].revision) == (check_id in affected)
        if check_id not in affected:
            assert check.status == "clean"
    assert len(load_check_records(course.course_dir)) == len(original)


def test_findings_use_canonical_rule_and_object_refs(tmp_path: Path) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    exercise_ref = next(item.object_ref for item in prepared.content.objects if item.object == "exercise")

    result = submit_audit_result(
        course,
        AuditCheckResult(
            check_id=check_id,
            expected_revision=prepared.revision,
            findings=[
                AuditFindingSubmission(
                    rule_id="course.exercise.naturalness",
                    object_ref=exercise_ref,
                    severity="error",
                    message="The learner-facing wording is not idiomatic.",
                )
            ],
        ),
    )

    assert result["status"] == "findings"
    finding = load_findings(course.course_dir)[0]
    assert finding["rule_id"] == "course.exercise.naturalness"
    assert finding["object_ref"] == exercise_ref
    assert "auditor" not in finding
    assert "sub_rule" not in finding


def test_submission_rejects_invalid_severity_and_stale_revision(tmp_path: Path) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    exercise_ref = next(item.object_ref for item in prepared.content.objects if item.object == "exercise")
    warning_for_error_only_rule = AuditCheckResult(
        check_id=check_id,
        expected_revision=prepared.revision,
        findings=[
            AuditFindingSubmission(
                rule_id="course.exercise.naturalness",
                object_ref=exercise_ref,
                severity="warn",
                message="Maybe awkward.",
            )
        ],
    )
    with pytest.raises(ValueError, match="does not define a warn threshold"):
        submit_audit_result(course, warning_for_error_only_rule)

    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(
        task_path.read_text(encoding="utf-8").replace("Use this to introduce yourself.", "Use this to greet someone."),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="stale"):
        submit_audit_result(
            course,
            AuditCheckResult(check_id=check_id, expected_revision=prepared.revision),
        )


def test_task_related_checks_are_bounded_and_independently_versioned(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_id = "cefr.a1.en.greet"
    related = check_ids_for_task(course, "a1", task_id)

    assert set(related) == {"task", "skill", "concept_set"}
    assert related["task"] == [task_check_id("a1", task_id)]
    assert len(related["skill"]) == 1
    assert len(related["concept_set"]) == 1

    before = {scope: prepare_audit_check(course, check_ids[0]).revision for scope, check_ids in related.items()}
    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(
        task_path.read_text(encoding="utf-8").replace("Use this to introduce yourself.", "Use this to greet someone."),
        encoding="utf-8",
    )
    after = {scope: prepare_audit_check(course, check_ids[0]).revision for scope, check_ids in related.items()}

    assert after["task"] != before["task"]
    assert after["skill"] == before["skill"]
    assert after["concept_set"] == before["concept_set"]


def test_perform_readiness_is_reviewed_with_preceding_task_material(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_id = "cefr.a1.en.greet"
    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(
        task_path.read_text(encoding="utf-8")
        + """- type: perform
  scenario:
    title: Greet a classmate
    turns:
    - role: classmate
      text: I am.
      annotated_text: '[I am](concept:hello).'
    - role: learner
      expect: I am.
      expect_annotated_text: '[I am](concept:hello).'
""",
        encoding="utf-8",
    )

    material = prepare_audit_check(course, task_check_id("a1", task_id))
    lessons = [item for item in material.content.objects if item.object == "lesson"]
    perform = next(item for item in lessons if item.value["type"] == "perform")
    task_material = next(item for item in material.content.objects if item.object == "task_material")
    assert task_material.value["lesson_sequence"] == [
        {"position": 1, "ref": lessons[0].object_ref, "type": "core"},
        {"position": 2, "ref": perform.object_ref, "type": "perform", "modalities": []},
    ]
    assert any(rule.id == "course.lesson.performance_readiness" for rule in material.rules)
    assert any(rule.id == "course.lesson.independent_recall" for rule in material.rules)
    assert "Repeated reply" in (perform.review_markdown or "")
    assert "Repeated reply" in material.content.objects[0].review_markdown
    assert "Reuse presentation" in material.content.objects[0].review_markdown


def test_level_review_keeps_individual_prerequisites_distinct_from_sets(tmp_path: Path) -> None:
    course = _course(tmp_path)
    path = course.course_dir / "concepts.yaml"
    path.write_text(path.read_text().replace(
        "  kind: skill", "  prerequisites: [concept:pronoun]\n  kind: skill"
    ) + """- name: Pronouns
  kind: skill
  skill: {type: morphology}
  concepts:
  - {id: pronoun, text: I}
""")
    prepared = prepare_audit_check(course, audit_checks_module.level_check_id("a1"))
    task = AuditSequenceValue.model_validate(prepared.content.objects[0].value).tasks[0]
    targets = {item["text"]: item["id"] for item in prepared.content.context["targets"]}
    group, = prepared.content.context["concept_sets"]
    assert group["depends_on_ids"] == []
    assert group["depends_on_target_ids"] == task.unmet_prerequisite_target_ids == [targets["I"]]
    assert task.unmet_prerequisite_concept_set_ids == []


def test_level_review_tracks_what_learners_see_and_must_supply(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(task_path.read_text() + """- type: reading
  name: read-note
  title: Note
  instructions: Find the name.
  passage: {text: I am Sam.}
  questions:
  - id: who
    question_language: target
    question: {text: Who wrote it?}
    reference_answer: {text: Sam}
- type: perform
  modalities: [listening_speaking, reading_writing]
  scenario:
    title: Greet a classmate
    setting: Introduce yourself.
    turns:
    - {role: classmate, text: Hello.}
    - {role: learner, expect: I am Alex.}
""")
    level_id = audit_checks_module.level_check_id("a1")
    prepared = prepare_audit_check(course, level_id)
    tasks = AuditSequenceValue.model_validate(prepared.content.objects[0].value).tasks
    reading, dialogue = tasks[0].practice
    assert reading.type == "reading" and reading.name == "read-note"
    assert "I am Sam." in reading.evidence and "Who wrote it?" in reading.evidence
    assert "Introduce yourself." in dialogue.evidence and "I am Alex." in dialogue.evidence
    assert "reviewer only" in dialogue.evidence
    assert tasks[0].integrative_modalities == ["listening_speaking", "reading_writing"]
    task_path.write_text(task_path.read_text().replace("Find the name.", "Sam wrote this."))
    assert prepare_audit_check(course, level_id).revision != prepared.revision


@pytest.mark.parametrize("source", ["answer", "question", "choice"])
def test_course_review_indexes_written_input_separately_from_answers(tmp_path: Path, source: str) -> None:
    course = _course(tmp_path)
    path = course.focus_level_dir / "tasks" / "greet.yaml"
    doc = yaml.safe_load(path.read_text())
    answer = {"annotated_text": "[I am](concept:hello) outside."}
    question = {
        "id": "where", "question_language": "target", "response_language": "target",
        "question": {"text": "Where is Sam? Reply as Sam."}, "reference_answer": answer,
    }
    if source == "question":
        question["question"] = {"annotated_text": "Finish Sam’s message. ‘[I am](concept:hello) …’"}
    if source == "choice":
        question.update(response_format="multiple_choice", choices=[answer.copy(), {"text": "I am inside."}])
    doc["lessons"].extend([
        {"type": "reading", "name": "read-note", "title": "Note", "instructions": "Find Sam.",
         "passage": {"text": "Sam is waiting outside."}, "questions": [question]},
        {"type": "writing", "name": "reply", "title": "Reply", "estimated_minutes": 3,
         "prompt": "Reply to Sam. Say where to meet.",
         "support_blocks": [{"id": "message", "annotated_text": "[I am](concept:hello) outside."}]},
    ])
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    check = prepare_audit_check(course, audit_checks_module.course_check_id())
    expected = {"writing_support": [1]}
    if source != "answer":
        expected["reading_question"] = [1]
    context = AuditContext.model_validate(check.content.context)
    assert context.tasks[0].practice_mentions.model_dump(exclude_none=True) == expected


def test_level_review_uses_role_play_goals_instead_of_example_answers(tmp_path: Path) -> None:
    course = _course(tmp_path)
    path = course.focus_level_dir / "tasks" / "greet.yaml"
    path.write_text(path.read_text() + """- type: role_play
  modalities: [listening_speaking]
  role_play:
    title: Meet a neighbor
    setting: You meet outside.
    character_name: Alex
    character_role: neighbor
    opening_question: Are you new here?
    goals: [Introduce yourself., Ask a question.]
    partner_instructions: Give your name when asked.
    example_scenario:
      id: greeting
      turns:
      - {role: interlocutor, text: Are you new here?}
      - role: learner
        expect: I am Sam. What is your name?
        expect_annotated_text: '[I am](concept:hello) Sam. What is your name?'
        achieved_goals: [Introduce yourself., Ask a question.]
""")
    level_id = audit_checks_module.level_check_id("a1")
    prepared = prepare_audit_check(course, level_id)
    task = AuditSequenceValue.model_validate(prepared.content.objects[0].value).tasks[0]
    evidence = task.practice[0].evidence
    assert "Ask a question." in evidence and "Are you new here?" in evidence
    assert "Private partner instructions — reviewer only" in evidence
    assert "I am Sam." not in evidence
    course_review = prepare_audit_check(course, audit_checks_module.course_check_id())
    assert course_review.content.context["tasks"][0]["practice_mentions"] == {"illustrative_reply": [1]}
    path.write_text(path.read_text().replace("Sam.", "Maria."))
    assert prepare_audit_check(course, level_id).revision == prepared.revision


def test_exercise_object_refs_remain_stable_across_insertions(tmp_path: Path) -> None:
    course = _course(tmp_path)
    concepts_path = course.course_dir / "concepts.yaml"
    concepts_path.write_text(
        concepts_path.read_text(encoding="utf-8") + "  - {id: hi, text: Hi}\n",
        encoding="utf-8",
    )
    task_id = "cefr.a1.en.greet"
    check_id = task_check_id("a1", task_id)
    before_refs = [item.object_ref for item in prepare_audit_check(course, check_id).content.objects if item.object == "exercise"]
    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(
        task_path.read_text(encoding="utf-8").replace(
            "  - id: hello-presentation\n",
            "  - id: warm-up\n"
            "    type: presentation\n"
            "    presentation_concepts: [hi]\n"
            "    text: Hi.\n"
            "    annotated_text: '[Hi](concept:hi).'\n"
            "    explanation: Another greeting.\n"
            "  - id: hello-presentation\n",
        ),
        encoding="utf-8",
    )

    after_refs = [item.object_ref for item in prepare_audit_check(course, check_id).content.objects if item.object == "exercise"]
    assert before_refs == ["exercise:a1:cefr.a1.en.greet:hello-presentation"]
    assert after_refs == [
        "exercise:a1:cefr.a1.en.greet:warm-up",
        "exercise:a1:cefr.a1.en.greet:hello-presentation",
    ]


def test_finding_identity_uses_structured_evidence_not_message_wording() -> None:
    finding = {
        "check_id": "course",
        "rule_id": "course.progression",
        "object_ref": "course",
        "message": "The first wording.",
        "evidence": {"task_id": "cefr.a1.en.greet"},
    }

    assert finding_id(finding) == finding_id({**finding, "message": "A clearer explanation of the same concern."})
    assert finding_id(finding) != finding_id({**finding, "evidence": {"task_id": "cefr.a2.en.greet"}})


def test_submission_rejects_only_exact_duplicate_finding_targets(tmp_path: Path) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    exercise_ref = next(item.object_ref for item in prepared.content.objects if item.object == "exercise")

    duplicate = AuditFindingSubmission(
        rule_id="course.exercise.naturalness",
        object_ref=exercise_ref,
        severity="error",
        message="Awkward wording.",
        evidence={"location": "text"},
    )
    with pytest.raises(ValueError, match="rule_id, object_ref, and evidence"):
        submit_audit_result(
            course,
            AuditCheckResult(
                check_id=check_id,
                expected_revision=prepared.revision,
                findings=[duplicate, duplicate.model_copy(update={"message": "Same concern, reworded."})],
            ),
        )

    result = submit_audit_result(
        course,
        AuditCheckResult(
            check_id=check_id,
            expected_revision=prepared.revision,
            findings=[
                duplicate,
                duplicate.model_copy(update={"message": "A separate field is awkward.", "evidence": {"location": "explanation"}}),
            ],
        ),
    )
    assert result["finding_count"] == 2
    assert len({finding_id(item) for item in load_findings(course.course_dir)}) == 2


def test_finding_freshness_prepares_distinct_checks_in_one_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    calls: list[list[str]] = []
    original = audit_checks_module.prepare_audit_checks

    def counted(workspace: CourseWorkspace, check_ids: list[str], **kwargs):
        calls.append(list(check_ids))
        return original(workspace, check_ids, **kwargs)

    monkeypatch.setattr(audit_checks_module, "prepare_audit_checks", counted)
    findings = [
        {"check_id": check_id, "revision": prepared.revision},
        {"check_id": check_id, "revision": "rev_old"},
    ]

    reasons = finding_staleness_reasons(course, findings)

    assert calls == [[check_id]]
    assert reasons[(check_id, prepared.revision)] is None
    assert reasons[(check_id, "rev_old")] == "revision_changed"


@pytest.mark.parametrize("missing_first", [True, False])
def test_missing_findings_keep_one_shared_evidence_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_first: bool,
) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    missing_ids = [f"concept:removed-{index}" for index in range(20)]
    findings = [
        {"check_id": check_id, "revision": prepared.revision},
        {"check_id": check_id, "revision": "old"},
    ]
    missing = [{"check_id": value, "revision": "old"} for value in missing_ids]
    findings = missing + findings if missing_first else findings + missing
    calls = {"inventory": 0, "language": 0, "records": 0, "documents": 0, "concepts": 0}
    get_language = CourseWorkspace.instruction_language.fget

    def language(workspace: CourseWorkspace) -> str:
        calls["language"] += 1
        return get_language(workspace)

    monkeypatch.setattr(CourseWorkspace, "instruction_language", property(language))
    for name, function_name in (
        ("inventory", "_inventory"), ("records", "load_check_records"), ("documents", "_task_documents"),
        ("concepts", "_concept_objects"),
    ):
        original = getattr(audit_checks_module, function_name)

        def counted(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(audit_checks_module, function_name, counted)

    reasons = finding_staleness_reasons(course, findings)

    assert reasons[(check_id, prepared.revision)] is None
    assert reasons[(check_id, "old")] == "revision_changed"
    assert all(reasons[(value, "old")] == "check_missing" for value in missing_ids)
    assert calls == {"inventory": 1, "language": 1, "records": 1, "documents": 1, "concepts": 1}
    with pytest.raises(KeyError, match="Unknown Concept"):
        audit_checks_module.prepare_audit_checks(course, [check_id, missing_ids[0]])


def test_scoped_findings_filter_before_resolving_freshness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    course = _course(tmp_path)
    check_id = task_check_id("a1", "cefr.a1.en.greet")
    prepared = prepare_audit_check(course, check_id)
    finding = {
        "check_id": check_id, "revision": prepared.revision,
        "rule_id": "course.task.outcome", "object_ref": "task:cefr.a1.en.greet",
        "message": "Review the outcome.", "severity": "warn",
    }
    unrelated = {**finding, "check_id": "concept:removed", "revision": "old"}
    monkeypatch.setattr(audit_checks_module, "load_findings", lambda _path: [finding, unrelated])
    original = audit_checks_module.finding_staleness_reasons
    calls = []

    def freshness(workspace, findings):
        calls.append(list(findings))
        return original(workspace, findings)

    monkeypatch.setattr(audit_checks_module, "finding_staleness_reasons", freshness)
    selected = audit_checks_module.load_issues(course, check_ids=[check_id])
    assert len(selected) == 1
    assert selected[0].details["stale"] is False
    assert calls == [[finding]]
    assert audit_checks_module.load_issues(course, check_ids=[]) == []
    assert calls[-1] == []
    all_issues = audit_checks_module.load_issues(course)
    assert len(all_issues) == 2
    assert all_issues[1].details["stale_reason"] == "check_missing"


def test_skill_cluster_is_one_course_wide_check(tmp_path: Path) -> None:
    course = _course(tmp_path)
    _write(course.course_dir / "a2" / "tasks.yaml", "tasks: []\n")
    course = CourseWorkspace(course.course_dir, focus="a1")

    check_ids = check_ids_for_scope(course, "skill_cluster", levels=("a1", "a2"))
    prepared = prepare_audit_check(course, check_ids[0])
    cluster = next(item for item in prepared.content.objects if item.object == "skill_cluster")

    assert check_ids == ["skill_cluster"]
    assert cluster.object_ref == "skill_cluster"
    assert cluster.value["course"] == "cefr"
    assert cluster.value["skill_keys"]


def test_batch_submission_validates_all_results_before_persisting(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_id = task_check_id("a1", "cefr.a1.en.greet")
    pack_id = vocab_pack_check_id("a1", "extra-words")
    task = prepare_audit_check(course, task_id)

    with pytest.raises(ValueError, match="stale"):
        submit_audit_results(
            course,
            [
                AuditCheckResult(check_id=task_id, expected_revision=task.revision),
                AuditCheckResult(check_id=pack_id, expected_revision="rev_stale"),
            ],
        )

    assert load_findings(course.course_dir) == []
    assert load_check_records(course.course_dir) == []


def test_clear_legacy_inventory_findings_requires_retired_identity_and_exact_revision(tmp_path: Path) -> None:
    course = _course(tmp_path)
    current = check_ids_for_scope(course, "concept")[0]
    path = course.course_dir / "audits" / "findings.yaml"
    retired = {"check_id": "concept:former", "revision": "rev_old", "scope": "concept"}
    live = {**retired, "check_id": current}
    _write(path, yaml.safe_dump([retired, live]))

    def clear(key: str, revision: str = "rev_old"):
        return clear_audit_results(course.course_dir, [AuditResultRevision(check_id=key, expected_revision=revision)])

    with pytest.raises(ValueError, match="has changed"):
        clear("concept:former", "rev_unrelated")
    with pytest.raises(ValueError, match="No persisted"):
        clear(current)
    with pytest.raises(ValueError, match="No persisted"):
        clear("concept:unknown")
    assert load_findings(course.course_dir) == [retired, live]
    assert clear("concept:former").cleared_finding_count == 1
    assert load_findings(course.course_dir) == [live]
    assert load_check_records(course.course_dir) == []


def test_selected_result_clear_is_revision_checked_and_batch_atomic(tmp_path: Path) -> None:
    course = _course(tmp_path)
    task_id = task_check_id("a1", "cefr.a1.en.greet")
    pack_id = vocab_pack_check_id("a1", "extra-words")
    task = prepare_audit_check(course, task_id)
    pack = prepare_audit_check(course, pack_id)
    submit_audit_results(
        course,
        [
            AuditCheckResult(check_id=task_id, expected_revision=task.revision),
            AuditCheckResult(check_id=pack_id, expected_revision=pack.revision),
        ],
    )

    with pytest.raises(ValueError, match="has changed"):
        clear_audit_results(
            course.course_dir,
            [
                AuditResultRevision(check_id=task_id, expected_revision=task.revision),
                AuditResultRevision(check_id=pack_id, expected_revision="rev_stale"),
            ],
        )

    assert {record["check_id"] for record in load_check_records(course.course_dir)} == {task_id, pack_id}

    cleared = clear_audit_results(
        course.course_dir,
        [AuditResultRevision(check_id=task_id, expected_revision=task.revision)],
    )

    assert cleared.model_dump() == {
        "cleared_result_count": 1,
        "cleared_finding_count": 0,
        "cleared_override_count": 0,
    }
    assert [record["check_id"] for record in load_check_records(course.course_dir)] == [pack_id]


def test_review_rendering_versions_task_walkthrough_without_changing_concept_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    course = _course(tmp_path)
    ids = {scope: check_ids_for_scope(course, scope)[0] for scope in ("task", "vocab_pack", "concept")}
    before = {scope: prepare_audit_check(course, key) for scope, key in ids.items()}
    render = audit_checks_module.preview_exercise

    def changed_review(exercise, **kwargs):
        return render(exercise, **kwargs).model_copy(update={"title": "Updated presentation view"})

    monkeypatch.setattr(audit_checks_module, "preview_exercise", changed_review)
    after = {scope: prepare_audit_check(course, key) for scope, key in ids.items()}
    assert before["concept"].revision == after["concept"].revision
    assert all("review_markdown" not in obj.model_dump() for obj in after["concept"].content.objects)
    assert before["task"].revision != after["task"].revision
    assert "# Vocab Pack" in (after["vocab_pack"].content.objects[0].review_markdown or "")


def test_pack_introduction_is_previewed_and_versioned(tmp_path: Path) -> None:
    course = _course(tmp_path)
    check_id = vocab_pack_check_id("a1", "extra-words")
    before = prepare_audit_check(course, check_id)
    assert "introduction" not in before.content.objects[0].value
    assert "**Introduction:**" not in before.content.objects[0].review_markdown
    path = course.course_dir / "a1" / "vocab_packs" / "extra-words.yaml"
    path.write_text(path.read_text() + "introduction: Choose the [first] greeting.\n")
    refreshed = CourseWorkspace(course.course_dir, focus="a1")
    after = prepare_audit_check(refreshed, check_id)
    assert after.revision != before.revision
    obj = VocabPackAuditObject.model_validate(after.content.objects[0].model_dump())
    assert obj.value.introduction == "Choose the [first] greeting."
    markdown = obj.review_markdown or ""
    assert markdown.index(r"**Introduction:** Choose the \[first\] greeting.") < markdown.index("### Presentation")
    with pytest.raises(ValueError, match="stale"):
        submit_audit_result(refreshed, AuditCheckResult(check_id=check_id, expected_revision=before.revision))


def test_audit_freshness_issues_and_retired_scope_filtering(tmp_path: Path) -> None:
    course = _course(tmp_path)
    initial = audit_freshness_issues(course)
    assert {issue.rule for issue in initial} == {"audit-check-pending"}
    assert {issue.location for issue in initial} == {
        task_check_id("a1", "cefr.a1.en.greet"),
        vocab_pack_check_id("a1", "extra-words"),
    }

    t_check = prepare_audit_check(course, task_check_id("a1", "cefr.a1.en.greet"))
    p_check = prepare_audit_check(course, vocab_pack_check_id("a1", "extra-words"))
    submit_audit_results(
        course,
        [
            AuditCheckResult(check_id=t_check.check_id, expected_revision=t_check.revision),
            AuditCheckResult(check_id=p_check.check_id, expected_revision=p_check.revision),
        ],
    )
    assert audit_freshness_issues(course) == []

    # Legacy retired check scopes in persisted files are ignored cleanly.
    results_path = course.course_dir / "audits" / "results.jsonl"
    results_path.write_text(
        results_path.read_text(encoding="utf-8")
        + '{"check_id":"exercise:a1:cefr.a1.en.greet:hello-presentation","revision":"rev_old","scope":"exercise"}\n',
        encoding="utf-8",
    )
    findings_path = course.course_dir / "audits" / "findings.yaml"
    findings_path.write_text(
        "- check_id: exercise:a1:cefr.a1.en.greet:hello-presentation\n  rule_id: course.exercise.naturalness\n  severity: error\n  message: Old retired finding.\n",
        encoding="utf-8",
    )
    assert all(not r["check_id"].startswith("exercise:") for r in load_check_records(course.course_dir))
    assert load_findings(course.course_dir) == []

    # Editing task prose turns the consolidated task walkthrough stale.
    task_path = course.focus_level_dir / "tasks" / "greet.yaml"
    task_path.write_text(task_path.read_text().replace("introduce yourself", "greet a neighbor"))
    stale = audit_freshness_issues(course)
    assert len(stale) == 1
    assert stale[0].rule == "audit-check-stale"
    assert stale[0].location == t_check.check_id


@pytest.mark.parametrize("taught_earlier", [True, False])
def test_course_health_preserves_prior_level_teaching_for_synthetic_audit_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taught_earlier: bool,
) -> None:
    root = tmp_path / "courses" / "closure"
    track = root / "en"
    documents = {
        root / "course.yaml": {
            "course_id": "closure", "name": "Closure", "default_track": "en",
            "default_level": "a1", "tracks": {"en": {"language": "en"}},
            "instruction_language": "fr", "exercise_source": "course",
        },
        track / "concepts.yaml": {
            "course": "closure", "language": "en", "concept_sets": [{
                "name": "Words", "kind": "lexical",
                "concepts": [{"id": ref, "text": ref, "sense": f"fixture word {ref}"} for ref in "abcdefghijkl"],
            }],
        },
    }
    for level, task_name, targets, use in [
        ("a1", "foundation", "aijk" if taught_earlier else "lijk", None),
        ("a2", "reuse", "bcde", "a"),
        ("a2", "reteach", "afgh", None),
    ]:
        task_id = f"closure.{level}.{task_name}"
        index = documents.setdefault(track / level / "tasks.yaml", {"tasks": []})
        index["tasks"].append(task_id)
        exercises = [{"type": "utterance", "id": ref, "annotated_text": f"[{ref}](concept:{ref})"} for ref in targets]
        if use:
            exercises.append({"type": "utterance", "id": "reuse", "annotated_text": f"[{use}](concept:{use})"})
        # Real source basenames intentionally differ from full task IDs, as in CEFR.
        documents[track / level / "tasks" / f"{task_name}.yaml"] = {
            "task": task_id, "outcome": "Use familiar words.",
            "lessons": [
                {"type": "core", "title": targets[0], "concepts": list(targets), "exercises": exercises},
                {"type": "perform", "modalities": ["reading_writing"], "scenario": {
                    "title": "Use familiar words", "turns": [
                        {"role": "learner", "expect_annotated_text": f"[{ref}](concept:{ref})"} for ref in targets[:3]
                    ],
                }},
            ],
        }
    for path, document in documents.items():
        _write(path, yaml.safe_dump(document, sort_keys=False))
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(root.parent))
    course = CourseWorkspace(track, focus="a2")
    if not taught_earlier:
        # Inventory membership or later reteaching must not waive a real cycle.
        with pytest.raises(LessonScheduleError):
            prepare_audit_check(course, audit_checks_module.course_check_id())
        assert any(issue.rule == "task-lesson-order-cycle" for issue in course.issues(scope="focus"))
        return
    prepared = prepare_audit_check(course, audit_checks_module.course_check_id())
    assert [task["task"] for task in prepared.content.context["tasks"]] == [
        "closure.a1.foundation", "closure.a2.reuse", "closure.a2.reteach",
    ]
    targets = {item["text"]: item["id"] for item in prepared.content.context["targets"]}
    reuse = prepared.content.context["tasks"][1]
    assert targets["a"] not in reuse["core_target_ids"]
    assert reuse["practice_mentions"] == {
        "core_utterance": sorted(targets[key] for key in "abcde"),
        "perform_reply": sorted(targets[key] for key in "bcd"),
    }
    for check_id in (audit_checks_module.course_check_id(), audit_checks_module.level_check_id("a2")):
        check = prepare_audit_check(course, check_id)
        submit_audit_result(course, AuditCheckResult(check_id=check_id, expected_revision=check.revision))
    health = check_course_health("closure", level="a2", track="en")
    assert health["validation_summary"]["ERROR"] == 0
    assert health["audit_debt"]["not_checked_count"] > 0


@pytest.mark.parametrize("scope", ["task", "vocab_pack"])
def test_open_background_needs_exact_explicit_review_and_cannot_hide_errors(tmp_path: Path, scope: str) -> None:
    course = _course(tmp_path)
    metadata = course.course_dir.parent / "course.yaml"
    metadata.write_text(metadata.read_text() + "validation: {closure: open}\n")
    check_id = task_check_id("a1", "cefr.a1.en.greet") if scope == "task" else vocab_pack_check_id("a1", "extra-words")
    path = course.course_dir / "a1" / ("tasks/greet.yaml" if scope == "task" else "vocab_packs/extra-words.yaml")
    path.write_text(path.read_text().replace("text: I am.", "text: Today I am here.")
                    .replace("[I am](concept:hello).", "Today [I am](concept:hello) here."))
    course = CourseWorkspace(course.course_dir, focus="a1")
    check = prepare_audit_check(course, check_id)
    background = check.content.context["open_background"]
    assert [span["text"].strip(" .") for span in background] == ["Today", "here"]
    review = check.content.context["annotation_reviews"][background[0]["material"]]
    assert [issue["code"] for issue in review["validation_issues"]] == ["uncovered_text"] * 2

    def result(spans):
        return AuditCheckResult(check_id=check_id, expected_revision=check.revision, reviewed_background=spans)

    with pytest.raises(ValueError, match="valid selected annotation"):
        submit_audit_result(course, result([]))
    for spans in (background[:-1], [background[0]] * 2, [dict(background[0], start=2), background[1]],
                  [dict(background[0], material="other"), background[1]], [dict(background[0], text="wrong"), background[1]]):
        with pytest.raises(ValueError, match="every open-course span"):
            submit_audit_result(course, result(spans))

    def invalid(modification):
        damaged = check.model_copy(deep=True)
        damaged.content.context["annotation_reviews"][background[0]["material"]].update(modification)
        with pytest.raises(ValueError, match="valid selected annotation"):
            audit_checks_module._validated_submission(course, result(background), timestamp="now", prepared=damaged)

    invalid({"facts_status": "stale"})
    invalid({"validation_issues": [{"code": "unprepared_concept"}, {"code": "uncovered_text"}]})
    submit_audit_result(course, result(list(reversed(background))))
    assert load_check_records(course.course_dir)[0]["reviewed_background_count"] == 2
    assert prepare_audit_check(course, check_id).status == "clean"
    metadata.write_text(metadata.read_text().replace("closure: open", "closure: strict"))
    strict_course = CourseWorkspace(course.course_dir, focus="a1")
    strict = prepare_audit_check(strict_course, check_id)
    assert "open_background" not in strict.content.context and strict.status == "stale"
    with pytest.raises(ValueError, match="stale"):
        submit_audit_result(strict_course, result(background))
    with pytest.raises(ValueError, match="every open-course span"):
        submit_audit_result(strict_course, AuditCheckResult(
            check_id=check_id, expected_revision=strict.revision, reviewed_background=background,
        ))
