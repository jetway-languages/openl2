import asyncio
from pathlib import Path

from mcp.types import CallToolResult
from openl2.mcp.schema_contracts import client_input_schema_size

import pytest
from partial_inventory import require_full_closure
import yaml

from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result
from openl2.courses.concept_occurrences import ConceptOccurrence, resolve_occurrence
from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.task_files import load_level_tasks, task_document_payload, TaskDocument, preserve_exercise_occurrences
from openl2.courses.task_material_text import parse_annotated_text, build_context_concept_catalog
from openl2.courses.task_validation import validate_task_files
from openl2.courses.workspace import CourseWorkspace
from openl2.courses.viewer.builder import _material_turn_nodes
from openl2.courses.operations import SetTurnOccurrencesOp
from openl2.plugins.jetway.sync import _validate_publication_readiness, collect_level_learning_tasks

ANNOTATED = '[Ich habe](concept:finite) [heute](concept:today) [gelesen](concept:part).'
OCCURRENCE = {'concept_ref': 'concept:past', 'segments': [
    {'start': 0, 'end': 8, 'text': 'Ich habe'}, {'start': 15, 'end': 22, 'text': 'gelesen'},
]}


def occurrence_course(tmp_path: Path, *, annotated: str = ANNOTATED, occurrence: dict | None = OCCURRENCE) -> Path:
    root = tmp_path / 'cefr'
    track = root / 'de'
    level = track / 'a1'
    (level / 'tasks').mkdir(parents=True)
    files = {
        # This transport fixture supplies a surface model for its morphology.
        root / 'course.yaml': dict(validation={"closure": "open"}, course_id='cefr', name='CEFR', framework_id='cefr', default_track='de', default_level='a1', tracks={'de': {'language': 'de'}}),
        track / 'concepts.yaml': dict(course='cefr', language='de', concept_sets=[
            {'name': 'Past', 'kind': 'skill', 'skill': {'type': 'construction'}, 'concepts': [
                {'id': 'past', 'text': 'ich habe <participle>', 'decomposition': '[ich habe](concept:finite) <participle>'},
                {'id': 'finite', 'text': 'ich habe'},
            ]},
            {'name': 'Participles', 'kind': 'skill', 'skill': {'type': 'morphology'}, 'concepts': [{'id': 'part', 'text': 'gelesen'}]},
            {'name': 'participle', 'concept_sets': [{'name': 'Participles'}]},
            {'name': 'Time', 'kind': 'lexical', 'concepts': [{'id': 'today', 'text': 'heute', 'sense': 'today', 'pos': 'adverb'}]},
        ]),
        track / 'slot_types.yaml': {'slot_types': {'participle': {'concept_sets': ['Participles']}}},
        level / 'tasks.yaml': {'tasks': ['cefr.a1.de.read']},
        level / 'tasks' / 'read.yaml': {'task': 'cefr.a1.de.read', 'outcome': 'Say what you read.', 'lessons': [
            {'type': 'core', 'title': 'Ich habe gelesen.', 'concepts': ['past', 'finite', 'today', 'part'], 'exercises': [
                {'type': 'presentation', 'id': 'read-example', 'presentation_concepts': ['past', 'finite', 'today', 'part'], 'annotated_text': annotated,
                 'explanation': 'Use the auxiliary and participle together.', **({'concept_occurrences': [occurrence]} if occurrence else {})},
            ]},
            {'type': 'perform', 'scenario': {'title': 'Tell a friend', 'turns': [
                {'role': 'learner', 'expect_annotated_text': '[Ich habe [gelesen](concept:part)](concept:past).'},
                {'role': 'partner', 'annotated_text': '[Heute](concept:today).'},
                {'role': 'learner', 'expect_annotated_text': '[Ich habe [gelesen](concept:part)](concept:past).'},
            ]}},
        ]},
    }
    for path, payload in files.items():
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return level


def check_reviewed_fixture(level: Path) -> None:
    workspace = CourseWorkspace(level.parent, focus="a1", language="de")
    with pytest.raises(ValueError, match="course.audit_check_pending"):
        _validate_publication_readiness(workspace)
    check = prepare_audit_check(workspace, "task:a1:cefr.a1.de.read")
    submit_audit_result(workspace, AuditCheckResult(check_id=check.check_id, expected_revision=check.revision))
    _validate_publication_readiness(workspace)


def test_discontinuous_occurrence_roundtrips_and_exports(tmp_path: Path) -> None:
    level = occurrence_course(tmp_path)
    assert validate_task_files(resolve_level_context(level)) == []
    check_reviewed_fixture(level)
    document = load_level_tasks(level).tasks[0].document
    saved = task_document_payload(document)['lessons'][0]['exercises'][0]['concept_occurrences']
    assert saved[0]['segments'] == OCCURRENCE['segments']
    compiled = compile_level_export(level)
    source = next(concept for concept in compiled.tasks[0].concepts if concept.concept == 'ich habe <participle>').sources[0]
    assert source.surface == 'Ich habe gelesen'
    tasks = collect_level_learning_tasks(compiled)
    template = tasks[0]['lessons'][0]['exercise_templates'][0]
    assert template['concept_occurrences'] == saved


def test_task_review_keeps_omitted_words_outside_occurrence_coverage(tmp_path: Path) -> None:
    level = occurrence_course(tmp_path, annotated="Ich habe heute [gelesen](concept:part).")
    workspace = CourseWorkspace(level.parent, focus="a1", language="de")
    check = prepare_audit_check(workspace, "task:a1:cefr.a1.de.read")
    issues = check.content.context["annotation_reviews"]["read-example"]["validation_issues"]
    assert any(issue["code"] == "uncovered_text" and "heute" in issue["message"] for issue in issues)
    with pytest.raises(ValueError, match="valid selected annotation"):
        submit_audit_result(workspace, AuditCheckResult(check_id=check.check_id, expected_revision=check.revision))


def test_occurrence_fixed_word_coverage_reaches_task_review(tmp_path: Path) -> None:
    level = occurrence_course(tmp_path, annotated=ANNOTATED.replace('[Ich habe](concept:finite)', 'Ich habe'))
    issues = validate_task_files(resolve_level_context(level))
    assert not [issue for issue in issues if issue.rule in {'task-text-unannotated-span', 'task-annotation-gap'}]
    check_reviewed_fixture(level)
    require_full_closure(tmp_path / "cefr")
    strict = {issue.rule for issue in validate_task_files(resolve_level_context(level))}
    assert "task-derivation-dependency_analysis_missing" in strict
    assert "task-text-unannotated-span" not in strict


@pytest.mark.parametrize('segments', [
    [{'start': 0, 'end': 8, 'text': 'Ich hatte'}, {'start': 15, 'end': 22, 'text': 'gelesen'}],
    [{'start': 0, 'end': 7, 'text': 'Ich hab'}, {'start': 15, 'end': 22, 'text': 'gelesen'}],
    [{'start': 15, 'end': 22, 'text': 'gelesen'}, {'start': 0, 'end': 8, 'text': 'Ich habe'}],
    [{'start': 0, 'end': 8, 'text': 'Ich habe'}, {'start': 7, 'end': 8, 'text': 'e'}],
])
def test_occurrence_rejects_stale_cut_reordered_or_overlapping_segments(segments: list[dict]) -> None:
    with pytest.raises(ValueError):
        occurrence = ConceptOccurrence(concept_ref='concept:past', segments=segments)
        resolve_occurrence(parse_annotated_text(ANNOTATED), occurrence)


def test_occurrence_can_select_complete_children_inside_a_larger_construction() -> None:
    nodes = parse_annotated_text('[[I](concept:subject) [go](concept:go)](concept:finite) [to [work](concept:work)](concept:destination).')
    occurrence = ConceptOccurrence(concept_ref='concept:commute', segments=[{'start': 2, 'end': 12, 'text': 'go to work'}])
    selected, surface = resolve_occurrence(nodes, occurrence)
    assert surface.text == 'go to work'
    assert selected.children[0].ref == 'concept:go'
    # The same path must still reject a cut through a leaf word.
    with pytest.raises(ValueError, match='must not cut'):
        resolve_occurrence(nodes, ConceptOccurrence(concept_ref='concept:bad', segments=[{'start': 3, 'end': 4, 'text': 'o'}]))


@pytest.mark.parametrize(('annotated', 'occurrence', 'rule'), [
    (ANNOTATED.replace('[heute](concept:today)', 'heute'), OCCURRENCE, 'task-text-unannotated-span'),
    (ANNOTATED.replace('Ich habe', 'Ich sind'), {**OCCURRENCE, 'segments': [{'start': 0, 'end': 8, 'text': 'Ich sind'}, OCCURRENCE['segments'][1]]}, 'task-pattern-realization-mismatch'),
])
def test_source_does_not_hide_gap_or_relax_template_and_provider_checks(tmp_path: Path, annotated: str, occurrence: dict, rule: str) -> None:
    level = occurrence_course(tmp_path, annotated=annotated, occurrence=occurrence)
    require_full_closure(tmp_path / "cefr")
    issues = validate_task_files(resolve_level_context(level))
    assert rule in {issue.rule for issue in issues}
    with pytest.raises(ValueError):
        _validate_publication_readiness(CourseWorkspace(level.parent, focus='a1', language='de'))


def test_mcp_occurrences_prepare_preview_apply_and_preserve_fields(tmp_path: Path, monkeypatch, mcp_server) -> None:
    level = occurrence_course(tmp_path, occurrence=None)
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(tmp_path))
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setenv('OPENL2_MCP_AUTO_AUDIT', '0')
    manager = mcp_server._tool_manager

    def call(name: str, **args):
        result = asyncio.run(manager.call_tool(name, {'course': 'cefr', 'track': 'de', 'level': 'a1', **args}, context=None, convert_result=True))
        assert isinstance(result, CallToolResult)
        assert not result.isError, result
        return result.structuredContent

    operation = {'op': 'set_exercise_occurrences', 'lesson': {'task_id': 'cefr.a1.de.read', 'type': 'core'},
                 'exercise_id': 'read-example', 'concept_occurrences': [OCCURRENCE]}
    path = level / 'tasks/read.yaml'
    before = path.read_bytes()
    batch = call('prepare_refactor_occurrences', operations=[operation])['batch_id']
    preview = call('apply_refactor_batch', batch_ids=[batch])
    assert preview['ok'], preview
    assert path.read_bytes() == before
    applied = call('apply_refactor_batch', batch_ids=[batch], mode='apply', preview_token=preview['preview_token'])
    assert applied['ok'], applied
    after = yaml.safe_load(path.read_text())
    occurrences = after['lessons'][0]['exercises'][0].pop('concept_occurrences')
    assert occurrences[0]['segments'] == OCCURRENCE['segments']
    # Canonical serialization may render friendly references differently;
    # introductions, explanations and unrelated lessons must remain unchanged.
    assert after['lessons'][0]['exercises'][0]['explanation'] == 'Use the auxiliary and participle together.'
    assert after['lessons'][1] == yaml.safe_load(before)['lessons'][1]
    assert client_input_schema_size(manager._tools['prepare_refactor_occurrences'].parameters) < 5000
    preserved = call('prepare_refactor_exercises', operations=[{
        'op': 'replace_lesson_exercise', 'lesson': operation['lesson'], 'exercise_id': 'read-example',
        'exercise': after['lessons'][0]['exercises'][0],
    }])['batch_id']
    again = call('apply_refactor_batch', batch_ids=[preserved])
    assert again['ok'], again
    call('apply_refactor_batch', batch_ids=[preserved], mode='apply', preview_token=again['preview_token'])
    assert yaml.safe_load(path.read_text())['lessons'][0]['exercises'][0]['concept_occurrences'] == occurrences
    result = asyncio.run(manager.call_tool('inspect_concept', {'course': 'cefr', 'track': 'de', 'concept_ref': 'past', 'levels': ['a1'], 'limit': 100}, context=None, convert_result=True))
    assert not result.isError, result
    concept = result.structuredContent
    compiled_evidence = [item for item in concept['evidence'] if item['kind'] == 'compiled_template']
    assert compiled_evidence and compiled_evidence[0]['template']['concept_occurrences'][0]['segments'] == OCCURRENCE['segments']
    inspected = call('inspect_task_arc', task_id='cefr.a1.de.read')
    assert inspected['document']['lessons'][0]['exercises'][0]['concept_occurrences'][0]['segments'] == OCCURRENCE['segments']
    whole = call('prepare_refactor_lessons', operations=[{
        'op': 'replace_task_lessons', 'task_id': 'cefr.a1.de.read', 'lessons': after['lessons'],
    }])['batch_id']
    whole_preview = call('apply_refactor_batch', batch_ids=[whole])
    assert whole_preview['ok'], whole_preview
    whole_apply = call('apply_refactor_batch', batch_ids=[whole], mode='apply', preview_token=whole_preview['preview_token'])
    assert whole_apply['ok'], whole_apply
    assert yaml.safe_load(path.read_text())['lessons'][0]['exercises'][0]['concept_occurrences'] == occurrences
    invalid = {**operation, 'concept_occurrences': [{**OCCURRENCE, 'segments': [{'start': 0, 'end': 8, 'text': 'bad'}]}]}
    bad_batch = call('prepare_refactor_occurrences', operations=[invalid])['batch_id']
    saved = path.read_bytes()
    rejected = call('apply_refactor_batch', batch_ids=[bad_batch])
    assert not rejected['ok']
    assert path.read_bytes() == saved
    stale = call('apply_refactor_batch', batch_ids=[batch])
    path.write_text(path.read_text().replace('Say what you read.', 'Describe your reading.'))
    result = call('apply_refactor_batch', batch_ids=[batch], mode='apply', preview_token=stale['preview_token'])
    assert not result['ok']


def perform_occurrence_course(tmp_path: Path, role: str = "learner") -> Path:
    level = occurrence_course(tmp_path)
    path = level / "tasks/read.yaml"
    payload = yaml.safe_load(path.read_text())
    turn = {"role": role, "expect_annotated_text" if role == "learner" else "annotated_text": ANNOTATED,
            "concept_occurrences": [OCCURRENCE]}
    if role == "learner":
        payload["lessons"][1]["scenario"]["turns"].insert(0, {"role": "partner", "annotated_text": "[Heute](concept:today)."})
    payload["lessons"][1]["scenario"]["turns"].insert(0, turn)
    payload["lessons"][1]["introduction"] = "Tell a friend what you read today."
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return level


@pytest.mark.parametrize("role", ["learner", "partner"])
def test_perform_occurrences_validate_and_view_actual_segments(tmp_path: Path, role: str) -> None:
    level = perform_occurrence_course(tmp_path, role)
    context = resolve_level_context(level)
    assert validate_task_files(context) == []
    check_reviewed_fixture(level)
    document = load_level_tasks(level).tasks[0].document
    turn = task_document_payload(document)["lessons"][1]["scenario"]["turns"][0]
    assert turn["concept_occurrences"][0]["segments"] == OCCURRENCE["segments"]
    catalog = build_context_concept_catalog(context)
    view = _material_turn_nodes([turn], catalog)[0]
    past_ref = turn["concept_occurrences"][0]["concept_ref"]
    assert [(span.start, span.end, span.surface) for span in view.annotations if span.ref == past_ref] == [(0, 8, "Ich habe"), (15, 22, "gelesen")]
    if role == "learner":
        compiled = compile_level_export(level)
        sources = next(c for c in compiled.tasks[0].concepts if c.concept == "ich habe <participle>").sources
        occurrence_sources = [source for source in sources if source.source_kind == "scenario" and source.concept_occurrences]
        assert occurrence_sources
        assert occurrence_sources[0].surface == "Ich habe gelesen"
        assert occurrence_sources[0].text == "Ich habe heute gelesen."


@pytest.mark.parametrize("role", ["learner", "partner"])
@pytest.mark.parametrize(("replacement", "rule"), [
    (("[heute](concept:today)", "heute"), "task-text-unannotated-span"),
])
def test_perform_occurrences_do_not_hide_bare_gap_or_wrong_provider(tmp_path: Path, role: str, replacement: tuple[str, str], rule: str) -> None:
    level = perform_occurrence_course(tmp_path, role)
    require_full_closure(tmp_path / "cefr")
    path = level / "tasks/read.yaml"
    payload = yaml.safe_load(path.read_text())
    turn = payload["lessons"][1]["scenario"]["turns"][0]
    field = "expect_annotated_text" if role == "learner" else "annotated_text"
    turn[field] = turn[field].replace(*replacement)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    assert rule in {issue.rule for issue in validate_task_files(resolve_level_context(level))}


def test_perform_replacement_preserves_membership_and_guards_changed_turn(tmp_path: Path) -> None:
    level = perform_occurrence_course(tmp_path)
    document = load_level_tasks(level).tasks[0].document
    lessons = task_document_payload(document)["lessons"]
    turn = lessons[1]["scenario"]["turns"][0]
    expected = turn.pop("concept_occurrences")
    preserve_exercise_occurrences(document, lessons)
    assert turn.pop("concept_occurrences") == expected
    turn["expect_annotated_text"] += "!"
    with pytest.raises(ValueError, match="Clear or replace Perform occurrences"):
        preserve_exercise_occurrences(document, lessons)
    turn["concept_occurrences"] = []
    preserve_exercise_occurrences(document, lessons)
    assert turn["concept_occurrences"] == []
    assert TaskDocument.model_validate({**task_document_payload(document), "lessons": lessons})


def test_mcp_perform_membership_guarded_prepare_preview_apply(tmp_path: Path, monkeypatch, mcp_server) -> None:
    level = perform_occurrence_course(tmp_path)
    path = level / "tasks/read.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["lessons"][1]["scenario"]["turns"][0].pop("concept_occurrences")
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    monkeypatch.setenv("OPENL2_MCP_AUTO_AUDIT", "0")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    manager = mcp_server._tool_manager

    def call(name: str, **args):
        result = asyncio.run(manager.call_tool(name, {"course": "cefr", "track": "de", "level": "a1", **args}, context=None, convert_result=True))
        assert isinstance(result, CallToolResult)
        assert not result.isError, result
        return result.structuredContent

    operation = {"op": "set_turn_occurrences", "task_id": "cefr.a1.de.read", "turn_index": 0,
                 "field": "expect", "expected_text": "Ich habe heute gelesen.", "concept_occurrences": [OCCURRENCE]}
    before = path.read_bytes()
    batch = call("prepare_refactor_occurrences", operations=[operation])["batch_id"]
    preview = call("apply_refactor_batch", batch_ids=[batch])
    assert preview["ok"], preview
    assert path.read_bytes() == before
    applied = call("apply_refactor_batch", batch_ids=[batch], mode="apply", preview_token=preview["preview_token"])
    assert applied["ok"], applied
    inspected = call("inspect_task_arc", task_id="cefr.a1.de.read")
    perform = inspected["document"]["lessons"][1]
    assert perform["introduction"] == "Tell a friend what you read today."
    assert perform["scenario"]["turns"][0]["concept_occurrences"][0]["segments"] == OCCURRENCE["segments"]
    # The older full-lesson input lacks occurrences, and must preserve them.
    lessons = yaml.safe_load(path.read_text())["lessons"]
    lessons[1]["scenario"]["turns"][0].pop("concept_occurrences")
    lessons[0]["exercises"][0].pop("concept_occurrences")
    whole = call("prepare_refactor_lessons", operations=[{"op": "replace_task_lessons", "task_id": operation["task_id"], "lessons": lessons}])["batch_id"]
    preview = call("apply_refactor_batch", batch_ids=[whole])
    assert preview["ok"], preview
    assert call("apply_refactor_batch", batch_ids=[whole], mode="apply", preview_token=preview["preview_token"])["ok"]
    assert yaml.safe_load(path.read_text())["lessons"][1]["scenario"]["turns"][0]["concept_occurrences"]
    # Clear, edit, and restore in one atomic preview supports deliberate text
    # changes without retaining stale membership from the previous turn.
    clear = call("prepare_refactor_occurrences", operations=[{**operation, "concept_occurrences": []}])["batch_id"]
    lessons[1]["scenario"]["turns"][0]["expect_annotated_text"] += "!"
    replacement = call("prepare_refactor_lessons", operations=[{"op": "replace_task_lessons", "task_id": operation["task_id"], "lessons": lessons}])["batch_id"]
    operation["expected_text"] += "!"
    restore = call("prepare_refactor_occurrences", operations=[operation])["batch_id"]
    together = [clear, replacement, restore]
    preview = call("apply_refactor_batch", batch_ids=together)
    assert preview["ok"], preview
    assert call("apply_refactor_batch", batch_ids=together, mode="apply", preview_token=preview["preview_token"])["ok"]
    for change in ({"turn_index": 10}, {"field": "text"}, {"expected_text": "Changed text."}):
        batch = call("prepare_refactor_occurrences", operations=[{**operation, **change}])["batch_id"]
        before = path.read_bytes()
        rejected = call("apply_refactor_batch", batch_ids=[batch])
        assert not rejected["ok"], rejected
        assert path.read_bytes() == before
    assert client_input_schema_size(manager._tools["prepare_refactor_occurrences"].parameters) < 5000
    parsed = SetTurnOccurrencesOp.from_args({key: value for key, value in operation.items() if key != "op"})
    assert parsed.to_args()["expected_text"] == operation["expected_text"]


def listening_occurrence_course(tmp_path: Path) -> Path:
    level = occurrence_course(tmp_path)
    path = level / 'tasks/read.yaml'
    payload = yaml.safe_load(path.read_text())
    payload['lessons'].insert(1, {
        'type': 'listening', 'name': 'reading', 'title': 'Listen to a reader',
        'introduction': 'Listen for the completed activity.',
        'speakers': [{'id': 'reader', 'name': 'Reader', 'voice_gender': 'female'}],
        'cues': [{'id': 'read', 'speaker': 'reader', 'annotated_text': ANNOTATED,
                  'concept_occurrences': [OCCURRENCE]}],
        'comprehension_questions': [{'question': 'When?', 'reference_answer': 'Today.'}],
    })
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return level


def test_listening_occurrences_validate_export_membership_and_view_segments(tmp_path: Path) -> None:
    from openl2.courses.task_annotation_matches import task_review_units

    level = listening_occurrence_course(tmp_path)
    context = resolve_level_context(level)
    assert validate_task_files(context) == []
    source = load_level_tasks(level).tasks[0]
    cue = task_document_payload(source.document)['lessons'][1]['cues'][0]
    assert cue['concept_occurrences'][0]['segments'] == OCCURRENCE['segments']
    review = next(item.unit for item in task_review_units(source) if item.unit.source.lesson_type == 'listening')
    assert review.content.concept_occurrences[0].segments == source.document.lessons[1].cues[0].concept_occurrences[0].segments
    view = _material_turn_nodes([cue], build_context_concept_catalog(context))[0]
    ref = cue['concept_occurrences'][0]['concept_ref']
    assert [(s.start, s.end, s.surface) for s in view.annotations if s.ref == ref] == [(0, 8, 'Ich habe'), (15, 22, 'gelesen')]
    lesson = collect_level_learning_tasks(compile_level_export(level))[0]['lessons'][1]
    assert ref.removeprefix('concept:') in lesson['concept_keys']
    # Runtime cues remain plain text; source/lesson membership is the boundary.
    assert lesson['listening']['cues'] == [{'id': 'read', 'speaker': 'reader', 'text': 'Ich habe heute gelesen.'}]


@pytest.mark.parametrize('change', ['gap', 'provider', 'unknown', 'stale'])
def test_listening_occurrences_reject_invalid_membership(tmp_path: Path, change: str) -> None:
    level = listening_occurrence_course(tmp_path)
    require_full_closure(tmp_path / "cefr")
    path = level / 'tasks/read.yaml'
    payload = yaml.safe_load(path.read_text())
    cue = payload['lessons'][1]['cues'][0]
    if change == 'gap':
        cue['annotated_text'] = ANNOTATED.replace('[heute](concept:today)', 'heute')
    elif change == 'provider':
        cue['annotated_text'] = ANNOTATED.replace('concept:part', 'concept:today')
    elif change == 'unknown':
        cue['concept_occurrences'][0]['concept_ref'] = 'concept:missing'
    else:
        cue['concept_occurrences'][0]['segments'][0]['text'] = 'Ich sind'
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    assert any(issue.severity == 'ERROR' for issue in validate_task_files(resolve_level_context(level)))


def test_mcp_batch_inserts_reading_and_writing_without_changing_spoken_lesson(tmp_path: Path, monkeypatch, mcp_server) -> None:
    level = occurrence_course(tmp_path)
    path = level / "tasks/read.yaml"
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    manager = mcp_server._tool_manager

    def call(name, **args):
        request = {"course": "cefr", "track": "de", "level": "a1", **args}
        result = asyncio.run(manager.call_tool(name, request, context=None, convert_result=True))
        assert not result.isError, result
        return result.structuredContent

    reading = {
        "type": "reading", "name": "note", "title": "A short update", "instructions": "Read the note.",
        "passage": {"annotated_text": ANNOTATED, "concept_occurrences": [OCCURRENCE]},
        "questions": [{"id": "when", "question_language": "instruction", "response_language": "instruction",
                       "question": {"text": "When did the reader finish?"}, "reference_answer": {"text": "Today."}}],
    }
    writing = {"type": "writing", "name": "reply", "title": "Reply to a reader", "prompt": "Say when you read."}
    before = path.read_bytes()
    op = {"op": "replace_media_lesson", "task_id": "cefr.a1.de.read", "insert": True}
    batch = call("prepare_refactor_media_lessons", operations=[
        {**op, "lesson_index": 1, "lesson": reading},
        {**op, "lesson_index": 3, "lesson": writing},
    ])["batch_id"]
    preview = call("apply_refactor_batch", batch_ids=[batch])
    assert preview["ok"], preview
    assert path.read_bytes() == before
    assert call("apply_refactor_batch", batch_ids=[batch], mode="apply", preview_token=preview["preview_token"])["ok"]
    lessons = yaml.safe_load(path.read_text())["lessons"]
    assert [item["type"] for item in lessons] == ["core", "reading", "perform", "writing"]
    assert lessons[1]["passage"]["concept_occurrences"][0]["segments"] == OCCURRENCE["segments"]
    assert lessons[3]["prompt"] == writing["prompt"]
    assert client_input_schema_size(manager._tools["prepare_refactor_media_lessons"].parameters) < 5000


def test_mcp_listening_occurrences_preserve_omission_and_guard_edits(tmp_path: Path, monkeypatch, mcp_server) -> None:
    level = listening_occurrence_course(tmp_path)
    path = level / 'tasks/read.yaml'
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(tmp_path))
    monkeypatch.setenv('OPENL2_MCP_AUTO_AUDIT', '0')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    manager = mcp_server._tool_manager

    def call(name, **args):
        result = asyncio.run(manager.call_tool(name, {'course': 'cefr', 'track': 'de', 'level': 'a1', **args}, context=None, convert_result=True))
        assert not result.isError, result
        return result.structuredContent

    lesson = yaml.safe_load(path.read_text())['lessons'][1]
    lesson['cues'][0].pop('concept_occurrences')
    op = {'op': 'replace_media_lesson', 'task_id': 'cefr.a1.de.read', 'lesson_index': 1, 'lesson': lesson}
    before = path.read_bytes()
    batch = call('prepare_refactor_media_lessons', operations=[op])['batch_id']
    preview = call('apply_refactor_batch', batch_ids=[batch])
    assert preview['ok'], preview
    assert path.read_bytes() == before
    assert call('apply_refactor_batch', batch_ids=[batch], mode='apply', preview_token=preview['preview_token'])['ok']
    saved = yaml.safe_load(path.read_text())['lessons'][1]
    assert saved['cues'][0]['concept_occurrences'][0]['segments'] == OCCURRENCE['segments']
    assert saved['introduction'] == lesson['introduction']
    assert saved['comprehension_questions'] == lesson['comprehension_questions']
    lesson['cues'][0]['annotated_text'] += '!'
    batch = call('prepare_refactor_media_lessons', operations=[op])['batch_id']
    before = path.read_bytes()
    assert not call('apply_refactor_batch', batch_ids=[batch])['ok']
    assert path.read_bytes() == before
    lesson['cues'][0]['concept_occurrences'] = [OCCURRENCE]
    batch = call('prepare_refactor_media_lessons', operations=[op])['batch_id']
    preview = call('apply_refactor_batch', batch_ids=[batch])
    assert preview['ok'], preview
    assert call('apply_refactor_batch', batch_ids=[batch], mode='apply', preview_token=preview['preview_token'])['ok']
    assert client_input_schema_size(manager._tools['prepare_refactor_media_lessons'].parameters) < 5000
    document = load_level_tasks(level).tasks[0].document
    lessons = task_document_payload(document)['lessons']
    lessons[1]['cues'][0]['concept_occurrences'] = []
    preserve_exercise_occurrences(document, lessons)
    assert lessons[1]['cues'][0]['concept_occurrences'] == []
    lessons.pop(1)
    with pytest.raises(ValueError, match='Clear Listening occurrences'):
        preserve_exercise_occurrences(document, lessons)
