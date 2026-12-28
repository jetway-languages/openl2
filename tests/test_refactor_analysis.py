"""A proposed text and its corrected analysis are one reviewable refactor state."""
import shutil
from pathlib import Path

import pytest

from openl2.courses import audit_changes, operations
from openl2.courses.analysis_store import AnalysisStore, TextLocation
from openl2.courses.text_context import text_context
from openl2.courses.viewer.builder import _workspace_from_path
from openl2.mcp import course_design


@pytest.fixture
def refactor_example(tmp_path, monkeypatch):
    root = tmp_path / 'courses' / 'where-are-you'
    shutil.copytree(Path(__file__).resolve().parents[1] / 'courses/where-are-you', root)
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(root.parent))
    workspace = _workspace_from_path(root)
    source = next(iter(workspace.focus_view.repository().load_level_tasks().tasks))
    address = TextLocation(level='main', task_id=source.task_id, lesson_type='core', exercise_id='OFFICE')
    material = text_context(workspace, address)
    original = material.linguistic_analysis.analysis
    revised = original.model_copy(deep=True)
    revised.text = original.text[:-1] + '!'
    revised.tokens[-1].text = '!'
    revised.tokens[-1].lemma = '!'
    exercise = next(e for e in source.document.exercises if e.id == 'OFFICE').model_dump(exclude_none=True)
    exercise.pop('analysis', None)
    exercise.pop('concept_occurrences', None)
    exercise['text'] = revised.text
    exercise['annotated_text'] = exercise['annotated_text'][:-1] + '!'
    replacement = course_design.BatchReplaceLessonExerciseInput.model_validate({
        'op':'replace_lesson_exercise', 'lesson':{'task_id':source.task_id,'type':'core'},
        'exercise_id':'OFFICE', 'exercise':exercise,
    })
    correction = course_design.BatchSetTextAnalysisInput(
        op='set_text_analysis', location=address, analysis=revised, reason='Reviewed punctuation and exact token ranges',
    )
    return root, workspace, address, original, replacement, correction


def test_text_edit_and_analysis_share_preview_and_apply(refactor_example):
    root, workspace, address, original, replacement, correction = refactor_example
    store = AnalysisStore(root)
    prediction = store.predictions_path.read_bytes()
    refactor = course_design.begin_task_refactor('where-are-you', 'main')
    args = dict(course='where-are-you', level='main', operations=[replacement, correction], refactor_id=refactor['refactor_id'])
    preview = course_design._apply_refactor_batch(**args)
    assert preview['ok'], preview
    assert text_context(_workspace_from_path(root), address).text == original.text
    result = course_design._apply_refactor_batch(**args, mode='apply', preview_token=preview['preview_token'])
    assert result['ok'], result
    saved = text_context(_workspace_from_path(root), address)
    assert saved.text == correction.analysis.text
    assert saved.linguistic_analysis.source == 'correction'
    assert saved.linguistic_analysis.analysis == correction.analysis
    assert store.predictions_path.read_bytes() == prediction


def test_analysis_only_change_invalidates_refactor_preview(refactor_example):
    root, workspace, address, original, replacement, correction = refactor_example
    args = dict(course='where-are-you', level='main', operations=[replacement, correction])
    preview = course_design._apply_refactor_batch(**args)
    assert preview['ok'], preview
    changed = original.model_copy(deep=True)
    changed.tokens[0].pos = 'NOUN'
    AnalysisStore(root).save_prediction('en', changed)
    stale = course_design._apply_refactor_batch(**args, mode='apply', preview_token=preview['preview_token'])
    assert not stale['ok']
    assert 'stale' in stale['validation_errors'][0].lower()
    assert text_context(_workspace_from_path(root), address).text == original.text


def test_batch_analysis_shares_context_and_invalidates_on_source_change(refactor_example, monkeypatch):
    _, workspace, address, original, replacement, correction = refactor_example
    calls = []
    real = operations.text_context_session

    def counted(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(operations, 'text_context_session', counted)
    current = operations.SetRefactorTextAnalysisOp(address, original, 'Reviewed existing text')
    assert current.validate(workspace) == []
    workspace.apply(current)
    audit = workspace.course_dir / 'audits' / '.cache' / 'batch.yaml'
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text('operation_count: 1\n')
    assert current.validate(workspace) == []
    assert len(calls) == 1
    # Use the same compiled operation as the real MCP path.
    edit = course_design._compile_refactor_batch_operations(workspace, [replacement])[0]
    workspace.apply(edit)
    assert current.validate(workspace) == ['Analysis text differs from proposed text']
    assert len(calls) == 2
    assert operations.SetRefactorTextAnalysisOp(address, correction.analysis, correction.reason).validate(workspace) == []


def test_analysis_run_reads_language_from_its_source_snapshot(refactor_example, monkeypatch):
    _, workspace, address, original, *_ = refactor_example
    peer = address.model_copy(update={'exercise_id': 'OWN-LOCATION'})
    facts = text_context(workspace, peer).linguistic_analysis
    assert facts.analysis
    edits = operations.SetRefactorTextAnalysesOp((
        operations.SetRefactorTextAnalysisOp(address, original, 'Office location'),
        operations.SetRefactorTextAnalysisOp(peer, facts.analysis, 'Speaker location'),
    ))
    view_type = type(workspace.focus_view)
    context = view_type.context
    reads = []

    def counted(view):
        result = context(view)
        reads.append(result.language)
        return result

    monkeypatch.setattr(view_type, 'context', counted)
    corrections = edits._corrections(workspace)
    assert len(reads) == 1
    assert [record.language for record in corrections] == reads * 2
    assert corrections[1].baseline_revision == facts.analysis_revision


def test_new_refactor_errors_are_separate_from_unchanged_debt(refactor_example):
    _, workspace, address, *_ = refactor_example
    issues = [{'rule':'task-derivation-unprepared_concept', 'message':str(index),
               'subject_type':'task', 'subject_id':address.task_id,
               'severity':'ERROR', 'level':'main', 'source_pointer':'/lessons/0'}
              for index in range(9)]
    context = course_design._context_payload('where-are-you', workspace)
    result = course_design._compact_refactor_response(
        {'validation':{'new_errors':issues}},
        report_context=(context['course'], context['track'], context['level'], str(workspace.focus_level_dir.resolve())),
    )
    assert result['validation']['new_errors'] == issues[:5]
    assert result['omitted_counts']['new_errors'] == 4
    page = course_design.inspect_refactor_preview('where-are-you', 'main', result['report_id'],
        section='new_errors', task_id=address.task_id, limit=50)
    assert page['items'] == issues


def test_apply_batch_shares_analysis_context_across_workspace_refreshes(refactor_example, monkeypatch):
    _, _, _, _, replacement, correction = refactor_example
    calls = []
    real = operations.text_context_session

    def counted(*args, **kwargs):
        calls.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(operations, 'text_context_session', counted)
    args = dict(course='where-are-you', level='main', operations=[replacement, correction, correction])
    preview = course_design._apply_refactor_batch(**args)
    assert preview['ok'], preview
    result = course_design._apply_refactor_batch(**args, mode='apply', preview_token=preview['preview_token'])
    assert result['ok'], result
    # One source context in preview, one scratch preflight, one real apply.
    assert len(calls) == 3


def test_distinct_analysis_edits_write_once_per_pass_and_preserve_refactor_receipts(refactor_example, monkeypatch):
    root, workspace, address, _, replacement, correction = refactor_example
    peer = address.model_copy(update={'exercise_id': 'OWN-LOCATION'})
    facts = text_context(workspace, peer).linguistic_analysis
    assert facts.analysis
    other = course_design.BatchSetTextAnalysisInput(
        op='set_text_analysis', location=peer, analysis=facts.analysis, reason='Reviewed the separate cafe example',
    )
    store = AnalysisStore(root)
    predictions = store.predictions_path.read_bytes()
    writes = []
    write = AnalysisStore._write_yaml_records

    def counted(self, path, records):
        if path == self.corrections_path:
            writes.append((path, set(records)))
        return write(self, path, records)

    monkeypatch.setattr(AnalysisStore, '_write_yaml_records', counted)
    session = course_design.begin_task_refactor('where-are-you', 'main')
    args = {
        'course': 'where-are-you', 'level': 'main', 'operations': [replacement, correction, other],
        'refactor_id': session['refactor_id'],
    }
    preview = course_design._apply_refactor_batch(**args)
    assert preview['ok'], preview
    assert len(writes) == 1
    assert not store.corrections_path.exists()
    result = course_design._apply_refactor_batch(**args, mode='apply', preview_token=preview['preview_token'])
    assert result['ok'], result
    # Preview, scratch preflight and live apply should each write the two edits together.
    assert len(writes) == 3
    assert all(addresses == {address, peer} for _, addresses in writes)
    assert [path for path, _ in writes].count(store.corrections_path) == 1
    assert result['summaries'] == preview['summaries']
    assert len(result['summaries']) == result['operation_count'] == result['refactor']['operation_count'] == 3
    assert result['refactor']['affected_task_ids'] == [address.task_id]
    assert store.correction(address).analysis == correction.analysis
    assert store.correction(peer).baseline_revision == facts.analysis_revision
    assert store.predictions_path.read_bytes() == predictions
    assert store.save_corrections([store.correction(address), store.correction(peer)]) == []
    assert len(writes) == 3


def test_analysis_runs_respect_order_and_see_previous_corrections(refactor_example):
    root, workspace, address, original, replacement, correction = refactor_example
    peer = address.model_copy(update={'exercise_id': 'COLLEAGUE-LOCATION'})
    facts = text_context(workspace, peer).linguistic_analysis
    assert facts.analysis
    first = operations.SetRefactorTextAnalysisOp(address, original, 'First review')
    adjacent = operations.SetRefactorTextAnalysisOp(peer, facts.analysis, 'Other example')
    repeat = operations.SetRefactorTextAnalysisOp(address, original, 'Second review')
    change = course_design._compile_refactor_batch_operations(workspace, [replacement])[0]
    revised = operations.SetRefactorTextAnalysisOp(address, correction.analysis, correction.reason)
    runs = operations.group_refactor_analyses([first, adjacent, repeat, change, revised])
    group = operations.SetRefactorTextAnalysesOp((first, adjacent))
    assert runs == [group, repeat, change, revised]
    assert group.from_args(group.to_args()) == group
    assert operations.group_refactor_analyses([first, change, adjacent]) == [first, change, adjacent]
    with workspace.scratch() as reference:
        reference.apply_all([first, adjacent, repeat, change, revised])
        expected = AnalysisStore(reference.course_dir).corrections_path.read_bytes()
    workspace.apply_all(runs)
    assert AnalysisStore(root).corrections_path.read_bytes() == expected


def test_invalid_last_address_never_writes_the_valid_prefix(refactor_example):
    root, workspace, address, original, *_ = refactor_example
    valid = operations.SetRefactorTextAnalysisOp(address, original, 'First review')
    mismatched = address.model_copy(update={'exercise_id': 'OWN-LOCATION'})
    invalid = operations.SetRefactorTextAnalysisOp(mismatched, original, 'Facts from the wrong sentence')
    group = operations.SetRefactorTextAnalysesOp((valid, invalid))
    assert group.validate(workspace) == ['Analysis text differs from proposed text']
    with pytest.raises(operations.OperationError, match='Analysis text differs'):
        workspace.apply(group)
    assert not AnalysisStore(root).corrections_path.exists()
    with pytest.raises(ValueError, match='distinct'):
        operations.SetRefactorTextAnalysesOp((valid, valid))


def test_grouped_analysis_audit_impact_includes_every_task_and_pack(refactor_example):
    _, workspace, address, original, *_ = refactor_example
    pack = TextLocation.for_pack('main', 'places', 'office')
    locations = (address, address.model_copy(update={'task_id': 'another'}), pack)
    edits = tuple(operations.SetRefactorTextAnalysisOp(location, original, 'Check the location') for location in locations)
    group = operations.SetRefactorTextAnalysesOp(edits)
    assert set(group.task_ids) == {address.task_id, 'another'}
    assert audit_changes.operation_audit_checks(workspace, group) == {
        'task': {f'task:main:{address.task_id}', 'task:main:another'}, 'vocab_pack': {'vocab_pack:main:places'},
    }
