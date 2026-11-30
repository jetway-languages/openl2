"""Reading source, MCP transport and export contracts in temporary course fixtures."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from openl2.courses import audit_checks
from openl2.courses.exercise_review import review_integrative_lesson
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_models import CourseConceptSetInput
from openl2.courses.lesson_planning import compile_lesson_schedule, lesson_annotation_refs
from openl2.courses.task_annotation_matches import task_review_units
from openl2.courses.task_validation import _validate_task_document
from openl2.courses.task_material_text import build_context_concept_catalog
from openl2.courses.task_files import ReadingTaskLesson, TaskDocument, TaskSource, preserve_exercise_occurrences, task_document_payload
from openl2.courses.viewer.builder import _load_material_records
from openl2.mcp import course_design
from openl2.plugins.jetway.sync import _compile_task_lesson_payload, collect_level_learning_tasks


def reading():
    return {
        'type': 'reading', 'name': 'notice', 'title': 'Meeting notice',
        'introduction': 'Find the day.', 'instructions': 'Read the notice and identify the day.',
        'passage': {'annotated_text': '\n[Monday](concept:monday).\n'},
        'questions': [{'id': 'day', 'question_language': 'instruction', 'question': {'text': 'Which day?'},
            'response_language': 'target', 'reference_answer': {'annotated_text': '[Monday](concept:monday)'}}],
    }


def test_reading_roundtrip_schedule_review_export_and_offsets(tmp_path):
    document = TaskDocument.model_validate({'task': 'meeting', 'lessons': [
        {'type': 'core', 'title': 'Monday.'}, reading(), {'type': 'perform', 'scenario': {'turns': []}},
        {'type': 'expansion', 'name': 'later', 'title': 'Tuesday.'},
    ]})
    source = TaskSource(task_id='meeting', index=1, path=tmp_path/'meeting.yaml', document=document)
    assert TaskDocument.model_validate(task_document_payload(document)).model_dump() == document.model_dump()
    assert [item.address.key for item in compile_lesson_schedule([source])] == [
        'meeting#core', 'meeting#reading:notice', 'meeting#perform', 'meeting#expansion:later']
    lesson = document.lessons[1]
    assert lesson_annotation_refs(lesson) == {'concept:monday'}
    units = list(task_review_units(source))
    assert [unit.unit.source.block_id for unit in units] == ['passage', 'answer:day']
    export = _compile_task_lesson_payload(SimpleNamespace(language="en"), source, lesson, {}, {}, course_order=2)
    assert export["title_language"] == "en"
    assert export['source_key'] == 'meeting#reading:notice' and export['is_expansion'] is False
    assert export['reading']['passage'] == '\nMonday.\n'
    assert export['reading']['questions'][0] == {
        'id': 'day', 'question': 'Which day?', 'question_language': 'instruction',
        'reference_answer': 'Monday'}
    assert export['concept_keys'] == ['monday']
    review = review_integrative_lesson(lesson)
    assert review.fields[-1].audience == 'reviewer'
    assert review.fields[2].text == '\nMonday.\n'
    (tmp_path/'tasks.yaml').write_text('tasks: [meeting]\n')
    record = next(r for r in _load_material_records(tmp_path, [source]) if r['material']['type'] == 'reading')
    assert record['material_id'] == 'meeting#reading:notice'


@pytest.mark.parametrize('defect', ['evidence', 'duplicate', 'language', 'instruction-annotation', 'mismatch', 'blank'])
def test_reading_source_rejects_invalid_material(defect):
    value = reading()
    if defect == 'evidence':
        value['questions'][0]['source_evidence'] = []
    elif defect == 'duplicate':
        value['questions'] *= 2
    elif defect == 'language':
        value['questions'][0]['question_language'] = 'guessed'
    elif defect == 'instruction-annotation':
        value['questions'][0]['question'] = {'annotated_text': '[Monday](concept:monday)'}
    elif defect == 'mismatch':
        value['passage']['text'] = 'Tuesday.'
    else:
        value['passage'] = {'text': ' \n '}
    with pytest.raises(ValidationError):
        ReadingTaskLesson.model_validate(value)


def test_reading_occurrences_preserved_by_stable_field_identity():
    value = reading()
    value['passage'] = {'text': '\nMonday.\n', 'concept_occurrences': [
        {'concept_ref': 'concept:monday', 'segments': [{'start': 1, 'end': 7, 'text': 'Monday'}]}]}
    document = TaskDocument.model_validate({'task': 'meeting', 'lessons': [value]})
    replacement = deepcopy(value)
    replacement['passage'].pop('concept_occurrences')
    preserve_exercise_occurrences(document, [replacement])
    assert replacement['passage']['concept_occurrences'] == value['passage']['concept_occurrences']
    replacement['passage'] = {'text': 'Tuesday.'}
    with pytest.raises(ValueError, match='Clear or replace Reading'):
        preserve_exercise_occurrences(document, [replacement])
    with pytest.raises(ValueError, match='Clear Reading'):
        preserve_exercise_occurrences(document, [])
    replacement['passage']['concept_occurrences'] = []
    preserve_exercise_occurrences(document, [replacement])


def test_reading_mcp_validation_preparation_audit_and_compiled_export(mcp_server, tmp_path, monkeypatch):
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(tmp_path))
    course_design.create_course('reading-test', 'Reading test', 'en', 'en', instruction_language='es-mx')
    inventory = course_design.get_course_inventory('reading-test')
    assert course_design.apply_add_course_concept_sets('reading-test', [CourseConceptSetInput.model_validate({
        'name': 'Days', 'kind': 'lexical', 'concepts': [
            {'id': day.lower(), 'text': day, 'sense': f'day of week: {day}', 'pos': 'noun'}
            for day in ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday')],
    })], expected_content_hash=inventory['content_hash'])['ok']
    core = {'type': 'core', 'title': 'Monday.', 'concepts': ['monday','tuesday','wednesday','thursday'],
        'exercises': [{'type': 'utterance', 'annotated_text': f'[{day}](concept:{day.lower()}).'}
            for day in ('Monday','Tuesday','Wednesday','Thursday')]}
    assert course_design.apply_create_task('reading-test','main',{'id':'meeting','outcome':'Identify a day','lessons':[core]})['ok']
    manager = mcp_server._tool_manager
    def call(name, args):
        tool = manager._tools[name]
        Draft202012Validator(tool.parameters).validate(args)
        result = asyncio.run(manager.call_tool(name,args,context=None,convert_result=True))
        assert not result.isError, result
        Draft202012Validator(tool.output_schema).validate(result.structuredContent)
        return result.structuredContent
    context = {'course':'reading-test','level':'main','task_id':'meeting'}
    workspace, _ = course_design._resolve_focus('reading-test','main')
    plain = call('prepare_audit_checks', {'course':'reading-test','level':'main','scope':'task_material'})['checks'][0]
    original = audit_checks._prepared_rules
    with monkeypatch.context() as scoped:
        scoped.setattr(audit_checks,'_prepared_rules',lambda scope:[r for r in original(scope) if r.id != 'course.task_material.reading_fit'])
        assert audit_checks.prepare_audit_check(workspace,plain['check_id']).revision == plain['revision']
    assert call('apply_set_reading_lesson',context|{'lesson':reading()})['ok']
    prepared = call('prepare_audit_checks', {'course':'reading-test','level':'main','scope':'task_material'})
    assert 'course.task_material.reading_fit' in {r['id'] for r in prepared['rulesets'][prepared['checks'][0]['ruleset']]}
    revised = reading()
    revised.pop('introduction')
    revised['title'] = 'The meeting day'
    assert call('apply_set_reading_lesson',context|{'lesson':revised})['ok']
    arc = call('inspect_task_arc',context)['document']['lessons']
    assert arc[1]['introduction'] == 'Find the day.' and arc[0]['exercises']
    inspected = call('inspect_lesson', {'course':'reading-test','level':'main','lesson':{'task_id':'meeting','type':'reading','name':'notice'}})
    assert inspected['lesson']['type'] == 'reading'
    for bad_block in ({'annotated_text':'[Friday](concept:friday).'}, {'annotated_text':'[Monday](concept:unknown).'},
                      {'annotated_text':'[Monday](concept:monday) unknownword.'}):
        bad = reading()
        bad['passage'] = bad_block
        rejected = call('apply_set_reading_lesson',context|{'lesson':bad})
        assert not rejected['ok'], rejected
        assert call('inspect_task_arc',context)['document']['lessons'] == arc
    explicit = deepcopy(revised)
    explicit['passage'] = {'text': '\nMonday.\n', 'concept_occurrences': [
        {'concept_ref':'concept:monday','segments':[{'start':1,'end':7,'text':'Monday'}]}]}
    result = call('apply_set_reading_lesson', context|{'lesson':explicit})
    assert result['ok'], json.dumps(result)
    stale = deepcopy(explicit)
    stale['passage']['concept_occurrences'][0]['segments'][0]['text'] = 'Friday'
    assert not call('apply_set_reading_lesson', context|{'lesson':stale})['ok']
    explicit['passage'].pop('concept_occurrences')
    result = call('apply_set_reading_lesson', context|{'lesson':explicit})
    assert result['ok'], json.dumps(result)
    saved = call('inspect_task_arc',context)['document']['lessons'][1]
    assert len(saved['passage']['concept_occurrences']) == 1
    target_question = deepcopy(explicit)
    target_question['questions'][0]['question_language'] = 'target'
    target_question['questions'][0]['question'] = {'annotated_text':'[Tuesday](concept:tuesday)?'}
    assert call('apply_set_reading_lesson', context|{'lesson':target_question})['ok']
    unannotated = deepcopy(target_question)
    unannotated['questions'][0]['question'] = {'text':'Tuesday?'}
    assert not call('apply_set_reading_lesson', context|{'lesson':unannotated})['ok']
    result = call('apply_set_reading_lesson', context|{'lesson':explicit})
    assert result['ok'], json.dumps(result)
    inventory = course_design.get_course_inventory('reading-test')
    assert course_design.apply_add_course_concept_sets('reading-test', [CourseConceptSetInput.model_validate({
        'name':'More days','kind':'lexical','concepts':[
            {'id':day.lower(),'text':day,'sense':f'calendar period: {day}','pos':'noun'}
            for day in ('Saturday','Sunday','weekend')],
    })],expected_content_hash=inventory['content_hash'])['ok']
    later_core = {'type':'core','title':'Friday.','concepts':['friday','saturday','sunday','weekend'],
        'exercises':[{'type':'utterance','annotated_text':f'[{day}](concept:{day.lower()}).'}
            for day in ('Friday','Saturday','Sunday','weekend')]}
    later_task = {'id':'later','outcome':'Choose a day','lessons':[later_core]}
    assert call('apply_create_task', {'course':'reading-test','level':'main','task':later_task,'before_task_id':'meeting'})['ok']
    early = call('apply_set_reading_lesson', context|{'task_id':'later','lesson':reading()})
    assert not early['ok']
    assert any(issue['rule'] == 'task-order-prerequisite' for issue in early['validation_errors'])
    assert call('apply_move_task',context|{'before_task_id':'later'})['ok']
    assert call('apply_set_reading_lesson',context|{'task_id':'later','lesson':reading()})['ok']
    workspace,_ = course_design._resolve_focus('reading-test','main')
    compiled = compile_level_export(workspace.focus_view.context(),required_tasks=True)
    tasks = collect_level_learning_tasks(compiled)
    exported = next(lesson for lesson in tasks[0]['lessons'] if 'reading' in lesson)
    assert exported['reading']['passage'] == '\nMonday.\n'
    assert exported['source_key'] == 'meeting#reading:notice'
    saved = call('inspect_task_arc',context)['document']['lessons'][1]
    assert set(exported['concept_keys']) == {ref.removeprefix('concept:') for ref in lesson_annotation_refs(ReadingTaskLesson.model_validate(saved))}
    assert len(exported['concept_keys']) == 1
    assert 'concept:' not in json.dumps(exported['reading'])

    # Expansion providers remain later even if a source author tries to use them now.
    source_doc = TaskDocument.model_validate({'task':'meeting','lessons':[
        arc[0], arc[1], {'type':'expansion','name':'later','title':'Monday.',
            'concepts':[arc[0]['concepts'][0]]}]})
    source = TaskSource(task_id='meeting',index=1,path=tmp_path/'meeting.yaml',document=source_doc)
    level_context = workspace.focus_view.context()
    issues,_ = _validate_task_document(level_context,source,build_context_concept_catalog(level_context))
    assert any(issue.rule == 'task-reading-uses-expansion-target' for issue in issues)


def test_reading_multiple_choice_annotations_and_export():
    value = reading()
    value['questions'][0].update(response_format='multiple_choice', choices_language='target', choices=[
        {'annotated_text': '[Monday](concept:monday)'}, {'annotated_text': '[Friday](concept:friday)'}])
    lesson = TaskDocument.model_validate({'task': 'meeting', 'lessons': [value]}).lessons[0]
    assert {'choice:day:0', 'choice:day:1'} <= {key for key, _ in lesson.annotated_fields()}
    exported = lesson.runtime_definition()['questions'][0]
    assert exported['choices'] == ['Monday', 'Friday']
    assert exported['response_format'] == 'multiple_choice'
    assert exported['reference_answer'] == 'Monday'
    value['questions'][0]['choices'] = [{'text': 'Friday'}, {'text': 'Tuesday'}]
    with pytest.raises(ValidationError, match='exactly match'):
        TaskDocument.model_validate({'task': 'meeting', 'lessons': [value]})
