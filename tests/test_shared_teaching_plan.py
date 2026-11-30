"""Delivery, closure, addressed matching and review share one teaching plan."""

from dataclasses import replace

import pytest
import yaml

from openl2.courses.analysis_store import MaterialAddress
from openl2.courses.audit_checks import exercise_check_id, prepare_audit_check
from openl2.courses.context import resolve_level_context
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.derivation_validation import derivation_issues
from openl2.courses.exports.compiler import compile_level_export, compile_task_export, compile_task_teaching_plans
from openl2.courses.exports.introduction import IntroductionOrigin, resolve_task_introduction_units
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.lesson_planning import LessonScheduleError
from openl2.courses.material_context import material_context
from openl2.courses.operations import CreateTaskOp
from openl2.courses.prerequisites import prerequisite_issues
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.task_validation import validate_task_files
from openl2.courses.task_files import task_document_payload
from openl2.courses.task_material_text import build_context_concept_catalog
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.construction_tools import apply_choose_material_annotation, apply_replace_construction_inventory, get_material_annotation_candidates
from openl2.mcp.contracts import TaskValidationResponse
from openl2.mcp.course_design import create_course, validate_task_material
from openl2.mcp.payloads import TaskDiagnosticDetails
from openl2.plugins.anki.export import _ensure_compiled_task
from openl2.plugins.jetway.sync import _compiled_task_for_source


@pytest.fixture
def course(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(tmp_path))
    create_course('plan', 'Teaching plan', 'en', 'en', level='main')
    workspace = CourseWorkspace(tmp_path / 'plan')
    source = CourseInventoryAuthoringSource.model_validate({
        'course': 'plan', 'language': 'en', 'concept_sets': [
            {'name': 'Words', 'kind': 'lexical', 'concepts': [
                {'id': word, 'text': word, 'sense': f'the drink {word}'} for word in ['tea', 'water', 'coffee']]},
            {'name': 'Item', 'concepts': ['concept:tea']},
            {'name': 'Request', 'kind': 'skill', 'skill': {'type': 'construction'},
             'concepts': [{'id': 'request', 'text': '<Item> please'}]},
            {'name': 'Expressions', 'kind': 'communicative_expression', 'concepts': [
                {'id': word, 'text': word.upper(), 'sense': f'an expression {word}'} for word in ['a', 'b']]},
            {'name': 'Light senses', 'kind': 'lexical', 'concepts': [
                {'id': 'light-weight', 'text': 'light', 'sense': 'having little weight'},
                {'id': 'light-brightness', 'text': 'light', 'sense': 'the brightness that makes things visible'}]},
        ]})
    apply_replace_construction_inventory('plan', 'main', source, course_authoring_content_hash(workspace.course_dir))
    return workspace


def add_task(course, refs, exercises, *, task_id='learn'):
    import re
    from openl2.courses.analysis_store import AnalysisStore
    from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
    from openl2.courses.task_material_text import parse_annotated_text, render_nodes

    store = AnalysisStore(course.course_dir)
    for ex in exercises:
        annotated = ex.get('annotated_text')
        if annotated:
            plain = render_nodes(parse_annotated_text(annotated))
            tokens = [
                AnalysisToken(
                    text=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    lemma=m.group(0).lower(),
                    pos='PUNCT' if not m.group(0)[0].isalnum() else 'NOUN',
                    dependency='punct' if not m.group(0)[0].isalnum() else 'root',
                    head_start=m.start(),
                )
                for m in re.finditer(r'\w+|[^\w\s]', plain)
            ]
            store.save_prediction('en', LinguisticAnalysis(text=plain, tokens=tokens))
    course.apply(CreateTaskOp(task_id=task_id, outcome='Use the prepared language.', lessons=({
        'type': 'core', 'title': 'Tea please.', 'concepts': refs, 'exercises': exercises,
    },)))


def p(exercise_id, ref, annotation):
    return {'id': exercise_id, 'type': 'presentation', 'presentation_concepts': [ref],
            'explanation': 'Teach the selected meaning.', 'annotated_text': annotation}


def address(exercise_id, task_id='learn'):
    return MaterialAddress(level='main', task_id=task_id, lesson_type='core', exercise_id=exercise_id)


def derivation_errors(course):
    return [issue for issue in validate_task_files(resolve_level_context(course.focus_level_dir))
            if issue.rule.startswith('task-derivation-') and str(issue.severity) == 'ERROR']


def test_lexical_fallback_and_source_introduction_are_shared_with_mcp_and_audit(course):
    example = '[[Tea](concept:tea) please](concept:request).'
    add_task(course, ['tea', 'water', 'request'], [
        p('REQUEST', 'request', example),
        {'id': 'USE', 'type': 'utterance', 'annotated_text': example},
        {'id': 'WATER', 'type': 'utterance', 'annotated_text': '[Water](concept:water).'},
    ])
    compiled = compile_level_export(course.focus_level_dir)
    task = compiled.tasks[0]
    units = resolve_task_introduction_units(task).units
    lexical = next(unit for unit in units if unit.origin == IntroductionOrigin.LEXICAL)
    assert lexical.text == 'tea'
    request = next(unit for unit in units if unit.source_key.endswith(':REQUEST'))
    assert units.index(lexical) < units.index(request)
    assert not derivation_errors(course)

    context = material_context(course, address('REQUEST'))
    assert set(lexical.introduced_refs) <= context.available
    response = get_material_annotation_candidates('plan', 'main', 'Tea please.', address=address('REQUEST'), analyzer='exact')
    assert response.proposals.valid_candidate_count == 1
    assert response.teaching.phase == 'introduction'
    assert response.teaching.declared_refs == sorted(context.focus)
    assert response.teaching.source_key == request.source_key
    assert set(lexical.introduced_refs) <= set(response.teaching.required_refs)
    water = material_context(course, address('WATER'))
    assert not water.focus and not water.teaching.declared_refs
    assert water.teaching.phase == 'practice'
    assert water.teaching.source_introductions[0].origin == IntroductionOrigin.UTTERANCE
    assert set(water.teaching.source_introductions[0].introduced_refs) <= water.available
    review = prepare_audit_check(course, exercise_check_id('main', 'learn', 'WATER'))
    evidence = review.content.context['annotation_review']
    assert not evidence['validation_issues']
    assert evidence['teaching']['declared_refs'] == []
    assert evidence['teaching']['source_introductions'][0]['introduced_refs'] == water.teaching.source_introductions[0].introduced_refs


def test_yaml_order_does_not_override_resolved_teaching_order(course):
    add_task(course, ['a', 'b'], [
        p('A', 'a', '[A](concept:a) [B](concept:b).'),
        p('B', 'b', '[B](concept:b).'),
    ])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    assert [unit.source_key.split(':')[-1] for unit in task.teaching_plan.resolution.units] == ['B', 'A']
    assert not derivation_errors(course)
    context = material_context(course, address('A'))
    assert next(c.ref for c in task.concepts if c.concept == 'B') in context.available


def test_separate_presentations_cannot_invent_joint_teaching(course):
    text = '[A](concept:a) [B](concept:b).'
    add_task(course, ['a', 'b'], [p('A', 'a', text), p('B', 'b', text)])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    assert len(task.teaching_plan.resolution.unresolved_refs) == 2
    assert any(issue.rule == 'task-derivation-unprepared_concept' for issue in derivation_errors(course))
    assert not material_context(course, address('A')).available


def test_invalid_provider_cannot_establish_preparation_for_later_recall(course):
    add_task(course, ['tea', 'water', 'request'], [
        {'id': 'TEA', 'type': 'utterance', 'annotated_text': '[Tea](concept:tea).'},
        {'id': 'WATER', 'type': 'utterance', 'annotated_text': '[Water](concept:water).'},
        p('BAD', 'request', '[[Water](concept:water) please](concept:request).'),
        {'id': 'RECALL', 'type': 'utterance', 'annotated_text': '[[Tea](concept:tea) please](concept:request).'},
    ])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    request = next(c.ref for c in task.concepts if c.concept == '<Item> please')
    lesson = task.teaching_plan.lesson('learn#core')
    assert request not in lesson.available_after
    assert any(issue.code == 'provider_mismatch' for step in lesson.steps for issue in step.issues)
    assert request not in material_context(course, address('RECALL')).available
    assert any(issue.rule == 'task-derivation-unprepared_concept' for issue in derivation_errors(course))


def test_future_owned_word_does_not_prepare_earlier_unowned_use(course):
    add_task(course, ['tea'], [
        {'id': 'TEA', 'type': 'utterance', 'annotated_text': '[Tea](concept:tea).'},
        {'id': 'TOO-EARLY', 'type': 'utterance', 'annotated_text': '[Coffee](concept:coffee).'},
    ])
    add_task(course, ['coffee'], [
        {'id': 'COFFEE', 'type': 'utterance', 'annotated_text': '[Coffee](concept:coffee).'},
    ], task_id='later')
    errors = validate_task_files(resolve_level_context(course.focus_level_dir))
    assert any(issue.rule == 'task-lesson-order-cycle' for issue in errors)
    with pytest.raises(LessonScheduleError):
        get_material_annotation_candidates('plan', 'main', 'Coffee.', address=address('TOO-EARLY'), analyzer='exact')


def test_unowned_lexical_word_cannot_acquire_a_generated_introduction(course):
    add_task(course, ['tea'], [
        {'id': 'TEA', 'type': 'utterance', 'annotated_text': '[Tea](concept:tea).'},
        {'id': 'UNOWNED', 'type': 'utterance', 'annotated_text': '[Coffee](concept:coffee).'},
    ])
    assert any(issue.rule == 'task-derivation-unprepared_concept' for issue in derivation_errors(course))
    proposals = get_material_annotation_candidates('plan', 'main', 'Coffee.', address=address('UNOWNED'), analyzer='exact')
    assert proposals.proposals.valid_candidate_count == 0


def test_invalid_introduction_does_not_prepare_a_later_task(course):
    add_task(course, ['tea', 'water', 'request'], [
        {'id': 'TEA', 'type': 'utterance', 'annotated_text': '[Tea](concept:tea).'},
        {'id': 'WATER', 'type': 'utterance', 'annotated_text': '[Water](concept:water).'},
        p('BAD', 'request', '[[Water](concept:water) please](concept:request).'),
    ])
    add_task(course, [], [
        {'id': 'REUSE', 'type': 'utterance', 'annotated_text': '[[Tea](concept:tea) please](concept:request).'},
    ], task_id='later')
    context = material_context(course, address('REUSE', 'later'))
    task = compile_level_export(course.focus_level_dir).tasks[0]
    request = next(c.ref for c in task.concepts if c.concept == '<Item> please')
    assert request not in context.available
    assert any(issue.details['task_id'] == 'later' and issue.rule == 'task-derivation-unprepared_concept'
               for issue in derivation_errors(course))


def test_declared_joint_teaching_remains_one_valid_step(course):
    text = '[A](concept:a) [B](concept:b).'
    exercise = p('JOINT', 'a', text)
    exercise['presentation_concepts'].append('b')
    add_task(course, ['a', 'b'], [exercise])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    steps = task.teaching_plan.lesson('learn#core').steps
    assert len(steps) == 1 and not steps[0].issues
    assert len(steps[0].unit.introduced_refs) == 2
    assert not derivation_errors(course)
    context = material_context(course, address('JOINT'))
    assert context.teaching.declared_refs == sorted(context.focus)
    assert not context.available


def test_generated_teaching_copy_does_not_lock_the_authors_sense_selection(course):
    add_task(course, ['light-weight', 'light-brightness'], [
        {'id': 'LIGHT', 'type': 'utterance', 'annotated_text': '[Light](concept:light-weight).'},
    ])
    response = get_material_annotation_candidates('plan', 'main', 'Light.', address=address('LIGHT'), analyzer='exact')
    assert response.proposals.valid_candidate_count == 2
    assert not response.focus
    assert response.teaching.source_introductions
    brightness = ProviderGraph(course.focus_view.context().target_inventory).resolve_ref('light-brightness')
    chosen = next(candidate for candidate in response.proposals.candidates
                  if not candidate.issues and brightness in candidate.concept_refs)
    assert apply_choose_material_annotation('plan', 'main', 'learn', 'core', 'LIGHT',
        chosen.annotated_text, response.content_hash,
        expected_analysis_revision=response.linguistic_analysis.revision).changed
    assert not derivation_errors(course)


def add_gate(course, group):
    source = load_inventory(course.course_dir)
    next(item for item in source.concept_sets if item.name == group).prerequisites = ['Earlier word']
    source.concept_sets.append(type(source.concept_sets[0]).model_validate({
        'name': 'Earlier word', 'kind': 'lexical', 'concepts': [
            {'id': 'ready', 'text': 'ready', 'sense': 'prepared for use'}]}))
    apply_replace_construction_inventory('plan', 'main', source, course_authoring_content_hash(course.course_dir))


def test_generated_lexical_introduction_orders_its_prerequisite_first(course):
    add_gate(course, 'Words')
    add_task(course, ['tea', 'ready'], [
        {'id': 'READY', 'type': 'utterance', 'annotated_text': '[Ready](concept:ready).'},
    ])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    steps = task.teaching_plan.lesson('learn#core').steps
    assert steps[0].unit.text == 'Ready.'
    assert steps[1].unit.text == 'tea'
    assert not any(step.issues for step in steps)
    assert not prerequisite_issues(course.focus_view.context(), [task.task_source], set())
    assert not derivation_errors(course)


def test_failed_generated_introduction_is_reported_without_an_authored_example(course):
    add_gate(course, 'Words')
    add_task(course, ['tea'], [])
    errors = derivation_errors(course)
    assert any('Introduction ' in issue.message and ':introduction:lexical:' in issue.message for issue in errors)
    for issue in errors:
        TaskDiagnosticDetails.model_validate(issue.details)
    task = compile_level_export(course.focus_level_dir).tasks[0]
    gates = prerequisite_issues(course.focus_view.context(), [task.task_source], set())
    assert gates
    for issue in gates:
        TaskDiagnosticDetails.model_validate(issue.details)


def test_runtime_target_gates_remain_checked_without_authored_models(course):
    add_gate(course, 'Request')
    path = course.course_dir / 'course.yaml'
    metadata = yaml.safe_load(path.read_text())
    metadata['exercise_source'] = 'runtime'
    path.write_text(yaml.safe_dump(metadata, sort_keys=False))
    add_task(course, ['request'], [])
    task = compile_level_export(course.focus_level_dir).tasks[0]
    assert prerequisite_issues(course.focus_view.context(), [task.task_source], set())


def test_unrelated_malformed_material_cannot_silently_skip_scoped_closure(course):
    add_task(course, ['tea'], [p('TEA', 'tea', '[Tea](concept:tea).')])
    add_task(course, ['water', 'request'], [
        p('BAD', 'request', '[[Water](concept:water) please](concept:request).'),
    ], task_id='later')
    context = course.focus_view.context()
    baseline = validate_task_files(context, task_ids=['later'])
    assert any(issue.rule == 'task-derivation-provider_mismatch' for issue in baseline)
    sources = list(course.focus_view.repository().load_level_tasks().tasks)
    malformed = sources[0].document.model_copy(deep=True)
    malformed.exercises[0].text = 'Coffee.'
    scoped = validate_task_files(context, task_ids=['later'], task_document_overrides={'learn': malformed})
    blocked = [issue for issue in scoped if issue.rule == 'task-derivation-blocked']
    assert len(blocked) == 1
    assert blocked[0].severity == 'ERROR'
    assert blocked[0].details['task_id'] == 'later'
    assert 'must match' in blocked[0].message
    TaskDiagnosticDetails.model_validate(blocked[0].details)
    # Direct callers must also see that no closure result was obtained.
    sources[0] = replace(sources[0], document=malformed)
    assert any(issue.rule == 'task-derivation-blocked' for issue in
               derivation_issues(context, iter(sources), set(), task_ids={'later'}))
    whole = validate_task_files(context, task_document_overrides={'learn': malformed})
    assert any(issue.rule == 'task-derivation-blocked' and issue.details['task_id'] == 'later'
               for issue in whole)
    # Export and addressed inspection fail visibly instead of returning a
    # successful teaching plan for the unaffected-looking task.
    with pytest.raises(ValueError, match='must match'):
        compile_task_teaching_plans(context, sources)
    sources[0].path.write_text(yaml.safe_dump(task_document_payload(malformed), sort_keys=False))
    response = TaskValidationResponse.model_validate(validate_task_material('plan', 'main', task_id='later'))
    assert response.error_count > 0
    assert any(issue.rule == 'task-derivation-blocked' for issue in response.issues)
    with pytest.raises(ValueError, match='must match'):
        get_material_annotation_candidates('plan', 'main', 'Water please.',
            address=address('BAD', 'later'), analyzer='exact')


@pytest.mark.parametrize('valid_introduction', [False, True])
def test_standalone_export_and_consumers_share_validated_level_preparation(course, valid_introduction):
    item = 'Tea' if valid_introduction else 'Water'
    add_task(course, ['tea', 'water', 'request'], [
        p('REQUEST', 'request', f'[[{item}](concept:{item.lower()}) please](concept:request).'),
    ])
    add_task(course, [], [
        {'id': 'REUSE', 'type': 'utterance', 'annotated_text': '[[Tea](concept:tea) please](concept:request).'},
    ], task_id='later')
    context = course.focus_view.context()
    level = compile_level_export(context)
    task = level.task_by_id['later']
    catalog = build_context_concept_catalog(context)
    standalone = compile_task_export(context, task.task_source, catalog)
    anki_level, anki_task = _ensure_compiled_task(context, task.task_source)
    jetway_task = _compiled_task_for_source(context, task.task_source, catalog)
    for consumer in (standalone, anki_task, jetway_task):
        assert consumer.teaching_plan == task.teaching_plan
        assert resolve_task_introduction_units(consumer) == resolve_task_introduction_units(task)
    assert anki_level.tasks == (anki_task,)
    request = ProviderGraph(context.target_inventory).resolve_ref('request')
    forged = compile_task_export(context, task.task_source, catalog,
        prior_teaching={'later#core': frozenset({request})})
    assert forged.teaching_plan == task.teaching_plan
    prepared = task.teaching_plan.lesson('later#core').available_before
    assert (request in prepared) == valid_introduction
    material = material_context(course, address('REUSE', 'later'))
    assert material.available == set(prepared)
    response = get_material_annotation_candidates('plan', 'main', 'Tea please.',
        address=address('REUSE', 'later'), analyzer='exact')
    assert (response.proposals.valid_candidate_count > 0) == valid_introduction
    errors = derivation_errors(course)
    assert any(issue.rule == 'task-derivation-unprepared_concept' and issue.details['task_id'] == 'later'
               for issue in errors) == (not valid_introduction)


def test_standalone_export_uses_unsaved_source_override_in_the_level_snapshot(course):
    add_task(course, ['tea', 'water', 'request'], [
        {'id': 'TEA', 'type': 'utterance', 'annotated_text': '[Tea](concept:tea).'},
        {'id': 'WATER', 'type': 'utterance', 'annotated_text': '[Water](concept:water).'},
        p('REQUEST', 'request', '[[Tea](concept:tea) please](concept:request).'),
    ])
    add_task(course, [], [], task_id='later')
    context = course.focus_view.context()
    sources = list(course.focus_view.repository().load_level_tasks().tasks)
    override = sources[0].document.model_copy(deep=True)
    graph = ProviderGraph(context.target_inventory)
    request, water = graph.resolve_ref('request'), graph.resolve_ref('water')
    override.exercises[-1].annotated_text = f'[[Water]({water}) please]({request}).'
    changed = replace(sources[0], document=override)
    expected = compile_task_teaching_plans(context, [changed, sources[1]])[0]
    standalone = compile_task_export(context, changed)
    assert standalone.teaching_plan == expected.teaching_plan
    assert standalone.task_source.document == override
    assert any(issue.code == 'provider_mismatch' for lesson in standalone.teaching_plan.lessons
               for step in lesson.steps for issue in step.issues)
    assert not any(step.issues for lesson in compile_level_export(context).tasks[0].teaching_plan.lessons
                   for step in lesson.steps)


def test_unsaved_task_cannot_bypass_failed_earlier_introductions(course):
    add_task(course, ['tea', 'water', 'request'], [
        p('BAD', 'request', '[[Water](concept:water) please](concept:request).'),
    ])
    add_task(course, [], [
        {'id': 'REUSE', 'type': 'utterance', 'annotated_text': '[[Tea](concept:tea) please](concept:request).'},
    ], task_id='later')
    context = course.focus_view.context()
    saved = course.focus_view.repository().load_level_tasks().tasks[-1]
    document = saved.document.model_copy(deep=True)
    document.task = 'draft'
    unsaved = replace(saved, task_id='draft', index=saved.index + 1, document=document)
    compiled = compile_task_export(context, unsaved)
    request = ProviderGraph(context.target_inventory).resolve_ref('request')
    assert compiled.task_id == 'draft'
    assert request not in compiled.teaching_plan.lesson('draft#core').available_before
    assert [item.task_id for item in course.focus_view.repository().load_level_tasks().tasks] == ['learn', 'later']
