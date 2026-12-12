"""Regressions reproduced by the independent authoring-workflow review."""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from openl2.courses.analysis_store import AnalysisResolution, AnalysisStore, TextLocation
from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result, task_check_id
from openl2.courses.check_findings import describe_finding
from openl2.courses.course_progress import ConceptCounts, course_progress
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.issue_set import IssueSet
from openl2.courses.issues import ValidationIssue
from openl2.courses.lesson_planning import LessonAddress
from openl2.courses.provider_inspection import inspect_provider
from openl2.courses.text_context import text_context
from openl2.courses.viewer import explorer as explorer_module
from openl2.courses.viewer.builder import _lesson_text_locations, _workspace_from_path, build_snapshot
from openl2.courses.viewer.explorer import ExplorerRequest, explore_sentence
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp import construction_tools, course_design
from openl2.mcp.construction_tools import CandidateResponse
from openl2.mcp.schema_contracts import assert_typed_schema, client_input_schema_size
from jsonschema import Draft202012Validator
from mcp.client.stdio import stdio_client
from pydantic import ValidationError

from mcp import ClientSession, StdioServerParameters

DEMO = Path(__file__).resolve().parents[1] / 'courses' / 'where-are-you'


@pytest.fixture
def demo_copy(tmp_path, monkeypatch):
    root = tmp_path / 'courses' / 'where-are-you'
    shutil.copytree(DEMO, root)
    monkeypatch.setenv('OPENL2_COURSES_DIR', str(root.parent))
    return root


def office_location(root):
    source = _workspace_from_path(root).focus_view.repository().load_level_tasks().tasks[0]
    return TextLocation(level='main', task_id=source.task_id, lesson_type='core', exercise_id='OFFICE')


def test_real_transport_validates_canonical_legacy_and_nested_computed_fields(demo_copy, tmp_path):
    workspace = _workspace_from_path(demo_copy)
    address = office_location(demo_copy)
    check = prepare_audit_check(workspace, task_check_id('main', address.task_id))
    submit_audit_result(workspace, AuditCheckResult(check_id=check.check_id, expected_revision=check.revision))
    material = text_context(_workspace_from_path(demo_copy), address)
    original = material.linguistic_analysis.analysis
    assert original is not None
    corrected = original.model_copy(deep=True)
    next(token for token in corrected.tokens if token.text.lower() == 'office').pos = 'VERB'

    async def run():
        params = StdioServerParameters(command=sys.executable, args=['-m', 'openl2.mcp.course_design'],
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src'),
                 'OPENL2_COURSES_DIR': str(demo_copy.parent), 'OPENL2_MCP_LOG_FILE': str(tmp_path / 'mcp.log')})
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            for name, tool in tools.items():
                assert_typed_schema(tool.inputSchema, name=name)
                assert client_input_schema_size(tool.inputSchema) <= 5000
                assert_typed_schema(tool.outputSchema, name=name)

            async def call(tool_name, **args):
                args = {'course': 'where-are-you', 'level': 'main', **args}
                Draft202012Validator(tools[tool_name].inputSchema).validate(args)
                result = await client.call_tool(tool_name, args)
                assert not result.isError, [c.text for c in result.content if c.type == "text"]
                Draft202012Validator(tools[tool_name].outputSchema).validate(result.structuredContent)
                return result.structuredContent

            state = await call('get_text_analysis_state', location=address.model_dump(mode='json'))
            assert state['facts']['revision'] == state['linguistic_analysis']['analysis_revision']
            assert state['text_location'] == state['address']
            predictions = await call('get_material_prediction_states', texts=['Office.'])
            assert predictions['predictions'][0]['facts']['revision']
            provider = await call('inspect_concept_set_providers', name='PlaceNoun')
            assert provider['returned_option_count'] == len(provider['options'])
            summary = await call('inspect_course_progress')
            assert summary['counts']['verified_target_count'] == 7
            assert summary['counts']['verified_introduction_count'] == 7
            prepared = await call('prepare_refactor_analysis', operations=[{
                'op':'set_text_analysis', 'location':address.model_dump(mode='json'),
                'analysis':original.model_dump(mode='json'), 'reason':'Reviewed transport preview; leave saved evidence unchanged',
            }])
            preview = await call('apply_refactor_batch', batch_ids=[prepared['batch_id']])
            assert preview['ok'], preview
            args = {'location': address.model_dump(mode='json'), 'text': material.text, 'analyzer': 'exact'}
            saved = await call('get_text_annotation_candidates', **args)
            assert saved['review_status'] == 'clean'
            preview = await call('get_text_annotation_candidates', **args, analysis=corrected.model_dump(mode='json'))
            assert next(token for token in preview['analysis']['tokens'] if token['text'].lower() == 'office')['pos'] == 'VERB'
            assert preview['review_status'] == 'not_checked'
            assert preview.get('review_revision') is None
            assert preview['returned_candidate_count'] == len(preview['proposals']['candidates'])
            # Reinspection shows that previewing never changed the saved review.
            saved = await call('get_text_annotation_candidates', location=address.model_dump(mode='json'), text=material.text, analyzer='exact')
            assert saved['review_status'] == 'clean'
            state = await call('get_text_analysis_state', location=address.model_dump(mode='json'))
            await call('apply_text_analysis_correction', location=address.model_dump(mode='json'),
                analysis=original.model_dump(mode='json'), reason='Transport regression: reviewed base form',
                expected_content_hash=state['content_hash'], expected_analysis_revision=state['linguistic_analysis']['analysis_revision'])
            state = await call('get_text_analysis_state', location=address.model_dump(mode='json'))
            assert state['linguistic_analysis']['source'] == 'correction'
            await call('apply_text_analysis_correction', location=address.model_dump(mode='json'), analysis=None,
                reason='Transport regression: discard correction',
                expected_content_hash=state['content_hash'], expected_analysis_revision=state['linguistic_analysis']['analysis_revision'])
            # Selecting an unreviewed example must not approve the task walkthrough.
            await call('clear_audit_results', results=[{'check_id': check.check_id, 'expected_revision': check.revision}])
            unreviewed = address.model_copy(update={'exercise_id':'OWN-LOCATION'})
            preview = await call('get_text_annotation_candidates', text='I am at the cafe.',
                location=unreviewed.model_dump(mode='json'), analyzer='exact')
            assert preview['proposals']['state'] == 'unique'
            choice = await call('apply_select_text_annotation', location=unreviewed.model_dump(mode='json'),
                candidate_id=preview['proposals']['automatic_candidate_id'], automatic=True,
                expected_content_hash=preview['content_hash'], expected_analysis_revision=preview['linguistic_analysis']['analysis_revision'])
            assert choice['review_status'] == preview['review_status']
            assert choice['review_status'] in {'not_checked', 'stale'}

    asyncio.run(run())


def test_conflicting_aliases_are_rejected_and_equivalent_aliases_round_trip(demo_copy):
    workspace = _workspace_from_path(demo_copy)
    address = office_location(demo_copy)
    state = text_context(workspace, address).linguistic_analysis
    resolution = state.model_dump(mode='json')
    assert AnalysisResolution.model_validate(resolution) == state
    resolution['revision'] = 'different-save-token'
    with pytest.raises(ValidationError, match='Conflicting values'):
        AnalysisResolution.model_validate(resolution)
    source = load_inventory(demo_copy / 'concepts.yaml').compile()
    provider = inspect_provider(source, 'PlaceNoun')
    bad = provider.model_dump(mode='json')
    bad['defined_concept_refs'] = ['concept:conflicting-other']
    with pytest.raises(ValidationError, match='Conflicting values'):
        type(provider).model_validate(bad)
    facts = state.model_dump(mode='json')
    candidate = {'content_hash': 'revision', 'proposals': {'text': 'Office.', 'inventory_revision': 'rev', 'state': 'unique', 'candidates': []},
        'facts': facts, 'linguistic_analysis': state, 'prepared': ['one'], 'available_concept_refs': ['one']}
    assert CandidateResponse.model_validate(candidate).available_concept_refs == ['one']
    candidate['available_concept_refs'] = ['other']
    with pytest.raises(ValidationError, match='Conflicting values'):
        CandidateResponse.model_validate(candidate)
    counts = ConceptCounts(verified_target_count=4)
    assert ConceptCounts.model_validate(counts.model_dump()).verified_target_count == 4
    with pytest.raises(ValidationError, match='Conflicting values'):
        ConceptCounts(verified_target_count=4, verified_introduction_count=3)


def two_level_course(root):
    root.mkdir()
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(value), encoding='utf-8')
    save(root / 'course.yaml', {'course_id':'probe', 'name':'Probe', 'framework_id':'probe', 'default_track':'en',
        'default_level':'a1', 'tracks':{'en':{'language':'en'}}, 'exercise_source':'course'})
    save(root / 'concepts.yaml', {'course':'probe','language':'en','concept_sets':[
        {'name':'Words','level':'a1','kind':'lexical','concepts':[{'id':word,'text':word,'sense':'the drink '+word} for word in ['tea','water']]},
        {'name':'Item','concepts':['concept:tea']}, {'name':'Requests','level':'a1','kind':'skill','skill':{'name':'Requesting','type':'construction'},
        'concepts':[{'id':'request','text':'<Item> please'}]}]})
    lessons = {'a1': {'task':'learn','outcome':'Request a drink.','lessons':[{'type':'core','title':'Request','concepts':['tea','water','request'],
        'exercises':[{'id':'TEA','type':'utterance','annotated_text':'[Tea](concept:tea).'}, {'id':'WATER','type':'utterance','annotated_text':'[Water](concept:water).'},
        {'id':'BAD','type':'presentation','presentation_concepts':['request'],'explanation':'Teach the request.',
         'annotated_text':'[[Water](concept:water) please](concept:request).'}]}]},
        'a2': {'task':'recall','outcome':'Make a request.','lessons':[{'type':'core','title':'Recall','concepts':[],
            'exercises':[{'id':'USE','type':'utterance','annotated_text':'[[Tea](concept:tea) please](concept:request).'}]}]}}
    for level, task in lessons.items():
        save(root / level / 'level.yaml', {'outcomes':[]})
        save(root / level / 'tasks.yaml', {'tasks':[task['task']]})
        save(root / level / 'tasks' / (task['task'] + '.yaml'), task)
    return root


def test_progress_carries_verified_concepts_between_levels_in_one_read(tmp_path, monkeypatch):
    from openl2.courses.exports import compiler

    root = two_level_course(tmp_path / "probe")
    for level, task, concepts, text in [
        ("a1", "learn", ["tea"], "[Tea](concept:tea)."),
        ("a2", "recall", ["request"], "[[Tea](concept:tea) please](concept:request)."),
    ]:
        path = root / level / "tasks" / f"{task}.yaml"
        source = yaml.safe_load(path.read_text())
        lesson = source["lessons"][0]
        lesson["concepts"] = concepts
        lesson["exercises"] = [dict(id="INTRO", type="presentation", presentation_concepts=concepts,
                                    explanation="Offer a drink.", annotated_text=text)]
        if level == "a2":
            lesson["exercises"][0]["analysis"] = {
                "text": "Tea please.",
                "tokens": [
                    dict(text="Tea", start=0, end=3, pos="NOUN", dependency="ROOT", head_start=0),
                    dict(text="please", start=4, end=10, pos="INTJ", dependency="intj", head_start=0),
                    dict(text=".", start=10, end=11, pos="PUNCT", dependency="punct", head_start=0),
                ],
            }
        path.write_text(yaml.safe_dump(source))
    inventory_path = root / "concepts.yaml"
    source = yaml.safe_load(inventory_path.read_text())
    request = source["concept_sets"][-1]["concepts"][0]
    request.update(pattern="drink -[intj]-> polite", drink="<Item>", polite="please")
    inventory_path.write_text(yaml.safe_dump(source))

    # A second read of the earlier level could observe a different revision.
    monkeypatch.setattr(compiler, "verified_prior_level_teaching_refs", lambda context: frozenset())
    progress = course_progress(CourseWorkspace(root, focus="a2"))
    assert [entry.status for entry in progress.introductions] == ["verified", "verified"]
    assert [level.counts.available_target_count for level in progress.levels] == [1, 2]


def test_failed_earlier_introduction_never_becomes_available_in_another_client(tmp_path, monkeypatch):
    root = two_level_course(tmp_path / 'probe')
    workspace = CourseWorkspace(root, focus='a2', cache_contexts=True)
    graph = workspace.focus_view.context().target_inventory
    request_ref = next(f'concept:{s.key}.{c.key}' for s in graph.skills for c in s.concepts if c.text == '<Item> please')
    progress = course_progress(workspace)
    assert request_ref not in progress.levels[1].available_target_refs
    address = TextLocation(level='a2', task_id='recall', lesson_type='core', exercise_id='USE')
    assert request_ref not in text_context(workspace, address).available_concept_refs
    exported = compile_level_export(root / 'a2')
    assert request_ref not in exported.tasks[0].teaching_plan.lessons[0].available_after
    for selected in [None, address]:
        result = explore_sentence(root, ExplorerRequest(level='a2', text='Tea please.', address=selected, analyzer='exact'))
        assert result.proposals.state == 'unresolved'
        assert any(issue.code == 'unprepared_concept' for candidate in result.proposals.candidates for issue in candidate.issues)
    monkeypatch.setattr(construction_tools, 'resolve_course', lambda *args, **kwargs: CourseWorkspace(root, focus='a2'))
    result = construction_tools.get_text_annotation_candidates('probe', 'a2', 'Tea please.', location=address, analyzer='exact')
    assert result.proposals.state == 'unresolved'
    records, _ = course_design._lesson_availability(root / 'a2', LessonAddress(task_id='recall', type='core'))
    assert next(row for row in records if row['ref'] == request_ref)['availability'] == 'unavailable'


def test_diagnostics_retain_distinct_spans_even_with_the_same_location_and_concept(demo_copy):
    inventory = load_inventory(demo_copy / 'concepts.yaml').compile()
    ref = next('concept:' + c.key for c in inventory.concepts if c.text == 'office')
    result = validate_annotation(inventory, f'your [office]({ref}) to [office]({ref}) to', prepared=set())
    problems = [issue for issue in result.issues if issue.code in {'uncovered_text', 'unprepared_concept'}]
    assert len(problems) == 5
    issues = [ValidationIssue('ERROR', 'task-derivation-' + problem.code, 'task.yaml', problem.message, details={
        'address': office_location(demo_copy).model_dump(), 'concept_refs':problem.concept_refs,
        'start':problem.start, 'end':problem.end}) for problem in problems]
    assert len(IssueSet.from_iterable(issues)) == 5
    assert len({describe_finding(issue).id for issue in issues}) == 5


@pytest.mark.parametrize('client', ['viewer','mcp'])
@pytest.mark.parametrize('changed_source', ['inventory', 'analysis'])
def test_analysis_rejects_source_changed_during_matching(demo_copy, monkeypatch, client, changed_source):
    module = explorer_module if client == 'viewer' else construction_tools
    propose = module.propose_annotations
    def mutate(*args, **kwargs):
        result = propose(*args, **kwargs)
        if changed_source == 'inventory':
            path = demo_copy / 'concepts.yaml'
            if path.is_file():
                path.write_text(path.read_text().replace('text: office', 'text: station'))
            else:
                local_path = demo_copy / 'local_concepts.yaml'
                local_path.write_text(
                    "concept_sets:\n- name: Mutated\n  level: main\n  kind: lexical\n  concepts:\n"
                    "  - id: mutated-probe\n    text: mutatedprobe\n    sense: probe\n"
                )
        else:
            material = text_context(_workspace_from_path(demo_copy), office_location(demo_copy))
            analysis = material.linguistic_analysis.analysis.model_copy(deep=True)
            analysis.tokens[-1].pos = 'VERB'
            AnalysisStore(demo_copy).save_prediction('en', analysis)
        return result
    monkeypatch.setattr(module, 'propose_annotations', mutate)
    if client == 'mcp':
        monkeypatch.setattr(construction_tools, 'resolve_course', lambda *args, **kwargs: _workspace_from_path(demo_copy))
    with pytest.raises(ValueError, match='changed during inspection'):
        if client == 'viewer':
            explore_sentence(demo_copy, ExplorerRequest(level='main', text='I am at the office.', analyzer='exact'))
        else:
            construction_tools.get_text_annotation_candidates('where-are-you','main','I am at the office.',analyzer='exact')


def test_viewer_exposes_stable_nonexercise_locations(demo_copy):
    snapshot = build_snapshot(demo_copy)
    lesson = next(lesson for lesson in snapshot.lessons if lesson.kind == 'perform')
    assert lesson.text_locations
    assert any(location.turn_index is not None for location in lesson.text_locations.values())
    assert snapshot.linguistic_coverage.model_dump().get('unchecked_text_count') is not None


def test_preview_field_locations_preserve_opaque_ids_and_field_identity():
    text = {'annotated_text': '[Tea](concept:tea).'}
    for lesson, expected in [
        ({'type':'listening', 'name':'listen', 'cues':[{'id':'C:1', **text}]},
            {'cues.0.text': {'cue_id':'C:1'}}),
        ({'type':'writing', 'name':'write', 'support_blocks':[{'id':'B:1', **text}]},
            {'support_blocks.0.text': {'block_id':'B:1'}}),
        ({'type':'reading', 'name':'read', 'passage':dict(text), 'questions':[{'id':'Q:1',
            'question':dict(text), 'reference_answer':dict(text), 'choices':[dict(text)]}]},
            {'passage.text':{'block_id':'passage'}, 'questions.0.question.text':{'block_id':'question:Q:1'},
             'questions.0.reference_answer.text':{'block_id':'answer:Q:1'},
             'questions.0.choices.0.text':{'block_id':'choice:Q:1:0'}}),
        ({'type':'perform', 'scenario':{'turns':[{'role':'learner', **text, 'expect_annotated_text':'[Water](concept:water).'}]}},
            {'scenario.turns.0.text':{'turn_index':0, 'field':'annotated_text'},
             'scenario.turns.0.expect':{'turn_index':0, 'field':'expect_annotated_text'}}),
    ]:
        locations = _lesson_text_locations('a1', 'task', lesson)
        assert set(locations) == set(expected)
        for key, identity in expected.items():
            assert all(getattr(locations[key], field) == value for field, value in identity.items())


def test_stale_published_teaching_progress_is_never_reused(demo_copy):
    progress = course_progress(_workspace_from_path(demo_copy))
    progress.levels[0].available_target_refs = []
    result = explore_sentence(demo_copy, ExplorerRequest(level='main', text='I am at the office.', analyzer='exact'),
        teaching_progress=progress, teaching_progress_revision='old-source')
    assert result.proposals.valid_candidate_count > 0
