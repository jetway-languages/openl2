from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from openl2.courses import course_project, repository
from openl2.courses.build_session import build_read, build_session
from openl2.courses.cli import app, collect_course_validation_issues, collect_level_validation_issues
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.exercise_preview import build_exercise_preview_context
from openl2.courses.inventory_models import LexicalConcept, TargetCourseInventory
from openl2.courses.viewer.builder import build_snapshot
from openl2.courses.workspace import CourseWorkspace

COURSE = Path(__file__).resolve().parents[1] / 'courses/where-are-you'


def test_session_reuses_nested_reads_but_never_leaks_between_builds_or_threads():
    def load():
        return object()

    @build_session
    def inner():
        return build_read('test', 'one', load)

    @build_session
    def outer():
        first = inner()
        assert inner() is first
        return first

    assert outer() is not outer()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: outer(), range(2)))
    assert results[0] is not results[1]

    @build_session
    def failing():
        inner()
        raise ValueError('test')

    with pytest.raises(ValueError):
        failing()
    assert inner() is not inner()


def test_preview_reuses_only_the_current_inventory_index():
    def inventory(sense):
        word = LexicalConcept(key='bank', language='en', text='bank', sense=sense)
        return TargetCourseInventory(course='sample', language='en', concepts=[word])

    river = inventory('side of a river')
    money = inventory('financial institution')
    target = {'ref': 'concept:bank', 'text': 'the bank'}

    @build_session
    def render():
        first = build_exercise_preview_context([target], [], inventory=river)
        other_task = build_exercise_preview_context([], [], inventory=river)
        other_track = build_exercise_preview_context([target], [], inventory=money)
        assert first.catalog is other_task.catalog
        assert first.resolve_ref is other_task.resolve_ref
        assert not other_task.focus_targets
        assert first.focus_targets['concept:bank']['text'] == 'the bank'
        assert first.catalog['concept:bank']['text'] == 'bank'
        assert first.catalog['concept:bank']['sense'] == 'side of a river'
        assert other_track.catalog['concept:bank']['sense'] == 'financial institution'
        # Standalone previews resolve aliases from the current targets alone.
        assert build_exercise_preview_context([target], []).resolve_ref('bank') == 'concept:bank'
        assert build_exercise_preview_context([], []).resolve_ref('bank') == 'bank'
        return first.catalog

    assert render() is not render()


def test_snapshot_build_reads_each_task_level_and_metadata_once(monkeypatch):
    task_reads, metadata_reads = [], []
    original_tasks = repository.load_level_tasks
    original_metadata = course_project._load_course_metadata

    def tasks(path, *, required=False):
        task_reads.append((path, required))
        return original_tasks(path, required=required)

    def metadata(path, *, required=True):
        metadata_reads.append((path, required))
        return original_metadata(path, required=required)

    monkeypatch.setattr(repository, 'load_level_tasks', tasks)
    monkeypatch.setattr(course_project, '_load_course_metadata', metadata)
    first = build_snapshot(COURSE, include_validation=False, include_evidence=False)
    assert len(task_reads) == len(set(task_reads))
    assert len(metadata_reads) == len(set(metadata_reads))
    assert task_reads and metadata_reads
    task_reads.clear()
    metadata_reads.clear()
    second = build_snapshot(COURSE, include_validation=False, include_evidence=False)
    assert task_reads and metadata_reads  # New builds must read the current source.
    for snapshot in (first, second):
        snapshot.course.generated_at = ''
    assert first == second


@pytest.mark.parametrize('entry', ['cli', 'workspace', 'course', 'level'])
def test_validation_reuses_metadata_only_until_the_next_invocation(monkeypatch, entry):
    reads = []
    original = course_project._load_course_metadata

    def metadata(path, *, required=True):
        reads.append((path, required))
        return original(path, required=required)

    monkeypatch.setattr(course_project, '_load_course_metadata', metadata)
    workspace = CourseWorkspace(COURSE)
    for _ in range(2):
        reads.clear()
        if entry == 'cli':
            result = CliRunner().invoke(app, ['validate', str(COURSE), '--scope', 'all'])
            assert result.exit_code == 0, result.output
        elif entry == 'workspace':
            workspace.issues(scope='all', include_persisted_audits=True)
        elif entry == 'course':
            collect_course_validation_issues(COURSE)
        else:
            collect_level_validation_issues(COURSE, 'all')
        assert reads
        assert len(reads) == len(set(reads))


def test_provider_index_preserves_precedence_qualification_and_ambiguity():
    def group(key, name, level):
        return SimpleNamespace(key=key, name=name, level=level, templates=[], concepts=[])

    graph = ProviderGraph(SimpleNamespace(concept_sets=[
        group('local', 'Nouns', 'a1'), group('later', 'Nouns', 'a2'), group('shared', 'Nouns', None),
        group('one', 'Verbs', 'a1'), group('two', 'Verbs', 'a2'),
        group('unicode', 'Straße', None), group('Nouns', 'Canonical wins', 'b1'),
    ], concepts=[], skills=[]), level='a1')
    assert graph.group_key('Nouns') == 'Nouns'  # Exact canonical keys win.
    assert graph.group_key('nouns') == 'local'
    assert graph.group_key('nouns', 'a2') == 'later'
    assert graph.group_key('nouns', 'b2') == 'shared'
    assert graph.group_key('A2/NOUNS') == 'later'
    assert graph.group_key('None/Nouns') == 'shared'
    assert graph.group_key('STRASSE') == 'unicode'
    assert graph.group_key('Verbs', 'b1') == 'two'
    with pytest.raises(ValueError, match='Ambiguous provider set'):
        graph.group_key('Verbs', '00')
    with pytest.raises(ValueError, match='Unknown provider set'):
        graph.group_key('Absent')
