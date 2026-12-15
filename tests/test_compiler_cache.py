from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import openl2.courses.construction_matching as matching
from openl2.courses import compiler_cache
from openl2.courses.annotation_validation import validation_context
from openl2.courses.build_session import build_session
from openl2.courses.compiler_cache import CompilerCache, fingerprint
from openl2.courses.construction_matching import Resolver
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.linguistic_analysis import TextAnalyzer
from openl2.courses.material_context import material_context, material_context_session
from openl2.courses.material_derivations import validate_material_derivation
from openl2.courses.viewer.builder import _workspace_from_path
from openl2.courses.viewer.explorer import ExplorerRequest, explore_sentence, explorer_checkpoints

COURSE = Path(__file__).resolve().parents[1] / 'courses/where-are-you'


def checkpoint(name):
    return next(c.address for c in explorer_checkpoints(COURSE) if c.address.exercise_id == name)


def matcher_for(cache):
    course = _workspace_from_path(COURSE)
    session = material_context_session(course, 'main', compiler_cache=cache)
    material = material_context(course, checkpoint('OWN-LOCATION'), _session=session)
    return session, material, session.matcher(material.facts)


def test_memory_hits_reuse_verified_bytes_but_isolate_nested_mutations(tmp_path, monkeypatch):
    checks = []

    def count(value):
        checks.append(fingerprint(value))
        return checks[-1]

    monkeypatch.setattr(compiler_cache, "fingerprint", count)
    cache = CompilerCache(tmp_path)
    data = [{"example": "时间"}]
    cache.put("proof", "one", data)
    data[0]["example"] = "changed"
    cache.get("proof", "one")[0].clear()
    assert cache.get("proof", "one") == [{"example": "时间"}]
    assert len(checks) == 1

    # A new process must still verify anything read from disk.
    other = CompilerCache(tmp_path)
    assert other.get("proof", "one") == other.get("proof", "one") == [{"example": "时间"}]
    assert len(checks) == 2


def test_memory_eviction_counts_utf8_bytes_and_promotes_hits():
    cache = CompilerCache()
    cache.put("proof", "a", "時間")
    size = cache.bytes
    cache.max_bytes = 2 * size
    cache.put("proof", "b", "時間")
    assert cache.bytes == 2 * size
    assert cache.get("proof", "a") == "時間"
    cache.put("proof", "c", "時間")
    assert cache.get("proof", "b") is None
    assert cache.get("proof", "a") == "時間"
    assert cache.bytes == 2 * size
    cache.put("proof", "a", "ab")
    assert cache.bytes == 2 * size - 4


def test_disk_chart_roundtrip_is_independent_and_bypasses_compilation(tmp_path, monkeypatch):
    cache = CompilerCache(tmp_path)
    _session, material, matcher = matcher_for(cache)
    expected = matcher.resolve(material.text, include_chart=True)
    _, _, warm = matcher_for(CompilerCache(tmp_path))
    monkeypatch.setattr(warm, '_resolve', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('Unexpected compile')))
    actual = warm.resolve(material.text, include_chart=True)
    assert actual == expected
    actual['diagnostics']['truncated'] = True
    assert not warm.resolve(material.text)['diagnostics']['truncated']
    assert 'chart' not in warm.resolve(material.text)


def test_same_sentence_reuses_matches_but_not_another_checkpoints_closure(tmp_path):
    cache = CompilerCache(tmp_path)
    before = explore_sentence(COURSE, ExplorerRequest(level='main', text='I am at the office.', checkpoint=checkpoint('OWN-LOCATION'), analyzer='exact'), compiler_cache=cache)
    after = explore_sentence(COURSE, ExplorerRequest(level='main', text='I am at the office.', checkpoint=checkpoint('OFFICE'), analyzer='exact'), compiler_cache=cache)
    assert before.proposals.state == 'unresolved'
    assert any(issue.code == 'unprepared_concept' for c in before.proposals.candidates for issue in c.issues)
    assert after.proposals.state == 'unique'
    assert after.review_status == before.review_status == 'not_checked'
    assert cache.stats['matches_memory_hits'] > 0
    annotation = after.proposals.candidates[0].annotated_text
    session, _, _ = matcher_for(cache)
    material = material_context(_workspace_from_path(COURSE), checkpoint('OFFICE'), _session=session)
    matcher = session.matcher(material.facts)
    inventory = session.context.target_inventory
    empty = validate_material_derivation(inventory, annotation, level='main', analysis=material.facts.analysis, prepared=set(), _matcher=matcher)
    assert empty.issues
    # A selected annotation remains checked against its own complete context.
    inputs = {'level': 'main', 'prepared': set(after.proposals.candidates[0].concept_refs), 'analysis': material.facts.analysis, '_matcher': matcher}
    selected = validate_material_derivation(inventory, annotation, **inputs)
    assert not selected.issues
    selected.issues.extend(empty.issues)
    assert not validate_material_derivation(inventory, annotation, **inputs).issues
    assert cache.stats['validation_memory_hits'] > 0


def test_inventory_edits_and_fact_corrections_invalidate_cached_negative_matches(tmp_path):
    cache = CompilerCache(tmp_path)
    source = load_inventory(COURSE / 'concepts.yaml')
    inventory = source.compile()
    matcher = Resolver.from_inventory(inventory, level='main')
    matcher.compiler_cache = cache
    assert not matcher.resolve('observatory')['solutions']
    payload = source.model_dump(mode='json')
    payload['concept_sets'][0]['concepts'].append({'id':'observatory','text':'observatory','sense':'an astronomical observatory','pos':'noun'})
    updated = CourseInventoryAuthoringSource.model_validate(payload).compile()
    changed = Resolver.from_inventory(updated, level='main')
    changed.compiler_cache = cache
    assert changed.resolve('observatory')['solutions']
    _session, material, contextual = matcher_for(cache)
    contextual.resolve(material.text)
    misses = cache.stats['matches_misses']
    facts = material.facts.analysis.model_copy(deep=True)
    facts.tokens[1].morphology['Tense'] = 'Past'
    corrected = contextual.with_analyzer(TextAnalyzer('en', [facts]))
    corrected.resolve(material.text)
    assert cache.stats['matches_misses'] == misses + 1


def test_teaching_context_tracks_values_even_when_a_set_is_reused():
    refs = {'concept:b', 'concept:a'}
    original = validation_context(None, refs, set(), None, ())
    assert validation_context(None, {'concept:a', 'concept:b'}, set(), None, ()) == original
    assert validation_context(None, refs, None, None, ()) != original
    assert validation_context(None, refs, set(), set(), ()) != original
    assert validation_context(None, set(), refs, None, ()) != original
    refs.add('concept:c')
    assert validation_context(None, refs, set(), None, ()) != original
    refs.remove('concept:c')
    assert validation_context(None, refs, set(), None, ()) == original


def test_separate_inventory_builds_share_proofs_but_recheck_teaching_and_facts(monkeypatch):
    cache = CompilerCache()
    monkeypatch.setattr(matching, "_INVENTORY_CACHE", cache)
    session, material, _ = matcher_for(CompilerCache())
    inventory = session.context.target_inventory
    text = material.content["annotated_text"]
    facts = material.facts.analysis

    def check(available, analysis=facts):
        return validate_material_derivation(
            inventory.model_copy(deep=True), text, level="main", prepared=available, analysis=analysis,
        )

    first = check(set())
    assert first.issues
    misses = cache.stats["validation_misses"]
    first.issues.clear()
    assert check(set()).issues
    assert cache.stats["validation_misses"] == misses
    assert cache.stats["validation_memory_hits"]
    check(set(first.concept_refs))
    assert cache.stats["validation_misses"] > misses
    misses = cache.stats["validation_misses"]
    corrected = facts.model_copy(deep=True)
    corrected.tokens[1].morphology["Tense"] = "Past"
    check(set(), corrected)
    assert cache.stats["validation_misses"] > misses


def test_authoring_can_opt_into_disk_reuse_and_recover_invalid_proofs(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENL2_COMPILER_CACHE_DIR", raising=False)
    isolated, material, matcher = matcher_for(CompilerCache.for_authoring())
    inventory = isolated.context.target_inventory
    text = material.content["annotated_text"]

    def validate(resolver):
        return validate_material_derivation(inventory, text, level="main", analysis=material.facts.analysis,
                                            prepared=set(), _matcher=resolver)

    expected = validate(matcher)
    assert matcher.compiler_cache.root is None
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    matcher.compiler_cache = CompilerCache.for_authoring()
    assert validate(matcher) == expected
    fresh = CompilerCache.for_authoring()
    matcher.compiler_cache = fresh
    assert validate(matcher) == expected
    assert fresh.stats["validation_disk_hits"] > 0
    database = tmp_path / "openl2-compiler.sqlite3"
    assert database.is_file()
    assert not list(tmp_path.rglob("*.json"))
    with closing(sqlite3.connect(database)) as db:
        keys = [key for key, in db.execute("SELECT key FROM proofs WHERE namespace='validation'")]
    assert keys
    for key in keys:
        fresh.put("validation", key, {"unknown_field": True})
    matcher.compiler_cache = CompilerCache.for_authoring()
    assert validate(matcher) == expected
    assert matcher.compiler_cache.stats["validation_writes"] > 0


def test_authoring_writes_in_bounded_groups_and_flushes_at_the_outer_build(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    cache = CompilerCache.for_authoring()

    @build_session
    def nested():
        cache.put("validation", "last", {"state": "checked"})
        assert cache.get("validation", "last") == {"state": "checked"}

    @build_session
    def generate():
        for index in range(256):
            cache.put("matches", str(index), {"index": index})
        assert cache.stats["matches_writes"] == 256
        nested()
        assert cache.stats["validation_writes"] == 0

    generate()
    assert cache.stats["validation_writes"] == 1
    reopened = CompilerCache.for_authoring()
    assert reopened.get("matches", "200") == {"index": 200}
    assert reopened.get("validation", "last") == {"state": "checked"}
    assert reopened.get("matches", "last") is None


def test_authoring_discards_unreadable_or_damaged_local_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    database = tmp_path / "openl2-compiler.sqlite3"
    database.write_bytes(b"not a database")
    cache = CompilerCache.for_authoring()
    assert cache.get("matches", "test") is None
    cache.put("matches", "test", ["fresh"])
    assert cache.get("matches", "test") == ["fresh"]
    assert database.read_bytes() == b"not a database"
    database.unlink()
    other = CompilerCache.for_authoring()
    other.put("matches", "test", ["fresh"])
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE proofs SET value=replace(value, 'fresh', 'stale')")
    assert CompilerCache.for_authoring().get("matches", "test") is None


def test_busy_cache_is_tried_once_per_build_and_recovers_on_the_next(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    cache = CompilerCache.for_authoring()
    connect = sqlite3.connect
    attempts = []

    def limited_connect(*args, **kwargs):
        attempts.append(args[0])
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        return connect(*args, **kwargs)

    @build_session
    def compile_batch(prefix):
        for index in range(300):
            key = f"{prefix}-{index}"
            assert cache.get("matches", key) is None
            cache.put("matches", key, [index])
            assert cache.get("matches", key) == [index]

    monkeypatch.setattr(sqlite3, "connect", limited_connect)
    compile_batch("busy")
    assert len(attempts) == 1
    assert not (tmp_path / "openl2-compiler.sqlite3").exists()
    compile_batch("retry")
    assert len(attempts) == 2
    reopened = CompilerCache.for_authoring()
    assert reopened.get("matches", "busy-0") is None
    assert reopened.get("matches", "retry-299") == [299]


def test_authoring_bounds_large_records_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    cache = CompilerCache.for_authoring()
    content = {"sentence": "七時に会いましょう。" * 512}
    cache.put("matches", "large", content)
    db_path = tmp_path / "openl2-compiler.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        value, = db.execute("SELECT value FROM proofs").fetchone()
    assert isinstance(value, bytes) and len(value) < 1024
    assert CompilerCache.for_authoring().get("matches", "large") == content
    limited = CompilerCache.for_authoring()
    limited.max_entry_bytes = 1024
    assert limited.get("matches", "large") is None
    for bad in (value[:-1], value + b"trailing data", b"unreadable"):
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("UPDATE proofs SET value=?", (bad,))
        assert CompilerCache.for_authoring().get("matches", "large") is None


def test_full_authoring_store_reuses_space_for_recent_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(compiler_cache, "_AUTHORING_DISK_BYTES", 128 * 1024)
    cache = CompilerCache.for_authoring()
    for index in range(400):
        cache.put("validation", str(index), ["a" * 600, index])
    reopened = CompilerCache.for_authoring()
    assert reopened.get("validation", "0") is None
    assert reopened.get("validation", "399") == ["a" * 600, 399]
    assert (tmp_path / "openl2-compiler.sqlite3").stat().st_size <= 128 * 1024
    assert cache.stats["disk_errors"] == 0


def test_authoring_connections_share_atomic_writes_and_survive_contention(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COMPILER_CACHE_DIR", str(tmp_path))
    cache = CompilerCache.for_authoring()
    cache.put("matches", "original", ["unchanged"])
    peer = CompilerCache.for_authoring()
    assert peer.get("matches", "original") == ["unchanged"]
    with closing(sqlite3.connect(tmp_path / "openl2-compiler.sqlite3")) as db:
        db.execute("BEGIN IMMEDIATE")
        peer.put("matches", "local", ["pending"])
        assert peer.get("matches", "local") == ["pending"]
        assert cache.get("matches", "local") is None
        db.rollback()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda n: (cache if n % 2 else peer).put("matches", str(n), [n]), range(12)))
    reopened = CompilerCache.for_authoring()
    assert reopened.get("matches", "original") == ["unchanged"]
    assert all(reopened.get("matches", str(n)) == [n] for n in range(12))


def test_cache_corruption_version_changes_and_concurrent_writes_are_safe(tmp_path):
    cache = CompilerCache(tmp_path)
    key = 'a' * 64
    payload = {'items':[1,2,3], 'truncated':True}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: cache.put('matches', key, payload), range(12)))
    assert CompilerCache(tmp_path).get('matches', key) == payload
    record = tmp_path / 'matches' / f'{key}.json'
    data = json.loads(record.read_text())
    data['payload']['truncated'] = False
    record.write_text(json.dumps(data))
    assert CompilerCache(tmp_path).get('matches', key) is None
    record.write_text('{broken')
    assert CompilerCache(tmp_path).get('matches', key) is None
    record.write_bytes(b'\xff\xfe')
    assert CompilerCache(tmp_path).get('matches', key) is None
    assert CompilerCache(tmp_path).get('matches', 'b'*64) is None
    # Cache availability must not determine compiler correctness.
    unavailable = CompilerCache(Path('/dev/null'))
    unavailable.put('matches', key, payload)
    assert unavailable.get('matches', key) == payload


def test_limits_anchors_and_compiler_versions_have_distinct_cache_keys(tmp_path, monkeypatch):
    source = CourseInventoryAuthoringSource.model_validate({
        'course':'sample','language':'en','concept_sets':[
            {'name':'Nouns','kind':'lexical','concepts':[
                {'id':'bank-finance','text':'bank','sense':'a financial institution'},
                {'id':'bank-river','text':'bank','sense':'the side of a river'},
            ]},
        ],
    })
    cache = CompilerCache(tmp_path)
    matcher = Resolver.from_inventory(source.compile())
    matcher.compiler_cache = cache
    original = matcher.resolve('bank')
    assert len(original['solutions']) == 2 and not original['diagnostics']['truncated']
    selected = matcher.graph.resolve_ref('bank-finance')
    anchored = matcher.resolve('bank', lexical_anchors=iter(((0,4,selected),)))
    assert len(anchored['solutions']) == 1
    assert matcher.resolve('bank', lexical_anchors=((0,4,selected),)) == anchored
    limit = matching.SOLUTION_LIMIT
    monkeypatch.setattr(matching,'SOLUTION_LIMIT',1)
    assert matcher.resolve('bank')['diagnostics']['truncated']
    monkeypatch.setattr(matching,'SOLUTION_LIMIT',limit)
    assert not matcher.resolve('bank')['diagnostics']['truncated']
    misses = cache.stats['matches_misses']
    monkeypatch.setattr(matching,'compiler_revision',lambda:'new-compiler')
    assert matcher.resolve('bank') == original
    assert cache.stats['matches_misses'] == misses + 1


def test_compact_viewer_record_fits_disk_limit_without_changing_its_payload(tmp_path):
    payload = {"lessons": [{"lesson_id": f"task-{i}", "concepts": ["coffee", "water"]} for i in range(100)]}
    record = {"schema_version": 1, "key": "snapshot", "checksum": fingerprint(payload), "payload": payload}
    compact = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    pretty = json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    limit = (len(compact.encode()) + len(pretty.encode())) // 2
    cache = CompilerCache(tmp_path, max_entry_bytes=limit)
    cache.put("viewer", "snapshot", payload)
    assert (tmp_path / "viewer" / "snapshot.json").stat().st_size < limit
    reopened = CompilerCache(tmp_path, max_entry_bytes=limit)
    assert reopened.get("viewer", "snapshot") == payload
    assert reopened.stats["viewer_disk_hits"] == 1
