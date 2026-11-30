from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from openl2.courses.analyzers import (
    ANALYZER_REGISTRY,
    AnalyzerConfig,
    analyze_texts,
    get_analyzer,
    is_analyzer_registered,
    register_analyzer,
)
from openl2.courses.cli import app
from openl2.courses.context import resolve_course_contexts
from openl2.courses.inventory_storage import inventory_paths, load_inventory
from openl2.courses.libraries import (
    LibraryManifest,
    library_concept_files,
    load_library,
    parse_library_spec,
    resolve_library_dir,
    validate_library,
    version_satisfies,
)
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


def test_analyzer_registry_default_and_custom(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_analyzer_registered("stanza")
    monkeypatch.setitem(ANALYZER_REGISTRY, "mock_ud", lambda lang, cfg: (
        lambda texts: [
            LinguisticAnalysis(
                text=t,
                tokens=[AnalysisToken(text=t, start=0, end=len(t), lemma=t.lower(), pos="NOUN", dependency="root", head_start=0)],
                provenance=f"mock:{cfg.model or lang}",
            )
            for t in texts
        ]
    ))
    cfg = AnalyzerConfig(provider="mock_ud", model="de-custom")
    fn = get_analyzer("de", cfg)
    results = fn(["Haus"])
    assert len(results) == 1
    assert results[0].provenance == "mock:de-custom"
    assert analyze_texts(["Buch"], "de", cfg)[0].tokens[0].lemma == "buch"

    with pytest.raises(ValueError, match="Unknown analyzer provider"):
        get_analyzer("de", AnalyzerConfig(provider="nonexistent_provider"))


def test_parse_library_spec_and_semver_constraints() -> None:
    assert parse_library_spec("de@^1.0") == ("de", "^1.0")
    assert parse_library_spec("de") == ("de", None)
    assert version_satisfies("1.0.0", "^1.0")
    assert version_satisfies("1.5.2", "^1.0")
    assert not version_satisfies("2.0.0", "^1.0")
    assert not version_satisfies("0.9.9", "^1.0")
    assert version_satisfies("1.2.0", ">=1.1.0")
    assert version_satisfies("1.2.3", "1.2.3")
    assert not version_satisfies("1.2.4", "1.2.3")
    assert version_satisfies("0.2.3", "^0.2.0")
    assert not version_satisfies("0.3.0", "^0.2.0")


def _write_mini_library(root: Path, lang: str = "de", version: str = "1.0.0", provider: str = "stanza") -> Path:
    lib = root / lang
    (lib / "skills").mkdir(parents=True)
    (lib / "lexicon").mkdir(parents=True)
    (lib / "library.yaml").write_text(yaml.safe_dump({
        "language": lang,
        "version": version,
        "analyzer": {"provider": provider, "model": lang},
    }))
    (lib / "skills" / "syntax.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Simple clauses",
            "kind": "skill",
            "skill": {"type": "syntax", "name": "Simple clauses"},
            "concepts": [{
                "id": "verb-obj",
                "text": "Verb Objekt",
                "sense": "transitive verb with object",
                "pattern": "verb -[obj]-> obj; verb << obj",
                "verb": "<VERB>",
                "obj": "<NOUN>",
                "aliases": ["v-o-legacy"],
            }],
        }]
    }))
    (lib / "lexicon" / "k.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Lexicon (K)",
            "kind": "lexical",
            "concepts": [{
                "id": "kaffee",
                "text": "der Kaffee",
                "sense": "heißes Getränk aus gerösteten Bohnen",
                "pos": "noun",
            }],
        }]
    }))
    (lib / "expressions.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Greetings",
            "kind": "communicative_expression",
            "concepts": [{
                "id": "hallo",
                "text": "Hallo",
                "sense": "informal greeting",
            }],
        }]
    }))
    return lib


def test_load_and_validate_library_globs_and_collisions(tmp_path: Path) -> None:
    lib = _write_mini_library(tmp_path)
    files = library_concept_files(lib)
    assert len(files) == 3
    manifest, source = load_library(lib)
    assert manifest.language == "de"
    assert manifest.version == "1.0.0"
    compiled = source.compile()
    assert len(compiled.concept_sets) == 3
    _, issues = validate_library(lib)
    assert issues == []

    # Alias collision is rejected
    (lib / "lexicon" / "v.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Lexicon (V)",
            "kind": "lexical",
            "concepts": [{"id": "v-o-legacy", "text": "viel", "sense": "a lot", "pos": "adverb"}],
        }]
    }))
    with pytest.raises(ValueError, match="Duplicate concept id"):
        load_library(lib)

    # Unknown analyzer provider is rejected
    bad_lib = _write_mini_library(tmp_path / "bad", provider="does-not-exist")
    _, bad_issues = validate_library(bad_lib)
    assert any(i.rule == "library-analyzer-unknown" for i in bad_issues)

    # Fully decomposed expression triggers warning unless marked idiomatic: true
    decomp_lib = _write_mini_library(tmp_path / "decomp")
    (decomp_lib / "expressions.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Chunks",
            "kind": "communicative_expression",
            "concepts": [
                {
                    "id": "literal-chunk",
                    "text": "der Kaffee",
                    "sense": "literal phrase",
                    "decomposition": "[der Kaffee](concept:kaffee)",
                },
                {
                    "id": "idiom-chunk",
                    "text": "alter Kaffee",
                    "sense": "old news (idiomatic)",
                    "decomposition": "[der Kaffee](concept:kaffee)",
                    "idiomatic": True,
                },
            ],
        }]
    }))
    _, decomp_issues = validate_library(decomp_lib)
    decomp_warnings = [i for i in decomp_issues if i.rule == "library-expression-decomposable"]
    assert len(decomp_warnings) == 1
    assert "literal-chunk" in decomp_warnings[0].message


def test_course_uses_library_with_local_concepts_overlay(tmp_path: Path) -> None:
    libs_root = tmp_path / "libraries"
    _write_mini_library(libs_root, lang="de", version="1.2.0")

    course_dir = tmp_path / "courses" / "demo-de"
    course_dir.mkdir(parents=True)
    (course_dir / "course.yaml").write_text(yaml.safe_dump({
        "course_id": "demo-de",
        "name": "Demo DE",
        "framework_id": "demo",
        "default_track": "de",
        "default_level": "main",
        "instruction_language": "en",
        "uses_library": "de@^1.0",
    }))
    (course_dir / "local_concepts.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Fictional Names",
            "kind": "lexical",
            "support_only": True,
            "concepts": [{"id": "anna-local", "text": "Anna", "sense": "character name", "pos": "proper_noun"}],
        }]
    }))

    paths = inventory_paths(course_dir)
    assert any(p.name == "local_concepts.yaml" for p in paths)
    assert any(p.name == "k.yaml" for p in paths)
    inv = load_inventory(course_dir).compile()
    keys = {c.authoring_id for c in inv.concepts} | {c.authoring_id for s in inv.skills for c in s.concepts}
    assert {"kaffee", "hallo", "verb-obj", "anna-local"} <= keys

    # Version constraint mismatch fails cleanly
    with pytest.raises(ValueError, match="does not satisfy"):
        resolve_library_dir("de@^2.0", libraries_root=libs_root)


def test_german_pilot_library_and_cli_validate() -> None:
    openl2_root = Path(__file__).resolve().parents[1]
    lib_dir = openl2_root / "libraries" / "de"
    manifest, issues = validate_library(lib_dir)
    assert manifest is not None and manifest.language == "de"
    assert issues == []

    result = CliRunner().invoke(app, ["validate", str(lib_dir)])
    assert result.exit_code == 0, result.stdout
    assert "Library: de@1.0.0" in result.stdout
    assert "No issues found" in result.stdout

    # All 3 German courses resolve against the shared library
    for rel in ("courses/cefr/de", "courses/german-relative-clauses", "courses/german-everyday-confidence"):
        ctxs = resolve_course_contexts(openl2_root / rel)
        assert ctxs
        assert any("libraries/de" in str(p) for p in ctxs[0].shard_paths)
        assert all(ctx.target_inventory.concept_levels is not None for ctx in ctxs)


def test_library_course_level_scoping_in_provider_graph() -> None:
    from openl2.courses.construction_providers import ProviderGraph

    openl2_root = Path(__file__).resolve().parents[1]
    contexts = {ctx.level: ctx for ctx in resolve_course_contexts(openl2_root / "courses/cefr/de")}
    a1_graph = ProviderGraph(contexts["a1"].target_inventory, "a1")
    a2_graph = ProviderGraph(contexts["a2"].target_inventory, "a2")
    b1_graph = ProviderGraph(contexts["b1"].target_inventory, "b1")

    # Higher-level skills from the shared library are NOT active at A1
    assert len(a1_graph.dependency_definitions) < len(a2_graph.dependency_definitions)
    assert len(a2_graph.dependency_definitions) <= len(b1_graph.dependency_definitions)
    for ref in a1_graph.dependency_definitions:
        assert a1_graph.definition_levels.get(ref) == "a1"


def test_p0_save_inventory_never_deletes_or_mutates_library(tmp_path: Path) -> None:
    import shutil
    from openl2.courses.inventory_storage import save_inventory

    openl2_root = Path(__file__).resolve().parents[1]
    shutil.copytree(openl2_root / "libraries" / "de", tmp_path / "libraries" / "de")
    shutil.copytree(openl2_root / "courses" / "german-relative-clauses", tmp_path / "courses" / "german-relative-clauses")
    shutil.copytree(openl2_root / "courses" / "cefr", tmp_path / "courses" / "cefr")

    def snapshot_dir(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    lib_before = snapshot_dir(tmp_path / "libraries" / "de")
    rel_before = snapshot_dir(tmp_path / "courses" / "german-relative-clauses")

    # 1. Load & save german-relative-clauses unchanged: zero files created, zero library files deleted
    rel_dir = tmp_path / "courses" / "german-relative-clauses"
    rel_source = load_inventory(rel_dir)
    changed = save_inventory(rel_dir, rel_source)
    assert changed == []
    assert not (rel_dir / "concepts.yaml").exists()
    assert snapshot_dir(tmp_path / "libraries" / "de") == lib_before
    # Reloading still works cleanly
    assert load_inventory(rel_dir).compile().concepts

    # 2. Edit a local chunk in cefr/de/a1: library and sibling course remain byte-identical
    cefr_de = tmp_path / "courses" / "cefr" / "de"
    cefr_source = load_inventory(cefr_de)
    local_set = next(g for g in cefr_source.concept_sets if g.level == "a1" and g.concepts)
    local_set.concepts[0].sense = local_set.concepts[0].sense + " (edited)"
    cefr_changed = save_inventory(cefr_de, cefr_source)
    assert cefr_changed == [cefr_de / "a1" / "local_concepts.yaml"]
    assert snapshot_dir(tmp_path / "libraries" / "de") == lib_before
    assert snapshot_dir(tmp_path / "courses" / "german-relative-clauses") == rel_before

    # 3. Attempting to mutate a shared library set via course save_inventory is rejected
    lib_set = next(g for g in rel_source.concept_sets if g.level is None and g.concepts)
    lib_set.concepts[0].sense = "mutated illegally"
    with pytest.raises(ValueError, match="Cannot overwrite shared language library"):
        save_inventory(rel_dir, rel_source)
    assert snapshot_dir(tmp_path / "libraries" / "de") == lib_before


def test_p1_stable_library_identity_aliases_and_definition_hash(tmp_path: Path) -> None:
    from openl2.courses.inventory_models import CourseConceptReferenceResolver, concept_definition_hash

    lib = _write_mini_library(tmp_path)
    _, src1 = load_library(lib)
    inv1 = src1.compile()
    kaffee1 = next(c for c in inv1.concepts if c.authoring_id == "kaffee")
    assert kaffee1.key == "kaffee"
    hash1 = concept_definition_hash(kaffee1)

    # Alias resolves via CourseConceptReferenceResolver
    resolver = CourseConceptReferenceResolver(inv1)
    assert resolver.resolve("v-o-legacy").endswith(".verb-obj")

    # Refine sense wording: key stays identical, definition_hash changes
    k_path = lib / "lexicon" / "k.yaml"
    data = yaml.safe_load(k_path.read_text())
    data["concept_sets"][0]["concepts"][0]["sense"] = "aromatisches Heißgetränk aus gerösteten Bohnen"
    k_path.write_text(yaml.safe_dump(data, allow_unicode=True))

    _, src2 = load_library(lib)
    inv2 = src2.compile()
    kaffee2 = next(c for c in inv2.concepts if c.authoring_id == "kaffee")
    assert kaffee2.key == kaffee1.key == "kaffee"
    assert concept_definition_hash(kaffee2) != hash1


def test_p1_passage_analysis_abholen_a1_vs_a2_and_cache_key() -> None:
    from openl2.courses.construction_matching import Resolver
    from openl2.courses.linguistic_analysis import TextAnalyzer
    from openl2.courses.passage_analysis import analyze_passage

    openl2_root = Path(__file__).resolve().parents[1]
    ctxs = {c.level: c for c in resolve_course_contexts(openl2_root / "courses/cefr/de")}

    analysis = LinguisticAnalysis(
        text="abholen",
        tokens=[AnalysisToken(text="abholen", start=0, end=7, lemma="abholen", pos="VERB", dependency="root", head_start=0)],
        provenance="test",
    )
    a1_report = analyze_passage(ctxs["a1"].target_inventory, analysis, level="a1")
    a2_report = analyze_passage(ctxs["a2"].target_inventory, analysis, level="a2")

    assert a1_report.prepared_token_count == 0
    assert a1_report.lexical_by_level.get("a2") == 1
    assert a2_report.prepared_token_count == 1

    # Moving a concept from a1 to a2 changes the matcher cache_namespace
    inv_a = ctxs["a1"].target_inventory
    moved_levels = dict(inv_a.concept_levels or {})
    first_a1 = next(ref for ref, lvl in moved_levels.items() if lvl == "a1")
    moved_levels[first_a1] = "a2"
    inv_b = inv_a.model_copy(update={"concept_levels": moved_levels})

    r1 = Resolver.from_inventory(inv_a, TextAnalyzer("de"), "a1")
    r2 = Resolver.from_inventory(inv_b, TextAnalyzer("de"), "a1")
    assert r1.cache_namespace != r2.cache_namespace


def test_p1_readiness_and_jetway_export_scoped_to_course_targets() -> None:
    from openl2.courses.target_validation import validate_target_course
    from openl2.plugins.jetway.sync import course_inventory_payload

    openl2_root = Path(__file__).resolve().parents[1]
    rel_dir = openl2_root / "courses" / "german-relative-clauses"
    res = validate_target_course(rel_dir)
    assert res.accepted
    assert not any(i.code == "course.untargeted_inventory_concept" for i in res.readiness_issues)
    assert len(res.task_refs) == 9

    ev_dir = openl2_root / "courses" / "german-everyday-confidence"
    ev_res = validate_target_course(ev_dir)
    assert ev_res.accepted
    assert not any(i.code == "course.untargeted_inventory_concept" for i in ev_res.readiness_issues)

    # Jetway export includes only course-referenced concepts (not all 683) + definition_hash
    ctx = resolve_course_contexts(rel_dir)[0]
    payload = course_inventory_payload(ctx)
    total_exported = (
        len(payload["lexical_concepts"])
        + len(payload["communicative_expression_concepts"])
        + len(payload["orthography_concepts"])
        + sum(len(s["concepts"]) for s in payload["skills"])
    )
    assert total_exported < 50
    for item in payload["lexical_concepts"]:
        assert "definition_hash" in item
    for skill in payload["skills"]:
        for item in skill["concepts"]:
            assert "definition_hash" in item


def test_p2_default_stanza_analyzer_factory_and_library_analyze_passages(tmp_path: Path) -> None:
    pytest.importorskip("stanza")
    # Default stanza factory actually executes on real text without TypeError/ModuleNotFoundError
    fn = get_analyzer("de", AnalyzerConfig(provider="stanza"))
    analyses = fn(["Guten Tag."])
    assert len(analyses) == 1
    assert analyses[0].text == "Guten Tag."
    assert len(analyses[0].tokens) >= 2

    # analyze-passages accepts a library directory directly and runs through its registered analyzer
    openl2_root = Path(__file__).resolve().parents[1]
    sample = tmp_path / "sample.txt"
    sample.write_text("Guten Tag.", encoding="utf-8")
    result = CliRunner().invoke(app, ["analyze-passages", str(openl2_root / "libraries" / "de"), str(sample)])
    assert result.exit_code == 0, result.stdout + result.stderr
    assert "not inside a courses workspace" not in (result.stdout + result.stderr)


def test_german_a1_compile_compiled_level_export_jetway_contract_and_empty_curriculum(tmp_path: Path) -> None:
    import shutil
    import sys
    from openl2.courses.exports.compiler import compile_level_export
    from openl2.plugins.jetway.sync import course_inventory_payload

    openl2_root = Path(__file__).resolve().parents[1]
    repo_root = openl2_root.parent
    api_path = str(repo_root / "api")
    if api_path not in sys.path:
        sys.path.insert(0, api_path)
    # 1. Real German A1 compile succeeds (including ein-getraenk-bestellen / sache-bitte)
    compiled_a1 = compile_level_export(openl2_root / "courses" / "cefr" / "de" / "a1")
    a1_payload = course_inventory_payload(compiled_a1)
    # Annotation-only local concepts like Anna in sich-vorstellen.yaml are NOT dropped on CompiledLevel
    exported_lex_keys = {item["key"] for item in a1_payload["lexical_concepts"]}
    assert any("anna" in key.lower() for key in exported_lex_keys)

    # 2. Jetway's real CourseImportInventoryRequest accepts compiled library-backed payloads
    # (when jetway's dependencies like pytz are available; otherwise verify exact contract keys)
    try:
        from jetway.model import CourseImportInventoryRequest
    except ImportError:
        CourseImportInventoryRequest = None

    for compiled, payload in [
        (compiled_a1, a1_payload),
        *(
            (c, course_inventory_payload(c))
            for c in (
                compile_level_export(openl2_root / "courses" / "german-relative-clauses"),
                compile_level_export(openl2_root / "courses" / "german-everyday-confidence"),
            )
        ),
    ]:
        if CourseImportInventoryRequest is not None:
            CourseImportInventoryRequest.model_validate(payload)
        else:
            allowed_lex = {"key", "phrase", "sense", "definition_hash", "pos", "components", "matcher_definition"}
            allowed_ortho = {"key", "phrase", "definition_hash"}
            allowed_skill_c = {
                "key",
                "phrase",
                "sense",
                "definition_hash",
                "pos",
                "realizes_concept_key",
                "components",
                "matcher_definition",
            }
            for item in payload["lexical_concepts"] + payload["communicative_expression_concepts"]:
                assert set(item) <= allowed_lex
            for item in payload["orthography_concepts"]:
                assert set(item) <= allowed_ortho
            for skill in payload["skills"]:
                for item in skill["concepts"]:
                    assert set(item) <= allowed_skill_c
            # Also confirm api/jetway/model.py declares definition_hash on the import models
            model_src = (repo_root / "api" / "jetway" / "model.py").read_text(encoding="utf-8")
            assert model_src.count("definition_hash: str | None") >= 3

    # 3. Explicitly empty tasks.yaml (tasks: []) prepares zero concepts
    shutil.copytree(openl2_root / "libraries" / "de", tmp_path / "libraries" / "de")
    shutil.copytree(openl2_root / "courses" / "german-relative-clauses", tmp_path / "courses" / "german-relative-clauses")
    empty_course = tmp_path / "courses" / "german-relative-clauses"
    (empty_course / "tasks.yaml").write_text("tasks: []\n", encoding="utf-8")
    empty_ctx = resolve_course_contexts(empty_course)[0]
    assert empty_ctx.target_teaching_refs == frozenset()
    assert empty_ctx.target_inventory.concept_levels == {}


def test_english_provider_specificity_shared_office_id_and_jetway_set_prereqs() -> None:
    from openl2.courses.annotation_validation import propose_annotations
    from openl2.courses.exports.compiler import compile_level_export
    from openl2.plugins.jetway.sync import course_inventory_payload

    openl2_root = Path(__file__).resolve().parents[1]
    wl_ctx = resolve_course_contexts(openl2_root / "courses" / "work-location")[0]
    en_b1 = resolve_course_contexts(openl2_root / "courses" / "cefr" / "en")[-1]

    # 1. Shared mastery ID: work-location 'office' and cefr/en 'office-2' resolve to the same key
    assert wl_ctx.concept_resolver.resolve("office") == en_b1.concept_resolver.resolve("office-2") == "concept:office"

    # 2. Provider specificity: 'The cafe.' matches the-place; 'The book.' does NOT earn the-place
    the_place = wl_ctx.concept_resolver.resolve("the-place")
    cafe_ref = wl_ctx.concept_resolver.resolve("cafe")
    cafe_analysis = LinguisticAnalysis(
        text="The cafe.",
        tokens=[
            AnalysisToken(text="The", start=0, end=3, lemma="the", pos="DET", dependency="det", head_start=4),
            AnalysisToken(text="cafe", start=4, end=8, lemma="cafe", pos="NOUN", dependency="root", head_start=4),
            AnalysisToken(text=".", start=8, end=9, lemma=".", pos="PUNCT", dependency="punct", head_start=4),
        ],
        provenance="test",
    )
    book_analysis = LinguisticAnalysis(
        text="The book.",
        tokens=[
            AnalysisToken(text="The", start=0, end=3, lemma="the", pos="DET", dependency="det", head_start=4),
            AnalysisToken(text="book", start=4, end=8, lemma="book", pos="NOUN", dependency="root", head_start=4),
            AnalysisToken(text=".", start=8, end=9, lemma=".", pos="PUNCT", dependency="punct", head_start=4),
        ],
        provenance="test",
    )
    cafe_props = propose_annotations(wl_ctx.target_inventory, "The cafe.", level="main", analysis=cafe_analysis, prepared={the_place, cafe_ref})
    book_props = propose_annotations(wl_ctx.target_inventory, "The book.", level="main", analysis=book_analysis, prepared={the_place, cafe_ref})
    assert any(not c.issues and the_place in c.concept_refs for c in cafe_props.candidates)
    assert not any(the_place in c.concept_refs for c in book_props.candidates)

    # 3. Jetway export depends_on_concept_set_keys never includes concept: refs
    a1_payload = course_inventory_payload(compile_level_export(openl2_root / "courses" / "cefr" / "en" / "a1"))
    for cs in a1_payload["concept_sets"]:
        assert all(not dep.startswith("concept:") for dep in cs["depends_on_concept_set_keys"])
