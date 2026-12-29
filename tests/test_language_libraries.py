from __future__ import annotations

import os
from collections.abc import Sequence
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
)
from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.cli import app
from openl2.courses.context import resolve_course_contexts
from openl2.courses.dependency_patterns import match_dependencies, supports_occurrence
from openl2.courses.inventory_models import ClosureBaselineEdge, CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import inventory_paths, load_inventory
from openl2.courses.libraries import (
    library_concept_files,
    load_library,
    load_library_constructions,
    parse_library_spec,
    resolve_library_dir,
    validate_library,
    version_satisfies,
)
from openl2.courses.library_operations import (
    CreateLibraryOp,
    CreateLibraryShardOp,
    LibraryWorkspace,
    MergeLibraryConceptsOp,
    MoveLibrarySkillToLocalOp,
    RenameLibraryConceptOp,
    UpdateLibraryConceptOp,
)
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.task_references import task_reference_resolver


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
            "name": "Einfache Sätze",
            "kind": "skill",
            "skill": {"type": "syntax", "name": "Einfache Sätze"},
            "concepts": [{
                "id": "verb-obj",
                "text": "<Verb> <Objekt>",
                "sense": "transitives Verb mit direktem Objekt",
                "practice": ["verb", "obj"],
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


def test_library_example_validation_batches_distinct_sentences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _write_mini_library(tmp_path, provider="test_batch")
    path = lib / "skills" / "syntax.yaml"
    source = yaml.safe_load(path.read_text())
    concept = source["concept_sets"][0]["concepts"][0]
    concept["examples"] = {"matches": ["Trink Kaffee", "Koch Tee"], "near_misses": ["Trink"]}
    # The same texts exercise both sides of a second construction.
    source["concept_sets"][0]["concepts"].append({
        **concept,
        "id": "obj-first",
        "text": "<Objekt> <Verb>",
        "sense": "Objekt vor dem Verb",
        "pattern": "verb -[obj]-> obj; obj << verb",
        "aliases": [],
        "examples": {"matches": ["Kaffee trinken"], "near_misses": ["Trink Kaffee"]},
    })
    path.write_text(yaml.safe_dump(source))
    calls = []

    def analyze(texts: Sequence[str]) -> list[LinguisticAnalysis]:
        calls.append(list(texts))
        # Deliberately supply no verbs. All three positive checks must still fail.
        return [
            LinguisticAnalysis(
                text=t,
                tokens=[AnalysisToken(text=t, start=0, end=len(t), lemma=t, pos="NOUN", dependency="root", head_start=0)],
                provenance="test_batch",
            )
            for t in texts
        ]

    monkeypatch.setitem(ANALYZER_REGISTRY, "test_batch", lambda lang, cfg: analyze)
    result = CliRunner().invoke(app, ["library", "validate", str(lib), "--run-examples"])
    assert result.exit_code == 1, result.output
    assert result.output.count("library-skill-example-missed") == 3, result.output
    assert calls == [["Trink Kaffee", "Koch Tee", "Trink", "Kaffee trinken"]]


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


def test_course_uses_library_with_local_concepts_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENL2_LIBRARIES_DIR", raising=False)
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

    # Task reads and writes reuse the resolver until an inventory input changes.
    original = task_reference_resolver(course_dir)
    assert original.resolve("kaffee") == "concept:kaffee"
    assert task_reference_resolver(course_dir, required=True) is original
    shard = libs_root / "de" / "lexicon" / "k.yaml"
    previous = shard.stat()
    replacement = shard.with_suffix(".replacement")
    replacement.write_text(shard.read_text().replace("kaffee", "mokka1"))
    os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    replacement.replace(shard)
    assert shard.stat().st_size == previous.st_size
    current = task_reference_resolver(course_dir)
    assert current.resolve("mokka1") == "concept:mokka1"
    assert not current.matching_candidates("kaffee")
    (course_dir / "local_concepts.yaml").unlink()
    assert not task_reference_resolver(course_dir).matching_candidates("anna-local")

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


def test_german_time_and_subordinate_clauses_recall_the_finite_verb() -> None:
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/de")
    rules = {item.authoring_id: item for skill in source.compile().skills for item in skill.concepts}

    def blanked(rule_id, text, *parts):
        rule = rules[rule_id]
        offsets = [text.index(word) for word, *_ in parts]
        tokens = [
            AnalysisToken(
                text=word, start=start, end=start + len(word), pos=pos, dependency=dependency,
                head_start=offsets[head], morphology={"VerbForm": form[0]} if form else {},
            )
            for start, (word, pos, dependency, head, *form) in zip(offsets, parts, strict=True)
        ]
        if "," in text:
            comma = text.index(",")
            tokens.append(AnalysisToken(
                text=",", start=comma, end=comma + 1, pos="PUNCT", dependency="punct",
                head_start=next(t.start for t in tokens if t.dependency == "advcl"),
            ))
            tokens.sort(key=lambda token: token.start)
        analysis = LinguisticAnalysis(text=text, tokens=tokens)
        matches = match_dependencies(rule_id, rule, None, analysis, None, set(), language="de")
        assert len(matches) == 1
        bindings = sorted(matches[0].bindings, key=lambda item: item.start)
        return [item.text for item in bindings if item.role in rule.practice]

    assert blanked(
        "subjekt-verb-zeitangabe", "Wir frühstücken um neun Uhr",
        ("Wir", "PRON", "nsubj", 1), ("frühstücken", "VERB", "root", 1, "Fin"),
        ("um", "ADP", "case", 4), ("neun", "NUM", "nummod", 4), ("Uhr", "NOUN", "obl", 1),
    ) == ["frühstücken", "um"]
    # The copula is finite even when the adjective heads the clause.
    assert blanked(
        "de2-weil", "Ich bleibe, weil ich krank bin",
        ("Ich", "PRON", "nsubj", 1), ("bleibe", "VERB", "root", 1, "Fin"),
        ("weil", "SCONJ", "mark", 4), ("ich", "PRON", "nsubj", 4),
        ("krank", "ADJ", "advcl", 1), ("bin", "AUX", "cop", 4, "Fin"),
    ) == ["weil", "bin"]
    assert blanked(
        "de3-nebensatz-damit-falls-sodass", "Ich helfe, damit du arbeiten kannst",
        ("Ich", "PRON", "nsubj", 1), ("helfe", "VERB", "root", 1, "Fin"),
        ("damit", "SCONJ", "mark", 4), ("du", "PRON", "nsubj", 4),
        ("arbeiten", "VERB", "advcl", 1, "Inf"), ("kannst", "AUX", "aux", 4, "Fin"),
    ) == ["damit", "kannst"]
    assert blanked(
        "de3-nebensatz-falls", "Falls es regnet, warten wir",
        ("Falls", "SCONJ", "mark", 2), ("es", "PRON", "nsubj", 2),
        ("regnet", "VERB", "advcl", 3, "Fin"), ("warten", "VERB", "root", 3, "Fin"),
        ("wir", "PRON", "nsubj", 3),
    ) == ["Falls", "regnet"]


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
            allowed_lex = {"key", "phrase", "sense", "definition_hash", "pos", "features", "components", "matcher_definition"}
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


def test_library_skill_audit_rules(tmp_path: Path) -> None:
    lib = _write_mini_library(tmp_path, lang="fr")
    (lib / "lexicon" / "p.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "PlaceNoun",
            "kind": "lexical",
            "concepts": [{"id": "cafe", "text": "le café", "sense": "établissement où l'on boit du café", "pos": "noun"}],
        }]
    }, allow_unicode=True))
    (lib / "skills" / "syntax.yaml").write_text(yaml.safe_dump({
        "concept_sets": [{
            "name": "Question frames A1",
            "kind": "skill",
            "skill": {"type": "syntax", "name": "Question frames A1"},
            "concepts": [
                {
                    "id": "camel-and-pacing",
                    "text": "comment <EstForm> <personne>",
                    "sense": "demande une description ; première réalisation enseignée : est",
                    "pattern": "verb -[nsubj]-> subj; verb << subj",
                    "verb": "<VERB>",
                    "subj": "<PlaceNoun>",
                },
                {
                    "id": "dup-and-english",
                    "text": "qui <NOUN|PROPN>",
                    "sense": "express a question about someone with the verb and subject",
                    "pattern": "v -[nsubj]-> s; v << s",
                    "v": "<VERB>",
                    "s": "<PlaceNoun>",
                },
                {
                    "id": "dup-no-sense-a",
                    "text": "<verbe> <auxiliaire>",
                    "pattern": "v -[nsubj]-> s; v -[aux]-> a; s << v",
                    "v": "<VERB>",
                    "s": "<NOUN>",
                    "a": "<AUX>",
                },
                {
                    "id": "dup-no-sense-b",
                    "text": "<auxiliaire> <verbe>",
                    "pattern": "verb -[aux]-> aux; verb -[nsubj]-> subj; subj << verb",
                    "verb": "<VERB>",
                    "subj": "<NOUN>",
                    "aux": "<AUX>",
                },
                {
                    "id": "disconnected-and-vacuous",
                    "text": "<nombre>",
                    "sense": "forme un nombre composé",
                    "pattern": {"any_of": ["b -[cc]-> c; a << c; c << b", "a"]},
                    "a": "<NUM>",
                    "b": "<NUM>",
                    "c": "et",
                },
            ],
        }]
    }, allow_unicode=True))

    _, issues = validate_library(lib)
    rules = {i.rule for i in issues}
    assert {
        "library-skill-signature",
        "library-duplicate-pattern",
        "library-pattern-disconnected-role",
        "library-pattern-vacuous",
        "library-pattern-provider-role",
        "library-target-language",
        "library-pacing-leakage",
    } <= rules

    cli_res = CliRunner().invoke(app, ["library", "validate", str(lib)])
    assert cli_res.exit_code == 0, cli_res.output
    assert "[WARN] library-duplicate-pattern:" in cli_res.output


def test_library_workspace_cross_course_refactor_ops(tmp_path: Path) -> None:
    libs_root = tmp_path / "libraries"
    lib = _write_mini_library(libs_root, lang="de", version="1.0.0")
    (lib / "skills" / "syntax.yaml").write_text(yaml.safe_dump({
        "concept_sets": [
            {
                "name": "Einfache Sätze",
                "kind": "skill",
                "skill": {"type": "syntax", "name": "Einfache Sätze"},
                "concepts": [
                    {
                        "id": "verb-obj",
                        "text": "<Verb> <Objekt>",
                        "sense": "transitives Verb mit direktem Objekt",
                        "pattern": "verb -[obj]-> obj; verb << obj",
                        "verb": "<VERB>",
                        "obj": "<NOUN>",
                    },
                    {
                        "id": "verb-obj-dup",
                        "text": "<Verb> <Objekt>",
                        "sense": "transitives Verb mit direktem Objekt",
                        "pattern": "verb -[obj]-> obj; verb << obj",
                        "verb": "<VERB>",
                        "obj": "<NOUN>",
                    },
                ],
            },
            {
                "name": "Lokale Übung",
                "kind": "skill",
                "skill": {"type": "syntax", "name": "Lokale Übung"},
                "concepts": [
                    {
                        "id": "local-only-skill",
                        "text": "<Subjekt> <Verb>",
                        "sense": "einfacher Aussagesatz",
                        "pattern": "verb -[nsubj]-> subj; subj << verb",
                        "verb": "<VERB>",
                        "subj": "<NOUN>",
                    }
                ],
            },
        ]
    }, allow_unicode=True))

    courses_root = tmp_path / "courses"
    c1 = courses_root / "demo-de"
    (c1 / "tasks").mkdir(parents=True)
    (c1 / "course.yaml").write_text(yaml.safe_dump({
        "course_id": "demo-de",
        "name": "Demo DE",
        "framework_id": "demo",
        "default_track": "de",
        "default_level": "main",
        "instruction_language": "en",
        "uses_library": "de@^1.0",
    }))
    (c1 / "tasks.yaml").write_text("tasks:\n- t1\n")
    (c1 / "tasks" / "t1.yaml").write_text(yaml.safe_dump({
        "task": "t1",
        "lessons": [{
            "type": "core",
            "title": "Test",
            "concepts": ["verb-obj", "verb-obj-dup", "local-only-skill"],
            "exercises": [
                {
                    "type": "presentation",
                    "id": "EX1",
                    "presentation_concepts": ["verb-obj"],
                    "text": "Kaffee trinken",
                    "annotated_text": "[[Kaffee trinken](concept:verb-obj-dup)](concept:verb-obj)",
                },
                {
                    "type": "presentation",
                    "id": "EX2",
                    "presentation_concepts": ["verb-obj-dup"],
                    "text": "Kaffee",
                    "annotated_text": "[Kaffee](concept:verb-obj-dup)",
                },
            ],
        }],
    }, allow_unicode=True))

    ws = LibraryWorkspace(lib, courses_root)

    # 1. Merge collapses self-nested annotations and warns when a presentation loses all targets
    merge_res = ws.apply(MergeLibraryConceptsOp(source_id="verb-obj-dup", target_id="verb-obj"))
    assert str(c1) in merge_res.updated_courses
    assert any("EX2" in w for w in merge_res.warnings)
    t1_text = (c1 / "tasks" / "t1.yaml").read_text(encoding="utf-8")
    assert "[[Kaffee trinken](concept:verb-obj)](concept:verb-obj)" not in t1_text
    assert "[Kaffee trinken](concept:verb-obj)" in t1_text

    # 2. Rename updates library + dependent course
    ws.apply(RenameLibraryConceptOp(old_id="verb-obj", new_id="verb-akk-obj"))
    assert "concept:verb-akk-obj" in (c1 / "tasks" / "t1.yaml").read_text(encoding="utf-8")

    # 3. Update concept text/sense in place
    ws.apply(UpdateLibraryConceptOp(concept_id="verb-akk-obj", sense="transitives Verb mit Akkusativobjekt"))
    assert "Akkusativobjekt" in (lib / "skills" / "syntax.yaml").read_text(encoding="utf-8")

    # 4. MoveLibrarySkillToLocalOp moves skill to target course local_concepts.yaml
    ws.apply(MoveLibrarySkillToLocalOp(skill_name="Lokale Übung", target_course_dirs=(str(c1),)))
    assert "local-only-skill" not in (lib / "skills" / "syntax.yaml").read_text(encoding="utf-8")
    assert "local-only-skill" in (c1 / "local_concepts.yaml").read_text(encoding="utf-8")


def test_closure_baseline_edges_and_display_text_wiring(tmp_path: Path) -> None:
    lib = tmp_path / "libraries" / "it"
    (lib / "skills").mkdir(parents=True)
    (lib / "library.yaml").write_text(
        yaml.safe_dump(
            {
                "language": "it",
                "version": "1.0.0",
                "closure_baseline_edges": [
                    {"head_pos": ["VERB"], "relation": "obj", "dep_pos": ["NOUN"]},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (lib / "skills" / "syntax.yaml").write_text(
        yaml.safe_dump(
            {
                "concept_sets": [
                    {
                        "name": "Infinito",
                        "kind": "skill",
                        "skill": {"name": "Verbo con infinito", "type": "syntax"},
                        "concepts": [
                            {
                                "id": "verb-inf",
                                "text": "verbo + infinito",
                                "display_text": "<verbo> <infinito>",
                                "sense": "verb followed by infinitive",
                                "pattern": "v -[xcomp]-> inf",
                                "v": "<VERB>",
                                "inf": "<VERB, VerbForm=Inf>",
                            }
                        ],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    manifest, loaded = load_library(lib)
    assert len(manifest.closure_baseline_edges) == 1
    assert len(loaded.closure_baseline_edges) == 1
    assert loaded.closure_baseline_edges[0].relation == "obj"
    assert loaded.concept_sets[0].concepts[0].display_text == "<verbo> <infinito>"

    # Closure baseline edge licenses unmarked VERB -[obj]-> NOUN, while VERB -[xcomp]-> VERB still fails without a Skill
    inv = CourseInventoryAuthoringSource(
        course="demo-it",
        language="it",
        closure_baseline_edges=[ClosureBaselineEdge(head_pos=("VERB",), relation="obj", dep_pos=("NOUN",))],
        concept_sets=[
            {
                "name": "Lexical",
                "kind": "lexical",
                "concepts": [
                    {"id": "bere", "text": "bere", "pos": "verb", "sense": "to drink"},
                    {"id": "caffe", "text": "caffè", "pos": "noun", "sense": "coffee"},
                    {"id": "volere", "text": "volere", "pos": "verb", "sense": "to want"},
                    {"id": "andare", "text": "andare", "pos": "verb", "sense": "to go"},
                ],
            }
        ],
    ).compile()
    obj_analysis = LinguisticAnalysis(
        text="bevo caffè",
        tokens=[
            AnalysisToken(text="bevo", start=0, end=4, pos="VERB", lemma="bere", dependency="root", head_start=0),
            AnalysisToken(text="caffè", start=5, end=10, pos="NOUN", lemma="caffè", dependency="obj", head_start=0),
        ],
    )
    obj_res = validate_annotation(inv, "[bevo](concept:bere) [caffè](concept:caffe)", level="main", analysis=obj_analysis)
    assert not any(i.code == "unmatched_dependency" for i in obj_res.issues)

    xcomp_analysis = LinguisticAnalysis(
        text="voglio andare",
        tokens=[
            AnalysisToken(text="voglio", start=0, end=6, pos="VERB", lemma="volere", dependency="root", head_start=0),
            AnalysisToken(text="andare", start=7, end=13, pos="VERB", lemma="andare", dependency="xcomp", head_start=0),
        ],
    )
    xcomp_res = validate_annotation(inv, "[voglio](concept:volere) [andare](concept:andare)", level="main", analysis=xcomp_analysis)
    assert any(i.code == "unmatched_dependency" and "xcomp" in i.message for i in xcomp_res.issues)


@pytest.mark.parametrize(
    "citation,form,lemma,tag,pos,ok",
    [
        ("する", "し", "為る", "動詞-非自立可能-サ行変格", "AUX", True),
        ("できる", "でき", "出来る", "動詞-非自立可能-上一段-カ行", "AUX", True),
        ("できる", "でき", "出来る", "動詞-一般-五段-カ行", "VERB", False),
        ("気づく", "気づき", "気付く", "動詞-一般-五段-カ行", "VERB", True),
        ("気づく", "気づき", "築く", "動詞-一般-五段-カ行", "VERB", False),
        ("生じる", "生じ", "生ずる", "動詞-一般-サ行変格", "VERB", True),
        ("生じる", "生じ", "生ずる", "動詞-一般-五段-カ行", "VERB", False),
        ("ある", "あり", "有る", "動詞-非自立可能-五段-ラ行", "VERB", True),
        ("読む", "読ん", "読む", "動詞-一般-五段-マ行", "VERB", True),
        ("いる", "い", "居る", "動詞-非自立可能-上一段-ア行", "VERB", True),
        ("講じる", "講じ", "講ずる", "動詞-一般-サ行変格", "VERB", True),
        ("講じる", "講じ", "投ずる", "動詞-一般-サ行変格", "VERB", False),
        ("講じる", "講じ", "講ずる", "動詞-一般-五段-ラ行", "VERB", False),
        ("講じる", "投じ", "講ずる", "動詞-一般-サ行変格", "VERB", False),
        ("なる", "なり", "成る", "動詞-非自立可能-五段-ラ行", "VERB", True),
        ("なる", "なり", "鳴る", "動詞-一般-五段-ラ行", "VERB", False),
        ("なる", "なり", "成る", "動詞-一般-上一段-ナ行", "VERB", False),
        ("つける", "つけ", "付ける", "動詞-一般-下一段-カ行", "VERB", True),
        ("つける", "つけ", "着ける", "動詞-一般-下一段-カ行", "VERB", False),
        ("つける", "つき", "付ける", "動詞-一般-下一段-カ行", "VERB", False),
        ("はく", "はき", "掻く", "動詞-一般-五段-カ行", "VERB", False),
        ("行く", "行っ", "行う", "動詞-非自立可能-五段-カ行", "VERB", False),
        ("読む", "読み", "読む", "名詞-普通名詞-一般", "NOUN", False),
        ("ある", "あり", "有る", "動詞-非自立可能-五段-カ行", "VERB", False),
        ("する", "だ", "為る", "動詞-非自立可能-サ行変格", "AUX", False),
        ("する", "し", "為る", None, "VERB", False),
    ],
)
def test_japanese_inflected_head_requires_lemma_surface_and_class(citation, form, lemma, tag, pos, ok):
    inv = CourseInventoryAuthoringSource(
        course="demo-ja",
        language="ja-jp",
        concept_sets=[{
            "name": "Verbs",
            "kind": "lexical",
            "concepts": [{"id": "word", "text": citation, "pos": "verb", "sense": "test"}],
        }],
    ).compile()
    analysis = LinguisticAnalysis(
        text=form,
        tokens=[AnalysisToken(text=form, start=0, end=len(form), lemma=lemma, pos=pos, tag=tag)],
    )
    result = validate_annotation(inv, f"[{form}](concept:word)", analysis=analysis, validation_closure="open")
    assert any(check.code == "word_form_unchecked" for check in result.unchecked_checks) != ok
    if ok:
        assert not any(issue.code == "lexical_lemma_mismatch" for issue in result.issues)
    elif lemma != citation:
        assert any(issue.code == "lexical_lemma_mismatch" for issue in result.issues)


@pytest.mark.parametrize(
    "form,lemma,pos,tag,ok",
    [
        ("子ども", "子供", "NOUN", "名詞-普通名詞-一般", True),
        ("子ども", "子供", "PROPN", "名詞-固有名詞-人名", False),
        ("子ども", "子供", "NOUN", "名詞-固有名詞-人名", False),
        ("子ども", "子供", "NOUN", None, False),
        ("子ども", "子", "NOUN", "名詞-普通名詞-一般", False),
        ("子犬", "子供", "NOUN", "名詞-普通名詞-一般", False),
    ],
)
def test_japanese_mixed_script_noun_requires_exact_spelling_and_common_noun_analysis(form, lemma, pos, tag, ok):
    inv = CourseInventoryAuthoringSource(
        course="demo-ja",
        language="ja-jp",
        concept_sets=[{
            "name": "People",
            "kind": "lexical",
            "concepts": [{"id": "child", "text": "子供", "pos": "noun", "sense": "年少の人"}],
        }],
    ).compile()
    analysis = LinguisticAnalysis(
        text=form,
        tokens=[AnalysisToken(text=form, start=0, end=len(form), lemma=lemma, pos=pos, tag=tag)],
    )
    result = validate_annotation(inv, f"[{form}](concept:child)", analysis=analysis, validation_closure="open")
    assert any(check.code == "word_form_unchecked" for check in result.unchecked_checks) != ok
    if ok:
        assert not result.issues


@pytest.mark.parametrize(
    "citation,stem,lemma,following,expected",
    [
        ("いらっしゃる", "いらっしゃい", "いらっしゃる", "ます", True),
        ("おっしゃる", "おっしゃい", "おっしゃる", "まし", True),
        ("なさる", "なさい", "為さる", "ませ", True),
        ("楽しい", "楽し", "楽しい", "そう", True),
        ("楽しむ", "楽し", "楽しい", "そう", False),
        ("楽しい", "楽し", "楽しい", "ます", False),
        ("いい", "よ", "良い", "そう", False),
        ("なさる", "なさい", "為さる", "そう", False),
        ("帰る", "帰い", "帰る", "ます", False),
        ("おっしゃる", "おっしゃい", "絞る", "ます", False),
    ],
)
def test_japanese_stem_with_attached_auxiliary(citation, stem, lemma, following, expected):
    adjective = citation.endswith("い")
    inv = CourseInventoryAuthoringSource(
        course="demo-ja",
        language="ja-jp",
        concept_sets=[{
            "name": "Lexicon",
            "kind": "lexical",
            "concepts": [{"id": "word", "text": citation, "pos": "adjective" if adjective else "verb", "sense": "test"}],
        }],
    ).compile()
    head = AnalysisToken(
        text=stem, start=0, end=len(stem), lemma=lemma, pos="ADJ" if adjective else "VERB",
        tag="形容詞-一般-形容詞" if adjective else "動詞-非自立可能-五段-ラ行", dependency="root", head_start=0,
    )
    aux = AnalysisToken(
        text=following, start=len(stem), end=len(stem + following), lemma="そう" if following == "そう" else "ます",
        pos="AUX", dependency="aux", head_start=0, tag="形状詞-助動詞語幹" if following == "そう" else "助動詞-助動詞-マス",
    )

    def checked(tokens, suffix):
        analysis = LinguisticAnalysis(text=stem + suffix, tokens=tokens)
        result = validate_annotation(inv, f"[{stem}](concept:word){suffix}", analysis=analysis, validation_closure="open")
        return not any(check.code == "word_form_unchecked" for check in result.unchecked_checks)

    assert checked([head, aux], following) == expected
    assert not checked([head], "")
    if following == "そう":
        assert not checked([head, aux.model_copy(update={"tag": "名詞-助動詞語幹"})], following)
    assert not checked([head, aux.model_copy(update={"head_start": len(stem)})], following)
    assert not checked([head, aux.model_copy(update={"dependency": "advmod", "pos": "ADV"})], following)


def test_japanese_time_before_and_spatial_in_front_use_different_evidence():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/ja-jp")
    rule = next(
        concept for skill in source.compile().skills for concept in skill.concepts
        if concept.authoring_id == "ja-link-mae-ato"
    )

    def matches(*words):
        text = ""
        tokens = []
        for word, pos, dependency, head in words:
            tokens.append(AnalysisToken(
                text=word, lemma=word, start=len(text), end=len(text + word), pos=pos,
                dependency=dependency, head_start=head,
            ))
            text += word
        analysis = LinguisticAnalysis(text=text, tokens=tokens)
        return match_dependencies("ja-link-mae-ato", rule, None, analysis, None, set(), language="ja")

    # 試合の前に駅の前で会う contains both senses. Only 試合の前に sets a time.
    pair = matches(
        ("試合", "NOUN", "nmod", 3), ("の", "ADP", "case", 0), ("前", "NOUN", "obl", 9), ("に", "ADP", "case", 3),
        ("駅", "NOUN", "nmod", 7), ("の", "ADP", "case", 5), ("前", "NOUN", "obl", 9), ("で", "ADP", "case", 7),
        ("会う", "VERB", "root", 9),
    )
    assert len(pair) == 1
    assert supports_occurrence(rule, pair[0], 3, 5)
    assert not supports_occurrence(rule, pair[0], 7, 9)
    assert not matches(
        ("学校", "NOUN", "nmod", 3), ("の", "ADP", "case", 0), ("前", "NOUN", "obl", 5), ("に", "ADP", "case", 3),
        ("集まる", "VERB", "root", 5),
    )
    # The auxiliary in 公表する前に separates the verb head from 前.
    verb = matches(
        ("公表", "VERB", "acl", 4), ("する", "AUX", "aux", 0), ("前", "NOUN", "obl", 6), ("に", "ADP", "case", 4),
        ("読む", "VERB", "root", 6),
    )
    assert len(verb) == 1 and supports_occurrence(rule, verb[0], 4, 6)
    after = matches(
        ("食事", "NOUN", "nmod", 3), ("の", "ADP", "case", 0), ("後", "NOUN", "obl", 5), ("で", "ADP", "case", 3),
        ("帰る", "VERB", "root", 5),
    )
    assert len(after) == 1 and supports_occurrence(rule, after[0], 3, 5)


def test_japanese_adjective_stem_before_sugiru_needs_attached_suffix():
    inv = CourseInventoryAuthoringSource(
        course="demo-ja",
        language="ja-jp",
        concept_sets=[{
            "name": "Lexicon",
            "kind": "lexical",
            "concepts": [{"id": "hard", "text": "難しい", "pos": "adjective", "sense": "difficult"}],
        }],
    ).compile()
    head = AnalysisToken(
        text="難し", start=0, end=2, lemma="難しい", pos="ADJ", tag="形容詞-一般-形容詞",
        dependency="root", head_start=0,
    )
    degree = AnalysisToken(
        text="すぎ", start=2, end=4, lemma="過ぎる", pos="VERB", tag="動詞-非自立可能-上一段-ガ行",
        dependency="advcl", head_start=0,
    )
    polite = AnalysisToken(
        text="ます", start=4, end=6, lemma="ます", pos="AUX", tag="助動詞-助動詞-マス",
        dependency="aux", head_start=2,
    )

    def checked(adjective=head, suffix=degree):
        analysis = LinguisticAnalysis(text="難しすぎます", tokens=[adjective, suffix, polite])
        result = validate_annotation(inv, "[難し](concept:hard)すぎます", analysis=analysis, validation_closure="open")
        # The fixture only annotates the adjective. Its ending remains open text.
        issues = [(issue.code, issue.start, issue.end) for issue in result.issues]
        return issues == [("uncovered_text", 2, 6)] and not result.unchecked_checks

    assert checked()
    assert not checked(adjective=head.model_copy(update={"lemma": "楽しい"}))
    assert not checked(suffix=degree.model_copy(update={"lemma": "杉"}))
    assert not checked(suffix=degree.model_copy(update={"head_start": 2}))
    assert not checked(suffix=degree.model_copy(update={"dependency": "obl"}))
    assert not checked(suffix=degree.model_copy(update={"tag": "動詞-一般-上一段-ガ行"}))


def test_create_library_preserves_russian_case_templates_and_feature_schema(tmp_path):
    root = Path(__file__).resolve().parents[1] / "libraries" / "ru"
    manifest, _ = load_library(root)
    manifest = manifest.model_copy(update={
        "analyzer": AnalyzerConfig(options={"processors": {"pos": "syntagrus"}, "use_gpu": False}),
    })
    templates = load_library_constructions(root)
    op = CreateLibraryOp(manifest=manifest, constructions=tuple(templates.values()))
    workspace = LibraryWorkspace.create(tmp_path / "ru", tmp_path / "courses", op)
    assert workspace.manifest == manifest
    assert load_library_constructions(workspace.library_dir) == templates
    with pytest.raises(FileExistsError):
        LibraryWorkspace.create(workspace.library_dir, workspace.courses_root, op)


def test_create_library_shard_round_trips_russian_case_matchers(tmp_path: Path) -> None:
    manifest, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "ru")
    groups = [group for group in source.concept_sets if any(c.id == "poss-dat" for c in group.concepts)]
    workspace = LibraryWorkspace.create(tmp_path / "ru", tmp_path / "courses", CreateLibraryOp(manifest=manifest))
    operation = CreateLibraryShardOp(section="skills", name="possessives", concept_sets=tuple(groups))
    result = workspace.apply(operation)
    assert result.changed_files == (str(workspace.library_dir / "skills" / "possessives.yaml"),)
    with pytest.raises(FileExistsError):
        workspace.apply(operation)
    with pytest.raises(ValueError, match="Duplicate"):
        workspace.apply(operation.model_copy(update={"name": "more"}))
    assert not (workspace.library_dir / "skills" / "more.yaml").exists()

    _, saved = load_library(workspace.library_dir)
    skill = next(s for s in saved.compile().skills if any(c.key == "poss-dat" for c in s.concepts))
    target = next(c for c in skill.concepts if c.key == "poss-dat")
    for number, det, noun in [("Sing", "нашему", "архивисту"), ("Plur", "нашим", "архивистам")]:
        for case in ("Dat", "Gen"):
            features = {"Case": "Dat", "Number": number}
            if number == "Sing":
                features["Gender"] = "Masc"
            offset = len(det) + 1
            analysis = LinguisticAnalysis(text=f"{det} {noun}", provenance="test", tokens=[
                AnalysisToken(text=det, lemma="наш", pos="DET", morphology=features, start=0, end=len(det),
                              dependency="det", head_start=offset),
                AnalysisToken(text=noun, lemma="архивист", pos="NOUN", morphology={**features, "Case": case},
                              start=offset, end=offset + len(noun), dependency="root", head_start=offset),
            ])
            matches = match_dependencies(f"concept:{skill.key}.{target.key}", target, None, analysis, None, set(), language="ru")
            assert len(matches) == int(case == "Dat")


def _expression_shard(key, *aliases):
    return CreateLibraryShardOp.model_validate({
        "section": "expressions",
        "name": "farewells",
        "concept_sets": [{
            "name": "Farewells",
            "kind": "communicative_expression",
            "concepts": [{"id": key, "aliases": aliases, "text": "Tschüss", "sense": "informal farewell"}],
        }],
    })


def test_new_library_shard_reserves_dependent_course_and_track_overlays(tmp_path):
    workspace = LibraryWorkspace(_write_mini_library(tmp_path / "libraries"), tmp_path / "courses")
    course = workspace.courses_root / "cefr" / "de"
    tracks = workspace.courses_root / "multilingual"
    course.mkdir(parents=True)
    tracks.mkdir()
    (course / "course.yaml").write_text("uses_library: de@^1.0\n")
    (tracks / "course.yaml").write_text(yaml.safe_dump({
        "uses_library": "en@^1.0",
        "tracks": {"german": {"uses_library": "de@^1.0"}, "english": {}},
    }))
    for root, key in [(course, "root"), (course / "a1", "level"), (tracks / "german" / "a2", "track"),
                      (tracks / "english", "unrelated")]:
        root.mkdir(exist_ok=True, parents=True)
        (root / "local_concepts.yaml").write_text(yaml.safe_dump({
            "concept_sets": [{
                "name": "Local", "kind": "lexical",
                "concepts": [{"id": key, "aliases": [f"{key}-legacy"], "text": "heute", "pos": "adverb", "sense": "today"}],
            }],
        }))

    for key in ("root", "level", "track"):
        for op in (_expression_shard(key), _expression_shard(f"{key}-legacy"), _expression_shard("bye", key.upper()),
                   _expression_shard("bye", f"{key}-LEGACY")):
            with pytest.raises(ValueError, match="Duplicate"):
                workspace.apply(op)
            assert not (workspace.library_dir / "expressions" / "farewells.yaml").exists()
    workspace.apply(_expression_shard("unrelated", "unrelated-legacy"))


def test_new_library_shard_normalizes_existing_and_incoming_identities(tmp_path):
    workspace = LibraryWorkspace(_write_mini_library(tmp_path / "libraries"), tmp_path / "courses")
    for op in (
        _expression_shard("bye", "V-O-LEGACY"),
        _expression_shard("bye", "KAFFEE"),
        _expression_shard("bye", "BYE"),
        _expression_shard("bye", "LEGACY", "legacy"),
        _expression_shard("bye", "HÉ", "he\u0301"),
    ):
        with pytest.raises(ValueError, match="Duplicate"):
            workspace.apply(op)
        assert not (workspace.library_dir / "expressions" / "farewells.yaml").exists()


def test_library_specialization_survives_rename_and_merge(tmp_path):
    workspace = LibraryWorkspace(_write_mini_library(tmp_path / "libraries"), tmp_path / "courses")
    operation = CreateLibraryShardOp.model_validate({
        "section": "skills", "name": "objects",
        "concept_sets": [{
            "name": "Objects", "kind": "skill", "skill": {"name": "Objects", "type": "syntax"},
            "concepts": [{
                "id": "accusative", "sense": "Akkusativobjekt", "specializes": ["verb-obj"],
                "pattern": "v -[obj]-> n", "v": "<VERB>", "n": "<NOUN, Case=Acc>", "practice": ["n"],
            }, {
                "id": "object", "sense": "direktes Objekt",
                "pattern": "v -[obj]-> n", "v": "<VERB>", "n": "<NOUN>", "practice": ["n"],
            }],
        }],
    })

    def parents():
        _, source = load_library(workspace.library_dir)
        return next(c.specializes for s in source.compile().skills for c in s.concepts if c.key == "accusative")

    course = workspace.courses_root / "cefr" / "de"
    (course / "a1").mkdir(parents=True)
    (course / "course.yaml").write_text("uses_library: de@^1.0\n")
    overlays = [base / "local_concepts.yaml" for base in (course, course / "a1")]
    for index, path in enumerate(overlays):
        path.write_text(yaml.safe_dump({
            "concept_sets": [{
                "name": f"Local {index}", "kind": "skill",
                "skill": {"name": f"Local {index}", "type": "syntax"},
                "concepts": [{
                    "id": f"local-{index}", "sense": "Pronomen", "specializes": ["verb-obj"],
                    "pattern": "v -[obj]-> n", "v": "<VERB>", "n": "<PRON>", "practice": ["n"],
                }],
            }],
        }))

    def overlay_parents():
        return [yaml.safe_load(p.read_text())["concept_sets"][0]["concepts"][0]["specializes"] for p in overlays]

    workspace.apply(operation)
    assert parents() == ("verb-obj",)
    workspace.apply(RenameLibraryConceptOp(old_id="verb-obj", new_id="verb-object"))
    assert parents() == ("verb-object",)
    assert overlay_parents() == [["verb-object"], ["verb-object"]]
    workspace.apply(MergeLibraryConceptsOp(source_id="verb-object", target_id="object"))
    assert parents() == ("object",)
    assert overlay_parents() == [["object"], ["object"]]
