"""Tests for language-library MCP tools and uses_library course contracts."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseConceptReferenceResolver
from openl2.courses.io import load_yaml, write_yaml_atomic
from openl2.courses.libraries import default_libraries_root, load_library
from openl2.mcp import course_design
from openl2.mcp.course_design import mcp
from openl2.mcp.dev_call import call_tool
from openl2.mcp.schema_contracts import assert_typed_schema, client_input_schema_size


def _run(tool: str, args: dict):
    return asyncio.run(call_tool(tool, args))


def _setup_isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    libs_root = tmp_path / "libraries"
    courses_root = tmp_path / "courses"
    libs_root.mkdir()
    courses_root.mkdir()
    shutil.copytree(default_libraries_root() / "es-mx", libs_root / "es-mx")
    monkeypatch.setenv("OPENL2_LIBRARIES_DIR", str(libs_root))
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(courses_root))
    return libs_root, courses_root


def test_inventory_preview_follows_shared_library_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    libraries, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    _run("create_course", {
        "course_id": "shared-preview", "name": "Shared preview", "track": "es-mx",
        "language": "es-mx", "level": "a1", "uses_library": "es-mx@^1.0",
    })
    workspace = course_design._resolve_course("shared-preview", "a1")
    signature = course_design._inventory_validation_key(workspace)
    assert signature is not None
    with workspace.scratch() as scratch:
        assert course_design._inventory_validation_key(scratch) == signature
        shard = libraries / "es-mx" / "skills" / "clause_linking.yaml"
        shard.write_bytes(shard.read_bytes() + b"\n")
        changed = course_design._inventory_validation_key(workspace)
        assert changed is not None and changed != signature
        assert course_design._inventory_validation_key(scratch) == changed


def test_library_tools_have_strict_compact_schemas() -> None:
    for name in ("inspect_library", "search_library_concepts", "apply_library_concepts", "validate_library"):
        registered = mcp._tool_manager._tools[name]  # noqa: SLF001
        assert_typed_schema(registered.parameters, name=f"{name}.input")
        assert client_input_schema_size(registered.parameters) < 5000
        assert registered.output_schema is not None
        assert_typed_schema(registered.output_schema, name=f"{name}.output")


def test_shared_pattern_edit_checks_roles_and_revision_and_preserves_other_templates(tmp_path, monkeypatch):
    libs, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    path = libs / "es-mx" / "constructions.yaml"
    before = path.read_bytes()
    old = _run("inspect_library", {"language": "es-mx"})["revision"]

    def change(pattern, key="es-mx.article-noun", revision=old):
        return _run("apply_library_concepts", {
            "language": "es-mx",
            "expected_revision": revision,
            "operations": [{"op": "replace_construction_pattern", "id": key, "pattern": pattern}],
        })

    assert not change("noun -[det]-> article")["ok"]
    assert not change("nombre -[det]-> articulo", key="missing")["ok"]
    assert path.read_bytes() == before
    expected = load_yaml(path)
    pattern = "nombre -[det]-> articulo; articulo < nombre"
    expected["constructions"][0]["pattern"] = pattern
    result = change(pattern)
    assert result["ok"] and result["revision"] != old
    assert result["changed_shards"] == ["constructions.yaml"]
    assert not change("nombre -[det]-> articulo")["ok"]
    assert load_yaml(path) == expected
    repeat = change(pattern, revision=result["revision"])
    assert repeat["ok"] and repeat["changed_shards"] == []


def test_shipped_uses_library_courses_pass_inspect_course_through_fastmcp() -> None:
    ctx = _run("get_workspace_context", {})
    assert "es-mx" in ctx["libraries"]
    assert "libraries_root" in ctx

    for args in (
        {"course": "cefr-en", "level": "a1"},
        {"course": "cefr-es-mx", "level": "a1"},
        {"course": "work-location"},
        {"course": "hsk", "level": "1"},
        {"course": "vineyard-spanish"},
    ):
        res = _run("inspect_course", args)
        assert res["resolved"] is True


def test_split_library_skill_preserves_members_and_qualified_references(tmp_path, monkeypatch):
    libs, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    root = libs / "es-mx"
    shard = root / "skills/clause_linking.yaml"
    old = load_yaml(shard)["concept_sets"][0]
    before = load_library(root)[1].compile()
    resolver = CourseConceptReferenceResolver(before)
    old_graph = ProviderGraph(before)
    previous = {c["id"]: resolver.resolve(c["id"]) for c in old["concepts"]}
    first, *others = previous
    revision = _run("inspect_library", {"language": "es-mx"})["revision"]

    def move(name, ids, kind="clause_linking"):
        return {"op": "upsert_skill", "name": name, "skill_type": kind, "move_concept_ids": ids}

    def apply(*ops):
        return _run("apply_library_concepts", {
            "language": "es-mx", "expected_revision": revision, "operations": list(ops),
        })

    primary = dict(move("Expresar una causa", [first]), skill_id="explain-cause")
    for bad in (move("Otra causa", [first]), move("Otro grupo", ["missing-member"]),
                move("Otro grupo", ["el-agua"]), move(old["name"], others)):
        assert not apply(primary, bad)["ok"]
        assert _run("inspect_library", {"language": "es-mx"})["revision"] == revision

    destination = move("Contrastes y consecuencias", others, "construction")
    assert not apply(primary, dict(destination, skill_id="explain-cause"))["ok"]
    response = apply(primary, destination)
    assert response["ok"], response
    assert set(response["changed_shards"]) == {"skills/clause_linking.yaml", "skills/construction.yaml"}
    assert old["name"] not in {g["name"] for g in load_yaml(shard)["concept_sets"]}
    inventory = load_library(root)[1].compile()
    graph = ProviderGraph(inventory)
    resolver = CourseConceptReferenceResolver(inventory)
    assert resolver.resolve(first) == f"concept:explain-cause.{first}"
    for cid, old_ref in previous.items():
        new_ref = resolver.resolve(cid)
        assert new_ref != old_ref
        assert resolver.resolve(old_ref) == graph.resolve_ref(old_ref) == new_ref
        assert graph.definition(new_ref).key == cid
        assert graph.definition(new_ref).model_dump(exclude={"aliases"}) == (
            old_graph.definition(old_ref).model_dump(exclude={"aliases"})
        )

    # Ordinary subsequent edits should not invalidate a stored qualified selector.
    row = dict(old["concepts"][0])
    row["roles"] = {k: row.pop(k) for k in ("principal", "causa", "enlace")}
    for operation in (
        {"op": "upsert_skill", "name": primary["name"], "skill_type": "clause_linking", "concepts": [row]},
        {"op": "upsert_skill", "name": "Explicar el motivo", "skill_id": "explain-cause",
         "skill_type": "clause_linking", "concepts": [row]},
        {"op": "upsert_concept", "kind": "skill", **row},
    ):
        revision = _run("inspect_library", {"language": "es-mx"})["revision"]
        result = apply(operation)
        assert result["ok"], result
        updated = load_library(root)[1].compile()
        assert CourseConceptReferenceResolver(updated).resolve(previous[first]) == resolver.resolve(first)


def test_library_inspect_search_apply_alias_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    libs_root, _ = _setup_isolated_workspace(tmp_path, monkeypatch)

    info = _run("inspect_library", {"language": "es-mx"})
    assert info["ok"] is True
    assert info["language"] == "es-mx"
    assert info["concept_count"] > 0
    rev = info["revision"]

    # Revision conflict is rejected cleanly without touching files.
    conflict = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": "stale-rev",
            "operations": [{"op": "upsert_concept", "id": "gato-test", "text": "el gato", "pos": "noun"}],
        },
    )
    assert conflict["ok"] is False
    assert "revision conflict" in conflict["error"].lower()

    # Upsert lexical concept, idiomatic expression, and UD v2 patterned skill with roles.
    mut = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": rev,
            "operations": [
                {
                    "op": "upsert_concept",
                    "id": "gato-test",
                    "text": "el gato",
                    "kind": "lexical",
                    "pos": "noun",
                    "sense": "Animal doméstico felino",
                },
                {
                    "op": "upsert_concept",
                    "id": "con-permiso-test",
                    "text": "Con permiso.",
                    "kind": "communicative_expression",
                    "concept_set": "politeness",
                    "sense": "Pedir paso cortésmente",
                    "idiomatic": True,
                },
                {
                    "op": "upsert_skill",
                    "name": "Expresar posesion test",
                    "skill_type": "construction",
                    "concepts": [
                        {
                            "id": "tengo-cosa-test",
                            "text": "tengo <objeto>",
                            "sense": "Indicar posesión en primera persona singular",
                            "pattern": "verb -[obj]-> item; verb << item",
                            "roles": {"verb": "tengo", "item": "<NOUN>"},
                        }
                    ],
                },
            ],
        },
    )
    assert mut["ok"] is True
    assert set(mut["changed_shards"]) >= {"lexicon/g.yaml", "expressions.yaml", "skills/construction.yaml"}
    rev2 = mut["revision"]
    assert rev2 != rev

    # Add an alias to the newly created lexical concept.
    alias_mut = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": rev2,
            "operations": [{"op": "add_alias", "id": "gato-test", "aliases": ["gatito-test"]}],
        },
    )
    assert alias_mut["ok"] is True

    found = _run("search_library_concepts", {"language": "es-mx", "query": "gatito-test"})
    assert found["total"] == 1
    assert found["concepts"][0]["id"] == "gato-test"
    assert "gatito-test" in found["concepts"][0]["aliases"]

    skill_found = _run("search_library_concepts", {"language": "es-mx", "query": "tengo-cosa-test"})
    assert skill_found["total"] == 1
    assert skill_found["concepts"][0]["has_pattern"] is True
    assert skill_found["concepts"][0]["roles"] == {"verb": "tengo", "item": "<NOUN>"}

    # Staged validation failure rolls back without modifying shards on disk.
    before_bytes = (libs_root / "es-mx" / "skills" / "construction.yaml").read_bytes()
    bad = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": alias_mut["revision"],
            "operations": [
                {
                    "op": "upsert_skill",
                    "name": "Bad Pattern Skill",
                    "skill_type": "construction",
                    "concepts": [
                        {
                            "id": "bad-pattern-test",
                            "text": "bad <x>",
                            "pattern": "not valid >>> ud syntax ???",
                        }
                    ],
                }
            ],
        },
    )
    assert bad["ok"] is False
    assert (libs_root / "es-mx" / "skills" / "construction.yaml").read_bytes() == before_bytes


def test_create_uses_library_course_level_and_validate_dependents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, courses_root = _setup_isolated_workspace(tmp_path, monkeypatch)

    created = _run(
        "create_course",
        {
            "course_id": "mx-basics",
            "name": "Mexican Spanish Basics",
            "track": "es-mx",
            "language": "es-mx",
            "level": "a1",
            "uses_library": "es-mx@^1.0",
        },
    )
    assert created["ok"] is True
    assert created["metadata"]["uses_library"] == "es-mx@^1.0"
    assert not (courses_root / "mx-basics" / "concepts.yaml").exists()

    # Add a course-local overlay concept set (writes local_concepts.yaml, never mutates shared library).
    session = _run("start_authoring_session", {"course": "mx-basics"})
    assert session["course_context"]["uses_library"] == "es-mx@^1.0"
    assert "inspect_library" in session["tool_map"]["library"]

    overlay = _run(
        "apply_add_course_concept_sets",
        {
            "course": "mx-basics",
            "expected_content_hash": session["content_hash"],
            "concept_sets": [
                {
                    "name": "Local Names",
                    "kind": "lexical",
                    "support_only": True,
                    "concepts": [{"id": "local-sofia", "text": "Sofía", "pos": "noun", "sense": "Nombre propio femenino"}],
                }
            ],
        },
    )
    assert overlay["ok"] is True
    assert (courses_root / "mx-basics" / "local_concepts.yaml").is_file()

    # Materialize a second level on a uses_library course without failing on missing concepts.yaml.
    lvl = _run("create_level", {"course": "mx-basics", "level": "a2"})
    assert lvl["ok"] is True

    # Library dependent check verifies both levels of the newly created course.
    val = _run("validate_library", {"language": "es-mx", "check_dependents": True})
    assert val["ok"] is True
    assert {(row["course"], row["level"]) for row in val["dependent_results"]} == {
        ("mx-basics", "a1"),
        ("mx-basics", "a2"),
    }


def test_mcp_surface_coherence_pydantic_contracts_and_tool_map() -> None:
    import inspect

    from pydantic import BaseModel

    from openl2.mcp import contracts, payloads

    # Every contract class in contracts.py and payloads.py must be a Pydantic BaseModel.
    for mod in (contracts, payloads):
        for name, obj in vars(mod).items():
            if getattr(obj, "__module__", "") == mod.__name__ and inspect.isclass(obj):
                assert issubclass(obj, BaseModel), f"{mod.__name__}.{name} is not a Pydantic BaseModel"

    # tool_map in start_authoring_session must stay 100% synced with registered tools.
    registered = set(mcp._tool_manager._tools.keys())  # noqa: SLF001
    session = _run("start_authoring_session", {"course": "cefr-es-mx", "level": "a1"})
    mapped = {name for group in session["tool_map"].values() for name in group}
    assert registered == mapped

    # Duplicate *_material_* tools are no longer registered alongside *_text_* canonical tools.
    for legacy_dup in (
        "get_material_annotation_candidates",
        "get_material_analysis_state",
        "apply_material_analysis",
        "apply_choose_addressed_material_annotation",
    ):
        assert legacy_dup not in registered


def test_library_concurrency_lock_and_partial_write_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from openl2.mcp import library_tools

    libs_root, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    rev = _run("inspect_library", {"language": "es-mx"})["revision"]

    def edit_one(cid: str):
        return _run(
            "apply_library_concepts",
            {
                "language": "es-mx",
                "expected_revision": rev,
                "operations": [{"op": "upsert_concept", "id": cid, "text": cid, "pos": "noun", "sense": "test"}],
            },
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(edit_one, "abaco-one")
        f2 = pool.submit(edit_one, "abaco-two")
        r1, r2 = f1.result(), f2.result()

    assert sum(1 for r in (r1, r2) if r["ok"]) == 1
    assert sum(1 for r in (r1, r2) if not r["ok"] and "revision conflict" in (r.get("error") or "").lower()) == 1

    # Inject an I/O failure on the second shard write and verify the first shard is rolled back.
    rev2 = _run("inspect_library", {"language": "es-mx"})["revision"]
    orig_a = (libs_root / "es-mx" / "lexicon" / "a.yaml").read_bytes()
    orig_b = (libs_root / "es-mx" / "lexicon" / "b.yaml").read_bytes()
    real_write = library_tools.write_yaml_atomic
    calls = {"count": 0}

    def flaky_write(path: Path, payload):
        if path.resolve().is_relative_to(libs_root.resolve()):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("Simulated disk failure on second shard")
        return real_write(path, payload)

    monkeypatch.setattr(library_tools, "write_yaml_atomic", flaky_write)
    with pytest.raises(Exception, match="Simulated disk failure"):
        _run(
            "apply_library_concepts",
            {
                "language": "es-mx",
                "expected_revision": rev2,
                "operations": [
                    {"op": "upsert_concept", "id": "abaco-rollback", "text": "abaco", "pos": "noun", "sense": "a"},
                    {"op": "upsert_concept", "id": "barco-rollback", "text": "barco", "pos": "noun", "sense": "b"},
                ],
            },
        )
    assert (libs_root / "es-mx" / "lexicon" / "a.yaml").read_bytes() == orig_a
    assert (libs_root / "es-mx" / "lexicon" / "b.yaml").read_bytes() == orig_b


def test_library_rejects_nested_shards_and_preserves_skill_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, courses_root = _setup_isolated_workspace(tmp_path, monkeypatch)
    rev = _run("inspect_library", {"language": "es-mx"})["revision"]

    # Nested shard path not discovered by loader must be rejected.
    with pytest.raises(Exception, match="Nested shard path"):
        _run(
            "apply_library_concepts",
            {
                "language": "es-mx",
                "expected_revision": rev,
                "operations": [
                    {
                        "op": "upsert_concept",
                        "id": "mucho-gusto",
                        "text": "Mucho gusto.",
                        "kind": "communicative_expression",
                        "shard": "expressions/nested/hidden.yaml",
                        "sense": "test",
                    }
                ],
            },
        )

    # Upserting a skill with one concept preserves omitted siblings instead of deleting them.
    before = _run("search_library_concepts", {"language": "es-mx", "concept_set": "Presentarse con me llamo y soy"})
    before_ids = {c["id"] for c in before["concepts"]}
    assert {"me-llamo-nombre", "soy-nombre"} <= before_ids

    mut = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": rev,
            "operations": [
                {
                    "op": "upsert_skill",
                    "name": "Presentarse con me llamo y soy",
                    "skill_type": "construction",
                    "concepts": [
                        {
                            "id": "me-llamo-nombre",
                            "text": "Me llamo <nombre>.",
                            "sense": "Decir el propio nombre (actualizado)",
                            "pattern": "verb -[expl:pv|iobj|obj]-> me; verb -[obj|xcomp|nsubj]-> name; me << verb; verb << name",
                            "roles": {"me": "me", "verb": "llamo", "name": "<PROPN|NOUN>"},
                        }
                    ],
                }
            ],
        },
    )
    assert mut["ok"] is True
    after = _run("search_library_concepts", {"language": "es-mx", "concept_set": "Presentarse con me llamo y soy"})
    assert before_ids <= {c["id"] for c in after["concepts"]}


def _retire(revision: str, *ids: str) -> dict:
    return _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": revision,
            "operations": [{"op": "retire_concept", "id": concept_id} for concept_id in ids],
        },
    )


def _retirement_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    libs, courses = _setup_isolated_workspace(tmp_path, monkeypatch)
    shard = libs / "es-mx" / "lexicon" / "retirement.yaml"
    group = {
        "name": "Fauna",
        "kind": "lexical",
        "description": "Mamíferos",
        "concepts": [
            {"id": "nutria-test", "text": "la nutria", "aliases": ["nutria-alias"], "pos": "noun", "sense": "Mamífero acuático"},
            {"id": "tejon-test", "text": "el tejón", "frequency_rank": 2501, "pos": "noun", "sense": "Mamífero terrestre"},
        ],
    }
    write_yaml_atomic(shard, {"concept_sets": [group]})
    return shard, courses


@pytest.mark.parametrize("manual_order", [True, False])
def test_lexical_upserts_preserve_authored_order(tmp_path, monkeypatch, manual_order):
    shard, _ = _retirement_fixture(tmp_path, monkeypatch)
    group = load_yaml(shard)["concept_sets"][0]
    if manual_order:
        group["concepts"].reverse()
        write_yaml_atomic(shard, {"concept_sets": [group]})
    entries = group["concepts"]
    revision = _run("inspect_library", {"language": "es-mx"})["revision"]
    target = {"op": "upsert_concept", "shard": "lexicon/retirement.yaml", "concept_set": group["name"]}
    addition = {"id": "oso-test", "text": "el oso", "sense": "Mamífero de gran tamaño", "pos": "noun"}
    result = _run("apply_library_concepts", {
        "language": "es-mx",
        "expected_revision": revision,
        "operations": [
            {**target, **addition},
            {**target, "id": "nutria-test", "text": "la nutria", "sense": "Mamífero de río", "pos": "noun"},
        ],
    })
    assert result["ok"], result
    concepts = load_yaml(shard)["concept_sets"][0]["concepts"]
    expected = [c["id"] for c in entries]
    expected.insert(2 if manual_order else 1, addition["id"])
    assert [c["id"] for c in concepts] == expected
    assert next(c for c in concepts if c["id"] == "nutria-test")["sense"] == "Mamífero de río"


def test_retirement_preserves_siblings_and_prunes_only_empty_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard, _ = _retirement_fixture(tmp_path, monkeypatch)
    skills = shard.parents[1] / "skills" / "construction.yaml"
    expected_skills = load_yaml(skills)
    expected_group = next(g for g in expected_skills["concept_sets"] if g["name"] == "Presentarse con me llamo y soy")
    expected_group["concepts"] = [c for c in expected_group["concepts"] if c["id"] != "me-llamo-nombre"]
    expected_lexicon = load_yaml(shard)
    expected_lexicon["concept_sets"][0]["concepts"].pop(0)
    rev = _run("inspect_library", {"language": "es-mx"})["revision"]
    before = shard.read_bytes()
    for ids in (("nutria-alias",), ("nutria-test", "missing"), ("nutria-test", "nutria-test")):
        result = _retire(rev, *ids)
        assert not result["ok"] and result["revision"] == rev
    mixed = _run("apply_library_concepts", {
        "language": "es-mx", "expected_revision": rev,
        "operations": [
            {"op": "retire_concept", "id": "nutria-test"},
            {"op": "add_alias", "id": "tejon-test", "aliases": ["tejon-alias"]},
        ],
    })
    assert not mixed["ok"] and "retirement-only" in mixed["error"]
    assert shard.read_bytes() == before

    result = _retire(rev, "nutria-test", "me-llamo-nombre")
    assert result["ok"], result
    assert result["revision"] != rev and result["applied_count"] == 2
    assert result["changed_shards"] == ["lexicon/retirement.yaml", "skills/construction.yaml"]
    assert load_yaml(skills) == expected_skills
    assert load_yaml(shard) == expected_lexicon
    assert _run("search_library_concepts", {"language": "es-mx", "query": "nutria-alias"})["total"] == 0
    assert "revision conflict" in _retire(rev, "tejon-test")["error"].lower()
    final = _retire(result["revision"], "tejon-test", "soy-nombre")
    assert final["ok"], final
    assert load_yaml(shard) == {"concept_sets": []}
    expected_skills["concept_sets"].remove(expected_group)
    assert load_yaml(skills) == expected_skills


@pytest.mark.parametrize("dependency", [
    {"concepts": ["nutria-alias"]},
    {"concept_sets": [{"name": "Fauna", "pos": "noun"}]},
    {"prerequisites": ["Fauna"]},
    {"prerequisites": ["concept:nutria-alias"]},
    {"decomposition": "[nutria](concept:nutria-alias) recién nacida"},
])
def test_retirement_rejects_inventory_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: dict
) -> None:
    shard, _ = _retirement_fixture(tmp_path, monkeypatch)
    doc = load_yaml(shard)
    member = {"id": "cria-test", "text": "nutria recién nacida", "sense": "Una cría de nutria", "pos": "noun"}
    group = {"name": "Crías", "kind": "lexical", "concepts": [member]}
    if "decomposition" in dependency:
        member.update(dependency)
    else:
        group.update(dependency)
    doc["concept_sets"].append(group)
    write_yaml_atomic(shard, doc)
    rev = _run("inspect_library", {"language": "es-mx"})["revision"]
    before = shard.read_bytes()
    result = _retire(rev, "nutria-test")
    assert not result["ok"] and "Cannot retire 'nutria-test'" in result["error"], result
    assert result["revision"] == rev and shard.read_bytes() == before


def test_retirement_checks_dependent_tasks_packs_and_local_overlays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard, courses = _retirement_fixture(tmp_path, monkeypatch)
    created = _run("create_course", {
        "course_id": "mx-basics", "name": "Mexican Spanish Basics", "track": "es-mx",
        "language": "es-mx", "level": "a1", "uses_library": "es-mx@^1.0",
    })
    assert created["ok"]
    rev = _run("inspect_library", {"language": "es-mx"})["revision"]
    before = shard.read_bytes()
    course = courses / "mx-basics"
    for filename, payload in (
        ("tasks/test.yaml", {"lessons": [{"concepts": [{"ref": {"set": "Fauna", "text": "la nutria"}}]}]}),
        ("tasks/test.yaml", {"exercises": [{"annotated_text": "[nutria](concept:nutria-alias)"}]}),
        ("vocab_packs/test.yaml", {"exercises": [{"presentation_concepts": ["nutria-test"]}]}),
        ("local_concepts.yaml", {"concept_sets": [{"name": "Animales locales", "concepts": ["nutria-test"]}]}),
    ):
        source = course / filename
        write_yaml_atomic(source, payload)
        result = _retire(rev, "tejon-test", "nutria-test")
        assert not result["ok"] and "Cannot retire 'nutria-test'" in result["error"], result
        assert result["revision"] == rev and shard.read_bytes() == before
        source.unlink()
    result = _retire(rev, "tejon-test", "nutria-test")
    assert result["ok"], result
    assert load_yaml(shard) == {"concept_sets": []}


def test_library_tools_follow_openl2_courses_dir_sibling_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    libs_root = tmp_path / "libraries"
    courses_root = tmp_path / "courses"
    libs_root.mkdir()
    courses_root.mkdir()
    shutil.copytree(default_libraries_root() / "es-mx", libs_root / "es-mx")
    monkeypatch.delenv("OPENL2_LIBRARIES_DIR", raising=False)
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(courses_root))

    ctx = _run("get_workspace_context", {})
    assert ctx["libraries_root"] == str(libs_root.resolve())

    rev = _run("inspect_library", {"language": "es-mx"})["revision"]
    mut = _run(
        "apply_library_concepts",
        {
            "language": "es-mx",
            "expected_revision": rev,
            "operations": [{"op": "upsert_concept", "id": "zorro-isolated", "text": "el zorro", "pos": "noun", "sense": "test"}],
        },
    )
    assert mut["ok"] is True
    assert (libs_root / "es-mx" / "lexicon" / "z.yaml").is_file()


def test_level_criteria_metadata_validation_track_rollback_and_audit_null_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, courses_root = _setup_isolated_workspace(tmp_path, monkeypatch)

    _run(
        "create_course",
        {
            "course_id": "mx-crit",
            "name": "MX Criteria Test",
            "track": "es-mx",
            "language": "es-mx",
            "level": "a1",
            "uses_library": "es-mx@^1.0",
        },
    )
    # 1. Valid Criteria payloads pass over MCP for both apply_update_level_criteria and create_level.
    upd = _run(
        "apply_update_level_criteria",
        {
            "course": "mx-crit",
            "level": "a1",
            "criteria": {"summary": "A1 summary", "conditions": ["slow speech"]},
            "skip_audit": True,
        },
    )
    assert upd["ok"] is True
    lvl = _run(
        "create_level",
        {
            "course": "mx-crit",
            "level": "a2",
            "criteria": {"summary": "A2 summary"},
        },
    )
    assert lvl["ok"] is True

    # 2. update_course_metadata rejects unresolved uses_library before writing course.yaml.
    before_yaml = (courses_root / "mx-crit" / "course.yaml").read_text(encoding="utf-8")
    with pytest.raises(Exception):
        _run("update_course_metadata", {"course": "mx-crit", "patch": {"uses_library": "zz@^1.0"}})
    assert (courses_root / "mx-crit" / "course.yaml").read_text(encoding="utf-8") == before_yaml

    # 3. create_track rejects invalid instruction_language before creating track dir, so retry succeeds.
    with pytest.raises(Exception, match="instruction_language"):
        _run(
            "create_track",
            {"course": "mx-crit", "track": "es-mx-2", "language": "es-mx", "instruction_language": "es-mx"},
        )
    assert not (courses_root / "mx-crit" / "es-mx-2").exists()
    retry = _run(
        "create_track",
        {"course": "mx-crit", "track": "es-mx-2", "language": "es-mx", "uses_library": "es-mx@^1.0", "instruction_language": "en"},
    )
    assert retry["ok"] is True

    # 4. prepare_audit_checks succeeds over MCP even when an authored exercise has no saved linguistic facts (facts: None).
    _run(
        "apply_create_task",
        {
            "course": "mx-crit",
            "track": "es-mx",
            "level": "a1",
            "skip_audit": True,
            "task": {
                "id": "greet-audit",
                "outcome": "Say hello.",
                "register": "informal",
                "lessons": [
                    {
                        "type": "core",
                        "title": "Hola.",
                        "concepts": [{"ref": "concept:hola"}],
                        "exercises": [
                            {
                                "id": "E001",
                                "type": "presentation",
                                "presentation_concepts": ["concept:hola"],
                                "annotated_text": "[Hola.](concept:hola)",
                                "explanation": "Basic greeting.",
                            }
                        ],
                    }
                ],
            },
        },
    )
    checks = _run(
        "prepare_audit_checks",
        {"course": "mx-crit", "track": "es-mx", "level": "a1", "scope": "task", "only_needing_review": False},
    )
    assert checks["ok"] is True
    assert checks["returned"] >= 1


def test_role_play_example_scenario_roundtrip_preview_and_addressing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openl2.courses.analysis_store import material_blocks

    _, courses_root = _setup_isolated_workspace(tmp_path, monkeypatch)
    _run(
        "create_course",
        {
            "course_id": "mx-rp",
            "name": "MX Role Play Test",
            "track": "es-mx",
            "language": "es-mx",
            "level": "a1",
            "uses_library": "es-mx@^1.0",
        },
    )
    _run(
        "apply_create_task",
        {
            "course": "mx-rp",
            "level": "a1",
            "skip_audit": True,
            "task": {
                "id": "greet-rp",
                "outcome": "Greet a neighbor.",
                "register": "informal",
                "lessons": [
                    {
                        "type": "core",
                        "title": "Hola.",
                        "concepts": [{"ref": "concept:hola"}, {"ref": "concept:mucho-gusto"}],
                        "exercises": [
                            {
                                "id": "E001",
                                "type": "presentation",
                                "presentation_concepts": ["concept:hola", "concept:mucho-gusto"],
                                "annotated_text": "[Hola.](concept:hola) [Mucho gusto.](concept:mucho-gusto)",
                                "explanation": "Basic greeting.",
                            }
                        ],
                    },
                    {
                        "type": "role_play",
                        "modalities": ["listening_speaking"],
                        "role_play": {
                            "title": "Meet a neighbor",
                            "setting": "You meet a neighbor in the morning.",
                            "character_name": "Sofía",
                            "character_role": "neighbor",
                            "opening_question": "Hola.",
                            "annotated_text": "[Hola.](concept:hola)",
                            "goals": ["Say hello.", "Say nice to meet you."],
                            "example_scenario": {
                                "id": "S-RP-1",
                                "setting": "You meet Sofía in the hallway.",
                                "turns": [
                                    {"role": "interlocutor", "annotated_text": "[Hola.](concept:hola)"},
                                    {
                                        "role": "learner",
                                        "expect_annotated_text": "[Hola.](concept:hola) [Mucho gusto.](concept:mucho-gusto)",
                                        "achieved_goals": ["Say hello.", "Say nice to meet you."],
                                    },
                                ],
                            },
                        },
                    },
                ],
            },
        },
    )
    insp = _run("inspect_lesson", {"course": "mx-rp", "level": "a1", "lesson": {"task_id": "greet-rp", "type": "role_play"}})
    rp = insp["lesson"]["role_play"]
    assert rp["example_scenario"]["id"] == "S-RP-1"
    assert len(rp["example_scenario"]["turns"]) == 2
    assert rp["example_scenario"]["turns"][1]["achieved_goals"] == ["Say hello.", "Say nice to meet you."]

    blocks = material_blocks(insp["lesson"])
    assert [key for key, _ in blocks] == ["opening_question", "example_turn:0", "example_turn:1"]

    preview = _run("render_course_material", {"course": "mx-rp", "level": "a1", "task_id": "greet-rp"})
    rp_md = preview["items"][-1]["markdown"]
    assert "Mucho gusto." in rp_md

    audit = _run("prepare_audit_checks", {"course": "mx-rp", "scope": "task", "check_ids": ["task:a1:greet-rp"]})
    assert len(audit["checks"]) == 1
    assert audit["checks"][0]["check_id"] == "task:a1:greet-rp"

    # Verify structural validation catches uncovered goals, unknown goals, interlocutor achieved_goals, and 3+ sentence dense turns.
    from openl2.courses.context import resolve_level_context
    from openl2.courses.task_files import TaskRolePlay
    from openl2.courses.task_validation import validate_task_files
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TaskRolePlay.model_validate({
            "title": "Missing example",
            "setting": "Hallway.",
            "character_name": "Sofía",
            "character_role": "neighbor",
            "opening_question": "Hola.",
            "goals": ["Say hello.", "Say nice to meet you."],
        })

    bad = _run(
        "apply_set_role_play_lesson",
        {
            "course": "mx-rp",
            "level": "a1",
            "task_id": "greet-rp",
            "skip_audit": True,
            "lesson": {
                "type": "role_play",
                "modalities": ["listening_speaking"],
                "role_play": {
                    "title": "Meet a neighbor",
                    "setting": "You meet a neighbor in the morning.",
                    "character_name": "Sofía",
                    "character_role": "neighbor",
                    "opening_question": "Hola.",
                    "annotated_text": "[Hola.](concept:hola)",
                    "goals": ["Say hello.", "Say nice to meet you."],
                    "example_scenario": {
                        "id": "S-RP-BAD",
                        "turns": [
                            {
                                "role": "interlocutor",
                                "text": "Buenos días.",
                                "achieved_goals": ["Say hello."],
                            },
                            {
                                "role": "learner",
                                "expect": "Hola. Mucho gusto. Adiós.",
                                "achieved_goals": ["Unknown goal."],
                            },
                        ],
                    },
                },
            },
        },
    )
    assert bad["ok"] is False
    bad_rules = {e["rule"] for e in bad["validation_errors"]}
    assert "task-role-play-example-opening-mismatch" in bad_rules
    assert "task-role-play-interlocutor-achieved-goal" in bad_rules
    assert "task-role-play-unknown-achieved-goal" in bad_rules
    assert "task-role-play-uncovered-goal" in bad_rules
    assert "task-role-play-example-turn-unannotated" in bad_rules

    # Also verify dense-turn warning (3+ sentences) is emitted by validate_task_files.
    from openl2.courses.repository import LevelRepository

    repo = LevelRepository(courses_root / "mx-rp")
    doc = repo.load_task_file_document("greet-rp")
    # Both sides of the example must say exactly what their annotations cover.
    turns = doc.lessons[1].role_play.example_scenario.turns
    turns[0].text = "¡Hola, vecino!"
    turns[1].expect = "¡Hola, Sofía!"
    repo.save_task_file_document(doc)
    mismatches = [
        issue for issue in validate_task_files(resolve_level_context(courses_root / "mx-rp"))
        if issue.rule == "task-text-annotated-text-mismatch"
    ]
    assert {(i.details["turn_index"], i.details["field"]) for i in mismatches} == {(0, "text"), (1, "expect")}
    turns[0].text = None
    doc.lessons[1].role_play.example_scenario.turns[1].expect = "Hola. Mucho gusto. Adiós."
    doc.lessons[1].role_play.example_scenario.turns[1].expect_annotated_text = None
    repo.save_task_file_document(doc)
    issues = validate_task_files(resolve_level_context(courses_root / "mx-rp"))
    assert "task-role-play-example-turn-dense" in {i.rule for i in issues}


def test_replacing_inventory_keeps_stable_ids_in_existing_lesson_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_workspace(tmp_path, monkeypatch)
    created = _run("create_course", {
        "course_id": "mx-days", "name": "Days", "track": "es-mx",
        "language": "es-mx", "level": "a1", "uses_library": "es-mx@^1.0",
    })
    assert created["ok"]
    course = {"course": "mx-days", "level": "a1"}
    source = _run("get_course_inventory", course)
    groups = source["source"]["concept_sets"]
    word = next(item for group in groups if group.get("kind") == "lexical"
                for item in group["concepts"] if isinstance(item, dict) and item.get("id"))
    task = _run("apply_create_task", {
        **course,
        "task": {
            "id": "mx-days.a1.first", "outcome": "describe a day",
            "lessons": [{"type": "core", "title": "Mi día.", "concepts": [word["id"]]}],
        },
    })
    assert task["ok"], task
    before = _run("get_course_inventory", course)
    groups.append({
        "name": "Guests", "kind": "lexical", "support_only": True,
        "concepts": [{"id": "guest", "text": "Sofía", "sense": "nombre de una persona", "pos": "noun"}],
    })
    replaced = _run("apply_replace_course_inventory", {
        **course, "language": "es-mx", "expected_content_hash": before["content_hash"], "concept_sets": groups,
    })
    assert replaced["ok"], replaced.get("blockers")
    assert replaced["inventory_changes"]["removed"]["concepts"] == []
    guest, = replaced["inventory_changes"]["created"]["concepts"]

    # A correction can leave both the stable ID and the set membership intact.
    # The author still needs the changed definition and a fresh concept check.
    groups[-1]["concepts"][0].update(pos="proper_noun", sense="nombre de una invitada")
    corrected = _run("apply_replace_course_inventory", {
        **course, "language": "es-mx", "expected_content_hash": replaced["content_hash"], "concept_sets": groups,
    })
    assert corrected["ok"], corrected.get("blockers")
    changes = corrected["inventory_changes"]
    assert not changes["created"]["concepts"] and not changes["removed"]["concepts"]
    assert changes["updated"]["concepts"] == [
        {**guest, "pos": "proper_noun", "sense": "nombre de una invitada"},
    ]
    assert {"scope": "concept", "check_id": guest["ref"]} in corrected["audit_checks_to_prepare"]
    guests, = replaced["inventory_changes"]["created"]["concept_sets"]
    assert {"scope": "concept_set", "check_id": guests["ref"]} in corrected["audit_checks_to_prepare"]


@pytest.mark.parametrize("keep", ["metadata", "sibling", "refilled", "none"])
def test_move_last_expression_only_drops_plain_empty_group(tmp_path, monkeypatch, keep):
    libs, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    shard = libs / "es-mx" / "expressions.yaml"
    document = load_yaml(shard)
    expr = {"id": "move-expression-test", "text": "Con permiso.", "sense": "Pedir paso cortésmente"}
    other = {"id": "other-expression-test", "text": "Qué amable.", "sense": "Agradecer la atención recibida"}
    kind = "communicative_expression"
    group = {"name": "Cortesía de prueba al paso", "kind": kind, "concepts": [expr]}
    if keep == "metadata":
        group["description"] = "Cortesía con desconocidos"
    elif keep == "sibling":
        group["concepts"].append(other)
    document["concept_sets"].append(group)
    write_yaml_atomic(shard, document)

    operation = {"op": "upsert_concept", "kind": kind}
    dest = "Pedir paso"
    operations = [{**operation, **expr, "concept_set": dest}]
    if keep == "refilled":
        operations.append({**operation, **other, "concept_set": group["name"]})
    result = _run("apply_library_concepts", {
        "language": "es-mx",
        "expected_revision": _run("inspect_library", {"language": "es-mx"})["revision"],
        "operations": operations,
    })
    assert result["ok"], result
    groups = load_yaml(shard)["concept_sets"]
    if keep == "none":
        assert groups[:-1] == document["concept_sets"][:-1]
    else:
        assert groups[-2]["name"] == group["name"]
    assert groups[-1] == {"name": dest, "kind": kind, "concepts": [expr]}
    if keep == "metadata":
        assert groups[-2]["description"] == group["description"]
    elif keep != "none":
        assert groups[-2]["concepts"] == [other]


def test_replace_provider_members_preserves_owners_and_rejects_invalid_references(tmp_path, monkeypatch):
    libs, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    root = libs / "en"
    shutil.copytree(Path(__file__).resolve().parents[1] / "libraries" / "en", root)
    doc = load_yaml(root / "lexicon/_providers.yaml")
    provider, other = doc["concept_sets"]
    owner_file = root / "lexicon/b.yaml"
    original = owner_file.read_bytes()
    revision = _run("inspect_library", {"language": "en"})["revision"]

    def apply(name, ids):
        return _run("apply_library_concepts", {
            "language": "en", "expected_revision": revision,
            "operations": [{"op": "replace_provider_members", "name": name, "concept_ids": ids}],
        })

    name = provider["name"]
    for invalid, ids in (("missing-set", ["car"]), ("Lexicon (D)", ["car"]), (name, ["car", "car"]),
                         (name, ["missing-id"]), (name, ["by-transport"])):
        assert not apply(invalid, ids)["ok"]
        assert _run("inspect_library", {"language": "en"})["revision"] == revision
    ids = [ref.split(":")[1] for ref in provider["concepts"] if ref != "concept:bike"]
    result = apply(name, ids)
    assert result["ok"], result
    assert result["changed_shards"] == ["lexicon/_providers.yaml"]
    changed = load_yaml(root / "lexicon/_providers.yaml")["concept_sets"]
    assert changed == [dict(provider, concepts=[f"concept:{cid}" for cid in ids]), other]
    assert owner_file.read_bytes() == original
    assert "revision conflict" in apply(name, ["bus"])["error"]
    created = _run("apply_library_concepts", {
        "language": "en", "expected_revision": result["revision"],
        "operations": [{"op": "replace_provider_members", "name": "Road vehicles",
                        "create_if_missing": True, "concept_ids": ["car", "bus"]}],
    })
    assert created["ok"], created
    updated = load_yaml(root / "lexicon/_providers.yaml")["concept_sets"]
    assert updated == [*changed, {"name": "Road vehicles", "kind": "lexical", "concepts": ["concept:car", "concept:bus"]}]
    assert owner_file.read_bytes() == original
    context = _run("apply_library_concepts", {
        "language": "en", "expected_revision": created["revision"],
        "operations": [{"op": "set_lexical_support", "name": "Road vehicles", "support_only": True}],
    })
    assert context["ok"], context
    assert load_yaml(root / "lexicon/_providers.yaml")["concept_sets"] == [
        *changed, dict(updated[-1], support_only=True)
    ]
    restored = _run("apply_library_concepts", {
        "language": "en", "expected_revision": context["revision"],
        "operations": [{"op": "set_lexical_support", "name": "Road vehicles", "support_only": False}],
    })
    assert restored["ok"], restored
    assert load_yaml(root / "lexicon/_providers.yaml")["concept_sets"] == updated
    assert owner_file.read_bytes() == original


def test_specialization_can_be_set_retained_and_cleared_through_both_upserts(tmp_path, monkeypatch):
    libraries, _ = _setup_isolated_workspace(tmp_path, monkeypatch)
    root = libraries / "es-mx"
    group = load_yaml(root / "skills/clause_linking.yaml")["concept_sets"][0]
    parent = group["concepts"][0]["id"]
    child = {
        "id": "porque-presente", "text": "porque + presente", "sense": "Causa en presente",
        "pattern": "main -[advcl]-> cause; cause -[mark]-> link",
        "roles": {"main": "<VERB>", "cause": "<VERB, Tense=Pres>", "link": "porque"},
        "practice": ["link", "cause"],
    }

    def skill(**fields):
        return {"op": "upsert_skill", "name": group["name"], "skill_type": "clause_linking",
                "concepts": [{**child, **fields}]}

    def concept(**fields):
        return {"op": "upsert_concept", "kind": "skill", **child, **fields}

    revision = _run("inspect_library", {"language": "es-mx"})["revision"]
    for operation, expected in (
        (skill(specializes=[parent]), (parent,)),
        (concept(sense="Una causa en el presente"), (parent,)),
        (skill(), (parent,)),
        (concept(specializes=[]), ()),
        (concept(specializes=[parent]), (parent,)),
        (skill(specializes=[]), ()),
    ):
        result = _run("apply_library_concepts", {
            "language": "es-mx", "expected_revision": revision, "operations": [operation],
        })
        assert result["ok"], result
        revision = result["revision"]
        inventory = load_library(root)[1].compile()
        updated = next(c for s in inventory.skills for c in s.concepts if c.key == child["id"])
        assert updated.specializes == expected
