from dataclasses import replace

import pytest
from openl2.courses import derivation_validation
from openl2.courses.analysis_store import AnalysisStore, MaterialAddress, address_for_material
from openl2.courses.cli import app
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseConceptSetInput, CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.issues import Severity
from openl2.courses.material_context import material_context
from openl2.courses.operations import CreateTaskOp, MoveInventoryConceptsOp
from openl2.courses.provider_inspection import inspect_provider
from openl2.courses.repository import LevelRepository
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.viewer.builder import build_snapshot
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.construction_tools import (
    apply_choose_addressed_material_annotation,
    apply_replace_construction_inventory,
    inspect_concept_set_providers,
)
from openl2.mcp.course_design import _addressed_material, create_course, create_level
from typer.testing import CliRunner


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("sample", "Sample", "en", "en", level="main")
    course = CourseWorkspace(tmp_path / "sample")
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Words",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "tea", "text": "tea", "sense": "a drink", "pos": "noun"},
                        {"id": "water", "text": "water", "sense": "a drink"},
                    ],
                },
                {"name": "Noun", "concept_sets": [{"name": "Words", "pos": "noun"}]},
                {"name": "Pair", "templates": [{"text": "<Noun> <Noun>"}]},
            ],
        }
    )
    apply_replace_construction_inventory("sample", "main", source, course_authoring_content_hash(course.course_dir))
    return course


def test_provider_inspection_and_cli_distinguish_ownership_from_resolved_options(workspace):
    inventory = workspace.focus_view.context().target_inventory
    provider = inspect_provider(inventory, "Noun")
    assert provider.owned_concept_refs == []
    assert provider.resolved_option_count == 2
    assert any(option.unchecked for option in provider.options)
    mcp = inspect_concept_set_providers("sample", "main", "Noun", limit=1)
    assert len(mcp.options) == 1 and mcp.resolved_option_count == 2
    result = CliRunner().invoke(app, ["inventory", "show", str(workspace.focus_level_dir)])
    assert result.exit_code == 0, result.stdout
    assert "2 resolved options" in result.stdout and "1 templates" in result.stdout


@pytest.mark.parametrize("kind,block_id", [("reading", "passage"), ("reading", "answer:Q"), ("writing", "S")])
def test_reading_and_writing_annotations_use_the_same_selection_and_fact_workflow(workspace, kind, block_id):
    ref = ProviderGraph(workspace.focus_view.context().target_inventory).resolve_ref("tea")
    text = {"text": "Tea.", "annotated_text": f"[Tea]({ref})."}
    lesson = (
        {
            "type": kind,
            "name": "practice",
            "title": "Tea.",
            "instructions": "Read the word.",
            "passage": text,
            "questions": [
                {
                    "id": "Q",
                    "question_language": "instruction",
                    "question": {"text": "Que boit-on ?"},
                    "response_language": "target",
                    "reference_answer": text,
                }
            ],
        }
        if kind == "reading"
        else {
            "type": "writing",
            "name": "practice",
            "title": "Tea.",
            "prompt": "Écrivez le nom de la boisson.",
            "support_blocks": [{"id": "S", **text}],
        }
    )
    workspace.apply(
        CreateTaskOp(
            task_id="sample.practice",
            outcome="identify a drink",
            level="main",
            lessons=(
                {
                    "type": "core",
                    "title": "Tea.",
                    "concepts": [ref],
                    "exercises": [{"id": "P", "type": "presentation", "presentation_concepts": [ref], **text}],
                },
                lesson,
            ),
        )
    )
    address = MaterialAddress(level="main", task_id="sample.practice", lesson_type=kind, lesson_name="practice", block_id=block_id)
    material = material_context(workspace, address)
    assert material.text == "Tea."
    assert address_for_material("main", "sample.practice", material.lessons[1], "annotated_text", material.exercise) == address
    receipt = apply_choose_addressed_material_annotation(
        "sample",
        "main",
        address,
        course_authoring_content_hash(workspace.course_dir),
        material.facts.revision,
        annotated_text=text["annotated_text"],
    )
    assert receipt.changed
    assert AnalysisStore(workspace.course_dir).selection(address).method == "override"
    snapshot = build_snapshot(workspace.focus_level_dir)
    evidence = next(m for m in snapshot.materials if m.kind == kind).annotation_evidence
    assert evidence and all(not row.validation_issues for row in evidence)
    assert all(row.review_status == "not_checked" for row in evidence)
    assert any(row.selection_receipt_current for row in evidence)


def test_role_play_opening_can_be_selected_and_checks_preparation(workspace):
    graph = ProviderGraph(workspace.focus_view.context().target_inventory)
    tea, water = (graph.resolve_ref(word) for word in ("tea", "water"))
    workspace.apply(CreateTaskOp(
        task_id="sample.order", outcome="order a drink", level="main",
        lessons=(
            {"type": "core", "title": "Tea.", "concepts": [tea],
             "exercises": [{"id": "P", "type": "presentation", "presentation_concepts": [tea],
                            "annotated_text": f"[Tea]({tea})."}]},
            {"type": "role_play", "modalities": ["listening_speaking"],
             "role_play": {"title": "Order a drink", "setting": "You are at a café.",
                           "character_name": "Alex", "character_role": "server",
                           "opening_question": "Tea?", "goals": ["Answer the server.", "Choose a drink."],
                           "example_scenario": {"id": "ex", "title": "Order", "turns": [
                               {"role": "interlocutor", "annotated_text": f"[Tea]({tea})?"},
                               {"role": "learner", "expect_annotated_text": f"[Tea]({tea}).",
                                "achieved_goals": ["Answer the server.", "Choose a drink."]},
                           ]}}},
        ),
    ))
    address = MaterialAddress(level="main", task_id="sample.order", lesson_type="role_play", block_id="opening_question")
    context = material_context(workspace, address)
    level = workspace.focus_view.context()
    source, = LevelRepository(workspace.focus_level_dir).load_level_tasks().tasks
    def opening_errors(document):
        return [issue for issue in derivation_validation.derivation_issues(level, [replace(source, document=document)], set())
                if issue.severity == Severity.ERROR and (issue.details.get("address") or {}).get("block_id") == "opening_question"]
    assert not opening_errors(source.document)
    unavailable = source.document.model_copy(deep=True)
    unavailable.lessons[1].role_play.opening_question = "Water?"
    original_fields = _addressed_material(source.document, "main")
    changed_fields = _addressed_material(unavailable, "main")
    assert original_fields[address]["opening_question"] == "Tea?"
    assert changed_fields[address] != original_fields[address]
    issue, = opening_errors(unavailable)
    assert issue.rule == "task-derivation-opening_reading_required"
    assert "no valid reading" in issue.message
    assert context.text == "Tea?"
    assert tea in context.available_concept_refs and water not in context.available_concept_refs
    receipt = apply_choose_addressed_material_annotation(
        "sample", "main", address, course_authoring_content_hash(workspace.course_dir),
        context.facts.revision, annotated_text=f"[Tea]({tea})?",
    )
    assert receipt.changed
    saved = material_context(workspace, address)
    assert saved.content["annotated_text"] == f"[Tea]({tea})?"
    assert saved.content["opening_question"] == "Tea?"
    assert address_for_material("main", "sample.order", saved.lessons[1], "annotated_text", saved.content) == address
    snapshot = build_snapshot(workspace.focus_level_dir)
    evidence = next(m for m in snapshot.materials if m.kind == "role_play").annotation_evidence
    assert len(evidence) == 3 and evidence[0].address == address and evidence[0].selection_receipt_current
    assert not evidence[0].validation_issues


def test_move_definition_preserves_reference_members_and_provider_grammar(workspace):
    source = load_inventory(workspace.course_dir / "concepts.yaml")
    source.concept_sets[0].level = "main"
    source.concept_sets.append(
        CourseConceptSetInput.model_validate(
            {
                "name": "Mixed",
                "level": "main",
                "kind": "lexical",
                "concepts": ["concept:tea", {"id": "coffee", "text": "coffee", "sense": "a drink"}],
                "concept_sets": [{"name": "Words"}],
                "templates": [{"text": "<Noun> <Noun>"}],
            }
        )
    )
    apply_replace_construction_inventory("sample", "main", source, course_authoring_content_hash(workspace.course_dir))
    create_level("sample", "next")
    workspace = CourseWorkspace(workspace.course_dir)
    workspace.apply(MoveInventoryConceptsOp(course_authoring_content_hash(workspace.course_dir), ("concept:coffee",), "next"))
    revised = load_inventory(workspace.course_dir / "concepts.yaml")
    original = next(group for group in revised.concept_sets if group.name == "Mixed" and group.level == "main")
    destination = next(group for group in revised.concept_sets if group.name == "Mixed" and group.level == "next")
    assert original.concepts == ["concept:tea"]
    assert original.templates and original.concept_sets
    assert not destination.templates and not destination.concept_sets
    assert len(destination.concepts) == 1


def test_viewer_expansion_load_and_evidence_use_the_authored_stable_material_id(workspace):
    graph = ProviderGraph(workspace.focus_view.context().target_inventory)
    tea, water = graph.resolve_ref("tea"), graph.resolve_ref("water")
    workspace.apply(
        CreateTaskOp(
            task_id="sample.drinks",
            outcome="choose a drink",
            level="main",
            lessons=(
                {
                    "type": "core",
                    "title": "Tea.",
                    "concepts": [tea],
                    "exercises": [
                        {"type": "presentation", "id": "TEA", "presentation_concepts": [tea], "annotated_text": f"[Tea]({tea})."}
                    ],
                },
                {
                    "type": "perform",
                    "scenario": {"title": "Choose tea", "turns": [{"role": "learner", "expect_annotated_text": f"[Tea]({tea})."}]},
                },
                {
                    "type": "expansion",
                    "name": "water",
                    "title": "Water.",
                    "concepts": [water],
                    "exercises": [{"type": "utterance", "id": "WATER", "annotated_text": f"[Water]({water})."}],
                },
            ),
        )
    )
    expansion = next(m for m in build_snapshot(workspace.focus_level_dir).materials if m.kind == "expansion")
    assert expansion.material_id == "sample.drinks#water"
    assert expansion.target_load.new_target_refs == [water]
    assert len(expansion.annotation_evidence) == 1


def test_scoped_derivation_checks_keep_prior_teaching_without_analyzing_other_tasks(workspace, monkeypatch):
    graph = ProviderGraph(workspace.focus_view.context().target_inventory)
    tea = graph.resolve_ref("tea")
    for task_id, lessons in [
        ("teach", [{"type": "core", "title": "A drink", "concepts": [tea], "exercises": [
            {"type": "presentation", "id": "teach", "presentation_concepts": [tea], "explanation": "Tea is a drink.", "text": "Tea.", "annotated_text": f"[Tea]({tea})."},
        ]}]),
        ("reuse", [{"type": "core", "title": "Reuse the drink", "concepts": [], "exercises": [
            {"type": "utterance", "id": "reuse", "text": "Tea.", "annotated_text": f"[Tea]({tea})."},
        ]}]),
    ]:
        workspace.apply(CreateTaskOp(task_id=task_id, outcome="Teach or reuse the drink", lessons=tuple(lessons)))
    context = workspace.focus_view.context()
    sources = LevelRepository(workspace.focus_level_dir).load_level_tasks().tasks
    full = derivation_validation.derivation_issues(context, sources, set())
    calls = []
    original = derivation_validation.validate_annotation

    def counted(*args, **kwargs):
        calls.append(kwargs.get("prepared"))
        return original(*args, **kwargs)

    monkeypatch.setattr(derivation_validation, "validate_annotation", counted)
    scoped = derivation_validation.derivation_issues(context, sources, set(), task_ids={"reuse"})
    assert len(calls) == 1
    assert tea in calls[0]
    assert scoped == [issue for issue in full if issue.details.get("task_id") == "reuse"]
