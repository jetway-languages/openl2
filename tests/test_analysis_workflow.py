"""Portable evidence, honest alternatives, and explicit selection versus audit."""

import asyncio
import os
import shutil
from pathlib import Path

import pytest

import openl2.courses.analysis_store as store_module
import openl2.courses.text_context as context_module
from openl2.courses.analysis_store import AnalysisStore, CorrectionRecord, MaterialAddress
from openl2.courses.audit_checks import (
    AuditCheckResult,
    prepare_audit_check,
    submit_audit_result,
    task_check_id,
)
from openl2.courses.construction_matching import Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseConceptSetInput, CourseInventoryAuthoringSource
from openl2.courses.issue_set import IssueSet
from openl2.courses.issues import Severity, ValidationIssue
from openl2.courses.lesson_planning import LessonScheduleError
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from openl2.courses.material_context import material_context
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.operations import (
    CreateTaskOp,
    MigrateMaterialAnalysisOp,
    OperationError,
    ReplaceMediaLessonOp,
    ReplaceTaskLessonsOp,
    SaveMaterialAnalysisOp,
)
from openl2.courses.repository import write_yaml_atomic
from openl2.courses.target_authoring import course_authoring_content_hash
from openl2.courses.task_files import task_document_payload
from openl2.courses.task_material_annotation import (
    annotate_missing_task_material_fields,
)
from openl2.courses.task_material_text import build_target_concept_catalog
from openl2.courses.task_validation import validate_task_files
from openl2.courses.viewer import build_snapshot
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.construction_tools import (
    PredictionInput,
    apply_choose_addressed_material_annotation,
    apply_choose_material_annotation,
    apply_material_analysis,
    apply_material_predictions,
    apply_replace_construction_inventory,
    get_material_analysis_state,
    get_material_annotation_candidates,
    get_material_prediction_states,
)
from openl2.mcp.course_design import (
    _level_authoring_content_hash,
    create_course,
    get_task_health,
    get_workspace_context,
    inspect_validation_group,
    list_validation_groups,
    validate_task_material,
)
from partial_inventory import match_template


def facts(text, provenance="author", **words):
    return LinguisticAnalysis(
        text=text,
        provenance=provenance,
        tokens=[
            {
                "text": t.text,
                "start": t.idx,
                "end": t.idx + len(t.text),
                **words.get(t.text, {}),
            }
            for t in TextAnalyzer("en").make_doc(text)
        ],
    )


def test_retained_lesson_indices_survive_operation_serialization():
    replacement = ReplaceTaskLessonsOp(
        "sample.coffee", ({"type": "core"}, {"type": "perform"}), retained_indices=(1,),
    )
    args = replacement.to_args()
    assert ReplaceTaskLessonsOp.from_args(args) == replacement
    for invalid in ([-1], [2], [0, 0], [False], "1"):
        with pytest.raises(OperationError, match="retained_indices"):
            ReplaceTaskLessonsOp.from_args({**args, "retained_indices": invalid})


def test_supporting_address_expansion_can_teach_selected_words_without_waiving_closure(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    monkeypatch.delenv("OPENL2_SPACY_PYTHON", raising=False)
    create_course("email", "Email", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "email")
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "email", "language": "en", "concept_sets": [
            {"name": "Words", "kind": "lexical", "concepts": [
                {"id": "email-at", "text": "at", "sense": "spoken name of @"},
                {"id": "email-dot", "text": "dot", "sense": "spoken name of the email separator"}]},
            {"name": "Given", "kind": "lexical", "support_only": True, "concepts": [
                {"id": word, "text": word, "sense": "supplied address identifier"} for word in ["anna", "example", "com"]]},
            {"name": "Addresses", "kind": "lexical", "support_only": True, "concepts": [
                {"id": "address", "text": "anna@example.com", "sense": "supplied fictional address",
                 "decomposition": "[anna](concept:anna) [at](concept:email-at) [example](concept:example) [dot](concept:email-dot) [com](concept:com)"}]},
        ]})
    apply_replace_construction_inventory("email", "main", source, course_authoring_content_hash(workspace.course_dir))
    graph = ProviderGraph(source.compile())
    targets = [graph.resolve_ref(ref) for ref in ["email-at", "email-dot"]]
    annotation = "[anna@example.com](concept:address)"
    workspace.apply(CreateTaskOp("email.read", "Say an email address", lessons=({
        "type": "core", "title": "Email", "concepts": targets, "exercises": [{
            "type": "presentation", "id": "EMAIL", "presentation_concepts": targets,
            "explanation": "Say at for @ and dot for the period.", "text": "anna@example.com", "annotated_text": annotation,
        }],
    },)))
    issues = validate_task_files(workspace.focus_view.context())
    assert not [i for i in issues if i.rule in {"task-exercise-primary-not-in-text", "task-concept-not-producible"}]
    catalog = build_target_concept_catalog(source.compile())
    entry = catalog[graph.resolve_ref("address")]
    assert entry["components"] == []  # Logical offsets must never become source anchors.
    assert set(targets) <= set(entry["expanded_component_refs"])
    missing = validate_material_derivation(source.compile(), annotation, prepared=set())
    assert {i.message for i in missing.issues if i.code == "unprepared_concept"} == set(targets)


def test_expanded_address_preserves_its_declared_symbol_realizations():
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "email", "language": "fr", "concept_sets": [
            {"name": "Words", "kind": "lexical", "concepts": [
                {"id": "at", "text": "une arobase", "sense": "email separator", "pos": "noun"},
                {"id": "dot", "text": "un point", "sense": "email separator", "pos": "noun"}]},
            {"name": "Given", "kind": "lexical", "support_only": True, "concepts": [
                {"id": word, "text": word, "sense": "supplied label"} for word in ["anna", "example", "org"]]},
            {"name": "Addresses", "kind": "lexical", "support_only": True, "concepts": [
                {"id": "address", "text": "anna@example.org", "sense": "supplied address",
                 "decomposition": "[anna](concept:anna) [arobase](concept:at) [example](concept:example) [point](concept:dot) [org](concept:org)"}]},
        ]})
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    annotation = "[anna@example.org](concept:address)"
    symbols = {graph.resolve_ref(ref) for ref in ["at", "dot"]}
    assert not validate_material_derivation(inventory, annotation, prepared=symbols).issues
    missing = validate_material_derivation(inventory, annotation, prepared=set())
    assert {i.message for i in missing.issues if i.code == "unprepared_concept"} == symbols
    # A supplied relationship licenses only its declared surface, in its scope.
    unrelated = validate_material_derivation(inventory, "[bonjour](concept:dot)", prepared=symbols)
    assert any(i.code == "lexical_span_mismatch" for i in unrelated.issues)


def test_batch_predictions_preserve_corrections_and_do_not_approve_review(sample):
    workspace, address, _ = sample
    corrected = facts("Coffee.", Coffee={"pos": "NOUN"})
    save_facts(sample, corrected)
    before = snapshot(workspace.course_dir / "analysis/corrections.yaml")
    state = get_material_prediction_states("sample", "main", ["Coffee.", "Coffee?"])
    predictions = [PredictionInput(analysis=facts(row.text, provenance="prediction"), expected_revision=row.facts.revision)
                   for row in state.predictions]
    apply_material_predictions("sample", "main", predictions, state.content_hash)
    assert snapshot(workspace.course_dir / "analysis/corrections.yaml") == before
    assert material_context(workspace, address).facts.source == "correction"
    assert inspect(sample).review_status != "clean"
    pred_lines = [line for line in (workspace.course_dir / "analysis/predictions.jsonl").read_text().splitlines() if line.strip()]
    assert len(pred_lines) == 2
    with pytest.raises(OperationError, match="Prediction revision conflict"):
        apply_material_predictions("sample", "main", predictions, state.content_hash)


def test_explicit_correction_reset_checks_revisions_and_preserves_predictions(sample):
    workspace, address, _ = sample
    raw = facts("Coffee.", "spacy:example", Coffee={"pos": "VERB"})
    save_facts(sample, raw, prediction=True)
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN"}))
    choose(sample, review=True)
    state = get_material_analysis_state("sample", "main", address)
    predictions = snapshot(workspace.course_dir / "analysis/predictions.jsonl")
    operation = SaveMaterialAnalysisOp(address, None, state.content_hash, state.facts.revision,
                                     reason="Sentence is being rewritten")
    assert SaveMaterialAnalysisOp.from_args(operation.to_args()) == operation
    with pytest.raises(OperationError, match="Course revision conflict"):
        apply_material_analysis("sample", "main", address, None, "stale", state.facts.revision)
    with pytest.raises(OperationError, match="Analysis revision conflict"):
        apply_material_analysis("sample", "main", address, None, state.content_hash, "stale")
    with pytest.raises(OperationError, match="Prediction refresh requires analysis"):
        apply_material_analysis("sample", "main", address, None, state.content_hash,
                                state.facts.revision, prediction=True)
    assert material_context(workspace, address).facts.source == "correction"
    reset = apply_material_analysis("sample", "main", address, None, state.content_hash,
                                    state.facts.revision, reason="Sentence is being rewritten")
    assert reset.changed
    assert AnalysisStore(workspace.course_dir).correction(address) is None
    assert not AnalysisStore(workspace.course_dir).corrections_path.exists()
    assert snapshot(workspace.course_dir / "analysis/predictions.jsonl") == predictions
    assert material_context(workspace, address).facts.source == "prediction"
    assert inspect(sample).review_status != "clean"


def test_workspace_inspection_identifies_the_serving_checkout(sample):
    workspace, _, _ = sample
    response = get_workspace_context()
    assert response["courses_root"] == str(workspace.course_dir.parent)
    assert Path(response["server_source_root"]) / "openl2/mcp/course_design.py" == Path(__file__).resolve().parents[1] / "src/openl2/mcp/course_design.py"


def test_prepared_media_insertion_is_explicit_and_preserves_the_existing_lessons(sample):
    workspace, _, _ = sample
    before = task_document_payload(workspace.focus_view.repository().load_task_file_document("sample.coffee"))
    media = {"type": "listening", "name": "order", "title": "Coffee", "speakers": [
        {"id": "server", "name": "Server", "voice_gender": "female"}],
        "cues": [{"id": "C1", "speaker": "server", "text": "Coffee.", "annotated_text": "[Coffee](concept:coffee)."}]}
    index = len(before["lessons"])
    assert ReplaceMediaLessonOp("sample.coffee", index, media).validate(workspace)
    operation = ReplaceMediaLessonOp("sample.coffee", index, media, insert=True)
    assert ReplaceMediaLessonOp.from_args(operation.to_args()) == operation
    workspace.apply(operation)
    after = task_document_payload(workspace.focus_view.repository().load_task_file_document("sample.coffee"))
    assert after["lessons"][:index] == before["lessons"]
    assert after["lessons"][index]["cues"][0]["id"] == "C1"
    assert ReplaceMediaLessonOp("sample.coffee", 0, {"type": "core"}, insert=True).validate(workspace)


def test_fact_repair_is_available_during_a_schedule_cycle_without_bypassing_matching(sample, monkeypatch):
    workspace, address, _ = sample

    def cycle(*args, **kwargs):
        raise LessonScheduleError([("earlier", "later")])

    monkeypatch.setattr(context_module, "compile_task_teaching_plans", cycle)
    state = get_material_analysis_state("sample", "main", address)
    before = _level_authoring_content_hash(workspace)
    saved = apply_material_analysis("sample", "main", address, facts("Coffee.", Coffee={"pos": "NOUN"}), state.content_hash, state.facts.revision)
    assert saved.changed
    assert _level_authoring_content_hash(workspace) != before
    assert course_authoring_content_hash(workspace.course_dir) == state.content_hash
    assert get_material_analysis_state("sample", "main", address).facts.source == "correction"
    with pytest.raises(LessonScheduleError):
        get_material_annotation_candidates("sample", "main", "Coffee.", address=address, analyzer="exact")


def test_batch_prediction_conflict_prevents_all_writes(sample):
    workspace, _, _ = sample
    state = get_material_prediction_states("sample", "main", ["Coffee.", "Coffee?"])
    predictions = [PredictionInput(analysis=facts(row.text), expected_revision=row.facts.revision)
                   for row in state.predictions]
    predictions[-1].expected_revision = "stale"
    with pytest.raises(OperationError, match="Prediction revision conflict"):
        apply_material_predictions("sample", "main", predictions, state.content_hash)
    assert not (workspace.course_dir / "analysis/predictions.jsonl").exists()


def test_cross_level_provider_reference_is_checked_for_preparation_without_crashing():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en", "concept_sets": [
            {"name": "Fruit", "level": "a2", "kind": "lexical", "concepts": [
                {"id": "pear", "text": "pear", "sense": "a fruit"},
            ]},
            {"name": "Item", "level": "a1", "concepts": ["concept:pear"]},
            {"name": "Requests", "level": "a1", "kind": "skill", "skill": {"type": "construction", "name": "Requests"}, "concepts": [
                {"id": "request", "text": "<Item>, please", "sense": "request an item"},
            ]},
        ],
    }).compile()
    graph = ProviderGraph(inventory, "a1")
    result = propose_material_annotations(inventory, "Pear, please.", level="a1", prepared={graph.resolve_ref("request")})
    assert result.state == "unresolved"
    assert any(issue.code == "unprepared_concept" for candidate in result.candidates for issue in candidate.issues)


def test_cue_correction_and_turn_selection_use_the_same_validation_and_audit_boundary(sample):
    workspace, exercise_address, _ = sample
    original = task_document_payload(workspace.focus_view.repository().load_task_file_document("sample.coffee"))["lessons"]
    original[0]["exercises"][0]["annotated_text"] = "[Coffee](concept:coffee)."
    workspace.apply(ReplaceTaskLessonsOp("sample.coffee", (*original,
        {"type": "listening", "name": "order", "title": "Coffee", "speakers": [
            {"id": "server", "name": "Server", "voice_gender": "female"}],
         "cues": [{"id": "C1", "speaker": "server", "text": "Coffee.", "annotated_text": "[Coffee](concept:coffee)."}]},
        {"type": "perform", "scenario": {"title": "Choose coffee", "setting": "Identify the offered drink.", "turns": [
            {"role": "server", "text": "Coffee?", "annotated_text": "[Coffee](concept:coffee)?"},
            {"role": "learner", "expect": "Coffee.", "expect_annotated_text": "[Coffee](concept:coffee)."},
        ]}},
    )))
    cue = MaterialAddress(level="main", task_id="sample.coffee", lesson_type="listening", lesson_name="order", cue_id="C1")
    before = prepare_audit_check(workspace, task_check_id("main", "sample.coffee"))
    submit_audit_result(workspace, AuditCheckResult(check_id=before.check_id, expected_revision=before.revision))
    response = get_material_annotation_candidates("sample", "main", "Coffee.", address=cue, analyzer="exact")
    assert response.exercise is None
    assert response.material_address == cue
    apply_material_analysis("sample", "main", cue, facts("Coffee.", Coffee={"pos": "NOUN"}),
        response.content_hash, response.facts.revision, reason="Correct the cue's noun analysis")
    after = prepare_audit_check(workspace, before.check_id)
    assert after.status == "stale"
    assert any(row["facts_status"] == "available" for row in after.content.context["annotation_reviews"].values())
    turn = MaterialAddress(level="main", task_id="sample.coffee", lesson_type="perform", turn_index=1, field="expect_annotated_text")
    response = get_material_annotation_candidates("sample", "main", "Coffee.", address=turn, analyzer="exact")
    saved = apply_choose_addressed_material_annotation("sample", "main", turn, response.content_hash,
        response.facts.revision, automatic=True)
    assert saved.review_status != "clean"
    record = AnalysisStore(workspace.course_dir).selection(turn)
    assert record.method == "automatic"
    assert material_context(workspace, turn).exercise["expect_annotated_text"].startswith("[Coffee]")
    assert "annotated_text" not in material_context(workspace, turn).exercise
    assert AnalysisStore(workspace.course_dir).resolve("en", "Coffee.", cue).source == "correction"
    assert material_context(workspace, exercise_address).facts.source == "unavailable"


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    monkeypatch.setenv("OPENL2_STANZA_MODELS", "{}")
    monkeypatch.setenv("OPENL2_UDPIPE_MODELS", "{}")
    monkeypatch.delenv("OPENL2_SPACY_PYTHON", raising=False)
    create_course("sample", "Sample", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "sample")
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Drinks",
                    "kind": "lexical",
                    "concepts": [
                        {
                            "id": "coffee",
                            "text": "coffee",
                            "pos": "noun",
                            "sense": "a drink",
                        },
                    ],
                }
            ],
        }
    )
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    ref = ProviderGraph(source.compile()).resolve_ref("coffee")
    workspace.apply(
        CreateTaskOp(
            "sample.coffee",
            "Identify coffee",
            lessons=(
                {
                    "type": "core",
                    "title": "Coffee",
                    "concepts": [ref],
                    "exercises": [
                        {
                            "id": "EX",
                            "type": "presentation",
                            "presentation_concepts": [ref],
                            "text": "Coffee.",
                        }
                    ],
                },
            ),
        )
    )
    address = MaterialAddress(
        level="main", task_id="sample.coffee", lesson_type="core", exercise_id="EX"
    )
    return workspace, address, source


def test_changing_courses_releases_inactive_predictions_and_corrections(sample, tmp_path):
    _, address, _ = sample
    stores = [AnalysisStore(tmp_path / str(index)) for index in range(6)]
    predicted = facts("Coffee.", Coffee={"pos": "NOUN"})
    corrected = facts("Coffee.", Coffee={"pos": "VERB"})
    for store in stores:
        store.save_prediction("en", predicted)
        store.save_correction(CorrectionRecord(language="en", address=address, analysis=corrected, reason="test"))
    first, last = stores[0], stores[-1]
    assert first.predictions_path.resolve() not in store_module._PREDICTIONS_CACHE
    assert first.corrections_path.resolve() not in store_module._YAML_RECORDS_CACHE
    assert last.predictions_path.resolve() in store_module._PREDICTIONS_CACHE
    assert last.corrections_path.resolve() in store_module._YAML_RECORDS_CACHE
    assert first.resolve("en", "Coffee.").analysis == predicted
    assert first.resolve("en", "Coffee.", address).analysis == corrected


def test_scratch_discards_temporary_records_and_replacement_with_same_timestamp_is_visible(sample):
    workspace, address, _ = sample
    store = AnalysisStore(workspace.course_dir)
    store.save_prediction("en", facts("Coffee.", Coffee={"pos": "NOUN"}))
    before = store.resolve("en", "Coffee.", address)
    with workspace.scratch() as scratch:
        copy = AnalysisStore(scratch.course_dir)
        assert copy.resolve("en", "Coffee.", address) == before
        copy.save_correction(CorrectionRecord(
            language="en", address=address, analysis=facts("Coffee."), reason="test",
        ))
        prediction_path = copy.predictions_path.resolve()
        correction_path = copy.corrections_path.resolve()
        assert prediction_path in store_module._PREDICTIONS_CACHE
        assert correction_path in store_module._YAML_RECORDS_CACHE
    assert prediction_path not in store_module._PREDICTIONS_CACHE
    assert correction_path not in store_module._YAML_RECORDS_CACHE
    assert store.resolve("en", "Coffee.", address) == before

    path = store.predictions_path
    previous = path.stat()
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(path.read_bytes().replace(b"NOUN", b"VERB"))
    os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_size == previous.st_size
    assert store.resolve("en", "Coffee.", address).revision != before.revision


def inspect(sample, **kwargs):
    workspace, address, _ = sample
    return get_material_annotation_candidates(
        "sample",
        workspace.focus,
        material_context(workspace, address).text,
        address=address,
        **kwargs,
    )


def choose(sample, response=None, **kwargs):
    response = response or inspect(sample)
    workspace, address, _ = sample
    candidate = response.proposals.candidates[0]
    return apply_choose_material_annotation(
        "sample",
        workspace.focus,
        address.task_id,
        address.lesson_type,
        address.exercise_id,
        candidate.annotated_text,
        response.content_hash,
        expected_analysis_revision=response.facts.revision,
        **kwargs,
    )


def save_facts(sample, analysis, **kwargs):
    workspace, address, _ = sample
    return apply_material_analysis(
        "sample",
        workspace.focus,
        address,
        analysis,
        course_authoring_content_hash(workspace.course_dir),
        material_context(workspace, address).facts.revision,
        **kwargs,
    )


def snapshot(root):
    if root.is_file():
        return {root.name: root.read_bytes()}
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_selection_does_not_approve_and_explicit_review_is_tracked(sample):
    workspace, address, _ = sample
    response = inspect(sample)
    chosen = choose(
        sample, response, candidate_id=response.proposals.candidates[0].candidate_id
    )
    assert chosen.review_status == "not_checked"
    assert inspect(sample).selected.method == "candidate"
    approved = choose(sample, review=True)
    assert approved.review_status == "clean"
    assert (workspace.course_dir / "audits/results.jsonl").is_file()
    assert not (workspace.course_dir / "audits/.cache/checks.yaml").exists()
    assert inspect(sample).review_status == "clean"
    assert material_context(workspace, address).exercise.get("analysis") is None


def test_automatic_single_match_still_requires_audit(sample):
    assert choose(sample, automatic=True).review_status == "not_checked"
    assert inspect(sample).selected.method == "automatic"


def test_correction_survives_prediction_refresh_and_analysis_cas_rejects_stale_client(
    sample,
):
    workspace, address, _ = sample
    raw = facts("Coffee.", "spacy:en_core_web_sm:3.8.0", Coffee={"pos": "VERB"})
    save_facts(sample, raw, prediction=True)
    stale = inspect(sample)
    corrected = facts(
        "Coffee.", "author-reviewed", Coffee={"pos": "NOUN", "lemma": "coffee"}
    )
    save_facts(sample, corrected, reason="Coffee is a noun here")
    with pytest.raises(OperationError, match="Analysis revision conflict"):
        choose(sample, stale)
    before = snapshot(workspace.course_dir / "analysis/corrections.yaml")
    save_facts(sample, raw, prediction=True)
    assert snapshot(workspace.course_dir / "analysis/corrections.yaml") == before
    assert material_context(workspace, address).facts.analysis == corrected
    # A provenance label is not an approval.
    assert inspect(sample).review_status == "not_checked"


def test_reviews_stale_on_effective_facts_but_not_identical_refresh(sample):
    workspace, address, _ = sample
    raw = facts("Coffee.", "spacy:model:1", Coffee={"pos": "NOUN"})
    save_facts(sample, raw, prediction=True)
    choose(sample, review=True)
    check_id = task_check_id(address.level, address.task_id)
    reviewed = prepare_audit_check(workspace, check_id)
    before = snapshot(workspace.course_dir)
    save_facts(sample, raw, prediction=True)
    assert snapshot(workspace.course_dir) == before
    assert prepare_audit_check(workspace, check_id).revision == reviewed.revision
    changed = facts(
        "Coffee.", "author", Coffee={"pos": "NOUN", "morphology": {"Number": "Sing"}}
    )
    save_facts(sample, changed, reason="Supply number")
    assert prepare_audit_check(workspace, check_id).status == "stale"
    with pytest.raises(ValueError, match="stale"):
        submit_audit_result(
            workspace,
            AuditCheckResult(check_id=check_id, expected_revision=reviewed.revision),
        )


def test_changed_text_makes_correction_stale_without_erasing_it(sample):
    workspace, address, _ = sample
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN"}))
    choose(sample, review=True)
    stored = snapshot(workspace.course_dir / "analysis/corrections.yaml")
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    exercise = payload["lessons"][0]["exercises"][0]
    exercise["text"] = "Coffee!"
    exercise["annotated_text"] = exercise["annotated_text"].replace(".", "!")
    workspace.apply(ReplaceTaskLessonsOp(address.task_id, tuple(payload["lessons"])))
    response = inspect(sample)
    assert response.facts.source == "stale" and response.review_status == "stale"
    assert response.proposals.valid_candidate_count == 0
    assert not response.proposals.automatic_candidate_id
    assert snapshot(workspace.course_dir / "analysis/corrections.yaml") == stored
    with pytest.raises(OperationError, match="Stale fact correction"):
        choose(sample, response)
    check = prepare_audit_check(
        workspace,
        task_check_id(address.level, address.task_id),
    )
    with pytest.raises(ValueError, match="stale fact"):
        submit_audit_result(
            workspace,
            AuditCheckResult(check_id=check.check_id, expected_revision=check.revision),
        )


def test_clean_clone_is_offline_equivalent_and_validation_is_read_only(
    sample, tmp_path, monkeypatch
):
    workspace, address, _ = sample
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN"}))
    choose(sample, review=True)
    before = snapshot(workspace.course_dir)
    original_issues = [(i.rule, i.message) for i in workspace.issues()]
    response = inspect(sample)
    assert snapshot(workspace.course_dir) == before
    copied = tmp_path / "clone"
    shutil.copytree(
        workspace.course_dir, copied, ignore=shutil.ignore_patterns(".cache", ".git")
    )
    clone = CourseWorkspace(copied)
    monkeypatch.setenv("OPENL2_SPACY_PYTHON", "/must-not-run")
    assert [(i.rule, i.message) for i in clone.issues()] == original_issues
    assert material_context(clone, address).facts == response.facts
    check_id = task_check_id(address.level, address.task_id)
    assert prepare_audit_check(clone, check_id).status == "clean"
    assert snapshot(workspace.course_dir) == before


def test_missing_prediction_is_explicit_and_invalidates_old_approval(sample):
    workspace, _, _ = sample
    save_facts(
        sample,
        facts("Coffee.", "spacy:model:1", Coffee={"pos": "NOUN"}),
        prediction=True,
    )
    choose(sample, review=True)
    AnalysisStore(workspace.course_dir).delete_prediction("en", "Coffee.")
    response = inspect(sample, analyzer="exact")
    assert response.facts.source == "unavailable" and response.review_status == "stale"
    assert response.facts.diagnostics


def test_override_outside_candidates_is_allowed_but_not_wrong_lemma(sample):
    workspace, address, _ = sample
    response = inspect(sample)
    # Friendly authoring ID rather than the canonical reference returned by matching.
    annotation = "[Coffee](concept:coffee)."
    assert annotation not in [c.annotated_text for c in response.proposals.candidates]
    apply_choose_material_annotation(
        "sample",
        "main",
        address.task_id,
        "core",
        "EX",
        annotation,
        response.content_hash,
        expected_analysis_revision=response.facts.revision,
    )
    assert inspect(sample).selected.method == "override"
    with pytest.raises(OperationError, match="unknown_concept"):
        apply_choose_material_annotation(
            "sample",
            "main",
            address.task_id,
            "core",
            "EX",
            "[Coffee](concept:missing).",
            course_authoring_content_hash(workspace.course_dir),
            expected_analysis_revision=material_context(
                workspace, address
            ).facts.revision,
        )


def test_migration_is_lossless_deduplicated_and_does_not_approve(sample):
    workspace, address, _ = sample
    prediction = facts("Coffee.", "spacy:model:1", Coffee={"pos": "NOUN"})
    correction = facts(
        "Coffee.", "author-reviewed", Coffee={"pos": "NOUN", "lemma": "coffee"}
    )
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    first = payload["lessons"][0]["exercises"][0]
    first.update(
        analysis=prediction.model_dump(), annotated_text="[Coffee](concept:coffee)."
    )
    payload["lessons"][0]["exercises"].extend(
        [
            {**first, "id": "EX2"},
            {**first, "id": "EX3", "analysis": correction.model_dump()},
        ]
    )
    # Simulate a pre-refactor file, rather than authoring new inline facts.
    write_yaml_atomic(
        workspace.focus_view.repository().task_file_path(address.task_id), payload
    )
    workspace.apply(
        MigrateMaterialAnalysisOp(course_authoring_content_hash(workspace.course_dir))
    )
    store = AnalysisStore(workspace.course_dir)
    assert len([line for line in store.predictions_path.read_text().splitlines() if line.strip()]) == 1
    assert len(store._load_predictions()) == 1
    import yaml
    assert len(yaml.safe_load(store.corrections_path.read_text())) == 1
    for exercise in (
        workspace.focus_view.repository()
        .load_task_file_document(address.task_id)
        .exercises
    ):
        assert exercise.analysis is None
        target = address.model_copy(update={"exercise_id": exercise.id})
        assert store.resolve("en", "Coffee.", target).analysis == (
            correction if exercise.id == "EX3" else prediction
        )
        assert store.selection(target).method == "legacy"
    assert inspect(sample).review_status == "not_checked"
    before = snapshot(workspace.course_dir)
    assert not workspace.apply(
        MigrateMaterialAnalysisOp(course_authoring_content_hash(workspace.course_dir))
    )
    assert snapshot(workspace.course_dir) == before


def test_rejected_sense_remains_visible_and_metadata_alone_does_not_reject(
    sample,
):
    workspace, _, source = sample
    source.concept_sets[0].concepts.append(
        source.concept_sets[0]
        .concepts[0]
        .model_copy(
            update={
                "id": "coffee-plant",
                "sense": "the coffee plant",
                "pos": None,
            }
        )
    )
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    response = inspect(sample, limit=1)
    assert response.candidate_count == 2 and response.next_offset == 1
    assert response.proposals.state == "unique"
    assert response.proposals.valid_candidate_count == 1
    assert response.proposals.rejected_candidate_count == 1
    assert response.proposals.automatic_candidate_id
    assert (
        len(
            {
                inspect(sample, offset=i, limit=1).proposals.candidates[0].candidate_id
                for i in range(2)
            }
        )
        == 2
    )
    all_candidates = inspect(sample).proposals.candidates
    assert any(
        i.code == "unprepared_concept"
        for candidate in all_candidates
        for i in candidate.issues
    )
    # Without lesson constraints, missing POS alone leaves both senses viable.
    unscoped = get_material_annotation_candidates("sample", "main", "Coffee.")
    assert unscoped.proposals.state == "ambiguous"
    assert unscoped.proposals.valid_candidate_count == 2
    assert not unscoped.proposals.automatic_candidate_id
    apply_choose_material_annotation(
        "sample",
        "main",
        sample[1].task_id,
        "core",
        "EX",
        None,
        response.content_hash,
        expected_analysis_revision=response.facts.revision,
        automatic=True,
    )
    assert inspect(sample).selected.method == "automatic"
    assert inspect(sample).review_status == "not_checked"


def test_lower_scoring_request_retained_for_lesson_context():
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Nouns",
                    "kind": "lexical",
                    "concepts": [{"id": "coffee", "text": "coffee", "sense": "drink"}],
                },
                {
                    "name": "Articles",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": "article", "text": "a <Nouns>"}],
                },
                {"name": "Items", "concepts": ["concept:article"]},
                {
                    "name": "Please",
                    "kind": "communicative_expression",
                    "concepts": [{"id": "please", "text": "please", "sense": "polite"}],
                },
                {
                    "name": "Polite",
                    "kind": "skill",
                    "skill": {"type": "construction"},
                    "concepts": [{"id": "polite", "text": "<Items>, please"}],
                },
                {
                    "name": "Verbs",
                    "kind": "lexical",
                    "concepts": [{"id": "have", "text": "have", "sense": "receive"}],
                },
                {
                    "name": "Short",
                    "kind": "skill",
                    "skill": {"type": "syntax"},
                    "concepts": [{"id": "short", "text": "Can I <Verbs>"}],
                },
                {
                    "name": "Requests",
                    "kind": "skill",
                    "skill": {"type": "construction", "name": "Requests"},
                    "concepts": [
                        {
                            "id": "request",
                            "text": "Can I have <Items>",
                            "sense": "request",
                        }
                    ],
                },
            ],
        }
    )
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    proposals = match_template(
        inventory,
        "Can I have a coffee, please?",
        prepared={
            graph.resolve_ref(x) for x in ("request", "article", "coffee", "please")
        },
        required={graph.resolve_ref("request")},
    )
    valid = [c for c in proposals.candidates if not c.issues]
    assert valid and graph.resolve_ref("request") in valid[0].concept_refs
    assert valid[0].score < proposals.candidates[0].score
    assert proposals.state == "unique"
    assert proposals.valid_candidate_count == 1
    assert proposals.automatic_candidate_id == valid[0].candidate_id
    assert proposals.rejected_candidate_count > 0
    assert proposals.candidates[0].issues  # The highest score is not a closure verdict.


def test_search_limit_never_certifies_uniqueness():
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "sample",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Words",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "a", "text": "a", "sense": "first"},
                        {"id": "b", "text": "a", "sense": "second"},
                    ],
                }
            ],
        }
    )
    result = match_template(source.compile(), " ".join(["a"] * 9))
    assert (
        result.search_truncated and len(result.candidates) == result.search_limit == 300
    )
    assert result.state == "ambiguous" and result.diagnostics


def test_effective_facts_version_holistic_task_walkthrough(sample):
    workspace, address, _ = sample
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN"}))
    choose(sample)
    check_id = task_check_id(address.level, address.task_id)
    prepared = prepare_audit_check(workspace, check_id)
    submit_audit_result(
        workspace,
        AuditCheckResult(check_id=check_id, expected_revision=prepared.revision),
    )
    save_facts(
        sample,
        facts("Coffee.", Coffee={"pos": "NOUN", "lemma": "coffee"}),
        reason="Supply lemma",
    )
    assert prepare_audit_check(workspace, check_id).status == "stale"


def test_review_depends_on_used_metadata_not_unrelated_inventory(sample):
    workspace, address, source = sample
    choose(sample, review=True)
    check_id = task_check_id(address.level, address.task_id)
    source.concept_sets[0].concepts.append(
        source.concept_sets[0]
        .concepts[0]
        .model_copy(
            update={
                "id": "water",
                "text": "water",
                "sense": "a drink of water",
            }
        )
    )
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    assert prepare_audit_check(workspace, check_id).status == "clean"
    source.concept_sets.append(
        type(source.concept_sets[0]).model_validate(
            {
                "name": "Preparatory",
                "kind": "lexical",
                "concepts": [
                    {
                        "id": "tea",
                        "text": "tea",
                        "sense": "a drink of tea",
                        "pos": "noun",
                    },
                ],
            }
        )
    )
    source.concept_sets[0].prerequisites = ["Preparatory"]
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    assert prepare_audit_check(workspace, check_id).status == "stale"


def test_candidate_can_be_selected_by_id_without_resubmitting_markup(sample):
    _, address, _ = sample
    response = inspect(sample)
    candidate = response.proposals.candidates[0]
    saved = apply_choose_material_annotation(
        "sample",
        "main",
        address.task_id,
        "core",
        "EX",
        None,
        response.content_hash,
        candidate_id=candidate.candidate_id,
        expected_analysis_revision=response.facts.revision,
    )
    assert saved.review_status == "not_checked"
    current = inspect(sample)
    assert current.authored_annotation == candidate.annotated_text
    assert current.selection_receipt_current


def test_new_inline_facts_rejected_and_legacy_inline_beats_shared_prediction(sample):
    workspace, address, _ = sample
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    manual = facts("Coffee.", "author-reviewed", Coffee={"pos": "NOUN"})
    payload["lessons"][0]["exercises"][0]["analysis"] = manual.model_dump()
    with pytest.raises(ValueError, match="inline analysis is legacy"):
        workspace.apply(
            ReplaceTaskLessonsOp(address.task_id, tuple(payload["lessons"]))
        )
    write_yaml_atomic(
        workspace.focus_view.repository().task_file_path(address.task_id), payload
    )
    save_facts(
        sample,
        facts("Coffee.", "spacy:model:1", Coffee={"pos": "VERB"}),
        prediction=True,
    )
    assert material_context(workspace, address).facts.source == "legacy"
    assert material_context(workspace, address).facts.analysis == manual


@pytest.mark.parametrize(
    "task_id,exercise_id,text,valid_count",
    [
        ("construction-pilot.ask-about-nationality", "A1G-NAT-P1", "I am French.", 1),
        (
            "construction-pilot.order-food-or-drink",
            "ORDER-EX001",
            "Can I have a coffee, please?",
            2,
        ),
    ],
)
def test_pilot_selection_uses_save_policy_and_remains_unreviewed(
    tmp_path, monkeypatch, task_id, exercise_id, text, valid_count
):
    source = Path(__file__).resolve().parents[1] / "tests/fixtures/courses/construction-pilot"
    shutil.copytree(
        source, tmp_path / "construction-pilot", ignore=shutil.ignore_patterns(".cache")
    )
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    address = MaterialAddress(
        level="a1", task_id=task_id, lesson_type="core", exercise_id=exercise_id
    )
    response = get_material_annotation_candidates(
        "construction-pilot", "a1", text, address=address, analyzer="exact"
    )
    assert response.candidate_count > 1
    assert response.proposals.state == ("unique" if valid_count == 1 else "ambiguous")
    assert response.proposals.valid_candidate_count == valid_count
    assert response.proposals.rejected_candidate_count == response.candidate_count - valid_count
    candidate_id = response.proposals.automatic_candidate_id
    if valid_count > 1:
        # The experimental root diagnostic is stricter than today's save policy:
        # the connected polite request and the split request + please both pass
        # save validation. Neither ranking nor an authored annotation selects it.
        with pytest.raises(OperationError, match="single nontruncated valid match"):
            apply_choose_material_annotation(
                "construction-pilot", "a1", task_id, "core", exercise_id, None,
                response.content_hash, expected_analysis_revision=response.facts.revision, automatic=True,
            )
        candidate_id = next(candidate.candidate_id for candidate in response.proposals.candidates if not candidate.issues)
    saved = apply_choose_material_annotation(
        "construction-pilot",
        "a1",
        task_id,
        "core",
        exercise_id,
        None,
        response.content_hash,
        expected_analysis_revision=response.facts.revision,
        automatic=valid_count == 1,
        candidate_id=candidate_id if valid_count > 1 else None,
    )
    assert saved.review_status == "not_checked"
    after = get_material_annotation_candidates(
        "construction-pilot", "a1", text, address=address, analyzer="exact"
    )
    assert after.selected.method == ("automatic" if valid_count == 1 else "candidate")
    assert after.selected.candidate_id == candidate_id
    assert after.selection_receipt_current
    assert any(
        candidate.issues for candidate in after.proposals.candidates
    )  # Rejections remain inspectable.


def test_all_rejected_candidates_are_unresolved_and_cannot_be_saved_automatically(
    sample,
):
    workspace, address, _ = sample
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    payload["lessons"][0]["exercises"] = [
        {"id": "EX", "type": "utterance", "text": "Coffee."}
    ]
    # An unowned word has no generated introduction; owned lexical targets do.
    payload["lessons"][0]["concepts"] = []
    workspace.apply(ReplaceTaskLessonsOp(address.task_id, tuple(payload["lessons"])))
    response = inspect(sample)
    assert response.candidate_count == 1
    assert response.proposals.state == "unresolved"
    assert (
        response.proposals.valid_candidate_count == 0
        and response.proposals.rejected_candidate_count == 1
    )
    assert response.proposals.candidates[0].issues[0].code == "unprepared_concept"
    with pytest.raises(OperationError, match="single nontruncated valid match"):
        apply_choose_material_annotation(
            "sample",
            "main",
            address.task_id,
            "core",
            "EX",
            None,
            response.content_hash,
            expected_analysis_revision=response.facts.revision,
            automatic=True,
        )


def test_truncated_search_with_one_valid_candidate_still_requires_selection(
    sample, monkeypatch
):
    original = Resolver.resolve

    def truncated(self, text, **kwargs):
        result = original(self, text, **kwargs)
        result["diagnostics"]["truncated"] = True
        return result

    monkeypatch.setattr(Resolver, "resolve", truncated)
    _, address, _ = sample
    response = inspect(sample)
    assert (
        response.proposals.valid_candidate_count == 1
        and response.proposals.search_truncated
    )
    assert (
        response.proposals.state == "ambiguous"
        and response.proposals.automatic_candidate_id is None
    )
    with pytest.raises(OperationError, match="single nontruncated valid match"):
        apply_choose_material_annotation(
            "sample",
            "main",
            address.task_id,
            "core",
            "EX",
            None,
            response.content_hash,
            expected_analysis_revision=response.facts.revision,
            automatic=True,
        )


def test_two_prepared_senses_still_require_explicit_choice(sample):
    workspace, address, source = sample
    source.concept_sets[0].concepts.append(
        source.concept_sets[0]
        .concepts[0]
        .model_copy(
            update={
                "id": "coffee-plant",
                "sense": "the coffee plant",
                "pos": None,
            }
        )
    )
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    plant = ProviderGraph(source.compile()).resolve_ref("coffee-plant")
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    lesson = payload["lessons"][0]
    lesson["concepts"].append(plant)
    lesson["exercises"].extend(
        [
            {
                "id": "PLANT",
                "type": "presentation",
                "presentation_concepts": [plant],
                "text": "Coffee.",
            },
            {"id": "BOTH", "type": "utterance", "text": "Coffee."},
        ]
    )
    workspace.apply(ReplaceTaskLessonsOp(address.task_id, tuple(payload["lessons"])))
    both = (workspace, address.model_copy(update={"exercise_id": "BOTH"}), source)
    response = inspect(both)
    assert (
        response.proposals.valid_candidate_count == 2
        and response.proposals.rejected_candidate_count == 0
    )
    assert (
        response.proposals.state == "ambiguous"
        and not response.proposals.automatic_candidate_id
    )
    with pytest.raises(OperationError, match="single nontruncated valid match"):
        apply_choose_material_annotation(
            "sample",
            "main",
            address.task_id,
            "core",
            "BOTH",
            None,
            response.content_hash,
            expected_analysis_revision=response.facts.revision,
            automatic=True,
        )
    selected = response.proposals.candidates[0]
    saved = apply_choose_material_annotation(
        "sample",
        "main",
        address.task_id,
        "core",
        "BOTH",
        None,
        response.content_hash,
        candidate_id=selected.candidate_id,
        expected_analysis_revision=response.facts.revision,
    )
    assert (
        saved.review_status == "not_checked"
        and inspect(both).selected.method == "candidate"
    )


def test_authoring_autofill_uses_sole_valid_candidate_below_rejected_literal(sample):
    workspace, address, source = sample
    source.concept_sets.extend(
        [
            type(source.concept_sets[0]).model_validate(
                {
                    "name": "Politeness",
                    "kind": "communicative_expression",
                    "concepts": [
                        {"id": "please", "text": "please", "sense": "polite request"},
                    ],
                }
            ),
            type(source.concept_sets[0]).model_validate(
                {
                    "name": "Broken expression",
                    "kind": "communicative_expression",
                    "concepts": [
                        {
                            "id": "bad",
                            "text": "coffee.",
                            "sense": "order coffee",
                            "decomposition": "[coffee](concept:please).",
                        },
                    ],
                }
            ),
        ]
    )
    apply_replace_construction_inventory(
        "sample", "main", source, course_authoring_content_hash(workspace.course_dir)
    )
    proposal = get_material_annotation_candidates(
        "sample", "main", "Coffee.", analyzer="exact"
    )
    assert proposal.proposals.state == "unique"
    assert proposal.proposals.candidates[0].issues[0].code == "literal_surface_mismatch"
    valid = next(
        candidate for candidate in proposal.proposals.candidates if not candidate.issues
    )
    assert valid.score < proposal.proposals.candidates[0].score
    payload = task_document_payload(
        workspace.focus_view.repository().load_task_file_document(address.task_id)
    )
    updated, report = annotate_missing_task_material_fields(
        workspace.focus_view.context(), payload
    )
    assert report["filled_count"] == 1 and report["skipped_count"] == 0
    assert (
        updated["lessons"][0]["exercises"][0]["annotated_text"] == valid.annotated_text
    )


def test_annotation_review_evidence_survives_registered_mcp_response_contract(sample, mcp_server):
    _workspace, _address, _ = sample
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN"}))
    choose(sample)
    result = asyncio.run(mcp_server._tool_manager.call_tool("prepare_audit_checks", {
        "course": "sample", "level": "main", "scope": "task", "task_id": "sample.coffee",
        "only_needing_review": False,
    }, context=None, convert_result=True))
    assert not result.isError
    context = result.structuredContent["checks"][0]["content"]["context"]
    reviews = list(context["annotation_reviews"].values())
    assert reviews
    assert reviews[0]["facts_status"] == "available"
    assert reviews[0]["facts"][0]["pos"] == "NOUN"
    assert not reviews[0]["validation_issues"]
    assert reviews[0]["concepts"]


def test_audit_material_keeps_direct_provider_contract_without_expanding_all_alternatives(sample, mcp_server):
    workspace, _, source = sample
    from openl2.mcp.course_design import update_course_metadata
    update_course_metadata("sample", {"validation": {"closure": "open"}})
    choose(sample)
    source.concept_sets.extend(CourseConceptSetInput.model_validate(group) for group in [
        {"name": "Choice", "concept_sets": [{"name": "Drinks"}]},
        {"name": "Requests", "kind": "skill", "skill": {"type": "construction", "name": "Requests"}, "concepts": [
            {"id": "request", "text": "<Choice>, please", "sense": "politely request a drink"},
        ]},
    ])
    apply_replace_construction_inventory("sample", "main", source, course_authoring_content_hash(workspace.course_dir))
    workspace.apply(CreateTaskOp("sample.request", "Request a drink", lessons=({
        "type": "core", "title": "Request", "concepts": ["concept:request"], "exercises": [{
            "id": "REQUEST", "type": "presentation", "presentation_concepts": ["concept:request"],
            "text": "Coffee, please.", "annotated_text": "[[Coffee](concept:coffee), please](concept:request).",
        }],
    },)))
    result = asyncio.run(mcp_server._tool_manager.call_tool("prepare_audit_checks", {
        "course": "sample", "level": "main", "scope": "task", "task_id": "sample.request",
    }, context=None, convert_result=True))
    review = result.structuredContent["checks"][0]["content"]["context"]["annotation_reviews"]["REQUEST"]
    graph = ProviderGraph(source.compile())
    assert set(review["provider_sets"]) == {graph.group_key("Choice")}
    assert review["provider_sets"][graph.group_key("Choice")]["concept_sets"][0]["name"] == "Drinks"
    assert not review["validation_issues"]

    previous_revision = result.structuredContent["checks"][0]["revision"]
    source.concept_sets[0].description = "A revised inner provider contract"
    apply_replace_construction_inventory("sample", "main", source, course_authoring_content_hash(workspace.course_dir))
    after = asyncio.run(mcp_server._tool_manager.call_tool("prepare_audit_checks", {
        "course": "sample", "level": "main", "scope": "task", "task_id": "sample.request",
    }, context=None, convert_result=True))
    revised = after.structuredContent["checks"][0]["content"]["context"]["annotation_reviews"]["REQUEST"]
    assert revised["provider_sets"] == review["provider_sets"]
    assert revised["provider_revision"] != review["provider_revision"]
    assert after.structuredContent["checks"][0]["revision"] != previous_revision


def test_missing_facts_are_coverage_independent_of_validation_and_review(sample, mcp_server):
    workspace, address, _ = sample
    choose(sample, review=True)
    review = prepare_audit_check(workspace, task_check_id("main", address.task_id))
    assert review.status == "clean"
    validated = asyncio.run(mcp_server._tool_manager.call_tool("validate_task_material", {
        "course": "sample", "level": "main", "task_id": address.task_id,
    }, context=None, convert_result=True)).structuredContent
    # This deliberately minimal fixture has unrelated lesson-design findings.
    baseline_rules = {issue["rule"] for issue in validated["issues"]}
    assert baseline_rules == {"task-practice-missing", "task-presentation-explanation", "task-core-concept-dose"}
    assert validated["issue_count"] == 3 and validated["info_count"] == 0
    coverage = validated["linguistic_coverage"]
    assert coverage["unchecked_text_count"] == 1
    assert coverage["groups"] == [{"reason": "analysis_unavailable", "text_count": 1}]
    groups = list_validation_groups("sample", "main")
    assert all(group["rule"] != "task-derivation-unchecked" for group in groups["groups"])
    details = inspect_validation_group("sample", "main", coverage["detail_group_id"], subject=address.task_id)
    assert details["count"] == 1
    assert details["issues"][0]["details"]["address"]["exercise_id"] == "EX"
    assert details["issues"][0]["details"]["unchecked"]
    health = get_task_health("sample", "main", address.task_id)
    assert health["static_validation"]["linguistic_coverage"] == coverage
    assert health["material_validation"]["linguistic_coverage"] == coverage
    rendered = build_snapshot(workspace.course_dir)
    assert rendered.linguistic_coverage.unchecked_material_count == 1
    assert all(issue.rule != "task-derivation-unchecked" for issue in rendered.issues)
    row = next(row for material in rendered.materials for row in material.annotation_evidence)
    assert row.review_status == "clean" and row.unchecked
    # Facts improve coverage automatically; the semantic review still goes stale.
    save_facts(sample, facts("Coffee.", Coffee={"pos": "NOUN", "lemma": "coffee"}))
    after = validate_task_material("sample", "main", task_id=address.task_id)
    assert after["linguistic_coverage"]["unchecked_text_count"] == 0
    assert {issue["rule"] for issue in after["issues"]} == baseline_rules
    assert prepare_audit_check(workspace, review.check_id).status == "stale"



def test_registered_coverage_inspector_can_retrieve_every_field(sample, mcp_server, monkeypatch):
    _workspace, address, _ = sample
    issues = IssueSet.from_iterable([
        ValidationIssue(Severity.INFO, "task-derivation-unchecked", "task.yaml", f"Missing fact {index}",
            details={"task_id": address.task_id, "material_key": str(index), "address": {"exercise_id": f"E{index}"}}, level="main")
        for index in range(45)
    ])
    monkeypatch.setattr(CourseWorkspace, "issues", lambda self, **kwargs: issues)
    collected = []
    offset = 0
    while True:
        result = asyncio.run(mcp_server._tool_manager.call_tool("inspect_validation_group", {
            "course": "sample", "level": "main", "group_id": "validation|INFO|task-derivation-unchecked|task",
            "subject": address.task_id, "offset": offset, "limit": 20,
        }, context=None, convert_result=True)).structuredContent
        assert result["count"] == 45 and result["offset"] == offset
        assert result["returned"] == len(result["issues"])
        collected.extend(issue["details"]["material_key"] for issue in result["issues"])
        if not result["has_more"]:
            assert result["next_offset"] is None
            break
        assert result["next_offset"] > offset
        offset = result["next_offset"]
    assert len(collected) == len(set(collected)) == 45
    empty = inspect_validation_group("sample", "main", result["group_id"], subject=address.task_id, offset=100)
    assert empty["returned"] == 0 and not empty["has_more"] and empty["next_offset"] is None
    negative = inspect_validation_group("sample", "main", result["group_id"], subject=address.task_id, offset=-1)
    assert negative["offset"] == 0
