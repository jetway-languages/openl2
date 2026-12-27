"""OpenL2 course-design MCP server."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from time import monotonic
from typing import Annotated, Any, Callable, Literal, TypeVar, cast, get_origin, get_type_hints
from urllib.parse import unquote

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, RootModel, TypeAdapter, ValidationError, field_validator, model_validator

from openl2.courses import audit_changes, audit_checks, task_refactors
from openl2.courses.analysis_store import TextLocation, address_for_material
from openl2.courses.derivation_validation import material_fields
from openl2.courses.annotation_syntax import parse_annotated_text, render_nodes, skill_identity_for_ref
from openl2.courses.check_findings import describe_finding
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.context import LevelContext, SkillRecord, resolve_level_context
from openl2.courses.course_project import (
    CourseMetadata,
    course_root_for_id,
    default_courses_root,
    explicit_tracks,
    find_course_root,
    level_asset_names,
    load_course_metadata,
    validate_course_id,
    write_course_metadata,
)
from openl2.courses.course_rulebook import load_course_rulebook
from openl2.courses.design_search import (
    candidate_tasks_for_skill as _candidate_tasks_for_skill,
)
from openl2.courses.design_search import (
    concept_match_priority,
    tokenize,
)
from openl2.courses.design_search import (
    find_dependents as _find_dependents,
)
from openl2.courses.exports.compiler import compile_task_teaching_plans
from openl2.courses.guidelines import (
    get_authoring_guidelines as load_authoring_guidelines,
)
from openl2.courses.guidelines import (
    list_guideline_topics as load_guideline_topics,
)
from openl2.courses.inspect import skill_summary
from openl2.courses.inventory_layout import teaching_placements
from openl2.courses.inventory_models import (
    ConceptInput,
    ConceptKind,
    CourseConceptReferenceResolver,
    CourseConceptSetInput,
    CourseConceptSetSkillInput,
    CourseInventoryAuthoringSource,
    IndependentConceptInput,
    InheritedConceptInput,
    LexicalConcept,
    OrthographyConcept,
    PartOfSpeech,
    SharedRoleMemberInput,
    SkillConcept,
    SkillConceptInput,
    TargetCourseInventory,
    normalize_identity_part,
    skill_key,
)
from openl2.courses.inventory_storage import inventory_paths
from openl2.courses.io import concept_display_text
from openl2.courses.issue_set import IssueSet
from openl2.courses.issues import Severity, ValidationIssue, issue_details_match_task
from openl2.courses.lesson_planning import (
    LessonAddress,
    LessonScheduleError,
    compile_lesson_schedule,
    lesson_address,
    lesson_annotation_refs,
    prior_level_target_refs,
    resolve_lesson,
)
from openl2.courses.level_files import LevelCriteriaPatch, LevelOutcome
from openl2.courses.libraries import default_libraries_root, list_libraries, resolve_library_dir
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.linguistic_coverage import UNCHECKED_RULE, is_coverage_notice, split_linguistic_coverage
from openl2.courses.operations import (
    AddLessonExerciseOp,
    CreateTaskOp,
    DeleteTaskOp,
    MigrateLevelInventoryOp,
    MoveInventoryConceptsOp,
    MoveLessonTargetsOp,
    MoveTaskOp,
    Operation,
    OperationError,
    RecomputeVocabPackAnchorsOp,
    RehomeLessonTargetsOp,
    RemoveVocabPackOp,
    RenameTaskOp,
    ReorderLessonExerciseOp,
    ReorderVocabPacksOp,
    ReplaceCourseInventoryOp,
    ReplaceLessonExerciseOp,
    ReplaceMediaLessonOp,
    ReplaceTaskLessonsOp,
    ReviseCourseInventoryOp,
    SetConceptDoseOverrideOp,
    SetExerciseOccurrencesOp,
    SetExerciseSourceOp,
    SetIntegrativeLessonModalitiesOp,
    SetLevelOutcomesOp,
    SetRefactorTextAnalysesOp,
    SetRefactorTextAnalysisOp,
    SetTaskLevelOutcomesOp,
    SetTaskOutcomeOp,
    SetTaskRegisterOp,
    SetTurnOccurrencesOp,
    UpdateExerciseTargetsOp,
    UpdateLessonTargetsOp,
    UpdateLevelCriteriaOp,
    UpsertVocabPackOp,
    group_refactor_analyses,
)
from openl2.courses.repository import LevelRepository, write_yaml_atomic
from openl2.courses.target_authoring import (
    LessonTargetsEdit,
    TargetReferenceReplacement,
    TargetTaskCreate,
    TargetTaskEdit,
    course_authoring_content_hash,
    infer_skill_type_reference_replacements,
    resolve_task_authoring_payload,
)
from openl2.courses.target_authoring import (
    add_course_concept_set_members as add_target_concept_set_members,
)
from openl2.courses.target_authoring import (
    add_course_concept_sets as add_target_course_concept_sets,
)
from openl2.courses.target_authoring import (
    load_course_inventory as load_target_course_inventory,
)
from openl2.courses.target_load import LessonTargetLoad, lesson_target_loads
from openl2.courses.target_validation import publication_readiness_issues
from openl2.courses.targets import list_courses as discover_courses
from openl2.courses.targets import resolve_course, resolve_course_target
from openl2.courses.task_design import (
    MAX_SCENARIOS_PER_TASK,
    MIN_SCENARIO_LEARNER_TURNS,
    communicative_expression_practice_gaps,
)
from openl2.courses.task_files import (
    ConceptDoseOverride,
    InstructionalLessonTitle,
    IntegrativeLessonModality,
    ListeningTaskLesson,
    ReadingTaskLesson,
    TaskDocument,
    TaskSource,
    VideoTaskLesson,
    WritingTaskLesson,
    preserve_exercise_occurrences,
    preserve_lesson_overrides,
    task_document_payload,
)
from openl2.courses.task_material_annotation import annotate_missing_task_material_fields
from openl2.courses.task_material_text import (
    build_context_concept_catalog,
    collect_annotations,
    expand_same_identity_refs,
    normalize_course_concept_ref,
    resolve_task_material_text_fields,
)
from openl2.courses.task_planning import minimum_new_concepts_for_open_tasks, open_task_window
from openl2.courses.task_state import compute_level_state
from openl2.courses.task_validation import validate_task_files
from openl2.courses.validators.task_concept_load import task_concept_load_issues
from openl2.courses.validators.vocab_packs import check_vocab_packs
from openl2.courses.vocab_packs import VocabPackCategory, vocab_pack_document_payload
from openl2.courses.workspace import CourseWorkspace, LevelView
from openl2.languages import resolve_study_language_code
from openl2.mcp import payloads as wire
from openl2.mcp.annotation_tools import (
    apply_annotation_match_exclusion,
    apply_annotation_match_exclusions,
    clear_annotation_match_exclusion,
    list_annotation_matches,
)
from openl2.mcp.audit_tools import clear_audit_results, prepare_audit_checks, submit_audit_results
from openl2.mcp.authoring_guidance import prepare_concept_design, prepare_skill_design
from openl2.mcp.concept_review_tools import inspect_concept, list_inventory_audit_checks
from openl2.mcp.construction_tools import (
    apply_choose_addressed_material_annotation,
    apply_choose_material_annotation,
    apply_material_analysis,
    apply_material_predictions,
    apply_migrate_material_analysis,
    apply_replace_construction_inventory,
    apply_select_text_annotation,
    apply_text_analysis_correction,
    get_material_analysis_state,
    get_material_annotation_candidates,
    get_material_prediction_states,
    get_text_analysis_state,
    get_text_annotation_candidates,
    inspect_concept_set_providers,
    inspect_course_progress,
)
from openl2.mcp.contracts import (
    AuditChecksResponse,
    AuditFindingsResponse,
    AuditOverrideResponse,
    AuditSummaryResponse,
    AvailableConceptsResponse,
    ConceptPlacementResponse,
    CourseHealthResponse,
    CourseListResponse,
    CourseMetadataResponse,
    CourseScaffoldResponse,
    GetCourseInventoryResponse,
    InspectCourseResponse,
    InventoryMutationResponse,
    LessonInspectResponse,
    LessonReadinessResponse,
    LevelCriteriaResponse,
    LevelDesignResponse,
    LevelInventoryResponse,
    MaterialCompletenessResponse,
    RefactorBatchResponse,
    StartAuthoringSessionResponse,
    TaskArcResponse,
    TaskAuthoringContextResponse,
    TaskDesignResponse,
    TaskHealthResponse,
    TaskListResponse,
    TaskMutationResponse,
    TaskRefactorResponse,
    TaskValidationResponse,
    ValidationGroupResponse,
    ValidationGroupsResponse,
    VocabPacksResponse,
    WorkspaceContextResponse,
)
from openl2.mcp.library_tools import (
    apply_library_concepts,
    inspect_library,
    search_library_concepts,
    validate_library,
)
from openl2.mcp.presentation_review import render_presentation_progression
from openl2.mcp.review_tools import render_course_material
from openl2.mcp.schema_contracts import assert_inline_response_budget, assert_typed_schema, compact_input_schema, inline_schema_refs

JSON = dict[str, Any]
SERVER_NAME = "openl2-course-design"
EXPECTED_TOOL_ERRORS = (FileNotFoundError, KeyError, OperationError, ValidationError, ValueError)
REQUIRED_RUNTIME_MODULES = ("jieba",)
F = TypeVar("F", bound=Callable[..., Any])


logger = logging.getLogger(SERVER_NAME)
_INVENTORY_MUTATION_RESPONSE_ADAPTER = TypeAdapter(InventoryMutationResponse)


def preflight_runtime_dependencies() -> None:
    """Fail MCP startup before registering tools if required packages are absent."""
    missing = [module for module in REQUIRED_RUNTIME_MODULES if find_spec(module) is None]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"{SERVER_NAME} cannot start because required Python module(s) are missing: {joined}. "
            "Install OpenL2 with its normal project dependencies in the environment that launches the MCP server."
        )


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


TaskRegister = Literal["informal", "neutral", "formal"]


class TaskConceptInput(ToolInput):
    ref: str



class ConceptSelectorInput(ToolInput):
    kind: Literal["lexical", "communicative_expression", "skill", "orthography"] | None = None
    ref: str | None = None
    id: str | None = None
    set: str | None = None
    text: str | None = None
    sense: str | None = None
    pos: str | None = None

    @model_validator(mode="after")
    def validate_selector(self) -> "ConceptSelectorInput":
        values = {
            field: value.strip()
            for field in ("ref", "id", "set", "text", "sense", "pos", "kind")
            if isinstance((value := getattr(self, field)), str) and value.strip()
        }
        if not (values.keys() - {"kind"}):
            raise ValueError("Concept selector requires ref, id, set, text, sense, or pos")
        if "ref" in values and len(values) != 1:
            raise ValueError("Concept selector ref cannot be combined with other fields")
        if "id" in values and len(values) != 1:
            raise ValueError("Concept selector id cannot be combined with other fields")
        for field in ("ref", "id", "set", "text", "sense", "pos", "kind"):
            setattr(self, field, values.get(field))
        return self

    def resolver_value(self) -> str | dict[str, str]:
        if self.ref is not None:
            return self.ref
        return self.model_dump(exclude_none=True)


class LessonRefInput(ToolInput):
    task_id: str
    type: Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"]
    name: str | None = None

    @model_validator(mode="after")
    def validate_name(self) -> "LessonRefInput":
        self.task_id = self.task_id.strip()
        self.name = self.name.strip() if self.name else None
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        if self.type in {"listening", "video", "writing", "reading"} and not self.name:
            raise ValueError("listening, video, writing and reading lesson references require name")
        if self.type not in {"listening", "video", "writing", "reading"} and self.name:
            raise ValueError("only listening, video, writing and reading lesson references may include name")
        return self

    def address(self) -> LessonAddress:
        return LessonAddress(task_id=self.task_id, type=self.type, name=self.name or "")


class TaskMaterialTurnInput(ToolInput):
    role: str
    text: str | None = None
    annotated_text: str | None = None
    expect: str | None = None
    expect_annotated_text: str | None = None
    achieved_goals: list[str] | None = None


class _TextTaskExerciseInput(ToolInput):
    id: str | None = None
    text: str | None = None
    annotated_text: str | None = None

    @model_validator(mode="after")
    def require_text(self) -> "_TextTaskExerciseInput":
        if self.text is None and self.annotated_text is None:
            raise ValueError("exercise must declare text or annotated_text")
        return self


class PresentationTaskExerciseInput(_TextTaskExerciseInput):
    type: Literal["presentation"]
    presentation_concepts: list[str] = Field(min_length=1)
    explanation: str | None = None


class UtteranceTaskExerciseInput(_TextTaskExerciseInput):
    type: Literal["utterance"]




_TaskExerciseValue = Annotated[
    PresentationTaskExerciseInput | UtteranceTaskExerciseInput,
    Field(discriminator="type"),
]


class TaskExerciseInput(RootModel[_TaskExerciseValue]):
    pass


class TaskMediaInput(ToolInput):
    type: Literal["youtube"] = "youtube"
    url: str
    title: InstructionalLessonTitle = Field(description="A concise title in the target language.")
    role: Literal["primary_input", "example", "review"] = "primary_input"
    match_reason: str | None = None


class TaskScenarioInput(ToolInput):
    id: str | None = None
    title: str = ""
    setting: str = ""
    turns: list[TaskMaterialTurnInput] = Field(default_factory=list)


class CoreTaskLessonInput(ToolInput):
    type: Literal["core"]
    introduction: str | None = None
    title: InstructionalLessonTitle = Field(description="A natural target-language example sentence from this lesson.")
    concepts: list[str | TaskConceptInput] = Field(default_factory=list)
    exercises: list[TaskExerciseInput] = Field(default_factory=list)


class PerformTaskLessonInput(ToolInput):
    type: Literal["perform"]
    introduction: str | None = None
    modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    scenario: TaskScenarioInput


class TaskRolePlayInput(ToolInput):
    model_config = ConfigDict(populate_by_name=True)

    title: str
    emoji: str | None = None
    setting: str
    partner_instructions: str | None = Field(default=None, description="Private partner directions; setting is shown to the learner.")
    character_name: str
    character_role: str
    character_gender: str | None = None
    role_play_register: TaskRegister | None = Field(default=None, alias="register", serialization_alias="register")
    opening_question: str
    annotated_text: str | None = Field(default=None, description="Selected reading of the opening question.")
    goals: list[str] = Field(min_length=2, max_length=4)
    example_scenario: TaskScenarioInput = Field(description="Annotated reference dialogue proving the role-play goals are achievable.")


class RolePlayTaskLessonInput(ToolInput):
    type: Literal["role_play"]
    introduction: str | None = None
    modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    role_play: TaskRolePlayInput


TaskLessonInput = Annotated[
    CoreTaskLessonInput | PerformTaskLessonInput | RolePlayTaskLessonInput,
    Field(discriminator="type"),
]


class TaskCreateInput(ToolInput):
    id: str
    outcome: str
    level_outcome_refs: list[str] = Field(default_factory=list)
    register_: TaskRegister = Field(default="neutral", alias="register", serialization_alias="register")
    lessons: list[TaskLessonInput] = Field(default_factory=list)


class TaskPatchInput(ToolInput):
    outcome: str | None = None
    register_: TaskRegister | None = Field(default=None, alias="register", serialization_alias="register")
    lessons: list[TaskLessonInput] | None = None


class BatchSetTaskOutcomeInput(ToolInput):
    op: Literal["set_task_outcome"]
    task_id: str
    outcome: str


class BatchSetTaskLevelOutcomesInput(ToolInput):
    op: Literal["set_task_level_outcomes"]
    task_id: str
    level_outcome_refs: list[str]


class BatchSetIntegrativeLessonModalitiesInput(ToolInput):
    op: Literal["set_integrative_lesson_modalities"]
    task_id: str
    modalities: list[IntegrativeLessonModality] = Field(min_length=1)


class BatchMoveTaskInput(ToolInput):
    op: Literal["move_task"]
    task_id: str
    before_task_id: str | None = None
    after_task_id: str | None = None

    @model_validator(mode="after")
    def require_one_anchor(self) -> "BatchMoveTaskInput":
        if bool(self.before_task_id) == bool(self.after_task_id):
            raise ValueError("move_task requires exactly one of before_task_id or after_task_id")
        return self


class BatchUpdateLessonTargetsInput(ToolInput):
    op: Literal["update_lesson_targets"]
    lesson: LessonRefInput
    add_target_refs: list[str] = Field(default_factory=list)
    remove_target_refs: list[str] = Field(default_factory=list)
    insert_after_ref: str | None = None


class BatchMoveLessonTargetsInput(ToolInput):
    op: Literal["move_lesson_targets"]
    from_lesson: LessonRefInput
    to_lesson: LessonRefInput
    target_refs: list[str] = Field(min_length=1)
    insert_after_ref: str | None = None


class BatchUpdateExerciseTargetsInput(ToolInput):
    op: Literal["update_exercise_targets"]
    lesson: LessonRefInput
    exercise_id: str
    add_target_refs: list[str] = Field(default_factory=list)
    remove_target_refs: list[str] = Field(default_factory=list)


class BatchAddLessonExerciseInput(ToolInput):
    op: Literal["add_lesson_exercise"]
    lesson: LessonRefInput
    exercise: TaskExerciseInput
    insert_after_exercise_id: str | None = None


class BatchReplaceLessonExerciseInput(ToolInput):
    op: Literal["replace_lesson_exercise"]
    lesson: LessonRefInput
    exercise_id: str
    exercise: TaskExerciseInput


class BatchReorderLessonExerciseInput(ToolInput):
    op: Literal["reorder_lesson_exercise"]
    lesson: LessonRefInput
    exercise_id: str
    before_exercise_id: str | None = None
    after_exercise_id: str | None = None

    @model_validator(mode="after")
    def require_one_anchor(self) -> "BatchReorderLessonExerciseInput":
        if bool(self.before_exercise_id) == bool(self.after_exercise_id):
            raise ValueError("reorder_lesson_exercise requires exactly one anchor")
        return self


class ExistingTaskLessonInput(ToolInput):
    type: Literal["existing"]
    index: int = Field(ge=0, description="Zero-based lesson index in the current task; preserve every field.")


class BatchReplaceTaskLessonsInput(ToolInput):
    op: Literal["replace_task_lessons"]
    task_id: str
    lessons: list[Annotated[
        CoreTaskLessonInput | PerformTaskLessonInput | RolePlayTaskLessonInput | ExistingTaskLessonInput,
        Field(discriminator="type"),
    ]]


class BatchSetExerciseOccurrencesInput(ToolInput):
    op: Literal["set_exercise_occurrences"]
    lesson: LessonRefInput
    exercise_id: str
    concept_occurrences: list[ConceptOccurrence]


class BatchSetTurnOccurrencesInput(ToolInput):
    op: Literal["set_turn_occurrences"]
    task_id: str
    turn_index: int = Field(ge=0, description="Zero-based turn index in the task's Perform scenario.")
    field: Literal["text", "expect"]
    expected_text: str = Field(min_length=1, description="Exact rendered turn text, guarding against reordered or changed turns.")
    concept_occurrences: list[ConceptOccurrence]


class BatchCreateTaskInput(ToolInput):
    op: Literal["create_task"]
    task: TaskCreateInput
    after_task_id: str = Field(min_length=1, description="Existing task to insert after.")


class PackPresentationInput(PresentationTaskExerciseInput):
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)


class PackUtteranceInput(UtteranceTaskExerciseInput):
    concept_occurrences: list[ConceptOccurrence] = Field(default_factory=list)


class BatchUpsertVocabPackInput(ToolInput):
    op: Literal["upsert_vocab_pack"]
    pack_id: str
    title: InstructionalLessonTitle
    topic: str
    category: VocabPackCategory
    after_task: str
    concepts: list[str]
    exercises: list[PackPresentationInput | PackUtteranceInput]
    priority: Literal["normal", "high"] = "normal"
    slot_refs: list[str] = Field(default_factory=list)
    introduction: str | None = None


class BatchRemoveVocabPackInput(ToolInput):
    op: Literal["remove_vocab_pack"]
    pack_id: str


RefactorVocabPackInput = Annotated[BatchUpsertVocabPackInput | BatchRemoveVocabPackInput, Field(discriminator="op")]


class BatchReplaceMediaLessonInput(ToolInput):
    op: Literal["replace_media_lesson"]
    task_id: str
    lesson_index: int = Field(ge=0)
    lesson: Annotated[ListeningTaskLesson | VideoTaskLesson | ReadingTaskLesson | WritingTaskLesson, Field(discriminator="type")]
    insert: bool = Field(default=False, description="Insert before this index instead of replacing; index may equal the lesson count to append.")


class BatchSetTextAnalysisInput(ToolInput):
    op: Literal["set_text_analysis"]
    location: TextLocation
    analysis: LinguisticAnalysis
    reason: str = Field(min_length=1)


class BatchRehomeTargetsInput(ToolInput):
    op: Literal["rehome_lesson_targets"]
    from_lesson: LessonRefInput
    to_lesson: LessonRefInput
    target_refs: list[str] = Field(min_length=1)
    destination_presentations: list[PresentationTaskExerciseInput] = Field(min_length=1)
    remove_source_exercise_ids: list[str] = Field(default_factory=list)
    insert_after_ref: str | None = None


RefactorBatchOperationInput = Annotated[
    BatchSetTaskOutcomeInput
    | BatchSetTaskLevelOutcomesInput
    | BatchSetIntegrativeLessonModalitiesInput
    | BatchMoveTaskInput
    | BatchUpdateLessonTargetsInput
    | BatchMoveLessonTargetsInput
    | BatchUpdateExerciseTargetsInput
    | BatchAddLessonExerciseInput
    | BatchReplaceLessonExerciseInput
    | BatchReorderLessonExerciseInput
    | BatchReplaceTaskLessonsInput
    | BatchReplaceMediaLessonInput
    | BatchCreateTaskInput
    | BatchUpsertVocabPackInput
    | BatchRemoveVocabPackInput
    | BatchSetExerciseOccurrencesInput
    | BatchSetTurnOccurrencesInput
    | BatchSetTextAnalysisInput
    | BatchRehomeTargetsInput,
    Field(discriminator="op"),
]
RefactorStructuralOperationInput = Annotated[
    BatchSetTaskOutcomeInput
    | BatchSetTaskLevelOutcomesInput
    | BatchSetIntegrativeLessonModalitiesInput
    | BatchMoveTaskInput
    | BatchUpdateLessonTargetsInput
    | BatchMoveLessonTargetsInput
    | BatchUpdateExerciseTargetsInput
    | BatchReorderLessonExerciseInput,
    Field(discriminator="op"),
]
RefactorExerciseOperationInput = Annotated[
    BatchAddLessonExerciseInput | BatchReplaceLessonExerciseInput | BatchRehomeTargetsInput,
    Field(discriminator="op"),
]


@dataclass(frozen=True)
class PreparedRefactorBatch:
    context: tuple[str, str, str, str]
    operations_json: str
    expires_at: float


_PREPARED_REFACTOR_BATCHES: dict[str, PreparedRefactorBatch] = {}
_PREPARED_BATCH_TTL_SECONDS = 3600
_PREPARED_BATCH_LIMIT = 128


@dataclass(frozen=True)
class RefactorPreviewReport:
    context: tuple[str, str, str, str]
    sections_json: str
    expires_at: float


_REFACTOR_PREVIEW_REPORTS: dict[str, RefactorPreviewReport] = {}
_REFACTOR_REPORT_LIMIT = 128
_REFACTOR_REPORT_TTL = 3600
_REFACTOR_SAMPLE_LIMIT = 5


_REFACTOR_BATCH_ADAPTER = TypeAdapter(list[RefactorBatchOperationInput])


class CourseSkillChangesInput(ToolInput):
    name: str = Field(min_length=1)

    @model_validator(mode="after")
    def normalize_name(self) -> "CourseSkillChangesInput":
        self.name = self.name.strip()
        if not self.name:
            raise ValueError("name must be non-empty")
        return self


_VALIDATION_ERROR_SAMPLE_LIMIT = 8
_VALIDATION_ERROR_GROUP_LIMIT = 8
_VALIDATION_ERROR_GROUP_PATH_SAMPLE_LIMIT = 3


def _validation_error_path(location: tuple[int | str, ...]) -> str:
    return ".".join(str(part) for part in location) or "$"


def _validation_error_response(exc: ValidationError) -> JSON:
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    samples = [
        {
            "path": _validation_error_path(tuple(error.get("loc") or ())),
            "type": str(error.get("type") or "validation_error"),
            "message": str(error.get("msg") or "Invalid value"),
        }
        for error in errors[:_VALIDATION_ERROR_SAMPLE_LIMIT]
    ]

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for error in errors:
        error_type = str(error.get("type") or "validation_error")
        message = str(error.get("msg") or "Invalid value")
        group = grouped.setdefault(
            (error_type, message),
            {
                "type": error_type,
                "message": message,
                "count": 0,
                "sample_paths": [],
            },
        )
        group["count"] += 1
        if len(group["sample_paths"]) < _VALIDATION_ERROR_GROUP_PATH_SAMPLE_LIMIT:
            group["sample_paths"].append(_validation_error_path(tuple(error.get("loc") or ())))
    groups = sorted(grouped.values(), key=lambda item: (-int(item["count"]), item["type"], item["message"]))
    returned_groups = groups[:_VALIDATION_ERROR_GROUP_LIMIT]
    return {
        "ok": False,
        "error_kind": "validation",
        "validation_error_count": len(errors),
        "validation_errors": samples,
        "validation_errors_returned_count": len(samples),
        "validation_errors_omitted_count": len(errors) - len(samples),
        "validation_error_group_count": len(groups),
        "validation_error_groups": returned_groups,
        "validation_error_groups_omitted_count": len(groups) - len(returned_groups),
    }


def _coerce_tool_input(model: type[ToolInput], value: Any) -> ToolInput:
    return value if isinstance(value, model) else model.model_validate(value)


def _coerce_tool_inputs(model: type[ToolInput], values: list[Any]) -> list[ToolInput]:
    return [value if isinstance(value, model) else model.model_validate(value) for value in values]


def _configure_logging() -> None:
    if logger.handlers:
        return
    level_name = os.environ.get("OPENL2_MCP_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    log_file = os.environ.get("OPENL2_MCP_LOG_FILE")
    if log_file:
        log_path = Path(log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    logger.setLevel(level)
    logger.propagate = False


def _resolve_course(course: str, level: str = "", *, track: str = "") -> CourseWorkspace:
    return resolve_course(course, level, track=track)


def _focus_level_dir(course: CourseWorkspace) -> Path:
    return course.focus_level_dir


def _resolve_focus(course: str, level: str = "", *, track: str = "") -> tuple[CourseWorkspace, Path]:
    workspace = _resolve_course(course, level, track=track)
    return workspace, workspace.focus_level_dir


def _context_payload(course_id: str, course: CourseWorkspace) -> JSON:
    target = getattr(course, "resolved_target", None)
    if target is not None:
        return {
            "course": target.course,
            "track": target.track,
            "level": target.level,
        }
    return {
        "course": course_id,
        "track": course.language,
        "level": course.focus,
    }


def _refresh_workspace(course: CourseWorkspace) -> CourseWorkspace:
    """Reload source while retaining the selected track, which need not be its language code."""
    refreshed = CourseWorkspace(course.course_dir, focus=course.focus, language=course.language)
    target = getattr(course, "resolved_target", None)
    if target is not None:
        refreshed.resolved_target = target
    return refreshed


def _logged_tool(fn: F) -> F:
    """Add MCP-friendly error handling without changing the tool schema.

    Course/user errors are returned as structured payloads so Codex can
    recover. Unexpected implementation failures are logged with a full
    stack trace and re-raised so they show up as real tool failures.
    """

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ValidationError as exc:
            logger.warning("tool %s returned %d validation error(s)", fn.__name__, exc.error_count())
            return _validation_error_response(exc)
        except EXPECTED_TOOL_ERRORS as exc:
            logger.warning("tool %s returned error: %s", fn.__name__, exc)
            message = str(exc.args[0]) if isinstance(exc, KeyError) and len(exc.args) == 1 else str(exc)
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": message,
            }
        except Exception:
            logger.exception("tool %s crashed", fn.__name__)
            raise

    sig = signature(fn)
    try:
        type_hints = get_type_hints(
            fn,
            globalns={**globals(), **getattr(fn, "__globals__", {})},
            localns=globals(),
            include_extras=True,
        )
    except Exception:
        type_hints = {}
    if type_hints:
        parameters = [
            parameter.replace(annotation=type_hints.get(name, parameter.annotation)) for name, parameter in sig.parameters.items()
        ]
        sig = sig.replace(parameters=parameters, return_annotation=type_hints.get("return", sig.return_annotation))
        wrapper.__annotations__ = type_hints
    wrapper.__signature__ = sig  # type: ignore[attr-defined]
    return cast(F, wrapper)


def _dump_model_for_wire(value: Any) -> Any:
    """Serialize Pydantic models while preserving non-None defaults and required nullable fields."""
    if isinstance(value, BaseModel):
        out: dict[str, Any] = {}
        for name, info in type(value).model_fields.items():
            val = getattr(value, name)
            if val is not None or info.is_required():
                key = info.serialization_alias or info.alias or name
                out[key] = _dump_model_for_wire(val)
        for name, info in type(value).model_computed_fields.items():
            val = getattr(value, name)
            if val is not None:
                key = info.alias or name
                out[key] = _dump_model_for_wire(val)
        return out
    if isinstance(value, list):
        return [_dump_model_for_wire(item) for item in value]
    if isinstance(value, dict):
        return {k: _dump_model_for_wire(v) for k, v in value.items()}
    return value


def _structured_tool(fn: F) -> F:
    """Return MCP dictionaries once, in structuredContent only.

    FastMCP normally mirrors structured return values into both a JSON text
    block and ``structuredContent``. OpenL2's MCP clients use structured
    output, so the mirrored text only wastes context. Keep ``_logged_tool``
    independently testable and adapt its result at the server-registration
    boundary.
    """
    logged = _logged_tool(fn)
    try:
        output_annotation = get_type_hints(
            fn,
            globalns={**globals(), **getattr(fn, "__globals__", {})},
            include_extras=True,
        ).get("return")
    except Exception:
        output_annotation = None
    output_adapter = TypeAdapter(output_annotation) if output_annotation is not None and get_origin(output_annotation) is not dict else None

    @wraps(logged)
    def wrapper(*args: Any, **kwargs: Any) -> CallToolResult:
        result = logged(*args, **kwargs)
        if isinstance(result, CallToolResult):
            return result
        if isinstance(result, BaseModel):
            result = _dump_model_for_wire(result)
        if not isinstance(result, dict):
            raise TypeError(f"MCP tool {fn.__name__} returned {type(result).__name__}; expected a dictionary")
        if result.get("ok") is False and "error_type" in result:
            raise RuntimeError(str(result.get("error") or "Tool request failed"))
        if output_adapter is not None:
            try:
                validated = output_adapter.validate_python(result)
            except ValidationError as exc:
                if fn.__name__.startswith("apply_"):
                    current_hash = str(result.get("content_hash") or "")
                    recovery = f" Current inventory hash reported by the operation: {current_hash}." if current_hash else ""
                    raise RuntimeError(
                        f"{fn.__name__} completed, but its response violated the MCP contract. "
                        "The write may have committed: do not retry it until you inspect the current course state."
                        f"{recovery} Contract error: {exc}"
                    ) from exc
                raise
            result = output_adapter.dump_python(validated, mode="json", by_alias=True, exclude_unset=True)
        return CallToolResult(content=[], structuredContent=result)

    wrapper.__signature__ = signature(logged)  # type: ignore[attr-defined]
    return cast(F, wrapper)


def _concept_payload(_record: SkillRecord, concept: Any, focus_level: str = "") -> JSON:
    return {"text": concept_display_text(concept), "level": focus_level}


def _record_to_payload(record: SkillRecord, *, focus_level: str = "") -> JSON:
    summary = {key: value for key, value in skill_summary(record).items() if key != "shard"}
    return {
        "summary": summary,
        "skill": record.skill,
        "concepts": [_concept_payload(record, concept, focus_level) for concept in (record.skill.get("concepts") or [])],
    }


def _relative_to_course(course: CourseWorkspace, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(course.course_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _audit_payload(course: CourseWorkspace, result: audit_changes.AuditRunResult) -> JSON:
    del course
    return result.to_payload(issue_payload=_issue_to_payload)


def _audit_check_count(checks: audit_checks.AuditCheckIds) -> int:
    return sum(len(check_ids) for check_ids in checks.values())


def _audit_status_debt_records(records: list[JSON]) -> list[JSON]:
    return [record for record in records if record.get("status") in {"not_checked", "stale"}]


def _is_stale_audit_issue(issue: ValidationIssue) -> bool:
    return bool((issue.details or {}).get("stale"))


def _without_stale_audit_issues(issues: IssueSet) -> IssueSet:
    return issues.filter(predicate=lambda issue: not _is_stale_audit_issue(issue))


def _audit_status_value(debt_records: list[JSON], finding_issues: list[ValidationIssue]) -> str:
    if finding_issues:
        return "has_findings"
    if any(record.get("status") == "stale" for record in debt_records):
        return "stale"
    if any(record.get("status") == "not_checked" for record in debt_records):
        return "not_checked"
    return "clean"


def _audit_finding_issues(
    workspace: CourseWorkspace,
    *,
    level_name: str,
    task_id: str = "",
    skill_name: str = "",
    rule_ids: tuple[str, ...] | None = None,
    check_ids: set[str] | None = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    selected_inventory = audit_checks.inventory_review_selection(workspace, (level_name,))
    for issue in audit_checks.load_issues(workspace, include_overridden=False, check_ids=check_ids):
        check_id = str((issue.details or {}).get("check_id") or "")
        # Match the focused inventory boundary used by the detailed finding list.
        # Track-wide inventory findings have no issue.level of their own.
        if check_id.split(":", 1)[0] in {"concept", "skill", "concept_set"} and check_id not in selected_inventory:
            continue
        if rule_ids and issue.rule not in rule_ids:
            continue
        if check_ids and str((issue.details or {}).get("check_id") or "") not in check_ids:
            continue
        if issue.level not in ("", level_name):
            continue
        if _is_stale_audit_issue(issue):
            continue
        if task_id:
            subject_type, subject = _issue_subject(issue)
            if subject_type != "task" or subject.casefold() != task_id.casefold():
                if not issue_details_match_task(issue.details, [task_id]):
                    continue
        if skill_name and not _issue_matches_skill(issue, skill_name):
            continue
        issues.append(issue)
    return issues


def _audit_run_status_payload(
    audit: audit_changes.AuditRunResult,
    audit_checks_by_scope: audit_checks.AuditCheckIds,
) -> JSON:
    return {
        "audit_status": "not_checked"
        if audit.validation_errors
        else "has_findings"
        if audit.findings
        else "stale"
        if audit.skipped and _audit_check_count(audit_checks_by_scope) > 0
        else "clean",
    }


def _audit_status_payload(audit_status_records: list[JSON], audit_finding_issues: list[ValidationIssue]) -> JSON:
    debt_records = _audit_status_debt_records(audit_status_records)
    return {"audit_status": _audit_status_value(debt_records, audit_finding_issues)}


def _task_scope_audit_status_records(workspace: CourseWorkspace, sources: list[TaskSource] | tuple[TaskSource, ...]) -> list[JSON]:
    check_ids = [
        check_id
        for source in sources
        for ids in audit_checks.check_ids_for_task(workspace, workspace.focus, source.task_id).values()
        for check_id in ids
    ]
    return _audit_status_for_checks(workspace, workspace.focus, check_ids)


def _task_scope_audit_finding_issues(
    workspace: CourseWorkspace, sources: list[TaskSource] | tuple[TaskSource, ...]
) -> list[ValidationIssue]:
    task_ids = {source.task_id.casefold() for source in sources}
    task_check_ids = {
        check_id
        for source in sources
        for ids in audit_checks.check_ids_for_task(workspace, workspace.focus, source.task_id).values()
        for check_id in ids
    }
    relevant_check_ids = {
        *task_check_ids,
        audit_checks.level_check_id(workspace.focus),
        audit_checks.course_check_id(),
    }
    issues: list[ValidationIssue] = []
    for issue in _audit_finding_issues(
        workspace,
        level_name=workspace.focus,
        check_ids=relevant_check_ids,
    ):
        if str((issue.details or {}).get("check_id") or "") in task_check_ids:
            issues.append(issue)
            continue
        subject_type, subject = _issue_subject(issue)
        if subject_type == "task" and subject.casefold() in task_ids:
            issues.append(issue)
            continue
        if any(issue_details_match_task(issue.details, [source.task_id]) for source in sources):
            issues.append(issue)
    return issues


def _looks_fileish(value: object) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return "/" in text or "\\" in text or ".yaml" in text or ".yml" in text


def _scrub_fileish_payload(value: Any) -> Any:
    if isinstance(value, dict):
        scrubbed: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text in {"source", "path", "file", "filename", "filepath", "location"}:
                continue
            if key_text in {"expected", "actual"} and _looks_fileish(item):
                continue
            scrubbed[key_text] = _scrub_fileish_payload(item)
        return scrubbed
    if isinstance(value, list):
        return [_scrub_fileish_payload(item) for item in value if not _looks_fileish(item)]
    return value


def _run_auto_audit(
    course: CourseWorkspace,
    checks: audit_checks.AuditCheckIds,
    *,
    skip_audit: bool,
) -> audit_changes.AuditRunResult:
    del course
    return audit_changes.client_audit_required(checks, skip=skip_audit)


def _annotation_status(report: dict[str, Any] | None) -> str:
    if report is None:
        return "disabled"
    if report.get("error_count"):
        return "failed"
    if report.get("filled_count"):
        return "filled"
    if report.get("skipped_count"):
        return "skipped"
    return "not_needed"


def _task_refactor_session(course: CourseWorkspace, refactor_id: str) -> task_refactors.TaskRefactorSession | None:
    if not refactor_id.strip():
        return None
    context = _context_payload("", course)
    return task_refactors.require_active(
        course.course_dir,
        refactor_id.strip(),
        course=str(context.get("course") or ""),
        track=str(context.get("track") or ""),
        level=str(context.get("level") or course.focus),
    )


def _task_ids_for_operation(operation: Operation) -> set[str]:
    values: list[Any] = []
    for attr in (
        "task_ids",
        "task_id",
        "old_task_id",
        "new_task_id",
        "from_task_id",
        "to_task_id",
        "before",
        "after",
    ):
        value = getattr(operation, attr, None)
        if isinstance(value, (list, tuple, set)):
            values.extend(value)
        else:
            values.append(value)
    return {str(value).strip() for value in values if isinstance(value, str) and value.strip()}


def _task_refactor_payload(session: task_refactors.TaskRefactorSession) -> JSON:
    return {
        "refactor_id": session.refactor_id,
        "status": session.status,
        "audit_deferred": True,
        "operation_count": session.operation_count,
        "affected_task_count": len(session.affected_task_ids),
        "affected_task_ids": list(session.affected_task_ids),
        "requires_arc_audit": session.requires_arc_audit,
    }


def _record_task_operation(
    course: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
    operation: Operation,
    *,
    affected_checks: audit_checks.AuditCheckIds | None = None,
) -> task_refactors.TaskRefactorSession:
    operation_name = str(getattr(operation, "op", "") or "")
    operation_count = 1
    if isinstance(operation, SetRefactorTextAnalysesOp):
        operation_name = SetRefactorTextAnalysisOp.op
        operation_count = len(operation.edits)
    if operation_name not in task_refactors.TASK_OPERATION_NAMES:
        raise ValueError(f"Operation '{operation_name}' is not allowed in a task refactor")
    current = _task_refactor_session(course, session.refactor_id)
    assert current is not None
    if current.operation_count and not current.affected_check_ids:
        affected_checks = audit_changes.merge_audit_checks(
            audit_changes.task_audit_checks(course, current.level, set(current.affected_task_ids)),
            affected_checks or {},
        )
    return task_refactors.record_operation(
        course.course_dir,
        current,
        operation_name=operation_name,
        operation_count=operation_count,
        task_ids=_task_ids_for_operation(operation),
        affected_checks=affected_checks,
    )


def _apply_operation(
    course: CourseWorkspace,
    operation: Operation,
    *,
    skip_audit: bool = False,
    refactor_id: str = "",
) -> JSON:
    context = _context_payload("", course)
    refactor = _task_refactor_session(course, refactor_id)
    if refactor is not None and str(getattr(operation, "op", "") or "") not in task_refactors.TASK_OPERATION_NAMES:
        return {**context, "ok": False, "validation_errors": ["This operation is not allowed in a task refactor"]}
    preflight = operation.validate(course)
    if preflight:
        return {**context, "ok": False, "validation_errors": preflight}
    pre_units = audit_changes.operation_audit_checks(course, operation)
    try:
        changed = operation.apply(course)
    except ValidationError as exc:
        return {**context, **_validation_error_response(exc)}
    except OperationError as exc:
        try:
            blockers = json.loads(str(exc))
        except json.JSONDecodeError:
            return {**context, "ok": False, "apply_error": str(exc)}
        if isinstance(blockers, list):
            return {**context, "ok": False, "blockers": blockers}
        return {**context, "ok": False, "apply_error": str(exc)}
    except ValueError as exc:
        message = str(exc)
        if "Cannot overwrite shared language library Concept Set" in message:
            guidance = f"{message} Use apply_library_concepts to edit shared language library Concept Sets."
            return {
                **context,
                "ok": False,
                "blockers": [{"code": "inventory.library_concept_set_readonly", "message": guidance}],
                "apply_error": guidance,
            }
        return {**context, "ok": False, "apply_error": message}
    fresh_course = _refresh_workspace(course)
    affected_checks = audit_changes.merge_audit_checks(pre_units, audit_changes.operation_audit_checks(fresh_course, operation))
    affected_checks = audit_changes.current_audit_checks(fresh_course, affected_checks)
    if refactor is not None:
        refactor = _record_task_operation(fresh_course, refactor, operation, affected_checks=affected_checks)
    try:
        cascade_issues = operation.cascade_issues(fresh_course)
    except Exception:
        logger.exception("operation cascade analysis failed for %s", operation.describe())
        cascade_issues = []
    audit = _run_auto_audit(fresh_course, affected_checks, skip_audit=skip_audit or refactor is not None)
    payload = {
        **context,
        "ok": True,
        "summary": operation.describe(),
        "changed_count": len(set(changed)),
        "changed": sorted({_relative_to_course(course, path) for path in changed}),
        "audit": _audit_payload(fresh_course, audit),
        **_audit_run_status_payload(audit, affected_checks),
    }
    if refactor is not None:
        payload["refactor"] = _task_refactor_payload(refactor)
    if cascade_issues:
        payload["cascade_issues"] = [_issue_to_payload(issue) for issue in cascade_issues]
    return payload


def _apply_operations(
    course: CourseWorkspace,
    operations: list[Operation],
    *,
    skip_audit: bool = False,
    refactor_id: str = "",
) -> JSON:
    context = _context_payload("", course)
    refactor = _task_refactor_session(course, refactor_id)
    if refactor is not None:
        unsupported = [
            str(getattr(operation, "op", "") or "")
            for operation in operations
            if str(getattr(operation, "op", "") or "") not in task_refactors.TASK_OPERATION_NAMES
        ]
        if unsupported:
            return {
                **context,
                "ok": False,
                "validation_errors": [f"Operation(s) not allowed in a task refactor: {', '.join(unsupported)}"],
            }
    operations = group_refactor_analyses(operations)
    with course.scratch() as scratch:
        for operation in operations:
            preflight = operation.validate(scratch)
            if preflight:
                payload: JSON = {**context, "ok": False, "validation_errors": preflight, "applied": []}
                if refactor is not None:
                    payload["refactor"] = _task_refactor_payload(refactor)
                return payload
            try:
                operation.apply(scratch)
            except ValidationError as exc:
                payload = {**context, **_validation_error_response(exc), "applied": []}
                if refactor is not None:
                    payload["refactor"] = _task_refactor_payload(refactor)
                return payload
            except (OperationError, ValueError) as exc:
                payload = {**context, "ok": False, "apply_error": str(exc), "applied": []}
                if refactor is not None:
                    payload["refactor"] = _task_refactor_payload(refactor)
                return payload
    changed: list[Path] = []
    summaries: list[str] = []
    affected_checks: audit_checks.AuditCheckIds = {}
    cascade_issues: list[Any] = []
    analysis_context = None
    # These edits cannot create, remove or rename a check. Preserve the pre-
    # and post-edit impact of each operation, then read the level once to
    # filter the union. A refactor session records an impact per operation.
    filter_at_end = refactor is None and all(isinstance(op, (
        ReplaceTaskLessonsOp, ReplaceMediaLessonOp, SetExerciseOccurrencesOp,
        SetTurnOccurrencesOp, SetRefactorTextAnalysisOp, SetRefactorTextAnalysesOp,
    )) for op in operations)
    for operation in operations:
        fresh_course = _refresh_workspace(course)
        if isinstance(operation, (SetRefactorTextAnalysisOp, SetRefactorTextAnalysesOp)):
            fresh_course._refactor_analysis_context = analysis_context
        preflight = operation.validate(fresh_course)
        if preflight:
            payload: JSON = {**context, "ok": False, "validation_errors": preflight, "applied": summaries}
            if refactor is not None:
                payload["refactor"] = _task_refactor_payload(refactor)
            return payload
        affected_checks = audit_changes.merge_audit_checks(
            affected_checks,
            audit_changes.operation_audit_checks(fresh_course, operation),
        )
        try:
            changed.extend(operation.apply(fresh_course))
            if isinstance(operation, (SetRefactorTextAnalysisOp, SetRefactorTextAnalysesOp)):
                analysis_context = fresh_course._refactor_analysis_context
        except ValidationError as exc:
            payload = {**context, **_validation_error_response(exc), "applied": summaries}
            if refactor is not None:
                payload["refactor"] = _task_refactor_payload(refactor)
            return payload
        except (OperationError, ValueError) as exc:
            payload = {**context, "ok": False, "apply_error": str(exc), "applied": summaries}
            if refactor is not None:
                payload["refactor"] = _task_refactor_payload(refactor)
            return payload
        post_course = _refresh_workspace(course)
        operation_units = audit_changes.operation_audit_checks(post_course, operation)
        affected_checks = audit_changes.merge_audit_checks(affected_checks, operation_units)
        if not filter_at_end:
            affected_checks = audit_changes.current_audit_checks(post_course, affected_checks)
        if refactor is not None:
            operation_units = audit_changes.current_audit_checks(post_course, operation_units)
            refactor = _record_task_operation(post_course, refactor, operation, affected_checks=operation_units)
        try:
            cascade_issues.extend(operation.cascade_issues(post_course))
        except Exception:
            logger.exception("operation cascade analysis failed for %s", operation.describe())
        summaries.append(operation.describe())
    fresh_course = _refresh_workspace(course)
    if filter_at_end:
        affected_checks = audit_changes.current_audit_checks(fresh_course, affected_checks)
    audit = _run_auto_audit(fresh_course, affected_checks, skip_audit=skip_audit or refactor is not None)
    payload = {
        **context,
        "ok": True,
        "summary": "; ".join(summaries),
        "changed_count": len(set(changed)),
        "changed": sorted({_relative_to_course(course, path) for path in changed}),
        "audit": _audit_payload(fresh_course, audit),
        **_audit_run_status_payload(audit, affected_checks),
    }
    if refactor is not None:
        payload["refactor"] = _task_refactor_payload(refactor)
    if cascade_issues:
        payload["cascade_issues"] = [_issue_to_payload(issue) for issue in cascade_issues]
    return payload


def _skill_lookup(level_dir: Path, skill_name: str) -> SkillRecord | None:
    folded = skill_name.strip().casefold()
    for record in LevelView(level_dir).context().skill_records:
        if record.skill_name.casefold() == folded:
            return record
    return None


def _task_lookup(level_dir: Path, task_id: str) -> JSON | None:
    source = _task_source_lookup(level_dir, task_id)
    if source is None:
        return None
    return {
        "id": source.task_id,
        "task": task_document_payload(source.document),
    }


def _task_sources(level_dir: Path) -> tuple[TaskSource, ...]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return ()
    return repository.load_level_tasks(required=False).tasks


def _task_source_lookup(level_dir: Path, task_id: str, *, _sources=None) -> TaskSource | None:
    target = task_id.strip().casefold()
    sources = _task_sources(level_dir) if _sources is None else _sources
    for source in sources:
        if source.task_id.casefold() == target:
            return source
    if "." not in target:
        matches = [source for source in sources if source.task_id.rsplit(".", 1)[-1].casefold() == target]
        if len(matches) == 1:
            return matches[0]
    return None


def _canonical_new_task_id(existing_task_id: str, new_task_id: str) -> str:
    """Expand a replacement slug using the existing task's canonical prefix."""
    normalized = new_task_id.strip()
    if "." in normalized or "." not in existing_task_id:
        return normalized
    return f"{existing_task_id.rsplit('.', 1)[0]}.{normalized}"


def _coerce_lesson_ref(value: LessonRefInput | dict[str, Any]) -> LessonRefInput:
    return value if isinstance(value, LessonRefInput) else LessonRefInput.model_validate(value)


def _lesson_payload(source: TaskSource, address: LessonAddress) -> JSON:
    document = task_document_payload(source.document)
    for lesson in document.get("lessons") or []:
        if not isinstance(lesson, dict) or lesson.get("type") != address.type:
            continue
        if address.type in {"listening", "video", "writing", "reading"} and lesson.get("name") != address.name:
            continue
        return lesson
    raise KeyError(f"Lesson not found: {address.key}")


def _schedule_for_level(level_dir: Path):
    return compile_lesson_schedule(_task_sources(level_dir))


def _scheduled_lesson_payload(scheduled, loads=None) -> JSON:
    lesson = scheduled.lesson
    target_refs = [concept.ref for concept in lesson.concepts] if lesson.type == "core" else []
    load = (loads if loads is not None else _source_target_loads(scheduled.source))[scheduled.address.key]
    return {
        "lesson": {
            "task_id": scheduled.address.task_id,
            "type": scheduled.address.type,
            **({"name": scheduled.address.name} if scheduled.address.name else {}),
        },
        "key": scheduled.address.key,
        "course_order": scheduled.course_order,
        "task_index": scheduled.source.index,
        "target_refs": target_refs,
        "target_count": load.new_target_count,
        "target_load": load.model_dump(mode="json"),
        "exercise_count": len(lesson.exercises) if lesson.type == "core" else 0,
        "has_scenario": lesson.type == "perform",
        **({"modalities": list(lesson.modalities)} if lesson.type in {"perform", "role_play"} else {}),
    }


def _source_target_loads(source: TaskSource):
    level_dir = source.path.parent.parent
    context = resolve_level_context(level_dir)
    return lesson_target_loads(_task_sources(level_dir), inventory=context.target_inventory,
                              prior_refs=prior_level_target_refs(level_dir))


def _authored_lesson_summary(source: TaskSource, lesson, loads=None) -> JSON:
    name = lesson.name if lesson.type in {"listening", "video", "writing", "reading"} else ""
    target_refs = [concept.ref for concept in lesson.concepts] if lesson.type == "core" else []
    load = (loads if loads is not None else _source_target_loads(source))[lesson_address(source, lesson).key]
    return {
        "lesson": {
            "task_id": source.task_id,
            "type": lesson.type,
            **({"name": name} if name else {}),
        },
        "target_refs": target_refs,
        "target_count": load.new_target_count,
        "target_load": load.model_dump(mode="json"),
        "exercise_count": len(lesson.exercises) if lesson.type == "core" else 0,
        "has_scenario": lesson.type == "perform",
        **({"modalities": list(lesson.modalities)} if lesson.type in {"perform", "role_play"} else {}),
    }


def _lesson_availability(level_dir: Path, before: LessonAddress) -> tuple[list[JSON], dict[str, JSON]]:
    sources = _task_sources(level_dir)
    target_source, _ = resolve_lesson(sources, before)
    schedule = compile_lesson_schedule(sources)
    target_scheduled = next((item for item in schedule if item.address == before), None)
    if target_scheduled is None:
        raise KeyError(f"Lesson is not scheduled: {before.key}")

    owners: dict[str, Any] = {}
    for item in schedule:
        if item.lesson.type != "core":
            continue
        for concept in item.lesson.concepts:
            owners.setdefault(normalize_course_concept_ref(concept.ref), item)

    catalog = _target_concept_catalog(level_dir)
    context = resolve_level_context(level_dir)
    compiled = compile_task_teaching_plans(context, sources)
    task_plan = next(task.teaching_plan for task in compiled if task.task_id == before.task_id)
    prior_refs = task_plan.lesson(before.key).available_before
    records: list[JSON] = []
    by_ref: dict[str, JSON] = {}
    for ref, entry in sorted(catalog.items()):
        if entry.get("support_only"):
            continue
        owner = owners.get(ref)
        if ref in prior_refs:
            availability = "available_before"
        else:
            availability = "unavailable"
        payload: JSON = {
            **_concept_ref_payload(ref, catalog),
            "availability": availability,
        }
        if owner is not None:
            payload["owner_lesson"] = {
                "task_id": owner.address.task_id,
                "type": owner.address.type,
                **({"name": owner.address.name} if owner.address.name else {}),
            }
            payload["owner_course_order"] = owner.course_order
        records.append(payload)
        by_ref[ref] = payload
    return records, by_ref


def _lesson_readiness_payload(level_dir: Path, address: LessonAddress) -> JSON:
    _, lesson_document = resolve_lesson(_task_sources(level_dir), address)
    _, availability = _lesson_availability(level_dir, address)
    target_refs = (
        {normalize_course_concept_ref(concept.ref) for concept in lesson_document.concepts}
        if lesson_document.type == "core"
        else set()
    )
    used_refs = lesson_annotation_refs(lesson_document)
    external_refs = sorted(used_refs - target_refs)
    catalog = _target_concept_catalog(level_dir)
    support_refs = {ref for ref in external_refs if catalog.get(ref, {}).get("support_only")}
    grouped = {
        state: [availability[ref] for ref in external_refs if availability.get(ref, {}).get("availability") == state]
        for state in ("available_before", "schedulable_before", "unavailable")
    }
    unknown_refs = [ref for ref in external_refs if ref not in availability and ref not in support_refs]
    return {
        "lesson": {
            "task_id": address.task_id,
            "type": address.type,
            **({"name": address.name} if address.name else {}),
        },
        "key": address.key,
        "target_refs": sorted(target_refs),
        "annotation_refs": sorted(used_refs),
        "available_before": grouped["available_before"],
        "support_only": [_concept_ref_payload(ref, catalog) for ref in sorted(support_refs)],
        "schedulable_before": grouped["schedulable_before"],
        "unavailable": grouped["unavailable"],
        "unknown_refs": unknown_refs,
        "ok": not grouped["unavailable"] and not unknown_refs,
    }


def _resolve_task_scope(level_dir: Path, *, task_id: str = "", task_ids: list[str] | None = None) -> list[TaskSource]:
    requested = [task_id, *(task_ids or [])]
    resolved: list[TaskSource] = []
    seen: set[str] = set()
    for raw in requested:
        identifier = str(raw).strip()
        if not identifier:
            continue
        source = _task_source_lookup(level_dir, identifier)
        if source is None:
            raise KeyError(f"BackgroundJob not found: {identifier}")
        if source.task_id in seen:
            continue
        resolved.append(source)
        seen.add(source.task_id)
    return resolved


def _task_material_counts(source: TaskSource) -> tuple[int, int]:
    return len(source.document.exercises), len(source.document.scenarios)


def _issue_count_summary(issue_payloads: list[JSON]) -> JSON:
    issue_payloads = [issue for issue in issue_payloads if not (issue.get("rule") == UNCHECKED_RULE and issue.get("severity") == Severity.INFO)]
    error_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.ERROR)
    warning_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.WARN)
    info_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.INFO)
    return {
        "status": "fail" if error_count else "warn" if warning_count else "pass",
        "issue_count": len(issue_payloads),
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": info_count,
    }


def _task_issue_payload_matches_id(issue: JSON, task_id: str) -> bool:
    details = issue.get("details") if isinstance(issue.get("details"), dict) else {}
    return issue_details_match_task(details, [task_id])


def _task_summary_payload(
    source: TaskSource,
    course: CourseWorkspace,
    issue_payloads: list[JSON],
    *,
    compact: bool = False,
    include_validation: bool = True,
    loads=None,
) -> JSON:
    exercise_count, scenario_count = _task_material_counts(source)
    target_concepts = [concept.ref for concept in source.document.concepts]
    loads = loads if loads is not None else _source_target_loads(source)
    target_loads = [loads[lesson_address(source, lesson).key] for lesson in source.document.lessons if lesson.type == "core"]
    new_count = sum(load.new_target_count for load in target_loads)
    review_count = sum(load.review_target_count for load in target_loads)
    payload: JSON = {
        "index": source.index,
        "id": source.task_id,
        "task_id": source.task_id,
        "material_id": f"T{source.index:03d}",  # Compatibility task label, never a text/lesson address.
        "task_label": f"T{source.index:03d}",
        "lesson_count": len(source.document.lessons),
        "scheduled_target_count": len({ref for load in target_loads for ref in load.new_target_refs + load.review_target_refs}),
        "outcome": source.document.outcome,
        "level_outcome_refs": list(source.document.level_outcome_refs),
        "integrative_modalities": (list(source.document.practice_lesson.modalities) if source.document.practice_lesson else []),
        "register": source.document.register_,
        "concept_count": new_count,
        "new_target_count": new_count,
        "review_target_count": review_count,
        "declared_target_count": len(set(target_concepts)),
        "exercise_count": exercise_count,
        "scenario_count": scenario_count,
    }
    if include_validation:
        task_issues = [issue for issue in issue_payloads if _task_issue_payload_matches_id(issue, source.task_id)]
        payload["validation"] = _issue_count_summary(task_issues)
    if not compact:
        payload["lessons"] = [_authored_lesson_summary(source, lesson, loads) for lesson in source.document.lessons]
    return payload


def _inspect_task_design_payload(level_dir: Path, source: TaskSource) -> JSON:
    task_payload = task_document_payload(source.document)
    exercises = [
        exercise
        for lesson in task_payload.get("lessons") or []
        if isinstance(lesson, dict)
        for exercise in lesson.get("exercises") or []
        if isinstance(exercise, dict)
    ]
    scenarios = [
        lesson["scenario"]
        for lesson in task_payload.get("lessons") or []
        if isinstance(lesson, dict) and isinstance(lesson.get("scenario"), dict)
    ]
    exercise_type_counts = {
        exercise_type: sum(1 for exercise in exercises if isinstance(exercise, dict) and exercise.get("type") == exercise_type)
        for exercise_type in ("presentation", "utterance")
    }
    scenario_metrics: list[JSON] = []
    for index, scenario in enumerate(scenarios, start=1):
        turns = scenario.get("turns") if isinstance(scenario, dict) and isinstance(scenario.get("turns"), list) else []
        learner_turns = [turn for turn in turns if isinstance(turn, dict) and str(turn.get("role") or "").strip().casefold() == "learner"]
        scenario_metrics.append(
            {
                "scenario_index": index,
                "title": str(scenario.get("title") or "") if isinstance(scenario, dict) else "",
                "turn_count": len(turns),
                "learner_turn_count": len(learner_turns),
                "meets_learner_turn_floor": len(learner_turns) >= MIN_SCENARIO_LEARNER_TURNS,
            }
        )
    validation = _validate_task_material_payload(level_dir, task_ids=[source.task_id])
    validation_issues = list(validation["issues"])
    unpracticed_scenario_concepts = [
        {
            "rule": issue.get("rule"),
            "scenario_index": issue.get("scenario_index"),
            "turn_index": issue.get("turn_index"),
            "concept_ref": (issue.get("details") or {}).get("concept_ref") if isinstance(issue.get("details"), dict) else None,
        }
        for issue in validation_issues
        if issue.get("rule") == "task-scenario-unpracticed-concept"
    ]
    communicative_expression_targets_missing_practice = communicative_expression_practice_gaps(source, catalog=_target_concept_catalog(level_dir))
    loads = _source_target_loads(source)
    lesson_targets = [
        _authored_lesson_summary(source, lesson, loads) for lesson in source.document.lessons if lesson.type == "core"
    ]
    practice_lessons = [lesson for lesson in source.document.lessons if lesson.type in {"perform", "role_play"}]
    perform_lesson_count = sum(lesson.type == "perform" for lesson in practice_lessons)
    core_new_count = sum(
        int(item.get("new_target_count", 0)) for item in lesson_targets if item.get("lesson_type") == "core"
    )
    return {
        "task_id": source.task_id,
        "outcome": source.document.outcome,
        "concepts": {
            "lifetime_target_count": sum(item["target_count"] for item in lesson_targets),
            "targets_by_lesson": lesson_targets,
        },
        "spare_target_capacity": max(0, 7 - core_new_count),
        "material_counts": {
            "exercise_count": len(exercises),
            "scenario_count": len(scenarios),
            "max_scenarios_per_task": MAX_SCENARIOS_PER_TASK,
            "min_scenario_learner_turns": MIN_SCENARIO_LEARNER_TURNS,
        },
        "exercise_type_counts": exercise_type_counts,
        "scenario_metrics": scenario_metrics,
        "deterministic_signals": {
            "scenario_count_ok": len(scenarios) <= MAX_SCENARIOS_PER_TASK,
            "has_exactly_one_practice_lesson": len(practice_lessons) == 1,
            "perform_has_exactly_one_scenario": perform_lesson_count == 0 or len(scenarios) == 1,
            "scenario_learner_turns_ok": all(metric["meets_learner_turn_floor"] for metric in scenario_metrics),
            "communicative_expression_practice_coverage_ok": not communicative_expression_targets_missing_practice,
        },
        "unpracticed_scenario_concepts": unpracticed_scenario_concepts,
        "communicative_expression_targets_missing_practice": communicative_expression_targets_missing_practice,
        "validation_summary": {
            key: validation[key] for key in ("validation_status", "issue_count", "error_count", "warning_count", "info_count")
        },
    }


def _missing_task_material_records(level_dir: Path) -> list[JSON]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return []
    records: list[JSON] = []
    for source in repository.load_level_tasks(required=False).tasks:
        if source.document.exercises or source.document.scenarios:
            continue
        records.append(
            {
                "index": source.index,
                "task_id": source.task_id,
                "outcome": source.document.outcome,
            }
        )
    return records


def _task_material_validation_payload(
    validated_sources: list[TaskSource],
    task_issues: list[ValidationIssue],
    *,
    include_issues: bool,
) -> JSON:
    task_issues, coverage = split_linguistic_coverage(task_issues)
    issue_payloads = [_task_material_issue_payload(issue) for issue in task_issues]
    error_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.ERROR)
    warning_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.WARN)
    info_count = sum(1 for issue in issue_payloads if issue.get("severity") == Severity.INFO)
    status = "fail" if error_count else "warn" if warning_count else "pass"
    payload: JSON = {
        "validation_status": status,
        "validated_task_count": len(validated_sources),
        "linguistic_coverage": coverage.model_dump(),
        "issue_count": len(issue_payloads),
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": info_count,
    }
    if include_issues:
        payload["issues"] = issue_payloads
        payload["validated_tasks"] = [source.task_id for source in validated_sources]
    else:
        payload["issues_omitted_count"] = len(issue_payloads)
    return payload


def _validate_task_material_payload(level_dir: Path, *, task_id: str = "", task_ids: list[str] | None = None) -> JSON:
    scoped_sources = _resolve_task_scope(level_dir, task_id=task_id, task_ids=task_ids)
    all_sources = list(_task_sources(level_dir))
    validated_sources = scoped_sources or all_sources
    scoped_task_ids = [source.task_id for source in scoped_sources] or None
    context = LevelView(level_dir).context()
    task_issues = validate_task_files(context, task_ids=scoped_task_ids)
    return _task_material_validation_payload(validated_sources, task_issues, include_issues=bool(scoped_sources))


def _task_material_issue_payload(issue: Any) -> JSON:
    payload = _issue_to_payload(issue)
    payload["scenario_index"] = int((issue.details or {}).get("scenario_index") or 0)
    payload["turn_index"] = int((issue.details or {}).get("turn_index") or 0)
    payload["exercise_index"] = int((issue.details or {}).get("exercise_index") or 0)
    return payload


def _state_before_task(level_dir: Path, before_task: str = "") -> tuple[str, int | None, Any]:
    task_sources = _task_sources(level_dir)
    before_task_position: int | None = None
    before_task_ref = ""
    if before_task:
        source = _task_source_lookup(level_dir, before_task)
        if source is None:
            raise KeyError(f"BackgroundJob not found: {before_task}")
        before_task_position = int(source.index)
        before_task_ref = source.task_id
    else:
        before_task_position = len(task_sources) + 1 if task_sources else None
    return before_task_ref, before_task_position, compute_level_state(level_dir, up_to_task=before_task_position)


def _inventory_skills(level_dir: Path) -> list[dict[str, Any]]:
    return list(resolve_level_context(level_dir).skills)


def _target_concept_catalog(level_dir: Path) -> dict[str, dict[str, Any]]:
    return build_context_concept_catalog(resolve_level_context(level_dir))


def _concept_ref_payload(ref: str, catalog: dict[str, dict[str, str]]) -> JSON:
    entry = catalog.get(ref)
    if entry is None:
        return {
            "ref": ref,
            "known": False,
            "skill": "",
            "concept": ref,
        }
    return {
        "ref": ref,
        "known": True,
        "kind": entry["kind"],
        "skill": entry.get("skill", ""),
        "concept": entry.get("concept", ""),
        "skill_type": entry.get("skill_type", ""),
        "concept_level": entry.get("concept_level", ""),
        "concept_pos": entry.get("concept_pos", ""),
        "concept_sense": entry.get("concept_sense", ""),
        "concept_sets": list(entry.get("concept_sets") or []),
    }


def _concept_matches(ref: str, payload: JSON, *, query: str = "", skill_name: str = "", skill_type: str = "") -> bool:
    query_key = query.strip().casefold()
    skill_key = skill_name.strip().casefold()
    type_key = skill_type.strip().casefold()
    if skill_key and str(payload.get("skill", "")).casefold() != skill_key:
        return False
    if type_key and str(payload.get("skill_type", "")).casefold() != type_key:
        return False
    if not query_key:
        return True
    haystack = " ".join(
        str(payload.get(key, "")) for key in ("ref", "skill", "concept", "skill_type", "concept_level", "concept_pos", "concept_sense")
    ).casefold()
    return query_key in haystack or query_key in ref.casefold()


def _sample_limit(limit: int, *, default: int = 20, max_limit: int = 100) -> int:
    try:
        requested = int(limit)
    except (TypeError, ValueError):
        requested = default
    return max(0, min(requested, max_limit))


def _page_limit(limit: int, *, default: int = 50, max_limit: int = 200) -> int:
    try:
        requested = int(limit)
    except (TypeError, ValueError):
        requested = default
    return max(0, min(requested, max_limit))


def _page_offset(offset: int) -> int:
    try:
        requested = int(offset)
    except (TypeError, ValueError):
        requested = 0
    return max(0, requested)


def _collect_text_annotation_refs(refs: set[str], text_value: object, annotated_text_value: object | None, context: str) -> None:
    if text_value is None and annotated_text_value is None:
        return
    resolved = resolve_task_material_text_fields(text_value, annotated_text_value, context=context)
    for annotation in collect_annotations(resolved.nodes):
        raw_ref = str(annotation.get("ref") or "").strip()
        if not raw_ref:
            continue
        try:
            refs.add(normalize_course_concept_ref(raw_ref))
        except ValueError:
            refs.add(raw_ref)


def _collect_turn_annotation_refs(refs: set[str], turn: JSON, context: str) -> None:
    _collect_text_annotation_refs(refs, turn.get("text"), turn.get("annotated_text"), f"{context}.text")
    _collect_text_annotation_refs(refs, turn.get("expect"), turn.get("expect_annotated_text"), f"{context}.expect")
    for occurrence in turn.get("concept_occurrences") or []:
        refs.add(normalize_course_concept_ref(occurrence["concept_ref"]))


def _task_material_annotation_refs(source: TaskSource) -> set[str]:
    task_payload = task_document_payload(source.document)
    refs: set[str] = set()
    for lesson_index, lesson in enumerate(task_payload.get("lessons") or [], start=1):
        if not isinstance(lesson, dict):
            continue
        lesson_context = f"{source.task_id}.lessons[{lesson_index}]"
        for exercise_index, exercise in enumerate(lesson.get("exercises") or [], start=1):
            if not isinstance(exercise, dict):
                continue
            context = f"{lesson_context}.exercises[{exercise_index}]"
            _collect_text_annotation_refs(refs, exercise.get("text"), exercise.get("annotated_text"), context)
            for turn_index, turn in enumerate(exercise.get("turns") or [], start=1):
                if isinstance(turn, dict):
                    _collect_turn_annotation_refs(refs, turn, f"{context}.turns[{turn_index}]")
        scenario = lesson.get("scenario")
        if not isinstance(scenario, dict):
            continue
        for turn_index, turn in enumerate(scenario.get("turns") or [], start=1):
            if isinstance(turn, dict):
                _collect_turn_annotation_refs(refs, turn, f"{lesson_context}.scenario.turns[{turn_index}]")
    return refs


PREREQUISITE_VALIDATION_RULES = {
    "task-concept-unknown",
    "task-concept-unowned-use",
    "task-order-prerequisite",
    "task-lesson-order-cycle",
    "task-lesson-introduction-order",
}


def _validate_task_prerequisites_payload(level_dir: Path, *, task_id: str = "", task_ids: list[str] | None = None) -> JSON:
    scoped_sources = _resolve_task_scope(level_dir, task_id=task_id, task_ids=task_ids)
    all_sources = list(_task_sources(level_dir))
    validated_sources = scoped_sources or all_sources
    scoped_task_ids = [source.task_id for source in scoped_sources] or None
    context = LevelView(level_dir).context()
    issues = [issue for issue in validate_task_files(context, task_ids=scoped_task_ids) if issue.rule in PREREQUISITE_VALIDATION_RULES]
    issue_payloads = [_task_material_issue_payload(issue) for issue in issues]
    payload: JSON = {
        "validation_status": "fail"
        if any(issue.get("severity") == Severity.ERROR for issue in issue_payloads)
        else "warn"
        if issue_payloads
        else "pass",
        "validated_task_count": len(validated_sources),
        "rules": sorted(PREREQUISITE_VALIDATION_RULES),
        "issue_count": len(issue_payloads),
        "error_count": sum(1 for issue in issue_payloads if issue.get("severity") == Severity.ERROR),
        "warning_count": sum(1 for issue in issue_payloads if issue.get("severity") == Severity.WARN),
        "info_count": sum(1 for issue in issue_payloads if issue.get("severity") == Severity.INFO),
    }
    if scoped_sources:
        payload["issues"] = issue_payloads
        payload["validated_tasks"] = [source.task_id for source in validated_sources]
    else:
        payload["issues_omitted_count"] = len(issue_payloads)
    return payload


def _task_state_payload(level_dir: Path, before_task: str = "") -> JSON:
    repository = LevelRepository(level_dir)
    before_task_ref, before_task_position, state = _state_before_task(level_dir, before_task=before_task)
    tasks = [
        {
            "id": summary.task_id,
            "outcome": summary.outcome,
            "register": summary.register,
            "concept_refs": list(summary.concept_refs),
            "concept_skill_names": list(summary.concept_skill_names),
        }
        for summary in repository.task_summaries(required=True)
    ]
    context = resolve_level_context(level_dir)
    inventory_skills = list(context.skills)
    skill_index = {key: skill for skill in inventory_skills for key in (skill.get("name"), skill.get("key")) if isinstance(key, str)}
    open_tasks = open_task_window(
        [task for task in tasks if isinstance(task, dict)],
        skill_index,
        set(state.introduced_concepts),
        set(state.introduced_skills),
        [],
    )
    known_concepts = _target_concept_catalog(level_dir)
    required_refs = {
        normalize_course_concept_ref(concept.ref)
        for source in _task_sources(level_dir)
        for lesson in source.document.lessons
        if lesson.type == "core"
        for concept in lesson.concepts
    }
    covered_refs = expand_same_identity_refs(set(state.introduced_concepts), known_concepts)
    task_state_payloads = [
        {
            "task_id": task_state.task_id,
            "status": task_state.status,
            "unmet_inventory_names": list(task_state.unmet_inventory_names),
            "inventory_coverage": [
                {
                    "name": coverage.name,
                    "kind": coverage.kind,
                    "introduced_count": coverage.introduced_count,
                    "total_count": coverage.total_count,
                    "fraction": coverage.fraction,
                    "threshold": coverage.threshold,
                    "meets_threshold": coverage.meets_threshold,
                }
                for coverage in task_state.inventory_coverage
            ],
        }
        for task_state in state.tasks
    ]
    return {
        "before_task": before_task_ref,
        "before_task_position": before_task_position,
        "task_positions_applied": list(state.task_positions_applied),
        "introduced_concepts": sorted(state.introduced_concepts),
        "introduced_skills": sorted(state.introduced_skills),
        "task_states": task_state_payloads,
        "open_tasks": [
            {
                "task_id": open_task.task_context.task_id,
                "outcome": str(open_task.task_context.task_record.get("outcome", "")),
                "concept_skill_names": [str(skill.get("name", "")) for skill in open_task.task_context.concept_skills],
                "candidate_concepts": list(open_task.candidate_concepts),
                "candidate_concept_count": len(open_task.candidate_concepts),
            }
            for open_task in open_tasks
        ],
        "min_new_concepts": minimum_new_concepts_for_open_tasks(open_tasks) if open_tasks else 0,
        "max_new_concepts": 7 if open_tasks else 0,
        "missing_required_level_concepts": sorted(ref for ref in required_refs if ref not in covered_refs),
    }


def _issue_to_payload(issue: Any) -> JSON:
    message = issue.message
    if bool((issue.details or {}).get("stale")) and message.endswith(" (stale)"):
        message = message[: -len(" (stale)")]
    subject_type, subject_id = _issue_subject(issue)
    return {
        "finding": describe_finding(issue).model_dump(mode="json"),
        "finding_id": describe_finding(issue).id,
        "title": describe_finding(issue).title,
        "severity": issue.severity,
        "rule": issue.rule,
        "subject_type": subject_type,
        "subject_id": subject_id,
        "message": message,
        "level": issue.level,
        "details": _scrub_fileish_payload(dict(issue.details)),
    }


def _finding_matches_level(finding: dict[str, Any], level_name: str) -> bool:
    level = str(finding.get("level", "")).strip().lower()
    return level in ("", level_name.lower())


def _audit_scope(course: CourseWorkspace, focus_level: str, scope: str) -> tuple[tuple[str, ...] | None, str]:
    return audit_changes.resolve_scope(course, focus_level, scope)


def _audit_check_status(course: CourseWorkspace, rule: str, levels: tuple[str, ...]) -> list[JSON]:
    return audit_checks.check_records(course, scopes=_rule_scope_filter(rule), levels=levels)


def _checks_needing_audit_records(course: CourseWorkspace, rule: str, levels: tuple[str, ...]) -> list[JSON]:
    return [record for record in _audit_check_status(course, rule, levels) if record.get("status") in {"not_checked", "stale"}]


def _check_label(record: JSON, *, include_scope: bool) -> str:
    check_id = str(record.get("check_id", "") or "")
    if include_scope:
        return f"{record.get('scope', '')}:{check_id}"
    return check_id


def _check_labels_for_records(records: list[JSON], *, include_scope: bool) -> list[str]:
    return sorted(_check_label(record, include_scope=include_scope) for record in records)


def _checks_needing_audit_summary(records: list[JSON], *, include_checks: bool = False, include_scope: bool = False) -> JSON:
    by_scope: dict[str, dict[str, int]] = {}
    for record in records:
        scope = str(record.get("scope", "") or "")
        status = str(record.get("status", "") or "")
        bucket = by_scope.setdefault(scope, {"not_checked": 0, "stale": 0})
        if status in bucket:
            bucket[status] += 1
    payload: JSON = {
        "count": len(records),
        "not_checked_count": sum(1 for record in records if record.get("status") == "not_checked"),
        "stale_count": sum(1 for record in records if record.get("status") == "stale"),
        "by_scope": by_scope,
    }
    if include_checks:
        payload["checks"] = _check_labels_for_records(records, include_scope=include_scope)
    return payload


_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX = 8
_VALIDATION_GROUP_BODY_MAX = 20


def _health_status(summary: JSON) -> str:
    if int(summary.get(Severity.ERROR, 0) or 0):
        return "fail"
    if int(summary.get(Severity.WARN, 0) or 0):
        return "warn"
    return "pass"


def _looks_like_task_id(value: str) -> bool:
    return "." in value and " " not in value


def _concept_ref_skill(ref: Any) -> str:
    del ref
    return ""


def _issue_subject(issue: ValidationIssue) -> tuple[str, str]:
    details = issue.details or {}
    object_ref = str(details.get("object_ref") or issue.location or "").strip()
    if ":" in object_ref:
        object_type, object_id = object_ref.split(":", 1)
        if object_type in {"concept", "skill", "concept_set", "skill_cluster", "task", "vocab_pack", "lesson", "exercise", "task_material"}:
            return object_type, unquote(object_id)
    for key in ("task_id", "first_task", "second_task", "owner_task", "expected", "actual"):
        value = details.get(key)
        if isinstance(value, str) and value.strip():
            return "task", value.strip()
    location = str(issue.location or "").strip()
    if _looks_like_task_id(location):
        return "task", location

    for key in ("skill", "provider_skill", "missing_skill"):
        value = details.get(key)
        if isinstance(value, str) and value.strip():
            return "skill", value.strip()
    concept_skill = _concept_ref_skill(details.get("concept_ref"))
    if concept_skill:
        return "skill", concept_skill
    concept_refs = details.get("concept_refs")
    if isinstance(concept_refs, list):
        for ref in concept_refs:
            concept_skill = _concept_ref_skill(ref)
            if concept_skill:
                return "skill", concept_skill
    if issue.rule in {"skill-reachability", "skill.name"} and location and not _looks_fileish(location):
        return "skill", location
    if issue.level:
        return "level", issue.level
    return "course", "course"


def _issue_matches_skill(issue: ValidationIssue, skill_name: str) -> bool:
    target = skill_name.strip().casefold()
    if not target:
        return False
    subject_type, subject = _issue_subject(issue)
    if subject_type == "skill" and subject.casefold() == target:
        return True
    details = issue.details or {}
    for key in ("skill", "provider_skill", "missing_skill"):
        value = details.get(key)
        if isinstance(value, str) and value.strip().casefold() == target:
            return True
    return False


def _filter_issues(
    issues: Any,
    *,
    rule: str = "",
    severity: str = "",
    task_id: str = "",
    skill_name: str = "",
) -> Any:
    rule_filter = rule.strip()
    severity_filter = _severity_filter(severity)
    task_filter = task_id.strip()
    skill_filter = skill_name.strip()
    if rule_filter:
        issues = issues.filter(rule=rule_filter)
    if severity_filter:
        issues = issues.filter(severity=severity_filter)
    if task_filter:
        folded_task = task_filter.casefold()
        issues = issues.filter(
            predicate=lambda issue: (
                issue_details_match_task(issue.details, [task_filter])
                or (_issue_subject(issue)[0] == "task" and _issue_subject(issue)[1].casefold() == folded_task)
            )
        )
    if skill_filter:
        issues = issues.filter(predicate=lambda issue: _issue_matches_skill(issue, skill_filter))
    return issues


def _task_validation_issues(
    workspace: CourseWorkspace,
    task_id: str,
    *,
    include_persisted_audits: bool = False,
) -> IssueSet:
    """Use the same workspace validation pipeline as course health and validation groups."""
    issues = workspace.issues(scope="focus", include_persisted_audits=include_persisted_audits)
    return _filter_issues(_without_stale_audit_issues(issues), task_id=task_id)


def _task_validation_payload(workspace: CourseWorkspace, task_id: str, *, include_issues: bool = False) -> JSON:
    issues = _task_validation_issues(workspace, task_id)
    actionable, _coverage = split_linguistic_coverage(issues)
    issues = IssueSet.from_iterable(actionable)
    sorted_issues = issues.sorted()
    summary = issues.summary()
    payload: JSON = {
        "pipeline": "course_workspace_static_validation",
        "scope": "task",
        "validation_status": _health_status(summary),
        "summary": summary,
        "rule_counts": issues.rule_counts(),
        "issue_count": len(sorted_issues),
    }
    if include_issues:
        payload["issues"] = [_issue_to_payload(issue) for issue in sorted_issues]
    elif sorted_issues:
        payload["issue_details_omitted_count"] = len(sorted_issues)
    return payload


def _task_validation_snapshots(workspace: CourseWorkspace, task_ids: list[str] | tuple[str, ...]) -> JSON:
    all_issues = _without_stale_audit_issues(workspace.issues(scope="focus", include_persisted_audits=False))
    snapshots: JSON = {}
    for task_id in dict.fromkeys(task_ids):
        issues = _filter_issues(all_issues, task_id=task_id)
        issues = issues.filter(predicate=lambda issue: not is_coverage_notice(issue))
        summary = issues.summary()
        snapshots[task_id] = {
            "validation_status": _health_status(summary),
            "summary": summary,
            "rule_counts": issues.rule_counts(),
        }
    return snapshots


def _lesson_target_stats(level_dir: Path, address: LessonAddress) -> JSON:
    _source, lesson = resolve_lesson(_task_sources(level_dir), address)
    refs = [concept.ref for concept in lesson.concepts] if lesson.type == "core" else []
    owning_skills: list[str] = []
    catalog = _target_concept_catalog(level_dir)
    for ref in refs:
        entry = catalog.get(normalize_course_concept_ref(ref), {})
        skill_name = str(entry.get("skill") or "")
        if not skill_name:
            continue
        if skill_name not in owning_skills:
            owning_skills.append(skill_name)
    return {
        "target_count": len(refs),
        "owning_skill_count": len(owning_skills),
    }


def _exercise_target_stats(level_dir: Path, address: LessonAddress, exercise_id: str) -> JSON:
    _source, lesson = resolve_lesson(_task_sources(level_dir), address)
    if lesson.type != "core":
        raise KeyError(f"{lesson.type.title()} lessons have no exercises: {address.key}")
    matches = [exercise for exercise in lesson.exercises if exercise.id == exercise_id]
    if len(matches) != 1:
        raise KeyError(f"Exercise id '{exercise_id}' is not unique in lesson '{address.key}'")
    targets = getattr(matches[0], "presentation_concepts", [])
    return {"exercise_id": exercise_id, "target_count": len(targets)}


def _task_exercise_summary(level_dir: Path, task_id: str, exercise_id: str) -> JSON | None:
    source = _task_source_lookup(level_dir, task_id)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    matches: list[JSON] = []
    for lesson in source.document.lessons:
        if lesson.type != "core":
            continue
        for position, exercise in enumerate(lesson.exercises, start=1):
            if exercise.id != exercise_id:
                continue
            matches.append(
                {
                    "id": exercise_id,
                    "type": exercise.type,
                    "position": position,
                    "lesson": {
                        "task_id": task_id,
                        "type": lesson.type,
                        **({"name": lesson.name} if lesson.type in {"listening", "video", "writing", "reading"} else {}),
                    },
                }
            )
    if len(matches) > 1:
        raise KeyError(f"Exercise id '{exercise_id}' is ambiguous within task '{task_id}'")
    return matches[0] if matches else None


def _generate_task_exercise_id(level_dir: Path, task_id: str) -> str:
    source = _task_source_lookup(level_dir, task_id)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    existing = {
        exercise.id
        for lesson in source.document.lessons
        if lesson.type == "core"
        for exercise in lesson.exercises
        if exercise.id
    }
    for _attempt in range(100):
        candidate = f"ex_{secrets.token_hex(4)}"
        if candidate not in existing:
            return candidate
    raise RuntimeError(f"Could not generate a unique exercise id for task '{task_id}'")


def _assign_missing_exercise_ids(lessons: list[dict[str, Any]], *, reserved_ids: set[str] | None = None) -> list[dict[str, Any]]:
    assigned = [dict(lesson) for lesson in lessons]
    existing = set(reserved_ids or ())
    for lesson in assigned:
        for exercise in lesson.get("exercises") or []:
            if isinstance(exercise, dict) and exercise.get("id"):
                existing.add(str(exercise["id"]).strip())
    for lesson in assigned:
        exercises = [dict(exercise) if isinstance(exercise, dict) else exercise for exercise in (lesson.get("exercises") or [])]
        if "exercises" in lesson:
            lesson["exercises"] = exercises
        for exercise in exercises:
            if not isinstance(exercise, dict) or exercise.get("id"):
                continue
            for _attempt in range(100):
                candidate = f"ex_{secrets.token_hex(4)}"
                if candidate not in existing:
                    exercise["id"] = candidate
                    existing.add(candidate)
                    break
            else:
                raise RuntimeError("Could not generate a unique task-local exercise id")
    return assigned


def _compact_target_mutation_result(
    result: JSON,
    *,
    before_validation: JSON,
    after_validation: JSON,
    lesson_changes: list[JSON],
    exercise_change: JSON | None = None,
) -> JSON:
    if not result.get("ok"):
        return result
    audit = result.get("audit") if isinstance(result.get("audit"), dict) else {}
    compact: JSON = {
        key: result[key] for key in ("course", "track", "level", "ok", "summary", "changed_count", "audit_status") if key in result
    }
    compact["lessons"] = lesson_changes
    if exercise_change is not None:
        compact["exercise"] = exercise_change
    if result.get("refactor"):
        compact["refactor"] = result["refactor"]
    compact["validation"] = {"before": before_validation, "after": after_validation}
    compact["audit"] = {
        "skipped": bool(audit.get("skipped")),
        "finding_count": int(audit.get("count", 0) or 0),
        "validation_error_count": len(audit.get("validation_errors") or []),
        "ran_count": len(audit.get("ran") or []),
        **({"reason": audit["reason"]} if audit.get("reason") else {}),
    }
    return compact


def _apply_exercise_mutation(
    workspace: CourseWorkspace,
    operation: Operation,
    *,
    task_id: str,
    exercise_id: str,
    skip_audit: bool,
    refactor_id: str = "",
) -> JSON:
    preflight = operation.validate(workspace)
    if preflight:
        return {**_context_payload("", workspace), "ok": False, "validation_errors": preflight}
    baseline_errors = [
        issue for issue in validate_task_files(workspace.focus_view.context(), task_ids=[task_id]) if issue.severity == Severity.ERROR
    ]
    baseline_error_keys = {_task_material_error_key(issue) for issue in baseline_errors}
    with workspace.scratch() as scratch:
        scratch_preflight = operation.validate(scratch)
        if scratch_preflight:
            return {**_context_payload("", workspace), "ok": False, "validation_errors": scratch_preflight}
        try:
            operation.apply(scratch)
        except ValidationError as exc:
            return {**_context_payload("", workspace), **_validation_error_response(exc)}
        except (OperationError, ValueError) as exc:
            return {**_context_payload("", workspace), "ok": False, "apply_error": str(exc)}
        candidate_errors = [
            issue for issue in validate_task_files(scratch.focus_view.context(), task_ids=[task_id]) if issue.severity == Severity.ERROR
        ]
    introduced_errors = [issue for issue in candidate_errors if _task_material_error_key(issue) not in baseline_error_keys]
    if introduced_errors:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "validation_status": "fail",
            "audit_status": "not_checked",
            "validation_errors": [_issue_to_payload(issue) for issue in introduced_errors],
        }
    before_exercise = _task_exercise_summary(workspace.focus_level_dir, task_id, exercise_id)
    before_validation = _task_validation_snapshots(workspace, [task_id])
    result = _apply_operation(workspace, operation, skip_audit=skip_audit, refactor_id=refactor_id)
    if not result.get("ok"):
        return result
    fresh_workspace = CourseWorkspace(workspace.course_dir, focus=workspace.focus, language=workspace.language)
    after_exercise = _task_exercise_summary(fresh_workspace.focus_level_dir, task_id, exercise_id)
    compact = _compact_target_mutation_result(
        result,
        before_validation=before_validation,
        after_validation=_task_validation_snapshots(fresh_workspace, [task_id]),
        lesson_changes=[],
    )
    compact["exercise"] = {"id": exercise_id, "before": before_exercise, "after": after_exercise}
    return compact


def _task_material_error_key(issue: ValidationIssue) -> tuple[str, ...]:
    """Identify one task-material error independently of scratch paths and previews."""
    subject_type, subject = _issue_subject(issue)
    details = issue.details or {}
    return (
        str(issue.rule),
        str(issue.level),
        subject_type,
        subject,
        str(details.get("material_kind") or ""),
        str(details.get("exercise_type") or ""),
        str(details.get("exercise_index") or ""),
        str(details.get("scenario_index") or ""),
        str(details.get("turn_index") or ""),
        str(details.get("role") or ""),
        str(details.get("field") or ""),
    )


def _validation_group_id(issue: ValidationIssue) -> str:
    subject_type, _subject = _issue_subject(issue)
    return f"validation|{issue.severity}|{issue.rule}|{subject_type}"


def _validation_issue_groups(issues: list[ValidationIssue]) -> list[JSON]:
    buckets: dict[str, list[ValidationIssue]] = {}
    subjects: dict[str, set[str]] = {}
    for issue in issues:
        group_id = _validation_group_id(issue)
        buckets.setdefault(group_id, []).append(issue)
        _subject_type, subject = _issue_subject(issue)
        if subject:
            subjects.setdefault(group_id, set()).add(subject)

    severity_order = {Severity.ERROR: 0, Severity.WARN: 1, Severity.INFO: 2}
    groups: list[JSON] = []
    for group_id, items in buckets.items():
        _kind, severity, rule, subject_type = group_id.split("|", 3)
        sample_subjects = sorted(subjects.get(group_id, set()))[:_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX]
        groups.append(
            {
                "group_id": group_id,
                "kind": "validation_issue",
                "severity": severity,
                "rule": rule,
                "subject_type": subject_type,
                "count": len(items),
                "affected_subject_count": len(subjects.get(group_id, set())),
                "sample_subjects": sample_subjects,
                "inspect": {"tool": "inspect_validation_group", "group_id": group_id},
            }
        )
    groups.sort(
        key=lambda group: (
            severity_order.get(str(group["severity"]), 99),
            str(group["rule"]),
            str(group["subject_type"]),
            -int(group["count"]),
        )
    )
    return groups


def _audit_status_for_checks(
    course: CourseWorkspace,
    level_name: str,
    check_ids: list[str] | tuple[str, ...],
) -> list[JSON]:
    wanted = list(dict.fromkeys(check_ids))
    return audit_checks.check_records(course, levels=(level_name,), check_ids=wanted)


def _audit_status_for_check(course: CourseWorkspace, level_name: str, check_id: str) -> list[JSON]:
    statuses = _audit_status_for_checks(course, level_name, [check_id])
    return statuses


def _validation_counts(payload: JSON) -> JSON:
    return {
        key: payload[key]
        for key in ("validation_status", "validated_task_count", "issue_count", "error_count", "warning_count", "info_count", "linguistic_coverage")
        if key in payload
    }


def _findings_for_subject(level_dir: Path, *, skill_name: str = "", task_id: str = "", include_stale: bool = False) -> list[JSON]:
    course = CourseWorkspace.from_level(level_dir)
    skill_target = skill_name.strip().casefold()
    task_target = task_id.strip().casefold()
    out: list[JSON] = []
    raw_findings = audit_checks.load_findings(course.course_dir)
    for payload in _canonical_audit_finding_payloads(course, raw_findings):
        if payload["stale"] and not include_stale:
            continue
        object_ref = str(payload.get("object_ref") or "").casefold()
        check_id = str(payload.get("check_id") or "").casefold()
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        if skill_target and skill_target not in object_ref and skill_target not in str(evidence.get("skill") or "").casefold():
            continue
        if (
            task_target
            and task_target not in object_ref
            and task_target not in check_id
            and task_target != str(evidence.get("task_id") or "").casefold()
        ):
            continue
        out.append(payload)
    return out


def _findings_for_task_checks(level_dir: Path, task_id: str, check_ids: set[str]) -> list[JSON]:
    course = CourseWorkspace.from_level(level_dir)
    task_target = task_id.strip().casefold()
    findings: list[JSON] = []
    for payload in _canonical_audit_finding_payloads(course, audit_checks.load_findings(course.course_dir)):
        if payload["stale"]:
            continue
        object_ref = str(payload.get("object_ref") or "").casefold()
        check_id = str(payload.get("check_id") or "")
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        matches_task = (
            task_target in object_ref or task_target in check_id.casefold() or task_target == str(evidence.get("task_id") or "").casefold()
        )
        if check_id not in check_ids and not matches_task:
            continue
        findings.append(payload)
    return findings


def _skill_concept_texts(record: SkillRecord) -> list[str]:
    return [text for text in (concept_display_text(c) for c in record.skill.get("concepts") or []) if text]


def _all_skill_payloads(level_dir: Path) -> list[JSON]:
    records = LevelView(level_dir).context().skill_records
    return [
        {
            "name": record.skill_name,
            "type": record.skill_type,
            "concepts": _skill_concept_texts(record),
        }
        for record in records
    ]


def _course_listing_payload(listing: Any) -> JSON:
    payload = listing.to_dict()
    payload.pop("course_root", None)
    tracks = payload.get("tracks")
    if isinstance(tracks, list):
        payload["tracks"] = [
            {key: value for key, value in track.items() if key != "track_root"} if isinstance(track, dict) else track for track in tracks
        ]
    return payload


def _simple_similar_skills(level_dir: Path, query: str, k: int) -> list[JSON]:
    query_tokens = tokenize(query)
    query_text = query.casefold()
    scored: list[tuple[float, JSON]] = []
    for payload in _all_skill_payloads(level_dir):
        haystack = " ".join([payload["name"], payload["type"], *payload["concepts"]])
        haystack_cf = haystack.casefold()
        score = float(len(query_tokens & tokenize(haystack)))
        if query_text and query_text in haystack_cf:
            score += 8.0
        if payload["name"].casefold() in query_text:
            score += 4.0
        if score > 0:
            scored.append((score, payload))
    scored.sort(key=lambda item: (-item[0], item[1]["name"].casefold()))
    return [{**payload, "score": round(score, 2)} for score, payload in scored[: max(1, min(k, 30))]]


def _task_issue_matches(issue: JSON, task_id: str) -> bool:
    target = task_id.strip().casefold()
    return target in {
        str(issue.get("task_id", "")).strip().casefold(),
        str(issue.get("location", "")).strip().casefold(),
    }


def list_courses() -> CourseListResponse:
    """List available course ids and levels."""
    logger.info("tool list_courses")
    root = default_courses_root()
    courses = [_course_listing_payload(course) for course in discover_courses(courses_root=root)]
    return {"courses": courses, "count": len(courses)}


def get_workspace_context() -> WorkspaceContextResponse:
    """Return the active OpenL2 courses workspace, available courses, and shared language libraries."""
    logger.info("tool get_workspace_context")
    root = default_courses_root()
    courses = [_course_listing_payload(course) for course in discover_courses(courses_root=root)]
    libs_root = default_libraries_root(root)
    libraries = [manifest.language for _, manifest in list_libraries(libs_root)]
    return {
        "courses": courses,
        "count": len(courses),
        "courses_root": str(root.resolve()),
        "libraries": libraries,
        "libraries_root": str(libs_root.resolve()),
        "server_source_root": str(Path(__file__).resolve().parents[2]),
    }


def inspect_course(course: str, track: str = "", level: str = "") -> InspectCourseResponse:
    """Inspect course metadata, tracks, levels, and optional resolved target."""
    logger.info("tool inspect_course course=%s track=%s level=%s", course, track, level)
    course_root = course_root_for_id(course)
    metadata = load_course_metadata(course_root)
    listing = next((_course_listing_payload(item) for item in discover_courses() if item.id == metadata.course_id), None)
    payload: JSON = {
        "course": metadata.course_id,
        "metadata": metadata.to_dict(),
        "listing": listing,
    }
    try:
        target = resolve_course_target(course, level, track=track)
    except ValueError as exc:
        payload["resolved"] = False
        payload["resolution_error"] = str(exc)
    else:
        payload.update({"course": target.course, "track": target.track, "level": target.level})
        payload["resolved"] = True
    return payload


def _scaffold_level(level_root: Path, *, criteria: dict[str, Any] | None = None) -> None:
    level_root.mkdir(parents=True, exist_ok=True)
    tasks_path = level_root / "tasks.yaml"
    if not tasks_path.exists():
        write_yaml_atomic(tasks_path, {"tasks": []})
    (level_root / "tasks").mkdir(exist_ok=True)
    if criteria is not None:
        write_yaml_atomic(level_root / "level.yaml", {"exit_criteria": criteria})


def _move_existing_children(source: Path, destination: Path, *, exclude: set[str]) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    moved: list[str] = []
    for child in sorted(source.iterdir(), key=lambda path: path.name):
        if child.name in exclude:
            continue
        target = destination / child.name
        if target.exists():
            raise FileExistsError(f"Cannot materialize {destination}; target already exists: {target}")
        shutil.move(str(child), str(target))
        moved.append(child.name)
    return moved


def _materialize_implicit_level(track_root: Path, metadata: CourseMetadata) -> tuple[CourseMetadata, list[str]]:
    if metadata.level_axis == "explicit":
        return metadata, []
    default_level_root = track_root / metadata.default_level
    moved: list[str] = []
    default_level_root.mkdir(parents=True, exist_ok=True)
    for name in sorted(level_asset_names()):
        source = track_root / name
        if not source.exists():
            continue
        target = default_level_root / name
        if target.exists():
            raise FileExistsError(f"Cannot materialize level; target already exists: {target}")
        shutil.move(str(source), str(target))
        moved.append(name)
    course_root = track_root if metadata.track_axis == "implicit" else track_root.parent
    data = metadata.to_dict()
    levels = list(data.get("levels") or [])
    if metadata.default_level not in levels:
        levels.append(metadata.default_level)
    data["levels"] = levels
    updated = CourseMetadata.from_dict(data, course_id=metadata.course_id, course_root=course_root)
    write_course_metadata(course_root, updated)
    return updated, moved


def _materialize_implicit_track(course_root: Path, metadata: CourseMetadata) -> tuple[CourseMetadata, list[str]]:
    if metadata.track_axis == "explicit":
        return metadata, []
    default_track_root = course_root / metadata.default_track
    moved = _move_existing_children(course_root, default_track_root, exclude={"course.yaml", metadata.default_track})
    data = metadata.to_dict()
    tracks = dict(data.get("tracks") or {})
    tracks.setdefault(metadata.default_track, {"language": metadata.language_for_track(metadata.default_track)})
    data["tracks"] = tracks
    updated = CourseMetadata.from_dict(data, course_id=metadata.course_id, course_root=course_root)
    write_course_metadata(course_root, updated)
    return updated, moved


def _metadata_with_track(
    metadata: CourseMetadata,
    track: str,
    language: str,
    *,
    uses_library: str = "",
    instruction_language: str = "",
) -> CourseMetadata:
    language = resolve_study_language_code(language or track)
    data = metadata.to_dict()
    tracks = data.get("tracks")
    if not isinstance(tracks, dict):
        tracks = {}
    track_entry: dict[str, Any] = {"language": language}
    if instruction_language.strip():
        resolved_instruction = resolve_study_language_code(instruction_language)
        if resolved_instruction == language:
            raise ValueError("instruction_language must differ from the track language")
        track_entry["instruction_language"] = resolved_instruction
    if uses_library.strip():
        track_entry["uses_library"] = uses_library.strip()
    tracks[track] = track_entry
    data["tracks"] = tracks
    return CourseMetadata.from_dict(data, course_id=metadata.course_id)


def create_course(
    course_id: str,
    name: str,
    track: str,
    language: str,
    level: str = "main",
    framework_id: str = "",
    description: str = "",
    instruction_language: str = "",
    exercise_source: Literal["course", "runtime"] = "course",
    uses_library: str = "",
) -> CourseScaffoldResponse:
    """Create a singleton-track, singleton-level course scaffold (optionally backed by a language library)."""
    logger.info("tool create_course course_id=%s track=%s language=%s level=%s", course_id, track, language, level)
    course_slug = validate_course_id(course_id)
    track_id = track.strip()
    if not track_id:
        raise ValueError("track is required")
    language = resolve_study_language_code(language or track_id)
    instruction_language = resolve_study_language_code(instruction_language or ("fr" if language == "en" else "en"))
    if instruction_language == language:
        raise ValueError("instruction_language must differ from the course language")
    level_id = (level or "main").strip()
    if not level_id:
        raise ValueError("level is required")
    env_root = os.environ.get("OPENL2_COURSES_DIR")
    workspace_root = Path(env_root).expanduser().resolve() if env_root else default_courses_root()
    workspace_root.mkdir(parents=True, exist_ok=True)
    course_root = workspace_root / course_slug
    if course_root.exists() and any(course_root.iterdir()):
        raise FileExistsError(f"Course already exists and is not empty: {course_root}")
    library_spec = uses_library.strip() or None
    if library_spec:
        _, lib_manifest = resolve_library_dir(library_spec, course_root=workspace_root)
        if lib_manifest.language != language:
            raise ValueError(
                f"uses_library {library_spec!r} targets language {lib_manifest.language!r}, expected {language!r}"
            )
    raw: dict[str, Any] = {
        "instruction_language": instruction_language,
        "tracks": {track_id: {"language": language}},
    }
    if library_spec:
        raw["uses_library"] = library_spec
    metadata = CourseMetadata(
        course_id=course_slug,
        name=name.strip() or course_slug,
        framework_id=(framework_id or course_slug).strip(),
        default_track=track_id,
        default_level=level_id,
        track_axis="implicit",
        level_axis="implicit",
        description=description.strip(),
        exercise_source=exercise_source,
        uses_library=library_spec,
        raw=raw,
    )
    write_course_metadata(course_root, metadata)
    _scaffold_level(course_root)
    target = resolve_course_target(course_slug)
    workspace = resolve_course(course_slug)
    if not library_spec:
        workspace.apply(
            ReplaceCourseInventoryOp(
                source=CourseInventoryAuthoringSource(
                    course=course_slug,
                    language=language,
                )
            )
        )
    return {
        "course": target.course,
        "track": target.track,
        "level": target.level,
        "ok": True,
        "metadata": metadata.to_dict(),
    }


def create_track(
    course: str,
    track: str,
    language: str,
    uses_library: str = "",
    instruction_language: str = "",
) -> CourseScaffoldResponse:
    """Create a new track, materializing track directories when needed (optionally backed by a language library)."""
    logger.info("tool create_track course=%s track=%s language=%s", course, track, language)
    track_id = track.strip()
    if not track_id:
        raise ValueError("track is required")
    language = resolve_study_language_code(language or track_id)
    course_root = course_root_for_id(course)
    metadata = load_course_metadata(course_root)
    library_spec = uses_library.strip()
    if library_spec:
        _, lib_manifest = resolve_library_dir(library_spec, course_root=course_root)
        if lib_manifest.language != language:
            raise ValueError(
                f"uses_library {library_spec!r} targets language {lib_manifest.language!r}, expected {language!r}"
            )
    # Validate the effective track metadata (including instruction_language) before creating any directories.
    preview_metadata = _metadata_with_track(
        metadata,
        track_id,
        language,
        uses_library=library_spec,
        instruction_language=instruction_language,
    )
    preview_metadata.instruction_language_for_track(track_id)
    effective_spec = preview_metadata.uses_library_for_track(track_id)
    if effective_spec:
        _, lib_manifest = resolve_library_dir(effective_spec, course_root=course_root)
        if lib_manifest.language != language:
            raise ValueError(
                f"uses_library {effective_spec!r} targets language {lib_manifest.language!r}, expected {language!r}"
            )
    tracks = explicit_tracks(course_root, metadata)
    if metadata.track_axis == "explicit" and track_id in tracks:
        raise FileExistsError(f"Track already exists: {track_id}")
    if metadata.track_axis == "implicit" and track_id == metadata.default_track:
        raise FileExistsError(f"Track already exists: {track_id}")
    materialized: list[str] = []
    if metadata.track_axis == "implicit":
        if not metadata.default_track:
            data = metadata.to_dict()
            data["default_track"] = track_id
            metadata = CourseMetadata.from_dict(data, course_id=metadata.course_id)
            write_course_metadata(course_root, metadata)
        metadata, materialized = _materialize_implicit_track(course_root, metadata)
    tracks = explicit_tracks(course_root, metadata)
    if track_id in tracks:
        raise FileExistsError(f"Track already exists: {track_id}")
    track_root = course_root / track_id
    if metadata.level_axis == "implicit":
        _scaffold_level(track_root)
    else:
        _scaffold_level(track_root / metadata.default_level)
    metadata = _metadata_with_track(
        metadata,
        track_id,
        language,
        uses_library=library_spec,
        instruction_language=instruction_language,
    )
    write_course_metadata(course_root, metadata)
    workspace = resolve_course(course, track=track_id, level="" if metadata.level_axis == "implicit" else metadata.default_level)
    if not metadata.uses_library_for_track(track_id):
        workspace.apply(
            ReplaceCourseInventoryOp(
                source=CourseInventoryAuthoringSource(
                    course=metadata.course_id,
                    language=language,
                )
            )
        )
    target = resolve_course_target(course, track=track_id, level="" if metadata.level_axis == "implicit" else metadata.default_level)
    return {
        "course": target.course,
        "track": target.track,
        "level": target.level,
        "ok": True,
        "materialized": materialized,
        "materialized_count": len(materialized),
        "metadata": metadata.to_dict(),
    }


def create_level(course: str, level: str, track: str = "", criteria: wire.Criteria | None = None) -> CourseScaffoldResponse:
    """Create a new level, materializing level directories when needed."""
    logger.info("tool create_level course=%s track=%s level=%s", course, track, level)
    # MCP parses nested Outcomes into models. Normalize before any scaffold
    # writes or implicit-level materialization, not inside the YAML dumper.
    if criteria is not None:
        raw_criteria = criteria.model_dump(mode="python", exclude_unset=True) if isinstance(criteria, BaseModel) else criteria
        criteria = LevelCriteriaPatch.model_validate(raw_criteria).model_dump(mode="python", exclude_unset=True, by_alias=True)
    level_id = level.strip()
    if not level_id:
        raise ValueError("level is required")
    course_root = course_root_for_id(course)
    metadata = load_course_metadata(course_root)

    if metadata.track_axis == "implicit":
        if track:
            raise ValueError(f"course {metadata.course_id!r} has an implicit track; omit track")
        resolved_track = metadata.default_track
        track_root = course_root
    else:
        tracks = explicit_tracks(course_root, metadata)
        if track:
            if track not in tracks:
                raise ValueError(f"unknown track {track!r}; valid tracks: {', '.join(tracks) or '(none)'}")
            resolved_track = track
        elif len(tracks) == 1:
            resolved_track = tracks[0]
        else:
            raise ValueError(f"track is required; valid tracks: {', '.join(tracks) or '(none)'}")
        track_root = course_root / resolved_track

    materialized: list[str] = []
    if metadata.level_axis == "implicit":
        if level_id == metadata.default_level:
            raise FileExistsError(f"Level already exists: {level_id}")
        metadata, materialized = _materialize_implicit_level(track_root, metadata)
        if metadata.track_axis == "explicit":
            metadata = load_course_metadata(course_root)

    level_root = track_root / level_id
    if level_root.exists():
        raise FileExistsError(f"Level already exists: {level_id}")
    _scaffold_level(level_root, criteria=criteria)
    if not metadata.uses_library_for_track(resolved_track):
        workspace = CourseWorkspace(track_root, focus=level_id)
        workspace.apply(MigrateLevelInventoryOp(course_authoring_content_hash(track_root)))
    target = resolve_course_target(course, track="" if metadata.track_axis == "implicit" else resolved_track, level=level_id)
    return {
        "course": target.course,
        "track": target.track,
        "level": target.level,
        "ok": True,
        "materialized": materialized,
        "materialized_count": len(materialized),
        "metadata": load_course_metadata(course_root).to_dict(),
    }


def update_course_metadata(course: str, patch: wire.MetadataPatch) -> CourseMetadataResponse:
    """Patch course.yaml metadata for a course."""
    patch_dict = patch.model_dump(mode="python", exclude_none=True, exclude_unset=True) if isinstance(patch, BaseModel) else patch
    logger.info("tool update_course_metadata course=%s keys=%s", course, sorted((patch_dict or {}).keys()))
    if not isinstance(patch_dict, dict):
        raise ValueError("patch must be a mapping")
    course_root = course_root_for_id(course)
    metadata = load_course_metadata(course_root)
    allowed = {
        "course_id",
        "name",
        "framework_id",
        "language",
        "default_track",
        "default_level",
        "track_axis",
        "level_axis",
        "description",
        "levels",
        "tracks",
        "validation",
        "exercise_source",
        "uses_library",
    }
    unknown = sorted(set(patch_dict) - allowed)
    if unknown:
        raise ValueError(f"Unsupported metadata field(s): {', '.join(unknown)}")
    data = metadata.to_dict()
    data.update(patch_dict)
    updated = CourseMetadata.from_dict(data, course_id=metadata.course_id)
    if updated.course_id != metadata.course_id:
        raise ValueError("course_id cannot be changed with update_course_metadata")
    tracks = set(metadata.raw.get("tracks") or {}) | set(updated.raw.get("tracks") or {})
    if updated.exercise_source != metadata.exercise_source or any(
        updated.exercise_source_for_track(track) != metadata.exercise_source_for_track(track) for track in tracks
    ):
        raise ValueError("Use apply_set_exercise_source with the latest content_hash to change exercise ownership")
    # Validate every track's effective language, instruction_language, and uses_library before writing.
    effective_tracks = set(updated.raw.get("tracks") or {})
    if updated.default_track:
        effective_tracks.add(updated.default_track)
    for track_id in sorted(effective_tracks):
        track_language = updated.language_for_track(track_id)
        updated.instruction_language_for_track(track_id)
        spec = updated.uses_library_for_track(track_id)
        if spec:
            _, lib_manifest = resolve_library_dir(spec, course_root=course_root)
            if lib_manifest.language != track_language:
                raise ValueError(
                    f"Track {track_id!r} uses_library {spec!r} targets language {lib_manifest.language!r}, expected {track_language!r}"
                )
    write_course_metadata(course_root, updated)
    return {"ok": True, "course": updated.course_id, "metadata": updated.to_dict()}


def _validation_error_key(issue: ValidationIssue) -> str:
    return "|".join(
        (
            str(issue.severity),
            str(issue.rule),
            str(issue.level),
            str(issue.location),
            str(issue.message),
        )
    )


def _task_refactor_static_issues(
    workspace: CourseWorkspace,
    *,
    task_ids: set[str] | None = None,
    include_arc: bool = True,
) -> list[ValidationIssue]:
    sources = list(_task_sources(workspace.focus_level_dir))
    ordered_ids = [source.task_id for source in sources]
    validation_task_ids: list[str] | None = None
    if task_ids:
        retained = [task_id for task_id in ordered_ids if task_id in task_ids]
        if include_arc and retained:
            start = min(ordered_ids.index(task_id) for task_id in retained)
            validation_task_ids = ordered_ids[start:]
        else:
            validation_task_ids = retained
    context = workspace.focus_view.context()
    issues = list(validate_task_files(context, task_ids=validation_task_ids))
    if include_arc:
        issues.extend(task_concept_load_issues(workspace.focus, sources, inventory=workspace.focus_view.context().target_inventory, prior_refs=prior_level_target_refs(workspace.focus_level_dir)))
    return issues


def _refactor_audit_checks(
    workspace: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
) -> audit_checks.AuditCheckIds:
    if session.affected_check_ids:
        return audit_changes.current_audit_checks(
            workspace,
            {scope: set(check_ids) for scope, check_ids in session.affected_check_ids.items()},
        )
    return audit_changes.task_audit_checks(
        workspace,
        session.level,
        set(session.affected_task_ids),
    )


def _task_refactor_status(
    workspace: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
) -> JSON:
    required_checks = _refactor_audit_checks(workspace, session)
    return {
        "refactor_id": session.refactor_id,
        "status": session.status,
        "started_at": session.started_at,
        "updated_at": session.updated_at,
        "operation_count": session.operation_count,
        "affected_task_count": len(session.affected_task_ids),
        "affected_task_ids": list(session.affected_task_ids),
        "audit_check_counts": {scope: len(check_ids) for scope, check_ids in sorted(required_checks.items())},
        "requires_arc_audit": session.requires_arc_audit,
        "baseline_error_count": len(session.baseline_error_keys),
        **({"last_operation": session.last_operation} if session.last_operation else {}),
    }


def _refactor_audit_status_records(
    workspace: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
) -> list[JSON]:
    required_units = _refactor_audit_checks(workspace, session)
    required_ids = [check_id for check_ids in required_units.values() for check_id in sorted(check_ids)]
    # Freshness belongs to each check's content/rule revision. A later edit to
    # another refactor object must not invalidate an unchanged reviewed check.
    return audit_checks.check_records(
        workspace,
        scopes=required_units.keys(),
        levels=(workspace.focus,),
        check_ids=required_ids,
    )


def _refactor_required_audits(
    workspace: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
) -> JSON:
    debt = _audit_status_debt_records(_refactor_audit_status_records(workspace, session))
    by_scope: dict[str, list[str]] = {}
    for record in debt:
        by_scope.setdefault(str(record.get("scope") or ""), []).append(str(record.get("check_id") or ""))
    return {
        "ready": not debt,
        "pending_check_count": len(debt),
        "prepare_tool": "prepare_audit_checks",
        "submit_tool": "submit_audit_results",
        "scopes": {
            scope: {
                "required": bool(check_ids),
                "check_count": len(check_ids),
                "next_check_ids": check_ids[:_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX],
                "omitted_check_count": max(0, len(check_ids) - _VALIDATION_GROUP_SUBJECT_SAMPLE_MAX),
            }
            for scope, check_ids in sorted(by_scope.items())
        },
    }


def _audit_findings_for_tasks(
    findings: tuple[ValidationIssue, ...],
    task_ids: tuple[str, ...],
) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    attributable: list[ValidationIssue] = []
    unrelated: list[ValidationIssue] = []
    for issue in findings:
        (attributable if _issue_matches_task_ids(issue, task_ids) else unrelated).append(issue)
    return attributable, unrelated


def _issue_matches_task_ids(issue: ValidationIssue, task_ids: tuple[str, ...]) -> bool:
    folded = {task_id.casefold() for task_id in task_ids}
    if issue_details_match_task(issue.details or {}, task_ids):
        return True
    subject_type, subject = _issue_subject(issue)
    if subject_type == "task":
        return subject.casefold() in folded
    if subject_type in {"lesson", "exercise", "task_material"}:
        return any(part.casefold() in folded for part in subject.split(":"))
    return False


def begin_task_refactor(course: str, level: str, track: str = "") -> TaskRefactorResponse:
    """Begin a persistent live-write task refactor and defer participating audits."""
    workspace = _resolve_course(course, level, track=track)
    context = _context_payload(course, workspace)
    static_issues = _task_refactor_static_issues(workspace)
    baseline_error_keys = [_validation_error_key(issue) for issue in static_issues if issue.severity == Severity.ERROR]
    session = task_refactors.begin(
        workspace.course_dir,
        course=str(context.get("course") or course),
        track=str(context.get("track") or track),
        level=str(context.get("level") or workspace.focus),
        baseline_error_keys=baseline_error_keys,
    )
    logger.info(
        "tool begin_task_refactor course=%s track=%s level=%s refactor_id=%s baseline_errors=%s",
        course,
        track,
        level,
        session.refactor_id,
        len(baseline_error_keys),
    )
    response: JSON = {
        **context,
        "ok": True,
        "refactor_id": session.refactor_id,
        "refactor": _task_refactor_status(workspace, session),
        "status": "active",
        "mutation_contract": "live_writes_no_rollback",
    }
    return TaskRefactorResponse.model_validate(response).model_dump(mode="json", exclude_none=True)


def get_task_refactor_status(course: str, level: str, refactor_id: str, track: str = "") -> TaskRefactorResponse:
    """Return compact progress for one active task refactor."""
    workspace = _resolve_course(course, level, track=track)
    session = _task_refactor_session(workspace, refactor_id)
    assert session is not None
    validation, _new_errors = _task_refactor_validation(workspace, session)
    return {
        **_context_payload(course, workspace),
        "ok": True,
        "refactor_id": session.refactor_id,
        "refactor": _task_refactor_status(workspace, session),
        "status": "active",
        "validation": validation,
        "required_audits": _refactor_required_audits(workspace, session),
        "mutation_contract": "live_writes_no_rollback",
    }


def _task_refactor_validation(
    workspace: CourseWorkspace,
    session: task_refactors.TaskRefactorSession,
) -> tuple[JSON, list[ValidationIssue]]:
    static_issues = _task_refactor_static_issues(
        workspace,
        task_ids=set(session.affected_task_ids),
        include_arc=session.requires_arc_audit,
    )
    current_errors = sorted(
        (issue for issue in static_issues if issue.severity == Severity.ERROR),
        key=_validation_error_key,
    )
    baseline_keys = set(session.baseline_error_keys)
    new_errors = [issue for issue in current_errors if _validation_error_key(issue) not in baseline_keys]
    validation = IssueSet.from_iterable(new_errors)
    summary = validation.summary()
    return (
        {
            "validation_status": _health_status(summary),
            "new_error_count": len(new_errors),
            "remaining_baseline_error_count": sum(1 for issue in current_errors if _validation_error_key(issue) in baseline_keys),
            "rule_counts": validation.rule_counts(),
            "sample": [_issue_to_payload(issue) for issue in new_errors[:5]],
            "sample_omitted_count": max(0, len(new_errors) - 5),
        },
        new_errors,
    )


def abandon_task_refactor(course: str, level: str, refactor_id: str, track: str = "") -> TaskRefactorResponse:
    """Stop tracking a task refactor without reverting any live course changes."""
    workspace = _resolve_course(course, level, track=track)
    session = _task_refactor_session(workspace, refactor_id)
    assert session is not None
    task_refactors.close(workspace.course_dir, session.refactor_id)
    logger.info(
        "tool abandon_task_refactor course=%s track=%s level=%s refactor_id=%s operations=%s",
        course,
        track,
        level,
        refactor_id,
        session.operation_count,
    )
    return {
        **_context_payload(course, workspace),
        "ok": True,
        "refactor_id": session.refactor_id,
        "status": "abandoned",
        "operation_count": session.operation_count,
        "affected_task_count": len(session.affected_task_ids),
        "changes_retained": True,
    }


def finalize_task_refactor(course: str, level: str, refactor_id: str, track: str = "") -> TaskRefactorResponse:
    """Validate a task refactor and close it only after explicit audits are current and clean."""
    workspace = _resolve_course(course, level, track=track)
    context = _context_payload(course, workspace)
    session = _task_refactor_session(workspace, refactor_id)
    assert session is not None
    validation_payload, new_errors = _task_refactor_validation(workspace, session)
    if new_errors:
        logger.info(
            "tool finalize_task_refactor blocked validation refactor_id=%s new_errors=%s",
            refactor_id,
            len(new_errors),
        )
        return {
            **context,
            "ok": False,
            "refactor_id": session.refactor_id,
            "refactor": _task_refactor_status(workspace, session),
            "status": "needs_changes",
            "validation": validation_payload,
            "audits": {"status": "not_run"},
        }

    required_audits = _refactor_required_audits(workspace, session)
    if not required_audits["ready"]:
        logger.info(
            "tool finalize_task_refactor needs explicit audits refactor_id=%s pending_checks=%s",
            refactor_id,
            required_audits["pending_check_count"],
        )
        return {
            **context,
            "ok": False,
            "refactor_id": session.refactor_id,
            "refactor": _task_refactor_status(workspace, session),
            "status": "needs_audit",
            "validation": validation_payload,
            "audits": {
                "status": "needs_audit",
                "execution": "not_run",
                "required": required_audits,
                "blocking_finding_count": 0,
            },
        }

    required_check_ids = {check_id for check_ids in _refactor_audit_checks(workspace, session).values() for check_id in check_ids}
    fresh_findings = [
        issue
        for issue in _audit_finding_issues(workspace, level_name=workspace.focus)
        if str((issue.details or {}).get("check_id") or "") in required_check_ids
    ]
    arc_findings = tuple(
        issue for issue in fresh_findings if str((issue.details or {}).get("check_id") or "") == audit_checks.course_check_id()
    )
    attributable_arc_findings, unrelated_arc_findings = _audit_findings_for_tasks(
        arc_findings,
        session.affected_task_ids,
    )
    task_findings: list[ValidationIssue] = []
    for issue in fresh_findings:
        if str((issue.details or {}).get("check_id") or "") == audit_checks.course_check_id():
            continue
        subject_type, _subject = _issue_subject(issue)
        if str((issue.details or {}).get("check_id") or "").startswith("level:") and subject_type != "task":
            task_findings.append(issue)
            continue
        if _issue_matches_task_ids(issue, session.affected_task_ids):
            task_findings.append(issue)
    blocking_findings = [*task_findings, *attributable_arc_findings]
    if blocking_findings:
        status = "needs_changes"
    else:
        task_refactors.close(workspace.course_dir, session.refactor_id)
        status = "finalized"
    logger.info(
        "tool finalize_task_refactor course=%s track=%s level=%s refactor_id=%s status=%s",
        course,
        track,
        level,
        refactor_id,
        status,
    )
    return {
        **context,
        "ok": not blocking_findings,
        "refactor_id": session.refactor_id,
        "status": status,
        "operation_count": session.operation_count,
        "affected_task_count": len(session.affected_task_ids),
        "affected_task_ids": list(session.affected_task_ids),
        "validation": validation_payload,
        "audits": {
            "status": "has_findings" if blocking_findings else "clean",
            "execution": "not_run",
            "required": required_audits,
            "blocking_finding_count": len(blocking_findings),
            "task_finding_count": len(task_findings),
            "task_arc": {
                "required": session.requires_arc_audit,
                "attributable_finding_count": len(attributable_arc_findings),
                "total_finding_count": len(arc_findings),
                "unrelated_debt_count": len(unrelated_arc_findings),
                "unrelated_sample_task_ids": sorted(
                    {
                        subject
                        for issue in unrelated_arc_findings
                        for subject_type, subject in [_issue_subject(issue)]
                        if subject_type == "task"
                    }
                )[:_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX],
            },
        },
    }


def _resolve_authoring_focus(value: str) -> tuple[str, str]:
    requested = (value or "general").strip()
    normalized = requested.casefold().replace("-", "_").replace(" ", "_")
    prefix = normalized.split(":", 1)[0].strip("_")
    aliases = {
        "task": "task",
        "tasks": "tasks",
        "task_material": "task_material",
        "skills": "skills",
        "skill": "skill",
        "concepts": "concepts",
        "concept": "concept",
        "inventory": "inventory",
        "general": "general",
    }
    if prefix in aliases:
        return requested, aliases[prefix]
    if "inventory" in normalized or ("skill" in normalized and "task" in normalized):
        return requested, "inventory"
    if any(term in normalized for term in ("task_material", "lesson", "exercise", "perform", "role_play")):
        return requested, "task_material"
    if "skill" in normalized:
        return requested, "skills"
    if "concept" in normalized:
        return requested, "concepts"
    if "task" in normalized:
        return requested, "tasks"
    return requested, "general"


def start_authoring_session(
    course: str,
    level: str = "",
    focus: str = "general",
    track: str = "",
    compact: bool = True,
    include_topics: list[str] | None = None,
) -> StartAuthoringSessionResponse:
    """Return a focus-routed course-authoring brief for agents before editing."""
    logger.info("tool start_authoring_session course=%s track=%s level=%s focus=%s", course, track, level, focus)
    workspace, resolved = _resolve_focus(course, level, track=track)
    context = _context_payload(course, workspace)
    requested_focus, focus_key = _resolve_authoring_focus(focus)
    all_topics = [topic["topic"] for topic in load_guideline_topics()]
    topics_by_focus = {
        "tasks": ["tasks", "task-arc", "levels"],
        "task": ["tasks", "task-arc", "task_material"],
        "skills": ["skills", "concepts", "tasks", "task-arc"],
        "skill": ["skills", "concepts", "tasks", "task-arc"],
        "concepts": ["concepts", "skills"],
        "concept": ["concepts", "skills"],
        "inventory": ["course-structure", "concepts", "skills", "tasks", "task-arc", "task_material"],
        "task_material": ["task_material", "tasks", "task-arc"],
        "general": ["course-structure", "levels"],
    }
    if include_topics is not None:
        ordered_topics = list(dict.fromkeys(topic.strip().lower() for topic in include_topics if topic.strip()))
        unknown_topics = [topic for topic in ordered_topics if topic not in all_topics]
        if unknown_topics:
            raise ValueError(f"Unknown guideline topic {unknown_topics[0]!r}; available: {', '.join(all_topics)}")
    else:
        ordered_topics = [topic for topic in topics_by_focus.get(focus_key, topics_by_focus["general"]) if topic in all_topics]
        if not compact:
            ordered_topics.extend(topic for topic in all_topics if topic not in ordered_topics)
    include_full_guidelines = not compact or include_topics is not None
    guidelines: JSON = {}
    for topic in ordered_topics:
        guideline = load_authoring_guidelines(topic)
        guidelines[topic] = (
            guideline if include_full_guidelines else {key: guideline[key] for key in ("topic", "title", "summary", "related_checks")}
        )
    criteria = LevelRepository(resolved).load_exit_criteria()
    session_brief: JSON = {
        "purpose": "Inspect and edit the live course through typed OpenL2 MCP operations.",
        "workflow": [
            "Inspect the focused course objects and their current health before editing.",
            "Guideline summaries are routed by focus; pass include_topics to retrieve selected full bodies.",
            "Use revision-checked typed edit tools; do not edit course YAML through MCP.",
            "Run focused validation after meaningful edits.",
            "Prepare, evaluate, and submit only the semantic audit checks made stale by the edit.",
        ],
    }
    if not compact:
        session_brief["decision_rules"] = [
            "Tasks are observable communicative acts, not grammar, topic, or coverage buckets.",
            "If material sounds unnatural, fix the task or Skill framing before forcing the sentence.",
            "Task Concepts must be load-bearing rather than merely adjacent.",
            "Use the level criteria as the authority for level fit.",
            "Skill identity changes are course-wide and must preserve dependent Concept references.",
        ]
    resolved_target = getattr(workspace, "resolved_target", None)
    uses_library = (
        resolved_target.metadata.uses_library_for_track(resolved_target.track)
        if resolved_target is not None
        else None
    )
    return {
        **context,
        "focus": focus_key,
        **({"requested_focus": requested_focus} if requested_focus.casefold() != focus_key.casefold() else {}),
        "compact": compact,
        "guideline_detail": "full" if include_full_guidelines else "summary",
        "content_hash": course_authoring_content_hash(workspace.course_dir),
        "level_criteria": criteria,
        "course_context": {
            "framework": resolved_target.metadata.framework_id if resolved_target is not None else context["course"],
            "language": workspace.language,
            "focus_level": workspace.focus,
            "available_levels": workspace.level_names,
            **({"uses_library": uses_library} if uses_library else {}),
        },
        "session_brief": session_brief,
        "guidelines": guidelines,
        "tool_map": {category: list(names) for category, names in _REGISTERED_TOOL_MAP.items()},
        "pitfalls": [
            "Do not treat broad wording like a list of domains as one task without checking task load.",
            "Do not overload tasks with every related Concept in the semantic neighborhood.",
            "Do not turn lexical topic groupings into Skills; use a lexical Concept Set.",
            "Do not edit raw YAML when a typed MCP tool exists for the change.",
        ],
    }


def get_level_criteria(course: str, level: str = "", track: str = "") -> LevelCriteriaResponse:
    """Return exit criteria for a course level."""
    logger.info("tool get_level_criteria course=%s track=%s level=%s", course, track, level)
    workspace, resolved = _resolve_focus(course, level, track=track)
    return {**_context_payload(course, workspace), "criteria": LevelRepository(resolved).load_exit_criteria()}


_AUDIT_FINDINGS_PAGE_DEFAULT = 20
_AUDIT_FINDINGS_PAGE_MAX = 25
_AUDIT_CHECKS_PAGE_DEFAULT = 50
_AUDIT_CHECKS_PAGE_MAX = 200
_AUDIT_SUMMARY_GROUP_DEFAULT = 10
_AUDIT_SUMMARY_GROUP_MAX = 50


def _findings_count_breakdown(findings: list[JSON], key) -> list[JSON]:
    counts: dict[tuple[str, ...], int] = {}
    for finding in findings:
        group = key(finding)
        counts[group] = counts.get(group, 0) + 1
    rows = [{"key": list(group), "count": count} for group, count in counts.items()]
    rows.sort(key=lambda row: (-row["count"], row["key"]))
    return rows


def _bounded_group_summary(rows: list[JSON], limit: int) -> JSON:
    groups = rows[:limit]
    return {
        "group_count": len(rows),
        "groups": groups,
        "returned_count": len(groups),
        "omitted_count": len(rows) - len(groups),
    }


def _audit_checks_summary(records: list[JSON]) -> JSON:
    statuses = ("not_checked", "stale", "clean", "findings")
    by_status = {status: sum(1 for record in records if record.get("status") == status) for status in statuses}
    by_scope: dict[str, dict[str, int]] = {}
    for record in records:
        scope = str(record.get("scope", "") or "")
        status = str(record.get("status", "") or "")
        bucket = by_scope.setdefault(scope, {name: 0 for name in statuses})
        if status in bucket:
            bucket[status] += 1
    return {
        "count": len(records),
        "needs_review_count": by_status["not_checked"] + by_status["stale"],
        **{f"{status}_count": count for status, count in by_status.items()},
        "by_scope": by_scope,
    }


def _rule_scope_filter(rule: str) -> tuple[str, ...] | None:
    value = rule.strip()
    if not value:
        return None
    rulebook = load_course_rulebook()
    known_scopes = {rulebook.scope_for_rule(item.id) for item in rulebook.rules}
    if value in known_scopes:
        return (value,)
    try:
        return (rulebook.scope_for_rule(value),)
    except KeyError as exc:
        raise KeyError(f"Unknown course rule or check scope {rule!r}") from exc


def _canonical_audit_finding_payloads(workspace: CourseWorkspace, findings: list[dict[str, Any]]) -> list[JSON]:
    staleness = audit_checks.finding_staleness_reasons(workspace, findings)
    override_keys = {
        (str(override.get("finding_id") or ""), str(override.get("revision") or ""))
        for override in audit_checks.load_overrides(workspace.course_dir)
    }
    return [
        _canonical_audit_finding_payload(
            finding,
            stale_reason=staleness[(str(finding.get("check_id") or ""), str(finding.get("revision") or ""))],
            overridden=(audit_checks.finding_id(finding), str(finding.get("revision") or "")) in override_keys,
        )
        for finding in findings
    ]


def _canonical_audit_finding_payload(
    finding: dict[str, Any],
    *,
    stale_reason: str | None,
    overridden: bool,
) -> AuditSummaryResponse:
    return {
        "finding_id": audit_checks.finding_id(finding),
        "check_id": str(finding.get("check_id") or ""),
        "rule_id": str(finding.get("rule_id") or ""),
        "object_ref": str(finding.get("object_ref") or ""),
        "severity": str(finding.get("severity") or "warn"),
        "message": str(finding.get("message") or ""),
        **({"suggestion": finding["suggestion"]} if finding.get("suggestion") else {}),
        **({"evidence": finding["evidence"]} if finding.get("evidence") else {}),
        "audited_at": str(finding.get("audited_at") or ""),
        "overridden": overridden,
        "stale": stale_reason is not None,
        **({"stale_reason": stale_reason} if stale_reason else {}),
    }


def _finding_in_level(finding: dict[str, Any], level: str) -> bool:
    parts = str(finding.get("check_id") or "").split(":")
    if parts[0] not in {"task", "vocab_pack", "level"}:
        return True
    return len(parts) > 1 and unquote(parts[1]).casefold() == level.casefold()


def _level_audit_findings(workspace: CourseWorkspace, level: str) -> list[dict[str, Any]]:
    findings = audit_checks.load_findings(workspace.course_dir)
    if not findings:
        return []
    selected = audit_checks.inventory_review_selection(workspace, (level,))
    return [
        finding
        for finding in findings
        if _finding_in_level(finding, level)
        and (
            str(finding.get("check_id", "")).split(":", 1)[0] not in {"concept", "skill", "concept_set"}
            or finding.get("check_id") in selected
        )
    ]


def get_audit_summary(
    course: str,
    level: str = "",
    rule: str = "",
    include_stale: bool = True,
    include_overridden: bool = False,
    group_limit: int = _AUDIT_SUMMARY_GROUP_DEFAULT,
    track: str = "",
) -> AuditSummaryResponse:
    """Return bounded semantic finding counts and check status counts."""
    logger.info(
        "tool get_audit_summary course=%s track=%s level=%s rule=%s group_limit=%s include_stale=%s include_overridden=%s",
        course,
        track,
        level,
        rule,
        group_limit,
        include_stale,
        include_overridden,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    level_name = resolved.name.lower()
    raw_findings = _level_audit_findings(workspace, level_name)
    if rule.strip() and rule.strip() not in {load_course_rulebook().scope_for_rule(item.id) for item in load_course_rulebook().rules}:
        raw_findings = [finding for finding in raw_findings if str(finding.get("rule_id") or "") == rule.strip()]
    findings = _canonical_audit_finding_payloads(workspace, raw_findings)
    if not include_stale:
        findings = [finding for finding in findings if not finding["stale"]]
    overridden_count = sum(1 for finding in findings if finding.get("overridden"))
    if not include_overridden:
        findings = [finding for finding in findings if not finding["overridden"]]
    audit_status = audit_checks.check_records(workspace, scopes=_rule_scope_filter(rule), levels=(level_name,))
    bounded_group_limit = _sample_limit(group_limit, default=_AUDIT_SUMMARY_GROUP_DEFAULT, max_limit=_AUDIT_SUMMARY_GROUP_MAX)
    by_rule = _findings_count_breakdown(findings, lambda finding: (str(finding.get("rule_id") or "?"),))
    by_subject = _findings_count_breakdown(findings, lambda finding: (str(finding.get("object_ref") or "?"),))
    return {
        **_context_payload(course, workspace),
        "rule": rule.strip(),
        "include_stale": include_stale,
        "include_overridden": include_overridden,
        "group_limit": bounded_group_limit,
        "audit_findings": {
            "count": len(findings),
            "fresh_count": sum(1 for finding in findings if not finding.get("stale")),
            "stale_count": sum(1 for finding in findings if finding.get("stale")),
            "overridden_count": overridden_count,
            "by_rule": _bounded_group_summary(by_rule, bounded_group_limit),
            "by_subject": _bounded_group_summary(by_subject, bounded_group_limit),
        },
        "audit_checks": _audit_checks_summary(audit_status),
    }


def list_audit_findings(
    course: str,
    level: str = "",
    rule: str = "",
    include_stale: bool = True,
    include_overridden: bool = False,
    limit: int = _AUDIT_FINDINGS_PAGE_DEFAULT,
    offset: int = 0,
    track: str = "",
) -> AuditFindingsResponse:
    """Return a paginated list of persisted client audit findings for a level."""
    logger.info(
        "tool list_audit_findings course=%s track=%s level=%s rule=%s limit=%s offset=%s include_stale=%s include_overridden=%s",
        course,
        track,
        level,
        rule,
        limit,
        offset,
        include_stale,
        include_overridden,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    level_name = resolved.name.lower()
    raw_findings = _level_audit_findings(workspace, level_name)
    if rule.strip():
        raw_findings = [finding for finding in raw_findings if str(finding.get("rule_id") or "") == rule.strip()]
    findings = _canonical_audit_finding_payloads(workspace, raw_findings)
    if not include_stale:
        findings = [finding for finding in findings if not finding["stale"]]
    overridden_count = sum(1 for finding in findings if finding.get("overridden"))
    if not include_overridden:
        findings = [finding for finding in findings if not finding["overridden"]]

    total = len(findings)
    bounded_limit = _page_limit(limit, default=_AUDIT_FINDINGS_PAGE_DEFAULT, max_limit=_AUDIT_FINDINGS_PAGE_MAX)
    start = _page_offset(offset)
    page = findings[start : start + bounded_limit]
    return {
        **_context_payload(course, workspace),
        "rule": rule.strip(),
        "include_stale": include_stale,
        "include_overridden": include_overridden,
        "overridden_count": overridden_count,
        "count": total,
        "findings": page,
        "offset": start,
        "limit": bounded_limit,
        "returned": len(page),
        "has_more": start + len(page) < total,
    }


def list_audit_checks(
    course: str,
    level: str = "",
    rule: str = "",
    status: str = "",
    task_id: str = "",
    limit: int = _AUDIT_CHECKS_PAGE_DEFAULT,
    offset: int = 0,
    track: str = "",
) -> AuditChecksResponse:
    """Return a paginated list of independently versioned audit checks."""
    logger.info(
        "tool list_audit_checks course=%s track=%s level=%s task_id=%s rule=%s status=%s limit=%s offset=%s",
        course,
        track,
        level,
        task_id,
        rule,
        status,
        limit,
        offset,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    normalized_status = status.strip().lower().replace("-", "_")
    allowed_statuses = {"", "needs_review", "not_checked", "stale", "clean", "findings"}
    if normalized_status not in allowed_statuses:
        raise ValueError(f"Unknown audit-check status '{status}'; expected needs_review, not_checked, stale, clean, or findings.")
    related_check_ids = None
    if task_id.strip():
        related = audit_checks.check_ids_for_task(workspace, resolved.name.lower(), task_id.strip())
        related_check_ids = [check_id for ids in related.values() for check_id in ids]
    records = audit_checks.check_records(
        workspace,
        scopes=_rule_scope_filter(rule),
        levels=(resolved.name.lower(),),
        check_ids=related_check_ids,
    )
    if normalized_status == "needs_review":
        records = [record for record in records if record.get("status") in {"not_checked", "stale"}]
    elif normalized_status:
        records = [record for record in records if record.get("status") == normalized_status]
    bounded_limit = _page_limit(limit, default=_AUDIT_CHECKS_PAGE_DEFAULT, max_limit=_AUDIT_CHECKS_PAGE_MAX)
    start = _page_offset(offset)
    page = records[start : start + bounded_limit]
    return {
        **_context_payload(course, workspace),
        "rule": rule.strip(),
        "status": normalized_status,
        "task_id": task_id.strip(),
        "count": len(records),
        "checks": page,
        "offset": start,
        "limit": bounded_limit,
        "returned": len(page),
        "has_more": start + len(page) < len(records),
    }


def _raw_audit_finding_by_id(
    workspace: CourseWorkspace,
    *,
    level_name: str,
    finding_id: str,
    rule_id: str = "",
) -> dict[str, Any]:
    target_id = finding_id.strip()
    if not target_id:
        raise ValueError("finding_id is required.")
    matches: list[dict[str, Any]] = []
    for finding in audit_checks.load_findings(workspace.course_dir):
        if rule_id and finding.get("rule_id") != rule_id:
            continue
        if not _finding_in_level(finding, level_name):
            continue
        if audit_checks.finding_id(finding) == target_id:
            matches.append(finding)
    if not matches:
        raise ValueError(f"No audit finding matched finding_id '{target_id}'.")
    if len(matches) > 1:
        raise ValueError(f"Multiple audit findings matched finding_id '{target_id}'; pass rule to disambiguate.")
    return matches[0]


def apply_audit_override(course: str, level: str, finding_id: str, note: str, rule: str = "", track: str = "") -> AuditOverrideResponse:
    """Accept a fresh persisted audit finding with a required explanatory note."""
    logger.info("tool apply_audit_override course=%s track=%s level=%s rule=%s finding_id=%s", course, track, level, rule, finding_id)
    workspace, resolved = _resolve_focus(course, level, track=track)
    finding = _raw_audit_finding_by_id(
        workspace,
        level_name=resolved.name.lower(),
        finding_id=finding_id,
        rule_id=rule.strip(),
    )
    override = audit_checks.upsert_override(workspace, finding, note=note)
    return {
        **_context_payload(course, workspace),
        "ok": True,
        "override": override,
        "finding": _canonical_audit_finding_payloads(workspace, [finding])[0],
    }


def clear_audit_override(course: str, level: str, finding_id: str, track: str = "") -> AuditOverrideResponse:
    """Remove an accepted audit override by finding_id."""
    logger.info("tool clear_audit_override course=%s track=%s level=%s finding_id=%s", course, track, level, finding_id)
    workspace, _resolved = _resolve_focus(course, level, track=track)
    removed = audit_checks.clear_override(workspace.course_dir, finding_id)
    return {**_context_payload(course, workspace), "ok": True, "finding_id": finding_id, "removed": removed}


def get_task_sequence(course: str, level: str = "", track: str = "") -> JSON:
    """Return the chronological task sequence for a level."""
    logger.info("tool get_task_sequence course=%s track=%s level=%s", course, track, level)
    workspace, resolved = _resolve_focus(course, level, track=track)
    repository = LevelRepository(resolved)
    task_sources = repository.load_level_tasks(required=False).tasks if repository.tasks_path.is_file() else []
    return {
        **_context_payload(course, workspace),
        "tasks": [
            {
                "index": source.index,
                "id": source.task_id,
                "outcome": source.document.outcome,
                "concepts": [concept.model_dump(by_alias=True, exclude_none=True) for concept in source.document.concepts],
            }
            for source in task_sources
        ],
        "count": len(task_sources),
    }


def list_level_concepts(
    course: str,
    level: str = "",
    query: str = "",
    skill_name: str = "",
    skill_type: str = "",
    limit: int = 50,
    offset: int = 0,
    track: str = "",
) -> wire.ConceptList:
    """List Concepts scheduled as teaching targets in one level, with lesson ownership."""
    logger.info(
        "tool list_level_concepts course=%s track=%s level=%s query=%s skill_name=%s skill_type=%s limit=%s offset=%s",
        course,
        track,
        level,
        query,
        skill_name,
        skill_type,
        limit,
        offset,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    catalog = _target_concept_catalog(resolved)
    concepts_by_ref: dict[str, JSON] = {}
    occurrence_count = 0
    for source in _task_sources(resolved):
        for lesson in source.document.lessons:
            if lesson.type != "core":
                continue
            lesson_payload = {
                "task_id": source.task_id,
                "type": lesson.type,
                **({"name": lesson.name} if lesson.type in {"listening", "video", "writing", "reading"} else {}),
            }
            for declaration in lesson.concepts:
                ref = normalize_course_concept_ref(declaration.ref)
                occurrence_count += 1
                if ref not in concepts_by_ref:
                    entry = catalog.get(ref, {})
                    concepts_by_ref[ref] = {
                        **_concept_ref_payload(ref, catalog),
                        "kind": entry.get("kind", ""),
                        "concept_sets": list(entry.get("concept_sets", [])),
                        "occurrences": [],
                    }
                concepts_by_ref[ref]["occurrences"].append(
                    {
                        "task_id": source.task_id,
                        "task_index": source.index,
                        "task_outcome": source.document.outcome,
                        "lesson": lesson_payload,
                    }
                )

    concepts = list(concepts_by_ref.values())
    matches = [
        payload
        for payload in concepts
        if _concept_matches(
            str(payload["ref"]),
            payload,
            query=query,
            skill_name=skill_name,
            skill_type=skill_type,
        )
    ]
    if query.strip():
        matches.sort(
            key=lambda item: (concept_match_priority(query, item["concept"], item["ref"]), item["concept"].casefold(), item["ref"])
        )
    start = _page_offset(offset)
    bounded_limit = _page_limit(limit)
    page = matches[start : start + bounded_limit]
    return {
        **_context_payload(course, workspace),
        "concept_count": len(concepts),
        "target_occurrence_count": occurrence_count,
        "match_count": len(matches),
        "concepts": page,
        "offset": start,
        "limit": bounded_limit,
        "returned": len(page),
        "has_more": start + len(page) < len(matches),
        "query": query.strip(),
        "skill_name": skill_name.strip(),
        "skill_type": skill_type.strip(),
    }


_TASKS_PAGE_DEFAULT = 25
_TASKS_PAGE_MAX = 200


def list_tasks(
    course: str,
    level: str = "",
    include_validation: bool = True,
    compact: bool = True,
    limit: int = _TASKS_PAGE_DEFAULT,
    offset: int = 0,
    track: str = "",
) -> TaskListResponse:
    """Return paged task summaries with material counts and optional validation counts."""
    logger.info(
        "tool list_tasks course=%s track=%s level=%s include_validation=%s compact=%s limit=%s offset=%s",
        course,
        track,
        level,
        include_validation,
        compact,
        limit,
        offset,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    sources = list(_task_sources(resolved))
    issue_payloads = (
        [_task_material_issue_payload(issue) for issue in validate_task_files(LevelView(resolved).context())] if include_validation else []
    )
    start = _page_offset(offset)
    bounded_limit = _page_limit(limit, default=_TASKS_PAGE_DEFAULT, max_limit=_TASKS_PAGE_MAX)
    page = sources[start : start + bounded_limit]
    loads = _source_target_loads(sources[0]) if sources else {}
    return {
        **_context_payload(course, workspace),
        "count": len(sources),
        "tasks": [
            _task_summary_payload(source, workspace, issue_payloads, compact=compact, include_validation=include_validation, loads=loads)
            for source in page
        ],
        "offset": start,
        "limit": bounded_limit,
        "returned": len(page),
        "has_more": start + len(page) < len(sources),
        "include_validation": include_validation,
        "compact": compact,
    }


def inspect_task_arc(course: str, level: str, task_id: str, track: str = "") -> TaskArcResponse:
    """Return one capability's authored lessons and compiled positions."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    sources = _task_sources(resolved)
    source = next((candidate for candidate in sources if candidate.task_id == task_id), None)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    schedule = compile_lesson_schedule(sources)
    return {
        **_context_payload(course, workspace),
        "task_id": task_id,
        "outcome": source.document.outcome,
        "document": task_document_payload(source.document),
        "compiled_lessons": [_scheduled_lesson_payload(item) for item in schedule if item.source.task_id == task_id],
    }


def inspect_lesson(
    course: str,
    level: str,
    lesson: LessonRefInput,
    track: str = "",
) -> LessonInspectResponse:
    """Return one lesson by stable semantic address with its compiled position."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    source, _ = resolve_lesson(_task_sources(resolved), address)
    scheduled = next((item for item in _schedule_for_level(resolved) if item.address == address), None)
    return {
        **_context_payload(course, workspace),
        "lesson": _lesson_payload(source, address),
        "address": lesson_ref.model_dump(exclude_none=True),
        "key": address.key,
        "schedule": _scheduled_lesson_payload(scheduled) if scheduled is not None else None,
    }


def inspect_lesson_readiness(
    course: str,
    level: str,
    lesson: LessonRefInput,
    track: str = "",
) -> LessonReadinessResponse:
    """Classify every concept used by a lesson against its compiled prerequisites."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    return {
        **_context_payload(course, workspace),
        **_lesson_readiness_payload(resolved, address),
    }


def inspect_task_design(course: str, level: str, task_id: str, track: str = "") -> TaskDesignResponse:
    """Return deterministic task-material design metrics, not qualitative audit judgment."""
    logger.info("tool inspect_task_design course=%s track=%s level=%s task_id=%s", course, track, level, task_id)
    workspace, resolved = _resolve_focus(course, level, track=track)
    source = _task_source_lookup(resolved, task_id)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    return {
        **_context_payload(course, workspace),
        "design": _inspect_task_design_payload(resolved, source),
    }


def _level_design_payload(
    level_dir: Path,
    *,
    validation: JSON | None = None,
    concept_catalog: dict[str, dict[str, Any]] | None = None,
    validation_scope: Literal["level", "affected_tasks"] = "level",
    _context: LevelContext | None = None,
    _sources: list[TaskSource] | None = None,
) -> JSON:
    sources = list(_task_sources(level_dir)) if _sources is None else _sources
    context = _context or resolve_level_context(level_dir)
    schedule = compile_lesson_schedule(sources, inventory=context.target_inventory)
    loads = lesson_target_loads(sources, inventory=context.target_inventory, prior_refs=prior_level_target_refs(level_dir))
    validation = validation or _validate_task_material_payload(level_dir)
    concept_catalog = concept_catalog or _target_concept_catalog(level_dir)
    issues_by_task: dict[str, list[JSON]] = {}
    for issue in validation.get("issues", []):
        details = issue.get("details") if isinstance(issue.get("details"), dict) else {}
        task_id = str(details.get("task_id") or (issue.get("subject_id") if issue.get("subject_type") == "task" else "") or "")
        if task_id:
            issues_by_task.setdefault(task_id, []).append(issue)
    validation_rule_counts: dict[str, int] = {}
    for issue in validation.get("issues", []):
        rule = str(issue.get("rule") or "unknown")
        validation_rule_counts[rule] = validation_rule_counts.get(rule, 0) + 1
    tasks: list[JSON] = []
    for source in sources:
        core = source.document.core_lesson
        scenarios = source.document.scenarios
        tasks.append(
            {
                "index": source.index,
                "task_id": source.task_id,
                "outcome": source.document.outcome,
                "core_target_count": loads[lesson_address(source, core).key].new_target_count if core is not None else 0,
                "core_target_load": loads[lesson_address(source, core).key].model_dump(mode="json") if core is not None else LessonTargetLoad().model_dump(mode="json"),
                "practice_lesson_types": [lesson.type for lesson in source.document.lessons if lesson.type in {"perform", "role_play"}],
                "scenario_learner_turn_counts": [
                    sum(turn.role.strip().casefold() == "learner" for turn in scenario.turns) for scenario in scenarios
                ],
                "communicative_expression_practice_gap_count": len(communicative_expression_practice_gaps(source, catalog=concept_catalog)),
                **({"validation_issue_count": len(issues_by_task.get(source.task_id, []))} if validation_scope == "level" else {}),
            }
        )
    return {
        "summary": {
            "task_count": len(sources),
            "lesson_count": len(schedule),
            "core_lesson_count": sum(lesson.lesson.type == "core" for lesson in schedule),
            "perform_lesson_count": sum(lesson.lesson.type == "perform" for lesson in schedule),
            "role_play_lesson_count": sum(lesson.lesson.type == "role_play" for lesson in schedule),
            "core_target_outlier_count": sum(task["core_target_count"] > 7 for task in tasks),
            "validation_status": validation["validation_status"],
            "validation_issue_count": validation["issue_count"],
            "validation_error_count": validation["error_count"],
            "validation_warning_count": validation["warning_count"],
            "validation_rule_counts": validation_rule_counts,
            "validation_scope": validation_scope,
        },
        "core_target_outliers": [task for task in tasks if task["core_target_count"] > 7],
        "tasks": tasks,
        "schedule": [_scheduled_lesson_payload(item, loads) for item in schedule],
    }


def inspect_level_design(course: str, level: str, track: str = "") -> LevelDesignResponse:
    """Inspect level-wide load, Perform support, and compiled schedule."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    context = resolve_level_context(resolved)
    sources = list(_task_sources(resolved))
    validation_issues = list(validate_task_files(context))
    validation_issues.extend(task_concept_load_issues(workspace.focus, sources, inventory=workspace.focus_view.context().target_inventory, prior_refs=prior_level_target_refs(workspace.focus_level_dir)))
    validation = _task_material_validation_payload(sources, validation_issues, include_issues=True)
    return {
        **_context_payload(course, workspace),
        "design": _level_design_payload(
            resolved,
            validation=validation,
            concept_catalog=build_context_concept_catalog(context),
        ),
    }


def get_task_authoring_context(
    course: str,
    level: str,
    task_id: str,
    track: str = "",
    include_document: bool = False,
    include_lesson_readiness: bool = False,
    include_design: bool = False,
    include_validation_issues: bool = False,
    include_audit_details: bool = False,
) -> TaskAuthoringContextResponse:
    """Return summary-first task authoring context; opt into expensive detail sections."""
    logger.info("tool get_task_authoring_context course=%s track=%s level=%s task_id=%s", course, track, level, task_id)
    workspace, resolved = _resolve_focus(course, level, track=track)
    source = _task_source_lookup(resolved, task_id)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    sources = _task_sources(resolved)
    lesson_addresses = [
        LessonAddress(
            task_id=source.task_id,
            type=lesson.type,
            name=lesson.name if lesson.type in {"listening", "video", "writing", "reading"} else "",
        )
        for lesson in source.document.lessons
    ]
    validation = _task_validation_payload(workspace, source.task_id, include_issues=include_validation_issues)
    related_check_ids = {
        check_id for ids in audit_checks.check_ids_for_task(workspace, workspace.focus, source.task_id).values() for check_id in ids
    }
    audit_status_records = _task_scope_audit_status_records(workspace, [source])
    audit_finding_issues = _task_scope_audit_finding_issues(workspace, [source])
    audit_status = _audit_status_value(_audit_status_debt_records(audit_status_records), audit_finding_issues)
    task_summary = _task_summary_payload(source, workspace, [], compact=False, include_validation=False)
    payload: JSON = {
        **_context_payload(course, workspace),
        "task": task_summary,
        "material_summary": {
            "lesson_count": len(source.document.lessons),
            "exercise_count": len(source.document.exercises),
            "scenario_count": len(source.document.scenarios),
        },
        "lesson_flow": [
            _scheduled_lesson_payload(item) for item in compile_lesson_schedule(sources) if item.source.task_id == source.task_id
        ],
        "validation": validation,
        "validation_status": validation["validation_status"],
        "audit_status": audit_status,
        "audit": {
            "needs_audit_count": sum(1 for record in audit_status_records if record.get("status") in {"not_checked", "stale"}),
            "finding_count": len(audit_finding_issues),
        },
        "detail_tools": {
            "task_arc": "inspect_task_arc",
            "lesson": "inspect_lesson",
            "lesson_readiness": "inspect_lesson_readiness",
            "design": "inspect_task_design",
            "health": "get_task_health",
            "validation_group": "inspect_validation_group",
        },
    }
    if include_document:
        task_summary["document"] = task_document_payload(source.document)
    if include_lesson_readiness:
        payload["lesson_readiness"] = [_lesson_readiness_payload(resolved, address) for address in lesson_addresses]
    if include_design:
        payload["design"] = _inspect_task_design_payload(resolved, source)
    if include_audit_details:
        payload["audit"]["statuses"] = audit_status_records
        payload["audit"]["findings"] = _findings_for_task_checks(resolved, source.task_id, related_check_ids)
    return payload


def find_available_concepts(
    course: str,
    level: str,
    before_lesson: LessonRefInput,
    query: str = "",
    skill_name: str = "",
    skill_type: str = "",
    availability: list[Literal["available_before", "schedulable_before", "unavailable"]] | None = None,
    limit: int = 20,
    track: str = "",
) -> AvailableConceptsResponse:
    """Search concepts by their availability before one compiled lesson."""
    logger.info(
        "tool find_available_concepts course=%s track=%s level=%s query=%s skill_name=%s skill_type=%s limit=%s",
        course,
        track,
        level,
        query,
        skill_name,
        skill_type,
        limit,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    lesson_ref = _coerce_lesson_ref(before_lesson)
    records, _ = _lesson_availability(resolved, lesson_ref.address())
    wanted = set(availability or ("available_before", "schedulable_before", "unavailable"))
    matches: list[JSON] = []
    for payload in records:
        ref = str(payload.get("ref") or "")
        if payload.get("availability") not in wanted:
            continue
        if _concept_matches(ref, payload, query=query, skill_name=skill_name, skill_type=skill_type):
            matches.append(payload)
    if query.strip():
        matches.sort(
            key=lambda item: (concept_match_priority(query, item["concept"], item["ref"]), item["concept"].casefold(), item["ref"])
        )
    sample_size = _sample_limit(limit)
    counts = {
        state: sum(1 for record in records if record.get("availability") == state)
        for state in ("available_before", "schedulable_before", "unavailable")
    }
    return {
        **_context_payload(course, workspace),
        "before_lesson": lesson_ref.model_dump(exclude_none=True),
        "availability_counts": counts,
        "match_count": len(matches),
        "concepts": matches[:sample_size],
        "omitted_count": max(0, len(matches) - sample_size),
        "limit": sample_size,
    }


def propose_concept_placement(
    course: str,
    level: str,
    concept_refs: list[str],
    task_id: str = "",
    limit: int = 5,
    track: str = "",
) -> ConceptPlacementResponse:
    """Propose transparent core, vocab-pack, downstream, or new-task placements without writing."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    normalized = list(dict.fromkeys(normalize_course_concept_ref(ref) for ref in concept_refs))
    if not normalized:
        return {**_context_payload(course, workspace), "ok": False, "validation_errors": ["concept_refs must not be empty"]}
    catalog = _target_concept_catalog(resolved)
    missing = [ref for ref in normalized if ref not in catalog]
    if missing:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"Unknown concept reference: {ref}" for ref in missing],
        }
    sources = list(_task_sources(resolved))
    if task_id:
        sources = [source for source in sources if source.task_id == task_id]
        if not sources:
            raise KeyError(f"BackgroundJob not found: {task_id}")
    skill_names = sorted({str(catalog[ref].get("skill") or "") for ref in normalized})
    score_by_task: dict[str, float] = {}
    for skill_name_value in skill_names:
        for candidate in _candidate_tasks_for_skill(resolved, skill_name_value, 30):
            candidate_id = str(candidate.get("task_id") or "")
            score_by_task[candidate_id] = score_by_task.get(candidate_id, 0.0) + float(candidate.get("score") or 0.0)
    all_lexical = all(catalog[ref].get("kind") == "lexical" for ref in normalized)
    candidates: list[JSON] = []
    for source in sources:
        recruited_by: list[JSON] = []
        for lesson in source.document.lessons:
            used_refs = set(normalized) & lesson_annotation_refs(lesson)
            if used_refs:
                recruited_by.append(
                    {
                        "lesson": {
                            "task_id": source.task_id,
                            "type": lesson.type,
                            **({"name": lesson.name} if lesson.type in {"listening", "video", "writing", "reading"} else {}),
                        },
                        "concept_refs": sorted(used_refs),
                    }
                )
        core = source.document.core_lesson
        if recruited_by:
            placement = "downstream_reuse"
            reason = "This task already recruits one or more proposed concepts in the listed lessons."
            recommended_tool = None
            suggested_lesson = None
        elif core is None or (workspace.focus_view.context().exercise_source == "course" and not core.exercises):
            placement = "core"
            reason = "This capability has no completed core lesson, so load-bearing concepts can be authored there."
            recommended_tool = "apply_set_core_lesson"
            suggested_lesson = {"task_id": source.task_id, "type": "core"}
        elif all_lexical and source.document.practice_lesson is not None:
            placement = "vocab_pack"
            reason = "Lexical range can be placed in a level Vocab Pack unlocked after this task."
            recommended_tool = "apply_upsert_vocab_pack"
            suggested_lesson = None
        else:
            placement = "core_or_new_task"
            reason = "Structural concepts must be load-bearing in a capability core; otherwise create a new task."
            recommended_tool = "apply_set_core_lesson or apply_create_task"
            suggested_lesson = {"task_id": source.task_id, "type": "core"}
        candidates.append(
            {
                "placement": placement,
                "task_id": source.task_id,
                "outcome": source.document.outcome,
                "score": round(score_by_task.get(source.task_id, 0.0), 2),
                "reason": reason,
                "suggested_lesson": suggested_lesson,
                "recommended_tool": recommended_tool,
                "recruited_by": recruited_by,
                "requires_judgment": placement in {"vocab_pack", "core_or_new_task"},
            }
        )
    candidates.sort(key=lambda item: (-float(item["score"]), str(item["task_id"])))
    return {
        **_context_payload(course, workspace),
        "ok": True,
        "concept_refs": normalized,
        "all_lexical": all_lexical,
        "candidates": candidates[: _sample_limit(limit, default=5, max_limit=25)],
        "new_task_option": {
            "placement": "new_task",
            "recommended_when": "The concepts imply a recognizable performance outcome not owned by an existing task.",
        },
    }


def find_missing_concepts(
    course: str,
    level: str,
    required_concepts: Annotated[list[str | ConceptSelectorInput], Field(min_length=1, max_length=1000)],
    query: str = "",
    skill_name: str = "",
    skill_type: str = "",
    limit: int = 50,
    offset: int = 0,
    track: str = "",
) -> wire.MissingConcepts:
    """Compare explicit requirements with scheduled targets without failing the batch.

    Resolved requirements are partitioned into covered and missing Concepts.
    Ambiguous or unmatched selectors are returned under ``unresolved`` with
    candidate Concept identities for explicit author judgment.
    """
    logger.info(
        "tool find_missing_concepts course=%s track=%s level=%s required_count=%s query=%s skill_name=%s skill_type=%s limit=%s offset=%s",
        course,
        track,
        level,
        len(required_concepts),
        query,
        skill_name,
        skill_type,
        limit,
        offset,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    _, _, state = _state_before_task(resolved)
    catalog = _target_concept_catalog(resolved)
    resolver = CourseConceptReferenceResolver(resolve_level_context(resolved).target_inventory)
    required_refs: list[str] = []
    unresolved: list[JSON] = []
    for index, value in enumerate(required_concepts):
        if isinstance(value, str):
            selector: str | dict[str, str] = value
        else:
            selector_input = value if isinstance(value, ConceptSelectorInput) else ConceptSelectorInput.model_validate(value)
            selector = selector_input.resolver_value()
        candidates = resolver.matching_candidates(selector)
        if len(candidates) != 1:
            unresolved.append(
                {
                    "index": index,
                    "selector": selector,
                    "reason": "ambiguous" if candidates else "no_match",
                    "candidates": [
                        _concept_ref_payload(candidate.ref, catalog)
                        for candidate in sorted(candidates, key=lambda candidate: candidate.ref)
                    ],
                }
            )
            continue
        ref = candidates[0].ref
        if ref not in required_refs:
            required_refs.append(ref)
    covered_refs = expand_same_identity_refs(set(state.introduced_concepts), catalog)
    required_covered_refs = [ref for ref in required_refs if ref in covered_refs]
    missing_refs = [ref for ref in required_refs if ref not in covered_refs]
    matches: list[JSON] = []
    for ref in missing_refs:
        payload = _concept_ref_payload(ref, catalog)
        if _concept_matches(ref, payload, query=query, skill_name=skill_name, skill_type=skill_type):
            matches.append(payload)
    if query.strip():
        matches.sort(
            key=lambda item: (concept_match_priority(query, item["concept"], item["ref"]), item["concept"].casefold(), item["ref"])
        )
    start = _page_offset(offset)
    bounded_limit = _page_limit(limit)
    page = matches[start : start + bounded_limit]
    covered_sample_limit = min(bounded_limit, 100)
    covered_sample = [_concept_ref_payload(ref, catalog) for ref in required_covered_refs[:covered_sample_limit]]
    unresolved_sample_limit = min(bounded_limit, 100)
    unresolved_sample = unresolved[:unresolved_sample_limit]
    return {
        **_context_payload(course, workspace),
        "selector_count": len(required_concepts),
        "required_count": len(required_refs),
        "resolved_count": len(required_refs),
        "covered_count": len(required_covered_refs),
        "missing_count": len(missing_refs),
        "unresolved_count": len(unresolved),
        "ambiguous_count": sum(1 for item in unresolved if item["reason"] == "ambiguous"),
        "no_match_count": sum(1 for item in unresolved if item["reason"] == "no_match"),
        "covered_concepts": covered_sample,
        "covered_concepts_omitted_count": len(required_covered_refs) - len(covered_sample),
        "unresolved": unresolved_sample,
        "unresolved_omitted_count": len(unresolved) - len(unresolved_sample),
        "match_count": len(matches),
        "missing_concepts": page,
        "concepts": page,
        "offset": start,
        "limit": bounded_limit,
        "returned": len(page),
        "has_more": start + len(page) < len(matches),
        "query": query.strip(),
        "skill_name": skill_name.strip(),
        "skill_type": skill_type.strip(),
    }


def list_open_task_candidates(
    course: str,
    level: str,
    before_task_id: str,
    limit: int = 5,
    concept_limit: int = 20,
    track: str = "",
) -> JSON:
    """Return a compact open-task planning window before a task position."""
    logger.info(
        "tool list_open_task_candidates course=%s track=%s level=%s before_task_id=%s limit=%s concept_limit=%s",
        course,
        track,
        level,
        before_task_id,
        limit,
        concept_limit,
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    before_task_ref, before_task_position, state = _state_before_task(resolved, before_task=before_task_id)
    repository = LevelRepository(resolved)
    tasks = [
        {
            "id": summary.task_id,
            "outcome": summary.outcome,
            "register": summary.register,
            "concept_refs": list(summary.concept_refs),
            "concept_skill_names": list(summary.concept_skill_names),
        }
        for summary in repository.task_summaries(required=True)
    ]
    inventory_skills = _inventory_skills(resolved)
    skill_index = {skill.get("name"): skill for skill in inventory_skills if isinstance(skill.get("name"), str)}
    candidate_limit = _sample_limit(limit, default=5, max_limit=25)
    per_task_concept_limit = _sample_limit(concept_limit, default=20, max_limit=100)
    open_tasks = open_task_window(
        [task for task in tasks if isinstance(task, dict)],
        skill_index,
        set(state.introduced_concepts),
        set(state.introduced_skills),
        [],
        max_open=candidate_limit,
    )
    candidates = []
    for open_task in open_tasks:
        concepts = list(open_task.candidate_concepts)
        candidates.append(
            {
                "task_id": open_task.task_context.task_id,
                "outcome": str(open_task.task_context.task_record.get("outcome", "")),
                "concept_skill_names": [str(skill.get("name", "")) for skill in open_task.task_context.concept_skills],
                "candidate_concepts": concepts[:per_task_concept_limit],
                "candidate_concept_count": len(concepts),
                "candidate_concept_omitted_count": max(0, len(concepts) - per_task_concept_limit),
            }
        )
    return {
        **_context_payload(course, workspace),
        "before_task": before_task_ref,
        "before_task_position": before_task_position,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "limit": candidate_limit,
        "concept_limit": per_task_concept_limit,
        "min_new_concepts": minimum_new_concepts_for_open_tasks(open_tasks) if open_tasks else 0,
        "max_new_concepts": 7 if open_tasks else 0,
    }


def validate_task_material(
    course: str, level: str = "", task_id: str = "", task_ids: list[str] | None = None, track: str = ""
) -> TaskValidationResponse:
    """Validate canonical task material for a level or one task."""
    logger.info(
        "tool validate_task_material course=%s track=%s level=%s task_id=%s task_ids=%s", course, track, level, task_id, len(task_ids or [])
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    material = _validate_task_material_payload(resolved, task_id=task_id, task_ids=task_ids)
    return {
        **_context_payload(course, workspace),
        **material,
    }


def validate_task_prerequisites(
    course: str, level: str = "", task_id: str = "", task_ids: list[str] | None = None, track: str = ""
) -> TaskValidationResponse:
    """Validate only task prerequisite/known-concept issues for a level or task."""
    logger.info(
        "tool validate_task_prerequisites course=%s track=%s level=%s task_id=%s task_ids=%s",
        course,
        track,
        level,
        task_id,
        len(task_ids or []),
    )
    workspace, resolved = _resolve_focus(course, level, track=track)
    prerequisites = _validate_task_prerequisites_payload(resolved, task_id=task_id, task_ids=task_ids)
    return {
        **_context_payload(course, workspace),
        **prerequisites,
    }


def validate_material_completeness(course: str, level: str = "", sample_limit: int = 10, track: str = "") -> MaterialCompletenessResponse:
    """Report summarized task-material completeness gaps for a level."""
    logger.info("tool validate_material_completeness course=%s track=%s level=%s sample_limit=%s", course, track, level, sample_limit)
    workspace, resolved = _resolve_focus(course, level, track=track)
    sample_size = max(0, min(int(sample_limit), 200))
    state = _task_state_payload(resolved)
    missing = [str(ref) for ref in state.get("missing_required_level_concepts", []) if isinstance(ref, str)]
    missing_material_tasks = _missing_task_material_records(resolved)
    missing_task_sample = [
        {
            "index": int(record["index"]),
            "task_id": str(record["task_id"]),
            "outcome": str(record["outcome"]),
        }
        for record in missing_material_tasks[:sample_size]
    ]
    concept_omitted_count = max(0, len(missing) - sample_size)
    task_omitted_count = max(0, len(missing_material_tasks) - sample_size)
    ok = not missing and not missing_material_tasks
    return {
        **_context_payload(course, workspace),
        "validation_status": "pass" if ok else "fail",
        "missing_required_level_concept_count": len(missing),
        "missing_required_level_concepts": missing[:sample_size],
        "missing_required_level_concept_omitted_count": concept_omitted_count,
        "missing_material_task_count": len(missing_material_tasks),
        "missing_material_tasks": missing_task_sample,
        "missing_material_task_omitted_count": task_omitted_count,
        "omitted_count": concept_omitted_count + task_omitted_count,
        "sample_limit": sample_size,
    }


def _severity_filter(value: str) -> str:
    key = value.strip().upper()
    if key in {Severity.ERROR, Severity.WARN, Severity.INFO}:
        return key
    return value.strip()


def check_course_health(
    course: str,
    level: str = "",
    track: str = "",
) -> CourseHealthResponse:
    """Return summary-only validation and audit health for the focused scope.

    Use ``list_validation_groups`` and ``inspect_validation_group`` for all
    rule, subject, blocker, and audit-check details.
    """
    logger.info("tool check_course_health course=%s track=%s level=%s", course, track, level)
    workspace = _resolve_course(course, level, track=track)
    static_issues = workspace.issues(scope="focus", include_persisted_audits=False)
    readiness = IssueSet.from_iterable(publication_readiness_issues(workspace.course_dir))
    validation_issues = static_issues | readiness
    audit_finding_issues = _audit_finding_issues(workspace, level_name=workspace.focus)
    checks_needing_audit = _checks_needing_audit_records(workspace, "", (workspace.focus,))
    actionable, coverage = split_linguistic_coverage(validation_issues)
    validation_issues = IssueSet.from_iterable(actionable)
    validation_summary = validation_issues.summary()
    validation_groups = _validation_issue_groups(validation_issues.sorted())
    return {
        **_context_payload(course, workspace),
        "validation_status": _health_status(validation_summary),
        "audit_status": _audit_status_value(_audit_status_debt_records(checks_needing_audit), audit_finding_issues),
        "validation_summary": validation_summary,
        "linguistic_coverage": coverage.model_dump(),
        "validation_group_count": len(validation_groups),
        "audit_debt": _checks_needing_audit_summary(checks_needing_audit),
        "audit_finding_count": len(audit_finding_issues),
        "detail_tools": {
            "groups": "list_validation_groups",
            "group_detail": "inspect_validation_group",
            "annotation_matches": "list_annotation_matches",
            "task": "get_task_health",
            "skill": "get_skill_health",
        },
    }


def list_validation_groups(
    course: str,
    level: str = "",
    rule: str = "",
    severity: str = "",
    track: str = "",
) -> ValidationGroupsResponse:
    """Return validation problem groups and separate linguistic coverage.

    Inspect coverage with detail_group_id and a task ID, or pack_detail_group_id
    and a vocabulary pack ID. Coverage is independent of semantic review.
    """
    logger.info(
        "tool list_validation_groups course=%s track=%s level=%s rule=%s severity=%s",
        course,
        track,
        level,
        rule,
        severity,
    )
    workspace = _resolve_course(course, level, track=track)
    issues = workspace.issues(scope="focus", include_persisted_audits=False) | IssueSet.from_iterable(
        publication_readiness_issues(workspace.course_dir)
    )
    actionable, coverage = split_linguistic_coverage(issues)
    # Coverage has an existing detail route, but is not a validation work item.
    issues = IssueSet.from_iterable(actionable)
    filtered_issues = _filter_issues(issues, rule=rule, severity=severity)
    sorted_issues = filtered_issues.sorted()
    validation_groups = _validation_issue_groups(sorted_issues)
    return {
        **_context_payload(course, workspace),
        "rule": rule.strip(),
        "severity": _severity_filter(severity),
        "summary": issues.summary(),
        "rule_counts": issues.rule_counts(),
        "linguistic_coverage": coverage.model_dump(),
        "filtered_summary": filtered_issues.summary(),
        "filtered_rule_counts": filtered_issues.rule_counts(),
        "groups": validation_groups,
        "count": len(validation_groups),
    }


def inspect_validation_group(
    course: str,
    level: str,
    group_id: str,
    subject: str = "",
    track: str = "",
    offset: int = 0,
    limit: int = 20,
) -> ValidationGroupResponse:
    """Return paginated issue bodies for one validation group.

    Large groups require a subject first. Follow next_offset after choosing a
    task to inspect every material field, including unchecked coverage details.
    """
    logger.info(
        "tool inspect_validation_group course=%s track=%s level=%s group_id=%s subject=%s",
        course,
        track,
        level,
        group_id,
        subject,
    )
    workspace = _resolve_course(course, level, track=track)
    group_key = group_id.strip()
    if group_key.startswith("validation|"):
        issues = workspace.issues(scope="focus", include_persisted_audits=False) | IssueSet.from_iterable(
            publication_readiness_issues(workspace.course_dir)
        )
        matches = [issue for issue in issues.sorted() if _validation_group_id(issue) == group_key]
        subject_filter = subject.strip().casefold()
        if subject_filter:
            matches = [issue for issue in matches if _issue_subject(issue)[1].casefold() == subject_filter]
        requires_subject = len(matches) > _VALIDATION_GROUP_BODY_MAX and not subject_filter
        start = _page_offset(offset)
        bounded_limit = _page_limit(limit, default=_VALIDATION_GROUP_BODY_MAX, max_limit=_VALIDATION_GROUP_BODY_MAX)
        shown = [] if requires_subject else matches[start:start + bounded_limit]
        omitted_count = max(0, len(matches) - len(shown))
        has_more = not requires_subject and start + len(shown) < len(matches)
        return {
            **_context_payload(course, workspace),
            "ok": True,
            "group_id": group_key,
            "kind": "validation_issue",
            "subject": subject.strip(),
            "count": len(matches),
            "issues": [_issue_to_payload(issue) for issue in shown],
            "issue_omitted_count": omitted_count,
            "offset": start,
            "limit": bounded_limit,
            "returned": len(shown),
            "has_more": has_more,
            "next_offset": start + len(shown) if has_more else None,
            "requires_subject": requires_subject,
            "sample_subjects": sorted({_issue_subject(issue)[1] for issue in matches})[:_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX],
        }

    raise ValueError(f"Unknown validation group id: {group_id}")


def get_task_health(
    course: str,
    level: str,
    task_id: str,
    track: str = "",
) -> TaskHealthResponse:
    """Return compact validation, audit freshness, and finding state for one task."""
    logger.info("tool get_task_health course=%s track=%s level=%s task_id=%s", course, track, level, task_id)
    workspace, resolved = _resolve_focus(course, level, track=track)
    source = _task_source_lookup(resolved, task_id)
    if source is None:
        raise KeyError(f"BackgroundJob not found: {task_id}")
    material = _validate_task_material_payload(resolved, task_ids=[source.task_id])
    prerequisites = _validate_task_prerequisites_payload(resolved, task_ids=[source.task_id])
    issues = _task_validation_issues(workspace, source.task_id)
    actionable, coverage = split_linguistic_coverage(issues)
    issues = IssueSet.from_iterable(actionable)
    issue_payloads = [_issue_to_payload(issue) for issue in issues.sorted()]
    summary = issues.summary()
    related_check_ids = audit_checks.check_ids_for_task(workspace, workspace.focus, source.task_id)
    check_id = related_check_ids["task"][0]
    flattened_check_ids = {related_id for ids in related_check_ids.values() for related_id in ids}
    audit_status_records = _task_scope_audit_status_records(workspace, [source])
    audit_finding_issues = _task_scope_audit_finding_issues(workspace, [source])
    audit_findings = _findings_for_task_checks(resolved, source.task_id, flattened_check_ids)
    return {
        **_context_payload(course, workspace),
        "validation_status": _health_status(summary),
        "audit_status": _audit_status_value(_audit_status_debt_records(audit_status_records), audit_finding_issues),
        "task": _task_summary_payload(source, workspace, [], compact=False, include_validation=False),
        "static_validation": {
            "linguistic_coverage": coverage.model_dump(),
            "summary": summary,
            "rule_counts": issues.rule_counts(),
            "issues": issue_payloads,
            "issue_count": len(issue_payloads),
        },
        "material_validation": _validation_counts(material),
        "prerequisite_validation": _validation_counts(prerequisites),
        "audit": {
            "check_id": check_id,
            "related_check_ids": related_check_ids,
            "needs_review_count": sum(1 for record in audit_status_records if record.get("status") in {"not_checked", "stale"}),
            "finding_count": len(audit_findings),
            "findings": audit_findings,
        },
    }


def get_skill_health(
    course: str,
    level: str,
    skill_name: str,
    track: str = "",
) -> JSON:
    """Return compact validation, audit freshness, and finding state for one skill."""
    logger.info("tool get_skill_health course=%s track=%s level=%s skill_name=%s", course, track, level, skill_name)
    workspace, resolved = _resolve_focus(course, level, track=track)
    record = _skill_lookup(resolved, skill_name)
    if record is None:
        raise KeyError(f"Skill not found: {skill_name}")
    issues = _filter_issues(
        workspace.issues(scope="focus", include_persisted_audits=False),
        skill_name=record.skill_name,
    )
    actionable, coverage = split_linguistic_coverage(issues)
    issues = IssueSet.from_iterable(actionable)
    issue_payloads = [_issue_to_payload(issue) for issue in issues.sorted()]
    summary = issues.summary()
    skill_key = str(record.skill.get("key") or "")
    if not skill_key:
        inventory = load_target_course_inventory(workspace.course_dir / "concepts.yaml").compile()
        skill_key = next((skill.key for skill in inventory.skills if skill.name == record.skill_name), record.skill_name)
    check_id = audit_checks.skill_check_id(skill_key)
    audit_status_records = _audit_status_for_check(workspace, workspace.focus, check_id)
    audit_finding_issues = _audit_finding_issues(workspace, level_name=workspace.focus, skill_name=record.skill_name)
    audit_findings = _findings_for_subject(resolved, skill_name=record.skill_name)
    dependents = _find_dependents(resolved, record.skill_name)
    dependent_tasks = dependents.get("tasks") if isinstance(dependents.get("tasks"), list) else []
    return {
        **_context_payload(course, workspace),
        "validation_status": _health_status(summary),
        "audit_status": _audit_status_value(_audit_status_debt_records(audit_status_records), audit_finding_issues),
        "skill": {
            "name": record.skill_name,
            "type": record.skill_type,
            "concept_count": len(_skill_concept_texts(record)),
        },
        "static_validation": {
            "linguistic_coverage": coverage.model_dump(),
            "summary": summary,
            "rule_counts": issues.rule_counts(),
            "issues": issue_payloads,
            "issue_count": len(issue_payloads),
        },
        "dependents": {
            "task_count": len(dependent_tasks),
            "tasks": dependent_tasks[:_VALIDATION_GROUP_SUBJECT_SAMPLE_MAX],
        },
        "audit": {
            "check_id": check_id,
            "needs_review_count": sum(1 for record in audit_status_records if record.get("status") in {"not_checked", "stale"}),
            "finding_count": len(audit_findings),
            "findings": audit_findings,
        },
    }


def apply_create_task(
    course: str,
    level: str,
    task: TaskCreateInput,
    before_task_id: str = "",
    after_task_id: str = "",
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Create a new task in tasks.yaml."""
    try:
        task_input = cast(TaskCreateInput, _coerce_tool_input(TaskCreateInput, task))
    except ValidationError as exc:
        return _validation_error_response(exc)
    logger.info(
        "tool apply_create_task course=%s track=%s level=%s task_id=%s before=%s after=%s",
        course,
        track,
        level,
        task_input.id,
        before_task_id,
        after_task_id,
    )
    if before_task_id and after_task_id:
        return {"ok": False, "validation_errors": ["Specify at most one of before_task_id or after_task_id"]}
    workspace = _resolve_course(course, level, track=track)
    canonical_before_task_id = before_task_id
    canonical_after_task_id = after_task_id
    anchor_task_id = before_task_id or after_task_id
    if anchor_task_id:
        anchor = _task_source_lookup(workspace.focus_level_dir, anchor_task_id)
        if anchor is None:
            return {
                **_context_payload(course, workspace),
                "ok": False,
                "validation_errors": [f"Anchor task '{anchor_task_id}' not found"],
            }
        if before_task_id:
            canonical_before_task_id = anchor.task_id
        else:
            canonical_after_task_id = anchor.task_id
    task_payload = _input_payload(TaskCreateInput, task_input)
    try:
        resolver = CourseConceptReferenceResolver(workspace.focus_view.context().target_inventory)
        task_payload = resolve_task_authoring_payload(task_payload, resolver)
    except ValueError as exc:
        return {"ok": False, "error_kind": "validation", "validation_errors": [str(exc)]}
    lessons = _assign_missing_exercise_ids(task_payload.get("lessons", []))
    operations: list[Operation] = [
        CreateTaskOp(
            task_id=task_input.id,
            outcome=task_input.outcome,
            level_outcome_refs=tuple(task_input.level_outcome_refs),
            register=task_input.register_,
            lessons=tuple(lessons),
        )
    ]
    if before_task_id or after_task_id:
        operations.append(
            MoveTaskOp(
                task_id=task_input.id,
                before=canonical_before_task_id,
                after=canonical_after_task_id,
            )
        )
    return _apply_operations(
        workspace,
        operations,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_rename_task(
    course: str,
    level: str,
    old_task_id: str,
    new_task_id: str,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Rename a task id, updating tasks.yaml and the task file."""
    logger.info(
        "tool apply_rename_task course=%s track=%s level=%s old_task_id=%s new_task_id=%s",
        course,
        track,
        level,
        old_task_id,
        new_task_id,
    )
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, old_task_id)
    if source is None:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"BackgroundJob '{old_task_id}' not found"],
        }
    return _apply_operation(
        workspace,
        RenameTaskOp(
            old_task_id=source.task_id,
            new_task_id=_canonical_new_task_id(source.task_id, new_task_id),
        ),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_set_task_outcome(
    course: str,
    level: str,
    task_id: str,
    outcome: str,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Replace a task's outcome string."""
    logger.info("tool apply_set_task_outcome course=%s track=%s level=%s task_id=%s", course, track, level, task_id)
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"BackgroundJob '{task_id}' not found"],
        }
    return _apply_operation(
        workspace,
        SetTaskOutcomeOp(task_id=source.task_id, outcome=outcome),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_set_concept_dose_override(
    course: str,
    level: str,
    task_id: str,
    override: ConceptDoseOverride | None,
    lesson_type: Literal["task", "core"] = "task",
    lesson_name: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Set custom target-count bounds with a reason; null clears them. Lesson bounds supersede task bounds."""
    try:
        operation = SetConceptDoseOverrideOp.from_args({
            "task_id": task_id, "override": _input_payload(ConceptDoseOverride, override) if override is not None else None,
            "lesson_type": lesson_type, "lesson_name": lesson_name,
        })
    except ValueError as exc:
        return {"ok": False, "validation_errors": [str(exc)]}
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {"ok": False, "validation_errors": [f"Task '{task_id}' not found"]}
    return _apply_operation(workspace, operation)


def apply_set_task_register(
    course: str,
    level: str,
    task_id: str,
    register: TaskRegister,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Set task register metadata; preserve outcomes and complete lesson material.

    This does not rewrite dialogue or override an explicit Role Play register.
    Review those separately for consistency with the selected task register.
    """
    try:
        operation = SetTaskRegisterOp.from_args({"task_id": task_id, "register": register})
    except ValueError as exc:
        return {"ok": False, "validation_errors": [str(exc)]}
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {"ok": False, "validation_errors": [f"Task '{task_id}' not found"]}
    return _apply_operation(
        workspace,
        SetTaskRegisterOp(task_id=source.task_id, register=operation.register),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_set_level_outcomes(
    course: str,
    level: str,
    outcomes: list[LevelOutcome],
    skip_audit: bool = False,
    track: str = "",
) -> TaskMutationResponse:
    """Replace one level's typed Outcomes while preserving its other criteria."""
    try:
        typed_outcomes = tuple(LevelOutcome.model_validate(outcome) for outcome in outcomes)
    except ValidationError as exc:
        return _validation_error_response(exc)
    workspace = _resolve_course(course, level, track=track)
    return _apply_operation(
        workspace,
        SetLevelOutcomesOp(outcomes=typed_outcomes, level=level),
        skip_audit=skip_audit,
    )


def apply_update_level_criteria(
    course: str,
    level: str,
    criteria: wire.Criteria,
    skip_audit: bool = False,
    track: str = "",
) -> TaskMutationResponse:
    """Update supplied level criteria fields; preserve omitted fields and Outcomes.

    Lists replace only the supplied field. Outcome changes must preserve all
    existing task references. Use get_level_criteria to inspect the result.
    """
    try:
        raw_criteria = criteria.model_dump(mode="python", exclude_unset=True) if isinstance(criteria, BaseModel) else criteria
        patch = LevelCriteriaPatch.model_validate(raw_criteria)
    except ValidationError as exc:
        return _validation_error_response(exc)
    workspace = _resolve_course(course, level, track=track)
    return _apply_operation(
        workspace,
        UpdateLevelCriteriaOp(criteria=patch, level=level),
        skip_audit=skip_audit,
    )


def apply_set_task_level_outcomes(
    course: str,
    level: str,
    task_id: str,
    level_outcome_refs: list[str],
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Replace one task's references to Outcomes defined by its level."""
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"BackgroundJob '{task_id}' not found"],
        }
    return _apply_operation(
        workspace,
        SetTaskLevelOutcomesOp(
            task_id=source.task_id,
            level_outcome_refs=tuple(level_outcome_refs),
            level=level,
        ),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_set_integrative_lesson_modalities(
    course: str,
    level: str,
    task_id: str,
    modalities: list[IntegrativeLessonModality],
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Replace the valid modalities of one task's Perform or Role Play lesson."""
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"BackgroundJob '{task_id}' not found"],
        }
    return _apply_operation(
        workspace,
        SetIntegrativeLessonModalitiesOp(
            task_id=source.task_id,
            modalities=tuple(modalities),
            level=level,
        ),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_delete_task(
    course: str,
    level: str,
    task_id: str,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Delete a task from tasks.yaml."""
    logger.info("tool apply_delete_task course=%s track=%s level=%s task_id=%s", course, track, level, task_id)
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    if source is None:
        return {
            **_context_payload(course, workspace),
            "ok": False,
            "validation_errors": [f"BackgroundJob '{task_id}' not found"],
        }
    return _apply_operation(
        workspace,
        DeleteTaskOp(task_id=source.task_id),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def _input_payload(model: type[ToolInput], value: Any) -> dict[str, Any]:
    coerced = _coerce_tool_input(model, value)
    return coerced.model_dump(exclude_unset=True, exclude_none=True, by_alias=True)


def _new_dialogue_errors(
    before: list[ValidationIssue], after: list[ValidationIssue], unchanged_turns: set[int], *,
    changed_listening: str | None = None, unchanged_cues: frozenset[str] = frozenset(),
) -> list[ValidationIssue]:
    """Retain identical closure debt on material unaffected by a single dialogue edit."""
    def identity(issue: ValidationIssue):
        address = (issue.details or {}).get("address")
        if not issue.rule.startswith("task-derivation-"):
            return None
        if not address:
            # The introduction planner also reports per-exercise failures. These
            # units are unchanged when the edit only replaces dialogue material.
            details = issue.details or {}
            if not details.get("exercise_id") or details.get("lesson_type") != "core":
                return None
        elif changed_listening is None:
            if address["lesson_type"] == "perform" and address.get("turn_index") not in unchanged_turns:
                return None
        elif (address["lesson_type"] == "listening" and address.get("lesson_name") == changed_listening
              and address.get("cue_id") not in unchanged_cues):
            return None
        return (issue.rule, issue.location, issue.message, json.dumps(issue.details, sort_keys=True))

    remaining = Counter(key for issue in before if issue.severity == Severity.ERROR
                        and (key := identity(issue)) is not None)
    errors = []
    for issue in after:
        key = identity(issue)
        if remaining[key]:
            remaining[key] -= 1
        else:
            errors.append(issue)
    return errors


def _apply_edit_task_patch(
    course: str,
    level: str,
    task_id: str,
    patch_payload: dict[str, Any],
    *,
    skip_audit: bool,
    track: str,
    auto_annotate: bool = False,
    refactor_id: str = "",
    refactor_operation: str = "replace_task_lessons",
) -> JSON:
    workspace, resolved = _resolve_focus(course, level, track=track)
    refactor = _task_refactor_session(workspace, refactor_id)
    repo = LevelRepository(resolved)
    source = _task_source_lookup(resolved, task_id)
    if source is None:
        return {"ok": False, "validation_errors": [f"BackgroundJob '{task_id}' not found"]}
    canonical_task_id = source.task_id
    task = source.document
    updated = task_document_payload(task)
    updated.update(patch_payload)
    material_patch = "lessons" in patch_payload
    if material_patch:
        preserve_lesson_overrides(task, updated["lessons"])
        preserve_exercise_occurrences(task, updated["lessons"])
        try:
            inventory = resolve_level_context(resolved).target_inventory
            updated = resolve_task_authoring_payload(updated, CourseConceptReferenceResolver(inventory))
        except ValueError as exc:
            return {
                **_context_payload(course, workspace),
                "ok": False,
                "error_kind": "validation",
                "validation_status": "fail",
                "audit_status": "not_checked",
                "validation_errors": [{"path": "lessons", "type": "value_error", "message": str(exc)}],
            }
    annotation_report: dict[str, Any] | None = None
    if material_patch and auto_annotate:
        try:
            updated, annotation_report = annotate_missing_task_material_fields(LevelView(resolved).context(), updated)
            inventory = resolve_level_context(resolved).target_inventory
            updated = resolve_task_authoring_payload(updated, CourseConceptReferenceResolver(inventory))
        except Exception as exc:
            return {
                **_context_payload(course, workspace),
                "ok": False,
                "validation_status": "fail",
                "audit_status": "not_checked",
                "annotation_status": "failed",
                "annotation_report": {
                    "enabled": True,
                    "filled_count": 0,
                    "skipped_count": 0,
                    "error_count": 1,
                    "filled": [],
                    "skipped": [],
                    "errors": [{"message": str(exc)}],
                },
                "validation_errors": [],
            }
    try:
        document = TaskDocument.model_validate(updated)
    except ValidationError as exc:
        return {**_context_payload(course, workspace), **_validation_error_response(exc)}
    retained_closure_errors = 0
    if material_patch:
        validation_issues = validate_task_files(
            LevelView(resolved).context(),
            task_ids=[canonical_task_id],
            task_document_overrides={canonical_task_id: document},
        )
        all_validation_errors = [issue for issue in validation_issues if issue.severity == Severity.ERROR]
        deferred_validation_errors = (
            [
                issue for issue in all_validation_errors
                if issue.rule in {
                    "task-practice-missing",
                    "task-communicative-expression-practice-missing",
                    "task-core-concept-dose",
                }
            ]
            if refactor is not None
            else []
        )
        validation_errors = [issue for issue in all_validation_errors if issue not in deferred_validation_errors]
        if validation_errors and refactor_operation == "set_perform_lesson":
            previous = next((lesson for lesson in task.lessons if lesson.type == "perform"), None)
            current = next((lesson for lesson in document.lessons if lesson.type == "perform"), None)
            prior_lessons = [lesson for lesson in task.lessons if lesson.type != "perform"]
            other_lessons = [lesson for lesson in document.lessons if lesson.type != "perform"]
            if previous and current and prior_lessons == other_lessons:
                unchanged_turns = {i for i, (a, b) in enumerate(zip(previous.scenario.turns, current.scenario.turns))
                                   if a == b}
                baseline = validate_task_files(LevelView(resolved).context(), task_ids=[canonical_task_id])
                blocking = _new_dialogue_errors(baseline, validation_errors, unchanged_turns)
                retained_closure_errors = len(validation_errors) - len(blocking)
                validation_errors = blocking
        if validation_errors and refactor_operation in {"set_reading_lesson", "set_writing_lesson", "set_role_play_lesson"}:
            # These lessons do not introduce Concepts. An in-place edit can
            # retain identical closure findings in other, untouched lessons.
            def lesson_key(lesson):
                return lesson.type, getattr(lesson, "name", "") or ""

            if list(map(lesson_key, task.lessons)) == list(map(lesson_key, document.lessons)):
                unchanged_lessons = {lesson_key(old) for old, new in zip(task.lessons, document.lessons) if old == new}
                unchanged = frozenset(location for location in _addressed_material(task, level)
                                      if (location.lesson_type, location.lesson_name) in unchanged_lessons)
                if unchanged:
                    baseline = validate_task_files(LevelView(resolved).context(), task_ids=[canonical_task_id])
                    blocking = _downstream_lesson_errors(baseline, validation_errors, downstream=(),
                                                         edited=(canonical_task_id,), unchanged=unchanged)
                    retained_closure_errors = len(validation_errors) - len(blocking)
                    validation_errors = blocking
        if validation_errors and refactor_operation == "set_listening_lesson":
            # A Listening edit can only retain existing findings if the other
            # lessons and their teaching order are identical.
            if len(task.lessons) == len(document.lessons):
                differences = [(a, b) for a, b in zip(task.lessons, document.lessons) if a != b]
                if len(differences) == 1:
                    old, new = differences[0]
                    if old.type == new.type == "listening" and old.name == new.name:
                        old_cues = {cue.id: cue for cue in old.cues}
                        untouched = frozenset(cue.id for cue in new.cues if old_cues.get(cue.id) == cue)
                        baseline = validate_task_files(LevelView(resolved).context(), task_ids=[canonical_task_id])
                        blocking = _new_dialogue_errors(baseline, validation_errors, set(),
                                                        changed_listening=new.name, unchanged_cues=untouched)
                        retained_closure_errors = len(validation_errors) - len(blocking)
                        validation_errors = blocking
        annotation_errors = (annotation_report or {}).get("errors") or []
        if validation_errors or annotation_errors:
            return {
                **_context_payload(course, workspace),
                "ok": False,
                "validation_status": "fail" if validation_errors else "pass",
                "audit_status": "not_checked",
                "annotation_status": _annotation_status(annotation_report),
                "annotation_report": annotation_report,
                "validation_errors": [_issue_to_payload(issue) for issue in validation_errors],
            }
    try:
        repo.save_task_file_document(document)
    except ValidationError as exc:
        return {**_context_payload(course, workspace), **_validation_error_response(exc)}
    fresh_workspace = CourseWorkspace(workspace.course_dir, focus=workspace.focus, language=workspace.language)
    affected_checks = {
        "task": {audit_checks.task_check_id(fresh_workspace.focus, canonical_task_id)},
        "level": {audit_checks.level_check_id(fresh_workspace.focus)},
        "course": {audit_checks.course_check_id()},
    }
    if refactor is not None:
        refactor = task_refactors.record_operation(
            fresh_workspace.course_dir,
            refactor,
            operation_name=refactor_operation,
            task_ids={canonical_task_id},
            requires_arc_audit=True,
            affected_checks=affected_checks,
        )
    audit = _run_auto_audit(
        fresh_workspace,
        affected_checks,
        skip_audit=skip_audit or refactor is not None,
    )
    payload: JSON = {
        **_context_payload(course, workspace),
        "ok": True,
        "summary": f"edit_task: '{canonical_task_id}'",
        "changed_count": 1,
        "annotation_status": _annotation_status(annotation_report),
        "annotation_report": annotation_report,
        "audit": _audit_payload(fresh_workspace, audit),
        **_audit_run_status_payload(audit, affected_checks),
    }
    if refactor is not None:
        payload["refactor"] = _task_refactor_payload(refactor)
    if material_patch and deferred_validation_errors:
        payload["deferred_validation"] = {
            "issue_count": len(deferred_validation_errors),
            "rule_counts": IssueSet.from_iterable(deferred_validation_errors).rule_counts(),
            "review_at": ["get_task_refactor_status", "finalize_task_refactor"],
        }
    if retained_closure_errors:
        payload["validation_status"] = "existing_closure_errors"
        payload["validation_error_count"] = retained_closure_errors
    return payload


def _apply_target_mutation(
    workspace: CourseWorkspace,
    operation: Operation,
    *,
    addresses: list[LessonAddress],
    task_ids: list[str],
    skip_audit: bool,
    exercise_id: str = "",
    refactor_id: str = "",
) -> JSON:
    preflight = operation.validate(workspace)
    if preflight:
        return {**_context_payload("", workspace), "ok": False, "validation_errors": preflight}
    level_dir = workspace.focus_level_dir
    before_lessons = [_lesson_target_stats(level_dir, address) for address in addresses]
    before_exercise = _exercise_target_stats(level_dir, addresses[0], exercise_id) if exercise_id else None
    before_validation = _task_validation_snapshots(workspace, task_ids)
    result = _apply_operation(workspace, operation, skip_audit=skip_audit, refactor_id=refactor_id)
    if not result.get("ok"):
        return result
    fresh_workspace = CourseWorkspace(workspace.course_dir, focus=workspace.focus, language=workspace.language)
    fresh_level_dir = fresh_workspace.focus_level_dir
    after_lessons = [_lesson_target_stats(fresh_level_dir, address) for address in addresses]
    after_exercise = _exercise_target_stats(fresh_level_dir, addresses[0], exercise_id) if exercise_id else None
    lesson_changes = [
        {
            "lesson": {
                "task_id": address.task_id,
                "type": address.type,
                **({"name": address.name} if address.name else {}),
            },
            "before": before,
            "after": after,
        }
        for address, before, after in zip(addresses, before_lessons, after_lessons, strict=True)
    ]
    exercise_change = (
        {"lesson": lesson_changes[0]["lesson"], "before": before_exercise, "after": after_exercise}
        if before_exercise is not None and after_exercise is not None
        else None
    )
    return _compact_target_mutation_result(
        result,
        before_validation=before_validation,
        after_validation=_task_validation_snapshots(fresh_workspace, task_ids),
        lesson_changes=lesson_changes,
        exercise_change=exercise_change,
    )


def _resolve_target_refs(workspace: CourseWorkspace, refs: list[str] | tuple[str, ...], *, _resolver=None) -> tuple[str, ...]:
    resolver = _resolver or CourseConceptReferenceResolver(workspace.focus_view.context().target_inventory)
    return tuple(resolver.resolve(ref) for ref in refs)


def apply_update_lesson_targets(
    course: str,
    level: str,
    lesson: LessonRefInput,
    add_target_refs: list[str] | None = None,
    remove_target_refs: list[str] | None = None,
    insert_after_ref: str | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Add or remove an ordered block of teaching targets on one lesson."""
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    workspace = _resolve_course(course, level, track=track)
    try:
        add_refs = _resolve_target_refs(workspace, add_target_refs or [])
        remove_refs = _resolve_target_refs(workspace, remove_target_refs or [])
        after_ref = _resolve_target_refs(workspace, [insert_after_ref])[0] if insert_after_ref else ""
    except ValueError as exc:
        return {"ok": False, "error_kind": "validation", "validation_errors": [str(exc)]}
    operation = UpdateLessonTargetsOp(
        task_id=address.task_id,
        lesson_type=address.type,
        lesson_name=address.name,
        add_target_refs=add_refs,
        remove_target_refs=remove_refs,
        insert_after_ref=after_ref,
        level=level,
    )
    logger.info(
        "tool apply_update_lesson_targets course=%s track=%s level=%s lesson=%s add=%s remove=%s",
        course,
        track,
        level,
        address.key,
        len(operation.add_target_refs),
        len(operation.remove_target_refs),
    )
    return _apply_target_mutation(
        workspace,
        operation,
        addresses=[address],
        task_ids=[address.task_id],
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_move_lesson_targets(
    course: str,
    level: str,
    from_lesson: LessonRefInput,
    to_lesson: LessonRefInput,
    target_refs: list[str],
    insert_after_ref: str | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Atomically transfer ordered teaching-target ownership between two lessons."""
    source_ref = _coerce_lesson_ref(from_lesson)
    destination_ref = _coerce_lesson_ref(to_lesson)
    source = source_ref.address()
    destination = destination_ref.address()
    workspace = _resolve_course(course, level, track=track)
    try:
        resolved_refs = _resolve_target_refs(workspace, target_refs)
        after_ref = _resolve_target_refs(workspace, [insert_after_ref])[0] if insert_after_ref else ""
    except ValueError as exc:
        return {"ok": False, "error_kind": "validation", "validation_errors": [str(exc)]}
    operation = MoveLessonTargetsOp(
        from_task_id=source.task_id,
        from_lesson_type=source.type,
        from_lesson_name=source.name,
        to_task_id=destination.task_id,
        to_lesson_type=destination.type,
        to_lesson_name=destination.name,
        target_refs=resolved_refs,
        insert_after_ref=after_ref,
        level=level,
    )
    logger.info(
        "tool apply_move_lesson_targets course=%s track=%s level=%s from=%s to=%s count=%s",
        course,
        track,
        level,
        source.key,
        destination.key,
        len(target_refs),
    )
    return _apply_target_mutation(
        workspace,
        operation,
        addresses=[source, destination],
        task_ids=list(operation.task_ids),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def _canonical_batch_task_id(workspace: CourseWorkspace, task_id: str, *, _sources=None) -> str:
    source = _task_source_lookup(workspace.focus_level_dir, task_id, _sources=_sources)
    if source is None:
        raise ValueError(f"BackgroundJob '{task_id}' not found")
    return source.task_id


def _batch_lesson_address(workspace: CourseWorkspace, lesson: LessonRefInput, *, _sources=None) -> LessonAddress:
    address = lesson.address()
    return LessonAddress(
        task_id=_canonical_batch_task_id(workspace, address.task_id, _sources=_sources),
        type=address.type,
        name=address.name,
    )


def _stable_exercise_payload(exercise: TaskExerciseInput, *, field: str) -> dict[str, Any]:
    payload = exercise.root.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
    if not str(payload.get("id") or "").strip():
        raise ValueError(f"{field} requires a stable exercise id for staged preview/apply")
    return payload


def _stable_task_lesson_payloads(
    workspace: CourseWorkspace,
    task_id: str,
    lessons: list[TaskLessonInput | ExistingTaskLessonInput],
    *, _sources=None, _resolver=None,
) -> tuple[dict[str, Any], ...]:
    source = _task_source_lookup(workspace.focus_level_dir, task_id, _sources=_sources)
    if source is None:
        raise ValueError(f"BackgroundJob '{task_id}' not found")
    current_lessons = task_document_payload(source.document)["lessons"]
    payloads = []
    retained: set[int] = set()
    for lesson in lessons:
        if isinstance(lesson, ExistingTaskLessonInput):
            if lesson.index >= len(current_lessons) or lesson.index in retained:
                raise ValueError("Existing lesson index is missing or duplicated")
            retained.add(lesson.index)
            payloads.append(current_lessons[lesson.index])
        else:
            payloads.append(lesson.model_dump(mode="json", by_alias=True, exclude_none=True))
    for lesson in payloads:
        for exercise in lesson.get("exercises", []):
            if not str(exercise.get("id") or "").strip():
                raise ValueError("replace_task_lessons requires stable IDs on every Core exercise")
    task_payload = task_document_payload(source.document)
    task_payload["lessons"] = payloads
    resolver = _resolver or CourseConceptReferenceResolver(workspace.focus_view.context().target_inventory)
    resolved = resolve_task_authoring_payload(task_payload, resolver)
    return tuple(dict(lesson) for lesson in resolved["lessons"])


def _compile_refactor_batch_operations(
    workspace: CourseWorkspace,
    inputs: list[RefactorBatchOperationInput],
    *,
    preparing: bool = False,
) -> list[Operation]:
    # Compile all handles against one immutable source/inventory snapshot.
    sources = _task_sources(workspace.focus_level_dir)
    resolver = CourseConceptReferenceResolver(workspace.focus_view.context().target_inventory)

    def canonical(task_id):
        return _canonical_batch_task_id(workspace, task_id, _sources=sources)

    created: set[str] = set()

    def material_destination(task_id: str) -> str:
        # Analysis and media have separate preparation handles. Only a fully
        # qualified ID can refer to a pending task. Combined preview and apply
        # require the exact creation to precede this edit in the same batch.
        if task_id in created:
            return task_id
        if preparing and "." in task_id and task_id.rsplit(".", 1)[1] and any(
            task_id.rsplit(".", 1)[0] == source.task_id.rsplit(".", 1)[0] for source in sources
        ):
            return task_id
        return canonical(task_id)

    def batch_address(lesson):
        return _batch_lesson_address(workspace, lesson, _sources=sources)

    def resolve_refs(refs):
        return _resolve_target_refs(workspace, refs, _resolver=resolver)

    operations: list[Operation] = []
    for item in inputs:
        if isinstance(item, BatchSetTaskOutcomeInput):
            operations.append(
                SetTaskOutcomeOp(
                    task_id=canonical(item.task_id),
                    outcome=item.outcome.strip(),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchSetTaskLevelOutcomesInput):
            operations.append(
                SetTaskLevelOutcomesOp(
                    task_id=canonical(item.task_id),
                    level_outcome_refs=tuple(item.level_outcome_refs),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchSetIntegrativeLessonModalitiesInput):
            operations.append(
                SetIntegrativeLessonModalitiesOp(
                    task_id=canonical(item.task_id),
                    modalities=tuple(item.modalities),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchMoveTaskInput):
            operations.append(
                MoveTaskOp(
                    task_id=canonical(item.task_id),
                    before=canonical(item.before_task_id) if item.before_task_id else "",
                    after=canonical(item.after_task_id) if item.after_task_id else "",
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchUpdateLessonTargetsInput):
            address = batch_address(item.lesson)
            operations.append(
                UpdateLessonTargetsOp(
                    task_id=address.task_id,
                    lesson_type=address.type,
                    lesson_name=address.name,
                    add_target_refs=resolve_refs(item.add_target_refs),
                    remove_target_refs=resolve_refs(item.remove_target_refs),
                    insert_after_ref=(resolve_refs([item.insert_after_ref])[0] if item.insert_after_ref else ""),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchMoveLessonTargetsInput):
            source = batch_address(item.from_lesson)
            destination = batch_address(item.to_lesson)
            operations.append(
                MoveLessonTargetsOp(
                    from_task_id=source.task_id,
                    from_lesson_type=source.type,
                    from_lesson_name=source.name,
                    to_task_id=destination.task_id,
                    to_lesson_type=destination.type,
                    to_lesson_name=destination.name,
                    target_refs=resolve_refs(item.target_refs),
                    insert_after_ref=(resolve_refs([item.insert_after_ref])[0] if item.insert_after_ref else ""),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchUpdateExerciseTargetsInput):
            address = batch_address(item.lesson)
            operations.append(
                UpdateExerciseTargetsOp(
                    task_id=address.task_id,
                    lesson_type=address.type,
                    lesson_name=address.name,
                    exercise_id=item.exercise_id.strip(),
                    add_target_refs=resolve_refs(item.add_target_refs),
                    remove_target_refs=resolve_refs(item.remove_target_refs),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchAddLessonExerciseInput):
            address = batch_address(item.lesson)
            operations.append(
                AddLessonExerciseOp(
                    task_id=address.task_id,
                    lesson_type=address.type,
                    lesson_name=address.name,
                    exercise=_stable_exercise_payload(item.exercise, field="add_lesson_exercise"),
                    insert_after_exercise_id=(item.insert_after_exercise_id or "").strip(),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchReplaceLessonExerciseInput):
            address = batch_address(item.lesson)
            operations.append(
                ReplaceLessonExerciseOp(
                    task_id=address.task_id,
                    lesson_type=address.type,
                    lesson_name=address.name,
                    exercise_id=item.exercise_id.strip(),
                    exercise=item.exercise.root.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchReorderLessonExerciseInput):
            address = batch_address(item.lesson)
            operations.append(
                ReorderLessonExerciseOp(
                    task_id=address.task_id,
                    lesson_type=address.type,
                    lesson_name=address.name,
                    exercise_id=item.exercise_id.strip(),
                    before_exercise_id=(item.before_exercise_id or "").strip(),
                    after_exercise_id=(item.after_exercise_id or "").strip(),
                    level=workspace.focus,
                )
            )
        elif isinstance(item, BatchReplaceTaskLessonsInput):
            task_id = canonical(item.task_id)
            operations.append(
                ReplaceTaskLessonsOp(
                    task_id=task_id,
                    lessons=_stable_task_lesson_payloads(workspace, task_id, item.lessons, _sources=sources, _resolver=resolver),
                    level=workspace.focus,
                    retained_indices=tuple(
                        index for index, lesson in enumerate(item.lessons) if isinstance(lesson, ExistingTaskLessonInput)
                    ),
                )
            )
        elif isinstance(item, BatchSetTextAnalysisInput):
            if item.location.level != workspace.focus:
                raise ValueError("Text location level differs from the refactor level")
            location = item.location
            if not location.pack_id:
                location = location.model_copy(update={"task_id": material_destination(location.task_id)})
            operations.append(SetRefactorTextAnalysisOp(location, item.analysis, item.reason))
        elif isinstance(item, BatchSetExerciseOccurrencesInput):
            address = batch_address(item.lesson)
            operations.append(SetExerciseOccurrencesOp(
                task_id=address.task_id, lesson_type=address.type, lesson_name=address.name,
                exercise_id=item.exercise_id, concept_occurrences=tuple(
                    occurrence.model_copy(update={"concept_ref": resolve_refs([occurrence.concept_ref])[0]})
                    for occurrence in item.concept_occurrences
                ), level=workspace.focus,
            ))
        elif isinstance(item, BatchSetTurnOccurrencesInput):
            operations.append(SetTurnOccurrencesOp(
                task_id=canonical(item.task_id),
                turn_index=item.turn_index, field=item.field, expected_text=item.expected_text,
                concept_occurrences=tuple(
                    occurrence.model_copy(update={"concept_ref": resolve_refs([occurrence.concept_ref])[0]})
                    for occurrence in item.concept_occurrences
                ), level=workspace.focus,
            ))
        elif isinstance(item, BatchCreateTaskInput):
            task = item.task
            payload = resolve_task_authoring_payload(_input_payload(TaskCreateInput, task), resolver)
            lessons = _assign_missing_exercise_ids(payload.get("lessons", []))
            operations.append(CreateTaskOp(
                task_id=task.id, outcome=task.outcome, level_outcome_refs=tuple(task.level_outcome_refs),
                register=task.register_, lessons=tuple(lessons), level=workspace.focus,
            ))
            operations.append(MoveTaskOp(task_id=task.id, after=canonical(item.after_task_id), level=workspace.focus))
            created.add(task.id)
        elif isinstance(item, BatchUpsertVocabPackInput):
            # A new task can be an anchor. The operation checks the exact ID
            # against the staged order, after preceding handles have run.
            operations.append(UpsertVocabPackOp(
                pack_id=item.pack_id, title=str(item.title), topic=item.topic,
                category=item.category, priority=item.priority, after_task=item.after_task,
                concepts=tuple(item.concepts), slot_refs=tuple(item.slot_refs), introduction=item.introduction,
                exercises=tuple(ex.model_dump(mode="json", exclude_none=True, exclude_unset=True) for ex in item.exercises),
                level=workspace.focus,
            ))
        elif isinstance(item, BatchRemoveVocabPackInput):
            operations.append(RemoveVocabPackOp(pack_id=item.pack_id, level=workspace.focus))
        elif isinstance(item, BatchReplaceMediaLessonInput):
            operations.append(ReplaceMediaLessonOp(
                task_id=material_destination(item.task_id),
                lesson_index=item.lesson_index,
                lesson=item.lesson.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True),
                level=workspace.focus,
                insert=item.insert,
            ))
        elif isinstance(item, BatchRehomeTargetsInput):
            source = batch_address(item.from_lesson)
            destination = batch_address(item.to_lesson)
            presentations = []
            for presentation in item.destination_presentations:
                payload = presentation.model_dump(mode="json", exclude_none=True, exclude_unset=True)
                if not str(payload.get("id") or "").strip():
                    raise ValueError("rehome_lesson_targets destination presentations require stable exercise ids")
                payload["presentation_concepts"] = list(resolve_refs(list(presentation.presentation_concepts)))
                presentations.append(payload)
            operations.append(
                RehomeLessonTargetsOp(
                    from_task_id=source.task_id,
                    from_lesson_type=source.type,
                    from_lesson_name=source.name,
                    to_task_id=destination.task_id,
                    to_lesson_type=destination.type,
                    to_lesson_name=destination.name,
                    target_refs=resolve_refs(item.target_refs),
                    destination_exercises=tuple(presentations),
                    remove_source_exercise_ids=tuple(item.remove_source_exercise_ids),
                    insert_after_ref=(resolve_refs([item.insert_after_ref])[0] if item.insert_after_ref else ""),
                    level=workspace.focus,
                )
            )
    return operations


def _refactor_preview_token(content_hash: str, inputs: list[RefactorBatchOperationInput], refactor_id: str = "") -> str:
    payload = json.dumps(
        [item.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True) for item in inputs],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "preview:" + sha256(f"{content_hash}\0{refactor_id}\0{payload}".encode()).hexdigest()


def _level_authoring_content_hash(workspace: CourseWorkspace) -> str:
    """Pin source and validation facts so a repair cannot reuse a stale preview."""
    source_hash = course_authoring_content_hash(workspace.course_dir)
    evidence = [
        path
        for path in (
            workspace.course_dir / "analysis" / "predictions.jsonl",
            workspace.course_dir / "analysis" / "corrections.yaml",
        )
        if path.is_file()
    ]
    if not evidence:
        return source_hash
    digest = sha256(source_hash.encode())
    for path in sorted(evidence):
        digest.update(str(path.relative_to(workspace.course_dir)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _schedule_diff(before: list[Any], after: list[Any]) -> JSON:
    before_positions = {item.address.key: item.course_order for item in before}
    after_positions = {item.address.key: item.course_order for item in after}
    keys = sorted(set(before_positions) | set(after_positions))
    changes = [
        {
            "lesson_key": key,
            "before_order": before_positions.get(key),
            "after_order": after_positions.get(key),
        }
        for key in keys
        if before_positions.get(key) != after_positions.get(key)
    ]
    return {
        "before_lesson_count": len(before),
        "after_lesson_count": len(after),
        "changed_position_count": len(changes),
        "changed_positions": changes,
    }


def _prerequisite_summary_from_material_validation(validation: JSON) -> JSON:
    issues = [issue for issue in validation.get("issues", []) if issue.get("rule") in PREREQUISITE_VALIDATION_RULES]
    error_count = sum(issue.get("severity") == Severity.ERROR for issue in issues)
    warning_count = sum(issue.get("severity") == Severity.WARN for issue in issues)
    return {
        "validation_status": "fail" if error_count else "warn" if issues else "pass",
        "validated_task_count": validation["validated_task_count"],
        "validated_tasks": list(validation.get("validated_tasks", [])),
        "rules": sorted(PREREQUISITE_VALIDATION_RULES),
        "issue_count": len(issues),
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": sum(issue.get("severity") == Severity.INFO for issue in issues),
        "issues": issues,
    }


def _dependent_validation_task_ids(
    level_dir: Path,
    operations: list[Operation],
    directly_affected: set[str],
    *,
    _sources: list[TaskSource] | None = None,
) -> list[str]:
    sources = list(_task_sources(level_dir)) if _sources is None else _sources
    ordered_ids = [source.task_id for source in sources]
    dependency_ops = {
        "move_task",
        "update_lesson_targets",
        "move_lesson_targets",
        "rehome_lesson_targets",
        "replace_task_lessons",
        "set_refactor_text_analysis",
    }
    dependency_task_ids = {
        task_id
        for operation in operations
        if str(getattr(operation, "op", "")) in dependency_ops
        for task_id in _task_ids_for_operation(operation)
        if task_id in ordered_ids
    }
    if dependency_task_ids:
        start = min(ordered_ids.index(task_id) for task_id in dependency_task_ids)
        directly_affected.update(ordered_ids[start:])
    return [task_id for task_id in ordered_ids if task_id in directly_affected]


def _apply_validated_task_operation(
    workspace: CourseWorkspace,
    operation: Operation,
    *,
    skip_audit: bool,
    refactor_id: str,
) -> JSON:
    direct_task_ids = _task_ids_for_operation(operation)
    baseline_task_ids = _dependent_validation_task_ids(
        workspace.focus_level_dir,
        [operation],
        set(direct_task_ids),
    )
    baseline_errors = [
        issue
        for issue in validate_task_files(workspace.focus_view.context(), task_ids=baseline_task_ids)
        if issue.severity == Severity.ERROR
    ]
    baseline_keys = {_task_material_error_key(issue) for issue in baseline_errors}
    with workspace.scratch() as scratch:
        preflight = operation.validate(scratch)
        if preflight:
            return {**_context_payload("", workspace), "ok": False, "validation_errors": preflight}
        scratch.apply(operation)
        candidate_task_ids = _dependent_validation_task_ids(
            scratch.focus_level_dir,
            [operation],
            set(direct_task_ids),
        )
        candidate_errors = [
            issue
            for issue in validate_task_files(scratch.focus_view.context(), task_ids=candidate_task_ids)
            if issue.severity == Severity.ERROR
        ]
    introduced = [issue for issue in candidate_errors if _task_material_error_key(issue) not in baseline_keys]
    if introduced:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "validation_status": "fail",
            "audit_status": "not_checked",
            "validation_errors": [_issue_to_payload(issue) for issue in introduced],
        }
    return _apply_operation(workspace, operation, skip_audit=skip_audit, refactor_id=refactor_id)


def _prepare_refactor_batch(
    course: str,
    level: str,
    track: str,
    operations: list[RefactorBatchOperationInput],
) -> wire.PreparedBatchResponse:
    workspace = _resolve_course(course, level, track=track)
    inputs = _REFACTOR_BATCH_ADAPTER.validate_python(operations)
    if not inputs:
        raise ValueError("A prepared batch requires at least one operation")
    # A media or analysis destination may be created by a preceding handle.
    # Check those references against the combined order at preview and apply.
    compiled = _compile_refactor_batch_operations(workspace, inputs, preparing=True)
    now = monotonic()
    for key, prepared in list(_PREPARED_REFACTOR_BATCHES.items()):
        if prepared.expires_at <= now:
            del _PREPARED_REFACTOR_BATCHES[key]
    if len(_PREPARED_REFACTOR_BATCHES) >= _PREPARED_BATCH_LIMIT:
        raise ValueError("Prepared batch capacity reached; release unused batches with discard_refactor_batches")
    batch_id = "batch:" + secrets.token_urlsafe(24)
    context = _context_payload(course, workspace)
    _PREPARED_REFACTOR_BATCHES[batch_id] = PreparedRefactorBatch(
        context=(context["course"], context["track"], context["level"], str(workspace.focus_level_dir.resolve())),
        operations_json=_REFACTOR_BATCH_ADAPTER.dump_json(inputs, by_alias=True, exclude_unset=True).decode(),
        expires_at=now + _PREPARED_BATCH_TTL_SECONDS,
    )
    return {
        **context,
        "batch_id": batch_id,
        "operation_count": len(inputs),
        "operation_kinds": [item.op for item in inputs],
        "expires_in_seconds": _PREPARED_BATCH_TTL_SECONDS,
        "summaries": [operation.describe() for operation in compiled],
    }


def prepare_refactor_operations(
    course: str,
    level: str,
    operations: list[RefactorStructuralOperationInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Prepare ordered task, target, and ordering edits without changing course files.

    Pass the returned batch_id to apply_refactor_batch. Handles expire after an
    hour or a server restart; combine multiple handles in execution order.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_exercises(
    course: str,
    level: str,
    operations: list[RefactorExerciseOperationInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Prepare exercise additions/replacements or target rehoming, without writing course files.

    Pass batch_id to apply_refactor_batch alongside other prepared batches.
    Handles expire after an hour or a server restart.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_lessons(
    course: str,
    level: str,
    operations: list[BatchReplaceTaskLessonsInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Prepare complete task lesson replacements without changing course files.

    Use {type: existing, index: N} to keep the lesson at original index N,
    including earlier edits in the batch. Combine with prepare_refactor_media_lessons
    to replace media in the same atomic batch. Each Core exercise
    needs a stable ID. Pass batch_id to
    apply_refactor_batch. Handles expire after an hour or a server restart.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_analysis(
    course: str, level: str, operations: list[BatchSetTextAnalysisInput], track: str = "",
) -> wire.PreparedBatchResponse:
    """Stage addressed analysis alongside text edits, without writing either.

    Place this after the new task or lesson edits in apply_refactor_batch.
    Address new tasks by their exact full ID.
    Every analysis must match the proposed text exactly. The preview token pins
    source and saved analysis together; changing either requires a new preview.
    Original predictions are preserved. Saving corrections never grants review.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_occurrences(
    course: str, level: str, operations: list[Annotated[BatchSetExerciseOccurrencesInput | BatchSetTurnOccurrencesInput, Field(discriminator="op")]], track: str = "",
) -> wire.PreparedBatchResponse:
    """Prepare explicit Concept membership on exercises or Perform turns.

    Combine after exercise/lesson replacements in apply_refactor_batch. Offsets
    address rendered text; each segment includes its exact text. An empty list
    clears occurrences explicitly. Turn indexes are zero-based and expected_text
    must exactly match the selected text/expect field. Other fields are preserved.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_new_tasks(
    course: str,
    level: str,
    operations: list[BatchCreateTaskInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Stage complete new tasks after existing tasks for one combined preview with lesson or pack changes."""
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_vocab_packs(
    course: str,
    level: str,
    operations: list[RefactorVocabPackInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Stage full pack replacements or removals. Use exact IDs for anchors, including tasks created in earlier handles."""
    return _prepare_refactor_batch(course, level, track, operations)


def prepare_refactor_media_lessons(
    course: str,
    level: str,
    operations: list[BatchReplaceMediaLessonInput],
    track: str = "",
) -> wire.PreparedBatchResponse:
    """Stage a complete Listening, Video, Reading or Writing lesson without writing course files.

    Each replacement addresses a zero-based index in the task at execution time.
    Use insert=true to insert before that index, or append at the lesson count.
    Other lessons are retained. Supply every field of the new media
    lesson. In apply_refactor_batch, place this handle after the lesson edits
    or task creation. Address new tasks by their exact full ID.
    """
    return _prepare_refactor_batch(course, level, track, operations)


def discard_refactor_batches(batch_ids: list[str]) -> wire.DiscardBatchResponse:
    """Release prepared batches; this does not change course files."""
    discarded = []
    for batch_id in batch_ids:
        if _PREPARED_REFACTOR_BATCHES.pop(batch_id, None) is not None:
            discarded.append(batch_id)
    return {"discarded_batch_ids": discarded}


def apply_refactor_batch(
    course: str,
    level: str,
    batch_ids: list[str],
    mode: Literal["preview", "apply"] = "preview",
    preview_token: str = "",
    refactor_id: str = "",
    track: str = "",
) -> RefactorBatchResponse:
    """Preview or apply prepared batches together with one validation and audit-impact pass.

    First use prepare_refactor_operations, prepare_refactor_exercises,
    prepare_refactor_lessons, prepare_refactor_new_tasks, prepare_refactor_vocab_packs,
    prepare_refactor_media_lessons, or prepare_refactor_analysis. Operations execute in supplied
    order. Apply requires the successful preview's token and the same ordered operations.
    Lesson replacements must pass in edited tasks. Unchanged downstream tasks may retain
    identical findings. Annotation-only repairs and active refactors also compare their existing findings.
    Baseline debt remains reported and the refactor still requires audits and finalization.
    Preparation handles expire after an hour or a server restart.
    """
    workspace = _resolve_course(course, level, track=track)
    context = _context_payload(course, workspace)
    expected_context = (context["course"], context["track"], context["level"], str(workspace.focus_level_dir.resolve()))
    if not batch_ids or len(set(batch_ids)) != len(batch_ids):
        raise ValueError("Supply at least one batch_id, without duplicates")
    operations: list[RefactorBatchOperationInput] = []
    for batch_id in batch_ids:
        prepared = _PREPARED_REFACTOR_BATCHES.get(batch_id)
        if prepared is None or prepared.expires_at <= monotonic():
            raise ValueError(f"Unknown or expired prepared batch {batch_id}; prepare its operations again")
        if prepared.context != expected_context:
            raise ValueError(f"Prepared batch {batch_id} belongs to a different course, track, or level")
        operations.extend(_REFACTOR_BATCH_ADAPTER.validate_json(prepared.operations_json))
    # Capacity must be checked before an apply can write course files.
    _prune_refactor_reports()
    if len(_REFACTOR_PREVIEW_REPORTS) >= _REFACTOR_REPORT_LIMIT:
        raise ValueError("Preview report capacity reached; release reports with discard_refactor_previews")
    result = _apply_refactor_batch(course, level, operations, mode, preview_token, refactor_id, track)
    return _compact_refactor_response(result, report_context=expected_context)


def _prune_refactor_reports() -> None:
    now = monotonic()
    for report_id, report in list(_REFACTOR_PREVIEW_REPORTS.items()):
        if report.expires_at <= now:
            del _REFACTOR_PREVIEW_REPORTS[report_id]


def _compact_refactor_response(result: JSON, *, report_context: tuple[str, str, str, str]) -> RefactorBatchResponse:
    def compact(value: object) -> object:
        if isinstance(value, list):
            return [compact(item) for item in value]
        if isinstance(value, dict):
            return {key: compact(item) for key, item in value.items() if key != "details"}
        return value

    result = cast(JSON, compact(result))
    validation = result.get("validation") or {}
    material = validation.get("task_material") or {}
    audit = result.get("audit") or {}
    impact = result.get("audit_impact") or {}
    schedule = result.get("schedule_diff") or {}
    sections = {
        "issues": material.get("issues", []),
        "new_errors": validation.get("new_errors", []),
        "schedule_changes": schedule.get("changed_positions", []),
        "audit_checks": [
            {"scope": scope, "check_id": check_id} for scope, ids in impact.get("check_ids_by_scope", {}).items() for check_id in ids
        ],
        "summaries": result.get("summaries") or [],
        "changed_files": result.get("changed") or [],
        "affected_tasks": validation.get("affected_task_ids", []),
        "validated_tasks": validation.get("validated_task_ids", []),
        "audit_findings": audit.get("findings") or [],
        "audit_validation_errors": audit.get("validation_errors") or [],
        "validation_errors": result.get("validation_errors") or [],
    }
    report_id = "report:" + secrets.token_urlsafe(24)
    _REFACTOR_PREVIEW_REPORTS[report_id] = RefactorPreviewReport(
        context=report_context,
        sections_json=json.dumps(sections, ensure_ascii=False),
        expires_at=monotonic() + _REFACTOR_REPORT_TTL,
    )
    result.update(report_id=report_id, report_expires_in_seconds=_REFACTOR_REPORT_TTL, omitted_counts={})
    omitted = result["omitted_counts"]

    def sample(record: JSON, key: str, section: str, limit: int = _REFACTOR_SAMPLE_LIMIT) -> None:
        if isinstance(record.get(key), list):
            values = record[key]
            record[key] = values[:limit]
            omitted[section] = max(0, len(values) - limit)

    for name in ("task_material", "prerequisites"):
        summary = validation.get(name)
        if summary is None:
            continue
        issues = summary.pop("issues", [])
        summary["rule_counts"] = {}
        for issue in issues:
            rule = issue["rule"]
            summary["rule_counts"][rule] = summary["rule_counts"].get(rule, 0) + 1
        # Prerequisite issues are a subset of task_material; never repeat them.
        summary["issues"] = issues[:_REFACTOR_SAMPLE_LIMIT] if name == "task_material" else []
        summary["issues_omitted_count"] = len(issues) - len(summary["issues"])
        summary.pop("validated_tasks", None)
    if material:
        omitted["issues"] = material["issues_omitted_count"]
    sample(validation, "new_errors", "new_errors")
    sample(validation, "affected_task_ids", "affected_tasks")
    sample(validation, "validated_task_ids", "validated_tasks")
    sample(result, "summaries", "summaries")
    sample(result, "changed", "changed_files")
    sample(result, "validation_errors", "validation_errors")
    sample(audit, "findings", "audit_findings")
    sample(audit, "validation_errors", "audit_validation_errors")
    if impact:
        impact.pop("check_ids_by_scope", None)
        omitted["audit_checks"] = len(sections["audit_checks"])
    if schedule:
        sample(schedule, "changed_positions", "schedule_changes")
        schedule["changed_positions_omitted_count"] = omitted["schedule_changes"]
    if "design" in result:
        result["design_summary"] = result.pop("design")["summary"]
    return cast(RefactorBatchResponse, result)


def inspect_refactor_preview(
    course: str,
    level: str,
    report_id: str,
    section: wire.RefactorReportSection = "issues",
    offset: int = 0,
    limit: int = 20,
    task_id: str = "",
    rule: str = "",
    track: str = "",
) -> wire.RefactorReportPage:
    """Read a bounded page from an immutable refactor report, including failed previews.

    Issue addresses refer to the proposed source, not the current saved files.
    Filter issues by task_id or rule. Limits are 1-50; indexes are one-based and
    source_pointer is a zero-based JSON pointer within the task document.
    Reports expire after one hour or a server restart.
    """
    if offset < 0 or not 1 <= limit <= 50:
        raise ValueError("offset must be nonnegative and limit must be between 1 and 50")
    if (task_id or rule) and section not in {"issues", "new_errors", "audit_findings", "validation_errors", "audit_validation_errors"}:
        raise ValueError("task_id and rule filters apply only to issue sections")
    workspace = _resolve_course(course, level, track=track)
    context = _context_payload(course, workspace)
    expected = (context["course"], context["track"], context["level"], str(workspace.focus_level_dir.resolve()))
    report = _REFACTOR_PREVIEW_REPORTS.get(report_id)
    if report is None or report.expires_at <= monotonic():
        raise ValueError("Unknown or expired refactor report; preview the batch again")
    if report.context != expected:
        raise ValueError("Refactor report belongs to a different course, track, level, or workspace")
    rows = json.loads(report.sections_json)[section]
    if task_id:
        rows = [row for row in rows if isinstance(row, dict) and row.get("subject_id") == task_id]
    if rule:
        rows = [row for row in rows if isinstance(row, dict) and row.get("rule") == rule]
    items = rows[offset : offset + limit]
    next_offset = offset + len(items)
    return {
        "report_id": report_id,
        "section": section,
        "count": len(rows),
        "offset": offset,
        "returned_count": len(items),
        "has_more": next_offset < len(rows),
        "next_offset": next_offset if next_offset < len(rows) else None,
        "items": items,
    }


def discard_refactor_previews(report_ids: list[str]) -> wire.DiscardRefactorReportsResponse:
    """Release saved preview reports without changing prepared batches or course files."""
    return {"discarded_report_ids": [report_id for report_id in report_ids if _REFACTOR_PREVIEW_REPORTS.pop(report_id, None) is not None]}


def _address_refactor_issues(issues: list[ValidationIssue], sources: list[TaskSource]) -> list[JSON]:
    by_id = {source.task_id: source for source in sources}
    output = []
    for issue in issues:
        payload = _task_material_issue_payload(issue)
        payload.pop("finding", None)  # Bounded mutation summary; inspect checks for the full record.
        details = issue.details or {}
        source = by_id.get(str(details.get("task_id") or payload["subject_id"]))
        for key in ("scenario_index", "turn_index", "exercise_index"):
            if not payload[key]:
                payload.pop(key)
        for key in ("field", "role", "concept_ref"):
            if isinstance(details.get(key), str):
                payload[key] = details[key]
        if isinstance(details.get("text_preview"), str):
            payload["text_preview"] = details["text_preview"][:240]
        if source is not None:
            fragment = issue.location.partition("#")[2]
            lesson_match = re.search(r"lessons\[(\d+)\]", fragment)
            scenario_match = re.search(r"scenarios\[(\d+)\]", fragment)
            lesson_index = int(lesson_match[1]) if lesson_match else None
            if scenario_match:
                scenarios = [(index, lesson) for index, lesson in enumerate(source.document.lessons, 1) if lesson.type == "perform"]
                scenario_index = int(scenario_match[1])
                if 1 <= scenario_index <= len(scenarios):
                    lesson_index, _ = scenarios[scenario_index - 1]
                    fragment = fragment.replace(scenario_match[0], f"lessons[{lesson_index}].scenario", 1)
            if lesson_index is None and details.get("lesson_name"):
                lesson_index = next(
                    (
                        index
                        for index, lesson in enumerate(source.document.lessons, 1)
                        if getattr(lesson, "name", None) == details["lesson_name"]
                    ),
                    None,
                )
            if lesson_index is not None and 1 <= lesson_index <= len(source.document.lessons):
                lesson = source.document.lessons[lesson_index - 1]
                payload["lesson_index"] = lesson_index
                payload["lesson"] = {"task_id": source.task_id, "type": lesson.type}
                exercise_match = re.search(r"exercises\[(\d+)\]", fragment)
                if exercise_match and lesson.type == "core":
                    index = int(exercise_match[1])
                    if 1 <= index <= len(lesson.exercises):
                        payload["exercise_id"] = lesson.exercises[index - 1].id
                        payload["exercise_index"] = index
                if lesson.type == "perform":
                    payload["scenario_id"] = lesson.scenario.id
                if fragment:
                    pointer = re.sub(r"\[(\d+)\]", lambda match: "/" + str(int(match[1]) - 1), fragment)
                    payload["source_pointer"] = "/" + pointer.replace(".", "/")
        output.append(payload)
    return output


def _same_content_without_annotations(before: object, after: object, field: str = "") -> bool:
    if before == after:
        return True
    if field == "concept_occurrences" and isinstance(before, list) and isinstance(after, list):
        return True
    if isinstance(before, dict) and isinstance(after, dict) and before.keys() == after.keys():
        return all(_same_content_without_annotations(value, after[key], key) for key, value in before.items())
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return all(_same_content_without_annotations(a, b, field) for a, b in zip(before, after))
    if field in {"annotated_text", "expect_annotated_text"} and isinstance(before, str) and isinstance(after, str):
        return render_nodes(parse_annotated_text(before)) == render_nodes(parse_annotated_text(after))
    return False


def _annotation_repair_errors(before: list[ValidationIssue], after: list[ValidationIssue]) -> list[ValidationIssue]:
    # Scratch and checkout paths differ. The task, exact field and diagnostic
    # must agree, including multiplicity, to retain an existing finding.
    def identity(issue):
        details = issue.details or {}
        address = json.dumps(details.get("address"), sort_keys=True)
        return (*_task_material_error_key(issue), issue.location.partition("#")[2], address, details.get("exercise_id"),
                details.get("start"), details.get("end"), issue.message)

    remaining = Counter(identity(issue) for issue in before if issue.severity == Severity.ERROR)
    new = []
    for issue in after:
        key = identity(issue)
        if remaining[key]:
            remaining[key] -= 1
        else:
            new.append(issue)
    return new


def _addressed_material(document, level):
    fields = {}
    for lesson in task_document_payload(document)["lessons"]:
        for item in lesson.get("exercises", [lesson]):
            for field, _, container in material_fields(item, include_unannotated_opening=True):
                address = address_for_material(level, document.task, lesson, field, container, item.get("id") or "")
                fields[address] = container
    return fields


def _downstream_lesson_errors(
    before: list[ValidationIssue], after: list[ValidationIssue], *, downstream: tuple[str, ...], edited: tuple[str, ...],
    unchanged: frozenset[TextLocation] = frozenset(),
) -> list[ValidationIssue]:
    # A course-wide or cross-task finding may also mention the edited task.
    baseline = [
        issue for issue in before
        if (_issue_matches_task_ids(issue, downstream) and not _issue_matches_task_ids(issue, edited))
        or (issue.rule.startswith("task-derivation-") and (issue.details or {}).get("address")
            and TextLocation.model_validate(issue.details["address"]) in unchanged)
    ]
    return _annotation_repair_errors(baseline, after)


def _apply_refactor_batch(
    course: str,
    level: str,
    operations: list[RefactorBatchOperationInput],
    mode: Literal["preview", "apply"] = "preview",
    preview_token: str = "",
    refactor_id: str = "",
    track: str = "",
) -> JSON:
    """Preview or apply a typed heterogeneous refactor with one validation and audit-impact pass."""
    workspace = _resolve_course(course, level, track=track)
    inputs = _REFACTOR_BATCH_ADAPTER.validate_python(operations)
    if not inputs:
        raise ValueError("apply_refactor_batch requires at least one operation")
    refactor = _task_refactor_session(workspace, refactor_id)
    content_hash = _level_authoring_content_hash(workspace)
    expected_token = _refactor_preview_token(content_hash, inputs, refactor_id)
    context = _context_payload(course, workspace)
    if mode == "apply":
        if not preview_token:
            return {
                **context,
                "ok": False,
                "mode": mode,
                "operation_count": len(inputs),
                "content_hash": content_hash,
                "validation_errors": ["Apply requires the preview_token returned by a successful preview"],
                "staged": True,
            }
        if preview_token != expected_token:
            return {
                **context,
                "ok": False,
                "mode": mode,
                "operation_count": len(inputs),
                "content_hash": content_hash,
                "validation_errors": ["Preview is stale or does not match this operation batch; preview again"],
                "staged": True,
            }
        compiled = _compile_refactor_batch_operations(workspace, inputs)
        result = _apply_operations(workspace, compiled, skip_audit=False, refactor_id=refactor_id)
        return {
            **context,
            "ok": bool(result.get("ok")),
            "mode": mode,
            "operation_count": len(compiled),
            "content_hash": content_hash,
            "summaries": [operation.describe() for operation in compiled],
            "changed_count": result.get("changed_count"),
            "changed": result.get("changed"),
            "audit_status": result.get("audit_status"),
            "audit": result.get("audit"),
            "refactor": result.get("refactor"),
            "validation_errors": result.get("validation_errors"),
            "apply_error": result.get("apply_error"),
            "staged": True,
        }

    compiled = _compile_refactor_batch_operations(workspace, inputs)
    try:
        before_schedule = compile_lesson_schedule(_task_sources(workspace.focus_level_dir))
    except LessonScheduleError:
        # A repair preview must be possible when the saved course has a cycle.
        # Source validation still reports that debt; there is no valid old
        # schedule to compare against.
        before_schedule = []
    # Session keys retain real source paths; compare scratch results through the
    # existing path-independent material identity, retaining the exact message
    # so worsening a baseline error is not accepted as unchanged debt.
    baseline_keys = {
        (*_task_material_error_key(issue), issue.message)
        for issue in (validate_task_files(workspace.focus_view.context()) if refactor is not None else [])
        if refactor is not None and issue.severity == Severity.ERROR and _validation_error_key(issue) in refactor.baseline_error_keys
    }
    affected_checks: audit_checks.AuditCheckIds = {}
    affected_task_ids: set[str] = set()
    with workspace.scratch() as scratch:
        for operation in group_refactor_analyses(compiled):
            preflight = operation.validate(scratch)
            if preflight:
                return {
                    **context,
                    "ok": False,
                    "mode": mode,
                    "operation_count": len(compiled),
                    "content_hash": content_hash,
                    "summaries": [candidate.describe() for candidate in compiled],
                    "validation_errors": preflight,
                    "staged": True,
                }
            pre_checks = audit_changes.operation_audit_checks(scratch, operation)
            affected_task_ids.update(_task_ids_for_operation(operation))
            try:
                scratch.apply(operation)
            except (OperationError, ValueError) as exc:
                return {
                    **context,
                    "ok": False,
                    "mode": mode,
                    "operation_count": len(compiled),
                    "content_hash": content_hash,
                    "summaries": [candidate.describe() for candidate in compiled],
                    "validation_errors": [f"{operation.describe()}: {exc}"],
                    "staged": True,
                }
            post_checks = audit_changes.operation_audit_checks(scratch, operation)
            affected_checks = audit_changes.merge_audit_checks(
                affected_checks,
                audit_changes.merge_audit_checks(pre_checks, post_checks),
            )
        affected_checks = audit_changes.current_audit_checks(scratch, affected_checks)
        scratch_sources = list(_task_sources(scratch.focus_level_dir))
        validation_task_ids = _dependent_validation_task_ids(
            scratch.focus_level_dir,
            compiled,
            set(affected_task_ids),
            _sources=scratch_sources,
        )
        validated_ids = set(validation_task_ids)
        validated_sources = [source for source in scratch_sources if source.task_id in validated_ids]
        annotation_repair = False
        unchanged_material = set()
        material_operations = (
            ReplaceTaskLessonsOp, ReplaceMediaLessonOp, SetExerciseOccurrencesOp,
            SetTurnOccurrencesOp, SetRefactorTextAnalysisOp,
        )
        material_edits = all(isinstance(op, material_operations) for op in compiled)
        if refactor is None and material_edits:
            live = LevelRepository(workspace.focus_level_dir)
            staged = LevelRepository(scratch.focus_level_dir)
            annotation_repair = all(_same_content_without_annotations(
                live.load_task_file_document(task_id).model_dump(),
                staged.load_task_file_document(task_id).model_dump(),
            ) for task_id in affected_task_ids)
        if refactor is None and material_edits and not annotation_repair:
            for task_id in affected_task_ids:
                original = _addressed_material(live.load_task_file_document(task_id), level)
                updated = _addressed_material(staged.load_task_file_document(task_id), level)
                unchanged_material.update(address for address, item in original.items() if item == updated.get(address))
            unchanged_material.difference_update(op.address for op in compiled if isinstance(op, SetRefactorTextAnalysisOp))
        level_context = resolve_level_context(scratch.focus_level_dir)
        raw_issues = validate_task_files(level_context, task_ids=validation_task_ids)
        if any(isinstance(op, (UpsertVocabPackOp, RemoveVocabPackOp, CreateTaskOp)) for op in compiled):
            raw_issues = [*raw_issues, *check_vocab_packs(scratch, language=workspace.language)]
        actionable_issues, _ = split_linguistic_coverage(raw_issues)
        validation = _task_material_validation_payload(validated_sources, raw_issues, include_issues=True)
        validation["issues"] = _address_refactor_issues(actionable_issues, scratch_sources)
        prerequisites = _prerequisite_summary_from_material_validation(validation)
        try:
            design = _level_design_payload(
                scratch.focus_level_dir,
                validation=validation,
                concept_catalog=build_context_concept_catalog(level_context),
                validation_scope="affected_tasks",
                _context=level_context,
                _sources=scratch_sources,
            )
        except LessonScheduleError:
            # The validation report retains the cycle. A design summary needs
            # a valid schedule and must not crash a baseline-debt repair.
            design = None
        try:
            after_schedule = compile_lesson_schedule(scratch_sources)
        except LessonScheduleError:
            # The cycle remains a source validation error and blocks a clean
            # preview. Do not crash before returning its actionable findings.
            after_schedule = []
    candidate_errors = [issue for issue in raw_issues if issue.severity == Severity.ERROR]
    new_errors = [issue for issue in candidate_errors if (*_task_material_error_key(issue), issue.message) not in baseline_keys]
    if new_errors and annotation_repair:
        before = validate_task_files(workspace.focus_view.context(), task_ids=validation_task_ids)
        new_errors = _annotation_repair_errors(before, candidate_errors)
    elif new_errors and refactor is None and material_edits:
        downstream = tuple(task for task in validation_task_ids if task not in affected_task_ids)
        if downstream or unchanged_material:
            before = validate_task_files(workspace.focus_view.context(), task_ids=validation_task_ids)
            new_errors = _downstream_lesson_errors(
                before, candidate_errors, downstream=downstream, edited=tuple(affected_task_ids), unchanged=frozenset(unchanged_material),
            )
    valid = not new_errors
    return {
        **context,
        "ok": valid,
        "mode": mode,
        "operation_count": len(compiled),
        "preview_token": expected_token if valid else None,
        "content_hash": content_hash,
        "summaries": [operation.describe() for operation in compiled],
        "validation": {
            "status": "pass" if valid else "fail",
            "new_error_count": len(new_errors),
            "new_errors": _address_refactor_issues(new_errors, scratch_sources),
            "remaining_baseline_error_count": len(candidate_errors) - len(new_errors),
            "affected_task_ids": sorted(affected_task_ids),
            "validated_task_ids": validation_task_ids,
            "task_material": validation,
            "prerequisites": prerequisites,
        },
        **({"refactor": _task_refactor_payload(refactor)} if refactor is not None else {}),
        "audit_impact": {
            "check_count": _audit_check_count(affected_checks),
            "counts_by_scope": {scope: len(check_ids) for scope, check_ids in sorted(affected_checks.items())},
            "check_ids_by_scope": {scope: sorted(check_ids) for scope, check_ids in sorted(affected_checks.items())},
        },
        "schedule_diff": _schedule_diff(before_schedule, after_schedule),
        **({"design": design} if design is not None else {}),
        "staged": True,
    }


def apply_rehome_targets(
    course: str,
    level: str,
    from_lesson: LessonRefInput,
    to_lesson: LessonRefInput,
    target_refs: list[str],
    destination_presentations: list[PresentationTaskExerciseInput],
    remove_source_exercise_ids: list[str] | None = None,
    insert_after_ref: str = "",
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Atomically rehome targets with explicit destination presentations."""
    workspace = _resolve_course(course, level, track=track)
    source = _batch_lesson_address(workspace, _coerce_lesson_ref(from_lesson))
    destination = _batch_lesson_address(workspace, _coerce_lesson_ref(to_lesson))
    presentations: list[dict[str, Any]] = []
    destination_document = _task_source_lookup(workspace.focus_level_dir, destination.task_id)
    assert destination_document is not None
    reserved_ids = {
        exercise.id
        for lesson in destination_document.document.lessons
        if lesson.type == "core"
        for exercise in lesson.exercises
        if exercise.id
    }
    for presentation_value in destination_presentations:
        presentation = cast(
            PresentationTaskExerciseInput,
            _coerce_tool_input(PresentationTaskExerciseInput, presentation_value),
        )
        payload = presentation.model_dump(mode="json", exclude_none=True, exclude_unset=True)
        exercise_id = str(payload.get("id") or "").strip()
        if exercise_id in reserved_ids:
            raise ValueError(f"Exercise id '{exercise_id}' already exists in destination task")
        while not exercise_id:
            exercise_id = _generate_task_exercise_id(workspace.focus_level_dir, destination.task_id)
            if exercise_id not in reserved_ids:
                break
        payload["id"] = exercise_id
        reserved_ids.add(exercise_id)
        payload["presentation_concepts"] = list(_resolve_target_refs(workspace, list(presentation.presentation_concepts)))
        presentations.append(payload)
    operation = RehomeLessonTargetsOp(
        from_task_id=source.task_id,
        from_lesson_type=source.type,
        from_lesson_name=source.name,
        to_task_id=destination.task_id,
        to_lesson_type=destination.type,
        to_lesson_name=destination.name,
        target_refs=_resolve_target_refs(workspace, target_refs),
        destination_exercises=tuple(presentations),
        remove_source_exercise_ids=tuple(remove_source_exercise_ids or []),
        insert_after_ref=(_resolve_target_refs(workspace, [insert_after_ref])[0] if insert_after_ref else ""),
        level=workspace.focus,
    )
    return _apply_validated_task_operation(
        workspace,
        operation,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_update_exercise_targets(
    course: str,
    level: str,
    lesson: LessonRefInput,
    exercise_id: str,
    add_target_refs: list[str] | None = None,
    remove_target_refs: list[str] | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Update target metadata on one ID-addressed presentation exercise."""
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    workspace = _resolve_course(course, level, track=track)
    try:
        add_refs = _resolve_target_refs(workspace, add_target_refs or [])
        remove_refs = _resolve_target_refs(workspace, remove_target_refs or [])
    except ValueError as exc:
        return {"ok": False, "error_kind": "validation", "validation_errors": [str(exc)]}
    operation = UpdateExerciseTargetsOp(
        task_id=address.task_id,
        lesson_type=address.type,
        lesson_name=address.name,
        exercise_id=exercise_id.strip(),
        add_target_refs=add_refs,
        remove_target_refs=remove_refs,
        level=level,
    )
    logger.info(
        "tool apply_update_exercise_targets course=%s track=%s level=%s lesson=%s exercise_id=%s add=%s remove=%s",
        course,
        track,
        level,
        address.key,
        exercise_id,
        len(operation.add_target_refs),
        len(operation.remove_target_refs),
    )
    return _apply_target_mutation(
        workspace,
        operation,
        addresses=[address],
        task_ids=[address.task_id],
        skip_audit=skip_audit,
        exercise_id=operation.exercise_id,
        refactor_id=refactor_id,
    )


def apply_add_lesson_exercise(
    course: str,
    level: str,
    lesson: LessonRefInput,
    exercise: TaskExerciseInput,
    insert_after_exercise_id: str | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Insert one typed exercise with a server-generated stable task-local ID."""
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    try:
        payload = _input_payload(TaskExerciseInput, exercise)
    except ValidationError as exc:
        return _validation_error_response(exc)
    if "id" in payload:
        return {
            "ok": False,
            "validation_errors": [
                "apply_add_lesson_exercise does not accept caller-supplied exercise IDs; omit id and let OpenL2 assign one"
            ],
        }
    workspace = _resolve_course(course, level, track=track)
    exercise_id = _generate_task_exercise_id(workspace.focus_level_dir, address.task_id)
    payload["id"] = exercise_id
    operation = AddLessonExerciseOp(
        task_id=address.task_id,
        lesson_type=address.type,
        lesson_name=address.name,
        exercise=payload,
        insert_after_exercise_id=(insert_after_exercise_id or "").strip(),
        level=level,
    )
    logger.info(
        "tool apply_add_lesson_exercise course=%s track=%s level=%s lesson=%s exercise_id=%s after=%s",
        course,
        track,
        level,
        address.key,
        exercise_id,
        insert_after_exercise_id,
    )
    return _apply_exercise_mutation(
        workspace,
        operation,
        task_id=address.task_id,
        exercise_id=exercise_id,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_replace_lesson_exercise(
    course: str,
    level: str,
    lesson: LessonRefInput,
    exercise_id: str,
    exercise: TaskExerciseInput,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Replace one task-local ID-addressed exercise while preserving its ID and position."""
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    try:
        payload = _input_payload(TaskExerciseInput, exercise)
    except ValidationError as exc:
        return _validation_error_response(exc)
    operation = ReplaceLessonExerciseOp(
        task_id=address.task_id,
        lesson_type=address.type,
        lesson_name=address.name,
        exercise_id=exercise_id.strip(),
        exercise=payload,
        level=level,
    )
    logger.info(
        "tool apply_replace_lesson_exercise course=%s track=%s level=%s lesson=%s exercise_id=%s",
        course,
        track,
        level,
        address.key,
        exercise_id,
    )
    return _apply_exercise_mutation(
        _resolve_course(course, level, track=track),
        operation,
        task_id=address.task_id,
        exercise_id=operation.exercise_id,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_reorder_lesson_exercise(
    course: str,
    level: str,
    lesson: LessonRefInput,
    exercise_id: str,
    before_exercise_id: str | None = None,
    after_exercise_id: str | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Reorder one task-local exercise before or after exactly one explicit anchor."""
    lesson_ref = _coerce_lesson_ref(lesson)
    address = lesson_ref.address()
    operation = ReorderLessonExerciseOp(
        task_id=address.task_id,
        lesson_type=address.type,
        lesson_name=address.name,
        exercise_id=exercise_id.strip(),
        before_exercise_id=(before_exercise_id or "").strip(),
        after_exercise_id=(after_exercise_id or "").strip(),
        level=level,
    )
    logger.info(
        "tool apply_reorder_lesson_exercise course=%s track=%s level=%s lesson=%s exercise_id=%s before=%s after=%s",
        course,
        track,
        level,
        address.key,
        exercise_id,
        before_exercise_id,
        after_exercise_id,
    )
    return _apply_exercise_mutation(
        _resolve_course(course, level, track=track),
        operation,
        task_id=address.task_id,
        exercise_id=operation.exercise_id,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_replace_task_lessons(
    course: str,
    level: str,
    task_id: str,
    lessons: list[TaskLessonInput],
    auto_annotate: bool = True,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Replace a task's lessons.

    With auto_annotate enabled, OpenL2 fills unambiguous literal target spans.
    Ambiguous or unmatched learner-facing text still requires explicit
    annotated_text from the client.
    """
    raw_patch: dict[str, Any] = {"lessons": lessons}
    try:
        patch_input = TaskPatchInput.model_validate(raw_patch)
    except ValidationError as exc:
        return _validation_error_response(exc)
    patch_payload = patch_input.model_dump(exclude_unset=True, exclude_none=True, by_alias=True)
    patch_payload["lessons"] = _assign_missing_exercise_ids(patch_payload["lessons"])
    logger.info(
        "tool apply_replace_task_lessons course=%s track=%s level=%s task_id=%s patch_keys=%s",
        course,
        track,
        level,
        task_id,
        sorted(patch_payload),
    )
    return _apply_edit_task_patch(
        course,
        level,
        task_id,
        patch_payload,
        skip_audit=skip_audit,
        track=track,
        auto_annotate=auto_annotate,
        refactor_id=refactor_id,
        refactor_operation="replace_task_lessons",
    )


def _replace_addressed_lesson(
    course: str,
    level: str,
    task_id: str,
    *,
    address: LessonAddress,
    lesson_payload: dict[str, Any] | None,
    insert_if_missing: bool,
    auto_annotate: bool,
    skip_audit: bool,
    track: str,
    refactor_id: str,
    refactor_operation: str,
) -> JSON:
    workspace, resolved = _resolve_focus(course, level, track=track)
    source = _task_source_lookup(resolved, task_id)
    if source is None:
        return {**_context_payload(course, workspace), "ok": False, "validation_errors": [f"BackgroundJob '{task_id}' not found"]}
    canonical_task_id = source.task_id
    document = source.document
    lessons = task_document_payload(document)["lessons"]
    lesson_index = next(
        (
            index
            for index, candidate in enumerate(lessons)
            if (
                candidate.get("type") == address.type
                or (address.type in {"perform", "role_play"} and candidate.get("type") in {"perform", "role_play"})
            )
            and (address.type not in {"listening", "video", "writing", "reading"} or candidate.get("name") == address.name)
        ),
        None,
    )
    if lesson_index is None and not insert_if_missing:
        return {**_context_payload(course, workspace), "ok": False, "validation_errors": [f"Lesson '{address.key}' not found"]}
    if lesson_payload is not None:
        reserved_ids = {
            str(exercise.get("id") or "").strip()
            for candidate in lessons
            for exercise in (candidate.get("exercises") or [])
            if isinstance(exercise, dict) and exercise.get("id")
        }
        lesson_payload = _assign_missing_exercise_ids([lesson_payload], reserved_ids=reserved_ids)[0]
    if lesson_payload is None:
        assert lesson_index is not None
        lessons.pop(lesson_index)
    elif lesson_index is not None:
        lessons[lesson_index] = lesson_payload
    elif address.type == "core":
        lessons.insert(0, lesson_payload)
    elif address.type in {"listening", "video"}:
        position = next((i for i, candidate in enumerate(lessons) if candidate.get("type") in {"perform", "role_play"}), len(lessons))
        lessons.insert(position, lesson_payload)
    elif address.type in {"perform", "role_play"}:
        core_index = next((index for index, candidate in enumerate(lessons) if candidate.get("type") == "core"), -1)
        position = core_index + 1
        while position < len(lessons) and lessons[position].get("type") in {"listening", "video"}:
            position += 1
        lessons.insert(position, lesson_payload)
    else:
        lessons.append(lesson_payload)
    return _apply_edit_task_patch(
        course,
        level,
        canonical_task_id,
        {"lessons": lessons},
        skip_audit=skip_audit,
        track=track,
        auto_annotate=auto_annotate,
        refactor_id=refactor_id,
        refactor_operation=refactor_operation,
    )


def apply_set_reading_lesson(
    course: str, level: str, task_id: str, lesson: ReadingTaskLesson, track: str = "",
) -> TaskMutationResponse:
    """Set a named Reading passage and questions using prepared language.

    Prefer short L2 questions; question_language also supports instruction (L1).
    Use response_language for both learner and reference answers (target/L2 by
    default, or instruction/L1). Multiple choice uses response_format="multiple_choice", 2-6
    structured ReadingText choices and choices_language; reference_answer must
    exactly match one plain choice. Keep the title and instructions free of answers.
    Annotate passage and target-language question/answer fields. Reference answers
    must be grounded in the passage; evidence offsets are not required. Instruction-language fields
    have no Concept spans. Assess meaning, not copying or grammatical production.
    Preserve other lessons and omitted introduction.
    """
    try:
        payload = _coerce_tool_input(ReadingTaskLesson, lesson).model_dump(exclude_unset=True, by_alias=True)
        _, resolved = _resolve_focus(course, level, track=track)
        source = _task_source_lookup(resolved, task_id)
        previous = next((item for item in source.document.lessons
            if item.type == "reading" and item.name == payload["name"]), None) if source else None
        if previous is not None and "introduction" not in payload:
            payload["introduction"] = previous.introduction
        ReadingTaskLesson.model_validate(payload)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course, level, task_id, address=LessonAddress(task_id=task_id, type="reading", name=payload["name"]),
        lesson_payload=payload, insert_if_missing=True, auto_annotate=False,
        skip_audit=False, track=track, refactor_id="", refactor_operation="set_reading_lesson",
    )


def apply_set_writing_lesson(
    course: str, level: str, task_id: str, lesson: WritingTaskLesson, track: str = "",
) -> TaskMutationResponse:
    """Set a named Writing assignment using prepared language; preserve other lessons.

    Use instruction-language prompt and annotated target-language support_blocks.
    Omitted existing introduction
    and support_blocks are preserved; send explicit empty values to clear them.
    """
    try:
        payload = _coerce_tool_input(WritingTaskLesson, lesson).model_dump(exclude_unset=True, by_alias=True)
        workspace, resolved = _resolve_focus(course, level, track=track)
        source = _task_source_lookup(resolved, task_id)
        previous = next((item for item in source.document.lessons
            if item.type == "writing" and item.name == payload["name"]), None) if source else None
        if previous is not None:
            for field in ("introduction", "support_blocks", "estimated_minutes"):
                if field not in payload:
                    payload[field] = previous.model_dump(exclude_none=True).get(field)
        # Merge omissions before validating the full exported prompt size.
        WritingTaskLesson.model_validate(payload)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course, level, task_id,
        address=LessonAddress(task_id=task_id, type="writing", name=payload["name"]),
        lesson_payload=payload, insert_if_missing=True, auto_annotate=False,
        skip_audit=False, track=track, refactor_id="", refactor_operation="set_writing_lesson",
    )


def apply_set_video_lesson(
    course: str, level: str, task_id: str, lesson: VideoTaskLesson, track: str = "",
) -> TaskMutationResponse:
    """Set a named YouTube Video lesson; preserve other lessons. Questions are optional.

    New videos precede Perform/Role Play. No Concepts, exercises or subtitles are required.
    Use this focused tool to avoid the broad task input schema's size limit.
    """
    try:
        payload = _input_payload(VideoTaskLesson, lesson)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course, level, task_id,
        address=LessonAddress(task_id=task_id, type="video", name=payload["name"]),
        lesson_payload=payload, insert_if_missing=True, auto_annotate=False,
        skip_audit=False, track=track, refactor_id="", refactor_operation="set_video_lesson",
    )


def apply_set_listening_lesson(
    course: str, level: str, task_id: str, lesson: ListeningTaskLesson,
    auto_annotate: bool = True, track: str = "",
) -> TaskMutationResponse:
    """Set a named Listening lesson with one or two explicitly cast speakers; preserve other lessons.

    Aim for five minutes. Use about 15–30 seconds of audio for beginners and 30–60 for
    intermediate or advanced learners. Choose complete, memorable utterances for dictation.
    Mark context cues transcribe=false. Questions plus transcription targets must total 1–6.
    New lessons precede Perform/Role Play. Use this focused tool for listening authoring;
    broad task creation/replacement tools carry instructional and integrative material.
    """
    try:
        payload = _input_payload(ListeningTaskLesson, lesson)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course, level, task_id,
        address=LessonAddress(task_id=task_id, type="listening", name=payload["name"]),
        lesson_payload=payload, insert_if_missing=True, auto_annotate=auto_annotate,
        skip_audit=False, track=track, refactor_id="", refactor_operation="set_listening_lesson",
    )


def apply_set_core_lesson(
    course: str,
    level: str,
    task_id: str,
    lesson: CoreTaskLessonInput,
    auto_annotate: bool = True,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Create or atomically replace a task's complete core lesson."""
    try:
        payload = _input_payload(CoreTaskLessonInput, lesson)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course,
        level,
        task_id,
        address=LessonAddress(task_id=task_id, type="core"),
        lesson_payload=payload,
        insert_if_missing=True,
        auto_annotate=auto_annotate,
        skip_audit=skip_audit,
        track=track,
        refactor_id=refactor_id,
        refactor_operation="set_core_lesson",
    )


def apply_set_perform_lesson(
    course: str,
    level: str,
    task_id: str,
    lesson: PerformTaskLessonInput,
    auto_annotate: bool = True,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Create or replace a Perform lesson. Changed turns must pass closure.

    Identical addressed closure findings on untouched material remain visible
    through validation_error_count and validation_status=existing_closure_errors.
    """
    try:
        payload = _input_payload(PerformTaskLessonInput, lesson)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course,
        level,
        task_id,
        address=LessonAddress(task_id=task_id, type="perform"),
        lesson_payload=payload,
        insert_if_missing=True,
        auto_annotate=auto_annotate,
        skip_audit=skip_audit,
        track=track,
        refactor_id=refactor_id,
        refactor_operation="set_perform_lesson",
    )


def apply_set_role_play_lesson(
    course: str,
    level: str,
    task_id: str,
    lesson: RolePlayTaskLessonInput,
    auto_annotate: bool = True,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Create or atomically replace a task's complete Role Play lesson."""
    try:
        payload = _input_payload(RolePlayTaskLessonInput, lesson)
    except ValidationError as exc:
        return _validation_error_response(exc)
    return _replace_addressed_lesson(
        course,
        level,
        task_id,
        address=LessonAddress(task_id=task_id, type="role_play"),
        lesson_payload=payload,
        insert_if_missing=True,
        auto_annotate=auto_annotate,
        skip_audit=skip_audit,
        track=track,
        refactor_id=refactor_id,
        refactor_operation="set_role_play_lesson",
    )


def get_vocab_packs(
    course: str,
    level: str = "",
    include_exercises: bool = False,
    track: str = "",
) -> VocabPacksResponse:
    """List optional off-spine Vocab Packs (topical and exam) for a course level."""
    workspace, resolved = _resolve_focus(course, level, track=track)
    repository = LevelRepository(resolved)
    loaded = repository.load_level_vocab_packs(required=False)
    items: list[JSON] = []
    for pack_source in loaded.packs:
        doc = pack_source.document
        rendered = vocab_pack_document_payload(doc)
        entry: JSON = {
            "pack": doc.pack,
            "title": doc.title,
            "topic": doc.topic,
            "category": doc.category,
            "after_task": doc.after_task,
            "slot_refs": list(doc.slot_refs),
            "concept_count": len(doc.concepts),
            "concepts": list(rendered["concepts"]),
            "exercise_count": len(doc.exercises),
        }
        if include_exercises:
            entry["exercises"] = list(rendered.get("exercises") or [])
        items.append(entry)
    return {
        **_context_payload(course, workspace),
        "content_hash": course_authoring_content_hash(workspace.course_dir),
        "pack_count": len(items),
        "vocab_packs": items,
    }


def apply_upsert_vocab_pack(
    course: str,
    level: str,
    expected_content_hash: str,
    pack_id: str,
    title: InstructionalLessonTitle,
    topic: str,
    category: VocabPackCategory,
    after_task: str,
    concepts: list[str],
    exercises: list[PackPresentationInput | PackUtteranceInput] | None = None,
    slot_refs: list[str] | None = None,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
    priority: Literal["normal", "high"] = "normal",
) -> TaskMutationResponse:
    """Create or replace an optional off-spine Vocab Pack (topical or exam)."""
    workspace = _resolve_course(course, level, track=track)
    exercise_payloads = tuple(
        item.model_dump(mode="json", exclude_none=True, exclude_unset=True)
        for item in (exercises or ())
    )
    operation = UpsertVocabPackOp(
        pack_id=pack_id.strip(),
        title=str(title).strip(),
        topic=topic.strip(),
        category=category,
        priority=priority,
        after_task=_canonical_batch_task_id(workspace, after_task),
        concepts=tuple(c.strip() for c in concepts if c.strip()),
        exercises=exercise_payloads,
        slot_refs=tuple(s.strip() for s in (slot_refs or ()) if s.strip()),
        expected_content_hash=expected_content_hash.strip(),
        level=workspace.focus,
    )
    return _apply_validated_task_operation(
        workspace,
        operation,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_remove_vocab_pack(
    course: str,
    level: str,
    expected_content_hash: str,
    pack_id: str,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Delete an optional off-spine Vocab Pack from a level."""
    workspace = _resolve_course(course, level, track=track)
    operation = RemoveVocabPackOp(
        pack_id=pack_id.strip(),
        expected_content_hash=expected_content_hash.strip(),
        level=workspace.focus,
    )
    return _apply_validated_task_operation(
        workspace,
        operation,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_reorder_vocab_packs(
    course: str,
    level: str,
    expected_content_hash: str,
    pack_ids: list[str],
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Reorder optional Vocab Packs in vocab_packs.yaml."""
    workspace = _resolve_course(course, level, track=track)
    operation = ReorderVocabPacksOp(
        pack_ids=tuple(pid.strip() for pid in pack_ids if pid.strip()),
        expected_content_hash=expected_content_hash.strip(),
        level=workspace.focus,
    )
    return _apply_validated_task_operation(
        workspace,
        operation,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_recompute_vocab_pack_anchors(
    course: str,
    level: str,
    expected_content_hash: str,
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Recompute and advance invalidated after_task anchors across a level's Vocab Packs."""
    workspace = _resolve_course(course, level, track=track)
    operation = RecomputeVocabPackAnchorsOp(
        expected_content_hash=expected_content_hash.strip(),
        level=workspace.focus,
    )
    return _apply_validated_task_operation(
        workspace,
        operation,
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def apply_move_task(
    course: str,
    level: str,
    task_id: str,
    before_task_id: str = "",
    after_task_id: str = "",
    skip_audit: bool = False,
    refactor_id: str = "",
    track: str = "",
) -> TaskMutationResponse:
    """Move a task before or after another task in chronological order."""
    logger.info(
        "tool apply_move_task course=%s track=%s level=%s task_id=%s before=%s after=%s",
        course,
        track,
        level,
        task_id,
        before_task_id,
        after_task_id,
    )
    workspace = _resolve_course(course, level, track=track)
    source = _task_source_lookup(workspace.focus_level_dir, task_id)
    errors: list[str] = []
    canonical_task_id = task_id
    if source is None:
        errors.append(f"BackgroundJob '{task_id}' not found")
    else:
        canonical_task_id = source.task_id

    canonical_before_task_id = before_task_id
    canonical_after_task_id = after_task_id
    for anchor_task_id, placement in ((before_task_id, "before"), (after_task_id, "after")):
        if not anchor_task_id:
            continue
        anchor = _task_source_lookup(workspace.focus_level_dir, anchor_task_id)
        if anchor is None:
            errors.append(f"Anchor task '{anchor_task_id}' not found")
        elif placement == "before":
            canonical_before_task_id = anchor.task_id
        else:
            canonical_after_task_id = anchor.task_id
    if errors:
        return {**_context_payload(course, workspace), "ok": False, "validation_errors": errors}

    return _apply_operation(
        workspace,
        MoveTaskOp(
            task_id=canonical_task_id,
            before=canonical_before_task_id,
            after=canonical_after_task_id,
        ),
        skip_audit=skip_audit,
        refactor_id=refactor_id,
    )


def get_course_inventory(
    course: str,
    include_compiled: bool = False,
    level: str = "",
    track: str = "",
) -> GetCourseInventoryResponse:
    """Read the authoring source and optionally its normalized compilation."""
    target = resolve_course_target(course, level, track=track)
    source = load_target_course_inventory(target.track_root / "concepts.yaml")
    response: JSON = {
        "course": target.course,
        "track": target.track,
        "level": target.level,
        "ok": True,
        "content_hash": course_authoring_content_hash(target.track_root, source),
        "source": source.model_dump(exclude_none=True),
    }
    if include_compiled:
        response["compiled"] = source.compile().model_dump(exclude_none=True)
    return response



def get_level_inventory(
    course: str, level: str = "", track: str = "", inbox_only: bool = False,
    offset: int = 0, limit: int = 50,
) -> LevelInventoryResponse:
    """Read level-owned Concepts, including the unplaced inbox, with a track-wide revision token."""
    target = resolve_course_target(course, level, track=track)
    source = load_target_course_inventory(target.track_root / "concepts.yaml")
    inventory = source.compile()
    placements = teaching_placements(target.track_root, source)
    groups = [group for group in inventory.concept_sets if group.level == target.level
              or (target.metadata.level_axis == "implicit" and group.level is None)]
    by_ref = {}
    for group in groups:
        if inbox_only and group.support_only:
            continue
        for key in group.concepts:
            ref = f"concept:{key}"
            if inbox_only and placements.get(ref):
                continue
            by_ref.setdefault(ref, []).append(group.name)
    resolver = CourseConceptReferenceResolver(inventory)
    rows = [{"ref": ref, "text": resolver.by_ref[ref.casefold()].text,
             "kind": resolver.by_ref[ref.casefold()].kind, "concept_sets": names,
             "placements": placements.get(ref, [])} for ref, names in sorted(by_ref.items())]
    start = max(0, offset)
    end = start + min(max(1, limit), 200)
    return {"course": target.course, "track": target.track, "level": target.level,
            "content_hash": course_authoring_content_hash(target.track_root, source),
            "concepts": rows[start:end], "total": len(rows), "offset": start,
            "next_offset": end if end < len(rows) else None}



def apply_set_exercise_source(
    course: str, exercise_source: Literal["course", "runtime"], expected_content_hash: str,
    level: str = "", track: str = "",
) -> CourseMetadataResponse:
    """Set the track's exercise policy with revision checking; never discard authored exercises."""
    workspace = _resolve_course(course, level, track=track)
    workspace.apply(SetExerciseSourceOp(expected_content_hash, exercise_source))
    metadata = load_course_metadata(find_course_root(workspace.course_dir))
    return {"ok": True, "course": metadata.course_id, "metadata": metadata.to_dict()}


def apply_move_inventory_concepts(
    course: str, concept_refs: list[str], destination_level: str, expected_content_hash: str,
    level: str = "", track: str = "",
) -> InventoryMutationResponse:
    """Move concept definitions to a level, preserving identities; assigned targets must already be placed there."""
    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    return _execute_inventory_mutation(workspace, source,
        MoveInventoryConceptsOp(expected_content_hash, tuple(concept_refs), destination_level), include_inventory=False)


def apply_replace_course_inventory(
    course: str,
    language: str,
    concept_sets: list[CourseConceptSetInput],
    expected_content_hash: str,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Revision-check and atomically replace inventory through a typed operation."""
    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    target = workspace.resolved_target
    try:
        source = CourseInventoryAuthoringSource(
            course=target.course,
            language=language,
            concept_sets=concept_sets,
        )
    except ValidationError as exc:
        return {
            **_context_payload("", workspace),
            **_validation_error_response(exc),
            "changed_count": 0,
            "changed": [],
            "content_hash": expected_content_hash,
        }
    return _apply_inventory_source(
        workspace,
        source,
        expected_content_hash=expected_content_hash,
        include_inventory=include_inventory,
    )


def _inventory_revision_conflict(workspace: CourseWorkspace, expected_content_hash: str) -> JSON | None:
    actual_content_hash = course_authoring_content_hash(workspace.course_dir)
    if expected_content_hash == actual_content_hash:
        return None
    return {
        **_context_payload("", workspace),
        "ok": False,
        "changed_count": 0,
        "changed": [],
        "content_hash": actual_content_hash,
        "blockers": [
            {
                "code": "inventory.revision_conflict",
                "expected_content_hash": expected_content_hash,
                "actual_content_hash": actual_content_hash,
            }
        ],
    }


def _inventory_validation_key(workspace: CourseWorkspace) -> str | None:
    """Compare a scratch copy with the saved track, including non-inventory inputs."""
    root = workspace.course_dir
    try:
        course = find_course_root(root)
        paths = {path for path in root.rglob("*") if path.suffix in {".yaml", ".yml", ".json", ".jsonl"} and path.is_file()}
        paths.update(inventory_paths(root, include_metadata=True))
        metadata = course / "course.yaml"
        if metadata.is_file():
            paths.add(metadata)
        # Local paths have different temporary prefixes. Library shards can
        # live outside either tree, so retain their full paths and contents.
        inputs = sorted(
            (str(path.relative_to(course) if path.is_relative_to(course) else path), sha256(path.read_bytes()).hexdigest())
            for path in paths
        )
    except (OSError, ValueError):
        return None
    return sha256(json.dumps([workspace.language, workspace.focus, workspace.level_names, inputs]).encode()).hexdigest()


def _execute_inventory_mutation(
    workspace: CourseWorkspace,
    previous_source: CourseInventoryAuthoringSource,
    operation: Operation,
    *,
    mappings: list[JSON] | None = None,
    reference_replacements: list[JSON] | None = None,
    include_structure_checks: bool = False,
    include_inventory: bool = False,
    finalize_response: Callable[[JSON], None] | None = None,
) -> JSON:
    # Only counts can cross the scratch boundary. The saved operation must
    # still check its own revision, report its changes and compute audit IDs.
    preview_counts: dict[str, dict[str, int]] = {}

    def compact(target_workspace: CourseWorkspace, payload: JSON) -> JSON:
        fresh_workspace = CourseWorkspace(
            target_workspace.course_dir,
            focus=target_workspace.focus,
            language=target_workspace.language,
        )
        key = _inventory_validation_key(fresh_workspace)
        summary = preview_counts.get(key) if key is not None else None
        if summary is None:
            issues = fresh_workspace.issues(scope="all", include_persisted_audits=False)
            summary = issues.filter(predicate=lambda issue: not is_coverage_notice(issue)).summary()
            if target_workspace is not workspace and key is not None and _inventory_validation_key(fresh_workspace) == key:
                preview_counts[key] = summary
        response = _compact_inventory_mutation_response(
            target_workspace,
            previous_source,
            payload,
            validation_summary=summary,
            mappings=mappings,
            reference_replacements=reference_replacements,
            additional_audit_checks=(
                _changed_course_structure_checks_to_prepare(
                    fresh_workspace,
                    list(payload.get("changed") or []),
                )
                if include_structure_checks
                else None
            ),
            include_inventory=include_inventory,
        )
        if finalize_response is not None:
            finalize_response(response)
        return response

    def compact_failure(payload: JSON) -> JSON:
        # Scratch workspaces do not retain the resolved public course address.
        payload = {**payload, **_context_payload("", workspace)}
        # A compilation rejection cannot be diffed against the old inventory:
        # computing proposed changes would compile the same invalid source again.
        if payload.get("validation_errors"):
            response = {
                **payload,
                "error_kind": "validation",
                "changed_count": 0,
                "changed": [],
                "content_hash": course_authoring_content_hash(workspace.course_dir),
            }
            _INVENTORY_MUTATION_RESPONSE_ADAPTER.validate_python(response)
            return response
        proposed_source = getattr(operation, "source", None)
        if not isinstance(proposed_source, CourseInventoryAuthoringSource):
            return payload
        response = _compact_inventory_failure(
            previous_source,
            proposed_source,
            payload,
            reference_replacements=reference_replacements,
        )
        _INVENTORY_MUTATION_RESPONSE_ADAPTER.validate_python(response)
        return response

    with workspace.scratch() as scratch:
        preview_payload = _apply_operation(scratch, operation)
        if not preview_payload.get("ok"):
            return compact_failure(preview_payload)
        preview_response = compact(scratch, preview_payload)
        _INVENTORY_MUTATION_RESPONSE_ADAPTER.validate_python(preview_response)

    payload = _apply_operation(workspace, operation)
    if not payload.get("ok"):
        return compact_failure(payload)
    return compact(workspace, payload)


_INVENTORY_BLOCKER_GROUP_LIMIT = 8
_INVENTORY_INVALID_REFERENCE_LIMIT = 20
_INVENTORY_INVALID_REFERENCE_PATH_LIMIT = 3


def _compact_inventory_failure(
    previous_source: CourseInventoryAuthoringSource,
    proposed_source: CourseInventoryAuthoringSource,
    payload: JSON,
    *,
    reference_replacements: list[JSON] | None = None,
) -> JSON:
    raw_blockers = [item for item in payload.get("blockers") or [] if isinstance(item, dict)]
    outside = [item for item in raw_blockers if item.get("code") == "course.target_outside_inventory"]
    other = [item for item in raw_blockers if item.get("code") != "course.target_outside_inventory"]
    paths_by_ref: dict[str, set[str]] = {}
    for blocker in outside:
        ref = str(blocker.get("ref") or "")
        path = str(blocker.get("path") or "")
        if ref:
            paths_by_ref.setdefault(ref, set()).update([path] if path else [])
    invalid_references = []
    for ref, paths in sorted(paths_by_ref.items())[:_INVENTORY_INVALID_REFERENCE_LIMIT]:
        ordered_paths = sorted(paths)
        invalid_references.append(
            {
                "ref": ref,
                "path_count": len(ordered_paths),
                "sample_paths": ordered_paths[:_INVENTORY_INVALID_REFERENCE_PATH_LIMIT],
                "omitted_path_count": max(0, len(ordered_paths) - _INVENTORY_INVALID_REFERENCE_PATH_LIMIT),
            }
        )
    blocker_groups: list[JSON] = []
    if outside:
        blocker_groups.append(
            {
                "code": "course.target_outside_inventory",
                "occurrence_count": len(outside),
                "reference_count": len(paths_by_ref),
            }
        )
    blocker_groups.extend(other)
    response = {
        **payload,
        "changed_count": 0,
        "changed": [],
        "blocker_count": len(raw_blockers),
        "blockers": blocker_groups[:_INVENTORY_BLOCKER_GROUP_LIMIT],
        "blocker_group_count": len(blocker_groups),
        "blocker_groups_omitted_count": max(0, len(blocker_groups) - _INVENTORY_BLOCKER_GROUP_LIMIT),
        "proposed_inventory_changes": _inventory_changes(previous_source, proposed_source),
    }
    if invalid_references:
        response.update(
            {
                "invalid_reference_count": len(paths_by_ref),
                "invalid_references": invalid_references,
                "invalid_references_omitted_count": max(
                    0,
                    len(paths_by_ref) - _INVENTORY_INVALID_REFERENCE_LIMIT,
                ),
            }
        )
    if reference_replacements:
        response["reference_replacements"] = reference_replacements
    return response


def _preserve_inventory_identity(
    source: CourseInventoryAuthoringSource, current: CourseInventoryAuthoringSource,
) -> CourseInventoryAuthoringSource:
    """Keep library ID mode and closure facts that are intentionally absent from the client schema."""
    return source.model_copy(update={
        "stable_ids": current.stable_ids,
        "closure_baseline_edges": current.closure_baseline_edges,
    })


def _apply_inventory_source(
    workspace: CourseWorkspace,
    source: CourseInventoryAuthoringSource,
    *,
    expected_content_hash: str,
    mappings: list[JSON] | None = None,
    include_inventory: bool = False,
) -> JSON:
    previous_source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    source = _preserve_inventory_identity(source, previous_source)
    return _execute_inventory_mutation(
        workspace,
        previous_source,
        ReplaceCourseInventoryOp(source=source, expected_content_hash=expected_content_hash),
        mappings=mappings,
        include_inventory=include_inventory,
    )


def _compact_inventory_mutation_response(
    workspace: CourseWorkspace,
    previous_source: CourseInventoryAuthoringSource,
    payload: JSON,
    *,
    validation_summary: dict[str, int],
    mappings: list[JSON] | None = None,
    reference_replacements: list[JSON] | None = None,
    additional_audit_checks: list[JSON] | None = None,
    include_inventory: bool = False,
) -> JSON:
    fresh_source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    changes = _inventory_changes(previous_source, fresh_source)
    concept_resolutions = _concept_resolution_payloads(list(mappings or []))
    audit_checks_to_prepare = _merge_audit_checks_to_prepare(
        _inventory_audit_checks_to_prepare(changes),
        list(additional_audit_checks or []),
    )
    response: JSON = {
        **payload,
        "summary": _inventory_change_summary(changes, concept_resolutions),
        "content_hash": course_authoring_content_hash(workspace.course_dir, fresh_source),
        "inventory_changes": changes,
        "audit_checks_to_prepare": audit_checks_to_prepare,
        "validation": {
            "status": _health_status(validation_summary),
            "issue_count": validation_summary["total"],
            "error_count": validation_summary[Severity.ERROR],
            "warning_count": validation_summary[Severity.WARN],
            "info_count": validation_summary[Severity.INFO],
        },
    }
    if concept_resolutions:
        response["concept_resolutions"] = concept_resolutions
    concept_set_mappings = [mapping for mapping in mappings or [] if "concept_set_ref" in mapping]
    if concept_set_mappings:
        response["concept_set_mappings"] = concept_set_mappings
    if reference_replacements:
        response["reference_replacements"] = reference_replacements
    if include_inventory:
        response["compiled"] = fresh_source.compile().model_dump(exclude_none=True)
    else:
        _bound_inventory_mutation_details(response)
    return response


def _bound_inventory_mutation_details(response: JSON) -> None:
    """Bound discovery details without truncating caller-needed identity mappings."""
    counts: list[JSON] = []
    bounded_changes: JSON = {}
    for change, group in response["inventory_changes"].items():
        bounded_changes[change] = {}
        for kind, items in group.items():
            bounded_changes[change][kind] = items[:10]
            counts.append(
                {
                    "field": f"inventory_changes.{change}.{kind}",
                    "total_count": len(items),
                    "returned_count": len(items[:10]),
                }
            )
    checks = response["audit_checks_to_prepare"]
    counts.append({"field": "audit_checks_to_prepare", "total_count": len(checks), "returned_count": len(checks[:20])})
    response["inventory_changes"] = bounded_changes
    response["audit_checks_to_prepare"] = checks[:20]
    response["detail_counts"] = counts
    response["details_truncated"] = any(item["total_count"] > item["returned_count"] for item in counts)
    if response["details_truncated"]:
        response["detail_hint"] = (
            "Lists are samples; detail_counts reports full totals. Use get_course_inventory to inspect current inventory "
            "and prepare_audit_checks to discover audit work. Set include_inventory=true on future mutations for full details."
        )


def _canonical_reference_replacements(
    previous_source: CourseInventoryAuthoringSource,
    proposed_source: CourseInventoryAuthoringSource,
    replacements: list[TargetReferenceReplacement],
) -> list[JSON]:
    if not replacements:
        return []
    previous_resolver = CourseConceptReferenceResolver(previous_source.compile())
    proposed_resolver = CourseConceptReferenceResolver(proposed_source.compile())
    return [
        {
            "from_ref": previous_resolver.resolve(replacement.from_ref),
            "to_ref": proposed_resolver.resolve(replacement.to_ref),
        }
        for replacement in replacements
    ]


def _merge_audit_checks_to_prepare(*groups: list[JSON]) -> list[JSON]:
    merged: list[JSON] = []
    seen: set[tuple[str, str]] = set()
    for item in (item for group in groups for item in group):
        key = (str(item["scope"]), str(item["check_id"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append({"scope": key[0], "check_id": key[1]})
    return merged


def _changed_course_structure_checks_to_prepare(
    workspace: CourseWorkspace,
    changed_paths: list[str],
) -> list[JSON]:
    changed = set(changed_paths)
    checks: list[JSON] = []
    changed_levels: set[str] = set()
    for level_name, level_view in workspace.levels.items():
        tasks = level_view.repository().load_level_tasks(required=False)
        order_path = _relative_to_course(workspace, tasks.order_path)
        if order_path in changed:
            changed_levels.add(level_name)
        for source in tasks.tasks:
            if _relative_to_course(workspace, source.path) not in changed:
                continue
            changed_levels.add(level_name)
            for scope, check_ids in audit_checks.check_ids_for_task(workspace, level_name, source.task_id).items():
                checks.extend({"scope": scope, "check_id": check_id} for check_id in check_ids)
    for level_name in sorted(changed_levels):
        checks.append({"scope": "level", "check_id": audit_checks.level_check_id(level_name)})
    if changed_levels:
        checks.append({"scope": "course", "check_id": audit_checks.course_check_id()})
    return _merge_audit_checks_to_prepare(checks)


def _concept_resolution_payloads(mappings: list[JSON]) -> list[JSON]:
    """Keep only query-to-Concept results that add information to the inventory delta."""
    resolutions: list[JSON] = []
    for mapping in mappings:
        source_key = mapping.get("source_key")
        if source_key is None or ("query" not in mapping and "index" not in mapping):
            continue
        resolutions.append(
            {
                key: value
                for key, value in {
                    "kind": mapping["kind"],
                    "index": mapping.get("index"),
                    "query": mapping.get("query"),
                    "disposition": mapping.get("disposition"),
                    "concept_ref": f"concept:{source_key}",
                    "text": mapping.get("text"),
                    "sense": mapping.get("sense"),
                    "pos": mapping.get("pos"),
                }.items()
                if value is not None
            }
        )
    return resolutions


def _compiled_concepts(inventory: TargetCourseInventory) -> dict[str, LexicalConcept | OrthographyConcept | SkillConcept]:
    # Compare entire definitions. Summaries omit fields such as roles and
    # morphology, which can change without changing the concept's identity.
    concepts: dict[str, LexicalConcept | OrthographyConcept | SkillConcept] = {
        f"concept:{concept.key}": concept for concept in inventory.concepts
    }
    for skill in inventory.skills:
        for concept in skill.concepts:
            concepts[f"concept:{skill.key}.{concept.key}"] = concept
    return concepts


def _compiled_concept_summary(ref: str, concept: LexicalConcept | OrthographyConcept | SkillConcept) -> JSON:
    fields = {"kind", "text", "sense", "pos", "realizes_concept"}
    summary = {"ref": ref, **concept.model_dump(mode="json", include=fields, exclude_none=True)}
    if concept.authoring_id is not None:
        summary["id"] = concept.authoring_id
    if concept.kind == "skill":
        summary["skill_ref"] = f"skill:{skill_identity_for_ref(ref)}"
    return summary


def _compiled_skill_summary(skill) -> JSON:  # noqa: ANN001
    return {
        "ref": f"skill:{skill.key}",
        "name": skill.name,
        "type": skill.type,
        "concept_count": len(skill.concepts),
        "concept_refs": [f"concept:{skill.key}.{concept.key}" for concept in skill.concepts],
    }


def _compiled_concept_set_summary(concept_set, skills_by_key: dict[str, Any]) -> JSON:  # noqa: ANN001
    skill = skills_by_key.get(concept_set.skill or "")
    return {
        "ref": f"concept_set:{concept_set.key}",
        "name": concept_set.name,
        "type": skill.type if skill is not None else "lexical",
        "concept_count": len(concept_set.concepts),
        **({"skill_ref": f"skill:{skill.key}"} if skill is not None else {}),
    }


def _inventory_changes(
    previous_source: CourseInventoryAuthoringSource,
    fresh_source: CourseInventoryAuthoringSource,
) -> JSON:
    previous = previous_source.compile()
    fresh = fresh_source.compile()
    previous_skills = {skill.key: skill for skill in previous.skills}
    fresh_skills = {skill.key: skill for skill in fresh.skills}
    previous_sets = {concept_set.key: concept_set for concept_set in previous.concept_sets}
    fresh_sets = {concept_set.key: concept_set for concept_set in fresh.concept_sets}
    previous_concepts = _compiled_concepts(previous)
    fresh_concepts = _compiled_concepts(fresh)
    updated_refs = {
        ref for ref in fresh_concepts.keys() & previous_concepts.keys()
        if previous_concepts[ref] != fresh_concepts[ref]
    }
    # A set's audit includes the definitions of its members.
    updated_keys = {ref.removeprefix("concept:") for ref in updated_refs}
    updated_concepts = [_compiled_concept_summary(ref, fresh_concepts[ref]) for ref in sorted(updated_refs)]

    def changed(previous_value: Any, fresh_value: Any) -> bool:
        return previous_value.model_dump(mode="json", exclude_none=True) != fresh_value.model_dump(mode="json", exclude_none=True)

    return {
        "created": {
            "skills": [_compiled_skill_summary(fresh_skills[key]) for key in sorted(fresh_skills.keys() - previous_skills.keys())],
            "concept_sets": [
                _compiled_concept_set_summary(fresh_sets[key], fresh_skills) for key in sorted(fresh_sets.keys() - previous_sets.keys())
            ],
            "concepts": [
                _compiled_concept_summary(ref, fresh_concepts[ref]) for ref in sorted(fresh_concepts.keys() - previous_concepts.keys())
            ],
        },
        "updated": {
            "skills": [
                _compiled_skill_summary(fresh_skills[key])
                for key in sorted(fresh_skills.keys() & previous_skills.keys())
                if changed(previous_skills[key], fresh_skills[key])
            ],
            "concept_sets": [
                _compiled_concept_set_summary(fresh_sets[key], fresh_skills)
                for key in sorted(fresh_sets.keys() & previous_sets.keys())
                if changed(previous_sets[key], fresh_sets[key]) or not updated_keys.isdisjoint(fresh_sets[key].concepts)
            ],
            **({"concepts": updated_concepts} if updated_concepts else {}),
        },
        "removed": {
            "skills": [_compiled_skill_summary(previous_skills[key]) for key in sorted(previous_skills.keys() - fresh_skills.keys())],
            "concept_sets": [
                _compiled_concept_set_summary(previous_sets[key], previous_skills)
                for key in sorted(previous_sets.keys() - fresh_sets.keys())
            ],
            "concepts": [
                _compiled_concept_summary(ref, previous_concepts[ref]) for ref in sorted(previous_concepts.keys() - fresh_concepts.keys())
            ],
        },
    }


def _inventory_change_summary(changes: JSON, concept_resolutions: list[JSON]) -> str:
    created = changes["created"]
    updated = changes["updated"]
    removed = changes["removed"]
    if len(created["skills"]) == 1:
        skill = created["skills"][0]
        concept_set = next(
            (item for item in [*created["concept_sets"], *updated["concept_sets"]] if item.get("skill_ref") == skill["ref"]),
            None,
        )
        location = f" in Concept Set '{concept_set['name']}'" if concept_set is not None else ""
        return f"created Skill '{skill['name']}'{location} with {skill['concept_count']} Concept(s)"
    if len(created["concept_sets"]) == 1:
        concept_set = created["concept_sets"][0]
        return f"created Concept Set '{concept_set['name']}' with {concept_set['concept_count']} Concept(s)"
    if len(updated["concept_sets"]) == 1 and created["concepts"]:
        return f"added {len(created['concepts'])} Concept(s) to Concept Set '{updated['concept_sets'][0]['name']}'"
    if not any((*created.values(), *updated.values(), *removed.values())):
        reused = sum(1 for resolution in concept_resolutions if resolution.get("disposition") == "reused")
        return f"course inventory unchanged; reused {reused} existing Concept(s)"
    return "updated course inventory"


def _inventory_audit_checks_to_prepare(changes: JSON) -> list[JSON]:
    if not any(item for state in ("created", "updated", "removed") for item in changes[state].values()):
        return []
    skill_refs = [item["ref"] for state in ("created", "updated") for item in changes[state].get("skills", [])]
    concept_set_refs = [item["ref"] for state in ("created", "updated") for item in changes[state].get("concept_sets", [])]
    concept_refs = [item["ref"] for state in ("created", "updated") for item in changes[state].get("concepts", [])]
    checks_by_scope: JSON = {
        "concept": [audit_checks.concept_check_id(ref.removeprefix("concept:")) for ref in concept_refs],
        "skill": [audit_checks.skill_check_id(ref.removeprefix("skill:")) for ref in skill_refs],
        "concept_set": [audit_checks.concept_set_check_id(ref.removeprefix("concept_set:")) for ref in concept_set_refs],
        "course": [audit_checks.course_check_id()],
    }
    if skill_refs or changes["removed"]["skills"]:
        checks_by_scope["skill_cluster"] = [audit_checks.skill_cluster_check_id()]
    return [{"scope": scope, "check_id": check_id} for scope, check_ids in checks_by_scope.items() for check_id in check_ids]


def _target_mutation_payload(
    workspace: CourseWorkspace,
    mutation,
    *,
    expected_content_hash: str,
    include_inventory: bool = False,
) -> JSON:  # noqa: ANN001
    if not mutation.accepted:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "changed_count": 0,
            "changed": [],
            "content_hash": course_authoring_content_hash(workspace.course_dir),
            "blockers": mutation.blockers,
        }
    assert mutation.source is not None
    return _apply_inventory_source(
        workspace,
        mutation.source,
        expected_content_hash=expected_content_hash,
        mappings=mutation.mappings,
        include_inventory=include_inventory,
    )


def apply_add_course_concept_sets(
    course: str,
    concept_sets: Annotated[list[CourseConceptSetInput], Field(min_length=1, max_length=50)],
    expected_content_hash: str,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Atomically add lexical and Skill-backed Course Concept Sets."""
    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    target_meta = getattr(workspace, "resolved_target", None)
    explicit_level_axis = target_meta is None or target_meta.metadata.level_axis == "explicit"
    if not (workspace.course_dir / "concepts.yaml").exists() and explicit_level_axis:
        concept_sets = [group.model_copy(update={"level": group.level or workspace.focus,
            "skill": group.skill.model_copy(update={"name": group.skill.name or group.name}) if group.skill else None})
            for group in concept_sets]
    mutation = add_target_course_concept_sets(
        source,
        concept_sets=concept_sets,
    )
    return _target_mutation_payload(
        workspace,
        mutation,
        expected_content_hash=expected_content_hash,
        include_inventory=include_inventory,
    )


def apply_add_course_concept_set_members(
    course: str,
    concept_set: str,
    concepts: list[IndependentConceptInput | InheritedConceptInput],
    expected_content_hash: str,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Add client-selected Concepts atomically; kind may be omitted when the Concept Set supplies it."""
    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    mutation = add_target_concept_set_members(
        source,
        concept_set_name=(f"{workspace.focus}/{concept_set}" if any(group.level for group in source.concept_sets)
                          and "/" not in concept_set else concept_set),
        concepts=concepts,
    )
    return _target_mutation_payload(
        workspace,
        mutation,
        expected_content_hash=expected_content_hash,
        include_inventory=include_inventory,
    )


def _resolve_authored_skill(source: CourseInventoryAuthoringSource, skill_ref: str):  # noqa: ANN202
    selector = skill_ref.strip()
    if selector.casefold().startswith("skill:"):
        selector = selector.split(":", 1)[1].strip()
    if not selector:
        raise ValueError("skill_ref must be non-empty")
    normalized = normalize_identity_part(selector)
    matches = [
        skill
        for skill in source.compile().skills
        if normalized in {normalize_identity_part(skill.key), normalize_identity_part(skill.name)}
    ]
    if not matches:
        raise ValueError(f"Unknown Skill {skill_ref!r}")
    if len(matches) > 1:
        raise ValueError(f"Skill name {skill_ref!r} is ambiguous; use the stable skill:<key> reference")
    return matches[0]


def apply_update_course_skill(
    course: str,
    skill_ref: str,
    expected_content_hash: str,
    changes: CourseSkillChangesInput,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Rename one authored Skill and atomically cascade its Concept references."""

    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    try:
        changes_input = _coerce_tool_input(CourseSkillChangesInput, changes)
        current_skill = _resolve_authored_skill(source, skill_ref)
        set_matches = [
            (index, concept_set)
            for index, concept_set in enumerate(source.concept_sets)
            if concept_set.skill is not None
            and skill_key(
                source.language,
                concept_set.skill.name or concept_set.name,
                concept_set.skill.type,
            )
            == current_skill.key
        ]
        if not set_matches:
            raise ValueError(f"No authored Concept Set defines Skill {current_skill.key!r}")
        new_skill_key = skill_key(source.language, changes_input.name, current_skill.type)
        if new_skill_key != current_skill.key and any(skill.key == new_skill_key for skill in source.compile().skills):
            raise ValueError(f"Renaming {current_skill.name!r} to {changes_input.name!r} would collide with another Skill")
        updated_sets = list(source.concept_sets)
        for set_index, concept_set in set_matches:
            assert concept_set.skill is not None
            updated_sets[set_index] = concept_set.model_copy(
                update={"skill": concept_set.skill.model_copy(update={"name": changes_input.name})},
                deep=True,
            )
        updated_sets = [
            item.model_copy(
                update={
                    "prerequisites": [
                        new_skill_key if normalize_identity_part(dependency) == normalize_identity_part(current_skill.key) else dependency
                        for dependency in item.prerequisites
                    ]
                },
                deep=True,
            )
            for item in updated_sets
        ]
        updated_source = source.model_copy(update={"concept_sets": updated_sets}, deep=True)
        compiled = updated_source.compile()
        updated_skill = next(skill for skill in compiled.skills if skill.key == new_skill_key)
    except (StopIteration, ValueError) as exc:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "changed_count": 0,
            "changed": [],
            "content_hash": course_authoring_content_hash(workspace.course_dir),
            "blockers": [{"code": "inventory.skill_update_invalid", "message": str(exc)}],
        }

    new_concepts = {concept.key: concept for concept in updated_skill.concepts}
    replacements = tuple(
        TargetReferenceReplacement(
            from_ref=f"concept:{current_skill.key}.{concept.key}",
            to_ref=f"concept:{updated_skill.key}.{new_concepts[concept.key].key}",
        )
        for concept in current_skill.concepts
    )
    operation = ReviseCourseInventoryOp(
        expected_content_hash=expected_content_hash,
        source=updated_source,
        reference_replacements=replacements,
        level=workspace.focus,
    )

    def finalize_response(response: JSON) -> None:
        response["summary"] = f"renamed Skill '{current_skill.name}' to '{updated_skill.name}'"
        response["skill"] = {
            "previous_ref": f"skill:{current_skill.key}",
            "ref": f"skill:{updated_skill.key}",
            "name": updated_skill.name,
            "type": updated_skill.type,
            "updated_concept_reference_count": len(replacements),
        }

    return _execute_inventory_mutation(
        workspace,
        source,
        operation,
        reference_replacements=_canonical_reference_replacements(source, updated_source, list(replacements)),
        include_structure_checks=True,
        include_inventory=include_inventory,
        finalize_response=finalize_response,
    )


def apply_replace_course_skill_concepts(
    course: str,
    skill_ref: str,
    concepts: list[SkillConceptInput | SharedRoleMemberInput],
    expected_content_hash: str,
    reference_replacements: list[TargetReferenceReplacement] | None = None,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Replace a Skill's Concept membership in the selected level; other levels keep their members."""

    workspace = _resolve_course(course, level, track=track)
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    replacements = list(reference_replacements or [])
    try:
        current_skill = _resolve_authored_skill(source, skill_ref)
        set_matches = [
            (index, concept_set)
            for index, concept_set in enumerate(source.concept_sets)
            if concept_set.skill is not None
            and skill_key(
                source.language,
                concept_set.skill.name or concept_set.name,
                concept_set.skill.type,
            )
            == current_skill.key
        ]
        if any(group.level for _, group in set_matches):
            if not level:
                raise ValueError("level is required to replace level-local Skill Concepts")
            set_matches = [(index, group) for index, group in set_matches if group.level == workspace.focus]
        if not set_matches:
            raise ValueError(f"No authored Concept Set defines Skill {current_skill.key!r}")
        updated_sets = list(source.concept_sets)
        for set_index, concept_set in set_matches:
            group = concept_set.model_dump(exclude={"concepts"}, exclude_none=True)
            updated_sets[set_index] = CourseConceptSetInput.model_validate({**group, "concepts": list(concepts)})
        updated_source = source.model_copy(update={"concept_sets": updated_sets}, deep=True)
        updated_inventory = updated_source.compile()
        updated_skill = next(skill for skill in updated_inventory.skills if skill.key == current_skill.key)
        canonical_replacements = _canonical_reference_replacements(source, updated_source, replacements)
    except (StopIteration, ValueError) as exc:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "changed_count": 0,
            "changed": [],
            "content_hash": course_authoring_content_hash(workspace.course_dir),
            "blockers": [{"code": "inventory.skill_concepts_invalid", "message": str(exc)}],
        }

    operation = ReviseCourseInventoryOp(
        expected_content_hash=expected_content_hash,
        source=updated_source,
        reference_replacements=tuple(replacements),
        level=workspace.focus,
    )

    def finalize_response(response: JSON) -> None:
        response["summary"] = f"replaced Concepts for Skill '{updated_skill.name}' with {len(updated_skill.concepts)} Concept(s)"
        response["skill"] = _compiled_skill_summary(updated_skill)

    return _execute_inventory_mutation(
        workspace,
        source,
        operation,
        reference_replacements=canonical_replacements,
        include_structure_checks=True,
        include_inventory=include_inventory,
        finalize_response=finalize_response,
    )


class RevisionConceptSetInput(ToolInput):
    """Existing mixed-cascade wire input; synthetic sources use the focused tool."""

    name: str
    level: str | None = None
    kind: ConceptKind | None = None
    description: str = ""
    support_only: bool = False
    prerequisites: list[str] = Field(default_factory=list, validation_alias=AliasChoices("prerequisites", "depends_on"))
    skill: CourseConceptSetSkillInput | None = None
    concepts: list[ConceptInput | InheritedConceptInput] = Field(default_factory=list)

    @field_validator("description", mode="before")
    @classmethod
    def normalize_description(cls, value: str | None) -> str:
        return "" if value is None else value


class RevisionInventorySource(ToolInput):
    course: str
    language: str
    concept_sets: list[RevisionConceptSetInput]


def apply_revise_course_inventory(
    course: str,
    expected_content_hash: str,
    source: RevisionInventorySource,
    reference_replacements: list[TargetReferenceReplacement] | None = None,
    lesson_target_edits: list[LessonTargetsEdit] | None = None,
    task_creations: list[TargetTaskCreate] | None = None,
    task_edits: list[TargetTaskEdit] | None = None,
    task_order: list[str] | None = None,
    include_inventory: bool = False,
    level: str = "",
    track: str = "",
) -> InventoryMutationResponse:
    """Atomically apply inventory and target cascades; task outlines may have no lessons.

    Detail lists are bounded with totals. Set include_inventory=true for full details.
    """
    workspace = _resolve_course(course, level, track=track)
    if isinstance(source, RevisionInventorySource):
        source = CourseInventoryAuthoringSource.model_validate(source.model_dump(exclude_none=True, exclude_defaults=True))
    target = workspace.resolved_target
    if source.course != target.course:
        return {
            "course": target.course,
            "track": target.track,
            "level": target.level,
            "ok": False,
            "changed_count": 0,
            "blockers": [{"code": "inventory.course_mismatch", "source_course": source.course}],
        }
    conflict = _inventory_revision_conflict(workspace, expected_content_hash)
    if conflict is not None:
        return conflict
    previous_source = load_target_course_inventory(workspace.course_dir / "concepts.yaml")
    source = _preserve_inventory_identity(source, previous_source)
    replacements = list(reference_replacements or [])
    try:
        canonical_replacements = _canonical_reference_replacements(previous_source, source, replacements)
        explicit_sources = {replacement["from_ref"] for replacement in canonical_replacements}
        inferred_replacements = [
            replacement
            for replacement in infer_skill_type_reference_replacements(previous_source, source)
            if replacement.from_ref not in explicit_sources
        ]
        replacements.extend(inferred_replacements)
        canonical_replacements.extend(
            {"from_ref": replacement.from_ref, "to_ref": replacement.to_ref} for replacement in inferred_replacements
        )
    except ValueError as exc:
        return {
            **_context_payload("", workspace),
            "ok": False,
            "changed_count": 0,
            "changed": [],
            "content_hash": course_authoring_content_hash(workspace.course_dir),
            "blockers": [{"code": "inventory.reference_replacement_invalid", "message": str(exc)}],
        }
    operation = ReviseCourseInventoryOp(
        expected_content_hash=expected_content_hash,
        source=source,
        reference_replacements=tuple(replacements),
        lesson_target_edits=tuple(lesson_target_edits or []),
        task_creations=tuple(task_creations or []),
        task_edits=tuple(task_edits or []),
        task_order=tuple(task_order) if task_order is not None else None,
        level=target.level,
    )
    return _execute_inventory_mutation(
        workspace,
        previous_source,
        operation,
        reference_replacements=canonical_replacements,
        include_structure_checks=True,
        include_inventory=include_inventory,
    )


_REGISTERED_TOOL_MAP: dict[str, list[str]] = {
    "library": [],
    "guidance": [],
    "inspect": [],
    "edit": [],
    "check": [],
}


def create_server() -> FastMCP:
    _configure_logging()
    server = FastMCP(SERVER_NAME, log_level=os.environ.get("OPENL2_MCP_LOG_LEVEL", "INFO").upper())
    for bucket in _REGISTERED_TOOL_MAP.values():
        bucket.clear()

    def register_tool(fn: F, *, category: Literal["library", "guidance", "inspect", "edit", "check"]) -> None:
        server.tool()(_structured_tool(fn))
        _REGISTERED_TOOL_MAP[category].append(fn.__name__)
        # FastMCP currently rebuilds a TypedDict return annotation as a
        # Pydantic output model and drops the root ``additionalProperties``
        # constraint. The boundary adapter above still enforces the original
        # closed contract; keep the advertised MCP schema equally precise.
        registered = server._tool_manager._tools[fn.__name__]  # noqa: SLF001
        registered.fn_metadata.arg_model.model_config["extra"] = "forbid"
        registered.fn_metadata.arg_model.model_rebuild(force=True)
        registered.parameters = compact_input_schema(registered.fn_metadata.arg_model.model_json_schema(), name=fn.__name__)
        assert_typed_schema(registered.parameters, name=f"{fn.__name__} input")
        if registered.output_schema is None:
            raise TypeError(f"{fn.__name__} must declare a typed response contract")
        # The wire contains computed compatibility fields, including nested ones.
        # Advertising a validation schema makes standards-compliant clients reject
        # our own serialized response despite successful server-side validation.
        registered.output_schema = TypeAdapter(get_type_hints(fn)["return"]).json_schema(mode="serialization", by_alias=True)
        registered.output_schema["additionalProperties"] = False
        # Shared task mutation responses repeat lesson/validation references
        # enough to exhaust client reference expansion. Inline the complete
        # contract and enforce its rendering budget for every tool using it.
        if get_type_hints(fn).get("return") is TaskMutationResponse or fn.__name__ in {
            "apply_refactor_batch",
            "inspect_refactor_preview",
            "validate_task_material",
            "validate_task_prerequisites",
        }:
            registered.output_schema = inline_schema_refs(registered.output_schema)
            assert_inline_response_budget(registered.output_schema, name=fn.__name__)
        assert_typed_schema(registered.output_schema, name=f"{fn.__name__} output")

    register_tool(list_courses, category="guidance")
    register_tool(get_workspace_context, category="guidance")
    register_tool(inspect_course, category="guidance")
    register_tool(inspect_library, category="library")
    register_tool(search_library_concepts, category="library")
    register_tool(apply_library_concepts, category="library")
    register_tool(validate_library, category="library")
    register_tool(create_course, category="edit")
    register_tool(create_track, category="edit")
    register_tool(create_level, category="edit")
    register_tool(update_course_metadata, category="edit")
    register_tool(prepare_concept_design, category="guidance")
    register_tool(prepare_skill_design, category="guidance")
    register_tool(get_course_inventory, category="inspect")
    register_tool(get_level_inventory, category="inspect")
    register_tool(apply_set_exercise_source, category="edit")
    register_tool(apply_move_inventory_concepts, category="edit")
    register_tool(apply_replace_course_inventory, category="edit")
    register_tool(apply_add_course_concept_sets, category="edit")
    register_tool(apply_add_course_concept_set_members, category="edit")
    register_tool(apply_update_course_skill, category="edit")
    register_tool(apply_replace_course_skill_concepts, category="edit")
    register_tool(apply_revise_course_inventory, category="edit")
    register_tool(start_authoring_session, category="guidance")
    register_tool(begin_task_refactor, category="guidance")
    register_tool(get_task_refactor_status, category="guidance")
    register_tool(finalize_task_refactor, category="guidance")
    register_tool(abandon_task_refactor, category="guidance")
    register_tool(get_level_criteria, category="guidance")
    register_tool(list_tasks, category="inspect")
    register_tool(list_level_concepts, category="inspect")
    register_tool(list_inventory_audit_checks, category="inspect")
    register_tool(inspect_concept, category="inspect")
    register_tool(find_missing_concepts, category="inspect")
    register_tool(get_audit_summary, category="check")
    register_tool(list_audit_findings, category="check")
    register_tool(list_audit_checks, category="check")
    register_tool(inspect_task_arc, category="inspect")
    register_tool(inspect_lesson, category="inspect")
    register_tool(inspect_lesson_readiness, category="inspect")
    register_tool(inspect_task_design, category="inspect")
    register_tool(inspect_level_design, category="inspect")
    register_tool(find_available_concepts, category="inspect")
    register_tool(propose_concept_placement, category="inspect")
    register_tool(get_task_authoring_context, category="inspect")
    register_tool(render_course_material, category="inspect")
    register_tool(render_presentation_progression, category="inspect")
    register_tool(get_task_health, category="inspect")
    register_tool(validate_task_material, category="check")
    register_tool(validate_task_prerequisites, category="check")
    register_tool(validate_material_completeness, category="check")
    register_tool(apply_create_task, category="edit")
    register_tool(apply_set_level_outcomes, category="edit")
    register_tool(apply_update_level_criteria, category="edit")
    register_tool(apply_rename_task, category="edit")
    register_tool(apply_set_task_outcome, category="edit")
    register_tool(apply_set_task_register, category="edit")
    register_tool(apply_set_concept_dose_override, category="edit")
    register_tool(apply_set_task_level_outcomes, category="edit")
    register_tool(apply_set_integrative_lesson_modalities, category="edit")
    register_tool(apply_delete_task, category="edit")
    register_tool(apply_update_lesson_targets, category="edit")
    register_tool(apply_move_lesson_targets, category="edit")
    register_tool(apply_rehome_targets, category="edit")
    register_tool(prepare_refactor_operations, category="edit")
    register_tool(prepare_refactor_exercises, category="edit")
    register_tool(prepare_refactor_lessons, category="edit")
    register_tool(prepare_refactor_media_lessons, category="edit")
    register_tool(prepare_refactor_new_tasks, category="edit")
    register_tool(prepare_refactor_vocab_packs, category="edit")
    register_tool(prepare_refactor_occurrences, category="edit")
    register_tool(prepare_refactor_analysis, category="edit")
    register_tool(discard_refactor_batches, category="edit")
    register_tool(apply_refactor_batch, category="edit")
    register_tool(inspect_refactor_preview, category="inspect")
    register_tool(discard_refactor_previews, category="edit")
    register_tool(apply_update_exercise_targets, category="edit")
    register_tool(apply_add_lesson_exercise, category="edit")
    register_tool(apply_replace_lesson_exercise, category="edit")
    register_tool(apply_reorder_lesson_exercise, category="edit")
    register_tool(apply_set_listening_lesson, category="edit")
    register_tool(apply_set_video_lesson, category="edit")
    register_tool(apply_set_writing_lesson, category="edit")
    register_tool(apply_set_reading_lesson, category="edit")
    register_tool(apply_set_core_lesson, category="edit")
    register_tool(apply_set_perform_lesson, category="edit")
    register_tool(apply_set_role_play_lesson, category="edit")
    register_tool(get_vocab_packs, category="inspect")
    register_tool(apply_upsert_vocab_pack, category="edit")
    register_tool(apply_remove_vocab_pack, category="edit")
    register_tool(apply_reorder_vocab_packs, category="edit")
    register_tool(apply_recompute_vocab_pack_anchors, category="edit")
    register_tool(apply_replace_task_lessons, category="edit")
    register_tool(apply_move_task, category="edit")
    register_tool(check_course_health, category="check")
    register_tool(list_validation_groups, category="check")
    register_tool(inspect_validation_group, category="check")
    register_tool(prepare_audit_checks, category="check")
    register_tool(submit_audit_results, category="check")
    register_tool(clear_audit_results, category="check")
    register_tool(apply_annotation_match_exclusion, category="edit")
    register_tool(apply_annotation_match_exclusions, category="edit")
    register_tool(clear_annotation_match_exclusion, category="edit")
    register_tool(list_annotation_matches, category="inspect")
    register_tool(inspect_concept_set_providers, category="inspect")
    register_tool(inspect_course_progress, category="inspect")
    register_tool(get_text_annotation_candidates, category="inspect")
    register_tool(get_text_analysis_state, category="inspect")
    register_tool(apply_text_analysis_correction, category="edit")
    register_tool(apply_select_text_annotation, category="edit")
    register_tool(apply_choose_material_annotation, category="edit")
    register_tool(get_material_prediction_states, category="inspect")
    register_tool(apply_material_predictions, category="edit")
    register_tool(apply_migrate_material_analysis, category="edit")
    register_tool(apply_replace_construction_inventory, category="edit")
    register_tool(apply_audit_override, category="check")
    register_tool(clear_audit_override, category="check")

    return server


mcp = create_server()


def main() -> None:
    _configure_logging()
    logger.info("starting %s cwd=%s python=%s", SERVER_NAME, Path.cwd(), sys.executable)
    preflight_runtime_dependencies()
    mcp.run("stdio")


if __name__ == "__main__":
    main()
