"""Nested MCP wire contracts, independent of server registration.

Rule-specific evidence is JSON data; stable authoring objects have closed,
field-level contracts. Do not use JSON maps for objects with a known shape.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openl2.courses.analysis_store import TextLocation
from openl2.courses.annotation_validation import AnnotationIssue
from openl2.courses.audit_checks import BackgroundSpan
from openl2.courses.check_findings import CheckFinding, UncheckedCheck
from openl2.courses.concept_occurrences import ConceptOccurrence as MaterialConceptOccurrence
from openl2.courses.concept_proposals import ConceptSuggestionResult
from openl2.courses.dependency_patterns import PatternAlternatives
from openl2.courses.inventory_models import (
    CommunicativeExpressionConcept,
    CourseConceptSet,
    GenuineSkill,
    LexicalConcept,
    OrthographyConcept,
    PhraseResult,
    SkillConcept,
    SkillExamples,
)
from openl2.courses.json_types import JsonValue
from openl2.courses.level_files import LevelOutcome
from openl2.courses.linguistic_analysis import AnalysisToken
from openl2.courses.linguistic_coverage import LinguisticCoverage
from openl2.courses.target_load import LessonTargetLoad
from openl2.courses.task_files import (
    ConceptDoseOverride,
    InstructionalLessonTitle,
    ListeningTaskLesson,
    ReadingTaskLesson,
    TaskLesson,
    VideoTaskLesson,
    WritingTaskLesson,
)
from openl2.courses.teaching_plan import MaterialTeachingEvidence


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def __getitem__(self, key: str) -> Any:
        if key not in type(self).model_fields:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default) if key in type(self).model_fields else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in type(self).model_fields and getattr(self, key) is not None

    def keys(self) -> list[str]:
        return [k for k in type(self).model_fields if k in self.model_fields_set or getattr(self, k) is not None]


class TrackMetadata(WireModel):
    exercise_source: Literal["course", "runtime"] | None = None
    language: str | None = None
    instruction_language: str | None = None
    uses_library: str | None = None


class ValidationPolicy(WireModel):
    closure: Literal["strict", "open"]


class MetadataPatch(WireModel):
    exercise_source: Literal["course", "runtime"] | None = None
    course_id: str | None = None
    name: str | None = None
    framework_id: str | None = None
    language: str | None = None
    default_track: str | None = None
    default_level: str | None = None
    track_axis: Literal["implicit", "explicit"] | None = None
    level_axis: Literal["implicit", "explicit"] | None = None
    description: str | None = None
    levels: list[str] | None = None
    tracks: dict[str, TrackMetadata] | None = None
    validation: ValidationPolicy | None = None
    uses_library: str | None = None


class Metadata(MetadataPatch):
    instruction_language: str | None = None


class Criteria(WireModel):
    title: str | None = None
    outcomes: list[LevelOutcome] | None = None
    summary: str | None = None
    can_do: list[str] | None = None
    conditions: list[str] | None = None
    boundaries: list[str] | None = None
    register: list[str] | None = None
    success_signals: list[str] | None = None


class LessonAddress(WireModel):
    task_id: str
    type: Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"]
    name: str | None = None


class LessonSummary(WireModel):
    target_load: LessonTargetLoad
    lesson: LessonAddress
    target_refs: list[str]
    target_count: int
    exercise_count: int
    has_scenario: bool
    modalities: list[Literal["listening_speaking", "reading_writing"]] | None = None
    key: str | None = None
    course_order: int | None = None
    task_index: int | None = None


class ConceptOccurrence(WireModel):
    task_id: str
    task_index: int
    task_outcome: str
    lesson: LessonAddress


class ConceptReference(WireModel):
    ref: str
    known: bool
    skill: str
    concept: str
    kind: str | None = None
    skill_type: str | None = None
    concept_level: str | None = None
    concept_pos: str | None = None
    concept_sense: str | None = None
    concept_sets: list[str] | None = None
    occurrences: list[ConceptOccurrence] | None = None
    availability: Literal["available_before", "schedulable_before", "unavailable"] | None = None
    owner_lesson: LessonAddress | None = None
    owner_course_order: int | None = None


class ValidationCounts(WireModel):
    linguistic_coverage: LinguisticCoverage | None = None
    status: str | None = None
    validation_status: str | None = None
    validated_task_count: int | None = None
    issue_count: int
    error_count: int
    warning_count: int
    info_count: int


class IssueMessage(WireModel):
    finding_id: str | None = None
    title: str | None = None
    severity: Literal["ERROR", "WARN", "INFO"]
    rule: str
    subject_type: str
    subject_id: str
    message: str
    level: str
    scenario_index: int | None = None
    turn_index: int | None = None
    exercise_index: int | None = None


class ValidationIssue(IssueMessage):
    finding: CheckFinding | None = None
    details: dict[str, JsonValue]


class MutationIssueSummary(IssueMessage):
    """Issue address and message; inspect validation or audit tools for details."""

    details_omitted: bool = False
    lesson_index: int | None = None
    lesson_name: str | None = None
    exercise_id: str | None = None
    scenario_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def summarize_details(cls, value: object) -> object:
        if isinstance(value, dict):
            value = dict(value)
            value.pop("finding", None)  # Full actionable records are available through check inspection.
            details = value.pop("details", None)
            value["details_omitted"] = bool(details)
            if isinstance(details, dict):
                for key in ("lesson_index", "lesson_name", "exercise_index", "exercise_id", "scenario_index", "scenario_id", "turn_index"):
                    if not value.get(key) and details.get(key) is not None:
                        value[key] = details[key]
        return value


class TaskPracticeLocation(WireModel):
    exercise_index: int


class UnannotatedConceptSpan(WireModel):
    text: str
    start: int
    end: int
    candidate_concept_refs: list[str]


class UnannotatedContentSpan(WireModel):
    text: str
    start: int
    end: int


class TaskDiagnosticDetails(WireModel):
    new_target_count: int | None = None
    review_target_count: int | None = None
    target_load: LessonTargetLoad | None = None

    """Rule-specific details for task material and prerequisite diagnostics."""

    address: TextLocation | None = None
    material_key: str | None = None
    provider: str | None = None
    start: int | None = None
    end: int | None = None
    concept_labels: dict[str, str] | None = None
    task_outcome: str | None = None
    lesson_title: str | None = None
    unchecked: list[str] | None = None
    unchecked_checks: list[UncheckedCheck] | None = None
    group: str | None = None

    skill_key: str | None = None
    skill_name: str | None = None
    target_refs: list[str] | None = None

    # Each rule in courses.task_validation emits a subset of these fields.
    # Extend this closed contract when adding a new task diagnostic field.

    task_id: str | None = None
    expected: str | None = None
    actual: str | None = None
    index: int | None = None
    level_outcome_refs: list[str] | None = None
    concept_ref: str | None = None
    prerequisite: str | None = None
    concept_refs: list[str] | None = None
    first_attached_task: str | None = None
    lesson_name: str | None = None
    lesson_index: int | None = None
    lesson_type: Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"] | None = None
    exercise_id: str | None = None
    exercise_index: int | None = None
    exercise_type: Literal["presentation", "utterance"] | None = None
    previous_lesson_index: int | None = None
    previous_exercise_index: int | None = None
    scenario_id: str | None = None
    scenario_index: int | None = None
    previous_scenario_index: int | None = None
    turn_index: int | None = None
    learner_turn_count: int | None = None
    minimum_learner_turn_count: int | None = None
    cue_turn_count: int | None = None
    practice_exercise_count: int | None = None
    practice_exercises: list[TaskPracticeLocation] | None = None
    material_kind: Literal["exercise", "scenario", "listening", "reading", "writing"] | None = None
    block_id: str | None = None
    cue_id: str | None = None
    role: Literal["learner", "nonlearner"] | None = None
    field: Literal["text", "expect"] | None = None
    closure_role: Literal["learner_target", "partner_context"] | None = None
    severity_reason: Literal["strict_closure"] | None = None
    text_preview: str | None = None
    target_text: str | None = None
    parent_concept_ref: str | None = None
    child_concept_ref: str | None = None
    child_surface: str | None = None
    slot_type: str | None = None
    concept_set: str | None = None
    allowed_concept_sets: list[str] | None = None
    filler_concept_refs: list[str] | None = None
    placeholders: list[str] | None = None
    placeholder_count: int | None = None
    annotated_slot_count: int | None = None
    background_slot_count: int | None = None
    missing_slot_count: int | None = None
    annotation_gaps: list[UnannotatedConceptSpan] | None = None
    unannotated_spans: list[UnannotatedContentSpan] | None = None
    annotation_gaps_omitted_count: int | None = None
    annotation_match_ids: list[str] | None = None


class TaskValidationIssue(IssueMessage):
    finding: CheckFinding | None = None
    details: TaskDiagnosticDetails


class ValidationError(WireModel):
    path: str
    type: str
    message: str


class ValidationErrorGroup(WireModel):
    type: str
    message: str
    count: int
    sample_paths: list[str]


class ValidationSnapshot(WireModel):
    validation_status: str
    summary: dict[str, int]
    rule_counts: dict[str, int]
    pipeline: str | None = None
    scope: str | None = None
    issue_count: int | None = None
    issues: list[ValidationIssue] | None = None
    issue_details_omitted_count: int | None = None


class ValidationChange(WireModel):
    before: dict[str, ValidationSnapshot]
    after: dict[str, ValidationSnapshot]


class MutationValidationSnapshot(ValidationSnapshot):
    issues: list[MutationIssueSummary] | None = None


class MutationValidationChange(WireModel):
    before: dict[str, MutationValidationSnapshot]
    after: dict[str, MutationValidationSnapshot]


class MaterialValidation(ValidationCounts):
    rules: list[str] | None = None
    issues: list[ValidationIssue] | None = None
    validated_tasks: list[str] | None = None
    issues_omitted_count: int | None = None


class BatchValidation(WireModel):
    status: Literal["pass", "fail"]
    affected_task_ids: list[str]
    validated_task_ids: list[str]
    task_material: MaterialValidation
    prerequisites: MaterialValidation


class AuditImpact(WireModel):
    check_count: int
    counts_by_scope: dict[str, int]
    check_ids_by_scope: dict[str, list[str]]


class PositionChange(WireModel):
    lesson_key: str
    before_order: int | None
    after_order: int | None


class ScheduleDiff(WireModel):
    before_lesson_count: int
    after_lesson_count: int
    changed_position_count: int
    changed_positions: list[PositionChange]


class TaskLoad(WireModel):
    core_target_load: LessonTargetLoad
    index: int
    task_id: str
    outcome: str
    core_target_count: int
    practice_lesson_types: list[Literal["perform", "role_play"]]
    scenario_learner_turn_counts: list[int]
    communicative_expression_practice_gap_count: int
    validation_issue_count: int | None = None


class LevelDesignSummary(WireModel):
    task_count: int
    lesson_count: int
    core_lesson_count: int
    perform_lesson_count: int
    role_play_lesson_count: int
    core_target_outlier_count: int
    validation_status: str
    validation_issue_count: int
    validation_error_count: int
    validation_warning_count: int
    validation_rule_counts: dict[str, int]
    validation_scope: Literal["level", "affected_tasks"]


class LevelDesign(WireModel):
    summary: LevelDesignSummary
    core_target_outliers: list[TaskLoad]
    tasks: list[TaskLoad]
    schedule: list[LessonSummary]


class MutationAudit(WireModel):
    skipped: bool
    findings: list[ValidationIssue] | None = None
    count: int | None = None
    reason: str | None = None
    validation_errors: list[ValidationIssue] | None = None
    ran: list[str] | None = None
    finding_count: int | None = None
    validation_error_count: int | None = None
    ran_count: int | None = None


class TaskMutationAudit(MutationAudit):
    findings: list[MutationIssueSummary] | None = None
    validation_errors: list[MutationIssueSummary] | None = None


class MutationRefactor(WireModel):
    audit_deferred: bool
    refactor_id: str
    status: str
    operation_count: int
    affected_task_count: int
    affected_task_ids: list[str]
    requires_arc_audit: bool


class TargetStats(WireModel):
    target_count: int
    owning_skill_count: int | None = None
    exercise_id: str | None = None


class LessonTargetChange(WireModel):
    lesson: LessonAddress
    before: TargetStats
    after: TargetStats


class ExerciseSummary(WireModel):
    id: str
    type: Literal["presentation", "utterance"]
    position: int
    lesson: LessonAddress


class ExerciseChange(WireModel):
    id: str | None = None
    lesson: LessonAddress | None = None
    exercise_id: str | None = None
    before: ExerciseSummary | TargetStats | None
    after: ExerciseSummary | TargetStats | None


class AuditCheck(WireModel):
    check_id: str
    scope: str
    status: Literal["not_checked", "stale", "clean", "findings"]
    finding_count: int


class AuditFinding(WireModel):
    finding_id: str
    check_id: str
    rule_id: str
    object_ref: str
    severity: Literal["error", "warn"]
    message: str
    suggestion: str | None = None
    evidence: dict[str, JsonValue] | None = None
    audited_at: str
    overridden: bool
    stale: bool
    stale_reason: str | None = None


class AuditOverride(WireModel):
    finding_id: str
    revision: str
    note: str
    accepted_at: str


class AuditDebt(WireModel):
    count: int
    not_checked_count: int
    stale_count: int
    by_scope: dict[str, dict[str, int]]
    checks: list[str] | None = None


class AuditCheckSummary(WireModel):
    count: int
    needs_review_count: int
    not_checked_count: int
    stale_count: int
    clean_count: int
    findings_count: int
    by_scope: dict[str, dict[str, int]]


class CountGroup(WireModel):
    key: list[str]
    count: int


class GroupSummary(WireModel):
    group_count: int
    groups: list[CountGroup]
    returned_count: int
    omitted_count: int


class AuditFindingSummary(WireModel):
    count: int
    fresh_count: int
    stale_count: int
    overridden_count: int
    by_rule: GroupSummary
    by_subject: GroupSummary


class ValidationInspect(WireModel):
    tool: Literal["inspect_validation_group"]
    group_id: str


class ValidationGroup(WireModel):
    group_id: str
    kind: Literal["validation_issue"]
    severity: Literal["ERROR", "WARN", "INFO"]
    rule: str
    subject_type: str
    count: int
    affected_subject_count: int
    sample_subjects: list[str]
    inspect: ValidationInspect


class MissingMaterialTask(WireModel):
    index: int
    task_id: str
    outcome: str


class AuthoringContext(WireModel):
    framework: str
    language: str
    focus_level: str
    available_levels: list[str]
    uses_library: str | None = None


class SessionBrief(WireModel):
    purpose: str
    workflow: list[str]
    decision_rules: list[str] | None = None


class UnresolvedConcept(WireModel):
    index: int
    selector: str | dict[str, str]
    reason: Literal["ambiguous", "no_match"]
    candidates: list[ConceptReference]


class ConceptList(WireModel):
    course: str
    track: str
    level: str
    concept_count: int
    target_occurrence_count: int
    match_count: int
    concepts: list[ConceptReference]
    offset: int
    limit: int
    returned: int
    has_more: bool
    query: str
    skill_name: str
    skill_type: str


class MissingConcepts(WireModel):
    course: str
    track: str
    level: str
    selector_count: int
    required_count: int
    resolved_count: int
    covered_count: int
    missing_count: int
    unresolved_count: int
    ambiguous_count: int
    no_match_count: int
    covered_concepts: list[ConceptReference]
    covered_concepts_omitted_count: int
    unresolved: list[UnresolvedConcept]
    unresolved_omitted_count: int
    match_count: int
    missing_concepts: list[ConceptReference]
    concepts: list[ConceptReference]
    offset: int
    limit: int
    returned: int
    has_more: bool
    query: str
    skill_name: str
    skill_type: str


class Scenario(WireModel):
    id: str | None = None
    title: str | None = None
    setting: str | None = None
    turns: list[ScriptTurn] | None = None


class ScriptTurn(WireModel):
    role: str
    text: str | None = None
    annotated_text: str | None = None
    expect: str | None = None
    expect_annotated_text: str | None = None
    concept_occurrences: list[MaterialConceptOccurrence] | None = None
    achieved_goals: list[str] | None = None


class Presentation(WireModel):
    concept_occurrences: list[MaterialConceptOccurrence] | None = None
    type: Literal["presentation"]
    id: str | None = None
    presentation_concepts: list[str]
    explanation: str | None = None
    text: str | None = None
    annotated_text: str | None = None


class Utterance(WireModel):
    concept_occurrences: list[MaterialConceptOccurrence] | None = None
    type: Literal["utterance"]
    id: str | None = None
    text: str | None = None
    annotated_text: str | None = None




class Media(WireModel):
    type: Literal["youtube"]
    url: str
    role: Literal["primary_input", "example", "review"]
    match_reason: str | None = None


class RolePlay(WireModel):
    title: str
    emoji: str | None = None
    setting: str
    character_name: str
    character_role: str
    partner_instructions: str | None = None
    character_gender: str | None = None
    register: Literal["informal", "neutral", "formal"] | None = None
    opening_question: str
    annotated_text: str | None = None
    goals: list[str]
    example_scenario: Scenario


class LessonConcept(WireModel):
    ref: str


class CoreLesson(WireModel):
    type: Literal["core"]
    concept_dose_override: ConceptDoseOverride | None = None
    title: InstructionalLessonTitle
    introduction: str | None = None
    concepts: list[str | LessonConcept] | None = None
    exercises: list[Presentation | Utterance] | None = None


class PerformLesson(WireModel):
    type: Literal["perform"]
    introduction: str | None = None
    modalities: list[Literal["listening_speaking", "reading_writing"]] | None = None
    scenario: Scenario


class RolePlayLesson(WireModel):
    type: Literal["role_play"]
    introduction: str | None = None
    modalities: list[Literal["listening_speaking", "reading_writing"]] | None = None
    role_play: RolePlay


class TaskDocument(WireModel):
    task: str
    concept_dose_override: ConceptDoseOverride | None = None
    outcome: str | None = None
    level_outcome_refs: list[str] | None = None
    register: Literal["informal", "neutral", "formal"] | None = None
    media: list[Media] | None = None
    lessons: list[CoreLesson | PerformLesson | RolePlayLesson | ListeningTaskLesson | VideoTaskLesson | WritingTaskLesson | ReadingTaskLesson]


class TaskSummary(WireModel):
    task_label: str
    lesson_count: int
    scheduled_target_count: int
    new_target_count: int
    review_target_count: int
    declared_target_count: int
    index: int
    id: str
    task_id: str
    material_id: str
    outcome: str
    level_outcome_refs: list[str]
    integrative_modalities: list[Literal["listening_speaking", "reading_writing"]]
    register: Literal["informal", "neutral", "formal"] = Field()
    concept_count: int
    exercise_count: int
    scenario_count: int
    validation: ValidationCounts | None = None
    lessons: list[LessonSummary] | None = None
    document: TaskDocument | None = None


class ScenarioMetric(WireModel):
    scenario_index: int
    title: str
    turn_count: int
    learner_turn_count: int
    meets_learner_turn_floor: bool


class ScenarioConceptGap(WireModel):
    rule: str | None = None
    scenario_index: int | None = None
    turn_index: int | None = None
    concept_ref: str | None = None


class CommunicativeExpressionPracticeGap(WireModel):
    concept_ref: str




class LessonTargets(WireModel):
    lifetime_target_count: int
    targets_by_lesson: list[LessonSummary]


class TaskDesign(WireModel):
    task_id: str
    outcome: str
    concepts: LessonTargets
    spare_target_capacity: int | None = None
    material_counts: dict[str, int]
    exercise_type_counts: dict[str, int]
    scenario_metrics: list[ScenarioMetric]
    deterministic_signals: dict[str, bool]
    unpracticed_scenario_concepts: list[ScenarioConceptGap]
    communicative_expression_targets_missing_practice: list[CommunicativeExpressionPracticeGap]
    validation_summary: ValidationCounts


class VocabPackSummary(WireModel):
    pack: str
    title: str
    topic: str
    category: Literal["topical", "exam"]
    after_task: str
    slot_refs: list[str]
    concept_count: int
    concepts: list[str]
    exercise_count: int
    exercises: list[Presentation | Utterance] | None = None


class TaskAudit(WireModel):
    needs_audit_count: int | None = None
    needs_review_count: int | None = None
    finding_count: int
    check_id: str | None = None
    related_check_ids: dict[str, list[str]] | None = None
    findings: list[AuditFinding] | None = None
    checks: list[AuditCheck] | None = None
    statuses: list[AuditCheck] | None = None


class StaticValidation(WireModel):
    linguistic_coverage: LinguisticCoverage | None = None
    summary: dict[str, int]
    rule_counts: dict[str, int]
    issues: list[ValidationIssue]
    issue_count: int


class RecruitedLesson(WireModel):
    lesson: LessonAddress
    concept_refs: list[str]


class Placement(WireModel):
    placement: Literal["downstream_reuse", "core", "vocab_pack", "core_or_new_task"]
    task_id: str
    outcome: str
    score: float
    reason: str
    suggested_lesson: LessonAddress | None
    recommended_tool: str | None
    recruited_by: list[RecruitedLesson]
    requires_judgment: bool


class NewTaskOption(WireModel):
    placement: Literal["new_task"]
    recommended_when: str


class RefactorValidation(WireModel):
    validation_status: str
    new_error_count: int
    remaining_baseline_error_count: int
    rule_counts: dict[str, int]
    sample: list[ValidationIssue]
    sample_omitted_count: int


class RequiredAuditScope(WireModel):
    required: bool
    check_count: int
    next_check_ids: list[str]
    omitted_check_count: int


class RequiredAudits(WireModel):
    ready: bool
    pending_check_count: int
    prepare_tool: str
    submit_tool: str
    scopes: dict[str, RequiredAuditScope]


class TaskArcAudit(WireModel):
    required: bool
    attributable_finding_count: int
    total_finding_count: int
    unrelated_debt_count: int
    unrelated_sample_task_ids: list[str]


class RefactorAudits(WireModel):
    status: str
    execution: str
    required: RequiredAudits
    blocking_finding_count: int
    task_finding_count: int | None = None
    task_arc: TaskArcAudit | None = None


Scenario.model_rebuild()


class ExistingConcept(WireModel):
    ref: str
    text: str
    sense: str
    pos: str | None = None
    kind: str | None = None
    skill: str | None = None


class ContextLicense(WireModel):
    id: str
    rule: str
    examples: list[str]


class ExerciseRubric(WireModel):
    purpose: str
    good: list[str]
    flag: list[str]


class QualityRubric(WireModel):
    summary: str
    context_licenses: list[ContextLicense]
    by_type: dict[str, ExerciseRubric]


class Guideline(WireModel):
    topic: str
    title: str
    summary: str
    related_checks: list[str]
    rules: list[str] | None = None
    rubrics: dict[str, QualityRubric] | None = None
    level_criteria: Criteria | None = None


class AnnotationFilled(WireModel):
    path: str
    text_preview: str
    annotated_text: str


class AnnotationSkipped(WireModel):
    path: str
    reason: str
    text_preview: str
    submit_field: str
    ambiguous_surfaces: list[str] | None = None


class AnnotationError(WireModel):
    path: str | None = None
    message: str


class AnnotationReport(WireModel):
    enabled: bool
    mode: Literal["template_candidates"] | None = None
    filled_count: int
    skipped_count: int
    error_count: int
    filled: list[AnnotationFilled]
    skipped: list[AnnotationSkipped]
    errors: list[AnnotationError]


class DeferredValidation(WireModel):
    issue_count: int
    rule_counts: dict[str, int]
    review_at: list[str]


class ConceptSetMapping(WireModel):
    disposition: str
    concept_set_ref: str
    name: str
    concept_refs: list[str]
    skill_ref: str | None = None
    skill_type: str | None = None


class InventoryBlocker(WireModel):
    code: str
    message: str | None = None
    expected_content_hash: str | None = None
    actual_content_hash: str | None = None
    ref: str | None = None
    task_id: str | None = None
    path: str | None = None
    lesson_index: int | None = None
    name: str | None = None
    source_course: str | None = None
    missing: list[str] | None = None
    unknown: list[str] | None = None
    occurrence_count: int | None = None
    reference_count: int | None = None


class ConceptBlocker(ConceptSuggestionResult):
    code: str


class LessonReadiness(WireModel):
    lesson: LessonAddress
    key: str
    target_refs: list[str]
    annotation_refs: list[str]
    available_before: list[ConceptReference]
    support_only: list[ConceptReference]
    schedulable_before: list[ConceptReference]
    unavailable: list[ConceptReference]
    unknown_refs: list[str]
    ok: bool


class AuditConceptValue(WireModel):
    kind: Literal["lexical", "communicative_expression", "skill", "orthography"]
    key: str
    text: str
    language: str | None = None
    sense: str | None = None
    pos: str | None = None
    authoring_id: str | None = None
    aliases: list[str] | None = None
    decomposition: str | None = None
    realizes_concept: str | None = None
    owning_skill: str | None = None
    dependency_only: bool | None = None
    explicit_annotation_required: bool | None = None
    roles: dict[str, str] | None = None
    pattern: str | PatternAlternatives | None = None
    practice: list[str] | None = None
    examples: SkillExamples | None = None
    features: dict[str, str] | None = None
    coverage_anchors: list[str] | None = None
    result: PhraseResult | None = None


class AuditSkillIdentity(WireModel):
    key: str | None = None
    name: str
    type: str


class AuditTarget(WireModel):
    ref: str | None = None
    id: int | None = None
    kind: Literal["lexical", "communicative_expression", "skill", "orthography", "unknown"] | None = None
    text: str | None = None
    sense: str | None = None
    pos: str | None = None
    skill: AuditSkillIdentity | None = None


class AuditTaskValue(WireModel):
    task: str
    concept_dose_override: ConceptDoseOverride | None = None
    outcome: str
    level_outcome_refs: list[str] | None = None
    register: Literal["informal", "neutral", "formal"] = Field()
    targets: list[AuditTarget]


class AuditPracticeMentions(WireModel):
    core_utterance: list[int] | None = None
    perform_reply: list[int] | None = None
    illustrative_reply: list[int] | None = None
    partner: list[int] | None = None
    passage: list[int] | None = None
    reading_question: list[int] | None = None
    recording: list[int] | None = None
    writing_support: list[int] | None = None


class AuditSequenceTask(WireModel):
    task: str
    outcome: str
    level_outcome_refs: list[str]
    integrative_modalities: list[Literal["listening_speaking", "reading_writing"]]
    register: Literal["informal", "neutral", "formal"] = Field()
    target_ids: list[int]
    target_count: int
    new_target_ids: list[int]
    new_target_count: int
    concept_set_ids: list[int]
    prerequisite_task_ids: list[str]
    unmet_prerequisite_target_ids: list[int]
    unmet_prerequisite_concept_set_ids: list[int]
    core_target_ids: list[int] | None = None
    practice_mentions: AuditPracticeMentions | None = None
    position: int | None = None
    level: str | None = None
    level_position: int | None = None
    course_position: int | None = None


class AuditPracticeEvidence(WireModel):
    type: Literal["perform", "role_play", "listening", "reading", "writing", "video"]
    title: str
    name: str | None = None
    evidence: str


class AuditLevelTask(AuditSequenceTask):
    register: Literal["informal", "neutral", "formal"] = Field()
    practice: list[AuditPracticeEvidence]


class AuditSequenceValue(WireModel):
    level: str
    tasks: list[AuditLevelTask]


class AuditLessonPosition(WireModel):
    concept_dose_override: ConceptDoseOverride | None = None
    position: int
    ref: str
    type: Literal["core", "perform", "role_play", "listening", "video", "writing", "reading"]
    name: str | None = None
    modalities: list[Literal["listening_speaking", "reading_writing"]] | None = None


class AuditMaterialValue(WireModel):
    task: str
    concept_dose_override: ConceptDoseOverride | None = None
    outcome: str
    level_outcome_refs: list[str] | None = None
    register: Literal["informal", "neutral", "formal"] = Field()
    media: list[Media]
    lesson_refs: list[str]
    lesson_sequence: list[AuditLessonPosition]
    exercise_refs: list[str]


class AuditCourseValue(WireModel):
    course: str
    language: str
    levels: list[str]
    title: str
    description: str
    track_axis: Literal["explicit", "implicit"]
    level_axis: Literal["explicit", "implicit"]


class AuditSkillClusterValue(WireModel):
    course: str
    skill_keys: list[str]


class AuditLevelCriteria(WireModel):
    level: str
    exit_criteria: Criteria


class AuditConceptSetSummary(WireModel):
    id: int
    name: str
    depends_on_ids: list[int]
    depends_on_target_ids: list[int]
    first_task_id: str | None = None






class AuditPracticeAlternative(WireModel):
    exercise_ref: str
    type: Literal["presentation", "utterance"]
    text: str


class AuditStructuralDefinition(WireModel):
    text: str


class AuditUnresolvedProvider(WireModel):
    unresolved: Literal[True]


class AuditAnnotationReview(WireModel):
    selection: Literal["authored", "missing"]
    facts_revision: str
    facts: list[AnalysisToken] | None
    facts_status: Literal["stale", "available", "unavailable"]
    unchecked: list[str]
    validation_issues: list[AnnotationIssue]
    focus: list[str]
    teaching: MaterialTeachingEvidence | None = None
    previously_taught: list[str]
    concepts: dict[str, LexicalConcept | CommunicativeExpressionConcept | OrthographyConcept | SkillConcept | AuditStructuralDefinition]
    provider_sets: dict[str, CourseConceptSet | AuditUnresolvedProvider]
    provider_revision: str


class AuditContext(WireModel):
    open_background: list[BackgroundSpan] | None = None
    exercise_source: Literal["course", "runtime"] | None = None
    practice_alternatives: list[AuditPracticeAlternative] | None = None
    level: str | None = None
    level_criteria: Criteria | list[AuditLevelCriteria] | None = None
    tasks: list[AuditSequenceTask] | None = None
    targets: list[AuditTarget] | None = None
    concept_sets: list[AuditConceptSetSummary | CourseConceptSet] | None = None
    annotation_review: AuditAnnotationReview | None = None
    annotation_reviews: dict[str, AuditAnnotationReview] | None = None


class ConceptAuditObject(WireModel):
    object_ref: str
    object: Literal["concept"]
    value: AuditConceptValue


class SkillAuditObject(WireModel):
    object_ref: str
    object: Literal["skill"]
    value: GenuineSkill


class ConceptSetAuditObject(WireModel):
    object_ref: str
    object: Literal["concept_set"]
    value: CourseConceptSet


class SkillClusterAuditObject(WireModel):
    object_ref: str
    object: Literal["skill_cluster"]
    value: AuditSkillClusterValue


class TaskAuditObject(WireModel):
    object_ref: str
    object: Literal["task"]
    value: AuditTaskValue
    review_markdown: str | None = None


class AuditVocabPackValue(WireModel):
    pack: str
    title: str
    topic: str
    category: Literal["topical", "exam"]
    priority: Literal["normal", "high"] = "normal"
    after_task: str
    slot_refs: list[str] = Field(default_factory=list)
    targets: list[AuditTarget]
    exercises: list[Presentation | Utterance] = Field(default_factory=list)


class VocabPackAuditObject(WireModel):
    object_ref: str
    object: Literal["vocab_pack"]
    value: AuditVocabPackValue
    review_markdown: str | None = None


class SequenceAuditObject(WireModel):
    object_ref: str
    object: Literal["task_sequence"]
    value: AuditSequenceValue


class LessonAuditObject(WireModel):
    object_ref: str
    object: Literal["lesson"]
    value: TaskLesson
    review_markdown: str | None = None


class ExerciseAuditObject(WireModel):
    object_ref: str
    object: Literal["exercise"]
    value: Presentation | Utterance
    review_markdown: str | None = None


class MaterialAuditObject(WireModel):
    object_ref: str
    object: Literal["task_material"]
    value: AuditMaterialValue


class CourseAuditObject(WireModel):
    object_ref: str
    object: Literal["course"]
    value: AuditCourseValue


class AuditContent(WireModel):
    language: str
    instruction_language: str | None = None
    objects: list[
        Annotated[
            ConceptAuditObject
            | SkillAuditObject
            | ConceptSetAuditObject
            | SkillClusterAuditObject
            | TaskAuditObject
            | VocabPackAuditObject
            | SequenceAuditObject
            | LessonAuditObject
            | ExerciseAuditObject
            | MaterialAuditObject
            | CourseAuditObject,
            Field(discriminator="object"),
        ]
    ]
    context: AuditContext | None = None


class PreparedBatchResponse(WireModel):
    course: str
    track: str
    level: str
    batch_id: str
    operation_count: int
    operation_kinds: list[
        Literal[
            "set_task_outcome",
            "set_task_level_outcomes",
            "set_integrative_lesson_modalities",
            "move_task",
            "update_lesson_targets",
            "move_lesson_targets",
            "update_exercise_targets",
            "add_lesson_exercise",
            "replace_lesson_exercise",
            "reorder_lesson_exercise",
            "replace_task_lessons",
            "replace_media_lesson",
            "set_exercise_occurrences",
            "set_turn_occurrences",
            "set_text_analysis",
            "rehome_lesson_targets",
            "create_task",
            "upsert_vocab_pack",
            "remove_vocab_pack",
        ]
    ]
    summaries: list[str]
    expires_in_seconds: int


class DiscardBatchResponse(WireModel):
    discarded_batch_ids: list[str]


class RefactorIssue(IssueMessage):
    lesson: LessonAddress | None = None
    lesson_index: int | None = None
    exercise_id: str | None = None
    scenario_id: str | None = None
    source_pointer: str | None = None
    field: str | None = None
    role: str | None = None
    text_preview: str | None = None
    concept_ref: str | None = None


class RefactorMaterialValidation(ValidationCounts):
    rule_counts: dict[str, int]
    rules: list[str] | None = None
    issues: list[RefactorIssue] | None = None
    validated_tasks: list[str] | None = None
    issues_omitted_count: int | None = None


class RefactorBatchValidation(WireModel):
    status: Literal["pass", "fail"]
    new_error_count: int | None = None
    new_errors: list[RefactorIssue] | None = None
    remaining_baseline_error_count: int | None = None
    affected_task_ids: list[str]
    validated_task_ids: list[str]
    task_material: RefactorMaterialValidation
    prerequisites: RefactorMaterialValidation


class RefactorAudit(WireModel):
    skipped: bool
    findings: list[IssueMessage] | None = None
    count: int | None = None
    reason: str | None = None
    validation_errors: list[IssueMessage] | None = None
    ran: list[str] | None = None
    finding_count: int | None = None
    validation_error_count: int | None = None
    ran_count: int | None = None


class RefactorAuditImpact(WireModel):
    check_count: int
    counts_by_scope: dict[str, int]


class RefactorScheduleDiff(ScheduleDiff):
    changed_positions_omitted_count: int


class RefactorAuditCheck(WireModel):
    scope: Literal["concept", "skill", "concept_set", "skill_cluster", "exercise", "lesson", "task", "task_material", "level", "course"]
    check_id: str


RefactorReportSection = Literal[
    "issues",
    "new_errors",
    "schedule_changes",
    "audit_checks",
    "summaries",
    "changed_files",
    "affected_tasks",
    "validated_tasks",
    "audit_findings",
    "validation_errors",
    "audit_validation_errors",
]


class RefactorReportPage(WireModel):
    report_id: str
    section: RefactorReportSection
    count: int
    offset: int
    returned_count: int
    has_more: bool
    next_offset: int | None
    items: list[RefactorIssue | PositionChange | RefactorAuditCheck | ValidationError | str]


class DiscardRefactorReportsResponse(WireModel):
    discarded_report_ids: list[str]
