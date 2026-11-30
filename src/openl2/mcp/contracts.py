"""Public MCP response contracts.

All MCP response contracts are strict Pydantic models (``extra="forbid"``).
"""

from __future__ import annotations

from typing import Literal

from openl2.courses.audit_checks import AuditClearSummary, CheckStatus, PreparedRule
from openl2.courses.concept_authoring_rules import ResolvedConceptAuthoringRules
from openl2.courses.course_rulebook import RuleScope
from openl2.courses.gloss_sources import GlossCandidate, GlossSource
from openl2.courses.inventory_models import (
    CourseInventoryAuthoringSource,
    PartOfSpeech,
    SkillType,
    TargetCourseInventory,
)
from openl2.courses.json_types import JsonValue
from openl2.mcp import payloads as wire


class ContractModel(wire.WireModel):
    pass


class ProposalContract(ContractModel):
    tool: str
    argument: str


class ConceptDesignQueryContract(ContractModel):
    text: str
    pos: PartOfSpeech | None = None
    intended_sense: str | None = None
    context: str


class DictionaryEvidence(ContractModel):
    language: str
    text: str
    pos: PartOfSpeech | None = None
    sources_queried: list[GlossSource]
    candidates: list[GlossCandidate]
    related_forms: list[str]
    errors: list[str]
    candidate_count: int
    returned_candidate_count: int
    omitted_candidate_count: int | None = None


class PreparedConceptQuery(ContractModel):
    index: int
    query: ConceptDesignQueryContract
    dictionary: DictionaryEvidence
    existing_concepts: list[wire.ExistingConcept]


class PrepareConceptDesignResponse(ContractModel):
    ok: Literal[True] = True
    course: str | None = None
    track: str | None = None
    level: str | None = None
    language: str
    rules: ResolvedConceptAuthoringRules
    queries: list[PreparedConceptQuery]
    proposal_contract: ProposalContract
    next_tools: list[str]
    mutated: Literal[False] = False


class SkillDesignStage(ContractModel):
    objective: str
    rules: list[str]


class SkillTypeDecision(ContractModel):
    type: SkillType
    when: str
    boundary: str


class SkillTypeSelectionStage(ContractModel):
    objective: str
    decision_tree: list[SkillTypeDecision]


class SkillConceptTypeGuidance(ContractModel):
    type: SkillType
    rules: list[str]
    examples: list[str]


class SkillConceptGenerationStage(ContractModel):
    objective: str
    common_rules: list[str]
    by_type: list[SkillConceptTypeGuidance]


class SkillDesignExampleConcept(ContractModel):
    text: str
    sense: str | None = None


class SkillDesignExampleSkill(ContractModel):
    name: str
    type: SkillType
    concepts: list[SkillDesignExampleConcept]


class SkillDesignExample(ContractModel):
    request: str
    rationale: str
    skills: list[SkillDesignExampleSkill]


class SkillDesignGuidance(ContractModel):
    scope: SkillDesignStage
    decomposition: SkillDesignStage
    type_selection: SkillTypeSelectionStage
    concept_generation: SkillConceptGenerationStage
    review: SkillDesignStage
    worked_examples: list[SkillDesignExample]


class PreparedSkillConceptGeneration(ContractModel):
    objective: str
    common_rules: list[str]
    type_guidance: SkillConceptTypeGuidance


class PreparedSkillDesignGuidance(ContractModel):
    scope: SkillDesignStage
    decomposition: SkillDesignStage
    concept_generation: PreparedSkillConceptGeneration
    review: SkillDesignStage
    worked_examples: list[SkillDesignExample]


class PrepareSkillDesignResponse(ContractModel):
    ok: Literal[True]
    language: str
    skill_type: SkillType
    guidance: PreparedSkillDesignGuidance
    concept_rules: ResolvedConceptAuthoringRules
    proposal_contract: ProposalContract
    next_tools: list[str]
    mutated: Literal[False]


class PreparedAuditCheckWire(ContractModel):
    check_id: str
    scope: RuleScope
    revision: str
    status: CheckStatus
    content: wire.AuditContent
    ruleset: str


class PrepareAuditChecksResponse(ContractModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str
    scope: RuleScope
    task_id: str | None = None
    refactor_id: str | None = None
    count: int
    evaluation: list[str]
    rulesets: dict[str, list[PreparedRule]]
    language_rules: ResolvedConceptAuthoringRules | None = None
    checks: list[PreparedAuditCheckWire]
    offset: int
    limit: int
    returned: int
    has_more: bool


class AuditScopeCounts(ContractModel):
    submitted: int
    clean: int
    with_findings: int
    findings: int


class AuditSubmissionResult(ContractModel):
    check_id: str
    status: Literal["clean", "findings"]
    finding_count: int
    revision: str


class SubmitAuditResultsResponse(ContractModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str
    submitted_count: int
    clean_count: int
    finding_check_count: int
    finding_count: int
    counts_by_scope: dict[RuleScope, AuditScopeCounts]
    results: list[AuditSubmissionResult] | None = None


class GetCourseInventoryResponse(ContractModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str
    content_hash: str
    source: CourseInventoryAuthoringSource
    compiled: TargetCourseInventory | None = None


class InventoryValidationSummary(ContractModel):
    status: str
    issue_count: int
    error_count: int
    warning_count: int
    info_count: int


class AuditCheckAddress(ContractModel):
    scope: RuleScope
    check_id: str


class ValidationIssuePayload(ContractModel):
    severity: str
    rule: str
    subject_type: str
    subject_id: str
    message: str
    level: str
    details: dict[str, JsonValue]


class InventorySkillChange(ContractModel):
    ref: str
    name: str
    type: str
    concept_count: int
    concept_refs: list[str]


class InventoryConceptSetChange(ContractModel):
    ref: str
    name: str
    type: str
    concept_count: int
    skill_ref: str | None = None


class InventoryConceptChange(ContractModel):
    ref: str
    kind: Literal["lexical", "communicative_expression", "skill", "orthography"]
    text: str
    id: str | None = None
    sense: str | None = None
    pos: PartOfSpeech | None = None
    skill_ref: str | None = None
    realizes_concept: str | None = None


class InventoryChangeGroup(ContractModel):
    skills: list[InventorySkillChange]
    concept_sets: list[InventoryConceptSetChange]
    concepts: list[InventoryConceptChange] | None = None


class InventoryChanges(ContractModel):
    created: InventoryChangeGroup
    updated: InventoryChangeGroup
    removed: InventoryChangeGroup


class ConceptResolution(ContractModel):
    kind: Literal["lexical", "communicative_expression", "orthography"]
    index: int | None = None
    query: str | None = None
    disposition: str | None = None
    concept_ref: str
    text: str | None = None
    sense: str | None = None
    pos: PartOfSpeech | None = None


class ReferenceReplacement(ContractModel):
    from_ref: str
    to_ref: str


class InvalidInventoryReference(ContractModel):
    ref: str
    path_count: int
    sample_paths: list[str]
    omitted_path_count: int


class MutationAudit(ContractModel):
    skipped: bool
    findings: list[ValidationIssuePayload]
    count: int
    reason: str | None = None
    validation_errors: list[ValidationIssuePayload] | None = None
    ran: list[str] | None = None


class SkillMutationResult(ContractModel):
    ref: str
    name: str
    type: str
    previous_ref: str | None = None
    updated_concept_reference_count: int | None = None
    concept_count: int | None = None
    concept_refs: list[str] | None = None


class InventoryMutationDetailCount(ContractModel):
    field: str
    total_count: int
    returned_count: int


class InventoryMutationResponse(ContractModel):
    course: str
    track: str
    level: str
    ok: bool
    error_kind: Literal["validation"] | None = None
    summary: str | None = None
    changed_count: int | None = None
    changed: list[str] | None = None
    content_hash: str | None = None
    blockers: list[wire.InventoryBlocker | wire.ConceptBlocker] | None = None
    blocker_count: int | None = None
    blocker_group_count: int | None = None
    blocker_groups_omitted_count: int | None = None
    invalid_reference_count: int | None = None
    invalid_references: list[InvalidInventoryReference] | None = None
    invalid_references_omitted_count: int | None = None
    proposed_inventory_changes: InventoryChanges | None = None
    audit: MutationAudit | None = None
    audit_status: str | None = None
    inventory_changes: InventoryChanges | None = None
    audit_checks_to_prepare: list[AuditCheckAddress] | None = None
    detail_counts: list[InventoryMutationDetailCount] | None = None
    details_truncated: bool | None = None
    detail_hint: str | None = None
    validation: InventoryValidationSummary | None = None
    concept_resolutions: list[ConceptResolution] | None = None
    concept_set_mappings: list[wire.ConceptSetMapping] | None = None
    reference_replacements: list[ReferenceReplacement] | None = None
    compiled: TargetCourseInventory | None = None
    cascade_issues: list[ValidationIssuePayload] | None = None
    validation_errors: list[str | wire.ValidationError | wire.ValidationIssue] | None = None
    validation_error_count: int | None = None
    validation_errors_returned_count: int | None = None
    validation_errors_omitted_count: int | None = None
    validation_error_group_count: int | None = None
    validation_error_groups: list[wire.ValidationErrorGroup] | None = None
    validation_error_groups_omitted_count: int | None = None
    apply_error: str | None = None
    refactor: wire.MutationRefactor | None = None
    skill: SkillMutationResult | None = None


class TaskMutationResponse(ContractModel):
    ok: bool
    course: str | None = None
    track: str | None = None
    level: str | None = None
    summary: str | None = None
    changed_count: int | None = None
    changed: list[str] | None = None
    audit_status: str | None = None
    audit: wire.TaskMutationAudit | None = None
    refactor: wire.MutationRefactor | None = None
    cascade_issues: list[wire.MutationIssueSummary] | None = None
    lessons: list[wire.LessonTargetChange] | None = None
    exercise: wire.ExerciseChange | None = None
    validation: wire.MutationValidationChange | None = None
    validation_status: str | None = None
    validation_errors: list[str | wire.ValidationError | wire.MutationIssueSummary] | None = None
    validation_error_count: int | None = None
    validation_errors_returned_count: int | None = None
    validation_errors_omitted_count: int | None = None
    validation_error_group_count: int | None = None
    validation_error_groups: list[wire.ValidationErrorGroup] | None = None
    validation_error_groups_omitted_count: int | None = None
    apply_error: str | None = None
    blockers: list[wire.InventoryBlocker] | None = None
    applied: list[str] | None = None
    error_kind: str | None = None
    annotation_status: str | None = None
    annotation_report: wire.AnnotationReport | None = None
    deferred_validation: wire.DeferredValidation | None = None


class RefactorBatchResponse(ContractModel):
    ok: bool
    report_id: str
    report_expires_in_seconds: int
    omitted_counts: dict[str, int]
    course: str
    track: str
    level: str
    mode: Literal["preview", "apply"]
    operation_count: int
    preview_token: str | None = None
    content_hash: str | None = None
    summaries: list[str] | None = None
    validation: wire.RefactorBatchValidation | None = None
    audit_impact: wire.RefactorAuditImpact | None = None
    schedule_diff: wire.RefactorScheduleDiff | None = None
    design_summary: wire.LevelDesignSummary | None = None
    changed_count: int | None = None
    changed: list[str] | None = None
    audit_status: str | None = None
    audit: wire.RefactorAudit | None = None
    refactor: wire.MutationRefactor | None = None
    validation_errors: list[str | wire.ValidationError | wire.IssueMessage] | None = None
    apply_error: str | None = None
    staged: bool = True


class LevelDesignResponse(ContractModel):
    course: str
    track: str
    level: str
    design: wire.LevelDesign


class TaskRefactorState(ContractModel):
    refactor_id: str
    status: Literal["active"]
    started_at: str
    updated_at: str
    operation_count: int
    affected_task_count: int
    affected_task_ids: list[str]
    audit_check_counts: dict[str, int]
    requires_arc_audit: bool
    baseline_error_count: int
    last_operation: str | None = None


class TaskRefactorResponse(ContractModel):
    ok: bool
    course: str
    track: str
    level: str
    refactor_id: str
    refactor: TaskRefactorState | None = None
    status: Literal["active", "needs_changes", "needs_audit", "finalized", "abandoned"] | None = None
    operation_count: int | None = None
    affected_task_count: int | None = None
    affected_task_ids: list[str] | None = None
    changes_retained: bool | None = None
    validation: wire.RefactorValidation | None = None
    required_audits: wire.RequiredAudits | None = None
    audits: wire.RefactorAudits | None = None
    mutation_contract: Literal["live_writes_no_rollback"] | None = None


class StartAuthoringSessionResponse(ContractModel):
    course: str
    track: str
    level: str
    focus: str
    requested_focus: str | None = None
    compact: bool
    guideline_detail: str
    content_hash: str
    level_criteria: wire.Criteria
    course_context: wire.AuthoringContext
    session_brief: wire.SessionBrief
    guidelines: dict[str, wire.Guideline]
    tool_map: dict[str, list[str]]
    pitfalls: list[str]


class TrackListing(ContractModel):
    id: str
    language: str
    levels: list[str]


class CourseListing(ContractModel):
    id: str
    name: str
    framework_id: str
    default_track: str
    default_level: str
    track_axis: str
    level_axis: str
    tracks: list[TrackListing]


class CourseListResponse(ContractModel):
    courses: list[CourseListing]
    count: int


class WorkspaceContextResponse(ContractModel):
    courses: list[CourseListing]
    count: int
    courses_root: str
    libraries: list[str]
    libraries_root: str
    server_source_root: str


class InspectCourseResponse(ContractModel):
    course: str
    metadata: wire.Metadata
    listing: CourseListing | None
    resolved: bool
    track: str | None = None
    level: str | None = None
    resolution_error: str | None = None


class CourseScaffoldResponse(ContractModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str
    metadata: wire.Metadata
    materialized: list[str] | None = None
    materialized_count: int | None = None


class CourseMetadataResponse(ContractModel):
    ok: Literal[True] = True
    course: str
    metadata: wire.Metadata


class LevelCriteriaResponse(ContractModel):
    course: str
    track: str
    level: str
    criteria: wire.Criteria


class AuditSummaryResponse(ContractModel):
    course: str
    track: str
    level: str
    rule: str
    include_stale: bool
    include_overridden: bool
    group_limit: int
    audit_findings: wire.AuditFindingSummary
    audit_checks: wire.AuditCheckSummary


class AuditFindingsResponse(ContractModel):
    course: str
    track: str
    level: str
    rule: str
    include_stale: bool
    include_overridden: bool
    overridden_count: int
    count: int
    findings: list[wire.AuditFinding]
    offset: int
    limit: int
    returned: int
    has_more: bool


class AuditChecksResponse(ContractModel):
    course: str
    track: str
    level: str
    rule: str
    status: str
    task_id: str
    count: int
    checks: list[wire.AuditCheck]
    offset: int
    limit: int
    returned: int
    has_more: bool


class AuditOverrideResponse(ContractModel):
    course: str
    track: str
    level: str
    ok: Literal[True] = True
    override: wire.AuditOverride | None = None
    finding: wire.AuditFinding | None = None
    finding_id: str | None = None
    removed: bool | None = None


class TaskListResponse(ContractModel):
    course: str
    track: str
    level: str
    count: int
    tasks: list[wire.TaskSummary]
    offset: int
    limit: int
    returned: int
    has_more: bool
    include_validation: bool
    compact: bool


class TaskArcResponse(ContractModel):
    course: str
    track: str
    level: str
    task_id: str
    outcome: str
    document: wire.TaskDocument
    compiled_lessons: list[wire.LessonSummary]
    expansion_recruitment: list[wire.ExpansionRecruitment]


class LessonInspectResponse(ContractModel):
    course: str
    track: str
    level: str
    lesson: wire.CoreLesson | wire.ExpansionLesson | wire.PerformLesson | wire.RolePlayLesson | wire.ListeningTaskLesson | wire.VideoTaskLesson | wire.WritingTaskLesson | wire.ReadingTaskLesson
    address: wire.LessonAddress
    key: str
    schedule: wire.LessonSummary | None


class LessonReadinessResponse(ContractModel):
    course: str
    track: str
    level: str
    lesson: wire.LessonAddress
    key: str
    target_refs: list[str]
    annotation_refs: list[str]
    available_before: list[wire.ConceptReference]
    support_only: list[wire.ConceptReference]
    schedulable_before: list[wire.ConceptReference]
    unavailable: list[wire.ConceptReference]
    unknown_refs: list[str]
    ok: bool


class TaskDesignResponse(ContractModel):
    course: str
    track: str
    level: str
    design: wire.TaskDesign


class TaskAuthoringContextResponse(ContractModel):
    course: str
    track: str
    level: str
    task: wire.TaskSummary
    material_summary: dict[str, int]
    lesson_flow: list[wire.LessonSummary]
    validation: wire.ValidationSnapshot
    validation_status: str
    audit_status: str
    audit: wire.TaskAudit
    detail_tools: dict[str, str]
    lesson_readiness: list[wire.LessonReadiness] | None = None
    design: wire.TaskDesign | None = None
    expansion_recruitment: list[wire.ExpansionRecruitment] | None = None


class AvailableConceptsResponse(ContractModel):
    course: str
    track: str
    level: str
    before_lesson: wire.LessonAddress
    availability_counts: dict[str, int]
    match_count: int
    concepts: list[wire.ConceptReference]
    omitted_count: int
    limit: int


class ConceptPlacementResponse(ContractModel):
    course: str
    track: str
    level: str
    ok: bool
    validation_errors: list[str] | None = None
    concept_refs: list[str] | None = None
    all_lexical: bool | None = None
    candidates: list[wire.Placement] | None = None
    new_task_option: wire.NewTaskOption | None = None
    expansion_audit_question: str | None = None


class ClearAuditResultsResponse(AuditClearSummary, ContractModel):
    ok: Literal[True] = True
    course: str
    track: str
    level: str


class TaskValidationResponse(ContractModel):
    linguistic_coverage: wire.LinguisticCoverage | None = None
    course: str
    track: str
    level: str
    validation_status: str
    validated_task_count: int
    issue_count: int
    error_count: int
    warning_count: int
    info_count: int
    rules: list[str] | None = None
    issues: list[wire.TaskValidationIssue] | None = None
    validated_tasks: list[str] | None = None
    issues_omitted_count: int | None = None


class MaterialCompletenessResponse(ContractModel):
    course: str
    track: str
    level: str
    validation_status: str
    missing_required_level_concept_count: int
    missing_required_level_concepts: list[str]
    missing_required_level_concept_omitted_count: int
    missing_material_task_count: int
    missing_material_tasks: list[wire.MissingMaterialTask]
    missing_material_task_omitted_count: int
    omitted_count: int
    sample_limit: int


class CourseHealthResponse(ContractModel):
    linguistic_coverage: wire.LinguisticCoverage
    course: str
    track: str
    level: str
    validation_status: str
    audit_status: str
    validation_summary: dict[str, int]
    validation_group_count: int
    audit_debt: wire.AuditDebt
    audit_finding_count: int
    detail_tools: dict[str, str]


class ValidationGroupsResponse(ContractModel):
    linguistic_coverage: wire.LinguisticCoverage
    course: str
    track: str
    level: str
    rule: str
    severity: str
    summary: dict[str, int]
    rule_counts: dict[str, int]
    filtered_summary: dict[str, int]
    filtered_rule_counts: dict[str, int]
    groups: list[wire.ValidationGroup]
    count: int


class ValidationGroupResponse(ContractModel):
    course: str
    track: str
    level: str
    ok: Literal[True] = True
    group_id: str
    kind: Literal["validation_issue"]
    subject: str
    count: int
    issues: list[wire.ValidationIssue]
    issue_omitted_count: int
    offset: int
    limit: int
    returned: int
    has_more: bool
    next_offset: int | None
    requires_subject: bool
    sample_subjects: list[str]


class TaskHealthResponse(ContractModel):
    course: str
    track: str
    level: str
    validation_status: str
    audit_status: str
    task: wire.TaskSummary
    static_validation: wire.StaticValidation
    material_validation: wire.ValidationCounts
    prerequisite_validation: wire.ValidationCounts
    audit: wire.TaskAudit


class InventoryPlacement(ContractModel):
    level: str
    task_id: str
    lesson: str


class LevelInventoryConcept(ContractModel):
    ref: str
    text: str
    kind: str
    concept_sets: list[str]
    placements: list[InventoryPlacement]


class LevelInventoryResponse(ContractModel):
    course: str
    track: str
    level: str
    content_hash: str
    concepts: list[LevelInventoryConcept]
    total: int
    offset: int
    next_offset: int | None
