from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from ..analysis_store import AnalysisResolution, SelectionRecord, TextLocation
from ..annotation_validation import AnnotationIssue
from ..check_findings import CheckFinding
from ..composition_diagnostics import CompositionEvidence
from ..course_progress import ConceptCounts, ConceptIntroduction, CourseProgress, LevelProgress
from ..dependency_patterns import DependencyMatch, StructuralDependencyMatch, PatternAlternatives, branch_roles, clauses, contextual_roles
from ..exercise_preview import REVIEW_BOUNDARY, ExercisePreview
from ..inventory_models import ConceptKind
from ..linguistic_coverage import LinguisticCoverage
from ..provider_inspection import ProviderInspection
from ..target_load import LessonTargetLoad
from ..task_files import IntegrativeLessonModality, TaskRolePlay


class CourseViewStats(BaseModel):
    concept_counts: ConceptCounts = Field(default_factory=ConceptCounts)
    level_count: int = 0
    task_count: int = 0
    lesson_count: int = Field(default=0, validation_alias=AliasChoices("lesson_count", "material_count"))
    concept_set_count: int = 0
    skill_count: int = 0
    concept_count: int = 0
    issue_count: int = 0
    stale_issue_count: int = 0
    unreachable_skill_count: int = 0


class CourseViewMeta(BaseModel):
    framework: str
    language: str
    source_path: str
    course_path: str
    generated_at: str
    stats: CourseViewStats = Field(default_factory=CourseViewStats)


class LevelViewNode(BaseModel):
    progress: LevelProgress | None = None
    id: str
    path: str
    criteria: dict[str, Any] = Field(default_factory=dict)
    task_count: int = 0
    lesson_count: int = Field(default=0, validation_alias=AliasChoices("lesson_count", "material_count"))
    concept_set_count: int = 0
    skill_count: int = 0
    concept_count: int = 0
    issue_count: int = 0
    stale_issue_count: int = 0
    unreachable_skill_count: int = 0
    vocab_packs: list[VocabPackViewNode] = Field(default_factory=list)


class TaskViewNode(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    task_id: str
    level: str
    index: int
    outcome: str = ""
    level_outcome_refs: list[str] = Field(default_factory=list)
    integrative_modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    register_: str = Field(default="neutral", alias="register", serialization_alias="register")
    concept_refs: list[str] = Field(default_factory=list)
    concept_skill_names: list[str] = Field(default_factory=list)
    media: list[dict[str, Any]] = Field(default_factory=list)
    lesson_ids: list[str] = Field(default_factory=list, validation_alias=AliasChoices("lesson_ids", "material_ids"))


class AnnotationSpanView(BaseModel):
    ref: str
    skill: str = ""
    concept: str = ""
    start: int
    end: int
    surface: str = ""


class ExerciseView(BaseModel):
    preview: ExercisePreview | None = Field(default=None, validation_alias=AliasChoices("preview", "review"))
    id: str = ""
    type: str = ""
    setting: str = ""
    explanation: str = ""
    presentation_concepts: list[str] = Field(default_factory=list)
    text: str = ""
    annotated_text: str = ""
    annotations: list[AnnotationSpanView] = Field(default_factory=list)
    turns: list["DialogueTurnView"] = Field(default_factory=list)


class DialogueTurnView(BaseModel):
    speaker: str = ""
    text: str = ""
    annotated_text: str = ""
    annotations: list[AnnotationSpanView] = Field(default_factory=list)


class VocabPackViewNode(BaseModel):
    pack: str
    title: str
    topic: str = ""
    category: str = "topical"
    priority: str = ""
    after_task: str = ""
    concepts: list[str] = Field(default_factory=list)
    exercises_count: int = 0
    exercises: list[ExerciseView] = Field(default_factory=list)


LevelViewNode.model_rebuild()


class LessonAnchorView(BaseModel):
    type: str = ""
    title: str = ""
    intro: str = ""
    text: str = ""
    annotated_text: str = ""
    annotations: list[AnnotationSpanView] = Field(default_factory=list)
    turns: list[DialogueTurnView] = Field(default_factory=list)


class TextEvidenceView(BaseModel):
    address: TextLocation
    text: str
    linguistic_analysis: AnalysisResolution = Field(validation_alias=AliasChoices("linguistic_analysis", "facts"))
    selected: SelectionRecord | None = None
    selection_receipt_current: bool = False
    dependency_matches: list[DependencyMatch] = Field(default_factory=list, exclude_if=lambda v: not v)
    structural_matches: list[StructuralDependencyMatch] = Field(default_factory=list, exclude_if=lambda v: not v)
    validation_issues: list[AnnotationIssue] = Field(default_factory=list)
    unchecked: list[str] = Field(default_factory=list)
    review_status: str = "not_checked"
    review_revision: str | None = None
    composition: CompositionEvidence | None = None
    authored_annotation: str = ""
    validation_pending: bool = False


class LessonView(BaseModel):
    text_locations: dict[str, TextLocation] = Field(default_factory=dict)
    target_load: LessonTargetLoad = Field(default_factory=LessonTargetLoad)
    annotation_evidence: list[TextEvidenceView] = Field(default_factory=list)
    exercise_source: str | None = None
    preview: ExercisePreview | None = Field(default=None, validation_alias=AliasChoices("preview", "review"))
    id: str
    lesson_id: str = Field(validation_alias=AliasChoices("lesson_id", "material_id"))
    level: str
    index: int
    kind: str = "core"
    title: str = ""
    intro: str = ""
    modalities: list[IntegrativeLessonModality] = Field(default_factory=list)
    role_play: TaskRolePlay | None = None
    task_id: str = ""
    secondary_task_ids: list[str] = Field(default_factory=list)
    anchor: LessonAnchorView | None = None
    text: str = ""
    annotated_text: str = ""
    annotations: list[AnnotationSpanView] = Field(default_factory=list)
    turns: list[DialogueTurnView] = Field(default_factory=list)
    new_concepts: list[str] = Field(default_factory=list)
    exercises: list[ExerciseView] = Field(default_factory=list)
    exercise_count: int = 0
    source: str = ""


class DependencyRuleView(BaseModel):
    pattern: str
    roles: dict[str, str]
    clauses: list[tuple[str, str, str]]
    surface_roles: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)

    @classmethod
    def for_concept(cls, concept):
        pattern = getattr(concept, "pattern", None)
        if not pattern:
            return []
        branches = pattern.any_of if isinstance(pattern, PatternAlternatives) else (pattern,)
        rules = []
        for branch in branches:
            roles = branch_roles(branch, concept.roles)
            context = contextual_roles(concept.text, branch, tuple(roles.items()))
            rules.append(cls(pattern=branch, roles=roles, clauses=clauses(branch),
                             surface_roles=context[0] if context else ()))
        return rules


class ConceptViewNode(BaseModel):
    dependency_rules: list[DependencyRuleView] = Field(default_factory=list, exclude_if=lambda v: not v)
    definition_level: str | None = None
    target_levels: list[str] = Field(default_factory=list)
    introductions: list[ConceptIntroduction] = Field(default_factory=list)
    kind: ConceptKind
    id: str
    ref: str
    level: str = ""
    levels: list[str] = Field(default_factory=list)
    skill: str
    text: str
    pos: str = ""
    sense: str = ""
    decomposition: str | None = None
    source: str = ""
    lesson_ids: list[str] = Field(default_factory=list, validation_alias=AliasChoices("lesson_ids", "material_ids"))
    concept_set_ids: list[str] = Field(default_factory=list)


class ConceptSetViewNode(BaseModel):
    definition_level: str | None = None
    provider: ProviderInspection | None = None
    id: str
    key: str
    name: str
    description: str = ""
    support_only: bool = False
    level: str = ""
    levels: list[str] = Field(default_factory=list)
    concept_refs: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    skill_name: str = ""
    skill_type: str = ""
    linked_task_ids: list[str] = Field(default_factory=list)
    lesson_ids: list[str] = Field(default_factory=list, validation_alias=AliasChoices("lesson_ids", "material_ids"))
    source: str = ""


class SkillViewNode(BaseModel):
    provider_sets: list[str] = Field(default_factory=list)
    id: str
    level: str = ""
    levels: list[str] = Field(default_factory=list)
    name: str
    type: str = ""
    source: str = ""
    concept_count: int = 0
    concepts: list[str] = Field(default_factory=list)
    linked_task_ids: list[str] = Field(default_factory=list)
    lesson_ids: list[str] = Field(default_factory=list, validation_alias=AliasChoices("lesson_ids", "material_ids"))
    reachability: Literal["task-linked", "provider-supplied", "unreachable", "unreferenced"] = "unreferenced"


class IssueViewNode(BaseModel):
    finding: CheckFinding | None = None
    id: str
    level: str = ""
    severity: str
    rule: str
    location: str
    message: str
    stale: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class CourseViewEdge(BaseModel):
    source: str
    target: str
    kind: str
    level: str = ""


class CourseViewSnapshot(BaseModel):
    validation_pending: bool = False
    linguistic_coverage: LinguisticCoverage = Field(default_factory=LinguisticCoverage)
    schema_version: int = 6
    progress: CourseProgress | None = None
    review_boundary: str = REVIEW_BOUNDARY
    course: CourseViewMeta
    levels: list[LevelViewNode] = Field(default_factory=list)
    tasks: list[TaskViewNode] = Field(default_factory=list)
    lessons: list[LessonView] = Field(default_factory=list, validation_alias=AliasChoices("lessons", "materials"))
    concept_sets: list[ConceptSetViewNode] = Field(default_factory=list)
    skills: list[SkillViewNode] = Field(default_factory=list)
    concepts: list[ConceptViewNode] = Field(default_factory=list)
    issues: list[IssueViewNode] = Field(default_factory=list)
    edges: list[CourseViewEdge] = Field(default_factory=list)


# Import compatibility. New serializers use LessonView and the canonical fields.
MaterialViewNode = LessonView
CourseViewSnapshot.materials = property(lambda self: self.lessons)
CourseViewStats.material_count = property(lambda self: self.lesson_count)
LevelViewNode.material_count = property(lambda self: self.lesson_count)
LessonView.material_id = property(lambda self: self.lesson_id)
LessonView.review = property(lambda self: self.preview)
ExerciseView.review = property(lambda self: self.preview)
TextEvidenceView.facts = property(lambda self: self.linguistic_analysis)
for _model in (TaskViewNode, ConceptViewNode, ConceptSetViewNode, SkillViewNode):
    _model.material_ids = property(lambda self: self.lesson_ids)

MaterialAnnotationSpanViewNode = AnnotationSpanView
MaterialExerciseViewNode = ExerciseView
MaterialTurnViewNode = DialogueTurnView
MaterialAnchorViewNode = LessonAnchorView
MaterialEvidenceViewNode = TextEvidenceView
