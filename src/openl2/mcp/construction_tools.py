"""Candidate inspection and revision-checked author/LLM annotation choices."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, computed_field, model_validator

from openl2.courses.analysis_provider import analyze_text
from openl2.courses.analysis_store import (
    AnalysisResolution,
    AnalysisStore,
    SelectionRecord,
    TextLocation,
)
from openl2.courses.annotation_validation import (
    AnnotationProposals,
    propose_annotations,
    reject_stale_analysis,
)
from openl2.courses.audit_checks import (
    AuditCheckResult,
    exercise_check_id,
    prepare_audit_check,
    submit_audit_result,
    task_material_check_id,
)
from openl2.courses.build_session import build_session
from openl2.courses.compatibility import check_derived_count, merge_aliases
from openl2.courses.construction_providers import SLOTS, ProviderGraph
from openl2.courses.course_progress import CourseProgressSummary, course_progress
from openl2.courses.inventory_models import (
    CourseConceptSet,
    CourseInventoryAuthoringSource,
)
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.operations import (
    ChooseMaterialDerivationOp,
    MigrateMaterialAnalysisOp,
    ReplaceCourseInventoryOp,
    ReviseCourseInventoryOp,
    SaveMaterialAnalysisOp,
    SaveMaterialPredictionsOp,
)
from openl2.courses.provider_inspection import ProviderInspection, inspect_provider
from openl2.courses.source_revision import course_source_revision, ensure_source_revision
from openl2.courses.surface_alignment import interpreted_analysis
from openl2.courses.target_authoring import TargetReferenceReplacement, course_authoring_content_hash
from openl2.courses.targets import resolve_course
from openl2.courses.task_files import TaskExercise
from openl2.courses.teaching_plan import MaterialTeachingEvidence
from openl2.courses.text_context import text_context


class CandidateConceptInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str
    kind: Literal["lexical", "skill", "communicative_expression", "orthography"]
    text: str
    sense: str | None = None
    pos: str | None = None
    skill: str | None = None
    decomposition: str | None = None


class CandidateResponse(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def accept_canonical_projection(cls, value):
        value = merge_aliases(value, {"linguistic_analysis": "facts", "effective_analysis": "analysis",
            "available_concept_refs": "prepared", "presentation_target_refs": "focus", "text_location": "material_address"},
            models={"facts": AnalysisResolution, "analysis": LinguisticAnalysis, "material_address": TextLocation})
        if isinstance(value, dict) and "returned_candidate_count" in value:
            proposals = value.get("proposals", {})
            candidates = proposals.candidates if isinstance(proposals, AnnotationProposals) else proposals.get("candidates", ())
            check_derived_count(value, "returned_candidate_count", len(candidates))
        return value

    model_config = ConfigDict(extra="forbid")
    content_hash: str
    proposals: AnnotationProposals
    analysis: LinguisticAnalysis | None = Field(default=None, description=(
        "Effective analysis used for these candidates, including derived alignments/findings. "
        "May include an unsaved supplied analysis or analyzer preview; facts.analysis is the saved input."
    ))
    concepts: list[CandidateConceptInfo] = Field(default_factory=list)
    providers: list[CourseConceptSet] = Field(default_factory=list)
    preparation_checked: bool = False
    teaching_context: Literal["end_of_level", "inventory", "text_location"] = "inventory"
    facts: AnalysisResolution = Field(description=(
        "Compatibility view of saved language analysis. Prefer linguistic_analysis.analysis_revision for expected_analysis_revision; "
        "linguistic_analysis.evidence_fingerprint identifies effective evidence for validation/audit freshness."
    ))
    selected: SelectionRecord | None = None
    selection_receipt_current: bool = False
    authored_annotation: str | None = None
    review_status: Literal["not_checked", "stale", "clean", "findings"] = "not_checked"
    review_revision: str | None = None
    candidate_count: int = 0
    next_offset: int | None = None
    prepared: list[str] = Field(default_factory=list, description="Available before this planned introduction, or before recall practice.")
    focus: list[str] = Field(default_factory=list, description="Explicit presentation targets; generated teaching copies do not constrain the authored recall example.")
    teaching: MaterialTeachingEvidence | None = None
    exercise: TaskExercise | None = None
    material_address: TextLocation | None = None
    task_outcome: str | None = None
    lesson_title: str | None = None

    @computed_field
    @property
    def linguistic_analysis(self) -> AnalysisResolution:
        return self.facts

    @computed_field
    @property
    def effective_analysis(self) -> LinguisticAnalysis | None:
        return self.analysis

    @computed_field
    @property
    def available_concept_refs(self) -> list[str]:
        return self.prepared

    @computed_field
    @property
    def presentation_target_refs(self) -> list[str]:
        return self.focus

    @computed_field
    @property
    def text_location(self) -> TextLocation | None:
        return self.material_address

    @computed_field
    @property
    def returned_candidate_count(self) -> int:
        return len(self.proposals.candidates)


class SavedChoiceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    changed: bool
    content_hash: str
    analysis_revision: str | None = None
    review_status: Literal["not_checked", "stale", "clean", "findings"] | None = None


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    analysis: LinguisticAnalysis
    expected_revision: str


class PredictionState(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def accept_canonical_analysis(cls, value):
        return merge_aliases(value, {"linguistic_analysis": "facts"}, models={"facts": AnalysisResolution})

    @computed_field
    @property
    def linguistic_analysis(self) -> AnalysisResolution:
        return self.facts

    model_config = ConfigDict(extra="forbid")
    text: str
    facts: AnalysisResolution


class PredictionStatesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content_hash: str
    predictions: list[PredictionState]


class TextAnalysisState(PredictionState):
    @model_validator(mode="before")
    @classmethod
    def accept_canonical_location(cls, value):
        return merge_aliases(value, {"text_location": "address"}, models={"address": TextLocation})

    @computed_field
    @property
    def text_location(self) -> TextLocation:
        return self.address

    address: TextLocation
    content_hash: str


def get_material_analysis_state(
    course: str, level: str, address: TextLocation, track: str = "",
) -> TextAnalysisState:
    """Inspect saved language analysis even while a course's teaching order needs repair.

    This supplies correction revisions only; matching, closure and review keep
    their full independent checks.
    """
    workspace = resolve_course(course, level, track=track)
    source_revision = course_source_revision(workspace.course_dir)
    content_hash = course_authoring_content_hash(workspace.course_dir)
    if address.level != workspace.focus:
        raise ValueError("Text location level differs from requested level")
    material = text_context(workspace, address, _include_preparation=False)
    result = TextAnalysisState(address=address, text=material.text, facts=material.linguistic_analysis,
        content_hash=content_hash)


    ensure_source_revision(workspace.course_dir, source_revision)
    return result

def get_material_prediction_states(
    course: str, level: str, texts: list[str], track: str = "",
) -> PredictionStatesResponse:
    """Read exact-text cache revisions in a batch; no analyzer calls or writes."""
    if not 1 <= len(texts) <= 200 or len(set(texts)) != len(texts):
        raise ValueError("Supply between 1 and 200 distinct texts")
    workspace = resolve_course(course, level, track=track)
    source_revision = course_source_revision(workspace.course_dir)
    content_hash = course_authoring_content_hash(workspace.course_dir)
    store = AnalysisStore(workspace.course_dir)
    language = workspace.focus_view.context().language
    result = PredictionStatesResponse(content_hash=content_hash,
        predictions=[PredictionState(text=text, facts=store.resolve(language, text)) for text in texts])


    ensure_source_revision(workspace.course_dir, source_revision)
    return result

def apply_material_predictions(
    course: str, level: str, predictions: list[PredictionInput], expected_content_hash: str, track: str = "",
) -> SavedChoiceResponse:
    """CAS-save up to 200 predictions; preserve corrections, selections and audit status."""
    if not 1 <= len(predictions) <= 200:
        raise ValueError("Supply between 1 and 200 predictions")
    workspace = resolve_course(course, level, track=track)
    changed = workspace.apply(SaveMaterialPredictionsOp(
        tuple((p.analysis, p.expected_revision) for p in predictions), expected_content_hash,
    ))
    return SavedChoiceResponse(changed=bool(changed), content_hash=course_authoring_content_hash(workspace.course_dir))


def apply_replace_construction_inventory(
    course: str,
    level: str,
    source: CourseInventoryAuthoringSource,
    expected_content_hash: str,
    track: str = "",
    reference_replacements: list[TargetReferenceReplacement] | None = None,
) -> SavedChoiceResponse:
    """Replace a Concept Set template inventory through the revision-checked operation.

    This focused surface keeps synthetic selectors fully typed within the MCP
    input budget. Use explicit reference replacements when a template change
    changes Concept identity; all existing task references must remain resolvable.
    """
    workspace = resolve_course(course, level, track=track)
    if reference_replacements:
        changed = workspace.apply(ReviseCourseInventoryOp(
            source=source,
            expected_content_hash=expected_content_hash,
            reference_replacements=tuple(reference_replacements),
            level=level,
        ))
    else:
        changed = workspace.apply(ReplaceCourseInventoryOp(source, expected_content_hash))
    return SavedChoiceResponse(
        changed=bool(changed),
        content_hash=course_authoring_content_hash(workspace.course_dir),
    )


def get_material_annotation_candidates(
    course: str,
    level: str,
    text: str,
    track: str = "",
    analysis: LinguisticAnalysis | None = None,
    analyzer: Literal["auto", "exact"] = "auto",
    address: TextLocation | None = None,
    offset: int = 0,
    limit: int = 20,
    teaching_context: Literal["inventory", "end_of_level"] = "inventory",
) -> CandidateResponse:
    """Inspect passing and rejected derivations; uniqueness counts passing candidates.

    Composition trees and the experimental sentence root summary are advisory;
    they do not change save eligibility, select a sense or grant audit approval.

    Optional analysis accepts corrected or language-specific language analysis.
    No vendor model is called. Hard validation can reject a sense; ranking cannot.
    A single passing candidate may be selected automatically but still needs review.
    Structured match_diagnostics distinguish unknown Concepts, witnessed provider
    membership failures, later-level definitions, and unmet teaching availability.
    Response analysis is effective preview evidence; facts.analysis is saved input.
    Save corrections with apply_material_analysis, refresh, then select using facts.analysis_revision.
    """
    workspace = resolve_course(course, level, track=track)
    source_revision = course_source_revision(workspace.course_dir)
    content_hash = course_authoring_content_hash(workspace.course_dir)
    context = workspace.focus_view.context()
    inventory = context.target_inventory
    supplied_analysis = analysis is not None
    if not 1 <= limit <= 50 or offset < 0:
        raise ValueError("Use a nonnegative offset and limit between 1 and 50")
    if address and address.level != workspace.focus:
        raise ValueError("Text location level differs from requested level")
    material = text_context(workspace, address) if address else None
    if material and material.text != text:
        raise ValueError("Requested text differs from saved material")
    facts = (
        material.linguistic_analysis
        if material
        else AnalysisStore(workspace.course_dir).resolve(inventory.language, text)
    )
    analysis = analysis or facts.analysis
    diagnostics = list(facts.diagnostics)
    if facts.source == "stale":
        diagnostics.append(
            "Replace the stale correction explicitly before saving a selection"
        )
    if analysis is None:
        preview = analyze_text(inventory.language, text, analyzer=analyzer)
        analysis = preview.analysis
        diagnostics.extend(preview.diagnostics)
    analysis = interpreted_analysis(inventory.language, analysis)
    available = material.available_concept_refs if material else None
    if material is None and teaching_context == "end_of_level":
        progress = build_session(course_progress)(workspace, through_level=workspace.focus)
        end_level = next(row for row in progress.levels if row.level == workspace.focus)
        available = set(end_level.available_target_refs or ())
        diagnostics.extend(end_level.diagnostics)
    result = CandidateResponse(
        content_hash=content_hash,
        proposals=propose_annotations(
            inventory,
            text,
            level=workspace.focus, validation_closure=context.validation_closure,
            analysis=analysis,
            prepared=material.available_concept_refs | material.presentation_target_refs if material else available,
            required=material.presentation_target_refs if material else None,
            previously_taught=available,
            concept_occurrences=material.occurrences if material else (),
        ),
        analysis=analysis,
        facts=facts,
        prepared=sorted(available or ()),
        preparation_checked=available is not None,
        teaching_context="text_location" if material else teaching_context,
    )
    if facts.source == "stale" and not supplied_analysis:
        reject_stale_analysis(result.proposals)
    if material:
        result.material_address = address
        if address.lesson_type in {"core", "expansion"}:
            result.exercise = TypeAdapter(TaskExercise).validate_python(material.content)
        result.task_outcome = material.task_outcome
        result.lesson_title = material.lesson_title
        result.prepared = sorted(material.available_concept_refs)
        result.focus = sorted(material.presentation_target_refs)
        result.teaching = material.teaching
        result.selected = AnalysisStore(workspace.course_dir).selection(address)
        result.authored_annotation = material.content.get(address.field)
        result.selection_receipt_current = bool(
            result.selected
            and result.selected.text == material.text
            and result.selected.annotated_text == result.authored_annotation
            and result.selected.analysis_revision == facts.analysis_revision
        )
        check = prepare_audit_check(
            workspace,
            exercise_check_id(address.level, address.task_id, address.exercise_id)
            if address.exercise_id else task_material_check_id(address.level, address.task_id),
        )
        # Review belongs to the saved evidence, not to an unsaved interpretation.
        if analysis == interpreted_analysis(inventory.language, facts.analysis):
            result.review_status, result.review_revision = check.status, check.revision
    result.candidate_count = len(result.proposals.candidates)
    # Pagination does not turn a multi-match search into a unique result.
    result.proposals.candidates = result.proposals.candidates[offset : offset + limit]
    if offset + limit < result.candidate_count:
        result.next_offset = offset + limit
    result.proposals.diagnostics.extend(diagnostics)
    graph = ProviderGraph(inventory, workspace.focus)
    for ref in sorted(
        {
            ref
            for candidate in result.proposals.candidates
            for ref in candidate.concept_refs
        }
        | {ref for m in result.proposals.partial_dependency_matches
           for ref in (m.concept_ref, *(b.concept_ref for b in m.bindings)) if ref in graph.concepts}
        | {ref for diagnostic in result.proposals.match_diagnostics
           for ref in (diagnostic.concept_ref, diagnostic.construction_ref) if ref in graph.concepts}
    ):
        concept = graph.concepts[ref]
        skill = next(
            (
                s.name
                for s in inventory.skills
                if ref.startswith("concept:" + s.key + ".")
            ),
            None,
        )
        result.concepts.append(
            CandidateConceptInfo(
                ref=ref,
                kind=concept.kind,
                text=concept.text,
                sense=getattr(concept, "sense", None),
                pos=getattr(concept, "pos", None),
                skill=skill,
                decomposition=getattr(concept, "decomposition", None),
            )
        )
    # Provider declarations are shared authoring facts; never infer them from NLP.
    pending = [
        graph.slot_provider(c.ref, slot.split(",")[0].strip())
        for c in result.concepts
        for slot in SLOTS.findall(c.text)
    ]
    pending.extend(diagnostic.provider for diagnostic in result.proposals.match_diagnostics if diagnostic.provider)

    def structural_providers(nodes):
        for node in nodes:
            if node.kind == "structure":
                yield node.ref.removeprefix("structure:").rsplit(":", 1)[0]
                # Include the slots of the actual structural proof, without
                # traversing every unused template in every filler set.
                yield from (graph.slot_provider(node.ref, slot.split(",")[0].strip()) for slot in SLOTS.findall(graph.definition(node.ref).text))
            yield from structural_providers(node.children)

    for candidate in result.proposals.candidates:
        if candidate.composition:
            pending.extend(structural_providers(candidate.composition.roots))
    provider_keys = set()
    while pending:
        name = pending.pop()
        try:
            key = graph.group_key(name)
        except ValueError:
            continue
        if key in provider_keys:
            continue
        provider_keys.add(key)
        group = graph.groups[key]
        for selection in group.concept_sets:
            pending.extend([selection.name, *selection.slots.values()])
        # Actual candidate/root definitions seeded ``pending`` above. Expanding
        # every unused filler here would include most of a recursive grammar.
    result.providers = [graph.groups[key] for key in sorted(provider_keys)]
    ensure_source_revision(workspace.course_dir, source_revision)
    return result


def apply_choose_material_annotation(
    course: str,
    level: str,
    task_id: str,
    lesson_type: Literal["core", "expansion"],
    exercise_id: str,
    annotated_text: str | None,
    expected_content_hash: str,
    track: str = "",
    lesson_name: str = "",
    analysis: LinguisticAnalysis | None = None,
    expected_analysis_revision: str | None = None,
    candidate_id: str | None = None,
    automatic: bool = False,
    review: bool = False,
) -> SavedChoiceResponse:
    """Save a candidate or manually/LLM-corrected annotation without changing its text.

    Pass annotated_text=null with a candidate_id to select by ID alone.
    Known provider conflicts cannot be overridden. Existing source validation
    rechecks saved choices after provider changes; saved analyses bind to text.
    review=True explicitly attests all exercise audit rules, available through
    prepare_audit_checks; ordinary selection never grants approval.
    """
    workspace = resolve_course(course, level, track=track)
    changed = workspace.apply(
        ChooseMaterialDerivationOp(
            task_id=task_id,
            lesson_type=lesson_type,
            exercise_id=exercise_id,
            annotated_text=annotated_text,
            expected_content_hash=expected_content_hash,
            analysis=analysis,
            lesson_name=lesson_name,
            level=workspace.focus,
            expected_analysis_revision=expected_analysis_revision,
            candidate_id=candidate_id,
            automatic=automatic,
        )
    )
    address = TextLocation(
        level=workspace.focus,
        task_id=task_id,
        lesson_type=lesson_type,
        lesson_name=lesson_name,
        exercise_id=exercise_id,
    )
    facts = text_context(workspace, address, _include_preparation=False).facts
    check = prepare_audit_check(
        workspace, exercise_check_id(workspace.focus, task_id, exercise_id)
    )
    if review:
        # Explicitly requested attestation; choosing alone never approves a match.
        submit_audit_result(
            workspace,
            AuditCheckResult(check_id=check.check_id, expected_revision=check.revision),
        )
        check = prepare_audit_check(workspace, check.check_id)
    return SavedChoiceResponse(
        changed=bool(changed),
        content_hash=course_authoring_content_hash(workspace.course_dir),
        analysis_revision=facts.analysis_revision,
        review_status=check.status,
    )


def apply_choose_addressed_material_annotation(
    course: str, level: str, address: TextLocation, expected_content_hash: str,
    expected_analysis_revision: str, annotated_text: str | None = None,
    candidate_id: str | None = None, automatic: bool = False, track: str = "",
) -> SavedChoiceResponse:
    """Select a reading for an addressed lesson field, including a role-play opening."""
    workspace = resolve_course(course, level, track=track)
    if address.level != workspace.focus:
        raise ValueError("Text location level differs from requested level")
    changed = workspace.apply(ChooseMaterialDerivationOp(
        task_id=address.task_id, lesson_type=address.lesson_type, exercise_id=address.exercise_id,
        annotated_text=annotated_text, expected_content_hash=expected_content_hash,
        lesson_name=address.lesson_name, level=address.level,
        expected_analysis_revision=expected_analysis_revision, candidate_id=candidate_id, automatic=automatic,
        address=address,
    ))
    facts = text_context(workspace, address, _include_preparation=False).facts
    check = prepare_audit_check(workspace,
        exercise_check_id(address.level, address.task_id, address.exercise_id)
        if address.exercise_id else task_material_check_id(address.level, address.task_id))
    return SavedChoiceResponse(changed=bool(changed), content_hash=course_authoring_content_hash(workspace.course_dir),
        analysis_revision=facts.analysis_revision, review_status=check.status)


def apply_material_analysis(
    course: str,
    level: str,
    address: TextLocation,
    analysis: LinguisticAnalysis | None,
    expected_content_hash: str,
    expected_analysis_revision: str,
    prediction: bool = False,
    reason: str = "Author/LLM analysis correction",
    track: str = "",
) -> SavedChoiceResponse:
    """Save language analysis, or pass analysis=null to explicitly discard an addressed correction.

    Both source and analysis revisions are required, including for a reset before
    rewriting material. Prediction refresh requires analysis and never clears a
    correction. No action here approves an annotation or its audit.
    """
    workspace = resolve_course(course, level, track=track)
    if address.level != workspace.focus:
        raise ValueError("Text location level differs from requested level")
    changed = workspace.apply(
        SaveMaterialAnalysisOp(
            address,
            analysis,
            expected_content_hash,
            expected_analysis_revision,
            prediction,
            reason,
        )
    )
    return SavedChoiceResponse(
        changed=bool(changed),
        content_hash=course_authoring_content_hash(workspace.course_dir),
        analysis_revision=text_context(workspace, address, _include_preparation=False).facts.analysis_revision,
    )


def apply_migrate_material_analysis(
    course: str, level: str, expected_content_hash: str, track: str = ""
) -> SavedChoiceResponse:
    """Losslessly move inline facts into tracked sidecars without approving saved annotations."""
    workspace = resolve_course(course, level, track=track)
    changed = workspace.apply(MigrateMaterialAnalysisOp(expected_content_hash))
    return SavedChoiceResponse(
        changed=bool(changed),
        content_hash=course_authoring_content_hash(workspace.course_dir),
    )


def inspect_concept_set_providers(course: str, level: str, name: str, track: str = "", offset: int = 0, limit: int = 50) -> ProviderInspection:
    """Inspect owning definitions, references, selections and structural providers without flattening ownership."""
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError("Use offset >= 0 and limit between 1 and 200")
    workspace = resolve_course(course, level, track=track)
    return inspect_provider(workspace.focus_view.context().target_inventory, name, level=level, offset=offset, limit=limit)


def inspect_course_progress(course: str, level: str, track: str = "") -> CourseProgressSummary:
    """Inspect distinct target counts, verified introductions, and unscheduled inventory.

    Scope is the selected track, with separate current/cumulative counts per level.
    Verified teaching is an automatic source check, not review or learner mastery.
    """
    return CourseProgressSummary.from_progress(build_session(course_progress)(resolve_course(course, level, track=track)))


def get_text_annotation_candidates(course: str, level: str, text: str,
    location: TextLocation | None = None, analysis: LinguisticAnalysis | None = None,
    track: str = "", offset: int = 0, limit: int = 20,
    analyzer: Literal["auto", "exact"] = "exact",
    teaching_context: Literal["end_of_level", "inventory"] = "end_of_level") -> CandidateResponse:
    """Inspect valid and rejected annotations; selection and review are separate.

    A candidate's dependency_matches give the named roles, spans and heads for the grammar Concepts
    supported by this reading. structural_matches explain links supplied by structural templates and carry no teaching credit.
    Equivalent bracket spellings share a candidate. If no complete candidate
    exists, partial_dependency_matches list possible local bindings only. An order-only phrase can omit head_start.
    location addresses saved content; text_location echoes it in the response. linguistic_analysis is the saved input;
    effective_analysis includes a supplied correction/preview. Pass analysis_revision
    on writes. Counts cover all retained candidates before this page is sliced.
    """
    return get_material_annotation_candidates(course=course, level=level, text=text,
        address=location, analysis=analysis, track=track, offset=offset, limit=limit, analyzer=analyzer, teaching_context=teaching_context)


def get_text_analysis_state(course: str, level: str, location: TextLocation, track: str = "") -> TextAnalysisState:
    """Inspect saved analysis and its concurrency revision, even during schedule repair."""
    return get_material_analysis_state(course, level, location, track)


def apply_text_analysis_correction(
    course: str,
    level: str,
    location: TextLocation,
    analysis: LinguisticAnalysis | None,
    reason: str,
    expected_content_hash: str,
    expected_analysis_revision: str,
    prediction: bool = False,
    track: str = "",
) -> SavedChoiceResponse:
    """Save corrected language analysis, or null to discard it. Never grants review approval."""
    return apply_material_analysis(
        course,
        level,
        location,
        analysis,
        expected_content_hash,
        expected_analysis_revision,
        prediction=prediction,
        reason=reason,
        track=track,
    )


def apply_select_text_annotation(course: str, level: str, location: TextLocation,
    expected_content_hash: str, expected_analysis_revision: str,
    annotated_text: str | None = None, candidate_id: str | None = None,
    automatic: bool = False, track: str = "") -> SavedChoiceResponse:
    """Save one valid annotation. Then prepare_audit_checks and submit_audit_results to review.

    Automatic selection requires a unique valid candidate. An authored/LLM override
    receives the same provider and teaching checks. This tool never approves review.
    """
    return apply_choose_addressed_material_annotation(course, level, location,
        expected_content_hash, expected_analysis_revision, annotated_text, candidate_id, automatic, track)


# Transitional import name; saved text addresses and token revisions are unchanged.
MaterialAnalysisState = TextAnalysisState
