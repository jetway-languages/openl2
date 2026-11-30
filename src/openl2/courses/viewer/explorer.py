"""Read-only sentence exploration using the compiler's actual proof objects."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..analysis_provider import analyze_text
from ..analysis_store import AnalysisStore, TextLocation, address_for_material
from ..annotation_normalization import AnnotationNormalizer
from ..annotation_validation import (
    AnnotationCandidate,
    AnnotationProposals,
    propose_annotations,
    reject_stale_analysis,
    validate_annotation,
)
from ..audit_checks import exercise_check_id, prepare_audit_check, task_material_check_id
from ..build_session import build_session
from ..construction_providers import SLOTS
from ..context import resolve_course_root
from ..course_progress import course_progress
from ..derivation_validation import material_fields
from ..inventory_models import ConceptKind, explicit_support_only_concept_refs
from ..linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from ..passage_analysis import PassageAnalysisReport, analyze_passage
from ..provider_inspection import ProviderInspection, inspect_provider
from ..source_revision import course_source_revision, ensure_source_revision
from ..surface_alignment import interpreted_analysis
from ..target_authoring import course_authoring_content_hash
from ..task_files import task_document_payload
from ..text_context import text_context, text_context_session
from .builder import _workspace_from_path
from .models import DependencyRuleView


class ExplorerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: str
    text: str = Field(min_length=1, max_length=2000)
    address: TextLocation | None = None
    checkpoint: TextLocation | None = None
    teaching_context: Literal["end_of_level", "inventory"] = "end_of_level"
    analyzer: Literal["auto", "exact", "stanza", "udpipe", "spacy", "openai"] = "auto"
    analysis: LinguisticAnalysis | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=50)

    @field_validator("text")
    @classmethod
    def nonempty_sentence(cls, value):
        if not value.strip():
            raise ValueError("Enter a sentence to analyze")
        return value


class ExplorerCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    address: TextLocation
    label: str
    text: str


class TeachingLocation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: str
    task_id: str
    lesson_type: str
    lesson_name: str = ""
    exercise_id: str = ""
    origin: str = "presentation"
    status: str = "verified"
    title: str


class ExplorerConcept(BaseModel):
    dependency_rules: list[DependencyRuleView] = Field(default_factory=list, exclude_if=lambda v: not v)
    model_config = ConfigDict(extra="forbid")
    ref: str
    text: str
    kind: ConceptKind | Literal["structure"]
    sense: str = ""
    skill: str = ""
    decomposition: str | None = None
    prepared: bool | None = None
    support_only: bool = False
    teaching: list[TeachingLocation] = Field(default_factory=list)
    providers: list[str] = Field(default_factory=list)


class ExplorerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    level: str
    content_hash: str
    proposals: AnnotationProposals
    candidate_count: int
    next_offset: int | None = None
    authored: AnnotationCandidate | None = None
    authored_annotation: str | None = None
    review_status: str = "not_checked"
    review_revision: str | None = None
    facts_source: str
    analysis: LinguisticAnalysis | None = None
    diagnostics: list[str]
    preparation_checked: bool
    concepts: list[ExplorerConcept]
    providers: list[ProviderInspection]
    passage_report: PassageAnalysisReport | None = None


def explorer_checkpoints(path: Path, *, level: str | None = None) -> list[ExplorerCheckpoint]:
    course = _workspace_from_path(path)
    result = []
    for current_level in [level] if level else course.level_names:
        session = text_context_session(course, current_level, include_preparation=False)
        for source in session.sources.values():
            for lesson in task_document_payload(source.document)["lessons"]:
                for item in lesson.get("exercises", [lesson]):
                    for field, _, container in material_fields(item, include_unannotated_opening=True):
                        address = address_for_material(current_level, source.task_id, lesson, field, container, item.get("id", ""))
                        context = text_context(course, address, _session=session, _include_preparation=False)
                        result.append(
                            ExplorerCheckpoint(
                                address=address,
                                text=context.text,
                                label=f"{current_level} · {lesson.get('title') or source.task_id} · {address.exercise_id or address.cue_id or address.turn_index or 'material'}",
                            )
                        )
    return result


def teaching_locations(course, graph, *, progress=None) -> dict[str, list[TeachingLocation]]:
    result = {}
    for item in (progress or course_progress(course)).introductions:
        if item.status != "verified":
            continue
        result.setdefault(item.concept_ref, []).append(TeachingLocation(level=item.level, task_id=item.task_id,
            lesson_type=item.lesson_type, lesson_name=item.lesson_name,
            exercise_id=item.text_location.exercise_id if item.text_location else "",
            title=item.title, origin=item.origin, status=item.status))
    return result


@build_session

def explore_sentence(path: Path, request: ExplorerRequest, *, compiler_cache=None, teaching_progress=None, teaching_progress_revision=None) -> ExplorerResponse:
    root = resolve_course_root(Path(path))
    source_revision = course_source_revision(root, scope=Path(path))
    content_hash = course_authoring_content_hash(root)
    course = _workspace_from_path(path)
    if request.address and request.checkpoint:
        raise ValueError("Choose a saved sentence or a teaching checkpoint, not both")
    selected_address = request.address or request.checkpoint
    if selected_address and selected_address.level != request.level:
        raise ValueError("Checkpoint level differs from the requested level")
    session = text_context_session(course, request.level, compiler_cache=compiler_cache)
    inventory, graph = session.context.target_inventory, session.graph
    material = text_context(course, selected_address, _session=session) if selected_address else None
    if request.address and material.text != request.text:
        raise ValueError("Saved sentence text has changed; refresh the viewer")
    facts = material.linguistic_analysis if request.address else AnalysisStore(course.course_dir).resolve(inventory.language, request.text)
    supplied = request.analysis is not None
    cached = facts.analysis if request.analyzer != "openai" else None
    preview = (
        analyze_text(inventory.language, request.text, analysis=request.analysis or cached, analyzer=request.analyzer, allow_openai=True)
        if facts.source != "stale" or supplied
        else None
    )
    analysis = interpreted_analysis(inventory.language, preview.analysis) if preview else None
    diagnostics = list(facts.diagnostics) + (preview.diagnostics if preview else [])
    progress = (teaching_progress if teaching_progress_revision == source_revision else None)
    progress = progress or course_progress(course, through_level=request.level)
    end_level = next(row for row in progress.levels if row.level == request.level)
    if not material and request.teaching_context == "end_of_level" and end_level.teaching_status == "blocked":
        diagnostics.append("Teaching plan could not be fully checked: " + "; ".join(end_level.diagnostics))
    prepared = ({graph.resolve_ref(ref) for ref in material.available_concept_refs | material.presentation_target_refs} if material else
        set(end_level.available_target_refs or ()) | explicit_support_only_concept_refs(inventory)
        if request.teaching_context == "end_of_level" else None)
    matcher = session.matcher(facts).with_analyzer(TextAnalyzer(inventory.language, [analysis] if analysis else []))
    proposals = propose_annotations(
        inventory,
        request.text,
        level=request.level, validation_closure=session.context.validation_closure,
        analysis=analysis,
        prepared=prepared,
        required=material.presentation_target_refs if request.address else None,
        previously_taught=material.available_concept_refs if material else prepared,
        concept_occurrences=material.occurrences if request.address else (),
        _matcher=matcher,
    )
    if facts.source == "stale" and not supplied:
        reject_stale_analysis(proposals)
    authored_annotation = material.content.get(request.address.field) if request.address else None
    authored = (
        validate_annotation(
            inventory,
            authored_annotation,
            level=request.level, validation_closure=session.context.validation_closure,
            analysis=analysis,
            prepared=prepared,
            required=material.presentation_target_refs,
            previously_taught=material.available_concept_refs,
            concept_occurrences=material.occurrences,
            _matcher=matcher,
        )
        if authored_annotation
        else None
    )
    if authored_annotation:
        authored_annotation = AnnotationNormalizer(inventory).normalize(authored_annotation)
    review_status, review_revision = "not_checked", None
    if request.address:
        check_id = (
            exercise_check_id(request.level, request.address.task_id, request.address.exercise_id)
            if request.address.exercise_id
            else task_material_check_id(request.level, request.address.task_id)
        )
        check = prepare_audit_check(course, check_id)
        review_status, review_revision = check.status, check.revision
        # An alternative analysis or annotation has not received the saved audit.
        if facts.source != "stale" and analysis != interpreted_analysis(inventory.language, facts.analysis):
            review_status = "not_checked"
    total = len(proposals.candidates)
    proposals.candidates = proposals.candidates[request.offset : request.offset + request.limit]
    passage_report = (
        analyze_passage(inventory, analysis, level=request.level, prepared=prepared) if analysis is not None else None
    )
    refs = {ref for candidate in proposals.candidates for ref in candidate.concept_refs}
    if passage_report is not None:
        refs.update(passage_report.matched_lexical_refs)
        refs.update(chunk.concept_ref for chunk in passage_report.matched_chunks)
        for match in passage_report.matched_skills:
            refs.add(match.concept_ref)
            refs.update(b.concept_ref for b in match.bindings if b.concept_ref)
        for poly in passage_report.polysemous_tokens:
            refs.update(poly.candidate_refs)
    for match in proposals.partial_dependency_matches:
        refs.add(match.concept_ref)
        refs.update(b.concept_ref for b in match.bindings if b.concept_ref)
    refs.update(diagnostic.concept_ref for diagnostic in proposals.match_diagnostics if diagnostic.concept_ref)
    refs.update(diagnostic.construction_ref for diagnostic in proposals.match_diagnostics if diagnostic.construction_ref)

    def visit(nodes):
        for node in nodes:
            refs.add(node.ref)
            visit(node.children)

    for candidate in proposals.candidates:
        if candidate.composition:
            visit(candidate.composition.roots)
    locations = teaching_locations(course, graph, progress=progress)
    support = explicit_support_only_concept_refs(inventory)
    concepts, providers = [], {}
    for diagnostic in proposals.match_diagnostics:
        if diagnostic.provider and diagnostic.provider not in providers:
            providers[diagnostic.provider] = inspect_provider(inventory, diagnostic.provider, graph=graph, limit=50)
    for ref in sorted(refs):
        definition = graph.definition(ref)
        provider_keys = []
        for slot in SLOTS.findall(definition.text):
            name = slot.split(",")[0].strip()
            try:
                key = graph.slot_provider(ref, name)
            except ValueError:
                continue
            provider_keys.append(key)
            if key not in providers:
                providers[key] = inspect_provider(inventory, key, graph=graph, limit=50)
        skill = next((skill.name for skill in inventory.skills if ref.startswith("concept:" + skill.key + ".")), "")
        concepts.append(
            ExplorerConcept(
                dependency_rules=DependencyRuleView.for_concept(definition),
                ref=ref,
                text=definition.text,
                kind=definition.kind,
                sense=getattr(definition, "sense", None) or "",
                skill=skill,
                decomposition=definition.decomposition,
                providers=provider_keys,
                prepared=ref in prepared if prepared is not None and ref in graph.concepts else None,
                support_only=ref in support,
                teaching=locations.get(ref, []),
            )
        )
    ensure_source_revision(root, source_revision, scope=Path(path))
    return ExplorerResponse(
        text=request.text,
        level=request.level,
        content_hash=content_hash,
        proposals=proposals,
        candidate_count=total,
        next_offset=request.offset + request.limit if request.offset + request.limit < total else None,
        authored=authored,
        authored_annotation=authored_annotation,
        review_status=review_status,
        review_revision=review_revision,
        facts_source=("supplied" if supplied else facts.source if cached else preview.source if preview else facts.source),
        analysis=analysis,
        diagnostics=diagnostics,
        preparation_checked=prepared is not None,
        concepts=concepts,
        providers=list(providers.values()),
        passage_report=passage_report,
    )
