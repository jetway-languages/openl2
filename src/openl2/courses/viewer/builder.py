from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

from ..analysis_store import AnalysisStore, address_for_material, material_blocks
from ..annotation_validation import AnnotationIssue, selected_composition, validate_annotation
from ..audit_checks import prepare_audit_checks, task_check_id
from ..build_session import build_read, build_session
from ..check_findings import describe_finding
from ..composition_diagnostics import CompositionEvidence, CompositionNode
from ..concept_occurrences import ConceptOccurrence, resolve_occurrence
from ..construction_providers import ProviderGraph
from ..course_progress import course_progress
from ..derivation_validation import material_fields
from ..exercise_preview import build_exercise_preview_context, preview_exercise, preview_integrative_lesson
from ..inventory_models import normalize_identity_part
from ..issues import sort_issues
from ..learning_units import lexical_literal_realizations, project_literal_range
from ..lesson_planning import LessonScheduleError, prior_level_target_refs
from ..linguistic_coverage import split_linguistic_coverage
from ..provider_inspection import inspect_provider
from ..repository import LevelRepository
from ..target_load import lesson_target_loads
from ..target_validation import publication_readiness_issues
from ..task_files import TaskSource, summarize_task, task_document_payload
from ..task_material_text import (
    AnnotationNode,
    ConceptCatalogEntry,
    build_context_concept_catalog,
    normalize_course_concept_ref,
    parse_annotated_text,
)
from ..text_context import text_context, text_context_session
from ..workspace import CourseWorkspace
from ..io import load_yaml
from .models import (
    AnnotationSpanView,
    ConceptSetViewNode,
    ConceptViewNode,
    CourseViewEdge,
    CourseViewMeta,
    CourseViewSnapshot,
    CourseViewStats,
    DependencyRuleView,
    DialogueTurnView,
    ExerciseView,
    IssueViewNode,
    LessonAnchorView,
    LessonView,
    LevelViewNode,
    SkillViewNode,
    TaskViewNode,
    TextEvidenceView,
    VocabPackViewNode,
)

SNAPSHOT_FILENAME = "snapshot.json"


class ViewerCatalog(dict):
    """One immutable inventory catalog and surface projection cache per build."""

    def __init__(self, catalog):
        super().__init__(catalog)
        self.lexical_refs = frozenset(ref for ref, definition in catalog.items() if definition.get("kind") == "lexical")
        self.payloads = {}


def _looks_like_level_dir(path: Path) -> bool:
    return (path / "tasks.yaml").is_file() or (path / "tasks").is_dir() or (path / "level.yaml").is_file()


def _workspace_from_path(path: Path | str) -> CourseWorkspace:
    resolved = Path(path).expanduser().resolve()
    return build_read("viewer_workspace", resolved, lambda: _load_workspace(resolved))


def _load_workspace(resolved: Path) -> CourseWorkspace:
    if not resolved.is_dir():
        raise FileNotFoundError(f"Course or level directory not found: {resolved}")
    if _looks_like_level_dir(resolved):
        return CourseWorkspace.from_level(resolved, cache_contexts=True)
    return CourseWorkspace(resolved, cache_contexts=True)


_REPO_ROOT = Path(__file__).resolve().parents[4]


def _relative(course: CourseWorkspace, path: Path) -> str:
    resolved = path.resolve()
    for base in (course.course_dir.resolve(), _REPO_ROOT):
        try:
            return str(resolved.relative_to(base))
        except ValueError:
            continue
    return resolved.name


def _repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(_REPO_ROOT))
    except ValueError:
        return resolved.name


def _concept_sources_from_shards(course: CourseWorkspace, shard_paths: tuple[Path, ...]) -> tuple[dict[str, str], dict[str, str]]:
    by_key: dict[str, str] = {}
    by_text: dict[str, str] = {}
    for shard_path in shard_paths:
        if not shard_path.is_file():
            continue
        rel = _relative(course, shard_path)
        raw = load_yaml(shard_path)
        if not isinstance(raw, dict):
            continue
        for group in raw.get("concept_sets") or ():
            if not isinstance(group, dict):
                continue
            for item in group.get("concepts") or ():
                if not isinstance(item, dict):
                    continue
                item_id = item.get("id")
                if isinstance(item_id, str) and item_id.strip():
                    by_key.setdefault(item_id.strip(), rel)
                item_text = item.get("text")
                if isinstance(item_text, str) and item_text.strip():
                    by_text.setdefault(normalize_identity_part(item_text), rel)
    return by_key, by_text


def _node_key(*parts: str) -> str:
    return ":".join(part.replace(":", "_").strip() for part in parts)


def _task_node_id(level: str, task_id: str) -> str:
    return _node_key("task", level, task_id)


def _material_node_id(level: str, material_id: str) -> str:
    return _node_key("material", level, material_id)


def _skill_node_id(skill_name: str) -> str:
    return _node_key("skill", skill_name)


def _concept_node_id(ref: str) -> str:
    return _node_key("concept", ref)


def _concept_set_node_id(key: str) -> str:
    return _node_key("concept-set", key)


def _issue_node_id(index: int, issue: Any) -> str:
    return _node_key("issue", str(index), str(issue.level), str(issue.rule), str(issue.location))


def _repo_relative_location(value: str) -> str:
    prefix = f"{_REPO_ROOT}/"
    if value.startswith(prefix):
        return value[len(prefix):]
    return value


def _strip_repo_root(value: Any) -> Any:
    prefix = f"{_REPO_ROOT}/"
    if isinstance(value, str):
        return value.replace(prefix, "")
    if isinstance(value, dict):
        return {k: _strip_repo_root(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_repo_root(v) for v in value]
    return value


def _issue_payload(index: int, issue: Any) -> IssueViewNode:
    details = _strip_repo_root(dict(issue.details or {}))
    stale = bool(details.pop("stale", False))
    finding = describe_finding(issue)
    finding = finding.__class__.model_validate(_strip_repo_root(finding.model_dump()))
    rel_location = _repo_relative_location(str(issue.location))
    return IssueViewNode(
        id=finding.id,
        finding=finding,
        level=str(issue.level or ""),
        severity=str(issue.severity),
        rule=str(issue.rule),
        location=rel_location,
        message=str(issue.message).removesuffix(" (stale)") if stale else str(issue.message),
        stale=stale,
        details=details,
    )


def _parse_course_concept_ref(
    ref: str,
    catalog: dict[str, ConceptCatalogEntry],
) -> tuple[str, str] | None:
    try:
        normalized = normalize_course_concept_ref(ref)
    except ValueError:
        return None
    entry = catalog.get(normalized)
    if entry is not None:
        return str(entry.get("skill") or ""), str(entry.get("concept") or "")
    return None


def _annotation_spans_from_nodes(
    nodes: list[str | AnnotationNode],
    plain_parts: list[str],
    spans: list[AnnotationSpanView],
    catalog: dict[str, ConceptCatalogEntry],
) -> None:
    for node in nodes:
        if isinstance(node, str):
            plain_parts.append(node)
            continue
        start = sum(len(part) for part in plain_parts)
        _annotation_spans_from_nodes(node.children, plain_parts, spans, catalog)
        plain_text = "".join(plain_parts)
        end = len(plain_text)
        parsed = _parse_course_concept_ref(node.ref, catalog)
        skill_name, concept_text = parsed if parsed is not None else ("", "")
        spans.append(
            AnnotationSpanView(
                ref=node.ref,
                skill=skill_name,
                concept=concept_text,
                start=start,
                end=end,
                surface=plain_text[start:end],
            )
        )


def _project_material_components(plain_text: str, spans: list[AnnotationSpanView], catalog: dict[str, ConceptCatalogEntry]) -> None:
    # Authored nesting supplies template fillers. Fixed components come from
    # inventory decomposition.
    seen = {(span.ref, span.start, span.end) for span in spans}
    lexical_refs = getattr(catalog, "lexical_refs", None)
    if lexical_refs is None:
        lexical_refs = frozenset(ref for ref, definition in (catalog or {}).items() if definition.get("kind") == "lexical")
    for parent in spans:
        entry = (catalog or {}).get(parent.ref, {})
        literal_realizations = lexical_literal_realizations(
            tuple((part["ref"], part["start"], part["end"]) for part in entry.get("components", [])),
            tuple((child.ref, child.start - parent.start, child.end - parent.start)
                  for child in spans if child is not parent and parent.start <= child.start < child.end <= parent.end),
            lexical_refs,
        )
        for component in entry.get("components") or []:
            relative = project_literal_range(
                str(entry.get("concept") or ""),
                plain_text[parent.start : parent.end],
                component["start"],
                component["end"],
                language=entry.get("language", ""),
                literal_realizations=literal_realizations,
            )
            if relative is None:
                continue  # The viewer also displays incomplete authoring drafts.
            ref = str(component["ref"])
            start, end = (parent.start + offset for offset in relative)
            identity = (ref, start, end)
            if identity in seen:
                continue
            seen.add(identity)
            component_entry = (catalog or {}).get(ref, {})
            spans.append(AnnotationSpanView(
                ref=ref,
                skill=str(component_entry.get("skill") or ""),
                concept=str(component_entry.get("concept") or ""),
                start=start,
                end=end,
                surface=plain_text[start:end],
            ))


def _material_text_payload(
    text: Any,
    annotated_text: Any = None,
    catalog: dict[str, ConceptCatalogEntry] | None = None,
    concept_occurrences: list[ConceptOccurrence] | None = None,
) -> tuple[str, str, list[AnnotationSpanView]]:
    text_value = text if isinstance(text, str) else ""
    annotated_value = annotated_text if isinstance(annotated_text, str) else ""
    payloads = getattr(catalog, "payloads", None)
    cache_key = text_value, annotated_value, tuple(c.model_dump_json() for c in concept_occurrences or ())
    if payloads is not None and cache_key in payloads:
        plain, annotated, spans = payloads[cache_key]
        return plain, annotated, list(spans)
    source = annotated_value or text_value
    if not source:
        return "", "", []
    try:
        nodes = parse_annotated_text(source)
    except ValueError:
        return text_value, annotated_value, []
    plain_parts: list[str] = []
    spans: list[AnnotationSpanView] = []
    _annotation_spans_from_nodes(nodes, plain_parts, spans, catalog or {})
    plain_text = "".join(plain_parts)
    if not spans and text_value:
        plain_text = text_value
    _project_material_components(plain_text, spans, catalog or {})
    for occurrence in concept_occurrences or []:
        try:
            node, selected = resolve_occurrence(nodes, occurrence)
        except ValueError:
            continue  # Invalid drafts are shown with validation findings.
        virtual_parts: list[str] = []
        virtual_spans: list[AnnotationSpanView] = []
        _annotation_spans_from_nodes([node], virtual_parts, virtual_spans, catalog or {})
        _project_material_components(selected.text, virtual_spans, catalog or {})
        seen = {(span.ref, span.start, span.end) for span in spans}
        for span in virtual_spans:
            for start, end in selected.source_ranges(span.start, span.end):
                identity = (span.ref, start, end)
                if identity not in seen:
                    seen.add(identity)
                    spans.append(span.model_copy(update={"start": start, "end": end, "surface": plain_text[start:end]}))
    result = (
        plain_text,
        source if spans else annotated_value,
        sorted(
            spans,
            key=lambda span: (span.start, -(span.end - span.start), span.ref),
        ),
    )
    if payloads is not None:
        payloads[cache_key] = result
    return result


def _material_turn_nodes(
    raw_turns: Any,
    catalog: dict[str, ConceptCatalogEntry] | None = None,
) -> list[DialogueTurnView]:
    turns: list[DialogueTurnView] = []
    if not isinstance(raw_turns, list):
        return turns
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker") or turn.get("role") or "")
        if speaker == "learner" and (turn.get("expect") or turn.get("expect_annotated_text")):
            raw_plain = turn.get("expect")
            raw_annotated = turn.get("expect_annotated_text")
        else:
            raw_plain = turn.get("text") or turn.get("expect")
            raw_annotated = turn.get("annotated_text") or turn.get("expect_annotated_text")
        plain_text, annotated_text, annotations = _material_text_payload(
            raw_plain,
            raw_annotated,
            catalog,
            [ConceptOccurrence.model_validate(item) for item in turn.get("concept_occurrences") or []],
        )
        turns.append(
            DialogueTurnView(
                speaker=speaker,
                text=plain_text,
                annotated_text=annotated_text,
                annotations=annotations,
            )
        )
    return turns


def _lesson_text_locations(level, task_id, lesson):
    """Map displayed preview fields to the same stable locations used by MCP."""
    result = {}
    for item in lesson.get("exercises", [lesson]):
        for field, _, container in material_fields(item, include_unannotated_opening=True):
            address = address_for_material(level, task_id, lesson, field, container, item.get("id") or "")
            if lesson["type"] == "core":
                if not address.exercise_id:
                    continue  # Legacy ID-less examples remain viewable, without a fabricated stable location.
                key = "exercises:" + address.exercise_id
            elif address.turn_index is not None:
                key = f"scenario.turns.{address.turn_index}." + ("expect" if field == "expect_annotated_text" else "text")
                # Legacy learner turns can put their expected answer in text.
                if container.get("role", "").casefold() == "learner" and not container.get("expect_annotated_text"):
                    result[f"scenario.turns.{address.turn_index}.expect"] = address
            elif lesson["type"] == "role_play":
                key = "role_play.opening_question"
            elif address.cue_id:
                index = next(i for i, cue in enumerate(lesson["cues"]) if cue["id"] == address.cue_id)
                key = f"cues.{index}.text"
            else:
                blocks = {id(block): block_id for block_id, block in material_blocks(lesson)}
                block_id = blocks[id(container)]
                if lesson["type"] == "writing":
                    index = next(i for i, block in enumerate(lesson["support_blocks"]) if block["id"] == block_id)
                    key = f"support_blocks.{index}.text"
                elif block_id == "passage":
                    key = "passage.text"
                else:
                    kind, _, tail = block_id.partition(":")
                    question_id, choice = tail.rsplit(":", 1) if kind == "choice" else (tail, None)
                    index = next(i for i, question in enumerate(lesson["questions"]) if question["id"] == question_id)
                    key = f"questions.{index}." + (f"choices.{choice}.text" if kind == "choice" else
                        "reference_answer.text" if kind == "answer" else "question.text")
            result[key] = address
    return result


def _load_material_records(level_dir: Path, task_sources: tuple[TaskSource, ...] | None = None, exercise_source: str = "course") -> list[dict[str, Any]]:
    repository = LevelRepository(level_dir)
    if not repository.tasks_path.is_file():
        return []
    if task_sources is None:
        try:
            task_sources = repository.load_level_tasks(required=False).tasks
        except ValueError:
            return []
    try:
        course_ws = CourseWorkspace.from_level(level_dir)
        inventory = course_ws.level(course_ws.focus).context().target_inventory
        analysis_store = AnalysisStore(course_ws.course_dir)
    except Exception:
        inventory = None
        analysis_store = None
    records: list[dict[str, Any]] = []
    for source in task_sources:
        for lesson in source.document.lessons:
            lesson_name = lesson.type
            concept_refs = [concept.ref for concept in lesson.concepts] if lesson.type == "core" else []
            if lesson.type == "core":
                preview_ctx = build_exercise_preview_context(
                    [{"ref": ref} for ref in concept_refs],
                    lesson.exercises,
                    inventory=inventory,
                    analysis_store=analysis_store,
                    level=level_dir.name, task_id=source.task_id,
                )
                records.append(
                    {
                        "material": {
                            "type": lesson.type,
                            "title": lesson.title or "Core lesson",
                            "intro": lesson.introduction or "",
                            "exercise_source": exercise_source,
                            "exercises": [
                                {**exercise.model_dump(exclude_none=True), "review": preview_exercise(exercise, context=preview_ctx)}
                                for exercise in lesson.exercises
                            ],
                        },
                        "path": source.path,
                        "task_id": source.task_id,
                        "task_index": source.index,
                        "material_id": f"{source.task_id}#{lesson_name}",
                        "concept_refs": concept_refs,
                    }
                )
                continue
            if lesson.type in {"writing", "reading"}:
                records.append({
                    "material": {"type": lesson.type, "review": preview_integrative_lesson(lesson),
                        "title": lesson.title, "intro": lesson.introduction or ""},
                    "path": source.path, "task_id": source.task_id, "task_index": source.index,
                    "material_id": f"{source.task_id}#{lesson.type}:{lesson.name}", "concept_refs": [],
                })
                continue
            if lesson.type == "video":
                records.append({
                    "material": {"type": "video", "review": preview_integrative_lesson(lesson),
                        "title": lesson.title or lesson.name, "intro": lesson.introduction or "", "url": lesson.url},
                    "path": source.path, "task_id": source.task_id, "task_index": source.index,
                    "material_id": f"{source.task_id}#video:{lesson.name}", "concept_refs": [],
                })
                continue
            if lesson.type == "listening":
                speakers = {speaker.id: speaker for speaker in lesson.speakers}
                records.append({
                    "material": {"type": "listening", "review": preview_integrative_lesson(lesson), "title": lesson.title,
                        "intro": lesson.introduction or "",
                        "scenarios": [{"title": lesson.title, "setting": lesson.introduction or "", "turns": [
                            {"speaker": f"{speakers[cue.speaker].name} ({speakers[cue.speaker].voice_gender} voice)",
                             "text": cue.text, "annotated_text": cue.annotated_text,
                             "concept_occurrences": [item.model_dump(mode="json") for item in cue.concept_occurrences]} for cue in lesson.cues]}]},
                    "path": source.path, "task_id": source.task_id, "task_index": source.index,
                    "material_id": f"{source.task_id}#listening:{lesson.name}", "concept_refs": [],
                })
                continue
            if lesson.type == "role_play":
                records.append(
                    {
                        "material": {
                            "type": "role_play",
                            "review": preview_integrative_lesson(lesson),
                            "title": lesson.role_play.title,
                            "intro": lesson.role_play.setting,
                            "role_play": lesson.role_play.model_dump(exclude_none=True),
                            "modalities": list(lesson.modalities),
                        },
                        "path": source.path,
                        "task_id": source.task_id,
                        "task_index": source.index,
                        "material_id": f"{source.task_id}#role_play",
                        "concept_refs": [],
                    }
                )
                continue
            records.append(
                {
                    "material": {
                        "type": "perform",
                        "review": preview_integrative_lesson(lesson),
                        "modalities": list(lesson.modalities),
                        "title": lesson.scenario.title or "Perform lesson",
                        "scenarios": [lesson.scenario.model_dump(exclude_none=True)],
                    },
                    "path": source.path,
                    "task_id": source.task_id,
                    "task_index": source.index,
                    "material_id": f"{source.task_id}#perform",
                    "concept_refs": [],
                }
            )
    payloads = [(source, lesson) for source in task_sources for lesson in task_document_payload(source.document)["lessons"]]
    for record, (_, lesson) in zip(records, payloads, strict=True):
        record["lesson_payload"] = lesson
    return records


def _material_exercise_nodes(
    material: dict[str, Any],
    catalog: dict[str, ConceptCatalogEntry] | None = None,
) -> list[ExerciseView]:
    nodes: list[ExerciseView] = []
    exercises = material.get("exercises") or []
    if not isinstance(exercises, list):
        return nodes
    for index, item in enumerate(exercises, start=1):
        if isinstance(item, str):
            plain_text, annotated_text, annotations = _material_text_payload(item, catalog=catalog)
            nodes.append(
                ExerciseView(
                    id=f"EX{index:03d}",
                    type="exercise",
                    text=plain_text,
                    annotated_text=annotated_text,
                    annotations=annotations,
                )
            )
            continue
        if not isinstance(item, dict):
            plain_text, annotated_text, annotations = _material_text_payload(str(item), catalog=catalog)
            nodes.append(
                ExerciseView(
                    id=f"EX{index:03d}",
                    type="exercise",
                    text=plain_text,
                    annotated_text=annotated_text,
                    annotations=annotations,
                )
            )
            continue
        plain_text, annotated_text, annotations = _material_text_payload(item.get("text"), item.get("annotated_text"), catalog)
        nodes.append(
            ExerciseView(
                id=str(item.get("id") or f"EX{index:03d}"),
                review=item.get("review"),
                type=str(item.get("type") or ""),
                setting=str(item.get("setting") or ""),
                explanation=str(item.get("explanation") or ""),
                presentation_concepts=[str(ref) for ref in (item.get("presentation_concepts") or [])],
                text=plain_text,
                annotated_text=annotated_text,
                annotations=annotations,
                turns=_material_turn_nodes(item.get("turns"), catalog),
            )
        )
    return nodes


def _material_anchor_node(
    material: dict[str, Any],
    catalog: dict[str, ConceptCatalogEntry] | None = None,
) -> LessonAnchorView | None:
    scenarios = material.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return None
    turns_payload: list[dict[str, Any]] = []
    title = ""
    intro = ""
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            continue
        if not title:
            title = str(scenario.get("title") or "")
        if not intro:
            intro = str(scenario.get("setting") or "")
        raw_turns = scenario.get("turns")
        if isinstance(raw_turns, list):
            turns_payload.extend(turn for turn in raw_turns if isinstance(turn, dict))
    anchor = {"type": "scenarios", "title": title, "intro": intro, "turns": turns_payload}
    turns = _material_turn_nodes(anchor.get("turns"), catalog)
    plain_text, annotated_text, annotations = _material_text_payload(anchor.get("text"), anchor.get("annotated_text"), catalog)
    return LessonAnchorView(
        type=str(anchor.get("type") or ""),
        title=str(anchor.get("title") or ""),
        intro=str(anchor.get("intro") or ""),
        text=plain_text,
        annotated_text=annotated_text,
        annotations=annotations,
        turns=turns,
    )


def _material_concept_refs(anchor: LessonAnchorView | None, exercises: list[ExerciseView]) -> list[str]:
    refs: list[str] = []
    if anchor is not None:
        refs.extend(annotation.ref for annotation in anchor.annotations)
        for turn in anchor.turns:
            refs.extend(annotation.ref for annotation in turn.annotations)
    for exercise in exercises:
        refs.extend(exercise.presentation_concepts)
        refs.extend(annotation.ref for annotation in exercise.annotations)
        for turn in exercise.turns:
            refs.extend(annotation.ref for annotation in turn.annotations)
    return list(dict.fromkeys(refs))



def _level_annotation_evidence(course, level, sources, *, compiler_cache=None):
    """Effective cached facts and independent audit freshness; reads never select or approve."""
    context = course.level(level).context()
    store = AnalysisStore(course.course_dir)
    try:
        session = text_context_session(course, level, compiler_cache=compiler_cache)
    except LessonScheduleError:
        return {}  # The snapshot issues already expose the invalid schedule.
    pending = []
    for source in sources:
        for lesson in task_document_payload(source.document)["lessons"]:
            key = source.task_id + "#" + lesson["type"] + (":" + lesson["name"] if lesson.get("name") else "")
            for item in lesson.get("exercises", [lesson]):
                for field, annotation, container in material_fields(item):
                    address = address_for_material(level, source.task_id, lesson, field, container, item.get("id") or "")
                    material = text_context(course, address, _session=session)
                    result = validate_annotation(context.target_inventory, annotation, level=level, validation_closure=context.validation_closure,
                        analysis=material.linguistic_analysis.analysis, prepared=material.available_concept_refs | material.presentation_target_refs,
                        required=material.presentation_target_refs, previously_taught=material.available_concept_refs,
                        concept_occurrences=material.occurrences, _matcher=session.matcher(material.linguistic_analysis))
                    selected = store.selection(address)
                    check_id = task_check_id(level, source.task_id)
                    row = TextEvidenceView(address=address, text=material.text, facts=material.linguistic_analysis,
                        selected=selected, selection_receipt_current=bool(selected and selected.text == material.text
                            and selected.annotated_text == annotation and selected.analysis_revision == material.linguistic_analysis.revision),
                        validation_issues=list(result.issues) + ([AnnotationIssue(code="stale_analysis", message="Replace stale correction")] if material.linguistic_analysis.source == "stale" else []),
                        dependency_matches=result.dependency_matches, structural_matches=result.structural_matches, unchecked=result.unchecked + material.linguistic_analysis.diagnostics)
                    row.authored_annotation, row.composition = selected_composition(context.target_inventory, annotation,
                        matcher=session.matcher(material.linguistic_analysis), analysis=material.linguistic_analysis.analysis)
                    pending.append((key, check_id, row))
    checks = {check.check_id: check for check in prepare_audit_checks(course, [check_id for _, check_id, _ in pending])}
    result = {}
    for key, check_id, row in pending:
        check = checks[check_id]
        row.review_status, row.review_revision = check.status, check.revision
        result.setdefault(key, []).append(row)
    return result

def _authored_evidence(course, level, sources, catalog):
    """Render saved annotation/decomposition spans; do not claim compiler validity."""
    store = AnalysisStore(course.course_dir)
    result = {}
    for source in sources:
        for lesson in task_document_payload(source.document)["lessons"]:
            key = source.task_id + "#" + lesson["type"] + (":" + lesson["name"] if lesson.get("name") else "")
            for item in lesson.get("exercises", [lesson]):
                for field, annotation, container in material_fields(item):
                    text, _, spans = _material_text_payload(container.get("text" if field == "annotated_text" else "expect"), annotation, catalog,
                        [ConceptOccurrence.model_validate(value) for value in container.get("concept_occurrences", ())])
                    roots, stack = [], []
                    ordered = sorted(enumerate(spans), key=lambda pair: (pair[1].start, -pair[1].end,
                        -len(catalog.get(pair[1].ref, {}).get("components", ())), -pair[0]))
                    for _, span in ordered:
                        node = CompositionNode(ref=span.ref, text=text[span.start:span.end], start=span.start, end=span.end, kind="concept")
                        while stack and not (stack[-1].start <= span.start and span.end <= stack[-1].end):
                            stack.pop()
                        (stack[-1].children if stack else roots).append(node)
                        stack.append(node)
                    address = address_for_material(level, source.task_id, lesson, field, container, item.get("id") or "")
                    row = TextEvidenceView(address=address, text=text, authored_annotation=annotation,
                        facts=store.resolve(course.level(level).context().language, text, address), review_status="not_loaded",
                        validation_pending=True, composition=CompositionEvidence(state="not_checked", roots=roots))
                    result.setdefault(key, []).append(row)
    return result


def _validation_results(course, first_context):
    source_issues = [
        *course.issues(scope="all", include_persisted_audits=True),
        *publication_readiness_issues(
            course.course_dir,
            source=first_context.target_inventory_source,
            inventory=first_context.target_inventory,
            resolver=first_context.concept_resolver,
        ),
    ]
    source_issues, coverage = split_linguistic_coverage(source_issues)
    issues = [_issue_payload(index, issue) for index, issue in enumerate(sort_issues(source_issues), start=1)]
    return issues, coverage


@build_session
def build_snapshot(path: Path | str, *, include_validation=True, include_evidence=True, compiler_cache=None) -> CourseViewSnapshot:
    """Build a read-only JSON-friendly snapshot of the course on disk."""
    source_path = Path(path).expanduser().resolve()
    course = _workspace_from_path(source_path)
    level_views = course.levels
    analysis_store = AnalysisStore(course.course_dir)
    contexts = {level_name: level_view.context() for level_name, level_view in level_views.items()}
    first_context = next(iter(contexts.values()))
    issues, coverage = _validation_results(course, first_context) if include_validation else ([], split_linguistic_coverage([])[1])
    catalog = ViewerCatalog(build_context_concept_catalog(first_context))

    tasks: list[TaskViewNode] = []
    materials: list[LessonView] = []
    edges: list[CourseViewEdge] = []
    level_rows: dict[str, dict[str, Any]] = {}
    levels_by_concept_ref: dict[str, set[str]] = {}
    levels_by_skill: dict[str, set[str]] = {}
    linked_by_skill: dict[str, list[str]] = {}
    linked_by_concept_ref: dict[str, list[str]] = {}
    materials_by_skill: dict[str, list[str]] = {}
    materials_by_concept_ref: dict[str, list[str]] = {}

    issue_counts_by_level: dict[str, int] = {}
    stale_issue_counts_by_level: dict[str, int] = {}
    for issue in issues:
        level_key = issue.level or ""
        issue_counts_by_level[level_key] = issue_counts_by_level.get(level_key, 0) + 1
        if issue.stale:
            stale_issue_counts_by_level[level_key] = stale_issue_counts_by_level.get(level_key, 0) + 1

    for level_name, level_view in level_views.items():
        repository = level_view.repository()
        criteria = repository.load_exit_criteria()
        loaded_tasks = repository.load_level_tasks(required=False) if repository.tasks_path.is_file() else None
        task_sources = loaded_tasks.by_id if loaded_tasks is not None else {}
        sources = loaded_tasks.tasks if loaded_tasks is not None else ()
        loads = lesson_target_loads(sources, inventory=contexts[level_name].target_inventory, prior_refs=prior_level_target_refs(level_view.level_dir))
        evidence = (_level_annotation_evidence(course, level_name, sources, compiler_cache=compiler_cache)
                    if include_evidence else _authored_evidence(course, level_name, sources, catalog))
        task_summaries = [summarize_task(source) for source in loaded_tasks.tasks] if loaded_tasks is not None else []
        material_records = _load_material_records(level_view.level_dir, loaded_tasks.tasks if loaded_tasks is not None else (), contexts[level_name].exercise_source)
        materials_by_task: dict[str, list[str]] = {}
        for material_index, record in enumerate(material_records, start=1):
            material = record["material"]
            material_path = Path(record["path"])
            material_id = str(record["material_id"])
            material_kind = str(material.get("type") or "exercises").strip() or "exercises"
            lesson_key = material_id
            task_id = str(record["task_id"]).strip()
            secondary_task_ids: list[str] = []
            declared_concepts = [str(item) for item in (record.get("concept_refs") or []) if isinstance(item, str)]
            anchor_node = _material_anchor_node(material, catalog)
            exercise_nodes = _material_exercise_nodes(material, catalog)
            material_concept_refs = _material_concept_refs(anchor_node, exercise_nodes)
            declared_concept_refs = set(declared_concepts)
            new_concepts = [ref for ref in material_concept_refs if ref in declared_concept_refs]
            material_node = LessonView(
                id=_material_node_id(level_name, material_id),
                text_locations=_lesson_text_locations(level_name, task_id, record["lesson_payload"]),
                lesson_id=material_id,
                level=level_name,
                index=material_index,
                kind=material_kind,
                review=material.get("review"),
                title=str(material.get("title", "")),
                intro=anchor_node.intro if anchor_node else str(material.get("intro") or ""),
                exercise_source=material.get("exercise_source"),
                modalities=material.get("modalities") or [],
                role_play=material.get("role_play"),
                task_id=task_id,
                secondary_task_ids=secondary_task_ids,
                anchor=anchor_node,
                text=anchor_node.text if anchor_node else "",
                annotated_text=anchor_node.annotated_text if anchor_node else "",
                annotations=anchor_node.annotations if anchor_node else [],
                turns=anchor_node.turns if anchor_node else [],
                new_concepts=loads[lesson_key].new_target_refs if lesson_key in loads else new_concepts,
                target_load=loads.get(lesson_key, {}),
                annotation_evidence=evidence.get(lesson_key, []),
                exercises=exercise_nodes,
                exercise_count=len(exercise_nodes),
                source=_relative(course, material_path) if material_path else "",
            )
            materials.append(material_node)
            if task_id:
                materials_by_task.setdefault(task_id, []).append(material_id)
                edges.append(
                    CourseViewEdge(
                        source=material_node.id,
                        target=_task_node_id(level_name, task_id),
                        kind="teaches",
                        level=level_name,
                    )
                )
            for secondary_task_id in secondary_task_ids:
                edges.append(
                    CourseViewEdge(
                        source=material_node.id,
                        target=_task_node_id(level_name, secondary_task_id),
                        kind="supports-task",
                        level=level_name,
                    )
                )
            for concept_ref in material_concept_refs:
                parsed = _parse_course_concept_ref(concept_ref, catalog)
                if parsed is None:
                    continue
                skill_name, _concept_text = parsed
                try:
                    normalized_ref = normalize_course_concept_ref(concept_ref)
                except ValueError:
                    continue
                materials_by_concept_ref.setdefault(normalized_ref, []).append(material_id)
                if skill_name:
                    materials_by_skill.setdefault(skill_name, []).append(material_id)
                    levels_by_skill.setdefault(skill_name, set()).add(level_name)
                levels_by_concept_ref.setdefault(normalized_ref, set()).add(level_name)
        for task in task_summaries:
            concept_skill_names = list(task.concept_skill_names)
            task_id = task.task_id
            task_document = task_sources[task_id].document
            task_node = TaskViewNode(
                id=_task_node_id(level_name, task_id),
                task_id=task_id,
                level=level_name,
                index=task.index,
                outcome=task.outcome,
                level_outcome_refs=list(task_document.level_outcome_refs),
                integrative_modalities=(list(task_document.practice_lesson.modalities) if task_document.practice_lesson else []),
                register_=task.register,
                concept_refs=list(task.concept_refs),
                concept_skill_names=concept_skill_names,
                media=[item.model_dump(exclude_none=True) for item in task_document.media],
                lesson_ids=list(dict.fromkeys(materials_by_task.get(task_id, []))),
            )
            tasks.append(task_node)
            for concept_ref in task.concept_refs:
                levels_by_concept_ref.setdefault(concept_ref, set()).add(level_name)
                linked_by_concept_ref.setdefault(concept_ref, []).append(task_id)
            for skill_name in concept_skill_names:
                linked_by_skill.setdefault(skill_name, []).append(task_id)
                levels_by_skill.setdefault(skill_name, set()).add(level_name)
                edges.append(
                    CourseViewEdge(
                        source=_task_node_id(level_name, task_id),
                        target=_skill_node_id(skill_name),
                        kind="requires",
                        level=level_name,
                    )
                )

        loaded_vocab_packs = repository.load_level_vocab_packs(required=False)
        vocab_pack_nodes: list[VocabPackViewNode] = []
        for vp_src in loaded_vocab_packs.packs:
            vp_doc = vp_src.document
            pack_context = build_exercise_preview_context(
                [{"ref": target.ref} for target in vp_doc.concepts], vp_doc.exercises,
                inventory=contexts[level_name].target_inventory,
                analysis_store=analysis_store,
                level=level_name, pack_id=vp_doc.pack,
            )
            vp_exercises = _material_exercise_nodes(
                {
                    "exercises": [
                        {**ex.model_dump(exclude_none=True), "review": preview_exercise(ex, context=pack_context)}
                        for ex in vp_doc.exercises
                    ]
                },
                catalog,
            )
            vocab_pack_nodes.append(
                VocabPackViewNode(
                    pack=vp_doc.pack,
                    title=vp_doc.title,
                    topic=vp_doc.topic,
                    category=vp_doc.category,
                    priority=str(getattr(vp_doc, "priority", None) or ""),
                    after_task=vp_doc.after_task,
                    concepts=[c.ref for c in vp_doc.concepts],
                    exercises_count=len(vp_exercises),
                    exercises=vp_exercises,
                )
            )

        level_rows[level_name] = {
            "path": _relative(course, level_view.level_dir),
            "criteria": criteria,
            "task_count": len(task_summaries),
            "material_count": len(material_records),
            "vocab_packs": vocab_pack_nodes,
        }

    level_order = {level_name: index for index, level_name in enumerate(level_views)}

    def ordered_levels(values: set[str] | None) -> list[str]:
        return sorted(values or (), key=lambda level_name: level_order.get(level_name, len(level_order)))

    inventory_source = _relative(course, first_context.shard_paths[0])
    shard_by_key, shard_by_text = _concept_sources_from_shards(course, first_context.shard_paths)

    concept_set_ids_by_ref: dict[str, list[str]] = {}
    homes_by_ref = {}
    for concept_set in first_context.target_inventory.concept_sets:
        concept_set_id = _concept_set_node_id(concept_set.key)
        for concept_key in concept_set.concepts:
            concept_set_ids_by_ref.setdefault(f"concept:{concept_key}", []).append(concept_set_id)
            if concept_set.level:
                homes_by_ref[f"concept:{concept_key}"] = concept_set.level

    concepts: list[ConceptViewNode] = []
    material_by_id = {material.lesson_id: material for material in materials}

    def append_concept(ref: str, skill_name: str, concept: Any) -> None:
        concept_levels = [homes_by_ref[ref]] if ref in homes_by_ref else ordered_levels(levels_by_concept_ref.get(ref))
        concept_source = (
            shard_by_key.get(concept.key)
            or shard_by_text.get(normalize_identity_part(concept.text))
            or (f"{homes_by_ref[ref]}/concepts.yaml" if ref in homes_by_ref else inventory_source)
        )
        concept_node = ConceptViewNode(
            dependency_rules=DependencyRuleView.for_concept(concept),
            definition_level=homes_by_ref.get(ref),
            kind=concept.kind,
            id=_concept_node_id(ref),
            ref=ref,
            level=concept_levels[0] if concept_levels else "",
            levels=concept_levels,
            skill=skill_name,
            text=concept.text,
            pos=concept.pos or "",
            sense=concept.sense or "",
            decomposition=getattr(concept, "decomposition", None),
            source=concept_source,
            lesson_ids=list(dict.fromkeys(materials_by_concept_ref.get(ref, []))),
            concept_set_ids=concept_set_ids_by_ref.get(ref, []),
        )
        concepts.append(concept_node)
        if skill_name:
            edges.append(CourseViewEdge(source=_skill_node_id(skill_name), target=concept_node.id, kind="contains"))
        for material_id in concept_node.lesson_ids:
            material = material_by_id.get(material_id)
            edges.append(
                CourseViewEdge(
                    source=_material_node_id(material.level if material is not None else "", material_id),
                    target=concept_node.id,
                    kind="uses",
                    level=material.level if material is not None else "",
                )
            )

    for concept in first_context.target_inventory.concepts:
        append_concept(f"concept:{concept.key}", "", concept)

    provider_sets_by_skill = {}
    provider_graph = ProviderGraph(first_context.target_inventory)
    skill_keys = {skill.key for skill in first_context.target_inventory.skills}
    for group in first_context.target_inventory.concept_sets:
        if not (group.concept_sets or group.references or group.templates):
            continue
        for candidate in provider_graph.candidates(group.key):
            owner = candidate.ref.removeprefix("concept:").split(".", 1)[0]
            if owner in skill_keys:
                provider_sets_by_skill.setdefault(owner, set()).add(group.name)
    skills: list[SkillViewNode] = []
    for skill in first_context.target_inventory.skills:
        concept_texts: list[str] = []
        for concept in skill.concepts:
            ref = f"concept:{skill.key}.{concept.key}"
            concept_texts.append(concept.text)
            append_concept(ref, skill.name, concept)
        linked_task_ids = list(dict.fromkeys(linked_by_skill.get(skill.name, [])))
        material_ids = list(dict.fromkeys(materials_by_skill.get(skill.name, [])))
        skill_levels = ordered_levels(levels_by_skill.get(skill.name))
        providers = sorted(provider_sets_by_skill.get(skill.key, ()))
        reachability = "task-linked" if linked_task_ids else "provider-supplied" if providers else "unreferenced"
        skills.append(
            SkillViewNode(
                id=_skill_node_id(skill.name),
                level=skill_levels[0] if skill_levels else "",
                levels=skill_levels,
                name=skill.name,
                type=skill.type,
                source=inventory_source,
                concept_count=len(concept_texts),
                concepts=concept_texts,
                linked_task_ids=linked_task_ids,
                lesson_ids=material_ids,
                reachability=reachability,
                provider_sets=providers,
            )
        )

    skills_by_key = {skill.key: skill for skill in first_context.target_inventory.skills}
    concept_sets: list[ConceptSetViewNode] = []
    provider_graph = ProviderGraph(first_context.target_inventory)
    for concept_set in first_context.target_inventory.concept_sets:
        provider = inspect_provider(first_context.target_inventory, concept_set.key, graph=provider_graph)
        concept_refs = [f"concept:{concept_key}" for concept_key in concept_set.concepts]
        member_levels: set[str] = set()
        linked_task_ids: list[str] = []
        material_ids: list[str] = []
        for ref in concept_refs:
            member_levels.update(levels_by_concept_ref.get(ref, set()))
            linked_task_ids.extend(linked_by_concept_ref.get(ref, []))
            material_ids.extend(materials_by_concept_ref.get(ref, []))
        skill = skills_by_key.get(concept_set.skill or "")
        if skill is not None:
            member_levels.update(levels_by_skill.get(skill.name, set()))
            linked_task_ids.extend(linked_by_skill.get(skill.name, []))
            material_ids.extend(materials_by_skill.get(skill.name, []))
        concept_set_levels = [concept_set.level] if concept_set.level else ordered_levels(member_levels)
        concept_set_node = ConceptSetViewNode(
            id=_concept_set_node_id(concept_set.key),
            key=concept_set.key,
            provider=provider,
            definition_level=concept_set.level,
            name=concept_set.name,
            description=concept_set.description or "",
            support_only=concept_set.support_only,
            level=concept_set_levels[0] if concept_set_levels else "",
            levels=concept_set_levels,
            concept_refs=concept_refs,
            depends_on=[_concept_set_node_id(key) for key in concept_set.prerequisites],
            skill_name=skill.name if skill is not None else "",
            skill_type=skill.type if skill is not None else "",
            linked_task_ids=list(dict.fromkeys(linked_task_ids)),
            lesson_ids=list(dict.fromkeys(material_ids)),
            source=f"{concept_set.level}/concepts.yaml" if concept_set.level else inventory_source,
        )
        concept_sets.append(concept_set_node)
        if provider:
            for selection in provider.selections:
                edges.append(CourseViewEdge(source=concept_set_node.id,
                    target=_concept_set_node_id(provider_graph.group_key(selection.name, concept_set.level)), kind="selects"))
            for option in provider.options:
                if option.ref.startswith("concept:"):
                    edges.append(CourseViewEdge(source=concept_set_node.id, target=_concept_node_id(option.ref), kind="provides"))
        for ref in concept_refs:
            edges.append(CourseViewEdge(source=concept_set_node.id, target=_concept_node_id(ref), kind="contains"))
        if skill is not None:
            edges.append(CourseViewEdge(source=concept_set_node.id, target=_skill_node_id(skill.name), kind="defines"))
        for dependency_id in concept_set_node.depends_on:
            edges.append(CourseViewEdge(source=concept_set_node.id, target=dependency_id, kind="depends-on"))

    levels = [
        LevelViewNode(
            id=level_name,
            path=row["path"],
            criteria=row["criteria"],
            task_count=row["task_count"],
            lesson_count=row["material_count"],
            concept_set_count=sum(level_name in concept_set.levels for concept_set in concept_sets),
            skill_count=sum(level_name in skill.levels for skill in skills),
            concept_count=sum(level_name in concept.levels for concept in concepts),
            issue_count=issue_counts_by_level.get(level_name, 0),
            stale_issue_count=stale_issue_counts_by_level.get(level_name, 0),
            unreachable_skill_count=sum(level_name in skill.levels and skill.reachability == "unreachable" for skill in skills),
            vocab_packs=row["vocab_packs"],
        )
        for level_name, row in level_rows.items()
    ]

    progress = course_progress(course, verify_introductions=include_evidence)
    progress_by_level = {row.level: row for row in progress.levels}
    for row in levels:
        row.progress = progress_by_level.get(row.id)
    _enrich_concepts_and_findings(concepts, issues, tasks, materials, progress, edges)

    stats = CourseViewStats(
        concept_counts=progress.counts,
        level_count=len(levels),
        task_count=len(tasks),
        lesson_count=len(materials),
        concept_set_count=len(concept_sets),
        skill_count=len(skills),
        concept_count=len(concepts),
        issue_count=len(issues),
        stale_issue_count=sum(1 for issue in issues if issue.stale),
        unreachable_skill_count=sum(1 for skill in skills if skill.reachability == "unreachable"),
    )
    return CourseViewSnapshot(
        progress=progress,
        validation_pending=not include_validation,
        linguistic_coverage=coverage,
        course=CourseViewMeta(
            framework=first_context.framework,
            language=first_context.language,
            source_path=_repo_relative(source_path),
            course_path=_repo_relative(course.course_dir),
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            stats=stats,
        ),
        levels=levels,
        tasks=tasks,
        lessons=materials,
        concept_sets=concept_sets,
        skills=skills,
        concepts=concepts,
        issues=issues,
        edges=edges,
    )


@build_session
def validate_snapshot(snapshot: CourseViewSnapshot, path: Path | str) -> CourseViewSnapshot:
    """Enrich the existing view without rebuilding all material/annotation rows."""
    course = _workspace_from_path(path)
    context = course.level(course.level_names[0]).context()
    issues, coverage = _validation_results(course, context)
    progress = course_progress(course, verify_introductions=True)
    concepts = [item.model_copy(deep=True) for item in snapshot.concepts]
    edges = list(snapshot.edges)
    _enrich_concepts_and_findings(concepts, issues, snapshot.tasks, snapshot.lessons, progress, edges)
    levels = [row.model_copy(update={
        "progress": next((item for item in progress.levels if item.level == row.id), None),
        "issue_count": sum(issue.level == row.id for issue in issues),
        "stale_issue_count": sum(issue.level == row.id and issue.stale for issue in issues),
    }) for row in snapshot.levels]
    stats = snapshot.course.stats.model_copy(update={"concept_counts": progress.counts, "issue_count": len(issues), "stale_issue_count": sum(issue.stale for issue in issues)})
    return snapshot.model_copy(update={"concepts": concepts, "edges": edges, "progress": progress, "validation_pending": False, "issues": issues, "levels": levels,
        "linguistic_coverage": coverage, "course": snapshot.course.model_copy(update={"stats": stats})})


def write_snapshot(snapshot: CourseViewSnapshot, out_dir: Path | str) -> Path:
    output_dir = Path(out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / SNAPSHOT_FILENAME
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as output:
            temporary = Path(output.name)
            output.write(snapshot.model_dump_json(by_alias=True))
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return path


def write_viewer(snapshot: CourseViewSnapshot, out_dir: Path | str) -> Path:
    """Write snapshot plus packaged static viewer assets to ``out_dir``."""
    output_dir = Path(out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_snapshot(snapshot, output_dir)
    return write_assets(output_dir)


def write_assets(out_dir: Path | str) -> Path:
    output_dir = Path(out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = resources.files("openl2.courses.viewer").joinpath("assets")
    for name in ("index.html", "viewer.js", "viewer.css", "explorer.js"):
        source = assets.joinpath(name)
        destination = output_dir / name
        with resources.as_file(source) as source_path:
            shutil.copyfile(source_path, destination)
    return output_dir / "index.html"


def build_viewer(path: Path | str, out_dir: Path | str) -> tuple[CourseViewSnapshot, Path]:
    snapshot = build_snapshot(path)
    index_path = write_viewer(snapshot, out_dir)
    return snapshot, index_path


def snapshot_to_json(snapshot: CourseViewSnapshot) -> str:
    return json.dumps(snapshot.model_dump(mode="json", by_alias=True), indent=2, ensure_ascii=False)


def _enrich_concepts_and_findings(concepts, issues, tasks, lessons, progress, edges):
    labels = {concept.ref: concept.text for concept in concepts}
    tasks_by_id = {(task.level, task.task_id): task for task in tasks}
    for concept in concepts:
        concept.target_levels = [row.level for row in progress.levels if concept.ref in row.scheduled_target_refs]
        concept.introductions = [item for item in progress.introductions if item.concept_ref == concept.ref]
    edges[:] = [edge for edge in edges if edge.kind not in {"introduces", "targets"}]
    for lesson in lessons:
        for ref in lesson.target_load.new_target_refs + lesson.target_load.review_target_refs:
            edges.append(CourseViewEdge(source=lesson.id, target=_concept_node_id(ref), kind="targets", level=lesson.level))
    for introduction in progress.introductions:
        if introduction.status == "verified":
            lesson = next((item for item in lessons if item.level == introduction.level and
                item.task_id == introduction.task_id and item.kind == introduction.lesson_type and
                item.lesson_id == introduction.lesson_key), None)
            if lesson:
                edges.append(CourseViewEdge(source=lesson.id, target=_concept_node_id(introduction.concept_ref), kind="introduces", level=lesson.level))
    for issue in issues:
        details = issue.details
        task = tasks_by_id.get((issue.level, details.get("task_id")))
        matches = [lesson for lesson in lessons if lesson.level == issue.level and lesson.task_id == details.get("task_id") and
            (not details.get("lesson_type") or lesson.kind == details["lesson_type"])]
        exercise = next((exercise for lesson in matches for exercise in lesson.exercises if exercise.id == details.get("exercise_id")), None)
        lesson = next((lesson for lesson in matches if exercise and exercise in lesson.exercises), None)
        issue.finding = describe_finding(issue, concept_labels=labels, task_title=task.outcome if task else "",
            lesson_title=lesson.title if lesson else "", excerpt=exercise.text if exercise else None)
        issue.id = issue.finding.id
