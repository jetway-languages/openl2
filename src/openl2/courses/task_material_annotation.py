from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from .annotation_validation import propose_annotations
from .context import LevelContext
from .inventory_models import CourseConceptReferenceResolver
from .linguistic_analysis import LinguisticAnalysis
from .repository import LevelRepository
from .task_material_text import ConceptCatalog, build_context_concept_catalog, parse_annotated_text
from .task_state import compute_level_state

_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def annotate_missing_task_material_fields(
    context: LevelContext,
    task_payload: dict[str, Any],
    *,
    service: object | None = None,
    model: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fill missing annotation fields with unambiguous exact Concept matches.

    This helper is deliberately deterministic: it does not select or invoke a
    model. It prefers Concepts targeted by the current exercise or lesson,
    then Concepts already available before the task. Ambiguous homographs and
    productive patterns that cannot be matched literally remain client work.
    ``service`` and ``model`` remain accepted for internal call-site
    compatibility but are intentionally ignored.
    """

    del service, model
    updated = deepcopy(task_payload)
    resolver = CourseConceptReferenceResolver(context.target_inventory)
    catalog = build_context_concept_catalog(context)
    fallback_refs = _allowed_annotation_refs(context, updated, resolver)
    targets = list(_iter_missing_annotation_targets(updated, resolver))
    report: dict[str, Any] = {
        "enabled": True,
        "mode": "template_candidates",
        "filled_count": 0,
        "skipped_count": 0,
        "error_count": 0,
        "filled": [],
        "skipped": [],
        "errors": [],
    }
    for target in targets:
        text = str(target.container.get(target.text_key) or "")
        supplied = target.container.get("analysis")
        analysis = LinguisticAnalysis.model_validate(supplied) if supplied else None
        proposals = propose_annotations(context.target_inventory, text, level=context.level, validation_closure=context.validation_closure, analysis=analysis)
        valid_candidate = next((candidate for candidate in proposals.candidates if not candidate.issues), None)
        if proposals.state == "unique" and valid_candidate is not None:
            annotated = valid_candidate.annotated_text
            target.container[target.annotated_key] = annotated
            report["filled"].append({"path": target.path, "text_preview": _preview(text), "annotated_text": annotated})
        else:
            report["skipped"].append(
                {"path": target.path, "reason": proposals.state, "submit_field": target.annotated_key, "text_preview": _preview(text)}
            )

    report["filled_count"] = len(report["filled"])
    report["skipped_count"] = len(report["skipped"])
    report["error_count"] = len(report["errors"])
    return updated, report


class _AnnotationTarget:
    def __init__(
        self,
        container: dict[str, Any],
        text_key: str,
        annotated_key: str,
        path: str,
        preferred_refs: frozenset[str],
    ) -> None:
        self.container = container
        self.text_key = text_key
        self.annotated_key = annotated_key
        self.path = path
        self.preferred_refs = preferred_refs


def _iter_missing_annotation_targets(
    task_payload: dict[str, Any],
    resolver: CourseConceptReferenceResolver,
) -> list[_AnnotationTarget]:
    targets: list[_AnnotationTarget] = []
    for lesson_index, lesson in enumerate(_as_list(task_payload.get("lessons")), start=1):
        if not isinstance(lesson, dict):
            continue
        lesson_base = f"lessons[{lesson_index}]"
        lesson_refs = _resolve_refs(_as_list(lesson.get("concepts")), resolver)
        for cue_index, cue in enumerate(_as_list(lesson.get("cues")), start=1):
            if isinstance(cue, dict):
                _add_missing_target(targets, cue, "text", "annotated_text", f"{lesson_base}.cues[{cue_index}].text", lesson_refs)
        for exercise_index, exercise in enumerate(_as_list(lesson.get("exercises")), start=1):
            if not isinstance(exercise, dict):
                continue
            exercise_base = f"{lesson_base}.exercises[{exercise_index}]"
            presentation_refs = _resolve_refs(_as_list(exercise.get("presentation_concepts")), resolver)
            preferred_refs = presentation_refs or lesson_refs
            _add_missing_target(
                targets,
                exercise,
                "text",
                "annotated_text",
                f"{exercise_base}.text",
                preferred_refs,
            )
            for turn_index, turn in enumerate(_as_list(exercise.get("turns")), start=1):
                if not isinstance(turn, dict):
                    continue
                base = f"{exercise_base}.turns[{turn_index}]"
                _add_missing_target(targets, turn, "text", "annotated_text", f"{base}.text", lesson_refs)
                _add_missing_target(
                    targets,
                    turn,
                    "expect",
                    "expect_annotated_text",
                    f"{base}.expect",
                    lesson_refs,
                )
        scenario = lesson.get("scenario")
        if not isinstance(scenario, dict):
            continue
        for turn_index, turn in enumerate(_as_list(scenario.get("turns")), start=1):
            if not isinstance(turn, dict):
                continue
            base = f"{lesson_base}.scenario.turns[{turn_index}]"
            _add_missing_target(targets, turn, "text", "annotated_text", f"{base}.text", lesson_refs)
            _add_missing_target(
                targets,
                turn,
                "expect",
                "expect_annotated_text",
                f"{base}.expect",
                lesson_refs,
            )
    return targets


def _add_missing_target(
    targets: list[_AnnotationTarget],
    container: dict[str, Any],
    text_key: str,
    annotated_key: str,
    path: str,
    preferred_refs: frozenset[str],
) -> None:
    text = container.get(text_key)
    annotated_text = container.get(annotated_key)
    if isinstance(annotated_text, str) and annotated_text.strip():
        return
    if isinstance(text, str) and text.strip():
        targets.append(_AnnotationTarget(container, text_key, annotated_key, path, preferred_refs))


def _resolve_refs(values: list[Any], resolver: CourseConceptReferenceResolver) -> frozenset[str]:
    resolved: set[str] = set()
    for value in values:
        candidate = value.get("ref") if isinstance(value, dict) else value
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        try:
            resolved.add(resolver.resolve(candidate))
        except ValueError:
            continue
    return frozenset(resolved)


def _allowed_annotation_refs(
    context: LevelContext,
    task_payload: dict[str, Any],
    resolver: CourseConceptReferenceResolver,
) -> frozenset[str]:
    allowed: set[str] = set()
    task_id = str(task_payload.get("task") or "").strip()
    if task_id:
        repository = LevelRepository(context.level_dir)
        for source in repository.load_level_tasks(required=False).tasks:
            if source.task_id == task_id:
                allowed.update(compute_level_state(context.level_dir, up_to_task=source.index).introduced_concepts)
                break
    for lesson in _as_list(task_payload.get("lessons")):
        if isinstance(lesson, dict):
            allowed.update(_resolve_refs(_as_list(lesson.get("concepts")), resolver))
    return frozenset(allowed)


def _annotate_exact_matches(
    text: str,
    refs: frozenset[str],
    catalog: ConceptCatalog,
    *,
    language: str = "",
) -> tuple[str, list[str]]:
    refs_by_surface: dict[str, list[str]] = {}
    for ref in sorted(refs):
        entry = catalog.get(ref)
        surface = str((entry or {}).get("concept") or "").strip()
        if not surface or "<" in surface or ">" in surface:
            continue
        refs_by_surface.setdefault(surface, []).append(ref)

    ambiguous_surfaces = sorted(
        surface for surface, matches in refs_by_surface.items() if len(matches) > 1 and _surface_occurrences(text, surface)
    )
    unambiguous = [(surface, matches[0]) for surface, matches in refs_by_surface.items() if len(matches) == 1]
    occupied = [False] * len(text)
    spans: list[tuple[int, int, str]] = []
    for surface, ref in sorted(unambiguous, key=lambda item: (-len(item[0]), item[0], item[1])):
        for start in _surface_occurrences(text, surface):
            end = start + len(surface)
            if any(occupied[start:end]):
                continue
            spans.append((start, end, ref))
            occupied[start:end] = [True] * (end - start)
    if language.startswith("zh"):
        spans = _filter_chinese_token_substrings(text, spans)
    if not spans:
        return text, ambiguous_surfaces

    rendered: list[str] = []
    cursor = 0
    for start, end, ref in sorted(spans):
        rendered.append(text[cursor:start])
        rendered.append(f"[{text[start:end]}]({ref})")
        cursor = end
    rendered.append(text[cursor:])
    return "".join(rendered), ambiguous_surfaces


def _filter_chinese_token_substrings(
    text: str,
    spans: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Reject matches buried inside an unrelated segmented Chinese word."""

    import jieba

    token_ranges = [(start, end) for token, start, end in jieba.tokenize(text) if _CJK_RE.search(token)]
    allowed_boundaries = {boundary for token_range in token_ranges for boundary in token_range}
    for token_start, token_end in token_ranges:
        pieces = sorted((start, end) for start, end, _ref in spans if token_start <= start and end <= token_end)
        cursor = token_start
        for start, end in pieces:
            if start != cursor:
                break
            cursor = end
        if pieces and cursor == token_end:
            allowed_boundaries.update(boundary for piece in pieces for boundary in piece)
    return [
        span
        for span in spans
        if not _CJK_RE.search(text[span[0] : span[1]]) or (span[0] in allowed_boundaries and span[1] in allowed_boundaries)
    ]


def _surface_occurrences(text: str, surface: str) -> list[int]:
    if surface.isascii():
        return [
            match.start()
            for match in re.finditer(re.escape(surface), text, flags=re.IGNORECASE)
            if _has_ascii_word_boundary(text, match.start(), match.end(), surface)
        ]
    starts: list[int] = []
    cursor = 0
    while True:
        start = text.find(surface, cursor)
        if start < 0:
            return starts
        end = start + len(surface)
        if _has_ascii_word_boundary(text, start, end, surface):
            starts.append(start)
        cursor = start + 1


def _has_ascii_word_boundary(text: str, start: int, end: int, surface: str) -> bool:
    if not surface[0].isascii() or not surface[0].isalnum():
        return True
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    if before and before.isascii() and (before.isalnum() or before == "_"):
        return False
    if after and after.isascii() and (after.isalnum() or after == "_"):
        return False
    return True


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _preview(text: str, *, limit: int = 120) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 1].rstrip()}..."
