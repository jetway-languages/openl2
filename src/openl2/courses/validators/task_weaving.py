"""Deterministic analysis-backed occurrence census and lexical triage inspector for Spine tasks.

Resolves concept occurrences across task material using saved linguistic facts
(``AnalysisStore``) and ``validate_annotation`` — capturing both explicit
``[...](concept:...)`` brackets and UD dependency pattern matches while tracking
``missing_analysis_count`` so missing UD predictions are never mistaken for
unused concepts.

Separates activity roles and downstream dependencies without emitting automatic
validator warnings or composite 0–100 league-table scores:

1. **Integrative activity roles**: separates ``learner_production_refs``
   (``expect_annotated_text`` on ``perform`` / ``role_play`` learner turns) from
   ``partner_or_input_refs`` (``annotated_text`` on partner turns, ``role_play``
   openings, ``listening`` cues & target-language questions, and ``reading``
   passages & target-language questions).
2. **Skills & Communicative Expressions**: tracks current integrative uptake,
   learner production uptake, right-censored downstream reuse within ``K``
   tasks (explicit ``hits`` and ``eligible`` denominators), and unreused skill
   targets (excluding the final 5 tasks).
3. **Lexical Triage Candidates**: inspects every lexical ``core`` target absent
   from integrative material, recording ``core`` co-occurrence with task skills
   or integrative targets, downstream Spine exercise/integrative counts, sample
   ``core`` sentences, and triage reason.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..analysis_store import AnalysisStore, TextLocation
from ..annotation_validation import validate_annotation
from ..concept_occurrences import ConceptOccurrence
from ..construction_matching import Resolver
from ..construction_providers import ProviderGraph
from ..linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from ..task_material_text import (
    collect_annotations,
    normalize_course_concept_ref,
    parse_annotated_text,
    render_nodes,
)

if TYPE_CHECKING:
    from ..inventory_models import TargetCourseInventory
    from ..task_files import TaskDocument, TaskSource
    from ..workspace import CourseWorkspace


DEFAULT_LOOKAHEAD_WINDOW = 8
UNREUSED_TAIL_EXCLUSION = 5
_INTEGRATIVE_LESSON_TYPES = frozenset({"perform", "role_play", "listening", "reading"})
_SKILL_OR_EXPR_KINDS = frozenset({"skill", "communicative_expression"})


@dataclass(frozen=True)
class LexicalTriageCandidate:
    """Author-triage record for a lexical core target absent from integrative material."""

    concept_ref: str
    label: str
    shares_task_skill_in_core: bool
    shares_integrative_target_in_core: bool
    downstream_exercise_uses: int
    downstream_integrative_uses: int
    sample_core_texts: tuple[str, ...]
    reason: str

    @property
    def is_isolated_in_core(self) -> bool:
        return not self.shares_task_skill_in_core and not self.shares_integrative_target_in_core


@dataclass(frozen=True)
class TaskWeavingMetrics:
    """Role-separated occurrence census and lexical triage diagnostics for one Spine task."""

    level: str
    task_id: str
    outcome: str
    core_target_count: int
    core_lexical_count: int
    core_exercise_count: int
    missing_analysis_count: int
    has_integrative: bool
    integrative_lesson_types: tuple[str, ...]
    learner_production_refs: tuple[str, ...]
    partner_or_input_refs: tuple[str, ...]
    integrative_used_targets: tuple[str, ...]
    learner_production_targets: tuple[str, ...]
    partner_only_targets: tuple[str, ...]
    missing_from_integrative: tuple[str, ...]
    # Skills & Communicative Expressions
    skill_targets: tuple[str, ...]
    skill_in_current_integrative: tuple[str, ...]
    skill_in_learner_production: tuple[str, ...]
    skill_downstream_integrative_hits: int
    skill_downstream_exercise_hits: int
    skill_window_eligible: int
    skill_unreused_targets: tuple[str, ...]
    skill_unreused_labels: tuple[str, ...]
    skill_unreused_eligible: int
    skill_first_reuse_gaps: tuple[int, ...]
    # Lexical targets & triage queue
    lexical_targets: tuple[str, ...]
    lexical_in_current_integrative: tuple[str, ...]
    lexical_in_learner_production: tuple[str, ...]
    lexical_triage_candidates: tuple[LexicalTriageCandidate, ...]
    isolated_lexical_candidates: tuple[LexicalTriageCandidate, ...]

    @property
    def skill_current_integrative_rate(self) -> float | None:
        if not self.has_integrative or not self.skill_targets:
            return None
        return len(self.skill_in_current_integrative) / len(self.skill_targets)

    @property
    def skill_learner_production_rate(self) -> float | None:
        if not self.has_integrative or not self.skill_targets:
            return None
        return len(self.skill_in_learner_production) / len(self.skill_targets)

    @property
    def skill_downstream_integrative_rate(self) -> float | None:
        if not self.skill_window_eligible:
            return None
        return self.skill_downstream_integrative_hits / self.skill_window_eligible

    @property
    def skill_downstream_exercise_rate(self) -> float | None:
        if not self.skill_window_eligible:
            return None
        return self.skill_downstream_exercise_hits / self.skill_window_eligible


@dataclass(frozen=True)
class LevelWeavingSummary:
    """Role-separated occurrence census and triage summary for one course level."""

    level: str
    task_count: int
    core_target_count: int
    missing_analysis_count: int
    tasks_with_missing_analysis: int
    # Skills & Communicative Expressions
    skill_target_count: int
    skill_integrative_eligible: int
    skill_in_current_integrative_count: int
    skill_in_learner_production_count: int
    skill_downstream_integrative_hits: int
    skill_downstream_exercise_hits: int
    skill_window_eligible: int
    skill_unreused_count: int
    skill_unreused_eligible: int
    skill_median_reuse_gap: float | None
    # Lexical Triage
    lexical_target_count: int
    lexical_in_current_integrative_count: int
    lexical_in_learner_production_count: int
    lexical_triage_candidate_count: int
    isolated_lexical_candidate_count: int
    tasks_with_isolated_lexical: int
    tasks: tuple[TaskWeavingMetrics, ...]

    @property
    def skill_current_integrative_rate(self) -> float | None:
        if not self.skill_integrative_eligible:
            return None
        return self.skill_in_current_integrative_count / self.skill_integrative_eligible

    @property
    def skill_learner_production_rate(self) -> float | None:
        if not self.skill_integrative_eligible:
            return None
        return self.skill_in_learner_production_count / self.skill_integrative_eligible

    @property
    def skill_downstream_integrative_rate(self) -> float | None:
        if not self.skill_window_eligible:
            return None
        return self.skill_downstream_integrative_hits / self.skill_window_eligible

    @property
    def skill_downstream_exercise_rate(self) -> float | None:
        if not self.skill_window_eligible:
            return None
        return self.skill_downstream_exercise_hits / self.skill_window_eligible

    @property
    def skill_unreused_rate(self) -> float | None:
        if not self.skill_unreused_eligible:
            return None
        return self.skill_unreused_count / self.skill_unreused_eligible

    @property
    def lexical_triage_candidates(self) -> tuple[LexicalTriageCandidate, ...]:
        return tuple(c for t in self.tasks for c in t.lexical_triage_candidates)

    @property
    def isolated_lexical_candidates(self) -> tuple[LexicalTriageCandidate, ...]:
        return tuple(c for t in self.tasks for c in t.isolated_lexical_candidates)


@dataclass(frozen=True)
class CourseWeavingReport:
    """Role-separated occurrence census and lexical triage report across a course track."""

    course_path: str
    lookahead_window: int
    levels: tuple[LevelWeavingSummary, ...]

    @property
    def all_tasks(self) -> list[TaskWeavingMetrics]:
        return [task for level in self.levels for task in level.tasks]

    @property
    def core_target_count(self) -> int:
        return sum(t.core_target_count for t in self.all_tasks)

    @property
    def missing_analysis_count(self) -> int:
        return sum(t.missing_analysis_count for t in self.all_tasks)

    @property
    def tasks_with_missing_analysis(self) -> int:
        return sum(1 for t in self.all_tasks if t.missing_analysis_count > 0)

    @property
    def skill_target_count(self) -> int:
        return sum(len(t.skill_targets) for t in self.all_tasks)

    @property
    def skill_integrative_eligible(self) -> int:
        return sum(len(t.skill_targets) for t in self.all_tasks if t.has_integrative)

    @property
    def skill_in_current_integrative_count(self) -> int:
        return sum(len(t.skill_in_current_integrative) for t in self.all_tasks if t.has_integrative)

    @property
    def skill_in_learner_production_count(self) -> int:
        return sum(len(t.skill_in_learner_production) for t in self.all_tasks if t.has_integrative)

    @property
    def skill_current_integrative_rate(self) -> float | None:
        den = self.skill_integrative_eligible
        return (self.skill_in_current_integrative_count / den) if den else None

    @property
    def skill_learner_production_rate(self) -> float | None:
        den = self.skill_integrative_eligible
        return (self.skill_in_learner_production_count / den) if den else None

    @property
    def skill_downstream_integrative_hits(self) -> int:
        return sum(t.skill_downstream_integrative_hits for t in self.all_tasks)

    @property
    def skill_downstream_exercise_hits(self) -> int:
        return sum(t.skill_downstream_exercise_hits for t in self.all_tasks)

    @property
    def skill_window_eligible(self) -> int:
        return sum(t.skill_window_eligible for t in self.all_tasks)

    @property
    def skill_downstream_integrative_rate(self) -> float | None:
        den = self.skill_window_eligible
        return (self.skill_downstream_integrative_hits / den) if den else None

    @property
    def skill_downstream_exercise_rate(self) -> float | None:
        den = self.skill_window_eligible
        return (self.skill_downstream_exercise_hits / den) if den else None

    @property
    def skill_unreused_count(self) -> int:
        return sum(len(t.skill_unreused_targets) for t in self.all_tasks)

    @property
    def skill_unreused_eligible(self) -> int:
        return sum(t.skill_unreused_eligible for t in self.all_tasks)

    @property
    def skill_unreused_rate(self) -> float | None:
        den = self.skill_unreused_eligible
        return (self.skill_unreused_count / den) if den else None

    @property
    def skill_median_reuse_gap(self) -> float | None:
        gaps = [g for t in self.all_tasks for g in t.skill_first_reuse_gaps]
        return float(statistics.median(gaps)) if gaps else None

    @property
    def lexical_target_count(self) -> int:
        return sum(t.core_lexical_count for t in self.all_tasks)

    @property
    def lexical_in_current_integrative_count(self) -> int:
        return sum(len(t.lexical_in_current_integrative) for t in self.all_tasks)

    @property
    def lexical_in_learner_production_count(self) -> int:
        return sum(len(t.lexical_in_learner_production) for t in self.all_tasks)

    @property
    def lexical_triage_candidates(self) -> tuple[LexicalTriageCandidate, ...]:
        return tuple(c for t in self.all_tasks for c in t.lexical_triage_candidates)

    @property
    def isolated_lexical_candidates(self) -> tuple[LexicalTriageCandidate, ...]:
        return tuple(c for t in self.all_tasks for c in t.isolated_lexical_candidates)

    @property
    def lexical_triage_candidate_count(self) -> int:
        return len(self.lexical_triage_candidates)

    @property
    def isolated_lexical_candidate_count(self) -> int:
        return len(self.isolated_lexical_candidates)

    @property
    def tasks_with_isolated_lexical(self) -> int:
        return sum(1 for t in self.all_tasks if t.isolated_lexical_candidates)


def _canonical_ref(ref: str, graph: ProviderGraph | None) -> str:
    if graph is not None:
        try:
            return graph.resolve_ref(ref)
        except ValueError:
            pass
    return normalize_course_concept_ref(ref)


def _bracket_refs(value: str | None, graph: ProviderGraph | None) -> set[str]:
    if not value:
        return set()
    try:
        parsed = parse_annotated_text(value)
    except ValueError:
        return set()
    return {_canonical_ref(item["ref"], graph) for item in collect_annotations(parsed)}


def _concept_kind(ref: str, graph: ProviderGraph | None) -> str | None:
    if graph is None:
        return None
    defn = graph.concepts.get(ref)
    return getattr(defn, "kind", None) if defn is not None else None


def _concept_label(ref: str, graph: ProviderGraph | None) -> str:
    if graph is not None:
        defn = graph.concepts.get(ref)
        if defn is not None and getattr(defn, "text", None):
            return f"{defn.text} ({ref.removeprefix('concept:')})"
    return ref.removeprefix("concept:")


def _coerce_occurrences(raw: Any) -> tuple[ConceptOccurrence, ...]:
    if not raw:
        return ()
    result: list[ConceptOccurrence] = []
    for item in raw:
        if isinstance(item, ConceptOccurrence):
            result.append(item)
        else:
            try:
                result.append(ConceptOccurrence.model_validate(item))
            except ValueError:
                continue
    return tuple(result)


@dataclass
class _LevelResolutionSession:
    """Scoped resolver combining ProviderGraph, Resolver, and AnalysisStore for one level."""

    inventory: TargetCourseInventory | None
    level_name: str
    analysis_store: AnalysisStore | None = None
    graph: ProviderGraph | None = field(init=False)
    base_matcher: Resolver | None = field(init=False)
    matchers: dict[str, Resolver] = field(default_factory=dict, init=False)
    cache: dict[tuple[str, str, tuple[ConceptOccurrence, ...]], frozenset[str]] = field(
        default_factory=dict, init=False
    )

    def __post_init__(self) -> None:
        if self.inventory is not None:
            self.graph = ProviderGraph(self.inventory, self.level_name)
            self.base_matcher = Resolver.from_inventory(
                self.inventory,
                TextAnalyzer(self.inventory.language),
                self.level_name,
                _graph=self.graph,
            )
        else:
            self.graph = None
            self.base_matcher = None

    def _matcher_for(self, key: str, analysis: LinguisticAnalysis | None) -> Resolver | None:
        if self.base_matcher is None or self.inventory is None:
            return None
        if analysis is None:
            return self.base_matcher
        matcher = self.matchers.get(key)
        if matcher is None:
            matcher = self.base_matcher.with_analyzer(
                TextAnalyzer(self.inventory.language, [analysis])
            )
            self.matchers[key] = matcher
        return matcher

    def resolve_annotation_block(
        self,
        annotation: str,
        *,
        explicit_text: str | None = None,
        address: TextLocation | None = None,
        legacy: LinguisticAnalysis | None = None,
        concept_occurrences: tuple[ConceptOccurrence, ...] = (),
    ) -> tuple[set[str], str, bool]:
        """Resolve concept occurrences for one annotated material field.

        Returns ``(canonical_refs, plain_text, missing_analysis)``.
        """
        try:
            rendered_plain = render_nodes(parse_annotated_text(annotation))
        except ValueError:
            fallback_plain = (explicit_text or annotation).strip()
            return set(), fallback_plain, True

        lookup_text = explicit_text if explicit_text is not None else rendered_plain
        valid_legacy = legacy if (legacy is not None and legacy.text == rendered_plain) else None

        analysis: LinguisticAnalysis | None = None
        facts_key = "none"
        if self.analysis_store is not None and self.inventory is not None:
            facts = self.analysis_store.resolve(
                self.inventory.language, lookup_text, address, valid_legacy
            )
            if facts.analysis is not None and facts.analysis.text != rendered_plain:
                facts = self.analysis_store.resolve(
                    self.inventory.language, rendered_plain, address, valid_legacy
                )
            if facts.analysis is not None and facts.analysis.text == rendered_plain:
                analysis = facts.analysis
                facts_key = facts.evidence_fingerprint
        elif valid_legacy is not None:
            analysis = valid_legacy
            facts_key = f"legacy:{id(valid_legacy)}"

        missing_analysis = analysis is None

        if self.inventory is None:
            return _bracket_refs(annotation, self.graph), rendered_plain.strip(), missing_analysis

        occ_key = tuple(occ.model_dump_json() for occ in concept_occurrences)
        cache_key = (annotation, facts_key, occ_key)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return set(cached), rendered_plain.strip(), missing_analysis

        matcher = self._matcher_for(facts_key, analysis)
        try:
            result = validate_annotation(
                self.inventory,
                annotation,
                level=self.level_name,
                analysis=analysis,
                concept_occurrences=concept_occurrences,
                _matcher=matcher,
            )
            refs = {_canonical_ref(ref, self.graph) for ref in result.concept_refs}
            for match in result.dependency_matches:
                refs.add(_canonical_ref(match.concept_ref, self.graph))
        except ValueError:
            refs = _bracket_refs(annotation, self.graph)

        self.cache[cache_key] = frozenset(refs)
        return refs, rendered_plain.strip(), missing_analysis


@dataclass
class _ExtractedTask:
    level: str
    task_id: str
    outcome: str
    graph: ProviderGraph | None
    targets: tuple[str, ...]
    exercise_ref_sets: tuple[set[str], ...]
    exercise_plain_texts: tuple[str, ...]
    all_exercise_refs: set[str]
    integrative_types: tuple[str, ...]
    learner_production_refs: set[str]
    partner_or_input_refs: set[str]
    missing_analysis_count: int

    @property
    def integrative_refs(self) -> set[str]:
        return self.learner_production_refs | self.partner_or_input_refs


def _extract_integrative_lessons(
    level_name: str,
    task_id: str,
    document: TaskDocument,
    *,
    session: _LevelResolutionSession,
) -> tuple[tuple[str, ...], set[str], set[str], int]:
    """Extract role-separated integrative occurrences and missing-analysis count."""
    lesson_types: list[str] = []
    learner_refs: set[str] = set()
    partner_refs: set[str] = set()
    missing_analysis = 0

    for lesson in document.lessons:
        ltype = getattr(lesson, "type", "")
        if ltype not in _INTEGRATIVE_LESSON_TYPES:
            continue
        lesson_types.append(ltype)

        if ltype == "perform":
            turns = getattr(getattr(lesson, "scenario", None), "turns", ()) or ()
            for turn_idx, turn in enumerate(turns):
                occs = _coerce_occurrences(getattr(turn, "concept_occurrences", ()))
                if getattr(turn, "expect_annotated_text", None):
                    addr = TextLocation(
                        level=level_name,
                        task_id=task_id,
                        lesson_type="perform",
                        field="expect_annotated_text",
                        turn_index=turn_idx,
                    )
                    refs, _, missing = session.resolve_annotation_block(
                        turn.expect_annotated_text,
                        explicit_text=getattr(turn, "expect", None),
                        address=addr,
                        concept_occurrences=occs,
                    )
                    learner_refs.update(refs)
                    if missing:
                        missing_analysis += 1
                if getattr(turn, "annotated_text", None):
                    addr = TextLocation(
                        level=level_name,
                        task_id=task_id,
                        lesson_type="perform",
                        field="annotated_text",
                        turn_index=turn_idx,
                    )
                    refs, _, missing = session.resolve_annotation_block(
                        turn.annotated_text,
                        explicit_text=getattr(turn, "text", None),
                        address=addr,
                        concept_occurrences=occs,
                    )
                    partner_refs.update(refs)
                    if missing:
                        missing_analysis += 1

        elif ltype == "role_play":
            rp = getattr(lesson, "role_play", None)
            if rp is not None:
                if getattr(rp, "annotated_text", None):
                    addr = TextLocation(
                        level=level_name,
                        task_id=task_id,
                        lesson_type="role_play",
                        field="annotated_text",
                        block_id="opening_question",
                    )
                    refs, _, missing = session.resolve_annotation_block(
                        rp.annotated_text,
                        explicit_text=getattr(rp, "opening_question", None),
                        address=addr,
                    )
                    partner_refs.update(refs)
                    if missing:
                        missing_analysis += 1
                turns = getattr(getattr(rp, "example_scenario", None), "turns", ()) or ()
                for turn_idx, turn in enumerate(turns):
                    occs = _coerce_occurrences(getattr(turn, "concept_occurrences", ()))
                    block_id = f"example_turn:{turn_idx}"
                    if getattr(turn, "expect_annotated_text", None):
                        addr = TextLocation(
                            level=level_name,
                            task_id=task_id,
                            lesson_type="role_play",
                            field="expect_annotated_text",
                            block_id=block_id,
                        )
                        refs, _, missing = session.resolve_annotation_block(
                            turn.expect_annotated_text,
                            explicit_text=getattr(turn, "expect", None),
                            address=addr,
                            concept_occurrences=occs,
                        )
                        learner_refs.update(refs)
                        if missing:
                            missing_analysis += 1
                    if getattr(turn, "annotated_text", None):
                        addr = TextLocation(
                            level=level_name,
                            task_id=task_id,
                            lesson_type="role_play",
                            field="annotated_text",
                            block_id=block_id,
                        )
                        refs, _, missing = session.resolve_annotation_block(
                            turn.annotated_text,
                            explicit_text=getattr(turn, "text", None),
                            address=addr,
                            concept_occurrences=occs,
                        )
                        partner_refs.update(refs)
                        if missing:
                            missing_analysis += 1

        elif ltype == "listening":
            lesson_name = getattr(lesson, "name", "") or ""
            for cue in getattr(lesson, "cues", ()) or ():
                if getattr(cue, "annotated_text", None):
                    addr = TextLocation(
                        level=level_name,
                        task_id=task_id,
                        lesson_type="listening",
                        lesson_name=lesson_name,
                        field="annotated_text",
                        cue_id=cue.id,
                    )
                    refs, _, missing = session.resolve_annotation_block(
                        cue.annotated_text,
                        explicit_text=getattr(cue, "text", None),
                        address=addr,
                        concept_occurrences=_coerce_occurrences(getattr(cue, "concept_occurrences", ())),
                    )
                    partner_refs.update(refs)
                    if missing:
                        missing_analysis += 1
            for q in getattr(lesson, "comprehension_questions", ()) or ():
                if getattr(q, "question_language", "target") == "target" and getattr(q, "annotated_text", None):
                    refs, _, missing = session.resolve_annotation_block(
                        q.annotated_text,
                        explicit_text=getattr(q, "question", None),
                    )
                    partner_refs.update(refs)
                    if missing:
                        missing_analysis += 1

        elif ltype == "reading":
            lesson_name = getattr(lesson, "name", "") or ""
            annotated_fields_fn = getattr(lesson, "annotated_fields", None)
            fields_list = annotated_fields_fn() if callable(annotated_fields_fn) else []
            for block_id, reading_block in fields_list:
                validation_fn = getattr(reading_block, "validation_annotated_text", None)
                annotation = (
                    validation_fn()
                    if callable(validation_fn)
                    else getattr(reading_block, "annotated_text", None)
                )
                if annotation:
                    addr = TextLocation(
                        level=level_name,
                        task_id=task_id,
                        lesson_type="reading",
                        lesson_name=lesson_name,
                        field="annotated_text",
                        block_id=block_id,
                    )
                    refs, _, missing = session.resolve_annotation_block(
                        annotation,
                        explicit_text=getattr(reading_block, "text", None),
                        address=addr,
                        concept_occurrences=_coerce_occurrences(
                            getattr(reading_block, "concept_occurrences", ())
                        ),
                    )
                    partner_refs.update(refs)
                    if missing:
                        missing_analysis += 1

    return tuple(lesson_types), learner_refs, partner_refs, missing_analysis


def _extract_task(
    level_name: str,
    source: TaskSource | TaskDocument,
    *,
    session: _LevelResolutionSession,
) -> _ExtractedTask | None:
    document = source.document if hasattr(source, "document") else source  # type: ignore[union-attr]
    task_id = source.task_id if hasattr(source, "task_id") else document.task  # type: ignore[union-attr]
    core_lesson = next((lesson for lesson in document.lessons if lesson.type == "core"), None)
    if core_lesson is None:
        return None

    ordered_targets: list[str] = []
    seen_targets: set[str] = set()
    for decl in core_lesson.concepts:
        ref = _canonical_ref(decl.ref, session.graph)
        if ref not in seen_targets:
            seen_targets.add(ref)
            ordered_targets.append(ref)

    ex_ref_sets: list[set[str]] = []
    ex_plain_texts: list[str] = []
    all_ex_refs: set[str] = set()
    missing_analysis = 0

    for ex in core_lesson.exercises:
        ex_refs: set[str] = set()
        plain_text = (getattr(ex, "text", None) or "").strip()
        if getattr(ex, "annotated_text", None):
            ex_id = getattr(ex, "id", None) or ""
            addr = (
                TextLocation(
                    level=level_name,
                    task_id=task_id,
                    lesson_type="core",
                    exercise_id=ex_id,
                    field="annotated_text",
                )
                if ex_id
                else None
            )
            resolved_refs, rendered_plain, missing = session.resolve_annotation_block(
                ex.annotated_text,
                explicit_text=getattr(ex, "text", None),
                address=addr,
                legacy=getattr(ex, "analysis", None),
                concept_occurrences=_coerce_occurrences(getattr(ex, "concept_occurrences", ())),
            )
            ex_refs.update(resolved_refs)
            if rendered_plain:
                plain_text = rendered_plain
            if missing:
                missing_analysis += 1

        for pres_ref in getattr(ex, "presentation_concepts", ()) or ():
            ex_refs.add(_canonical_ref(pres_ref, session.graph))

        ex_ref_sets.append(ex_refs)
        ex_plain_texts.append(plain_text)
        all_ex_refs.update(ex_refs)

    int_types, learner_refs, partner_refs, int_missing = _extract_integrative_lessons(
        level_name, task_id, document, session=session
    )
    missing_analysis += int_missing

    return _ExtractedTask(
        level=level_name,
        task_id=task_id,
        outcome=document.outcome,
        graph=session.graph,
        targets=tuple(ordered_targets),
        exercise_ref_sets=tuple(ex_ref_sets),
        exercise_plain_texts=tuple(ex_plain_texts),
        all_exercise_refs=all_ex_refs,
        integrative_types=int_types,
        learner_production_refs=learner_refs,
        partner_or_input_refs=partner_refs,
        missing_analysis_count=missing_analysis,
    )


def _compute_metrics_for_sequence(
    extracted: list[_ExtractedTask],
    *,
    lookahead_window: int = DEFAULT_LOOKAHEAD_WINDOW,
    unreused_tail: int = UNREUSED_TAIL_EXCLUSION,
) -> list[TaskWeavingMetrics]:
    total_tasks = len(extracted)
    results: list[TaskWeavingMetrics] = []

    for idx, item in enumerate(extracted):
        graph = item.graph
        ordered_targets = item.targets
        has_integrative = bool(item.integrative_types)

        learner_set = item.learner_production_refs
        partner_set = item.partner_or_input_refs
        integrative_all = learner_set | partner_set

        integrative_used = tuple(ref for ref in ordered_targets if ref in integrative_all)
        learner_prod_targets = tuple(ref for ref in ordered_targets if ref in learner_set)
        partner_only_targets = tuple(
            ref for ref in ordered_targets if ref in partner_set and ref not in learner_set
        )
        missing_from_integrative = tuple(ref for ref in ordered_targets if ref not in integrative_all)
        integrative_used_set = set(integrative_used)

        # Role classification
        pure_skill_targets = {ref for ref in ordered_targets if _concept_kind(ref, graph) == "skill"}
        skill_targets = tuple(
            ref for ref in ordered_targets if _concept_kind(ref, graph) in _SKILL_OR_EXPR_KINDS
        )
        lexical_targets = tuple(ref for ref in ordered_targets if _concept_kind(ref, graph) == "lexical")

        skill_in_current_int = tuple(ref for ref in skill_targets if ref in integrative_all)
        skill_in_learner_prod = tuple(ref for ref in skill_targets if ref in learner_set)

        remaining = total_tasks - 1 - idx
        skill_window_eligible = len(skill_targets) if remaining >= lookahead_window else 0
        skill_unreused_eligible = len(skill_targets) if remaining >= unreused_tail else 0

        skill_d_int_hits = 0
        skill_d_ex_hits = 0
        skill_unreused: list[str] = []
        skill_gaps: list[int] = []

        for ref in skill_targets:
            d_int: int | None = None
            d_ex: int | None = None
            for later_idx in range(idx + 1, total_tasks):
                later = extracted[later_idx]
                if d_int is None and ref in later.integrative_refs:
                    d_int = later_idx - idx
                if d_ex is None and ref in later.all_exercise_refs:
                    d_ex = later_idx - idx
                if d_int is not None and d_ex is not None:
                    break
            earliest = min((d for d in (d_int, d_ex) if d is not None), default=None)
            if earliest is not None:
                skill_gaps.append(earliest)
            if skill_window_eligible:
                if d_int is not None and d_int <= lookahead_window:
                    skill_d_int_hits += 1
                if d_ex is not None and d_ex <= lookahead_window:
                    skill_d_ex_hits += 1
            if (
                skill_unreused_eligible
                and ref not in integrative_used_set
                and d_int is None
                and d_ex is None
            ):
                skill_unreused.append(ref)

        # Lexical census & triage candidate queue
        lexical_in_current_int = tuple(ref for ref in lexical_targets if ref in integrative_all)
        lexical_in_learner_prod = tuple(ref for ref in lexical_targets if ref in learner_set)

        triage_candidates: list[LexicalTriageCandidate] = []
        for ref in lexical_targets:
            if ref in integrative_used_set:
                continue
            matching_exercises = [
                (ex_refs, ex_text)
                for ex_refs, ex_text in zip(item.exercise_ref_sets, item.exercise_plain_texts, strict=True)
                if ref in ex_refs
            ]
            shares_task_skill = any(
                bool((ex_refs - {ref}) & pure_skill_targets) for ex_refs, _ in matching_exercises
            )
            shares_integrative_target = any(
                bool((ex_refs - {ref}) & integrative_used_set) for ex_refs, _ in matching_exercises
            )

            downstream_ex_uses = sum(
                1 for later in extracted[idx + 1 :] if ref in later.all_exercise_refs
            )
            downstream_int_uses = sum(
                1 for later in extracted[idx + 1 :] if ref in later.integrative_refs
            )

            sample_texts: list[str] = []
            for _, ex_text in matching_exercises:
                if ex_text and ex_text not in sample_texts:
                    sample_texts.append(ex_text)
                if len(sample_texts) >= 2:
                    break

            reason = (
                "isolated_in_core_and_absent_from_integrative"
                if (not shares_task_skill and not shares_integrative_target)
                else "absent_from_integrative"
            )
            triage_candidates.append(
                LexicalTriageCandidate(
                    concept_ref=ref,
                    label=_concept_label(ref, graph),
                    shares_task_skill_in_core=shares_task_skill,
                    shares_integrative_target_in_core=shares_integrative_target,
                    downstream_exercise_uses=downstream_ex_uses,
                    downstream_integrative_uses=downstream_int_uses,
                    sample_core_texts=tuple(sample_texts),
                    reason=reason,
                )
            )

        isolated_candidates = tuple(
            c
            for c in triage_candidates
            if not c.shares_task_skill_in_core and not c.shares_integrative_target_in_core
        )

        results.append(
            TaskWeavingMetrics(
                level=item.level,
                task_id=item.task_id,
                outcome=item.outcome,
                core_target_count=len(ordered_targets),
                core_lexical_count=len(lexical_targets),
                core_exercise_count=len(item.exercise_ref_sets),
                missing_analysis_count=item.missing_analysis_count,
                has_integrative=has_integrative,
                integrative_lesson_types=item.integrative_types,
                learner_production_refs=tuple(sorted(learner_set)),
                partner_or_input_refs=tuple(sorted(partner_set)),
                integrative_used_targets=integrative_used,
                learner_production_targets=learner_prod_targets,
                partner_only_targets=partner_only_targets,
                missing_from_integrative=missing_from_integrative,
                skill_targets=skill_targets,
                skill_in_current_integrative=skill_in_current_int,
                skill_in_learner_production=skill_in_learner_prod,
                skill_downstream_integrative_hits=skill_d_int_hits,
                skill_downstream_exercise_hits=skill_d_ex_hits,
                skill_window_eligible=skill_window_eligible,
                skill_unreused_targets=tuple(skill_unreused),
                skill_unreused_labels=tuple(_concept_label(ref, graph) for ref in skill_unreused),
                skill_unreused_eligible=skill_unreused_eligible,
                skill_first_reuse_gaps=tuple(skill_gaps),
                lexical_targets=lexical_targets,
                lexical_in_current_integrative=lexical_in_current_int,
                lexical_in_learner_production=lexical_in_learner_prod,
                lexical_triage_candidates=tuple(triage_candidates),
                isolated_lexical_candidates=isolated_candidates,
            )
        )
    return results


def _summarize_level(level_name: str, tasks: list[TaskWeavingMetrics]) -> LevelWeavingSummary:
    skill_gaps = [g for t in tasks for g in t.skill_first_reuse_gaps]
    return LevelWeavingSummary(
        level=level_name,
        task_count=len(tasks),
        core_target_count=sum(t.core_target_count for t in tasks),
        missing_analysis_count=sum(t.missing_analysis_count for t in tasks),
        tasks_with_missing_analysis=sum(1 for t in tasks if t.missing_analysis_count > 0),
        skill_target_count=sum(len(t.skill_targets) for t in tasks),
        skill_integrative_eligible=sum(len(t.skill_targets) for t in tasks if t.has_integrative),
        skill_in_current_integrative_count=sum(
            len(t.skill_in_current_integrative) for t in tasks if t.has_integrative
        ),
        skill_in_learner_production_count=sum(
            len(t.skill_in_learner_production) for t in tasks if t.has_integrative
        ),
        skill_downstream_integrative_hits=sum(t.skill_downstream_integrative_hits for t in tasks),
        skill_downstream_exercise_hits=sum(t.skill_downstream_exercise_hits for t in tasks),
        skill_window_eligible=sum(t.skill_window_eligible for t in tasks),
        skill_unreused_count=sum(len(t.skill_unreused_targets) for t in tasks),
        skill_unreused_eligible=sum(t.skill_unreused_eligible for t in tasks),
        skill_median_reuse_gap=float(statistics.median(skill_gaps)) if skill_gaps else None,
        lexical_target_count=sum(t.core_lexical_count for t in tasks),
        lexical_in_current_integrative_count=sum(
            len(t.lexical_in_current_integrative) for t in tasks
        ),
        lexical_in_learner_production_count=sum(
            len(t.lexical_in_learner_production) for t in tasks
        ),
        lexical_triage_candidate_count=sum(len(t.lexical_triage_candidates) for t in tasks),
        isolated_lexical_candidate_count=sum(len(t.isolated_lexical_candidates) for t in tasks),
        tasks_with_isolated_lexical=sum(1 for t in tasks if t.isolated_lexical_candidates),
        tasks=tuple(tasks),
    )


def analyze_task_weaving(
    level_name: str,
    source: TaskSource | TaskDocument,
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    downstream_sources: Iterable[TaskSource | TaskDocument] = (),
    lookahead_window: int = DEFAULT_LOOKAHEAD_WINDOW,
) -> TaskWeavingMetrics | None:
    """Inspect occurrence census and lexical triage diagnostics for a single Spine task."""
    session = _LevelResolutionSession(inventory, level_name, analysis_store)
    head = _extract_task(level_name, source, session=session)
    if head is None:
        return None
    tail = [
        item
        for later in downstream_sources
        if (item := _extract_task(level_name, later, session=session)) is not None
    ]
    metrics = _compute_metrics_for_sequence([head, *tail], lookahead_window=lookahead_window)
    return metrics[0]


def level_weaving_summary(
    level_name: str,
    sources: Iterable[TaskSource],
    *,
    inventory: TargetCourseInventory | None = None,
    analysis_store: AnalysisStore | None = None,
    lookahead_window: int = DEFAULT_LOOKAHEAD_WINDOW,
) -> LevelWeavingSummary:
    """Compute role-separated occurrence census and triage metrics for one course level."""
    session = _LevelResolutionSession(inventory, level_name, analysis_store)
    extracted = [
        item
        for source in sources
        if (item := _extract_task(level_name, source, session=session)) is not None
    ]
    metrics = _compute_metrics_for_sequence(extracted, lookahead_window=lookahead_window)
    return _summarize_level(level_name, metrics)


def course_weaving_report(
    course: CourseWorkspace,
    *,
    lookahead_window: int = DEFAULT_LOOKAHEAD_WINDOW,
    analysis_store: AnalysisStore | None = None,
) -> CourseWeavingReport:
    """Build a multi-level occurrence census and lexical triage report across a course."""
    store = analysis_store if analysis_store is not None else AnalysisStore(course.course_dir)
    extracted_all: list[_ExtractedTask] = []
    level_order: list[str] = []
    for level_name, view in course.levels.items():
        context = view.context()
        try:
            sources = view.repository().load_level_tasks(required=False).tasks
        except (FileNotFoundError, ValueError):
            continue
        level_order.append(level_name)
        session = _LevelResolutionSession(context.target_inventory, level_name, store)
        for source in sources:
            item = _extract_task(level_name, source, session=session)
            if item is not None:
                extracted_all.append(item)

    all_metrics = _compute_metrics_for_sequence(extracted_all, lookahead_window=lookahead_window)
    by_level: dict[str, list[TaskWeavingMetrics]] = {lvl: [] for lvl in level_order}
    for m in all_metrics:
        by_level.setdefault(m.level, []).append(m)

    summaries = tuple(_summarize_level(lvl, by_level[lvl]) for lvl in level_order)
    return CourseWeavingReport(
        course_path=str(course.course_dir),
        lookahead_window=lookahead_window,
        levels=summaries,
    )
