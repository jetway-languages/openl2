"""Prototype static lesson scheduler.

Given one task, plan the ordered list of exercises a lesson would run to teach
the task's concepts, without any runtime learner state. The goal is to iterate
quickly on the pedagogy of the default progression:

- each concept climbs a production ladder (introduce -> repeat -> recognize ->
  cued production -> free production) instead of a fixed 3-step sequence
- at most a small cohort of concepts is "in the air" at once, so introductions
  interleave with practice of the previous concepts
- re-encounters of a concept are spaced apart and prefer a surface the learner
  has not seen for that concept yet
- scenarios gate on mastery of the concepts they contain and form
  the free-production finale

Interleaving review from other lessons is intentionally out of scope.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from .exercise_preview import snap_segments_to_word_boundaries
from .teaching_plan import IntroductionUnit, resolve_introduction_units
from .exports.models import CompiledLevel, CompiledTask
from .task_files import PresentationExercise, TaskScriptTurn, UtteranceExercise
from .lesson_planning import lesson_annotation_refs
from .task_material_text import (
    AnnotationNode,
    collect_annotations,
    normalize_course_concept_ref,
    parse_annotated_text,
    render_nodes,
)
from .support import progression_translation_support


# ---------------------------------------------------------------------------
# Material model: every authored surface a lesson step can render from.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    ref: str
    start: int
    end: int
    surface: str
    children: tuple["Span", ...] = ()


@dataclass(frozen=True)
class Material:
    key: str
    kind: str  # presentation | introduction | utterance | scenario_turn
    text: str
    spans: tuple[Span, ...]
    refs: tuple[str, ...]
    presented_refs: tuple[str, ...] = ()
    explanation: str = ""
    setting: str = ""
    cue: str = ""
    prompt: str = ""
    response: str = ""
    receptive_refs: tuple[str, ...] = ()  # declared concepts heard in NPC turns

    def spans_for(self, ref: str) -> tuple[Span, ...]:
        return tuple(span for span in _flatten_spans(self.spans) if span.ref == ref)


@dataclass(frozen=True)
class ScenarioTurnScript:
    role: str
    text: str
    prompt: str = ""
    material: Material | None = None
    receptive_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioScript:
    key: str
    title: str
    setting: str
    turns: tuple[ScenarioTurnScript, ...]

    @property
    def refs(self) -> tuple[str, ...]:
        refs: dict[str, None] = {}
        for turn in self.turns:
            if turn.material is not None:
                for ref in turn.material.refs:
                    refs.setdefault(ref)
        return tuple(refs)

    @property
    def receptive_refs(self) -> tuple[str, ...]:
        refs: dict[str, None] = {}
        for turn in self.turns:
            for ref in turn.receptive_refs:
                refs.setdefault(ref)
        return tuple(refs)


def _flatten_spans(spans: tuple[Span, ...]) -> list[Span]:
    flat: list[Span] = []
    for span in spans:
        flat.append(span)
        flat.extend(_flatten_spans(span.children))
    return flat


def _parse_spans(nodes: list[str | AnnotationNode], offset: int = 0) -> tuple[list[Span], int]:
    spans: list[Span] = []
    for node in nodes:
        if isinstance(node, str):
            offset += len(node)
            continue
        children, end = _parse_spans(node.children, offset)
        surface = render_nodes(node.children)
        spans.append(
            Span(
                ref=normalize_course_concept_ref(node.ref),
                start=end - len(surface),
                end=end,
                surface=surface,
                children=tuple(children),
            )
        )
        offset = end
    return spans, offset


def _material_from_annotated(
    key: str,
    kind: str,
    annotated_text: str,
    declared_refs: set[str],
    **extra: str,
) -> Material | None:
    if not annotated_text:
        return None
    nodes = parse_annotated_text(annotated_text)
    text = render_nodes(nodes)
    all_spans, _ = _parse_spans(nodes)
    top_spans = tuple(all_spans)
    refs = tuple(dict.fromkeys(span.ref for span in _flatten_spans(top_spans) if span.ref in declared_refs))
    presented = extra.pop("presented_refs", ())
    return Material(
        key=key,
        kind=kind,
        text=text.strip(),
        spans=top_spans,
        refs=refs,
        presented_refs=tuple(presented),
        **extra,
    )


def _turn_annotated_text(turn: TaskScriptTurn) -> str:
    return turn.expect_annotated_text or turn.annotated_text or ""


def _turn_plain_text(turn: TaskScriptTurn) -> str:
    annotated = _turn_annotated_text(turn)
    if annotated:
        return render_nodes(parse_annotated_text(annotated)).strip()
    return (turn.expect or turn.text or "").strip()


def _is_learner_turn(turn: TaskScriptTurn) -> bool:
    return turn.role.strip().lower() == "learner"


def _turn_receptive_refs(turn: TaskScriptTurn, declared: set[str]) -> tuple[str, ...]:
    annotated = turn.annotated_text or ""
    if not annotated:
        return ()
    nodes = parse_annotated_text(annotated)
    spans, _ = _parse_spans(nodes)
    return tuple(dict.fromkeys(span.ref for span in _flatten_spans(tuple(spans)) if span.ref in declared))


def build_materials(task: CompiledTask) -> tuple[list[Material], list[ScenarioScript]]:
    declared = set(task.concept_refs)
    document = task.task_source.document
    materials: list[Material] = []
    scenarios: list[ScenarioScript] = []

    for index, exercise in enumerate(document.exercises, start=1):
        exercise_id = exercise.id or f"E{index:03d}"
        if isinstance(exercise, PresentationExercise):
            material = _material_from_annotated(
                exercise_id,
                "presentation",
                exercise.annotated_text or "",
                declared,
                explanation=(exercise.explanation or "").strip(),
                presented_refs=tuple(
                    ref for ref in (normalize_course_concept_ref(raw) for raw in exercise.presentation_concepts) if ref in declared
                ),
            )
            if material:
                materials.append(material)
        elif isinstance(exercise, UtteranceExercise):
            material = _material_from_annotated(exercise_id, "utterance", exercise.annotated_text or "", declared)
            if material:
                materials.append(material)

    for index, scenario in enumerate(document.scenarios, start=1):
        scenario_id = scenario.id or f"S{index:03d}"
        turns: list[ScenarioTurnScript] = []
        for turn_index, turn in enumerate(scenario.turns, start=1):
            if _is_learner_turn(turn):
                material = _material_from_annotated(
                    f"{scenario_id}:T{turn_index:03d}",
                    "scenario_turn",
                    _turn_annotated_text(turn),
                    declared,
                )
                turns.append(
                    ScenarioTurnScript(
                        role="learner",
                        text=_turn_plain_text(turn),
                        material=material,
                    )
                )
            else:
                turns.append(
                    ScenarioTurnScript(
                        role=turn.role.strip(),
                        text=_turn_plain_text(turn),
                        receptive_refs=_turn_receptive_refs(turn, declared),
                    )
                )
        scenarios.append(
            ScenarioScript(
                key=scenario_id,
                title=scenario.title.strip(),
                setting=(scenario.setting or "").strip(),
                turns=tuple(turns),
            )
        )

    return materials, scenarios


def _material_from_introduction_unit(unit: IntroductionUnit, declared_refs: set[str]) -> Material:
    key = f"introduction:{unit.source_key}"
    if unit.annotated_text:
        material = _material_from_annotated(
            key,
            "introduction",
            unit.annotated_text,
            declared_refs,
            explanation=unit.explanation,
            setting=unit.setting,
            cue=unit.cue,
            prompt=unit.prompt,
            response=unit.response,
            presented_refs=unit.introduced_refs,
        )
        if material is not None:
            return material

    if len(unit.introduced_refs) != 1:
        raise ValueError(f"Introduction unit {unit.source_key!r} needs annotated text for multiple concepts")
    ref = unit.introduced_refs[0]
    return Material(
        key=key,
        kind="introduction",
        text=unit.text,
        spans=(Span(ref=ref, start=0, end=len(unit.text), surface=unit.text),),
        refs=(ref,),
        presented_refs=(ref,),
        explanation=unit.explanation,
    )


# ---------------------------------------------------------------------------
# Production ladder
# ---------------------------------------------------------------------------


class Stage(int, Enum):
    UNSEEN = 0
    INTRODUCED = 1
    IMITATED = 2
    RECOGNIZED = 3
    RECALLED = 4
    PRODUCED = 5


class Format(str, Enum):
    INTRODUCE = "introduce"
    REPEAT = "repeat"
    CHOOSE = "choose"
    CLOZE = "cloze"
    ASSEMBLE = "assemble"
    CUED_PRODUCE = "produce"
    SCENARIO = "scenario"


class SchedulerStrategy(str, Enum):
    STATIC = "static"
    SPEAK = "speak"
    FADED = "faded"


class Mode(str, Enum):
    """Presentation mode for the whole lesson. Never mixed within a lesson.

    AUDIO: mic-only — repeat after me, audio cloze (say the missing chunk),
    say-from-cue, spoken production. No multiple choice, no tiles.
    TEXT: no mic — build-from-tiles, multiple choice, typed cloze,
    write-from-cue, typed production. No repeat after me.
    """

    AUDIO = "audio"
    TEXT = "text"


# Steps a concept must wait after its previous targeted step, per current stage.
STAGE_GAP = {
    Stage.INTRODUCED: 0,  # repeat right after the introduction
    Stage.IMITATED: 2,
    Stage.RECOGNIZED: 2,
    Stage.RECALLED: 3,
}

ACTIVE_COHORT_MAX = 2  # concepts allowed below RECALLED at the same time
WIDE_CHUNK_RATIO = 0.7  # blank covering this share of the sentence stops being a cloze


@dataclass
class ConceptState:
    ref: str
    stage: Stage = Stage.UNSEEN
    last_target_step: int = -100
    targeted_steps: list[int] = field(default_factory=list)
    secondary_steps: list[int] = field(default_factory=list)
    used_material_keys: set[str] = field(default_factory=set)

    def steps_since_target(self, step_index: int) -> int:
        return step_index - self.last_target_step


@dataclass(frozen=True)
class PlannedStep:
    index: int
    format: Format
    target_refs: tuple[str, ...]
    new_refs: tuple[str, ...]
    secondary_refs: tuple[str, ...]
    material: Material | None
    scenario: ScenarioScript | None
    prompt_lines: tuple[str, ...]
    answer: str
    production_units: int
    production_modeled: bool = False


@dataclass(frozen=True)
class LessonPlan:
    task: CompiledTask
    language: str
    steps: tuple[PlannedStep, ...]
    states: dict[str, ConceptState]
    concept_labels: dict[str, str]
    warnings: tuple[str, ...]
    introduction_units: tuple[IntroductionUnit, ...]
    unresolved_introduction_refs: tuple[str, ...]
    strategy: str = SchedulerStrategy.STATIC.value
    mode: str = Mode.AUDIO.value


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿豈-﫿]")


def production_units(text: str, language: str) -> int:
    if _CJK_RE.search(text):
        return len(_CJK_RE.findall(text))
    return len([token for token in re.split(r"\s+", text.strip()) if token])


def _blank_segments(material: Material, span: Span, declared: set[str]) -> tuple[str, str]:
    """Blank a span in the material text, keeping non-declared child spans (slot
    fillers such as names) visible when separated by word boundaries. Returns (sentence_with_blank, answer)."""
    visible_children = [child for child in span.children if child.ref not in declared]
    visible_children.sort(key=lambda child: child.start)
    raw_segments: list[tuple[int, int]] = []
    cursor = span.start
    def _trim(s: int, e: int) -> tuple[int, int] | None:
        while s < e and material.text[s].isspace():
            s += 1
        while e > s and material.text[e - 1].isspace():
            e -= 1
        return (s, e) if s < e else None

    for child in visible_children:
        if child.start > cursor and (trimmed := _trim(cursor, child.start)):
            raw_segments.append(trimmed)
        cursor = max(cursor, child.end)
    if cursor < span.end and (trimmed := _trim(cursor, span.end)):
        raw_segments.append(trimmed)
    if not raw_segments:
        raw_segments = [trimmed] if (trimmed := _trim(span.start, span.end)) else [(span.start, span.end)]

    snapped = snap_segments_to_word_boundaries(material.text, raw_segments)
    out_parts: list[str] = []
    answer_pieces: list[str] = []
    pos = 0
    for seg_start, seg_end in snapped:
        out_parts.append(material.text[pos:seg_start])
        out_parts.append("____")
        answer_pieces.append(material.text[seg_start:seg_end].strip())
        pos = seg_end
    out_parts.append(material.text[pos:])
    sentence = "".join(out_parts)
    answer = " ".join(piece for piece in answer_pieces if piece)
    return re.sub(r"\s+", " ", sentence).strip(), answer


def _blank_ratio(material: Material, span: Span, declared: set[str], language: str) -> float:
    _, answer = _blank_segments(material, span, declared)
    total = production_units(material.text, language)
    if total == 0:
        return 1.0
    return production_units(answer, language) / total


def _tiles(text: str, language: str) -> list[str]:
    if _CJK_RE.search(text):
        import jieba

        stripped = re.sub(r"[^\w぀-ヿ㐀-鿿豈-﫿]", "", text)
        tokens = [token for token in jieba.cut(stripped) if token.strip()]
    else:
        tokens = [token.strip(".,!?;:¿¡\"'") for token in text.split()]
        tokens = [token for token in tokens if token]
    ordered = sorted(tokens, key=str.lower)
    return ordered


@dataclass(frozen=True)
class MaskUnit:
    start: int
    end: int


def _dominant_target_spans(material: Material, target_refs: tuple[str, ...]) -> list[Span]:
    target_ref_set = set(target_refs)
    candidates = [span for span in _flatten_spans(material.spans) if span.ref in target_ref_set]
    selected: list[Span] = []
    for span in candidates:
        contained_by_target = any(
            other is not span
            and other.ref in target_ref_set
            and other.start <= span.start
            and span.end <= other.end
            and (other.end - other.start) > (span.end - span.start)
            for other in candidates
        )
        if not contained_by_target:
            selected.append(span)
    return sorted(selected, key=lambda span: (span.start, span.end))


def _blankable_ranges(span: Span, target_refs: tuple[str, ...]) -> list[tuple[int, int]]:
    target_ref_set = set(target_refs)
    visible_children = sorted(
        (child for child in span.children if child.ref not in target_ref_set),
        key=lambda child: child.start,
    )
    ranges: list[tuple[int, int]] = []
    cursor = span.start
    for child in visible_children:
        if cursor < child.start:
            ranges.append((cursor, child.start))
        cursor = max(cursor, child.end)
    if cursor < span.end:
        ranges.append((cursor, span.end))
    return ranges


def _mask_units(text: str, start: int, end: int) -> list[MaskUnit]:
    segment = text[start:end]
    if not segment.strip():
        return []
    if _CJK_RE.search(segment) and not re.search(r"\s", segment):
        return [MaskUnit(start, end)]
    units: list[MaskUnit] = []
    for match in re.finditer(r"[^\W_]+(?:['’-][^\W_]+)*", segment, flags=re.UNICODE):
        units.append(MaskUnit(start + match.start(), start + match.end()))
    return units


def _visible_content_outside_units(text: str, units: list[MaskUnit], language: str) -> bool:
    if not units:
        return False
    mask = [False] * len(text)
    for unit in units:
        for index in range(unit.start, unit.end):
            if 0 <= index < len(mask):
                mask[index] = True
    remaining = "".join(char for index, char in enumerate(text) if not mask[index])
    if _CJK_RE.search(remaining):
        return True
    return re.search(r"[^\W_]", remaining, flags=re.UNICODE) is not None


def _masked_sentence(text: str, units: list[MaskUnit]) -> str:
    sentence = text
    for unit in sorted(units, key=lambda item: item.start, reverse=True):
        sentence = sentence[: unit.start] + "____" + sentence[unit.end :]
    return re.sub(r"[ \t]+", " ", sentence).strip()


def _masked_answer(text: str, units: list[MaskUnit]) -> str:
    if not units:
        return ""
    return text[min(unit.start for unit in units) : max(unit.end for unit in units)].strip()


def _fill_internal_mask_gaps(text: str, units: Iterable[MaskUnit]) -> list[MaskUnit]:
    filled = list(units)
    if len(filled) < 2:
        return filled
    start = min(unit.start for unit in filled)
    end = max(unit.end for unit in filled)
    for match in re.finditer(r"[^\W_]+(?:['’-][^\W_]+)*", text[start:end], flags=re.UNICODE):
        candidate = MaskUnit(start + match.start(), start + match.end())
        if not any(unit.start < candidate.end and candidate.start < unit.end for unit in filled):
            filled.append(candidate)
    return sorted(dict.fromkeys(filled), key=lambda unit: (unit.start, unit.end))


def progressive_mask_steps(
    material: Material,
    target_refs: tuple[str, ...],
    language: str,
) -> list[tuple[str, str]]:
    units: list[MaskUnit] = []
    for span in _dominant_target_spans(material, target_refs):
        for start, end in _blankable_ranges(span, target_refs):
            units.extend(_mask_units(material.text, start, end))
    units = sorted(dict.fromkeys(units), key=lambda unit: (unit.start, unit.end))
    if len(units) <= 1:
        return []

    max_masked_units = len(units) if _visible_content_outside_units(material.text, units, language) else len(units) - 1
    steps: list[tuple[str, str]] = []
    for count in range(1, max_masked_units + 1):
        masked_units = _fill_internal_mask_gaps(material.text, units[:count])
        steps.append((_masked_sentence(material.text, masked_units), _masked_answer(material.text, masked_units)))
    return steps


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class LessonScheduler:
    def __init__(self, level: CompiledLevel, task: CompiledTask, mode: Mode = Mode.AUDIO):
        self.level = level
        self.task = task
        self.mode = mode
        self.language = level.language
        self.declared = set(task.concept_refs)
        authored_materials, self.scenarios = build_materials(task)
        self.introduction_resolution = resolve_introduction_units(level, task)
        self.introduction_materials = tuple(
            _material_from_introduction_unit(unit, self.declared) for unit in self.introduction_resolution.units
        )
        self.introduction_material_by_ref = {
            ref: material
            for material, unit in zip(
                self.introduction_materials,
                self.introduction_resolution.units,
                strict=True,
            )
            for ref in unit.introduced_refs
        }
        self.materials = [*authored_materials, *self.introduction_materials]
        self.states = {ref: ConceptState(ref=ref) for ref in task.concept_refs}
        self.concept_labels = {concept.ref: concept.concept for concept in task.concepts}
        self.concept_kinds = {concept.ref: concept.kind for concept in task.concepts}
        self.concept_skill_types = {concept.ref: concept.skill_type for concept in task.concepts}
        self.steps: list[PlannedStep] = []
        self.warnings: list[str] = []
        self.recent_material_keys: list[str] = []
        self.practiced_material_keys: set[str] = set()
        for ref in self.introduction_resolution.unresolved_refs:
            self.warnings.append(f"unmaterializable introduction for: {self._label(ref)}")

    # -- introduction order ------------------------------------------------

    def _introduction_batches(self) -> list[tuple[Material, tuple[str, ...]]]:
        return [
            (material, unit.introduced_refs)
            for material, unit in zip(self.introduction_materials, self.introduction_resolution.units, strict=True)
        ]

    def _introduction_blockers(self, material: Material, refs: tuple[str, ...]) -> tuple[str, ...]:
        new_ref_set = set(refs)
        return tuple(
            ref
            for ref in self._material_frontier_refs(material)
            if ref in self.states and ref not in new_ref_set and self.states[ref].stage == Stage.UNSEEN
        )

    def _pop_next_introduction_batch(
        self,
        pending_batches: list[tuple[Material, tuple[str, ...]]],
    ) -> tuple[Material, tuple[str, ...]] | None:
        if not pending_batches:
            return None
        for index, (material, refs) in enumerate(pending_batches):
            if not self._introduction_blockers(material, refs):
                return pending_batches.pop(index)
        return pending_batches.pop(0)

    def _label(self, ref: str) -> str:
        return self.concept_labels.get(ref, ref)

    # -- candidate practice steps -------------------------------------------

    def _practice_format(self, state: ConceptState) -> Format:
        if self.mode == Mode.AUDIO:
            # Audio has no recognition rung: imitate, then say the missing
            # chunk (cloze skips straight to RECALLED), then say it cold.
            return {
                Stage.INTRODUCED: Format.REPEAT,
                Stage.IMITATED: Format.CLOZE,
                Stage.RECOGNIZED: Format.CLOZE,
                Stage.RECALLED: Format.CUED_PRODUCE,
            }[state.stage]
        return {
            Stage.INTRODUCED: Format.ASSEMBLE,  # build the sentence from tiles
            Stage.IMITATED: Format.CHOOSE,
            Stage.RECOGNIZED: Format.CLOZE,
            Stage.RECALLED: Format.CUED_PRODUCE,
        }[state.stage]


    def _due(self, state: ConceptState) -> bool:
        if state.stage in (Stage.UNSEEN, Stage.PRODUCED):
            return False
        gap = STAGE_GAP[state.stage]
        return state.steps_since_target(len(self.steps)) > gap

    def _material_frontier_refs(self, material: Material) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*material.refs, *material.receptive_refs)))

    def _material_candidates(self, state: ConceptState, format: Format) -> tuple[list[Material], bool]:
        """Returns (usable materials sorted best-first, blocked). Blocked means
        authored material exists but every surface still contains an unseen
        concept — the concept should wait, not skip the stage."""
        authored: list[Material] = []
        for material in self.materials:
            if not material.spans_for(state.ref):
                continue
            authored.append(material)
        if not authored:
            return [], False

        usable = [
            material
            for material in authored
            if not any(
                ref != state.ref and self.states[ref].stage == Stage.UNSEEN
                for ref in self._material_frontier_refs(material)
                if ref in self.states
            )
        ]
        if not usable:
            return [], True

        def sort_key(material: Material):
            reuse_penalty = 1 if material.key in state.used_material_keys else 0
            recent_penalty = 1 if material.key in self.recent_material_keys[-2:] else 0
            # combo bonus: secondary refs that are active concepts too
            combo = sum(1 for ref in material.refs if ref != state.ref and self.states[ref].stage < Stage.PRODUCED)
            presentation_pref = 0 if (format == Format.REPEAT and material.kind == "presentation") else 1
            return (reuse_penalty, recent_penalty, presentation_pref, -combo, material.key)

        return sorted(usable, key=sort_key), False

    # -- step builders -------------------------------------------------------

    def _record_step(
        self,
        format: Format,
        target_refs: tuple[str, ...],
        material: Material | None,
        prompt_lines: tuple[str, ...],
        answer: str,
        units: int,
        *,
        new_refs: tuple[str, ...] = (),
        scenario: ScenarioScript | None = None,
        modeled: bool = False,
        advance_to: Stage | None = None,
    ) -> None:
        step_index = len(self.steps)
        secondary_source: dict[str, None] = {}
        if material is not None:
            for ref in (*material.refs, *material.receptive_refs):
                secondary_source.setdefault(ref)
        if scenario is not None:
            for ref in (*scenario.refs, *scenario.receptive_refs):
                secondary_source.setdefault(ref)
        secondary = tuple(ref for ref in secondary_source if ref not in target_refs and ref in self.states)
        for ref in target_refs:
            state = self.states[ref]
            state.targeted_steps.append(step_index)
            state.last_target_step = step_index
            if material is not None:
                state.used_material_keys.add(material.key)
            if advance_to is not None and state.stage < advance_to:
                state.stage = advance_to
        for ref in secondary:
            self.states[ref].secondary_steps.append(step_index)
        if material is not None:
            self.recent_material_keys.append(material.key)
            if format not in (Format.INTRODUCE, Format.REPEAT):
                self.practiced_material_keys.add(material.key)
        self.steps.append(
            PlannedStep(
                index=step_index + 1,
                format=format,
                target_refs=target_refs,
                new_refs=new_refs,
                secondary_refs=secondary,
                material=material,
                scenario=scenario,
                prompt_lines=prompt_lines,
                answer=answer,
                production_units=units,
                production_modeled=modeled,
            )
        )

    def _introduce(self, material: Material, refs: tuple[str, ...]) -> None:
        lines = [f"“{material.text}”"]
        if material.explanation:
            lines.append(material.explanation)
        self._record_step(
            Format.INTRODUCE,
            refs,
            material,
            tuple(lines),
            answer="",
            units=0,
            new_refs=refs,
            advance_to=Stage.INTRODUCED,
        )

    def _repeat(self, state: ConceptState, material: Material, partner_refs: tuple[str, ...] = ()) -> None:
        """Imitation rung: repeat-after-me in audio mode, build-from-tiles in
        text mode. Both credit every just-introduced concept in the sentence."""
        targets = tuple(dict.fromkeys((state.ref, *partner_refs)))
        if self.mode == Mode.TEXT:
            tiles = _tiles(material.text, self.language)
            if len(tiles) > 1:
                self._record_step(
                    Format.ASSEMBLE,
                    targets,
                    material,
                    ("tiles: " + " | ".join(tiles),),
                    answer=material.text,
                    units=production_units(material.text, self.language),
                    modeled=True,
                    advance_to=Stage.IMITATED,
                )
                return
        if self.mode == Mode.AUDIO:
            prompt = f"Repeat: “{material.text}”"
        else:
            prompt = f"Copy: “{material.text}”"
        self._record_step(
            Format.REPEAT,
            targets,
            material,
            (prompt,),
            answer=material.text,
            units=production_units(material.text, self.language),
            modeled=True,
            advance_to=Stage.IMITATED,
        )

    def _choose(self, state: ConceptState, material: Material) -> None:
        span = material.spans_for(state.ref)[0]
        sentence, answer = _blank_segments(material, span, self.declared)
        distractors = self._distractors(state.ref, answer)
        choices = sorted([answer, *distractors], key=str.lower)
        lines = []
        if material.explanation:
            lines.append(f"({material.explanation})")
        lines.append(f"“{sentence}”")
        lines.append("choices: " + " / ".join(choices))
        self._record_step(
            Format.CHOOSE,
            (state.ref,),
            material,
            tuple(lines),
            answer=answer,
            units=0,
            advance_to=Stage.RECOGNIZED,
        )

    def _cloze_or_assemble(self, state: ConceptState, material: Material, advance_to: Stage) -> None:
        if advance_to == Stage.PRODUCED and self.mode == Mode.AUDIO:
            prompt = material.prompt or material.explanation or "Produce the phrase from its meaning cue."
            self._record_step(
                Format.CUED_PRODUCE,
                (state.ref,),
                material,
                (f"({prompt})",),
                answer=material.text,
                units=production_units(material.text, self.language),
                advance_to=advance_to,
            )
            return
        span = material.spans_for(state.ref)[0]
        ratio = _blank_ratio(material, span, self.declared, self.language)
        if ratio < WIDE_CHUNK_RATIO:
            if advance_to == Stage.PRODUCED:
                # Production step: ratchet from chunk-in-blank to building the
                # whole sentence instead of repeating another cloze.
                tiles = _tiles(material.text, self.language)
                if len(tiles) > 1:
                    self._record_step(
                        Format.ASSEMBLE,
                        (state.ref,),
                        material,
                        ("tiles: " + " | ".join(tiles),),
                        answer=material.text,
                        units=production_units(material.text, self.language),
                        advance_to=advance_to,
                    )
                    return
            sentence, answer = _blank_segments(material, span, self.declared)
            lines = [f"“{sentence}”"]
            self._record_step(
                Format.CLOZE,
                (state.ref,),
                material,
                tuple(lines),
                answer=answer,
                units=production_units(answer, self.language),
                advance_to=advance_to,
            )
            return
        # Wide chunk: the blank would be the whole sentence, so cued production
        # of the full utterance. That already IS free production — a concept
        # graduates here instead of repeating
        # the identical prompt later.
        prompt = material.explanation or material.prompt
        if prompt:
            if advance_to == Stage.RECALLED:
                advance_to = Stage.PRODUCED
            self._record_step(
                Format.CUED_PRODUCE,
                (state.ref,),
                material,
                (f"({prompt})",),
                answer=material.text,
                units=production_units(material.text, self.language),
                advance_to=advance_to,
            )
            return
        if self.mode == Mode.AUDIO:
            self._record_step(
                Format.CUED_PRODUCE,
                (state.ref,),
                material,
                ("(Produce the phrase from its meaning cue.)",),
                answer=material.text,
                units=production_units(material.text, self.language),
                advance_to=advance_to,
            )
            return
        tiles = _tiles(material.text, self.language)
        if len(tiles) > 1:
            self._record_step(
                Format.ASSEMBLE,
                (state.ref,),
                material,
                ("tiles: " + " | ".join(tiles),),
                answer=material.text,
                units=production_units(material.text, self.language),
                advance_to=advance_to,
            )
            return
        self._record_step(
            Format.CLOZE,
            (state.ref,),
            material,
            (f"“{material.text[0]}…”",),
            answer=material.text,
            units=production_units(material.text, self.language),
            advance_to=advance_to,
        )


    def _scenario(self, scenario: ScenarioScript) -> None:
        targets = tuple(ref for ref in scenario.refs if ref in self.states)
        lines = []
        if scenario.setting:
            lines.append(f"[{scenario.setting}]")
        units = 0
        for turn in scenario.turns:
            if turn.role == "learner":
                prompt = f" — {turn.prompt}" if turn.prompt else ""
                lines.append(f"  you{prompt}: “{turn.text}”")
                units += production_units(turn.text, self.language)
            else:
                lines.append(f"  {turn.role}: “{turn.text}”")
        self._record_step(
            Format.SCENARIO,
            targets,
            None,
            tuple(lines),
            answer="",
            units=units,
            scenario=scenario,
            advance_to=Stage.PRODUCED,
        )

    def _distractors(self, target_ref: str, answer: str) -> list[str]:
        seen = {answer.lower()}
        answer_units = production_units(answer, self.language)
        candidates: list[tuple[int, str]] = []
        for ref in self.task.concept_refs:
            if ref == target_ref:
                continue
            if self.states[ref].stage == Stage.UNSEEN:
                continue
            label = self._label(ref)
            if label.lower() in seen or "<" in label:
                continue
            if self.concept_kinds.get(ref) == "skill" or self.concept_skill_types.get(ref) is not None:
                # Only allow a Skill Concept's label as a learner-facing choice when it is an actual
                # surface realization (e.g. 'tu aies'), never an abstract pattern description like 'Einer-und-Zehner'.
                label_cf = label.casefold()
                if not any(
                    span.surface.casefold() == label_cf
                    for material in self.materials
                    for span in material.spans_for(ref)
                ):
                    continue
            seen.add(label.lower())
            candidates.append((abs(production_units(label, self.language) - answer_units), label))
        candidates.sort(key=lambda item: (item[0], item[1].lower()))
        return [label for _, label in candidates[:2]]

    def _try_practice(self, state: ConceptState) -> bool:
        """Emit the next ladder step for a concept. Returns False when every
        surface for it is blocked by a not-yet-introduced concept."""
        if state.stage == Stage.INTRODUCED:
            material = self.introduction_material_by_ref.get(state.ref)
            if material is None:
                return False
            partners = tuple(
                ref
                for ref in material.presented_refs
                if ref != state.ref and ref in self.states and self.states[ref].stage == Stage.INTRODUCED
            )
            self._repeat(state, material, partners)
            return True

        format = self._practice_format(state)
        materials, blocked = self._material_candidates(state, format)
        if blocked or not materials:
            return False
        material = materials[0]
        if format == Format.CHOOSE:
            span = material.spans_for(state.ref)[0]
            _, answer = _blank_segments(material, span, self.declared)
            has_distractors = bool(self._distractors(state.ref, answer))
        else:
            has_distractors = True
        if format == Format.CHOOSE and (material.key in self.practiced_material_keys or not has_distractors):
            # The sentence was already practiced this lesson, or the task has
            # no viable alternatives for a real choice. Skip the recognition
            # rung instead of emitting a one-option multiple-choice exercise.
            state.stage = Stage.RECOGNIZED
            format = Format.CLOZE
            materials, blocked = self._material_candidates(state, format)
            if blocked or not materials:
                return False
            material = materials[0]
        if format == Format.CHOOSE:
            self._choose(state, material)
        elif format == Format.CLOZE:
            self._cloze_or_assemble(state, material, Stage.RECALLED)
        else:
            self._cloze_or_assemble(state, material, Stage.PRODUCED)
        return True

    # -- main loop ------------------------------------------------------------

    def plan(self) -> LessonPlan:
        pending_batches = self._introduction_batches()

        for _ in range(400):  # hard stop for safety
            active = [state for state in self.states.values() if Stage.INTRODUCED <= state.stage < Stage.RECALLED]
            due = [state for state in self.states.values() if self._due(state)]
            due.sort(key=lambda state: (-(state.steps_since_target(len(self.steps)) - STAGE_GAP[state.stage]), state.stage))

            scheduled = False
            for state in due:
                if self._try_practice(state):
                    scheduled = True
                    break
            if scheduled:
                continue

            if pending_batches and len(active) < ACTIVE_COHORT_MAX:
                batch = self._pop_next_introduction_batch(pending_batches)
                if batch is not None:
                    material, refs = batch
                    self._introduce(material, refs)
                    continue


            if pending_batches:
                batch = self._pop_next_introduction_batch(pending_batches)
                if batch is not None:
                    material, refs = batch
                    self._introduce(material, refs)
                    continue

            # Nothing due yet but practice remains: relax the gap and take the
            # nearest-to-due concept instead of stalling.
            waiting = [
                state
                for state in self.states.values()
                if Stage.INTRODUCED <= state.stage < Stage.PRODUCED
            ]
            if waiting:
                waiting.sort(key=lambda state: (state.stage, -state.steps_since_target(len(self.steps))))
                progressed = False
                for state in waiting:
                    if self._try_practice(state):
                        progressed = True
                        break
                if progressed:
                    continue
                self.warnings.append("stuck: remaining concepts are blocked by material that never unlocks")
                break


            break

        for scenario in self.scenarios:
            weak = [ref for ref in scenario.refs if ref in self.states and self.states[ref].stage < Stage.RECALLED]
            weak.extend(ref for ref in scenario.receptive_refs if ref in self.states and self.states[ref].stage == Stage.UNSEEN)
            if weak:
                self.warnings.append("scenario runs with unmastered concepts: " + ", ".join(self._label(ref) for ref in weak))
            self._scenario(scenario)

        if not self.scenarios and self.task.outcome:
            self.warnings.append(f"missing authored scenario for outcome: {self.task.outcome}")

        for state in self.states.values():
            if state.stage < Stage.PRODUCED:
                self.warnings.append(f"{self._label(state.ref)!r} finished at stage {state.stage.name.lower()}")

        return LessonPlan(
            task=self.task,
            language=self.language,
            steps=tuple(self.steps),
            states=self.states,
            concept_labels=self.concept_labels,
            warnings=tuple(self.warnings),
            introduction_units=self.introduction_resolution.units,
            unresolved_introduction_refs=self.introduction_resolution.unresolved_refs,
            strategy=SchedulerStrategy.STATIC.value,
            mode=self.mode.value,
        )


class SpeakLikeLessonScheduler(LessonScheduler):
    """Prototype a production-first schedule inspired by Speak-style lessons.

    The static scheduler tries to fully manage a concept ladder. This variant
    uses the same authored material, but organizes it as progressively less
    scaffolded speech: model, repeat, retrieve a slot/chunk, produce the full
    phrase, then integrate it in the final scenario.
    """

    def _refs_for_material(self, material: Material) -> tuple[str, ...]:
        return tuple(ref for ref in material.refs if ref in self.states)

    def _phrase_practice_materials(self) -> list[Material]:
        seen: set[str] = set()
        materials: list[Material] = []
        for material, _ in self._introduction_batches():
            if material.key in seen:
                continue
            if self._refs_for_material(material):
                materials.append(material)
                seen.add(material.key)
        for material in self.materials:
            if material.key in seen or material.kind not in {"presentation", "utterance"}:
                continue
            if self._refs_for_material(material):
                materials.append(material)
                seen.add(material.key)
        materials.sort(key=lambda material: (production_units(material.text, self.language), material.kind != "presentation", material.key))
        return materials

    def _slot_retrieve(self, state: ConceptState) -> bool:
        materials, blocked = self._material_candidates(state, Format.CLOZE)
        if blocked or not materials:
            return False
        self._cloze_or_assemble(state, materials[0], Stage.RECALLED)
        return True

    def _produce_phrase(self, material: Material, refs: tuple[str, ...], *, advance_to: Stage = Stage.PRODUCED) -> None:
        prompt = material.prompt or material.explanation or "Say it without the model."
        self._record_step(
            Format.CUED_PRODUCE,
            refs,
            material,
            (f"({prompt})",),
            answer=material.text,
            units=production_units(material.text, self.language),
            advance_to=advance_to,
        )

    def _already_full_phrase_produced(self, material: Material) -> bool:
        return any(
            step.material is not None
            and step.material.key == material.key
            and step.format in {Format.ASSEMBLE, Format.CUED_PRODUCE}
            and not step.production_modeled  # text-mode imitation is ASSEMBLE with a model
            for step in self.steps
        )

    def _vanishing_phrase(self, material: Material, refs: tuple[str, ...]) -> None:
        steps = progressive_mask_steps(material, refs, self.language)
        for sentence, answer in steps:
            self._record_step(
                Format.CLOZE,
                refs,
                material,
                (f"“{sentence}”",),
                answer=answer,
                units=production_units(answer, self.language),
                advance_to=Stage.RECALLED,
            )

    def _model_repeat_and_fade_introductions(self) -> set[str]:
        practiced_keys: set[str] = set()
        for material, refs in self._introduction_batches():
            self._introduce(material, refs)
            if refs:
                self._repeat(self.states[refs[0]], material, refs[1:])
                practice_refs = self._refs_for_material(material) or refs
                self._vanishing_phrase(material, practice_refs)
                if not self._already_full_phrase_produced(material):
                    self._produce_phrase(material, practice_refs)
            practiced_keys.add(material.key)
        return practiced_keys

    def _retrieve_all_concepts(self) -> None:
        pending = [self.states[ref] for ref in self.task.concept_refs if self.states[ref].stage < Stage.RECALLED]
        for _ in range(200):
            if not pending:
                return
            pending.sort(
                key=lambda state: (
                    min(
                        (
                            production_units(material.text, self.language)
                            for material in self.materials
                            if state.ref in material.refs
                        ),
                        default=999,
                    ),
                    state.stage,
                    state.ref,
                )
            )
            state = pending.pop(0)
            if state.stage >= Stage.RECALLED:
                continue
            if self._slot_retrieve(state):
                if state.stage < Stage.RECALLED:
                    pending.append(state)
                continue
            self.warnings.append(f"could not retrieve '{self._label(state.ref)}' before phrase practice")

    def _produce_phrase_ladder(self) -> None:
        for material in self._phrase_practice_materials():
            refs = self._refs_for_material(material)
            if not refs:
                continue
            for ref in refs:
                if self.states[ref].stage < Stage.RECALLED:
                    self._slot_retrieve(self.states[ref])
            if any(self.states[ref].stage < Stage.PRODUCED for ref in refs) and not self._already_full_phrase_produced(material):
                self._produce_phrase(material, refs)

    def _fade_extra_phrases(self, practiced_keys: set[str]) -> None:
        for material in self._phrase_practice_materials():
            if material.key in practiced_keys:
                continue
            refs = self._refs_for_material(material)
            if not refs or all(self.states[ref].stage >= Stage.PRODUCED for ref in refs):
                continue
            self._vanishing_phrase(material, refs)
            if not self._already_full_phrase_produced(material):
                self._produce_phrase(material, refs)
            practiced_keys.add(material.key)


    def plan(self) -> LessonPlan:
        practiced_keys = self._model_repeat_and_fade_introductions()
        self._fade_extra_phrases(practiced_keys)
        self._retrieve_all_concepts()

        for scenario in self.scenarios:
            weak = [ref for ref in scenario.refs if ref in self.states and self.states[ref].stage < Stage.RECALLED]
            if weak:
                self.warnings.append("scenario runs with unmastered concepts: " + ", ".join(self._label(ref) for ref in weak))
            self._scenario(scenario)

        if not self.scenarios and self.task.outcome:
            self.warnings.append(f"missing authored scenario for outcome: {self.task.outcome}")

        for state in self.states.values():
            if state.stage < Stage.PRODUCED:
                self.warnings.append(f"{self._label(state.ref)!r} finished at stage {state.stage.name.lower()}")

        return LessonPlan(
            task=self.task,
            language=self.language,
            steps=tuple(self.steps),
            states=self.states,
            concept_labels=self.concept_labels,
            warnings=tuple(self.warnings),
            introduction_units=self.introduction_resolution.units,
            unresolved_introduction_refs=self.introduction_resolution.unresolved_refs,
            strategy=SchedulerStrategy.SPEAK.value,
            mode=self.mode.value,
        )


@dataclass(frozen=True)
class FadeLevel:
    sentence: str
    answer: str
    masked: tuple[MaskUnit, ...]


def suffix_fade_levels(material: Material, target_refs: tuple[str, ...], language: str) -> list[FadeLevel]:
    """Vanishing-phrase levels masked end-first (backchaining), so each answer
    must be retrieved rather than recited as a prefix of the sentence."""
    units: list[MaskUnit] = []
    for span in _dominant_target_spans(material, target_refs):
        for start, end in _blankable_ranges(span, target_refs):
            units.extend(_mask_units(material.text, start, end))
    units = sorted(dict.fromkeys(units), key=lambda unit: (unit.start, unit.end))
    if len(units) <= 1:
        return []
    max_masked = len(units) if _visible_content_outside_units(material.text, units, language) else len(units) - 1
    levels: list[FadeLevel] = []
    for count in range(1, max_masked + 1):
        masked = tuple(_fill_internal_mask_gaps(material.text, units[-count:]))
        levels.append(
            FadeLevel(
                sentence=_masked_sentence(material.text, list(masked)),
                answer=_masked_answer(material.text, list(masked)),
                masked=masked,
            )
        )
    return levels


class FadedLessonScheduler(LessonScheduler):
    """Merged strategy: the speak-like vanishing phrase provides the rungs,
    the static cohort scheduler decides when each rung fires.

    Each introduction phrase gets a suffix-first fade plan. A concept's
    post-imitation practice steps consume that phrase's fade levels one at a
    time, spaced and interleaved by the normal due/gap machinery, ending in
    the same production gating as the static strategy.
    """

    def __init__(
        self,
        level: CompiledLevel,
        task: CompiledTask,
        mode: Mode = Mode.AUDIO,
        strategy: SchedulerStrategy = SchedulerStrategy.FADED,
    ):
        super().__init__(level, task, mode)
        self.strategy = strategy
        self.fade_levels: dict[str, list[FadeLevel]] = {}
        self.fade_index: dict[str, int] = {}
        self.fade_material: dict[str, Material] = {}
        self.fade_key_by_ref: dict[str, str] = {}
        for material, refs in self._introduction_batches():
            phrase_refs = tuple(ref for ref in material.refs if ref in self.states) or refs
            levels = suffix_fade_levels(material, phrase_refs, self.language)
            if not levels:
                continue
            self.fade_levels[material.key] = levels
            self.fade_index[material.key] = 0
            self.fade_material[material.key] = material
            for ref in refs:
                self.fade_key_by_ref.setdefault(ref, material.key)

    def _fade_targets(self, material: Material, level: FadeLevel) -> tuple[str, ...]:
        targets: list[str] = []
        for ref in material.refs:
            if ref not in self.states:
                continue
            for span in material.spans_for(ref):
                if any(unit.start < span.end and span.start < unit.end for unit in level.masked):
                    targets.append(ref)
                    break
        return tuple(dict.fromkeys(targets))

    def _emit_fade_level(self, key: str) -> bool:
        levels = self.fade_levels.get(key, [])
        index = self.fade_index.get(key, 0)
        if index >= len(levels):
            return False
        level = levels[index]
        material = self.fade_material[key]
        self.fade_index[key] = index + 1
        targets = self._fade_targets(material, level) or tuple(ref for ref in material.refs if ref in self.states)
        self._record_step(
            Format.CLOZE,
            targets,
            material,
            (f"“{level.sentence}”",),
            answer=level.answer,
            units=production_units(level.answer, self.language),
        )
        # Each fade retrieval advances only the refs it actually masked,
        # one stage at a time, capped at RECALLED (production graduates them).
        for ref in targets:
            state = self.states[ref]
            if state.stage < Stage.RECALLED:
                state.stage = Stage(state.stage + 1)
        return True

    def _try_practice(self, state: ConceptState) -> bool:
        key = self.fade_key_by_ref.get(state.ref)
        if key is not None and state.stage in (Stage.IMITATED, Stage.RECOGNIZED):
            if self._emit_fade_level(key):
                return True
        if key is not None and state.stage == Stage.RECALLED:
            # Production rung: jump to the deepest remaining fade level if the
            # phrase never reached full mask, otherwise fall through to the
            # static production step (assemble / cued produce).
            levels = self.fade_levels.get(key, [])
            index = self.fade_index.get(key, 0)
            if index < len(levels):
                self.fade_index[key] = len(levels)
                final = levels[-1]
                material = self.fade_material[key]
                targets = self._fade_targets(material, final) or (state.ref,)
                self._record_step(
                    Format.CLOZE,
                    targets,
                    material,
                    (f"“{final.sentence}”",),
                    answer=final.answer,
                    units=production_units(final.answer, self.language),
                    advance_to=Stage.PRODUCED,
                )
                return True
        return super()._try_practice(state)

    def plan(self) -> LessonPlan:
        plan = super().plan()
        return LessonPlan(
            task=plan.task,
            language=plan.language,
            steps=plan.steps,
            states=plan.states,
            concept_labels=plan.concept_labels,
            warnings=plan.warnings,
            introduction_units=plan.introduction_units,
            unresolved_introduction_refs=plan.unresolved_introduction_refs,
            strategy=self.strategy.value,
            mode=self.mode.value,
        )


def plan_lesson(
    level: CompiledLevel,
    task: CompiledTask,
    strategy: str | SchedulerStrategy = SchedulerStrategy.STATIC,
    mode: str | Mode = Mode.AUDIO,
) -> LessonPlan:
    try:
        normalized = SchedulerStrategy(strategy)
    except ValueError as error:
        valid = ", ".join(strategy.value for strategy in SchedulerStrategy)
        raise ValueError(f"Unknown scheduler strategy {strategy!r}; expected one of: {valid}") from error
    try:
        normalized_mode = Mode(mode)
    except ValueError as error:
        valid = ", ".join(mode.value for mode in Mode)
        raise ValueError(f"Unknown mode {mode!r}; expected one of: {valid}") from error
    if normalized == SchedulerStrategy.SPEAK:
        return SpeakLikeLessonScheduler(level, task, normalized_mode).plan()
    if normalized == SchedulerStrategy.FADED:
        return FadedLessonScheduler(level, task, normalized_mode).plan()
    return FadedLessonScheduler(level, task, normalized_mode, strategy=SchedulerStrategy.STATIC).plan()


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


_FORMAT_LABEL = {
    Format.INTRODUCE: "INTRODUCE",
    Format.REPEAT: "REPEAT",
    Format.CHOOSE: "CHOOSE",
    Format.CLOZE: "CLOZE",
    Format.ASSEMBLE: "ASSEMBLE",
    Format.CUED_PRODUCE: "PRODUCE",
    Format.SCENARIO: "SCENARIO",
}

_TIMELINE_SYMBOL = {
    Format.INTRODUCE: "I",
    Format.REPEAT: "R",
    Format.CHOOSE: "M",
    Format.CLOZE: "C",
    Format.ASSEMBLE: "A",
    Format.CUED_PRODUCE: "P",
    Format.SCENARIO: "S",
}


def _display_width(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _production_bar(units: int, max_units: int, modeled: bool) -> str:
    if units <= 0:
        return "·"
    scale = "▁▂▃▄▅▆▇█"
    position = min(len(scale) - 1, int(round((units / max(max_units, 1)) * (len(scale) - 1))))
    bar = scale[position]
    return f"{bar}{units}" + ("m" if modeled else "")


def render_plan(plan: LessonPlan) -> str:
    labels = plan.concept_labels
    lines: list[str] = []
    strategy = f" · {plan.strategy}" if plan.strategy != SchedulerStrategy.STATIC.value else ""
    lines.append(f"Lesson plan{strategy} · {plan.mode} mode · {plan.task.task_id}")
    lines.append(f"Outcome: {plan.task.outcome}")
    lines.append(f"Concepts ({len(plan.task.concept_refs)}): " + ", ".join(labels[ref] for ref in plan.task.concept_refs))
    verb = "say" if plan.mode == Mode.AUDIO.value else "type"
    lines.append(f"{verb}:N = words the learner must produce (m = modeled, · = none) · ● = new concept")
    lines.append("")

    max_units = max((step.production_units for step in plan.steps), default=1)
    for step in plan.steps:
        target = ", ".join(labels.get(ref, ref) for ref in step.target_refs)
        marker = "●" if step.new_refs else " "
        bar = _production_bar(step.production_units, max_units, step.production_modeled)
        header = f"{step.index:>3} {marker} {_FORMAT_LABEL[step.format]:<9} {_pad(target, 44)} say:{bar}"
        lines.append(header.rstrip())
        for prompt_line in step.prompt_lines:
            lines.append(f"      │ {prompt_line}")
        if step.answer and step.format not in (Format.INTRODUCE, Format.REPEAT):
            lines.append(f"      │ → “{step.answer}”")
        if step.secondary_refs:
            lines.append("      │ also seen: " + ", ".join(labels.get(ref, ref) for ref in step.secondary_refs))
        lines.append("")

    lines.append("Concept timeline (columns = steps)")
    width = len(plan.steps)
    label_width = max((_display_width(labels[ref]) for ref in plan.task.concept_refs), default=10)
    header_tens = " " * (label_width + 2) + "".join(str((i + 1) // 10 % 10) if (i + 1) % 10 == 0 else " " for i in range(width))
    header_ones = " " * (label_width + 2) + "".join(str((i + 1) % 10) for i in range(width))
    lines.append(header_tens.rstrip())
    lines.append(header_ones)
    for ref in plan.task.concept_refs:
        state = plan.states[ref]
        row = [" "] * width
        for step_index in state.secondary_steps:
            row[step_index] = "·"
        for step_index in state.targeted_steps:
            row[step_index] = _TIMELINE_SYMBOL[plan.steps[step_index].format]
        lines.append(_pad(labels[ref], label_width) + "  " + "".join(row))
    lines.append("")
    lines.append(
        "  I introduce · R repeat · M multiple choice · C cloze · A assemble · P produce · S scenario · dot = seen in passing"
    )
    lines.append("")

    lines.append("Coverage")
    for ref in plan.task.concept_refs:
        state = plan.states[ref]
        lines.append(
            f"  {_pad(labels[ref], label_width)}  targeted {len(state.targeted_steps):>2} · seen {len(state.secondary_steps):>2}"
            f" · reached {state.stage.name.lower()}"
        )

    if plan.warnings:
        lines.append("")
        lines.append("Warnings")
        for warning in plan.warnings:
            lines.append(f"  ! {warning}")

    return "\n".join(lines)


def _md(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _labels(plan: LessonPlan, refs: Iterable[str]) -> str:
    return ", ".join(plan.concept_labels.get(ref, ref) for ref in refs)


def _prompt_summary(step: PlannedStep) -> str:
    return "<br>".join(_md(line) for line in step.prompt_lines) if step.prompt_lines else ""


def _dependency_issues(plan: LessonPlan) -> list[str]:
    introduced: set[str] = set()
    issues: list[str] = []
    for step in plan.steps:
        allowed_new = set(step.new_refs) if step.format == Format.INTRODUCE else set()
        for ref in step.target_refs:
            if ref not in introduced and ref not in allowed_new:
                issues.append(f"step {step.index}: targets {plan.concept_labels.get(ref, ref)!r} before its introduction")
        for ref in step.secondary_refs:
            if ref not in introduced and ref not in allowed_new:
                issues.append(f"step {step.index}: exposes {plan.concept_labels.get(ref, ref)!r} before its introduction")
        introduced.update(step.new_refs)
    return issues


@dataclass(frozen=True)
class CourseDependencyAudit:
    issues: tuple[str, ...]
    prior_refs: tuple[str, ...]
    support_refs: tuple[str, ...]


def _task_annotation_uses(task: CompiledTask) -> dict[str, tuple[str, ...]]:
    uses: dict[str, dict[str, None]] = {}
    for lesson in task.task_source.document.lessons:
        if lesson.type == "reading":
            for ref in lesson_annotation_refs(lesson):
                uses.setdefault(ref, {}).setdefault(f"reading `{lesson.name}` material", None)
        if lesson.type == "writing":
            for ref in lesson_annotation_refs(lesson):
                uses.setdefault(ref, {}).setdefault(f"writing `{lesson.name}` support", None)

    def record(text: str | None, source: str) -> None:
        if not text:
            return
        for annotation in collect_annotations(parse_annotated_text(text)):
            ref = normalize_course_concept_ref(annotation["ref"])
            uses.setdefault(ref, {}).setdefault(source)

    document = task.task_source.document
    for exercise_index, exercise in enumerate(document.exercises, start=1):
        exercise_key = exercise.id or f"E{exercise_index:03d}"
        if isinstance(exercise, (PresentationExercise, UtteranceExercise)):
            record(exercise.annotated_text, f"exercise `{exercise_key}`")
            continue
        for turn_index, turn in enumerate(exercise.turns, start=1):
            source = f"exercise `{exercise_key}` turn {turn_index}"
            record(turn.annotated_text, source)
            record(turn.expect_annotated_text, source)

    for scenario_index, scenario in enumerate(document.scenarios, start=1):
        scenario_key = scenario.id or f"S{scenario_index:03d}"
        for turn_index, turn in enumerate(scenario.turns, start=1):
            source = f"scenario `{scenario_key}` turn {turn_index}"
            record(turn.annotated_text, source)
            record(turn.expect_annotated_text, source)

    return {ref: tuple(sources) for ref, sources in uses.items()}


def _prior_course_refs(level: CompiledLevel) -> dict[str, frozenset[str]]:
    prior_by_task: dict[str, frozenset[str]] = {}
    learned: set[str] = set()
    for task in level.tasks:
        prior_by_task[task.task_id] = frozenset(learned)
        learned.update(task.concept_refs)
    return prior_by_task


def _course_dependency_audit(
    level: CompiledLevel,
    plan: LessonPlan,
    prior_refs: frozenset[str],
) -> CourseDependencyAudit:
    current_refs = set(plan.task.concept_refs)
    prior_used: list[str] = []
    support_used: list[str] = []
    issues = _dependency_issues(plan)

    for ref, sources in _task_annotation_uses(plan.task).items():
        if ref in current_refs:
            continue
        entry = level.concept_catalog.get(ref, {})
        if entry.get("support_only"):
            support_used.append(ref)
            continue
        if ref in prior_refs:
            prior_used.append(ref)
            continue
        source_summary = ", ".join(sources[:3])
        if len(sources) > 3:
            source_summary += f", and {len(sources) - 3} more"
        label = str(entry.get("concept") or ref)
        issues.append(f"{label!r} appears before any earlier lesson teaches it ({source_summary})")

    return CourseDependencyAudit(
        issues=tuple(issues),
        prior_refs=tuple(dict.fromkeys(prior_used)),
        support_refs=tuple(dict.fromkeys(support_used)),
    )


def _catalog_labels(level: CompiledLevel, refs: Iterable[str]) -> str:
    return ", ".join(str(level.concept_catalog.get(ref, {}).get("concept") or ref) for ref in refs)


def _introduction_issues(plan: LessonPlan) -> list[str]:
    issues: list[str] = []
    introduced: set[str] = set()
    task_refs = set(plan.task.concept_refs)
    for unit in plan.introduction_units:
        repeated = [ref for ref in unit.introduced_refs if ref in introduced]
        if repeated:
            issues.append(f"{unit.source_key}: introduces {_labels(plan, repeated)} more than once")
        unmet = [ref for ref in unit.assumed_refs if ref in task_refs and ref not in introduced]
        if unmet:
            issues.append(f"{unit.source_key}: assumes {_labels(plan, unmet)} before introduction")
        if "<" in unit.text or ">" in unit.text:
            issues.append(f"{unit.source_key}: presents an abstract slot label literally")
        introduced.update(unit.introduced_refs)
    for ref in plan.unresolved_introduction_refs:
        issues.append(f"no deterministic introduction for {_labels(plan, (ref,))}")
    for ref in plan.task.concept_refs:
        if ref not in introduced and ref not in plan.unresolved_introduction_refs:
            issues.append(f"no introduction unit covers {_labels(plan, (ref,))}")
    if any("⟨" in line for step in plan.steps for line in step.prompt_lines):
        issues.append("progression contains a generated placeholder")
    return issues


def _introduction_assumptions(
    level: CompiledLevel,
    plan: LessonPlan,
    unit: IntroductionUnit,
    prior_refs: frozenset[str],
) -> str:
    labels: list[str] = []
    current_refs = set(plan.task.concept_refs)
    for ref in unit.assumed_refs:
        label = str(level.concept_catalog.get(ref, {}).get("concept") or plan.concept_labels.get(ref, ref))
        entry = level.concept_catalog.get(ref, {})
        if ref in current_refs:
            qualifier = "earlier unit"
        elif entry.get("support_only"):
            qualifier = "support"
        elif ref in prior_refs:
            qualifier = "earlier lesson"
        else:
            qualifier = "unmet"
        labels.append(f"{label} ({qualifier})")
    return ", ".join(labels)


def _learning_stage(step: PlannedStep) -> str:
    if step.format == Format.INTRODUCE:
        return "introduce"
    if step.production_modeled or step.format == Format.REPEAT:
        return "imitate"
    if step.format in {Format.CHOOSE, Format.CLOZE}:
        return "fade"
    if step.format in {Format.ASSEMBLE, Format.CUED_PRODUCE}:
        return "produce"
    return "perform"


def _exercise_type(step: PlannedStep, mode: str) -> str:
    if mode == Mode.AUDIO.value:
        return {
            Format.INTRODUCE: "INTRODUCTION",
            Format.REPEAT: "REPEAT_AFTER_ME",
            Format.CHOOSE: "VOICE_MULTIPLE_CHOICE_INVALID",
            Format.CLOZE: "SPOKEN_CLOZE",
            Format.ASSEMBLE: "VOICE_ASSEMBLE_INVALID",
            Format.CUED_PRODUCE: "SPOKEN_PRODUCTION",
            Format.SCENARIO: "SPOKEN_PERFORM",
        }[step.format]
    return {
        Format.INTRODUCE: "INTRODUCTION",
        Format.REPEAT: "COPY",
        Format.CHOOSE: "MULTIPLE_CHOICE",
        Format.CLOZE: "TYPED_CLOZE",
        Format.ASSEMBLE: "ASSEMBLE",
        Format.CUED_PRODUCE: "WRITTEN_PRODUCTION",
        Format.SCENARIO: "TEXT_PERFORM",
    }[step.format]


def _l1_support(level: CompiledLevel, stage: str, mode: str) -> str:
    contract = progression_translation_support(level.support_policy, stage, mode)
    return f"{contract} (runtime L1)"


def _materialization_issues(plan: LessonPlan) -> list[str]:
    issues: list[str] = []
    if plan.mode == Mode.AUDIO.value:
        for step in plan.steps:
            if step.format in {Format.CHOOSE, Format.ASSEMBLE}:
                issues.append(f"step {step.index}: {_FORMAT_LABEL[step.format]} is not valid in voice mode")
    for ref in plan.task.concept_refs:
        introduction = next((step for step in plan.steps if ref in step.new_refs), None)
        imitation = next(
            (
                step
                for step in plan.steps
                if introduction is not None and step.index > introduction.index and ref in step.target_refs and step.production_modeled
            ),
            None,
        )
        if introduction is None or imitation is None:
            continue
        if introduction.material is None or imitation.material is None or introduction.material.key != imitation.material.key:
            issues.append(f"{_labels(plan, (ref,))}: imitation changes the introduction surface")
    return issues


def _intro_order(plan: LessonPlan) -> list[str]:
    rows: list[str] = []
    for step in plan.steps:
        if step.new_refs:
            rows.append(f"{step.index}: {_labels(plan, step.new_refs)}")
    return rows


def render_progression_report(
    level: CompiledLevel,
    plans: Iterable[LessonPlan],
    *,
    title: str | None = None,
) -> str:
    plans = tuple(plans)
    if not plans:
        title = title or "Static Exercise Progression"
        return f"# {title}\n\nNo lessons to report.\n"

    strategy = plans[0].strategy
    mode = plans[0].mode
    display_mode = "voice" if mode == Mode.AUDIO.value else mode
    prior_by_task = _prior_course_refs(level)
    audits = tuple(_course_dependency_audit(level, plan, prior_by_task.get(plan.task.task_id, frozenset())) for plan in plans)
    title = title or f"{level.framework.upper()} {level.level.upper()} {level.language.upper()} Static Exercise Progression"
    lines: list[str] = [
        f"# {title}",
        "",
        f"- Level: `{level.level_dir}`",
        f"- Lessons: {len(plans)}",
        f"- Strategy: `{strategy}`",
        f"- Mode: `{display_mode}`",
        "",
        "The static scheduler mirrors Jetway's course path as closely as this offline prototype can:",
        "intro card, immediate imitate/text fallback, suffix-first fade, focused production, then scenario.",
        "Lesson-local templates are blocked until every linked lesson concept on the card has been introduced.",
        "The dependency audit also checks every annotation against concepts taught in earlier course lessons;",
        "support-only context such as example names is tracked separately and does not require an introduction.",
        "Introduction units resolve deterministically from presentations, utterances, learner turns, or lexical forms.",
        "No generated exercise placeholders are permitted.",
        "Exercise types and L1 support are materialized for this report's mode. L1 values are runtime contracts,",
        "not course-authored translations, and may be increased adaptively after learner difficulty.",
        "The L1 support value controls target-answer translation; instructions, goals, and explanations are",
        "localized separately at runtime, while character speech remains in the course language.",
        "",
        "## Summary",
        "",
        "| # | BackgroundJob | Concepts | Steps | Introduction check | Dependency check | Mode check | Warnings |",
        "|---:|---|---:|---:|---|---|---|---:|",
    ]
    for index, (plan, audit) in enumerate(zip(plans, audits, strict=True), start=1):
        introduction_issues = _introduction_issues(plan)
        materialization_issues = _materialization_issues(plan)
        lines.append(
            f"| {index} | `{plan.task.task_id}` | {len(plan.task.concept_refs)} | {len(plan.steps)} | "
            f"{'OK' if not introduction_issues else str(len(introduction_issues)) + ' issue(s)'} | "
            f"{'OK' if not audit.issues else str(len(audit.issues)) + ' issue(s)'} | "
            f"{'OK' if not materialization_issues else str(len(materialization_issues)) + ' issue(s)'} | "
            f"{len(plan.warnings)} |"
        )

    lines.append("")
    lines.append("## Lesson Progressions")
    for index, (plan, audit) in enumerate(zip(plans, audits, strict=True), start=1):
        introduction_issues = _introduction_issues(plan)
        materialization_issues = _materialization_issues(plan)
        prior_refs = prior_by_task.get(plan.task.task_id, frozenset())
        lines.extend(
            [
                "",
                f"### {index}. `{plan.task.task_id}`",
                "",
                f"Outcome: {plan.task.outcome}",
                "",
                f"Concepts: {_labels(plan, plan.task.concept_refs)}",
                "",
                "Introduction units:",
                "",
                "| Unit | Surface | Introduces | Origin | Assumes | L1 support | Source |",
                "|---:|---|---|---|---|---|---|",
            ]
        )
        for unit_index, unit in enumerate(plan.introduction_units, start=1):
            lines.append(
                f"| {unit_index} | {_md(unit.text)} | {_md(_labels(plan, unit.introduced_refs))} | "
                f"{unit.origin.value} | {_md(_introduction_assumptions(level, plan, unit, prior_refs))} | "
                f"{_l1_support(level, 'introduce', plan.mode)} | "
                f"`{unit.source_key}` |"
            )
        if introduction_issues:
            lines.extend(["", "Introduction issues:"])
            for issue in introduction_issues:
                lines.append(f"- {issue}")
        else:
            lines.extend(["", "- Introduction check: OK"])
        lines.extend(["", "Introduction order:"])
        for row in _intro_order(plan):
            lines.append(f"- {row}")
        if audit.prior_refs:
            lines.append(f"- Prior course concepts used: {_catalog_labels(level, audit.prior_refs)}")
        if audit.support_refs:
            lines.append(f"- Support-only context: {_catalog_labels(level, audit.support_refs)}")
        if audit.issues:
            lines.append("")
            lines.append("Dependency issues:")
            for issue in audit.issues:
                lines.append(f"- {issue}")
        else:
            lines.append("- Dependency check: OK")
        if materialization_issues:
            lines.append("")
            lines.append("Mode materialization issues:")
            for issue in materialization_issues:
                lines.append(f"- {issue}")
        else:
            lines.append("- Mode materialization check: OK")
        if plan.warnings:
            lines.append("")
            lines.append("Warnings:")
            for warning in plan.warnings:
                lines.append(f"- {warning}")
        lines.extend(
            [
                "",
                "| Step | Learning stage | Exercise type | L1 support | Target | New | Also seen | Prompt | Answer |",
                "|---:|---|---|---|---|---|---|---|---|",
            ]
        )
        for step in plan.steps:
            lines.append(
                f"| {step.index} | {_learning_stage(step)} | {_exercise_type(step, plan.mode)} | "
                f"{_l1_support(level, _learning_stage(step), plan.mode)} | "
                f"{_md(_labels(plan, step.target_refs))} | "
                f"{_md(_labels(plan, step.new_refs))} | {_md(_labels(plan, step.secondary_refs))} | "
                f"{_prompt_summary(step)} | {_md(step.answer)} |"
            )

    lines.extend(
        [
            "",
            "## Individual Exercises For Review",
            "",
        ]
    )
    for index, plan in enumerate(plans, start=1):
        unit_by_material_key = {f"introduction:{unit.source_key}": unit for unit in plan.introduction_units}
        lines.extend([f"### Lesson {index}: `{plan.task.task_id}`", ""])
        for step in plan.steps:
            lines.append(f"{step.index}. **{_exercise_type(step, plan.mode)}**")
            lines.append(f"   - Learning stage: {_learning_stage(step)}")
            lines.append(f"   - L1 support: {_l1_support(level, _learning_stage(step), plan.mode)}")
            lines.append(f"   - Target: {_labels(plan, step.target_refs) or 'none'}")
            if step.new_refs:
                lines.append(f"   - New: {_labels(plan, step.new_refs)}")
            if step.material is not None:
                lines.append(f"   - Material: `{step.material.key}` - {step.material.text}")
                introduction_unit = unit_by_material_key.get(step.material.key)
                if introduction_unit is not None and step.format == Format.INTRODUCE:
                    lines.append(f"   - Introduction origin: {introduction_unit.origin.value}")
                    lines.append(f"   - Introduction source: `{introduction_unit.source_key}`")
            if step.scenario is not None:
                lines.append(f"   - Scenario: `{step.scenario.key}` - {step.scenario.title}")
            for prompt_line in step.prompt_lines:
                lines.append(f"   - Prompt: {prompt_line}")
            if step.answer:
                lines.append(f"   - Answer: {step.answer}")
            if step.secondary_refs:
                lines.append(f"   - Also seen: {_labels(plan, step.secondary_refs)}")
            lines.append(f"   - Production units: {step.production_units}{' modeled' if step.production_modeled else ''}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Plan metrics (for strategy comparison)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanMetrics:
    strategy: str
    mode: str
    steps: int
    produced_units: int  # learner-produced without a model to copy
    modeled_units: int
    mean_targeted_per_concept: float
    median_gap: float  # steps between consecutive targeted encounters of a concept
    massed_share: float  # fraction of re-encounters with gap <= 1
    surfaces_per_concept: float
    demand_monotonic_share: float  # fraction of per-concept demand increases


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2


def plan_metrics(plan: LessonPlan) -> PlanMetrics:
    produced = sum(step.production_units for step in plan.steps if not step.production_modeled)
    modeled = sum(step.production_units for step in plan.steps if step.production_modeled)
    gaps: list[float] = []
    massed = 0
    reencounters = 0
    monotonic_pairs = 0
    demand_pairs = 0
    surfaces: list[int] = []
    targeted_counts: list[int] = []
    for ref in plan.task.concept_refs:
        state = plan.states[ref]
        targeted_counts.append(len(state.targeted_steps))
        step_by_index = {step.index - 1: step for step in plan.steps}
        surfaces.append(len({step_by_index[i].material.text for i in state.targeted_steps if step_by_index[i].material is not None}))
        previous_index: int | None = None
        previous_units: int | None = None
        for step_index in state.targeted_steps:
            step = step_by_index[step_index]
            if previous_index is not None:
                gap = step_index - previous_index
                gaps.append(float(gap))
                reencounters += 1
                if gap <= 1:
                    massed += 1
            if not step.production_modeled and step.format != Format.SCENARIO:
                if previous_units is not None:
                    demand_pairs += 1
                    if step.production_units >= previous_units:
                        monotonic_pairs += 1
                previous_units = step.production_units
            previous_index = step_index
    concept_count = max(len(plan.task.concept_refs), 1)
    return PlanMetrics(
        strategy=plan.strategy,
        mode=plan.mode,
        steps=len(plan.steps),
        produced_units=produced,
        modeled_units=modeled,
        mean_targeted_per_concept=sum(targeted_counts) / concept_count,
        median_gap=_median(gaps),
        massed_share=massed / reencounters if reencounters else 0.0,
        surfaces_per_concept=sum(surfaces) / concept_count,
        demand_monotonic_share=monotonic_pairs / demand_pairs if demand_pairs else 1.0,
    )
