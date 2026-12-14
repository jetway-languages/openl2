"""Shared lesson preparation and linguistic evidence for inspect/save/audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from .analysis_store import AnalysisResolution, AnalysisStore, TextLocation, digest, material_blocks
from .annotation_validation import validate_annotation
from .compiler_cache import CompilerCache
from .concept_occurrences import ConceptOccurrence
from .construction_matching import Resolver
from .construction_providers import SLOTS, ProviderGraph
from .context import LevelContext
from .exports.compiler import compile_task_teaching_plans
from .lesson_planning import lesson_address
from .linguistic_analysis import TextAnalyzer
from .repository import LevelRepository
from .task_files import TaskSource, task_document_payload
from .task_material_text import parse_annotated_text, render_nodes
from .teaching_plan import MaterialTeachingEvidence, MaterialTeachingState, exercise_source_key
from .vocab_packs import VocabPackDocument


@dataclass
class TextContext:
    address: TextLocation
    text: str
    content: dict
    lessons: list[dict]
    available_concept_refs: set[str]
    presentation_target_refs: set[str]
    linguistic_analysis: AnalysisResolution
    task_outcome: str
    lesson_title: str
    teaching: MaterialTeachingEvidence

    @property
    def occurrences(self) -> tuple[ConceptOccurrence, ...]:
        return tuple(ConceptOccurrence.model_validate(value) for value in self.content.get("concept_occurrences", ()))


@dataclass
class TextContextSession:
    """Read-only preparation snapshot scoped to one inspection/audit call."""

    context: LevelContext
    sources: dict[str, TaskSource]
    lessons: dict[str, list[dict]]
    graph: ProviderGraph
    matchers: dict[str, Resolver] = field(default_factory=dict)
    grammar: Resolver | None = None
    provider_revisions: dict[str, str] = field(default_factory=dict)
    compiler_cache: CompilerCache | None = None
    include_preparation: bool = True

    @cached_property
    def packs(self) -> dict[str, VocabPackDocument]:
        sources = LevelRepository(self.context.level_dir).load_level_vocab_packs()
        return {source.pack_id: source.document for source in sources.packs}

    @cached_property
    def teaching_plans(self):
        return {task.task_id: task.teaching_plan for task in compile_task_teaching_plans(
            self.context, self.sources.values(),
        )}

    def provider_revision(self, key: str) -> str:
        """Fingerprint omitted dependencies without sending the whole grammar."""
        if key not in self.provider_revisions:
            groups, concepts = {}, {}

            def visit(name, level=None):
                resolved = self.graph.group_key(name, level)
                if resolved in groups:
                    return
                group = self.graph.groups[resolved]
                groups[resolved] = group.model_dump(mode="json", exclude_none=True)
                for selection in group.concept_sets:
                    visit(selection.name, group.level)
                    for provider in selection.slots.values():
                        visit(provider, group.level)
                for prerequisite in group.prerequisites:
                    if prerequisite.startswith("concept:"):
                        resolved_ref = self.graph.resolve_ref(prerequisite)
                        concepts[resolved_ref] = self.graph.definition(resolved_ref).model_dump(mode="json", exclude_none=True)
                    else:
                        visit(prerequisite, group.level)
                template_texts = [template.text for template in group.templates]
                concept_texts: list[str] = []
                for ref in (*group.concepts, *group.references):
                    resolved_ref = self.graph.resolve_ref(ref)
                    concept = self.graph.definition(resolved_ref)
                    concepts[resolved_ref] = concept.model_dump(mode="json", exclude_none=True)
                    for role_provider in (getattr(concept, "roles", None) or {}).values():
                        try:
                            self.graph.group_key(role_provider, group.level)
                        except ValueError:
                            continue
                        visit(role_provider, group.level)
                    if not getattr(concept, "pattern", None):
                        concept_texts.append(concept.text)
                for text in template_texts:
                    for slot in SLOTS.findall(text):
                        visit(slot.split(",")[0].strip(), group.level)
                for text in concept_texts:
                    for slot in SLOTS.findall(text):
                        slot_name = slot.split(",")[0].strip()
                        try:
                            self.graph.group_key(slot_name, group.level)
                        except ValueError:
                            continue
                        visit(slot_name, group.level)

            visit(key)
            self.provider_revisions[key] = digest({"groups": groups, "concepts": concepts})
        return self.provider_revisions[key]

    def matcher(self, facts):
        if facts.evidence_fingerprint not in self.matchers:
            if self.grammar is None:
                self.grammar = Resolver.from_inventory(self.context.target_inventory, TextAnalyzer(self.context.language),
                    self.context.level, _graph=self.graph)
                if self.compiler_cache is not None:
                    self.grammar.compiler_cache = self.compiler_cache
            self.matchers[facts.evidence_fingerprint] = self.grammar.with_analyzer(
                TextAnalyzer(self.context.language, [facts.analysis] if facts.analysis else []))
        return self.matchers[facts.evidence_fingerprint]


def text_context_session(course, level: str, *, include_preparation=True, compiler_cache=None) -> TextContextSession:
    context = course.level(level).context()
    sources = LevelRepository(context.level_dir).load_level_tasks().tasks
    return TextContextSession(context, {s.task_id: s for s in sources},
        {s.task_id: task_document_payload(s.document)["lessons"] for s in sources},
        ProviderGraph(context.target_inventory, level), compiler_cache=compiler_cache,
        include_preparation=include_preparation)


def text_context(course, address: TextLocation, *, _session=None, _include_preparation=True) -> TextContext:
    session = _session or text_context_session(course, address.level, include_preparation=_include_preparation)
    context = session.context
    if context.level != address.level:
        raise ValueError("Material address differs from inspection session level")
    if address.pack_id is not None:
        pack = session.packs.get(address.pack_id)
        if pack is None:
            raise ValueError(f"Unknown vocabulary pack {address.pack_id!r}")
        matches = [e for e in pack.exercises if e.id and e.id == address.exercise_id]
        if len(matches) != 1:
            raise ValueError("Vocabulary exercise ID is missing or ambiguous")
        item = matches[0]
        text = item.text or render_nodes(parse_annotated_text(item.annotated_text or ""))
        facts = AnalysisStore(course.course_dir).resolve(context.language, text, address, item.analysis)
        focus = frozenset(item.presentation_concepts if item.type == "presentation" else ())
        state = MaterialTeachingState(frozenset(), focus, focus)
        return TextContext(
            address, text, item.model_dump(mode="json", exclude_none=True), [], set(), set(focus),
            facts, pack.topic, pack.title, state.evidence,
        )
    source = session.sources.get(address.task_id)
    if source is None:
        raise ValueError("Unknown material task")
    document = source.document
    lessons = session.lessons[address.task_id]
    pairs = [
        (lesson, payload)
        for lesson, payload in zip(document.lessons, lessons, strict=True)
        if lesson.type == address.lesson_type
        and getattr(lesson, "name", "") == address.lesson_name
    ]
    if len(pairs) != 1:
        raise ValueError("Lesson is missing or ambiguous")
    lesson, payload = pairs[0]
    selectors = [bool(address.exercise_id), address.cue_id is not None, address.turn_index is not None, address.block_id is not None]
    if sum(selectors) != 1 or address.field not in {"annotated_text", "expect_annotated_text"}:
        raise ValueError("Supply exactly one material selector and an annotation field")
    legacy_index: int | None = None
    if address.block_id is not None:
        if address.lesson_type not in {"reading", "writing", "role_play"} or (
            address.field != "annotated_text" and address.lesson_type != "role_play"
        ):
            raise ValueError("Use a Reading field, Writing support block or Role Play opening with annotated_text")
        matches = [block for key, block in material_blocks(payload) if key == address.block_id]
    elif address.cue_id is not None:
        if address.lesson_type != "listening" or address.exercise_id or address.turn_index is not None:
            raise ValueError("Use a Listening cue ID without another material selector")
        matches = [cue for cue in payload.get("cues", []) if cue.get("id") == address.cue_id]
    elif address.turn_index is not None:
        if address.lesson_type != "perform" or address.exercise_id:
            raise ValueError("Use a Perform turn index without an exercise selector")
        turns = payload.get("scenario", {}).get("turns", [])
        matches = turns[address.turn_index:address.turn_index + 1]
    else:
        matches = [e for e in payload.get("exercises", []) if e.get("id") == address.exercise_id]
        if not matches and address.exercise_id.startswith("legacy:"):
            parts = address.exercise_id.rsplit(":", 1)
            if len(parts) == 2 and parts[1].isdigit():
                exercises = payload.get("exercises", [])
                idx = int(parts[1])
                if idx < len(exercises):
                    matches = [exercises[idx]]
                    legacy_index = idx
    if len(matches) != 1:
        raise ValueError("Material is missing or ambiguous")
    exercise = matches[0]
    text = (
        exercise["opening_question"]
        if address.lesson_type == "role_play" and "opening_question" in exercise
        else exercise.get("text" if address.field == "annotated_text" else "expect")
    )
    if text is None:
        text = render_nodes(parse_annotated_text(exercise.get(address.field) or ""))
    legacy = None
    if legacy_index is not None and legacy_index < len(getattr(lesson, "exercises", [])):
        legacy = lesson.exercises[legacy_index].analysis
    else:
        for previous in getattr(lesson, "exercises", []):
            if previous.id == address.exercise_id:
                legacy = previous.analysis
                break
    declared_focus = (
        set(exercise.get("presentation_concepts", []))
        if exercise.get("type") == "presentation"
        else set()
    )
    source_key = ""
    if address.exercise_id:
        source_exercise = (
            lesson.exercises[legacy_index]
            if legacy_index is not None
            else next(item for item in lesson.exercises if item.id == address.exercise_id)
        )
        source_key = exercise_source_key(source, source_exercise)
    if session.include_preparation:
        plan = session.teaching_plans[source.task_id].lesson(lesson_address(source, lesson).key)
        state = plan.material_state(source_key, declared_focus)
    else:
        state = MaterialTeachingState(frozenset(), frozenset(declared_focus), frozenset(declared_focus))
    facts = AnalysisStore(course.course_dir).resolve(
        context.language, text, address, legacy
    )
    return TextContext(
        address,
        text,
        exercise,
        lessons,
        set(state.available),
        set(state.focus),
        facts,
        document.outcome,
        payload.get("title", ""),
        state.evidence,
    )


def text_review_context(course, address: TextLocation, *, _session=None) -> dict:
    session = _session or text_context_session(course, address.level)
    material = text_context(course, address, _session=session)
    inventory = session.context.target_inventory
    annotation = material.content.get(address.field)
    result = (
        validate_annotation(
            inventory,
            annotation,
            validation_closure=session.context.validation_closure,
            level=address.level,
            analysis=material.linguistic_analysis.analysis,
            # Packs are optional. Their availability is checked against the
            # unlock task by the pack validator, outside the lesson schedule.
            prepared=None if address.pack_id else material.available_concept_refs | material.presentation_target_refs,
            required=None if address.pack_id else material.presentation_target_refs,
            previously_taught=None if address.pack_id else material.available_concept_refs,
            concept_occurrences=material.occurrences,
            _matcher=session.matcher(material.linguistic_analysis),
        )
        if annotation
        else None
    )
    graph = session.graph
    pending = list(result.concept_refs) if result else []
    concepts = {}
    groups = {}

    def add_group(name):
        key = graph.group_key(name)
        if key in groups:
            return
        group = graph.groups[key]
        groups[key] = group.model_dump(mode="json", exclude_none=True)
        # Keep the direct selector contract. Expanding every alternative here
        # repeats most of the grammar for every material field. Membership and
        # prerequisites are checked against the full graph by validation;
        # referenced sets remain independently inspectable by name.

    while pending:
        ref = pending.pop()
        if ref in concepts:
            continue
        definition = graph.definition(ref)
        concepts[ref] = (
            {"text": definition.text}
            if ref in graph.structures
            else definition.model_dump(mode="json", exclude_none=True)
        )
        for slot in SLOTS.findall(definition.text):
            name = slot.split(",")[0].strip()
            if "=" not in name:
                try:
                    add_group(name)
                except ValueError:
                    groups[name] = {"unresolved": True}
        for group in graph.groups.values():
            if ref.removeprefix("concept:") in group.concepts and group.prerequisites:
                add_group(group.key)
    relevant_preparation = set(result.preparation_refs) if result else set()
    for ref in material.presentation_target_refs:
        relevant_preparation.update(graph.prerequisite_refs(ref))
    validation_issues = [i.model_dump() for i in result.issues] if result else [
        {"code": "missing_annotation", "message": "Select an annotation"}]
    for introduction in material.teaching.source_introductions:
        for error in introduction.issues:
            if error.model_dump() not in validation_issues:
                validation_issues.append(error.model_dump())
    return {
        "selection": "authored" if annotation else "missing",
        "facts_revision": material.linguistic_analysis.evidence_fingerprint,
        "facts": [
            t.model_dump(mode="json", exclude_none=True)
            for t in material.linguistic_analysis.analysis.tokens
        ]
        if material.linguistic_analysis.analysis
        else None,
        "facts_status": "stale"
        if material.linguistic_analysis.source == "stale"
        else "available"
        if material.linguistic_analysis.analysis
        else "unavailable",
        "unchecked": (result.unchecked if result else []) + material.linguistic_analysis.diagnostics,
        "validation_issues": validation_issues,
        "focus": sorted(material.presentation_target_refs),
        "teaching": None if address.pack_id else material.teaching.model_dump(mode="json"),
        "previously_taught": sorted(material.available_concept_refs & relevant_preparation),
        "concepts": concepts,
        "provider_sets": groups,
        "provider_revision": digest({key: session.provider_revision(key) if key in graph.groups else value
                                     for key, value in groups.items()}),
    }


# Attribute compatibility for callers inspecting the saved analysis.
TextContext.facts = property(lambda self: self.linguistic_analysis)

TextContext.exercise = property(lambda self: self.content)
TextContext.available = property(lambda self: self.available_concept_refs)
TextContext.focus = property(lambda self: self.presentation_target_refs)
