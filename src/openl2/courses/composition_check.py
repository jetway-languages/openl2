"""Recheck saved annotations against the course's composition rules.

This is an experimental sentence root check, separate from derivation validation
and semantic audit. A missing retained parse is unresolved evidence, not proof
that an author-supplied annotation is invalid.
"""

from __future__ import annotations

from pathlib import Path

from openl2.courses.analysis_store import AnalysisStore, address_for_material
from openl2.courses.annotation_normalization import AnnotationNormalizer
from openl2.courses.annotation_syntax import annotation_spans, parse_annotated_text, render_nodes
from openl2.courses.annotation_validation import _markup
from openl2.courses.composition_diagnostics import root_gaps
from openl2.courses.construction_matching import Resolver
from openl2.courses.context import resolve_course_root, resolve_level_context
from openl2.courses.derivation_validation import material_fields
from openl2.courses.linguistic_analysis import TextAnalyzer
from openl2.courses.repository import LevelRepository
from openl2.courses.task_files import task_document_payload


def check_course_composition(level_dir: Path, *, task_ids: set[str] | None = None) -> list[dict]:
    context = resolve_level_context(level_dir)
    if context.language.split("-")[0] not in {"en", "fr", "de", "zh"}:
        raise ValueError("The experimental sentence-root policy currently covers English, French, German and Chinese")
    store = AnalysisStore(resolve_course_root(context.level_dir))
    grammar = Resolver.from_inventory(context.target_inventory, level=context.level)
    normalizer = AnnotationNormalizer(context.target_inventory)
    cache = {}
    rows = []
    sources = LevelRepository(context.level_dir).load_level_tasks().tasks
    if task_ids and (unknown := task_ids - {source.task_id for source in sources}):
        raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    for source in sources:
        if task_ids is not None and source.task_id not in task_ids:
            continue
        task = task_document_payload(source.document)
        for lesson in task["lessons"]:
            for item in lesson.get("exercises", [lesson]):
                for field, annotation, container in material_fields(item):
                    parsed = parse_annotated_text(annotation)
                    text = render_nodes(parsed)
                    address = address_for_material(context.level, source.task_id, lesson, field, container, item.get("id") or "")
                    facts = store.resolve(context.language, text, address)
                    lexical = tuple(
                        sorted(
                            (a, b, grammar.graph.resolve_ref(node.ref))
                            for a, b, node in annotation_spans(parsed)
                            if grammar.graph.definition(node.ref).kind in {"lexical", "orthography"}
                        )
                    )
                    key = (text, facts.revision, lexical)
                    if key not in cache:
                        matcher = grammar.with_analyzer(TextAnalyzer(context.language, [facts.analysis] if facts.analysis else []))
                        result = matcher.resolve(text, lexical_anchors=lexical)
                        retained = {}
                        for nodes in result["solutions"]:
                            candidate = normalizer.normalize(_markup(text, result["tokens"], nodes, matcher.nlp.analyses.get(text)))
                            gaps = root_gaps(result["tokens"], nodes)
                            if candidate not in retained or (retained[candidate] and not gaps):
                                retained[candidate] = gaps
                        cache[key] = (retained, result["diagnostics"]["truncated"])
                    retained, truncated = cache[key]
                    gaps = retained.get(normalizer.normalize(annotation))
                    state = "unresolved" if gaps is None or facts.source == "stale" else "disconnected" if gaps else "connected"
                    rows.append(
                        {
                            "address": address.model_dump(mode="json", exclude_none=True),
                            "text": text,
                            "state": state,
                            "search_truncated": truncated,
                            "facts_source": facts.source,
                            "diagnostics": facts.diagnostics,
                        }
                    )
    return rows
