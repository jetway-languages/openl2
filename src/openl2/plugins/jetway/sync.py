from __future__ import annotations

from openl2.courses.concept_occurrences import resolve_occurrence

import os
import hashlib
import json
import re
import time
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field
from openl2.languages import LANGUAGE_NAMES
from openl2.courses.context import LevelContext, resolve_course_contexts
from openl2.courses.course_project import EXPLICIT_AXIS, find_course_root, infer_target_from_path, load_course_metadata
from openl2.courses.dependency_patterns import PatternAlternatives, clauses, negative_clauses
from openl2.courses.exports.compiler import compile_level_export, compile_task_export
from openl2.courses.exports.introduction import IntroductionOrigin, resolve_task_introduction_units
from openl2.courses.exports.models import CompiledLevel, CompiledTask
from openl2.courses.frameworks import get_framework
from openl2.courses.inventory_models import CourseConceptReferenceResolver, concept_definition_hash
from openl2.courses.lesson_planning import compile_lesson_schedule, lesson_annotation_refs, prior_teaching_by_lesson
from openl2.courses.proficiency_scale import get_framework_scale
from openl2.courses.repository import LevelRepository
from openl2.courses.workspace import CourseWorkspace
from openl2.courses.task_files import (
    TaskExercise,
    TaskLesson,
    TaskScenario,
    TaskRolePlay,
    TaskScriptTurn,
    TaskSource,
)
from openl2.courses.vocab_packs import VocabPackSource, vocab_pack_annotation_refs
from openl2.courses.task_material_text import (
    AnnotationNode,
    ConceptCatalog,
    build_target_concept_catalog,
    normalize_course_concept_ref,
    resolve_task_material_text_fields,
)
from openl2.courses.target_validation import publication_readiness_issues
from openl2.courses.issues import Severity, ValidationIssue, sort_issues


SKILL_TYPE_MAP = {
    "construction": "construction",
    "function_words": "function_words",
    "syntax": "syntax",
    "clause_linking": "clause_linking",
    "word_order": "word_order",
    "morphology": "morphology",
}

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class JetwayCourseRegistrationResult:
    course_id: int
    course_title: str
    course_level_title: str
    course_level_order: int
    concept_count: int
    lesson_count: int
    lesson_introduction_count: int
    media_warnings: tuple[dict[str, object], ...] = ()
    course_url: str | None = None


@dataclass(frozen=True)
class JetwayCoursePublishResult:
    course_id: int
    course_title: str
    level_results: tuple[JetwayCourseRegistrationResult, ...]

    @property
    def level_count(self) -> int:
        return len(self.level_results)

    @property
    def concept_count(self) -> int:
        return sum(result.concept_count for result in self.level_results)

    @property
    def lesson_count(self) -> int:
        return sum(result.lesson_count for result in self.level_results)

    @property
    def lesson_introduction_count(self) -> int:
        return sum(result.lesson_introduction_count for result in self.level_results)

    @property
    def course_url(self) -> str | None:
        return self.level_results[0].course_url if self.level_results else None


@dataclass(frozen=True)
class AnnotationSpan:
    ref: str
    start: int
    end: int
    parent_ref: str | None = None


def _emit_progress(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _count_label(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else plural or singular + 's'}"


def normalize_skill_type(skill_type: str | None) -> str | None:
    if skill_type is None:
        return None
    normalized = SKILL_TYPE_MAP.get(str(skill_type).strip())
    if normalized is None:
        raise ValueError(f"Unsupported skill type: {skill_type}")
    return normalized


def concept_payload_for_ref(ref: str, concept_catalog: ConceptCatalog) -> dict:
    if ref not in concept_catalog:
        raise ValueError(f"Unknown Concept ref in task exercise annotation: {ref}")

    concept_entry = concept_catalog[ref]
    component = {"kind": concept_entry["kind"], "phrase": concept_entry["concept"]}
    skill = concept_entry.get("skill")
    if skill:
        component["skill"] = skill
    skill_type = concept_entry.get("skill_type")
    if skill and skill_type:
        component["skill_type"] = normalize_skill_type(skill_type)

    concept_pos = concept_entry.get("concept_pos")
    if concept_pos:
        component["pos"] = concept_pos

    concept_sense = concept_entry.get("concept_sense")
    if concept_sense:
        component["sense"] = concept_sense

    return component


def collect_level_concepts(context: LevelContext | CompiledLevel) -> list[dict]:
    concept_catalog = _target_concept_catalog(context)
    return [concept_payload_for_ref(ref, concept_catalog) for ref in concept_catalog if concept_catalog[ref].get("teaching") == "targetable"]


def _target_concept_catalog(context: LevelContext | CompiledLevel) -> dict[str, dict[str, object]]:
    if isinstance(context, CompiledLevel):
        return context.concept_catalog
    return build_target_concept_catalog(context.target_inventory, getattr(context, "target_teaching_refs", ()))


_LEVEL_PREFIXED_SLOT_RE = re.compile(r"<(?:[a-z]\d|\d+)/([^<>]+)>")


def _strip_level_prefixes_with_offset_map(text: str) -> tuple[str, list[int]]:
    """Strip internal OpenL2 `<level>/` slot prefixes while mapping source offsets."""
    if not _LEVEL_PREFIXED_SLOT_RE.search(text):
        return text, list(range(len(text) + 1))
    out: list[str] = []
    offset_map: list[int] = [0] * (len(text) + 1)
    cursor = 0
    out_len = 0
    for match in _LEVEL_PREFIXED_SLOT_RE.finditer(text):
        for i in range(cursor, match.start()):
            offset_map[i] = out_len
            out_len += 1
        out.append(text[cursor : match.start()])
        replacement = f"<{match.group(1)}>"
        prefix_end = match.start() + 1 + (len(match.group(0)) - len(replacement))
        offset_map[match.start()] = out_len
        for i in range(match.start() + 1, prefix_end):
            offset_map[i] = out_len + 1
        for offset, i in enumerate(range(prefix_end, match.end()), start=1):
            offset_map[i] = out_len + offset
        out.append(replacement)
        out_len += len(replacement)
        cursor = match.end()
    for i in range(cursor, len(text)):
        offset_map[i] = out_len
        out_len += 1
    offset_map[len(text)] = out_len
    out.append(text[cursor:])
    return "".join(out), offset_map


def _fallback_dependency_phrase(concept: object, *, skill_name: str | None = None) -> str | None:
    """Synthesize a readable surface template only when the pattern strictly orders its surface roles."""
    pattern = getattr(concept, "pattern", None)
    roles = getattr(concept, "roles", None)
    if not (getattr(concept, "dependency_only", False) and pattern):
        return None
    if roles:
        branch = pattern.any_of[0] if isinstance(pattern, PatternAlternatives) else pattern
        if isinstance(branch, str):
            order_edges = [
                (left, right)
                for left, label, right in clauses(branch)
                if label in {"<", "<<"} and left in roles and right in roles
            ]
            if order_edges:
                ordered_role_set = {role for edge in order_edges for role in edge}
                order = TopologicalSorter({role: () for role in ordered_role_set})
                for left, right in order_edges:
                    order.add(right, left)
                try:
                    order.prepare()
                except CycleError:
                    order = None
                if order is not None:
                    ordered_roles: list[str] = []
                    strict = True
                    while order.is_active():
                        ready = order.get_ready()
                        if len(ready) != 1:
                            strict = False
                            break
                        (role,) = ready
                        ordered_roles.append(role)
                        order.done(role)
                    if strict and ordered_roles:
                        parts: list[str] = []
                        for role in ordered_roles:
                            value = str(roles[role]).strip()
                            if value.startswith("<") and value.endswith(">"):
                                parts.append(f"<{role.replace('_', ' ').title()}>")
                            else:
                                parts.append(value)
                        return " ".join(parts)
    if skill_name and skill_name.strip():
        return skill_name.strip()
    return None


def _export_concept_phrase_and_offset_map(concept: object, *, skill_name: str | None = None) -> tuple[str, list[int]]:
    display_text = getattr(concept, "display_text", None)
    if display_text:
        return _strip_level_prefixes_with_offset_map(str(display_text))
    fallback = _fallback_dependency_phrase(concept, skill_name=skill_name)
    if fallback is not None:
        return fallback, list(range(len(fallback) + 1))
    return _strip_level_prefixes_with_offset_map(str(getattr(concept, "text", "")))


def _export_concept_sense(concept: object) -> str | None:
    """Preserve sense and surface whole-concept `without:` exclusions concisely."""
    sense = getattr(concept, "sense", None)
    pattern = getattr(concept, "pattern", None)
    if not pattern:
        return sense
    branches = pattern.any_of if isinstance(pattern, PatternAlternatives) else (pattern,)
    exclusions: list[str] = []
    for branch in branches:
        if not isinstance(branch, str):
            continue
        for _head, rel, target in negative_clauses(branch):
            target_clean = target.strip()
            if target_clean == "_":
                rel_names = [r.strip() for r in rel.split("|") if r.strip()]
                if any(r.startswith("aux") for r in rel_names):
                    note = "without auxiliary"
                elif any(r == "det" for r in rel_names):
                    note = "without determiner"
                else:
                    note = f"without {'/'.join(rel_names)}"
            else:
                note = f"without {target_clean}"
            if note not in exclusions:
                exclusions.append(note)
    if not exclusions:
        return sense
    exclusion_text = "; ".join(exclusions)
    if not sense:
        return exclusion_text
    lower_sense = sense.lower()
    if any(token in lower_sense for token in ("without", "affirmative", "negat", "not/n't", "exclude", "ohne", "sans")):
        return sense
    return f"{sense} ({exclusion_text})"


def course_inventory_payload(context: LevelContext | CompiledLevel) -> dict[str, object]:
    inventory = context.target_inventory
    level_dir = getattr(context, "level_dir", None)
    try:
        implicit_level = level_dir is not None and infer_target_from_path(level_dir).metadata.level_axis == "implicit"
    except ValueError:
        implicit_level = False
    concept_catalog = _target_concept_catalog(context)

    def component_payload(concept_key: str, offset_map: list[int]) -> dict[str, object]:
        parts = concept_catalog[f"concept:{concept_key}"].get("components") or []
        return (
            {
                "components": [
                    {
                        "key": str(part["ref"]).removeprefix("concept:"),
                        "start": offset_map[int(part["start"])],
                        "end": offset_map[int(part["end"])],
                    }
                    for part in parts
                ]
            }
            if parts
            else {}
        )

    is_library_backed = inventory.concept_levels is not None

    # Map each concept ref (concept:<key>) to the referenced semantic/grammatical provider
    # Concept Set names it provides via ProviderGraph (resolving transitive `includes` like
    # FrequencyAdverb -> concept:often) without leaking unrelated topic-set hashes.
    from openl2.courses.construction_providers import ProviderGraph

    referenced_provider_names: set[str] = set()
    all_inventory_concepts = [*inventory.concepts, *(c for s in inventory.skills for c in s.concepts)]
    for _concept in all_inventory_concepts:
        _roles = getattr(_concept, "roles", None) or {}
        for _spec in _roles.values():
            if isinstance(_spec, str) and _spec.startswith("<") and _spec.endswith(">"):
                referenced_provider_names.add(_spec[1:-1].split(",", 1)[0].strip().casefold())
        for _slot in re.findall(r"<([^<>]+)>", getattr(_concept, "text", "") or ""):
            referenced_provider_names.add(_slot.split(",", 1)[0].strip().casefold())

    provider_graph = ProviderGraph(inventory, getattr(context, "level", None))
    provider_names_by_ref: dict[str, set[str]] = {}
    known_provider_names: set[str] = set()
    for group_key, group in provider_graph.groups.items():
        if group.name.casefold() not in referenced_provider_names and group_key.casefold() not in referenced_provider_names:
            continue
        known_provider_names.add(group.name)
        for candidate in provider_graph.candidates(group_key):
            provider_names_by_ref.setdefault(candidate.ref, set()).add(group.name)

    def _compute_role_metadata(
        phrase: str,
        pattern: object,
        roles: dict[str, str],
    ) -> tuple[list[str], dict[str, str], dict[str, str]]:
        from openl2.courses.dependency_patterns import (
            PatternAlternatives,
            branch_roles,
            clauses,
            contextual_roles,
            surface_element,
        )

        branches = list(pattern.any_of) if isinstance(pattern, PatternAlternatives) else [str(pattern)]
        branch_role_maps = [branch_roles(branch, roles) for branch in branches]
        parts = re.findall(r"<[^<>]+>|[^\s<>]+", phrase)

        # 1. If OpenL2's contextual_roles() identifies exact surface roles on the primary branch, use them.
        local_roles: list[str] | None = None
        for branch, b_roles in zip(branches, branch_role_maps, strict=True):
            ctx = contextual_roles(phrase, branch, tuple(b_roles.items()))
            if ctx is not None:
                local_roles = list(ctx[0])
                break

        # 2. Compute role ordering from `<` / `<<` clauses across branches.
        def _ordered_roles(candidate_roles: list[str]) -> list[str]:
            if len(candidate_roles) <= 1:
                return list(candidate_roles)
            before: dict[str, set[str]] = {r: set() for r in candidate_roles}
            for branch in branches:
                for left, label, right in clauses(branch):
                    if label in {"<", "<<"} and left in before and right in before:
                        before[right].add(left)
            ordered: list[str] = []
            remaining = list(candidate_roles)
            while remaining:
                ready = [r for r in remaining if not (before[r] - set(ordered))]
                pick = ready[0] if ready else remaining[0]
                ordered.append(pick)
                remaining.remove(pick)
            return ordered

        # Roles present in every branch are core practiced roles; roles only in auxiliary branches
        # (like `predicate` in French avoir passé composé branches) are contextual proving roles.
        common_roles = set(branch_role_maps[0]) if branch_role_maps else set(roles)
        for b_roles in branch_role_maps[1:]:
            common_roles &= set(b_roles)
        candidate_pool = local_roles if local_roles is not None else [r for r in roles if r in common_roles]
        if not candidate_pool:
            candidate_pool = list(roles)

        # 3. Align surface parts in `phrase` to roles to produce explicit slot_roles & surface_roles.
        slot_roles: dict[str, str] = {}
        slot_providers: dict[str, str] = {}
        matched_surface_roles: list[str] = []
        used_roles: set[str] = set()

        def _literal_alts(spec: str) -> set[str]:
            return {alt.strip().casefold().replace("’", "'") for alt in spec.split("/") if alt.strip()}

        # First pass: exact literal / surface_element / role-name matches
        part_role_match: list[str | None] = [None] * len(parts)
        for idx, part in enumerate(parts):
            is_slot = part.startswith("<") and part.endswith(">")
            slot_base = part[1:-1].split(",", 1)[0].strip() if is_slot else None
            chosen: str | None = None
            for r in candidate_pool:
                if r in used_roles:
                    continue
                spec = roles[r]
                if not is_slot:
                    if not spec.startswith("<") and _literal_alts(part) & _literal_alts(spec):
                        chosen = r
                        break
                else:
                    if surface_element(spec) == part or (spec.startswith("<") and spec[1:-1].split(",", 1)[0].strip() == slot_base):
                        chosen = r
                        break
                    if r.casefold() == (slot_base or "").casefold():
                        chosen = r
                        break
            if chosen is not None:
                part_role_match[idx] = chosen
                used_roles.add(chosen)

        # Second pass: assign remaining placeholder parts to remaining candidate roles in pattern order.
        unmatched_roles = _ordered_roles([r for r in candidate_pool if r not in used_roles])
        for idx, part in enumerate(parts):
            if part_role_match[idx] is not None:
                continue
            if part.startswith("<") and part.endswith(">") and unmatched_roles:
                chosen = unmatched_roles.pop(0)
                part_role_match[idx] = chosen
                used_roles.add(chosen)

        for part, role_name in zip(parts, part_role_match, strict=True):
            if role_name is None:
                continue
            if role_name not in matched_surface_roles:
                matched_surface_roles.append(role_name)
            if part.startswith("<") and part.endswith(">"):
                slot_base = part[1:-1].split(",", 1)[0].strip()
                slot_roles[slot_base] = role_name
                if slot_base in known_provider_names:
                    slot_providers[slot_base] = slot_base

        surface_roles = local_roles if local_roles is not None else (matched_surface_roles or list(candidate_pool))
        return surface_roles, slot_roles, slot_providers

    def _matcher_definition(concept: object, *, concept_ref: str, phrase: str) -> dict[str, object] | None:
        pattern = getattr(concept, "pattern", None)
        roles = getattr(concept, "roles", None)
        result = getattr(concept, "result", None)
        provides = sorted(provider_names_by_ref.get(concept_ref, ()))
        if pattern is None and not roles and result is None and not provides:
            return None
        payload: dict[str, object] = {}
        if pattern is not None:
            payload["pattern"] = pattern.model_dump(mode="json") if hasattr(pattern, "model_dump") else pattern
        if roles:
            payload["roles"] = dict(roles)
        if result is not None:
            payload["result"] = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        if provides:
            payload["provides"] = provides
        if pattern is not None and roles:
            surface_roles, slot_roles, slot_providers = _compute_role_metadata(phrase, pattern, dict(roles))
            if surface_roles:
                payload["surface_roles"] = surface_roles
            if slot_roles:
                payload["slot_roles"] = slot_roles
            if slot_providers:
                payload["slot_providers"] = slot_providers
        return payload

    def lexical_item(concept: object) -> dict[str, object]:
        phrase, offset_map = _export_concept_phrase_and_offset_map(concept)
        sense = _export_concept_sense(concept)
        matcher_def = _matcher_definition(concept, concept_ref=f"concept:{concept.key}", phrase=phrase)
        graduated_by = getattr(concept, "graduated_by_skill", None)
        return {
            "key": concept.key,
            "phrase": phrase,
            "sense": sense,
            **({"definition_hash": concept_definition_hash(concept)} if is_library_backed else {}),
            **({"pos": concept.pos} if concept.pos else {}),
            **({"matcher_definition": matcher_def} if matcher_def else {}),
            **({"graduated_by_skill_key": graduated_by} if graduated_by else {}),
            **component_payload(concept.key, offset_map),
        }

    def skill_concept_item(skill_key: str, skill_name: str, concept: object) -> dict[str, object]:
        phrase, offset_map = _export_concept_phrase_and_offset_map(concept, skill_name=skill_name)
        sense = _export_concept_sense(concept)
        full_key = f"{skill_key}.{concept.key}"
        matcher_def = _matcher_definition(concept, concept_ref=f"concept:{full_key}", phrase=phrase)
        return {
            "key": full_key,
            "phrase": phrase,
            **({"definition_hash": concept_definition_hash(concept)} if is_library_backed else {}),
            **({"sense": sense} if sense else {}),
            **({"pos": concept.pos} if concept.pos else {}),
            **({"realizes_concept_key": concept.realizes_concept} if concept.realizes_concept else {}),
            **({"matcher_definition": matcher_def} if matcher_def else {}),
            **component_payload(full_key, offset_map),
        }

    exported_keys: set[str] | None = None
    if is_library_backed:
        # For library-backed courses, export only the course's taught targets
        # plus any supporting definitions referenced in task material,
        # decompositions, realizations, or prerequisites — not the entire
        # shared language dictionary.
        seed_keys: set[str] = {ref.removeprefix("concept:") for ref in getattr(context, "target_teaching_refs", ())}
        seed_keys.update(ref.removeprefix("concept:") for ref in inventory.concept_levels)
        resolver = getattr(context, "concept_resolver", None) or CourseConceptReferenceResolver(inventory)

        # Collect annotation/target refs directly from CompiledLevel.tasks when present
        compiled_tasks = getattr(context, "tasks", None)
        if compiled_tasks:
            for compiled_task in compiled_tasks:
                for ref in getattr(compiled_task, "target_refs", ()):
                    seed_keys.add(str(ref).removeprefix("concept:"))
                for lesson in getattr(compiled_task, "lessons", ()):
                    for ref in getattr(lesson, "target_refs", ()):
                        seed_keys.add(str(ref).removeprefix("concept:"))
                    for ref in getattr(lesson, "concept_refs", ()):
                        seed_keys.add(str(ref).removeprefix("concept:"))
                source_doc = getattr(compiled_task, "source", None)
                if source_doc is not None and hasattr(source_doc, "path") and Path(source_doc.path).is_file():
                    raw_text = Path(source_doc.path).read_text(encoding="utf-8")
                    for match in re.finditer(r"\]\((concept:[^)]+)\)", raw_text):
                        try:
                            seed_keys.add(resolver.resolve(match.group(1)).removeprefix("concept:"))
                        except ValueError:
                            continue

        # Also scan track tasks/*.yaml so LevelContext exports match CompiledLevel exports
        try:
            track_root = infer_target_from_path(context.level_dir).track_root
        except ValueError:
            track_root = context.level_dir
        for task_path in sorted([*track_root.rglob("tasks/*.yaml"), *track_root.rglob("vocab_packs/*.yaml")]):
            if "audits" in task_path.relative_to(track_root).parts:
                continue
            raw_text = task_path.read_text(encoding="utf-8")
            for match in re.finditer(r"\]\((concept:[^)]+)\)", raw_text):
                try:
                    seed_keys.add(resolver.resolve(match.group(1)).removeprefix("concept:"))
                except ValueError:
                    continue
        for vp_order_dir in sorted({p.parent for p in track_root.rglob("vocab_packs.yaml")}):
            for vp in LevelRepository(vp_order_dir).load_level_vocab_packs(required=False).packs:
                for c in vp.document.concepts:
                    seed_keys.add(normalize_course_concept_ref(c.ref).removeprefix("concept:"))
        realizes_by_key = {
            f"{skill.key}.{concept.key}": concept.realizes_concept
            for skill in inventory.skills
            for concept in skill.concepts
            if concept.realizes_concept
        }
        queue = list(seed_keys)
        exported_keys = set()
        while queue:
            key = queue.pop()
            if key in exported_keys:
                continue
            exported_keys.add(key)
            entry = concept_catalog.get(f"concept:{key}")
            if entry:
                for part in entry.get("components") or []:
                    part_key = str(part["ref"]).removeprefix("concept:")
                    if part_key not in exported_keys:
                        queue.append(part_key)
            realized = realizes_by_key.get(key)
            if realized and realized not in exported_keys:
                queue.append(realized)

    def _keep_key(key: str) -> bool:
        return exported_keys is None or key in exported_keys

    exported_skills = []
    for skill in inventory.skills:
        skill_items = [
            skill_concept_item(skill.key, skill.name, concept)
            for concept in skill.concepts
            if _keep_key(f"{skill.key}.{concept.key}")
        ]
        if skill_items:
            exported_skills.append(
                {
                    "key": skill.key,
                    "name": skill.name,
                    "type": skill.type,
                    "concepts": skill_items,
                }
            )

    exported_sets_raw = [
        (concept_set, [k for k in concept_set.concepts if _keep_key(k)])
        for concept_set in inventory.concept_sets
    ]
    exported_sets_raw = [(cs, keys) for cs, keys in exported_sets_raw if keys or exported_keys is None]
    exported_set_keys = {cs.key for cs, _ in exported_sets_raw}

    return {
        "lexical_concepts": [
            lexical_item(concept)
            for concept in inventory.concepts
            if concept.kind == "lexical" and _keep_key(concept.key)
        ],
        "communicative_expression_concepts": [
            lexical_item(concept)
            for concept in inventory.concepts
            if concept.kind == "communicative_expression" and _keep_key(concept.key)
        ],
        "orthography_concepts": [
            {
                "key": concept.key,
                "phrase": concept.text,
                **({"definition_hash": concept_definition_hash(concept)} if is_library_backed else {}),
            }
            for concept in inventory.concepts
            if concept.kind == "orthography" and _keep_key(concept.key)
        ],
        "skills": exported_skills,
        "concept_sets": [
            {
                "key": concept_set.key,
                "level_key": context.level if implicit_level else concept_set.level,
                "name": concept_set.name,
                **({"description": concept_set.description} if concept_set.description else {}),
                **({"skill_key": concept_set.skill} if concept_set.skill else {}),
                "support_only": concept_set.support_only,
                "depends_on_concept_set_keys": [
                    dep for dep in concept_set.prerequisites
                    if dep in exported_set_keys
                ],
                "concept_keys": kept_keys,
            }
            for concept_set, kept_keys in exported_sets_raw
        ],
    }


def collect_annotation_spans(
    nodes: list[str | AnnotationNode],
    offset: int = 0,
    parent_ref: str | None = None,
) -> tuple[list[AnnotationSpan], int]:
    spans: list[AnnotationSpan] = []
    cursor = offset
    for node in nodes:
        if isinstance(node, str):
            cursor += len(node)
            continue

        start = cursor
        child_spans, cursor = collect_annotation_spans(node.children, cursor, node.ref)
        spans.append(AnnotationSpan(ref=node.ref, start=start, end=cursor, parent_ref=parent_ref))
        spans.extend(child_spans)
    return spans, cursor


def resolve_task_material_content_text(value: dict, *, context: str) -> str:
    resolved = resolve_task_material_text_fields(
        value.get("text"),
        value.get("annotated_text"),
        context=context,
    )
    if resolved.errors:
        messages = "; ".join(error.message for error in resolved.errors)
        raise ValueError(f"{context}: {messages}")
    return resolved.plain_text


def resolve_task_material_phrase_text(
    text: str | None,
    annotated_text: str | None,
    *,
    context: str,
) -> str:
    if annotated_text is not None:
        return resolve_task_material_content_text(
            {"text": text, "annotated_text": annotated_text},
            context=context,
        )
    if text is not None and text.strip():
        return text.strip()
    raise ValueError(f"{context}: text or annotated_text must be a non-empty string")


def _ordered_task_sources(context: LevelContext | CompiledLevel) -> tuple[TaskSource, ...]:
    if isinstance(context, CompiledLevel):
        return tuple(task.task_source for task in context.tasks)
    repository = LevelRepository(context.level_dir)
    if not repository.tasks_path.is_file():
        return ()
    return repository.load_level_tasks(required=False).tasks


def _compiled_task_for_source(
    context: LevelContext | CompiledLevel,
    source: TaskSource,
    concept_catalog: ConceptCatalog,
) -> CompiledTask:
    if isinstance(context, CompiledLevel):
        return context.task_by_id[source.task_id]
    sources = list(LevelRepository(context.level_dir).load_level_tasks().tasks)
    sources = [source if item.task_id == source.task_id else item for item in sources]
    return compile_task_export(context, source, concept_catalog, prior_teaching=prior_teaching_by_lesson(sources))


def _task_scenarios_source_key(source: TaskSource) -> str:
    return f"{source.task_id}:scenarios"


def _task_lesson_source_key(source: TaskSource, lesson: TaskLesson) -> str:
    if lesson.type in {"listening", "video", "writing", "reading"}:
        return f"{source.task_id}#{lesson.type}:{lesson.name}"
    return f"{source.task_id}#{lesson.type}"


def _task_role_play_source_key(source: TaskSource) -> str:
    return f"{source.task_id}:role-play"


def _task_scenario_source_key(source: TaskSource, scenario: TaskScenario, scenario_index: int) -> str:
    scenario_id = scenario.id or f"S{scenario_index:03d}"
    return f"{_task_scenarios_source_key(source)}:{scenario_id}"


def _task_exercises_title(source: TaskSource) -> str:
    if source.document.outcome.strip():
        return source.document.outcome.strip()
    return f"BackgroundJob {source.index} exercises"


def _task_scenarios_title(source: TaskSource, scenarios: list[TaskScenario]) -> str:
    if len(scenarios) == 1 and scenarios[0].title.strip():
        return scenarios[0].title.strip()
    if source.document.outcome.strip():
        return source.document.outcome.strip()
    return f"BackgroundJob {source.index} scenarios"


def _task_lesson_title(source: TaskSource, lesson: TaskLesson) -> str:
    if lesson.type == "core":
        return lesson.title
    if lesson.type == "perform":
        return lesson.scenario.title.strip() or source.document.outcome.strip() or f"BackgroundJob {source.index} performance"
    if lesson.type == "role_play":
        return lesson.role_play.title
    if lesson.type in {"listening", "video", "writing", "reading"}:
        return lesson.title or lesson.name
    raise ValueError(f"Unsupported lesson type: {lesson.type}")


def _text_field_annotation_refs(
    text: str | None,
    annotated_text: str | None,
    *,
    context: str,
    optional: bool = False,
) -> list[str]:
    if optional and text is None and annotated_text is None:
        return []

    resolved = resolve_task_material_text_fields(text, annotated_text, context=context)
    if resolved.errors:
        messages = "; ".join(error.message for error in resolved.errors)
        raise ValueError(f"{context}: {messages}")

    spans, _end = collect_annotation_spans(resolved.nodes)
    return [span.ref for span in spans]


def _task_exercise_template_source_key(source_key_prefix: str, exercise: TaskExercise, exercise_index: int) -> str:
    exercise_id = exercise.id or f"EX{exercise_index:03d}"
    return f"{source_key_prefix}:exercises:{exercise_id}"


def _task_exercise_context(source: TaskSource | VocabPackSource, exercise: TaskExercise, exercise_index: int) -> str:
    exercise_id = exercise.id or f"EX{exercise_index:03d}"
    label = getattr(source, "task_id", None) or getattr(source, "pack_id", "")
    return f"BackgroundJob {label} exercise {exercise_id}"


def _is_learner_turn(turn: TaskScriptTurn) -> bool:
    return turn.role.strip().lower() == "learner"




def _task_exercise_target_text_and_spans(
    exercise: TaskExercise,
    *,
    context: str,
) -> tuple[str, str, list[AnnotationSpan]]:
    resolved = resolve_task_material_text_fields(
        exercise.text,
        exercise.annotated_text,
        context=context,
    )
    if resolved.errors:
        messages = "; ".join(error.message for error in resolved.errors)
        raise ValueError(f"{context}: {messages}")
    spans, _end = collect_annotation_spans(resolved.nodes)
    for occurrence in exercise.concept_occurrences:
        resolve_occurrence(resolved.nodes, occurrence)
        spans.append(AnnotationSpan(ref=occurrence.concept_ref, start=occurrence.segments[0].start, end=occurrence.segments[-1].end))
    return resolved.plain_text, resolved.annotated_text, spans


def _turn_phrase_text(turn: TaskScriptTurn, *, context: str) -> str:
    if _is_narrator_turn(turn):
        return resolve_task_material_phrase_text(turn.text, turn.annotated_text, context=context)
    if turn.text is not None or turn.annotated_text is not None:
        return resolve_task_material_phrase_text(turn.text, turn.annotated_text, context=context)
    if turn.expect is not None or turn.expect_annotated_text is not None:
        return resolve_task_material_content_text(
            {"text": turn.expect, "annotated_text": turn.expect_annotated_text},
            context=f"{context} expect",
        )
    raise ValueError(f"{context}: script turn must include text, annotated_text, expect, or expect_annotated_text")


def _scenario_learner_turn_expect_text(turn: TaskScriptTurn, *, context: str) -> str:
    if turn.expect is not None or turn.expect_annotated_text is not None:
        return resolve_task_material_content_text(
            {"text": turn.expect, "annotated_text": turn.expect_annotated_text},
            context=f"{context} expect",
        )
    raise ValueError(f"{context}: learner scenario turn must include expect or expect_annotated_text")


def _is_narrator_turn(turn: TaskScriptTurn) -> bool:
    return turn.role.strip().lower() == "narrator"


def compile_task_semantic_exercise_templates(
    context: LevelContext | CompiledLevel,
    source: TaskSource,
    exercises: list[TaskExercise],
    concept_catalog: ConceptCatalog,
    *,
    support_policy: dict[str, dict[str, str]] | None = None,
    lesson_concept_refs: set[str] | None = None,
    source_key_prefix: str | None = None,
) -> list[dict]:
    """Compile portable authored material without Jetway storage identifiers."""
    if context.exercise_source == "runtime":
        if exercises:
            raise ValueError("Runtime-provided lessons cannot export authored exercises")
        return []
    source_key_prefix = source_key_prefix or source.task_id
    templates: list[dict] = []
    presentation_units: list[tuple[str, frozenset[str]]] = []
    for exercise_index, exercise in enumerate(exercises, start=1):
        exercise_context = _task_exercise_context(source, exercise, exercise_index)
        plain_text, annotated_text, spans = _task_exercise_target_text_and_spans(exercise, context=exercise_context)
        normalized_refs = {normalize_course_concept_ref(span.ref) for span in spans}
        unknown = normalized_refs - set(concept_catalog)
        if unknown:
            raise ValueError(f"{exercise_context}: annotations reference unknown Concepts {sorted(unknown)}")
        presentation_refs = (
            {normalize_course_concept_ref(ref) for ref in exercise.presentation_concepts} if exercise.type == "presentation" else set()
        )
        available_presentation_refs = set(normalized_refs)
        pending_refs = list(normalized_refs)
        while pending_refs:
            parent_ref = pending_refs.pop()
            for part in (concept_catalog.get(parent_ref) or {}).get("components") or []:
                component_ref = normalize_course_concept_ref(str(part["ref"]))
                if component_ref not in available_presentation_refs:
                    available_presentation_refs.add(component_ref)
                    pending_refs.append(component_ref)
        sentence_level_presentation_refs = {
            ref
            for ref in (presentation_refs - available_presentation_refs)
            if (concept_catalog.get(ref) or {}).get("kind") == "skill"
        }
        missing_presentation_refs = presentation_refs - available_presentation_refs - sentence_level_presentation_refs
        if missing_presentation_refs:
            raise ValueError(
                f"{exercise_context}: presentation Concepts must appear in annotated_text or be declared components of an annotated Concept"
            )
        source_key = _task_exercise_template_source_key(source_key_prefix, exercise, exercise_index)
        primary_refs = presentation_refs or {
            ref
            for ref in normalized_refs
            if (lesson_concept_refs is None or ref in lesson_concept_refs) and not _is_support_only_ref(ref, concept_catalog)
        }
        matching_unit = next(
            (unit for unit in reversed(presentation_units) if primary_refs and primary_refs.issubset(unit[1])),
            None,
        )
        template: dict[str, object] = {
            "source_key": source_key,
            "text": plain_text,
            **({"annotated_text": annotated_text} if annotated_text else {}),
        }
        occurrences = [occurrence.model_dump() for occurrence in exercise.concept_occurrences]
        for ref in sorted(sentence_level_presentation_refs):
            occurrences.append(
                {
                    "concept_ref": ref,
                    "segments": [{"start": 0, "end": len(plain_text), "text": plain_text}],
                }
            )
        if occurrences:
            template["concept_occurrences"] = occurrences
        if presentation_refs:
            template["presentation_concept_keys"] = [ref.removeprefix("concept:") for ref in sorted(presentation_refs)]
            template["type"] = "introduction"
            presentation_units.append((source_key, frozenset(presentation_refs)))
            if exercise.explanation:
                template["explanation"] = exercise.explanation
        elif matching_unit is not None:
            template["learning_unit_source_key"] = matching_unit[0]
        translation_support = _translation_support_for_exercise(exercise, support_policy or {})
        if translation_support:
            template["translation_support"] = translation_support
        templates.append(template)

    if isinstance(source, TaskSource):
        compiled_task = _compiled_task_for_source(context, source, concept_catalog)
        for index, unit in enumerate(resolve_task_introduction_units(compiled_task).units, start=1):
            if unit.origin == IntroductionOrigin.PRESENTATION:
                continue
            introduced_refs = [ref for ref in unit.introduced_refs if lesson_concept_refs is None or ref in lesson_concept_refs]
            if not introduced_refs:
                continue
            templates.append(
                {
                    "source_key": f"{source_key_prefix}:introduction:{index:03d}",
                    "text": unit.text,
                    **({"annotated_text": unit.annotated_text} if unit.annotated_text else {}),
                    **({"concept_occurrences": [item.model_dump(mode="json") for item in unit.concept_occurrences]} if unit.concept_occurrences else {}),
                    "presentation_concept_keys": [ref.removeprefix("concept:") for ref in introduced_refs],
                    "type": "introduction",
                    "translation_support": "full_sentence",
                    **({"explanation": unit.explanation} if unit.explanation else {}),
                }
            )
    return templates


def _translation_support_for_exercise(
    exercise: TaskExercise,
    support_policy: dict[str, dict[str, str]],
) -> str | None:
    if exercise.type not in {"presentation", "utterance"}:
        return None
    policy = support_policy.get(exercise.type)
    return policy.get("translation") if isinstance(policy, dict) else None


def _is_support_only_ref(ref: str, concept_catalog: ConceptCatalog) -> bool:
    entry = concept_catalog.get(ref)
    return bool(entry and entry.get("support_only"))


def _task_exercise_concept_refs(
    source: TaskSource,
    exercises: list[TaskExercise],
    concept_catalog: ConceptCatalog,
) -> list[str]:
    collected_refs: list[str] = []
    for exercise_index, exercise in enumerate(exercises, start=1):
        context = _task_exercise_context(source, exercise, exercise_index)
        if exercise.type == "presentation":
            for concept_ref in (normalize_course_concept_ref(ref) for ref in exercise.presentation_concepts):
                if _is_support_only_ref(concept_ref, concept_catalog):
                    raise ValueError(f"{context}: presentation concept '{concept_ref}' is support-only")
        _plain_text, _annotated_text, spans = _task_exercise_target_text_and_spans(exercise, context=context)
        exercise_refs = [span.ref for span in spans]
        for raw_ref in exercise_refs:
            ref = normalize_course_concept_ref(raw_ref)
            if not _is_support_only_ref(ref, concept_catalog):
                collected_refs.append(ref)
    return list(dict.fromkeys(collected_refs))




def _task_scenario_concept_refs(source: TaskSource, scenarios: list[TaskScenario]) -> list[str]:
    refs: list[str] = []
    study_refs = {concept.ref for concept in source.document.concepts}
    for scenario_index, scenario in enumerate(scenarios, start=1):
        for turn_index, turn in enumerate(scenario.turns, start=1):
            if not _is_learner_turn(turn):
                continue
            turn_context = f"Scenario {_task_scenario_source_key(source, scenario, scenario_index)} turn {turn_index}"
            refs.extend(occurrence.concept_ref for occurrence in turn.concept_occurrences)
            if turn.expect is not None or turn.expect_annotated_text is not None:
                refs.extend(
                    _text_field_annotation_refs(
                        turn.expect,
                        turn.expect_annotated_text,
                        context=f"{turn_context} expect",
                    )
                )
    return list(dict.fromkeys(ref for ref in refs if normalize_course_concept_ref(ref) in study_refs))


def compile_task_scenarios(
    source: TaskSource,
    scenarios: list[TaskScenario],
) -> list[dict]:
    compiled_scenarios: list[dict] = []
    for scenario_index, scenario in enumerate(scenarios, start=1):
        scenario_source_key = _task_scenario_source_key(source, scenario, scenario_index)
        scenario_payload = {
            "title": scenario.title.strip() or _task_scenarios_title(source, [scenario]),
            "source_key": scenario_source_key,
            "setting": scenario.setting,
            "modalities": next(
                (list(lesson.modalities) for lesson in source.document.lessons
                 if lesson.type == "perform" and lesson.scenario == scenario), []
            ),
        }
        scenario_payload["turns"] = [
            (
                {
                    "speaker": turn.role,
                    "role": "learner",
                    "text": _scenario_learner_turn_expect_text(
                        turn,
                        context=f"Scenario {scenario_source_key} turn {turn_index}",
                    ),
                }
                if _is_learner_turn(turn)
                else {
                    "speaker": turn.role,
                    "role": "narrator" if _is_narrator_turn(turn) else "ai",
                    "text": _turn_phrase_text(
                        turn,
                        context=f"Scenario {scenario_source_key} turn {turn_index}",
                    ),
                }
            )
            for turn_index, turn in enumerate(scenario.turns, start=1)
        ]
        compiled_scenarios.append(scenario_payload)
    return compiled_scenarios


def compile_task_role_plays(
    source: TaskSource, role_plays: list[TaskRolePlay], *, cefr_level: str | None = None,
) -> list[dict]:
    return [
        {
            "source_key": _task_role_play_source_key(source),
            "title": role_play.title,
            "setting": role_play.setting,
            **({"partner_instructions": role_play.partner_instructions} if role_play.partner_instructions else {}),
            "character_name": role_play.character_name,
            "character_role": role_play.character_role,
            "character_gender": role_play.character_gender,
            **({"role_play_register": role_play.role_play_register} if role_play.role_play_register else {}),
            "opening_question": role_play.opening_question,
            "goals": role_play.goals,
            "cefr_level": cefr_level,
            # Authored goals and natural closure govern these conversations.
            # Jetway otherwise defaults this field to a five-turn forced ending.
            "minimum_turns": None,
            "modalities": next(
                (list(lesson.modalities) for lesson in source.document.lessons
                 if lesson.type == "role_play" and lesson.role_play == role_play), []
            ),
        }
        for role_play in role_plays
    ]


def _compile_task_lesson_payload(
    context: LevelContext | CompiledLevel,
    source: TaskSource,
    lesson: TaskLesson,
    concept_catalog: ConceptCatalog,
    support_policy: dict[str, dict[str, str]],
    *,
    course_order: int,
) -> dict | None:
    if lesson.type == "reading":
        return {
            "title_language": context.language,
            "title": lesson.title, "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id, "course_order": course_order,
            "introduction": lesson.introduction,
            "concept_keys": [ref.removeprefix("concept:") for ref in sorted(lesson_annotation_refs(lesson))
                if not concept_catalog.get(ref, {}).get("support_only", False)],
            "reading": lesson.runtime_definition(),
        }
    if lesson.type == "writing":
        return {
            "title_language": context.language,
            "title": lesson.title,
            "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id,
            "course_order": course_order,
            "introduction": lesson.introduction,
            "concept_keys": [ref.removeprefix("concept:") for ref in sorted(lesson_annotation_refs(lesson))
                if not concept_catalog.get(ref, {}).get("support_only", False)],
            "writing_prompt": {"title": lesson.title, "prompt": lesson.runtime_prompt(),
                **({"estimated_minutes": lesson.estimated_minutes} if lesson.estimated_minutes is not None else {})},
        }
    if lesson.type == "video":
        return {
            "title_language": context.language,
            "title": lesson.title,
            "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id,
            "course_order": course_order,
            "introduction": lesson.introduction,
            "concept_keys": [],
            "video": {
                "url": lesson.url,
                "comprehension_questions": [question.model_dump() for question in lesson.comprehension_questions],
            },
        }
    if lesson.type == "listening":
        return {
            "title_language": context.language,
            "title": lesson.title,
            "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id,
            "course_order": course_order,
            "introduction": lesson.introduction,
            "concept_keys": [
                ref.removeprefix("concept:")
                for ref in sorted(lesson_annotation_refs(lesson))
                if not concept_catalog.get(ref, {}).get("support_only", False)
            ],
            "listening": {
                "speakers": [speaker.model_dump() for speaker in lesson.speakers],
                "cues": [{"id": cue.id, "speaker": cue.speaker,
                    "text": cue.text if cue.annotated_text is None else resolve_task_material_text_fields(cue.text, cue.annotated_text, context="listening cue").plain_text}
                    for cue in lesson.cues],
                "comprehension_questions": [question.model_dump() for question in lesson.comprehension_questions],
            },
        }
    if lesson.type == "core":
        exercises = list(lesson.exercises)
        target_refs = [normalize_course_concept_ref(concept.ref) for concept in lesson.concepts]
        _task_exercise_concept_refs(source, exercises, concept_catalog)
        payload: dict = {
            "title_language": context.language,
            "title": _task_lesson_title(source, lesson),
            "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id,
            "course_order": course_order,
            "concept_keys": [ref.removeprefix("concept:") for ref in target_refs],
        }
        if lesson.introduction:
            payload["introduction"] = lesson.introduction
        payload["exercise_source"] = context.exercise_source
        payload["exercise_templates"] = compile_task_semantic_exercise_templates(
            context,
            source,
            exercises,
            concept_catalog,
            support_policy=support_policy,
            lesson_concept_refs=set(target_refs),
        )
        return payload

    if lesson.type == "role_play":
        target_refs = list(dict.fromkeys(concept.ref for concept in source.document.concepts))
        payload = {
            "title_language": context.language,
            "title": _task_lesson_title(source, lesson),
            "source_key": _task_lesson_source_key(source, lesson),
            "learning_task_source_key": source.task_id,
            "role_play_source_key": _task_role_play_source_key(source),
            "course_order": course_order,
            "concept_keys": [normalize_course_concept_ref(ref).removeprefix("concept:") for ref in target_refs],
        }
        if lesson.introduction:
            payload["introduction"] = lesson.introduction
        return payload

    scenario = lesson.scenario
    assert scenario is not None
    target_refs = list(dict.fromkeys(concept.ref for concept in source.document.concepts))
    scenario_source_key = _task_scenario_source_key(source, scenario, 1)
    _task_scenario_concept_refs(source, [scenario])
    payload = {
        "title_language": context.language,
        "title": _task_lesson_title(source, lesson),
        "source_key": _task_lesson_source_key(source, lesson),
        "learning_task_source_key": source.task_id,
        "scenario_source_key": scenario_source_key,
        "course_order": course_order,
        "concept_keys": [normalize_course_concept_ref(ref).removeprefix("concept:") for ref in target_refs],
    }
    if lesson.introduction:
        payload["introduction"] = lesson.introduction
    return payload


def _compile_level_lesson_payloads(
    context: LevelContext | CompiledLevel,
    concept_catalog: ConceptCatalog,
    support_policy: dict[str, dict[str, str]],
) -> list[tuple[TaskSource, dict]]:
    compiled: list[tuple[TaskSource, dict]] = []
    for scheduled in compile_lesson_schedule(_ordered_task_sources(context)):
        source = scheduled.source
        lesson = scheduled.lesson
        payload = _compile_task_lesson_payload(
            context,
            source,
            lesson,
            concept_catalog,
            support_policy,
            course_order=scheduled.course_order,
        )
        if payload is not None:
            compiled.append((source, payload))
    return compiled


def collect_level_lessons(
    context: LevelContext | CompiledLevel,
) -> list[dict]:
    base_concept_catalog = _target_concept_catalog(context)
    support_policy = (
        context.support_policy if isinstance(context, CompiledLevel) else LevelRepository(context.level_dir).load_support_policy()
    )
    return [
        payload
        for _, payload in _compile_level_lesson_payloads(
            context,
            base_concept_catalog,
            support_policy,
        )
    ]


def collect_level_learning_tasks(
    context: LevelContext | CompiledLevel,
) -> list[dict]:
    base_concept_catalog = _target_concept_catalog(context)
    support_policy = (
        context.support_policy if isinstance(context, CompiledLevel) else LevelRepository(context.level_dir).load_support_policy()
    )
    sources = _ordered_task_sources(context)
    if not sources:
        return []
    level_label = catalog_level_label(context)
    cefr_level = level_label.upper() if level_label and level_label.upper() in {"A1", "A2", "B1", "B2", "C1", "C2"} else None
    if cefr_level is None:
        cefr_scale = get_framework_scale("cefr")
        if context.proficiency_range is not None and cefr_scale is not None:
            midpoint = (context.proficiency_range[0] + context.proficiency_range[1]) / 2.0
            cefr_level = cefr_scale.score_to_level(midpoint)
        else:
            fw_scale = get_framework_scale(context.framework)
            if fw_scale is not None and cefr_scale is not None:
                midpoint = fw_scale.level_midpoint(context.level)
                if midpoint is not None:
                    cefr_level = cefr_scale.score_to_level(midpoint)
    learning_tasks: list[dict] = []
    learning_tasks_by_id: dict[str, dict] = {}

    for source in sources:
        outcome = source.document.outcome.strip() or None
        task_concepts = [normalize_course_concept_ref(concept.ref).removeprefix("concept:") for concept in source.document.concepts]
        task_payload: dict = {
            "source_key": source.task_id,
            "source_system": "openl2",
            "title": outcome or f"BackgroundJob {source.index}",
            "outcome": outcome,
            "task_kind": "outcome" if outcome else "concept_learning",
            "task_register": source.document.register_,
            "level": level_label,
            "concept_keys": task_concepts,
            "scenarios": compile_task_scenarios(source, list(source.document.scenarios)),
            "media": [{**item.model_dump(exclude_none=True), "title_language": context.language} for item in source.document.media],
            "lessons": [],
        }
        role_plays = compile_task_role_plays(source, list(source.document.role_plays), cefr_level=cefr_level)
        if role_plays:
            task_payload["role_plays"] = role_plays

        learning_tasks.append(task_payload)
        learning_tasks_by_id[source.task_id] = task_payload

    for source, lesson_payload in _compile_level_lesson_payloads(
        context,
        base_concept_catalog,
        support_policy,
    ):
        task_payload = learning_tasks_by_id[source.task_id]
        task_payload["lessons"].append(lesson_payload)
        # Listening can revisit concepts taught by earlier tasks. Jetway's task
        # inventory must include those lesson references as well as new targets.
        for concept_key in lesson_payload.get("concept_keys", []):
            if concept_key not in task_payload["concept_keys"]:
                task_payload["concept_keys"].append(concept_key)

    return learning_tasks


def collect_level_vocab_packs(
    context: LevelContext | CompiledLevel,
) -> list[dict]:
    repository = LevelRepository(context.level_dir)
    loaded = repository.load_level_vocab_packs(required=False)
    if not loaded.packs:
        return []
    base_concept_catalog = _target_concept_catalog(context)
    support_policy = (
        context.support_policy if isinstance(context, CompiledLevel) else repository.load_support_policy()
    )
    packs: list[dict] = []
    for pack_order, pack_source in enumerate(loaded.packs, start=1):
        doc = pack_source.document
        target_refs = [normalize_course_concept_ref(c.ref) for c in doc.concepts]
        templates = compile_task_semantic_exercise_templates(
            context,
            pack_source,
            list(doc.exercises),
            base_concept_catalog,
            support_policy=support_policy,
            lesson_concept_refs=set(target_refs),
            source_key_prefix=doc.pack,
        )
        pack_payload: dict = {
            "source_key": doc.pack,
            "title": doc.title,
            "title_language": context.language,
            "topic": doc.topic,
            "category": doc.category,
            "priority": doc.priority,
            "after_task_source_key": doc.after_task,
            "pack_order": pack_order,
            "concept_keys": [ref.removeprefix("concept:") for ref in target_refs],
            "exercise_source": context.exercise_source,
            "exercise_templates": templates,
        }
        if doc.introduction:
            pack_payload["introduction"] = doc.introduction
        if doc.slot_refs:
            pack_payload["slot_refs"] = list(doc.slot_refs)
        packs.append(pack_payload)
    return packs


def lesson_upload_summary(lessons: list[dict]) -> str:
    if not lessons:
        return "0 lessons"

    exercise_template_count = 0
    script_turn_count = 0
    for lesson in lessons:
        exercise_template_count += len(lesson.get("exercise_templates") or [])
        script_turn_count += len(lesson.get("turns") or [])

    detail = _count_label(len(lessons), "lesson")
    extras: list[str] = []
    if exercise_template_count:
        extras.append(_count_label(exercise_template_count, "exercise template"))
    if script_turn_count:
        extras.append(_count_label(script_turn_count, "script turn"))
    if extras:
        detail = f"{detail}; {', '.join(extras)}"
    return detail


def default_course_title(context: LevelContext) -> str:
    framework = get_framework(context.framework, courses_root=find_course_root(context.level_dir).parent)
    framework_name = str(framework.raw.get("name") or context.framework).strip()
    level_label = context.level.upper()
    if framework.single_language is None:
        return f"{framework_name} {level_label} ({context.language})"
    return f"{framework_name} {level_label}"


def _headers(token: str, *, token_prefix: str = "Token") -> dict[str, str]:
    return {"Authorization": f"{token_prefix} {token}"}


def default_catalog_course_title(context: LevelContext) -> str:
    target = infer_target_from_path(context.level_dir)
    title = str(target.metadata.name or target.metadata.course_id).strip()
    if target.metadata.track_axis == EXPLICIT_AXIS and target.track:
        language_name = LANGUAGE_NAMES.get(target.language, target.language)
        return f"{title} ({language_name})"
    return title


def catalog_level_label(context: LevelContext | CompiledLevel) -> str | None:
    """Implicit level identifiers organize source files, not learner levels."""
    target = infer_target_from_path(context.level_dir)
    return context.level.upper() if target.metadata.level_axis == EXPLICIT_AXIS else None


def course_source_key(context: LevelContext) -> str:
    target = infer_target_from_path(context.level_dir)
    parts = [target.metadata.course_id or target.metadata.framework_id]
    if target.track:
        parts.append(target.track)
    return ".".join(str(part).strip() for part in parts if str(part).strip())


def course_level_order(context: LevelContext) -> tuple[int, bool]:
    course = CourseWorkspace.from_level(context.level_dir, language=context.language)
    level_names = course.level_names
    key = context.level.lower()
    try:
        order = level_names.index(key)
    except ValueError:
        order = 0
    return order, len(level_names) > 1


def _response_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if detail:
            return str(detail)
    if isinstance(payload, str) and payload.strip():
        return payload.strip()

    text = response.text.strip()
    if not text:
        return ""
    return text[:500]


def _raise_for_status(response: httpx.Response, *, action: str) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        detail = _response_error_detail(response)
        message = f"{action} failed: HTTP {response.status_code} {response.reason_phrase}"
        if detail:
            message = f"{message}: {detail}"
        raise ValueError(message) from error


class _PublishedCourse(BaseModel):
    id: int
    title: str
    slug: str | None = None


class _PublishMediaWarning(BaseModel):
    task_source_key: str
    message: str
    url: str
    error_code: str
    retryable: bool


class _PublishedSource(BaseModel):
    course: _PublishedCourse
    media_warnings: list[_PublishMediaWarning] = Field(default_factory=list)


class _ImportJobStatus(BaseModel):
    job_id: int
    status: Literal["QUEUED", "RUNNING", "RETRYING", "COMPLETED", "FAILED"]
    result: _PublishedSource | None = None
    error: str | None = None


def _import_job_request(
    client: httpx.Client, method: str, url: str, *, headers: dict[str, str], payload: dict | None = None
) -> httpx.Response:
    for attempt in range(3):
        try:
            response = client.request(method, url, json=payload, headers=headers)
            if response.status_code < 500 or attempt == 2:
                return response
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(attempt + 1)
    raise AssertionError("Unreachable import retry state")


def publish_course_source(
    api_base_url: str,
    token: str,
    source_system: str,
    source_key: str,
    payload: dict,
    *,
    token_prefix: str = "Token",
    progress: ProgressCallback | None = None,
) -> dict:
    base_url = api_base_url.rstrip("/")
    url = f"{base_url}/api/course-import-jobs/{quote(source_system, safe='')}/{quote(source_key, safe='')}"
    headers = _headers(token, token_prefix=token_prefix)
    submission_headers = {**headers, "Idempotency-Key": str(uuid4())}
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        try:
            response = _import_job_request(client, "POST", url, payload=payload, headers=submission_headers)
        except httpx.TransportError as error:
            raise ValueError(
                f"Could not confirm import submission (idempotency key {submission_headers['Idempotency-Key']}): {error}"
            ) from error
        if response.status_code in {404, 405}:
            raise ValueError("Jetway does not support queued course publication yet. Deploy the API update before publishing.")
        _raise_for_status(response, action="Submit Jetway course import")
        job = _ImportJobStatus.model_validate(response.json())
        job_url = f"{base_url}/api/course-import-jobs/{job.job_id}"
        _emit_progress(progress, f"Import job {job.job_id} accepted. Status: {job_url}")
        started = time.monotonic()
        reported_at = started
        last_status = None
        while True:
            if job.status != last_status or time.monotonic() - reported_at >= 30:
                _emit_progress(progress, f"Import job {job.job_id}: {job.status.lower()} ({time.monotonic() - started:.0f}s).")
                last_status = job.status
                reported_at = time.monotonic()
            if job.status == "COMPLETED":
                if job.result is None:
                    raise ValueError(f"Import job {job.job_id} completed without a publication result")
                return job.result.model_dump()
            if job.status == "FAILED":
                raise ValueError(f"Import job {job.job_id} failed: {job.error or 'No error details returned'}")
            if time.monotonic() - started >= 1800:
                raise ValueError(f"Stopped waiting after 30 minutes. Import job {job.job_id} may still be running; check {job_url}")
            time.sleep(2)
            try:
                response = _import_job_request(client, "GET", job_url, headers=headers)
            except httpx.TransportError as error:
                raise ValueError(f"Lost contact with import job {job.job_id}; it may still be running. Check {job_url}") from error
            _raise_for_status(response, action=f"Read import job {job.job_id} at {job_url}; the job may still be running")
            job = _ImportJobStatus.model_validate(response.json())


def _resolve_jetway_auth(
    api_base_url: str,
    *,
    token: str | None,
    progress: ProgressCallback | None = None,
) -> tuple[str, str]:
    if token:
        return token, "Token"

    env_token = os.environ.get("JETWAY_API_TOKEN")
    if env_token:
        return env_token, "Token"

    from openl2.plugins.jetway.auth import get_access_token

    access_token = get_access_token(api_base_url, progress=progress)
    if access_token:
        return access_token, "Bearer"

    raise ValueError("No Jetway login found. Run `openl2 jetway login --jetway-url ...`, pass --token, or set JETWAY_API_TOKEN.")


def _is_explicit_level_publish_path(path: Path) -> bool:
    resolved = Path(path).resolve()
    if (resolved / "course.yaml").is_file():
        return False
    try:
        target = infer_target_from_path(resolved)
    except ValueError:
        return False
    return resolved == target.level_root and target.level_root != target.track_root


def _validate_course_publish_path(course_dir: Path) -> None:
    resolved = Path(course_dir).resolve()
    if _is_explicit_level_publish_path(resolved):
        raise ValueError(f"{course_dir} identifies a level; pass the course or track root instead.")

    try:
        course_root = find_course_root(resolved)
    except ValueError:
        return

    metadata = load_course_metadata(course_root, required=False)
    if metadata.track_axis == EXPLICIT_AXIS and resolved == course_root:
        tracks = ", ".join(child.name for child in sorted(course_root.iterdir(), key=lambda child: child.name) if child.is_dir())
        suffix = f" Available tracks: {tracks}." if tracks else ""
        raise ValueError(f"{course_dir} is a multi-language course root; pass one track root instead.{suffix}")


def _validate_publication_readiness(
    workspace: CourseWorkspace, *, progress: ProgressCallback | None = None, levels: set[str] | None = None,
) -> None:
    issues: list[ValidationIssue] = sort_issues(
        [
            *(issue for issue in workspace.issues(scope="all", include_persisted_audits=False)
              if levels is None or not issue.level or issue.level in levels),
            *publication_readiness_issues(workspace.course_dir, levels=levels),
        ]
    )
    warnings = [issue for issue in issues if issue.severity == Severity.WARN]
    warning_counts: dict[str, int] = {}
    for issue in warnings:
        warning_counts[issue.rule] = warning_counts.get(issue.rule, 0) + 1
        if warning_counts[issue.rule] <= 3:
            _emit_progress(progress, f"Publication warning: {issue.rule}: {issue.message} ({issue.location})")
    for rule, count in warning_counts.items():
        if count > 3:
            _emit_progress(progress, f"Publication warning: {rule}: {count} findings total; showing 3. Run course validation for details.")
    blockers = [issue for issue in issues if issue.severity == Severity.ERROR]
    if not blockers:
        return
    sample = "; ".join(f"{issue.rule}: {issue.message} ({issue.location})" for issue in blockers[:5])
    suffix = f"; plus {len(blockers) - 5} more" if len(blockers) > 5 else ""
    raise ValueError(f"Course is not publication-ready: {sample}{suffix}")


def _merge_course_inventory_payloads(payloads: list[dict[str, object]]) -> dict[str, object]:
    merged: dict[str, object] = {
        "lexical_concepts": [],
        "communicative_expression_concepts": [],
        "orthography_concepts": [],
        "skills": [],
        "concept_sets": [],
    }
    for field in merged:
        by_key: dict[str, dict] = {}
        for payload in payloads:
            for item in payload.get(field, []):
                item = dict(item)
                key = str(item["key"])
                previous = by_key.get(key)
                if previous is None:
                    by_key[key] = item
                    continue
                if field == "skills":
                    concepts = {concept["key"]: dict(concept) for concept in previous.get("concepts", [])}
                    for concept in item.get("concepts", []):
                        if concept["key"] in concepts and concepts[concept["key"]] != concept:
                            raise ValueError(f"Conflicting Skill Concept {concept['key']!r} across Course levels")
                        concepts[concept["key"]] = dict(concept)
                    comparable = {**previous, "concepts": []}
                    if comparable != {**item, "concepts": []}:
                        raise ValueError(f"Conflicting Skill {key!r} across Course levels")
                    previous["concepts"] = list(concepts.values())
                elif field == "concept_sets":
                    for list_field in ("concept_keys", "depends_on_concept_set_keys"):
                        previous[list_field] = list(dict.fromkeys([*previous.get(list_field, []), *item.get(list_field, [])]))
                    comparable = {**previous, "concept_keys": [], "depends_on_concept_set_keys": []}
                    if comparable != {**item, "concept_keys": [], "depends_on_concept_set_keys": []}:
                        raise ValueError(f"Conflicting Concept Set {key!r} across Course levels")
                elif previous != item:
                    raise ValueError(f"Conflicting {field} item {key!r} across Course levels")
        merged[field] = list(by_key.values())
    return merged


def _publish_contexts_to_jetway(
    contexts: list[LevelContext],
    *,
    course_title: str | None,
    api_base_url: str,
    token: str,
    token_prefix: str,
    official: bool,
    visibility: str,
    progress: ProgressCallback | None,
    local_preview_through: str | None = None,
    isolate_preview_inventory: bool = False,
) -> tuple[JetwayCourseRegistrationResult, ...]:
    compiled = [compile_level_export(context, required_tasks=False) for context in contexts]
    first_context = contexts[0]
    resolved_title = course_title or default_catalog_course_title(first_context)
    source_keys = {course_source_key(context) for context in contexts}
    if len(source_keys) != 1:
        raise ValueError("Course levels do not share one OpenL2 source key")
    source_key = source_keys.pop()
    source_system = "openl2"
    if local_preview_through is not None:
        # Preview Skills must not reuse or revise legacy canonical identities.
        # The importer resolves Skill provenance using the import source system.
        source_system = f"openl2-local-preview:{source_key}"
        source_key = f"{source_key}.local-preview-through-{local_preview_through}"
        resolved_title = f"{resolved_title} (Local preview through {local_preview_through.upper()})"
    level_payloads: list[dict] = []
    metrics: list[tuple[LevelContext, list[dict], list[dict]]] = []
    published_compiled: list[CompiledLevel] = []
    for context, compiled_level in zip(contexts, compiled, strict=True):
        learning_tasks = collect_level_learning_tasks(compiled_level)
        if not learning_tasks:
            _emit_progress(progress, f"Skipping {context.level.upper()}: no authored learning tasks yet.")
            continue
        vocab_packs = collect_level_vocab_packs(compiled_level)
        lessons = [lesson for task in learning_tasks for lesson in task.get("lessons") or []]
        exit_criteria = LevelRepository(context.level_dir).load_exit_criteria()
        level_label = catalog_level_label(context)
        level_payloads.append(
            {
                "key": context.level.lower(),
                "title": str(exit_criteria.get("title") or level_label or resolved_title).strip(),
                "level": level_label,
                "description": str(exit_criteria.get("summary") or "").strip() or None,
                "learning_tasks": learning_tasks,
                **({"vocab_packs": vocab_packs} if vocab_packs else {}),
            }
        )
        metrics.append((context, learning_tasks, lessons))
        published_compiled.append(compiled_level)
        _emit_progress(
            progress,
            f"Compiled {context.level.upper()}: {_count_label(len(learning_tasks), 'learning task')} and {lesson_upload_summary(lessons)}.",
        )
    if not level_payloads:
        raise ValueError("Course has no authored learning tasks to publish")
    payload = {
        "schema_version": 1,
        "title": resolved_title,
        "description": infer_target_from_path(first_context.level_dir).metadata.description or None,
        "language": first_context.language,
        "instruction_language": first_context.instruction_language,
        "level": level_payloads[0]["level"] if len(metrics) == 1 else None,
        "official": official,
        "visibility": visibility,
        "inventory": _merge_course_inventory_payloads([course_inventory_payload(item) for item in compiled]),
        "levels": level_payloads,
    }
    if local_preview_through is not None:
        # Keep reference definitions intact, but do not assign unused inventory to
        # levels absent from this separate preview. Authored ownership is unchanged.
        published_levels = {level["key"] for level in level_payloads}
        for group in payload["inventory"]["concept_sets"]:
            if group.get("level_key") not in published_levels:
                group["level_key"] = None
    if isolate_preview_inventory:
        # Inventory changes create a separate private snapshot; task-only edits
        # retain its identities and update the same preview Course. Authored keys
        # and all references stay intact: the API scopes Skills by source_system.
        inventory_hash = hashlib.sha256(
            json.dumps(payload["inventory"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        source_system = f"{source_system}:inventory:{inventory_hash}"
        source_key = f"{source_key}.inventory-{inventory_hash}"
        _emit_progress(progress, f"Isolated local preview inventory: {inventory_hash}")
    _emit_progress(progress, f"Publishing complete Course source '{resolved_title}' (source_key={source_key}).")
    response = publish_course_source(
        api_base_url,
        token,
        source_system,
        source_key,
        payload,
        token_prefix=token_prefix,
        progress=progress,
    )
    published_course = response["course"]
    course_id = int(published_course["id"])
    course_slug = published_course.get("slug")
    course_url = (
        f"{api_base_url.rstrip('/')}/courses/{quote(first_context.language, safe='')}/"
        f"{quote(str(course_slug), safe='')}/{'levels' if len(metrics) > 1 else 'lessons'}"
        if course_slug
        else None
    )
    warnings = response.get("media_warnings") or []
    for warning in warnings:
        _emit_progress(progress, f"Media warning for task {warning.get('task_source_key')}: {warning.get('message')}")
    return tuple(
        JetwayCourseRegistrationResult(
            course_id=course_id,
            course_title=str(published_course.get("title", resolved_title)),
            course_level_title=str(level_payloads[index]["title"]),
            course_level_order=course_level_order(context)[0],
            concept_count=len(collect_level_concepts(compiled_level)),
            lesson_count=len(lessons),
            lesson_introduction_count=sum(1 for lesson in lessons if lesson.get("introduction")),
            media_warnings=tuple(
                warning for warning in warnings if warning.get("task_source_key") in {task["source_key"] for task in learning_tasks}
            ),
            course_url=course_url,
        )
        for index, ((context, learning_tasks, lessons), compiled_level) in enumerate(zip(metrics, published_compiled, strict=True))
    )


def register_course_to_jetway(
    course_dir: Path,
    *,
    course_title: str | None = None,
    api_base_url: str | None = None,
    token: str | None = None,
    official: bool = False,
    visibility: str = "public",
    progress: ProgressCallback | None = None,
    local_preview_through: str | None = None,
    isolate_preview_inventory: bool = False,
) -> JetwayCoursePublishResult:
    api_base_url = api_base_url or os.environ.get("JETWAY_URL") or os.environ.get("JETWAY_API_BASE_URL", "http://localhost:8000")
    if isolate_preview_inventory and (local_preview_through is None or visibility != "private"):
        raise ValueError("Isolated preview inventories require --local-preview-through and --visibility private")
    _validate_course_publish_path(course_dir)
    contexts = resolve_course_contexts(course_dir)
    if not contexts:
        raise ValueError(f"No level directories found in course: {course_dir}")

    selected_levels = None
    if local_preview_through is not None:
        url = urlsplit(api_base_url)
        if url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Level previews require a localhost Jetway destination")
        if official:
            raise ValueError("Local previews cannot be official courses")
        local_preview_through = local_preview_through.lower()
        ordered = sorted(contexts, key=course_level_order)
        selected_index = next((i for i, context in enumerate(ordered) if context.level == local_preview_through), None)
        if selected_index is None:
            raise ValueError(f"Unknown preview level: {local_preview_through}")
        contexts = ordered[:selected_index + 1]
        selected_levels = {context.level for context in contexts}
        visibility = "private"
    _validate_publication_readiness(
        CourseWorkspace(Path(course_dir).resolve()), progress=progress, levels=selected_levels,
    )
    token, token_prefix = _resolve_jetway_auth(api_base_url, token=token, progress=progress)
    _emit_progress(progress, f"Preparing Jetway course registration for {course_dir} with {_count_label(len(contexts), 'level')}.")
    level_results = _publish_contexts_to_jetway(
        list(contexts),
        course_title=course_title,
        api_base_url=api_base_url,
        token=token,
        token_prefix=token_prefix,
        official=official,
        visibility=visibility,
        progress=progress,
        local_preview_through=local_preview_through,
        isolate_preview_inventory=isolate_preview_inventory,
    )
    course_ids = {result.course_id for result in level_results}
    if len(course_ids) != 1:
        raise ValueError(f"{course_dir} resolved to multiple Jetway courses; pass one course track at a time.")
    first = level_results[0]
    return JetwayCoursePublishResult(
        course_id=first.course_id,
        course_title=first.course_title,
        level_results=level_results,
    )
