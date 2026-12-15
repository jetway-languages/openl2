"""Deterministic structural validation for Concept slot boundaries and Vocab Packs."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ..analysis_store import AnalysisStore
from ..construction_providers import ProviderGraph
from ..course_project import STRICT_CLOSURE
from ..derivation_validation import pack_derivation_issues
from ..inventory_models import explicit_support_only_concept_refs
from ..issues import Recommendation, Severity, ValidationIssue
from ..lesson_planning import prior_level_target_refs
from ..preparation import PreparationSession
from ..task_material_text import normalize_course_concept_ref, resolve_task_material_text_fields
from ..vocab_packs import (
    VOCAB_PACK_CONCEPT_MAX,
    VOCAB_PACK_CONCEPT_MIN,
    earliest_valid_after_task,
    iter_vocab_pack_file_paths,
    load_vocab_pack_file,
    load_vocab_pack_order,
    spine_taught_refs_by_task,
    task_spine_annotation_refs,
    vocab_pack_annotation_refs,
    vocab_pack_file_path,
)
from . import register_validator

if TYPE_CHECKING:
    from ..workspace import CourseWorkspace

_SLOT_PLACEHOLDER_RE = re.compile(r"<[^>]+>")


@register_validator(
    "expression-has-slot",
    scopes=("course",),
    description="Rejects communicative_expression Concepts that declare slots or UD dependency patterns.",
)
def check_expression_slot_boundaries(
    course: "CourseWorkspace",
    *,
    language: str,
) -> list[ValidationIssue]:
    del language
    issues: list[ValidationIssue] = []
    try:
        inventory = course.focus_view.context().target_inventory
    except (FileNotFoundError, ValueError):
        return issues
    for concept in inventory.concepts:
        if concept.kind != "communicative_expression":
            continue
        has_slot = bool(_SLOT_PLACEHOLDER_RE.search(concept.text))
        has_pattern = bool(getattr(concept, "pattern", None) or getattr(concept, "roles", None))
        if has_slot or has_pattern:
            issues.append(
                ValidationIssue(
                    severity=Severity.ERROR,
                    rule="expression-has-slot",
                    location=f"concepts.yaml#concept:{concept.key}",
                    level="",
                    message=(
                        f"Communicative expression '{concept.text}' ({concept.key}) declares productive slots or a UD pattern; "
                        "model slot-bearing frames as a construction Skill."
                    ),
                    details={"concept_key": concept.key, "text": concept.text},
                )
            )
    return issues


@register_validator(
    "vocab-packs",
    scopes=("level",),
    description="Validates off-spine Vocab Packs, one-way Spine dependencies, prerequisites, and target kinds.",
)
def check_vocab_packs(
    course: "CourseWorkspace",
    *,
    language: str,
) -> list[ValidationIssue]:
    del language
    issues: list[ValidationIssue] = []
    seen_pack_targets: dict[str, str] = {}
    all_spine_taught: set[str] = set()
    store = AnalysisStore(course.course_dir)

    level_contexts = {}
    level_tasks_by_name = {}
    for level_name, view in course.levels.items():
        try:
            ctx = view.context()
            level_contexts[level_name] = ctx
            loaded_tasks = view.repository().load_level_tasks(required=False)
            level_tasks_by_name[level_name] = loaded_tasks.tasks
        except (FileNotFoundError, ValueError):
            continue
        graph = ProviderGraph(ctx.target_inventory, level_name)
        for source in loaded_tasks.tasks:
            for lesson in source.document.lessons:
                if lesson.type == "core":
                    for concept in lesson.concepts:
                        try:
                            all_spine_taught.add(graph.resolve_ref(concept.ref))
                        except ValueError:
                            all_spine_taught.add(normalize_course_concept_ref(concept.ref))

    for level_name, view in course.levels.items():
        if level_name not in level_contexts:
            continue
        ctx = level_contexts[level_name]
        inventory = ctx.target_inventory
        graph = ProviderGraph(inventory, level_name)
        preparation = PreparationSession(inventory, level_name)
        support_refs = {
            graph.resolve_ref(ref) for ref in explicit_support_only_concept_refs(inventory)
        }
        prior_refs: set[str] = set()
        for raw_ref in prior_level_target_refs(view.level_dir):
            try:
                prior_refs.add(graph.resolve_ref(raw_ref))
            except ValueError:
                prior_refs.add(normalize_course_concept_ref(raw_ref))

        def canonical(ref: str, _graph: ProviderGraph = graph) -> str:
            try:
                return _graph.resolve_ref(ref)
            except ValueError:
                return normalize_course_concept_ref(ref)

        concept_by_ref: dict[str, object] = {f"concept:{c.key}": c for c in inventory.concepts}
        for skill in inventory.skills:
            for sc in skill.concepts:
                concept_by_ref[f"concept:{skill.key}.{sc.key}"] = sc

        ordered_tasks = list(level_tasks_by_name.get(level_name, ()))
        cumulative_spine = spine_taught_refs_by_task(ordered_tasks, inventory=inventory)

        try:
            order = load_vocab_pack_order(view.level_dir, required=False)
        except ValueError as exc:
            issues.append(
                ValidationIssue(
                    severity=Severity.ERROR,
                    rule="vocab-pack-order-invalid",
                    location=str(view.level_dir / "vocab_packs.yaml"),
                    level=level_name,
                    message=str(exc),
                )
            )
            continue

        expected_paths = {vocab_pack_file_path(view.level_dir, pack_id): pack_id for pack_id in order.vocab_packs}
        for disk_path in iter_vocab_pack_file_paths(view.level_dir):
            if disk_path not in expected_paths:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-orphan-file",
                        location=str(disk_path),
                        level=level_name,
                        message=f"Vocab pack file '{disk_path.name}' is not listed in vocab_packs.yaml.",
                    )
                )

        level_pack_target_owners: dict[str, str] = {}
        for pack_id in order.vocab_packs:
            pack_path = vocab_pack_file_path(view.level_dir, pack_id)
            if not pack_path.is_file():
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-missing-file",
                        location=str(view.level_dir / "vocab_packs.yaml"),
                        level=level_name,
                        message=f"vocab_packs.yaml lists '{pack_id}', but '{pack_path.name}' is missing.",
                        details={"pack_id": pack_id},
                    )
                )
                continue
            try:
                doc = load_vocab_pack_file(pack_path)
            except ValueError as exc:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-invalid",
                        location=str(pack_path),
                        level=level_name,
                        message=str(exc),
                        details={"pack_id": pack_id},
                    )
                )
                continue

            if doc.pack != pack_id:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-id-mismatch",
                        location=str(pack_path),
                        level=level_name,
                        message=f"vocab_packs.yaml lists '{pack_id}' but the pack file declares '{doc.pack}'.",
                        details={"expected": pack_id, "actual": doc.pack},
                    )
                )

            if doc.after_task not in cumulative_spine:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-after-task-unknown",
                        location=str(pack_path),
                        level=level_name,
                        message=f"Vocab pack '{pack_id}' references unknown after_task '{doc.after_task}'.",
                        details={"pack_id": pack_id, "after_task": doc.after_task},
                    )
                )

            pack_refs: list[str] = []
            for item in doc.concepts:
                cref = canonical(item.ref)
                pack_refs.append(cref)
                entry = concept_by_ref.get(cref)
                if entry is None:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-unknown-concept",
                            location=str(pack_path),
                            level=level_name,
                            message=f"Vocab pack '{pack_id}' declares unknown Concept '{item.ref}'.",
                            details={"pack_id": pack_id, "concept_ref": item.ref},
                        )
                    )
                    continue
                if cref in support_refs:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-support-only-target",
                            location=str(pack_path),
                            level=level_name,
                            message=f"Vocab pack '{pack_id}' declares support-only Concept '{item.ref}' as a target.",
                            details={"pack_id": pack_id, "concept_ref": item.ref},
                        )
                    )
                kind = getattr(entry, "kind", None)
                if kind not in {"lexical", "communicative_expression"}:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-target-kind",
                            location=str(pack_path),
                            level=level_name,
                            message=(
                                f"Vocab pack target '{item.ref}' has kind '{kind}'; only lexical Concepts and "
                                "slot-free idiomatic communicative expressions belong in Vocab Packs."
                            ),
                            details={"pack_id": pack_id, "concept_ref": item.ref, "kind": kind},
                        )
                    )
                elif kind == "communicative_expression":
                    has_slot = bool(_SLOT_PLACEHOLDER_RE.search(getattr(entry, "text", "")))
                    decomp = getattr(entry, "decomposition", None)
                    idiomatic = bool(getattr(entry, "idiomatic", False))
                    if has_slot or (decomp and not idiomatic):
                        issues.append(
                            ValidationIssue(
                                severity=Severity.ERROR,
                                rule="vocab-pack-target-kind",
                                location=str(pack_path),
                                level=level_name,
                                message=(
                                    f"Communicative expression '{item.ref}' in pack '{pack_id}' has slots or literal "
                                    "non-idiomatic decomposition; only fixed, slot-free pragmatic variants/idioms belong in packs."
                                ),
                                details={"pack_id": pack_id, "concept_ref": item.ref},
                            )
                        )

                if cref in all_spine_taught or cref in prior_refs:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-duplicate-target",
                            location=str(pack_path),
                            level=level_name,
                            message=f"Concept '{item.ref}' in pack '{pack_id}' is already taught on the Task spine.",
                            details={"pack_id": pack_id, "concept_ref": item.ref},
                        )
                    )
                elif cref in seen_pack_targets:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-duplicate-target",
                            location=str(pack_path),
                            level=level_name,
                            message=(
                                f"Concept '{item.ref}' in pack '{pack_id}' is already taught in Vocab Pack '{seen_pack_targets[cref]}'."
                            ),
                            details={"pack_id": pack_id, "concept_ref": item.ref, "other_pack_id": seen_pack_targets[cref]},
                        )
                    )
                else:
                    seen_pack_targets[cref] = pack_id
                    level_pack_target_owners[cref] = pack_id

            distinct_targets = list(dict.fromkeys(pack_refs))
            override = doc.concept_dose_override
            min_targets = override.minimum if override else VOCAB_PACK_CONCEPT_MIN
            max_targets = override.maximum if override else VOCAB_PACK_CONCEPT_MAX
            if len(distinct_targets) > max_targets:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-concept-load",
                        location=str(pack_path),
                        level=level_name,
                        message=(
                            f"Vocab pack '{pack_id}' introduces {len(distinct_targets)} Concepts (maximum {max_targets})."
                        ),
                        details={"pack_id": pack_id, "count": len(distinct_targets), "maximum": max_targets},
                    )
                )
            elif len(distinct_targets) < min_targets:
                issues.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="vocab-pack-concept-load",
                        location=str(pack_path),
                        level=level_name,
                        message=(
                            f"Vocab pack '{pack_id}' introduces only {len(distinct_targets)} Concepts (recommended minimum {min_targets})."
                        ),
                        details={"pack_id": pack_id, "count": len(distinct_targets), "minimum": min_targets},
                    )
                )

            if ctx.exercise_source == "course":
                if not doc.exercises:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-exercises-missing",
                            location=str(pack_path),
                            level=level_name,
                            message=f"Vocab pack '{pack_id}' requires authored exercises when exercise_source is 'course'.",
                            details={"pack_id": pack_id},
                        )
                    )
                for ex_idx, exercise in enumerate(doc.exercises, start=1):
                    pair = resolve_task_material_text_fields(
                        exercise.text,
                        exercise.annotated_text,
                        context=f"{pack_id}.exercises[{ex_idx}]",
                    )
                    if pair.errors or not pair.annotated_text:
                        issues.append(
                            ValidationIssue(
                                severity=Severity.ERROR,
                                rule="vocab-pack-exercise-unannotated",
                                location=f"{pack_path}#exercise:{exercise.id or ex_idx}",
                                level=level_name,
                                message=f"Exercise '{exercise.id or ex_idx}' in pack '{pack_id}' has invalid or missing annotations.",
                                details={"pack_id": pack_id, "exercise_id": exercise.id or str(ex_idx)},
                            )
                        )
                    elif ctx.validation_closure == STRICT_CLOSURE:
                        issues.extend(pack_derivation_issues(
                            ctx, store, preparation.matcher, pack_id, exercise, pair,
                            f"{pack_path}#exercise:{exercise.id or ex_idx}",
                        ))
                annotated_in_pack = {
                    canonical(ref)
                    for ref in vocab_pack_annotation_refs(doc, inventory, level=level_name, _preparation=preparation)
                }
                for target_ref in distinct_targets:
                    if target_ref not in annotated_in_pack:
                        issues.append(
                            ValidationIssue(
                                severity=Severity.ERROR,
                                rule="vocab-pack-target-unpracticed",
                                location=str(pack_path),
                                level=level_name,
                                message=f"Target '{target_ref}' in Vocab Pack '{pack_id}' is never annotated in its exercises.",
                                details={"pack_id": pack_id, "concept_ref": target_ref},
                            )
                        )
            elif doc.exercises:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="vocab-pack-runtime-has-exercises",
                        location=str(pack_path),
                        level=level_name,
                        message=f"Vocab pack '{pack_id}' cannot declare authored exercises when exercise_source is 'runtime'.",
                        details={"pack_id": pack_id},
                    )
                )

            if doc.after_task in cumulative_spine:
                available_at_anchor = cumulative_spine[doc.after_task] | prior_refs | support_refs | set(distinct_targets)
                required_refs = {
                    canonical(ref)
                    for ref in vocab_pack_annotation_refs(doc, inventory, level=level_name, _preparation=preparation)
                }
                for target_ref in distinct_targets:
                    required_refs.update(canonical(req) for req in graph.prerequisite_refs(target_ref))
                unmet = sorted(required_refs - available_at_anchor)
                if unmet:
                    suggested_after = earliest_valid_after_task(
                        doc,
                        ordered_tasks,
                        inventory=inventory,
                        level=level_name,
                        prior_refs=prior_refs,
                        preserve_current_anchor=True,
                    )
                    recs = (
                        (
                            Recommendation(
                                kind="advance-vocab-pack-after-task",
                                description=f"Advance after_task of '{pack_id}' to '{suggested_after}'.",
                                args={"pack_id": pack_id, "after_task": suggested_after},
                            ),
                        )
                        if suggested_after
                        else ()
                    )
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="vocab-pack-unintroduced-prerequisite",
                            location=str(pack_path),
                            level=level_name,
                            message=(
                                f"Vocab pack '{pack_id}' anchored after '{doc.after_task}' uses unintroduced Concept(s): "
                                + ", ".join(unmet[:5])
                            ),
                            details={
                                "pack_id": pack_id,
                                "after_task": doc.after_task,
                                "unintroduced_refs": unmet,
                                **({"suggested_after_task": suggested_after} if suggested_after else {}),
                            },
                            recommendations=recs,
                        )
                    )

        if level_pack_target_owners:
            for source in ordered_tasks:
                used_on_spine = {
                    canonical(ref)
                    for ref in task_spine_annotation_refs(source, inventory, level=level_name, _preparation=preparation)
                }
                for leaked_ref in sorted(used_on_spine & set(level_pack_target_owners)):
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="task-uses-vocab-pack-target",
                            location=str(source.path),
                            level=level_name,
                            message=(
                                f"Spine task '{source.task_id}' uses Concept '{leaked_ref}', which is only introduced in "
                                f"optional Vocab Pack '{level_pack_target_owners[leaked_ref]}'."
                            ),
                            details={
                                "task_id": source.task_id,
                                "concept_ref": leaked_ref,
                                "pack_id": level_pack_target_owners[leaked_ref],
                            },
                        )
                    )

    return issues
