from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
import yaml

from . import audit_checks
from .course_project import infer_target_from_path
from .inventory_storage import _local_concept_paths, _resolve_track_library
from .issues import Severity, ValidationIssue, sort_issues
from .inventory_lifecycle import (
    CourseTargetCoverage,
    InventoryLifecycleIssue,
    check_publication_readiness,
    validate_target_associations,
)
from .target_authoring import (
    load_course_inventory,
    resolve_task_authoring_payload,
)
from .inventory_models import (
    CourseConceptReferenceResolver,
    CourseInventoryAuthoringSource,
    LexicalConcept,
    OrthographyConcept,
    TargetCourseInventory,
    explicit_support_only_concept_refs,
    normalize_identity_part,
)
from .workspace import CourseWorkspace


class TargetCourseValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inventory_refs: set[str] = Field(default_factory=set)
    task_refs: set[str] = Field(default_factory=set)
    mutation_issues: list[InventoryLifecycleIssue] = Field(default_factory=list)
    readiness_issues: list[InventoryLifecycleIssue] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return not any(issue.severity == "error" for issue in self.mutation_issues)


def _issue(code: str, path: str, message: str) -> InventoryLifecycleIssue:
    return InventoryLifecycleIssue(
        code=code,
        authority="mutation_validation",
        severity="error",
        path=path,
        message=message,
    )


def _ordered_task_paths(course_dir: Path, *, levels: set[str] | None = None) -> tuple[list[Path], list[str]]:
    paths: list[Path] = []
    ordered_ids: list[str] = []
    by_id: dict[str, Path] = {}
    for path in sorted(course_dir.rglob("tasks/*.yaml")):
        if "audits" in path.relative_to(course_dir).parts:
            continue
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        task_id = document.get("task")
        if isinstance(task_id, str):
            by_id[task_id] = path
    for order_path in sorted(course_dir.rglob("tasks.yaml")):
        if "audits" in order_path.relative_to(course_dir).parts:
            continue
        if levels is not None and order_path.parent.name not in levels:
            continue
        payload = yaml.safe_load(order_path.read_text(encoding="utf-8")) or {}
        ordered = payload.get("tasks") or []
        if not isinstance(ordered, list):
            continue
        for task_id in ordered:
            if not isinstance(task_id, str):
                continue
            ordered_ids.append(task_id)
            if task_id in by_id:
                paths.append(by_id[task_id])
    return paths, ordered_ids


def validate_target_course(
    course_dir: Path,
    *,
    source: CourseInventoryAuthoringSource | None = None,
    inventory: TargetCourseInventory | None = None,
    resolver: CourseConceptReferenceResolver | None = None,
    levels: set[str] | None = None,
) -> TargetCourseValidationResult:
    """Validate the canonical course inventory and its task references."""
    course_dir = Path(course_dir).resolve()
    source = source or load_course_inventory(course_dir / "concepts.yaml")
    inventory = inventory or source.compile()
    resolver = resolver or CourseConceptReferenceResolver(inventory)
    inventory_refs = {f"concept:{concept.key}" for concept in inventory.concepts} - explicit_support_only_concept_refs(inventory)
    inventory_refs.update(f"concept:{skill.key}.{concept.key}" for skill in inventory.skills for concept in skill.concepts)

    task_refs: set[str] = set()
    mutation_issues: list[InventoryLifecycleIssue] = []
    paths, ordered_ids = _ordered_task_paths(course_dir, levels=levels)
    found_ids: set[str] = set()
    for path in paths:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        try:
            canonical_payload = resolve_task_authoring_payload(payload, resolver)
        except ValueError as exc:
            mutation_issues.append(
                _issue(
                    "course.concept_selector_invalid",
                    str(path.relative_to(course_dir)),
                    str(exc),
                )
            )
            continue
        task_id = canonical_payload.get("task")
        if isinstance(task_id, str):
            found_ids.add(task_id)
        refs = {
            concept["ref"] if isinstance(concept, dict) else concept
            for lesson in canonical_payload.get("lessons") or [] if lesson.get("type") == "core"
            for concept in lesson.get("concepts") or []
        }
        task_refs.update(refs & inventory_refs)
    for missing in sorted(set(ordered_ids) - found_ids):
        mutation_issues.append(_issue("course.task_source_missing", "tasks.yaml", f"Ordered task has no source document: {missing}"))

    lib_info = _resolve_track_library(course_dir)
    if lib_info is not None:
        local_target_refs: set[str] = set()
        for local_path in _local_concept_paths(course_dir):
            local_raw = yaml.safe_load(local_path.read_text(encoding="utf-8")) or {}
            for cs in local_raw.get("concept_sets") or []:
                if not isinstance(cs, dict) or cs.get("support_only"):
                    continue
                for member in cs.get("concepts") or []:
                    if not isinstance(member, dict):
                        continue
                    selector = member.get("id") or member.get("text")
                    if selector:
                        try:
                            local_target_refs.add(resolver.resolve(selector))
                        except ValueError:
                            continue
        syllabus_refs = task_refs | (local_target_refs & inventory_refs)
    else:
        syllabus_refs = inventory_refs

    coverage = CourseTargetCoverage(
        inventory_refs=syllabus_refs,
        task_targets=task_refs,
        lesson_targets=task_refs,
    )
    mutation_issues.extend(validate_target_associations(coverage))
    readiness_issues = check_publication_readiness(coverage)
    levels_with_tasks = {
        path.parent.name for path in course_dir.glob("*/tasks.yaml")
        if (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("tasks")
    }
    for level in sorted({group.level for group in inventory.concept_sets if group.level} - levels_with_tasks):
        if levels is not None and level not in levels:
            continue
        readiness_issues.append(InventoryLifecycleIssue(
            code="course.inventory_level_empty", authority="publication_readiness", severity="error",
            path=f"{level}/concepts.yaml",
            message="Level-owned inventory requires a learning task in that level before publication",
        ))
    for path in paths:
        try:
            target = infer_target_from_path(path)
        except ValueError:
            continue
        if target.metadata.exercise_source_for_track(target.track) != "course":
            continue
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for index, lesson in enumerate(payload.get("lessons") or []):
            if lesson.get("type") == "core" and not lesson.get("exercises"):
                readiness_issues.append(InventoryLifecycleIssue(
                    code="course.lesson_exercises_required", authority="publication_readiness", severity="error",
                    path=f"{path.relative_to(course_dir)}#lessons[{index}]",
                    message="Course-provided instructional lessons require authored exercises before publication",
                ))
    lexical_forms = {normalize_identity_part(concept.text) for concept in inventory.concepts if isinstance(concept, LexicalConcept)}
    for concept in inventory.concepts:
        ref = f"concept:{concept.key}"
        if isinstance(concept, OrthographyConcept) and ref in task_refs and normalize_identity_part(concept.text) not in lexical_forms:
            readiness_issues.append(
                InventoryLifecycleIssue(
                    code="course.orthography_meaning_required",
                    authority="publication_readiness",
                    severity="error",
                    path=ref,
                    message="An explicitly targeted Orthography Concept requires a same-form Lexical Concept for its meaning cue",
                )
            )
    return TargetCourseValidationResult(
        inventory_refs=syllabus_refs,
        task_refs=task_refs,
        mutation_issues=sorted(mutation_issues, key=lambda issue: (issue.code, issue.path)),
        readiness_issues=readiness_issues,
    )


def publication_readiness_issues(
    course_dir: Path,
    *,
    source: CourseInventoryAuthoringSource | None = None,
    inventory: TargetCourseInventory | None = None,
    resolver: CourseConceptReferenceResolver | None = None,
    levels: set[str] | None = None,
    require_audit: bool = False,
) -> list[ValidationIssue]:
    """Return publication-only gaps in the shared validation issue shape."""

    result = validate_target_course(course_dir, source=source, inventory=inventory, resolver=resolver, levels=levels)
    severity = {"error": Severity.ERROR, "warn": Severity.WARN, "info": Severity.INFO}
    issues = [
        ValidationIssue(
            severity=severity[issue.severity],
            rule=issue.code,
            location=issue.path,
            message=issue.message,
            details={"authority": issue.authority},
        )
        for issue in result.readiness_issues
    ]
    if require_audit:
        workspace = CourseWorkspace(Path(course_dir).resolve())
        issues.extend(
            audit_checks.audit_freshness_issues(
                workspace,
                levels=levels,
                pending_severity=Severity.ERROR,
                rule_prefix="course.audit_check_",
                authority="publication_readiness",
            )
        )
        for finding_issue in audit_checks.load_issues(workspace, include_overridden=False):
            if finding_issue.severity != Severity.ERROR:
                continue
            if levels is not None and finding_issue.level and finding_issue.level not in levels:
                continue
            issues.append(
                ValidationIssue(
                    severity=finding_issue.severity,
                    rule=finding_issue.rule,
                    location=finding_issue.location,
                    message=finding_issue.message,
                    details={**(finding_issue.details or {}), "authority": "publication_readiness"},
                    level=finding_issue.level,
                )
            )
    return sort_issues(issues)
