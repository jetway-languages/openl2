"""Strongly-typed, shard-aware MCP tools for shared Language Concept Libraries."""

from __future__ import annotations

import fcntl
import shutil
import tempfile
import threading
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from openl2.courses.annotation_syntax import decomposition_parts
from openl2.courses.construction_providers import SLOTS, ProviderGraph
from openl2.courses.course_project import EXPLICIT_AXIS, course_root_for_id, default_courses_root, load_course_metadata
from openl2.courses.dependency_patterns import PatternAlternatives, check_declaration, ud_pos_constraint
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_models import (
    ConceptKind,
    CourseConceptReferenceResolver,
    PartOfSpeech,
    SkillType,
    TargetCourseInventory,
    skill_key,
)
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.io import load_yaml
from openl2.courses.libraries import (
    LIBRARY_CONSTRUCTIONS_FILENAME,
    ConstructionTemplate,
    default_libraries_root,
    dependent_courses,
    library_concept_files,
    library_revision,
    load_library,
    override_libraries_root,
    resolve_library_dir,
)
from openl2.courses.libraries import (
    validate_library as validate_library_dir,
)
from openl2.courses.repository import write_yaml_atomic
from openl2.courses.target_authoring import document_target_refs, resolve_task_authoring_payload
from openl2.courses.targets import resolve_course
from openl2.languages import require_canonical_study_language_code
from openl2.mcp.payloads import WireModel


class LibraryAnalyzerSummary(WireModel):
    provider: str
    model: str | None = None


class LibraryShardSummary(WireModel):
    shard: str
    concept_set_count: int
    concept_count: int


class LibraryDependentCourse(WireModel):
    course: str
    track: str
    spec: str
    levels: list[str]


class LibraryInspectionResponse(WireModel):
    ok: Literal[True] = True
    language: str
    version: str
    analyzer: LibraryAnalyzerSummary
    description: str
    revision: str
    shard_count: int
    concept_set_count: int
    concept_count: int
    skill_count: int
    shards: list[LibraryShardSummary]
    dependent_courses: list[LibraryDependentCourse]


class LibraryConceptRecord(WireModel):
    id: str
    ref: str
    text: str
    kind: ConceptKind
    sense: str | None = None
    pos: PartOfSpeech | None = None
    aliases: list[str] = Field(default_factory=list)
    shard: str
    concept_set: str
    skill_name: str | None = None
    skill_type: SkillType | None = None
    decomposition: str | None = None
    realizes_concept: str | None = None
    idiomatic: bool | None = None
    frequency_rank: int | None = None
    features: dict[str, str] = Field(default_factory=dict)
    construction: str | None = None
    practice: list[str] = Field(default_factory=list)
    slots: dict[str, str] = Field(default_factory=dict)
    has_pattern: bool = False
    roles: dict[str, str] = Field(default_factory=dict)


class LibrarySearchResponse(WireModel):
    ok: Literal[True] = True
    language: str
    revision: str
    total: int
    offset: int
    limit: int
    returned: int
    has_more: bool
    next_offset: int | None = None
    concepts: list[LibraryConceptRecord]


class LibrarySkillConceptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    sense: str | None = None
    aliases: list[str] | None = None
    decomposition: str | None = None
    realizes_concept: str | None = None
    construction: str | None = None
    pattern: str | PatternAlternatives | None = None
    roles: dict[str, str] | None = None
    practice: list[str] | None = None
    slots: dict[str, str] | None = None
    examples: dict[str, list[str]] | None = None
    specializes: list[str] | None = None
    coverage_anchors: tuple[str, ...] = ()
    explicit_annotation_required: bool = False


class UpsertLibraryConceptOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["upsert_concept"]
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: ConceptKind = "lexical"
    sense: str | None = None
    pos: PartOfSpeech | None = None
    aliases: list[str] | None = None
    decomposition: str | None = None
    realizes_concept: str | None = None
    idiomatic: bool | None = None
    frequency_rank: int | None = None
    features: dict[str, str] | None = None
    construction: str | None = None
    pattern: str | PatternAlternatives | None = None
    roles: dict[str, str] | None = None
    practice: list[str] | None = None
    slots: dict[str, str] | None = None
    examples: dict[str, list[str]] | None = None
    specializes: list[str] | None = None
    coverage_anchors: tuple[str, ...] = ()
    explicit_annotation_required: bool = False
    concept_set: str | None = None
    shard: str | None = None
    skill_type: SkillType | None = None


class UpsertLibrarySkillOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["upsert_skill"]
    skill_id: str | None = Field(default=None, min_length=1)
    name: str = Field(min_length=1)
    skill_type: SkillType
    description: str | None = None
    prerequisites: list[str] | None = None
    concepts: list[LibrarySkillConceptInput] = Field(default_factory=list)
    move_concept_ids: list[str] = Field(default_factory=list)
    shard: str | None = None


class AddLibraryAliasOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["add_alias"]
    id: str = Field(min_length=1)
    aliases: list[str] = Field(min_length=1)


class ReplaceProviderMembersOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["replace_provider_members"]
    name: str = Field(min_length=1)
    concept_ids: list[str] = Field(min_length=1)
    create_if_missing: bool = False


class SetLexicalSupportOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["set_lexical_support"]
    name: str = Field(min_length=1)
    support_only: bool


class ReplaceConstructionPatternOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["replace_construction_pattern"]
    id: str = Field(min_length=1)
    pattern: str | PatternAlternatives


class RetireLibraryConceptOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["retire_concept"]
    id: str = Field(min_length=1)


LibraryOperation = Annotated[
    UpsertLibraryConceptOp | UpsertLibrarySkillOp | AddLibraryAliasOp | RetireLibraryConceptOp
    | ReplaceProviderMembersOp | ReplaceConstructionPatternOp | SetLexicalSupportOp,
    Field(discriminator="op"),
]


class LibraryValidationIssuePayload(WireModel):
    severity: Literal["error", "warning", "info"]
    rule: str
    location: str
    message: str


class LibraryMutationResponse(WireModel):
    ok: bool
    language: str
    revision: str
    changed_shards: list[str] = Field(default_factory=list)
    applied_count: int = 0
    error: str | None = None
    issues: list[LibraryValidationIssuePayload] = Field(default_factory=list)


class DependentCourseCheck(WireModel):
    course: str
    track: str
    level: str
    ok: bool
    error: str | None = None


class LibraryValidationResponse(WireModel):
    ok: bool
    language: str
    version: str | None = None
    revision: str
    error_count: int
    warning_count: int
    issues: list[LibraryValidationIssuePayload]
    dependents_checked: bool = False
    dependent_results: list[DependentCourseCheck] = Field(default_factory=list)


_LIBRARY_LOCKS_GUARD = threading.Lock()
_LIBRARY_LOCKS: dict[Path, threading.Lock] = {}


@contextmanager
def _library_lock(library_dir: Path) -> Iterator[None]:
    """Serialize mutations to a library across both threads and processes."""
    resolved = library_dir.resolve()
    with _LIBRARY_LOCKS_GUARD:
        thread_lock = _LIBRARY_LOCKS.setdefault(resolved, threading.Lock())
    with thread_lock:
        lock_path = resolved / ".library.lock"
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _resolve_library(language: str) -> Path:
    canonical = require_canonical_study_language_code(language)
    libraries_root = default_libraries_root(default_courses_root())
    library_dir, _ = resolve_library_dir(canonical, libraries_root=libraries_root)
    return library_dir


def _lexicon_bucket_letter(text: str, concept_id: str) -> str:
    """Choose the alphabetical lexicon shard letter (a-z) for a lexical concept."""
    candidate = concept_id.strip() or text.strip()
    decomposed = unicodedata.normalize("NFKD", candidate)
    for char in decomposed:
        if "a" <= char.lower() <= "z":
            return char.lower()
    return "other"


def _default_shard_for_concept(library_dir: Path, op: UpsertLibraryConceptOp) -> tuple[str, str]:
    """Return ``(relative_shard_path, default_concept_set_name)``."""
    if op.kind == "lexical":
        if (library_dir / "lexicon.yaml").is_file() and not (library_dir / "lexicon").is_dir():
            return "lexicon.yaml", op.concept_set or "Lexicon"
        letter = _lexicon_bucket_letter(op.text, op.id)
        return f"lexicon/{letter}.yaml", op.concept_set or f"Lexicon ({letter.upper()})"
    if op.kind == "communicative_expression":
        return "expressions.yaml", op.concept_set or "expressions"
    if op.kind == "orthography":
        return "lexicon/orthography.yaml", op.concept_set or "Orthography"
    if op.kind == "skill":
        if not op.skill_type:
            raise ValueError(f"upsert_concept with kind='skill' for {op.id!r} requires skill_type")
        if not op.concept_set:
            raise ValueError(f"upsert_concept with kind='skill' for {op.id!r} requires concept_set (skill name)")
        return f"skills/{op.skill_type}.yaml", op.concept_set
    raise ValueError(f"Unsupported concept kind {op.kind!r}")


def _validate_relative_shard(library_dir: Path, shard: str) -> str:
    rel = shard.strip().replace("\\", "/")
    parts = Path(rel).parts
    if not rel or rel.startswith("/") or ".." in parts or not rel.endswith(".yaml"):
        raise ValueError(f"Invalid library shard path {shard!r}")
    if len(parts) == 1:
        if parts[0] not in {"lexicon.yaml", "expressions.yaml"}:
            raise ValueError(
                f"Top-level shard {shard!r} is not discovered by the library loader; "
                "use lexicon.yaml, expressions.yaml, or a shard directly under lexicon/, skills/, or expressions/."
            )
    elif len(parts) == 2:
        if parts[0] not in {"lexicon", "skills", "expressions"} or parts[1].startswith("."):
            raise ValueError(
                f"Shard {shard!r} must be directly under lexicon/, skills/, or expressions/ (no nested subdirectories)."
            )
    else:
        raise ValueError(
            f"Nested shard path {shard!r} is not discovered by the library loader; "
            "place shards directly under lexicon/, skills/, or expressions/."
        )
    resolved = (library_dir / rel).resolve()
    if library_dir.resolve() not in resolved.parents:
        raise ValueError(f"Shard path escapes library directory: {shard!r}")
    return rel


def _load_shard_doc(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"concept_sets": []}
    raw = load_yaml(path)
    if raw is None:
        return {"concept_sets": []}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    sets = raw.get("concept_sets")
    if sets is None:
        return {**raw, "concept_sets": []}
    if not isinstance(sets, list):
        raise ValueError(f"{path}: concept_sets must be a list")
    return {**raw, "concept_sets": [dict(item) for item in sets]}


_KNOWN_CONCEPT_KEYS = {
    "coverage_anchors",
    "explicit_annotation_required",
    "id",
    "text",
    "kind",
    "sense",
    "pos",
    "aliases",
    "decomposition",
    "realizes_concept",
    "idiomatic",
    "frequency_rank",
    "pattern",
    "construction",
    "features",
    "practice",
    "slots",
    "examples",
    "prerequisites",
    "without",
    "support_only",
}


def _iter_library_records(library_dir: Path) -> list[LibraryConceptRecord]:
    records: list[LibraryConceptRecord] = []
    for shard_path in library_concept_files(library_dir):
        rel = shard_path.relative_to(library_dir).as_posix()
        doc = _load_shard_doc(shard_path)
        for group in doc["concept_sets"]:
            if not isinstance(group, dict):
                continue
            set_name = str(group.get("name") or "")
            group_kind = group.get("kind")
            skill = group.get("skill") if isinstance(group.get("skill"), dict) else None
            skill_name = (skill.get("name") or set_name) if skill else None
            skill_type = skill.get("type") if skill else None
            for raw_concept in group.get("concepts") or []:
                if not isinstance(raw_concept, dict):
                    continue
                cid = str(raw_concept.get("id") or "")
                text = str(raw_concept.get("text") or "")
                kind: ConceptKind = raw_concept.get("kind") or ("skill" if skill else group_kind) or "lexical"
                roles = (
                    {
                        k: str(v)
                        for k, v in raw_concept.items()
                        if k not in _KNOWN_CONCEPT_KEYS and isinstance(v, str)
                    }
                    if raw_concept.get("pattern") or raw_concept.get("construction")
                    else {}
                )
                records.append(
                    LibraryConceptRecord(
                        id=cid,
                        ref=f"concept:{cid}" if cid else "",
                        text=text,
                        kind=kind,
                        sense=raw_concept.get("sense"),
                        pos=raw_concept.get("pos"),
                        aliases=list(raw_concept.get("aliases") or []),
                        shard=rel,
                        concept_set=set_name,
                        skill_name=skill_name,
                        skill_type=skill_type,
                        decomposition=raw_concept.get("decomposition"),
                        realizes_concept=raw_concept.get("realizes_concept"),
                        idiomatic=raw_concept.get("idiomatic"),
                        frequency_rank=raw_concept.get("frequency_rank"),
                        features=dict(raw_concept.get("features") or {}),
                        construction=raw_concept.get("construction"),
                        practice=list(raw_concept.get("practice") or []),
                        slots=dict(raw_concept.get("slots") or {}),
                        has_pattern=bool(raw_concept.get("pattern") or raw_concept.get("construction")),
                        roles=roles,
                    )
                )
    return records


def _apply_roles(entry: dict[str, Any], roles: dict[str, str] | None) -> None:
    if not roles:
        return
    for role_name, selector in roles.items():
        if role_name in _KNOWN_CONCEPT_KEYS:
            raise ValueError(f"Role name {role_name!r} conflicts with a reserved concept field")
        entry[role_name] = selector


def _enum_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _concept_dict_from_upsert(op: UpsertLibraryConceptOp, *, omit_kind: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": op.id.strip(), "text": op.text.strip()}
    if not omit_kind:
        entry["kind"] = _enum_str(op.kind)
    if op.sense is not None:
        entry["sense"] = op.sense
    if op.pos is not None:
        entry["pos"] = _enum_str(op.pos)
    if op.aliases:
        entry["aliases"] = list(dict.fromkeys(op.aliases))
    if op.decomposition is not None:
        entry["decomposition"] = op.decomposition
    if op.realizes_concept is not None:
        entry["realizes_concept"] = op.realizes_concept
    if op.idiomatic is not None:
        entry["idiomatic"] = op.idiomatic
    if op.frequency_rank is not None:
        entry["frequency_rank"] = op.frequency_rank
    if op.features:
        entry["features"] = dict(op.features)
    if op.construction is not None:
        entry["construction"] = op.construction
    if op.pattern is not None:
        entry["pattern"] = (
            op.pattern.model_dump(mode="json", exclude_none=True)
            if isinstance(op.pattern, BaseModel)
            else op.pattern
        )
    if op.practice:
        entry["practice"] = list(op.practice)
    if op.slots:
        entry["slots"] = dict(op.slots)
    if op.examples:
        entry["examples"] = dict(op.examples)
    if op.specializes:
        entry["specializes"] = list(dict.fromkeys(op.specializes))
    if op.coverage_anchors:
        entry["coverage_anchors"] = list(op.coverage_anchors)
    if op.explicit_annotation_required:
        entry["explicit_annotation_required"] = True
    _apply_roles(entry, op.roles)
    return entry


def _skill_concept_dict(item: LibrarySkillConceptInput) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": item.id.strip(), "text": item.text.strip()}
    if item.sense is not None:
        entry["sense"] = item.sense
    if item.aliases:
        entry["aliases"] = list(dict.fromkeys(item.aliases))
    if item.decomposition is not None:
        entry["decomposition"] = item.decomposition
    if item.realizes_concept is not None:
        entry["realizes_concept"] = item.realizes_concept
    if item.construction is not None:
        entry["construction"] = item.construction
    if item.pattern is not None:
        entry["pattern"] = (
            item.pattern.model_dump(mode="json", exclude_none=True)
            if isinstance(item.pattern, BaseModel)
            else item.pattern
        )
    if item.practice:
        entry["practice"] = list(item.practice)
    if item.slots:
        entry["slots"] = dict(item.slots)
    if item.examples:
        entry["examples"] = dict(item.examples)
    if item.specializes:
        entry["specializes"] = list(dict.fromkeys(item.specializes))
    if item.coverage_anchors:
        entry["coverage_anchors"] = list(item.coverage_anchors)
    if item.explicit_annotation_required:
        entry["explicit_annotation_required"] = True
    _apply_roles(entry, item.roles)
    return entry


def _severity_label(severity: Any) -> Literal["error", "warning", "info"]:
    raw = (severity.value if hasattr(severity, "value") else str(severity)).strip().lower()
    if raw in {"error", "err"}:
        return "error"
    if raw in {"warn", "warning"}:
        return "warning"
    return "info"


def _issue_payloads(issues) -> list[LibraryValidationIssuePayload]:  # noqa: ANN001
    return [
        LibraryValidationIssuePayload(
            severity=_severity_label(issue.severity),
            rule=issue.rule,
            location=issue.location,
            message=issue.message,
        )
        for issue in issues
    ]


def inspect_library(language: str) -> LibraryInspectionResponse:
    """Inspect a shared language library's manifest, shards, counts, revision, and dependent courses."""
    library_dir = _resolve_library(language)
    manifest, source = load_library(library_dir)
    compiled = source.compile()
    shards: list[LibraryShardSummary] = []
    total_sets = 0
    for shard_path in library_concept_files(library_dir):
        doc = _load_shard_doc(shard_path)
        groups = [g for g in doc["concept_sets"] if isinstance(g, dict)]
        count = sum(len(g.get("concepts") or []) for g in groups)
        total_sets += len(groups)
        shards.append(
            LibraryShardSummary(
                shard=shard_path.relative_to(library_dir).as_posix(),
                concept_set_count=len(groups),
                concept_count=count,
            )
        )
    dependents = [
        LibraryDependentCourse(course=course_id, track=track, spec=spec, levels=list(levels))
        for course_id, track, spec, levels in dependent_courses(manifest.language)
    ]
    return LibraryInspectionResponse(
        language=manifest.language,
        version=manifest.version,
        analyzer=LibraryAnalyzerSummary(provider=manifest.analyzer.provider, model=manifest.analyzer.model),
        description=manifest.description,
        revision=library_revision(library_dir),
        shard_count=len(shards),
        concept_set_count=total_sets,
        concept_count=len(compiled.concepts) + sum(len(skill.concepts) for skill in compiled.skills),
        skill_count=len(compiled.skills),
        shards=shards,
        dependent_courses=dependents,
    )


def search_library_concepts(
    language: str,
    query: str = "",
    kind: ConceptKind | None = None,
    skill_type: SkillType | None = None,
    shard: str = "",
    concept_set: str = "",
    offset: Annotated[int, Field(ge=0)] = 0,
    limit: Annotated[int, Field(ge=1, le=100)] = 20,
) -> LibrarySearchResponse:
    """Search Concepts in a shared language library with bounded pagination."""
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Use offset >= 0 and limit between 1 and 100")
    library_dir = _resolve_library(language)
    canonical = require_canonical_study_language_code(language)
    records = _iter_library_records(library_dir)
    if kind is not None:
        records = [item for item in records if item.kind == kind]
    if skill_type is not None:
        records = [item for item in records if item.skill_type == skill_type]
    if shard.strip():
        needle_shard = shard.strip()
        records = [item for item in records if item.shard == needle_shard]
    if concept_set.strip():
        needle_set = concept_set.strip().casefold()
        records = [item for item in records if item.concept_set.casefold() == needle_set]
    if query.strip():
        needle = query.strip().casefold()

        def matches(item: LibraryConceptRecord) -> tuple[int, str]:
            if item.id.casefold() == needle or item.text.casefold() == needle or needle in {a.casefold() for a in item.aliases}:
                return (0, item.id.casefold())
            haystack = " ".join(
                filter(None, (item.id, item.text, item.sense, item.concept_set, item.skill_name, *item.aliases))
            ).casefold()
            if needle in haystack:
                return (1, item.id.casefold())
            return (2, item.id.casefold())

        scored = [(matches(item), item) for item in records]
        records = [item for score, item in sorted(scored, key=lambda pair: pair[0]) if score[0] < 2]
    else:
        records.sort(key=lambda item: (item.shard, item.concept_set.casefold(), item.id.casefold()))

    page = records[offset : offset + limit]
    next_offset = offset + len(page) if offset + len(page) < len(records) else None
    return LibrarySearchResponse(
        language=canonical,
        revision=library_revision(library_dir),
        total=len(records),
        offset=offset,
        limit=limit,
        returned=len(page),
        has_more=next_offset is not None,
        next_offset=next_offset,
        concepts=page,
    )


def _check_retirement_references(
    inventory: TargetCourseInventory, ids: set[str], track_root: Path | None = None
) -> None:
    """Check the original identities before any selector can resolve to a different Concept."""
    graph = ProviderGraph(inventory)
    retiring = {ref: c.authoring_id for ref, c in graph.concepts.items() if c.authoring_id in ids}
    if len(retiring) != len(ids) or set(retiring.values()) != ids:
        raise ValueError("Retirement requires unique, explicit Concept IDs in every inventory.")

    def protect(ref: str, owner: str) -> None:
        if ref in retiring:
            raise ValueError(f"Cannot retire {retiring[ref]!r}: referenced by {owner}.")

    def protect_set(key: str, owner: str) -> None:
        for candidate in graph.candidates(key):
            protect(candidate.ref, owner)

    seen_members: set[str] = set()
    for group in inventory.concept_sets:
        owned = {f"concept:{key}" for key in group.concepts}
        for ref in seen_members & owned:
            protect(ref, group.name)
        seen_members.update(owned & retiring.keys())
        if group.skill and owned and owned <= retiring.keys() and (group.references or group.concept_sets):
            raise ValueError(f"Cannot empty Skill {group.name!r} while it still provides other Concepts.")
        for ref in group.references:
            protect(graph.resolve_ref(ref), group.name)
        for selection in group.concept_sets:
            if selection.id:
                protect(graph.resolve_ref(selection.id), group.name)
            for provider in selection.slots.values():
                protect_set(graph.group_key(provider, group.level), group.name)
        if group.concept_sets:
            for candidate in graph.candidates(group.key):
                if candidate.ref not in owned:
                    protect(candidate.ref, group.name)
        for dependency in group.prerequisites:
            if dependency.startswith("concept:"):
                protect(dependency, group.name)
            else:
                protect_set(dependency, group.name)

    removed_skills = {
        alias.casefold()
        for skill in inventory.skills
        if skill.concepts and all(c.authoring_id in ids for c in skill.concepts)
        for alias in (skill.key, skill.key.rsplit("-", 1)[0], skill.name)
    }
    resolver = CourseConceptReferenceResolver(inventory)
    for ref, definition in (graph.concepts | graph.structures).items():
        graduated_by = getattr(definition, "graduated_by_skill", None)
        if graduated_by and graduated_by.casefold() in removed_skills:
            raise ValueError(f"Cannot remove Skill {graduated_by!r}: referenced by {ref}.")
        if realizes := getattr(definition, "realizes_concept", None):
            protect(f"concept:{realizes}", ref)
        if decomposition := getattr(definition, "decomposition", None):
            resolve = graph.resolve_ref if ref in graph.structures else resolver.resolve
            for part in decomposition_parts(definition.text, decomposition, resolve, ref):
                protect(part.ref, ref)
        # Named providers can lose a member without breaking compilation.
        slots = [] if getattr(definition, "pattern", None) else SLOTS.findall(definition.text)
        for role in (getattr(definition, "roles", None) or {}).values():
            if role.startswith("<"):
                name = role[1:-1].split(",")[0].strip()
                if ud_pos_constraint(name) is None:
                    slots.append(name)
        for slot in slots:
            protect_set(graph.group_key(slot.split(",")[0].strip(), graph.definition_levels.get(ref)), ref)

    if track_root is not None:
        class RetirementResolver(CourseConceptReferenceResolver):
            owner: Path

            def resolve(self, selector: str | Mapping[str, Any]) -> str:
                ref = super().resolve(selector)
                protect(ref, str(self.owner))
                return ref

        task_resolver = RetirementResolver(inventory)
        for pattern in ("tasks/*.yaml", "vocab_packs/*.yaml"):
            for path in sorted(track_root.rglob(pattern)):
                if "audits" in path.relative_to(track_root).parts:
                    continue
                task_resolver.owner = path
                payload = resolve_task_authoring_payload(load_yaml(path), task_resolver)
                for ref in document_target_refs(payload):
                    protect(ref, str(path))


def _validate_retirements(library_dir: Path, language: str, ids: set[str]) -> None:
    _, source = load_library(library_dir)
    _check_retirement_references(source.compile(), ids)
    for course_id, track, _, _ in dependent_courses(language):
        root = course_root_for_id(course_id)
        track_root = root / track if load_course_metadata(root).track_axis == EXPLICIT_AXIS else root
        _check_retirement_references(load_inventory(track_root).compile(), ids, track_root)


def _plain_skill(group: dict[str, Any]) -> bool:
    # A shared pattern, selection or template cannot follow just one member.
    return bool(group.get("skill")) and not group.keys() - {"name", "skill", "kind", "concepts"}


def _take_skill_members(
    docs: dict[str, dict[str, Any]],
    operations: list[LibraryOperation],
    language: str,
    dirty_shards: set[str],
) -> dict[str, dict[str, Any]]:
    """Detach moved rows before merging destinations so moves cannot cascade within a batch."""
    destinations: dict[str, str] = {}
    for op in operations:
        if not isinstance(op, UpsertLibrarySkillOp) or not op.move_concept_ids or op.concepts:
            raise ValueError("Use a separate batch of upsert_skill moves without new Concept definitions.")
        for identifier in op.move_concept_ids:
            if identifier in destinations:
                raise ValueError(f"Cannot move Concept {identifier!r} more than once.")
            destinations[identifier] = op.skill_id or skill_key(language, op.name, _enum_str(op.skill_type))

    moved: dict[str, dict[str, Any]] = {}
    for rel, doc in docs.items():
        for group in list(doc["concept_sets"]):
            members = group.get("concepts") or []
            selected = [c for c in members if isinstance(c, dict) and c.get("id") in destinations]
            if not selected:
                continue
            skill = group.get("skill")
            if not _plain_skill(group) or not all(isinstance(c, dict) for c in members):
                raise ValueError(f"Only members of plain Skills can be moved: {group['name']!r}.")
            old_key = skill.get("id") or skill_key(language, skill.get("name") or group["name"], skill["type"])
            for member in selected:
                identifier = member["id"]
                if destinations[identifier] == old_key:
                    raise ValueError(f"Concept {identifier!r} already belongs to Skill {group['name']!r}.")
                # A qualified reference contains the former Skill key. Keep it
                # usable for saved selectors as well as the stable authoring ID.
                alias = f"{old_key}.{identifier}"
                member["aliases"] = list(dict.fromkeys([*(member.get("aliases") or []), alias]))
                moved[identifier] = member
            group["concepts"] = [c for c in members if c.get("id") not in destinations]
            if not group["concepts"]:
                doc["concept_sets"].remove(group)
            dirty_shards.add(rel)
    if missing := destinations.keys() - moved.keys():
        raise ValueError(f"Unknown library Concept IDs: {sorted(missing)}.")
    return moved


def _edit_construction_patterns(path: Path, edits: list[ReplaceConstructionPatternOp]) -> dict[str, Any] | None:
    """Change only the pattern. The template's callers still supply the same parameters."""
    doc = load_yaml(path)
    targets = {op.id: op for op in edits}
    if len(targets) != len(edits):
        raise ValueError("Supply each construction ID only once.")
    changed = False
    for raw in doc.get("constructions") or []:
        template = ConstructionTemplate.model_validate(raw)
        edit = targets.pop(template.id, None)
        if edit is None or template.pattern == edit.pattern:
            continue
        # Check names even for an unused template. Staging then checks the
        # actual bindings of every concept that instantiates this pattern.
        roles = {**dict.fromkeys(template.params, "<X>"), **template.fixed_roles}
        check_declaration(edit.pattern, roles)
        raw["pattern"] = edit.model_dump(mode="json")["pattern"]
        changed = True
    if targets:
        raise ValueError(f"Unknown construction ID: {next(iter(targets))!r}.")
    return doc if changed else None


def apply_library_concepts(
    language: str,
    operations: Annotated[list[LibraryOperation], Field(min_length=1, max_length=50)],
    expected_revision: str,
) -> LibraryMutationResponse:
    """Atomically upsert Concepts, Skills, or aliases, or retire unused Concepts by exact ID.

    Use set_lexical_support to mark a named lexical set as context or restore it to teaching.
    Use replace_provider_members for an existing lexical set made entirely of
    references. Supply its exact name and the complete ordered list of Concept IDs.
    Set create_if_missing to create a new reference set in lexicon/_providers.yaml.
    Use replace_construction_pattern with the shared template ID and a new
    dependency pattern. Keep the existing parameters and fixed roles.

    Send retire_concept operations in a separate batch. Retirement removes the
    definition and its aliases, and removes its owning set or Skill if empty.

    To split a plain Skill, send a batch of upsert_skill operations, one per
    destination with move_concept_ids instead of concepts. This retains each
    definition and ID and adds its old qualified key as a lookup alias.
    Upserts retain aliases when omitted. Pass aliases=[] to clear them.

    Routes writes to canonical shards (lexicon/<letter>.yaml, expressions.yaml,
    skills/<skill_type>.yaml) unless an explicit shard is given, preserves existing
    sibling members on upsert_skill, and validates both the staged library and
    dependent courses before committing any file.
    """
    library_dir = _resolve_library(language)
    canonical = require_canonical_study_language_code(language)

    with _library_lock(library_dir):
        current_revision = library_revision(library_dir)
        if expected_revision.strip() != current_revision:
            return LibraryMutationResponse(
                ok=False,
                language=canonical,
                revision=current_revision,
                error="Library revision conflict; call inspect_library or search_library_concepts for the latest revision.",
            )

        docs: dict[str, dict[str, Any]] = {
            path.relative_to(library_dir).as_posix(): _load_shard_doc(path) for path in library_concept_files(library_dir)
        }
        dirty_shards: set[str] = set()

        def find_concept_location(concept_id: str) -> tuple[str, int, int] | None:
            for rel, doc in docs.items():
                for group_idx, group in enumerate(doc["concept_sets"]):
                    if not isinstance(group, dict):
                        continue
                    for concept_idx, item in enumerate(group.get("concepts") or []):
                        if isinstance(item, dict) and item.get("id") == concept_id:
                            return rel, group_idx, concept_idx
            return None

        moved = {}
        if any(isinstance(op, UpsertLibrarySkillOp) and op.move_concept_ids for op in operations):
            try:
                moved = _take_skill_members(docs, operations, canonical, dirty_shards)
            except ValueError as exc:
                return LibraryMutationResponse(ok=False, language=canonical, revision=current_revision, error=str(exc))

        retiring = {op.id for op in operations if isinstance(op, RetireLibraryConceptOp)}
        if retiring:
            try:
                if len(retiring) != len(operations):
                    raise ValueError("Use a retirement-only batch with distinct Concept IDs.")
                for concept_id in sorted(retiring):
                    if find_concept_location(concept_id) is None:
                        raise ValueError(f"Unknown library Concept ID: {concept_id!r}.")
                _validate_retirements(library_dir, canonical, retiring)
            except (ValueError, OSError) as exc:
                return LibraryMutationResponse(ok=False, language=canonical, revision=current_revision, error=str(exc))

        expression_sources: list[tuple[str, dict[str, Any]]] = []
        for op in operations:
            if isinstance(op, RetireLibraryConceptOp):
                location = find_concept_location(op.id)
                assert location is not None  # Checked under the library lock before any mutations.
                rel, group_idx, concept_idx = location
                groups = docs[rel]["concept_sets"]
                group = groups[group_idx]
                group["concepts"].pop(concept_idx)
                if not group["concepts"] and not group.get("concept_sets") and not group.get("templates"):
                    groups.pop(group_idx)
                dirty_shards.add(rel)

            elif isinstance(op, (ReplaceProviderMembersOp, SetLexicalSupportOp)):
                matches = [
                    (rel, group) for rel, doc in docs.items() for group in doc["concept_sets"]
                    if group.get("name") == op.name
                ]
                if not matches and isinstance(op, ReplaceProviderMembersOp) and op.create_if_missing:
                    rel = "lexicon/_providers.yaml"
                    group = {"name": op.name, "kind": "lexical", "concepts": [f"concept:{cid}" for cid in op.concept_ids]}
                    docs.setdefault(rel, {"concept_sets": []})["concept_sets"].append(group)
                    matches.append((rel, group))
                if len(matches) != 1:
                    return LibraryMutationResponse(
                        ok=False, language=canonical, revision=current_revision,
                        error=f"Expected one provider named {op.name!r}, found {len(matches)}.",
                    )
                rel, group = matches[0]
                if isinstance(op, SetLexicalSupportOp):
                    if group.get("kind") != "lexical":
                        return LibraryMutationResponse(ok=False, language=canonical, revision=current_revision,
                                                       error=f"Expected a lexical set named {op.name!r}.")
                    if op.support_only:
                        group["support_only"] = True
                    else:
                        group.pop("support_only", None)
                    dirty_shards.add(rel)
                    continue
                members = group.get("concepts")
                if (group.get("kind") != "lexical" or set(group) - {"name", "concepts", "kind", "support_only"}
                        or not members or not all(isinstance(m, str) and m.startswith("concept:") for m in members)):
                    return LibraryMutationResponse(
                        ok=False, language=canonical, revision=current_revision,
                        error="Only a plain lexical set of Concept references can have its members replaced.",
                    )
                if len(set(op.concept_ids)) != len(op.concept_ids):
                    return LibraryMutationResponse(
                        ok=False, language=canonical, revision=current_revision,
                        error="Duplicate provider member IDs.",
                    )
                for cid in op.concept_ids:
                    location = find_concept_location(cid)
                    if location is not None:
                        source, idx, member = location
                        owner = docs[source]["concept_sets"][idx]
                        if owner["concepts"][member].get("kind", owner.get("kind")) == "lexical":
                            continue
                    return LibraryMutationResponse(
                        ok=False, language=canonical, revision=current_revision,
                        error=f"Expected an existing lexical Concept ID, got {cid!r}.",
                    )
                group["concepts"] = [f"concept:{cid}" for cid in op.concept_ids]
                dirty_shards.add(rel)

            elif isinstance(op, UpsertLibraryConceptOp):
                existing = find_concept_location(op.id.strip())
                if existing is not None:
                    rel, group_idx, concept_idx = existing
                    previous = docs[rel]["concept_sets"][group_idx]["concepts"][concept_idx]
                    op = op.model_copy(update={
                        key: previous[key] for key in ("aliases", "specializes")
                        if getattr(op, key) is None and key in previous
                    })
                if existing is not None and op.shard is None and op.concept_set is None:
                    rel, group_idx, concept_idx = existing
                    group = docs[rel]["concept_sets"][group_idx]
                    omit_kind = group.get("kind") == op.kind or bool(group.get("skill"))
                    group["concepts"][concept_idx] = _concept_dict_from_upsert(op, omit_kind=omit_kind)
                    dirty_shards.add(rel)
                    continue

                if existing is not None:
                    old_rel, old_group_idx, old_concept_idx = existing
                    source = docs[old_rel]["concept_sets"][old_group_idx]
                    source["concepts"].pop(old_concept_idx)
                    if source.get("kind") == "communicative_expression" and not source["concepts"]:
                        expression_sources.append((old_rel, source))
                    dirty_shards.add(old_rel)

                default_shard, default_set = _default_shard_for_concept(library_dir, op)
                rel = _validate_relative_shard(library_dir, op.shard) if op.shard else default_shard
                set_name = op.concept_set or default_set
                doc = docs.setdefault(rel, {"concept_sets": []})
                target_group = next(
                    (
                        group
                        for group in doc["concept_sets"]
                        if isinstance(group, dict) and str(group.get("name") or "").casefold() == set_name.casefold()
                    ),
                    None,
                )
                if target_group is None:
                    if op.kind == "skill":
                        target_group = {
                            "name": set_name,
                            "kind": "skill",
                            "skill": {"type": _enum_str(op.skill_type), "name": set_name},
                            "concepts": [],
                        }
                    else:
                        target_group = {"name": set_name, "kind": _enum_str(op.kind), "concepts": []}
                    doc["concept_sets"].append(target_group)
                concepts = target_group.setdefault("concepts", [])
                omit_kind = target_group.get("kind") == op.kind or bool(target_group.get("skill"))
                new_entry = _concept_dict_from_upsert(op, omit_kind=omit_kind)
                offset = len(concepts)
                if op.kind == "lexical":
                    # Respect manually grouped lexicons. Adding a sense must not
                    # reorder unrelated entries or detach an update from its peers.
                    if existing and existing[0] == rel and doc["concept_sets"][existing[1]] is target_group:
                        offset = existing[2]
                    else:
                        ids = [str(item.get("id") or "").casefold() for item in concepts]
                        if ids == sorted(ids):
                            offset = bisect_right(ids, op.id.casefold())
                concepts.insert(offset, new_entry)
                dirty_shards.add(rel)

            elif isinstance(op, UpsertLibrarySkillOp):
                skill_type_str = _enum_str(op.skill_type)
                rel = _validate_relative_shard(library_dir, op.shard) if op.shard else f"skills/{skill_type_str}.yaml"
                doc = docs.setdefault(rel, {"concept_sets": []})
                target_group = next(
                    (
                        group
                        for group in doc["concept_sets"]
                        if isinstance(group, dict) and str(group.get("name") or "").casefold() == op.name.casefold()
                    ),
                    None,
                )
                # A display-name change keeps the stable Skill and its other Concepts.
                if target_group is None and op.skill_id and not op.move_concept_ids:
                    target_group = next(
                        (group for group in doc["concept_sets"]
                         if isinstance(group.get("skill"), dict) and group["skill"].get("id") == op.skill_id),
                        None,
                    )
                if op.move_concept_ids and target_group is not None:
                    target_skill = target_group.get("skill") or {}
                    if (target_skill.get("type") != skill_type_str or target_skill.get("name") != op.name.strip()
                            or not _plain_skill(target_group)
                            or not all(isinstance(c, dict) for c in target_group.get("concepts", ()))):
                        return LibraryMutationResponse(
                            ok=False, language=canonical, revision=current_revision,
                            error=f"Move destination {op.name!r} must match an existing plain Skill or create a new one.",
                        )
                skill_block: dict[str, Any] = {"type": skill_type_str, "name": op.name.strip()}
                current_id = (target_group or {}).get("skill", {}).get("id")
                if current_id and op.skill_id and current_id != op.skill_id:
                    return LibraryMutationResponse(ok=False, language=canonical, revision=current_revision,
                                                   error=f"Cannot change the stable ID of Skill {op.name!r}.")
                if op.skill_id or current_id:
                    skill_block["id"] = op.skill_id or current_id
                if op.description is not None:
                    skill_block["description"] = op.description
                elif target_group and isinstance(target_group.get("skill"), dict) and target_group["skill"].get("description"):
                    skill_block["description"] = target_group["skill"]["description"]

                # Merge incoming skill concepts by stable id so omitted siblings are never silently deleted.
                merged_concepts: list[dict[str, Any]] = [
                    dict(item) for item in ((target_group.get("concepts") if target_group else None) or []) if isinstance(item, dict)
                ]
                merged_concepts.extend(moved[identifier] for identifier in op.move_concept_ids)
                index_by_id = {
                    str(item.get("id")): idx for idx, item in enumerate(merged_concepts) if item.get("id")
                }
                for item in op.concepts:
                    new_item = _skill_concept_dict(item)
                    if new_item["id"] in index_by_id:
                        index = index_by_id[new_item["id"]]
                        if item.aliases is None and merged_concepts[index].get("aliases"):
                            new_item["aliases"] = merged_concepts[index]["aliases"]
                        if item.specializes is None and merged_concepts[index].get("specializes"):
                            new_item["specializes"] = merged_concepts[index]["specializes"]
                        merged_concepts[index] = new_item
                    else:
                        index_by_id[new_item["id"]] = len(merged_concepts)
                        merged_concepts.append(new_item)

                new_group: dict[str, Any] = {
                    "name": op.name.strip(),
                    "kind": "skill",
                    "skill": skill_block,
                    "concepts": merged_concepts,
                }
                if op.prerequisites is not None:
                    if op.prerequisites:
                        new_group["prerequisites"] = list(op.prerequisites)
                elif target_group and target_group.get("prerequisites"):
                    new_group["prerequisites"] = list(target_group["prerequisites"])

                if target_group is None:
                    doc["concept_sets"].append(new_group)
                else:
                    target_group.clear()
                    target_group.update(new_group)
                dirty_shards.add(rel)

            elif isinstance(op, AddLibraryAliasOp):
                existing = find_concept_location(op.id.strip())
                if existing is None:
                    return LibraryMutationResponse(
                        ok=False,
                        language=canonical,
                        revision=current_revision,
                        error=f"Unknown library concept id {op.id!r}",
                    )
                rel, group_idx, concept_idx = existing
                entry = docs[rel]["concept_sets"][group_idx]["concepts"][concept_idx]
                merged = list(dict.fromkeys([*(entry.get("aliases") or []), *(a.strip() for a in op.aliases if a.strip())]))
                entry["aliases"] = merged
                dirty_shards.add(rel)

        # A later operation may refill a group. Only discard plain expression
        # containers emptied by this batch, never groups with their own metadata.
        for rel, source in expression_sources:
            if not source["concepts"] and source.keys() <= {"name", "kind", "concepts"}:
                groups = docs[rel]["concept_sets"]
                groups[:] = [group for group in groups if group is not source]

        patterns = [op for op in operations if isinstance(op, ReplaceConstructionPatternOp)]
        if patterns:
            rel = LIBRARY_CONSTRUCTIONS_FILENAME
            try:
                updated = _edit_construction_patterns(library_dir / rel, patterns)
            except (OSError, ValueError) as exc:
                return LibraryMutationResponse(ok=False, language=canonical, revision=current_revision, error=str(exc))
            if updated is not None:
                docs[rel] = updated
                dirty_shards.add(rel)

        # Validate staged shards AND dependent courses in an isolated copy before touching the real library.
        with tempfile.TemporaryDirectory(prefix="openl2-lib-stage-") as tmp:
            staged_root = Path(tmp) / "libraries"
            staged_dir = staged_root / library_dir.name
            shutil.copytree(library_dir, staged_dir, ignore=shutil.ignore_patterns(".library.lock"))
            for rel in sorted(dirty_shards):
                target_path = staged_dir / rel
                target_path.parent.mkdir(parents=True, exist_ok=True)
                write_yaml_atomic(target_path, docs[rel])
            _, staged_issues = validate_library_dir(staged_dir)
            staged_errors = [issue for issue in staged_issues if _severity_label(issue.severity) == "error"]
            if staged_errors:
                return LibraryMutationResponse(
                    ok=False,
                    language=canonical,
                    revision=current_revision,
                    error="Staged library edit failed validation; no files were modified.",
                    issues=_issue_payloads(staged_issues),
                )
            with override_libraries_root(staged_root):
                dep_issues: list[LibraryValidationIssuePayload] = []
                for course_id, track, _spec, levels in dependent_courses(canonical):
                    meta = load_course_metadata(course_root_for_id(course_id))
                    track_arg = track if meta.track_axis == EXPLICIT_AXIS else ""
                    for level_name in levels:
                        level_arg = level_name if meta.level_axis == EXPLICIT_AXIS else ""
                        try:
                            workspace = resolve_course(course_id, level_arg, track=track_arg)
                            compile_level_export(workspace.focus_view.context())
                        except Exception as exc:  # noqa: BLE001
                            dep_issues.append(
                                LibraryValidationIssuePayload(
                                    severity="error",
                                    rule="library-dependent-course-broken",
                                    location=f"{course_id}/{track}/{level_name}",
                                    message=str(exc),
                                )
                            )
                if dep_issues:
                    return LibraryMutationResponse(
                        ok=False,
                        language=canonical,
                        revision=current_revision,
                        error="Staged library edit broke one or more dependent courses; no files were modified.",
                        issues=[*_issue_payloads(staged_issues), *dep_issues],
                    )

        changed_shards = sorted(dirty_shards)
        originals: dict[str, bytes | None] = {
            rel: ((library_dir / rel).read_bytes() if (library_dir / rel).is_file() else None)
            for rel in changed_shards
        }
        written: list[str] = []
        try:
            for rel in changed_shards:
                target_path = library_dir / rel
                target_path.parent.mkdir(parents=True, exist_ok=True)
                write_yaml_atomic(target_path, docs[rel])
                written.append(rel)
        except Exception:
            for rel in reversed(written):
                target_path = library_dir / rel
                prev = originals[rel]
                if prev is None:
                    target_path.unlink(missing_ok=True)
                else:
                    target_path.write_bytes(prev)
            raise

        _, final_issues = validate_library_dir(library_dir)
        return LibraryMutationResponse(
            ok=True,
            language=canonical,
            revision=library_revision(library_dir),
            changed_shards=changed_shards,
            applied_count=len(operations),
            issues=_issue_payloads(final_issues),
        )


def validate_library(language: str, check_dependents: bool = False) -> LibraryValidationResponse:
    """Run Tier-1 library validation and optionally verify dependent courses still compile."""
    library_dir = _resolve_library(language)
    canonical = require_canonical_study_language_code(language)
    manifest, issues = validate_library_dir(library_dir)
    payload_issues = _issue_payloads(issues)
    error_count = sum(1 for item in payload_issues if item.severity == "error")
    warning_count = sum(1 for item in payload_issues if item.severity == "warning")

    dependent_results: list[DependentCourseCheck] = []
    if check_dependents:
        for course_id, track, _spec, levels in dependent_courses(canonical):
            meta = load_course_metadata(course_root_for_id(course_id))
            track_arg = track if meta.track_axis == EXPLICIT_AXIS else ""
            for level_name in levels:
                level_arg = level_name if meta.level_axis == EXPLICIT_AXIS else ""
                try:
                    workspace = resolve_course(course_id, level_arg, track=track_arg)
                    compile_level_export(workspace.focus_view.context())
                except Exception as exc:  # noqa: BLE001
                    dependent_results.append(
                        DependentCourseCheck(course=course_id, track=track, level=level_name, ok=False, error=str(exc))
                    )
                else:
                    dependent_results.append(
                        DependentCourseCheck(course=course_id, track=track, level=level_name, ok=True)
                    )

    all_dependents_ok = all(item.ok for item in dependent_results)
    return LibraryValidationResponse(
        ok=(error_count == 0 and all_dependents_ok),
        language=manifest.language if manifest else canonical,
        version=manifest.version if manifest else None,
        revision=library_revision(library_dir),
        error_count=error_count,
        warning_count=warning_count,
        issues=payload_issues,
        dependents_checked=check_dependents,
        dependent_results=dependent_results,
    )


__all__ = [
    "apply_library_concepts",
    "inspect_library",
    "search_library_concepts",
    "validate_library",
]
