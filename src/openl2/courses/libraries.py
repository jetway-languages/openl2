"""Shared per-language concept library loader, resolver, and validator."""
from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openl2.languages import require_canonical_study_language_code

from .analyzers import AnalyzerConfig, get_analyzer, is_analyzer_registered, registered_analyzers
from .construction_matching import lexical_citation_head
from .dependency_patterns import (
    SLOT,
    PatternAlternatives,
    branch_roles,
    clauses,
    is_lexical_feature_key,
    match_dependencies,
    negative_clauses,
    ud_pos_constraint,
)
from .inventory_models import ClosureBaselineEdge, CourseInventoryAuthoringSource, PartOfSpeech
from .io import load_yaml
from .issues import Severity, ValidationIssue
from .ud_predicates import parse_slot_features

LIBRARY_MANIFEST_FILENAME = "library.yaml"
LIBRARY_CONSTRUCTIONS_FILENAME = "constructions.yaml"
_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_CONSTRAINT_RE = re.compile(r"^(\^|>=|==)?(\d+)(?:\.(\d+))?(?:\.(\d+))?$")


class LexicalFeatureSpec(BaseModel):
    """Closed-enum declaration for one intrinsic lexical feature in ``library.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: tuple[str, ...] = Field(min_length=1)
    pos: tuple[PartOfSpeech, ...] = ()

    def model_post_init(self, __context: Any) -> None:
        cleaned = tuple(v.strip() for v in self.values if v and v.strip())
        if len(cleaned) != len(self.values) or len(set(cleaned)) != len(cleaned):
            raise ValueError("LexicalFeatureSpec values must be non-empty and unique")
        object.__setattr__(self, "values", cleaned)


class ConstructionTemplate(BaseModel):
    """Reusable declarative UD construction template declared in ``constructions.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    params: tuple[str, ...] = Field(min_length=1)
    pattern: str | PatternAlternatives
    fixed_roles: dict[str, str] = Field(default_factory=dict)
    practice: tuple[str, ...] = ()
    slots: dict[str, str] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("ConstructionTemplate id must be non-empty")
        if len(set(self.params)) != len(self.params):
            raise ValueError(f"ConstructionTemplate {self.id!r} has duplicate params")
        overlap = set(self.params) & set(self.fixed_roles)
        if overlap:
            raise ValueError(
                f"ConstructionTemplate {self.id!r} params overlap fixed_roles: {', '.join(sorted(overlap))}"
            )
        all_roles = set(self.params) | set(self.fixed_roles)
        unknown_practice = [r for r in self.practice if r not in all_roles]
        if unknown_practice:
            raise ValueError(
                f"ConstructionTemplate {self.id!r} has unknown practice role(s): {', '.join(unknown_practice)}"
            )
        unknown_slots = [r for r in self.slots.values() if r not in all_roles]
        if unknown_slots:
            raise ValueError(
                f"ConstructionTemplate {self.id!r} has unknown slot target role(s): {', '.join(unknown_slots)}"
            )


class LibraryManifest(BaseModel):
    """Metadata declared in ``libraries/<lang>/library.yaml``."""

    model_config = ConfigDict(extra="forbid")

    language: str
    version: str
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)
    description: str = ""
    closure_baseline_edges: tuple[ClosureBaselineEdge, ...] = ()
    lexical_features: dict[str, LexicalFeatureSpec] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        canonical = require_canonical_study_language_code(self.language)
        object.__setattr__(self, "language", canonical)
        if not _SEMVER_RE.fullmatch(self.version.strip()):
            raise ValueError(f"Library version {self.version!r} must be SemVer (MAJOR.MINOR.PATCH)")


def parse_semver(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version.strip())
    if not match:
        raise ValueError(f"Invalid SemVer version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def parse_library_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``'de@^1.0'`` or ``'de'`` into ``(language, constraint)``."""
    raw = spec.strip()
    if not raw:
        raise ValueError("uses_library specification must be non-empty")
    if "@" in raw:
        lang, constraint = raw.split("@", 1)
        lang = lang.strip()
        constraint = constraint.strip() or None
    else:
        lang, constraint = raw, None
    return require_canonical_study_language_code(lang), constraint


def version_satisfies(version: str, constraint: str | None) -> bool:
    """Check whether SemVer ``version`` satisfies ``constraint`` (``^``, ``>=``, ``==``, or exact)."""
    if not constraint:
        return True
    actual = parse_semver(version)
    match = _CONSTRAINT_RE.fullmatch(constraint.strip())
    if not match:
        raise ValueError(f"Invalid library version constraint: {constraint!r}")
    op = match.group(1) or "=="
    major = int(match.group(2))
    minor = int(match.group(3)) if match.group(3) is not None else 0
    patch = int(match.group(4)) if match.group(4) is not None else 0
    target = (major, minor, patch)
    if op == "==":
        if match.group(3) is None:
            return actual[0] == major
        if match.group(4) is None:
            return actual[0] == major and actual[1] == minor
        return actual == target
    if op == ">=":
        return actual >= target
    if op == "^":
        if major > 0:
            return actual >= target and actual[0] == major
        if minor > 0:
            return actual >= target and actual[0] == 0 and actual[1] == minor
        return actual == target
    return False


_STAGED_LIBRARIES_ROOT: ContextVar[Path | None] = ContextVar("_STAGED_LIBRARIES_ROOT", default=None)


@contextmanager
def override_libraries_root(libraries_root: Path) -> Iterator[None]:
    """Thread/task-local override for ``default_libraries_root()`` (used for staged validation)."""
    token = _STAGED_LIBRARIES_ROOT.set(Path(libraries_root).resolve())
    try:
        yield
    finally:
        _STAGED_LIBRARIES_ROOT.reset(token)


def default_libraries_root(course_root: Path | None = None) -> Path:
    """Locate the ``libraries/`` root directory."""
    staged = _STAGED_LIBRARIES_ROOT.get()
    if staged is not None:
        return staged
    env_dir = os.environ.get("OPENL2_LIBRARIES_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if course_root is not None:
        resolved = Path(course_root).resolve()
        for ancestor in (resolved, *resolved.parents):
            candidate = ancestor / "libraries"
            if candidate.is_dir():
                return candidate
    # Default relative to openl2 package root (<repo>/openl2/libraries)
    return Path(__file__).resolve().parents[3] / "libraries"


def is_library_dir(path: Path) -> bool:
    return (Path(path) / LIBRARY_MANIFEST_FILENAME).is_file()


def load_library_manifest(library_dir: Path) -> LibraryManifest:
    manifest_path = Path(library_dir) / LIBRARY_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Library manifest not found: {manifest_path}")
    data = load_yaml(manifest_path)
    if not isinstance(data, dict):
        raise ValueError(f"{manifest_path}: expected a YAML mapping")
    return LibraryManifest.model_validate(data)


def resolve_library_dir(
    spec: str,
    *,
    libraries_root: Path | None = None,
    course_root: Path | None = None,
) -> tuple[Path, LibraryManifest]:
    """Resolve a ``uses_library`` spec to ``(library_dir, manifest)`` and verify SemVer."""
    lang, constraint = parse_library_spec(spec)
    root = Path(libraries_root).resolve() if libraries_root is not None else default_libraries_root(course_root)
    library_dir = root / lang
    if not is_library_dir(library_dir):
        raise FileNotFoundError(f"Language library {lang!r} not found at {library_dir}")
    manifest = load_library_manifest(library_dir)
    if manifest.language != lang:
        raise ValueError(f"Library at {library_dir} declares language {manifest.language!r}, expected {lang!r}")
    if not version_satisfies(manifest.version, constraint):
        raise ValueError(
            f"Library {lang}@{manifest.version} does not satisfy required constraint {spec!r}"
        )
    return library_dir, manifest


def library_concept_files(library_dir: Path) -> tuple[Path, ...]:
    """Discover all concept YAML shards in a language library via globs."""
    root = Path(library_dir).resolve()
    candidates: list[Path] = []
    if (root / "skills").is_dir():
        candidates.extend(sorted((root / "skills").glob("*.yaml")))
    if (root / "lexicon").is_dir():
        candidates.extend(sorted((root / "lexicon").glob("*.yaml")))
    if (root / "lexicon.yaml").is_file():
        candidates.append(root / "lexicon.yaml")
    if (root / "expressions.yaml").is_file():
        candidates.append(root / "expressions.yaml")
    if (root / "expressions").is_dir():
        candidates.extend(sorted((root / "expressions").glob("*.yaml")))
    # Deduplicate while preserving deterministic order
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        if path.is_file() and path not in seen:
            seen.add(path)
            ordered.append(path)
    return tuple(ordered)


def _extract_concept_sets(path: Path) -> list[dict[str, Any]]:
    raw = load_yaml(path)
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping with 'concept_sets'")
    sets = raw.get("concept_sets")
    if sets is None:
        return []
    if not isinstance(sets, list):
        raise ValueError(f"{path}: 'concept_sets' must be a list")
    return list(sets)


def load_library_constructions(library_dir: Path) -> dict[str, ConstructionTemplate]:
    """Load optional reusable construction templates from ``constructions.yaml``."""
    path = Path(library_dir) / LIBRARY_CONSTRUCTIONS_FILENAME
    if not path.is_file():
        return {}
    raw = load_yaml(path)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping with 'constructions'")
    items = raw.get("constructions")
    if items is None:
        return {}
    if not isinstance(items, list):
        raise ValueError(f"{path}: 'constructions' must be a list")
    registry: dict[str, ConstructionTemplate] = {}
    for item in items:
        template = ConstructionTemplate.model_validate(item)
        if template.id in registry:
            raise ValueError(f"{path}: duplicate construction id {template.id!r}")
        registry[template.id] = template
    return registry


def _expand_construction(
    concept: dict[str, Any],
    constructions: dict[str, ConstructionTemplate],
    shard: Path,
) -> dict[str, Any]:
    """Expand a ``construction: <id>`` reference into standard pattern/roles/practice/slots."""
    cid = concept.get("construction")
    if not cid:
        return concept
    if cid not in constructions:
        raise ValueError(f"{shard}: concept {concept.get('id')!r} references unknown construction {cid!r}")
    if concept.get("pattern"):
        raise ValueError(
            f"{shard}: concept {concept.get('id')!r} cannot specify both 'construction' and 'pattern'"
        )
    template = constructions[cid]
    expanded = dict(concept)
    expanded.pop("construction")
    explicit_roles = expanded.pop("roles", None)
    if explicit_roles is not None and not isinstance(explicit_roles, dict):
        raise ValueError(f"{shard}: 'roles' on {concept.get('id')!r} must be a mapping")
    supplied: dict[str, str] = {}
    for param in template.params:
        if param in expanded:
            supplied[param] = str(expanded.pop(param))
        elif explicit_roles and param in explicit_roles:
            supplied[param] = str(explicit_roles[param])
    missing = [p for p in template.params if p not in supplied]
    if missing:
        raise ValueError(
            f"{shard}: concept {concept.get('id')!r} using construction {cid!r} is missing param(s): {', '.join(missing)}"
        )
    if explicit_roles:
        extra_roles = set(explicit_roles) - set(template.params)
        if extra_roles:
            raise ValueError(
                f"{shard}: concept {concept.get('id')!r} supplies unknown role(s) for construction {cid!r}: {', '.join(sorted(extra_roles))}"
            )
    merged_roles = {**template.fixed_roles, **supplied}
    expanded["pattern"] = (
        template.pattern.model_dump() if isinstance(template.pattern, PatternAlternatives) else template.pattern
    )
    expanded["roles"] = merged_roles
    if "practice" not in expanded and template.practice:
        expanded["practice"] = list(template.practice)
    if template.slots:
        user_slots = expanded.get("slots") or {}
        expanded["slots"] = {**template.slots, **user_slots}
    return expanded


def load_library(
    library_dir: Path,
    *,
    course: str | None = None,
) -> tuple[LibraryManifest, CourseInventoryAuthoringSource]:
    """Load a language concept library into a validated authoring inventory source."""
    root = Path(library_dir).resolve()
    manifest = load_library_manifest(root)
    constructions = load_library_constructions(root)
    if not is_analyzer_registered(manifest.analyzer.provider):
        known = ", ".join(registered_analyzers()) or "(none)"
        raise ValueError(
            f"{root / LIBRARY_MANIFEST_FILENAME}: unknown analyzer provider "
            f"{manifest.analyzer.provider!r}; registered: {known}"
        )
    files = library_concept_files(root)
    if not files:
        raise FileNotFoundError(f"No concept files found in language library: {root}")
    merged_sets: list[dict[str, Any]] = []
    seen_ids: dict[str, Path] = {}
    for shard in files:
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict):
                raise ValueError(f"{shard}: each concept_set must be a mapping")
            cleaned_cs = dict(cs)
            cleaned_concepts = []
            for concept in cs.get("concepts") or []:
                if isinstance(concept, dict):
                    cid = concept.get("id")
                    if cid:
                        if cid in seen_ids:
                            raise ValueError(
                                f"Duplicate concept id {cid!r} in {shard} (already defined in {seen_ids[cid]})"
                            )
                        seen_ids[cid] = shard
                    aliases = concept.get("aliases") or []
                    for alias in aliases:
                        if alias in seen_ids:
                            raise ValueError(
                                f"Alias {alias!r} in {shard} collides with id/alias in {seen_ids[alias]}"
                            )
                        seen_ids[alias] = shard
                    # Strip library-only metadata keys before passing to CourseInventoryAuthoringSource
                    # (aliases are preserved on the compiled concept for resolver & ProviderGraph lookup)
                    c_copy = {k: v for k, v in concept.items() if k not in {"frequency_rank"}}
                    c_copy = _expand_construction(c_copy, constructions, shard)
                    cleaned_concepts.append(c_copy)
                else:
                    cleaned_concepts.append(concept)
            cleaned_cs["concepts"] = cleaned_concepts
            merged_sets.append(cleaned_cs)

    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": course or f"library:{manifest.language}",
            "language": manifest.language,
            "stable_ids": True,
            "closure_baseline_edges": [e.model_dump() for e in manifest.closure_baseline_edges],
            "concept_sets": merged_sets,
        }
    )
    return manifest, source


_DECOMP_SPAN_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
_SLOT_RE = re.compile(r"<([^>]+)>")
_CAMEL_SLOT_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][a-zA-Z]*\b")
_HASH_SLUG_RE = re.compile(r"(?:^migrated-|-[0-9a-f]{8,10}$)")
_RAW_SUFFIX_SLUG_RE = re.compile(r"(?:^|\s)(?:verb|noun|adjective|adverb|participle)(?:-[a-z]+)+(?:\s|$)")

_ENGLISH_ONLY_WORDS: frozenset[str] = frozenset({
    "the", "with", "that", "this", "from", "used", "when", "where", "which", "whose",
    "without", "between", "before", "after", "followed", "preceded", "express", "expresses",
    "describe", "describes", "indicates", "introduces", "someone", "something", "whether",
    "instead", "rather", "already", "because", "although", "unless", "until", "while",
    "through", "across", "toward", "towards", "within", "about", "into", "onto", "upon",
    "must", "should", "would", "could", "cannot", "doesn't", "don't", "isn't", "aren't",
    "wasn't", "weren't", "indicating", "referring", "linking", "forming", "using",
    "refers", "places", "combines", "connects", "requires", "takes", "shows", "marks",
    "clause", "clauses", "subject", "predicate", "sentence", "sentences", "phrase", "phrases",
    "noun", "nouns", "verb", "verbs", "adjective", "adjectives", "adverb", "adverbs",
    "pronoun", "pronouns", "preposition", "prepositions", "conjunction", "conjunctions",
    "infinitive", "participle", "subjunctive", "indicative", "conditional", "passive",
    "singular", "plural", "present", "past", "future", "negation", "question", "questions",
})
_WORD_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

_PACING_LEAK_RE = re.compile(
    r"(?:"
    r"\b(?:CEFR|A1|A2|B1|B2|C1|C2|HSK\s*[1-6]|JLPT|Level\s+[1-6])\b"
    r"|（N[1-5]"
    r"|premi[eè]res?\s+r[eé]alisations?\s+enseign[eé]es?"
    r"|in\s+deze\s+eerste\s+dosis|\bdeze\s+dosis\b|eerste\s+toepassing"
    r"|separately\s+(?:prepared|taught|scoped)|independently\s+prepared"
    r"|selected\s+providers?|explicit\s+lesson\s+ownership|later-level\s+forms"
    r"|gi[aà]\s+apprese|usata\s+qui"
    r"|en\s+los\s+(?:contextos|enunciados|verbos)\s+practicados"
    r"|bounded\s+practice"
    r"|vorbereiteten?\s+(?:stamm|st[äa]mme|nomen|possessiv|satzglied|adjektiv|verb)"
    r"|bereits\s+gew[äa]hlten?|separat\s+gew[äa]hlten?"
    r")",
    re.IGNORECASE,
)


def _looks_english(text: str) -> bool:
    """Conservatively detect English prose in non-English library metadata."""
    words = _WORD_TOKEN_RE.findall(text.lower())
    if len(words) < 3:
        return False
    hits = {w for w in words if w in _ENGLISH_ONLY_WORDS}
    if len(hits) >= 3:
        return True
    return len(words) <= 8 and len(hits) >= 2


def _skill_signature_warnings(root: Path, *, language: str = "") -> list[ValidationIssue]:
    warnings: list[ValidationIssue] = []
    for shard in library_concept_files(root):
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict) or str(cs.get("kind") or "") != "skill":
                continue
            for concept in cs.get("concepts") or []:
                if not isinstance(concept, dict):
                    continue
                cid = str(concept.get("id") or "<unnamed>")
                text = str(concept.get("display_text") or concept.get("text") or "").strip()
                if not text:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=f"Skill concept {cid!r} is missing a human-facing 'text' display signature.",
                        )
                    )
                    continue
                slot_contents = _SLOT_RE.findall(text)
                outside_slots = _SLOT_RE.sub(" ", text)
                camel_out = _CAMEL_SLOT_RE.search(outside_slots)
                camel_in = next((m.group(0) for s in slot_contents if (m := _CAMEL_SLOT_RE.search(s))), None)
                internal_slot = next((s for s in slot_contents if "=" in s or "|" in s), None)
                if internal_slot is not None:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} exposes internal UD/attribute syntax <{internal_slot}> "
                                f"in text {text!r}; use a human-facing study-language slot label."
                            ),
                        )
                    )
                elif camel_in is not None:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} uses CamelCase slot name {camel_in!r} inside <...> "
                                f"in text {text!r}; use a plain study-language slot label."
                            ),
                        )
                    )
                elif camel_out is not None:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} uses CamelCase slot {camel_out.group(0)!r} in text {text!r}; "
                                "wrap open slots in <angle brackets>."
                            ),
                        )
                    )
                elif _HASH_SLUG_RE.search(text) or _RAW_SUFFIX_SLUG_RE.search(outside_slots):
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} uses an internal slug as text {text!r}; "
                                "provide a human-facing display signature."
                            ),
                        )
                    )
                elif language.startswith("ja") and "〜" in text and not slot_contents:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} uses '〜' placeholder in text {text!r}; "
                                "wrap open grammatical slots in <angle brackets>."
                            ),
                        )
                    )
    return warnings


def _canonical_branch_signature(branch: str, roles: dict[str, str]) -> str:
    """Return a clause-order- and role-name-independent canonical signature for one UD pattern branch."""
    parsed = clauses(branch)
    negs = negative_clauses(branch)
    norm_specs = {k: re.sub(r"\s+", " ", v.strip()) for k, v in roles.items()}

    # Sort clauses by structural shape before assigning sequential role aliases
    # so reordered clauses produce the exact same canonical signature.
    def _clause_sort_key(item: tuple[str, str, str]) -> tuple[str, str, str]:
        left, label, right = item
        norm_label = "|".join(sorted(label.split("|"))) if label not in {"<", "<<", "node"} else label
        return (norm_label, norm_specs.get(left, ""), norm_specs.get(right, ""))

    sorted_parsed = sorted(parsed, key=_clause_sort_key)
    role_order: dict[str, str] = {}

    def _alias(name: str) -> str:
        if name not in role_order:
            role_order[name] = f"R{len(role_order)}[{norm_specs.get(name, '')}]"
        return role_order[name]

    pos_parts: list[str] = []
    for left, label, right in sorted_parsed:
        if label == "node":
            pos_parts.append(f"node({_alias(left)})")
        elif label in {"<", "<<"}:
            pos_parts.append(f"{_alias(left)} {label} {_alias(right)}")
        else:
            rels = "|".join(sorted(label.split("|")))
            pos_parts.append(f"{_alias(left)} -[{rels}]-> {_alias(right)}")

    neg_parts: list[str] = []
    for role, rels, target in negs:
        norm_rels = "|".join(sorted(rels.split("|")))
        norm_target = re.sub(r"\s+", " ", target.strip())
        neg_parts.append(f"!{_alias(role)} -[{norm_rels}]-> {norm_target}")

    return "; ".join(sorted(pos_parts) + sorted(neg_parts))


def _canonical_pattern_signature(pattern: str | PatternAlternatives, roles: dict[str, str]) -> str:
    branches = pattern.any_of if isinstance(pattern, PatternAlternatives) else (pattern,)
    sigs = sorted(_canonical_branch_signature(b, branch_roles(b, roles)) for b in branches)
    return " || ".join(sigs)


def _skill_pattern_warnings(root: Path, compiled: Any) -> list[ValidationIssue]:
    """Audit compiled skill UD patterns for duplicates, disconnected roles, vacuous branches, and provider roles."""
    warnings: list[ValidationIssue] = []
    seen_patterns: dict[str, list[str]] = {}

    for skill in compiled.skills:
        for concept in skill.concepts:
            cid = concept.authoring_id or concept.key
            pattern = concept.pattern
            roles = concept.roles or {}
            if not pattern or not roles:
                continue

            if not getattr(concept, "practice", ()):
                warnings.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="library-skill-missing-practice",
                        location=str(root),
                        message=(
                            f"Skill concept {cid!r} declares a UD pattern without explicit 'practice:' roles."
                        ),
                    )
                )

            # 1. Library UD roles must use UPOS tags or literals, never course-local provider set names.
            for role_name, spec in roles.items():
                match = SLOT.fullmatch(spec.strip())
                if match is not None and ud_pos_constraint(match.group(1)) is None:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-pattern-provider-role",
                            location=str(root),
                            message=(
                                f"Skill concept {cid!r} role {role_name!r} uses non-UD provider slot {spec!r}; "
                                "shared library UD patterns must use UPOS constraints or literal words."
                            ),
                        )
                    )

            branches = pattern.any_of if isinstance(pattern, PatternAlternatives) else (pattern,)
            for idx, branch in enumerate(branches):
                parsed = clauses(branch)
                negs = negative_clauses(branch)
                local_roles = branch_roles(branch, roles)

                # 2. Disconnected role: branch has dependency edges, but some role only appears in order clauses.
                dep_nodes = {
                    n
                    for left, label, right in parsed
                    if label not in {"<", "<<", "node"}
                    for n in (left, right)
                }
                if dep_nodes and len(local_roles) >= 2:
                    disconnected = sorted(set(local_roles) - dep_nodes)
                    if disconnected:
                        warnings.append(
                            ValidationIssue(
                                severity=Severity.WARN,
                                rule="library-pattern-disconnected-role",
                                location=str(root),
                                message=(
                                    f"Skill concept {cid!r} pattern branch {idx + 1} leaves role(s) "
                                    f"{', '.join(disconnected)} disconnected from dependency edges."
                                ),
                            )
                        )

                # 3. Vacuous single-node branch: bare <UPOS> with no features and no negative edges.
                if len(parsed) == 1 and parsed[0][1] == "node" and not negs:
                    only_role = parsed[0][0]
                    spec = local_roles.get(only_role, "").strip()
                    match = SLOT.fullmatch(spec)
                    if match is not None and not match.group(2).strip():
                        warnings.append(
                            ValidationIssue(
                                severity=Severity.WARN,
                                rule="library-pattern-vacuous",
                                location=str(root),
                                message=(
                                    f"Skill concept {cid!r} pattern branch {idx + 1} is an unconstrained "
                                    f"single-node UPOS match ({only_role}: {spec})."
                                ),
                            )
                        )

            # 4. Duplicate UD pattern across distinct concepts in the same library.
            # Track (cid, normalized_sense) so distinct polysemous senses sharing a
            # syntactic frame (e.g. deontic vs. epistemic must) are not force-merged,
            # while un-disambiguated or same-sense collisions are flagged.
            sig = _canonical_pattern_signature(pattern, roles)
            norm_sense = re.sub(r"\s+", " ", (concept.sense or "").strip().casefold())
            seen_patterns.setdefault(sig, []).append((cid, norm_sense))

    for entries in seen_patterns.values():
        if len(entries) <= 1:
            continue
        senses = [s for _, s in entries]
        has_missing_sense = any(not s for s in senses)
        has_duplicate_sense = len(set(senses)) < len(senses)
        if has_missing_sense or has_duplicate_sense:
            cids = [cid for cid, _ in entries]
            warnings.append(
                ValidationIssue(
                    severity=Severity.WARN,
                    rule="library-duplicate-pattern",
                    location=str(root),
                    message=(
                        f"Identical UD pattern shared by {len(cids)} skill concepts without distinct senses: "
                        f"{', '.join(cids[:6])}{'...' if len(cids) > 6 else ''}."
                    ),
                )
            )

    return warnings


def _skill_metadata_warnings(root: Path, *, language: str) -> list[ValidationIssue]:
    """Audit shared library skill names, descriptions, and senses for target-language and pacing leakage."""
    warnings: list[ValidationIssue] = []
    check_non_en = not language.startswith("en")

    for shard in library_concept_files(root):
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict) or str(cs.get("kind") or "") != "skill":
                continue
            skill = cs.get("skill") if isinstance(cs.get("skill"), dict) else {}
            sname = str(skill.get("name") or cs.get("name") or "").strip()
            sdesc = str(skill.get("description") or cs.get("description") or "").strip()

            if check_non_en and _looks_english(sname):
                warnings.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="library-target-language",
                        location=str(shard),
                        message=f"Skill name {sname!r} appears to be in English rather than {language!r}.",
                    )
                )
            if check_non_en and _looks_english(sdesc):
                warnings.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="library-target-language",
                        location=str(shard),
                        message=f"Skill {sname!r} description appears to be in English rather than {language!r}.",
                    )
                )
            if _PACING_LEAK_RE.search(sname) or _PACING_LEAK_RE.search(sdesc):
                warnings.append(
                    ValidationIssue(
                        severity=Severity.WARN,
                        rule="library-pacing-leakage",
                        location=str(shard),
                        message=(
                            f"Skill {sname!r} leaks course/level pacing into shared library metadata."
                        ),
                    )
                )

            for concept in cs.get("concepts") or []:
                if not isinstance(concept, dict):
                    continue
                cid = str(concept.get("id") or "<unnamed>")
                sense = str(concept.get("sense") or "").strip()
                if not sense:
                    continue
                if check_non_en and _looks_english(sense):
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-target-language",
                            location=str(shard),
                            message=f"Skill concept {cid!r} sense appears to be in English rather than {language!r}.",
                        )
                    )
                if _PACING_LEAK_RE.search(sense):
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-pacing-leakage",
                            location=str(shard),
                            message=f"Skill concept {cid!r} sense leaks course/level pacing into shared library.",
                        )
                    )
    return warnings


def _is_fully_decomposed(decomposition: str) -> bool:
    """Return True if every word outside <Slot> placeholders is mapped in decomposition."""
    stripped = _DECOMP_SPAN_RE.sub(" ", decomposition)
    stripped = _SLOT_RE.sub(" ", stripped)
    return not bool(re.search(r"\w", stripped, re.UNICODE))


def _missing_id_issues(root: Path) -> list[ValidationIssue]:
    missing: list[ValidationIssue] = []
    for shard in library_concept_files(root):
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict):
                continue
            for concept in cs.get("concepts") or []:
                if isinstance(concept, dict) and not concept.get("id"):
                    label = concept.get("text") or "<unnamed>"
                    missing.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-concept-missing-id",
                            location=str(shard),
                            message=f"Library concept {label!r} must declare an explicit stable 'id'",
                        )
                    )
    return missing


def _expression_decomposability_warnings(root: Path) -> list[ValidationIssue]:
    warnings: list[ValidationIssue] = []
    expr_files: list[Path] = []
    if (root / "expressions.yaml").is_file():
        expr_files.append(root / "expressions.yaml")
    if (root / "expressions").is_dir():
        expr_files.extend(sorted((root / "expressions").glob("*.yaml")))
    for shard in expr_files:
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict):
                continue
            for concept in cs.get("concepts") or []:
                if not isinstance(concept, dict):
                    continue
                if concept.get("idiomatic"):
                    continue
                decomp = concept.get("decomposition")
                if isinstance(decomp, str) and decomp.strip() and _is_fully_decomposed(decomp):
                    label = concept.get("id") or concept.get("text") or "<unnamed>"
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-expression-decomposable",
                            location=str(shard),
                            message=(
                                f"Expression {label!r} is fully decomposed into library concepts; "
                                "move literal pedagogical chunks to course local_concepts.yaml, "
                                "or set 'idiomatic: true' if its meaning is non-compositional."
                            ),
                        )
                    )
    return warnings


def validate_lexical_features(location: Path, manifest: LibraryManifest, compiled: Any) -> list[ValidationIssue]:
    """Validate lexical Concept features and Skill pattern lexical feature constraints against ``library.yaml``."""
    return _lexical_feature_issues(location, manifest, compiled)


def validate_authoring_lexical_features(
    location: Path,
    manifest: LibraryManifest,
    source: CourseInventoryAuthoringSource,
) -> list[ValidationIssue]:
    """Validate lexical ``features:`` on an authoring source (e.g., ``local_concepts.yaml``) without compiling."""
    issues: list[ValidationIssue] = []
    declared = manifest.lexical_features
    for cs in source.concept_sets:
        for concept in cs.concepts:
            if isinstance(concept, str):
                continue
            feats = getattr(concept, "features", None) or {}
            cid = getattr(concept, "id", None) or getattr(concept, "text", "<unnamed>")
            for key, value in feats.items():
                spec = declared.get(key)
                if spec is None:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-lexical-feature-undeclared",
                            location=str(location),
                            message=(
                                f"Lexical concept {cid!r} sets undeclared feature {key!r}; "
                                "declare it under 'lexical_features' in library.yaml."
                            ),
                        )
                    )
                    continue
                if value not in spec.values:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-lexical-feature-invalid-value",
                            location=str(location),
                            message=(
                                f"Lexical concept {cid!r} sets {key}={value!r}, "
                                f"expected one of: {', '.join(spec.values)}."
                            ),
                        )
                    )
                cpos = getattr(concept, "pos", None)
                if spec.pos and cpos and cpos not in spec.pos:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-lexical-feature-pos-mismatch",
                            location=str(location),
                            message=(
                                f"Lexical concept {cid!r} (pos={cpos!r}) uses feature {key!r} "
                                f"restricted to pos: {', '.join(spec.pos)}."
                            ),
                        )
                    )
    return issues


def _lexical_feature_issues(root: Path, manifest: LibraryManifest, compiled: Any) -> list[ValidationIssue]:
    """Validate lexical Concept features and Skill pattern lexical feature constraints against ``library.yaml``."""
    issues: list[ValidationIssue] = []
    declared = manifest.lexical_features

    for concept in compiled.concepts:
        feats = getattr(concept, "features", None) or {}
        cid = concept.authoring_id or concept.key
        for key, value in feats.items():
            spec = declared.get(key)
            if spec is None:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="library-lexical-feature-undeclared",
                        location=str(root),
                        message=(
                            f"Lexical concept {cid!r} sets undeclared feature {key!r}; "
                            "declare it under 'lexical_features' in library.yaml."
                        ),
                    )
                )
                continue
            if value not in spec.values:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="library-lexical-feature-invalid-value",
                        location=str(root),
                        message=(
                            f"Lexical concept {cid!r} sets {key}={value!r}, "
                            f"expected one of: {', '.join(spec.values)}."
                        ),
                    )
                )
            if spec.pos and concept.pos and concept.pos not in spec.pos:
                issues.append(
                    ValidationIssue(
                        severity=Severity.ERROR,
                        rule="library-lexical-feature-pos-mismatch",
                        location=str(root),
                        message=(
                            f"Lexical concept {cid!r} (pos={concept.pos!r}) uses feature {key!r} "
                            f"restricted to pos: {', '.join(spec.pos)}."
                        ),
                    )
                )

    for skill in compiled.skills:
        for concept in skill.concepts:
            cid = concept.authoring_id or concept.key
            roles = concept.roles or {}
            for role_name, role_spec in roles.items():
                slot = SLOT.fullmatch(role_spec.strip())
                if slot is None:
                    continue
                for key, _neg, expected in parse_slot_features(slot[2]):
                    if not is_lexical_feature_key(key):
                        continue
                    spec = declared.get(key)
                    if spec is None:
                        issues.append(
                            ValidationIssue(
                                severity=Severity.ERROR,
                                rule="library-lexical-feature-undeclared",
                                location=str(root),
                                message=(
                                    f"Skill concept {cid!r} role {role_name!r} references undeclared "
                                    f"lexical feature {key!r}."
                                ),
                            )
                        )
                        continue
                    invalid_opts = [opt for opt in expected.split("|") if opt not in spec.values]
                    if invalid_opts:
                        issues.append(
                            ValidationIssue(
                                severity=Severity.ERROR,
                                rule="library-lexical-feature-invalid-value",
                                location=str(root),
                                message=(
                                    f"Skill concept {cid!r} role {role_name!r} checks invalid value(s) "
                                    f"{', '.join(invalid_opts)} for {key!r} (allowed: {', '.join(spec.values)})."
                                ),
                            )
                        )
    return issues


def _example_sentences(compiled: Any) -> Iterator[str]:
    for skill in compiled.skills:
        for concept in skill.concepts:
            examples = getattr(concept, "examples", None)
            if examples is not None and concept.pattern and concept.roles:
                yield from examples.matches
                yield from examples.near_misses


def validate_skill_examples(
    compiled: Any,
    *,
    language: str,
    analyze_fn: Any,
    location: str = "",
) -> list[ValidationIssue]:
    """Run inline ``examples.matches`` / ``examples.near_misses`` checks against ``analyze_fn``."""
    issues: list[ValidationIssue] = []
    pos_compat = {
        "noun": {"NOUN", "PROPN"},
        "verb": {"VERB", "AUX"},
        "adjective": {"ADJ"},
        "adverb": {"ADV"},
        "pronoun": {"PRON"},
        "determiner": {"DET"},
        "preposition": {"ADP"},
        "conjunction": {"CCONJ", "SCONJ"},
    }
    lexical_by_text: dict[str, list[tuple[str, str | None, dict[str, str]]]] = {}
    lexical_features: dict[str, dict[str, str]] = {}
    for concept in compiled.concepts:
        ref = f"concept:{concept.key}"
        feats = dict(getattr(concept, "features", None) or {})
        if feats:
            lexical_features[ref] = feats
        cpos = getattr(concept, "pos", None)
        cpos_str = cpos.value if hasattr(cpos, "value") else cpos
        lexical_by_text.setdefault(concept.text.casefold(), []).append((ref, cpos_str, feats))
        # A noun cited as "a empresa" is still empresa after "pela".
        citation = lexical_citation_head(concept.text, language, cpos_str)
        if citation:
            lexical_by_text.setdefault(citation[1].casefold(), []).append((ref, cpos_str, feats))

    def _occurrences_for(analysis: Any) -> set[tuple[int, int, str]]:
        occs: set[tuple[int, int, str]] = set()
        for tok in analysis.tokens:
            for probe in (tok.text.casefold(), (tok.lemma or "").casefold()):
                if not probe:
                    continue
                hits = [
                    ref
                    for ref, cpos_str, _ in lexical_by_text.get(probe, ())
                    if not cpos_str or tok.pos in pos_compat.get(cpos_str, {tok.pos})
                ]
                if hits:
                    for ref in hits:
                        occs.add((tok.start, tok.end, ref))
                    break
        return occs

    for skill in compiled.skills:
        for concept in skill.concepts:
            examples = getattr(concept, "examples", None)
            if examples is None or not concept.pattern or not concept.roles:
                continue
            cid = concept.authoring_id or concept.key
            ref = f"concept:{skill.key}.{concept.key}"
            for sentence in examples.matches:
                analysis = analyze_fn(sentence)
                if hasattr(analysis, "analysis"):
                    analysis = analysis.analysis
                occs = _occurrences_for(analysis)
                found = match_dependencies(
                    ref,
                    concept,
                    None,
                    analysis,
                    None,
                    occs,
                    language=language,
                    lexical_features=lexical_features,
                )
                if not found:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-skill-example-missed",
                            location=location,
                            message=f"Skill concept {cid!r} did not match required example: {sentence!r}",
                        )
                    )
            for sentence in examples.near_misses:
                analysis = analyze_fn(sentence)
                if hasattr(analysis, "analysis"):
                    analysis = analysis.analysis
                occs = _occurrences_for(analysis)
                found = match_dependencies(
                    ref,
                    concept,
                    None,
                    analysis,
                    None,
                    occs,
                    language=language,
                    lexical_features=lexical_features,
                )
                if found:
                    issues.append(
                        ValidationIssue(
                            severity=Severity.ERROR,
                            rule="library-skill-example-near-miss-matched",
                            location=location,
                            message=f"Skill concept {cid!r} unexpectedly matched near-miss example: {sentence!r}",
                        )
                    )
    return issues


def validate_library(
    library_dir: Path,
    *,
    analyze_fn: Any | None = None,
    run_examples: bool = False,
) -> tuple[LibraryManifest | None, list[ValidationIssue]]:
    """Run Tier-1 library validation: manifest, analyzer, schema, UD patterns, unique IDs, graph closure."""
    root = Path(library_dir).resolve()
    issues: list[ValidationIssue] = []
    try:
        manifest = load_library_manifest(root)
    except (FileNotFoundError, ValueError, ValidationError) as error:
        issues.append(
            ValidationIssue(
                severity=Severity.ERROR,
                rule="library-manifest",
                location=str(root / LIBRARY_MANIFEST_FILENAME),
                message=str(error),
            )
        )
        return None, issues

    if not is_analyzer_registered(manifest.analyzer.provider):
        issues.append(
            ValidationIssue(
                severity=Severity.ERROR,
                rule="library-analyzer-unknown",
                location=str(root / LIBRARY_MANIFEST_FILENAME),
                message=(
                    f"Unknown analyzer provider {manifest.analyzer.provider!r}; "
                    f"registered providers: {', '.join(registered_analyzers())}"
                ),
            )
        )

    try:
        _, source = load_library(root)
        compiled = source.compile()
    except (FileNotFoundError, ValueError, ValidationError) as error:
        issues.append(
            ValidationIssue(
                severity=Severity.ERROR,
                rule="library-inventory",
                location=str(root),
                message=str(error),
            )
        )
        return manifest, issues

    issues.extend(_missing_id_issues(root))
    issues.extend(_lexical_feature_issues(root, manifest, compiled))
    issues.extend(_expression_decomposability_warnings(root))
    issues.extend(_skill_signature_warnings(root, language=manifest.language))
    issues.extend(_skill_pattern_warnings(root, compiled))
    issues.extend(_skill_metadata_warnings(root, language=manifest.language))
    if run_examples and analyze_fn is None and is_analyzer_registered(manifest.analyzer.provider):
        # Model startup dominates subprocess analyzers. Share only the parse,
        # keeping positive and negative expectations separate for each concept.
        analyze_batch = get_analyzer(manifest.language, manifest.analyzer)
        sentences = list(dict.fromkeys(_example_sentences(compiled)))
        analyses = {}
        batch_size = 128
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            for sentence, analysis in zip(batch, analyze_batch(batch), strict=True):
                if analysis.text != sentence:
                    raise ValueError(f"Analyzer returned a different text for library example {sentence!r}")
                analyses[sentence] = analysis
        analyze_fn = analyses.__getitem__
    if analyze_fn is not None:
        issues.extend(validate_skill_examples(compiled, language=manifest.language, analyze_fn=analyze_fn, location=str(root)))
    return manifest, issues


def list_libraries(libraries_root: Path | None = None) -> list[tuple[Path, LibraryManifest]]:
    """Discover all valid language libraries under ``libraries_root`` sorted by language code."""
    root = Path(libraries_root).resolve() if libraries_root is not None else default_libraries_root()
    if not root.is_dir():
        return []
    found: list[tuple[Path, LibraryManifest]] = []
    for child in sorted(root.iterdir(), key=lambda path: path.name):
        if child.is_dir() and is_library_dir(child):
            found.append((child, load_library_manifest(child)))
    return found


def library_revision(library_dir: Path) -> str:
    """Compute a deterministic content revision hash over a library manifest and all concept shards."""
    root = Path(library_dir).resolve()
    digest = hashlib.sha256()
    paths = [root / LIBRARY_MANIFEST_FILENAME, root / LIBRARY_CONSTRUCTIONS_FILENAME, *library_concept_files(root)]
    for path in paths:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def dependent_courses(
    language: str,
    *,
    courses_root: Path | None = None,
) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """Return ``(course_id, track, uses_library_spec, levels)`` for courses using ``language``."""
    from .course_project import course_root_for_id, default_courses_root, load_course_metadata
    from .targets import list_courses as discover_courses

    canonical = require_canonical_study_language_code(language)
    root = Path(courses_root).resolve() if courses_root is not None else default_courses_root()
    dependents: list[tuple[str, str, str, tuple[str, ...]]] = []
    for listing in discover_courses(courses_root=root):
        metadata = load_course_metadata(course_root_for_id(listing.id, courses_root=root))
        for track in listing.tracks:
            spec = metadata.uses_library_for_track(track.id)
            if not spec:
                continue
            spec_lang, _ = parse_library_spec(spec)
            if spec_lang == canonical:
                dependents.append((listing.id, track.id, spec, tuple(track.levels)))
    return dependents


def library_summary(
    library_dir: Path,
    *,
    courses_root: Path | None = None,
) -> dict[str, Any]:
    """Return structured counts, skill-type breakdown, revision, and dependent courses for a library."""
    root = Path(library_dir).resolve()
    manifest, source = load_library(root)
    by_skill_type: dict[str, int] = {}
    skill_groups = 0
    skill_concepts = 0
    expressions = 0
    lexicon = 0
    for cs in source.concept_sets:
        kind = str(cs.kind or "lexical")
        count = len(cs.concepts)
        if kind == "skill":
            skill_groups += 1
            skill_concepts += count
            stype = str(cs.skill.type) if cs.skill and cs.skill.type else "other"
            by_skill_type[stype] = by_skill_type.get(stype, 0) + 1
        elif kind == "communicative_expression":
            expressions += count
        else:
            lexicon += count
    return {
        "language": manifest.language,
        "version": manifest.version,
        "description": manifest.description,
        "analyzer": {
            "provider": manifest.analyzer.provider,
            "model": manifest.analyzer.model,
        },
        "revision": library_revision(root),
        "counts": {
            "skill_groups": skill_groups,
            "skill_concepts": skill_concepts,
            "expressions": expressions,
            "lexicon": lexicon,
        },
        "by_skill_type": dict(sorted(by_skill_type.items())),
        "dependent_courses": [
            {"course_id": cid, "track": tr, "spec": spec, "levels": list(levels)}
            for cid, tr, spec, levels in dependent_courses(manifest.language, courses_root=courses_root)
        ],
    }


def init_library(
    library_dir: Path,
    *,
    language: str,
    version: str = "1.0.0",
    analyzer_provider: str = "stanza",
    analyzer_model: str | None = None,
    description: str = "",
    overwrite: bool = False,
    closed_classes: bool = False,
    lexical_features: dict[str, LexicalFeatureSpec] | None = None,
) -> LibraryManifest:
    """Scaffold a valid language library directory with ``library.yaml`` and starter shards."""
    canonical = require_canonical_study_language_code(language)

    model = (analyzer_model or canonical.split("-")[0]).strip()
    manifest = LibraryManifest.model_validate(
        {
            "language": canonical,
            "version": version,
            "description": description.strip() or f"Shared {canonical} language concept library.",
            "analyzer": {"provider": analyzer_provider, "model": model},
            "lexical_features": (lexical_features or {}) | (
                {"closed_class": {"values": ["cardinal_number", "month", "weekday", "ordinal", "color"]}}
                if closed_classes else {}
            ),
        }
    )

    return scaffold_library(library_dir, manifest, overwrite=overwrite)


def scaffold_library(library_dir: Path, manifest: LibraryManifest, *, overwrite: bool = False) -> LibraryManifest:
    """Write a supplied manifest and starter shards without reapplying CLI defaults."""
    if not is_analyzer_registered(manifest.analyzer.provider):
        known = ", ".join(registered_analyzers()) or "(none)"
        raise ValueError(f"Unknown analyzer provider {manifest.analyzer.provider!r}; registered: {known}")

    root = Path(library_dir).resolve()
    manifest_path = root / LIBRARY_MANIFEST_FILENAME
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Language library already exists at {root}")

    root.mkdir(parents=True, exist_ok=True)
    (root / "skills").mkdir(exist_ok=True)
    (root / "lexicon").mkdir(exist_ok=True)

    manifest_payload = {
        "language": manifest.language,
        "version": manifest.version,
        "description": manifest.description,
        "analyzer": {
            "provider": manifest.analyzer.provider,
            **manifest.analyzer.model_dump(mode="json", exclude_defaults=True),
        },
    }
    if manifest.lexical_features:
        manifest_payload["lexical_features"] = manifest.model_dump(mode="json", exclude_defaults=True)["lexical_features"]
    manifest_path.write_text(
        yaml.safe_dump(manifest_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    starter_files = {
        root / "expressions.yaml": "concept_sets: []\n",
        root / "lexicon" / "_providers.yaml": "concept_sets: []\n",
        root / "skills" / "syntax.yaml": "concept_sets: []\n",
    }
    for path, content in starter_files.items():
        if overwrite or not path.exists():
            path.write_text(content, encoding="utf-8")

    return manifest
