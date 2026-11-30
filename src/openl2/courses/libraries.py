"""Shared per-language concept library loader, resolver, and validator."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
import re
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openl2.languages import require_canonical_study_language_code

from .analyzers import AnalyzerConfig, is_analyzer_registered, registered_analyzers
from .inventory_models import CourseInventoryAuthoringSource
from .io import load_yaml
from .issues import Severity, ValidationIssue

LIBRARY_MANIFEST_FILENAME = "library.yaml"
_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_CONSTRAINT_RE = re.compile(r"^(\^|>=|==)?(\d+)(?:\.(\d+))?(?:\.(\d+))?$")


class LibraryManifest(BaseModel):
    """Metadata declared in ``libraries/<lang>/library.yaml``."""

    model_config = ConfigDict(extra="forbid")

    language: str
    version: str
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)
    description: str = ""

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


def load_library(
    library_dir: Path,
    *,
    course: str | None = None,
) -> tuple[LibraryManifest, CourseInventoryAuthoringSource]:
    """Load a language concept library into a validated authoring inventory source."""
    root = Path(library_dir).resolve()
    manifest = load_library_manifest(root)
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
                    c_copy = {k: v for k, v in concept.items() if k not in {"idiomatic", "frequency_rank"}}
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
            "concept_sets": merged_sets,
        }
    )
    return manifest, source


_DECOMP_SPAN_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
_SLOT_RE = re.compile(r"<[^>]+>")
_CAMEL_SLOT_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][a-zA-Z]*\b")
_HASH_SLUG_RE = re.compile(r"(?:^migrated-|-[0-9a-f]{8,10}$)")


def _skill_signature_warnings(root: Path) -> list[ValidationIssue]:
    warnings: list[ValidationIssue] = []
    for shard in library_concept_files(root):
        for cs in _extract_concept_sets(shard):
            if not isinstance(cs, dict) or str(cs.get("kind") or "") != "skill":
                continue
            for concept in cs.get("concepts") or []:
                if not isinstance(concept, dict):
                    continue
                cid = str(concept.get("id") or "<unnamed>")
                text = str(concept.get("text") or "").strip()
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
                outside_slots = _SLOT_RE.sub(" ", text)
                camel = _CAMEL_SLOT_RE.search(outside_slots)
                if camel:
                    warnings.append(
                        ValidationIssue(
                            severity=Severity.WARN,
                            rule="library-skill-signature",
                            location=str(shard),
                            message=(
                                f"Skill concept {cid!r} uses CamelCase slot {camel.group(0)!r} in text {text!r}; "
                                "wrap open slots in <angle brackets>."
                            ),
                        )
                    )
                elif _HASH_SLUG_RE.search(text):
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


def validate_library(library_dir: Path) -> tuple[LibraryManifest | None, list[ValidationIssue]]:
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
        source.compile()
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
    issues.extend(_expression_decomposability_warnings(root))
    issues.extend(_skill_signature_warnings(root))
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
    paths = [root / LIBRARY_MANIFEST_FILENAME, *library_concept_files(root)]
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
) -> LibraryManifest:
    """Scaffold a valid language library directory with ``library.yaml`` and starter shards."""
    import yaml

    canonical = require_canonical_study_language_code(language)
    if not is_analyzer_registered(analyzer_provider):
        known = ", ".join(registered_analyzers()) or "(none)"
        raise ValueError(f"Unknown analyzer provider {analyzer_provider!r}; registered: {known}")

    model = (analyzer_model or canonical.split("-")[0]).strip()
    manifest = LibraryManifest.model_validate(
        {
            "language": canonical,
            "version": version,
            "description": description.strip() or f"Shared {canonical} language concept library.",
            "analyzer": {"provider": analyzer_provider, "model": model},
        }
    )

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
            "model": manifest.analyzer.model,
        },
    }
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
