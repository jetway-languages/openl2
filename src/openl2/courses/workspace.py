"""Workspace abstractions for course authoring and review.

The course is the unit of validation and mutation:

* :class:`CourseWorkspace` wraps a resolved track root (e.g. ``courses/cefr/en``)
  and tracks a *focus level* that scopes which issues drive review. All
  static validation runs course-wide; ``course.issues(scope=...)`` filters
  by level. Persisted client audit findings are opt-in with
  ``include_persisted_audits=True``. Per-level ops resolve their target via
  the focus by default.
  Skill identity refactors are course-wide because skills are multi-level
  course entities, while explicit cross-level ops touch the levels named in
  the operation.

* :class:`LevelView` is a thin read-only handle to one level inside the
  course (``course.focus_view`` or ``course.level("a1")``). It exposes
  identity (``name``, ``language``, ``level_dir``) and read accessors
  (``context()``, ``repository()``). It does **not** validate or mutate;
  do that on the course.

Common usage::

    course = CourseWorkspace("courses/cefr/en", focus="a1")
    course.issues()                   # focus-level static issues
    course.issues(scope="all")        # every static issue
    course.issues(include_persisted_audits=True)  # static + persisted audit history
    course.issues(scope="a2")         # just a2
    course.apply(MoveConceptOp(...))  # course-wide skill refactor
    with course.scratch() as scratch:
        scratch.apply_all([op1, op2])
        delta = course.issues().diff(scratch.issues())

For one-off level work (tests and scripts), use the convenience constructor::

    course = CourseWorkspace.from_level("courses/cefr/en/a1")
"""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from .analysis_store import AnalysisStore
from .build_session import build_read, build_session
from .context import (
    LevelContext,
    SharedInventoryContext,
    infer_level_identity,
    resolve_course_root,
    resolve_level_context,
)
from .course_project import find_course_root, load_course_metadata, order_levels
from .issue_set import IssueSet
from .issues import ValidationIssue
from .operations import Operation
from .repository import LevelRepository
from .structure import validate_structure
from .task_validation import validate_task_files

RESERVED_COURSE_DIR_NAMES = {"audits", "analysis", "lexical", ".cache"}


# ---------------------------------------------------------------------------
# Per-level read handle
# ---------------------------------------------------------------------------


class LevelView:
    """Read-only handle to a single level directory.

    Construct via :class:`CourseWorkspace` (``course.focus_view`` or
    ``course.level(name)``). For a stand-alone level (tests and scripts), use
    :meth:`CourseWorkspace.from_level`.

    Mutation and validation live on :class:`CourseWorkspace`; this class
    exposes only inspection (context, repository) and identity.
    """

    def __init__(
        self,
        level_dir: Path | str,
        *,
        language: str | None = None,
        shared_inventories: dict[Path, SharedInventoryContext] | None = None,
        cache_context: bool = False,
    ) -> None:
        self.level_dir: Path = Path(level_dir).resolve()
        if not self.level_dir.is_dir():
            raise FileNotFoundError(f"Level directory not found: {self.level_dir}")
        self._language: str | None = language
        self._shared_inventories = shared_inventories
        self._cache_context = cache_context
        self._context: LevelContext | None = None

    @property
    def name(self) -> str:
        """The level slug (e.g. ``"a1"``), inferred from path."""
        try:
            _, level, _ = infer_level_identity(self.level_dir)
            return level
        except ValueError:
            return self.level_dir.name.lower()

    @property
    def language(self) -> str:
        if self._language is None:
            try:
                _, _, self._language = infer_level_identity(self.level_dir)
            except ValueError:
                self._language = self.level_dir.parent.name.lower()
        return self._language

    def __repr__(self) -> str:
        return f"<LevelView {self.level_dir} lang={self.language}>"

    def repository(self) -> LevelRepository:
        return LevelRepository(self.level_dir)

    def context(self) -> LevelContext:
        if not self._cache_context:
            return build_read("level_context", self.level_dir, lambda: resolve_level_context(self.level_dir))
        if self._context is None:
            self._context = resolve_level_context(self.level_dir, shared_inventories=self._shared_inventories)
        return self._context

    def invalidate(self) -> None:
        self._context = None


# ---------------------------------------------------------------------------
# Course-spanning handle
# ---------------------------------------------------------------------------


def _discover_levels(course_dir: Path) -> dict[str, Path]:
    """Return ``{level_slug: level_dir}`` for every level dir under ``course_dir``."""
    levels: dict[str, Path] = {}
    if _has_level_assets(course_dir):
        try:
            _, level, _ = infer_level_identity(course_dir)
        except ValueError:
            level = course_dir.name.lower()
        return {level: course_dir}

    for child in sorted(course_dir.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if child.name in RESERVED_COURSE_DIR_NAMES:
            continue
        if _has_level_assets(child):
            levels[child.name.lower()] = child
    if len(levels) < 2:
        return levels
    try:
        root = find_course_root(course_dir)
    except ValueError:
        return levels
    metadata = load_course_metadata(root, required=False)
    return {name: levels[name] for name in order_levels(list(levels), metadata)}


def _has_level_assets(path: Path) -> bool:
    return (
        (path / "tasks.yaml").is_file()
        or (path / "tasks").is_dir()
        or (path / "vocab_packs.yaml").is_file()
        or (path / "vocab_packs").is_dir()
        or (path / "level.yaml").is_file()
    )


class CourseWorkspace:
    """Handle to a whole course (the directory containing level subdirs).

    Validation and mutation execute against this handle. Per-level ops
    target ``focus`` by default; cross-level ops carry their own level info.
    """

    def __init__(
        self,
        course_dir: Path | str,
        *,
        focus: str = "",
        language: str | None = None,
        cache_contexts: bool = False,
    ) -> None:
        self.course_dir: Path = Path(course_dir).resolve()
        if not self.course_dir.is_dir():
            raise FileNotFoundError(f"Course directory not found: {self.course_dir}")

        level_paths = _discover_levels(self.course_dir)
        if not level_paths:
            raise FileNotFoundError(f"No level directories found under {self.course_dir}")

        self._language_override = language
        self._shared_inventories: dict[Path, SharedInventoryContext] = {}
        self._level_views: dict[str, LevelView] = {
            name: LevelView(
                path,
                language=language,
                shared_inventories=self._shared_inventories if cache_contexts else None,
                cache_context=cache_contexts,
            )
            for name, path in level_paths.items()
        }

        if not focus:
            focus = next(iter(self._level_views))
        focus = focus.lower()
        if focus not in self._level_views:
            raise ValueError(f"focus level '{focus}' not found in course; available: {sorted(self._level_views)}")
        self.focus: str = focus
        self._cached_issues: list[ValidationIssue] | None = None

    # --- alternate constructors ---

    @classmethod
    def from_level(
        cls,
        level_dir: Path | str,
        *,
        language: str | None = None,
        cache_contexts: bool = False,
    ) -> "CourseWorkspace":
        """Build a course handle from a level path.

        Course root is inferred from the path (parent dir, or higher when
        framework/language nesting is present); focus is set to the level's
        slug. Useful for tests and scripts that want to operate on
        one level without scaffolding.
        """
        level_path = Path(level_dir).resolve()
        if not level_path.is_dir():
            raise FileNotFoundError(f"Level directory not found: {level_path}")
        try:
            course_root = resolve_course_root(level_path)
        except ValueError:
            course_root = level_path.parent
        try:
            _, focus, _ = infer_level_identity(level_path)
        except ValueError:
            focus = level_path.name.lower()
        return cls(course_root, focus=focus, language=language, cache_contexts=cache_contexts)

    # --- identity ---

    @property
    def language(self) -> str:
        return self.focus_view.language

    @property
    def instruction_language(self) -> str:
        return self.focus_view.context().instruction_language

    @property
    def focus_view(self) -> LevelView:
        return self._level_views[self.focus]

    @property
    def focus_level_dir(self) -> Path:
        return self.focus_view.level_dir

    @property
    def levels(self) -> dict[str, LevelView]:
        """All level handles, keyed by slug, in declaration order."""
        return dict(self._level_views)

    @property
    def level_names(self) -> list[str]:
        return list(self._level_views.keys())

    def __repr__(self) -> str:
        return f"<CourseWorkspace {self.course_dir} focus={self.focus} levels={self.level_names}>"

    # --- lookup ---

    def level(self, name: str) -> LevelView:
        """Return the level view for ``name`` (case-insensitive)."""
        key = name.lower().strip()
        if key not in self._level_views:
            raise KeyError(f"No level '{name}' in course {self.course_dir}; have {self.level_names}")
        return self._level_views[key]

    def has_level(self, name: str) -> bool:
        return name.lower().strip() in self._level_views

    def with_focus(self, name: str) -> "CourseWorkspace":
        """Return a new handle pointing at the same course with a different focus."""
        return CourseWorkspace(self.course_dir, focus=name, language=self._language_override)

    # --- validation ---

    def _all_issues(self, *, include_structure: bool = True) -> list[ValidationIssue]:
        """Run deterministic target-model validation over this course."""
        collected: list[ValidationIssue] = []
        if include_structure:
            for level_name, view in self._level_views.items():
                try:
                    ctx = view.context()
                    structural = list(validate_structure(ctx))
                except (FileNotFoundError, ValueError):
                    continue
                for issue in structural:
                    collected.append(
                        ValidationIssue(
                            severity=issue.severity,
                            rule=issue.rule,
                            location=issue.location,
                            message=issue.message,
                            details=issue.details,
                            recommendations=issue.recommendations,
                            level=level_name,
                        )
                    )
                collected.extend(validate_task_files(ctx))
        return collected

    @build_session
    def issues(
        self,
        *,
        scope: str = "focus",
        include_structure: bool = True,
        include_persisted_audits: bool = False,
        only_rules: Iterable[str] | None = None,
        exclude_rules: Iterable[str] | None = None,
    ) -> IssueSet:
        """Validation issues, filtered by ``scope``.

        Validation always runs course-wide. ``scope`` selects which slice
        of the result to return:

        * ``"focus"`` — only issues belonging to the focus level (default)
        * ``"all"`` — every issue (per-level + cross-level)
        * a level slug (e.g. ``"a1"``) — issues belonging to that level

        Course-wide issues (those with empty ``level``) are included in
        every scope.

        Deterministic registered validators always run alongside the built-in
        structural checks. ``only_rules`` / ``exclude_rules`` restrict
        registered validators by rule id. They do not affect the structural
        checks, which run whenever ``include_structure`` is True.

        ``include_persisted_audits``: merge persisted findings under
        ``<course_dir>/audits/``. Findings whose underlying content has
        changed since the audit ran are tagged ``details["stale"]=True``
        and their formatted message is suffixed with ``(stale)``;
        callers should treat them as "needs re-audit", never silently
        drop them. Defaults to False so static validation remains a live
        structural truth check.
        """
        all_issues = self._all_issues(include_structure=include_structure)
        from .validators import run_validators

        all_issues = list(all_issues) + run_validators(
            self,
            only_rules=only_rules,
            exclude_rules=exclude_rules,
        )
        if include_persisted_audits:
            from . import audit_checks

            all_issues = list(all_issues) + audit_checks.load_issues(self)
        if scope == "all":
            return IssueSet.from_iterable(all_issues)
        target = self.focus if scope == "focus" else scope.lower().strip()
        if scope != "focus" and target not in self._level_views:
            raise KeyError(f"Unknown scope '{scope}'; expected 'focus', 'all', or one of {self.level_names}")
        filtered = [i for i in all_issues if i.level in ("", target)]
        return IssueSet.from_iterable(filtered)

    # --- mutation ---

    def apply(self, op: Operation) -> list[Path]:
        """Apply ``op`` against this course."""
        try:
            return list(op.apply(self))
        finally:
            self._shared_inventories.clear()
            self._cached_issues = None
            for view in self._level_views.values():
                view.invalidate()

    def apply_all(self, ops: Iterable[Operation]) -> list[Path]:
        """Apply each op in order, stopping on first failure."""
        rewritten: list[Path] = []
        for op in ops:
            rewritten.extend(self.apply(op))
        return rewritten

    # --- preview ---

    @contextmanager
    def scratch(self) -> Iterator["CourseWorkspace"]:
        """Yield a CourseWorkspace pointing at a temp-dir copy of this course.

        The whole course tree is copied so cross-level ops work in scratch.
        Temp dir is removed on exit.
        """
        tmp_root = Path(tempfile.mkdtemp(prefix="openl2-scratch-"))
        try:
            resolved = self.course_dir.resolve()
            parts = resolved.parts
            if "courses" in parts:
                tail = Path(*parts[parts.index("courses") :])
            else:
                tail = Path("courses") / resolved.name
            scratch_course = tmp_root / tail
            scratch_course.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(resolved, scratch_course)
            metadata_path = find_course_root(self.focus_level_dir) / "course.yaml"
            if metadata_path.is_file() and metadata_path.parent != resolved:
                relative = resolved.relative_to(metadata_path.parent)
                scratch_root = scratch_course
                for _ in relative.parts:
                    scratch_root = scratch_root.parent
                shutil.copy2(metadata_path, scratch_root / "course.yaml")
            try:
                yield CourseWorkspace(
                    scratch_course,
                    focus=self.focus,
                    language=self._language_override,
                )
            finally:
                AnalysisStore(scratch_course).release_cached_records()
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def preview(self, ops: Iterable[Operation], *, scope: str = "focus") -> tuple[IssueSet, IssueSet]:
        """Returns (before, after) issue sets for the given ``scope``."""
        before = self.issues(scope=scope)
        with self.scratch() as scratch:
            scratch.apply_all(ops)
            after = scratch.issues(scope=scope)
        return before, after

    def preview_delta(self, ops: Iterable[Operation], *, scope: str = "focus"):
        before, after = self.preview(ops, scope=scope)
        return before.diff(after)


# ---------------------------------------------------------------------------
# Convenience: accept Path | CourseWorkspace at API boundaries
# ---------------------------------------------------------------------------


def as_course(target: "CourseWorkspace | Path | str") -> CourseWorkspace:
    """Coerce ``target`` to a CourseWorkspace.

    A :class:`CourseWorkspace` passes through; a path is resolved as either
    a course dir (if it directly contains level subdirs) or a level dir
    (in which case a single-level course is built via
    :meth:`CourseWorkspace.from_level`).
    """
    if isinstance(target, CourseWorkspace):
        return target
    if isinstance(target, LevelView):
        return CourseWorkspace.from_level(target.level_dir, language=target.language)
    path = Path(target).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Not a directory: {path}")
    has_level_children = any(
        _has_level_assets(child) for child in path.iterdir() if child.is_dir() and child.name not in RESERVED_COURSE_DIR_NAMES
    )
    if has_level_children:
        return CourseWorkspace(path)
    return CourseWorkspace.from_level(path)
