"""Validator registry.

Each validation rule is registered with metadata describing its scope, cost,
and applicability. ``run_validators`` walks the registry and dispatches each
rule against a course, optionally filtered by language, level, or rule id.

Rules are functions with one of these signatures::

    def fn(course: CourseWorkspace, *, language: str) -> list[ValidationIssue]

The registry handles language/level filtering and severity overrides.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterable, Literal

from ..issues import ValidationIssue

if TYPE_CHECKING:
    from ..workspace import CourseWorkspace


ValidatorFn = Callable[..., list[ValidationIssue]]
Scope = Literal["course", "level", "skill", "concept"]


@dataclass(frozen=True)
class ValidatorSpec:
    """Metadata + callable for one validation rule."""

    rule_id: str
    fn: ValidatorFn
    scopes: tuple[Scope, ...] = ("level",)
    languages: tuple[str, ...] | None = None  # None = all languages
    levels: tuple[str, ...] | None = None  # None = all levels
    requires_embeddings: bool = False
    description: str = ""

    def applies_to(self, *, language: str, level: str | None = None) -> bool:
        if self.languages is not None and language not in self.languages:
            return False
        if self.levels is not None and level is not None and level not in self.levels:
            return False
        return True


@dataclass
class ValidatorRegistry:
    specs: dict[str, ValidatorSpec] = field(default_factory=dict)

    def register(self, spec: ValidatorSpec) -> None:
        if spec.rule_id in self.specs:
            raise ValueError(f"Validator '{spec.rule_id}' already registered")
        self.specs[spec.rule_id] = spec

    def get(self, rule_id: str) -> ValidatorSpec | None:
        return self.specs.get(rule_id)

    def matching(
        self,
        *,
        language: str,
        only_rules: Iterable[str] | None = None,
        exclude_rules: Iterable[str] | None = None,
    ) -> list[ValidatorSpec]:
        only = set(only_rules) if only_rules else None
        exclude = set(exclude_rules) if exclude_rules else set()
        result = []
        for spec in self.specs.values():
            if only is not None and spec.rule_id not in only:
                continue
            if spec.rule_id in exclude:
                continue
            if not spec.applies_to(language=language):
                continue
            result.append(spec)
        return result


REGISTRY = ValidatorRegistry()


def register_validator(
    rule_id: str,
    *,
    scopes: tuple[Scope, ...] = ("level",),
    languages: tuple[str, ...] | None = None,
    levels: tuple[str, ...] | None = None,
    requires_embeddings: bool = False,
    description: str = "",
) -> Callable[[ValidatorFn], ValidatorFn]:
    """Decorator: register a validator function with the global registry."""

    def decorator(fn: ValidatorFn) -> ValidatorFn:
        REGISTRY.register(
            ValidatorSpec(
                rule_id=rule_id,
                fn=fn,
                scopes=scopes,
                languages=languages,
                levels=levels,
                requires_embeddings=requires_embeddings,
                description=description,
            )
        )
        return fn

    return decorator


def run_validators(
    course: "CourseWorkspace",
    *,
    only_rules: Iterable[str] | None = None,
    exclude_rules: Iterable[str] | None = None,
) -> list[ValidationIssue]:
    """Run every registered validator that applies to ``course``.

    Returns issues from registered rule validators. Callers compose these with
    the built-in structural checks.
    """
    from .._import_all_validators import import_all_validators  # lazy

    import_all_validators()

    logger = logging.getLogger("openl2.validators")
    language = _course_language(course)
    issues: list[ValidationIssue] = []
    matching = list(
        REGISTRY.matching(
            language=language,
            only_rules=only_rules,
            exclude_rules=exclude_rules,
        )
    )
    logger.info(
        "running %d validator(s) on language=%s",
        len(matching),
        language,
    )
    for spec in matching:
        logger.info("→ %s", spec.rule_id)
        before = len(issues)
        try:
            issues.extend(spec.fn(course, language=language))
        except Exception as exc:  # noqa: BLE001
            logger.warning("  %s crashed: %s", spec.rule_id, exc)
            issues.append(
                ValidationIssue(
                    severity="ERROR",
                    rule=spec.rule_id,
                    location=str(course.course_dir),
                    message=f"Validator crashed: {exc}",
                )
            )
            continue
        emitted = len(issues) - before
        logger.info("  %s emitted %d issue(s)", spec.rule_id, emitted)
    return issues


def _course_language(course: "CourseWorkspace") -> str:
    return course.focus_view.language if hasattr(course, "focus_view") else course.language
