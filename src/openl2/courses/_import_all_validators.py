"""Eagerly imports every validator module so its @register_validator
side-effects populate the global REGISTRY.

Kept separate from validators/__init__.py to break the import cycle
(validators import from registry which imports from CourseWorkspace).

Judgment-based checks use the canonical ``course_rulebook`` and the
``openl2-course audit`` command.
The validators package contains only deterministic structural rules.
"""

from __future__ import annotations


_IMPORTED = False


def import_all_validators() -> None:
    global _IMPORTED
    if _IMPORTED:
        return
    # Module-level imports here run their @register_validator decorators.
    from .validators import task_concept_load, vocab_packs  # noqa: F401

    _IMPORTED = True
