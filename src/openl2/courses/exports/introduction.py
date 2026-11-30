"""Compatibility exports for the shared course teaching plan."""

from ..teaching_plan import (
    IntroductionOrigin,
    IntroductionResolution,
    IntroductionUnit,
    resolve_introduction_units,
    resolve_task_introduction_units,
)

__all__ = [
    "IntroductionOrigin", "IntroductionResolution", "IntroductionUnit",
    "resolve_introduction_units", "resolve_task_introduction_units",
]
