"""Framework-agnostic 0–100 numeric proficiency scale and level mappings.

Maps continuous linguistic complexity / curriculum progression scores on a
canonical ``0.0–100.0`` scale to framework-specific levels (CEFR A1–C2,
JLPT N5–N1, HSK 3.0 1–9) or custom course level ranges declared in
``level.yaml`` via ``proficiency_range: [min, max]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SCORE_MIN: float = 0.0
SCORE_MAX: float = 100.0


@dataclass(frozen=True)
class LevelBand:
    """One level band positioned on the canonical 0–100 proficiency scale."""

    level: str
    min_score: float
    max_score: float
    aliases: tuple[str, ...] = ()

    @property
    def midpoint(self) -> float:
        return round((self.min_score + self.max_score) / 2.0, 2)

    def matches(self, name: str) -> bool:
        key = name.casefold().strip()
        if not key:
            return False
        if self.level.casefold() == key:
            return True
        return any(alias.casefold() == key for alias in self.aliases)


@dataclass(frozen=True)
class ProficiencyScale:
    """Ordered mapping between numeric 0–100 scores and level labels."""

    framework_id: str
    bands: tuple[LevelBand, ...]

    def score_to_level(self, score: float) -> str:
        """Map a 0–100 numeric score to its corresponding level label."""
        if not self.bands:
            raise ValueError(f"ProficiencyScale {self.framework_id!r} has no bands")
        clamped = max(SCORE_MIN, min(SCORE_MAX, float(score)))
        if clamped < self.bands[0].min_score:
            return self.bands[0].level
        for band in self.bands[:-1]:
            if band.min_score <= clamped < band.max_score:
                return band.level
        return self.bands[-1].level

    def level_to_band(self, level: str) -> LevelBand | None:
        """Look up a band by canonical label or alias (case-insensitive)."""
        for band in self.bands:
            if band.matches(level):
                return band
        return None

    def level_range(self, level: str) -> tuple[float, float] | None:
        """Return ``(min_score, max_score)`` for ``level``, or ``None`` if unknown."""
        band = self.level_to_band(level)
        if band is None:
            return None
        return (band.min_score, band.max_score)

    def level_midpoint(self, level: str) -> float | None:
        """Return the midpoint score on 0–100 for ``level``, or ``None`` if unknown."""
        band = self.level_to_band(level)
        return band.midpoint if band is not None else None


# Canonical default scales anchored to CEFR as the cross-framework ruler:
#   0–20  A1  | 20–40 A2 | 40–60 B1 | 60–80 B2 | 80–100 C1–C2 (Advanced/formal)
# JLPT aligns to the official Dec 2025 Japan Foundation JLPT <-> CEFR mapping.
DEFAULT_SCALES: dict[str, ProficiencyScale] = {
    "cefr": ProficiencyScale(
        framework_id="cefr",
        bands=(
            LevelBand("A1", 0.0, 20.0, aliases=("a1",)),
            LevelBand("A2", 20.0, 40.0, aliases=("a2",)),
            LevelBand("B1", 40.0, 60.0, aliases=("b1",)),
            LevelBand("B2", 60.0, 80.0, aliases=("b2", "b2+")),
            LevelBand("C1", 80.0, 92.0, aliases=("c1",)),
            LevelBand("C2", 92.0, 100.0, aliases=("c2",)),
        ),
    ),
    "jlpt": ProficiencyScale(
        framework_id="jlpt",
        bands=(
            LevelBand("N5", 0.0, 20.0, aliases=("n5", "5")),
            LevelBand("N4", 20.0, 35.0, aliases=("n4", "4")),
            LevelBand("N3", 35.0, 55.0, aliases=("n3", "3")),
            LevelBand("N2", 55.0, 75.0, aliases=("n2", "2")),
            LevelBand("N1", 75.0, 92.0, aliases=("n1", "1")),
        ),
    ),
    "hsk": ProficiencyScale(
        framework_id="hsk",
        bands=(
            LevelBand("HSK 1", 0.0, 12.0, aliases=("1", "hsk1", "hsk-1")),
            LevelBand("HSK 2", 12.0, 22.0, aliases=("2", "hsk2", "hsk-2")),
            LevelBand("HSK 3", 22.0, 34.0, aliases=("3", "hsk3", "hsk-3")),
            LevelBand("HSK 4", 34.0, 48.0, aliases=("4", "hsk4", "hsk-4")),
            LevelBand("HSK 5", 48.0, 60.0, aliases=("5", "hsk5", "hsk-5")),
            LevelBand("HSK 6", 60.0, 74.0, aliases=("6", "hsk6", "hsk-6")),
            LevelBand("HSK 7", 74.0, 82.0, aliases=("7", "hsk7", "hsk-7")),
            LevelBand("HSK 8", 82.0, 90.0, aliases=("8", "hsk8", "hsk-8")),
            LevelBand("HSK 9", 90.0, 100.0, aliases=("9", "hsk9", "hsk-9")),
        ),
    ),
    "topik": ProficiencyScale(
        framework_id="topik",
        bands=(
            LevelBand("TOPIK 1", 0.0, 20.0, aliases=("1", "topik1", "topik-1")),
            LevelBand("TOPIK 2", 20.0, 40.0, aliases=("2", "topik2", "topik-2")),
            LevelBand("TOPIK 3", 40.0, 60.0, aliases=("3", "topik3", "topik-3")),
            LevelBand("TOPIK 4", 60.0, 80.0, aliases=("4", "topik4", "topik-4")),
            LevelBand("TOPIK 5", 80.0, 92.0, aliases=("5", "topik5", "topik-5")),
            LevelBand("TOPIK 6", 92.0, 100.0, aliases=("6", "topik6", "topik-6")),
        ),
    ),
}


def get_framework_scale(framework_id: str) -> ProficiencyScale | None:
    """Return the built-in ``ProficiencyScale`` for a standard framework, if any."""
    return DEFAULT_SCALES.get(framework_id.casefold().strip())


def list_framework_scales() -> tuple[str, ...]:
    """Return the names of all built-in framework scales."""
    return tuple(sorted(DEFAULT_SCALES.keys()))


def validate_proficiency_range(
    value: object,
    *,
    source: str = "proficiency_range",
) -> tuple[float, float]:
    """Validate a ``[min, max]`` proficiency range on the canonical 0–100 scale."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{source} must be a 2-element list [min, max] within 0–100")
    raw_lo, raw_hi = value
    if isinstance(raw_lo, bool) or isinstance(raw_hi, bool):
        raise ValueError(f"{source} bounds must be numbers, not booleans")
    try:
        lo = float(raw_lo)
        hi = float(raw_hi)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} bounds must be numbers within 0–100") from exc
    if not (SCORE_MIN <= lo < hi <= SCORE_MAX):
        raise ValueError(
            f"{source} must satisfy 0 <= min < max <= 100 (got [{lo}, {hi}])"
        )
    return (lo, hi)


def scale_for_course(
    framework_id: str,
    levels: Sequence[tuple[str, tuple[float, float] | None]],
) -> ProficiencyScale:
    """Build a ``ProficiencyScale`` for a course from explicit ranges or defaults.

    Each item in ``levels`` is ``(level_id, explicit_proficiency_range)``.
    If a level declares ``proficiency_range`` in ``level.yaml``, that range is
    used. Otherwise, the framework's default scale is consulted; if the course
    uses a custom framework with no declared ranges, ``0–100`` is evenly
    subdivided across the course's levels.
    """
    default_scale = get_framework_scale(framework_id)
    if not levels:
        if default_scale is not None:
            return default_scale
        return ProficiencyScale(
            framework_id=framework_id,
            bands=(LevelBand("main", SCORE_MIN, SCORE_MAX),),
        )

    n = len(levels)
    bands: list[LevelBand] = []
    for idx, (level_id, explicit_range) in enumerate(levels):
        default_band = default_scale.level_to_band(level_id) if default_scale is not None else None
        if explicit_range is not None:
            lo, hi = validate_proficiency_range(explicit_range, source=f"level {level_id!r} proficiency_range")
            label = default_band.level if default_band is not None else level_id
            aliases = (
                tuple(dict.fromkeys((*default_band.aliases, level_id)))
                if default_band is not None
                else (level_id,)
            )
            bands.append(LevelBand(level=label, min_score=lo, max_score=hi, aliases=aliases))
        elif default_band is not None:
            aliases = tuple(dict.fromkeys((*default_band.aliases, level_id)))
            bands.append(
                LevelBand(
                    level=default_band.level,
                    min_score=default_band.min_score,
                    max_score=default_band.max_score,
                    aliases=aliases,
                )
            )
        else:
            step = (SCORE_MAX - SCORE_MIN) / n
            lo = round(SCORE_MIN + idx * step, 2)
            hi = round(SCORE_MIN + (idx + 1) * step, 2)
            bands.append(LevelBand(level=level_id, min_score=lo, max_score=hi, aliases=(level_id,)))

    return ProficiencyScale(framework_id=framework_id, bands=tuple(bands))


def score_to_level(score: float, scale: ProficiencyScale | str) -> str:
    """Convenience wrapper mapping a 0–100 score using a scale or framework id."""
    resolved = get_framework_scale(scale) if isinstance(scale, str) else scale
    if resolved is None:
        raise ValueError(f"Unknown proficiency framework: {scale!r}")
    return resolved.score_to_level(score)


def map_score_across_frameworks(
    score: float,
    frameworks: Sequence[str] = ("cefr", "jlpt", "hsk", "topik"),
) -> dict[str, str]:
    """Project a single 0–100 score onto multiple standard frameworks."""
    result: dict[str, str] = {}
    for fw in frameworks:
        scale = get_framework_scale(fw)
        if scale is not None:
            result[scale.framework_id] = scale.score_to_level(score)
    return result
