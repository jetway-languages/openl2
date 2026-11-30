from __future__ import annotations

from typing import Mapping


SOURCE_SUPPORT_SURFACES = frozenset({"presentation", "utterance"})
PROGRESSION_SUPPORT_STAGES = frozenset({"introduce", "imitate", "fade", "produce", "perform"})
PROGRESSION_SUPPORT_MODES = frozenset({"voice", "text"})
TRANSLATION_SUPPORT_VALUES = frozenset({"full_sentence", "concept_hint", "hidden"})

DEFAULT_PROGRESSION_SUPPORT: dict[str, dict[str, str]] = {
    "introduce": {"voice": "full_sentence", "text": "full_sentence"},
    "imitate": {"voice": "full_sentence", "text": "full_sentence"},
    "fade": {"voice": "concept_hint", "text": "concept_hint"},
    "produce": {"voice": "full_sentence", "text": "full_sentence"},
    "perform": {"voice": "hidden", "text": "hidden"},
}


def progression_translation_support(
    support_policy: Mapping[str, Mapping[str, str]],
    stage: str,
    mode: str,
) -> str:
    normalized_mode = "voice" if mode in {"audio", "voice"} else mode
    configured = support_policy.get(stage, {})
    value = configured.get(normalized_mode)
    if value in TRANSLATION_SUPPORT_VALUES:
        return value
    return DEFAULT_PROGRESSION_SUPPORT[stage][normalized_mode]
