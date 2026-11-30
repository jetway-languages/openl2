from __future__ import annotations

from pathlib import Path

from openl2.courses.concept_authoring_rules import load_concept_authoring_rules


RULES_ROOT = Path(__file__).resolve().parents[1] / "src" / "openl2" / "courses" / "concept_authoring_rules"


def test_regional_language_code_uses_base_language_overrides() -> None:
    resolved = load_concept_authoring_rules("de-DE", root=RULES_ROOT, language_name="German")

    assert resolved.language == "de-DE"
    assert resolved.language_name == "German"
    assert resolved.sources == ["common", "de"]


def test_every_shipped_rule_source_is_schema_valid() -> None:
    for language in ("en", "de", "fr", "es", "zh-cn", "it", "nl", "ja"):
        resolved = load_concept_authoring_rules(language, root=RULES_ROOT)
        assert resolved.sources == ["common", language]
        rule_ids = [rule.id for rule in resolved.rules]
        assert len(rule_ids) == len(set(rule_ids))
