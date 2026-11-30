from __future__ import annotations

from typing import get_args

from openl2.courses.course_rulebook import RULE_OBJECTS, RuleScope, load_course_rulebook


def test_every_rule_has_an_explicit_finding_threshold() -> None:
    for rule in load_course_rulebook().rules:
        assert rule.finding.warn_when is not None or rule.finding.error_when is not None


def test_task_sequence_is_an_object_evaluated_at_level_scope() -> None:
    assert "task_sequence" in RULE_OBJECTS
    assert "task_sequence" not in get_args(RuleScope)
    assert load_course_rulebook().scope_for_rule("course.tasks.sequence") == "level"
