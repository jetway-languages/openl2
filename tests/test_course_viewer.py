from __future__ import annotations

from pathlib import Path

from openl2.courses.viewer.builder import _material_turn_nodes, build_snapshot
from openl2.courses.viewer.models import VocabPackViewNode

OPENL2_ROOT = Path(__file__).resolve().parents[1]


def test_viewer_snapshot_includes_level_vocab_packs() -> None:
    snapshot = build_snapshot(
        OPENL2_ROOT / "courses" / "cefr" / "en" / "a1",
        include_validation=False,
        include_evidence=False,
    )
    a1 = next(level for level in snapshot.levels if level.id == "a1")
    assert a1.vocab_packs, "Expected CEFR EN A1 snapshot to include vocab packs"
    first = a1.vocab_packs[0]
    assert isinstance(first, VocabPackViewNode)
    assert first.pack
    assert first.title
    assert first.topic
    assert first.category in {"topical", "exam"}
    assert first.after_task
    assert first.concepts
    assert first.exercises_count == len(first.exercises)
    assert first.exercises_count > 0
    assert any(ex.annotations for ex in first.exercises)


def test_viewer_learner_turn_prefers_expect_over_text() -> None:
    turns = _material_turn_nodes(
        [
            {
                "role": "learner",
                "annotated_text": "Stale [partner](concept:friend) line.",
                "expect_annotated_text": "Expected [learner](concept:student) reply.",
            },
            {
                "role": "learner",
                "annotated_text": "Stale [partner](concept:friend) line.",
                "expect": "Plain expected learner reply.",
            },
            {
                "role": "interlocutor",
                "annotated_text": "Partner [question](concept:question)?",
                "expect_annotated_text": "Ignored expect.",
            },
        ]
    )
    assert turns[0].text == "Expected learner reply."
    assert turns[1].text == "Plain expected learner reply."
    assert turns[2].text == "Partner question?"
