from __future__ import annotations

from pathlib import Path

from openl2.courses.viewer.builder import build_snapshot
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
