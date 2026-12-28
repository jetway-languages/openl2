"""Unit tests for OpenL2's 0–100 numeric proficiency scale and framework mappings."""

from __future__ import annotations

import pytest

from openl2.courses.course_project import CourseMetadata, explicit_levels
from openl2.courses.level_predictor import (
    DifficultyProfile,
    split_text_into_sentences,
)
from openl2.courses.proficiency_scale import (
    DEFAULT_SCALES,
    LevelBand,
    ProficiencyScale,
    get_framework_scale,
    map_score_across_frameworks,
    scale_for_course,
    score_to_level,
    validate_proficiency_range,
)
from openl2.courses.repository import LevelRepository


def test_default_scales_map_scores_across_cefr_jlpt_hsk():
    assert score_to_level(10.0, "cefr") == "A1"
    assert score_to_level(30.0, "cefr") == "A2"
    assert score_to_level(50.0, "cefr") == "B1"
    assert score_to_level(70.0, "cefr") == "B2"
    assert score_to_level(85.0, "cefr") == "C1"
    assert score_to_level(96.0, "cefr") == "C2"

    assert score_to_level(12.0, "jlpt") == "N5"
    assert score_to_level(28.0, "jlpt") == "N4"
    assert score_to_level(45.0, "jlpt") == "N3"
    assert score_to_level(65.0, "jlpt") == "N2"
    assert score_to_level(85.0, "jlpt") == "N1"

    assert score_to_level(8.0, "hsk") == "HSK 1"
    assert score_to_level(18.0, "hsk") == "HSK 2"
    assert score_to_level(28.0, "hsk") == "HSK 3"
    assert score_to_level(42.0, "hsk") == "HSK 4"
    assert score_to_level(68.0, "hsk") == "HSK 6"

    assert score_to_level(10.0, "topik") == "TOPIK 1"
    assert score_to_level(30.0, "topik") == "TOPIK 2"
    assert score_to_level(50.0, "topik") == "TOPIK 3"
    assert score_to_level(70.0, "topik") == "TOPIK 4"
    assert score_to_level(85.0, "topik") == "TOPIK 5"
    assert score_to_level(96.0, "topik") == "TOPIK 6"

    projected = map_score_across_frameworks(45.0)
    assert projected == {"cefr": "B1", "jlpt": "N3", "hsk": "HSK 4", "topik": "TOPIK 3"}


def test_scale_clamps_out_of_range_scores():
    cefr = get_framework_scale("cefr")
    assert cefr is not None
    assert cefr.score_to_level(-5.0) == "A1"
    assert cefr.score_to_level(100.0) == "C2"
    assert cefr.score_to_level(150.0) == "C2"


def test_scale_for_course_respects_explicit_ranges_and_custom_subdivision():
    custom = scale_for_course("custom-latin", [("1", None), ("2", None), ("3", None), ("4", None)])
    assert [(b.level, b.min_score, b.max_score) for b in custom.bands] == [
        ("1", 0.0, 25.0),
        ("2", 25.0, 50.0),
        ("3", 50.0, 75.0),
        ("4", 75.0, 100.0),
    ]
    assert custom.score_to_level(30.0) == "2"

    overridden = scale_for_course("jlpt", [("n5", (0.0, 18.0)), ("n4", None)])
    assert overridden.level_range("n5") == (0.0, 18.0)
    assert overridden.level_range("n4") == (20.0, 35.0)
    assert overridden.score_to_level(17.5) == "N5"


def test_validate_proficiency_range_rejects_invalid_bounds():
    assert validate_proficiency_range([0, 20]) == (0.0, 20.0)
    assert validate_proficiency_range((35.5, 55.0)) == (35.5, 55.0)
    for bad in ([20, 20], [30, 20], [-1, 20], [0, 101], [0], [True, 20], "0-20"):
        with pytest.raises(ValueError):
            validate_proficiency_range(bad)


def test_explicit_levels_orders_jlpt_by_proficiency_not_alphabetically(tmp_path):
    for lvl in ("n1", "n2", "n3", "n4", "n5"):
        d = tmp_path / lvl
        d.mkdir()
        (d / "level.yaml").write_text("exit_criteria: {}\n", encoding="utf-8")

    meta = CourseMetadata.from_dict(
        {"course_id": "jlpt", "name": "JLPT", "framework_id": "jlpt", "language": "ja", "default_level": "n5"},
        course_id="jlpt",
        course_root=tmp_path,
    )
    assert explicit_levels(tmp_path, meta) == ["n5", "n4", "n3", "n2", "n1"]


def test_level_repository_loads_proficiency_range(tmp_path):
    (tmp_path / "level.yaml").write_text(
        "proficiency_range: [0, 20]\nexit_criteria:\n  summary: Basics\n",
        encoding="utf-8",
    )
    repo = LevelRepository(tmp_path)
    assert repo.load_proficiency_range() == (0.0, 20.0)


def test_japanese_sentence_splitting():
    text = "私は学生です。毎日日本語を勉強します！コーヒーが好きですか？"
    sents = split_text_into_sentences(text)
    assert sents == [
        "私は学生です。",
        "毎日日本語を勉強します！",
        "コーヒーが好きですか？",
    ]
