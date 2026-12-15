from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from openl2.courses.course_project import load_course_metadata, resolve_course_target
from openl2.courses.context import resolve_course_contexts
from openl2.mcp.course_design import check_course_health, create_course, create_level, create_track


def write_yaml(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def scaffold_level(level_root: Path) -> None:
    course_root = next(parent for parent in [level_root, *level_root.parents] if (parent / "course.yaml").is_file())
    metadata = yaml.safe_load((course_root / "course.yaml").read_text(encoding="utf-8"))
    rel = level_root.relative_to(course_root).parts
    if len(rel) == 0:
        track_root = level_root
        track = metadata["default_track"]
    elif len(rel) == 1 and metadata.get("tracks"):
        track_root = level_root
        track = level_root.name
    elif len(rel) == 1:
        track_root = course_root
        track = metadata["default_track"]
    else:
        track_root = level_root.parent
        track = track_root.name
    write_yaml(
        track_root / "concepts.yaml",
        {"course": metadata["course_id"], "language": track, "concept_sets": []},
    )
    write_yaml(level_root / "tasks.yaml", {"tasks": []})


@pytest.fixture(autouse=True)
def courses_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "courses"
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(root))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return root


def test_resolves_explicit_track_and_explicit_level(courses_root: Path) -> None:
    write_yaml(
        courses_root / "cefr" / "course.yaml",
        {
            "course_id": "cefr",
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": "en",
            "default_level": "a1",
            "tracks": {"en": {"language": "en"}, "fr": {"language": "fr"}},
        },
    )
    scaffold_level(courses_root / "cefr" / "en" / "a1")
    scaffold_level(courses_root / "cefr" / "fr" / "a1")

    target = resolve_course_target("cefr", track="en", level="a1", courses_root=courses_root)

    assert target.course == "cefr"
    assert target.track == "en"
    assert target.level == "a1"
    assert target.course_root == courses_root / "cefr"
    assert target.track_root == courses_root / "cefr" / "en"
    assert target.level_root == courses_root / "cefr" / "en" / "a1"
    with pytest.raises(ValueError, match="track is required"):
        resolve_course_target("cefr", level="a1", courses_root=courses_root)
    with pytest.raises(ValueError, match="pass track separately"):
        resolve_course_target("cefr/en", level="a1", courses_root=courses_root)


def test_track_id_can_resolve_to_a_canonical_study_language(courses_root: Path) -> None:
    write_yaml(
        courses_root / "cefr" / "course.yaml",
        {
            "course_id": "cefr",
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": "nl",
            "default_level": "a1",
            "tracks": {"nl": {"language": "nl-nl"}},
        },
    )
    level_root = courses_root / "cefr" / "nl" / "a1"
    write_yaml(
        courses_root / "cefr" / "nl" / "concepts.yaml",
        {"course": "cefr", "language": "nl-nl", "concept_sets": []},
    )
    write_yaml(level_root / "tasks.yaml", {"tasks": []})

    target = resolve_course_target("cefr", track="nl", level="a1", courses_root=courses_root)
    contexts = resolve_course_contexts(courses_root / "cefr" / "nl")

    assert target.track == "nl"
    assert target.language == "nl-nl"
    assert contexts[0].language == "nl-nl"


def test_instruction_language_uses_course_default_and_track_override(courses_root: Path) -> None:
    write_yaml(
        courses_root / "cefr" / "course.yaml",
        {
            "course_id": "cefr",
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": "de",
            "default_level": "a1",
            "instruction_language": "en",
            "tracks": {
                "de": {"language": "de"},
                "en": {"language": "en", "instruction_language": "fr"},
            },
        },
    )
    scaffold_level(courses_root / "cefr" / "de" / "a1")
    scaffold_level(courses_root / "cefr" / "en" / "a1")

    german = resolve_course_target("cefr", track="de", level="a1", courses_root=courses_root)
    english = resolve_course_target("cefr", track="en", level="a1", courses_root=courses_root)

    assert german.instruction_language == "en"
    assert english.instruction_language == "fr"


def test_instruction_language_must_differ_from_track_language(courses_root: Path) -> None:
    write_yaml(
        courses_root / "cefr" / "course.yaml",
        {
            "course_id": "cefr",
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": "fr",
            "default_level": "a1",
            "instruction_language": "fr",
            "tracks": {"fr": {"language": "fr"}},
        },
    )
    scaffold_level(courses_root / "cefr" / "fr" / "a1")

    target = resolve_course_target("cefr", track="fr", level="a1", courses_root=courses_root)

    with pytest.raises(ValueError, match="must differ"):
        _ = target.instruction_language


def test_resolves_implicit_track_and_explicit_level(courses_root: Path) -> None:
    write_yaml(
        courses_root / "hsk" / "course.yaml",
        {
            "course_id": "hsk",
            "name": "HSK",
            "framework_id": "hsk",
            "default_track": "zh-cn",
            "default_level": "1",
        },
    )
    scaffold_level(courses_root / "hsk" / "1")

    target = resolve_course_target("hsk", level="1", courses_root=courses_root)

    assert target.track == "zh-cn"
    assert target.track_root == courses_root / "hsk"
    assert target.level_root == courses_root / "hsk" / "1"
    with pytest.raises(ValueError, match="implicit track"):
        resolve_course_target("hsk", track="zh-cn", level="1", courses_root=courses_root)


def test_resolves_singleton_course_with_implicit_axes(courses_root: Path) -> None:
    write_yaml(
        courses_root / "calling-in-sick" / "course.yaml",
        {
            "course_id": "calling-in-sick",
            "name": "Calling in sick",
            "framework_id": "custom",
            "default_track": "en",
            "default_level": "main",
        },
    )
    scaffold_level(courses_root / "calling-in-sick")

    target = resolve_course_target("calling-in-sick", courses_root=courses_root)
    named_default = resolve_course_target("calling-in-sick", level="main", courses_root=courses_root)

    assert target.track == "en"
    assert target.level == "main"
    assert target.level_root == courses_root / "calling-in-sick"
    assert named_default.level_root == target.level_root


def test_course_metadata_accepts_open_validation_closure(courses_root: Path) -> None:
    write_yaml(
        courses_root / "calling-in-sick" / "course.yaml",
        {
            "course_id": "calling-in-sick",
            "name": "Calling in sick",
            "framework_id": "custom",
            "default_track": "en",
            "default_level": "main",
            "validation": {"closure": "open"},
        },
    )

    metadata = load_course_metadata(courses_root / "calling-in-sick")

    assert metadata.validation_closure == "open"
    assert metadata.to_dict()["validation"] == {"closure": "open"}


def test_course_metadata_rejects_unknown_validation_closure(courses_root: Path) -> None:
    write_yaml(
        courses_root / "calling-in-sick" / "course.yaml",
        {
            "course_id": "calling-in-sick",
            "name": "Calling in sick",
            "framework_id": "custom",
            "default_track": "en",
            "default_level": "main",
            "validation": {"closure": "draft"},
        },
    )

    with pytest.raises(ValueError, match="invalid validation.closure"):
        load_course_metadata(courses_root / "calling-in-sick")


def test_resolves_explicit_track_with_implicit_level(courses_root: Path) -> None:
    write_yaml(
        courses_root / "calling-in-sick" / "course.yaml",
        {
            "course_id": "calling-in-sick",
            "name": "Calling in sick",
            "framework_id": "custom",
            "default_track": "en",
            "default_level": "main",
            "tracks": {"en": {"language": "en"}, "zh-cn": {"language": "zh-cn"}},
        },
    )
    scaffold_level(courses_root / "calling-in-sick" / "en")
    scaffold_level(courses_root / "calling-in-sick" / "zh-cn")

    target = resolve_course_target("calling-in-sick", track="en", courses_root=courses_root)

    assert target.track == "en"
    assert target.level == "main"
    assert target.level_root == courses_root / "calling-in-sick" / "en"
    with pytest.raises(ValueError, match="track is required"):
        resolve_course_target("calling-in-sick", courses_root=courses_root)


def test_resolves_contexts_from_explicit_course_root(courses_root: Path) -> None:
    write_yaml(
        courses_root / "cefr" / "course.yaml",
        {
            "course_id": "cefr",
            "name": "CEFR",
            "framework_id": "cefr",
            "default_track": "en",
            "default_level": "a1",
            "tracks": {"en": {"language": "en"}, "fr": {"language": "fr"}},
        },
    )
    scaffold_level(courses_root / "cefr" / "en" / "a1")
    scaffold_level(courses_root / "cefr" / "en" / "a2")
    scaffold_level(courses_root / "cefr" / "fr" / "a1")

    contexts = resolve_course_contexts(courses_root / "cefr")

    assert [(context.language, context.level) for context in contexts] == [("en", "a1"), ("en", "a2"), ("fr", "a1")]
    assert contexts[0].target_inventory is contexts[1].target_inventory
    assert contexts[0].concept_resolver is contexts[1].concept_resolver
    assert contexts[0].target_inventory is not contexts[2].target_inventory


def test_create_course_scaffolds_singleton_layout(courses_root: Path) -> None:
    created = create_course("calling-in-sick", "Calling in sick", track="en", language="en")

    assert created["course"] == "calling-in-sick"
    assert created["track"] == "en"
    assert created["level"] == "main"
    assert (courses_root / "calling-in-sick" / "course.yaml").is_file()
    assert yaml.safe_load((courses_root / "calling-in-sick" / "course.yaml").read_text())["instruction_language"] == "fr"
    assert set(yaml.safe_load((courses_root / "calling-in-sick" / "concepts.yaml").read_text())) == {
        "course",
        "language",
        "concept_sets",
    }
    assert check_course_health(course="calling-in-sick")["validation_summary"]["total"] == 0


def test_create_latin_course_with_multiple_levels(courses_root: Path) -> None:
    create_course("latin", "Lingua Latina", track="la", language="la", level="1", instruction_language="en")
    create_level("latin", level="2")

    contexts = resolve_course_contexts(courses_root / "latin")
    assert [(context.language, context.level) for context in contexts] == [("la", "1"), ("la", "2")]
    for level in ("1", "2"):
        inventory = yaml.safe_load((courses_root / "latin" / level / "concepts.yaml").read_text())
        assert inventory["language"] == "la"
        assert check_course_health(course="latin", level=level)["validation_summary"]["total"] == 0


def test_create_level_materializes_implicit_level(courses_root: Path) -> None:
    create_course("custom", "Custom", track="en", language="en")

    created = create_level("custom", level="next")

    metadata = load_course_metadata(courses_root / "custom")
    assert metadata.level_axis == "explicit"
    assert created["materialized"] == ["tasks", "tasks.yaml"]
    assert not (courses_root / "custom" / "concepts.yaml").exists()
    assert (courses_root / "custom" / "main" / "concepts.yaml").is_file()
    assert (courses_root / "custom" / "next" / "concepts.yaml").is_file()
    assert (courses_root / "custom" / "main" / "tasks.yaml").is_file()
    assert (courses_root / "custom" / "next" / "tasks.yaml").is_file()


def test_create_track_materializes_implicit_track(courses_root: Path) -> None:
    create_course("custom", "Custom", track="en", language="en")

    created = create_track("custom", track="zh-cn", language="zh-cn")

    metadata = load_course_metadata(courses_root / "custom")
    assert metadata.track_axis == "explicit"
    assert created["track"] == "zh-cn"
    assert (courses_root / "custom" / "en" / "concepts.yaml").is_file()
    assert (courses_root / "custom" / "zh-cn" / "concepts.yaml").is_file()
