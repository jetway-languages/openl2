from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from openl2.courses.audit_checks import AuditCheckResult, AuditResultRevision
from openl2.mcp import audit_tools


def _write_yaml(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


@pytest.fixture(params=[("implicit", "explicit"), ("implicit", "implicit"), ("explicit", "explicit")])
def audit_course(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> dict:
    track_axis, level_axis = request.param
    root = tmp_path / "courses"
    course_root = root / "audit-test"
    metadata = {
        "course_id": "audit-test",
        "name": "Audit test",
        "framework_id": "custom",
        "default_track": "en",
        # The declared default deliberately differs from the first level.
        "default_level": "a2" if level_axis == "explicit" else "main",
    }
    if track_axis == "explicit":
        metadata["tracks"] = {"en": {"language": "en"}, "fr": {"language": "fr"}}
    if level_axis == "explicit":
        metadata["levels"] = ["a1", "a2"]
    _write_yaml(course_root / "course.yaml", metadata)
    for track in ("en", "fr") if track_axis == "explicit" else ("en",):
        track_root = course_root / track if track_axis == "explicit" else course_root
        _write_yaml(track_root / "concepts.yaml", {"course": "audit-test", "language": track, "concept_sets": []})
        levels = ("a1", "a2") if level_axis == "explicit" else ("main",)
        for level in levels:
            level_root = track_root / level if level_axis == "explicit" else track_root
            _write_yaml(level_root / "tasks.yaml", {"tasks": []})
            _write_yaml(level_root / "level.yaml", {"exit_criteria": {"can_do": [f"Communicate at {level}."]}})
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(root))
    return {**metadata, "track_axis": track_axis, "level_axis": level_axis}


@pytest.mark.parametrize(
    "audit_course,level,track,expected_track,expected_level,expected_levels",
    [
        pytest.param(("explicit", "explicit"), "", "", "en", "a2", ("a2",), id="default-track-and-level"),
        pytest.param(("explicit", "explicit"), "  ", "", "en", "a2", ("a2",), id="blank-level"),
        pytest.param(("explicit", "explicit"), "all", "", "en", "a2", None, id="all-levels"),
        pytest.param(("explicit", "explicit"), "course", "", "en", "a2", None, id="course-alias"),
        pytest.param(("explicit", "explicit"), " ALL ", "", "en", "a2", None, id="normalized-all"),
        pytest.param(("explicit", "explicit"), "a2", "en", "en", "a2", ("a2",), id="explicit-default-level"),
        pytest.param(("explicit", "explicit"), " A1 ", " en ", "en", "a1", ("a1",), id="normalized-first-level"),
        pytest.param(("explicit", "explicit"), "all", " FR ", "fr", "a2", None, id="nondefault-track"),
        pytest.param(("implicit", "explicit"), "", "", "en", "a2", ("a2",), id="implicit-track-default"),
        pytest.param(("implicit", "explicit"), "all", "", "en", "a2", None, id="implicit-track-all"),
        pytest.param(("implicit", "explicit"), "a1", "", "en", "a1", ("a1",), id="implicit-track-first"),
        pytest.param(("implicit", "implicit"), "", "", "en", "main", ("main",), id="singleton-default"),
        pytest.param(("implicit", "implicit"), "all", "", "en", "main", None, id="singleton-all"),
        pytest.param(("implicit", "implicit"), "main", "", "en", "main", ("main",), id="singleton-explicit-level"),
    ],
    indirect=["audit_course"],
)
def test_audit_selector_resolution(
    audit_course: dict, level: str, track: str, expected_track: str,
    expected_level: str, expected_levels: tuple[str, ...] | None,
) -> None:
    # Exercise normalization and layouts once at the shared selector boundary;
    # persistence and each public adapter are covered separately below.
    workspace = audit_tools._workspace("audit-test", level, track)
    assert workspace.resolved_target.track == expected_track
    assert workspace.focus == expected_level
    assert audit_tools._levels(workspace, level) == expected_levels
    assert audit_tools._context("audit-test", workspace, level) == {
        "course": "audit-test", "track": expected_track,
        "level": level.strip().lower() if expected_levels is None else expected_level,
    }


@pytest.mark.parametrize("level", [None, "all", "first"])
def test_audit_selector_preparation_submission_and_clearing(audit_course: dict, level: str | None) -> None:
    default_level = audit_course["default_level"]
    if level == "first":
        level = "a1" if audit_course["level_axis"] == "explicit" else "main"
    selectors = {} if level is None else {"level": level}
    # Special selectors retain default-track selection even with multiple tracks.
    # Explicit levels still require a track on a multi-track course.
    normalized = (level or "").strip().lower()
    if audit_course["track_axis"] == "explicit" and normalized not in {"", "all", "course"}:
        selectors["track"] = "en"
    all_levels = normalized in {"all", "course"}
    expected_level = normalized if all_levels else normalized or default_level
    if all_levels and audit_course["level_axis"] == "explicit":
        expected_ids = ["level:a1", "level:a2"]
    else:
        expected_ids = [f"level:{default_level if all_levels else expected_level}"]
    context = {"course": "audit-test", "track": "en", "level": expected_level}

    prepared = audit_tools.prepare_audit_checks(course="audit-test", scope="level", **selectors)
    assert {key: prepared[key] for key in context} == context
    assert prepared["count"] == len(expected_ids)
    checks = list(prepared["checks"])
    if prepared["has_more"]:
        second_page = audit_tools.prepare_audit_checks(course="audit-test", scope="level", offset=1, **selectors)
        checks.extend(second_page["checks"])
    assert [check["check_id"] for check in checks] == expected_ids
    assert all(check["status"] == "not_checked" for check in checks)

    submitted = audit_tools.submit_audit_results(
        course="audit-test",
        results=[AuditCheckResult(check_id=check["check_id"], expected_revision=check["revision"]) for check in checks],
        **selectors,
    )
    assert {key: submitted[key] for key in context} == context
    assert submitted["submitted_count"] == submitted["clean_count"] == len(expected_ids)
    assert audit_tools.prepare_audit_checks(course="audit-test", scope="level", **selectors)["count"] == 0

    cleared = audit_tools.clear_audit_results(
        course="audit-test",
        results=[AuditResultRevision(check_id=check["check_id"], expected_revision=check["revision"]) for check in checks],
        **selectors,
    )
    assert {key: cleared[key] for key in context} == context
    assert cleared["cleared_result_count"] == len(expected_ids)
    reopened = audit_tools.prepare_audit_checks(course="audit-test", scope="level", **selectors)
    assert reopened["count"] == len(expected_ids)
    assert reopened["checks"][0]["status"] == "not_checked"


@pytest.mark.parametrize("audit_course", [("explicit", "explicit")], indirect=True)
def test_explicit_track_selection_is_retained(audit_course: dict) -> None:
    selectors = {"level": "all"}
    prepared = audit_tools.prepare_audit_checks(course="audit-test", scope="course", track=" FR ", **selectors)
    assert prepared["track"] == "fr"
    assert prepared["level"] == "all"
    check = prepared["checks"][0]
    assert check["check_id"] == "course"
    submitted = audit_tools.submit_audit_results(
        course="audit-test", track="fr", **selectors,
        results=[AuditCheckResult(check_id=check["check_id"], expected_revision=check["revision"])],
    )
    assert submitted["track"] == "fr"
    assert submitted["clean_count"] == 1
    # Persisted results belong to the selected track.
    assert audit_tools.prepare_audit_checks(course="audit-test", scope="course")["checks"][0]["status"] == "not_checked"
    assert audit_tools.prepare_audit_checks(course="audit-test", scope="course", track="fr", **selectors)["count"] == 0
    cleared = audit_tools.clear_audit_results(
        course="audit-test", track="fr", **selectors,
        results=[AuditResultRevision(check_id=check["check_id"], expected_revision=check["revision"])],
    )
    assert cleared["track"] == "fr"
    assert cleared["cleared_result_count"] == 1


def _invalid_selectors(audit_course: dict, level: str | None) -> tuple[dict, type[Exception], str]:
    selectors = {} if level is None else {"level": audit_course["default_level"] if level == "default" else level}
    if level == "missing":
        selectors["track"] = "en" if audit_course["track_axis"] == "explicit" else ""
        error, message = ValueError, "level"
    elif audit_course["track_axis"] == "implicit":
        # Even the implicit track's own ID is an invalid explicit selector.
        selectors["track"] = "en"
        error, message = ValueError, "implicit track"
    else:
        selectors["track"] = "missing"
        error = ValueError if level == "default" else KeyError
        message = "[Uu]nknown track"
    return selectors, error, message


@pytest.mark.parametrize("level", [None, "all", "course", "default", "missing"])
def test_invalid_explicit_selectors_still_fail(audit_course: dict, level: str | None) -> None:
    selectors, error, message = _invalid_selectors(audit_course, level)
    with pytest.raises(error, match=message):
        audit_tools._workspace("audit-test", level=selectors.get("level", ""), track=selectors["track"])


@pytest.mark.parametrize("tool", ["prepare_audit_checks", "submit_audit_results", "clear_audit_results"])
def test_audit_adapters_reject_invalid_track(audit_course: dict, tool: str) -> None:
    selectors, error, message = _invalid_selectors(audit_course, None)
    arguments = {"scope": "level"} if tool == "prepare_audit_checks" else {"results": [
        AuditCheckResult(check_id="course", expected_revision="unused") if tool == "submit_audit_results" else
        AuditResultRevision(check_id="course", expected_revision="unused"),
    ]}
    with pytest.raises(error, match=message):
        getattr(audit_tools, tool)(course="audit-test", **selectors, **arguments)
