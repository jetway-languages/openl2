from types import SimpleNamespace

from openl2.courses.cli import emit_level_report
from openl2.courses.issue_set import IssueSet
from openl2.courses.issues import Severity, ValidationIssue
from openl2.courses.linguistic_coverage import split_linguistic_coverage
from openl2.mcp.course_design import _task_material_validation_payload


def notice(key, reasons, task="sample.task"):
    return ValidationIssue(Severity.INFO, "task-derivation-unchecked", "task.yaml", "; ".join(reasons),
                           details={"task_id": task, "material_key": key, "unchecked": reasons, "unchecked_checks": [{"code": code, "message": reason} for code, reason in zip(("analysis_unavailable", "pos_unchecked", "feature_unchecked"), reasons)]})


def test_coverage_counts_distinct_fields_and_overlapping_categories():
    reasons = ["No saved linguistic facts", "Noun.pos=noun: source fact missing", "Noun.case=Dat not checked"]
    issues = IssueSet.from_iterable([notice("one", reasons), notice("two", reasons), notice("one", reasons)])
    assert len(issues) == 2  # Identical reasons in a task are still distinct fields.
    actionable, summary = split_linguistic_coverage(issues)
    assert not actionable
    assert summary.unchecked_material_count == 2 and summary.affected_task_count == 1
    assert {group.reason: group.material_count for group in summary.groups} == {
        "analysis_unavailable": 2, "pos_unchecked": 2, "feature_unchecked": 2,
    }


def test_real_validation_failures_survive_coverage_partition():
    error = ValidationIssue(Severity.ERROR, "task-derivation-provider_feature_mismatch", "task.yaml", "case conflict")
    info = ValidationIssue(Severity.INFO, "another-rule", "task.yaml", "another advisory")
    issues = [notice("one", ["Noun.case=Dat not checked"]), error, info]
    payload = _task_material_validation_payload([], issues, include_issues=True)
    assert payload["validation_status"] == "fail"
    assert (payload["error_count"], payload["info_count"], payload["issue_count"]) == (1, 1, 2)
    assert payload["linguistic_coverage"]["unchecked_text_count"] == 1
    assert len(payload["issues"]) == 2
    assert _task_material_validation_payload([], [info], include_issues=True)["validation_status"] == "pass"
    # Even a wrongly classified rule must never hide an ERROR.
    mislabeled = ValidationIssue(Severity.ERROR, "task-derivation-unchecked", "task.yaml", "failure")
    assert split_linguistic_coverage([mislabeled])[0] == [mislabeled]


def test_cli_prints_bounded_coverage_instead_of_each_notice(capsys):
    issues = [notice(str(index), ["No saved linguistic facts"]) for index in range(100)]
    emit_level_report(SimpleNamespace(level_dir="sample/main"), issues, "tasks")
    output = capsys.readouterr().out
    assert "100 text fields" in output and "No issues found" in output
    assert "100 INFO" not in output and len(output.splitlines()) < 12


def test_task_and_pack_coverage_count_owners_separately(capsys):
    task_issue = notice("utterance", ["No saved linguistic facts"])
    pack_issues = [
        ValidationIssue(Severity.INFO, "vocab-pack-derivation-unchecked", "pack.yaml", "No saved facts",
                        details={"pack_id": "bread", "material_key": key})
        for key in ("loaf", "bun")
    ]
    emit_level_report(SimpleNamespace(level_dir="demo/main"), [task_issue, *pack_issues], "all")
    output = capsys.readouterr().out
    assert "3 text fields" in output
    assert "1 task and 1 vocabulary pack " in output
    assert "No issues found" in output
