from pathlib import Path

import pytest
import yaml

from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.exports.introduction import resolve_task_introduction_units
from openl2.courses.task_validation import validate_task_files
from openl2.mcp.course_design import _task_material_issue_payload, _validate_task_prerequisites_payload
from openl2.mcp.payloads import TaskValidationIssue
from openl2.plugins.jetway.sync import collect_level_learning_tasks


def _presentation(ref: str, uses: tuple[str, ...] = (), *, jointly: tuple[str, ...] = ()) -> dict:
    refs = (ref, *uses)
    return {"type": "presentation", "id": "p-" + "-".join(refs),
            "annotated_text": " ".join(f"[{r.upper()}](concept:{r})" for r in refs),
            "presentation_concepts": [ref, *jointly], "explanation": f"Teach {ref}."}


def _course(tmp_path: Path, exercises: list[dict], *, expansions: list[dict] | None = None) -> Path:
    root = tmp_path / "courses" / "closure"
    root.mkdir(parents=True)
    documents = {
        "course.yaml": {"course_id": "closure", "name": "Closure", "default_track": "en", "instruction_language": "fr",
                        "default_level": "a1", "exercise_source": "course"},
        "concepts.yaml": {"course": "closure", "language": "en", "concept_sets": [{
            "name": "Expressions", "kind": "communicative_expression", "concepts": [
                {"id": ref, "text": ref.upper(), "sense": f"expression {ref}"} for ref in "abcdefgh"]}]},
        "tasks.yaml": {"tasks": ["test"]},
        "tasks/test.yaml": {"task": "test", "outcome": "Use the expressions.", "lessons": [
            {"type": "core", "title": "A", "concepts": list("abcd"), "exercises": exercises},
            * ([{"type": "perform", "scenario": {"title": "Use the expressions."}}] if expansions else []),
            * (expansions or [])]},
    }
    for name, value in documents.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(value, sort_keys=False))
    return root


def _issues(root: Path) -> list:
    return [issue for issue in validate_task_files(resolve_level_context(root)) if issue.rule.startswith("task-lesson-")]


def _resolution(root: Path):
    return resolve_task_introduction_units(compile_level_export(root).tasks[0])


def test_source_order_is_not_a_required_teaching_order(tmp_path: Path) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("c"), _presentation("d"), _presentation("b")])
    assert _issues(root) == []
    units = _resolution(root).units
    assert next(i for i, u in enumerate(units) if u.text == "B") < next(i for i, u in enumerate(units) if u.text == "A B")


def test_cycle_is_an_immediate_validation_and_mcp_prerequisite_error(tmp_path: Path) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("b", ("a",)), _presentation("c"), _presentation("d")])
    issues = _issues(root)
    assert len(issues) == 1
    assert issues[0].rule == "task-lesson-introduction-order"
    assert len(issues[0].details["concept_refs"]) == 2
    TaskValidationIssue.model_validate(_task_material_issue_payload(issues[0]))
    payload = _validate_task_prerequisites_payload(root, task_id="test")
    assert any(issue["rule"] == "task-lesson-introduction-order" for issue in payload["issues"])
    assert len(_resolution(root).unresolved_refs) == 2


def test_genuine_joint_presentation_breaks_cycle(tmp_path: Path) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",), jointly=("b",)), _presentation("b", ("a",)), _presentation("c"), _presentation("d")])
    assert _issues(root) == []
    assert len(_resolution(root).units[0].introduced_refs) == 2


def test_an_alternative_independent_example_is_used_when_first_choices_cycle(tmp_path: Path) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("b", ("a",)),
                            _presentation("a"), _presentation("c"), _presentation("d")])
    assert _issues(root) == []
    assert any(unit.text == "A" for unit in _resolution(root).units)


def test_separate_presentations_on_same_sentence_do_not_invent_joint_teaching(tmp_path: Path) -> None:
    a = _presentation("a", ("b",))
    b = {**a, "id": "p-b", "presentation_concepts": ["b"], "explanation": "Teach b."}
    root = _course(tmp_path, [a, b, _presentation("c"), _presentation("d")])
    assert len(_issues(root)) == 1


@pytest.mark.parametrize("closure", ["open", "strict"])
def test_open_background_does_not_waive_dependencies_between_owned_targets(tmp_path: Path, closure: str) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("b", ("a",)), _presentation("c"), _presentation("d")])
    path = root / "course.yaml"
    data = yaml.safe_load(path.read_text())
    data["validation_closure"] = closure
    path.write_text(yaml.safe_dump(data))
    assert len(_issues(root)) == 1


def test_core_cannot_consume_a_later_expansion_target(tmp_path: Path) -> None:
    expansion = {"type": "expansion", "name": "extra", "title": "E", "concepts": list("efgh"),
                 "exercises": [_presentation(ref) for ref in "efgh"]}
    root = _course(tmp_path, [_presentation("a", ("e",)), *[_presentation(ref) for ref in "bcd"]], expansions=[expansion])
    issues = _issues(root)
    assert any(issue.rule == "task-lesson-order-cycle" for issue in issues)
    for issue in issues:
        TaskValidationIssue.model_validate(_task_material_issue_payload(issue))


def test_reteaching_does_not_forget_an_earlier_introduction(tmp_path: Path) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("b", ("a",)), _presentation("c"), _presentation("d")])
    earlier = {"task": "earlier", "outcome": "Prepare a.", "lessons": [{
        "type": "core", "title": "A", "concepts": list("aefg"), "exercises": [_presentation(ref) for ref in "aefg"]}]}
    (root / "tasks/earlier.yaml").write_text(yaml.safe_dump(earlier))
    (root / "tasks.yaml").write_text(yaml.safe_dump({"tasks": ["earlier", "test"]}))
    assert _issues(root) == []
    task = compile_level_export(root).task_by_id["test"]
    assert not resolve_task_introduction_units(task).unresolved_refs


@pytest.mark.parametrize("authored_presentation", [False, True])
def test_unintroduced_lexical_word_can_use_real_standalone_fallback(tmp_path: Path, authored_presentation: bool) -> None:
    root = _course(tmp_path, [_presentation("a", ("b",)), _presentation("c"), _presentation("d"),
                            (_presentation("b", ("a",)) if authored_presentation else
                             {"type": "utterance", "annotated_text": "[B](concept:b) [A](concept:a)"})])
    path = root / "concepts.yaml"
    data = yaml.safe_load(path.read_text())
    data["concept_sets"][0]["concepts"][1]["kind"] = "lexical"
    # Separate set so the inherited kind cannot conflict with the member.
    lexical = data["concept_sets"][0]["concepts"].pop(1)
    data["concept_sets"].append({"name": "Words", "kind": "lexical", "concepts": [lexical]})
    path.write_text(yaml.safe_dump(data))
    assert _issues(root) == []
    assert any(unit.origin.value == "lexical fallback" and unit.text == "B" for unit in _resolution(root).units)
    templates = collect_level_learning_tasks(compile_level_export(root))[0]["lessons"][0]["exercise_templates"]
    assert any(item.get("type") == "introduction" and item["text"] == "B" for item in templates)
    if authored_presentation:
        assert any(item["text"] == "B A" and item.get("explanation") == "Teach b." for item in templates)

