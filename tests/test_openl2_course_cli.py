from __future__ import annotations
import json
from pathlib import Path

from typer.testing import CliRunner

from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result, task_check_id
from openl2.courses.cli import app
from openl2.courses.course_project import init_course, load_course_metadata
from openl2.courses.libraries import init_library, library_summary, validate_library
from openl2.courses.workspace import CourseWorkspace
from openl2.plugins.jetway.sync import JetwayCoursePublishResult, JetwayCourseRegistrationResult

runner = CliRunner()


def test_analyze_passages_accepts_exact_text_metadata_override(tmp_path):
    library = tmp_path / "library"
    _write(library / "library.yaml", "language: es-mx\nversion: 1.0.0\n")
    _write(library / "lexicon" / "f.yaml", """concept_sets:
- name: Lugares
  kind: lexical
  concepts:
  - id: farmacia
    text: la farmacia
    sense: Lugar donde se venden medicamentos
    pos: noun
""")
    passages = tmp_path / "passages.txt"
    _write(passages, "Farmacias")
    facts = tmp_path / "facts.jsonl"
    corrected = {"text": "Farmacias", "tokens": [{
        "text": "Farmacias", "start": 0, "end": 9, "lemma": "farmacia", "pos": "NOUN",
    }]}
    _write(facts, json.dumps(corrected) + "\n")
    args = ["analyze-passages", str(library), str(passages), "--analysis-jsonl", str(facts), "--json"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["matched_token_count"] == 1

    _write(passages, "Farmacia")
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "no exact sentence match" in result.output


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _target_course(tmp_path: Path) -> Path:
    root = tmp_path / "courses" / "sample"
    _write(
        root / "course.yaml",
        """course_id: sample
name: Sample
default_track: en
default_level: a1
tracks:
  en:
    language: en
""",
    )
    track = root / "en"
    _write(
        track / "concepts.yaml",
        """course: sample
language: en
concept_sets:
- name: Greetings
  kind: communicative_expression
  concepts:
  - id: hello
    text: hello
    sense: greet someone
  - id: morning
    text: Good morning
    sense: greet someone in the morning
  - id: wellbeing
    text: How are you?
    sense: ask about someone's wellbeing
  - id: goodbye
    text: See you later
    sense: say goodbye
""",
    )
    level = track / "a1"
    _write(level / "level.yaml", "exit_criteria:\n  can_do: [greet someone]\n")
    _write(level / "tasks.yaml", "tasks: [sample.a1.en.greet]\n")
    _write(
        level / "tasks" / "greet.yaml",
        """task: sample.a1.en.greet
outcome: greet someone
lessons:
- type: core
  title: Hello.
  concepts: [hello, morning, wellbeing, goodbye]
  exercises:
  - id: hello-presentation
    type: presentation
    annotated_text: '[Hello](concept:hello).'
    presentation_concepts: [hello]
    explanation: Greet someone with hello.
  - id: morning-presentation
    type: presentation
    annotated_text: '[Good morning](concept:morning).'
    presentation_concepts: [morning]
    explanation: Greet someone in the morning.
  - id: wellbeing-presentation
    type: presentation
    annotated_text: '[How are you?](concept:wellbeing)'
    presentation_concepts: [wellbeing]
    explanation: Ask about their wellbeing.
  - id: goodbye-presentation
    type: presentation
    annotated_text: '[See you later](concept:goodbye).'
    presentation_concepts: [goodbye]
    explanation: Say goodbye when you expect to meet again.
- type: role_play
  role_play:
    title: Greet a colleague
    setting: You meet a colleague in the morning, then leave for a meeting.
    character_name: Sam
    character_role: Your colleague
    opening_question: Good morning!
    annotated_text: '[Good morning](concept:morning)!'
    goals: [Greet your colleague and ask how they are, Say goodbye before leaving]
    example_scenario:
      id: example_dialogue
      title: Morning greeting
      turns:
      - role: interlocutor
        annotated_text: '[Good morning](concept:morning)!'
      - role: learner
        expect_annotated_text: '[How are you?](concept:wellbeing)'
        achieved_goals: [Greet your colleague and ask how they are]
      - role: interlocutor
        annotated_text: '[Hello](concept:hello)!'
      - role: learner
        expect_annotated_text: '[See you later](concept:goodbye).'
        achieved_goals: [Say goodbye before leaving]
""",
    )
    return root


def test_validate_accepts_target_course_and_enforces_require_audit(tmp_path: Path) -> None:
    course = _target_course(tmp_path)

    # Unchecked task walkthrough emits a WARN by default (exit code 0) and ERROR with --require-audit (exit code 1).
    warn_result = runner.invoke(app, ["validate", str(course / "en")])
    assert warn_result.exit_code == 0, warn_result.output
    assert "audit-check-pending" in warn_result.output

    strict_fail = runner.invoke(app, ["validate", str(course / "en"), "--require-audit"])
    assert strict_fail.exit_code == 1
    assert "audit-check-pending" in strict_fail.output

    ws = CourseWorkspace(course / "en", focus="a1")
    check = prepare_audit_check(ws, task_check_id("a1", "sample.a1.en.greet"))
    submit_audit_result(ws, AuditCheckResult(check_id=check.check_id, expected_revision=check.revision))

    clean_result = runner.invoke(app, ["validate", str(course / "en"), "--require-audit"])
    assert clean_result.exit_code == 0, clean_result.output
    assert "No issues found" in clean_result.output


# --- Merged from test_cli_scaffold_and_library.py ---

OPENL2_ROOT = Path(__file__).resolve().parents[1]


def test_init_and_validate_library(tmp_path: Path) -> None:
    lib_dir = tmp_path / "pt-br"
    manifest = init_library(lib_dir, language="pt-br", description="Portuguese starter library.")
    assert manifest.language == "pt-br"
    assert manifest.version == "1.0.0"

    loaded_manifest, issues = validate_library(lib_dir)
    assert loaded_manifest is not None
    assert not [i for i in issues if i.severity.value == "ERROR"]

    summary = library_summary(lib_dir)
    assert summary["language"] == "pt-br"
    assert summary["counts"]["skill_groups"] == 0


def test_init_course_single_and_multi_level(tmp_path: Path) -> None:
    single_dir = tmp_path / "my-sick-call"
    meta = init_course(single_dir, language="en", instruction_language="fr", name="My Sick Call")
    assert meta.course_id == "my-sick-call"
    assert meta.level_axis == "implicit"
    assert meta.uses_library == "en@^1.0"
    assert (single_dir / "course.yaml").is_file()
    assert (single_dir / "level.yaml").is_file()
    assert (single_dir / "tasks.yaml").is_file()
    assert (single_dir / "tasks").is_dir()

    multi_dir = tmp_path / "my-german"
    meta_multi = init_course(multi_dir, language="de", levels=["a1", "a2"], closure="strict")
    assert meta_multi.level_axis == "explicit"
    assert meta_multi.default_level == "a1"
    assert meta_multi.validation_closure == "strict"
    assert load_course_metadata(multi_dir).name == "My German"
    assert (multi_dir / "a1" / "level.yaml").is_file()
    assert (multi_dir / "a2" / "tasks.yaml").is_file()


def test_cli_library_and_course_init_commands(tmp_path: Path) -> None:
    runner = CliRunner()

    res_list = runner.invoke(app, ["library", "list", "--json"])
    assert res_list.exit_code == 0, res_list.output
    listed = json.loads(res_list.output)
    assert any(item["language"] == "de" for item in listed)

    res_info = runner.invoke(app, ["library", "info", str(OPENL2_ROOT / "libraries" / "la"), "--json"])
    assert res_info.exit_code == 0, res_info.output
    info = json.loads(res_info.output)
    assert info["language"] == "la"
    assert info["counts"]["skill_groups"] > 0

    res_val = runner.invoke(app, ["library", "validate", str(OPENL2_ROOT / "libraries" / "la")])
    assert res_val.exit_code == 0, res_val.output

    new_lib = tmp_path / "pt-br"
    res_init_lib = runner.invoke(app, ["library", "init", str(new_lib), "--lang", "pt-br"])
    assert res_init_lib.exit_code == 0, res_init_lib.output
    assert (new_lib / "library.yaml").is_file()

    new_course = tmp_path / "cafe-french"
    res_init_course = runner.invoke(
        app,
        ["course", "init", str(new_course), "--lang", "fr", "--name", "Cafe French"],
    )
    assert res_init_course.exit_code == 0, res_init_course.output
    assert (new_course / "course.yaml").is_file()
