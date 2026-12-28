from __future__ import annotations

import csv
import json
import re
from io import StringIO
from pathlib import Path

from typer.testing import CliRunner

from openl2.courses.analysis_store import AnalysisStore, CorrectionRecord, TextLocation
from openl2.courses.audit_checks import AuditCheckResult, prepare_audit_check, submit_audit_result, task_check_id
from openl2.courses.cli import _shared_practice_rows, app
from openl2.courses.course_project import init_course, load_course_metadata
from openl2.courses.libraries import LexicalFeatureSpec, init_library, library_summary, validate_library
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.workspace import CourseWorkspace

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


def _greeting_analysis(text: str, *, split: bool = False) -> LinguisticAnalysis:
    marks = []
    for match in re.finditer(r"\w+|[^\w\s]", text):
        token = match[0]
        data = {"text": token, "start": match.start(), "end": match.end(), "pos": "X"}
        if token == "See":
            data.update(lemma="see", pos="VERB", morphology={"VerbForm": "Fin", "Mood": "Imp"})
        if split and token == "Hello":
            marks.extend([
                {"text": "He", "start": 0, "end": 2, "pos": "PRON"},
                {"text": "llo", "start": 2, "end": 5, "pos": "X"},
            ])
        else:
            marks.append(data)
    return LinguisticAnalysis(text=text, tokens=marks)


def test_shared_prompts_count_distinct_answers_and_keep_meaningful_differences():
    examples = [
        ("At _____.", "home", "one"),
        ("at _____.", "work", "two"),
        ("¿Tiene _____?", "café", "one"),
        ("¿TIENE  _____?", "CAFE\u0301", "two"),
        ("¿Tiene _____?", "té", "three"),
        ("¿Tiene _____?", "jugo", "three"),
        ("_____.", "Hello", "one"),
        ("_____?", "Goodbye", "two"),
        ("At _____.", "", "empty"),
    ]
    assert _shared_practice_rows(examples) == [
        ("¿Tiene _____?", 3, "café | té | jugo", "one | two | three"),
        ("At _____.", 2, "home | work", "one | two"),
    ]


def test_practice_uses_walkthrough_blanks_and_keeps_presentations_separate(tmp_path):
    track = _target_course(tmp_path) / "en"
    level = track / "a1"
    task = level / "tasks/greet.yaml"
    _write(task, task.read_text().replace("- type: role_play", """  - id: hello-again
    type: utterance
    annotated_text: '[Hello](concept:hello), Sam.'
  - id: morning-again
    type: utterance
    annotated_text: '[Good morning](concept:morning), Sam.'
  - id: repeat
    type: utterance
    annotated_text: '[See you later](concept:goodbye)!'
- type: role_play"""))
    _write(level / "vocab_packs.yaml", "vocab_packs: [farewells]\n")
    _write(level / "vocab_packs/farewells.yaml", """pack: farewells
title: Farewells
topic: Leaving
category: topical
after_task: sample.a1.en.greet
concepts: [goodbye]
exercises:
- id: bye-intro
  type: presentation
  presentation_concepts: [goodbye]
  explanation: Say goodbye.
  annotated_text: '[See you later](concept:goodbye).'
- id: bye-practice
  type: utterance
  annotated_text: '[See you later](concept:goodbye), Sam.'
""")
    before = {p: p.read_bytes() for p in track.rglob("*") if p.is_file()}
    result = runner.invoke(app, ["course", "practice", str(track)])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(StringIO(result.stdout), delimiter="\t"))
    assert len(rows) == 5
    by_target = {row["target"]: row for row in rows if row["kind"] == "task"}
    greeting = by_target["hello"]
    assert greeting["ref"].startswith("concept:hello-")
    assert (greeting["exercise"], greeting["prompt"], greeting["answer"]) == ("hello-again", "_____, Sam.", "Hello")
    assert greeting["span"] == "authored" and greeting["alternatives"] == "good morning"
    assert not greeting["gaps"]
    assert not by_target["How are you?"]["exercise"]
    assert "no practice" in by_target["How are you?"]["gaps"]
    assert "no transfer" in by_target["See you later"]["gaps"]
    pack = rows[-1]
    assert (pack["owner"], pack["kind"], pack["exercise"], pack["gaps"]) == ("farewells", "vocab_pack", "bye-practice", "")
    assert pack["ref"] == by_target["See you later"]["ref"]

    shared = runner.invoke(app, ["course", "practice", str(track), "--shared-prompts"])
    assert shared.exit_code == 0, shared.output
    assert list(csv.DictReader(StringIO(shared.stdout), delimiter="\t")) == [{
        "prompt": "_____, Sam.",
        "distinct_answers": "3",
        "answers": "Hello | Good morning | See you later",
        "owners": "sample.a1.en.greet | farewells",
    }]
    scoped = runner.invoke(app, ["course", "practice", str(track), "--shared-prompts", "--id", "farewells"])
    assert scoped.exit_code == 0, scoped.output
    assert not list(csv.DictReader(StringIO(scoped.stdout), delimiter="\t"))
    incompatible = runner.invoke(app, ["course", "practice", str(track), "--shared-prompts", "--gaps"])
    assert incompatible.exit_code == 2

    gaps = runner.invoke(app, ["course", "practice", str(level), "--gaps"])
    assert gaps.exit_code == 1, gaps.output
    assert {row["target"] for row in csv.DictReader(StringIO(gaps.stdout), delimiter="\t")} == {
        "How are you?", "See you later",
    }
    task_only = runner.invoke(app, ["course", "practice", str(level), "--id", "sample.a1.en.greet"])
    assert task_only.exit_code == 0, task_only.output
    assert list(csv.DictReader(StringIO(task_only.stdout), delimiter="\t")) == rows[:-1]
    pack_only = runner.invoke(app, ["course", "practice", str(track), "--id", "farewells", "--gaps"])
    assert pack_only.exit_code == 0, pack_only.output
    assert not list(csv.DictReader(StringIO(pack_only.stdout), delimiter="\t"))
    assert "Checked 1 target for" in pack_only.stderr
    missing = runner.invoke(app, ["course", "practice", str(level), "--id", "not-here"])
    assert missing.exit_code == 2
    assert "not-here" in missing.output
    assert {p: p.read_bytes() for p in track.rglob("*") if p.is_file()} == before


def test_word_forms_uses_field_corrections_and_counts_tasks_turns_and_packs(tmp_path):
    track = _target_course(tmp_path) / "en"
    level = track / "a1"
    _write(level / "vocab_packs.yaml", "vocab_packs: [practice]\n")
    _write(level / "vocab_packs/practice.yaml", """pack: practice
title: Greetings
topic: Everyday greetings
category: topical
after_task: sample.a1.en.greet
concepts: [goodbye]
exercises:
- id: pack-goodbye
  type: utterance
  annotated_text: '[See you later](concept:goodbye).'
""")
    store = AnalysisStore(track)
    texts = ["Hello.", "Good morning.", "How are you?", "See you later.", "Good morning!", "Hello!"]
    store.save_predictions("en", [_greeting_analysis(t) for t in texts])
    # Only the pack uses this alternative reading. A sentence-wide scan of predictions would miss it.
    other = _greeting_analysis("See you later.")
    other.tokens[0].morphology = {"Mood": "Ind"}
    store.save_correction(CorrectionRecord(
        address=TextLocation.for_pack("a1", "practice", "pack-goodbye"),
        language="en", analysis=other, reason="Distinct reading for this field",
    ))
    before = {p: p.read_bytes() for p in track.rglob("*") if p.is_file()}
    args = ["course", "word-forms", str(level), "--word", "see", "--pos", "AUX", "--pos", "VERB"]
    grouped = runner.invoke(app, args)
    assert grouped.exit_code == 0, grouped.output
    rows = list(csv.DictReader(grouped.stdout.splitlines(), delimiter="\t"))
    assert {(r["features"], r["count"], r["source"]) for r in rows} == {
        ("Mood=Ind", "1", "correction"), ("Mood=Imp,VerbForm=Fin", "2", "prediction")
    }
    assert {r["context"] for r in rows} == {"[See] you later."}
    every = runner.invoke(app, ["course", "word-forms", str(track), "--word", "see", "--all-examples"])
    assert every.exit_code == 0, every.output
    assert {r["material"] for r in csv.DictReader(every.stdout.splitlines(), delimiter="\t")} == {
        "goodbye-presentation", "role_play:example_turn:3:expect_annotated_text", "pack-goodbye",
    }
    assert before == {p: p.read_bytes() for p in track.rglob("*") if p.is_file()}


def test_word_forms_surfaces_missing_evidence_and_respects_token_boundaries(tmp_path):
    track = _target_course(tmp_path) / "en"
    AnalysisStore(track).save_predictions("en", [
        _greeting_analysis("Hello.", split=True),
        _greeting_analysis("Good morning!"),
        LinguisticAnalysis(text="Hello!", tokens=[{"text": "Hello!", "start": 0, "end": 6, "pos": "PROPN"}]),
    ])
    result = runner.invoke(app, ["course", "word-forms", str(track), "--boundaries", "--word", "Hello"])
    assert result.exit_code == 1, result.output
    assert "goodbye-presentation\tunavailable" in result.stderr
    assert "role_play:opening_question:annotated_text\tunavailable" not in result.stderr
    rows = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))
    assert {(r["form"], r["pos"], r["context"]) for r in rows} == {
        ("He|llo", "PRON|X", "[Hello]."), ("Hello!", "PROPN", "[Hello!]"),
    }


def test_word_senses_compares_nested_forms_across_turns_and_packs_without_predictions(tmp_path):
    track = _target_course(tmp_path) / "en"
    level = track / "a1"
    concepts = track / "concepts.yaml"
    _write(concepts, concepts.read_text() + """- name: Speech
  kind: lexical
  concepts:
  - id: hello-noun
    text: hello
    pos: noun
    sense: an instance of a greeting
  - id: see
    text: see
    pos: verb
    sense: meet someone
""")
    _write(level / "vocab_packs.yaml", "vocab_packs: [practice]\n")
    _write(level / "vocab_packs/practice.yaml", """pack: practice
title: Greetings
topic: Greetings
category: topical
after_task: sample.a1.en.greet
concepts: [hello-noun]
exercises:
- id: pack-hello
  type: utterance
  annotated_text: 'A short [hello](concept:hello-noun).'
""")
    task = level / "tasks" / "greet.yaml"
    _write(task, task.read_text().replace(
        "'[See you later](concept:goodbye).'", "'[[See](concept:see) you later](concept:goodbye).'"
    ))
    before = {p: p.read_bytes() for p in track.rglob("*") if p.is_file()}
    result = runner.invoke(app, ["course", "word-senses", str(track)])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))
    assert len(rows) == 3
    assert {(r["form"], r["sense"], r["count"], r["start"]) for r in rows} == {
        ("Hello", "greet someone", "2", "0"), ("hello", "an instance of a greeting", "1", "8"),
    }
    assert any(r["material"] == "pack-hello" and r["context"] == "A short [hello]." for r in rows)
    assert any(r["material"] == "role_play:example_turn:2:annotated_text" for r in rows)
    one = runner.invoke(app, ["course", "word-senses", str(level), "--word", "SEE", "--word", "see you later"])
    assert one.exit_code == 0, one.output
    selected = list(csv.DictReader(one.stdout.splitlines(), delimiter="\t"))
    assert {r["context"] for r in selected} == {"[See] you later.", "[See you later]."}
    every = runner.invoke(app, ["course", "word-senses", str(level), "--all"])
    assert every.exit_code == 0, every.output
    assert "Good morning" in every.stdout and "how are you?" in every.stdout.lower()
    assert before == {p: p.read_bytes() for p in track.rglob("*") if p.is_file()}

    _write(task, task.read_text().replace("concept:see)", "concept:missing-sense)"))
    unresolved = runner.invoke(app, ["course", "word-senses", str(level)])
    assert unresolved.exit_code == 1
    assert "concept:missing-sense" in unresolved.stderr


def test_word_senses_compares_authored_boundaries_without_parser_or_parent_duplicates(tmp_path):
    track = _target_course(tmp_path) / "en"
    level = track / "a1"
    concepts = track / "concepts.yaml"
    _write(concepts, concepts.read_text() + "".join(
        f"  - id: {key}\n    text: {word}\n    sense: {key}\n"
        for key, word in (("have", "有"), ("time", "时间"), ("sometimes", "有时"),
                          ("room", "间"), ("you", "你"), ("free", "有时间"))
    ))
    task = level / "tasks" / "greet.yaml"
    _write(task, task.read_text().replace(
        "'[Hello](concept:hello)!'", "'[你](concept:you)[[有](concept:have)[时间](concept:time)](concept:free)！'"
    ))
    _write(level / "vocab_packs.yaml", "vocab_packs: [practice]\n")
    _write(level / "vocab_packs/practice.yaml", """pack: practice
title: Greetings
topic: Greetings
category: topical
after_task: sample.a1.en.greet
concepts: [time]
exercises:
- id: split
  type: utterance
  annotated_text: '[你](concept:you)[有时](concept:sometimes)[间](concept:room)吗？'
- id: space
  type: utterance
  annotated_text: '[有时](concept:sometimes) [间](concept:room)'
""")
    args = ["course", "word-senses", str(track), "--boundaries"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(result.stdout.splitlines(), delimiter="\t"))
    assert len(rows) == 2
    assert {(r["form"], r["split"], r["start"], r["count"], r["context"]) for r in rows} == {
        ("有时间", "有|时间", "1", "1", "你[有时间]！"),
        ("有时间", "有时|间", "1", "1", "你[有时间]吗？"),
    }
    assert any(r["material"] == "split" and r["concepts"].startswith("concept:有时-") for r in rows)
    selected = runner.invoke(app, [*args, "--word", "你有时间"])
    assert selected.exit_code == 0, selected.output
    assert {r["split"] for r in csv.DictReader(selected.stdout.splitlines(), delimiter="\t")} == {
        "你|有|时间", "你|有时|间",
    }
    pack = level / "vocab_packs/practice.yaml"
    _write(pack, pack.read_text().replace(
        "[有时](concept:sometimes)[间](concept:room)", "[有](concept:have)[时间](concept:time)"
    ))
    corrected = runner.invoke(app, args)
    assert corrected.exit_code == 0, corrected.output
    assert not list(csv.DictReader(corrected.stdout.splitlines(), delimiter="\t"))
    verified = runner.invoke(app, [*args, "--word", "有时间"])
    assert verified.exit_code == 0, verified.output
    assert [r["count"] for r in csv.DictReader(verified.stdout.splitlines(), delimiter="\t")] == ["2", "2"]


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
    agent = LexicalFeatureSpec(values=("person", "organization"), pos=("noun",))
    manifest = init_library(
        lib_dir, language="pt-br", description="Portuguese starter library.",
        closed_classes=True, lexical_features={"agent": agent},
    )
    assert manifest.language == "pt-br"
    assert manifest.version == "1.0.0"

    loaded_manifest, issues = validate_library(lib_dir)
    assert loaded_manifest is not None
    assert loaded_manifest.lexical_features["agent"] == agent
    assert "month" in loaded_manifest.lexical_features["closed_class"].values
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
    res_init_lib = runner.invoke(app, ["library", "init", str(new_lib), "--lang", "pt-br", "--closed-classes"])
    assert res_init_lib.exit_code == 0, res_init_lib.output
    assert (new_lib / "library.yaml").is_file()
    manifest, issues = validate_library(new_lib)
    assert manifest is not None and not issues
    assert "cardinal_number" in manifest.lexical_features["closed_class"].values

    new_course = tmp_path / "cafe-french"
    res_init_course = runner.invoke(
        app,
        ["course", "init", str(new_course), "--lang", "fr", "--name", "Cafe French"],
    )
    assert res_init_course.exit_code == 0, res_init_course.output
    assert (new_course / "course.yaml").is_file()
