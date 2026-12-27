"""Test curriculum coverage separately from the optional Korean analyzer probe."""

import csv
import hashlib
import json
from itertools import accumulate
from types import SimpleNamespace

import pytest
from scripts.audit_topik import (
    GRAMMAR_COUNTS,
    LEVEL_ONE_WORDS,
    Anchor,
    Entry,
    Evidence,
    Link,
    Morpheme,
    Point,
    Use,
    candidate_states,
    check_affix,
    check_headword,
    check_vocabulary_target,
    course_evidence,
    cue_status,
    dictionary_links,
    evidence_index,
    exam_matches,
    exam_texts,
    exercises,
    extra_exam_texts,
    first_use,
    grammar_examples,
    marked_uses,
    matches_form,
    morphology_targets,
    opportunities,
    outcome_report,
    particle_candidates,
    particle_cases,
    particle_status,
    practice_pair,
    practice_sites,
    probe_texts,
    progression,
    read_links,
    review_teaching,
    row_status,
    span_status,
    standard_lesson,
    standard_rows,
    support_anchors,
    supports,
    teaching_status,
    verify_curriculum,
    verify_dictionary,
    word_form_rows,
    workbook,
)

from openl2.courses.construction_providers import cumulative_levels
from openl2.courses.level_files import LevelOutcome
from openl2.courses.task_files import PresentationExercise, TaskDocument, UtteranceExercise


@pytest.mark.parametrize(
    ("course", "level", "expected"),
    [
        ("topik", "1", {"1"}),
        ("topik", "2", {"1", "2"}),
        ("topik", "3", {"1", "2", "3"}),
        ("topik", "4", {"1", "2", "3", "4"}),
        ("jlpt", "2", {"3", "2"}),
        ("hsk", "2", {"1", "2"}),
    ],
)
def test_numeric_levels_include_only_prior_grades_and_the_selected_grade(course, level, expected):
    inventory = SimpleNamespace(course=course, concept_sets=[], concept_levels={"a": "1", "b": "2", "c": "3"})
    assert cumulative_levels(inventory, level) == {None, *expected}


def _spine():
    lines = []
    for grade, (start, end) in enumerate(zip([0, *accumulate(GRAMMAR_COUNTS[:-1])], accumulate(GRAMMAR_COUNTS), strict=True), 1):
        lines.append(f"## {grade} · Unit")
        for n in range(end, start, -1):
            lines.append(f"| {n} | -고요 | Use {n} | 저도 가고요. |")
    return lines


def test_progression_tracks_distinct_uses_by_row_within_grade():
    lines = _spine()
    points = progression([*lines, "## Review", "| 5 | a | b | c |"])
    assert points[1].form == points[60].form
    assert points[1].grade == 1 and points[60].grade == 2
    assert points[1].choice != points[60].choice
    assert next(iter(points)) == GRAMMAR_COUNTS[0]
    with pytest.raises(ValueError):
        progression(lines[:-1])
    with pytest.raises(ValueError):
        progression([*lines, lines[-1]])
    swap = GRAMMAR_COUNTS[0] + 2
    lines[1], lines[swap] = lines[swap], lines[1]
    with pytest.raises(ValueError):
        progression(lines)


def test_crosswalk_allows_split_grammar_but_cannot_double_count_a_word_or_target():
    lines = [
        "sheet\trow\tconcept",
        *(f"grammar\t{i}\tpattern-{i}" for i in range(1, GRAMMAR_COUNTS[0] + 1)),
        "grammar\t1\tanother-use",
        *(f"vocabulary\t{i}\tword-{i}" for i in range(1, LEVEL_ONE_WORDS + 1)),
    ]
    links = read_links(lines)
    assert [link.concept for link in links if link.number == 1] == ["pattern-1", "another-use", "word-1"]
    for last in ["grammar\t1\tanother-use", "vocabulary\t1\tanother-word", "word\t1\tx", "vocabulary\tbad\tx", "grammar"]:
        with pytest.raises(ValueError):
            read_links([*lines, last])
    with pytest.raises(ValueError):
        read_links(lines[:-1])


def test_claimed_model_needs_the_right_sense_and_a_subsequent_independent_exercise():
    line = "[[배](concept:boat)를](concept:object) 타요."
    model = PresentationExercise(
        id="intro", type="presentation", presentation_concepts=["concept:object", "concept:boat", "concept:pear"],
        annotated_text=line, explanation="Choose a vehicle."
    )
    other = UtteranceExercise(id="wrong-sense", type="utterance", annotated_text="[[배](concept:pear)를](concept:object) 사요.")
    early = UtteranceExercise(id="early", type="utterance", annotated_text=line)
    models, recalls = exercises([early, model, other])
    assert models == {"concept:boat": "intro", "concept:object": "intro"}
    assert recalls == {"concept:object": "wrong-sense"}
    _, recalls = exercises([model, early])
    assert recalls["concept:boat"] == "early"
    assert not exercises([model.model_copy(update={"explanation": None}), early])[0]


def test_turn_roles_and_answer_choices_are_distinct_in_the_required_path():
    prompt = "[집](concept:home)"
    response = "[학교](concept:school)"
    distractor = "[극장](concept:theatre)"
    doc = TaskDocument.model_validate({
        "task": "trip",
        "outcome": "Choose a destination.",
        "lessons": [
            {"type": "core", "title": "A trip."},
            {
                "type": "reading", "name": "meeting", "title": "Where?", "instructions": "Pick a place.",
                "passage": {"annotated_text": prompt},
                "questions": [{
                    "id": "where", "question": {"text": "Where?"}, "reference_answer": {"annotated_text": prompt},
                    "response_format": "multiple_choice", "question_language": "instruction", "response_language": "target",
                    "choices_language": "target", "choices": [{"annotated_text": prompt}, {"annotated_text": distractor}],
                }],
            },
            {"type": "perform", "scenario": {"turns": [
                {"role": "partner", "annotated_text": prompt}, {"role": "learner", "expect_annotated_text": response},
            ]}},
        ],
    })
    assert list(opportunities(doc)) == [("input", prompt), ("partner", prompt), ("learner", response)]
    assert standard_lesson(doc, "reading") == ("meeting", {"concept:home"})
    with pytest.raises(ValueError):
        standard_lesson(doc, "writing")
    assert distractor in set(supports(doc))
    pack = Evidence("pack", 1, "places", "intro", "say")
    assert teaching_status(pack, {"support": [Use(2, "trip", "극장")]}) == "prerequisite-gap"


def test_later_practice_excludes_repeated_text_passive_exposure_and_the_same_task():
    core = Evidence("core", 2, "home", "model", "say")
    uses = {
        "model": [Use(2, "home", "집에 가요.")],
        "learner": [Use(2, "home", "집에 와요.")],
        "input": [Use(3, "trip", "어디에 가요?")],
        "recall": [Use(3, "trip", "집에 가요.")],
    }
    assert teaching_status(core, uses, require_reuse=True) == "needs-reuse"
    later = Use(4, "school", "학교에 가요.")
    uses["recall"].append(later)
    assert first_use(uses, "recall", 2) == later
    assert teaching_status(core, uses, require_reuse=True) == "core"
    uses["partner"] = [Use(1, "first", "집에 가요?")]
    assert teaching_status(core, uses) == "prerequisite-gap"


def test_grammar_reuse_needs_distinct_later_learner_and_input_texts():
    core = Evidence("core", 1, "home", "model", "say")
    old = Use(1, "home", "집에 가요.")
    heard = Use(2, "trip", "서울에 가요.")
    reply = Use(3, "weekend", "수영장에 가요.")
    uses = {"model": [old], "learner": [Use(2, "trip", old.text)], "recall": [reply], "partner": [heard], "input": [heard]}
    assert teaching_status(core, uses, grammar=True, require_reuse=True) == "needs-learner-turn"
    uses["learner"].append(heard)
    assert teaching_status(core, uses, grammar=True, require_reuse=True) == "needs-distinct-input"
    uses["learner"].append(reply)
    assert practice_pair(uses, 1) == (reply, heard)
    assert teaching_status(core, uses, grammar=True, require_reuse=True) == "core"
    more = Use(3, "weekend", "부산에 가요.")
    uses["input"].append(more)
    assert practice_pair(uses, 1) == (heard, more)
    del uses["input"]
    assert teaching_status(core, uses, grammar=True, require_reuse=True) == "needs-distinct-input"


def test_optional_pack_and_partial_rows_remain_visible():
    pack = Evidence("pack", 1, "fruit", "intro", "say")
    assert teaching_status(pack, {}, require_reuse=True) == "pack"
    assert teaching_status(pack, {}, core_only=True) == "optional-only"
    assert teaching_status(pack, {"input": [Use(3, "lunch", "먹어요.")]}) == "prerequisite-gap"
    assert teaching_status(None, {}) == "missing"
    assert teaching_status(Evidence("core", 1, "shop", "intro", ""), {}) == "partial"
    assert row_status(["core", "partial"]) == "partial"
    assert row_status([]) == "planned"


def test_source_probe_skips_hints_and_later_grades_but_keeps_inflections():
    words = {
        ("vocabulary", 1): Entry("개01", "명사", "동물"),
        ("vocabulary", 2): Entry("개03", "의존명사", "사과 한 개"),
        ("vocabulary", 3): Entry("맑다", "형용사", "물이 맑아요"),
        ("vocabulary", 4): Entry("가방", "명사"),
    }
    assert words["vocabulary", 1].word == words["vocabulary", 2].word
    points = {1: Point(1, "에", "time", "언제 가요? 세 시에 가요."), 2: Point(2, "에", "another", "내일 만나요.")}
    assert probe_texts(points, words) == {
        ("grammar", 1): ["언제 가요?", "세 시에 가요."],
        ("vocabulary", 2): ["사과 한 개"],
        ("vocabulary", 3): ["물이 맑아요"],
    }


def test_wrong_workbook_revision_is_rejected_before_parsing(tmp_path):
    file = tmp_path / "other.xlsx"
    file.write_bytes(b"not the pinned source")
    with pytest.raises(ValueError, match="revision"):
        workbook(file, {})


def test_spelling_checks_compare_full_variants_and_preserve_suffix_boundaries():
    assert matches_form("-(으)ㄹ까요", "-을까요", "")
    assert matches_form("-죠", "-지요(-죠)", "")
    assert matches_form("이 아니다 → 이/가 아니에요", "이 아니다", "")
    assert matches_form("로", "으로", "로, 으로 <방향>")
    assert not matches_form("에", "에서", "에게, 까지 <에>")
    assert not matches_form("-고", "-고 싶다", "-고 있다")


def test_pinned_exam_sources_exclude_answer_material_and_count_shared_input_once(tmp_path, monkeypatch):
    directory = tmp_path / "topik1-83"
    directory.mkdir()
    inputs = {
        "listening": [
            {"question_number": n, "explanation":
             "해설\n[듣기 대본]\n남자 : 내일 몇 시\n여자: 저는 아침에\n갈 거예요. 왜요?\n[정답 해설]\n정답"}
            for n in [1, 2]
        ] + [{"question_number": 3, "explanation": "[듣기 대본]\n여자: ...\n[정답 해설]\n해설"}],
        "reading": [
            {"question_number": 31, "passage": "이미지", "image_url": "image.png"},
            {"question_number": 32, "passage": None},
            {"question_number": 33, "passage": "집에\n 가요.", "choices": ["보기"]},
            {"question_number": 34, "passage": "집에 가요."},
        ],
    }
    hashes = {}
    for section, items in inputs.items():
        data = json.dumps(items, ensure_ascii=False)
        (directory / f"{section}-exam.json").write_text(data + "\n", encoding="utf-8")
        hashes[83, section] = hashlib.sha256(data.encode()).hexdigest()
    monkeypatch.setattr("scripts.audit_topik.EXAM_SHA256", hashes)
    assert exam_texts(tmp_path) == {
        ("83-listening", 1): ["내일 몇 시", "저는 아침에 갈 거예요.", "왜요?"],
        ("83-reading", 33): ["집에 가요."],
    }
    (directory / "reading-exam.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        exam_texts(tmp_path)


def test_grammatical_evidence_requires_a_pattern_and_distinct_hits_outrank_ambiguity():
    analyses = [
        SimpleNamespace(
            matched_lexical_refs=["only", "boat", "pear", "new-role"],
            polysemous_tokens=[SimpleNamespace(candidate_refs=["boat", "pear"])],
            matched_chunks=[SimpleNamespace(concept_ref="welcome")],
            matched_skills=[SimpleNamespace(concept_ref="new-role")],
        ),
        SimpleNamespace(
            matched_lexical_refs=["boat"], polysemous_tokens=[], matched_chunks=[], matched_skills=[],
        ),
    ]
    expected = {"welcome": "hit", "boat": "hit", "pear": "ambiguous", "new-role": "hit"}
    for reports in (analyses, reversed(analyses)):
        assert candidate_states(reports, {"only", "new-role"}) == expected
    assert exam_matches({
        ("83-reading", 40): expected,
        ("grammar", 5): {"topic": "hit"},
        ("model", 4): {"object": "hit"},
        ("vocabulary", 2): {"boat": "hit"},
    }) == {
        "welcome": ["83-reading-40"], "boat": ["83-reading-40"], "pear": ["83-reading-40?"], "new-role": ["83-reading-40"],
    }


def test_profile_groups_follow_teaching_order_and_reset_at_level_boundaries():
    lines = _spine()
    lines.insert(1, "### Ask a question")
    lines.insert(4, "### Make a choice")
    points = progression(lines)
    assert points[GRAMMAR_COUNTS[0]].section == "Ask a question"
    assert points[1].section == "Make a choice"
    assert not points[GRAMMAR_COUNTS[0] + 1].section


def test_outcome_report_shows_modalities_without_equating_dialogues_with_writing(capsys):
    claims = [LevelOutcome(id=key, statement="An observable action.") for key in ("talk", "read")]
    document = TaskDocument.model_validate({
        "task": "exchange", "outcome": "Respond to a greeting.", "level_outcome_refs": ["talk"],
        "lessons": [
            {"type": "core", "title": "A greeting."},
            {"type": "perform", "modalities": ["reading_writing"], "scenario": {"turns": [
                {"role": "partner", "annotated_text": "안녕?"}, {"role": "learner", "expect_annotated_text": "안녕!"},
            ]}},
        ],
    })
    assert outcome_report(claims, [document]) == 1
    mapped, missing = csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t")
    assert mapped["dialogue_modalities"] == "reading_writing" and not mapped["writing"]
    with pytest.raises(ValueError):
        standard_lesson(document, "speaking")
    assert mapped["learner_turns"] == "1" and mapped["reading_questions"] == "0"
    assert missing["outcome"] == "read" and missing["status"] == "missing" and not missing["task"]
    assert None not in missing.values()

    incomplete = document.model_copy(update={"lessons": document.lessons[:1]})
    unknown = document.model_copy(update={"level_outcome_refs": ["other"]})
    unlinked = document.model_copy(update={"level_outcome_refs": []})
    assert outcome_report(claims, [document, incomplete, unknown, unlinked], gaps=True) == 4
    gaps = csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t")
    assert [row["status"] for row in gaps] == ["no-response", "unknown-outcome", "unmapped-task", "missing"]


def test_skill_outcomes_need_a_response_in_the_claimed_modality(capsys):
    keys = ["reading", "writing", "listening", "speaking"]
    claims = [LevelOutcome(id=key, statement=f"Demonstrate {key}.") for key in keys]
    document = TaskDocument.model_validate({
        "task": "plans", "outcome": "Agree a time to meet.", "level_outcome_refs": keys,
        "lessons": [
            {"type": "core", "title": "A meeting."},
            {"type": "reading", "name": "notice", "title": "Time", "instructions": "Read the notice.",
             "passage": {"annotated_text": "세 시에 만나요."},
             "questions": [{
                 "id": "time", "question": {"text": "What time?"}, "reference_answer": {"text": "Three."},
                 "response_format": "short_answer", "question_language": "instruction", "response_language": "instruction",
             }]},
            {"type": "perform", "modalities": ["reading_writing"], "scenario": {"turns": [
                {"role": "partner", "annotated_text": "언제 만나요?"},
                {"role": "learner", "expect_annotated_text": "세 시에 만나요."},
            ]}},
        ],
    })
    assert outcome_report(claims, [document], grade=2) == 6
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t"))
    assert {r["outcome"]: r["status"] for r in rows if r["task"]} == {
        "reading": "mapped", "writing": "wrong-modality", "listening": "wrong-modality", "speaking": "wrong-modality",
    }
    assert {r["outcome"] for r in rows if r["status"] == "missing"} == {"listening", "speaking", "writing"}


def test_outcome_evidence_follows_the_action_even_with_an_arbitrary_id(capsys):
    claims = [
        LevelOutcome(id="notice", statement="Read a correction.", evidence_any=["reading", "read_to_write"]),
        LevelOutcome(id="warning", statement="Follow a notice or alert.", evidence_any=["reading", "listening"]),
    ]
    task = TaskDocument.model_validate({
        "task": "ferry", "outcome": "Tell someone which boat to take.", "level_outcome_refs": ["notice", "warning"],
        "lessons": [
            {"type": "core", "title": "A crossing"},
            {"type": "listening", "name": "alert", "title": "Service update",
             "speakers": [{"id": "a", "name": "Kim", "voice_gender": "male"}],
             "cues": [{"id": "c", "speaker": "a", "text": "배가 늦어요.", "transcribe": False}],
             "comprehension_questions": [{"question": "무엇이 늦어요?", "reference_answer": "배"}]},
            {"type": "writing", "name": "message", "title": "Change of plan", "prompt": "Tell a friend when to leave.",
             "support_blocks": [{"id": "model", "text": "내일 만나요."}]},
        ],
    })
    assert outcome_report(claims, [task], grade=2) == 2
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t"))
    assert [row["status"] for row in rows] == ["wrong-modality", "mapped", "missing"]
    assert rows[1]["transcription_cues"] == "0"
    source = task.lessons[-1].support_blocks[0]
    source.text = "오후 배는 모두 취소됐습니다."
    source.is_source = True
    assert outcome_report(claims, [task], grade=2) == 0
    assert "read_to_write" in task.evidence_channels


def test_text_alternative_can_show_interaction_without_certifying_speaking():
    task = TaskDocument.model_validate({
        "task": "briefing", "outcome": "Brief a colleague.",
        "lessons": [
            {"type": "core", "title": "Report"},
            {"type": "perform", "modalities": ["listening_speaking", "reading_writing"], "scenario": {"turns": [
                {"role": "partner", "annotated_text": "어디예요?"},
                {"role": "learner", "expect_annotated_text": "집이에요."},
            ]}},
        ],
    })
    assert task.evidence_channels == {"interaction"}
    with pytest.raises(ValueError, match="speaking"):
        standard_lesson(task, "speaking")
    task.practice_lesson.modalities = ["listening_speaking"]
    assert task.evidence_channels == {"interaction", "speaking"}
    assert standard_lesson(task, "speaking")[0] == "perform"


def test_particle_inputs_preserve_multiturn_prompts_and_exclude_answer_choices(tmp_path, monkeypatch):
    folder = tmp_path / "91"
    folder.mkdir()
    data = json.dumps({
        "questions": [
            {"section": "listening", "number": 6, "explanation": {
                "pairs": [{"ko": "여보세요."}, {"ko": "언제 와요?"}, {"ko": "지금 가요."}],
                "optionPairs": [{"ko": "학교에 있어요."}],
            }},
            {"section": "listening", "number": 7, "explanation": {"pairs": [{"ko": "바다에 가요."}]}},
            {"section": "listening", "number": 25, "shared": "a"},
            {"section": "listening", "number": 26, "shared": "a"},
            {"section": "reading", "number": 31, "image": "page.png", "passage": "마을에 가요."},
            {"section": "reading", "number": 32, "passage": "집에 (  ).", "explanation": {"pairs": [{"ko": "집에 가요."}]}},
            {"section": "reading", "number": 33, "shared": "b"},
            {"section": "reading", "number": 34, "shared": "b"},
        ],
        "shared": {"a": {"pairs": [{"ko": "가게에서 사요. 쌀도 사요."}]}, "b": {"passage": "봄에 만나요."}},
    }, ensure_ascii=False)
    path = folder / "data.json"
    path.write_text(data + "\n", encoding="utf-8")
    monkeypatch.setattr("scripts.audit_topik.SUPPLEMENT_SHA256", {91: hashlib.sha256(data.encode()).hexdigest()})
    assert extra_exam_texts(tmp_path, 91) == {
        ("91-listening", 6): ["여보세요.", "언제 와요?"],
        ("91-listening", 7): ["바다에 가요."],
        ("91-listening", 25): ["가게에서 사요.", "쌀도 사요."],
        ("91-reading", 32): ["집에 ( )."],
        ("91-reading", 33): ["봄에 만나요."],
    }
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        extra_exam_texts(tmp_path, 91)


def test_particle_positions_are_selected_by_spelling_and_keep_homographs():
    texts = {("91-reading", 50): ["월요일에 집에 가요.", "집으로 형이랑 바로 가요.", "학교에서는 쉬어요."]}
    rows = {"time": 11, "direction": 9, "to": 11, "companion": 8}
    labels = [
        "input\tsentence\tstart\tending\texpected\tnote",
        "91-reading-50\t1\t1\t에\ttime\t-",
        "91-reading-50\t1\t6\t에\tto\t-",
        "91-reading-50\t2\t1\t으로\tdirection\t-",
        "91-reading-50\t2\t5\t이랑\tcompanion\t-",
        "91-reading-50\t2\t9\t로\tother\tadverb",
    ]
    cases = list(particle_cases(texts, labels, rows))
    assert [text[l:r] for _, text, l, r in cases] == ["월요일에", "집에", "집으로", "형이랑", "바로"]
    for invalid in (
        labels[:-1],
        [*labels, labels[1]],
        [*labels[:-1], labels[-1].replace("adverb", "-")],
        [*labels[:-1], labels[-1].replace("other", "time")],
        [*labels[:-1], labels[-1].replace("\t9\t", "\t10\t")],
    ):
        with pytest.raises(ValueError):
            list(particle_cases(texts, invalid, rows))


def test_particle_scores_require_a_single_correct_use_at_the_practice_span():
    graph = SimpleNamespace(concepts={
        "time": SimpleNamespace(practice=["time", "month"]),
        "place": SimpleNamespace(practice=["where"]),
    })
    targets = {"time": "ko-time", "place": "ko-to"}
    report = SimpleNamespace(matched_skills=[
        SimpleNamespace(concept_ref="time", bindings=[
            SimpleNamespace(role="which", start=0, end=2),
            SimpleNamespace(role="month", start=3, end=5),
            SimpleNamespace(role="action", start=9, end=11),
        ]),
        SimpleNamespace(concept_ref="place", bindings=[SimpleNamespace(role="where", start=6, end=8)]),
        SimpleNamespace(concept_ref="unrelated", bindings=[SimpleNamespace(role="other", start=3, end=5)]),
    ])
    time = particle_candidates(graph, report, targets, 3, 5)
    assert time == {"ko-time"}
    assert particle_candidates(graph, report, targets, 6, 8) == {"ko-to"}
    for left, right in [(0, 2), (3, 4), (4, 5), (9, 11)]:
        assert not particle_candidates(graph, report, targets, left, right)
    assert particle_status("ko-time", time) == "exact"
    assert particle_status("ko-to", time) == "wrong-use"
    assert particle_status("ko-time", time | {"ko-to"}) == "ambiguous"
    assert particle_status("ko-time", set()) == "miss"
    assert particle_status("other", time) == "false-positive"
    assert particle_status("other", set()) == "rejected"
    assert particle_status("skip", time) == "unscored"


def test_teaching_evidence_keeps_the_exact_marked_occurrence_inside_a_construction():
    line = "배 아니면 [[배](concept:pear)를](concept:object) 먹어요."
    exercise = PresentationExercise(
        id="intro", type="presentation", presentation_concepts=["concept:object", "concept:pear"],
        annotated_text=line, explanation="Name the fruit.",
    )
    doc = TaskDocument.model_validate({
        "task": "order", "outcome": "Choose a fruit.",
        "lessons": [{"type": "core", "title": "Fruit", "concepts": ["concept:pear", "concept:object"], "exercises": [exercise]}],
    })
    repo = SimpleNamespace(
        load_level_tasks=lambda: SimpleNamespace(tasks=[SimpleNamespace(document=doc)]),
        load_level_vocab_packs=lambda: SimpleNamespace(packs=[]),
    )
    course = SimpleNamespace(level=lambda key: SimpleNamespace(repository=lambda: repo))
    teaching, _ = evidence_index(course)
    assert teaching["concept:pear"].example == "배 아니면 배를 먹어요."
    assert teaching["concept:pear"].span == (6, 7)
    assert teaching["concept:object"].span == (6, 8)


def test_reuse_offsets_follow_the_first_marked_site_in_normalised_text():
    line = "배\n  아니면 [[배](concept:pear)를](concept:object) 먹어요. [배](concept:pear)요."
    examples = dict(marked_uses(2, "choose", line))
    assert examples["concept:pear"] == Use(2, "choose", "배 아니면 배를 먹어요. 배요.", (6, 7))
    assert examples["concept:object"].span == (6, 8)


def test_practice_sites_keep_distinct_occurrences_and_exclude_intervening_words():
    graph = SimpleNamespace(concepts={"after": SimpleNamespace(practice=["verb", "time"])})
    report = SimpleNamespace(
        text="간 후에 한참 논 후에 와요.",
        matched_chunks=[SimpleNamespace(concept_ref="else", start=5, end=7)],
        matched_skills=[SimpleNamespace(concept_ref="after", bindings=[
            SimpleNamespace(role="verb", start=0, end=1),
            SimpleNamespace(role="time", start=2, end=4),
            SimpleNamespace(role="verb", start=8, end=9),
            SimpleNamespace(role="time", start=10, end=12),
            SimpleNamespace(role="predicate", start=13, end=15),
        ])],
    )
    sites = practice_sites(graph, report, "after")
    assert sites == {(0, 4), (8, 12)}
    assert span_status((8, 12), sites) == "exact"
    assert span_status((8, 9), sites) == "overlap"
    assert span_status((4, 8), sites) == "elsewhere"
    assert span_status((13, 15), sites) == "elsewhere"
    assert span_status((8, 12), set()) == "miss"
    report.matched_chunks.append(SimpleNamespace(concept_ref="after", start=1, end=4))
    assert (1, 4) in practice_sites(graph, report, "after")


def test_grammar_examples_keep_missing_input_separate_from_analyzer_misses(capsys):
    examples = {"to": {"learner": [Use(2, "school", "학교에 가요.", (0, 3))]}}
    args = (
        None, 1, {Link("grammar", 11, "ko-to"): "to"}, {11: Point(1, "에", "Destination", "집에 가요.")},
        {"to": Evidence("core", 1, "home", "intro", "say", "집에 가요.", (0, 2))}, examples,
    )
    assert grammar_examples(*args, analyzer=None, kiwi=None, gaps=False) == 1
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines(), delimiter="\t"))
    assert [(r["role"], r["surface"], r["pattern"]) for r in rows] == [
        ("model", "집에", "annotated"), ("learner", "학교에", "annotated"), ("input", "", "missing-example"),
    ]
    examples["to"]["input"] = [Use(3, "park", "공원에 가요.", (0, 3))]
    assert grammar_examples(*args, analyzer=None, kiwi=None, gaps=True) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_morphological_crosscheck_needs_exact_boundaries_and_a_lexical_reading():
    segments = [
        Morpheme("물", "NNG", 0, 1), Morpheme("을", "JKO", 1, 2),
        Morpheme("마시", "VV", 3, 5), Morpheme("어요", "EF", 4, 6),
    ]
    assert check_headword(segments, (0, 1), "물", "noun") == ("single", "물/NNG")
    assert check_headword(segments, (3, 5), "마시다", "verb") == ("single", "마시/VV 어요/EF")
    assert check_headword(segments, (0, 2), "물을", "noun")[0] == "review"
    assert check_headword(segments, (3, 6), "마시다", "verb")[0] == "review"
    assert check_headword(segments, (3, 5), "물", "noun")[0] == "review"
    assert check_headword([Morpheme("마시", "NNG", 3, 5)], (3, 5), "마시다", "verb")[0] == "review"
    assert check_headword([Morpheme("그날", "NNG", 0, 2)], (1, 2), "날", "noun")[0] == "review"
    derived = [Morpheme("한가", "XR", 0, 2), Morpheme("하", "XSA", 2, 3), Morpheme("어요", "EF", 2, 4)]
    assert check_headword(derived, (0, 3), "한가하다", "adjective")[0] == "joined"
    assert check_headword(derived[1:], (0, 3), "하다", "verb")[0] == "review"


def test_word_forms_inspect_each_occurrence_even_when_the_first_span_is_correct():
    marked = "[[고친](concept:fix) 글](concept:phrase)을 [고](concept:fix)쳤어요."
    words = {"concept:fix": SimpleNamespace(text="고치다", pos="verb")}
    tokens = [
        Morpheme("고치", "VV", 0, 2), Morpheme("ᆫ", "ETM", 1, 2),
        Morpheme("글", "NNG", 3, 4), Morpheme("을", "JKO", 4, 5),
        Morpheme("고치", "VV", 6, 8), Morpheme("었", "EP", 7, 8), Morpheme("어요", "EF", 8, 10),
    ]
    rows = list(word_form_rows(marked, words, tokens))
    assert [(r.start, r.surface, r.status) for r in rows] == [(1, "고친", "single"), (7, "고", "short")]
    # A larger, unrelated noun guessed by a tokenizer is not proof of clipping.
    other = [Morpheme("고친", "NNG", 0, 2)]
    [disagreement] = word_form_rows("[고](concept:fix)친", words, other)
    assert disagreement.status == "review"


def test_dictionary_links_preserve_related_forms_and_secondary_senses_without_filling_primary_gaps():
    lines = [
        "sheet\trow\tconcept\tdictionary\tform\tentry\tsenses\talignment\tnote",
        "grammar\t2\t-\tstdict\t와\t39\t1,2\trelated\tOnly the particle.",
        "vocabulary\t3\tfruit\tkrdict\t배\t21\t1\tsense\t-",
        "variant\t3\tboat\tkrdict\t배\t22\t1\tsense\t-",
        "vocabulary\t4\tpause\tkrdict\t음\t25\t-\tentry\tHesitation.",
    ]
    gram, fruit, pause = Link("grammar", 2, "-"), Link("vocabulary", 3, "fruit"), Link("vocabulary", 4, "pause")
    required = {gram, fruit, pause}
    anchors = dictionary_links(lines, required)
    assert anchors[gram].citation == "stdict/39.1,2"
    assert anchors[Link("variant", 3, "boat")].entry != anchors[fruit].entry
    assert not anchors[pause].senses and anchors[pause].citation == "krdict/25"
    for malformed in [
        [*lines, lines[1]], [*lines[:2], *lines[3:]], [*lines[:3], lines[3].replace("boat", "fruit"), lines[4]],
        [*lines, lines[3].replace("boat", "another").replace("\t3\t", "\t5\t")],
        [lines[0], lines[1].replace("Only the particle.", "-"), *lines[2:]],
        [*lines[:4], lines[4].replace("\t-\tentry", "\t1\tentry")],
    ]:
        with pytest.raises(ValueError):
            dictionary_links(malformed, required)


def test_form_check_includes_dictionary_backed_senses_without_counting_hangul_as_a_word():
    primary = Link("vocabulary", 4, "point")
    variant = Link("variant", 4, "score")
    support = Link("support", 0, "record")
    grammar = Link("grammar", 1, "subject")
    anchors = {
        primary: Anchor("krdict", "점", "10", ("1",), "sense"),
        variant: Anchor("krdict", "점", "10", ("2",), "sense"),
        support: Anchor("krdict", "기록", "20", ("1",), "sense"),
        grammar: Anchor("krdict", "이", "30", ("1",), "sense"),
    }
    links = [*anchors, Link("support", 0, "read-mina")]
    assert morphology_targets(links, anchors) == {primary, variant, support}
    assert morphology_targets([primary], anchors) == {primary}


def test_unnumbered_support_words_cannot_claim_or_replace_workbook_entries():
    heading = "sheet\trow\tconcept\tdictionary\tform\tentry\tsenses\talignment\tnote"
    primary = "vocabulary\t4\tpoint\tkrdict\t점\t62380\t1\tsense\t-"
    variant = "variant\t4\tscore\tkrdict\t점\t62381\t2\tsense\t-"
    support = "support\t0\trecord\tkrdict\t기록\t32499\t1\tsense\t-"
    base = [heading, primary, variant]
    required = {Link("vocabulary", 4, "point")}
    anchors = dictionary_links([*base, support], required)
    assert anchors[Link("support", 0, "record")].citation == "krdict/32499.1"
    for malformed in (
        [heading, support], [*base, support, support],
        [*base, support.replace("\t0\t", "\t4\t")],
        [*base, support.replace("record", "point")],
        [*base, support.replace("record", "score")],
        [*base, support.replace("1\tsense\t-", "-\tentry\tRelated entry")],
    ):
        with pytest.raises(ValueError):
            dictionary_links(malformed, required)


def test_pinned_dictionary_lookup_keeps_examples_specific_to_the_word_and_the_numbered_sense(tmp_path, monkeypatch):
    def entry(code, word, sense):
        return (
            f'<LexicalEntry val="{code}"><feat att="partOfSpeech" val="명사"/>'
            f'<Lemma><feat att="writtenForm" val="{word}"/></Lemma><Sense val="{sense}">'
            '<Equivalent>extra & translation</Equivalent>'
            '<SenseExample><feat att="example" val="배를 타다."/></SenseExample></Sense></LexicalEntry>'
        )

    source = {
        "krdict/a.xml": f'<dict>{entry(2, "배", 3)}{entry(3, "타다", 1)}</dict>',
        "stdict/b.xml": "<dict><item><target_code>4</target_code><word_info><word>와01</word>"
                        "<sense_info/><sense_info/></word_info></item></dict>",
    }
    for path, data in source.items():
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_text(data, encoding="utf-8")
    digests = {k: hashlib.sha256(data.encode()).hexdigest() for k, data in source.items()}
    monkeypatch.setattr("scripts.audit_topik.DICTIONARY_SHA256", digests)
    boat = Anchor("krdict", "배", "2", ("3",), "sense")
    particle = Anchor("stdict", "와", "4", ("2",), "sense")
    record = Entry("배01", "명사", "배를 타다")
    hits = verify_dictionary(tmp_path, [boat, particle], {("vocabulary", 5): record})
    assert hits == {5: {("2", "3")}}
    assert cue_status(record, boat, [], hits[5]) == "model"
    assert cue_status(record, boat, [], {("2", "1")}) == "other-sense"
    assert cue_status(record, boat, [], {("1", "3")}) == "other-entry"
    assert cue_status(record, boat, [], hits[5] | {("1", "3")}) == "ambiguous"
    assert cue_status(record, Anchor("krdict", "배", "1", ("1",), "sense"), [boat], hits[5]) == "variant"
    assert cue_status(record, boat, [], set()) == "no-example"
    for anchor in (Anchor("krdict", "배", "2", ("1",), "sense"), Anchor("stdict", "와", "5", ("2",), "sense")):
        with pytest.raises(ValueError):
            verify_dictionary(tmp_path, [anchor], {})
    (tmp_path / "krdict/a.xml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="revision"):
        verify_dictionary(tmp_path, [boat], {})


def test_standards_trace_spoken_evidence_and_reject_wrong_grade_skill_and_outcome():
    header = "grade\tskill\titem\tcriterion\tgrammar_row\toutcome\ttask\tcheck\tfollow_up"
    row = "1\tspeaking\t1\tDescribe.\t1\ttalk\tvisit\tSay where.\t-"
    planned = "5\tlistening\t3\tUnderstand.\t225\t-\t-\tPick the destination.\t-"
    task = TaskDocument.model_validate({
        "task": "topik.1.ko-kr.visit", "outcome": "Respond.", "level_outcome_refs": ["talk"],
        "lessons": [
            {"type": "core", "title": "Visit"},
            {"type": "perform", "modalities": ["listening_speaking"], "scenario": {"turns": [
                {"role": "partner", "annotated_text": "[학교](concept:school)?"},
                {"role": "learner", "expect_annotated_text": "[집에](concept:location)."},
            ]}},
        ],
    })

    def trace(*rows, ref="concept:location"):
        return standard_rows([header, *rows], progression(_spine()), {1: {ref}}, {1: {"talk"}}, {1: [task]})

    sample = trace(row, planned)
    first, later = next(sample), next(sample)
    assert first[4:6] == (4, 13) and first[9:12] == ("practice", "talk", "1") and first[13] == "perform"
    assert later[4:6] == (3, 12) and later[9:12] == ("planned", "", "")
    with pytest.raises(ValueError, match="Missing standard"):
        next(sample)
    with pytest.raises(ValueError, match="repeated"):
        list(trace(row, row))
    with pytest.raises(ValueError, match="example"):
        next(trace(row, ref="concept:school"))
    for invalid in [
        row.replace("speaking", "reading"), row.replace("talk", "read"), row.replace("visit", "unknown"),
        row.replace("\t1\ttalk", "\t46\ttalk"), planned.replace("225\t-", "225\ttalk"),
    ]:
        with pytest.raises(ValueError):
            next(trace(invalid))


def test_curriculum_verification_pins_the_notice_and_preserves_page_and_grade_order(tmp_path, monkeypatch):
    source = tmp_path / "notice.pdf"
    source.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="edition"):
        verify_curriculum(source)
    monkeypatch.setattr("scripts.audit_topik.CURRICULUM_SHA256", hashlib.sha256(b"fixture").hexdigest())
    pages = [[f"{item}.{page}번이다." for item in range(1, 6)] * 3 for page in range(8)]
    digest = hashlib.sha256("\n".join(item for page in pages for item in page).encode()).hexdigest()
    monkeypatch.setattr("scripts.audit_topik.STATEMENTS_SHA256", digest)
    extraction = SimpleNamespace(returncode=0)
    monkeypatch.setattr("scripts.audit_topik.subprocess.run", lambda *a, **kw: extraction)
    extraction.stdout = "\f".join("쓰기\n성취기준\n4급\n" + " \n".join(items) for items in pages) + "\f"
    verify_curriculum(source)
    extraction.stdout = extraction.stdout.replace("0번", "8번")
    with pytest.raises(ValueError, match="120"):
        verify_curriculum(source)
    extraction.stdout = extraction.stdout.replace("1.", "2.", 1)
    with pytest.raises(ValueError, match="five"):
        verify_curriculum(source)


@pytest.mark.parametrize(("grade", "first_grammar", "last_grammar", "first_word", "last_word"), [
    (2, 46, 90, 736, 1835),
    (3, 91, 157, 1836, 3490),
    (4, 158, 224, 3491, 5690),
])
def test_crosswalk_checks_the_workbooks_global_numbers(grade, first_grammar, last_grammar, first_word, last_word):
    lines = [
        "sheet\trow\tconcept",
        *(f"grammar\t{i}\tpattern-{i}" for i in range(first_grammar, last_grammar + 1)),
        *(f"vocabulary\t{i}\tword-{i}" for i in range(first_word, last_word + 1)),
        f"grammar\t{last_grammar}\tsecond-use",
    ]
    assert read_links(lines, grade)[-1] == Link("grammar", last_grammar, "second-use")
    for index, replacement in [(1, "grammar\t1\tfirst"), (-2, "vocabulary\t1\told")]:
        wrong = lines.copy()
        wrong[index] = replacement
        with pytest.raises(ValueError, match="rows"):
            read_links(wrong, grade)


def test_word_taught_before_its_numbered_grade_keeps_the_same_dictionary_sense():
    early = Link("support", 0, "written-record")
    numbered = Link("vocabulary", 3763, "written-record")
    other = Link("variant", 3763, "best-time")
    anchors = {
        numbered: Anchor("krdict", "기록", "32499", ("1",), "sense"),
        other: Anchor("krdict", "기록", "32499", ("2",), "sense"),
    }
    local = support_anchors([early, Link("support", 0, "unlinked")], anchors)
    assert local == {early: anchors[numbered]}
    assert morphology_targets([early], anchors | local) == {early}
    assert support_anchors([numbered], anchors) == {}


def test_previously_taught_words_keep_the_original_grade_and_pack_requirement():
    word = Link("vocabulary", 802, "breakdown")
    pack = Evidence("pack", 60, "repair-shop", "see", "say", grade=1)
    earlier = Evidence("core", 60, "repair-shop", "see", "say", grade=1)
    assert review_teaching(word, 2, pack, {}, require_reuse=True) == "earlier-pack"
    assert review_teaching(word, 2, pack, {}, core_only=True) == "optional-only"
    assert review_teaching(word, 2, earlier, {}, require_reuse=True) == "needs-reuse"
    uses = {"recall": [Use(61, "service", "고장이 났어요.")]}
    assert review_teaching(word, 2, earlier, uses, require_reuse=True) == "earlier-core"
    assert review_teaching(Link("grammar", 46, "respect"), 2, earlier, uses) == "wrong-grade"
    assert review_teaching(word, 2, earlier, uses, affix=True) == "wrong-grade"
    assert review_teaching(word, 2, Evidence("core", 3, "later", "intro", "say", grade=3), uses) == "wrong-grade"


def test_vocabulary_sheet_affixes_need_later_production_and_input_and_an_exact_analyzer_tag():
    link = Link("vocabulary", 1008, "passive")
    owner = Evidence("core", 3, "class", "see", "say", grade=2)
    uses = {"learner": [Use(4, "trip", "출발이 연기됐어요.")]}
    assert review_teaching(link, 2, owner, uses, require_reuse=True, affix=True) == "needs-distinct-input"
    uses["input"] = [Use(5, "meeting", "회의가 취소되었습니다.")]
    assert review_teaching(link, 2, owner, uses, require_reuse=True, affix=True) == "core"
    form = [Morpheme("취소", "NNG", 0, 2), Morpheme("되", "XSV", 2, 3), Morpheme("었", "EP", 2, 3)]
    assert check_affix(form, (0, 3), "-되다")[0] == "affix"
    assert check_affix(form, (0, 2), "-되다")[0] == "review"
    assert check_affix(form, (2, 3), "-되다")[0] == "review"
    assert check_affix([Morpheme("수영장", "NNG", 0, 3)], (0, 3), "-장")[0] == "review"
    assert check_affix([Morpheme("장", "NNB", 2, 3)], (0, 3), "-장")[0] == "review"
    assert check_affix([Morpheme("장", "XSN", 2, 3)], (0, 3), "-장")[0] == "affix"
    assert check_affix([Morpheme("제", "XPN", 0, 1)], (0, 3), "제-")[0] == "affix"
    assert check_affix([Morpheme("제", "NP", 0, 1)], (0, 3), "제-")[0] == "review"


def test_affix_and_related_dictionary_links_require_different_target_types_without_the_workbook():
    affix = Link("vocabulary", 3164, "ordinal")
    prefix = Anchor("krdict", "제-", "1", ("1",), "sense")
    check_vocabulary_target(affix, "skill", "제-", prefix, None)
    with pytest.raises(ValueError, match="type"):
        check_vocabulary_target(affix, "lexical", "제-", prefix, None)
    with pytest.raises(ValueError, match="category"):
        check_vocabulary_target(affix, "skill", "제-", prefix, Entry("제-", "명사"))
    word = Link("vocabulary", 2688, "twentieth")
    related = Anchor("krdict", "-째", "2", ("1",), "related", "Uses an ordinal suffix.")
    check_vocabulary_target(word, "lexical", "스무째", related, None)
    with pytest.raises(ValueError, match="type"):
        check_vocabulary_target(word, "skill", "-째", related, None)


def test_tagged_prerequisites_check_grade_then_position_and_exclude_optional_packs(monkeypatch):
    first = Evidence("core", 100, "initial", "see", "say")
    pack = Evidence("pack", 2, "animals", "see", "say", grade=2)
    later = Evidence("core", 2, "new", "see", "say", grade=3)
    events = {"support": [Use(1, "prompt", "책이 있어요.")]}
    data = {
        1: ({"book": first}, {}),
        2: ({"cat": pack}, {}),
        3: ({"table": later}, {"book": events}),
        4: ({}, {"table": events}),
    }
    monkeypatch.setattr("scripts.audit_topik.evidence_index", lambda course, grade: data[grade])
    owners, uses = course_evidence(SimpleNamespace())
    assert owners["book"] is first
    assert uses[3]["book"] == events
    assert uses[4]["table"] == events
    data[3][1]["cat"] = events
    with pytest.raises(ValueError, match="optional target"):
        course_evidence(SimpleNamespace())
    del data[3][1]["cat"]
    data[3][1]["table"] = events
    with pytest.raises(ValueError, match="before new"):
        course_evidence(SimpleNamespace())
    data[2][1]["table"] = events
    with pytest.raises(ValueError, match="before it has a teaching owner"):
        course_evidence(SimpleNamespace())
    data[2][0]["book"] = first
    with pytest.raises(ValueError, match="Multiple teaching owners"):
        course_evidence(SimpleNamespace())


def test_probe_routes_single_word_affix_examples_and_longer_words_to_the_correct_grade():
    points = {46: Point(2, "께", "recipient", "선생님께 드려요."), 98: Point(3, "아", "call", "수진아, 와.")}
    words = {
        ("vocabulary", 1008): Entry("-되다", "접사", "취소되다"),
        ("vocabulary", 2551): Entry("사전", "명사", "백과사전"),
        ("vocabulary", 2611): Entry("세기", "의존명사", "21세기"),
    }
    assert probe_texts(points, words, grade=2) == {
        ("grammar", 46): ["선생님께 드려요."], ("vocabulary", 1008): ["취소되다"],
    }
    assert probe_texts(points, words, grade=3) == {
        ("grammar", 98): ["수진아, 와."], ("vocabulary", 2611): ["21세기"],
    }


def test_topik_ii_probes_use_written_stimuli_without_answers_and_exclude_image_dependent_items(tmp_path, monkeypatch):
    folder = tmp_path / "topik2-102"
    folder.mkdir()
    data = json.dumps([
        {"question_number": 51, "passage": "먼저 (  ).", "explanation": "모범 답안", "prompt": "지시"},
        {"question_number": 53, "passage": "표를 보세요.", "image_url": "chart.png"},
        {"question_number": 54, "passage": "시작입니다. 어떤가요?", "correct_answer": "답"},
    ])
    (folder / "writing-exam.json").write_text(data, encoding="utf-8")
    monkeypatch.setattr("scripts.audit_topik.EXAM_II_SHA256", {(102, "writing"): hashlib.sha256(data.encode()).hexdigest()})
    assert exam_texts(tmp_path, topik_ii=True) == {
        ("102-writing", 51): ["먼저 ( )."], ("102-writing", 54): ["시작입니다.", "어떤가요?"],
    }
