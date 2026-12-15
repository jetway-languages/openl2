"""Check English course transfer with saved spaCy analyses and verified introductions."""

import json
from pathlib import Path

import pytest

from openl2.courses.analysis_store import AnalysisStore, TextLocation
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.course_progress import course_progress
from openl2.courses.exercise_preview import build_exercise_preview_context, recall_opportunities
from openl2.courses.learning_units import project_literal_range
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.task_files import PresentationExercise, load_level_tasks
from openl2.courses.task_material_text import concept_decomposition_parts
from openl2.courses.text_context import text_context, text_context_session
from openl2.courses.workspace import CourseWorkspace


def english_course(level):
    workspace = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses/cefr/en" / level)
    session = text_context_session(workspace, level)
    progress = course_progress(workspace, through_level=level)
    prepared = next(item.available_target_refs for item in progress.levels if item.level == level)
    return session, set(prepared)


@pytest.fixture(scope="module")
def course():
    return english_course("a1")


@pytest.fixture(scope="module")
def a2():
    return english_course("a2")


@pytest.fixture(scope="module")
def analyses():
    data = json.loads((Path(__file__).parent / "fixtures/english_a1_stanza.json").read_text())
    return {text: LinguisticAnalysis(text=text, tokens=tokens, analyzer=data["analyzer"],
                                     provenance=data["provenance"])
            for text, tokens in data["sentences"].items()}


def readings(course, facts, *, withhold=None):
    session, prepared = course
    if withhold:
        prepared = prepared - {session.graph.resolve_ref(withhold)}
    report = propose_annotations(session.context.target_inventory, facts.text, analysis=facts,
                                 prepared=prepared, level=session.graph.level)
    assert not report.search_truncated
    return [c for c in report.candidates if not c.issues]


@pytest.mark.parametrize("task, exercise, intended, unrelated", [
    ("locate-route-landmarks", "A41S-U-LEFT", "at-a-place", ("at-time", "at-telephone-number")),
    ("give-and-ask-for-everyday-advice", "A39-U-HOUR", "for-duration", ("for-recipient", "for-occasion")),
    ("prepare-for-a-short-trip", "ROUTINE-POOL-P", "in-spatial-location", ("in-payment-form", "in-time-period")),
    ("return-an-item-that-does-not-work", "A2-P01", "could-i-verb", ("could-past-ability",)),
    ("give-and-ask-for-everyday-advice", "A39-P-Q", "should-subject-verb", ("should-verb",)),
    ("talk-about-your-background", "A29-P-COULD", "could-past-ability", ("could-i-verb",)),
])
def test_an_english_construction_only_credits_its_intended_reading(a2, task, exercise, intended, unrelated):
    session, prepared = a2
    workspace = CourseWorkspace.from_level(session.context.level_dir)
    location = TextLocation(level="a2", task_id=f"cefr.a2.en.{task}", lesson_type="core", exercise_id=exercise)
    item = text_context(workspace, location, _session=session)
    report = validate_annotation(
        session.context.target_inventory, item.content["annotated_text"], level="a2",
        analysis=item.linguistic_analysis.analysis, prepared=prepared,
    )
    assert not report.issues
    assert session.graph.resolve_ref(intended) in report.concept_refs
    assert not {session.graph.resolve_ref(k) for k in unrelated}.intersection(report.concept_refs)


def test_echo_evidence_belongs_to_the_question_being_repeated(course, analyses):
    session, prepared = course
    echo = session.graph.resolve_ref("echo-confirmation-question")
    water = LinguisticAnalysis(text="Water?", tokens=[
        {"text": "Water", "start": 0, "end": 5, "pos": "NOUN", "lemma": "water",
         "dependency": "root", "head_start": 0},
        {"text": "?", "start": 5, "end": 6, "pos": "PUNCT", "dependency": "punct", "head_start": 0},
    ])
    annotated_echo = validate_annotation(
        session.context.target_inventory,
        "[[Water](concept:water)?](concept:echo-confirmation-question)",
        analysis=water,
        prepared=prepared,
        level=session.graph.level,
    )
    assert not annotated_echo.issues and echo in annotated_echo.concept_refs
    assert readings(course, water, withhold="echo-confirmation-question")
    # A customer answering a room offer has not echoed the noun "room".
    offer = readings(course, analyses["Would you like a room?"])
    assert offer and all(echo not in candidate.concept_refs for candidate in offer)


@pytest.mark.parametrize("text", [
    "Is Anna cooking?",
    "Is Anna working?",
    "Are the teachers working?",
    "Are you Thomas?",
    "Is the meeting on Monday?",
    "No, at two.",
])
def test_stanza_ud_readings_close_without_manual_spacy_repairs(course, analyses, text):
    valid = readings(course, analyses[text])
    assert valid
    if "working" in text or "cooking" in text:
        assert not readings(course, analyses[text], withhold="affirmative-present-progressive")


@pytest.mark.parametrize("text", ["Eight thirty.", "At eight thirty.", "At eight oh five."])
def test_clock_time_requires_its_taught_construction(course, analyses, text):
    valid = readings(course, analyses[text])
    ref = course[0].graph.resolve_ref("clock-hour-minute")
    assert valid and all(ref in {m.concept_ref for m in c.dependency_matches} for c in valid)
    assert not readings(course, analyses[text], withhold="clock-hour-minute")


def test_clock_boundaries_and_whole_hours(course, analyses):
    assert readings(course, analyses["At eight."], withhold="clock-hour-minute")
    assert not readings(course, analyses["At eight thirty."], withhold="thirty")


@pytest.mark.parametrize("pattern, component, phrase, expected", [
    ("i-verb", "subject-pronouns-i", "I speak", "I"),
    ("like-verb-ing", "like-enjoyment", "like reading", "like"),
    ("it-is-hour-o-clock", "o-clock", "It is two o'clock", "o'clock"),
    ("feel-state-adjective", "feel", "feel tired", "feel"),
    ("remind-person-to-verb", "remind", "remind me to call", "remind"),
    ("permission-to-action", "permission", "permission to use", "permission"),
    ("ask-person-to-verb", "ask", "ask him to call", "ask"),
])
def test_english_patterns_preserve_the_practiced_component(a2, pattern, component, phrase, expected):
    session, _ = a2
    ref = session.graph.resolve_ref(pattern)
    parts = concept_decomposition_parts(session.context.target_inventory, ref)
    child = next(part for part in parts if part.ref == session.graph.resolve_ref(component))
    template = session.graph.definition(ref).text
    span = project_literal_range(template, phrase, child.start, child.end, language="en")
    assert span is not None
    assert phrase[slice(*span)] == expected


@pytest.mark.parametrize("text", [
    "Would you like a room?", "What time would you like?", "And what time would you like?",
])
def test_preference_question_binds_the_object_on_either_side(course, analyses, text):
    facts = analyses[text]
    valid = readings(course, facts)
    assert valid
    ref = course[0].graph.resolve_ref("offer-preference-question")
    for candidate in valid:
        matches = [m for m in candidate.dependency_matches if m.concept_ref == ref]
        assert matches
        objects = [b.text.lower() for b in matches[0].bindings if b.role in {"item", "requested"}]
        assert objects == ["room" if text.startswith("Would") else "time"]
    assert not readings(course, facts, withhold="offer-preference-question")


def test_offer_requires_one_object_attached_to_like(course, analyses):
    assert not readings(course, analyses["Would you like?"])
    wrong_head = analyses["Would you like a room?"].model_copy(deep=True)
    room = next(t for t in wrong_head.tokens if t.text == "room")
    room.head_start = wrong_head.tokens[0].start
    assert not readings(course, wrong_head)


def test_stranded_recipient_needs_both_the_question_and_the_for_relation(course, analyses):
    facts = analyses["How many people is it for?"]
    valid = readings(course, facts)
    assert valid
    credited = {m.concept_ref for c in valid for m in c.dependency_matches}
    concept = "stranded-for-recipient"
    assert course[0].graph.resolve_ref(concept) in credited
    assert not readings(course, facts, withhold=concept)
    assert readings(course, analyses["How many people?"], withhold=concept)


@pytest.mark.parametrize(("text", "agreement"), [
    ("A cat is sitting there.", "present-be-singular-nominal"),
    ("The big cat is sitting there.", "present-be-singular-nominal"),
    ("My teacher's sitting here.", "present-be-singular-nominal-contracted"),
    ("The teachers are working here.", "plural-subject-are"),
    ("The teacher and the doctor are working.", "plural-subject-are"),
])
def test_progressive_with_nominal_subject_requires_agreement(course, analyses, text, agreement):
    facts = analyses[text]
    required = {course[0].graph.resolve_ref(key) for key in (agreement, "affirmative-present-progressive")}
    valid = readings(course, facts)
    assert valid and all(required <= {m.concept_ref for m in c.dependency_matches} for c in valid)
    for concept in (agreement, "affirmative-present-progressive"):
        assert not readings(course, facts, withhold=concept)


@pytest.mark.parametrize("text", [
    "A cat are sitting there.", "The teachers is working.", "The teacher and the doctor is working.",
])
def test_progressive_rejects_number_mismatch(course, analyses, text):
    assert not readings(course, analyses[text])


def test_routines_dialogue_transfers_only_after_a2_introductions(course, a2, analyses):
    session, prepared = a2
    for text, target, pack_only in [
        ("Twice a week.", "twice a time period", False),
        ("Do you go to the gym, too?", "gym", False),
        ("No, I do yoga at home.", "yoga", True),
    ]:
        facts = analyses[text]
        assert not readings(course, facts)
        ref = session.graph.resolve_ref(target)
        available_with_target = (prepared | {ref}) if pack_only else prepared
        for available, should_close in [(available_with_target, True), (prepared - {ref}, False)]:
            result = propose_annotations(session.context.target_inventory, text, analysis=facts,
                                         level="a2", prepared=available)
            assert not result.search_truncated
            valid = [c for c in result.candidates if not c.issues]
            assert bool(valid) == should_close
            if should_close:
                assert any(ref in c.concept_refs for c in valid)


def test_work_keeps_verb_and_noun_readings_distinct(course, analyses):
    graph = course[0].graph
    verb, noun = map(graph.resolve_ref, ("work-verb", "work-activity"))
    assert graph.definition(verb).pos == "verb"
    assert graph.definition(noun).pos == "noun"
    for text, intended in [("People are working here.", verb), ("I am at work.", noun)]:
        valid = readings(course, analyses[text])
        assert valid and all(intended in c.concept_refs for c in valid)
    plural = graph.resolve_ref("noun-s")
    assert all(plural not in c.concept_refs for c in readings(course, analyses["People are working here."]))


@pytest.mark.parametrize(("text", "form"), [
    ("The teachers don't cook.", "dont-present-negation"),
    ("The teachers do not cook.", "do-not-verb"),
    ("He doesn't like cats.", "doesnt-present-negation"),
    ("He does not like cats.", "does-not-present-negation"),
])
def test_negative_agreement_requires_the_taught_form(a2, analyses, text, form):
    assert readings(a2, analyses[text])
    assert not readings(a2, analyses[text], withhold=form)


@pytest.mark.parametrize("text", ["She don't cook.", "They doesn't cook.", "The teacher does not cooks."])
def test_negative_subject_and_base_form_are_checked(a2, analyses, text):
    facts = analyses[text].model_copy(deep=True)
    if text == "The teacher does not cooks.":
        cooks = next(t for t in facts.tokens if t.text == "cooks")
        cooks.morphology = {"VerbForm": "Fin", "Tense": "Pres", "Number": "Sing", "Person": "3"}
    assert not readings(a2, facts)


@pytest.mark.parametrize(("exercise", "expression", "sense", "other", "question"), [
    ("A2-P01", "do you mean <detail>", "mean-intend", "mean-signify",
     "do-non-third-person-singular-subject-verb"),
    ("A2-U03", "what does <word> mean", "mean-signify", "mean-intend",
     "does-third-person-singular-subject-verb"),
])
def test_clarification_reading_credits_sense_and_do_support(a2, analyses, exercise, expression, sense, other, question):
    session, prepared = a2
    workspace = CourseWorkspace.from_level(session.context.level_dir)
    address = TextLocation(level="a2", task_id="cefr.a2.en.check-and-clarify-a-detail",
                           lesson_type="core", exercise_id=exercise)
    material = text_context(workspace, address, _session=session)
    stanza_facts = material.linguistic_analysis.analysis or analyses[material.text]
    expected = {session.graph.resolve_ref(key) for key in (expression, sense)}
    if exercise == "A2-P01":
        expected.add(session.graph.resolve_ref(question))
    excluded = session.graph.resolve_ref(other)
    annotated = material.content["annotated_text"]

    result = validate_annotation(
        session.context.target_inventory, annotated, analysis=stanza_facts, prepared=prepared, level="a2"
    )
    assert not result.issues
    assert expected.issubset(result.concept_refs) and excluded not in result.concept_refs
    without_expr = validate_annotation(
        session.context.target_inventory,
        annotated,
        analysis=stanza_facts,
        prepared=prepared - {session.graph.resolve_ref(expression)},
        level="a2",
    )
    assert without_expr.issues
    if exercise == "A2-U03":
        without_receipt = validate_annotation(
            session.context.target_inventory,
            annotated,
            analysis=stanza_facts,
            prepared=prepared - {session.graph.resolve_ref("receipt")},
            level="a2",
        )
        assert without_receipt.issues


def test_age_and_clock_share_compound_numbers_with_different_ranges(course, analyses):
    age = analyses["Anna is sixty-five years old."]
    assert readings(course, age)
    assert not readings(course, age, withhold="sixty")


def test_missing_tense_cannot_make_waits_a_regular_past(course, analyses):
    facts = analyses["Anna waits."]
    assert facts.tokens[1].pos == "VERB"
    assert readings(course, facts)
    assert not readings(course, facts, withhold="present-simple-singular-noun-s")

    mistagged = facts.model_copy(deep=True)
    mistagged.tokens[1].pos = "NOUN"
    mistagged.tokens[1].tag = "NNS"
    mistagged.tokens[1].morphology = {"Number": "Plur"}
    assert not readings(course, mistagged)


def test_past_infinitive_complement_uses_its_governing_verb(a2, analyses):
    learned = analyses["I learned to drive."]
    assert readings(a2, learned)
    assert not readings(a2, learned, withhold="learn-to-verb")
    assert not readings(a2, learned, withhold="past-i")
    car = readings(a2, analyses["I started the car."])
    infinitive = a2[0].graph.resolve_ref("start-to-verb")
    assert car and all(infinitive not in candidate.concept_refs for candidate in car)


def test_preview_projects_only_the_spoken_pronoun_from_a_shared_frame(course):
    session, _ = course
    pronouns = [f"subject-pronouns-{name}" for name in ("he", "she", "it")]
    exercise = PresentationExercise(
        type="presentation", id="P", presentation_concepts=pronouns,
        annotated_text="[She is](concept:present-be-third-person) here.", explanation="Identify the speaker.",
    )
    context = build_exercise_preview_context(
        [{"ref": ref} for ref in pronouns], [exercise], inventory=session.context.target_inventory,
    )
    option, = recall_opportunities(exercise, context)
    assert option.ref == session.graph.resolve_ref("subject-pronouns-she")
    assert (option.source, option.prompt, option.answer) == ("component", "_____ is here.", "She")


def test_declared_adverb_order_can_overlap_a_present_perfect_annotation(a2):
    session, _ = a2
    exercise = PresentationExercise(
        type="presentation", id="P", presentation_concepts=["frequency-after-auxiliary"],
        annotated_text="[I have just finished](concept:present-perfect-have) the salad.",
        explanation="Just comes after have.",
    )
    ctx = build_exercise_preview_context(
        [{"ref": "frequency-after-auxiliary"}, {"ref": "present-perfect-have"}], [exercise],
        inventory=session.context.target_inventory,
        analysis_store=AnalysisStore(Path(__file__).resolve().parents[1] / "courses/cefr/en"),
    )
    option, = recall_opportunities(exercise, ctx)
    assert option.ref == session.graph.resolve_ref("frequency-after-auxiliary")
    assert (option.source, option.answer) == ("analysis", "have just finished")


def test_plural_price_question_keeps_how_much_intact(course):
    session, _ = course
    pattern = "question-phrase-are-you-or-plural-subject"
    exercise = PresentationExercise(
        type="presentation", id="P", presentation_concepts=[pattern, "how-much"],
        annotated_text=f"[[How much](concept:how-much) are those red bags](concept:{pattern})?",
        explanation="Ask the price of several items.",
    )
    context = build_exercise_preview_context(
        [{"ref": pattern}, {"ref": "how-much"}], [exercise],
        inventory=session.context.target_inventory,
        analysis_store=AnalysisStore(Path(__file__).resolve().parents[1] / "courses/cefr/en"),
    )
    assert {o.ref: (o.prompt, o.answer) for o in recall_opportunities(exercise, context)} == {
        session.graph.resolve_ref(pattern): ("How much _____ those red bags?", "are"),
        session.graph.resolve_ref("how-much"): ("_____ are those red bags?", "How much"),
    }


@pytest.mark.parametrize("name", ["preparing-for-friends", "changed-evening-plan"])
def test_audio_only_dialogue_introduces_who_speaks_first(name):
    """The comprehension questions use names that neither voice says aloud."""
    level = Path(__file__).resolve().parents[1] / "courses/cefr/en/a2"
    lesson, = (
        lesson for task in load_level_tasks(level, required=True).tasks
        for lesson in task.document.lessons if lesson.type == "listening" and lesson.name == name
    )
    speakers = {speaker.id: speaker.name for speaker in lesson.speakers}
    intro = lesson.introduction or ""
    assert all(person in intro for person in speakers.values())
    assert f"{speakers[lesson.cues[0].speaker]} parle en premier" in intro
