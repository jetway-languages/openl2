from __future__ import annotations

import pytest

from openl2.courses.exercise_preview import (
    build_exercise_preview_context,
    preview_exercise,
    preview_task_walkthrough,
    preview_vocab_pack_walkthrough,
)
from openl2.courses.exercise_review import review_exercise, review_integrative_lesson
from openl2.courses.task_files import (
    ListeningTaskLesson,
    PerformTaskLesson,
    PresentationExercise,
    ReadingTaskLesson,
    RolePlayTaskLesson,
    TaskDocument,
    UtteranceExercise,
    VideoTaskLesson,
)
from openl2.courses.vocab_packs import VocabPackDocument


def test_presentation_preserves_prose_without_instruction_boilerplate() -> None:
    exercise = PresentationExercise(
        type="presentation", id="P1", presentation_concepts=["for-duration"],
        text="I have lived here for two years.",
        explanation="`For` indique une durée. Vous habitez toujours ici.",
    )
    review = review_exercise(exercise)
    assert [f.label for f in review.fields] == ["Example", "Explanation"]
    assert review.fields[1].text == exercise.explanation
    assert all(f.label != "Instruction" for f in review.fields)
    markdown = review.markdown("A2-P01")
    assert markdown.startswith("### Presentation · A2-P01")
    assert "**Example:** I have lived here for two years." in markdown
    assert "**Explanation:** `For` indique une durée" in markdown
    assert "Say it" not in markdown
    assert "Instruction:" not in markdown




def test_role_play_keeps_goals_opening_and_private_directions_separate() -> None:
    lesson = RolePlayTaskLesson.model_validate({
        "type": "role_play", "introduction": "Use familiar language.",
        "role_play": {
            "title": "Meet a neighbor", "setting": "You meet outside.",
            "character_name": "Alex", "character_role": "neighbor",
            "opening_question": "Are you new here?", "goals": ["Introduce yourself.", "Ask a question."],
            "partner_instructions": "Your apartment number is 42; reveal it only if asked.",
            "example_scenario": {
                "id": "ex", "title": "Meet a neighbor",
                "turns": [
                    {"role": "interlocutor", "text": "Are you new here?"},
                    {"role": "learner", "expect": "Yes, I am Sam. What is your name?",
                     "achieved_goals": ["Introduce yourself.", "Ask a question."]},
                ],
            },
        },
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert [f.text for f in review.fields if f.label == "Goal"] == lesson.role_play.goals
    assert all("42" not in f.text for f in review.fields if f.audience == "learner")
    assert review.fields[-1].audience == "reviewer"
    assert "Private partner instructions — reviewer only" in review.markdown()


def test_perform_keeps_introduction_and_each_learner_move() -> None:
    lesson = PerformTaskLesson.model_validate({
        "type": "perform", "introduction": "Introduce yourself.",
        "scenario": {"setting": "You meet a classmate.", "turns": [
            {"role": "classmate", "text": "Hello."},
            {"role": "learner", "expect": "Hi."},
            {"role": "classmate", "text": "What is your name?"},
            {"role": "learner", "expect": "I'm Sam."},
        ]},
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert review.fields[0].text == lesson.introduction
    assert "**Instruction:**" not in review.markdown()
    assert [f.text for f in review.fields if f.audience == "reviewer"] == ["Hi.", "I'm Sam."]
    assert [f.source_path for f in review.fields if f.audience == "reviewer"] == ["scenario.turns.1.expect", "scenario.turns.3.expect"]


def test_plain_source_cannot_inject_review_markdown() -> None:
    review = review_exercise(UtteranceExercise(type="utterance", text="<script>bad()</script>\n# Heading\n**Instruction:** cheat"))
    output = review.markdown()
    assert "<script>" not in output
    assert "\n# Heading" not in output
    assert "**Instruction:** cheat" not in output
    assert review.fields[0].text.startswith("<script>")  # Display adapters escape; source is preserved.


@pytest.mark.parametrize("language", ["target", "instruction"])
def test_reading_review_exposes_authored_choices_and_response_mode(language: str) -> None:
    lesson = ReadingTaskLesson.model_validate({
        "type": "reading", "name": "notice", "title": "Read a notice",
        "instructions": "Read and answer.", "passage": {"text": "Press the blue button."},
        "questions": [{
            "id": "button", "question_language": "instruction",
            "question": {"text": "Which button?"},
            "response_format": "multiple_choice", "response_language": language,
            "choices_language": language,
            "choices": [{"text": "Green"}, {"annotated_text": "[Blue](concept:blue)"} if language == "target" else {"text": "Blue"}],
            "reference_answer": {"text": "Blue"},
        }, {
            "id": "action", "question_language": "instruction", "response_language": "instruction",
            "question": {"text": "What action is requested?"},
            "reference_answer": {"text": "Press the button."},
        }],
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    choices = [f for f in review.fields if f.source_path.startswith("questions.0.choices.")]
    assert [(f.label, f.text, f.audience) for f in choices] == [
        (f"Choice 1 ({language})", "Green", "learner"),
        (f"Choice 2 ({language})", "Blue", "learner"),
    ]
    modes = [f for f in review.fields if f.label == "Response format"]
    assert [f.text for f in modes] == ["Multiple choice", "Short answer"]
    assert all(f.audience == "reviewer" for f in modes)
    assert not any(f.source_path.startswith("questions.1.choices.") for f in review.fields)
    answers = [f for f in review.fields if f.source_path.endswith("reference_answer.text")]
    assert all(f.audience == "reviewer" for f in answers)
    markdown = review.markdown()
    assert f"**Choice 2 ({language}):** Blue" in markdown
    assert "**Response format — reviewer only:** Multiple choice" in markdown
    assert f"**Response language — reviewer only:** {language}" in markdown


@pytest.mark.parametrize("kind", ["listening", "video"])
def test_media_review_exposes_choice_languages_and_keeps_answer_private(kind: str) -> None:
    common = {
        "type": kind, "name": "message", "title": "A message",
        "comprehension_questions": [{
            "question": "When?", "question_language": "instruction",
            "response_format": "multiple_choice", "response_language": "instruction",
            "choices_language": "instruction", "choices": ["Monday", "Tuesday"],
            "reference_answer": "Tuesday",
        }],
    }
    if kind == "video":
        lesson = VideoTaskLesson.model_validate({**common, "url": "https://www.youtube.com/watch?v=abcdefghijk"})
    else:
        lesson = ListeningTaskLesson.model_validate({**common,
            "speakers": [{"id": "sam", "name": "Sam", "voice_gender": "male"}],
            "cues": [{"id": "one", "speaker": "sam", "text": "Come on Tuesday."}],
        })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert [(f.label, f.text) for f in review.fields if ".choices." in f.source_path] == [
        ("Choice 1 (instruction)", "Monday"), ("Choice 2 (instruction)", "Tuesday"),
    ]
    assert "**Question (instruction):** When?" in review.markdown()
    assert "**Response format — reviewer only:** Multiple choice" in review.markdown()
    assert review.fields[-1].audience == "reviewer"
    assert review.fields[-1].text == "Tuesday"


def test_utterance_realization_preview_shows_cloze_and_generated_hint_inputs() -> None:
    intro = PresentationExercise(
        type="presentation",
        id="P1",
        presentation_concepts=["concept:ticket"],
        annotated_text="I have two [tickets](concept:ticket).",
        explanation="Use `ticket` for a travel or entry pass.",
    )
    utterance = UtteranceExercise(
        type="utterance",
        id="U1",
        annotated_text="[I](concept:i) need a [ticket](concept:ticket) to London.",
    )
    full_span = UtteranceExercise(
        type="utterance",
        id="U2",
        annotated_text="[Excuse me](concept:excuse-me)!",
    )
    targets = [
        {"ref": "concept:ticket", "kind": "lexical", "text": "ticket", "sense": "a printed or digital travel pass"},
        {"ref": "concept:excuse-me", "kind": "communicative_expression", "text": "Excuse me", "sense": "polite attention-getter"},
    ]
    ctx = build_exercise_preview_context(targets, [intro, utterance, full_span])

    u1_md = preview_exercise(utterance, context=ctx).markdown("U1")
    assert "**Annotated spans — reviewer only:**" in u1_md
    assert "`I need a _____ to London.`" in u1_md
    assert "blanked target: `ticket`" in u1_md
    assert "**Generated hint inputs — reviewer only:** Downstream generated L1 hint inputs:" in u1_md
    assert "Concept `ticket`" in u1_md
    assert "a printed or digital travel pass" in u1_md
    assert "presentation P1:" in u1_md
    assert "generated sentence L1 translation" in u1_md

    # Punctuation-only remainder ("!") must still be classified as full-utterance production, not "_____!"
    u2_md = preview_exercise(full_span, context=ctx).markdown("U2")
    assert "Full-utterance production" in u2_md
    assert "_____!" not in u2_md
    assert "presentation explanation (none in this lesson)" in u2_md


def test_task_and_pack_walkthroughs_report_surface_coverage_and_perform_cues() -> None:
    doc = TaskDocument.model_validate({
        "task": "buy-a-ticket",
        "outcome": "Buy a single train ticket.",
        "lessons": [
            {
                "type": "core",
                "title": "Buying a ticket",
                "concepts": [{"ref": "concept:ticket"}, {"ref": "concept:platform"}],
                "exercises": [
                    {
                        "type": "presentation",
                        "id": "P1",
                        "presentation_concepts": ["concept:ticket"],
                        "annotated_text": "One [ticket](concept:ticket), please.",
                        "explanation": "Use `ticket` when buying travel.",
                    },
                    {
                        "type": "utterance",
                        "id": "U1",
                        "annotated_text": "Here is your [ticket](concept:ticket).",
                    },
                    {
                        "type": "presentation",
                        "id": "P2",
                        "presentation_concepts": ["concept:platform"],
                        "annotated_text": "[Platform](concept:platform) four is over there.",
                        "explanation": "Use `platform` for the boarding area.",
                    },
                ],
            },
            {
                "type": "perform",
                "scenario": {
                    "setting": "At the station counter.",
                    "turns": [
                        {"role": "clerk", "annotated_text": "Can I help you?"},
                        {"role": "learner", "expect_annotated_text": "One [ticket](concept:ticket), please."},
                    ],
                },
            },
        ],
    })
    targets = [
        {"ref": "concept:ticket", "kind": "lexical", "text": "ticket", "sense": "a travel pass"},
        {"ref": "concept:platform", "kind": "lexical", "text": "platform", "sense": "station boarding area"},
    ]
    walkthrough = preview_task_walkthrough(doc, targets)
    assert "Downstream realization note:" in walkthrough
    assert "- `ticket`: 1 intro · 1 practice utterance · 1 integrative use" in walkthrough
    assert "- `platform`: 1 intro · 0 practice utterances · 0 integrative uses — ⚠️ 0 integrative uses; 0 distinct practice utterances — intro repeats verbatim downstream" in walkthrough
    assert "Learner turn \\(cued by generated L1 'Try to say' translation\\) — reviewer only" in walkthrough or "Learner turn (cued by generated L1 'Try to say' translation) — reviewer only" in walkthrough
    assert "**Learner turn spans — reviewer only:**" in walkthrough

    pack = VocabPackDocument.model_validate({
        "pack": "station-signs",
        "title": "Station signs",
        "topic": "Extra rail station signs",
        "category": "topical",
        "priority": "normal",
        "after_task": "buy-a-ticket",
        "concepts": [{"ref": "concept:exit"}],
        "exercises": [
            {
                "type": "presentation",
                "id": "VP1",
                "presentation_concepts": ["concept:exit"],
                "annotated_text": "The [exit](concept:exit) is on the left.",
                "explanation": "Use `exit` for the way out.",
            }
        ],
    })
    pack_md = preview_vocab_pack_walkthrough(pack, [{"ref": "concept:exit", "kind": "lexical", "text": "exit", "sense": "way out"}])
    assert "- `exit`: 1 intro · 0 practice utterances — ⚠️ 0 distinct practice utterances — intro repeats verbatim downstream" in pack_md
