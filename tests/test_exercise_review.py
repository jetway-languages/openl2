from __future__ import annotations

from types import SimpleNamespace

import pytest

from openl2.courses.analysis_store import AnalysisStore, CorrectionRecord, TextLocation
from openl2.courses.exercise_preview import (
    REVIEW_BOUNDARY,
    ExercisePreviewContext,
    build_exercise_preview_context,
    preview_exercise,
    preview_task_walkthrough,
    preview_vocab_pack_walkthrough,
    recall_opportunities,
    resolve_practice_segments_for_ref,
    snap_segments_to_word_boundaries,
)
from openl2.courses.exercise_review import review_exercise, review_integrative_lesson
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.libraries import validate_skill_examples
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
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
        "modalities": ["listening_speaking", "reading_writing"],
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
    assert "Listening and speaking or Reading and writing" in review.markdown()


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
    assert [f.text for f in review.fields if f.audience == "learner"] == [
        lesson.introduction, lesson.scenario.setting, "Hello.", "What is your name?",
    ]
    assert "**Instruction:**" not in review.markdown()
    assert [f.text for f in review.fields if f.audience == "reviewer"] == ["Hi.", "I'm Sam."]
    assert [f.source_path for f in review.fields if f.audience == "reviewer"] == ["scenario.turns.1.expect", "scenario.turns.3.expect"]


def test_written_perform_makes_the_medium_visible_to_the_reviewer() -> None:
    lesson = PerformTaskLesson.model_validate({
        "type": "perform", "modalities": ["reading_writing"],
        "scenario": {"turns": [
            {"role": "friend", "text": "Write soon."},
            {"role": "learner", "expect": "Best wishes, Jo."},
        ]},
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert "Allowed modes — reviewer only:** Reading and writing" in review.markdown()
    assert [f.text for f in review.fields if f.audience == "learner"] == ["Write soon."]


def test_perform_role_name_does_not_imply_a_written_source() -> None:
    lesson = PerformTaskLesson.model_validate({
        "type": "perform",
        "scenario": {"turns": [
            {"role": "designer", "text": "What color?"},
            {"role": "learner", "expect": "Blue."},
        ]},
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert review.fields[0].label == "Partner (designer)"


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
        explanation="Use `ticket` for a travel or entry pass. " + "Example " * 8 + "`I bought a ticket for the early train.`",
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
    assert "**Possible hint inputs — reviewer only:**" in u1_md
    assert "Concept `ticket`" in u1_md
    assert "a printed or digital travel pass" in u1_md
    assert "presentation P1:" in u1_md
    assert 'Example..."' in u1_md
    assert u1_md.count("`") % 2 == 0
    assert "I bought" not in u1_md
    assert "optional sentence translation" in u1_md

    # Punctuation-only remainder ("!") must still be classified as full-utterance production, not "_____!"
    u2_md = preview_exercise(full_span, context=ctx).markdown("U2")
    assert "Full-utterance production" in u2_md
    assert "_____!" not in u2_md
    assert "presentation explanation (none in this lesson)" in u2_md


def test_task_and_pack_walkthroughs_report_surface_coverage_and_scripted_replies() -> None:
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
    assert REVIEW_BOUNDARY in walkthrough
    assert "- `ticket`: 1 intro · 1 practice (1 transfer) · input: 0 · learner prod: 1" in walkthrough
    assert "- `platform`: 1 intro · 0 authored practice utterances · input: 0 · learner prod: 0 — ⚠️ 0 integrative uses" in walkthrough
    assert "intro repeats verbatim" not in walkthrough
    assert walkthrough.partition("At the station counter.")[2].count("One ticket, please.") == 1
    assert "**Expected target reply — reviewer only:** One ticket, please." in walkthrough
    assert "**Learner turn spans — reviewer only:**" in walkthrough

    doc.lessons[1].scenario.turns[1].expect_annotated_text = "Which [platform](concept:platform)?"
    with_production = preview_task_walkthrough(doc, targets)
    assert "0 authored practice utterances · input: 0 · learner prod: 1" in with_production
    assert "presentation-only" not in with_production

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
    assert "- `exit`: 1 intro · 0 authored practice utterances" in pack_md
    assert "intro repeats verbatim" not in pack_md


def test_word_boundary_cloze_snapping_and_role_play_illustrative_labels() -> None:
    doc = TaskDocument.model_validate({
        "task": "correct-a-price",
        "outcome": "Correct a quoted price.",
        "lessons": [
            {
                "type": "core",
                "title": "Numbers",
                "concepts": [{"ref": "concept:vierzig"}, {"ref": "concept:bitte-weiter"}],
                "exercises": [
                    {
                        "type": "presentation",
                        "id": "P1",
                        "presentation_concepts": ["concept:vierzig"],
                        "annotated_text": "Das kostet [vierzig](concept:vierzig) Euro.",
                        "explanation": "Use `vierzig` for forty.",
                    },
                    {
                        "type": "utterance",
                        "id": "U1",
                        "annotated_text": "Das kostet sechsund[vierzig](concept:vierzig) Euro.",
                    },
                    {
                        "type": "utterance",
                        "id": "U2",
                        "annotated_text": "Das kostet [vierzig](concept:vierzig) Euro.",
                    },
                ],
            },
            {
                "type": "role_play",
                "role_play": {
                    "title": "Confirm a price",
                    "setting": "At the counter.",
                    "character_name": "Clerk",
                    "character_role": "shop clerk",
                    "opening_question": "Bitte weiter.",
                    "annotated_text": "[Bitte weiter](concept:bitte-weiter).",
                    "goals": ["Correct the price to 46 euros.", "Confirm the final total politely."],
                    "example_scenario": {
                        "id": "ex",
                        "title": "Confirm a price",
                        "turns": [
                            {"role": "interlocutor", "annotated_text": "[Bitte weiter](concept:bitte-weiter)."},
                            {"role": "learner", "expect_annotated_text": "Das kostet sechsund[vierzig](concept:vierzig) Euro.", "achieved_goals": ["Correct the price to 46 euros.", "Confirm the final total politely."]},
                        ],
                    },
                },
            },
        ],
    })
    targets = [
        {"ref": "concept:vierzig", "kind": "lexical", "text": "vierzig", "sense": "forty"},
        {"ref": "concept:bitte-weiter", "kind": "communicative_expression", "text": "Bitte weiter", "sense": "go ahead"},
    ]
    md = preview_task_walkthrough(doc, targets)
    # Word-boundary snapping: never emits sub-word 'sechsund_____'
    assert "sechsund_____" not in md
    assert "**Inferred span — reviewer only:** `Das kostet _____ Euro.`" in md
    assert "`Das kostet _____ Euro.` (blanked target: `sechsundvierzig`)" in md
    # Role Play separates open production and illustrative example turns from scripted Expected answer
    assert "Expected answer" not in md
    assert "**Example dialogue note — reviewer only:**" in md
    assert "**Illustrative learner turn — reviewer only:** Das kostet sechsundvierzig Euro." in md
    assert "role play: open (1 in illustrative example)" in md
    opening = next(line for line in md.splitlines() if line.startswith("- `Bitte weiter`:"))
    assert "input: 1" in opening


def test_fallback_clozes_keep_support_names_visible_and_allow_shared_vocabulary() -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "places", "language": "en", "stable_ids": True,
        "concept_sets": [
            {"name": "Cast", "kind": "lexical", "support_only": True, "concepts": [
                {"id": "guest", "text": "Mary", "sense": "a guest", "pos": "noun"},
                "concept:cafe",
            ]},
            {"name": "Places", "kind": "lexical", "concepts": [
                {"id": "cafe", "text": "cafe", "sense": "a coffee shop", "pos": "noun"},
            ]},
        ],
    }).compile()
    use = UtteranceExercise(type="utterance", id="where", annotated_text="[Mary](concept:guest) is at the [cafe](concept:cafe).")
    ctx = build_exercise_preview_context([], [use], inventory=inventory)
    md = preview_exercise(use, context=ctx).markdown("where")
    assert "Mary is at the _____." in md
    assert "_____ is at the cafe." not in md
    assert "blanked target: `Mary`" not in md


def test_discontinuous_answer_preserves_the_intervening_object() -> None:
    exercise = UtteranceExercise.model_validate({
        "type": "utterance", "annotated_text": "Please turn the light off.",
        "concept_occurrences": [{"concept_ref": "concept:turn-off", "segments": [
            {"start": 7, "end": 11, "text": "turn"}, {"start": 22, "end": 25, "text": "off"},
        ]}],
    })
    option, = recall_opportunities(exercise, None)
    assert (option.prompt, option.answer, option.source) == ("Please _____ the light _____.", "turn / off", "occurrence")


def test_review_distinguishes_independent_answers_from_shared_masks_and_leaks() -> None:
    targets = [{"ref": "concept:box"}, {"ref": "concept:plural"}]
    shared = UtteranceExercise(type="utterance", annotated_text="Two [[boxes](concept:box)](concept:plural).")
    clean = UtteranceExercise(type="utterance", annotated_text="I need a [box](concept:box).")
    leak = UtteranceExercise(type="utterance", annotated_text="One [box](concept:box) or a box each?")
    ctx = build_exercise_preview_context(targets, [shared, clean, leak])
    assert "Shared blank — reviewer only" in preview_exercise(shared, context=ctx).markdown()
    assert "Shared blank" not in preview_exercise(clean, context=ctx).markdown()
    assert "answer also visible" in preview_exercise(leak, context=ctx).markdown()
    assert "answer also visible" not in preview_exercise(clean, context=ctx).markdown()


def test_walkthrough_distinguishes_whole_response_cues_and_missing_recall() -> None:
    doc = TaskDocument.model_validate({
        "task": "choose", "outcome": "Choose a drink.",
        "lessons": [
            {"type": "core", "title": "Choose", "concepts": ["yes", "tea", "coffee", "water"], "exercises": [
                {"type": "presentation", "id": "P1", "presentation_concepts": ["concept:yes"],
                 "annotated_text": "[Yes](concept:yes).", "explanation": "Agree."},
                {"type": "presentation", "id": "P2", "presentation_concepts": ["concept:water"],
                 "annotated_text": "Some [tea](concept:tea).", "explanation": "Ask for water."},
                {"type": "utterance", "id": "U1", "annotated_text": "[Tea](concept:tea), please."},
                {"type": "utterance", "id": "U2", "annotated_text": "[Coffee](concept:coffee), please."},
            ]},
            {"type": "perform", "scenario": {"turns": [
                {"role": "server", "text": "What would you like to drink?"},
                {"role": "learner", "expect_annotated_text": "[Water](concept:water), please."},
            ]}},
        ],
    })
    targets = [{"ref": "concept:" + word, "text": word} for word in ("yes", "tea", "coffee", "water")]
    md = preview_task_walkthrough(doc, targets)
    assert "Reuse presentation `P1` · whole response" in md
    blind, _, key = md.partition("**Targets (")
    assert "_____," in blind and "Coffee" not in blind and "Tea" not in blind
    assert "Same prompt also takes" in key
    assert "Missing target span in presentation P2" in md
    assert md.count("No independent cloze found") == 1
    assert "learner prod: 1" in md


@pytest.mark.parametrize("reply,echo", [("Two tickets.", True), ("Yes, please.", False)])
def test_dialogue_echo_is_a_review_question_only(reply: str, echo: bool) -> None:
    lesson = PerformTaskLesson.model_validate({
        "type": "perform", "scenario": {"turns": [
            {"role": "partner", "text": "Two tickets?"}, {"role": "learner", "expect": reply},
        ]},
    })
    review = review_integrative_lesson(lesson)
    assert review is not None
    assert any(f.label == "Repeated reply" and f.audience == "reviewer" for f in review.fields) == echo
    assert [f.text for f in review.fields if f.audience == "learner"] == ["Two tickets?"]


def test_mixed_presentation_separates_projected_grammar_from_authored_recall() -> None:
    doc = TaskDocument.model_validate({
        "task": "names", "outcome": "Ask for a name.",
        "lessons": [{"type": "core", "title": "Names", "concepts": ["ask", "verb"], "exercises": [
            {"type": "presentation", "id": "P1", "presentation_concepts": ["concept:ask", "concept:verb"],
             "annotated_text": "[Comment [tu t'appelles](concept:verb)](concept:ask) ?",
             "explanation": "Ask a classmate their name."},
        ]}],
    })
    targets = [
        {"ref": "concept:ask", "text": "comment <forme>", "skill": {"type": "syntax"}},
        {"ref": "concept:verb", "text": "tu t'appelles", "skill": {"type": "morphology"}},
    ]
    exercises = doc.lessons[0].exercises
    ctx = build_exercise_preview_context(targets, exercises)
    fields = preview_exercise(exercises[0], context=ctx).fields
    authored = next(f for f in fields if f.label == "Authored span")
    projected = next(f for f in fields if f.label == "Projected blank")
    assert authored.source == "authored" and "Comment _____ ?" in authored.text
    assert projected.source == "projected" and projected.audience == "reviewer"
    assert "comment <forme>" in projected.text and "hides every word" in projected.text
    md = preview_task_walkthrough(doc, targets)
    blind, _, key = md.partition("**Targets (")
    assert "Comment _____ ?" in blind and blind.count("_____") == 1
    assert "Projected blank · `Comment tu t'appelles ?`" in key
    assert "This projection hides every word" in key.partition("## Core")[0]
    assert "Full-utterance production" not in md and "whole response" not in md
    assert "No independent cloze" not in md


def test_projected_clause_link_does_not_create_a_shared_blank() -> None:
    targets = [
        {"ref": "concept:relative", "text": "relative pronoun", "skill": {"type": "clause_linking"}},
        {"ref": "concept:dem", "text": "dem"},
    ]
    shared = UtteranceExercise(type="utterance", annotated_text="Der Mann, [[dem](concept:dem)](concept:relative) ich helfe.")
    ctx = build_exercise_preview_context(targets, [shared])
    md = preview_exercise(shared, context=ctx).markdown()
    assert "Projected blank" in md and "Authored span" in md
    assert "Shared blank" not in md
    assert md.count("blanked `dem`") == 1


def test_projected_practice_mask_is_visible_before_the_answer_key() -> None:
    doc = TaskDocument.model_validate({
        "task": "link", "outcome": "Introduce a reason.",
        "lessons": [{"type": "core", "title": "A reason", "concepts": ["link"], "exercises": [
            {"type": "presentation", "id": "p", "presentation_concepts": ["link"],
             "annotated_text": "I stayed [because](concept:link) it rained.", "explanation": "Give a reason."},
            {"type": "utterance", "id": "u1", "annotated_text": "[Because I was tired](concept:link)."},
            {"type": "utterance", "id": "u2", "annotated_text": "She left [because](concept:link) it was late."},
        ]}],
    })
    target = {"ref": "concept:link", "text": "because", "skill": {"type": "clause_linking"}}
    blind, _, key = preview_task_walkthrough(doc, [target]).partition("**Targets (")
    assert "She left _____ it was late." in blind and "because" not in blind
    assert "Practice `u2` · Projected blank · `She left _____ it was late.` → `because`" in key
    assert "Which words would you hide" not in key


def test_projection_with_a_visible_answer_is_flagged_and_kept_out_of_blind_review() -> None:
    doc = TaskDocument.model_validate({
        "task": "reason", "outcome": "Give a reason.",
        "lessons": [{"type": "core", "title": "Reasons", "concepts": ["link"], "exercises": [
            {"type": "utterance", "id": "u", "annotated_text": "I came [because](concept:link) you did, because we agreed."},
        ]}],
    })
    target = {"ref": "concept:link", "text": "because", "skill": {"type": "clause_linking"}}
    blind, _, key = preview_task_walkthrough(doc, [target]).partition("**Targets (")
    assert "_____" not in blind
    assert "This projection leaves the answer visible" in key.partition("## Core")[0]


@pytest.mark.parametrize(
    ("text", "token", "answer", "prompt"),
    [
        ("明天[考](concept:target)汉语。", (2, 4), "考", "明天_____汉语。"),
        ("これ[は](concept:target)本です。", (0, 3), "は", "これ_____本です。"),
        ("She [work](concept:target)s.", (4, 9), "works", "She _____."),
    ],
)
def test_recall_respects_explicit_unspaced_words_inside_analysis_tokens(text, token, answer, prompt) -> None:
    exercise = UtteranceExercise(type="utterance", annotated_text=text)
    analysis = SimpleNamespace(tokens=[SimpleNamespace(start=token[0], end=token[1])])
    store = SimpleNamespace(resolve=lambda *_: SimpleNamespace(analysis=analysis))
    ctx = build_exercise_preview_context([{"ref": "concept:target"}], [exercise], analysis_store=store)
    option, = recall_opportunities(exercise, ctx)
    assert (option.answer, option.prompt) == (answer, prompt)
    assert option.blank_source == ("inferred" if answer == "works" else "authored")


def test_lexical_feature_in_a_determined_noun_citation_selects_the_practice_role() -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": "pt-br", "stable_ids": True, "concept_sets": [
            {"kind": "lexical", "name": "Nomes", "concepts": [
                {"id": "empresa", "text": "a empresa", "pos": "noun", "sense": "organização",
                 "features": {"agent": "organization"}},
                {"id": "internet", "text": "a internet", "pos": "noun", "sense": "rede mundial"},
            ]},
            {"kind": "skill", "name": "Agente", "skill": {"type": "function_words"}, "concepts": [
                {"id": "pela", "text": "pela <organização>", "sense": "quem fez a ação",
                 "pattern": "n -[case]-> p; p < n", "p": "pela", "n": "<NOUN, agent=organization>",
                 "practice": ["p"], "examples": {"matches": ["pela empresa"], "near_misses": ["pela internet"]}},
            ]},
        ],
    }).compile()

    def parse(text: str) -> LinguisticAnalysis:
        return LinguisticAnalysis(text=text, tokens=[
            AnalysisToken(text="pela", start=0, end=4, pos="ADP", dependency="case", head_start=5),
            AnalysisToken(text=text[5:], start=5, end=len(text), pos="NOUN", dependency="root", head_start=5),
        ])

    assert not validate_skill_examples(inventory, language="pt-br", analyze_fn=parse)
    store = SimpleNamespace(resolve=lambda _, text, loc: SimpleNamespace(analysis=parse(text)))
    ctx = build_exercise_preview_context([{"ref": "concept:pela"}], [], inventory=inventory, analysis_store=store)
    exercise = UtteranceExercise(type="utterance", annotated_text="pela [empresa](concept:empresa)")
    option, = recall_opportunities(exercise, ctx)
    assert (option.prompt, option.answer) == ("_____ empresa", "pela")
    for text in ("pela empresa", "pela [internet](concept:internet)", "pela [empresa](concept:internet)"):
        assert not recall_opportunities(UtteranceExercise(type="utterance", annotated_text=text), ctx)


def test_unspaced_word_and_its_suffix_have_distinct_recall_prompts() -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": "zh-cn", "concept_sets": [
            {"kind": "skill", "skill": {"type": "morphology"}, "name": "Suffixes", "concepts": [
                {"id": "suffix", "text": "子", "sense": "轻声名词后缀"},
            ]},
            {"kind": "lexical", "name": "Homes", "concepts": [
                {"id": "home", "text": "房子", "sense": "住宅", "decomposition": "房[子](concept:suffix)"},
            ]},
        ],
    }).compile()
    exercise = UtteranceExercise(type="utterance", annotated_text="我喜欢这座[房子](concept:home)。")
    analysis = SimpleNamespace(tokens=[SimpleNamespace(start=5, end=7)])
    store = SimpleNamespace(resolve=lambda *_: SimpleNamespace(analysis=analysis))
    targets = [{"ref": "concept:home"}, {"ref": "concept:suffix"}]
    ctx = build_exercise_preview_context(targets, [exercise], inventory=inventory, analysis_store=store)
    prompts = {(x.prompt, x.answer, x.source) for x in recall_opportunities(exercise, ctx)}
    assert prompts == {("我喜欢这座_____。", "房子", "annotation"), ("我喜欢这座房_____。", "子", "component")}


def test_repeat_in_unspaced_script_requires_a_separate_realization() -> None:
    repeated = UtteranceExercise(type="utterance", annotated_text="我[叫](concept:name)王明。你[叫](concept:name)李月。")
    embedded = UtteranceExercise(type="utterance", annotated_text="[はじめまして](concept:greet)。私[は](concept:topic)学生です。")
    assert all(option.visible_answer for option in recall_opportunities(repeated, None))
    assert not any(option.visible_answer for option in recall_opportunities(embedded, None))
    assert not any(option.written_cue for option in recall_opportunities(embedded, None))


@pytest.mark.parametrize("projected", [False, True])
def test_han_inside_a_word_is_a_possible_written_cue(projected) -> None:
    doc = TaskDocument.model_validate({
        "task": "charge", "outcome": "Explain why a device stopped working.",
        "lessons": [{"type": "core", "title": "Battery", "concepts": ["power"], "exercises": [
            {"type": "utterance", "id": "u1", "annotated_text": "电脑没有[电](concept:power)了。"},
        ]}],
    })
    target = {"ref": "concept:power", "text": "电"}
    if projected:
        target["skill"] = {"type": "syntax"}
    blind, _, key = preview_task_walkthrough(doc, [target]).partition("**Targets (")
    assert "电脑没有_____" not in blind
    assert "same characters" in key.partition("## Core")[0]
    assert "same characters" in key.partition("## Core")[2]
    assert "Practice `u1`" in key
    assert "answer also visible" not in key


def test_prefer_a_fresh_prompt_to_a_kanji_cue_with_a_different_reading() -> None:
    doc = TaskDocument.model_validate({
        "task": "read", "outcome": "Say what you read.",
        "lessons": [{"type": "core", "title": "Books", "concepts": ["book"], "exercises": [
            {"type": "utterance", "id": "u1", "annotated_text": "日本語の[本](concept:book)を読みます。"},
            {"type": "utterance", "id": "u2", "annotated_text": "この[本](concept:book)を読みます。"},
        ]}],
    })
    target = {"ref": "concept:book", "text": "本"}
    blind, _, key = preview_task_walkthrough(doc, [target]).partition("**Targets (")
    assert "この_____を読みます" in blind
    assert "Practice `u2`" in key
    assert "same characters" in key


def test_earlier_model_is_neither_an_introduction_nor_a_retrieval_attempt() -> None:
    doc = TaskDocument.model_validate({
        "task": "bank", "outcome": "Report a lost card.",
        "lessons": [{"type": "core", "title": "At the bank", "concepts": ["lost", "card"], "exercises": [
            {"type": "presentation", "id": "report", "presentation_concepts": ["lost"],
             "annotated_text": "I [lost](concept:lost) my [card](concept:card).", "explanation": "You no longer have it."},
            {"type": "presentation", "id": "identify", "presentation_concepts": ["card"],
             "annotated_text": "This is my [card](concept:card).", "explanation": "You can pay with this."},
            {"type": "utterance", "id": "later", "annotated_text": "Have you seen my [card](concept:card)?"},
        ]}],
    })
    targets = [{"ref": f"concept:{w}", "text": w} for w in ("lost", "card")]
    review = preview_task_walkthrough(doc, targets)
    assert review.count("Used before its introduction") == 1
    assert "Used before its introduction in presentation `report`" in review
    assert "`card`: 1 intro · 1 practice (1 transfer)" in review
    assert "practice before introduction" not in review
    assert "Practice `later` · `Have you seen my _____?`" in review
    exercises = doc.lessons[0].exercises
    exercises[0], exercises[1] = exercises[1], exercises[0]
    assert "Used before its introduction" not in preview_task_walkthrough(doc, targets)


def test_check_retrieval_order_per_target_and_prefer_a_later_prompt() -> None:
    doc = TaskDocument.model_validate({
        "task": "read", "outcome": "Ask about opening hours.",
        "lessons": [{"type": "core", "title": "Hours", "concepts": ["open", "noon"], "exercises": [
            {"type": "presentation", "id": "p1", "presentation_concepts": ["open"],
             "annotated_text": "We are [open](concept:open).", "explanation": "You can come in."},
            {"type": "utterance", "id": "early", "annotated_text": "Do you [open](concept:open) at [noon](concept:noon)?"},
            {"type": "presentation", "id": "p2", "presentation_concepts": ["noon"],
             "annotated_text": "At [noon](concept:noon).", "explanation": "Twelve in the daytime."},
            {"type": "utterance", "id": "later", "annotated_text": "We close at [noon](concept:noon)."},
        ]}],
    })
    targets = [{"ref": f"concept:{w}", "text": w} for w in ("open", "noon")]
    review = preview_task_walkthrough(doc, targets)
    assert review.count("practice before introduction in `early`") == 1
    assert "Practice `later` · `We close at _____.`" in review
    assert "Practice `early` · `Do you _____ at noon?`" in review


@pytest.mark.parametrize("extra_example", [False, True])
def test_walkthrough_separates_word_recall_from_recall_of_its_plural(extra_example) -> None:
    examples = [
        {"type": "presentation", "id": "p", "presentation_concepts": ["dollar", "plural"],
         "annotated_text": "Three [[dollars](concept:dollar)](concept:plural).", "explanation": "Count dollars."},
        {"type": "utterance", "id": "both",
         "annotated_text": "It costs two [[dollars](concept:dollar)](concept:plural)."},
        {"type": "utterance", "id": "echo", "annotated_text": "Three [dollars](concept:plural)?"},
    ]
    if extra_example:
        examples.append({"type": "utterance", "id": "one", "annotated_text": "One [dollar](concept:dollar), please."})
    doc = TaskDocument.model_validate({
        "task": "pay", "outcome": "Pay for a ticket.",
        "lessons": [{"type": "core", "title": "Prices", "concepts": ["dollar", "plural"], "exercises": examples}],
    })
    targets = [{"ref": "concept:dollar", "text": "dollar"}, {"ref": "concept:plural", "text": "noun-s"}]
    blind, _, key = preview_task_walkthrough(doc, targets).partition("**Targets (")
    assert "2 practice (1 transfer)" in key
    assert "Practice `echo`" not in key
    assert blind.count("It costs two _____.") == 1
    if extra_example:
        assert "One _____, please." in blind and "Practice `one`" in key
        assert "Shared practice blank" not in key
    else:
        assert "Shared practice blank" in key
        assert "One _____, please." not in blind


def test_punctuation_alone_does_not_establish_transfer() -> None:
    doc = TaskDocument.model_validate({
        "task": "directions", "outcome": "Confirm directions.",
        "lessons": [{"type": "core", "title": "Directions", "concepts": ["left"], "exercises": [
            {"type": "presentation", "id": "p", "presentation_concepts": ["left"],
             "annotated_text": "Then [left](concept:left).", "explanation": "Turn left."},
            {"type": "utterance", "id": "question", "annotated_text": "Then [left](concept:left)?"},
        ]}],
    })
    review = preview_task_walkthrough(doc, [{"ref": "concept:left", "text": "left"}])
    assert "1 practice utterance (0 transfer)" in review
    assert "Practice `question`" in review


def test_distinct_prompts_can_require_reassigning_the_first_example() -> None:
    doc = TaskDocument.model_validate({
        "task": "wait", "outcome": "Give short instructions.",
        "lessons": [{"type": "core", "title": "Wait", "concepts": ["stay", "command", "base"], "exercises": [
            {"type": "presentation", "id": "p", "presentation_concepts": ["stay", "command", "base"],
             "annotated_text": "[[[Stay](concept:stay)](concept:base)](concept:command) there.", "explanation": "Give an instruction."},
            {"type": "utterance", "id": "all", "annotated_text": "[[[Stay](concept:stay)](concept:base)](concept:command) here."},
            {"type": "utterance", "id": "word", "annotated_text": "We [stay](concept:stay) overnight."},
            {"type": "utterance", "id": "two", "annotated_text": "[[Wait](concept:base)](concept:command) outside."},
        ]}],
    })
    targets = [{"ref": f"concept:{key}", "text": key} for key in ("stay", "base", "command")]
    review = preview_task_walkthrough(doc, targets)
    assert "Shared practice blank" not in review
    assert all(f"Practice `{key}`" in review for key in ("all", "word", "two"))


@pytest.mark.parametrize("extra", [True, False])
def test_separate_a_third_target_but_keep_a_useful_pair(extra: bool) -> None:
    exercises = [
        {"type": "presentation", "id": "model", "presentation_concepts": ["train", "today", "by"],
         "annotated_text": "I travel [by](concept:by) [train](concept:train) [today](concept:today).",
         "explanation": "Say how you plan to travel."},
        {"type": "utterance", "id": "trip",
         "annotated_text": "We go [by](concept:by) [train](concept:train) [today](concept:today)."},
        {"type": "utterance", "id": "ticket", "annotated_text": "Two tickets for [today](concept:today), please."},
    ]
    if extra:
        exercises.append({"type": "utterance", "id": "arrival",
                          "annotated_text": "When does the [train](concept:train) arrive?"})
    doc = TaskDocument.model_validate({
        "task": "trip", "outcome": "Talk about a trip.",
        "lessons": [{"type": "core", "title": "Travel", "concepts": ["train", "today", "by"], "exercises": exercises}],
    })
    targets = [{"ref": f"concept:{key}", "text": key} for key in ("train", "today", "by")]
    review = preview_task_walkthrough(doc, targets)
    assert review.count("Practice `trip`") == 2
    assert ("Practice `arrival`" in review) == extra
    assert ("Practice `ticket`" in review) != extra
    assert "Shared practice blank" not in review
    assert "targets draw on" not in review


def test_one_sentence_with_three_distinct_blanks_is_a_review_question() -> None:
    doc = TaskDocument.model_validate({
        "task": "trip", "outcome": "Talk about a trip.",
        "lessons": [{"type": "core", "title": "Travel", "concepts": ["by", "train", "today"], "exercises": [
            {"type": "presentation", "id": "model", "presentation_concepts": ["by", "train", "today"],
             "annotated_text": "I travel [by](concept:by) [train](concept:train) [today](concept:today).",
             "explanation": "Model the phrase."},
            {"type": "utterance", "id": "plan", "annotated_text": "We go [by](concept:by) [train](concept:train) today."},
            {"type": "utterance", "id": "check", "annotated_text": "We go by train [today](concept:today)?"},
        ]}],
    })
    targets = [{"ref": f"concept:{key}", "text": key} for key in ("by", "train", "today")]
    blind, _, key = preview_task_walkthrough(doc, targets).partition("**Targets (")
    assert "We go by train today" not in blind
    assert "Shared practice blank" not in key
    assert key.count("3 targets draw on `We go by train today.`") == 1
    assert "Practice `check` · `We go by train _____?`" in key


def test_variety_cannot_justify_a_cue_or_an_echo() -> None:
    doc = TaskDocument.model_validate({
        "task": "buy", "outcome": "Buy fruit.",
        "lessons": [{"type": "core", "title": "Fruit", "concepts": ["buy", "apples", "red"], "exercises": [
            {"type": "presentation", "id": "intro", "presentation_concepts": ["buy"],
             "annotated_text": "I [buy](concept:buy) fruit.", "explanation": "Pay for fruit."},
            {"type": "presentation", "id": "model", "presentation_concepts": ["red", "apples"],
             "annotated_text": "These are [red](concept:red) [apples](concept:apples).",
             "explanation": "Model the phrase."},
            {"type": "utterance", "id": "both", "annotated_text": "I [buy](concept:buy) [red](concept:red) [apples](concept:apples)."},
            {"type": "utterance", "id": "cue", "annotated_text": "I buy fruit. You [buy](concept:buy) milk."},
            {"type": "utterance", "id": "echo", "annotated_text": "I [buy](concept:buy) fruit!"},
        ]}],
    })
    targets = [{"ref": f"concept:{key}", "text": key} for key in ("buy", "apples", "red")]
    review = preview_task_walkthrough(doc, targets)
    assert review.count("Practice `both`") == 3
    assert "Shared practice blank" not in review


def test_unspaced_predicate_with_inferred_practice_roles(monkeypatch) -> None:
    exercise = UtteranceExercise(type="utterance", annotated_text="[我想去](concept:want)。")
    monkeypatch.setattr("openl2.courses.exercise_preview.resolve_practice_segments_for_ref", lambda *_a, **_kw: [(1, 2)])
    option, = recall_opportunities(exercise, None)
    assert (option.prompt, option.answer, option.blank_source) == ("我_____去。", "想", "inferred")


def test_an_inferred_object_cannot_come_from_the_previous_sentence(monkeypatch) -> None:
    ref = "concept:verb-object"
    ctx = ExercisePreviewContext(
        focus_targets={ref: {"text": "verb and object", "skill": {"type": "syntax"}}},
        ud_pattern_refs=frozenset({ref}),
        skill_definitions={ref: SimpleNamespace(pattern="verb -[obj]-> object", practice=["verb", "object"])},
        analysis_store=SimpleNamespace(resolve=lambda *_: SimpleNamespace(analysis=SimpleNamespace(tokens=[]))),
    )
    exercise = UtteranceExercise(type="utterance", text="Hoi. Spreek je Nederlands?")
    verb = SimpleNamespace(role="verb", start=5, end=11)
    wrong = SimpleNamespace(role="object", start=0, end=4)
    right = SimpleNamespace(role="object", start=15, end=25)
    matches = [SimpleNamespace(bindings=[verb, wrong])]
    monkeypatch.setattr("openl2.courses.exercise_preview.match_dependencies", lambda *_a, **_kw: matches)
    assert not recall_opportunities(exercise, ctx)
    matches.append(SimpleNamespace(bindings=[verb, right]))
    option, = recall_opportunities(exercise, ctx)
    assert (option.prompt, option.answer) == ("Hoi. _____ je _____?", "Spreek / Nederlands")


def test_inferred_practice_skips_a_formula_and_finds_a_later_use(monkeypatch) -> None:
    ref = "concept:clause.subject"
    ctx = ExercisePreviewContext(
        focus_targets={ref: {"text": "subject", "skill": {"type": "syntax"}}},
        ud_pattern_refs=frozenset({ref}),
        catalog={"concept:introduction": {"kind": "communicative_expression"}},
        skill_definitions={ref: SimpleNamespace(pattern="verb -[nsubj]-> subject", practice=["subject"])},
        analysis_store=SimpleNamespace(resolve=lambda *_: SimpleNamespace(analysis=SimpleNamespace(tokens=[]))),
    )
    utterance = UtteranceExercise(type="utterance", annotated_text="[I see](concept:introduction). I agree.")
    matches = [SimpleNamespace(bindings=[SimpleNamespace(role="subject", start=0, end=1)])]
    monkeypatch.setattr("openl2.courses.exercise_preview.match_dependencies", lambda *_a, **_kw: matches)

    assert not recall_opportunities(utterance, ctx)
    matches.append(SimpleNamespace(bindings=[SimpleNamespace(role="subject", start=7, end=8)]))
    option, = recall_opportunities(utterance, ctx)
    assert (option.source, option.prompt) == ("analysis", "I see. _____ agree.")

    # The author can still explicitly teach part of a formula.
    annotated = UtteranceExercise(type="utterance", annotated_text="[[I](concept:clause.subject) see](concept:introduction).")
    option, = recall_opportunities(annotated, ctx)
    assert (option.source, option.prompt) == ("annotation", "_____ see.")


def test_inferred_component_must_be_selectable_inside_its_parent(monkeypatch) -> None:
    ref = "concept:article.une"
    parent = "concept:une-table"
    ctx = ExercisePreviewContext(
        language="fr",
        focus_targets={ref: {"text": "une"}},
        decomposition_children={parent: frozenset({ref})},
        skill_definitions={ref: SimpleNamespace(pattern="n -[det]-> a", practice=["a"])},
        analysis_store=SimpleNamespace(resolve=lambda *_: SimpleNamespace(analysis=SimpleNamespace(tokens=[]))),
    )
    matches = [SimpleNamespace(bindings=[SimpleNamespace(role="a", start=0, end=3)])]
    monkeypatch.setattr("openl2.courses.exercise_preview.match_dependencies", lambda *_a, **_kw: matches)
    text = "Une table, une chaise."
    explicit = [(0, 9, "Une table", parent, parent)]
    assert not resolve_practice_segments_for_ref(text, ref, ctx, competing_spans=explicit)
    matches.append(SimpleNamespace(bindings=[SimpleNamespace(role="a", start=11, end=14)]))
    assert resolve_practice_segments_for_ref(text, ref, ctx, competing_spans=explicit) == [(11, 14)]
    # A real nested annotation provides a selectable boundary within the parent.
    explicit.append((0, 3, "Une", ref, ref))
    assert resolve_practice_segments_for_ref(text, ref, ctx, competing_spans=explicit) == [(0, 3)]


def test_walkthrough_uses_only_the_correction_for_each_material_address(tmp_path) -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en", "stable_ids": True,
        "concept_sets": [{
            "name": "Assertions", "kind": "skill",
            "skill": {"name": "Assertions", "type": "syntax"},
            "concepts": [{
                "id": "pronoun-first", "text": "<subject> <verb>",
                "pattern": "verb -[nsubj]-> subject; subject << verb",
                "verb": "<VERB>", "subject": "<PRON>", "practice": ["verb"],
            }],
        }],
    }).compile()
    ref = f"concept:{inventory.skills[0].key}.pronoun-first"
    targets = [{"ref": ref, "text": "<subject> <verb>"}]
    sentence = "I agree."
    doc = TaskDocument.model_validate({
        "task": "agreement", "outcome": "Agree with a colleague.",
        "lessons": [
            {"type": "core", "title": sentence, "concepts": [{"ref": ref}],
             "exercises": [{"id": key, "type": "utterance", "text": sentence} for key in ("original", "corrected")]},
            {"type": "perform", "scenario": {"setting": "Confirm a choice.", "title": "Agree", "turns": [
                {"role": "partner", "annotated_text": sentence},
                {"role": "learner", "expect_annotated_text": sentence},
            ]}},
        ],
    })
    correct = LinguisticAnalysis(text=sentence, tokens=[
        AnalysisToken(text="I", pos="PRON", start=0, end=1, dependency="nsubj", head_start=2),
        AnalysisToken(text="agree", pos="VERB", start=2, end=7, dependency="root", head_start=2),
        AnalysisToken(text=".", pos="PUNCT", start=7, end=8, dependency="punct", head_start=2),
    ])
    wrong = correct.model_copy(deep=True)
    wrong.tokens[0].pos = "NUM"
    store = AnalysisStore(tmp_path)
    store.save_prediction("en", wrong)
    for address in (
        TextLocation(level="a1", task_id=doc.task, lesson_type="core", exercise_id="corrected"),
        TextLocation(level="a1", task_id=doc.task, lesson_type="perform", turn_index=1, field="expect_annotated_text"),
    ):
        store.save_correction(CorrectionRecord(language="en", address=address, analysis=correct, reason="Pronoun"))

    md = preview_task_walkthrough(doc, targets, level="a1", inventory=inventory, analysis_store=store)
    assert "1 practice (1 transfer) · input: 0 · learner prod: 1" in md
    assert "Practice `corrected`" in md
    assert md.partition("**Targets (")[0].count("I _____.") == 1
    assert "Practice `corrected` · Projected blank · `I _____.`" in md
    assert md.partition("## Core")[2].count("I _____.") == 1
    other = preview_task_walkthrough(doc, targets, level="a2", inventory=inventory, analysis_store=store)
    assert "I _____." not in other

    pack = VocabPackDocument.model_validate({
        "pack": doc.task, "title": "Agreement", "topic": "Agreeing", "category": "topical",
        "after_task": doc.task, "concepts": [{"ref": ref}], "exercises": doc.lessons[0].exercises,
    })
    kwargs = {"level": "a1", "inventory": inventory, "analysis_store": store}
    assert "I _____." not in preview_vocab_pack_walkthrough(pack, targets, **kwargs)
    store.save_correction(CorrectionRecord(
        language="en", address=TextLocation.for_pack("a1", pack.pack, "original"),
        analysis=correct, reason="The subject is a pronoun",
    ))
    pack_md = preview_vocab_pack_walkthrough(pack, targets, **kwargs)
    assert "Practice `original`" in pack_md
    assert pack_md.partition("**Targets (")[0].count("I _____.") == 1
    assert "Practice `original` · Projected blank · `I _____.`" in pack_md
    assert pack_md.count("**Projected blank — reviewer only:**") == 1
    assert preview_task_walkthrough(doc, targets, **kwargs) == md

    # An explicit presentation and its verbatim echo must not obscure the
    # separate exercise inferred from the corrected subject and verb.
    authored = f"[I disagree]({ref})."
    doc.lessons[0].exercises[:0] = [
        PresentationExercise(type="presentation", id="intro", presentation_concepts=[ref],
                             annotated_text=authored, explanation="State your view."),
        UtteranceExercise(type="utterance", id="echo", annotated_text=authored),
    ]
    mixed = preview_task_walkthrough(doc, targets, **kwargs)
    assert "2 practice (1 transfer)" in mixed
    assert "Practice `corrected`" in mixed and "Inferred from analysis" in mixed
    assert "Reuse presentation" not in mixed and "Practice `echo`" not in mixed


def test_repeated_inferred_subject_needs_its_own_retrieval() -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": "fr", "concept_sets": [
            {"kind": "lexical", "name": "Subjects", "concepts": [
                {"id": "vous", "text": "vous", "sense": "sujet"},
            ]},
            {"kind": "skill", "skill": {"type": "morphology"}, "name": "Names", "concepts": [
                {"id": "name", "text": "vous vous appelez", "decomposition": "[vous](concept:vous) vous appelez"},
            ]},
        ],
    }).compile()
    targets = [{"ref": "concept:vous", "text": "vous"}, {"ref": "concept:name", "text": "vous vous appelez"}]
    doc = TaskDocument.model_validate({
        "task": "check-name", "outcome": "Ask a guest's name.",
        "lessons": [{"type": "core", "title": "Comment vous vous appelez ?", "concepts": ["vous", "name"],
            "exercises": [
                {"type": "presentation", "id": "P1", "presentation_concepts": ["vous", "name"],
                 "annotated_text": "Comment [vous vous appelez](concept:name) ?", "explanation": "Use both forms."},
                {"type": "utterance", "id": "U1", "annotated_text": "[Vous vous appelez](concept:name) Thomas ?"},
            ],
        }],
    })
    first = preview_task_walkthrough(doc, targets, inventory=inventory)
    assert "Repeated component" in first and "_____ vous appelez" not in first
    assert "_____ Thomas ?" in first and "Missing target span" not in first
    assert "`vous`: 1 intro · 0 authored practice" in first
    assert first.count("No independent cloze found") == 1
    doc.lessons[0].exercises.append(UtteranceExercise(type="utterance", id="U2", annotated_text="[Vous](concept:vous) êtes Anna ?"))
    second = preview_task_walkthrough(doc, targets, inventory=inventory)
    assert "`vous`: 1 intro · 1 practice" in second and "_____ êtes Anna ?" in second


def test_authored_copy_still_shows_warning_but_does_not_count_as_practice() -> None:
    doc = TaskDocument.model_validate({
        "task": "choose", "outcome": "Choose a box.",
        "lessons": [{"type": "core", "title": "One box", "concepts": ["box"], "exercises": [
            {"type": "utterance", "id": "U1", "annotated_text": "One [box](concept:box) or a box each?"},
        ]}],
    })
    md = preview_task_walkthrough(doc, [{"ref": "concept:box", "text": "box"}])
    assert "answer also visible" in md and "0 authored practice" in md and "No independent cloze" in md


@pytest.mark.parametrize(
    ("marked", "answer", "prompt"),
    [
        ("本を[読んでいました](concept:progressive)。", "でいました", "本を読ん_____。"),
        ("本を読ん[でい](concept:progressive)ました。", "でい", "本を読ん_____ました。"),
    ],
)
def test_projected_blank_preserves_inflection_within_the_annotated_form(tmp_path, marked, answer, prompt) -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "ja-jp", "stable_ids": True,
        "concept_sets": [{
            "name": "Aspect", "kind": "skill",
            "skill": {"name": "Aspect", "type": "syntax"},
            "concepts": [{
                "id": "progressive", "text": "動詞て形＋いる",
                "pattern": "verb -[mark]-> te; te -[fixed]-> iru",
                "verb": "<VERB>", "te": "て/で", "iru": "いる/い", "practice": ["te", "iru"],
            }],
        }],
    }).compile()
    store = AnalysisStore(tmp_path)
    store.save_prediction("ja-jp", LinguisticAnalysis(text="本を読んでいました。", tokens=[
        AnalysisToken(text="本", pos="NOUN", start=0, end=1, dependency="obj", head_start=2),
        AnalysisToken(text="を", pos="ADP", start=1, end=2, dependency="case", head_start=0),
        AnalysisToken(text="読ん", pos="VERB", start=2, end=4, dependency="root", head_start=2),
        AnalysisToken(text="で", pos="SCONJ", start=4, end=5, dependency="mark", head_start=2),
        AnalysisToken(text="い", pos="VERB", start=5, end=6, dependency="fixed", head_start=4),
        AnalysisToken(text="まし", pos="AUX", start=6, end=8, dependency="aux", head_start=2),
        AnalysisToken(text="た", pos="AUX", start=8, end=9, dependency="aux", head_start=2),
        AnalysisToken(text="。", pos="PUNCT", start=9, end=10, dependency="punct", head_start=2),
    ]))
    exercise = UtteranceExercise(type="utterance", annotated_text=marked)
    ctx = build_exercise_preview_context(
        [{"ref": "concept:progressive"}], [exercise], inventory=inventory, analysis_store=store,
    )
    opportunity, = recall_opportunities(exercise, ctx)
    assert (opportunity.answer, opportunity.prompt, opportunity.blank_source) == (answer, prompt, "projected")


@pytest.mark.parametrize(
    ("suffix", "dependency", "head", "inside", "expected"),
    [
        ("se", "expl:pv", 6, True, "Va a ocuparse"),
        ("lo", "obj", 6, True, "Va a ocuparlo"),
        ("se", "expl:pv", 6, False, "Va a ocupar"),
        ("se", "expl:pv", 15, True, "Va a ocupar"),
    ],
)
def test_plan_projection_keeps_only_the_verbs_attached_pronoun(tmp_path, suffix, dependency, head, inside, expected):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "es-mx", "stable_ids": True,
        "concept_sets": [{
            "name": "Plans", "kind": "skill", "skill": {"name": "Plans", "type": "construction"},
            "concepts": [{
                "id": "plan", "text": "ir a <acción>",
                "pattern": "ir -[xcomp]-> accion; accion -[mark]-> enlace",
                "ir": "<VERB, lemma=ir>", "enlace": "a", "accion": "<VERB, VerbForm=Inf>",
                "practice": ["ir", "enlace", "accion"],
            }],
        }],
    }).compile()
    text = f"¿Va a ocupar{suffix} hoy?"
    end = 12 + len(suffix)
    store = AnalysisStore(tmp_path)
    store.save_prediction("es-mx", LinguisticAnalysis(text=text, tokens=[
        AnalysisToken(text="¿", pos="PUNCT", start=0, end=1, dependency="punct", head_start=1),
        AnalysisToken(text="Va", pos="VERB", lemma="ir", start=1, end=3, dependency="root", head_start=1),
        AnalysisToken(text="a", pos="ADP", start=4, end=5, dependency="mark", head_start=6),
        AnalysisToken(text="ocupar", pos="VERB", morphology={"VerbForm": "Inf"},
                      start=6, end=12, dependency="xcomp", head_start=1),
        AnalysisToken(text=suffix, pos="PRON", start=12, end=end, dependency=dependency, head_start=head),
        AnalysisToken(text="hoy", pos="ADV", start=15, end=18, dependency="advmod", head_start=1),
        AnalysisToken(text="?", pos="PUNCT", start=18, end=19, dependency="punct", head_start=1),
    ]))
    stop = end if inside else 12
    exercise = UtteranceExercise(type="utterance", annotated_text=f"¿[{text[1:stop]}](concept:plan){text[stop:]}")
    ctx = build_exercise_preview_context(
        [{"ref": "concept:plan"}], [exercise], inventory=inventory, analysis_store=store,
    )
    opportunity, = recall_opportunities(exercise, ctx)
    assert (opportunity.answer, opportunity.prompt) == (expected, text.replace(expected, "_____"))


@pytest.mark.parametrize(
    ("dependency", "head", "expected"),
    [("fixed", 2, "にとって"), ("fixed", 0, "にとっ"), ("mark", 2, "にとっ")],
)
def test_fixed_ending_must_belong_to_the_match(tmp_path, dependency, head, expected) -> None:
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "ja-jp", "stable_ids": True,
        "concept_sets": [{
            "name": "Perspective", "kind": "skill",
            "skill": {"name": "Perspective", "type": "construction"},
            "concepts": [{
                "id": "viewpoint", "text": "名詞＋にとって",
                "pattern": "prep -[fixed]-> verb",
                "prep": "に", "verb": "とっ", "practice": ["prep", "verb"],
            }],
        }],
    }).compile()
    store = AnalysisStore(tmp_path)
    store.save_prediction("ja-jp", LinguisticAnalysis(text="会社にとって", tokens=[
        AnalysisToken(text="会社", pos="NOUN", start=0, end=2, dependency="root", head_start=0),
        AnalysisToken(text="に", pos="ADP", start=2, end=3, dependency="case", head_start=0),
        AnalysisToken(text="とっ", pos="VERB", start=3, end=5, dependency="fixed", head_start=2),
        AnalysisToken(text="て", pos="SCONJ", start=5, end=6, dependency=dependency, head_start=head),
    ]))
    exercise = UtteranceExercise(type="utterance", annotated_text="会社[にとって](concept:viewpoint)")
    ctx = build_exercise_preview_context(
        [{"ref": "concept:viewpoint"}], [exercise], inventory=inventory, analysis_store=store,
    )
    opportunity, = recall_opportunities(exercise, ctx)
    assert opportunity.answer == expected


def test_arabic_cloze_hides_attached_letters_and_vowel_marks_without_punctuation():
    text = "سمح ليا، ما فْهمتش؟"
    start = text.index("هم")
    assert snap_segments_to_word_boundaries(text, [(start, start + 2)]) == [(text.index("ف"), len(text) - 1)]
