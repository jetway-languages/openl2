from openl2.courses.learning_units import (
    LearningUnitConceptRole,
    LearningUnitConceptSpan,
    classify_presentation_roles,
    is_unrealized_literal_alternative,
    placeholder_ranges,
    project_literal_range,
)


def test_classifies_literal_components_and_slot_target():
    text = "Ik heet Anna."
    roles = classify_presentation_roles(
        text,
        [
            LearningUnitConceptSpan("frame", 0, 12),
            LearningUnitConceptSpan("ik", 0, 2, "frame"),
            LearningUnitConceptSpan("heten", 3, 7, "frame"),
            LearningUnitConceptSpan("anna", 8, 12, "frame"),
        ],
        {"frame", "ik", "heten", "anna"},
        {
            "frame": "ik heet <naam>",
            "ik": "ik",
            "heten": "heten",
            "anna": "Anna",
        },
        {("frame", "ik"), ("frame", "heten")},
    )

    assert roles == {
        "frame": (LearningUnitConceptRole.ANCHOR, None),
        "ik": (LearningUnitConceptRole.COMPONENT, "frame"),
        "heten": (LearningUnitConceptRole.COMPONENT, "frame"),
        "anna": (LearningUnitConceptRole.TARGET, None),
    }


def test_classifies_nested_structural_component_without_flattening_children():
    text = "Sprechen Sie Deutsch"
    roles = classify_presentation_roles(
        text,
        [
            LearningUnitConceptSpan("communicative-expression", 0, 20),
            LearningUnitConceptSpan("question-order", 0, 12, "communicative-expression"),
            LearningUnitConceptSpan("sprechen", 0, 8, "question-order"),
            LearningUnitConceptSpan("sie", 9, 12, "question-order"),
            LearningUnitConceptSpan("deutsch", 13, 20, "communicative-expression"),
        ],
        {"communicative-expression", "question-order", "sprechen", "sie", "deutsch"},
        {
            "communicative-expression": "sprechen Sie <Sprache>",
            "question-order": "<Verb> <Subjekt> ...?",
            "sprechen": "sprechen",
            "sie": "Sie",
            "deutsch": "Deutsch",
        },
        {("communicative-expression", "question-order")},
    )

    assert roles["communicative-expression"] == (LearningUnitConceptRole.ANCHOR, None)
    assert roles["question-order"] == (LearningUnitConceptRole.COMPONENT, "communicative-expression")
    assert roles["sprechen"] == (LearningUnitConceptRole.TARGET, None)
    assert roles["sie"] == (LearningUnitConceptRole.TARGET, None)
    assert roles["deutsch"] == (LearningUnitConceptRole.TARGET, None)


def test_prefers_anchor_when_component_is_projected_through_nested_target():
    roles = classify_presentation_roles(
        "Ich spreche Deutsch",
        [
            LearningUnitConceptSpan("sprechen", 4, 11, "ich-form"),
            LearningUnitConceptSpan("ich-form", 0, 11, "communicative-expression"),
            LearningUnitConceptSpan("deutsch", 12, 19, "communicative-expression"),
            LearningUnitConceptSpan("communicative-expression", 0, 19),
            LearningUnitConceptSpan("ich", 0, 3, "ich-form"),
            LearningUnitConceptSpan("ich", 0, 3, "communicative-expression"),
            LearningUnitConceptSpan("sprechen", 4, 11, "communicative-expression"),
        ],
        {"communicative-expression", "ich-form", "ich", "sprechen", "deutsch"},
        {
            "communicative-expression": "ich spreche <Sprache>",
            "ich-form": "ich <Stamm>e",
            "ich": "ich",
            "sprechen": "sprechen",
            "deutsch": "Deutsch",
        },
        {
            ("communicative-expression", "ich"),
            ("communicative-expression", "sprechen"),
            ("ich-form", "ich"),
        },
    )

    assert roles == {
        "communicative-expression": (LearningUnitConceptRole.ANCHOR, None),
        "ich-form": (LearningUnitConceptRole.TARGET, None),
        "ich": (LearningUnitConceptRole.COMPONENT, "communicative-expression"),
        "sprechen": (LearningUnitConceptRole.COMPONENT, "communicative-expression"),
        "deutsch": (LearningUnitConceptRole.TARGET, None),
    }


def test_disjoint_selected_concepts_are_peer_targets():
    roles = classify_presentation_roles(
        "I see a bus",
        [
            LearningUnitConceptSpan("see", 2, 5),
            LearningUnitConceptSpan("bus", 8, 11),
        ],
        {"see", "bus"},
        {"see": "see", "bus": "bus"},
    )

    assert roles == {
        "see": (LearningUnitConceptRole.TARGET, None),
        "bus": (LearningUnitConceptRole.TARGET, None),
    }


def test_unselected_nested_concept_is_context():
    roles = classify_presentation_roles(
        "Ik heet Anna",
        [
            LearningUnitConceptSpan("frame", 0, 12),
            LearningUnitConceptSpan("anna", 8, 12, "frame"),
        ],
        {"frame"},
        {"frame": "ik heet <naam>", "anna": "Anna"},
    )

    assert roles == {
        "frame": (LearningUnitConceptRole.ANCHOR, None),
        "anna": (LearningUnitConceptRole.CONTEXT, None),
    }


def test_conventional_expression_can_select_one_reusable_component():
    roles = classify_presentation_roles(
        "Nice to meet you",
        [
            LearningUnitConceptSpan("nice-to-meet-you", 0, 16),
            LearningUnitConceptSpan("you", 13, 16, "nice-to-meet-you"),
        ],
        {"nice-to-meet-you", "you"},
        {"nice-to-meet-you": "nice to meet you", "you": "you"},
        {("nice-to-meet-you", "you")},
    )

    assert roles == {
        "nice-to-meet-you": (LearningUnitConceptRole.ANCHOR, None),
        "you": (LearningUnitConceptRole.COMPONENT, "nice-to-meet-you"),
    }


def test_request_frame_keeps_slot_filler_as_context():
    roles = classify_presentation_roles(
        "I would like coffee",
        [
            LearningUnitConceptSpan("request", 0, 19),
            LearningUnitConceptSpan("i", 0, 1, "request"),
            LearningUnitConceptSpan("would-like", 2, 12, "request"),
            LearningUnitConceptSpan("coffee", 13, 19, "request"),
        ],
        {"request", "i", "would-like"},
        {
            "request": "I would like <item>",
            "i": "I",
            "would-like": "would like",
            "coffee": "coffee",
        },
        {("request", "i"), ("request", "would-like")},
    )

    assert roles == {
        "request": (LearningUnitConceptRole.ANCHOR, None),
        "i": (LearningUnitConceptRole.COMPONENT, "request"),
        "would-like": (LearningUnitConceptRole.COMPONENT, "request"),
        "coffee": (LearningUnitConceptRole.CONTEXT, None),
    }


def test_normalized_german_verb_can_be_a_component_of_an_irregular_form():
    roles = classify_presentation_roles(
        "Ich bin",
        [
            LearningUnitConceptSpan("ich-bin", 0, 7),
            LearningUnitConceptSpan("ich", 0, 3, "ich-bin"),
            LearningUnitConceptSpan("sein", 4, 7, "ich-bin"),
        ],
        {"ich-bin", "ich", "sein"},
        {"ich-bin": "ich bin", "ich": "ich", "sein": "sein"},
        {("ich-bin", "ich"), ("ich-bin", "sein")},
    )

    assert roles == {
        "ich-bin": (LearningUnitConceptRole.ANCHOR, None),
        "ich": (LearningUnitConceptRole.COMPONENT, "ich-bin"),
        "sein": (LearningUnitConceptRole.COMPONENT, "ich-bin"),
    }


def test_relative_clause_and_word_order_slot_fillers_are_not_components():
    relative_roles = classify_presentation_roles(
        "Der Mann, der hier wohnt",
        [
            LearningUnitConceptSpan("relative-clause", 0, 23),
            LearningUnitConceptSpan("mann", 0, 8, "relative-clause"),
            LearningUnitConceptSpan("relative-der", 10, 13, "relative-clause"),
            LearningUnitConceptSpan("wohnen", 19, 23, "relative-clause"),
        ],
        {"relative-clause", "relative-der"},
        {
            "relative-clause": "<Nomen>, der <Verb>",
            "mann": "der Mann",
            "relative-der": "der",
            "wohnen": "wohnen",
        },
        {("relative-clause", "relative-der")},
    )
    word_order_roles = classify_presentation_roles(
        "Heute fahre ich",
        [
            LearningUnitConceptSpan("word-order", 0, 15),
            LearningUnitConceptSpan("heute", 0, 5, "word-order"),
            LearningUnitConceptSpan("fahren", 6, 11, "word-order"),
            LearningUnitConceptSpan("ich", 12, 15, "word-order"),
        ],
        {"word-order"},
        {
            "word-order": "<Adverbial> <Verb> <Subjekt>",
            "heute": "heute",
            "fahren": "fahren",
            "ich": "ich",
        },
    )

    assert relative_roles == {
        "relative-clause": (LearningUnitConceptRole.ANCHOR, None),
        "mann": (LearningUnitConceptRole.CONTEXT, None),
        "relative-der": (LearningUnitConceptRole.COMPONENT, "relative-clause"),
        "wohnen": (LearningUnitConceptRole.CONTEXT, None),
    }
    assert word_order_roles == {
        "word-order": (LearningUnitConceptRole.ANCHOR, None),
        "heute": (LearningUnitConceptRole.CONTEXT, None),
        "fahren": (LearningUnitConceptRole.CONTEXT, None),
        "ich": (LearningUnitConceptRole.CONTEXT, None),
    }


def test_literal_nesting_does_not_create_an_undeclared_component():
    roles = classify_presentation_roles(
        "Nice to meet you",
        [
            LearningUnitConceptSpan("nice-to-meet-you", 0, 16),
            LearningUnitConceptSpan("you", 13, 16, "nice-to-meet-you"),
        ],
        {"nice-to-meet-you", "you"},
        {"nice-to-meet-you": "nice to meet you", "you": "you"},
    )

    assert roles["you"] == (LearningUnitConceptRole.TARGET, None)


def test_projects_literal_component_ranges_through_template_realizations():
    assert project_literal_range("ik heet <naam>", "Ik heet Anna", 0, 2) == (0, 2)
    assert project_literal_range("ik heet <naam>", "Ik heet Anna", 3, 7) == (3, 7)
    assert project_literal_range("<Name> arbeitet als <Beruf>", "Anna arbeitet als Lehrerin", 7, 15) == (5, 13)
    assert project_literal_range("ik heet <naam>", "Ik heet Anna", 8, 14) is None


def test_placeholder_ranges_accepts_slash_delimited_literal_alternatives():
    assert placeholder_ranges("il/elle/on <radical>e", "elle attende") == ((5, 11),)
    assert placeholder_ranges("ils/elles <radical>ent", "ils arrivent") == ((4, 9),)
    assert placeholder_ranges("il/elle/on <radical>e", "nous attendions") is None


def test_placeholder_ranges_uses_child_boundaries_to_disambiguate_joined_literals():
    assert placeholder_ranges("<unit>en<tens>", "eenentwintig", protected_ranges=((0, 3), (5, 12))) == ((0, 3), (5, 12))
    assert placeholder_ranges("<unit>en<tens>", "zevenenveertig", protected_ranges=((0, 5), (7, 14))) == ((0, 5), (7, 14))
    # Hints never create a match for the wrong template literal.
    assert placeholder_ranges("<unit>ën<tens>", "eenentwintig", protected_ranges=((0, 3), (5, 12))) is None
    # A child crossing a slot boundary must not suppress the original projection.
    assert placeholder_ranges("This is <name>", "This is Anna", protected_ranges=((0, 12),)) == ((8, 12),)


def test_literal_components_project_only_the_realized_citation_alternative():
    template = "he/she/it is <verb>ing"
    assert project_literal_range(template, "She is cooking", 3, 6) == (0, 3)
    assert project_literal_range(template, "She is cooking", 0, 2) is None
    assert project_literal_range(template, "He is cooking", 3, 6) is None
    assert project_literal_range(template, "It is cooking", 7, 9) == (0, 2)
    assert project_literal_range(template, "She is cooking", 10, 12) == (4, 6)
    assert project_literal_range("he/she/it is", "He is", 0, 2) == (0, 2)
    assert is_unrealized_literal_alternative(template, "She is cooking", 0, 2)
    assert not is_unrealized_literal_alternative(template, "She is cooking", 3, 6)
    assert not is_unrealized_literal_alternative(template, "They are cooking", 0, 2)
    assert not is_unrealized_literal_alternative("he is <verb>ing", "She is cooking", 0, 2)


def test_component_projection_accepts_typographic_apostrophes():
    assert project_literal_range("I don't agree", "I don’t agree", 0, 1) == (0, 1)
    assert placeholder_ranges("don't <verb>", "don’t leave") == ((6, 11),)


def test_placeholder_ranges_accepts_french_elision_before_a_slot():
    assert placeholder_ranges(
        "Ça m’étonne que <proposition au subjonctif>",
        "Ça m’étonne qu’ils arrivent",
    ) == ((15, 27),)
    assert placeholder_ranges(
        "Je veux que <proposition au subjonctif>",
        "Je veux que nous partions",
    ) == ((12, 25),)


def test_contractions_preserve_placeholder_and_recursive_component_offsets():
    for surface in ("I'm thirty years old", "I’m thirty years old"):
        assert placeholder_ranges("I am <age> years old", surface) == ((4, 10),)
        assert project_literal_range("I am <age> years old", surface, 0, 4) == (0, 3)
        assert project_literal_range("I am", surface[:3], 0, 1) == (0, 1)
        assert project_literal_range("I am", surface[:3], 2, 4) == (1, 3)
    assert placeholder_ranges("let us <verb>", "Let’s meet") == ((6, 10),)
    assert project_literal_range("let us <verb>", "Let’s meet", 4, 6) == (3, 5)
    assert placeholder_ranges("we are <adjective>", "We’re ready") == ((6, 11),)
    assert placeholder_ranges("I am <adjective>", "You're ready") is None
    assert placeholder_ranges("he is <adjective>", "He’s ready") is None
    assert placeholder_ranges("he has <verb>", "He's arrived") is None


def test_contractions_inside_slots_keep_the_original_text_boundaries():
    surface = "I'm sure they're ready"
    assert placeholder_ranges("I am sure <clause>", surface) == ((9, 22),)
    assert placeholder_ranges("I'm <adjective>", "I'm ready") == ((4, 9),)


def test_german_preposition_contractions_preserve_the_realized_noun_span():
    for surface in ("Wie komme ich zum Bahnhof", "Wie komme ich zur Schule"):
        assert placeholder_ranges("wie komme ich zu <Ort>", surface) == ((14, len(surface)),)
        assert project_literal_range("wie komme ich zu <Ort>", surface, 14, 16) == (14, 17)
    assert placeholder_ranges("wie komme ich zu <Ort>", "Wie komme ich von Berlin") is None
    assert placeholder_ranges("zu dem <Ort>", "zur Schule") is None


# --- Merged from test_shared_target_load.py ---

from pathlib import Path

from openl2.courses.construction_matching import Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.material_derivations import validate_material_derivation
from openl2.courses.target_load import lesson_target_loads
from openl2.courses.task_files import TaskDocument, TaskSource
from openl2.courses.validators.task_concept_load import task_concept_load_issues


def test_load_counts_distinct_forms_and_joint_teaching_without_counting_decomposition():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Pronouns",
                    "kind": "skill",
                    "skill": {"type": "function_words"},
                    "concepts": [{"id": word.lower(), "text": word} for word in ["I", "you", "he", "she", "we", "they", "us", "them"]],
                },
                {
                    "name": "Chunks",
                    "kind": "communicative_expression",
                    "concepts": [{"id": "hello-you", "text": "hello you", "sense": "greet", "decomposition": "hello [you](concept:you)"}],
                },
                {"name": "Names", "kind": "lexical", "support_only": True, "concepts": [{"id": "anna", "text": "Anna", "sense": "a name"}]},
                {"name": "Pair", "templates": [{"text": "<Pronouns> <Pronouns>"}]},
            ],
        }
    ).compile()
    graph = ProviderGraph(inventory)

    def task(name, refs, presentations=()):
        document = TaskDocument.model_validate(
            {
                "task": name,
                "lessons": [
                    {
                        "type": "core",
                        "title": "Hello.",
                        "concepts": refs,
                        "exercises": [{"type": "presentation", "id": "P", "presentation_concepts": list(presentations), "text": "I, you."}]
                        if presentations
                        else [],
                    }
                ],
            }
        )
        return TaskSource(task_id=name, index=1, path=Path("missing/tasks/" + name + ".yaml"), document=document)

    first = task("first", ["hello-you", "anna"])
    forms = ["I", "you", "he", "she", "we", "they", "us", "them"]
    second = task("second", [*forms, "concept:" + forms[0], "hello-you"], forms[:2])
    loads = lesson_target_loads([first, second], inventory=inventory)
    assert loads["first#core"].new_target_count == 1
    assert loads["first#core"].support_target_refs == [graph.resolve_ref("anna")]
    assert loads["second#core"].new_target_count == 8  # One Skill does not collapse eight Concepts.
    assert loads["second#core"].review_target_refs == [graph.resolve_ref("hello-you")]
    assert loads["second#core"].joint_introductions[0].target_refs == [graph.resolve_ref("I"), graph.resolve_ref("you")]
    assert task_concept_load_issues("main", [first, second], inventory=inventory)[0].details["new_unit_count"] == 8
    prior = lesson_target_loads([second], inventory=inventory, prior_refs=["I", "you"])["second#core"]
    assert prior.new_target_count == 7
    assert prior.review_target_count == 2
    assert not task_concept_load_issues("next", [second], inventory=inventory, prior_refs=["I", "you"])
    overloaded = task_concept_load_issues("next", [second], inventory=inventory, prior_refs=["I"])
    assert overloaded[0].details["new_unit_count"] == 8



def test_teaching_ownership_wins_over_support_membership_for_load_and_preparation():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "test", "language": "en", "concept_sets": [
            {"name": "Support", "kind": "lexical", "support_only": True, "concepts": [
                {"id": "tea", "text": "tea", "sense": "the drink"},
                {"id": "anna", "text": "Anna", "sense": "an incidental name"}]},
            {"name": "Drinks", "kind": "lexical", "concepts": [{"id": "tea", "text": "tea", "sense": "the drink"}]},
        ],
    }).compile()
    doc = TaskDocument.model_validate({"task": "tea", "lessons": [{"type": "core", "title": "Tea", "concepts": ["tea", "anna"], "exercises": []}]})
    source = TaskSource(task_id="tea", index=1, path=Path("tea.yaml"), document=doc)
    load = lesson_target_loads([source], inventory=inventory)["tea#core"]
    graph = ProviderGraph(inventory)
    assert load.new_target_refs == [graph.resolve_ref("tea")]
    assert load.support_target_refs == [graph.resolve_ref("anna")]
    matcher = Resolver.from_inventory(inventory)
    assert graph.resolve_ref("tea") not in matcher.support
    assert graph.resolve_ref("anna") in matcher.support
    rejected = validate_material_derivation(inventory, "[tea](concept:tea)", prepared=set())
    assert "unprepared_concept" in {issue.code for issue in rejected.issues}
    assert not validate_material_derivation(inventory, "[Anna](concept:anna)", prepared=set()).issues


def test_placeholder_ranges_optional_affix_hyphens():
    assert placeholder_ranges("<verb>-ed", "cooked") == ((0, 4),)
    assert placeholder_ranges("<noun>-ies", "cities") == ((0, 3),)
    assert placeholder_ranges("he/she/it <verb>-es", "she finishes") == ((4, 10),)
    assert placeholder_ranges("un-<adjective>", "unhappy") == ((2, 7),)
    assert placeholder_ranges("re-<verb>", "rewrite") == ((2, 7),)
    assert placeholder_ranges("re-<verb>", "re-enter") == ((3, 8),)


def test_german_stem_boundary_is_not_part_of_the_spoken_word():
    template = "wir <Stamm>-en"
    assert project_literal_range(template, "Wir wohnen", 0, 3, language="de") == (0, 3)
    assert project_literal_range(template, "Wir wohnen", 12, 14, language="de") == (8, 10)
    assert project_literal_range(template, "Sie wohnen", 0, 3, language="de") is None
    assert project_literal_range(template, "Wir wohnt", 0, 3, language="de") is None
    assert project_literal_range("re-<verb>", "rewrite", 0, 2) == (0, 2)
    assert project_literal_range("re-<verb>", "re-enter", 0, 2) == (0, 2)
    assert project_literal_range("X-ray <noun>", "Xray image", 0, 1) is None
