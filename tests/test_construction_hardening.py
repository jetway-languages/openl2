"""Adversarial contracts: wrappers cannot turn the wrong word into a target."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from openl2.courses.analysis_store import MaterialAddress
from openl2.courses.cli import collect_level_validation_issues
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.construction_providers import ProviderGraph, cumulative_levels
from openl2.courses.exports.compiler import compile_level_export, compile_task_export
from openl2.courses.exports.introduction import resolve_task_introduction_units
from openl2.courses.inventory_models import (
    CourseConceptSetInput,
    CourseInventoryAuthoringSource,
    SkillConceptInput,
    course_inventory_authoring_payload,
)
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.learning_units import placeholder_ranges, project_literal_range
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer, project_analysis
from openl2.courses.material_context import material_context
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.courses.operations import CreateTaskOp, OperationError
from openl2.courses.preparation import material_preparation_refs
from openl2.courses.prerequisites import prerequisite_issues
from openl2.courses.target_authoring import TargetReferenceReplacement, course_authoring_content_hash
from openl2.courses.task_files import TaskDocument, TaskSource
from openl2.courses.workspace import CourseWorkspace
from openl2.mcp.construction_tools import apply_choose_material_annotation, apply_replace_construction_inventory
from openl2.mcp.course_design import create_course
from openl2.plugins.jetway.sync import course_inventory_payload
from partial_inventory import match_template, validate_template


@pytest.mark.parametrize(("course", "expected"), [
    ("topik", {"1", "2"}), ("hsk", {"1", "2"}), ("jlpt", {"4", "3", "2"}),
])
def test_numeric_tracks_respect_their_own_prerequisite_order(course, expected):
    inventory = SimpleNamespace(course=course, concept_sets=[], concept_levels=dict(enumerate("1234")))
    assert cumulative_levels(inventory, "2") == {None, *expected}


def test_syntax_concept_can_require_a_participle_without_licensing_bare_inflection(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Gerund complements", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "like-gerund", "text": "like <Verb, form=participle, tense=present>"}],
    }))
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    analysis = LinguisticAnalysis.model_validate({"text": "Like running.", "tokens": [
        {"text": "Like", "start": 0, "end": 4},
        {"text": "running", "start": 5, "end": 12, "lemma": "run", "pos": "VERB",
         "morphology": {"VerbForm": "Part", "Tense": "Pres"}},
        {"text": ".", "start": 12, "end": 13},
    ]})
    result = validate_template(
        inventory, "[Like [running](concept:run)](concept:like-gerund).", analysis=analysis,
    )
    assert not result.issues
    bare = validate_template(inventory, "Like [running](concept:run).", analysis=analysis)
    assert "unlicensed_verb_realization" in {issue.code for issue in bare.issues}
    assert graph.resolve_ref("run") in result.concept_refs


def test_typographic_apostrophe_matches_without_changing_the_authored_text(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Contracted be", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "contracted-am", "text": "I'm"}],
    }))
    inventory = source.compile()
    result = propose_material_annotations(inventory, "I’m")
    assert result.state == "unique"
    assert "I’m" in result.candidates[0].annotated_text
    assert not validate_material_derivation(inventory, "[I’m](concept:contracted-am)").issues


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_attached_template_clitic_uses_sentence_tokenization(source, apostrophe):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Genitive", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "genitive", "text": "<Noun>'s"}],
    }))
    result = match_template(source.compile(), f"engineer{apostrophe}s")
    assert any(not c.issues and "genitive" in c.annotated_text for c in result.candidates)


@pytest.mark.parametrize("wording", ["Where is", "Where's", "Where’s"])
def test_contracted_alternative_joins_host_while_full_form_keeps_space(source, wording):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Location question", "kind": "skill", "skill": {"type": "construction", "name": "Location question"},
        "concepts": [{"id": "locate", "sense": "ask for a location", "text": "where is/'s <Noun>"}],
    }))
    inventory = source.compile()
    assert not validate_template(inventory, f"[{wording} [engineer](concept:engineer)](concept:locate)?").issues
    assert any(not candidate.issues and ProviderGraph(inventory).resolve_ref("locate") in candidate.concept_refs
               for candidate in match_template(inventory, f"{wording} engineer?").candidates)
    assert validate_template(inventory, "[Where 's [engineer](concept:engineer)](concept:locate)?").issues
    template = "where is/'s <Noun>"
    surface = f"{wording} engineer"
    assert placeholder_ranges(template, surface, language="en") == ((len(wording) + 1, len(surface)),)
    assert placeholder_ranges(template, "Where 's engineer", language="en") is None
    assert project_literal_range(template, surface, 0, 5, language="en") == (0, 5)
    if "'" in wording or "’" in wording:
        assert project_literal_range(template, surface, 9, 11, language="en") == (5, 7)



def test_known_manual_concept_outside_the_chart_is_validated_and_still_requires_preparation(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Later construction", "level": "a2", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "later-run", "text": "<Verb, form=base>"}],
    }))
    inventory = source.compile()
    analysis = LinguisticAnalysis.model_validate({"text": "run", "tokens": [
        {"text": "run", "start": 0, "end": 3, "lemma": "run", "pos": "VERB"},
    ]})
    annotation = "[[run](concept:run)](concept:later-run)"
    assert not validate_material_derivation(inventory, annotation, level="a1", analysis=analysis).issues
    blocked = validate_material_derivation(inventory, annotation, level="a1", analysis=analysis, prepared=set())
    assert "unprepared_concept" in {issue.code for issue in blocked.issues}


def test_unprepared_filler_does_not_select_a_structurally_wrong_parse(source):
    source.concept_sets.extend(CourseConceptSetInput.model_validate(group) for group in [
        {"name": "Adverbs", "kind": "lexical", "concepts": [{"id": "today", "text": "today", "sense": "on this day"}]},
        {"name": "Transitive", "concepts": ["live"]},
        {"name": "VerbPhrase", "templates": [{"text": "<Transitive> <Noun>"}, {"text": "<Verb> <Adverbs>"}]},
        {"name": "Polite", "kind": "skill", "skill": {"type": "syntax"}, "concepts": [{"id": "polite", "text": "please <VerbPhrase>"}]},
    ])
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    result = validate_template(inventory, "[Please [run](concept:run) [today](concept:today)](concept:polite).",
        prepared={graph.resolve_ref("polite"), graph.resolve_ref("run")})
    assert {issue.code for issue in result.issues} == {"unprepared_concept"}
    assert [issue.message for issue in result.issues] == [graph.resolve_ref("today")]


@pytest.fixture
def source():
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Noun",
                    "kind": "lexical",
                    "concepts": [
                        {"id": word, "text": word, "sense": word, "pos": "noun"} for word in ("ticket", "map", "person", "engineer")
                    ],
                },
                {
                    "name": "Verb",
                    "kind": "lexical",
                    "concepts": [{"id": word, "text": word, "sense": word, "pos": "verb"} for word in ("run", "live")],
                },
                {
                    "name": "Greetings",
                    "kind": "communicative_expression",
                    "concepts": [
                        {"id": "hello", "text": "hello", "sense": "greet"},
                    ],
                },
                {
                    "name": "Pronouns",
                    "kind": "skill",
                    "skill": {"name": "Pronouns", "type": "function_words"},
                    "concepts": [
                        {"id": "he", "text": "he"},
                        {"id": "she", "text": "she"},
                    ],
                },
                {
                    "name": "Forms",
                    "kind": "skill",
                    "skill": {"name": "Forms", "type": "morphology"},
                    "concepts": [
                        {"id": "plural", "text": "<Noun, number=plural>"},
                        {"id": "third", "text": "he <Verb, form=finite>"},
                        {"id": "people", "text": "people", "decomposition": "[people](concept:person)"},
                        {"id": "be", "text": "he/she is"},
                    ],
                },
                {
                    "name": "Articles",
                    "kind": "skill",
                    "skill": {"name": "Articles", "type": "function_words"},
                    "concepts": [
                        {"id": "a", "text": "a <Noun, initial_sound=consonant>"},
                    ],
                },
            ],
        }
    )


@pytest.fixture
def inventory(source):
    return source.compile()


def facts(text, **by_word):
    return LinguisticAnalysis.model_validate(
        {
            "text": text,
            "tokens": [
                {"text": t.text, "start": t.idx, "end": t.idx + len(t.text), **by_word.get(t.text, {})}
                for t in TextAnalyzer("en").make_doc(text)
            ],
        }
    )


@pytest.mark.parametrize("markup", ["[Goodbye](concept:hello)", "[She](concept:he)", "[he was](concept:be)"])
def test_literal_targets_require_their_actual_surface(inventory, markup):
    result = validate_material_derivation(inventory, markup)
    assert "literal_surface_mismatch" in {i.code for i in result.issues}


@pytest.mark.parametrize("surface", ["he is", "She is"])
def test_declared_literal_alternatives_remain_valid(inventory, surface):
    assert not validate_material_derivation(inventory, f"[{surface}](concept:be)").issues


@pytest.mark.parametrize("lemma", ["cafe", "café"])
def test_inflections_of_declared_lexical_alternatives_share_one_concept(source, lemma):
    noun = next(group for group in source.concept_sets if group.name == "Noun")
    noun.concepts.append(noun.concepts[0].model_copy(update={"id": "cafe", "text": "cafe/café", "sense": "a small restaurant"}))
    inventory = source.compile()
    text = lemma + "s"
    token = {"lemma": lemma, "pos": "NOUN", "morphology": {"Number": "Plur"}, "dependency": "ROOT", "head_start": 0}
    analysis = facts(text, **{text: token})
    selected = f"[[{text}](concept:cafe)](concept:plural)"
    assert not validate_material_derivation(inventory, selected, analysis=analysis).issues
    assert any(not candidate.issues for candidate in propose_material_annotations(inventory, text, analysis=analysis).candidates)
    wrong = facts(text, **{text: {**token, "lemma": "map"}})
    assert "lexical_lemma_mismatch" in {i.code for i in validate_material_derivation(inventory, selected, analysis=wrong).issues}


@pytest.mark.parametrize(
    "markup,text,analysis",
    [
        (
            "[[tickets](concept:map)](concept:plural)",
            "tickets",
            {"tickets": {"lemma": "ticket", "pos": "NOUN", "morphology": {"Number": "Plur"}}},
        ),
        (
            "[he [runs](concept:live)](concept:third)",
            "he runs",
            {"runs": {"lemma": "run", "pos": "VERB", "morphology": {"VerbForm": "Fin"}}},
        ),
    ],
)
def test_productive_morphology_cannot_waive_a_different_lemma(inventory, markup, text, analysis):
    result = validate_material_derivation(inventory, markup, analysis=facts(text, **analysis))
    assert "lexical_lemma_mismatch" in {i.code for i in result.issues}


def test_explicit_irregular_identity_and_correct_productive_forms_remain_valid(inventory):
    for markup, text, analysis in [
        (
            "[[tickets](concept:ticket)](concept:plural)",
            "tickets",
            {"tickets": {"lemma": "ticket", "pos": "NOUN", "morphology": {"Number": "Plur"}}},
        ),
        (
            "[[people](concept:person)](concept:people)",
            "people",
            {"people": {"lemma": "people", "pos": "NOUN", "morphology": {"Number": "Plur"}}},
        ),
    ]:
        result = validate_template(inventory, markup, analysis=facts(text, **analysis))
        assert not result.issues
        assert not result.unchecked_checks


@pytest.mark.parametrize("token", [
    None,
    {"pos": "NOUN", "morphology": {"Number": "Plur"}},
    {"lemma": "ticket", "pos": "NOUN"},
    {"lemma": "ticket", "pos": "NOUN", "morphology": {"Gender": "Fem"}},
    {"lemma": "ticket", "pos": "VERB", "morphology": {"VerbForm": "Fin"}},
])
def test_inflected_word_stays_unchecked_without_matching_form_evidence(inventory, token):
    analysis = facts("tickets", tickets=token) if token is not None else None
    result = validate_template(inventory, "[[tickets](concept:ticket)](concept:plural)", analysis=analysis)
    assert "word_form_unchecked" in {check.code for check in result.unchecked_checks}


def test_inflection_evidence_is_specific_to_the_annotated_span(inventory):
    analysis = facts("tickets tickets", tickets={"lemma": "ticket", "pos": "NOUN", "morphology": {"Number": "Plur"}})
    analysis.tokens[1] = analysis.tokens[1].model_copy(update={"lemma": None})
    noun = "[[tickets](concept:ticket)](concept:plural)"
    result = validate_template(inventory, f"{noun} {noun}", analysis=analysis)
    assert not result.issues
    assert [check.code for check in result.unchecked_checks] == ["word_form_unchecked"]


def test_lexical_evidence_does_not_grant_a_morphology_license(inventory):
    analysis = facts("tickets", tickets={"lemma": "ticket", "pos": "NOUN", "morphology": {"Number": "Plur"}})
    bare = validate_template(inventory, "[tickets](concept:ticket)", analysis=analysis)
    assert "unlicensed_plural_realization" in {issue.code for issue in bare.issues}
    analysis = facts("runs", runs={"lemma": "run", "pos": "VERB", "morphology": {"VerbForm": "Fin"}})
    bare = validate_template(inventory, "[runs](concept:run)", analysis=analysis)
    assert "unlicensed_verb_realization" in {issue.code for issue in bare.issues}


def test_inflection_evidence_and_agreement_are_independent(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Agreement", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "agrees", "text": "he <Verb, form=finite, person=3>"}],
    }))
    inventory = source.compile()
    annotation = "[he [runs](concept:run)](concept:agrees)"

    def validate(**features):
        analysis = facts("he runs", runs={"lemma": "run", "pos": "VERB", "morphology": {"VerbForm": "Fin", **features}})
        return validate_template(inventory, annotation, analysis=analysis)

    correct = validate(Person="3")
    assert not correct.issues and not correct.unchecked_checks
    assert "feature_mismatch" in {issue.code for issue in validate(Person="1").issues}
    assert [(check.code, check.feature) for check in validate().unchecked_checks] == [("feature_unchecked", "person")]


def test_supplied_initial_sound_is_checked_without_guessing_from_spelling(inventory):
    result = validate_material_derivation(
        inventory,
        "[a [engineer](concept:engineer)](concept:a)",
        analysis=facts(
            "a engineer",
            engineer={"lemma": "engineer", "pos": "NOUN", "morphology": {"InitialSound": "vowel"}},
        ),
    )
    assert "feature_mismatch" in {i.code for i in result.issues}


def test_structural_filler_has_no_concept_or_teaching_obligation(source):
    source.concept_sets.append(CourseConceptSetInput(name="Combined", templates=["<Noun> <Noun>"]))
    forms = next(g for g in source.concept_sets if g.name == "Forms")
    forms.concepts.append(SkillConceptInput(kind="skill", id="echo", text="<Combined>?"))
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    available = {graph.resolve_ref(x) for x in ("echo", "ticket", "map")}
    proposed = match_template(inventory, "ticket map?", prepared=available)
    assert proposed.candidates  # Alternative segmentations are retained for review.
    candidate = proposed.candidates[0]
    assert not candidate.issues
    assert set(candidate.concept_refs) == available
    assert "structure:" not in candidate.annotated_text
    assert set(candidate.preparation_refs) == available
    assert not validate_template(inventory, candidate.annotated_text, prepared=available).issues
    missing = validate_template(inventory, candidate.annotated_text, prepared=available - {graph.resolve_ref("map")})
    assert "unprepared_concept" in {i.code for i in missing.issues}


def test_structural_specialization_still_checks_each_constituent(source):
    source.concept_sets.extend(
        [
            CourseConceptSetInput(name="Combined", templates=["<Noun> <Noun>"]),
            CourseConceptSetInput(name="OnlyTicket", concepts=["concept:ticket"]),
            CourseConceptSetInput.model_validate(
                {"name": "Restricted", "concept_sets": [{"name": "Combined", "slots": {"Noun": "OnlyTicket"}}]}
            ),
        ]
    )
    next(g for g in source.concept_sets if g.name == "Forms").concepts.append(
        SkillConceptInput(kind="skill", id="echo", text="<Restricted>?")
    )
    result = validate_material_derivation(source.compile(), "[[ticket](concept:ticket) [map](concept:map)?](concept:echo)")
    assert "provider_mismatch" in {i.code for i in result.issues}
    assert propose_material_annotations(source.compile(), "ticket ticket?").candidates


def test_expression_can_precede_its_fixed_component_analysis(source):
    expression = next(g for g in source.concept_sets if g.name == "Greetings").concepts[0]
    expression.text = "hello ticket"
    expression.decomposition = "hello [ticket](concept:ticket)"
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    target = graph.resolve_ref("hello")
    choice = validate_material_derivation(inventory, "[hello ticket](concept:hello)", prepared={target}, required={target})
    assert not choice.issues
    assert graph.resolve_ref("ticket") in choice.concept_refs
    assert choice.preparation_refs == [target]
    assert material_preparation_refs(inventory, "[hello ticket](concept:hello)") == {target}
    # A variable slot is different: its selected filler must be prepared.
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Greeting frame", "kind": "skill", "skill": {"type": "construction", "name": "Greeting frame"},
        "concepts": [{"id": "hello-frame", "text": "hello <Noun>"}],
    }))
    inventory = source.compile()
    target = ProviderGraph(inventory).resolve_ref("hello-frame")
    choice = validate_material_derivation(inventory, "[hello [ticket](concept:ticket)](concept:hello-frame)", prepared={target})
    assert "unprepared_concept" in {i.code for i in choice.issues}


def test_prerequisite_is_a_prior_teaching_gate_not_a_joint_introduction(source, tmp_path, monkeypatch):
    nouns = next(g for g in source.concept_sets if g.name == "Noun")
    source.concept_sets.append(type(nouns)(name="Prerequisite words", concepts=["concept:ticket"]))
    next(g for g in source.concept_sets if g.name == "Greetings").prerequisites = ["Prerequisite words"]
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    hello, ticket = (graph.resolve_ref(x) for x in ("hello", "ticket"))
    joint = validate_material_derivation(
        inventory, "[hello](concept:hello) [ticket](concept:ticket)", prepared={hello, ticket}, required={hello, ticket}
    )
    assert "untaught_prerequisite" in {i.code for i in joint.issues}
    previous = validate_material_derivation(
        inventory, "[hello](concept:hello)", prepared={hello, ticket}, required={hello}, previously_taught={ticket}
    )
    assert not previous.issues

    def lesson(order):
        exercises = [
            {"type": "presentation", "id": ref, "text": text, "annotated_text": f"[{text}]({ref})", "presentation_concepts": [ref]}
            for ref, text in order
        ]
        document = TaskDocument.model_validate(
            {
                "task": "test.task",
                "outcome": "greet",
                "lessons": [{"type": "core", "title": "hello", "concepts": [hello, ticket], "exercises": exercises}],
            }
        )
        return TaskSource(task_id=document.task, index=1, path=Path("/nonexistent/task.yaml"), document=document)

    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("test", "Test", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "test")
    apply_replace_construction_inventory("test", "main", source, course_authoring_content_hash(workspace.course_dir))
    context = workspace.focus_view.context()
    # Both authored orders have the same valid resolved teaching order.
    assert not prerequisite_issues(context, [lesson([(hello, "hello"), (ticket, "ticket")])], set())
    assert not prerequisite_issues(context, [lesson([(ticket, "ticket"), (hello, "hello")])], set())
    jointly = lesson([(hello, "hello"), (ticket, "ticket")])
    first = jointly.document.lessons[0].exercises[0]
    first.text = "hello ticket"
    first.annotated_text = f"[hello]({hello}) [ticket]({ticket})"
    first.presentation_concepts.append(ticket)
    jointly.document.lessons[0].exercises = [first]
    assert not prerequisite_issues(context, [jointly], set())
    # The lexical fallback teaches ticket independently before the joint source;
    # the source cannot satisfy its own prerequisite merely by naming ticket.
    compiled = compile_task_export(context, jointly)
    assert compiled.teaching_plan.resolution.units[0].introduced_refs == (ticket,)


def test_old_prerequisite_spelling_reads_but_only_new_spelling_is_authored():
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "en",
            "concept_sets": [
                {"name": "Base"},
                {"name": "Later", "depends_on": ["Base"]},
            ],
        }
    )
    assert source.concept_sets[1].prerequisites == ["Base"]
    data = course_inventory_authoring_payload(source)
    assert data["concept_sets"][1]["prerequisites"] == ["Base"]
    assert "depends_on" not in str(data)


def test_new_contracts_cannot_be_silently_dropped_by_jetway_export(inventory):
    payload = course_inventory_payload(SimpleNamespace(target_inventory=inventory))
    assert payload["concept_sets"]
    exported_skills = [c for s in payload["skills"] for c in s["concepts"]]
    assert exported_skills


def test_chunk_first_survives_normal_validation_compilation_and_saved_choice(source, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("test", "Test", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "test")
    expression = next(g for g in source.concept_sets if g.name == "Greetings").concepts[0]
    expression.text = "hello ticket"
    expression.decomposition = "hello [ticket](concept:ticket)"
    apply_replace_construction_inventory("test", "main", source, course_authoring_content_hash(workspace.course_dir))
    graph = ProviderGraph(source.compile())
    refs = [graph.resolve_ref(x) for x in ("hello", "he", "she", "be")]
    workspace.apply(
        CreateTaskOp(
            task_id="test.greet",
            outcome="greet a person",
            lessons=(
                {
                    "type": "core",
                    "title": "Greetings",
                    "concepts": refs,
                    "exercises": [
                        {"type": "presentation", "id": "CHUNK", "text": "hello ticket", "presentation_concepts": [refs[0]]},
                        {
                            "type": "presentation",
                            "id": "HE",
                            "text": "he is",
                            "annotated_text": "[[he](concept:he) is](concept:be)",
                            "presentation_concepts": refs[1::2],
                        },
                        {
                            "type": "presentation",
                            "id": "SHE",
                            "text": "she",
                            "annotated_text": "[she](concept:she)",
                            "presentation_concepts": [refs[2]],
                        },
                    ],
                },
            ),
        )
    )
    apply_choose_material_annotation(
        "test", "main", "test.greet", "core", "CHUNK", "[hello ticket](concept:hello)", course_authoring_content_hash(workspace.course_dir)
    )
    compiled = compile_level_export(workspace.focus_view.level_dir)
    resolution = resolve_task_introduction_units(compiled.tasks[0])
    assert not resolution.unresolved_refs
    _, issues, _ = collect_level_validation_issues(workspace.focus_view.level_dir, "all")
    assert not [
        i
        for i in issues
        if i.rule in {"task-concept-unowned-use", "task-lesson-introduction-order"}
        or i.rule.startswith("task-derivation-")
        and i.severity == "ERROR"
    ]
    source.concept_sets.append(CourseConceptSetInput(name="Required first", concepts=["concept:ticket"]))
    next(g for g in source.concept_sets if g.name == "Greetings").prerequisites = ["Required first"]
    apply_replace_construction_inventory("test", "main", source, course_authoring_content_hash(workspace.course_dir))
    with pytest.raises(OperationError, match="untaught_prerequisite"):
        apply_choose_material_annotation(
            "test",
            "main",
            "test.greet",
            "core",
            "CHUNK",
            "[hello ticket](concept:hello)",
            course_authoring_content_hash(workspace.course_dir),
        )


def test_declared_components_supply_later_joint_teaching_without_duplicate_markup(source, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("test", "Test", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "test")
    for group in source.concept_sets:
        for concept in group.concepts:
            if not isinstance(concept, str) and concept.id == "be":
                concept.decomposition = "[he](concept:he)/[she](concept:she) is"
    apply_replace_construction_inventory("test", "main", source, course_authoring_content_hash(workspace.course_dir))
    graph = ProviderGraph(source.compile())
    for index, target in enumerate(("be", "he", "she")):
        ref = graph.resolve_ref(target)
        workspace.apply(CreateTaskOp(task_id=f"test.t{index}", outcome="Recognize the subject form.", lessons=({
            "type": "core", "title": "He is", "concepts": [ref], "exercises": [{
                "type": "presentation", "id": f"P{index}", "text": "He is", "annotated_text": "[He is](concept:be)",
                "presentation_concepts": [ref], "explanation": "Identify the subject and form.",
            }],
        },)))
    compiled = compile_level_export(workspace.focus_level_dir)
    assert not resolve_task_introduction_units(compiled.tasks[1]).unresolved_refs
    assert compiled.tasks[1].concepts[0].sources[0].surface == "He"
    # The other citation alternative was not realized in this example.
    assert resolve_task_introduction_units(compiled.tasks[2]).unresolved_refs == (graph.resolve_ref("she"),)


@pytest.mark.parametrize("template, message", [
    ("<Noun> and <Noun>", "literal words require declared Concept decomposition"),
    ("<Noun>", "at least two represented parts"),
    ("“<Noun>“", "at least two represented parts"),
])
def test_structure_cannot_hide_new_teaching_language(source, template, message):
    source.concept_sets.append(CourseConceptSetInput(name="Combination", templates=[template]))
    with pytest.raises(ValueError, match=message):
        source.compile()


def test_attachment_literal_requires_preparation_even_inside_a_concept(source):
    source.concept_sets.extend([
        CourseConceptSetInput(name="Response", templates=[{
            "text": "hello, <Noun>",
            "decomposition": "[hello](concept:hello), <Noun>",
        }]),
        CourseConceptSetInput.model_validate({
            "name": "Quotations", "kind": "skill", "skill": {"type": "construction", "name": "Quotations"},
            "concepts": [{"id": "quote", "text": "say <Response>", "sense": "request repetition"}],
        }),
    ])
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    quote, ticket, hello = (graph.resolve_ref(ref) for ref in ("quote", "ticket", "hello"))
    annotation = "[say [hello](concept:hello), [ticket](concept:ticket)](concept:quote)"
    blocked = validate_template(inventory, annotation, prepared={quote, ticket})
    assert any(issue.code == "unprepared_concept" and hello in issue.message for issue in blocked.issues)
    valid = validate_template(inventory, annotation, prepared={quote, ticket, hello})
    assert not valid.issues
    assert hello in valid.preparation_refs
    matches = match_template(inventory, "say hello, ticket", prepared={quote, ticket, hello})
    assert matches.state == "unique"
    assert "[hello]" in matches.candidates[0].annotated_text


@pytest.mark.parametrize("template, message", [
    ({"text": "hello, <Noun>", "decomposition": "[hello](concept:hello) <Noun>"}, "render exactly"),
    ({"text": "hello, <Noun>", "decomposition": "[hello](concept:missing), <Noun>"}, "Unknown"),
    ({"text": "hello, <Noun>", "decomposition": "hello, [<Noun>](concept:ticket)"}, "placeholder"),
    ({"text": "hello there, <Noun>", "decomposition": "[hello](concept:hello) there, <Noun>"}, "literal words"),
])
def test_attachment_decomposition_is_checked(source, template, message):
    source.concept_sets.append(CourseConceptSetInput(name="Response", templates=[template]))
    with pytest.raises(ValueError, match=message):
        source.compile()


def test_structural_template_records_roundtrip_and_accept_legacy_strings(source):
    source.concept_sets.append(CourseConceptSetInput(name="Combination", templates=["<Noun> <Noun>"]))
    payload = course_inventory_authoring_payload(source)
    assert payload["concept_sets"][-1]["templates"] == [{"text": "<Noun> <Noun>"}]
    restored = CourseInventoryAuthoringSource.model_validate(payload)
    assert restored.compile().concept_sets[-1].templates[0].text == "<Noun> <Noun>"


def test_template_identity_change_cascades_task_refs_with_revision_check(source, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    create_course("test", "Test", "en", "en", level="main")
    workspace = CourseWorkspace(tmp_path / "test")
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Requests", "kind": "skill", "skill": {"type": "construction", "name": "Requests"},
        "concepts": [{"id": "request", "text": "<Noun>, hello", "sense": "request an item"}],
    }))
    apply_replace_construction_inventory("test", "main", source, course_authoring_content_hash(workspace.course_dir))
    original = ProviderGraph(source.compile()).resolve_ref("request")
    workspace.apply(CreateTaskOp(task_id="test.request", outcome="request an item", lessons=({
        "type": "core", "title": "Request", "concepts": [original],
        "exercises": [{"type": "utterance", "id": "REQUEST", "text": "ticket, hello",
                       "annotated_text": f"[[ticket](concept:ticket), hello]({original})"}],
    },)))
    revision = course_authoring_content_hash(workspace.course_dir)
    source.concept_sets.append(CourseConceptSetInput(name="RequestItem", concept_sets=[{"name": "Noun"}]))
    next(group for group in source.concept_sets if group.name == "Requests").concepts[0].text = "<RequestItem>, hello"
    replacement = ProviderGraph(source.compile()).resolve_ref("request")
    assert original != replacement
    result = apply_replace_construction_inventory("test", "main", source, revision, reference_replacements=[
        TargetReferenceReplacement(from_ref="concept:request", to_ref="concept:request"),
    ])
    assert result.changed
    document = workspace.focus_view.repository().load_task_file_document("test.request")
    assert [declaration.ref for declaration in document.lessons[0].concepts] == [replacement]
    assert f"]({replacement})" in document.exercises[0].annotated_text
    with pytest.raises(OperationError):
        apply_replace_construction_inventory("test", "main", source, revision)


def test_german_structural_body_preserves_case_and_preparation_checks():
    root = Path(__file__).resolve().parents[1] / "tests/fixtures/courses/construction-relative-pilot"
    workspace = CourseWorkspace(root)
    inventory = load_inventory(root).compile()
    graph = ProviderGraph(inventory)
    with pytest.raises(ValueError, match="Unknown"):
        graph.resolve_ref("body")
    exercise = next(
        e
        for e in workspace.focus_view.repository().load_task_file_document("construction-relative-pilot.identify").exercises
        if e.id == "RELATIVE"
    )
    saved_facts = material_context(workspace, MaterialAddress(level=workspace.focus,
        task_id="construction-relative-pilot.identify", lesson_type="core", exercise_id="RELATIVE")).facts.analysis
    assert saved_facts is not None
    valid = validate_template(inventory, exercise.annotated_text, analysis=saved_facts, prepared=set(graph.concepts))
    assert not valid.issues
    assert all(ref.startswith("concept:") for ref in valid.concept_refs)
    facts = saved_facts.model_copy(deep=True)
    next(t for t in facts.tokens if t.text == "Anna").morphology["Case"] = "Nom"
    invalid = validate_template(inventory, exercise.annotated_text, analysis=facts)
    assert "feature_mismatch" in {i.code for i in invalid.issues}
    unavailable = validate_template(
        inventory, exercise.annotated_text, analysis=saved_facts, prepared=set(graph.concepts) - {graph.resolve_ref("finite")}
    )
    assert "unprepared_concept" in {i.code for i in unavailable.issues}


def test_activity_work_is_not_a_countable_person_provider():
    inventory = load_inventory(Path(__file__).resolve().parents[1] / "tests/fixtures/courses/construction-pilot").compile()
    graph = ProviderGraph(inventory)
    for name in ("CountNoun", "PersonNoun"):
        members = {graph.concepts[c.ref].text for c in graph.candidates(name)}
        assert "work" not in members
        assert "teacher" in members


def test_empty_and_structural_prerequisite_sets_are_not_vacuous_teaching_gates(source):
    source.concept_sets.append(CourseConceptSetInput(name="Empty"))
    greetings = next(g for g in source.concept_sets if g.name == "Greetings")
    greetings.prerequisites = ["Empty"]
    with pytest.raises(ValueError, match="at least one Concept target"):
        source.compile()
    source.concept_sets[-1].templates = ["<Noun> <Noun>"]
    with pytest.raises(ValueError, match="at least one Concept target"):
        source.compile()
    greetings.prerequisites = []
    source.concept_sets[-1].prerequisites = ["Noun"]
    with pytest.raises(ValueError, match="owned Concept targets"):
        source.compile()


def test_additional_membership_keeps_its_own_provider_and_preparation_contract(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Bare verb", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "bare-verb", "text": "<Verb>"}],
    }))
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    occurrence = ConceptOccurrence.model_validate({
        "concept_ref": "concept:bare-verb", "segments": [{"start": 0, "end": 3, "text": "run"}],
    })
    prepared = {graph.resolve_ref("run")}
    annotation = "[run](concept:run)"
    blocked = validate_material_derivation(inventory, annotation, prepared=prepared, concept_occurrences=(occurrence,))
    assert "unprepared_concept" in {issue.code for issue in blocked.issues}
    prepared.add(graph.resolve_ref("bare-verb"))
    valid = validate_material_derivation(inventory, annotation, prepared=prepared, concept_occurrences=(occurrence,),
        required={"concept:bare-verb"})
    assert not valid.issues
    assert graph.resolve_ref("bare-verb") in valid.preparation_refs
    wrong = occurrence.model_copy(update={"segments": [occurrence.segments[0].model_copy(update={"end": 6, "text": "ticket"})]})
    invalid = validate_material_derivation(inventory, "[ticket](concept:ticket)", concept_occurrences=(wrong,))
    assert "provider_mismatch" in {issue.code for issue in invalid.issues}


def test_discontinuous_membership_retains_source_morphology_and_realization_license(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Interrupted sentence", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "interrupted", "text": "he hello <Verb, form=finite>"}],
    }))
    inventory = source.compile()
    analysis = facts("he hello runs", runs={"lemma": "run", "pos": "VERB", "morphology": {"VerbForm": "Fin"}})
    occurrence = ConceptOccurrence.model_validate({
        "concept_ref": "concept:third", "segments": [
            {"start": 0, "end": 2, "text": "he"}, {"start": 9, "end": 13, "text": "runs"},
        ],
    })
    annotation = "[he hello [runs](concept:run)](concept:interrupted)"
    valid = validate_template(inventory, annotation, analysis=analysis, concept_occurrences=(occurrence,))
    assert not valid.issues
    incorrect = analysis.model_copy(deep=True)
    incorrect.tokens[-1].morphology["VerbForm"] = "Inf"
    invalid = validate_template(inventory, annotation, analysis=incorrect, concept_occurrences=(occurrence,))
    assert "feature_mismatch" in {issue.code for issue in invalid.issues}
    proposed = match_template(inventory, analysis.text, analysis=analysis, concept_occurrences=(occurrence,))
    assert proposed.candidates
    assert all(ProviderGraph(inventory).resolve_ref("third") in candidate.concept_refs for candidate in proposed.candidates if not candidate.issues)


def test_projection_rejects_partial_linguistic_tokens_and_preserves_source_facts():
    analysis = facts("he hello runs", runs={"lemma": "run", "pos": "VERB", "morphology": {"VerbForm": "Fin"}})
    projected = project_analysis(analysis, "he runs", (0, 1, None, 9, 10, 11, 12))
    assert projected.tokens[-1].lemma == "run"
    assert projected.tokens[-1].morphology == {"VerbForm": "Fin"}
    assert projected.tokens[-1].start == 3
    assert analysis.tokens[-1].start == 9
    with pytest.raises(ValueError, match="splits a linguistic token"):
        project_analysis(analysis, "run", (9, 10, 11))


def test_cannot_template_matches_spacy_split_tokens_without_an_override(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Negative ability", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "cannot", "text": "cannot <Verb>"}],
    }))
    analysis = LinguisticAnalysis.model_validate({"text": "cannot run", "tokens": [
        {"text": "can", "start": 0, "end": 3, "lemma": "can", "pos": "AUX"},
        {"text": "not", "start": 3, "end": 6, "lemma": "not", "pos": "PART"},
        {"text": "run", "start": 7, "end": 10, "lemma": "run", "pos": "VERB"},
    ]})
    proposal = match_template(source.compile(), analysis.text, analysis=analysis)
    assert proposal.state == "unique"
    assert not proposal.candidates[0].issues
    assert not validate_template(source.compile(), proposal.candidates[0].annotated_text, analysis=analysis).issues


@pytest.mark.parametrize("surface", ["I run in Paris.", "the red ticket", "a map"])
@pytest.mark.parametrize("with_facts", [False, True])
def test_lexical_override_cannot_absorb_additional_words(inventory, surface, with_facts):
    result = validate_material_derivation(
        inventory, f"[{surface}](concept:run)", analysis=facts(surface) if with_facts else None,
    )
    assert "lexical_span_mismatch" in {issue.code for issue in result.issues}


@pytest.mark.parametrize("language,text,surface,lemmas", [
    ("en", "credit card", "credit cards", {"cards": "card"}),
    ("fr", "pomme de terre", "pommes de terre", {"pommes": "pomme"}),
    ("de", "der Hund", "den Hund", {"den": "der"}),
])
def test_complete_multiword_lexical_realizations_remain_valid(language, text, surface, lemmas):
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "words", "language": language, "concept_sets": [
            {"name": "Words", "kind": "lexical", "concepts": [{"id": "word", "text": text, "sense": "the intended sense"}]},
        ],
    })
    supplied = facts(surface, **{word: {"lemma": lemma} for word, lemma in lemmas.items()})
    assert not validate_template(source.compile(), f"[{surface}](concept:word)", analysis=supplied).issues
    wrong = surface.rsplit(" ", 1)[0] + " water"
    bad = validate_template(source.compile(), f"[{wrong}](concept:word)", analysis=facts(wrong, water={"lemma": "water"}))
    assert "lexical_lemma_mismatch" in {issue.code for issue in bad.issues}


def test_explicit_multiword_lexical_realization_can_change_token_count(source):
    source.concept_sets.extend([
        CourseConceptSetInput.model_validate({"name": "Ability", "kind": "lexical", "concepts": [
            {"id": "be-able", "text": "be able to", "sense": "have the ability to"},
        ]}),
        CourseConceptSetInput.model_validate({"name": "Ability form", "kind": "skill", "skill": {"type": "morphology"},
            "concepts": [{"id": "can", "text": "can", "realizes_concept": "be-able", "decomposition": "[can](concept:be-able)"}]}),
    ])
    assert not validate_material_derivation(source.compile(), "[[can](concept:be-able)](concept:can)").issues


@pytest.mark.parametrize("surface,lemma,kind,feature", [
    ("had", "have", "VERB", {"Tense": "Past", "VerbForm": "Fin"}),
    ("waits", "wait", "VERB", {}),
    ("children", "child", "NOUN", {"Number": "Plur"}),
])
def test_known_irregular_forms_conflict_with_regular_contracts(source, surface, lemma, kind, feature):
    provider = "Verb" if kind == "VERB" else "Noun"
    group = next(group for group in source.concept_sets if group.name == provider)
    group.concepts.append(type(group.concepts[0]).model_validate(
        {"kind": "lexical", "id": lemma, "text": lemma, "sense": lemma, "pos": kind.lower()}))
    constraints = "form=finite, tense=past, past_class=regular_ed" if kind == "VERB" else "number=plural, plural_class=regular_s"
    source.concept_sets.append(CourseConceptSetInput.model_validate({"name": "Regular", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "regular", "text": f"<{provider}, {constraints}>"}]}))
    markup = f"[[{surface}](concept:{lemma})](concept:regular)"
    result = validate_template(source.compile(), markup, analysis=facts(surface, **{
        surface: {"lemma": lemma, "pos": kind, "morphology": feature}}))
    assert "feature_mismatch" in {issue.code for issue in result.issues}
    partial = validate_template(source.compile(), markup, analysis=facts(surface, **{
        surface: {"pos": kind, "morphology": feature}}))
    assert not partial.issues and any("class=" in reason for reason in partial.unchecked)


@pytest.mark.parametrize("surface,lemma,expected", [
    ("DROPPED", "drop", "doubled_consonant"),
    ("invited", "invite", "final_e"),
    ("studied", "study", "consonant_y"),
    ("played", "play", "regular_ed"),
    ("bought", "buy", "other"),
])
def test_regular_past_classes_use_the_observed_lemma(surface, lemma, expected):
    from openl2.courses.construction_matching import english_past_class

    assert english_past_class(surface, lemma) == expected


@pytest.mark.parametrize("surface,lemma,expected", [
    ("buses", "bus", "regular_es"),
    ("bottles", "bottle", "regular_s"),
    ("CITIES", "city", "consonant_y"),
    ("keys", "key", "regular_s"),
    ("children", "child", "other"),
])
def test_regular_plural_classes_use_the_observed_lemma(surface, lemma, expected):
    from openl2.courses.construction_matching import english_plural_class

    assert english_plural_class(surface, lemma) == expected


@pytest.mark.parametrize("language,word,tense", [("en", "put", "Past"), ("fr", "finit", "Pres"), ("de", "arbeitet", "Pres")])
def test_explicit_finite_facts_survive_lemma_equality(language, word, tense):
    source = CourseInventoryAuthoringSource.model_validate({"course": "forms", "language": language, "concept_sets": [
        {"name": "Verb", "kind": "lexical", "concepts": [{"id": "verb", "text": word, "sense": "the action", "pos": "verb"}]},
        {"name": "Finite", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [
            {"id": "finite", "text": "<Verb, form=finite, tense=" + ("past" if tense == "Past" else "present") + ">"}]},
    ]})
    result = validate_material_derivation(source.compile(), f"[[{word}](concept:verb)](concept:finite)",
        analysis=facts(word, **{word: {"lemma": word, "pos": "VERB", "morphology": {"VerbForm": "Fin", "Tense": tense}}}))
    assert not result.issues


def test_bare_english_present_uses_authored_base_when_lemma_is_missing(source):
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Base", "kind": "skill", "skill": {"type": "syntax"},
        "concepts": [{"id": "base", "text": "<Verb, form=base>"}],
    }))
    result = validate_material_derivation(source.compile(), "[[run](concept:run)](concept:base)",
        analysis=facts("run", run={"pos": "VERB", "morphology": {"VerbForm": "Fin", "Tense": "Pres"}}))
    assert not result.issues


def test_compound_noun_matches_its_inflected_head_and_requires_the_plural(source):
    nouns = next(group for group in source.concept_sets if group.name == "Noun")
    nouns.concepts.extend(CourseConceptSetInput.model_validate({
        "name": "Facilities", "kind": "lexical",
        "concepts": [{"id": "changing-room", "text": "changing room", "sense": "a room to try on clothes", "pos": "noun"}],
    }).concepts)
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    room = graph.resolve_ref("changing-room")
    plural = graph.resolve_ref("plural")

    def readings(modifier, prepared, *, attached=True):
        text = f"{modifier} rooms"
        head = len(modifier) + 1
        analysis = facts(text, **{
            modifier: {"pos": "VERB", "lemma": "change", "dependency": "amod" if attached else "ROOT",
                       "head_start": head if attached else 0},
            "rooms": {"pos": "NOUN", "lemma": "room", "dependency": "ROOT", "head_start": head,
                      "morphology": {"Number": "Plur"}},
        })
        result = propose_material_annotations(inventory, text, analysis=analysis, prepared=prepared)
        return [c for c in result.candidates if room in c.concept_refs and not c.issues]

    valid = readings("changing", {room, plural})
    assert any(plural in c.concept_refs for c in valid)
    assert not any(check.code == "word_form_unchecked" for c in valid for check in c.unchecked_checks)
    assert not readings("changing", {room})
    assert not readings("changed", {room, plural})
    assert not readings("changing", {room, plural}, attached=False)


def test_phrasal_verb_matches_inflected_head_with_attached_particle(source):
    verbs = next(group for group in source.concept_sets if group.name == "Verb")
    verbs.concepts.extend(CourseConceptSetInput.model_validate({
        "name": "Actions", "kind": "lexical",
        "concepts": [{"id": "pick-up", "text": "pick up", "sense": "lift something", "pos": "verb"}],
    }).concepts)
    forms = next(group for group in source.concept_sets if group.name == "Forms")
    forms.concepts.extend(CourseConceptSetInput.model_validate({
        "name": "Past", "kind": "skill", "skill": {"type": "morphology"},
        "concepts": [{"id": "past", "text": "<Verb, form=finite, tense=past>"}],
    }).concepts)
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    verb, past = (graph.resolve_ref(ref) for ref in ("pick-up", "past"))

    def readings(particle, relation, prepared):
        text = f"picked {particle}"
        analysis = facts(text, **{
            "picked": {"pos": "VERB", "lemma": "pick", "morphology": {"VerbForm": "Fin", "Tense": "Past"},
                       "dependency": "ROOT", "head_start": 0},
            particle: {"pos": "ADP", "dependency": relation, "head_start": 0},
        })
        result = propose_material_annotations(inventory, text, analysis=analysis, prepared=prepared)
        return [c for c in result.candidates if verb in c.concept_refs and not c.issues]

    valid = readings("up", "prt", {verb, past})
    assert any(past in c.concept_refs for c in valid)
    assert not any(check.code == "word_form_unchecked" for c in valid for check in c.unchecked_checks)
    assert not readings("up", "prt", {verb})
    assert not readings("up", "prep", {verb, past})
    assert not readings("out", "prt", {verb, past})

    markup = "[picked up](concept:pick-up)"
    for relation, morphology, checked in [
        ("compound:prt", {"VerbForm": "Part"}, True),
        ("compound:prt", {}, False),
        ("prep", {"VerbForm": "Part"}, False),
    ]:
        analysis = facts("picked up",
            picked={"pos": "VERB", "lemma": "pick", "morphology": morphology, "dependency": "root", "head_start": 0},
            up={"pos": "ADP", "dependency": relation, "head_start": 0})
        result = validate_template(inventory, markup, analysis=analysis)
        assert ("word_form_unchecked" not in {c.code for c in result.unchecked_checks}) == checked


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_decomposed_clock_expression_preserves_the_source_apostrophe(source, apostrophe):
    source.concept_sets.extend(CourseConceptSetInput.model_validate(group) for group in [
        {"name": "Hour", "kind": "lexical", "concepts": [{"id": "seven", "text": "seven", "sense": "the number seven"}]},
        {"name": "Clock", "kind": "communicative_expression", "concepts": [
            {"id": "oclock", "text": "o'clock", "sense": "on the hour"},
        ]},
        {"name": "Clock hour", "kind": "skill", "skill": {"type": "construction", "name": "Clock hour"}, "concepts": [
            {"id": "time", "text": "<Hour> o'clock", "sense": "a clock hour",
             "decomposition": "<Hour> [o'clock](concept:oclock)",
             "hour": "<Hour>", "clock": "o'clock", "pattern": "clock -[nummod]-> hour"},
        ]},
    ])
    inventory = source.compile()
    markup = f"[[seven](concept:seven) o{apostrophe}clock](concept:time)"
    clock = f"o{apostrophe}clock"
    analysis = facts(f"seven {clock}", **{
        "seven": {"pos": "NUM", "dependency": "nummod", "head_start": 6},
        clock: {"pos": "NOUN", "dependency": "ROOT", "head_start": 6},
    })
    result = validate_material_derivation(inventory, markup, analysis=analysis)
    assert not result.issues
    assert ProviderGraph(inventory).resolve_ref("oclock") in result.concept_refs


def test_split_english_particle_requires_its_lexeme_and_word_order(source):
    source.concept_sets.extend(CourseConceptSetInput.model_validate(group) for group in [
        {"name": "Separable", "kind": "lexical", "concepts": [
            {"id": "pick-up", "text": "pick up", "sense": "lift an item", "pos": "verb"}]},
        {"name": "Head", "concept_sets": [{"name": "Separable"}, {"name": "Past separated head"}]},
        {"name": "Past separated head", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [
            {"id": "past-particle-verb", "text": "<Separable, form=finite, tense=past, past_class=regular_ed>"}]},
        {"name": "Particle", "concept_sets": [{"name": "Separable"}]},
        {"name": "Object", "kind": "lexical", "concepts": [
            {"id": "it", "text": "it", "sense": "previously mentioned item", "pos": "pronoun"}]},
        {"name": "Beneficiary", "kind": "lexical", "concepts": [
            {"id": "her", "text": "her", "sense": "the woman mentioned", "pos": "pronoun"}]},
        {"name": "For a person", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [
            {"id": "benefit", "text": "for <Beneficiary>",
             "pattern": "action -[prep]-> marker; marker -[pobj]-> person; marker < person",
             "roles": {"action": "<Separable>", "marker": "for", "person": "<Beneficiary>"}}]},
        {"name": "Separation", "kind": "skill", "skill": {"type": "word_order"}, "concepts": [
            {"id": "split", "text": "<Head> <Object> <Particle>",
             "pattern": "verb -[dobj]-> object; verb -[prt]-> particle; verb < object; object < particle",
             "roles": {"verb": "<Head>", "object": "<Object>", "particle": "<Particle>"}}]},
    ])
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    verb, split, item = (graph.resolve_ref(alias) for alias in ("pick-up", "split", "it"))

    def readings(prepared, relation="prt", particle_head=0, surface="pick"):
        text = f"{surface} it up"
        analysis = facts(text, **{
            surface: {"pos": "VERB", "lemma": "pick",
                      "morphology": {"VerbForm": "Inf"} if surface == "pick" else {"VerbForm": "Fin", "Tense": "Past"},
                      "dependency": "ROOT", "head_start": 0},
            "it": {"pos": "PRON", "lemma": "it", "dependency": "dobj", "head_start": 0},
            "up": {"pos": "ADP", "lemma": "up", "dependency": relation, "head_start": particle_head},
        })
        result = propose_material_annotations(inventory, text, analysis=analysis, prepared=prepared)
        return [c for c in result.candidates if not c.issues and {verb, split, item} <= set(c.concept_refs)]

    prepared = {verb, split, item}
    assert any(not c.unchecked_checks for c in readings(prepared))
    for required in prepared:
        assert not readings(prepared - {required})
    assert not readings(prepared, relation="prep")
    assert not readings(prepared, particle_head=5)
    assert not readings(prepared, surface="picked")
    past = graph.resolve_ref("past-particle-verb")
    assert any(past in c.concept_refs and not c.unchecked_checks for c in readings(prepared | {past}, surface="picked"))

    her, benefit = (graph.resolve_ref(alias) for alias in ("her", "benefit"))
    text = "pick it up for her"

    def benefits(head):
        analysis = facts(text, **{
            "pick": {"lemma": "pick", "pos": "VERB", "morphology": {"VerbForm": "Inf"},
                     "dependency": "ROOT", "head_start": 0},
            "it": {"lemma": "it", "pos": "PRON", "dependency": "dobj", "head_start": 0},
            "up": {"lemma": "up", "pos": "PART", "dependency": "prt", "head_start": 0},
            "for": {"lemma": "for", "pos": "ADP", "dependency": "prep", "head_start": head},
            "her": {"lemma": "she", "pos": "PRON", "dependency": "pobj", "head_start": text.index("for")},
        })
        result = propose_material_annotations(inventory, text, analysis=analysis, prepared=prepared | {her, benefit})
        return [c for c in result.candidates if not c.issues and benefit in c.concept_refs]

    assert benefits(0)
    assert not benefits(text.index("up"))


def test_bounded_search_retains_a_licensed_plural_inside_a_possessive(source, monkeypatch):
    from openl2.courses import construction_matching

    monkeypatch.setattr(construction_matching, "SOLUTION_LIMIT", 1)
    source.concept_sets.extend([
        CourseConceptSetInput.model_validate({
            "name": "Nominal",
            "concept_sets": [{"name": "Noun"}, {"name": "Forms", "id": "plural"}],
        }),
        CourseConceptSetInput.model_validate({
            "name": "Possessives", "kind": "skill", "skill": {"type": "function_words"},
            "concepts": [{"id": "my", "text": "my <Nominal>"}],
        }),
    ])
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    plural = graph.resolve_ref("plural")
    prepared = {graph.resolve_ref("my"), graph.resolve_ref("engineer"), plural}
    analysis = facts("my engineers", engineers={"lemma": "engineer", "pos": "NOUN", "morphology": {"Number": "Plur"}})
    readings = match_template(inventory, analysis.text, prepared=prepared, analysis=analysis)
    assert readings.search_truncated
    assert any(not c.issues and plural in c.concept_refs for c in readings.candidates)
    withheld = match_template(inventory, analysis.text, prepared=prepared - {plural}, analysis=analysis)
    assert not withheld.valid_candidate_count
