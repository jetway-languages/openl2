from pathlib import Path
from types import SimpleNamespace

import pytest

from openl2.courses.analysis_store import AnalysisStore, TextLocation
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.dependency_patterns import check_declaration, match_dependencies, match_exported_matcher_definition
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.inventory_models import CourseConceptSetInput, CourseInventoryAuthoringSource, SkillConceptInput
from openl2.courses.libraries import load_library
from openl2.courses.text_context import text_context, text_context_session
from openl2.courses.ud_predicates import form_matches_lemma_rules, parse_slot_features
from openl2.courses.workspace import CourseWorkspace


COURSE = Path(__file__).resolve().parents[1] / "courses/work-location"


@pytest.fixture(scope="module")
def session():
    return text_context_session(CourseWorkspace.from_level(COURSE), "main")


def material(session, task, exercise):
    location = TextLocation(level="main", task_id=f"work-location.{task}", lesson_type="core", exercise_id=exercise)
    return text_context(CourseWorkspace.from_level(COURSE), location, _session=session)


@pytest.mark.parametrize(
    ("task", "exercise", "withdraw"),
    [
        ("work-update", "SHE-WORKS", ["she-present"]),
        ("work-update", "OFTEN-WORKS", ["she-present", "frequency-before"]),
        ("work-update", "FREQUENT-PROGRESSIVE", ["progressive", "frequency-after", "she-is"]),
        ("team-update", "TEAM-WORKS", ["and-people", "plural-present"]),
        ("ask-location", "ASK-SHE", ["does-question", "she"]),
        ("ask-location", "ASK-COLLEAGUE", ["does-question", "colleague", "the-person"]),
        ("ask-location", "ASK-TEAM", ["do-plural-question", "and-people"]),
    ],
)
def test_preparation_for_each_reading(session, task, exercise, withdraw):
    item = material(session, task, exercise)
    prepared = item.available_concept_refs | item.presentation_target_refs

    def proposals(available):
        return propose_annotations(
            session.context.target_inventory,
            item.text,
            level="main",
            analysis=item.linguistic_analysis.analysis,
            prepared=available,
            _matcher=session.matcher(item.linguistic_analysis),
        )

    p = proposals(prepared)
    assert p.valid_connected_candidate_count == 1 and not p.search_truncated
    reading = next(c for c in p.candidates if not c.issues and c.composition.state == "connected")
    assert reading.dependency_matches
    if exercise == "ASK-TEAM":
        subject = next(b for m in reading.dependency_matches for b in m.bindings if b.role == "subject")
        assert subject.text == "Anna" and subject.head_start == item.text.index("Anna")
    if exercise == "FREQUENT-PROGRESSIVE":
        before = session.graph.resolve_ref("frequency-before")
        assert before not in reading.preparation_refs
        assert proposals(prepared - {before}).valid_connected_candidate_count == 1
    for name in withdraw:
        ref = session.graph.resolve_ref(name)
        assert ref in prepared
        result = proposals(prepared - {ref})
        assert result.valid_candidate_count == result.valid_connected_candidate_count == 0
        assert not result.search_truncated
        assert any(i.code == "unprepared_concept" and i.concept_refs == [ref] for c in result.candidates for i in c.issues)


def test_reviewable_analysis_failure_and_addressed_correction(session):
    item = material(session, "team-update", "TEAM-WORKS")
    analysis = item.linguistic_analysis.analysis
    assert analysis and next(t for t in analysis.tokens if t.text == "work").morphology["VerbForm"] == "Fin"
    corrupted = analysis.model_copy(deep=True)
    next(t for t in corrupted.tokens if t.text == "Anna").dependency = "dep"
    p = propose_annotations(session.context.target_inventory, item.text, level="main", analysis=corrupted)
    assert p.valid_connected_candidate_count == 0
    assert any(i.code in {"dependency_pattern_unresolved", "unmatched_dependency"} for c in p.candidates for i in c.issues)


def test_grammar_credit_can_cross_an_existing_template(session):
    item = material(session, "work-update", "OFTEN-WORKS")
    # Select the frequency construction without explicitly wrapping it in agreement.
    text = "She [[often](concept:often) [works](concept:work)](concept:frequency-before) [at [the [cafe](concept:cafe)](concept:the-place)](concept:at-place)."
    ref = session.graph.resolve_ref("she-present")
    result = validate_annotation(
        session.context.target_inventory,
        text,
        level="main",
        analysis=item.linguistic_analysis.analysis,
        prepared=(item.available_concept_refs | item.presentation_target_refs) - {ref},
    )
    assert any(m.concept_ref == ref for m in result.dependency_matches)
    assert any(i.code == "unprepared_concept" and i.concept_refs == [ref] for i in result.issues)


def test_undeclared_role_is_an_authoring_error():
    with pytest.raises(ValueError, match="variables"):
        SkillConceptInput.model_validate(
            dict(kind="skill", id="agreement", subject="<People>", verb="<Activity>", pattern="verb -[nsubj]-> object")
        )


def test_relation_only_concept_round_trips_and_matches_without_an_extra_surface_template(session):
    from openl2.courses.inventory_models import CourseInventoryAuthoringSource, course_inventory_authoring_payload
    from openl2.courses.inventory_storage import load_inventory

    source = load_inventory(COURSE).model_dump(mode="json")
    source["concept_sets"].append({
        "name": "Agreement across modifiers", "kind": "skill", "skill": {"name": "Agreement across modifiers", "type": "morphology"},
        "concepts": [{"id": "modifier-agreement", "verb": "<VERB, VerbForm=Fin>", "subject": "she",
                      "pattern": "verb -[nsubj]-> subject"}],
    })
    parsed = CourseInventoryAuthoringSource.model_validate(source)
    authored = course_inventory_authoring_payload(parsed)
    assert authored["concept_sets"][-1]["concepts"] == source["concept_sets"][-1]["concepts"]
    parsed = CourseInventoryAuthoringSource.model_validate(authored)
    inventory = parsed.compile()
    item = material(session, "work-update", "OFTEN-WORKS")
    proposals = propose_annotations(inventory, item.text, level="main", analysis=item.linguistic_analysis.analysis)
    reading = next(c for c in proposals.candidates if not c.issues)
    dependency = next(m for m in reading.dependency_matches if "modifier-agreement" in m.concept_ref)
    assert [(b.role, b.text) for b in dependency.bindings] == [("verb", "works"), ("subject", "She")]
    assert dependency.concept_ref in reading.preparation_refs
    assert "modifier-agreement" not in reading.annotated_text


def test_singular_provider_cannot_claim_first_name_of_plural_subject(session):
    from openl2.courses.construction_providers import ProviderGraph

    item = material(session, "ask-location", "ASK-TEAM")
    inventory = session.context.target_inventory.model_copy(deep=True)
    graph = ProviderGraph(inventory, "main")
    ref = graph.resolve_ref("do-plural-question")
    graph.definition(ref).roles["subject"] = "<NOUN|PROPN|PRON, effective_person=3, effective_number=Sing>"
    result = propose_annotations(inventory, item.text, level="main", analysis=item.linguistic_analysis.analysis)
    assert result.valid_connected_candidate_count == 0
    assert any(i.code in {"dependency_pattern_unresolved", "unmatched_dependency"} for c in result.candidates for i in c.issues)

def surface_group(**changes):
    return CourseConceptSetInput.model_validate({
        "name": "BeForm", "kind": "skill", "skill": {"type": "morphology"},
        "surface": ["subject", "be"],
        "pattern": {"any_of": ["be -[nsubj]-> subject", "predicate -[nsubj]-> subject; predicate -[aux]-> be"]},
        "roles": {"predicate": "<ActivityVerb>"},
        "concepts": [
            {"id": "she-is", "subject": "she", "be": "is"},
            {"id": "plural-are", "roles": {"subject": "<NounPhrase, number=plural, Case=Nom>", "be": "are"}},
        ],
        **changes,
    })


def test_shared_surface_compiles_and_round_trips_as_authoring_shorthand():
    group = surface_group()
    written = group.model_dump(mode="json", exclude_none=True)
    assert written["surface"] == ["subject", "be"]
    assert all("text" not in c for c in written["concepts"])
    assert CourseConceptSetInput.model_validate(written) == group
    del written["surface"]
    for concept, text in zip(written["concepts"], ["she is", "<NounPhrase, number=plural> are"], strict=True):
        concept["text"] = text
    explicit = CourseConceptSetInput.model_validate(written)
    assert [c.resolve() for c in group.concepts] == [c.resolve() for c in explicit.concepts]
    assert group.concepts[1].roles["subject"].endswith("Case=Nom>")
    assert surface_group(surface=["be", "subject"]).concepts[0].text == "is she"


@pytest.mark.parametrize("changes,error", [
    ({"surface": []}, "at least 1"),
    ({"surface": ["subject", "typo"]}, "Unknown surface role"),
    ({"surface": ["subject", "subject"]}, "distinct role names"),
    ({"concepts": [{"id": "she-is", "subject": "she", "be": "is", "text": "she are"}]}, "conflicts"),
    ({"pattern": {"any_of": ["be -[nsubj]-> subject", "predicate -[aux]-> be"]}}, "Every pattern alternative"),
])
def test_invalid_shared_surface(changes, error):
    with pytest.raises(ValueError, match=error):
        surface_group(**changes)

def test_typed_membership_change_rechecks_surface_before_compilation():
    group = surface_group()
    replacement = group.concepts[0].model_copy(update={"text": "she are"})
    group = group.model_copy(update={"concepts": [replacement]})
    source = CourseInventoryAuthoringSource(course="demo", language="en").model_copy(update={"concept_sets": [group]})
    with pytest.raises(ValueError, match="conflicts with the shared surface"):
        source.compile()


def test_english_a1_transfer_requires_the_modeled_grammar():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    inventory = session.context.target_inventory
    cases = [
        ("say-what-job-you-do", "JOB-EX002", "identify-with-indefinite-noun"),
        ("say-what-job-you-do", "JOB-EX002", "a-noun-phrase-beginning-with-a-consonant-sound"),
        ("say-what-job-you-do", "JOB-EX003", "an-noun-phrase-beginning-with-a-vowel-sound"),
        ("say-what-you-are-doing", "GAP-NOW-P", "affirmative-present-progressive"),
        ("say-what-you-are-doing", "NOW-PERSON-YOU-P", "affirmative-present-progressive"),
        ("say-what-you-are-doing", "NOW-PERSON-WE-U", "affirmative-present-progressive"),
        ("say-what-you-are-doing", "NOW-PERSON-WE-U", "present-progressive-question-order"),
        ("say-what-job-you-do", "JOB-RECIPROCAL-P", "you-too-reciprocal"),
        ("say-what-you-are-doing", "NOW-PERSON-YOU-U", "contracted-be-with-not"),
        ("say-what-you-are-doing", "NOW-BRIDGE-2", "present-be-third-person"),
        ("say-what-you-are-doing", "GAP-NOW-P-she", "direct-object-after-verb"),
        ("say-what-you-are-doing", "NOW-BRIDGE-1", "direct-object-after-verb"),
    ]
    for task, exercise, withheld in cases:
        address = TextLocation(level="a1", task_id=f"cefr.a1.en.{task}", lesson_type="core", exercise_id=exercise)
        item = text_context(course, address, _session=session)
        available = item.available_concept_refs | item.presentation_target_refs
        ref = session.graph.resolve_ref(withheld)
        args = dict(level="a1", analysis=item.linguistic_analysis.analysis, _matcher=session.matcher(item.linguistic_analysis))
        if exercise in {"JOB-EX002", "JOB-EX003"}:
            actual = propose_annotations(inventory, item.text, prepared=available, required=item.presentation_target_refs, **args)
            assert actual.valid_connected_candidate_count >= 1 and not actual.search_truncated
        # Test transfer and withholding independently of earlier A1 teaching gaps.
        taught = set(session.graph.concepts)
        valid = propose_annotations(inventory, item.text, prepared=taught, **args)
        blocked = propose_annotations(inventory, item.text, prepared=taught - {ref}, **args)
        assert valid.valid_connected_candidate_count >= 1 and not valid.search_truncated
        if exercise == "JOB-EX002":
            assert valid.state == "unique"
            only, = valid.candidates
            assert only.composition.state == "connected"
            assert session.graph.resolve_ref("using-be-in-i-am") in only.concept_refs
        if exercise == "NOW-BRIDGE-1":
            assert valid.state == "ambiguous"
            have_senses = {
                r for c in valid.candidates if not c.issues
                for r in c.concept_refs
                if session.graph.definition(r).text.casefold() == "have"
            }
            assert session.graph.resolve_ref("have-meal") in have_senses
            assert len(have_senses) >= 2
        assert blocked.valid_connected_candidate_count == 0 and not blocked.search_truncated
        assert any(i.code == "unprepared_concept" and ref in i.concept_refs for c in blocked.candidates for i in c.issues)

def test_incomplete_sentence_retains_local_direct_object_and_lexical_alternatives():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    text = "Having lunch takes an hour."
    rows = [
        ("Having", "have", "VERB", "csubj", 13),
        ("lunch", "lunch", "NOUN", "obj", 0),
        ("takes", "take", "VERB", "root", 13),
        ("an", "an", "DET", "det", 22),
        ("hour", "hour", "NOUN", "obj", 13),
        (".", ".", "PUNCT", "punct", 13),
    ]
    analysis = LinguisticAnalysis(text=text, provenance="test", tokens=[
        AnalysisToken(text=word, start=text.index(word), end=text.index(word) + len(word), lemma=lemma,
                      pos=pos, dependency=label, head_start=head)
        for word, lemma, pos, label, head in rows])
    def inspect():
        proposals = propose_annotations(session.context.target_inventory, text, level="a1", analysis=analysis)
        assert proposals.state == "unresolved" and not proposals.valid_candidate_count and not proposals.automatic_candidate_id
        return [m for m in proposals.partial_dependency_matches if any(b.text == "Having" for b in m.bindings)]

    matches = inspect()
    assert {m.concept_ref for m in matches} == {session.graph.resolve_ref("direct-object-after-verb")}
    assert any([(b.role, b.text) for b in m.bindings] == [("verb", "Having"), ("object", "lunch")] for m in matches)
    analysis.tokens[1].head_start = 13
    assert not inspect()


def test_price_question_needs_the_article_for_the_offered_drink():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    address = TextLocation(level="a1", task_id="cefr.a1.en.ask-basic-price", lesson_type="core",
                           exercise_id="ex_5a89b0e5")
    item = text_context(course, address, _session=session)
    article = session.graph.resolve_ref("the-noun")
    price = session.graph.resolve_ref("how-much-is-item")
    assert item.text == "How much is the coffee?"
    assert item.presentation_target_refs == {article}
    assert price in item.available_concept_refs
    prepared = item.available_concept_refs | item.presentation_target_refs

    def check(available):
        return validate_annotation(session.context.target_inventory, item.content["annotated_text"],
                                   level="a1", prepared=available, analysis=item.linguistic_analysis.analysis,
                                   _matcher=session.matcher(item.linguistic_analysis))

    chosen = check(prepared)
    assert not chosen.issues
    roles = {m.concept_ref: {b.role: b.text for b in m.bindings} for m in chosen.dependency_matches}
    assert roles[article] == {"article": "the", "noun": "coffee"}
    assert roles[price] == {"how": "How", "much": "much", "copula": "is", "item": "coffee"}
    for withheld in (price, article):
        assert any(i.code == "unprepared_concept" and withheld in i.concept_refs
                   for i in check(prepared - {withheld}).issues)

    directions_address = TextLocation(level="a1", task_id="cefr.a1.en.ask-for-simple-direction",
                                      lesson_type="core", exercise_id="DIR-EX002")
    directions = text_context(course, directions_address, _session=session)
    other = validate_annotation(session.context.target_inventory, directions.content["annotated_text"],
                                level="a1", analysis=directions.linguistic_analysis.analysis,
                                _matcher=session.matcher(directions.linguistic_analysis))
    assert price not in {match.concept_ref for match in other.dependency_matches}


def test_country_name_closes_without_productive_definite_article():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    address = TextLocation(level="a1", task_id="cefr.a1.en.give-country-and-nationality",
                           lesson_type="core", exercise_id="COUNTRY-EX003")
    item = text_context(course, address, _session=session)
    resolve = session.graph.resolve_ref
    country = resolve("the-usa")
    origin = resolve("from-geographic-origin")
    article = resolve("the-noun")
    assert item.presentation_target_refs == {country}
    available = item.available_concept_refs | item.presentation_target_refs
    available = available - {article}

    def check(prepared):
        return validate_annotation(session.context.target_inventory, item.content["annotated_text"],
                                   level="a1", analysis=item.linguistic_analysis.analysis, prepared=prepared,
                                   _matcher=session.matcher(item.linguistic_analysis))
    chosen = check(available)
    assert not chosen.issues
    assert country in chosen.preparation_refs and article not in chosen.preparation_refs
    assert any(m.concept_ref == origin and any(
        b.role == "place" and b.text == "USA" for b in m.bindings) for m in chosen.dependency_matches)
    for withheld in (country, origin):
        assert any(i.code == "unprepared_concept" and withheld in i.concept_refs
                   for i in check(available - {withheld}).issues)


def test_english_introductions_use_the_taught_concept_and_its_attachment():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    inventory = session.context.target_inventory
    name = "my-name-is-name"
    present = "i-verb"
    cases = [
        ("introduce-yourself", "INTRO-EX004", name, {"my": "My", "name": "name", "copula": "is", "person": "Anna"}, "is"),
        ("say-you-speak-english", "SPEAK-EX002", present, {"subject": "I", "verb": "speak"}, "I"),
        ("give-country-and-nationality", "COUNTRY-EX002", "from-geographic-origin",
         {"preposition": "from", "place": "France"}, "from"),
    ]
    for task, exercise, concept, bindings, dependent in cases:
        location = TextLocation(level="a1", task_id=f"cefr.a1.en.{task}", lesson_type="core", exercise_id=exercise)
        item = text_context(course, location, _session=session)
        analysis = item.linguistic_analysis.analysis
        ref = session.graph.resolve_ref(concept)
        prepared = item.available_concept_refs | item.presentation_target_refs
        markup = item.content["annotated_text"]
        def check(facts, available):
            return validate_annotation(inventory, markup, level="a1", analysis=facts, prepared=available,
                                       concept_occurrences=item.occurrences)
        selected = check(analysis, prepared)
        assert not selected.issues
        assert any({b.role: b.text for b in m.bindings} == bindings for m in selected.dependency_matches if m.concept_ref == ref)
        assert any(i.code == "unprepared_concept" and ref in i.concept_refs for i in check(analysis, prepared - {ref}).issues)
        different = analysis.model_copy(deep=True)
        next(t for t in different.tokens if t.text == dependent).dependency = "dep"
        assert any(i.code == "unmatched_dependency" for i in check(different, prepared).issues)
        if concept == name:
            # As a construction Skill, the copula + name pattern matches structurally without whole-expression brackets.
            other = validate_annotation(inventory, "My name is [Anna](concept:Anna).", level="a1", analysis=analysis)
            assert ref in {m.concept_ref for m in other.dependency_matches}
        if concept == present:
            infinitive = analysis.model_copy(deep=True)
            next(t for t in infinitive.tokens if t.text == "speak").morphology = {"VerbForm": "Inf"}
            assert ref not in {m.concept_ref for m in check(infinitive, prepared).dependency_matches}


def test_price_composition_proves_the_attachment_and_requires_its_taught_parts():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    loc = TextLocation(level="a1", task_id="cefr.a1.en.understand-a-small-purchase-total",
                       lesson_type="core", exercise_id="TOTAL-PERSON-IS-P")
    material = text_context(course, loc, _session=session)
    prepared = material.available_concept_refs | material.presentation_target_refs

    def check(analysis, available):
        return validate_annotation(session.context.target_inventory, material.content["annotated_text"],
                                   level="a1", analysis=analysis, prepared=available)

    facts = material.linguistic_analysis.analysis
    result = check(facts, prepared)
    assert not result.issues
    be_ref = session.graph.resolve_ref("present-be-third-person")
    assert any(m.concept_ref == be_ref for m in result.dependency_matches)
    quantity = session.graph.resolve_ref("counted-singular")
    assert any(i.code == "unprepared_concept" and quantity in i.concept_refs
               for i in check(facts, prepared - {quantity}).issues)
    wrong = facts.model_copy(deep=True)
    next(t for t in wrong.tokens if t.text == "is").dependency = "dep"
    result = check(wrong, prepared)
    assert any(i.code == "unmatched_dependency" for i in result.issues)


def test_request_does_not_teach_the_possession_sense_of_have():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a1")
    session = text_context_session(course, "a1")
    loc = TextLocation(level="a1", task_id="cefr.a1.en.order-food-or-drink",
                       lesson_type="core", exercise_id="ORDER-EX001")
    material = text_context(course, loc, _session=session)
    result = validate_annotation(session.context.target_inventory, material.content["annotated_text"],
                                 analysis=material.linguistic_analysis.analysis, level="a1",
                                 prepared=material.available_concept_refs | material.presentation_target_refs)
    assert not result.issues
    assert session.graph.resolve_ref("have-noun-phrase") not in result.concept_refs


def test_repeated_markers_use_declared_order_in_a_contextual_comparison():
    from openl2.courses.dependency_patterns import contextual_roles

    text = "as <Adjective> as <NounPhrase>"
    roles = (("standard_marker", "as"), ("adjective", "<Adjective>"),
             ("degree", "as"), ("standard", "<NounPhrase>"), ("copula", "is"))
    edges = "copula -[acomp]-> adjective; adjective -[advmod]-> degree; adjective -[prep]-> standard_marker"
    assert contextual_roles(text, edges, roles) is None
    order = "; degree < adjective; adjective < standard_marker; standard_marker < standard"
    expected = (("degree", "adjective", "standard_marker", "standard"), "copula")
    assert contextual_roles(text, edges + order, roles) == expected
    assert contextual_roles(text, edges + order, tuple(reversed(roles))) == expected


def test_large_quantity_matches_the_complement_of_of_and_agrees_with_its_noun():
    course = CourseWorkspace.from_level(COURSE.parent / "cefr/en/a2")
    session = text_context_session(course, "a2", include_preparation=False)
    amount = session.graph.resolve_ref("a lot of")
    prepared = set(session.graph.concepts)
    for exercise, noun in [("CI-AMOUNT-P2", "rice"), ("AMOUNT-U-LOT", "apples")]:
        location = TextLocation(level="a2", task_id="cefr.a2.en.check-excess-and-remaining-supplies",
                                lesson_type="core", exercise_id=exercise)
        item = text_context(course, location, _session=session, _include_preparation=False)
        markup = item.content["annotated_text"]
        facts = item.facts.analysis
        check = validate_annotation(session.context.target_inventory, markup, level="a2",
                                    analysis=facts, prepared=prepared)
        assert not check.issues
        proof = next(match for match in check.dependency_matches if match.concept_ref == amount)
        assert {binding.role: binding.text for binding in proof.bindings}["noun"] == noun

        wrong = facts.model_copy(deep=True)
        next(token for token in wrong.tokens if token.text == noun).head_start = next(
            token.start for token in wrong.tokens if token.text in {"is", "are"}
        )
        invalid = validate_annotation(session.context.target_inventory, markup, level="a2",
                                      analysis=wrong, prepared=prepared)
        assert invalid.issues
        assert all(match.concept_ref != amount for match in invalid.dependency_matches)


@pytest.mark.parametrize(("auxiliary", "negative", "frame"), [
    ("do", "n't", "don't <Action>"),
    ("does", "not", "does not <Action, form=base>"),
])
def test_subject_can_license_a_negative_predicate_outside_its_written_frame(auxiliary, negative, frame):
    from types import SimpleNamespace
    from openl2.courses.dependency_patterns import (
        DependencyMatch, RoleBinding, agrees_with_selected_frame, supports_occurrence,
    )

    rule = SimpleNamespace(text=frame, roles={
        "subject": "<Subject>", "auxiliary": auxiliary, "negative": negative, "verb": "<Action, form=base>",
    }, pattern="verb -[nsubj]-> subject; verb -[aux]-> auxiliary; verb -[neg]-> negative; "
               "subject < auxiliary; auxiliary < negative; negative < verb")
    text = "Sam " + auxiliary + ("" if negative == "n't" else " ") + negative + " call her"
    def bound(role, words):
        start = text.index(words)
        return RoleBinding(role=role, text=words, start=start, end=start + len(words), head_start=start)
    proof = DependencyMatch(concept_ref="negative", bindings=(
        bound("subject", "Sam"), bound("auxiliary", auxiliary), bound("negative", negative), bound("verb", "call her"),
    ))
    start, end = text.index(auxiliary), len(text)
    assert supports_occurrence(rule, proof, start, end)
    assert not supports_occurrence(rule, proof, start, text.index(" her"))
    assert agrees_with_selected_frame(rule, proof, start, text.index(" her"))
    assert not agrees_with_selected_frame(rule, proof, end + 1, end + 11)
    # Missing adjacency or a provider with a different meaning cannot license the same brackets.
    rule.pattern = rule.pattern.replace("auxiliary < negative", "auxiliary << negative")
    assert not agrees_with_selected_frame(rule, proof, start, text.index(" her"))
    rule.pattern = rule.pattern.replace("auxiliary << negative", "auxiliary < negative")
    rule.roles["verb"] = "<OtherAction, form=base>"
    assert not supports_occurrence(rule, proof, start, end)


def test_head_lemma_uses_the_direct_governor_even_outside_a_short_phrase():
    analysis = LinguisticAnalysis(
        text="look at home",
        tokens=[
            AnalysisToken(text="look", start=0, end=4, lemma="Look", pos="VERB", dependency="root", head_start=0),
            AnalysisToken(text="at", start=5, end=7, lemma="at", pos="ADP", dependency="case", head_start=8),
            AnalysisToken(text="home", start=8, end=12, lemma="home", pos="NOUN", dependency="obl", head_start=0),
        ],
        provenance="test",
    )

    def matches(condition):
        roles = {"place": f"<NOUN, head_lemma{condition}>", "marker": "at"}
        return match_exported_matcher_definition("place", {"pattern": "place -[case]-> marker", "roles": roles}, analysis)

    match, = matches("=look|point")
    assert next(b for b in match.bindings if b.role == "place").features["head_lemma"] == "look"
    assert not matches("!=look|point")
    assert matches("!=home")
    analysis.tokens[0].lemma = None
    assert not matches("!=look")
    analysis.tokens[2].head_start = None
    assert not matches("!=look")
    # UD roots in OpenL2 point to themselves.
    analysis.tokens[2].head_start = 8
    analysis.tokens[2].dependency = "root"
    assert matches("=home")


def test_ud_affix_and_regex_slot_constraints() -> None:
    def make_analysis(form: str, lemma: str, pos: str = "ADJ", morph: dict | None = None) -> LinguisticAnalysis:
        return LinguisticAnalysis(
            text=form,
            tokens=[AnalysisToken(text=form, start=0, end=len(form), lemma=lemma, pos=pos, dependency="root", head_start=0, morphology=morph or {})],
            provenance="test",
        )

    default_est = SimpleNamespace(
        text="the <adjective>-est",
        pattern="q",
        roles={"q": "<ADJ, Degree=Sup, lemma!=good|bad|far, form_ends=est, form_ends!=iest, lemma_ends!=e, form_regex!=/.*([bcdfghjklmnpqrstvwxz])\\1est$/>"},
    )
    cvc_est = SimpleNamespace(
        text="the <short adjective>-est",
        pattern="q",
        roles={"q": "<ADJ, Degree=Sup, form_regex=/.*([bcdfghjklmnpqrstvwxz])\\1est$/, lemma_regex!=/.*([bcdfghjklmnpqrstvwxz])\\1$/>"},
    )
    ge_part = SimpleNamespace(
        text="ge<Stamm>t",
        pattern="v",
        roles={"v": "<VERB, VerbForm=Part, form_starts=ge, form_ends=t>"},
    )

    assert match_dependencies("default", default_est, None, make_analysis("cheapest", "cheap", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("default", default_est, None, make_analysis("easiest", "easy", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("default", default_est, None, make_analysis("largest", "large", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("default", default_est, None, make_analysis("biggest", "big", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("default", default_est, None, make_analysis("best", "good", morph={"Degree": "Sup"}), None, set())

    assert match_dependencies("cvc", cvc_est, None, make_analysis("biggest", "big", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("cvc", cvc_est, None, make_analysis("tallest", "tall", morph={"Degree": "Sup"}), None, set())

    assert match_dependencies("ge", ge_part, None, make_analysis("gemacht", "machen", pos="VERB", morph={"VerbForm": "Part"}), None, set())
    assert not match_dependencies("ge", ge_part, None, make_analysis("besucht", "besuchen", pos="VERB", morph={"VerbForm": "Part"}), None, set())

    with pytest.raises(ValueError, match="Invalid regex"):
        check_declaration("v", {"v": "<VERB, form_regex=/[unclosed/>"})

    # Declarative form_from_lemma stem-transform rules
    ffl_est = SimpleNamespace(text="the <adjective>-est", pattern="q", roles={"q": "<ADJ, Degree=Sup, form_from_lemma=:+est>"})
    ffl_cvc = SimpleNamespace(text="the <short adjective>-est", pattern="q", roles={"q": "<ADJ, Degree=Sup, form_from_lemma=:(double)+est>"})
    ffl_nl_te = SimpleNamespace(text="<stam>+ten", pattern="v", roles={"v": "<VERB, Tense=Past, form_from_lemma=-en:+ten>"})
    assert match_dependencies("est", ffl_est, None, make_analysis("smallest", "small", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("est", ffl_est, None, make_analysis("biggest", "big", morph={"Degree": "Sup"}), None, set())
    assert match_dependencies("cvc", ffl_cvc, None, make_analysis("biggest", "big", morph={"Degree": "Sup"}), None, set())
    assert not match_dependencies("cvc", ffl_cvc, None, make_analysis("tallest", "tall", morph={"Degree": "Sup"}), None, set())
    assert match_dependencies("nl", ffl_nl_te, None, make_analysis("werkten", "werken", pos="VERB", morph={"Tense": "Past"}), None, set())
    assert not match_dependencies("nl", ffl_nl_te, None, make_analysis("aten", "eten", pos="VERB", morph={"Tense": "Past"}), None, set())
    with pytest.raises(ValueError, match="Invalid form_from_lemma"):
        check_declaration("v", {"v": "<VERB, form_from_lemma=badrule>"})


def test_attached_object_stem_rule() -> None:
    """A joined pronoun is part of the written verb, including the hyphen."""
    rules = "-ar:+á-lo|-er:+ê-lo|-uir:+uí-lo"
    parse_slot_features(f"form_from_lemma={rules}")
    for lemma, expected in (("convidar", "convidá-lo"), ("ver", "vê-lo"), ("incluir", "incluí-lo")):
        assert form_matches_lemma_rules(expected, lemma, rules)
    for miss in ("convida-lo", "convidálo", "convidá-la", "chamá-lo"):
        assert not form_matches_lemma_rules(miss, "convidar", rules)
    for bad in ("-ar:+á--lo", "-ar:+á-", "-ar:+-lo"):
        with pytest.raises(ValueError, match="Invalid form_from_lemma"):
            parse_slot_features(f"form_from_lemma={bad}")


@pytest.fixture(scope="module")
def en_library_inventory():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/en")
    return source.compile()


def test_english_final_e_morphology_rules_and_contrasts(en_library_inventory) -> None:
    skills = {c.key: c for s in en_library_inventory.skills for c in s.concepts}

    def sup_analysis(form: str, lemma: str) -> LinguisticAnalysis:
        text = f"the {form}"
        return LinguisticAnalysis(
            text=text,
            tokens=[
                AnalysisToken(text="the", start=0, end=3, lemma="the", pos="DET", dependency="det", head_start=4),
                AnalysisToken(
                    text=form,
                    start=4,
                    end=4 + len(form),
                    lemma=lemma,
                    pos="ADJ",
                    dependency="root",
                    head_start=4,
                    morphology={"Degree": "Sup"},
                ),
            ],
            provenance="test",
        )

    def single_token(form: str, lemma: str, pos: str, morph: dict[str, str]) -> LinguisticAnalysis:
        return LinguisticAnalysis(
            text=form,
            tokens=[
                AnalysisToken(
                    text=form,
                    start=0,
                    end=len(form),
                    lemma=lemma,
                    pos=pos,
                    dependency="root",
                    head_start=0,
                    morphology=morph,
                )
            ],
            provenance="test",
        )

    sup_rules = [
        "the-adjective-est",
        "superlative-consonant-y",
        "superlative-final-e-st",
        "superlative-doubled-consonant-est",
    ]
    for form, lemma, expected in [
        ("largest", "large", "superlative-final-e-st"),
        ("cheapest", "cheap", "the-adjective-est"),
        ("easiest", "easy", "superlative-consonant-y"),
        ("biggest", "big", "superlative-doubled-consonant-est"),
    ]:
        analysis = sup_analysis(form, lemma)
        matched = [rid for rid in sup_rules if match_dependencies(rid, skills[rid], None, analysis, None, set())]
        assert matched == [expected], f"{form} ({lemma}) matched {matched}, expected [{expected}]"

    cmp_rules = [
        "comparative-default-er",
        "comparative-y-ier",
        "comparative-final-e-r",
        "comparative-doubled-consonant-er",
    ]
    for form, lemma, expected in [
        ("larger", "large", "comparative-final-e-r"),
        ("cheaper", "cheap", "comparative-default-er"),
        ("easier", "easy", "comparative-y-ier"),
        ("bigger", "big", "comparative-doubled-consonant-er"),
    ]:
        analysis = single_token(form, lemma, "ADJ", {"Degree": "Cmp"})
        matched = [rid for rid in cmp_rules if match_dependencies(rid, skills[rid], None, analysis, None, set())]
        assert matched == [expected], f"{form} ({lemma}) matched {matched}, expected [{expected}]"

    past_rules = ["verb-ed", "past-final-e", "past-final-double", "past-consonant-y"]
    for form, lemma, expected in [
        ("arrived", "arrive", "past-final-e"),
        ("stopped", "stop", "past-final-double"),
        ("walked", "walk", "verb-ed"),
        ("studied", "study", "past-consonant-y"),
    ]:
        analysis = single_token(form, lemma, "VERB", {"Tense": "Past", "VerbForm": "Fin"})
        matched = [rid for rid in past_rules if match_dependencies(rid, skills[rid], None, analysis, None, set())]
        assert matched == [expected], f"{form} ({lemma}) matched {matched}, expected [{expected}]"


def test_pragmatically_ambiguous_english_constructions_require_explicit_annotation(en_library_inventory) -> None:
    inventory = en_library_inventory
    skills = {c.key: c for s in inventory.skills for c in s.concepts}

    def must_be_analysis(adj: str) -> LinguisticAnalysis:
        text = f"You must be {adj}."
        adj_start = len("You must be ")
        return LinguisticAnalysis(
            text=text,
            tokens=[
                AnalysisToken(text="You", start=0, end=3, lemma="you", pos="PRON", dependency="nsubj", head_start=adj_start),
                AnalysisToken(text="must", start=4, end=8, lemma="must", pos="AUX", dependency="aux", head_start=adj_start),
                AnalysisToken(text="be", start=9, end=11, lemma="be", pos="AUX", dependency="cop", head_start=adj_start),
                AnalysisToken(text=adj, start=adj_start, end=adj_start + len(adj), lemma=adj, pos="ADJ", dependency="root", head_start=adj_start),
                AnalysisToken(text=".", start=adj_start + len(adj), end=adj_start + len(adj) + 1, lemma=".", pos="PUNCT", dependency="punct", head_start=adj_start),
            ],
            provenance="test",
        )

    def can_you_analysis(verb: str) -> LinguisticAnalysis:
        text = f"Can you {verb}?"
        v_start = len("Can you ")
        return LinguisticAnalysis(
            text=text,
            tokens=[
                AnalysisToken(text="Can", start=0, end=3, lemma="can", pos="AUX", dependency="aux", head_start=v_start),
                AnalysisToken(text="you", start=4, end=7, lemma="you", pos="PRON", dependency="nsubj", head_start=v_start),
                AnalysisToken(text=verb, start=v_start, end=v_start + len(verb), lemma=verb, pos="VERB", dependency="root", head_start=v_start, morphology={"VerbForm": "Inf"}),
                AnalysisToken(text="?", start=v_start + len(verb), end=v_start + len(verb) + 1, lemma="?", pos="PUNCT", dependency="punct", head_start=v_start),
            ],
            provenance="test",
        )

    def has_concept(refs: list[str], cid: str) -> bool:
        return any(r == f"concept:{cid}" or r.endswith(f".{cid}") for r in refs)

    # Unannotated "You must be quiet." / "You must be tired." must not auto-credit either sense.
    unannotated_quiet = validate_annotation(inventory, "You must be quiet.", analysis=must_be_analysis("quiet"))
    assert not has_concept(unannotated_quiet.concept_refs, "must-be-description")
    assert not has_concept(unannotated_quiet.concept_refs, "must-be-description-2")

    unannotated_tired = validate_annotation(inventory, "You must be tired.", analysis=must_be_analysis("tired"))
    assert not has_concept(unannotated_tired.concept_refs, "must-be-description")
    assert not has_concept(unannotated_tired.concept_refs, "must-be-description-2")

    # Explicit annotation credits only the annotated sense.
    annotated_req = validate_annotation(
        inventory,
        "You [must be quiet](concept:must-be-description).",
        analysis=must_be_analysis("quiet"),
    )
    assert has_concept(annotated_req.concept_refs, "must-be-description")
    assert not has_concept(annotated_req.concept_refs, "must-be-description-2")
    assert not any(i.code in {"dependency_pattern_unresolved", "ambiguous_dependency_sense"} for i in annotated_req.issues)

    annotated_ded = validate_annotation(
        inventory,
        "You [must be tired](concept:must-be-description-2).",
        analysis=must_be_analysis("tired"),
    )
    assert has_concept(annotated_ded.concept_refs, "must-be-description-2")
    assert not has_concept(annotated_ded.concept_refs, "must-be-description")
    assert not any(i.code in {"dependency_pattern_unresolved", "ambiguous_dependency_sense"} for i in annotated_ded.issues)

    # Unannotated "Can you swim?" must not auto-credit the request sense; annotated request does.
    unannotated_ability = validate_annotation(inventory, "Can you swim?", analysis=can_you_analysis("swim"))
    assert not has_concept(unannotated_ability.concept_refs, "can-you-verb-form-base")

    annotated_request = validate_annotation(
        inventory,
        "[Can you help?](concept:can-you-verb-form-base)",
        analysis=can_you_analysis("help"),
    )
    assert has_concept(annotated_request.concept_refs, "can-you-verb-form-base")
    assert not any(i.code == "dependency_pattern_unresolved" for i in annotated_request.issues)

    # polite-item-request rejects bare INTJ ("No, please.") and accepts nominal request ("Coffee, please.").
    polite = skills["polite-item-request"]
    no_please = LinguisticAnalysis(
        text="No, please.",
        tokens=[
            AnalysisToken(text="No", start=0, end=2, lemma="no", pos="INTJ", dependency="root", head_start=0),
            AnalysisToken(text=",", start=2, end=3, lemma=",", pos="PUNCT", dependency="punct", head_start=0),
            AnalysisToken(text="please", start=4, end=10, lemma="please", pos="INTJ", dependency="discourse", head_start=0),
            AnalysisToken(text=".", start=10, end=11, lemma=".", pos="PUNCT", dependency="punct", head_start=0),
        ],
        provenance="test",
    )
    coffee_please = LinguisticAnalysis(
        text="Coffee, please.",
        tokens=[
            AnalysisToken(text="Coffee", start=0, end=6, lemma="coffee", pos="NOUN", dependency="root", head_start=0),
            AnalysisToken(text=",", start=6, end=7, lemma=",", pos="PUNCT", dependency="punct", head_start=0),
            AnalysisToken(text="please", start=8, end=14, lemma="please", pos="INTJ", dependency="discourse", head_start=0),
            AnalysisToken(text=".", start=14, end=15, lemma=".", pos="PUNCT", dependency="punct", head_start=0),
        ],
        provenance="test",
    )
    assert not match_dependencies("polite-item-request", polite, None, no_please, None, set())
    assert match_dependencies("polite-item-request", polite, None, coffee_please, None, set())


def test_mexican_spanish_direct_objects_in_plans_and_service_requests():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/es-mx")
    rule = next(c for s in source.compile().skills for c in s.concepts if c.key == "accion-objeto-directo")

    def matches(verb, noun, relation="obj"):
        text = f"{verb} {noun}"
        start = len(verb) + 1
        analysis = LinguisticAnalysis(
            text=text,
            provenance="test",
            tokens=[
                AnalysisToken(text=verb, start=0, end=len(verb), lemma=verb, pos="VERB",
                              dependency="root", head_start=0),
                AnalysisToken(text=noun, start=start, end=len(text), lemma=noun, pos="NOUN",
                              dependency=relation, head_start=0),
            ],
        )
        return match_dependencies(rule.key, rule, None, analysis, None, set())

    assert matches("preparar", "comida")
    assert matches("reservar", "habitaciones")
    assert matches("cambiar", "dinero")
    assert not matches("preparar", "comida", "nsubj")
    # Some duration adjuncts are tagged as objects in the Spanish analysis.
    assert not matches("durar", "minutos")
    assert not matches("correr", "horas")


@pytest.fixture(scope="module")
def japanese_patterns():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/ja-jp")
    return {c.key: c for s in source.compile().skills for c in s.concepts}


@pytest.mark.parametrize(
    ("rule", "verb", "auxiliaries", "expected"),
    [
        # In 承認された, さ is the stem of する. The causative in 説明させられた is せ.
        ("ja-causative-passive", "承認", [("さ", "為る"), ("れ", "れる"), ("た", "た")], False),
        ("ja-causative-passive", "承認", [("さ", "する"), ("れ", "れる"), ("た", "た")], False),
        ("ja-causative-passive", "説明", [("さ", "為る"), ("せ", "せる"), ("られ", "られる")], True),
        ("ja-causative-passive", "待た", [("さ", "す"), ("れ", "れる"), ("た", "た")], True),
        # A request to walk quietly uses ように, not the speaker's inference ようです.
        ("ja-constr-youda-rashii", "歩く", [("よう", "様"), ("に", "だ")], False),
        ("ja-constr-youda-rashii", "帰っ", [("た", "た"), ("よう", "様"), ("です", "です")], True),
        ("ja-constr-youda-rashii", "帰る", [("らしい", "らしい")], True),
    ],
)
def test_japanese_auxiliary_contrasts(japanese_patterns, rule, verb, auxiliaries, expected):
    text = verb
    tokens = [AnalysisToken(text=verb, start=0, end=len(verb), pos="VERB", dependency="root", head_start=0)]
    for form, lemma in auxiliaries:
        start = len(text)
        text += form
        tokens.append(AnalysisToken(
            text=form, start=start, end=len(text), pos="AUX", lemma=lemma, dependency="aux", head_start=0,
        ))
    analysis = LinguisticAnalysis(text=text, tokens=tokens, provenance="test")
    matches = match_dependencies(rule, japanese_patterns[rule], None, analysis, None, set(), language="ja-jp")
    assert bool(matches) is expected
