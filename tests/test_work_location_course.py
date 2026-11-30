"""Grammar and preparation checks for the experimental English location course."""

from pathlib import Path

import pytest

from openl2.courses.analysis_store import AnalysisStore, TextLocation
from openl2.courses.annotation_validation import propose_annotations
from openl2.courses.construction_matching import Node, Resolver
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis, TextAnalyzer
from openl2.courses.text_context import text_context, text_context_session
from openl2.courses.workspace import CourseWorkspace


@pytest.mark.parametrize(
    "task,exercise,expected",
    [
        ("work-update", "OFTEN-WORKS", {"often", "frequency-before"}),
        ("work-update", "OFTEN-THERE", {"frequency-after"}),
        ("work-update", "WORKING-NOW", {"progressive"}),
        ("team-update", "THEY-WORK", {"they", "plural-present"}),
        ("team-update", "TEAM-WORKS", {"and-people"}),
    ],
)
def test_same_sentence_across_its_introduction(task, exercise, expected):
    path = Path(__file__).resolve().parents[1] / "courses" / "work-location"
    course = CourseWorkspace.from_level(path)
    session = text_context_session(course, "main")
    location = TextLocation(level="main", task_id=f"work-location.{task}", lesson_type="core", exercise_id=exercise)
    material = text_context(course, location, _session=session)
    matcher = session.matcher(material.linguistic_analysis)
    refs = {session.graph.resolve_ref(name) for name in expected}

    def candidates(prepared):
        proposals = propose_annotations(session.context.target_inventory, material.text, level="main",
                                        analysis=material.linguistic_analysis.analysis, prepared=prepared, _matcher=matcher)
        assert not proposals.search_truncated
        return [c for c in proposals.candidates if c.composition.state == "connected"]

    prepared = material.available_concept_refs | material.presentation_target_refs
    assert prepared - material.available_concept_refs == refs
    before = candidates(material.available_concept_refs)
    assert before and all(c.issues for c in before)
    assert any({(i.code, i.message) for i in c.issues} == {("unprepared_concept", r) for r in refs} for c in before)
    after = [c for c in candidates(prepared) if not c.issues]
    assert len(after) == 1 and refs <= set(after[0].preparation_refs)

@pytest.mark.parametrize(
    "task,exercise,required",
    [
        ("work-update", "OFTEN-WORKS", ["she-present", "frequency-before"]),
        ("work-update", "FREQUENT-PROGRESSIVE", ["she-is", "frequency-after", "progressive"]),
        ("team-update", "TEAM-TRANSFER", ["and-people", "plural-present", "frequency-before"]),
    ],
)
def test_no_connected_reading_skips_the_overlapping_skills(task, exercise, required):
    course = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses" / "work-location")
    session = text_context_session(course, "main")
    address = TextLocation(level="main", task_id=f"work-location.{task}", lesson_type="core", exercise_id=exercise)
    material = text_context(course, address, _session=session)
    prepared = material.available_concept_refs | material.presentation_target_refs
    for name in required:
        ref = session.graph.resolve_ref(name)
        assert ref in prepared
        proposals = propose_annotations(session.context.target_inventory, material.text, level="main",
                                        analysis=material.linguistic_analysis.analysis, prepared=prepared - {ref},
                                        _matcher=session.matcher(material.linguistic_analysis))
        assert proposals.valid_connected_candidate_count == 0 and not proposals.search_truncated
        assert any(c.composition.state == "connected" and any(i.code == "unprepared_concept" and i.message == ref for i in c.issues)
                   for c in proposals.candidates)


@pytest.fixture(scope="module")
def agreement_course():
    course = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses" / "work-location")
    session = text_context_session(course, "main")
    inventory = session.context.target_inventory
    return inventory, session.graph, AnalysisStore(course.course_dir)


@pytest.mark.parametrize("sentence,agreement,head_word,required", [
    ("The colleague is working.", "singular-is", "colleague", ["the-person", "progressive"]),
    ("The new colleague is working.", "singular-is", "colleague", ["adjective-before-person", "new", "the-person", "progressive"]),
    ("Anna and Ben are working.", "plural-are", "Anna", ["and-people", "progressive"]),
])
def test_agreement_uses_prepared_subject_phrase(agreement_course, sentence, agreement, head_word, required):
    inventory, graph, store = agreement_course
    analysis = store.resolve("en", sentence).analysis
    available = set(graph.concepts)

    def propose(prepared):
        result = propose_annotations(inventory, sentence, level="main", analysis=analysis, prepared=prepared)
        assert not result.search_truncated
        return [c for c in result.candidates if c.composition.state == "connected"]

    accepted, = [c for c in propose(available) if not c.issues]
    match, = [m for m in accepted.dependency_matches if m.concept_ref == graph.resolve_ref(agreement)]
    bound = next(b for b in match.bindings if b.role == "subject")
    assert bound.text == head_word
    assert bound.features["effective_number"] == ("Plur" if agreement == "plural-are" else "Sing")
    for name in [agreement, *required]:
        ref = graph.resolve_ref(name)
        candidates = propose(available - {ref})
        assert candidates and all(c.issues for c in candidates)
        assert any({(i.code, i.message) for i in c.issues} == {("unprepared_concept", ref)} for c in candidates)


def test_fixed_and_productive_agreement_are_independently_preparable(agreement_course):
    inventory, graph, store = agreement_course
    sentence = "She is working."
    analysis = store.resolve("en", sentence).analysis
    for forms, expected in [(["she-is"], 1), ([], 0)]:
        prepared = {graph.resolve_ref(name) for name in ["progressive", "work", *forms]}
        proposals = propose_annotations(inventory, sentence, level="main", analysis=analysis, prepared=prepared)
        assert not proposals.search_truncated
        assert proposals.valid_connected_candidate_count == expected


def test_plural_depends_on_coordination_evidence(agreement_course):
    inventory, graph, store = agreement_course
    sentence = "Anna and Ben are working."
    analysis = store.resolve("en", sentence).analysis.model_copy(deep=True)
    # Removing conj evidence drops additive plural effective_number.
    next(t for t in analysis.tokens if t.text == "Ben").dependency = "dep"
    proposals = propose_annotations(inventory, analysis.text, level="main", analysis=analysis, prepared=set(graph.concepts))
    assert not proposals.search_truncated and proposals.valid_connected_candidate_count == 0

def test_head_inheritance_ignores_number_of_a_later_modifier(agreement_course):
    inventory, graph, _ = agreement_course
    analysis = LinguisticAnalysis(text="colleague near colleagues", tokens=[
        AnalysisToken(text="colleague", start=0, end=9, pos="NOUN", head_start=0, dependency="ROOT", morphology={"Number": "Sing"}),
        AnalysisToken(text="near", start=10, end=14, pos="ADP", head_start=0, dependency="prep"),
        AnalysisToken(text="colleagues", start=15, end=25, pos="NOUN", head_start=10, dependency="pobj", morphology={"Number": "Plur"}),
    ])
    matcher = Resolver.from_inventory(inventory, TextAnalyzer("en", [analysis]), "main")
    tokens = matcher.nlp(analysis.text)
    key = graph.resolve_ref("adjective-before-person")
    assert dict(matcher.leaf_features(tokens, 0, 3, key))["number"] == "singular"
    for characters in (False, True):
        start, end = (10, 25) if characters else (1, 3)
        head = Node("head", 0, 9 if characters else 1, features=(("number", "singular"), ("person", "3")))
        modifier = Node("modifier", start, end, features=(("number", "plural"),))
        bindings = [("head", 0, head), ("modifier", 1, modifier)]
        features = dict(matcher.output_features(key, bindings, tokens, character_offsets=characters))
        assert features["number"] == "singular" and features["person"] == "3"


def test_missing_head_number_cannot_be_inferred_from_is(agreement_course):
    inventory, graph, store = agreement_course
    sentence = "The new colleague is working."
    analysis = store.resolve("en", sentence).analysis.model_copy(deep=True)
    next(t for t in analysis.tokens if t.text == "colleague").morphology.pop("Number")
    result = propose_annotations(inventory, sentence, level="main", analysis=analysis, prepared=set(graph.concepts))
    assert not result.search_truncated and result.valid_connected_candidate_count == 0
