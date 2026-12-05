from pathlib import Path

import pytest
from openl2.courses import construction_matching
from openl2.courses.construction_matching import Resolver
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis, TextAnalyzer
from tests.helpers.benchmark_construction_roots import root_gaps, speaking_bridge


@pytest.fixture(scope="module")
def pilot_source():
    return load_inventory(Path(__file__).resolve().parents[1] / "tests/fixtures/courses/construction-pilot")


@pytest.fixture(scope="module")
def pilot_resolver(pilot_source):
    return Resolver.from_inventory(pilot_source.compile(), level="a1")


@pytest.fixture(scope="module")
def speaking_bridge_inventory(pilot_source):
    return speaking_bridge(pilot_source).compile()


def test_speaking_root_requires_the_conjugation_construction(speaking_bridge_inventory):
    graph = ProviderGraph(speaking_bridge_inventory, "a1")
    result = Resolver.from_inventory(speaking_bridge_inventory, level="a1").resolve("I speak English.")
    rooted = [nodes for nodes in result["solutions"] if not root_gaps(result["tokens"], nodes)]
    assert rooted
    conjugation = graph.resolve_ref("present-simple-conjugation-0f74281df9-i-verb-8dd1511a2a")
    for nodes in rooted:
        assert len(nodes) == 1
        assert nodes[0].ref.startswith("structure:")
        assert conjugation in set(nodes[0].refs())
    assert any(root_gaps(result["tokens"], nodes) for nodes in result["solutions"])


def test_root_policy_allows_multiple_sentences_but_does_not_ignore_a_greeting(speaking_bridge_inventory):
    resolver = Resolver.from_inventory(speaking_bridge_inventory, level="a1")
    separate = resolver.resolve("Hello. I speak English.")
    assert any(not root_gaps(separate["tokens"], nodes) for nodes in separate["solutions"])
    attached = resolver.resolve("Hello, I speak English.")
    assert attached["solutions"]
    assert all(root_gaps(attached["tokens"], nodes) for nodes in attached["solutions"])


@pytest.mark.parametrize("text, template", [
    ("Yes, I am French.", "yes, <Statement>"),
    ("No, I am a teacher.", "no, <Statement>"),
    ("Nice to meet you, Anna.", "<AddressableUtterance>, <Name>"),
    ("Anna, here you are.", "<Name>, <AddressableUtterance>"),
    ("Anna, who is this?", "<Name>, <AddressableUtterance>"),
    ("Can I have a coffee, please?", "<Request>, please"),
])
def test_attachments_have_a_licensed_root(pilot_resolver, text, template):
    result = pilot_resolver.resolve(text)
    rooted = [nodes for nodes in result["solutions"] if not root_gaps(result["tokens"], nodes)]
    assert rooted
    assert any(len(nodes) == 1 and pilot_resolver.concepts[nodes[0].ref]["text"] == template for nodes in rooted)


@pytest.mark.parametrize("surface, literal, token_surfaces", [
    ("A-N-N-A", "A-N-N-A", ["A-N-N-A"]),
    ("anna@example.com", "anna@example.com", ["anna@example.com"]),
    ("Don't", "don’t", ["Do", "n't"]),
    ("GROSSE", "grosse", ["GROSSE"]),
    ("STRASSE", "Straße", ["STRASSE"]),
])
def test_exact_literals_do_not_depend_on_prediction_token_segmentation(surface, literal, token_surfaces):
    cursor = 0
    tokens = []
    for token in token_surfaces:
        tokens.append(AnalysisToken(text=token, start=cursor, end=cursor + len(token)))
        cursor += len(token)
    analysis = LinguisticAnalysis(text=surface, tokens=tokens)
    resolver = Resolver({"concept_sets": [{"name": "examples", "concepts": [
        {"id": "literal", "text": literal, "kind": "orthography"}
    ]}]}, TextAnalyzer("en", [analysis]))
    result = resolver.resolve(surface)
    assert any(len(nodes) == 1 and nodes[0].ref == "concept:literal" for nodes in result["solutions"])


def test_literal_matching_cannot_take_a_prefix_of_an_inflected_token():
    resolver = Resolver({"concept_sets": [{"name": "examples", "concepts": [
        {"id": "work", "text": "work", "kind": "lexical"}
    ]}]}, TextAnalyzer("en"), linguistic=False)
    assert not resolver.resolve("worked")["solutions"]


def test_composition_recheck_preserves_selected_sense_before_bounded_search():
    resolver = Resolver({"concept_sets": [{"name": "senses", "concepts": [
        {"id": f"sense-{i:03}", "text": "have", "kind": "lexical"} for i in range(400)
    ]}]}, TextAnalyzer("en"), linguistic=False)
    unselected = resolver.resolve("have")
    assert unselected["diagnostics"]["truncated"]
    assert all(nodes[0].ref != "concept:sense-399" for nodes in unselected["solutions"])
    selected = resolver.resolve("have", lexical_anchors=[(0, 4, "concept:sense-399")])
    assert not selected["diagnostics"]["truncated"]
    assert len(selected["solutions"]) == 1
    assert selected["solutions"][0][0].ref == "concept:sense-399"


def test_overlapping_occurrences_of_a_literal_are_retained():
    resolver = Resolver({"concept_sets": [{"name": "examples", "concepts": [
        {"id": "double", "text": "a a", "kind": "orthography"},
        {"id": "single", "text": "a", "kind": "orthography"},
    ]}]}, TextAnalyzer("en"), linguistic=False)
    result = resolver.resolve("a a a", include_chart=True)
    assert any(n.ref == "concept:double" for n in result["chart"][0, 2])
    assert any(n.ref == "concept:double" for n in result["chart"][1, 3])


def test_truncated_search_keeps_alternative_fillers_inside_a_whole_reading(monkeypatch):
    monkeypatch.setattr(construction_matching, "SOLUTION_LIMIT", 6)
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Permitted objects", "kind": "lexical", "concepts": [
                {"text": "fish", "sense": "food"}, {"text": "fish", "sense": "animal"},
            ]},
            {"name": "Other words", "kind": "lexical", "concepts": [
                {"text": "buy", "sense": "purchase"},
                *[{"text": "fish", "sense": f"other sense {i}"} for i in range(6)],
            ]},
            {"name": "Buying", "kind": "skill", "skill": {"type": "construction", "name": "Buying"}, "concepts": [
                {"text": "buy <Permitted objects>", "sense": "purchase an item"},
            ]},
        ],
    })
    result = Resolver.from_inventory(source.compile()).resolve("Buy fish.", include_chart=True)
    assert result["diagnostics"]["truncated"]
    assert len(result["solutions"]) == 6
    full = {nodes[0] for nodes in result["solutions"] if len(nodes) == 1}
    assert len(full) == 2
    assert full == set(result["chart"][0, 2])
    assert any(len(nodes) > 1 for nodes in result["solutions"])
