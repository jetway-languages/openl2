from pathlib import Path

import pytest
from openl2.courses import preparation
from openl2.courses.analysis_store import MaterialAddress
from openl2.courses.construction_matching import Resolver
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.inventory_storage import load_inventory
from openl2.courses.linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from partial_inventory import match_template, validate_template
from openl2.courses.material_derivations import propose_material_annotations, validate_material_derivation
from openl2.mcp.construction_tools import get_material_annotation_candidates


@pytest.fixture(autouse=True)
def courses_root(monkeypatch):
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(Path(__file__).resolve().parents[1] / "tests/fixtures/courses"))


@pytest.fixture(scope="module")
def inventory():
    return load_inventory(Path(__file__).resolve().parents[1] / "tests/fixtures/courses/construction-pilot").compile()


@pytest.mark.parametrize("text", [
    "I am from France.", "I am in London.", "It is two dollars.", "No, I am not American.", "Yes, I am.",
    "I speak English.", "Do you speak English?", "I live in London.", "I go by train.", "How do you go to work?",
    "Two tickets for Anna, please.", "Nice to meet you too.", "Go straight, then turn left.",
    "Can you repeat that, please?", "Hi, Anna. How are you?",
])
def test_bounded_compositions_supply_a_complete_root(inventory, text):
    analysis = LinguisticAnalysis.model_validate({"text": text, "tokens": [
        {"text": token.text, "start": token.idx, "end": token.idx + len(token.text),
         **({"lemma": token.text.lower()[:-1], "pos": "NOUN", "morphology": {"Number": "Plur"}}
            if token.text.lower() in {"dollars", "tickets"} else {})}
        for token in TextAnalyzer("en").make_doc(text)
    ]})
    proposals = match_template(inventory, text, level="a1", analysis=analysis)
    assert proposals.valid_connected_candidate_count > 0
    for candidate in proposals.candidates:
        if candidate.composition.state == "connected":
            assert not candidate.composition.disconnected_sentences
            assert candidate.composition.roots


@pytest.mark.parametrize("text", ["I live English.", "I speak in London.", "Hello, I speak English."])
def test_new_structures_do_not_license_arbitrary_adjacent_phrases(inventory, text):
    proposals = propose_material_annotations(inventory, text, level="a1")
    assert proposals.experimental_root_state == "unresolved"
    assert proposals.valid_connected_candidate_count == 0


def test_structural_proof_survives_annotation_flattening(inventory):
    proposals = match_template(inventory, "I am French.", level="a1")
    assert proposals.experimental_root_state == "unique"
    candidate = next(candidate for candidate in proposals.candidates if not candidate.issues)
    assert candidate.composition.state == "connected"
    assert candidate.composition.roots[0].kind == "structure"
    assert candidate.composition.parse_count > candidate.composition.connected_parse_count
    assert candidate.composition.roots[0].children[0].slot == "FiniteBe"
    assert "structure:" not in candidate.annotated_text


def test_nested_structural_filler_keeps_its_declared_closing_comma():
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Place", "kind": "lexical", "concepts": [
                {"id": "upstairs", "text": "upstairs", "sense": "on the floor above"},
                {"id": "opposite", "text": "opposite", "sense": "on the other side"},
            ]},
            {"name": "Location aside", "templates": [{"text": "<Place>, <Place>,"}]},
            {"name": "Directions", "kind": "skill", "skill": {"type": "construction", "name": "Directions"}, "concepts": [
                {"id": "point", "text": "<Location aside> is the exit", "sense": "point out the exit"},
            ]},
        ],
    })
    inventory = source.compile()
    def check(location):
        return validate_template(inventory, f"[{location} is the exit](concept:point).")
    text = "[upstairs](concept:upstairs), [opposite](concept:opposite),"
    assert not check(text).issues
    assert "template_binding" in {issue.code for issue in check(text[:-1] + "!").issues}


@pytest.mark.parametrize(("separator", "pos", "label", "matches"), [
    ("…", "PUNCT", "punct", True),
    ("...", "PUNCT", "punct", True),
    ("…", "SYM", "dep", False),
    (".", "PUNCT", "punct", False),
    ("yesterday", "ADV", "advmod", False),
])
def test_transcribed_pause_between_slots_preserves_their_dependency(separator, pos, label, matches):
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Item", "kind": "lexical", "concepts": [{"text": "tickets", "sense": "passes"}]},
            {"name": "Event", "kind": "lexical", "concepts": [{"text": "dinner", "sense": "evening meal"}]},
            {"name": "Purpose", "kind": "skill", "skill": {"type": "function_words"},
             "concepts": [{"text": "for <Event>", "id": "for-purpose", "roles": {"prep": "for", "event": "<Event>"},
                           "pattern": "prep -[pobj]-> event"}]},
            {"name": "Specified item", "templates": [{"text": "<Item> <Purpose>", "surface": ["item", "purpose"],
                                                       "pattern": "item -[prep]-> purpose"}]},
        ],
    })
    text = f"tickets {separator} for dinner"
    prep = text.index("for")
    tokens = [
        {"text": "tickets", "start": 0, "end": 7, "pos": "NOUN", "dependency": "ROOT", "head_start": 0},
        {"text": separator, "start": 8, "end": 8 + len(separator), "pos": pos, "dependency": label, "head_start": 0},
        {"text": "for", "start": prep, "end": prep + 3, "pos": "ADP", "dependency": "prep", "head_start": 0},
        {"text": "dinner", "start": prep + 4, "end": len(text), "pos": "NOUN", "dependency": "pobj", "head_start": prep},
    ]
    inventory = source.compile()
    def readings():
        analysis = LinguisticAnalysis.model_validate({"text": text, "tokens": tokens})
        return propose_material_annotations(inventory, text, analysis=analysis).candidates
    def joined(candidates):
        return any(not c.issues and any(r.kind == "structure" for r in c.composition.roots) for c in candidates)
    assert joined(readings()) == matches
    if matches:
        tokens[2]["dependency"] = "appos"
        assert not joined(readings())


def test_mcp_reports_roots_without_changing_selection_or_review():
    response = get_material_annotation_candidates(
        "construction-pilot", "a1", "Can I have a coffee, please?", analyzer="exact",
        address=MaterialAddress(level="a1", task_id="construction-pilot.order-food-or-drink", lesson_type="core", exercise_id="ORDER-EX001"),
    )
    assert response.proposals.state == "ambiguous"
    assert response.proposals.experimental_root_state == "unique"
    assert response.proposals.valid_connected_candidate_count == 1
    assert response.proposals.automatic_candidate_id is None
    assert response.review_status != "clean"
    assert any(candidate.composition.state == "disconnected" for candidate in response.proposals.candidates)


def test_mcp_exposes_structural_provider_definitions():
    response = get_material_annotation_candidates("construction-pilot", "a1", "I am French.", analyzer="exact")
    names = {group.name for group in response.providers}
    assert {"BeStatement", "FiniteBe", "BeComplement", "IdentityPredicate"} <= names


def test_other_languages_receive_trees_without_an_english_root_verdict(inventory):
    other_language = inventory.model_copy(update={"language": "ja"})
    proposals = propose_material_annotations(other_language, "I am French.", level="a1")
    assert proposals.experimental_root_state == "not_checked"
    assert all(candidate.composition.state == "not_checked" for candidate in proposals.candidates)


def test_candidate_validation_reuses_the_chart_without_changing_results(inventory, monkeypatch):
    original = Resolver.from_inventory
    calls = []

    def counted(cls, *args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(Resolver, "from_inventory", classmethod(counted))
    proposals = propose_material_annotations(inventory, "Can I have a coffee, please?", level="a1")
    assert len(calls) == 1
    assert len(proposals.candidates) > 1
    for candidate in proposals.candidates:
        independently_checked = validate_material_derivation(inventory, candidate.annotated_text, level="a1")
        assert independently_checked.issues == candidate.issues
        assert independently_checked.preparation_refs == candidate.preparation_refs


def test_preparation_snapshot_reuses_exact_annotations_without_sharing_mutable_results(inventory, monkeypatch):
    annotation = next(c.annotated_text for c in match_template(inventory, "I am French.", level="a1").candidates if not c.issues)
    original = preparation.validate_annotation
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(preparation, "validate_annotation", counted)
    snapshot = preparation.PreparationSession(inventory, "a1")
    payload = {"annotated_text": annotation}
    expected = set(original(inventory, annotation, level="a1").preparation_refs)
    first = snapshot.refs(payload)
    first.clear()
    assert snapshot.refs([payload, payload]) == expected
    assert len(calls) == 1
    assert preparation.PreparationSession(inventory, "a1").refs(payload) == expected
    assert len(calls) == 2


@pytest.mark.parametrize("text", ["Can I have a coffee, please?", "Can you repeat that, please?", "Nice to meet you too."])
def test_scheduling_preparation_equals_full_validation_for_fixed_decomposition(inventory, text):
    candidates = propose_material_annotations(inventory, text, level="a1").candidates
    assert candidates
    snapshot = preparation.PreparationSession(inventory, "a1")
    for candidate in candidates:
        if not candidate.issues:
            full = validate_material_derivation(inventory, candidate.annotated_text, level="a1")
            assert snapshot.refs({"annotated_text": candidate.annotated_text}) == set(full.preparation_refs)


def test_shared_grammar_keeps_contextual_corrections_isolated(inventory):
    raw = LinguisticAnalysis.model_validate({"text": "tickets", "tokens": [
        {"text": "tickets", "start": 0, "end": 7, "lemma": "ticket", "pos": "NOUN", "morphology": {"Number": "Plur"}},
    ]})
    corrected = raw.model_copy(update={"tokens": [raw.tokens[0].model_copy(update={"lemma": "unmatched"})]})
    grammar = Resolver.from_inventory(inventory, TextAnalyzer("en"), "a1")
    first = grammar.with_analyzer(TextAnalyzer("en", [raw]))
    second = grammar.with_analyzer(TextAnalyzer("en", [corrected]))
    expected = Resolver.from_inventory(inventory, TextAnalyzer("en", [raw]), "a1").resolve("tickets")
    assert first.resolve("tickets") == expected
    assert second.resolve("tickets")["tokens"][0]["lemma"] == "unmatched"
    assert first.resolve("tickets") == expected
    assert not grammar.linguistic
