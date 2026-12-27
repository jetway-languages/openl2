"""Tests for UD v2 enrichment, open-world pattern matching, tiered closure, and passage analysis."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from openl2.courses.analysis_provider import analyze_text, udpipe_configuration
from openl2.courses.analysis_store import TextLocation
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.construction_matching import lexical_citation_head
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.dependency_patterns import match_dependencies, match_exported_matcher_definition
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.learning_units import placeholder_ranges
from openl2.courses.libraries import load_library, validate_skill_examples
from openl2.courses.linguistic_analysis import AnalysisToken, AnalyzerIdentity, LinguisticAnalysis, udpipe_analyses
from openl2.courses.passage_analysis import analyze_passage, analyze_passage_corpus, load_passages_from_path
from openl2.courses.spanish_analysis import spanish_interpretation
from openl2.courses.text_context import text_context, text_context_session
from openl2.courses.ud_enrichment import (
    effective_initial_sound,
    effective_number,
    effective_person,
    is_peripheral_ud_relation,
)
from openl2.courses.workspace import CourseWorkspace


def _ud_sentence(text: str, specs: list[tuple[str, str, str, dict[str, str], str, int]]) -> LinguisticAnalysis:
    """Build a UD v2 LinguisticAnalysis from (word, lemma, pos, morph, dep, head_idx) specs."""
    tokens = []
    cursor = 0
    starts = []
    for word, *_ in specs:
        pos = text.index(word, cursor)
        starts.append(pos)
        cursor = pos + len(word)
    for idx, (word, lemma, pos, morph, dep, head_idx) in enumerate(specs):
        start = starts[idx]
        tokens.append(
            AnalysisToken(
                text=word,
                start=start,
                end=start + len(word),
                lemma=lemma,
                pos=pos,
                morphology=morph,
                dependency=dep,
                head_start=starts[head_idx],
            )
        )
    return LinguisticAnalysis(text=text, tokens=tokens, provenance="udpipe:en:ud2")


@pytest.fixture(scope="module")
def english_graph():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "en")
    return ProviderGraph(source.compile())


def test_embedded_why_keeps_recipient_separate_from_statement(english_graph):
    concept = english_graph.concepts[english_graph.resolve_ref("embedded-why-statement-order")]
    text = "ask her why the bill is different"
    ranges = placeholder_ranges(concept.text, text, language="en")
    assert ranges is not None
    assert [text[a:b] for a, b in ranges] == ["her", "the bill is different"]


@pytest.mark.parametrize(
    "slug, prefix, head, expected",
    [
        ("embedded-why-statement-order", "Ask her why", "different", "the bill is"),
        ("embedded-if-whether-question", "Ask if", "ready", "if the bill is"),
        ("embedded-if-whether-question", "Ask whether", "ready", "whether the bill is"),
        ("embedded-wh-question", "Ask where", None, "the bill is"),
    ],
)
@pytest.mark.parametrize("inverted", [False, True])
def test_embedded_question_practices_statement_order(english_graph, slug, prefix, head, expected, inverted):
    """Require learners to supply the subject and copula in the correct order."""
    first, *recipient, wh = prefix.split()
    length = len(prefix.split())
    predicate = length + 3 if head else length - 1
    subject = length + 2 if inverted else length + 1
    if head is None:
        wh_spec = (wh, wh, "ADV", {}, "ccomp", 0)
    elif wh == "why":
        wh_spec = (wh, wh, "ADV", {}, "obj", 0)
    else:
        wh_spec = (wh, wh, "SCONJ", {}, "mark", predicate)
    copula = ("is", "be", "AUX", {}, "cop", predicate)
    tokens = [
        (first, "ask", "VERB", {}, "root", 0),
        *((word, "she", "PRON", {}, "iobj", 0) for word in recipient),
        wh_spec,
        *([copula] if inverted else []),
        ("the", "the", "DET", {}, "det", subject),
        ("bill", "bill", "NOUN", {}, "nsubj", predicate),
        *([] if inverted else [copula]),
    ]
    if head:
        relation, governor = ("advcl:relcl", 2) if wh == "why" else ("ccomp", 0)
        tokens.append((head, head, "ADJ", {}, relation, governor))
    text = " ".join(t[0] for t in tokens)
    ref = english_graph.resolve_ref(slug)
    concept = english_graph.concepts[ref]
    matches = match_dependencies(ref, concept, None, _ud_sentence(text, tokens), None, set(), language="en")
    if inverted:
        assert not matches
        return
    assert len(matches) == 1
    answer = sorted((b.start, b.end) for b in matches[0].bindings if b.role in concept.practice)
    assert " ".join(text[start:end] for start, end in answer) == expected


@pytest.fixture(scope="module")
def english_patterns(english_graph):
    graph = english_graph

    def matches(analysis, *slugs):
        return {
            slug for slug in slugs
            if match_dependencies(
                graph.resolve_ref(slug), graph.concepts[graph.resolve_ref(slug)],
                None, analysis, None, set(), language="en",
            )
        }

    return matches


@pytest.mark.parametrize("marker, place, action, other, concept", [
    ("at", "window", "meet", "look", "at-a-place"),
    ("to", "station", "walk", "next", "to-place-prepositions-of-movement"),
])
def test_place_guard_checks_what_the_preposition_attaches_to(english_patterns, marker, place, action, other, concept):
    def phrase(head):
        return _ud_sentence(f"{head} {marker} the {place}", [
            (head, head, "ADJ" if head == "next" else "VERB", {}, "root", 0),
            (marker, marker, "ADP", {}, "case", 3),
            ("the", "the", "DET", {}, "det", 3),
            (place, place, "NOUN", {}, "obl", 0),
        ])

    assert english_patterns(phrase(action), concept) == {concept}
    assert not english_patterns(phrase(other), concept)


@pytest.mark.parametrize("modal, statement, question", [
    ("could", "could-past-ability", "could-i-verb"),
    ("should", "should-verb", "should-subject-verb"),
])
def test_modal_question_cannot_use_the_subjectless_statement_pattern(english_patterns, modal, statement, question):
    subject = ("I", "I", "PRON", {}, "nsubj", 2)
    auxiliary = (modal, modal, "AUX", {}, "aux", 2)
    action = ("leave", "leave", "VERB", {"VerbForm": "Inf"}, "root", 2)
    inverted = _ud_sentence(f"{modal} I leave", [auxiliary, subject, action])
    plain = _ud_sentence(f"I {modal} leave", [subject, auxiliary, action])
    assert english_patterns(inverted, statement, question) == {question}
    assert english_patterns(plain, statement, question) == {statement}


@pytest.mark.parametrize("simple, tense", [(True, "Past"), (True, "Pres"), (False, "Past"), (False, "Pres")])
def test_reported_past_requires_past_in_the_content_clause(english_patterns, simple, tense):
    finite = {"Tense": tense, "VerbForm": "Fin"}
    past = tense == "Past"
    clause = [
        ("worked" if past else "works", "work", "VERB", finite, "ccomp", 1),
    ] if simple else [
        ("was" if past else "is", "be", "AUX", finite, "cop", 5),
        ("busy", "busy", "ADJ", {}, "ccomp", 1),
    ]
    tokens = [
        ("She", "she", "PRON", {}, "nsubj", 1),
        ("said", "say", "VERB", {"Tense": "Past", "VerbForm": "Fin"}, "root", 1),
        ("that", "that", "SCONJ", {}, "mark", 4 if simple else 5),
        ("he", "he", "PRON", {}, "nsubj", 4 if simple else 5),
        *clause,
    ]
    analysis = _ud_sentence(" ".join(t[0] for t in tokens), tokens)
    assert bool(english_patterns(analysis, "reported-speech-said-told")) is past


def test_reported_past_checks_the_auxiliary_not_the_participle(english_patterns):
    analysis = _ud_sentence("She said he has left", [
        ("She", "she", "PRON", {}, "nsubj", 1),
        ("said", "say", "VERB", {"Tense": "Past", "VerbForm": "Fin"}, "root", 1),
        ("he", "he", "PRON", {}, "nsubj", 4),
        ("has", "have", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 4),
        ("left", "leave", "VERB", {"Tense": "Past", "VerbForm": "Part"}, "ccomp", 1),
    ])
    assert not english_patterns(analysis, "reported-speech-said-told")


@pytest.mark.parametrize("condition_first", [True, False])
def test_second_conditional_distinguishes_clause_order(english_patterns, condition_first):
    condition = [
        ("if", "if", "SCONJ", {}, "mark", "had"),
        ("I", "I", "PRON", {}, "nsubj", "had"),
        ("had", "have", "VERB", {"Tense": "Past"}, "advcl", "help"),
        ("time", "time", "NOUN", {}, "obj", "had"),
    ]
    result = [
        ("she", "she", "PRON", {}, "nsubj", "help"),
        ("would", "would", "AUX", {}, "aux", "help"),
        ("help", "help", "VERB", {}, "root", "help"),
    ]
    tokens = condition + result if condition_first else result + condition
    words = [t[0] for t in tokens]
    analysis = _ud_sentence(" ".join(words), [(*t[:-1], words.index(t[-1])) for t in tokens])
    first, last = "second-conditional-if", "second-conditional-would-could"
    assert english_patterns(analysis, first, last) == {first if condition_first else last}


@pytest.mark.parametrize("marker", ["Although", "Though", "Even though"])
def test_concession_practices_the_chosen_marker(english_patterns, marker):
    offset = int(marker == "Even though")
    words = [("Even", "even", "ADV", {}, "advmod", 4)] if offset else []
    conjunction = marker.split()[-1]
    analysis = _ud_sentence(f"{marker} it was late she called", words + [
        (conjunction, conjunction.lower(), "SCONJ", {}, "mark", 3 + offset),
        ("it", "it", "PRON", {}, "nsubj", 3 + offset),
        ("was", "be", "AUX", {}, "cop", 3 + offset),
        ("late", "late", "ADJ", {}, "advcl", 5 + offset),
        ("she", "she", "PRON", {}, "nsubj", 5 + offset),
        ("called", "call", "VERB", {}, "root", 5 + offset),
    ])
    plain, emphatic = "concession-although", "concession-even-though"
    assert english_patterns(analysis, plain, emphatic) == {emphatic if offset else plain}


@pytest.mark.parametrize("progressive", [False, True])
def test_duration_marker_does_not_turn_a_progressive_into_simple_perfect(english_patterns, progressive):
    verb = "waiting" if progressive else "waited"
    head = 3 if progressive else 2
    prefix = "She has been" if progressive else "She has"
    auxiliary = [("been", "be", "AUX", {"VerbForm": "Part", "Tense": "Past"}, "aux", head)] if progressive else []
    analysis = _ud_sentence(f"{prefix} {verb} for hours", [
        ("She", "she", "PRON", {}, "nsubj", head),
        ("has", "have", "AUX", {"Tense": "Pres"}, "aux", head),
        *auxiliary,
        (verb, "wait", "VERB", {"VerbForm": "Part", "Tense": "Pres" if progressive else "Past"}, "root", head),
        ("for", "for", "ADP", {}, "case", head + 2),
        ("hours", "hour", "NOUN", {}, "obl", head),
    ])
    assert bool(english_patterns(analysis, "duration-for-perfect")) is (not progressive)


@pytest.mark.parametrize(("specs", "expected"), [
    ([
        ("El", "el", "DET", "det", 1), ("libro", "libro", "NOUN", "root", 1),
        ("que", "que", "PRON", "obj", 3), ("compré", "comprar", "VERB", "acl:relcl", 1),
    ], {"relativa-que"}),
    ([
        ("La", "el", "DET", "det", 1), ("tienda", "tienda", "NOUN", "root", 1),
        ("donde", "donde", "ADV", "advmod", 3), ("compro", "comprar", "VERB", "acl:relcl", 1),
    ], {"relativa-donde"}),
    ([
        ("La", "el", "DET", "det", 1), ("vecina", "vecina", "NOUN", "root", 1),
        ("con", "con", "ADP", "case", 4), ("la", "el", "DET", "det", 4),
        ("que", "que", "PRON", "obl", 5), ("hablé", "hablar", "VERB", "acl:relcl", 1),
    ], {"relativa-con-preposicion"}),
    ([
        ("La", "el", "DET", "det", 1), ("lengua", "lengua", "NOUN", "root", 1),
        ("que", "que", "PRON", "obj", 3), ("hablo", "hablar", "VERB", "acl:relcl", 1),
        ("y", "y", "CCONJ", "cc", 8), ("en", "en", "ADP", "case", 7),
        ("la", "el", "DET", "det", 7), ("que", "que", "PRON", "obl", 8),
        ("escribo", "escribir", "VERB", "conj", 3),
    ], {"relativa-que", "relativa-con-preposicion"}),
    ([
        ("Entiendo", "entender", "VERB", "root", 0), ("lo", "él", "PRON", "det", 3),
        ("que", "que", "PRON", "obj", 3), ("dijeron", "decir", "VERB", "ccomp", 0),
    ], {"relativa-lo-que"}),
    ([
        ("Entiendo", "entender", "VERB", "root", 0), ("lo", "él", "PRON", "obj", 0),
        ("que", "que", "PRON", "nsubj", 4), ("ha", "haber", "AUX", "aux", 4),
        ("pasado", "pasar", "VERB", "acl:relcl", 1),
    ], {"relativa-lo-que"}),
    ([
        ("Una", "uno", "PRON", "root", 0), ("que", "que", "PRON", "mark", 2),
        ("sobresale", "sobresalir", "VERB", "acl:relcl", 0),
    ], {"relativa-que"}),
    ([
        ("Dijo", "decir", "VERB", "root", 0), ("que", "que", "SCONJ", "mark", 2),
        ("llovía", "llover", "VERB", "ccomp", 0),
    ], set()),
])
def test_mexican_spanish_relative_families_are_distinct_from_complements(specs, expected):
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    text = " ".join(word for word, *_ in specs)
    analysis = _ud_sentence(text, [
        (word, lemma, pos, {"PronType": "Rel"} if word == "que" and pos == "PRON" else {}, dep, head)
        for word, lemma, pos, dep, head in specs
    ])
    report = analyze_passage(source.compile(), analysis)
    slugs = {match.concept_ref.rsplit(".", 1)[-1] for match in report.matched_skills}
    assert {slug for slug in slugs if slug.startswith("relativa-")} == expected


@pytest.mark.parametrize(("form", "lemma", "raw", "tense"), [
    ("paseábamos", "pasear", {"Tense": "Imp", "Mood": "Sub"}, "Imp"),
    ("estudiaremos", "estudiar", {"Tense": "Pres", "Mood": "Sub"}, "Fut"),
    ("estudiemos", "estudiar", {"Tense": "Pres", "Mood": "Sub"}, None),
])
def test_spanish_interpretation_keeps_raw_stanza_morphology(form, lemma, raw, tense):
    analysis = _ud_sentence(form, [(form, lemma, "VERB", raw, "root", 0)])
    analysis.analyzer = AnalyzerIdentity(
        engine="stanza", engine_version="test", model="es", model_version="test", config_digest="test",
    )
    interpreted = spanish_interpretation(analysis)
    assert analysis.tokens[0].morphology == raw
    if tense is None:
        assert interpreted is analysis
    else:
        assert interpreted.tokens[0].morphology == {
            "Tense": tense, "Mood": "Ind", "Person": "1", "Number": "Plur", "VerbForm": "Fin",
        }


@pytest.mark.parametrize(("auxiliary", "lemma", "expected"), [
    ("fue", "ser", True), ("estaba", "estar", False), ("había", "haber", False),
])
def test_mexican_spanish_passive_accepts_stanza_unqualified_aux_edge(auxiliary, lemma, expected):
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    analysis = _ud_sentence(f"La noticia {auxiliary} compartida", [
        ("La", "el", "DET", {}, "det", 1), ("noticia", "noticia", "NOUN", {}, "nsubj", 3),
        (auxiliary, lemma, "AUX", {"VerbForm": "Fin"}, "aux", 3),
        ("compartida", "compartir", "VERB", {"VerbForm": "Part"}, "root", 3),
    ])
    report = analyze_passage(source.compile(), analysis)
    assert any(m.concept_ref.endswith(".pasiva-ser-participio") for m in report.matched_skills) == expected


def test_mexican_spanish_passage_counts_a_taught_connector_and_nested_conditional():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    inventory = source.compile()
    levels = {"poder-infinitivo": "a1", "sin-embargo-contraste": "b1", "podrian-condicional": "b1"}
    refs = {ref: levels[slug] for slug, ref in ProviderGraph(inventory, "b1").ids.items() if slug in levels}
    inventory = inventory.model_copy(update={"concept_levels": refs})
    analysis = _ud_sentence("Sin embargo, podrían estudiar.", [
        ("Sin", "sin", "ADP", {}, "advmod", 4), ("embargo", "embargo", "NOUN", {}, "fixed", 0),
        (",", ",", "PUNCT", {}, "punct", 4),
        ("podrían", "poder", "AUX", {"VerbForm": "Fin", "Mood": "Cnd", "Person": "3", "Number": "Plur"}, "aux", 4),
        ("estudiar", "estudiar", "VERB", {"VerbForm": "Inf"}, "root", 4),
        (".", ".", "PUNCT", {}, "punct", 4),
    ])
    current = analyze_passage(inventory, analysis)
    legacy = analyze_passage(inventory, analysis, legacy_coverage=True)
    matched_refs = {m.concept_ref for m in current.matched_skills}
    assert any(ref.endswith(".sin-embargo-contraste") for ref in matched_refs)
    assert any(ref.endswith(".podrian-condicional") for ref in matched_refs)
    assert current.skills_by_level.get("b1") == 2
    assert current.skills_by_level.get("a1") == 1
    assert not legacy.matched_chunks
    assert legacy.skills_by_level.get("b1", 0) == 1


def _wrapper_free_inventory():
    """Minimal English inventory with ZERO syntactic wrapper sets or gluing templates."""
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": "ud-pilot",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Place",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "office", "text": "office", "sense": "a workplace", "pos": "noun"},
                        {"id": "cafe", "text": "cafe", "sense": "a coffee shop", "pos": "noun"},
                    ],
                },
                {
                    "name": "People",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "colleague", "text": "colleague", "sense": "coworker", "pos": "noun"},
                        {"id": "anna", "text": "Anna", "sense": "first name", "pos": "proper_noun"},
                        {"id": "martin", "text": "Martin", "sense": "family name", "pos": "proper_noun"},
                        {"id": "ben", "text": "Ben", "sense": "first name", "pos": "proper_noun"},
                    ],
                },
                {
                    "name": "Actions",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "work", "text": "work", "sense": "do one's job", "pos": "verb"},
                        {"id": "book-verb", "text": "book", "sense": "reserve a room", "pos": "verb"},
                        {"id": "book-noun", "text": "book", "sense": "a printed volume", "pos": "noun"},
                        {"id": "book-noun-alt", "text": "book", "sense": "an accounting ledger", "pos": "noun"},
                    ],
                },
                {
                    "name": "Modifiers",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "new", "text": "new", "sense": "recently arrived", "pos": "adjective"},
                    ],
                },
                {
                    "name": "Greetings",
                    "kind": "communicative_expression",
                    "concepts": [
                        {"id": "where-are-you", "text": "where are you", "sense": "ask location"},
                    ],
                },
                {
                    "name": "Questions with does",
                    "kind": "skill",
                    "skill": {"type": "syntax", "name": "Questions with does"},
                    "concepts": [
                        {
                            "id": "does-question",
                            "auxiliary": "does",
                            "subject": "<NOUN|PROPN|PRON, effective_person=3, effective_number=Sing>",
                            "verb": "<VERB, VerbForm=Inf>",
                            "pattern": "verb -[nsubj]-> subject; verb -[aux]-> auxiliary; auxiliary << subject; subject << verb",
                        }
                    ],
                },
                {
                    "name": "Definite article",
                    "kind": "skill",
                    "skill": {"type": "function_words", "name": "Definite article"},
                    "concepts": [
                        {
                            "id": "definite-article",
                            "article": "the",
                            "noun": "<NOUN>",
                            "pattern": "noun -[det]-> article; article << noun",
                        }
                    ],
                },
                {
                    "name": "Adjective before noun",
                    "kind": "skill",
                    "skill": {"type": "word_order", "name": "Adjective before noun"},
                    "concepts": [
                        {
                            "id": "adjective-before-noun",
                            "adjective": "<ADJ>",
                            "noun": "<NOUN>",
                            "pattern": "noun -[amod]-> adjective; adjective << noun",
                        }
                    ],
                },
                {
                    "name": "Locative at",
                    "kind": "skill",
                    "skill": {"type": "function_words", "name": "Locative at"},
                    "concepts": [
                        {
                            "id": "at-place",
                            "preposition": "at",
                            "place": "<Place>",
                            "governor": "<VERB|AUX>",
                            "pattern": "governor -[obl]-> place; place -[case]-> preposition; preposition << place",
                        }
                    ],
                },
            ],
        }
    ).compile()


@pytest.mark.parametrize(("subject", "morphology", "expected"), [
    ("I", {"Person": "1", "Number": "Sing"}, {"do"}),
    ("I", {"Person": "1"}, {"do"}),
    ("you", {"Person": "2"}, {"do", "are"}),
    ("you", {"Person": "2", "Number": "Sing"}, {"do", "are"}),
    ("we", {"Person": "1", "Number": "Plur"}, {"do", "are"}),
    ("they", {"Person": "3", "Number": "Plur"}, {"do", "are"}),
    ("they", {"Number": "Plur"}, {"do", "are"}),
    ("she", {"Person": "3", "Number": "Sing"}, set()),
    ("she", {"Person": "3"}, set()),
    ("you", {}, set()),
])
def test_person_number_alternatives_preserve_pairs_and_require_explicit_partial_readings(subject, morphology, expected):
    accepted = set()
    for auxiliary, relation, predicate, pos, readings in (
        ("do", "aux", "work", "VERB", "1|1Sing|1Plur|2|2Sing|2Plur|3Plur|Plur"),
        ("are", "cop", "ready", "ADJ", "1Plur|2|2Sing|2Plur|3Plur|Plur"),
    ):
        analysis = _ud_sentence(f"{auxiliary} {subject} {predicate}", [
            (auxiliary, auxiliary, "AUX", {}, relation, 2),
            (subject, subject, "PRON", morphology, "nsubj", 2),
            (predicate, predicate, pos, {}, "root", 2),
        ])
        matcher = {
            "pattern": "head -[aux|cop]-> aux; head -[nsubj]-> subject; aux << subject; subject << head",
            "roles": {"head": "<VERB|ADJ>", "aux": auxiliary, "subject": f"<PRON, effective_person_number={readings}>"},
        }
        if match_exported_matcher_definition("concept:question", matcher, analysis):
            accepted.add(auxiliary)
    assert accepted == expected


def test_ud_enrichment_effective_number_person_and_initial_sound():
    coord = _ud_sentence(
        "Anna and Ben work.",
        [
            ("Anna", "Anna", "PROPN", {"Number": "Sing"}, "nsubj", 3),
            ("and", "and", "CCONJ", {}, "cc", 2),
            ("Ben", "Ben", "PROPN", {"Number": "Sing"}, "conj", 0),
            ("work", "work", "VERB", {"VerbForm": "Fin"}, "root", 3),
            (".", ".", "PUNCT", {}, "punct", 3),
        ],
    )
    assert effective_number(coord, 0) == "Plur"
    assert effective_person(coord, 0) == "3"

    disj = _ud_sentence(
        "Anna or Ben works.",
        [
            ("Anna", "Anna", "PROPN", {"Number": "Sing"}, "nsubj", 3),
            ("or", "or", "CCONJ", {}, "cc", 2),
            ("Ben", "Ben", "PROPN", {"Number": "Sing"}, "conj", 0),
            ("works", "work", "VERB", {"VerbForm": "Fin"}, "root", 3),
            (".", ".", "PUNCT", {}, "punct", 3),
        ],
    )
    assert effective_number(disj, 0) == "Sing"
    matcher = {
        "pattern": "verb -[nsubj]-> subject",
        "roles": {"verb": "<VERB>", "subject": "<PROPN, effective_person_number=3Plur>"},
    }
    assert match_exported_matcher_definition("concept:plural", matcher, coord)
    assert not match_exported_matcher_definition("concept:plural", matcher, disj)

    np = _ud_sentence(
        "a new office",
        [
            ("a", "a", "DET", {}, "det", 2),
            ("new", "new", "ADJ", {}, "amod", 2),
            ("office", "office", "NOUN", {"Number": "Sing"}, "root", 2),
        ],
    )
    assert effective_initial_sound(np, 2, language="en") == "consonant"

    hour = _ud_sentence(
        "an hour",
        [
            ("an", "a", "DET", {}, "det", 1),
            ("hour", "hour", "NOUN", {"Number": "Sing"}, "root", 1),
        ],
    )
    assert effective_initial_sound(hour, 1, language="en") == "vowel"

    uni = _ud_sentence(
        "a university",
        [
            ("a", "a", "DET", {}, "det", 1),
            ("university", "university", "NOUN", {"Number": "Sing"}, "root", 1),
        ],
    )
    assert effective_initial_sound(uni, 1, language="en") == "consonant"


def test_open_world_ud_patterns_close_sentence_with_zero_wrapper_sets():
    inventory = _wrapper_free_inventory()
    graph = ProviderGraph(inventory)
    analysis = _ud_sentence(
        "Does the new colleague work at the office?",
        [
            ("Does", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 4),
            ("the", "the", "DET", {}, "det", 3),
            ("new", "new", "ADJ", {}, "amod", 3),
            ("colleague", "colleague", "NOUN", {"Number": "Sing"}, "nsubj", 4),
            ("work", "work", "VERB", {"VerbForm": "Inf"}, "root", 4),
            ("at", "at", "ADP", {}, "case", 7),
            ("the", "the", "DET", {}, "det", 7),
            ("office", "office", "NOUN", {"Number": "Sing"}, "obl", 4),
            ("?", "?", "PUNCT", {}, "punct", 4),
        ],
    )
    report = analyze_passage(inventory, analysis)
    matched_ids = {graph.definition(m.concept_ref).authoring_id for m in report.matched_skills}
    assert matched_ids == {"does-question", "definite-article", "adjective-before-noun", "at-place"}
    assert report.lexical_coverage == 1.0
    assert report.unmatched_tokens == []
    assert report.unexplained_core_edges == []

    # Coordinated plural subject must NOT trigger 3sg does-question!
    plural_analysis = _ud_sentence(
        "Does Anna and Ben work?",
        [
            ("Does", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 4),
            ("Anna", "Anna", "PROPN", {"Number": "Sing"}, "nsubj", 4),
            ("and", "and", "CCONJ", {}, "cc", 3),
            ("Ben", "Ben", "PROPN", {"Number": "Sing"}, "conj", 1),
            ("work", "work", "VERB", {"VerbForm": "Inf"}, "root", 4),
            ("?", "?", "PUNCT", {}, "punct", 4),
        ],
    )
    plural_report = analyze_passage(inventory, plural_analysis)
    plural_ids = {graph.definition(m.concept_ref).authoring_id for m in plural_report.matched_skills}
    assert "does-question" not in plural_ids


def test_mexican_spanish_noun_citation_article_is_separate_from_realized_article():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "spanish-citations",
        "language": "es-mx",
        "concept_sets": [
            {"name": "Servicios", "kind": "lexical", "concepts": [
                {"id": "farmacia", "text": "la farmacia", "pos": "noun", "sense": "Lugar donde se venden medicamentos"},
            ]},
            {"name": "Artículos", "kind": "skill", "skill": {"type": "function_words"}, "concepts": [
                {"id": "una", "text": "una Sustantivo", "pattern": "nombre -[det]-> articulo; articulo << nombre",
                 "nombre": "<NOUN, Gender=Fem, Number=Sing>", "articulo": "una"},
            ]},
        ],
    }).compile()
    analysis = _ud_sentence("Una farmacia", [
        ("Una", "uno", "DET", {"Gender": "Fem", "Number": "Sing"}, "det", 1),
        ("farmacia", "farmacia", "NOUN", {"Gender": "Fem", "Number": "Sing"}, "root", 1),
    ])
    annotation = "[Una [farmacia](concept:farmacia)](concept:una)"
    assert not validate_annotation(inventory, annotation, analysis=analysis).issues
    assert analyze_passage(inventory, analysis).lexical_coverage == 1.0


def test_mexican_spanish_proper_names_keep_their_article():
    assert lexical_citation_head("El Salvador", "es-mx", "proper_noun") is None


def test_korean_passage_uses_segmented_heads_and_preserves_ambiguity():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "korean-citations",
        "language": "ko-kr",
        "concept_sets": [
            {"name": "낱말", "kind": "lexical", "concepts": [
                {"id": "home", "text": "집", "pos": "noun", "sense": "사는 곳"},
                {"id": "pear", "text": "배", "pos": "noun", "sense": "먹는 과일"},
                {"id": "boat", "text": "배", "pos": "noun", "sense": "물 위에서 타는 것"},
                {"id": "eat", "text": "먹다", "pos": "verb", "sense": "음식을 입에 넣어 삼키다"},
                {"id": "read", "text": "읽다", "pos": "verb", "sense": "글을 보고 이해하다"},
                {"id": "ink", "text": "먹", "pos": "noun", "sense": "글씨 쓰는 재료"},
            ]},
        ],
    }).compile()
    sentence = _ud_sentence("집에서도 배를 먹어요", [
        ("집에서도", "집+에서+도", "ADV", {}, "obl", 2),
        ("배를", "배+를", "NOUN", {}, "obj", 2),
        ("먹어요", "먹+어+요", "VERB", {}, "root", 2),
    ])
    report = analyze_passage(inventory, sentence)
    graph = ProviderGraph(inventory)
    assert set(report.matched_lexical_refs) == {graph.resolve_ref(ref) for ref in ("home", "pear", "boat", "eat")}
    assert report.lexical_coverage == 1
    ambiguous, = report.polysemous_tokens
    assert sentence.text[ambiguous.start:ambiguous.end] == "배를"
    assert set(ambiguous.candidate_refs) == {graph.resolve_ref(ref) for ref in ("pear", "boat")}
    assert not analyze_passage(inventory, sentence, legacy_coverage=True).matched_lexical_refs

    # No segmentation, a compound, and a conflicting surface should all abstain.
    uncertain = _ud_sentence("집에 배추 물을", [
        ("집에", "집에", "ADV", {}, "obl", 1),
        ("배추", "배+추", "NOUN", {}, "root", 1),
        ("물을", "배+를", "NOUN", {}, "obj", 1),
    ])
    assert not analyze_passage(inventory, uncertain).matched_lexical_refs

    # A complete predicate still needs evidence for the intended lexical target.
    predicate = _ud_sentence("먹어요", [("먹어요", "먹+어+요", "VERB", {}, "root", 0)])
    assert not validate_annotation(inventory, "[먹어요](concept:eat)", analysis=predicate).issues
    wrong = validate_annotation(inventory, "[먹어요](concept:read)", analysis=predicate)
    assert any(issue.code == "lexical_lemma_mismatch" for issue in wrong.issues)
    conflicting = _ud_sentence("읽어요", [("읽어요", "먹+어+요", "VERB", {}, "root", 0)])
    assert not analyze_passage(inventory, conflicting).matched_lexical_refs


@pytest.fixture(scope="module")
def korean_form_inventory():
    return CourseInventoryAuthoringSource.model_validate({
        "course": "korean-endings",
        "language": "ko-kr",
        "concept_sets": [
            {"name": "낱말", "kind": "lexical", "concepts": [
                {"id": "meet", "text": "만나다", "pos": "verb", "sense": "직접 보다"},
                {"id": "read", "text": "읽다", "pos": "verb", "sense": "글을 보고 이해하다"},
                {"id": "drink", "text": "마시다", "pos": "verb", "sense": "목으로 넘기다"},
                {"id": "see", "text": "보다", "pos": "verb", "sense": "눈으로 확인하다"},
                {"id": "become", "text": "되다", "pos": "verb", "sense": "바뀌다"},
                {"id": "study", "text": "공부하다", "pos": "verb", "sense": "배우다"},
                {"id": "return", "text": "돌아가다", "pos": "verb", "sense": "떠난 곳으로 다시 가다"},
                {"id": "fun", "text": "재미있다", "pos": "adjective", "sense": "즐겁다"},
                {"id": "far", "text": "멀다", "pos": "adjective", "sense": "거리가 길다"},
                {"id": "heavy", "text": "무겁다", "pos": "adjective", "sense": "무게가 많이 나가다"},
                {"id": "narrow", "text": "좁다", "pos": "adjective", "sense": "폭이 작다"},
                {"id": "grill", "text": "굽다", "pos": "verb", "sense": "불에 익히다"},
                {"id": "help", "text": "돕다", "pos": "verb", "sense": "힘을 보태다"},
                {"id": "build", "text": "짓다", "pos": "verb", "sense": "건물을 세우다"},
                {"id": "better", "text": "낫다", "pos": "adjective", "sense": "더 좋다"},
                {"id": "wash", "text": "씻다", "pos": "verb", "sense": "물로 닦다"},
                {"id": "choose", "text": "고르다", "pos": "verb", "sense": "한 가지를 선택하다"},
                {"id": "sing", "text": "부르다", "pos": "verb", "sense": "노래를 하다"},
                {"id": "blue", "text": "파랗다", "pos": "adjective", "sense": "파란색이다"},
                {"id": "round", "text": "동그랗다", "pos": "adjective", "sense": "모양이 둥글다"},
                {"id": "good", "text": "좋다", "pos": "adjective", "sense": "마음에 들다"},
                {"id": "write", "text": "쓰다", "pos": "verb", "sense": "글을 적다"},
                {"id": "busy", "text": "바쁘다", "pos": "adjective", "sense": "할 일이 많다"},
                {"id": "send", "text": "보내다", "pos": "verb", "sense": "전달하다"},
                {"id": "borrow", "text": "빌리다", "pos": "verb", "sense": "나중에 돌려주기로 하고 쓰다"},
                {"id": "school", "text": "학교", "pos": "noun", "sense": "학생들이 배우는 곳"},
                {"id": "student", "text": "학생", "pos": "noun", "sense": "학교에서 배우는 사람"},
                {"id": "cat", "text": "고양이", "pos": "noun", "sense": "집에서 기르는 작은 동물"},
                {"id": "ice-cream", "text": "아이스크림", "pos": "noun", "sense": "얼린 간식"},
            ]},
        ],
    }).compile()


@pytest.mark.parametrize(("surface", "lemma", "expected"), [
    ("만날", "만나+ㄹ", "meet"),
    ("만날까요", "만나+ㄹ까+요", "meet"),
    ("읽을까요", "읽+ㄹ까요", "read"),
    ("읽었다", "읽+었+다", "read"),
    ("공부해요", "공부+해+요", "study"),
    ("공부했어요", "공부+했+어요", "study"),
    ("만난", "만나+ㄴ", "meet"),
    ("만납니다", "만나+ㅂ니다", "meet"),
    ("읽은", "읽+ㄴ", "read"),
    ("읽을", "읽+을", "read"),
    ("읽을", "읽+ㄹ", "read"),
    ("마셔요", "마시+어+요", "drink"),
    ("봤어요", "보+았+어+요", "see"),
    ("돼요", "되+어요", "become"),
    ("공부했어요", "공부+하+였+어+요", "study"),
    ("파란", "파랗+ㄴ", "blue"),
    ("파래요", "파랗+아+요", "blue"),
    ("파랬어요", "파랗+았+어+요", "blue"),
    ("파란", "파랗+ㄹ", None),
    ("동그란", "동그랗+ㄴ", "round"),
    ("동그래요", "동그랗+아요", "round"),
    ("동그란", "동그랗+ㄹ", None),
    ("존", "좋+ㄴ", None),
    ("써", "쓰+어", "write"),
    ("썼어요", "쓰+었+어+요", "write"),
    ("쌌어요", "쓰+았+어+요", None),
    ("바빠요", "바쁘+아+요", "busy"),
    ("바뻐요", "바쁘+어+요", None),
    ("보내", "보내+어", "send"),
    ("보냈어요", "보내+었+어+요", "send"),
    ("보냈어요", "보내+어+요", None),
    ("빌림", "빌리+ㅁ", "borrow"),
    ("빌림", "빌리+ㄴ", None),
    ("빌린", "빌리+ㅁ", None),
    ("빌림다", "빌리+ㅁ+다", None),
    ("멂", "멀+ㅁ", "far"),
    ("멈", "멀+ㅁ", None),
    ("구워요", "굽+어+요", "grill"),
    ("구웠어요", "굽+었+어요", "grill"),
    ("구울까요", "굽+ㄹ까요", "grill"),
    ("굽고", "굽+고", "grill"),
    ("도와요", "돕+아요", "help"),
    ("도워요", "돕+어요", None),
    ("도우면", "돕+으면", "help"),
    ("무거운", "무겁+은", "heavy"),
    ("무겁은", "무겁+은", None),
    ("무거워도", "무겁+어도", "heavy"),
    ("무거와요", "무겁+아요", None),
    ("무거웠어요", "무겁+어+요", None),
    ("좁은", "좁+ㄴ", "narrow"),
    ("조운", "좁+ㄴ", None),
    ("나아요", "낫+아+요", "better"),
    ("나았어요", "낫+았+어요", "better"),
    ("나어요", "낫+어+요", None),
    ("지어요", "짓+어+요", "build"),
    ("지을", "짓+ㄹ", "build"),
    ("지은", "짓+은", "build"),
    ("지은", "짓+ㄹ", None),
    ("씻어요", "씻+어+요", "wash"),
    ("씨어요", "씻+어+요", None),
    ("골라요", "고르+아요", "choose"),
    ("골랐어요", "고르+았+어+요", "choose"),
    ("골러요", "고르+어+요", None),
    ("고라요", "고르+아+요", None),
    ("불렀어요", "부르+었+어+요", "sing"),
    ("불렀어요", "부르+어+요", None),
    ("만난", "만나+ㄹ", None),
    ("갈", "만나+ㄹ", None),
    ("읽은", "읽+ㄹ", None),
    ("봤어요", "보+아+요", None),
    ("썼어요", "보+았+어+요", None),
    ("마셔요", "마시++어+요", None),
])
def test_korean_ending_must_reconstruct_syllable(korean_form_inventory, surface, lemma, expected):
    inventory = korean_form_inventory
    form = _ud_sentence(surface, [(surface, lemma, "VERB", {}, "root", 0)])
    match = analyze_passage(inventory, form)
    expected_refs = {ProviderGraph(inventory).resolve_ref(expected)} if expected else set()
    assert set(match.matched_lexical_refs) == expected_refs
    for key in {"meet", "read", expected} - {None}:
        check = validate_annotation(inventory, f"[{surface}](concept:{key})", analysis=form)
        assert any(issue.code == "lexical_lemma_mismatch" for issue in check.issues) == (key != expected)


@pytest.mark.parametrize(("surface", "lemma", "marked", "verified"), [
    ("읽어요", "읽+어+요", "[읽](concept:read)어요", True),
    ("마셔요", "마시+어+요", "[마셔](concept:drink)요", True),
    ("봤어요", "보+았+어+요", "[봤](concept:see)어요", True),
    ("만날까요", "만나+ㄹ까+요", "[만날](concept:meet)까요", True),
    ("구워요", "굽+어+요", "[구워](concept:grill)요", True),
    ("구워요", "굽+어+요", "[구](concept:grill)워요", False),
    ("구울까요", "굽+ㄹ까+요", "[구울](concept:grill)까요", True),
    ("굽고", "굽+고", "[굽](concept:grill)고", True),
    ("나아요", "낫+아요", "[나아](concept:better)요", True),
    ("나아요", "낫+아요", "[나](concept:better)아요", False),
    ("지어요", "짓+어+요", "[지어](concept:build)요", True),
    ("골라요", "고르+아요", "[골라](concept:choose)요", True),
    ("골라요", "고르+아요", "[골](concept:choose)라요", False),
    ("마셔요", "마시+어+요", "[마](concept:drink)셔요", False),
    ("마셔요", "마시+어+요", "마[셔요](concept:drink)", False),
    ("읽어요", "읽+어+요", "[읽어](concept:read)요", False),
    ("읽어요", "읽+어+요", "[읽](concept:meet)어요", False),
    ("읽어요", "읽어요", "[읽](concept:read)어요", False),
    ("읽어요", "보+았+어+요", "[읽](concept:see)어요", False),
])
def test_korean_nested_stem_needs_a_matching_span_and_whole_word(korean_form_inventory, surface, lemma, marked, verified):
    analysis = _ud_sentence(surface, [(surface, lemma, "VERB", {}, "root", 0)])
    result = validate_annotation(korean_form_inventory, marked, analysis=analysis, validation_closure="open")
    assert any(c.code == "word_form_unchecked" for c in result.unchecked_checks) != verified


@pytest.mark.parametrize(("surface", "lemma", "pos", "expected"), [
    ("학교에서", "학교+에+서", "CCONJ", "school"),
    ("학생이에요", "학생+이+에요", "VERB", "student"),
    ("학교예요", "학교+예+요", "NOUN", "school"),
    ("학생이다", "학생+이+다", "VERB", "student"),
    ("고양이를", "고양+이+를", "PROPN", "cat"),
    ("아이스크림을", "아이스+크림+을", "NOUN", "ice-cream"),
    ("재미있는", "재미+있+는", "ADJ", "fun"),
    ("무거운", "무겁+ㄴ", "ADJ", "heavy"),
    ("먼", "멀+ㄴ", "ADJ", "far"),
    ("돌아가다", "돌아+가+다", "CCONJ", "return"),
    ("학생예요", "학생+예+요", "VERB", None),
    ("학교예요", "학생+이+에요", "VERB", None),
    ("학교밖", "학교+밖", "NOUN", None),
    ("학교에서", "학교에서", "ADV", None),
    ("학교를", "학생+를", "NOUN", None),
    ("무거울", "무겁+ㄴ", "ADJ", None),
])
def test_korean_compounds_and_dictionary_forms(korean_form_inventory, surface, lemma, pos, expected):
    form = _ud_sentence(surface, [(surface, lemma, pos, {}, "root", 0)])
    match = analyze_passage(korean_form_inventory, form)
    expected_refs = {ProviderGraph(korean_form_inventory).resolve_ref(expected)} if expected else set()
    assert set(match.matched_lexical_refs) == expected_refs


@pytest.mark.parametrize(("text", "expected"), [
    ("¿Cómo te llamas?", ["¿Cómo te llamas?"]),
    ("¡Alto!", ["¡Alto!"]),
    ("Mucho gusto.", ["Mucho gusto."]),
    ("Mucho gusto, Ana.", ["Mucho gusto"]),
    ("Mucho gustoso.", []),
    ("remucho gusto.", []),
])
def test_passage_chunk_bounds_preserve_span_and_allow_optional_period(text, expected):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "spanish-expressions", "language": "es-mx",
        "concept_sets": [{"name": "Expresiones", "kind": "communicative_expression", "concepts": [
            {"text": "¿Cómo te llamas?", "sense": "Pregunta por el nombre"},
            {"text": "¡Alto!", "sense": "Orden de detenerse"},
            {"text": "Mucho gusto.", "sense": "Saludo al conocer a alguien"},
        ]}],
    }).compile()
    analysis = LinguisticAnalysis(text=text, tokens=[
        AnalysisToken(text=token.group(), start=token.start(), end=token.end())
        for token in re.finditer(r"\w+|[^\w\s]", text)
    ])
    report = analyze_passage(inventory, analysis)
    assert [text[match.start:match.end] for match in report.matched_chunks] == expected
    assert not analyze_passage(inventory, analysis, legacy_coverage=True).matched_chunks


def test_typed_grammar_anchor_credits_only_the_declared_word_at_its_level():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "spanish-anchors", "language": "es-mx",
        "concept_sets": [{
            "name": "Relativas", "kind": "skill", "level": "a2", "skill": {"type": "clause_linking"},
            "concepts": [{"id": "relativa-que", "text": "Antecedente que Oración",
                "coverage_anchors": ["que"], "pattern": "nombre -[acl:relcl]-> predicado; predicado -[nsubj]-> que",
                "nombre": "<NOUN>", "predicado": "<VERB>", "que": "<PRON, lemma=que>"}],
        }],
    }).compile()
    analysis = _ud_sentence("Infante que bosqueja", [
        ("Infante", "infante", "NOUN", {}, "root", 0),
        ("que", "que", "PRON", {}, "nsubj", 2),
        ("bosqueja", "bosquejar", "VERB", {}, "acl:relcl", 0),
    ])
    report = analyze_passage(inventory, analysis, level="a1")
    assert [token.text for token in report.unmatched_tokens] == ["Infante", "bosqueja"]
    assert [token.text for token in report.later_level_tokens] == ["que"]
    assert report.matched_token_count == report.grammar_only_token_count == 1
    assert report.matched_lexical_refs == []
    assert report.prepared_token_count == 0
    assert analyze_passage(inventory, analysis, level="a2").prepared_token_count == 1
    assert analyze_passage(inventory, analysis, legacy_coverage=True).matched_token_count == 0


def test_spanish_progressive_only_propagates_to_gerunds_sharing_the_same_auxiliary():
    _, library = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    inventory = library.compile()
    graph = ProviderGraph(inventory)
    finite = {"VerbForm": "Fin"}
    gerund = {"VerbForm": "Ger"}
    shared = _ud_sentence("Estaban limpiando y pintando", [
        ("Estaban", "estar", "AUX", finite, "aux", 1),
        ("limpiando", "limpiar", "VERB", gerund, "root", 1),
        ("y", "y", "CCONJ", {}, "cc", 3),
        ("pintando", "pintar", "VERB", gerund, "conj", 1),
    ])
    separate = _ud_sentence("Estaban limpiando y siguieron pintando", [
        ("Estaban", "estar", "AUX", finite, "aux", 1),
        ("limpiando", "limpiar", "VERB", gerund, "root", 1),
        ("y", "y", "CCONJ", {}, "cc", 4),
        ("siguieron", "seguir", "AUX", finite, "aux", 4),
        ("pintando", "pintar", "VERB", gerund, "conj", 1),
    ])
    for facts, covered in ((shared, {"limpiando", "pintando"}), (separate, {"limpiando"})):
        report = analyze_passage(inventory, facts, graph=graph)
        assert {binding.text for match in report.matched_skills if match.concept_ref.endswith(".estar-gerundio")
                for binding in match.bindings if binding.role in {"primera", "accion"}} == covered


def test_mexican_spanish_conditional_accepts_finite_copula_under_adjective():
    _, library = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    inventory = library.compile()
    indicative = {"Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin"}
    result = {"Person": "1", "Number": "Plur", **indicative}
    graph = ProviderGraph(inventory)

    def hits(analysis):
        report = analyze_passage(inventory, analysis, graph=graph)
        return {graph.definition(match.concept_ref).authoring_id for match in report.matched_skills}

    condition = _ud_sentence(
        "Si está cerrado, regresamos mañana.",
        [
            ("Si", "si", "SCONJ", {}, "mark", 2),
            ("está", "estar", "AUX", indicative, "cop", 2),
            ("cerrado", "cerrado", "ADJ", {}, "advcl", 4),
            (",", ",", "PUNCT", {}, "punct", 2),
            ("regresamos", "regresar", "VERB", result, "root", 4),
            ("mañana", "mañana", "ADV", {}, "advmod", 4),
            (".", ".", "PUNCT", {}, "punct", 4),
        ],
    )
    question = _ud_sentence(
        "Preguntó si estaba abierto.",
        [
            ("Preguntó", "preguntar", "VERB", {**indicative, "Tense": "Past"}, "root", 0),
            ("si", "si", "SCONJ", {}, "mark", 3),
            ("estaba", "estar", "AUX", {**indicative, "Tense": "Imp"}, "cop", 3),
            ("abierto", "abierto", "ADJ", {}, "ccomp", 0),
            (".", ".", "PUNCT", {}, "punct", 0),
        ],
    )

    assert "si-condicion-abierta" in hits(condition)
    assert "si-condicion-abierta" not in hits(question)
    assert "preguntar-si-reporte" in hits(question)


def test_mexican_spanish_shared_imperfect_uses_subject_evidence():
    _, library = load_library(Path(__file__).resolve().parents[1] / "libraries" / "es-mx")
    inventory = library.compile()
    graph = ProviderGraph(inventory)
    imperfect = {"Mood": "Ind", "Tense": "Imp", "Number": "Sing", "Person": "3", "VerbForm": "Fin"}
    coordinated = _ud_sentence(
        "Yo compraba y trabajaba.",
        [
            ("Yo", "yo", "PRON", {"Person": "1"}, "nsubj", 1),
            ("compraba", "comprar", "VERB", imperfect, "root", 1),
            ("y", "y", "CCONJ", {}, "cc", 3),
            ("trabajaba", "trabajar", "VERB", imperfect, "conj", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    implicit = _ud_sentence(
        "Compraba.",
        [
            ("Compraba", "comprar", "VERB", imperfect, "root", 0),
            (".", ".", "PUNCT", {}, "punct", 0),
        ],
    )

    explicit_hits = analyze_passage(inventory, coordinated, graph=graph).matched_skills
    first_person = [
        match for match in explicit_hits
        if graph.definition(match.concept_ref).authoring_id == "imperfecto-ar-primera-singular"
    ]
    assert len(first_person) == 2
    implicit_refs = {
        graph.definition(match.concept_ref).authoring_id
        for match in analyze_passage(inventory, implicit, graph=graph).matched_skills
    }
    assert "imperfecto-ar-singular-compartido" in implicit_refs
    assert "imperfecto-ar-tercera-singular" not in implicit_refs


def test_tiered_closure_exempts_peripheral_ud_relations_and_flags_core_edges():
    assert is_peripheral_ud_relation("flat:name")
    assert is_peripheral_ud_relation("discourse")
    assert is_peripheral_ud_relation("parataxis")
    assert not is_peripheral_ud_relation("obl")
    assert not is_peripheral_ud_relation("acl:relcl")
    assert not is_peripheral_ud_relation("compound:prt")

    inventory = _wrapper_free_inventory()
    # "Well, does Anna Martin work at the office?" has discourse + flat:name (both peripheral).
    analysis = _ud_sentence(
        "Well, does Anna Martin work at the office?",
        [
            ("Well", "well", "INTJ", {}, "discourse", 5),
            (",", ",", "PUNCT", {}, "punct", 0),
            ("does", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 5),
            ("Anna", "Anna", "PROPN", {"Number": "Sing"}, "nsubj", 5),
            ("Martin", "Martin", "PROPN", {"Number": "Sing"}, "flat:name", 3),
            ("work", "work", "VERB", {"VerbForm": "Inf"}, "root", 5),
            ("at", "at", "ADP", {}, "case", 8),
            ("the", "the", "DET", {}, "det", 8),
            ("office", "office", "NOUN", {"Number": "Sing"}, "obl", 5),
            ("?", "?", "PUNCT", {}, "punct", 5),
        ],
    )
    report = analyze_passage(inventory, analysis)
    assert report.unexplained_core_edges == []
    assert report.peripheral_edges_ignored == 2

    # Unmodeled core edge (advmod) MUST still be reported.
    with_advmod = _ud_sentence(
        "Does Anna work quickly?",
        [
            ("Does", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 2),
            ("Anna", "Anna", "PROPN", {"Number": "Sing"}, "nsubj", 2),
            ("work", "work", "VERB", {"VerbForm": "Inf"}, "root", 2),
            ("quickly", "quickly", "ADV", {}, "advmod", 2),
            ("?", "?", "PUNCT", {}, "punct", 2),
        ],
    )
    adv_report = analyze_passage(inventory, with_advmod)
    assert [e.message for e in adv_report.unexplained_core_edges] == [
        "No matched Concept explains work -[advmod]-> quickly."
    ]
    assert [t.text for t in adv_report.unmatched_tokens] == ["quickly"]


def test_open_world_passage_analyzer_flags_polysemy_chunks_and_unknown_words():
    inventory = _wrapper_free_inventory()
    analysis = _ud_sentence(
        "Where are you? The book.",
        [
            ("Where", "where", "ADV", {}, "advmod", 1),
            ("are", "be", "AUX", {}, "root", 1),
            ("you", "you", "PRON", {}, "nsubj", 1),
            ("?", "?", "PUNCT", {}, "punct", 1),
            ("The", "the", "DET", {}, "det", 5),
            ("book", "book", "NOUN", {"Number": "Sing"}, "root", 5),
            (".", ".", "PUNCT", {}, "punct", 5),
        ],
    )
    report = analyze_passage(inventory, analysis)
    assert len(report.matched_chunks) == 1
    assert report.matched_chunks[0].text == "Where are you"
    assert len(report.polysemous_tokens) == 1
    assert report.polysemous_tokens[0].text == "book"
    assert len(report.polysemous_tokens[0].candidate_refs) == 2
    assert report.unexplained_core_edges == []


def test_udpipe_provider_configuration_and_dispatch(monkeypatch, tmp_path):
    fake_python = tmp_path / "python"
    fake_python.write_text("")
    monkeypatch.setenv("OPENL2_UDPIPE_PYTHON", str(fake_python))
    monkeypatch.setenv("OPENL2_UDPIPE_MODELS", '{"de": "de-gsd"}')
    runtime, model = udpipe_configuration("de")
    assert runtime == fake_python
    assert model == "de-gsd"

    sample = _ud_sentence("Work.", [("Work", "work", "VERB", {}, "root", 0), (".", ".", "PUNCT", {}, "punct", 0)])
    monkeypatch.setattr("openl2.courses.analysis_provider.udpipe_analyses", lambda texts, **kwargs: [sample])
    preview = analyze_text("en", "Work.", analyzer="udpipe")
    assert preview.source == "udpipe"
    assert preview.analysis == sample


def test_validate_annotation_passes_strict_closure_without_wrapper_sets():
    inventory = _wrapper_free_inventory()
    analysis = _ud_sentence(
        "Does the new colleague work at the office?",
        [
            ("Does", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 4),
            ("the", "the", "DET", {}, "det", 3),
            ("new", "new", "ADJ", {}, "amod", 3),
            ("colleague", "colleague", "NOUN", {"Number": "Sing"}, "nsubj", 4),
            ("work", "work", "VERB", {"VerbForm": "Inf"}, "root", 4),
            ("at", "at", "ADP", {}, "case", 7),
            ("the", "the", "DET", {}, "det", 7),
            ("office", "office", "NOUN", {"Number": "Sing"}, "obl", 4),
            ("?", "?", "PUNCT", {}, "punct", 4),
        ],
    )
    markup = "Does the [new](concept:new) [colleague](concept:colleague) [work](concept:work) at the [office](concept:office)?"
    result = validate_annotation(inventory, markup, analysis=analysis)
    assert result.issues == []
    assert len(result.dependency_matches) == 5


def test_word_order_rule_cannot_accidentally_license_verb_conjugation():
    """Finding 1: a word_order rule checking VerbForm=Fin must not grant morphological credit."""
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "morph-gate",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Lexical",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "she", "text": "she", "sense": "female pronoun", "pos": "pronoun"},
                        {"id": "often", "text": "often", "sense": "frequently", "pos": "adverb"},
                        {"id": "work", "text": "work", "sense": "do one's job", "pos": "verb"},
                    ],
                },
                {
                    "name": "Subject before verb",
                    "kind": "skill",
                    "skill": {"type": "word_order", "name": "Subject before verb"},
                    "concepts": [
                        {
                            "id": "subject-order",
                            "subject": "<PRON>",
                            "verb": "<VERB>",
                            "pattern": "verb -[nsubj]-> subject; subject << verb",
                        }
                    ],
                },
                {
                    "name": "Frequency before verb",
                    "kind": "skill",
                    "skill": {"type": "word_order", "name": "Frequency before verb"},
                    "concepts": [
                        {
                            "id": "freq-before",
                            "adverb": "often",
                            "verb": "<VERB, VerbForm=Fin>",
                            "pattern": "verb -[advmod]-> adverb; adverb < verb",
                        }
                    ],
                },
            ],
        }
    ).compile()
    analysis = _ud_sentence(
        "She often works.",
        [
            ("She", "she", "PRON", {"Number": "Sing", "Person": "3"}, "nsubj", 2),
            ("often", "often", "ADV", {}, "advmod", 2),
            ("works", "work", "VERB", {"Number": "Sing", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"}, "root", 2),
            (".", ".", "PUNCT", {}, "punct", 2),
        ],
    )
    markup = "[She](concept:she) [often](concept:often) [works](concept:work)."
    result = validate_annotation(inventory, markup, analysis=analysis)
    assert any(i.code == "unlicensed_verb_realization" for i in result.issues)


def test_passage_profiler_separates_inventory_recognition_from_level_preparation():
    """Finding 2: later-level vocabulary is recognized in the course but not prepared at A1."""
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "level-gate",
            "language": "en",
            "concept_sets": [
                {
                    "name": "A1 nouns",
                    "level": "a1",
                    "kind": "lexical",
                    "concepts": [{"id": "office", "text": "office", "sense": "workplace", "pos": "noun"}],
                },
                {
                    "name": "A2 nouns",
                    "level": "a2",
                    "kind": "lexical",
                    "concepts": [{"id": "booking", "text": "booking", "sense": "reservation", "pos": "noun"}],
                },
            ],
        }
    ).compile()
    analysis = _ud_sentence(
        "Booking.",
        [
            ("Booking", "booking", "NOUN", {"Number": "Sing"}, "root", 0),
            (".", ".", "PUNCT", {}, "punct", 0),
        ],
    )
    report = analyze_passage(inventory, analysis, level="a1")
    assert report.lexical_coverage == 1.0
    assert report.prepared_coverage == 0.0
    assert report.prepared_token_count == 0
    assert [t.text for t in report.later_level_tokens] == ["Booking"]


def test_empty_semantic_provider_admits_zero_fillers():
    """Finding 3: an empty Concept Set provider must never match unrelated nouns."""
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "empty-provider-gate",
            "language": "en",
            "concept_sets": [
                {"name": "Places", "kind": "lexical", "concepts": []},
                {
                    "name": "Objects",
                    "kind": "lexical",
                    "concepts": [{"id": "book", "text": "book", "sense": "volume", "pos": "noun"}],
                },
                {
                    "name": "Locative at",
                    "kind": "skill",
                    "skill": {"type": "function_words", "name": "Locative at"},
                    "concepts": [
                        {
                            "id": "at-place",
                            "preposition": "at",
                            "place": "<Places>",
                            "pattern": "place -[case]-> preposition; preposition << place",
                        }
                    ],
                },
            ],
        }
    ).compile()
    analysis = _ud_sentence(
        "at book",
        [
            ("at", "at", "ADP", {}, "case", 1),
            ("book", "book", "NOUN", {"Number": "Sing"}, "root", 1),
        ],
    )
    report = analyze_passage(inventory, analysis)
    assert report.matched_skills == []


def test_propose_annotations_preserves_multi_sense_ambiguity():
    """Finding 4: both valid noun senses of 'book' stay available to the author."""
    inventory = _wrapper_free_inventory()
    analysis = _ud_sentence(
        "The book.",
        [
            ("The", "the", "DET", {}, "det", 1),
            ("book", "book", "NOUN", {"Number": "Sing"}, "root", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    proposals = propose_annotations(inventory, analysis.text, analysis=analysis)
    assert proposals.valid_candidate_count == 2
    assert proposals.state == "ambiguous"


def test_peripheral_edges_remain_visible_in_report():
    inventory = _wrapper_free_inventory()
    analysis = _ud_sentence(
        "Work, work.",
        [
            ("Work", "work", "VERB", {}, "root", 0),
            (",", ",", "PUNCT", {}, "punct", 0),
            ("work", "work", "VERB", {}, "parataxis", 0),
            (".", ".", "PUNCT", {}, "punct", 0),
        ],
    )
    report = analyze_passage(inventory, analysis)
    assert report.unexplained_core_edges == []
    assert [e.message for e in report.peripheral_edges] == ["Work -[parataxis]-> work"]


@pytest.mark.parametrize(
    "task,exercise,expected_new",
    [
        ("location", "OWN-LOCATION", {"i-am-2", "at-place-2", "the-place", "cafe"}),
        ("work-update", "OFTEN-WORKS", {"often", "frequency-before"}),
        ("work-update", "OFTEN-THERE", {"frequency-after"}),
        ("work-update", "WORKING-NOW", {"progressive"}),
        ("team-update", "THEY-WORK", {"they", "plural-present"}),
        ("team-update", "TEAM-WORKS", {"and-people"}),
        ("ask-location", "ASK-COLLEAGUE", {"the-person", "colleague"}),
    ],
)
def test_work_location_acceptance_gate_checkpoints_and_withholding(task, exercise, expected_new):
    """Acceptance gate: Work Location sentences close at their real checkpoints and fail when withheld."""
    course = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses" / "work-location")
    session = text_context_session(course, "main")
    location = TextLocation(level="main", task_id=f"work-location.{task}", lesson_type="core", exercise_id=exercise)
    material = text_context(course, location, _session=session)
    prepared = material.available_concept_refs | material.presentation_target_refs
    refs = {session.graph.resolve_ref(name) for name in expected_new}
    assert refs <= prepared

    after = propose_annotations(
        session.context.target_inventory,
        material.text,
        level="main",
        analysis=material.linguistic_analysis.analysis,
        prepared=prepared,
        _matcher=session.matcher(material.linguistic_analysis),
    )
    assert after.valid_candidate_count >= 1

    for withheld in refs:
        without = propose_annotations(
            session.context.target_inventory,
            material.text,
            level="main",
            analysis=material.linguistic_analysis.analysis,
            prepared=prepared - {withheld},
            _matcher=session.matcher(material.linguistic_analysis),
        )
        assert without.valid_candidate_count == 0


def test_unknown_name_leaves_surrounding_grammar_detectable():
    course = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses" / "work-location")
    inventory = course.focus_view.context().target_inventory
    graph = ProviderGraph(inventory, "main")
    analysis = _ud_sentence(
        "Lukas works at the office.",
        [
            ("Lukas", "Lukas", "PROPN", {"Number": "Sing"}, "nsubj", 1),
            ("works", "work", "VERB", {"Number": "Sing", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"}, "root", 1),
            ("at", "at", "ADP", {}, "case", 4),
            ("the", "the", "DET", {}, "det", 4),
            ("office", "office", "NOUN", {"Number": "Sing"}, "obl", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    report = analyze_passage(inventory, analysis, level="main")
    assert [t.text for t in report.unmatched_tokens] == ["Lukas"]
    matched_ids = {graph.definition(m.concept_ref).authoring_id for m in report.matched_skills}
    assert {"at-place-2", "the-place"} <= matched_ids


def test_load_passages_from_path_formats(tmp_path):
    source_dir = tmp_path / "source-data"
    source_dir.mkdir()
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "ignored.json").write_text('["Should be skipped."]', encoding="utf-8")
    (source_dir / "tuples.json").write_text(
        json.dumps([["cat", 1, 1, "A cat sits."], ["cat", 1, 2, "It waits."], ["shop", 1, 1, "Hello."]]),
        encoding="utf-8",
    )
    (source_dir / "mapping.json").write_text(
        json.dumps({"dialogue": ["Hi.", "How are you?"]}),
        encoding="utf-8",
    )
    (source_dir / "list.json").write_text(json.dumps(["One line.", "Two lines."]), encoding="utf-8")
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Title\n\n## First\nHello world. Bye.\n\n## Second\nGood morning.\n", encoding="utf-8")

    dir_passages = load_passages_from_path(tmp_path)
    assert [(p.name, len(p.sentences)) for p in dir_passages] == [
        ("list", 2),
        ("dialogue", 2),
        ("cat", 2),
        ("shop", 1),
    ]
    md_passages = load_passages_from_path(md_file)
    assert [(p.name, list(p.sentences)) for p in md_passages] == [
        ("First", ["Hello world.", "Bye."]),
        ("Second", ["Good morning."]),
    ]


def test_analyze_passage_corpus_aggregates_stats(tmp_path):
    course = CourseWorkspace.from_level(Path(__file__).resolve().parents[1] / "courses" / "work-location")
    inventory = course.focus_view.context().target_inventory
    passage_file = tmp_path / "sample.json"
    passage_file.write_text(json.dumps(["Lukas works at the office."]), encoding="utf-8")
    passages = load_passages_from_path(passage_file)

    analysis = _ud_sentence(
        "Lukas works at the office.",
        [
            ("Lukas", "Lukas", "PROPN", {"Number": "Sing"}, "nsubj", 1),
            ("works", "work", "VERB", {"Number": "Sing", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"}, "root", 1),
            ("at", "at", "ADP", {}, "case", 4),
            ("the", "the", "DET", {}, "det", 4),
            ("office", "office", "NOUN", {"Number": "Sing"}, "obl", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    report = analyze_passage_corpus(inventory, passages, lambda _s: analysis, level="main", top_n=5)
    assert report.passage_count == 1
    assert report.sentence_count == 1
    assert report.content_token_count == 5
    assert report.matched_token_count == 4
    assert [m.lemma for m in report.top_missing_lemmas] == ["lukas"]
    assert report.passages[0].name == "sample"


def test_without_constraint_blocks_negated_and_auxiliary_clauses():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Present simple",
                    "kind": "skill",
                    "skill": {"type": "morphology", "name": "Present simple"},
                    "concepts": [
                        {
                            "id": "affirmative-present",
                            "text": "they <Verb>",
                            "pattern": "verb -[nsubj]-> subject; subject << verb",
                            "without": "verb -[aux|aux:pass]-> _; verb -[advmod]-> not/n't",
                            "subject": "they",
                            "verb": "<VERB, VerbForm=Fin, Tense=Pres>",
                        }
                    ],
                },
            ],
        }
    ).compile()
    affirmative = _ud_sentence(
        "They work.",
        [
            ("They", "they", "PRON", {"Number": "Plur", "Person": "3"}, "nsubj", 1),
            ("work", "work", "VERB", {"Tense": "Pres", "VerbForm": "Fin"}, "root", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    negated = _ud_sentence(
        "They don't work.",
        [
            ("They", "they", "PRON", {"Number": "Plur", "Person": "3"}, "nsubj", 3),
            ("do", "do", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 3),
            ("n't", "not", "PART", {"Polarity": "Neg"}, "advmod", 3),
            ("work", "work", "VERB", {"Tense": "Pres", "VerbForm": "Fin"}, "root", 3),
            (".", ".", "PUNCT", {}, "punct", 3),
        ],
    )
    assert len(analyze_passage(inventory, affirmative).matched_skills) == 1
    assert len(analyze_passage(inventory, negated).matched_skills) == 0


def test_specificity_pruning_supersedes_generic_subset_but_keeps_composition():
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "en",
            "concept_sets": [
                {
                    "name": "Direct object",
                    "kind": "skill",
                    "skill": {"type": "word_order", "name": "Direct object"},
                    "concepts": [
                        {
                            "id": "generic-obj",
                            "text": "<Verb> <Obj>",
                            "pattern": "verb -[obj]-> obj",
                            "verb": "<VERB>",
                            "obj": "<NOUN|PRON>",
                        }
                    ],
                },
                {
                    "name": "Object relative",
                    "kind": "skill",
                    "skill": {"type": "syntax", "name": "Object relative"},
                    "concepts": [
                        {
                            "id": "obj-relcl",
                            "text": "<Noun> that <Clause>",
                            "pattern": "noun -[acl:relcl]-> verb; verb -[obj]-> rel",
                            "noun": "<NOUN>",
                            "verb": "<VERB>",
                            "rel": "that",
                        }
                    ],
                },
                {
                    "name": "Passive",
                    "kind": "skill",
                    "skill": {"type": "syntax", "name": "Passive"},
                    "concepts": [
                        {
                            "id": "passive-be",
                            "text": "was <Participle>",
                            "pattern": "verb -[aux:pass]-> aux; verb -[nsubj:pass]-> subj",
                            "verb": "<VERB>",
                            "aux": "was",
                            "subj": "<NOUN|PRON>",
                        }
                    ],
                },
                {
                    "name": "Subject relative",
                    "kind": "skill",
                    "skill": {"type": "syntax", "name": "Subject relative"},
                    "concepts": [
                        {
                            "id": "subj-relcl",
                            "text": "<Noun> that <Verb>",
                            "pattern": "noun -[acl:relcl]-> verb; verb -[nsubj|nsubj:pass]-> rel",
                            "noun": "<NOUN>",
                            "verb": "<VERB>",
                            "rel": "that",
                        }
                    ],
                },
            ],
        }
    ).compile()
    graph = ProviderGraph(inventory)

    # 1. Generic verb-[obj]->obj is strictly subsumed by obj-relcl and pruned.
    obj_rel = _ud_sentence(
        "the book that I read",
        [
            ("the", "the", "DET", {}, "det", 1),
            ("book", "book", "NOUN", {}, "root", 1),
            ("that", "that", "PRON", {}, "obj", 4),
            ("I", "I", "PRON", {}, "nsubj", 4),
            ("read", "read", "VERB", {}, "acl:relcl", 1),
        ],
    )
    matched_obj_rel = {graph.definition(m.concept_ref).authoring_id for m in analyze_passage(inventory, obj_rel).matched_skills}
    assert matched_obj_rel == {"obj-relcl"}

    # 2. Compositional overlap (subject relative + passive) has neither edge set a subset of the other: BOTH kept.
    comp = _ud_sentence(
        "the letter that was sent",
        [
            ("the", "the", "DET", {}, "det", 1),
            ("letter", "letter", "NOUN", {}, "root", 1),
            ("that", "that", "PRON", {}, "nsubj:pass", 4),
            ("was", "be", "AUX", {}, "aux:pass", 4),
            ("sent", "send", "VERB", {}, "acl:relcl", 1),
        ],
    )
    matched_comp = {graph.definition(m.concept_ref).authoring_id for m in analyze_passage(inventory, comp).matched_skills}
    assert matched_comp == {"subj-relcl", "passive-be"}


def test_german_inverted_v2_modal_and_citation_article_plurale_tantum():
    """German V2/Yes-No inversion (Kannst du), citation-article nouns (die Kopfschmerzen),
    and verbal UD skills (ich habe) licensing conjugated verbs without blocking object edges."""
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "de-regression",
            "language": "de",
            "concept_sets": [
                {
                    "name": "Lexical",
                    "kind": "lexical",
                    "concepts": [
                        {"id": "ich", "text": "ich", "sense": "I", "pos": "pronoun"},
                        {"id": "du", "text": "du", "sense": "you", "pos": "pronoun"},
                        {"id": "haben", "text": "haben", "sense": "have", "pos": "verb"},
                        {"id": "schwimmen", "text": "schwimmen", "sense": "swim", "pos": "verb"},
                        {"id": "kopfschmerzen", "text": "die Kopfschmerzen", "sense": "headache", "pos": "noun"},
                    ],
                },
                {
                    "name": "Können",
                    "kind": "skill",
                    "skill": {"type": "morphology", "name": "du kannst"},
                    "concepts": [
                        {
                            "id": "du-kannst",
                            "text": "du kannst",
                            "pattern": {
                                "any_of": [
                                    "action -[nsubj]-> subject; action -[aux]-> modal; subject << modal",
                                    "action -[nsubj]-> subject; action -[aux]-> modal; modal << subject",
                                ]
                            },
                            "subject": "du",
                            "modal": "kannst",
                            "action": "<VERB>",
                        }
                    ],
                },
                {
                    "name": "Haben",
                    "kind": "skill",
                    "skill": {"type": "morphology", "name": "ich habe"},
                    "concepts": [
                        {
                            "id": "ich-habe",
                            "text": "ich habe",
                            "pattern": "verb -[nsubj]-> subject; subject << verb",
                            "subject": "ich",
                            "verb": "habe",
                        }
                    ],
                },
                {
                    "name": "Verb mit Objekt",
                    "kind": "skill",
                    "skill": {"type": "construction", "name": "Akkusativobjekt"},
                    "concepts": [
                        {
                            "id": "verb-obj",
                            "pattern": "verb -[obj]-> object",
                            "verb": "<VERB|AUX>",
                            "object": "<NOUN>",
                        }
                    ],
                },
            ],
        }
    ).compile()

    # 1. Inverted Yes/No modal: 'Kannst du schwimmen?' matches 'du kannst' despite reversed surface order.
    inv_analysis = _ud_sentence(
        "Kannst du schwimmen?",
        [
            ("Kannst", "können", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 2),
            ("du", "du", "PRON", {"Case": "Nom", "Number": "Sing", "Person": "2"}, "nsubj", 2),
            ("schwimmen", "schwimmen", "VERB", {"VerbForm": "Inf"}, "root", 2),
            ("?", "?", "PUNCT", {}, "punct", 2),
        ],
    )
    inv_res = validate_annotation(
        inventory,
        "[Kannst du](concept:du-kannst) [schwimmen](concept:schwimmen)?",
        analysis=inv_analysis,
    )
    assert inv_res.issues == []

    # 2. Bare plurale tantum 'Kopfschmerzen' (canonical 'die Kopfschmerzen') needs no plural rule,
    #    and '[Ich habe]' (verbal UD skill) does not block 'verb-obj' from explaining 'habe -[obj]-> Kopfschmerzen'.
    health_analysis = _ud_sentence(
        "Ich habe Kopfschmerzen.",
        [
            ("Ich", "ich", "PRON", {"Case": "Nom", "Number": "Sing", "Person": "1"}, "nsubj", 1),
            ("habe", "haben", "VERB", {"Number": "Sing", "Person": "1", "Tense": "Pres", "VerbForm": "Fin"}, "root", 1),
            ("Kopfschmerzen", "Kopfschmerzen", "NOUN", {"Case": "Acc", "Number": "Plur"}, "obj", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    health_res = validate_annotation(
        inventory,
        "[Ich habe](concept:ich-habe) [Kopfschmerzen](concept:kopfschmerzen).",
        analysis=health_analysis,
    )
    assert health_res.issues == []
    assert any(m.concept_ref.endswith("verb-obj") or "verb-obj" in m.concept_ref for m in health_res.dependency_matches)


@pytest.mark.skipif(importlib.util.find_spec("spacy_udpipe") is None, reason="spacy-udpipe not installed")
@pytest.mark.parametrize(
    "lang,text,expected_deps",
    [
        ("en", "She works at the office.", {"nsubj", "case", "det", "obl"}),
        ("de", "Sie arbeitet im Büro.", {"nsubj", "obl"}),
        ("fr", "Elle travaille au bureau.", {"nsubj", "obl"}),
    ],
)
def test_live_udpipe_multilingual_ud_v2_parity(lang, text, expected_deps):
    analyses = udpipe_analyses([text], language=lang)
    assert len(analyses) == 1
    deps = {t.dependency.split(":")[0] for t in analyses[0].tokens if t.dependency}
    assert expected_deps <= deps


def test_skills_by_level_shadows_redundant_higher_level_and_duplicate_footprints():
    """Higher-level semantic sub-senses with identical token footprints to an earlier level
    should not inflate skills_by_level, and duplicate same-level footprints count once."""
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "cefr",
            "language": "en",
            "concept_sets": [
                {
                    "name": "A1 Location",
                    "kind": "skill",
                    "level": "a1",
                    "skill": {"type": "syntax", "name": "Location in"},
                    "concepts": [
                        {
                            "id": "in-place",
                            "text": "in <place>",
                            "pattern": "noun -[case]-> prep; prep << noun",
                            "prep": "in",
                            "noun": "<NOUN|PROPN>",
                        }
                    ],
                },
                {
                    "name": "A2 Image Location",
                    "kind": "skill",
                    "level": "a2",
                    "skill": {"type": "syntax", "name": "Image in"},
                    "concepts": [
                        {
                            "id": "in-image",
                            "text": "in <image>",
                            "pattern": "noun -[case]-> prep; prep << noun",
                            "prep": "in",
                            "noun": "<NOUN|PROPN>",
                        }
                    ],
                },
                {
                    "name": "A2 Material Of",
                    "kind": "skill",
                    "level": "a2",
                    "skill": {"type": "syntax", "name": "Material of"},
                    "concepts": [
                        {
                            "id": "of-material",
                            "text": "of <material>",
                            "pattern": "noun -[case]-> prep; prep << noun",
                            "prep": "of",
                            "noun": "<NOUN>",
                        },
                        {
                            "id": "of-whole",
                            "text": "of <whole>",
                            "pattern": "noun -[case]-> prep; prep << noun",
                            "prep": "of",
                            "noun": "<NOUN>",
                        },
                    ],
                },
            ],
        }
    ).compile()

    in_madrid = _ud_sentence(
        "in Madrid",
        [
            ("in", "in", "ADP", {}, "case", 1),
            ("Madrid", "Madrid", "PROPN", {}, "root", 1),
        ],
    )
    rep_in = analyze_passage(inventory, in_madrid, level="a2")
    assert rep_in.skills_by_level == {"a1": 1}

    of_coffee = _ud_sentence(
        "of coffee",
        [
            ("of", "of", "ADP", {}, "case", 1),
            ("coffee", "coffee", "NOUN", {}, "root", 1),
        ],
    )
    rep_of = analyze_passage(inventory, of_coffee, level="a2")
    assert rep_of.skills_by_level == {"a2": 1}


def test_german_in_distinguishes_dative_location_from_accusative_destination():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "de")
    inventory = source.compile()
    in_slugs = {"in", "in-ort-im-dativ", "de2-in-ziel"}

    cases = [
        (
            "Ich bin in der Stadt.",
            [
                ("Ich", "ich", "PRON", {"Case": "Nom"}, "nsubj", 4),
                ("bin", "sein", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("in", "in", "ADP", {}, "case", 4),
                ("der", "der", "DET", {"Case": "Dat", "Definite": "Def"}, "det", 4),
                ("Stadt", "Stadt", "NOUN", {"Case": "Dat", "Gender": "Fem", "Number": "Sing"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            {"in-ort-im-dativ"},
        ),
        (
            "Ich bin im Park.",
            [
                ("Ich", "ich", "PRON", {"Case": "Nom"}, "nsubj", 3),
                ("bin", "sein", "AUX", {"VerbForm": "Fin"}, "cop", 3),
                ("im", "in", "ADP", {}, "case", 3),
                ("Park", "Park", "NOUN", {"Case": "Dat", "Gender": "Masc", "Number": "Sing"}, "root", 3),
                (".", ".", "PUNCT", {}, "punct", 3),
            ],
            {"in-ort-im-dativ"},
        ),
        (
            "Ich wohne in Berlin.",
            [
                ("Ich", "ich", "PRON", {"Case": "Nom"}, "nsubj", 1),
                ("wohne", "wohnen", "VERB", {"VerbForm": "Fin"}, "root", 1),
                ("in", "in", "ADP", {}, "case", 3),
                ("Berlin", "Berlin", "PROPN", {"Case": "Dat", "Number": "Sing"}, "obl", 1),
                (".", ".", "PUNCT", {}, "punct", 1),
            ],
            {"in"},
        ),
        (
            "Ich gehe in die Stadt.",
            [
                ("Ich", "ich", "PRON", {"Case": "Nom"}, "nsubj", 1),
                ("gehe", "gehen", "VERB", {"VerbForm": "Fin"}, "root", 1),
                ("in", "in", "ADP", {}, "case", 4),
                ("die", "der", "DET", {"Case": "Acc", "Definite": "Def"}, "det", 4),
                ("Stadt", "Stadt", "NOUN", {"Case": "Acc", "Gender": "Fem", "Number": "Sing"}, "obl", 1),
                (".", ".", "PUNCT", {}, "punct", 1),
            ],
            {"de2-in-ziel"},
        ),
        (
            "Ich gehe ins Kino.",
            [
                ("Ich", "ich", "PRON", {"Case": "Nom"}, "nsubj", 1),
                ("gehe", "gehen", "VERB", {"VerbForm": "Fin"}, "root", 1),
                ("ins", "in", "ADP", {}, "case", 3),
                ("Kino", "Kino", "NOUN", {"Case": "Acc", "Gender": "Neut", "Number": "Sing"}, "obl", 1),
                (".", ".", "PUNCT", {}, "punct", 1),
            ],
            {"de2-in-ziel"},
        ),
    ]

    for text, specs, expected in cases:
        report = analyze_passage(inventory, _ud_sentence(text, specs))
        matched = {m.concept_ref.rsplit(".", 1)[-1] for m in report.matched_skills}
        assert matched & in_slugs == expected, f"{text!r}: got {matched & in_slugs}, expected {expected}"


def test_dutch_bare_role_excludes_location_age_and_modified_nouns():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "nl-nl")
    graph = ProviderGraph(source.compile())
    ref = graph.resolve_ref("zijn-role")

    def has_role(noun, *modifiers, location=False):
        # Dutch analyses can put a place under zijn as an oblique or
        # put the copula under the place with a case marker.
        head = 1 if location else 2 + len(modifiers)
        specs = [
            ("Ik", "ik", "PRON", {}, "nsubj", head),
            ("ben", "zijn", "AUX", {"VerbForm": "Fin"}, "root" if location else "cop", head),
            *((word, word, pos, {}, relation, 2 + len(modifiers)) for word, pos, relation in modifiers),
            (noun, noun, "NOUN", {}, "obl" if location else "root", head),
        ]
        analysis = _ud_sentence(" ".join(row[0] for row in specs), specs)
        return bool(match_dependencies(ref, graph.concepts[ref], None, analysis, None, set(), language="nl"))

    assert has_role("student")
    assert has_role("verpleegkundige")
    assert not has_role("station", ("bij", "ADP", "case"), ("het", "DET", "det"), location=True)
    assert not has_role("school", ("op", "ADP", "case"))
    assert not has_role("jaar", ("achttien", "NUM", "nummod"))
    assert not has_role("docent", ("de", "DET", "det"))
    assert not has_role("kok", ("zelfstandig", "ADJ", "amod"))


def test_dutch_present_endings_require_the_right_tense_number_and_stem():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "nl-nl")
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    endings = {
        "ik", "regular-present-wij", "regular-present-zij-meervoud",
        "regular-present-derde-plus-t", "regular-present-derde-final-t",
        "regular-present-jij-plus-t", "regular-present-jij-final-t",
    }

    def forms(subject, word, lemma, *, tense="Pres", number="Sing"):
        analysis = _ud_sentence(f"{subject} {word}", [
            (subject, subject.lower(), "PRON", {"Number": number}, "nsubj", 1),
            (word, lemma, "VERB", {"VerbForm": "Fin", "Tense": tense, "Number": number}, "root", 1),
        ])
        return {
            m.concept_ref.rsplit(".", 1)[-1]
            for m in analyze_passage(inventory, analysis, graph=graph).matched_skills
        } & endings

    assert forms("Ik", "werk", "werken") == {"ik"}
    assert forms("Hij", "vertrekt", "vertrekken") == {"regular-present-derde-plus-t"}
    assert forms("Hij", "vertrok", "vertrekken", tense="Past") == set()
    assert forms("Wij", "werken", "werken", number="Plur") == {"regular-present-wij"}
    assert forms("Wij", "werkten", "werken", number="Plur", tense="Past") == set()
    assert forms("Zij", "melden", "melden", number="Plur") == {"regular-present-zij-meervoud"}
    assert forms("Zij", "wacht", "wachten") == {"regular-present-derde-final-t"}
    assert forms("Jij", "praat", "praten") == {"regular-present-jij-final-t"}
    assert forms("Jij", "werkt", "werken") == {"regular-present-jij-plus-t"}


def test_dutch_bare_superlative_st_requires_regular_stem_plus_st():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "nl-nl")
    inventory = source.compile()

    cases = [
        (
            "Deze auto is het grootst.",
            [
                ("Deze", "deze", "DET", {"PronType": "Dem"}, "det", 1),
                ("auto", "auto", "NOUN", {"Number": "Sing"}, "nsubj", 4),
                ("is", "zijn", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("het", "het", "DET", {"Definite": "Def", "PronType": "Art"}, "det", 4),
                ("grootst", "groot", "ADJ", {"Degree": "Sup"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            True,
        ),
        (
            "Deze auto is het grootst.",
            [
                ("Deze", "deze", "DET", {"PronType": "Dem"}, "det", 1),
                ("auto", "auto", "NOUN", {"Number": "Sing"}, "nsubj", 3),
                ("is", "zijn", "AUX", {"VerbForm": "Fin"}, "cop", 3),
                ("het", "het", "DET", {"Definite": "Def", "PronType": "Art"}, "root", 3),
                ("grootst", "groot", "ADJ", {"Degree": "Sup"}, "fixed", 3),
                (".", ".", "PUNCT", {}, "punct", 3),
            ],
            True,
        ),
        (
            "Dit is het best.",
            [
                ("Dit", "dit", "PRON", {"PronType": "Dem"}, "nsubj", 3),
                ("is", "zijn", "AUX", {"VerbForm": "Fin"}, "cop", 3),
                ("het", "het", "DET", {"Definite": "Def", "PronType": "Art"}, "det", 3),
                ("best", "goed", "ADJ", {"Degree": "Sup"}, "root", 3),
                (".", ".", "PUNCT", {}, "punct", 3),
            ],
            False,
        ),
        (
            "De grootste auto.",
            [
                ("De", "de", "DET", {"Definite": "Def", "PronType": "Art"}, "det", 2),
                ("grootste", "groot", "ADJ", {"Degree": "Sup"}, "amod", 2),
                ("auto", "auto", "NOUN", {"Number": "Sing"}, "root", 2),
                (".", ".", "PUNCT", {}, "punct", 2),
            ],
            False,
        ),
    ]

    for text, specs, expected in cases:
        report = analyze_passage(inventory, _ud_sentence(text, specs))
        matched = any(m.concept_ref.endswith(".superlative-st") for m in report.matched_skills)
        assert matched is expected, f"{text!r}: superlative-st matched={matched}, expected={expected}"


def test_french_comparative_fallback_excludes_overt_superlative():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "fr")
    inventory = source.compile()
    degree_slugs = {"fr-comparatif-plus", "fr-comparatif-moins", "fr-superlatif-relatif"}

    cases = [
        (
            "Cette chambre est plus grande.",
            [
                ("Cette", "ce", "DET", {"Gender": "Fem", "Number": "Sing"}, "det", 1),
                ("chambre", "chambre", "NOUN", {"Gender": "Fem", "Number": "Sing"}, "nsubj", 4),
                ("est", "être", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("plus", "plus", "ADV", {}, "advmod", 4),
                ("grande", "grand", "ADJ", {"Gender": "Fem", "Number": "Sing"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            {"fr-comparatif-plus"},
        ),
        (
            "Cette chambre est moins chère.",
            [
                ("Cette", "ce", "DET", {"Gender": "Fem", "Number": "Sing"}, "det", 1),
                ("chambre", "chambre", "NOUN", {"Gender": "Fem", "Number": "Sing"}, "nsubj", 4),
                ("est", "être", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("moins", "moins", "ADV", {}, "advmod", 4),
                ("chère", "cher", "ADJ", {"Gender": "Fem", "Number": "Sing"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            {"fr-comparatif-moins"},
        ),
        (
            "C'est la plus grande.",
            [
                ("C'", "ce", "PRON", {"PronType": "Dem"}, "nsubj", 4),
                ("est", "être", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("la", "le", "DET", {"Definite": "Def", "Gender": "Fem", "Number": "Sing"}, "det", 4),
                ("plus", "plus", "ADV", {}, "advmod", 4),
                ("grande", "grand", "ADJ", {"Gender": "Fem", "Number": "Sing"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            {"fr-superlatif-relatif"},
        ),
        (
            "C'est la chambre la plus calme.",
            [
                ("C'", "ce", "PRON", {"PronType": "Dem"}, "nsubj", 3),
                ("est", "être", "AUX", {"VerbForm": "Fin"}, "cop", 3),
                ("la", "le", "DET", {"Definite": "Def", "Gender": "Fem", "Number": "Sing"}, "det", 3),
                ("chambre", "chambre", "NOUN", {"Gender": "Fem", "Number": "Sing"}, "root", 3),
                ("la", "le", "DET", {"Definite": "Def", "Gender": "Fem", "Number": "Sing"}, "det", 6),
                ("plus", "plus", "ADV", {}, "advmod", 6),
                ("calme", "calme", "ADJ", {"Gender": "Fem", "Number": "Sing"}, "nmod", 3),
                (".", ".", "PUNCT", {}, "punct", 3),
            ],
            {"fr-superlatif-relatif"},
        ),
        (
            "C'est le moins cher.",
            [
                ("C'", "ce", "PRON", {"PronType": "Dem"}, "nsubj", 4),
                ("est", "être", "AUX", {"VerbForm": "Fin"}, "cop", 4),
                ("le", "le", "DET", {"Definite": "Def", "Gender": "Masc", "Number": "Sing"}, "det", 4),
                ("moins", "moins", "ADV", {}, "advmod", 4),
                ("cher", "cher", "ADJ", {"Gender": "Masc", "Number": "Sing"}, "root", 4),
                (".", ".", "PUNCT", {}, "punct", 4),
            ],
            {"fr-superlatif-relatif"},
        ),
    ]

    for text, specs, expected in cases:
        report = analyze_passage(inventory, _ud_sentence(text, specs))
        matched = {m.concept_ref.rsplit(".", 1)[-1] for m in report.matched_skills}
        assert matched & degree_slugs == expected, f"{text!r}: got {matched & degree_slugs}, expected {expected}"


def test_lexical_features_fail_closed_and_disambiguate_quantifiers_and_polysemy():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "en")
    inventory = source.compile()
    graph = ProviderGraph(inventory)

    def _quant_analysis(text: str, art: str, quant: str, noun: str, lemma: str, num: str = "Sing") -> LinguisticAnalysis:
        return _ud_sentence(
            text,
            [
                (art, art.lower(), "DET", {}, "det", 2),
                (quant, quant.lower(), "ADJ", {}, "amod", 2),
                (noun, lemma, "NOUN", {"Number": num}, "root", 2),
            ],
        )

    # 1. Pilot English quantifiers distinguish uncountable vs countable via countability feature.
    little_rice = analyze_passage(inventory, _quant_analysis("a little rice", "a", "little", "rice", "rice"), graph=graph)
    assert "a-little-more-quantifiers" in {m.concept_ref.rsplit(".", 1)[-1] for m in little_rice.matched_skills}

    little_dog = analyze_passage(inventory, _quant_analysis("a little dog", "a", "little", "dog", "dog"), graph=graph)
    assert "a-little-more-quantifiers" not in {m.concept_ref.rsplit(".", 1)[-1] for m in little_dog.matched_skills}

    few_apples = analyze_passage(inventory, _quant_analysis("a few apples", "a", "few", "apples", "apple", "Plur"), graph=graph)
    assert "a-few" in {m.concept_ref.rsplit(".", 1)[-1] for m in few_apples.matched_skills}

    few_rice = analyze_passage(inventory, _quant_analysis("a few rice", "a", "few", "rice", "rice"), graph=graph)
    assert "a-few" not in {m.concept_ref.rsplit(".", 1)[-1] for m in few_rice.matched_skills}

    def _too_quant(text: str, quant: str, noun: str, lemma: str, num: str = "Sing") -> LinguisticAnalysis:
        return _ud_sentence(
            text,
            [
                ("too", "too", "ADV", {}, "advmod", 1),
                (quant, quant, "ADJ", {}, "amod", 2),
                (noun, lemma, "NOUN", {"Number": num}, "root", 2),
            ],
        )

    for text, noun, lemma in (
        ("too many tickets", "tickets", "ticket"),
        ("too many bags", "bags", "bag"),
        ("too many coffees", "coffees", "coffee"),
    ):
        slugs = {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, _too_quant(text, "many", noun, lemma, "Plur"), graph=graph).matched_skills}
        assert "too-many" in slugs, text
        assert "too-much" not in slugs, text

    much_coffee = {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, _too_quant("too much coffee", "much", "coffee", "coffee", "Sing"), graph=graph).matched_skills}
    assert "too-much" in much_coffee
    assert "too-many" not in much_coffee

    many_rice = {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, _too_quant("too many rice", "many", "rice", "rice", "Sing"), graph=graph).matched_skills}
    assert "too-many" not in many_rice
    assert "too-much" not in many_rice

    # Multi-sense lexical agreement: both 'time' (both) and 'time-duration' (uncountable) satisfy uncountable|both.
    much_time = _ud_sentence(
        "Do we have much time?",
        [
            ("Do", "do", "AUX", {"Tense": "Pres"}, "aux", 2),
            ("we", "we", "PRON", {"Number": "Plur"}, "nsubj", 2),
            ("have", "have", "VERB", {"VerbForm": "Inf"}, "root", 2),
            ("much", "much", "ADJ", {}, "amod", 4),
            ("time", "time", "NOUN", {"Number": "Sing"}, "obj", 2),
            ("?", "?", "PUNCT", {}, "punct", 2),
        ],
    )
    much_time_slugs = {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, much_time, graph=graph).matched_skills}
    assert "much" in much_time_slugs
    assert "zero-article-uncountable" not in much_time_slugs

    bare_time = _ud_sentence(
        "We need time.",
        [
            ("We", "we", "PRON", {"Number": "Plur"}, "nsubj", 1),
            ("need", "need", "VERB", {"Tense": "Pres"}, "root", 1),
            ("time", "time", "NOUN", {"Number": "Sing"}, "obj", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    assert "zero-article-uncountable" in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, bare_time, graph=graph).matched_skills}

    # Present perfect markers: yet-perfect requires negation; duration-for-perfect requires Tense=Pres on have/has.
    yet_q = _ud_sentence(
        "Have you finished yet?",
        [
            ("Have", "have", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 2),
            ("you", "you", "PRON", {}, "nsubj", 2),
            ("finished", "finish", "VERB", {"Tense": "Past", "VerbForm": "Part"}, "root", 2),
            ("yet", "yet", "ADV", {}, "advmod", 2),
            ("?", "?", "PUNCT", {}, "punct", 2),
        ],
    )
    assert "yet-perfect" not in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, yet_q, graph=graph).matched_skills}

    had_for = _ud_sentence(
        "I had worked for years.",
        [
            ("I", "I", "PRON", {}, "nsubj", 2),
            ("had", "have", "AUX", {"Tense": "Past", "VerbForm": "Fin"}, "aux", 2),
            ("worked", "work", "VERB", {"Tense": "Past", "VerbForm": "Part"}, "root", 2),
            ("for", "for", "ADP", {}, "case", 4),
            ("years", "year", "NOUN", {"Number": "Plur"}, "obl", 2),
            (".", ".", "PUNCT", {}, "punct", 2),
        ],
    )
    assert "duration-for-perfect" not in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, had_for, graph=graph).matched_skills}

    worked_for_hotel = _ud_sentence(
        "She has worked for a hotel.",
        [
            ("She", "she", "PRON", {}, "nsubj", 2),
            ("has", "have", "AUX", {"Tense": "Pres", "VerbForm": "Fin"}, "aux", 2),
            ("worked", "work", "VERB", {"Tense": "Past", "VerbForm": "Part"}, "root", 2),
            ("for", "for", "ADP", {}, "case", 5),
            ("a", "a", "DET", {}, "det", 5),
            ("hotel", "hotel", "NOUN", {"Number": "Sing"}, "obl", 2),
            (".", ".", "PUNCT", {}, "punct", 2),
        ],
    )
    assert "duration-for-perfect" not in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, worked_for_hotel, graph=graph).matched_skills}

    more_time = _ud_sentence(
        "We need more time.",
        [
            ("We", "we", "PRON", {"Number": "Plur"}, "nsubj", 1),
            ("need", "need", "VERB", {"Tense": "Pres"}, "root", 1),
            ("more", "more", "ADJ", {"Degree": "Cmp"}, "amod", 3),
            ("time", "time", "NOUN", {"Number": "Sing"}, "obj", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    assert "zero-article-uncountable" not in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, more_time, graph=graph).matched_skills}

    fewer_apples = _ud_sentence(
        "We need fewer apples.",
        [
            ("We", "we", "PRON", {"Number": "Plur"}, "nsubj", 1),
            ("need", "need", "VERB", {"Tense": "Pres"}, "root", 1),
            ("fewer", "few", "ADJ", {"Degree": "Cmp"}, "amod", 3),
            ("apples", "apple", "NOUN", {"Number": "Plur"}, "obj", 1),
            (".", ".", "PUNCT", {}, "punct", 1),
        ],
    )
    assert "zero-article-bare-plural" not in {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(inventory, fewer_apples, graph=graph).matched_skills}

    # 2. Fail-closed on both = and != when untagged / unresolved, and on multi-sense disagreement.
    neg_skill = CourseInventoryAuthoringSource.model_validate({
        "course": "test",
        "language": "en",
        "concept_sets": [{
            "name": "Not uncountable",
            "kind": "skill",
            "skill": {"name": "Not uncountable", "type": "function_words"},
            "concepts": [{
                "id": "not-mass",
                "text": "a few <noun>",
                "pattern": "noun -[det]-> art; noun -[amod]-> quant; art < quant; quant << noun",
                "art": "a",
                "quant": "few",
                "noun": "<NOUN, countability!=uncountable>",
            }],
        }],
    }).compile().skills[0].concepts[0]

    paper_analysis = _quant_analysis("a few paper", "a", "few", "paper", "paper")
    paper_tok = paper_analysis.tokens[2]
    # Unresolved token (empty occurrences): fails closed even for !=
    assert match_dependencies("concept:test.not-mass", neg_skill, None, paper_analysis, None, set(), lexical_features={}) == []
    # Disagreement across two candidate senses on the same span: fails closed
    disagree_occs = {(paper_tok.start, paper_tok.end, "concept:paper-mass"), (paper_tok.start, paper_tok.end, "concept:paper-count")}
    disagree_feats = {"concept:paper-mass": {"countability": "uncountable"}, "concept:paper-count": {"countability": "countable"}}
    assert match_dependencies("concept:test.not-mass", neg_skill, None, paper_analysis, None, disagree_occs, lexical_features=disagree_feats) == []
    # Single selected countable sense satisfies !=uncountable
    count_only = {(paper_tok.start, paper_tok.end, "concept:paper-count")}
    assert len(match_dependencies("concept:test.not-mass", neg_skill, None, paper_analysis, None, count_only, lexical_features=disagree_feats)) == 1


def test_italian_interrogatives_complements_and_scelgo_inline_examples():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "it")
    compiled = source.compile()

    parses = {
        "Che lavoro fai?": _ud_sentence("Che lavoro fai?", [
            ("Che", "che", "DET", {"PronType": "Int"}, "det", 1),
            ("lavoro", "lavoro", "NOUN", {}, "obj", 2),
            ("fai", "fare", "VERB", {}, "root", 2),
            ("?", "?", "PUNCT", {}, "punct", 2),
        ]),
        "Che succede?": _ud_sentence("Che succede?", [
            ("Che", "che", "PRON", {"PronType": "Int"}, "nsubj", 1),
            ("succede", "succedere", "VERB", {}, "root", 1),
            ("?", "?", "PUNCT", {}, "punct", 1),
        ]),
        "Conosco una persona che lavora qui.": _ud_sentence("Conosco una persona che lavora qui.", [
            ("Conosco", "conoscere", "VERB", {}, "root", 0),
            ("una", "uno", "DET", {}, "det", 2),
            ("persona", "persona", "NOUN", {}, "obj", 0),
            ("che", "che", "PRON", {"PronType": "Rel"}, "nsubj", 4),
            ("lavora", "lavorare", "VERB", {}, "acl:relcl", 2),
            ("qui", "qui", "ADV", {}, "advmod", 4),
            (".", ".", "PUNCT", {}, "punct", 0),
        ]),
        "Penso che lui venga domani.": _ud_sentence(
            "Penso che lui venga domani.",
            [
                ("Penso", "pensare", "VERB", {"Mood": "Ind", "Tense": "Pres"}, "root", 0),
                ("che", "che", "SCONJ", {}, "mark", 3),
                ("lui", "lui", "PRON", {}, "nsubj", 3),
                ("venga", "venire", "VERB", {"Mood": "Sub", "Tense": "Pres", "VerbForm": "Fin"}, "ccomp", 0),
                ("domani", "domani", "ADV", {}, "advmod", 3),
                (".", ".", "PUNCT", {}, "punct", 0),
            ],
        ),
        "Pensavo che venisse domani.": _ud_sentence(
            "Pensavo che venisse domani.",
            [
                ("Pensavo", "pensare", "VERB", {"Mood": "Ind", "Tense": "Imp"}, "root", 0),
                ("che", "che", "SCONJ", {}, "mark", 2),
                ("venisse", "venire", "VERB", {"Mood": "Sub", "Tense": "Imp", "VerbForm": "Fin"}, "ccomp", 0),
                ("domani", "domani", "ADV", {}, "advmod", 2),
                (".", ".", "PUNCT", {}, "punct", 0),
            ],
        ),
    }
    for form, number, article, noun in [("Scelgo", "Sing", "la", "camera"), ("Scegliamo", "Plur", "il", "posto")]:
        sentence = f"{form} {article} {noun}."
        morph = {"Mood": "Ind", "Tense": "Pres", "Person": "1", "Number": number, "VerbForm": "Fin"}
        parses[sentence] = _ud_sentence(sentence, [
            (form, "scegliere", "VERB", morph, "root", 0),
            (article, "il", "DET", {}, "det", 2),
            (noun, noun, "NOUN", {}, "obj", 0),
            (".", ".", "PUNCT", {}, "punct", 0),
        ])
    issues = validate_skill_examples(compiled, language="it", analyze_fn=lambda s: parses[s])
    assert issues == []


def test_cross_role_feature_equality_for_case_agreement():
    skill = CourseInventoryAuthoringSource.model_validate({
        "course": "ru-test",
        "language": "ru",
        "concept_sets": [{
            "name": "Numeral case agreement",
            "kind": "skill",
            "skill": {"name": "Numeral case agreement", "type": "morphology"},
            "concepts": [{
                "id": "ru-num-case-agree",
                "text": "<num> <noun>",
                "pattern": "noun -[nummod]-> num; num << noun; num.Case == noun.Case",
                "num": "<NUM>",
                "noun": "<NOUN>",
            }],
        }],
    }).compile().skills[0].concepts[0]

    agree = _ud_sentence(
        "на двух столах",
        [
            ("на", "на", "ADP", {}, "case", 2),
            ("двух", "два", "NUM", {"Case": "Loc"}, "nummod", 2),
            ("столах", "стол", "NOUN", {"Case": "Loc", "Number": "Plur"}, "root", 2),
        ],
    )
    disagree = _ud_sentence(
        "два стола",
        [
            ("два", "два", "NUM", {"Case": "Nom"}, "nummod", 1),
            ("стола", "стол", "NOUN", {"Case": "Gen", "Number": "Sing"}, "root", 1),
        ],
    )
    missing_case = _ud_sentence(
        "два стола",
        [
            ("два", "два", "NUM", {}, "nummod", 1),
            ("стола", "стол", "NOUN", {"Case": "Gen"}, "root", 1),
        ],
    )
    assert len(match_dependencies("concept:ru.agree", skill, None, agree, None, set(), language="ru")) == 1
    assert match_dependencies("concept:ru.agree", skill, None, disagree, None, set(), language="ru") == []
    assert match_dependencies("concept:ru.agree", skill, None, missing_case, None, set(), language="ru") == []


def test_zero_article_and_japanese_verb_class_pilots():
    # 1. English Zero article: excludes nummod ("I saw two apples") and matches bare plural/uncountable/institutional
    _, en_source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "en")
    en_inv = en_source.compile()
    en_graph = ProviderGraph(en_inv)

    coffee_bare = _ud_sentence("I drink coffee.", [
        ("I", "I", "PRON", {}, "nsubj", 1),
        ("drink", "drink", "VERB", {}, "root", 1),
        ("coffee", "coffee", "NOUN", {"Number": "Sing"}, "obj", 1),
        (".", ".", "PUNCT", {}, "punct", 1),
    ])
    coffee_det = _ud_sentence("I drink the coffee.", [
        ("I", "I", "PRON", {}, "nsubj", 1),
        ("drink", "drink", "VERB", {}, "root", 1),
        ("the", "the", "DET", {}, "det", 3),
        ("coffee", "coffee", "NOUN", {"Number": "Sing"}, "obj", 1),
        (".", ".", "PUNCT", {}, "punct", 1),
    ])
    two_apples = _ud_sentence("I saw two apples.", [
        ("I", "I", "PRON", {}, "nsubj", 1),
        ("saw", "see", "VERB", {}, "root", 1),
        ("two", "two", "NUM", {}, "nummod", 3),
        ("apples", "apple", "NOUN", {"Number": "Plur"}, "obj", 1),
        (".", ".", "PUNCT", {}, "punct", 1),
    ])
    bare_apples = _ud_sentence("I like apples.", [
        ("I", "I", "PRON", {}, "nsubj", 1),
        ("like", "like", "VERB", {}, "root", 1),
        ("apples", "apple", "NOUN", {"Number": "Plur"}, "obj", 1),
        (".", ".", "PUNCT", {}, "punct", 1),
    ])
    at_school = _ud_sentence("She is at school.", [
        ("She", "she", "PRON", {}, "nsubj", 3),
        ("is", "be", "AUX", {}, "cop", 3),
        ("at", "at", "ADP", {}, "case", 3),
        ("school", "school", "NOUN", {"Number": "Sing"}, "root", 3),
        (".", ".", "PUNCT", {}, "punct", 3),
    ])

    def _en_slugs(a: LinguisticAnalysis) -> set[str]:
        return {m.concept_ref.rsplit(".", 1)[-1] for m in analyze_passage(en_inv, a, graph=en_graph).matched_skills}

    assert "zero-article-uncountable" in _en_slugs(coffee_bare)
    assert "zero-article-uncountable" not in _en_slugs(coffee_det)
    assert "zero-article-bare-plural" in _en_slugs(bare_apples)
    assert "zero-article-bare-plural" not in _en_slugs(two_apples)
    assert "zero-article-institutional-pairing" in _en_slugs(at_school)

    # 2. Japanese ichidan vs godan verb_class pilot (食べます vs 飲みます)
    _, ja_source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "ja-jp")
    ja_compiled = ja_source.compile()
    ja_parses = {
        "食べます": _ud_sentence("食べます", [
            ("食べ", "食べる", "VERB", {}, "root", 0),
            ("ます", "ます", "AUX", {}, "aux", 0),
        ]),
        "飲みます": _ud_sentence("飲みます", [
            ("飲み", "飲む", "VERB", {}, "root", 0),
            ("ます", "ます", "AUX", {}, "aux", 0),
        ]),
        "静かな部屋": _ud_sentence("静かな部屋", [
            ("静か", "静か", "ADJ", {}, "acl", 2),
            ("な", "だ", "AUX", {}, "aux", 0),
            ("部屋", "部屋", "NOUN", {}, "root", 2),
        ]),
        "大きい部屋": _ud_sentence("大きい部屋", [
            ("大きい", "大きい", "ADJ", {}, "acl", 1),
            ("部屋", "部屋", "NOUN", {}, "root", 1),
        ]),
    }
    assert validate_skill_examples(ja_compiled, language="ja-jp", analyze_fn=lambda s: ja_parses[s]) == []


def test_japanese_polite_stem_matches_only_the_verb_immediately_before_masu():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "ja-jp")
    inventory = source.compile()
    graph = ProviderGraph(inventory)

    def forms(analysis):
        return {
            m.concept_ref.rsplit(".", 1)[-1]
            for m in analyze_passage(inventory, analysis, graph=graph).matched_skills
        } & {"ja-godan-masu", "ja-ichidan-masu"}

    # The parser attaches ます to the main verb even across ている.
    assert forms(_ud_sentence("読んでいます", [
        ("読ん", "読む", "VERB", {}, "root", 0),
        ("で", "て", "SCONJ", {}, "mark", 0),
        ("い", "居る", "VERB", {}, "fixed", 1),
        ("ます", "ます", "AUX", {}, "aux", 0),
    ])) == set()
    assert forms(_ud_sentence("待ちます", [
        ("待ち", "待つ", "VERB", {}, "root", 0),
        ("ます", "ます", "AUX", {}, "aux", 0),
    ])) == {"ja-godan-masu"}
    assert forms(_ud_sentence("閉じます", [
        ("閉じ", "閉じる", "VERB", {}, "root", 0),
        ("ます", "ます", "AUX", {}, "aux", 0),
    ])) == {"ja-ichidan-masu"}
