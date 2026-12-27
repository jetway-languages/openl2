"""Tests for UD v2 enrichment, open-world pattern matching, tiered closure, and passage analysis."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from openl2.courses.analysis_provider import analyze_text, udpipe_configuration
from openl2.courses.analysis_store import AnalysisStore, TextLocation
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.construction_matching import lexical_citation_head
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.dependency_patterns import match_dependencies, match_exported_matcher_definition
from openl2.courses.exercise_preview import ExercisePreviewContext, resolve_practice_segments_for_ref
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.learning_units import placeholder_ranges
from openl2.courses.libraries import load_library, validate_skill_examples
from openl2.courses.linguistic_analysis import (
    AnalysisToken,
    AnalyzerIdentity,
    LinguisticAnalysis,
    _stanza_doc_to_analysis,
    project_analysis,
    udpipe_analyses,
)
from openl2.courses.passage_analysis import analyze_passage, analyze_passage_corpus, load_passages_from_path
from openl2.courses.portuguese_analysis import portuguese_interpretation
from openl2.courses.spanish_analysis import spanish_interpretation
from openl2.courses.surface_alignment import interpreted_analysis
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


@pytest.mark.parametrize(("form", "raw_lemma", "infinitive", "tense"), [
    ("abro", "abrar", "abrir", "Pres"),
    ("assisto", "assistar", "assistir", "Pres"),
    ("divido", "diver", "dividir", "Pres"),
    ("aprendo", "aprer", "aprender", "Pres"),
    ("entendo", "enter", "entender", "Pres"),
    ("cuido", "cuer", "cuidar", "Pres"),
    ("odeio", "odeier", "odiar", "Pres"),
    ("sugiro", "sugiro", "sugerir", "Pres"),
    ("respondo", "respor", "responder", "Pres"),
    ("escrevo", "escrevar", "escrever", "Pres"),
    ("corro", "corro", "correr", "Pres"),
    ("devolvo", "devolvo", "devolver", "Pres"),
    ("vendo", "ver", "vender", "Pres"),
    ("saio", "saiar", "sair", "Pres"),
    ("peço", "peçar", "pedir", "Pres"),
    ("fiquei", "fiquei", "ficar", "Past"),
    ("machuquei", "machuquei", "machucar", "Past"),
    ("estudei", "estudeer", "estudar", "Past"),
    ("mudei", "mudei", "mudar", "Past"),
    ("tomei", "tomeir", "tomar", "Past"),
    ("acostumei", "acostumeir", "acostumar", "Past"),
    ("diverti", "diverti", "divertir", "Past"),
    ("cheguei", "cheguei", "chegar", "Past"),
    ("comecei", "comecer", "começar", "Past"),
])
def test_portuguese_reading_preserves_parser_facts_and_requires_subject(form, raw_lemma, infinitive, tense):
    raw = _ud_sentence(f"Eu {form}", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 1),
        (form, raw_lemma, "VERB", {"VerbForm": "Part"}, "root", 1),
    ])
    assert portuguese_interpretation(raw) is raw
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    reading = interpreted_analysis("pt-br", raw)
    assert reading.tokens[1].lemma == infinitive
    assert reading.tokens[1].morphology == {
        "Tense": tense, "Mood": "Ind", "Person": "1", "Number": "Sing", "VerbForm": "Fin",
    }
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[1].lemma == raw_lemma
    assert raw.tokens[1].morphology == {"VerbForm": "Part"}
    assert interpreted_analysis("es-mx", raw) is raw
    assert interpreted_analysis("pt-br", raw, logical=True) is raw
    raw.tokens[0].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].head_start = 3
    raw.tokens[1].pos = "NOUN"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "raw_lemma", "infinitive"), [
    ("morávamos", "morávar", "morar"),
    ("conversávamos", "conversávar", "conversar"),
    ("comíamos", "comíar", "comer"),
    ("escrevíamos", "escrevíamo", "escrever"),
    ("dividíamos", "dividíar", "dividir"),
    ("tínhamos", "tínhar", "ter"),
    ("íamos", "íamos", "ir"),
])
def test_portuguese_first_person_imperfect_requires_an_attached_subject(form, raw_lemma, infinitive):
    raw = _ud_sentence(f"Nós {form}", [
        ("Nós", "nós", "PRON", {"Person": "1"}, "nsubj", 1),
        (form, raw_lemma, "AUX" if form == "íamos" else "VERB", {"Tense": "Pres"}, "root", 1),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    recovered = interpreted_analysis("pt-br", raw)
    assert recovered.tokens[1].lemma == infinitive
    assert recovered.tokens[1].morphology == {
        "Tense": "Imp", "Mood": "Ind", "Person": "1", "Number": "Plur", "VerbForm": "Fin",
    }
    assert portuguese_interpretation(recovered) is recovered
    assert raw.tokens[1].lemma == raw_lemma and raw.tokens[1].morphology == {"Tense": "Pres"}
    raw.tokens[0].dependency = "obj"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].dependency = "nsubj"
    raw.tokens[0].pos = "NOUN"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "lemma"), [
    ("comeríamos", "comer"), ("trabalharíamos", "trabalhar"), ("trabalhamos", "trabalhar"),
    ("iríamos", "ir"), ("faríamos", "fazer"), ("participaríamos", "participar"),
])
def test_first_person_plural_conditional_and_unaccented_forms_are_preserved(form, lemma):
    raw = _ud_sentence(f"Nós {form}", [
        ("Nós", "nós", "PRON", {"Person": "1"}, "nsubj", 1),
        (form, lemma, "VERB", {"Mood": "Cnd" if form.endswith("íamos") else "Ind"}, "root", 1),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    assert portuguese_interpretation(raw) is raw


def test_practice_follows_the_same_portuguese_reading_as_construction_credit(tmp_path):
    raw = _ud_sentence("Eu me machuquei", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 2),
        ("me", "eu", "PRON", {"Person": "1"}, "obj", 2),
        ("machuquei", "machuquei", "ADJ", {"Gender": "Masc"}, "root", 2),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    raw.provenance = "spacy:pt_core_news_sm"
    store = AnalysisStore(tmp_path)
    store.save_prediction("pt-br", raw)
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "pt-br")
    graph = ProviderGraph(source.compile())
    ref = graph.resolve_ref("machuquei-me")
    context = ExercisePreviewContext(language="pt-br", skill_definitions=graph.concepts, analysis_store=store)
    assert resolve_practice_segments_for_ref(raw.text, ref, context) == [(3, 5)]
    assert store.resolve("pt-br", raw.text, None).analysis.tokens[2].pos == "ADJ"


def _pt_news_reading(text, tokens):
    analysis = _ud_sentence(text, tokens)
    analysis.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    return analysis


@pytest.mark.parametrize(("adjective", "lemma", "parser_gender", "gender"), [
    ("boas", "bom", "Masc", "Fem"),
    ("novas", "novo", "Masc", "Fem"),
    ("bons", "bom", "Fem", "Masc"),
    ("brancos", "branco", "Fem", "Masc"),
    ("felizes", "feliz", "Fem", "Fem"),
    ("grandes", "grande", "Masc", "Masc"),
])
def test_portuguese_plural_predicate_gender_follows_its_own_form(adjective, lemma, parser_gender, gender):
    raw = _pt_news_reading(f"Espero que todos sejam {adjective}", [
        ("Espero", "esperar", "VERB", {"VerbForm": "Fin"}, "root", 0),
        ("que", "que", "SCONJ", {}, "mark", 4),
        ("todos", "todo", "PRON", {"Gender": "Masc", "Number": "Plur"}, "nsubj", 4),
        ("sejam", "ser", "AUX", {"VerbForm": "Fin", "Number": "Plur"}, "cop", 4),
        (adjective, lemma, "ADJ", {"Gender": parser_gender, "Number": "Plur"}, "ccomp", 0),
    ])
    result = portuguese_interpretation(raw)
    assert result.tokens[-1].morphology["Gender"] == gender
    assert raw.tokens[-1].morphology["Gender"] == parser_gender
    assert portuguese_interpretation(result) is result
    raw.tokens[-1].pos = "NOUN"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("subject", "form", "lemma", "expected"), [
    ("eu", "visse", "vir", "ver"),
    ("eu", "viesse", "vier", "vir"),
    ("ela", "desse", "de esse", "dar"),
    ("você", "fizesse", "fizer", "fazer"),
    ("ele", "abrisse", "abrisse", "abrir"),
    ("nós", "tivéssemos", "tivéssemos", "ter"),
    ("nós", "saíssemos", "sair", "sair"),
    ("nós", "pudéssemos", "pudéssemos", "poder"),
    ("nós", "falássemos", "falásser", "falar"),
    ("eles", "dissessem", "disser", "dizer"),
    ("vocês", "dividissem", "dividisse", "dividir"),
])
def test_portuguese_imagined_condition_needs_governed_marker_and_agreement(subject, form, lemma, expected):
    person = {"eu": "1", "nós": "1"}.get(subject, "3")
    number = "Plur" if subject.endswith("s") else "Sing"
    raw = _pt_news_reading(f"Se {subject} {form}", [
        ("Se", "se", "SCONJ", {}, "mark", 2),
        (subject, subject, "PRON", {"Number": number, "Person": person}, "nsubj", 2),
        (form, lemma, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"}, "root", 2),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[2].lemma == expected
    assert reading.tokens[2].morphology == {
        "VerbForm": "Fin", "Tense": "Imp", "Mood": "Sub", "Number": number, "Person": person,
    }
    assert raw.tokens[2].lemma == lemma
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].head_start = raw.tokens[1].start
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].head_start = raw.tokens[2].start
    raw.tokens[1].morphology["Number"] = "Plur" if number == "Sing" else "Sing"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("subject", "form", "lemma", "expected"), [
    ("eu", "faria", "far", "fazer"),
    ("ela", "escolheria", "escolheriar", "escolher"),
    ("eu", "traria", "trar", "trazer"),
    ("nós", "dividiríamos", "dividiríar", "dividir"),
    ("nós", "faríamos", "faríar", "fazer"),
    ("ela", "poria", "por", "pôr"),
    ("vocês", "aceitariam", "aceitarer", "aceitar"),
    ("eles", "viriam", "virer", "vir"),
])
def test_portuguese_conditional_recovery_needs_a_verb_and_agreeing_subject(subject, form, lemma, expected):
    number = "Plur" if subject.endswith("s") else "Sing"
    person = "1" if subject in ("eu", "nós") else "3"
    raw = _pt_news_reading(f"{subject} {form}", [
        (subject, subject, "PRON", {"Number": number, "Person": person}, "nsubj", 1),
        (form, lemma, "VERB", {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Imp"}, "root", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[1].lemma == expected
    assert reading.tokens[1].morphology == {
        "VerbForm": "Fin", "Mood": "Cnd", "Number": number, "Person": person,
    }
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].pos = "PROPN"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].pos = "VERB"
    raw.tokens[0].morphology["Number"] = "Plur" if number == "Sing" else "Sing"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("subject", "form", "lemma", "tense", "expected"), [
    ("eu", "enviarei", "enviarei", "Past", "enviar"),
    ("nós", "apresentaremos", "apresentarer", "Pres", "apresentar"),
    ("nós", "discutiremos", "discutirer", "Pres", "discutir"),
    ("nós", "faremos", "farer", "Pres", "fazer"),
    ("ela", "dirá", "dir", "Fut", "dizer"),
    ("vocês", "trarão", "trar", "Fut", "trazer"),
    ("eles", "verão", "verão", "Fut", "ver"),
])
def test_portuguese_simple_future_needs_agreeing_subject_or_future_evidence(subject, form, lemma, tense, expected):
    person = "1" if subject in {"eu", "nós"} else "3"
    number = "Plur" if subject.endswith("s") else "Sing"
    raw = _pt_news_reading(f"{subject} {form}", [
        (subject, subject, "PRON", {"Number": number, "Person": person}, "nsubj", 1),
        (form, lemma, "VERB", {"VerbForm": "Fin", "Tense": tense, "Mood": "Ind"}, "root", 1),
    ])
    result = portuguese_interpretation(raw)
    assert result.tokens[1].lemma == expected
    assert result.tokens[1].morphology == {
        "VerbForm": "Fin", "Mood": "Ind", "Tense": "Fut", "Number": number, "Person": person,
    }
    assert raw.tokens[1].lemma == lemma
    assert portuguese_interpretation(result) is result
    raw.tokens[0].morphology["Number"] = "Plur" if number == "Sing" else "Sing"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("surface", "bad_lemma", "expected"), [
    ("parei", "par", "parar"),
    ("comprei", "comprei", "comprar"),
    ("procurei", "procur", "procurar"),
    ("preparei", "prepar", "preparar"),
    ("tirei", "tir", "tirar"),
])
def test_portuguese_past_in_rei_is_not_a_simple_future(surface, bad_lemma, expected):
    raw = _pt_news_reading(f"eu {surface}", [
        ("eu", "eu", "PRON", {"Number": "Sing", "Person": "1"}, "nsubj", 1),
        (surface, bad_lemma, "VERB", {
            "VerbForm": "Fin", "Tense": "Fut", "Mood": "Ind", "Number": "Sing", "Person": "1",
        }, "root", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[1].lemma == expected
    assert reading.tokens[1].morphology["Tense"] == "Past"
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[1].lemma == bad_lemma


def test_portuguese_virei_can_be_past_or_future():
    for lemma, tense in (("virar", "Past"), ("vir", "Fut"), ("virei", "Past")):
        raw = _pt_news_reading("eu virei", [
            ("eu", "eu", "PRON", {"Number": "Sing", "Person": "1"}, "nsubj", 1),
            ("virei", lemma, "VERB", {
                "VerbForm": "Fin", "Tense": tense, "Mood": "Ind", "Number": "Sing", "Person": "1",
            }, "root", 1),
        ])
        assert portuguese_interpretation(raw) is raw


def test_portuguese_simple_future_preserves_nominal_and_conflicting_readings():
    season = _pt_news_reading("no verão", [
        ("no", "em o", "ADP", {}, "case", 1),
        ("verão", "verão", "NOUN", {"Number": "Sing", "Gender": "Masc"}, "root", 1),
    ])
    assert portuguese_interpretation(season) is season
    for subject, form in (("eu", "fará"), ("ele", "farei"), ("nós", "verão"), ("tu", "dirá")):
        raw = _pt_news_reading(f"{subject} {form}", [
            (subject, subject, "PRON", {"Number": "Plur" if subject == "nós" else "Sing"}, "nsubj", 1),
            (form, form, "VERB", {"VerbForm": "Fin", "Tense": "Pres", "Mood": "Ind"}, "root", 1),
        ])
        assert portuguese_interpretation(raw) is raw
    raw = _pt_news_reading("Haverá mudanças", [
        ("Haverá", "haverá", "VERB", {
            "Mood": "Ind", "Tense": "Fut", "VerbForm": "Fin", "Person": "3", "Number": "Sing",
        }, "root", 0),
        ("mudanças", "mudança", "NOUN", {"Number": "Plur"}, "obj", 0),
    ])
    assert portuguese_interpretation(raw).tokens[0].lemma == "haver"
    raw.tokens[0].morphology["Tense"] = "Pres"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "pos", "subject", "gender"), [
    ("atrasadas", "NOUN", "meninas", "Fem"),
    ("cansados", "VERB", "meninos", "Masc"),
    ("animadas", "NOUN", "alunas", "Fem"),
])
def test_portuguese_arrival_predicate_recovers_agreeing_adjective(form, pos, subject, gender):
    raw = _pt_news_reading(f"{subject} chegaram {form}", [
        (subject, subject[:-1], "NOUN", {"Gender": gender, "Number": "Plur"}, "nsubj", 1),
        ("chegaram", "chegar", "VERB", {"Number": "Plur", "VerbForm": "Fin"}, "root", 1),
        (form, form, pos, {"Gender": gender, "Number": "Plur"}, "xcomp", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[2].pos == "ADJ"
    assert reading.tokens[2].lemma == form[:-2] + "o"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].morphology["Gender"] = "Masc" if gender == "Fem" else "Fem"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].morphology["Gender"] = gender
    raw.tokens[2].dependency = "obj"
    assert portuguese_interpretation(raw) is raw


def test_portuguese_desse_contraction_and_free_proper_name_survive_verb_disambiguation():
    raw = _pt_news_reading("O nome desse rapaz é Faria", [
        ("O", "o", "DET", {}, "det", 1),
        ("nome", "nome", "NOUN", {}, "nsubj", 5),
        ("desse", "de esse", "ADP", {}, "case", 3),
        ("rapaz", "rapaz", "NOUN", {}, "nmod", 1),
        ("é", "ser", "AUX", {}, "cop", 5),
        ("Faria", "Faria", "PROPN", {}, "root", 5),
    ])
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("marker", "subject", "form", "lemma", "expected"), [
    ("Para", "eles", "chegarem", "chegar", "Inf"),
    ("Para", "vocês", "lerem", "ler", "Inf"),
    ("Para", "nós", "assinarmos", "assinar", "Inf"),
    ("Para", "eles", "saírem", "sair", "Inf"),
    ("Para", "eles", "virem", "vir", "Inf"),
    ("Para", "eles", "fazerem", "fazer", "Inf"),
    ("Para", "eles", "fizerem", "fazer", None),
    ("Quando", "eles", "saírem", "sair", "Fin"),
    ("Quando", "eles", "lerem", "ler", "Fin"),
    ("Se", "eles", "fizerem", "fazer", "Fin"),
    ("Se", "eles", "fazerem", "fazer", None),
    ("Para", "ela", "chegarem", "chegar", None),
    ("Sem", "eles", "lerem", "ler", "Inf"),
    ("Para", "nós", "chegarem", "chegar", None),
    ("Quando", "eles", "sairem", "sair", None),
])
def test_portuguese_personal_infinitive_and_future_need_distinct_evidence(marker, subject, form, lemma, expected):
    person = "1" if subject == "nós" else "3"
    number = "Sing" if subject == "ela" else "Plur"
    raw = _pt_news_reading(f"{marker} {subject} {form} aviso", [
        (marker, marker.lower(), "SCONJ", {}, "mark", 2),
        (subject, subject, "PRON", {"Number": number, "Person": person}, "nsubj", 2),
        (form, form, "VERB", {"VerbForm": "Fin", "Mood": "Sub", "Tense": "Fut"}, "advcl", 3),
        ("aviso", "avisar", "VERB", {"VerbForm": "Fin"}, "root", 3),
    ])
    reading = portuguese_interpretation(raw)
    if expected is None:
        assert reading is raw
        return
    assert reading.tokens[2].lemma == lemma
    assert reading.tokens[2].morphology["VerbForm"] == expected
    assert reading.tokens[2].morphology["Person"] == person
    assert reading.tokens[2].morphology["Number"] == number
    assert ("Tense" in reading.tokens[2].morphology) == (expected == "Fin")
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].head_start = raw.tokens[3].start
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("marker", "verb", "lemma", "infinitive"), [
    ("para", "voltar", "voltar", True),
    ("pra", "trazer", "trazer", True),
    ("quando", "voltar", "voltar", False),
    ("se", "trouxer", "trazer", False),
    ("para", "fizer", "fazer", False),
])
def test_portuguese_infinitive_after_para_eu_needs_form_and_attached_subject(marker, verb, lemma, infinitive):
    raw = _pt_news_reading(f"Disse {marker} eu {verb}", [
        ("Disse", "dizer", "VERB", {"VerbForm": "Fin"}, "root", 0),
        (marker, marker, "SCONJ", {}, "mark", 3),
        ("eu", "eu", "PRON", {"Number": "Sing", "Person": "1"}, "nsubj", 3),
        (verb, lemma, "VERB", {"VerbForm": "Fin", "Mood": "Sub", "Tense": "Fut"}, "advcl", 0),
    ])
    reading = portuguese_interpretation(raw)
    if infinitive:
        assert reading.tokens[-1].morphology == {"VerbForm": "Inf", "Number": "Sing", "Person": "1"}
    else:
        assert reading is raw
    assert raw.tokens[-1].morphology["Mood"] == "Sub"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[2].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[2].head_start = raw.tokens[3].start
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("marker", "form", "predicted", "lemma", "person", "number"), [
    ("Se", "vir", "vir", "ver", "3", "Sing"),
    ("Quando", "vir", "vir", "ver", "3", "Sing"),
    ("Se", "virem", "vir", "ver", "3", "Plur"),
    ("Quando", "receber", "receber", "receber", "3", "Sing"),
    ("Se", "fizer", "fizer", "fazer", "3", "Sing"),
    ("Se", "trouxerem", "trouxer", "trazer", "3", "Plur"),
    ("Quando", "tivermos", "tiver", "ter", "1", "Plur"),
])
def test_portuguese_future_subjunctive_needs_a_real_adverbial_clause(marker, form, predicted, lemma, person, number):
    subject = "você" if number == "Sing" else "nós" if person == "1" else "vocês"
    raw = _pt_news_reading(f"{marker} {subject} {form} o pedido aviso", [
        (marker, marker.lower(), "SCONJ", {}, "mark", 2),
        (subject, subject, "PRON", {"Person": person, "Number": number}, "nsubj", 2),
        (form, predicted, "VERB", {"VerbForm": "Inf"}, "advcl", 5),
        ("o", "o", "DET", {}, "det", 4),
        ("pedido", "pedido", "NOUN", {}, "obj", 2),
        ("aviso", "avisar", "VERB", {"VerbForm": "Fin"}, "root", 5),
    ])
    reading = interpreted_analysis("pt-br", raw)
    assert reading.tokens[2].lemma == lemma
    assert reading.tokens[2].morphology == {
        "Mood": "Sub", "Tense": "Fut", "VerbForm": "Fin", "Number": number, "Person": person,
    }
    assert raw.tokens[2].morphology == {"VerbForm": "Inf"}
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].head_start = raw.tokens[-1].start
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].head_start = raw.tokens[2].start
    raw.tokens[2].dependency = "ccomp"
    assert portuguese_interpretation(raw) is raw
    if lemma == "ver":
        raw.tokens[2].dependency = "advcl"
        raw.tokens[4].dependency = "obl"
        assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("marker", "form", "lemma"), [
    ("Para", "vir", "vir"), ("Ao", "ver", "ver"), ("Antes de", "chegar", "chegar"),
    ("Se", "ver", "ver"), ("Se", "fazer", "fazer"), ("Se", "ir", "ir"),
    ("Quando", "trazer", "trazer"), ("Se", "tiverem", "tiver"),
])
def test_portuguese_ambiguous_infinitive_does_not_license_a_future_form(marker, form, lemma):
    raw = _pt_news_reading(f"{marker} você {form} a foto aviso", [
        (marker, marker.lower(), "SCONJ", {}, "mark", 2),
        ("você", "você", "PRON", {"Person": "3", "Number": "Sing"}, "nsubj", 2),
        (form, lemma, "VERB", {"VerbForm": "Inf"}, "advcl", 5),
        ("a", "o", "DET", {}, "det", 4),
        ("foto", "foto", "NOUN", {}, "obj", 2),
        ("aviso", "avisar", "VERB", {"VerbForm": "Fin"}, "root", 5),
    ])
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "tense"), [("for", "Fut"), ("fosse", "Imp")])
@pytest.mark.parametrize(("noun", "case", "relation", "expected"), [
    ("banco", "ao", "obl", "ir"), ("escola", "à", "obl", "ir"),
    ("banco", "do", "obl", "ser"), ("banco", "ao", "nsubj", "ser"),
    ("tarde", "à", "obl", "ser"), ("noite", "à", "obl", "ser"),
    ("vista", "à", "obl", "ser"), ("meio-dia", "ao", "obl", "ser"),
    ("prestação", "à", "obl", "ser"), ("vontade", "à", "obl", "ser"),
    ("médico", "o", "obj", "ser"),
])
@pytest.mark.parametrize("pos", ["VERB", "AUX"])
def test_portuguese_subjunctive_ir_needs_an_attached_destination(noun, case, relation, expected, pos, form, tense):
    result = "aviso" if tense == "Fut" else "avisaria"
    raw = _pt_news_reading(f"Se você {form} {case} {noun} {result}", [
        ("Se", "se", "SCONJ", {}, "mark", 2),
        ("você", "você", "PRON", {"Person": "3", "Number": "Sing"}, "nsubj", 2),
        (form, "ser", pos, {"Mood": "Sub", "Tense": tense, "VerbForm": "Fin"}, "advcl", 5),
        (case, case, "ADP", {}, "case", 4),
        (noun, noun, "NOUN", {}, relation, 2),
        (result, "avisar", "VERB", {"VerbForm": "Fin"}, "root", 5),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[2].lemma == expected
    assert reading.tokens[2].pos == ("VERB" if expected == "ir" else pos)
    assert reading.tokens[2].morphology["Tense"] == tense
    assert raw.tokens[2].lemma == "ser"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[3].head_start = raw.tokens[5].start
    assert portuguese_interpretation(raw).tokens[2].lemma == "ser"


@pytest.mark.parametrize(("form", "lemma", "expected"), [
    ("couber", "couber", "caber"), ("tiver", "tiver", "ter"), ("fizer", "fizer", "fazer"),
    ("fazer", "fazer", None), ("receber", "receber", None), ("vir", "vir", None),
])
def test_portuguese_marked_irregular_future_can_head_an_elliptical_question(form, lemma, expected):
    raw = _pt_news_reading(f"Se você {form}", [
        ("Se", "se", "SCONJ", {}, "mark", 2),
        ("você", "você", "PRON", {"Person": "3", "Number": "Sing"}, "nsubj", 2),
        (form, lemma, "VERB", {"VerbForm": "Inf"}, "ROOT", 2),
    ])
    reading = portuguese_interpretation(raw)
    if expected:
        assert reading.tokens[2].lemma == expected
        assert reading.tokens[2].morphology["Tense"] == "Fut"
    else:
        assert reading is raw
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].dependency = "obj"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("word", "number"), [("vaga", "Sing"), ("vagas", "Plur")])
def test_portuguese_job_opening_as_object_of_impersonal_haver(word, number):
    raw = _pt_news_reading(f"Se houver {word} aviso", [
        ("Se", "se", "SCONJ", {}, "mark", 1),
        ("houver", "haver", "VERB", {"VerbForm": "Fin", "Mood": "Sub", "Tense": "Fut"}, "advcl", 3),
        (word, "vago", "ADJ", {"Gender": "Fem", "Number": number}, "obj", 1),
        ("aviso", "avisar", "VERB", {"VerbForm": "Fin"}, "root", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[2].lemma, reading.tokens[2].pos) == ("vaga", "NOUN")
    assert reading.tokens[2].morphology == {"Gender": "Fem", "Number": number}
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[2].lemma == "vago"
    raw.tokens[2].dependency = "amod"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[2].dependency = "obj"
    raw.tokens[2].head_start = raw.tokens[3].start
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "pos", "lemma", "expected", "subject"), [
    ("venha", "VERB", "vir", "vir", "você"),
    ("traga", "VERB", "tragar", "trazer", "ela"),
    ("consiga", "ADJ", "consiga", "conseguir", "ela"),
    ("divida", "VERB", "dividar", "dividir", "você"),
    ("avise", "NOUN", "avise", "avisar", "ele"),
    ("façam", "VERB", "façar", "fazer", "vocês"),
    ("venham", "VERB", "ver", "vir", "eles"),
    ("comam", "VERB", "comar", "comer", "elas"),
    ("deem", "VERB", "deem", "dar", "vocês"),
    ("leia", "VERB", "leiar", "ler", "ela"),
    ("goste", "VERB", "gostir", "gostar", "ele"),
    ("perca", "VERB", "percar", "perder", "você"),
])
def test_portuguese_requested_action_requires_marker_governor_and_agreement(form, pos, lemma, expected, subject):
    number = "Plur" if subject.endswith("s") else "Sing"
    raw = _pt_news_reading(f"Quero que {subject} {form}", [
        ("Quero", "querer", "VERB", {"VerbForm": "Fin"}, "root", 0),
        ("que", "que", "SCONJ", {}, "mark", 3),
        (subject, subject, "PRON", {"Person": "3", "Number": number}, "nsubj", 3),
        (form, lemma, pos, {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"}, "ccomp", 0),
    ])
    reading = portuguese_interpretation(raw)
    action = reading.tokens[3]
    assert action.pos == "VERB" and action.lemma == expected
    assert action.morphology == {
        "VerbForm": "Fin", "Tense": "Pres", "Mood": "Sub", "Person": "3", "Number": number,
    }
    assert raw.tokens[3].morphology["Mood"] == "Ind"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = action.start
    raw.tokens[2].morphology["Number"] = "Plur" if number == "Sing" else "Sing"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[2].morphology["Number"] = number
    raw.tokens[0].lemma = "saber"
    raw.tokens[0].text = "Sei"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "lemma", "pos", "relation"), [
    ("Preciso", "precisar", "PROPN", "acl:relcl"),
    ("Sugiro", "sugerir", "PROPN", "acl:relcl"),
    ("Peço", "pedir", "VERB", "ccomp"),
    ("Duvido", "duvidar", "VERB", "ccomp"),
    ("Recomendo", "recomendar", "VERB", "ccomp"),
])
def test_portuguese_first_person_request_with_finite_que_clause(form, lemma, pos, relation):
    raw = _pt_news_reading(f"{form} que você assine", [
        (form, form, pos, {"Gender": "Masc", "Number": "Sing"}, "ROOT", 0),
        ("que", "que", "SCONJ", {}, "mark", 3),
        ("você", "você", "PRON", {"Number": "Sing", "Person": "3"}, "nsubj", 3),
        ("assine", "assinir", "VERB", {"Mood": "Ind", "Tense": "Pres"}, relation, 0),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[0].pos, reading.tokens[0].lemma) == ("VERB", lemma)
    assert reading.tokens[0].morphology["Person"] == "1"
    assert reading.tokens[3].dependency == "ccomp"
    assert reading.tokens[3].lemma == "assinar"
    assert reading.tokens[3].morphology["Mood"] == "Sub"
    assert raw.tokens[0].lemma == form and raw.tokens[3].dependency == relation
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].dependency = "obj"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].dependency = "mark"
    raw.tokens[2].head_start = 0
    assert portuguese_interpretation(raw) is raw


def test_portuguese_impersonal_preciso_is_not_a_first_person_request():
    raw = _pt_news_reading("É preciso que ela participe", [
        ("É", "ser", "AUX", {"VerbForm": "Fin"}, "cop", 1),
        ("preciso", "preciso", "ADJ", {"Gender": "Masc", "Number": "Sing"}, "root", 1),
        ("que", "que", "SCONJ", {}, "mark", 4),
        ("ela", "ela", "PRON", {"Number": "Sing", "Person": "3"}, "nsubj", 4),
        ("participe", "participar", "VERB", {"Mood": "Sub", "Tense": "Pres"}, "ccomp", 1),
    ])
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("marker", "word", "expected"), [
    ("Caso", "precise", True), ("Caso", "precisa", False), ("Caso", "precisar", False),
    ("Se", "precise", False), ("Quando", "precise", False),
])
def test_portuguese_present_subjunctive_in_case_clause(marker, word, expected):
    raw = _pt_news_reading(f"{marker} você {word} ligue", [
        (marker, marker.lower(), "SCONJ", {}, "mark", 2),
        ("você", "você", "PRON", {"Number": "Sing"}, "nsubj", 2),
        (word, "preciser", "VERB", {"Mood": "Ind", "Tense": "Pres"}, "advcl", 3),
        ("ligue", "ligar", "VERB", {"VerbForm": "Fin"}, "root", 3),
    ])
    reading = portuguese_interpretation(raw)
    if expected:
        assert reading.tokens[2].lemma == "precisar" and reading.tokens[2].morphology["Mood"] == "Sub"
    else:
        assert reading is raw
    assert portuguese_interpretation(reading) is reading


def test_portuguese_para_que_purpose_needs_the_conjunction_and_an_agreeing_subject():
    raw = _pt_news_reading("Falo para que todos entendam", [
        ("Falo", "falar", "VERB", {"VerbForm": "Fin"}, "root", 0),
        ("para", "para", "SCONJ", {}, "mark", 4),
        ("que", "que", "SCONJ", {}, "mark", 4),
        ("todos", "todo", "PRON", {"Number": "Plur"}, "nsubj", 4),
        ("entendam", "entendar", "VERB", {"Mood": "Ind", "Tense": "Pres"}, "ccomp", 0),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[-1].lemma == "entender"
    assert reading.tokens[-1].morphology["Number"] == "Plur"
    assert reading.tokens[-1].morphology["Mood"] == "Sub"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = raw.tokens[-1].start
    raw.tokens[2].dependency = "obj"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[2].dependency = "mark"
    raw.tokens[3].morphology["Number"] = "Sing"
    assert portuguese_interpretation(raw) is raw


def test_portuguese_possible_event_recovered_from_mistagged_auxiliary():
    raw = _pt_news_reading("É possível que ela termine", [
        ("É", "ser", "AUX", {"VerbForm": "Fin"}, "cop", 1),
        ("possível", "possível", "ADJ", {}, "root", 1),
        ("que", "que", "SCONJ", {}, "mark", 4),
        ("ela", "ela", "PRON", {"Number": "Sing"}, "nsubj", 4),
        ("termine", "termine", "AUX", {"Mood": "Ind", "Number": "Plur"}, "csubj", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[-1].pos == "VERB" and reading.tokens[-1].lemma == "terminar"
    assert reading.tokens[-1].morphology["Mood"] == "Sub"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].dependency = "aux"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize("marker", ["Logo", "Sempre", "Assim", "Depois"])
def test_portuguese_future_conjunction_needs_que(marker):
    raw = _pt_news_reading(f"{marker} que você sair eu te ligo", [
        (marker, marker.lower(), "ADV", {}, "advmod", 3),
        ("que", "que", "SCONJ", {}, "mark", 3),
        ("você", "você", "PRON", {"Person": "3", "Number": "Sing"}, "nsubj", 3),
        ("sair", "sair", "VERB", {"VerbForm": "Inf"}, "advcl", 6),
        ("eu", "eu", "PRON", {"Number": "Sing", "Person": "1"}, "nsubj", 6),
        ("te", "te", "PRON", {}, "obj", 6),
        ("ligo", "ligo", "NOUN", {"Number": "Sing"}, "root", 6),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[3].morphology["Tense"] == "Fut"
    assert reading.tokens[-1].lemma == "ligar"
    assert reading.tokens[-1].pos == "VERB"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = raw.tokens[-1].start
    raw.tokens[5].dependency = "det"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize("form", ["vem", "veio", "vier", "vir", "vêm", "traz", "faz", "fazem"])
def test_portuguese_desire_does_not_turn_any_complement_into_a_subjunctive(form):
    raw = _pt_news_reading(f"Quero que você {form}", [
        ("Quero", "querer", "VERB", {"VerbForm": "Fin"}, "root", 0),
        ("que", "que", "SCONJ", {}, "mark", 3),
        ("você", "você", "PRON", {"Person": "3", "Number": "Sing"}, "nsubj", 3),
        (form, form, "VERB", {"Mood": "Ind"}, "ccomp", 0),
    ])
    assert portuguese_interpretation(raw) is raw


def test_portuguese_sinto_falta_repairs_a_reversed_predicate_only_with_a_complement():
    raw = _pt_news_reading("Sinto falta do Rui", [
        ("Sinto", "Sinto", "VERB", {"Person": "1", "Number": "Sing", "VerbForm": "Fin"}, "nsubj", 1),
        ("falta", "faltar", "VERB", {"Person": "3"}, "ROOT", 1),
        ("do", "de o", "ADP", {}, "case", 3),
        ("Rui", "Rui", "PROPN", {}, "nmod", 1),
    ])
    reading = portuguese_interpretation(raw)
    verb, noun = reading.tokens[:2]
    assert (verb.lemma, verb.dependency, verb.head_start) == ("sentir", "ROOT", verb.start)
    assert (noun.lemma, noun.pos, noun.dependency, noun.head_start) == ("falta", "NOUN", "obj", verb.start)
    assert noun.morphology == {"Gender": "Fem", "Number": "Sing"}
    assert reading.tokens[3].head_start == noun.start
    assert raw.tokens[1].lemma == "faltar"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[3].dependency = "obj"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[3].dependency = "nmod"
    raw.tokens[2].head_start = 0
    assert portuguese_interpretation(raw) is raw


def test_portuguese_implicit_eu_needs_matching_finite_agreement():
    raw = _pt_news_reading("Fiquei sabendo", [
        ("Fiquei", "Fiquei", "VERB", {
            "Person": "1", "Number": "Sing", "VerbForm": "Fin", "Mood": "Ind", "Tense": "Past",
        }, "ROOT", 0),
        ("sabendo", "saber", "VERB", {"VerbForm": "Ger"}, "xcomp", 0),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[0].lemma == "ficar"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].morphology["Tense"] = "Pres"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[0].morphology["Tense"] = "Past"
    raw.tokens[0].morphology["Person"] = "3"
    assert portuguese_interpretation(raw) is raw


def test_portuguese_predicate_grata_requires_a_copula_and_no_article():
    raw = _pt_news_reading("Ela é grata ao irmão", [
        ("Ela", "ela", "PRON", {}, "nsubj", 2),
        ("é", "ser", "AUX", {}, "cop", 2),
        ("grata", "grata", "NOUN", {"Gender": "Fem", "Number": "Sing"}, "ROOT", 2),
        ("ao", "a o", "ADP", {}, "case", 4),
        ("irmão", "irmão", "NOUN", {}, "obj", 2),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[2].pos, reading.tokens[2].lemma) == ("ADJ", "grato")
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].dependency = "aux"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].dependency = "cop"
    raw.tokens[0].dependency = "det"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(
    "subject,gender,number,aux,link,form,pos,lemma",
    [
        ("portas", "Fem", "Plur", "foram", "cop", "abertas", "VERB", "abrir"),
        ("contas", "Fem", "Plur", "foram", "cop", "pagas", "NOUN", "pagar"),
        ("proposta", "Fem", "Sing", "foi", "aux:pass", "aceita", "VERB", "aceitar"),
        ("documentos", "Masc", "Plur", "foram", "aux:pass", "aceitos", "NOUN", "aceitar"),
        ("encomendas", "Fem", "Plur", "são", "aux:pass", "entregues", "VERB", "entregar"),
    ],
)
def test_portuguese_passive_recovers_participle_from_attached_ser(
    subject, gender, number, aux, link, form, pos, lemma,
):
    raw = _pt_news_reading(f"{subject} {aux} {form}", [
        (subject, subject.rstrip("s"), "NOUN", {"Number": number, "Gender": gender}, "nsubj", 2),
        (aux, "ser", "AUX", {"Number": number, "VerbForm": "Fin"}, link, 2),
        (form, form, pos, {"Number": number, "Gender": "Masc", **({"VerbForm": "Part"} if pos == "VERB" else {})},
         "ROOT", 2),
    ])
    reading = portuguese_interpretation(raw)
    noun, auxiliary, participle = reading.tokens
    assert (noun.dependency, auxiliary.dependency) == ("nsubj:pass", "aux:pass")
    assert (participle.pos, participle.lemma) == ("VERB", lemma)
    assert participle.morphology == {"VerbForm": "Part", "Number": number, "Gender": gender}
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[0].dependency == "nsubj"
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("article", "subject", "noun", "subject_dep", "cop_dep", "form", "lemma", "pos", "expected"), [
    ("Os", "prazos", "prazo", "nsubj", "cop", "curtos", "curto", "NOUN", "curto"),
    ("As", "entregas", "entrega", "nsubj:pass", "aux:pass", "rápidas", "rápir", "VERB", "rápido"),
    ("As", "filas", "fila", "nsubj:pass", "cop", "longas", "longo", "ADJ", "longo"),
    ("Os", "filmes", "filme", "nsubj", "cop", "curtas", "curta", "NOUN", None),
])
def test_portuguese_duration_is_a_property_in_context(
    article, subject, noun, subject_dep, cop_dep, form, lemma, pos, expected,
):
    gender = "Fem" if article == "As" else "Masc"
    agreement = {"Number": "Plur", "Gender": gender}
    raw = _pt_news_reading(f"{article} {subject} serão {form}", [
        (article, "o", "DET", agreement, "det", 1),
        (subject, noun, "NOUN", agreement, subject_dep, 3),
        ("serão", "ser", "AUX", {"Number": "Plur", "VerbForm": "Fin"}, cop_dep, 3),
        (form, lemma, pos, {"Number": "Plur"}, "ROOT", 3),
    ])
    reading = portuguese_interpretation(raw)
    if expected is None:
        assert reading is raw
        return
    _, source, copula, predicate = reading.tokens
    assert (source.dependency, copula.dependency) == ("nsubj", "cop")
    assert (predicate.pos, predicate.lemma, predicate.morphology) == ("ADJ", expected, agreement)
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[-1].pos == pos


@pytest.mark.parametrize(("noun", "aux", "form", "lemma", "adjective"), [
    ("treino", "é", "aberto", "abrir", "aberto"),
    ("rapaz", "é", "educado", "educar", "educado"),
    ("irmão", "era", "tímido", "tímer", "tímido"),
    ("molho", "é", "apimentado", "apimentar", "apimentado"),
    ("nome", "é", "conhecido", "conhecer", "conhecido"),
    ("médico", "é", "ocupado", "ocupar", "ocupado"),
    ("aluno", "é", "dedicado", "dedicar", "dedicado"),
    ("grupo", "é", "animado", "animar", "animado"),
    ("curso", "é", "pago", "pagar", "pago"),
])
def test_portuguese_simple_characteristic_misparsed_as_passive(noun, aux, form, lemma, adjective):
    raw = _pt_news_reading(f"O {noun} {aux} {form}", [
        ("O", "o", "DET", {"Number": "Sing", "Gender": "Masc"}, "det", 1),
        (noun, noun, "NOUN", {"Number": "Sing", "Gender": "Masc"}, "nsubj:pass", 3),
        (aux, "ser", "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "aux:pass", 3),
        (form, lemma, "VERB", {"Number": "Sing", "Gender": "Masc", "VerbForm": "Part"}, "ROOT", 3),
    ])
    reading = portuguese_interpretation(raw)
    _, subject, copula, predicate = reading.tokens
    assert (subject.dependency, copula.dependency) == ("nsubj", "cop")
    assert (predicate.pos, predicate.lemma) == ("ADJ", adjective)
    assert predicate.morphology == {"Gender": "Masc", "Number": "Sing"}
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[-1].pos == "VERB"


@pytest.mark.parametrize(("noun", "form", "lemma", "marker", "agent"), [
    ("treino", "aberto", "abrir", "pelo", "técnico"),
    ("rapaz", "educado", "educar", "pelos", "avós"),
    ("molho", "apimentado", "apimentar", "pela", "equipe"),
    ("nome", "conhecido", "conhecer", "por", "todos"),
    ("curso", "pago", "pagar", "pela", "empresa"),
    ("aluno", "educado", "educar", "pela", "família"),
    ("grupo", "animado", "animar", "por", "artistas"),
])
def test_portuguese_agent_makes_passive_reading_available(noun, form, lemma, marker, agent):
    raw = _pt_news_reading(f"O {noun} é {form} {marker} {agent}", [
        ("O", "o", "DET", {"Number": "Sing", "Gender": "Masc"}, "det", 1),
        (noun, noun, "NOUN", {"Number": "Sing", "Gender": "Masc"}, "nsubj:pass", 3),
        ("é", "ser", "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "aux:pass", 3),
        (form, lemma, "VERB", {"Number": "Sing", "Gender": "Masc", "VerbForm": "Part"}, "ROOT", 3),
        (marker, "por", "ADP", {}, "case", 5),
        (agent, agent, "NOUN", {}, "obl:agent", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[3].pos == "VERB"
    assert reading.tokens[2].dependency == "aux:pass"


@pytest.mark.parametrize(("event", "aux", "marker", "group", "relation", "description"), [
    ("aula", "é", "ao", "público", "obl", True),
    ("oficina", "é", "ao", "público", "obl", True),
    ("palestra", "era", "à", "comunidade", "obl", True),
    ("reunião", "é", "aos", "moradores", "obj", True),
    ("aula", "é", "para", "visitantes", "obl", True),
    ("galeria", "é", "à", "visitação", "obj", True),
    ("galeria", "foi", "à", "visitação", "obl", False),
    ("sala", "é", "à", "direita", "obl", False),
    ("reunião", "foi", "ao", "público", "obl", False),
    ("oficina", "é", "pelo", "mecânico", "obl:agent", False),
    ("reunião", "é", "pelo", "público", "obl", False),
    ("aula", "é", "ao", "meio-dia", "obl", False),
    ("porta", "é", "aos", "visitantes", "obl", False),
])
def test_portuguese_admission_is_a_property_of_an_event(event, aux, marker, group, relation, description):
    raw = _pt_news_reading(f"A {event} {aux} aberta {marker} {group}", [
        ("A", "o", "DET", {"Number": "Sing", "Gender": "Fem"}, "det", 1),
        (event, event, "NOUN", {"Number": "Sing", "Gender": "Fem"}, "nsubj:pass", 3),
        (aux, "ser", "AUX", {"VerbForm": "Fin", "Number": "Sing"}, "aux:pass", 3),
        ("aberta", "abrir", "VERB", {"VerbForm": "Part", "Number": "Sing", "Gender": "Fem"}, "ROOT", 3),
        (marker, marker, "ADP", {}, "case", 5),
        (group, {"moradores": "morador", "visitantes": "visitante"}.get(group, group), "NOUN", {}, relation, 3),
    ])
    reading = portuguese_interpretation(raw)
    subject, verb, predicate = reading.tokens[1:4]
    if description:
        assert (subject.dependency, verb.dependency, predicate.pos, predicate.lemma) == ("nsubj", "cop", "ADJ", "aberto")
        assert predicate.morphology == {"Gender": "Fem", "Number": "Sing"}
        assert reading.tokens[5].dependency == "obl"
    else:
        assert (subject.dependency, verb.dependency, predicate.pos, predicate.lemma) == (
            "nsubj:pass", "aux:pass", "VERB", "abrir",
        )
    assert raw.tokens[3].pos == "VERB"
    assert raw.tokens[5].dependency == relation
    assert portuguese_interpretation(reading) is reading


def test_portuguese_opening_with_audience_and_agent_is_an_action():
    raw = _pt_news_reading("O evento é aberto ao público pelo diretor", [
        ("O", "o", "DET", {"Number": "Sing", "Gender": "Masc"}, "det", 1),
        ("evento", "evento", "NOUN", {"Number": "Sing", "Gender": "Masc"}, "nsubj:pass", 3),
        ("é", "ser", "AUX", {"VerbForm": "Fin", "Number": "Sing"}, "aux:pass", 3),
        ("aberto", "abrir", "VERB", {"VerbForm": "Part", "Number": "Sing", "Gender": "Masc"}, "ROOT", 3),
        ("ao", "a o", "ADP", {}, "case", 5),
        ("público", "público", "NOUN", {}, "obj", 3),
        ("pelo", "por o", "ADP", {}, "case", 7),
        ("diretor", "diretor", "NOUN", {}, "obl:agent", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[2].dependency, reading.tokens[3].lemma) == ("aux:pass", "abrir")
    assert reading.tokens[5].dependency == "obj"


@pytest.mark.parametrize(("aux", "verb", "marker", "when", "pos", "head", "action"), [
    ("são", "ser", "às", "oito", "NUM", 3, True),
    ("são", "ser", "às", "oito", "NUM", 5, True),
    ("estão", "estar", "às", "oito", "NUM", 3, False),
    ("ficam", "ficar", "às", "oito", "NUM", 5, False),
    ("são", "ser", "às", "vezes", "NOUN", 3, False),
    ("são", "ser", "de", "oito", "NUM", 5, False),
])
def test_portuguese_scheduled_opening_keeps_ser_distinct_from_a_state(aux, verb, marker, when, pos, head, action):
    raw = _pt_news_reading(f"As portas {aux} abertas aos clientes {marker} {when}", [
        ("As", "o", "DET", {"Number": "Plur", "Gender": "Fem"}, "det", 1),
        ("portas", "porta", "NOUN", {"Number": "Plur", "Gender": "Fem"}, "nsubj", 3),
        (aux, verb, "AUX", {"VerbForm": "Fin", "Number": "Plur"}, "cop", 3),
        ("abertas", "aberto", "ADJ", {"Number": "Plur", "Gender": "Fem"}, "ROOT", 3),
        ("aos", "a o", "ADP", {}, "case", 5),
        ("clientes", "cliente", "NOUN", {}, "obl", 3),
        (marker, marker, "ADP", {}, "case", 7),
        (when, when, pos, {}, "obl" if head == 3 else "nmod", head),
    ])
    reading = portuguese_interpretation(raw)
    subject, auxiliary, predicate = reading.tokens[1:4]
    if action:
        assert subject.dependency == "nsubj:pass"
        assert auxiliary.dependency == "aux:pass"
        assert (predicate.pos, predicate.lemma, predicate.morphology["VerbForm"]) == ("VERB", "abrir", "Part")
        assert portuguese_interpretation(reading) is reading
    else:
        assert reading is raw


@pytest.mark.parametrize(("aux", "lemma", "action"), [
    ("são", "ser", True), ("estão", "estar", False),
])
def test_portuguese_registration_opening_time_versus_status(aux, lemma, action):
    raw = _pt_news_reading(f"As inscrições {aux} abertas às dez", [
        ("As", "o", "DET", {"Number": "Plur", "Gender": "Fem"}, "det", 1),
        ("inscrições", "inscrição", "NOUN", {"Number": "Plur", "Gender": "Fem"}, "nsubj", 3),
        (aux, lemma, "AUX", {"VerbForm": "Fin", "Number": "Plur"}, "cop", 3),
        ("abertas", "aberto", "ADJ", {"Number": "Plur", "Gender": "Fem"}, "ROOT", 3),
        ("às", "a o", "ADP", {}, "case", 5),
        ("dez", "dez", "NUM", {}, "obl", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[3].lemma == ("abrir" if action else "aberto")
    assert reading.tokens[2].dependency == ("aux:pass" if action else "cop")


def test_portuguese_passive_does_not_copy_mismatched_agreement_or_convert_an_adjective():
    raw = _pt_news_reading("A proposta foi aceito", [
        ("A", "o", "DET", {"Number": "Sing", "Gender": "Fem"}, "det", 1),
        ("proposta", "proposta", "NOUN", {"Number": "Sing", "Gender": "Fem"}, "nsubj:pass", 3),
        ("foi", "ser", "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "aux:pass", 3),
        ("aceito", "aceitar", "VERB", {"Number": "Sing", "Gender": "Fem", "VerbForm": "Part"}, "ROOT", 3),
    ])
    assert portuguese_interpretation(raw).tokens[3].morphology["Gender"] == "Masc"
    for verb, lemma in [("está", "estar"), ("é", "ser")]:
        raw = _pt_news_reading(f"A sala {verb} limpa", [
            ("A", "o", "DET", {"Number": "Sing", "Gender": "Fem"}, "det", 1),
            ("sala", "sala", "NOUN", {"Number": "Sing", "Gender": "Fem"}, "nsubj", 3),
            (verb, lemma, "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "cop", 3),
            ("limpa", "limpo", "ADJ", {"Number": "Sing", "Gender": "Fem"}, "ROOT", 3),
        ])
        assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("object_name", "preposition", "noun", "expected"), [
    ("garrafa", "de", "vidro", "feito"), ("caixa", "de", "papelão", "feito"),
    ("caixa", "na", "fábrica", "fazer"),
])
def test_portuguese_passive_recovery_preserves_a_material_description(object_name, preposition, noun, expected):
    raw = _pt_news_reading(f"A {object_name} é feita {preposition} {noun}", [
        ("A", "o", "DET", {"Number": "Sing", "Gender": "Fem"}, "det", 1),
        (object_name, object_name, "NOUN", {"Number": "Sing", "Gender": "Fem"}, "nsubj:pass", 3),
        ("é", "ser", "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "aux:pass", 3),
        ("feita", "feito", "ADJ", {"Number": "Sing", "Gender": "Fem"}, "ROOT", 3),
        (preposition, "de" if preposition == "de" else "em o", "ADP", {}, "case", 5),
        (noun, noun, "NOUN", {"Number": "Sing"}, "obl", 3),
    ])
    assert portuguese_interpretation(raw).tokens[3].lemma == expected


def test_portuguese_progressive_passive_requires_an_auxiliary_chain():
    raw = _pt_news_reading("Salas estão sendo limpas", [
        ("Salas", "sala", "NOUN", {"Number": "Plur", "Gender": "Fem"}, "nsubj", 3),
        ("estão", "estar", "AUX", {"VerbForm": "Fin", "Number": "Plur"}, "aux", 3),
        ("sendo", "ser", "AUX", {"VerbForm": "Ger"}, "cop", 3),
        ("limpas", "limpa", "NOUN", {"Number": "Plur", "Gender": "Fem"}, "ROOT", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[3].lemma == "limpar"
    assert reading.tokens[3].morphology["VerbForm"] == "Part"
    assert [word.dependency for word in reading.tokens[:3]] == ["nsubj:pass", "aux", "aux:pass"]
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize("noun,lemma,complement,passive", [
    ("cadeiras", "cadeira", "", False),
    ("mochilas", "mochila", "", False),
    ("mochilas", "mochila", "aeroporto", True),
    ("malas", "mala", "aeroporto", True),
])
def test_portuguese_weight_as_description_or_action(noun, lemma, complement, passive):
    agreement = {"Gender": "Fem", "Number": "Plur"}
    words = [
        ("As", "o", "DET", agreement, "det", 1),
        (noun, lemma, "NOUN", agreement, "nsubj:pass", 3),
        ("são", "ser", "AUX", {"Number": "Plur", "VerbForm": "Fin"}, "aux:pass", 3),
        ("pesadas", "pesar", "VERB", {**agreement, "VerbForm": "Part"}, "ROOT", 3),
    ]
    if complement:
        words.extend([
            ("no", "em o", "ADP", {}, "case", 5),
            (complement, complement, "NOUN", {}, "obl", 3),
        ])
    raw = _pt_news_reading(" ".join(row[0] for row in words), words)
    reading = portuguese_interpretation(raw)
    assert reading.tokens[1].dependency == ("nsubj:pass" if passive else "nsubj")
    assert reading.tokens[2].dependency == ("aux:pass" if passive else "cop")
    assert reading.tokens[3].lemma == ("pesar" if passive else "pesado")
    assert reading.tokens[3].pos == ("VERB" if passive else "ADJ")
    assert portuguese_interpretation(reading) is reading


@pytest.mark.parametrize("head,form,lemma,prep,object_word,object_lemma", [
    ("nome", "conhecido", "conhecer", "no", "bairro", "bairro"),
    ("vizinho", "educado", "educar", "com", "crianças", "criança"),
])
def test_portuguese_characteristic_with_place_or_addressee(head, form, lemma, prep, object_word, object_lemma):
    raw = _pt_news_reading(f"O {head} é {form} {prep} {object_word}", [
        ("O", "o", "DET", {"Gender": "Masc", "Number": "Sing"}, "det", 1),
        (head, head, "NOUN", {"Gender": "Masc", "Number": "Sing"}, "nsubj:pass", 3),
        ("é", "ser", "AUX", {"Number": "Sing", "VerbForm": "Fin"}, "aux:pass", 3),
        (form, lemma, "VERB", {"Number": "Sing", "Gender": "Masc", "VerbForm": "Part"}, "ROOT", 3),
        (prep, prep, "ADP", {}, "case", 5),
        (object_word, object_lemma, "NOUN", {}, "obl", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[3].pos, reading.tokens[3].lemma) == ("ADJ", form)
    assert reading.tokens[5].head_start == reading.tokens[3].start


@pytest.mark.parametrize("article,word,lemma,number,gender", [
    ("pelas", "estudantes", "estudante", "Plur", "Fem"),
    ("pela", "comerciante", "comerciante", "Sing", "Fem"),
    ("pelas", "representantes", "representante", "Plur", "Fem"),
    ("dos", "jornalistas", "jornalista", "Plur", "Masc"),
    ("a", "gerente", "gerente", "Sing", "Fem"),
    ("o", "cliente", "cliente", "Sing", "Masc"),
])
def test_portuguese_common_gender_noun_uses_agreeing_article(article, word, lemma, number, gender):
    wrong = "Masc" if gender == "Fem" else "Fem"
    bare = article in {"a", "o"}
    raw = _pt_news_reading(f"{article} {word}", [
        (article, article, "DET" if bare else "ADP", {"Gender": gender, "Number": number},
         "det" if bare else "case", 1),
        (word, lemma, "NOUN", {"Gender": wrong, "Number": number}, "ROOT", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[1].morphology == {"Gender": gender, "Number": number}
    assert raw.tokens[1].morphology["Gender"] == wrong
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].morphology["Number"] = "Plur" if number == "Sing" else "Sing"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(
    "article,word,lemma,wrong,expected",
    [
        ("pelos", "professoras", "professora", "Masc", "Fem"),
        ("dos", "alunas", "aluna", "Masc", "Fem"),
        ("nas", "professores", "professor", "Fem", "Masc"),
        ("as", "alunos", "aluno", "Fem", "Masc"),
    ],
)
def test_portuguese_person_noun_keeps_its_own_agreement(article, word, lemma, wrong, expected):
    raw = _pt_news_reading(f"{article} {word}", [
        (article, article, "DET" if article == "as" else "ADP", {"Gender": wrong, "Number": "Plur"},
         "det" if article == "as" else "case", 1),
        (word, lemma, "NOUN", {"Gender": wrong, "Number": "Plur"}, "ROOT", 1),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[1].morphology == {"Gender": expected, "Number": "Plur"}
    assert reading.tokens[0].morphology["Gender"] == wrong
    assert raw.tokens[1].morphology["Gender"] == wrong
    assert portuguese_interpretation(reading) is reading


@pytest.mark.parametrize(("possessive", "word"), [
    ("minhas", "chaves"), ("meus", "livros"), ("suas", "coisas"), ("nossos", "amigos"),
])
def test_portuguese_copula_targets_noun_in_possessive_phrase(possessive, word):
    raw = _pt_news_reading(f"São {possessive} {word}", [
        ("São", "ser", "AUX", {"Number": "Plur"}, "cop", 1),
        (possessive, possessive[:-1], "DET", {"Number": "Plur"}, "det", 2),
        (word, word[:-1], "NOUN", {"Number": "Plur"}, "ROOT", 2),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[0].head_start == raw.tokens[2].start
    assert raw.tokens[0].head_start == raw.tokens[1].start
    assert portuguese_interpretation(reading) is reading
    # "São minhas as chaves" has an actual possessive predicate.
    article = "as" if possessive.endswith("as") else "os"
    predicative = _pt_news_reading(f"São {possessive} {article} {word}", [
        ("São", "ser", "AUX", {"Number": "Plur"}, "cop", 1),
        (possessive, possessive[:-1], "DET", {"Number": "Plur"}, "ROOT", 1),
        (article, "o", "DET", {"Number": "Plur"}, "det", 3),
        (word, word[:-1], "NOUN", {"Number": "Plur"}, "nsubj", 1),
    ])
    observed = portuguese_interpretation(predicative)
    assert observed.tokens[0].head_start == predicative.tokens[1].start
    assert observed.tokens[3].dependency == "nsubj"


@pytest.mark.parametrize("gender", ["Masc", "Fem"])
def test_portuguese_colleagues_are_common_gender(gender):
    raw = _pt_news_reading("colegas", [
        ("colegas", "colega", "NOUN", {"Number": "Plur", "Gender": gender}, "ROOT", 0),
    ])
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(
    "finite,lemma,aux,form,pos,link,verb",
    [
        ("vão", "ir", "ser", "abertas", "VERB", "cop", "abrir"),
        ("estão", "estar", "sendo", "reformadas", "NOUN", "aux:pass", "reformar"),
    ],
)
def test_portuguese_passive_with_two_auxiliaries(finite, lemma, aux, form, pos, link, verb):
    raw = _pt_news_reading(f"Ruas {finite} {aux} {form}", [
        ("Ruas", "rua", "NOUN", {"Number": "Plur", "Gender": "Fem"}, "nsubj", 3),
        (finite, lemma, "AUX", {"VerbForm": "Fin", "Number": "Plur"}, "aux", 3),
        (aux, "ser", "AUX", {"VerbForm": "Ger" if aux == "sendo" else "Inf"}, link, 3),
        (form, form[:-1], pos, {"Number": "Plur", "Gender": "Fem", **({"VerbForm": "Part"} if pos == "VERB" else {})},
         "ROOT", 3),
    ])
    reading = portuguese_interpretation(raw)
    assert reading.tokens[3].lemma == verb
    assert reading.tokens[3].morphology == {"Number": "Plur", "Gender": "Fem", "VerbForm": "Part"}
    assert [t.dependency for t in reading.tokens[:3]] == ["nsubj:pass", "aux", "aux:pass"]
    assert portuguese_interpretation(reading) is reading


def test_portuguese_nos_viamos_requires_an_attached_subject():
    raw = _pt_news_reading("Nós nos víamos", [
        ("Nós", "nós", "PRON", {}, "nsubj", 2),
        ("nos", "nós", "PRON", {}, "obj", 2),
        ("víamos", "víamo", "NOUN", {"Number": "Plur", "Gender": "Masc"}, "root", 2),
    ])
    reading = portuguese_interpretation(raw)
    assert (reading.tokens[2].pos, reading.tokens[2].lemma) == ("VERB", "ver")
    assert reading.tokens[2].morphology["Tense"] == "Imp"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].dependency = "obj"
    assert portuguese_interpretation(raw) is raw


def test_portuguese_reflexive_preterite_reclassified_only_with_both_dependents():
    raw = _ud_sentence("Eu me machuquei", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 2),
        ("me", "eu", "PRON", {"Person": "1"}, "obj", 2),
        ("machuquei", "machuquei", "ADJ", {"Gender": "Masc"}, "root", 2),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    reading = portuguese_interpretation(raw)
    predicate = reading.tokens[2]
    assert (predicate.pos, predicate.lemma) == ("VERB", "machucar")
    assert predicate.morphology == {
        "Mood": "Ind", "Tense": "Past", "VerbForm": "Fin", "Number": "Sing", "Person": "1",
    }
    assert raw.tokens[2].pos == "ADJ"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[0].dependency = "obj"
    assert portuguese_interpretation(raw) is raw


def test_portuguese_se_before_infinitive_requires_attached_modal_and_pronoun():
    raw = _ud_sentence("Você precisa se vacinar hoje", [
        ("Você", "você", "PRON", {"Person": "3"}, "nsubj", 1),
        ("precisa", "precisar", "VERB", {"VerbForm": "Fin"}, "root", 1),
        ("se", "se", "PRON", {}, "mark", 3),
        ("vacinar", "vacinar", "VERB", {"VerbForm": "Inf"}, "xcomp", 1),
        ("hoje", "hoje", "ADV", {}, "advmod", 3),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    reading = portuguese_interpretation(raw)
    assert reading.tokens[2].dependency == "expl"
    assert raw.tokens[2].dependency == "mark"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[2].pos = "SCONJ"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[2].pos = "PRON"
    raw.tokens[1].lemma = "saber"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].lemma = "precisar"
    raw.tokens[3].dependency = "advcl"
    assert portuguese_interpretation(raw) is raw
    raw.tokens[3].dependency = "xcomp"
    raw.tokens[2].head_start = raw.tokens[1].start
    assert portuguese_interpretation(raw) is raw


def test_portuguese_lembrar_requires_attached_clitic_and_complement():
    raw = _ud_sentence("Não me lembro do número", [
        ("Não", "não", "ADV", {}, "advmod", 2),
        ("me", "eu", "PRON", {"Person": "1"}, "det", 2),
        ("lembro", "lembro", "NOUN", {"Number": "Sing"}, "root", 2),
        ("do", "de o", "ADP", {}, "case", 4),
        ("número", "número", "NOUN", {}, "nmod", 2),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    reading = interpreted_analysis("pt-br", raw)
    assert reading.tokens[1].dependency == "expl"
    assert reading.tokens[2].pos == "VERB" and reading.tokens[2].lemma == "lembrar"
    assert reading.tokens[2].morphology["Person"] == "1"
    assert portuguese_interpretation(reading) is reading
    assert raw.tokens[1].dependency == "det" and raw.tokens[2].pos == "NOUN"
    raw.tokens[1].head_start = 0
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[4].head_start = 0
    assert portuguese_interpretation(raw) is raw


def test_portuguese_progressive_ver_does_not_receive_vender_credit():
    raw = _ud_sentence("Eu estou vendo livros", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 2),
        ("estou", "estar", "AUX", {"VerbForm": "Fin"}, "aux", 2),
        ("vendo", "ver", "VERB", {"VerbForm": "Ger"}, "root", 2),
        ("livros", "livro", "NOUN", {"Number": "Plur"}, "obj", 2),
    ])
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    assert interpreted_analysis("pt-br", raw) is raw


@pytest.mark.parametrize(("context", "dependency", "head", "expected"), [
    ([("O", "o", "DET", "det", 1), ("café", "café", "NOUN", "nsubj", 3),
      ("vai", "ir", "AUX", "aux", 3), ("ficar", "ficar", "VERB", "ROOT", 3)], "xcomp", 3, "ADJ"),
    ([("O", "o", "DET", "det", 1), ("leite", "leite", "NOUN", "nsubj", 2),
      ("ficou", "ficar", "VERB", "ROOT", 2)], "obj", 2, "ADJ"),
    ([("Está", "estar", "AUX", "cop", 1)], "ROOT", 1, "ADJ"),
    ([("Estou", "estar", "AUX", "cop", 2), ("com", "com", "ADP", "case", 2)], "ROOT", 2, "NOUN"),
    ([("Faz", "fazer", "VERB", "ROOT", 0)], "obj", 0, "NOUN"),
    ([("Sinto", "sentir", "VERB", "ROOT", 0)], "obj", 0, "NOUN"),
    ([("Ficou", "ficar", "VERB", "ROOT", 0), ("com", "com", "ADP", "case", 2)], "obl", 0, "NOUN"),
])
def test_portuguese_temperature_predicate_preserves_noun_readings(context, dependency, head, expected):
    # The small Portuguese pipeline tags both the state and the sensation as nouns.
    tokens = [(word, lemma, pos, {}, dep, parent) for word, lemma, pos, dep, parent in context]
    tokens.append(("frio", "frio", "NOUN", {"Gender": "Masc", "Number": "Sing"}, dependency, head))
    raw = _ud_sentence(" ".join(t[0] for t in tokens), tokens)
    raw.analyzer = AnalyzerIdentity(
        engine="spacy", engine_version="test", model="pt_core_news_sm", model_version="test", config_digest="test",
    )
    reading = interpreted_analysis("pt-br", raw)
    assert reading.tokens[-1].pos == expected
    if expected == "ADJ" and dependency != "ROOT":
        assert reading.tokens[-1].dependency == "xcomp"
    assert raw.tokens[-1].pos == "NOUN"
    assert raw.tokens[-1].dependency == dependency
    assert portuguese_interpretation(reading) is reading


def _stanza_word(uid, form, pos, relation, head, *, lemma=None, feats=None, start=None, end=None):
    return SimpleNamespace(id=uid, text=form, lemma=lemma or form, upos=pos, xpos=None,
                           deprel=relation, head=head, feats=feats, start_char=start, end_char=end)


def _stanza_token(start, surface, *words):
    return SimpleNamespace(start_char=start, end_char=start + len(surface), words=words)


def _stanza_analysis(text, sentences, language="pt"):
    doc = SimpleNamespace(sentences=[SimpleNamespace(tokens=tokens) for tokens in sentences])
    return _stanza_doc_to_analysis(text, doc, lang_code=language, engine_version="fixture", config_digest="test")


def _stanza_phrase(prep, article, surface, noun, gender, number, *, offset=0, spans="parent"):
    boundary = offset + len(surface)
    features = f"Gender={gender}|Number={number}"
    if spans == "split":
        left, right = (offset, offset + len(prep)), (offset + len(prep), boundary)
    elif spans == "same":
        left = right = (offset, boundary)
    else:
        left = right = (None, None)
    return [
        _stanza_token(offset, surface, _stanza_word(1, prep, "ADP", "case", 3, start=left[0], end=left[1]),
                      _stanza_word(2, article, "DET", "det", 3, feats="Definite=Def|PronType=Art|" + features,
                                   start=right[0], end=right[1])),
        _stanza_token(boundary + 1, noun, _stanza_word(3, noun, "NOUN", "root", 0, feats=features)),
    ]


@pytest.mark.parametrize(("language", "form", "prep", "article", "noun", "gender", "number", "spans"), [
    ("pt", "do", "de", "o", "livro", "Masc", "Sing", "same"),
    ("pt", "da", "de", "a", "casa", "Fem", "Sing", "parent"),
    ("pt", "no", "em", "o", "prédio", "Masc", "Sing", "parent"),
    ("pt", "nas", "em", "as", "ruas", "Fem", "Plur", "parent"),
    ("pt", "ao", "a", "o", "parque", "Masc", "Sing", "split"),
    ("pt", "aos", "a", "os", "clientes", "Masc", "Plur", "split"),
    ("pt", "à", "a", "a", "feira", "Fem", "Sing", "parent"),
    ("fr", "au", "à", "le", "marché", "Masc", "Sing", "parent"),
    ("fr", "des", "de", "les", "maisons", "Fem", "Plur", "same"),
    ("es", "del", "de", "el", "centro", "Masc", "Sing", "parent"),
    ("es", "al", "a", "el", "centro", "Masc", "Sing", "same"),
    ("it", "della", "di", "la", "piazza", "Fem", "Sing", "parent"),
    ("it", "nel", "in", "il", "parco", "Masc", "Sing", "parent"),
])
def test_stanza_article_contraction_has_one_surface_and_both_dependency_edges(
    language, form, prep, article, noun, gender, number, spans,
):
    text = f"{form} {noun}"
    analysis = _stanza_analysis(text, [_stanza_phrase(prep, article, form, noun, gender, number, spans=spans)], language)
    written, head = analysis.tokens
    assert (written.text, written.pos, written.dependency, written.head_start) == (form, "ADP", "case", head.start)
    assert written.morphology["Gender"] == gender and written.morphology["Number"] == number
    graph, = analysis.alignments
    assert graph.sources[0] == graph.sources[1]
    assert graph.segments() == ((0, len(form)), (len(form) + 1, len(text)))
    preposition, determiner, logical_head = graph.tokens
    assert (preposition.text, determiner.text, logical_head.text) == (prep, article, noun)
    assert preposition.head_start == determiner.head_start == logical_head.start
    assert preposition.dependency == "case" and determiner.dependency == "det"
    assert determiner.morphology["Gender"] == gender and determiner.morphology["Number"] == number
    assert not preposition.morphology
    assert LinguisticAnalysis.model_validate_json(analysis.model_dump_json()) == analysis


def test_stanza_preserves_unrelated_split_and_distinguishes_shared_word_heads():
    tokens = [
        _stanza_token(0, "I", _stanza_word(1, "I", "PRON", "nsubj", 4)),
        _stanza_token(2, "can't", _stanza_word(2, "ca", "AUX", "aux", 4, start=2, end=4),
                      _stanza_word(3, "n't", "PART", "advmod", 4, start=4, end=7)),
        _stanza_token(8, "go", _stanza_word(4, "go", "VERB", "root", 0)),
    ]
    split = _stanza_analysis("I can't go", [tokens], "en")
    assert [t.text for t in split.tokens] == ["I", "ca", "n't", "go"]
    assert not split.alignments
    shared = _stanza_analysis("dímelo ya", [[
        _stanza_token(0, "dímelo", _stanza_word(1, "di", "VERB", "root", 0),
                      _stanza_word(2, "me", "PRON", "iobj", 1), _stanza_word(3, "lo", "PRON", "obj", 1)),
        _stanza_token(7, "ya", _stanza_word(4, "ya", "ADV", "advmod", 1)),
    ]], "es")
    graph, = shared.alignments
    assert [(word.text, word.head_start) for word in graph.tokens] == [("di", 0), ("me", 0), ("lo", 0), ("ya", 0)]
    assert shared.tokens[0].text == "dímelo" and shared.tokens[1].head_start == 0


def test_stanza_logical_heads_and_projection_use_sentence_local_ids():
    text = "do café.  ao banco"
    first = _stanza_phrase("de", "o", "do", "café", "Masc", "Sing")
    first.append(_stanza_token(7, ".", _stanza_word(4, ".", "PUNCT", "punct", 3)))
    second = _stanza_phrase("a", "o", "ao", "banco", "Masc", "Sing", offset=10, spans="split")
    facts = _stanza_analysis(text, [first, second])
    assert [word.head_start for word in facts.tokens] == [3, 3, 3, 13, 13]
    phrase = project_analysis(facts, text[10:], tuple(range(10, len(text))))
    graph, = phrase.alignments
    assert graph.segments() == ((0, 2), (3, 8))
    assert [t.head_start for t in graph.tokens] == [4, 4, 4]
    with pytest.raises(ValueError, match="splits a linguistic token"):
        project_analysis(facts, "o banco", tuple(range(11, len(text))))


def test_stanza_projection_retains_contracted_words_inside_a_sentence():
    text = "Gosto do livro."
    phrase = _stanza_phrase("de", "o", "do", "livro", "Masc", "Sing", offset=6)
    phrase[1].words[0].head = 4
    phrase[1].words[0].deprel = "obl"
    facts = _stanza_analysis(text, [[
        _stanza_token(0, "Gosto", _stanza_word(4, "Gosto", "VERB", "root", 0)),
        *phrase,
        _stanza_token(14, ".", _stanza_word(5, ".", "PUNCT", "punct", 4)),
    ]])
    result = project_analysis(facts, "do livro", tuple(range(6, 14)))
    graph, = result.alignments
    assert graph.evidence_only and graph.text == "de o livro"
    assert graph.sources[0] == graph.sources[1]
    assert graph.segments() == ((0, 2), (3, 8))
    assert [(word.start, word.head_start) for word in graph.tokens] == [(0, 5), (3, 5), (5, None)]
    contracted = project_analysis(result, "do", (0, 1))
    shorter, = contracted.alignments
    assert shorter.text == "de o" and [t.head_start for t in shorter.tokens] == [None, None]
    assert shorter.tokens[1].morphology["Gender"] == "Masc"
    assert facts.alignments[0].tokens[3].head_start == 0
    # A productive alignment is a whole construction. Truncating its
    # source must not make part of the construction independently valid.
    facts.alignments[0].evidence_only = False
    assert not project_analysis(facts, "do livro", tuple(range(6, 14))).alignments


def test_stanza_word_evidence_uses_lemma_when_a_word_has_no_text():
    phrase = _stanza_phrase("de", "o", "do", "livro", "Masc", "Sing", spans="same")
    for word in phrase[0].words:
        del word.text
    graph, = _stanza_analysis("do livro", [phrase]).alignments
    assert graph.text == "de o livro"
    assert graph.tokens[1].dependency == "det"


def test_portuguese_stanza_contractions_practice_the_whole_spelling_and_exclude_the_free_article(tmp_path):
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "pt-br")
    graph = ProviderGraph(source.compile())
    store = AnalysisStore(tmp_path)
    context = ExercisePreviewContext(language="pt-br", skill_definitions=graph.concepts, analysis_store=store)
    for form, preposition, noun, gender, target in [
        ("ao", "a", "parque", "Masc", "ao"), ("do", "de", "livro", "Masc", "do"),
        ("no", "em", "mercado", "Masc", "no"), ("ao", "a", "feira", "Fem", None),
    ]:
        text = f"{form} {noun}"
        words = _stanza_phrase(preposition, "o", form, noun, gender, "Sing", spans="split" if form == "ao" else "parent")
        words[0].words[1].feats = "Gender=Masc|Number=Sing|PronType=Art|Definite=Def"
        analysis = _stanza_analysis(text, [words])
        store.save_prediction("pt-br", analysis)
        for label in ("ao", "do", "no", "art-o"):
            ref = graph.resolve_ref(label)
            matches = match_dependencies(ref, graph.concepts[ref], None, analysis, None, set(), language="pt-br")
            assert bool(matches) is (label == target)
            if matches:
                assert resolve_practice_segments_for_ref(text, ref, context) == [(0, len(form))]



def test_portuguese_citation_articles_preserve_lexical_identity():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-citations", "language": "pt-br",
        "concept_sets": [{"name": "Bebidas", "kind": "lexical", "concepts": [
            {"id": "agua", "text": "a água", "pos": "noun", "sense": "líquido que se bebe"},
            {"id": "cafe", "text": "o café", "pos": "noun", "sense": "bebida feita com grãos torrados"},
        ]}],
    }).compile()
    analysis = _ud_sentence("Água", [("Água", "água", "NOUN", {"Number": "Sing"}, "root", 0)])
    assert not validate_annotation(inventory, "[Água](concept:agua)", analysis=analysis).issues
    assert validate_annotation(inventory, "[Água](concept:cafe)", analysis=analysis).issues
    assert lexical_citation_head("A Tarde", "pt-br", "proper_noun") is None


@pytest.mark.parametrize(("noun", "adjective", "lemma", "surface", "valid"), [
    ("tarefa", "doméstica", "doméstico", "domésticas", True),
    ("conta", "bancária", "bancário", "bancárias", True),
    ("tarefa", "doméstica", "doméstico", "domésticos", False),
    ("tarefa", "doméstica", "doméstico", "doméstica", False),
    ("tarefa", "doméstica", "prático", "domésticas", False),
    ("tarefa", "doméstica", "doméstico", "práticas", False),
])
def test_portuguese_feminine_compound_needs_matching_plural_modifier(noun, adjective, lemma, surface, valid):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-modifiers", "language": "pt-br",
        "concept_sets": [{"name": "Casa", "kind": "lexical", "concepts": [
            {"id": "item", "text": f"a {noun} {adjective}", "pos": "noun", "sense": "assunto da casa"},
        ]}],
    }).compile()
    text = f"{noun}s {surface}"
    analysis = _ud_sentence(text, [
        (noun + "s", noun, "NOUN", {"Number": "Plur", "Gender": "Fem"}, "root", 0),
        (surface, lemma, "ADJ", {"Number": "Plur", "Gender": "Fem"}, "amod", 0),
    ])

    def errors():
        result = validate_annotation(inventory, f"[{text}](concept:item)", analysis=analysis, validation_closure="open")
        return {issue.code for issue in result.issues if issue.code != "uncovered_text"}

    if valid:
        assert "lexical_lemma_mismatch" not in errors()
        analysis.tokens[1].head_start = analysis.tokens[1].start
        assert "lexical_lemma_mismatch" in errors()
    else:
        assert "lexical_lemma_mismatch" in errors()


@pytest.mark.parametrize(("matrix", "verb", "marker", "clitic", "valid"), [
    ("", "Volto", "sem", "me", True),
    ("", "Volto", "sem", "se", False),
    ("Consigo", "voltar", "sem", "me", True),
    ("Consigo", "voltar", "sem", "se", False),
    ("Consegue", "voltar", "sem", "se", True),
    ("Consegue", "voltar", "sem", "me", False),
    ("Consigo", "voltar", "para", "me", False),
    ("Mando", "voltar", "sem", "me", False),
    ("", "Volto", "sem", "te", False),
])
def test_portuguese_sem_pronominal_needs_a_shared_subject(matrix, verb, marker, clitic, valid):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-sem", "language": "pt-br",
        "concept_sets": [{"name": "Caminho", "kind": "lexical", "concepts": [
            {"id": "acao", "text": "perder-se", "pos": "verb", "sense": "ficar sem saber o caminho"},
        ]}],
    }).compile()
    finite = {"Number": "Sing", "Person": "3" if matrix == "Consegue" else "1", "VerbForm": "Fin"}
    infinitive = {"VerbForm": "Inf"}
    start = int(bool(matrix))
    tokens = []
    if matrix:
        tokens.append((matrix, "mandar" if matrix == "Mando" else "conseguir", "VERB", finite, "root", 0))
    tokens.extend([
        (verb, "voltar", "VERB", infinitive if matrix else finite, "xcomp" if matrix else "root", 0),
        (marker, marker, "SCONJ", {}, "mark", start + 3),
        (clitic, clitic, "PRON", {}, "obj", start + 3),
        ("perder", "perder", "VERB", infinitive, "advcl", start),
    ])
    text = " ".join(token[0] for token in tokens)
    analysis = _pt_news_reading(text, tokens)
    markup = text.replace("perder", "[perder](concept:acao)")

    def matches():
        result = validate_annotation(inventory, markup, analysis=analysis, validation_closure="open")
        return all(issue.code == "uncovered_text" for issue in result.issues)

    assert matches() is valid
    if valid:
        analysis.tokens[-3].head_start = analysis.tokens[start].start
        assert not matches()


@pytest.mark.parametrize(("modal", "person", "pronoun", "dependency", "verb", "valid"), [
    ("Posso", "1", "me", "obj", "arrepender", True),
    ("Pode", "3", "se", "expl", "comprometer", True),
    ("Quer", "3", "se", "expl:pv", "arrepender", True),
    ("Pretende", "3", "se", "expl", "aposentar", True),
    ("Pretende", "3", "me", "obj", "aposentar", False),
    ("Pretendo", "1", "se", "expl", "aposentar", False),
    ("Pretendo", "1", "me", "obj", "aposentar", True),
    ("Manda", "3", "se", "expl", "aposentar", False),
    ("Posso", "1", "te", "obj", "comprometer", False),
    ("Pode", "3", "me", "obj", "comprometer", False),
    ("Pode", "3", "se", "mark", "comprometer", False),
    ("Posso", "1", "me", "obj", "defender", False),
])
def test_portuguese_pronominal_citation_preserves_identity_and_requires_agreement(
    modal, person, pronoun, dependency, verb, valid,
):
    citation = {"arrepender": "arrepender-se", "aposentar": "aposentar-se"}.get(verb, "comprometer-se")
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-clitics", "language": "pt-br",
        "concept_sets": [{"name": "Decisões", "kind": "lexical", "concepts": [
            {"id": "acao", "text": citation, "pos": "verb", "sense": "ação pronominal"},
        ]}],
    }).compile()
    text = f"{modal} {pronoun} {verb}"
    markup = f"{modal} {pronoun} [{verb}](concept:acao)"
    raw = _pt_news_reading(text, [
        (modal, {"Quer": "querer", "Pretende": "pretender", "Pretendo": "pretender", "Manda": "mandar"}.get(modal, "poder"), "VERB",
         {"Number": "Sing", "Person": person, "VerbForm": "Fin"}, "root", 0),
        (pronoun, pronoun, "PRON", {}, dependency, 2),
        (verb, verb, "VERB", {"VerbForm": "Inf"}, "xcomp", 0),
    ])

    def errors():
        # This one-entry inventory has no Concepts for the modal or the
        # pronoun. Check lexical identity with open closure as in the course.
        result = validate_annotation(inventory, markup, analysis=raw, validation_closure="open")
        return [issue.code for issue in result.issues if issue.code != "uncovered_text"]

    if valid:
        assert not errors()
    else:
        assert "lexical_span_mismatch" in errors()
    raw.tokens[1].head_start = raw.tokens[0].start
    assert "lexical_span_mismatch" in errors()
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[0].lemma = "prometer"
    assert "lexical_span_mismatch" in errors()


@pytest.mark.parametrize(("subject", "pronoun", "verb", "valid"), [
    ("Ela", "se", "adaptou", True),
    ("Eu", "me", "adaptei", True),
    ("Eu", "se", "adaptei", False),
    ("Ela", "me", "adaptou", False),
    ("Eu", "se", "adaptou", False),
    ("Elas", "se", "adaptou", False),
    ("Ela", "se", "preparou", False),
])
def test_portuguese_finite_pronominal_citation_needs_both_agreement_and_form_license(
    subject, pronoun, verb, valid,
):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-finite", "language": "pt-br",
        "concept_sets": [{"name": "Mudanças", "kind": "lexical", "concepts": [
            {"id": "acao", "text": "adaptar-se", "pos": "verb", "sense": "ajustar a própria rotina"},
        ]}],
    }).compile()
    raw = _pt_news_reading(f"{subject} {pronoun} {verb}", [
        (subject, subject.lower(), "PRON", {
            "Person": "1" if subject == "Eu" else "3",
            "Number": "Plur" if subject == "Elas" else "Sing",
        }, "nsubj", 2),
        (pronoun, pronoun, "PRON", {}, "expl", 2),
        (verb, "preparar" if verb == "preparou" else "adaptar", "VERB", {
            "Mood": "Ind", "Tense": "Past", "VerbForm": "Fin",
            "Person": "1" if verb == "adaptei" else "3", "Number": "Sing",
        }, "root", 2),
    ])
    markup = f"{subject} {pronoun} [{verb}](concept:acao)"

    def errors():
        result = validate_annotation(inventory, markup, analysis=raw, validation_closure="open")
        return {issue.code for issue in result.issues if issue.code != "uncovered_text"}

    if valid:
        # Lexical identity alone cannot teach or license a past ending.
        assert errors() == {"unlicensed_verb_realization"}
    else:
        assert "lexical_span_mismatch" in errors()
    raw.tokens[1].head_start = raw.tokens[0].start
    assert "lexical_span_mismatch" in errors()
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[0].dependency = "obj"
    assert "lexical_span_mismatch" in errors()


@pytest.mark.parametrize(("subject", "aux", "pronoun", "nested", "valid"), [
    ("Eu", "vou", "me", False, True),
    ("Eu", "vou", "me", True, True),
    ("Eles", "vão", "se", False, True),
    ("Eles", "vão", "me", False, False),
    ("Eu", "vou", "se", True, False),
    ("Eles", "vou", "me", True, False),
    ("Eu", "vão", "se", False, False),
])
def test_portuguese_pronominal_citation_uses_finite_auxiliary_for_person(
    subject, aux, pronoun, nested, valid,
):
    target = 4 if nested else 3
    text = f"{subject} {aux} " + ("tentar " if nested else "") + f"{pronoun} organizar"
    raw = _pt_news_reading(text, [
        (subject, subject.lower(), "PRON", {
            "Number": "Plur" if subject == "Eles" else "Sing", "Person": "3" if subject == "Eles" else "1",
        }, "nsubj", 2 if nested else target),
        (aux, "ir", "AUX", {
            "Number": "Plur" if aux == "vão" else "Sing", "Person": "3" if aux == "vão" else "1",
            "VerbForm": "Fin",
        }, "aux", 2 if nested else target),
        *([("tentar", "tentar", "VERB", {"VerbForm": "Inf"}, "root", 2)] if nested else []),
        (pronoun, pronoun, "PRON", {}, "expl", target),
        ("organizar", "organizar", "VERB", {"VerbForm": "Inf"}, "xcomp" if nested else "root", 2 if nested else target),
    ])
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-auxiliary", "language": "pt-br",
        "concept_sets": [{"name": "Planos", "kind": "lexical", "concepts": [
            {"id": "acao", "text": "organizar-se", "pos": "verb", "sense": "preparar a própria rotina"},
        ]}],
    }).compile()

    def recognized():
        markup = text.replace("organizar", "[organizar](concept:acao)")
        result = validate_annotation(inventory, markup, analysis=raw, validation_closure="open")
        return all(issue.code == "uncovered_text" for issue in result.issues)

    assert recognized() is valid
    if nested:
        raw.tokens[2].lemma = "mandar"
        assert not recognized()
        raw.tokens[2].lemma = "tentar"
        raw.tokens[0].head_start = raw.tokens[target].start
        assert not recognized()
    raw.tokens[1].dependency = "advcl"
    assert not recognized()


@pytest.mark.parametrize(("word", "lemma", "pos"), [
    ("convidá-lo", "convidar", "VERB"), ("convidá-las", "convidar", "ADV"),
    ("recebê-la", "receber", "VERB"), ("vê-los", "ver", "VERB"),
    ("ouvi-lo", "ouvir", "VERB"), ("abri-las", "abrir", "VERB"),
    ("incluí-la", "incluir", "VERB"), ("pô-lo", "pôr", "VERB"),
])
def test_portuguese_governed_infinitive_with_attached_object_preserves_one_spelling(word, lemma, pos):
    raw = _pt_news_reading(f"Quero {word}", [
        ("Quero", "querer", "VERB", {"VerbForm": "Fin", "Person": "1"}, "root", 0),
        (word, word, pos, {"VerbForm": "Fin", "Tense": "Pres", "Gender": "Masc"}, "xcomp", 0),
    ])
    result = portuguese_interpretation(raw)
    assert [t.text for t in result.tokens] == ["Quero", word]
    action = result.tokens[1]
    assert (action.pos, action.lemma, action.morphology) == ("VERB", lemma, {"VerbForm": "Inf"})
    assert result.text[action.start:action.end] == word
    assert raw.tokens[1].lemma == word
    assert portuguese_interpretation(result) is result
    raw.tokens[1].dependency = "nmod"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("word", "expected"), [
    ("enviá-la", "enviar"), ("lê-lo", "ler"), ("trazê-los", "trazer"),
    ("enviar-la", None), ("envia-la", None), ("le-lo", None), ("trazer-los", None),
    ("fá-lo", None), ("vê-la-ei", None), ("leva-lo", None), ("inclui-la", None),
])
def test_portuguese_attached_object_after_ir_rejects_wrong_spelling(word, expected):
    raw = _pt_news_reading(f"Vou {word}", [
        ("Vou", "ir", "AUX", {"VerbForm": "Fin", "Person": "1"}, "aux", 1),
        (word, word, "VERB", {"VerbForm": "Inf"}, "root", 1),
    ])
    reading = portuguese_interpretation(raw)
    if expected is None:
        assert reading is raw
    else:
        assert reading.tokens[1].lemma == expected
    raw.tokens[0].dependency = "nsubj"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "pos", "lemma", "action", "target"), [
    ("Devo", "VERB", "dever", "enviá-la", "enviar"),
    ("Posso", "PROPN", "poder", "convidá-la", "convidar"),
    ("Posso", "VERB", "poder", "levá-los", "levar"),
    ("Devem", "VERB", "dever", "levá-los", None),
    ("Devo", "PROPN", "dever", "enviar-la", None),
    ("Posso", "PROPN", "poder", "fazê-lo", "fazer"),
    ("Preciso", "NOUN", "precisar", "devolvê-lo", "devolver"),
    ("Preciso", "PROPN", "precisar", "pagá-la", "pagar"),
    ("Preciso", "PROPN", "precisar", "devolver-lo", None),
    ("Quero", "VERB", "querer", "abri-lo", "abrir"),
    ("Livro", "NOUN", "livro", "devolvê-lo", None),
])
def test_portuguese_modal_misparsed_as_subject_before_attached_object(form, pos, lemma, action, target):
    raw = _pt_news_reading(f"{form} {action}", [
        (form, form, pos, {}, "nsubj", 1),
        (action, action, "VERB", {"VerbForm": "Fin", "Tense": "Past"}, "root", 1),
    ])
    reading = portuguese_interpretation(raw)
    if target is None:
        assert reading is raw
        return
    modal, verb = reading.tokens
    assert (modal.lemma, modal.pos, modal.dependency.casefold()) == (lemma, "VERB", "root")
    assert (verb.lemma, verb.dependency, verb.head_start) == (target, "xcomp", modal.start)
    assert verb.morphology == {"VerbForm": "Inf"}
    assert portuguese_interpretation(reading) is reading
    raw.tokens[0].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("governor", "pos", "dep", "action", "lemma"), [
    ("preciso", "ADJ", "xcomp", "vê-lo", "ver"),
    ("preciso", "VERB", "xcomp", "ouvi-la", "ouvir"),
    ("preciso", "ADJ", "obj", "amá-los", "amar"),
    ("preciso", "ADJ", "ccomp", "explicá-lo", "explicar"),
    ("preciso", "ADJ", "csubj", "propô-las", "propor"),
    ("pretendo", "VERB", "xcomp", "enviá-las", "enviar"),
])
def test_portuguese_infinitive_after_eu_with_predictable_modal(governor, pos, dep, action, lemma):
    raw = _pt_news_reading(f"Eu {governor} {action}", [
        ("Eu", "eu", "PRON", {"Person": "1", "Number": "Sing"}, "nsubj", 1),
        (governor, governor, pos, {}, "root", 1),
        (action, action, "VERB", {"VerbForm": "Inf"}, dep, 1),
    ])
    result = portuguese_interpretation(raw)
    assert result.tokens[2].lemma == lemma
    assert result.tokens[1].lemma == ("precisar" if governor == "preciso" else "pretender")
    assert result.tokens[1].pos == "VERB"
    assert portuguese_interpretation(result) is result


@pytest.mark.parametrize(("spelling", "parsed", "kind"), [
    ("vê-los", "PROPN", "obj"), ("vê-los", "NOUN", "xcomp"),
    ("vê-los", "INTJ", "xcomp"), ("vê-los", "VERB", "obj"),
])
def test_portuguese_governed_clitic_mistagged_as_a_name(spelling, parsed, kind):
    raw = _pt_news_reading(f"Eu posso {spelling}", [
        ("Eu", "eu", "PRON", {"Person": "1", "Number": "Sing"}, "nsubj", 1),
        ("posso", "poder", "VERB", {"VerbForm": "Fin"}, "root", 1),
        (spelling, spelling, parsed, {}, kind, 1),
    ])
    reading = portuguese_interpretation(raw)
    action = reading.tokens[2]
    assert (action.pos, action.lemma, action.dependency) == ("VERB", "ver", "xcomp")
    assert action.morphology == {"VerbForm": "Inf"}
    assert portuguese_interpretation(reading) is reading
    raw.tokens[2].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("form", "pos", "relation", "reverse"), [
    ("Vou", "AUX", "nsubj", False), ("Vou", "AUX", "aux", False),
    ("Vou", "AUX", "det", False), ("Vou", "AUX", "flat:name", True),
    ("Posso", "PROPN", "flat:name", True), ("Posso", "VERB", "xcomp", True),
    ("Posso", "PRON", "nsubj", True), ("Posso", "VERB", "nsubj", False),
])
def test_portuguese_attached_infinitive_with_mistagged_first_person(form, pos, relation, reverse):
    head = 0 if reverse else 1
    raw = _pt_news_reading(f"{form} vê-los", [
        (form, form, pos, {}, "root" if reverse else relation, head),
        ("vê-los", "vê-los", "PROPN", {}, relation if reverse else "root", head),
    ])
    reading = portuguese_interpretation(raw)
    governor, action = reading.tokens
    assert (action.pos, action.lemma, action.morphology) == ("VERB", "ver", {"VerbForm": "Inf"})
    assert governor.morphology["Person"] == "1"
    if form == "Vou":
        assert (governor.lemma, governor.dependency, governor.head_start) == ("ir", "aux", action.start)
        assert action.dependency.casefold() == "root"
    else:
        assert (action.dependency, action.head_start) == ("xcomp", governor.start)
        assert governor.lemma == "poder" and governor.dependency.casefold() == "root"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].text = "ve-los"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("person", "number", "relation", "valid"), [
    ("3", "Sing", "expl:pv", True), ("3", "Sing", "expl:pass", False),
    ("3", "Sing", "obj", False), ("3", "Sing", "expl", False),
    ("1", "Sing", "expl:pv", False), ("3", "Plur", "expl:pv", False),
])
def test_pronominal_citation_with_noun_subject_requires_a_pronominal_edge(person, number, relation, valid):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-stories", "language": "pt-br",
        "concept_sets": [{"name": "Narrativas", "kind": "lexical", "concepts": [
            {"id": "acao", "text": "passar-se", "pos": "verb", "sense": "ter lugar"},
        ]}],
    }).compile()
    raw = _pt_news_reading("O filme se passa aqui", [
        ("O", "o", "DET", {}, "det", 1),
        ("filme", "filme", "NOUN", {"Number": "Sing"}, "nsubj", 3),
        ("se", "se", "PRON", {}, relation, 3),
        ("passa", "passar", "VERB", {
            "Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin", "Person": person, "Number": number,
        }, "root", 3),
        ("aqui", "aqui", "ADV", {}, "advmod", 3),
    ])

    def errors():
        result = validate_annotation(
            inventory, "O filme se [passa](concept:acao) aqui", analysis=raw, validation_closure="open",
        )
        return {issue.code for issue in result.issues if issue.code != "uncovered_text"}

    if valid:
        assert errors() == {"unlicensed_verb_realization"}
    else:
        assert "lexical_span_mismatch" in errors()
    raw.tokens[2].head_start = raw.tokens[1].start
    assert "lexical_span_mismatch" in errors()


@pytest.mark.parametrize(("object_form", "pos", "dependency", "action", "lemma", "tense"), [
    ("as", "DET", "det", "publiquei", "publicar", "Past"),
    ("o", "DET", "obj", "conheço", "conhecer", "Pres"),
    ("a", "ADP", "case", "convidei", "convidar", "Past"),
    ("os", "PRON", "obj", "recebi", "receber", "Past"),
])
def test_portuguese_finite_direct_object_derives_a_pronoun_not_an_article(
    object_form, pos, dependency, action, lemma, tense,
):
    raw = _pt_news_reading(f"Eu não {object_form} {action}", [
        ("Eu", "eu", "PRON", {"Person": "1", "Number": "Sing"}, "nsubj", 3),
        ("não", "não", "ADV", {}, "advmod", 3),
        (object_form, "o", pos, {}, dependency, 3),
        (action, action, "NOUN", {"Number": "Plur", "Gender": "Masc"}, "root", 3),
    ])
    reading = portuguese_interpretation(raw)
    obj, verb = reading.tokens[2:]
    assert (verb.pos, verb.lemma, verb.morphology["Tense"]) == ("VERB", lemma, tense)
    assert (obj.pos, obj.dependency, obj.head_start) == ("PRON", "obj", verb.start)
    assert obj.morphology["Case"] == "Acc"
    assert obj.morphology["Number"] == ("Plur" if object_form.endswith("s") else "Sing")
    assert obj.morphology["Gender"] == ("Fem" if object_form.startswith("a") else "Masc")
    assert raw.tokens[2].pos == pos and raw.tokens[3].pos == "NOUN"
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw).tokens[3].pos == "NOUN"
    raw.tokens[1].head_start = raw.tokens[3].start
    raw.tokens[2].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw).tokens[3].pos == "NOUN"


@pytest.mark.parametrize(("subject", "action", "expected"), [
    ("Eu", "convidei", True), ("Eu", "vi", True),
    ("Eu", "convide", False), ("Eu", "convideí", False), ("Eu", "jornalista", False),
    ("Eu", "virei", False), ("Eu", "ajuda", False), ("Ela", "convidei", False),
])
def test_portuguese_clitic_inverted_root_requires_first_person_and_known_spelling(subject, action, expected):
    raw = _pt_news_reading(f"{subject} a {action}", [
        (subject, subject.lower(), "PRON", {"Person": "1" if subject == "Eu" else "3"}, "root", 0),
        ("a", "a", "ADP", {}, "case", 2),
        (action, action, "NOUN", {}, "nmod", 0),
    ])
    reading = portuguese_interpretation(raw)
    if not expected:
        assert reading is raw
        return
    actor, obj, verb = reading.tokens
    assert actor.dependency == "nsubj" and actor.head_start == verb.start
    assert obj.dependency == "obj" and obj.head_start == verb.start
    assert verb.dependency.casefold() == "root" and verb.head_start in {verb.start, None}
    assert portuguese_interpretation(reading) is reading
    raw.tokens[2].head_start = raw.tokens[1].start
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("article", "noun"), [
    ("a", "professora"), ("os", "vizinhos"), ("as", "imagens"), ("o", "aviso"),
])
def test_portuguese_object_repair_preserves_articles_after_verbs(article, noun):
    raw = _pt_news_reading(f"Eu não vi {article} {noun}", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 2),
        ("não", "não", "ADV", {}, "advmod", 2),
        ("vi", "ver", "VERB", {"VerbForm": "Fin", "Tense": "Past", "Person": "1"}, "root", 2),
        (article, "o", "DET", {"PronType": "Art"}, "det", 4),
        (noun, noun, "NOUN", {
            "Gender": "Fem" if article.startswith("a") else "Masc",
            "Number": "Plur" if article.endswith("s") else "Sing",
        }, "obj", 2),
    ])
    assert portuguese_interpretation(raw).tokens[3:] == raw.tokens[3:]


def test_portuguese_object_repair_keeps_matching_accusative_and_aspect_evidence():
    raw = _pt_news_reading("Eu as vi", [
        ("Eu", "eu", "PRON", {"Person": "1"}, "nsubj", 2),
        ("as", "elas", "PRON", {
            "Case": "Acc", "Gender": "Fem", "Number": "Plur", "Person": "3", "PronType": "Prs",
        }, "obj", 2),
        ("vi", "ver", "VERB", {
            "VerbForm": "Fin", "Tense": "Past", "Person": "1", "Number": "Sing", "Mood": "Ind", "Aspect": "Perf",
        }, "root", 2),
    ])
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize(("governor", "marker", "word", "target"), [
    ("ter", "que", "recebê-los", "receber"), ("ter", "que", "ouvi-la", "ouvir"),
    ("ter", "que", "receber-los", None), ("ter", "quando", "ouvi-la", None),
    ("haver", "que", "ouvi-la", None),
])
def test_portuguese_obligation_with_attached_object_needs_ter_and_que(embedded, governor, marker, word, target):
    head = 0 if embedded else 2
    form = "Tenho" if governor == "ter" else "Hei"
    raw = _pt_news_reading(f"{form} {marker} {word}", [
        (form, governor, "AUX", {"VerbForm": "Fin"}, "root" if embedded else "aux", head),
        (marker, marker, "SCONJ", {}, "mark", 2),
        (word, word, "VERB", {"VerbForm": "Fin"}, "ccomp" if embedded else "root", head),
    ])
    reading = portuguese_interpretation(raw)
    if target is None:
        assert reading is raw
        return
    assert reading.tokens[2].lemma == target
    assert reading.tokens[2].morphology == {"VerbForm": "Inf"}
    assert reading.tokens[:2] == raw.tokens[:2]
    assert portuguese_interpretation(reading) is reading
    raw.tokens[1].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[0].morphology = {"VerbForm": "Inf"}
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("head", "relation"), [(1, "det"), (1, "cop"), (2, "nsubj"), (2, "case")])
def test_portuguese_attached_object_does_not_override_a_competing_edge(head, relation):
    raw = _pt_news_reading("O Preciso devolvê-lo", [
        ("O", "o", "DET", {}, relation, head),
        ("Preciso", "preciso", "NOUN", {}, "nsubj", 2),
        ("devolvê-lo", "devolvê-lo", "VERB", {"VerbForm": "Fin"}, "root", 2),
    ])
    assert portuguese_interpretation(raw) is raw


def test_portuguese_attached_object_preserves_separate_roots():
    raw = _pt_news_reading("Devo usá-las", [
        ("Devo", "dever", "VERB", {"VerbForm": "Fin"}, "root", 0),
        ("usá-las", "usá-las", "NOUN", {}, "root", 1),
    ])
    assert portuguese_interpretation(raw) is raw


def test_portuguese_attached_object_in_evaluation_requires_a_copula():
    raw = _pt_news_reading("É importante ouvi-la", [
        ("É", "ser", "AUX", {"VerbForm": "Fin"}, "cop", 1),
        ("importante", "importante", "ADJ", {}, "root", 1),
        ("ouvi-la", "ouvi-la", "VERB", {"VerbForm": "Inf"}, "csubj", 1),
    ])
    assert portuguese_interpretation(raw).tokens[2].lemma == "ouvir"
    raw.tokens[0].dependency = "aux:pass"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("verb", "finite"), [
    ("candidatar", True), ("organizar", False), ("formar", False), ("aposentar", False),
])
def test_portuguese_vou_before_attached_me_and_infinitive(verb, finite):
    form = {"VerbForm": "Fin", "Tense": "Fut", "Mood": "Sub"} if finite else {"VerbForm": "Inf"}
    raw = _pt_news_reading(f"Vou me {verb}", [
        ("Vou", "Vou", "PROPN", {"Gender": "Masc", "Number": "Sing"}, "nsubj", 2),
        ("me", "eu", "PRON", {"Person": "1", "Number": "Sing"}, "obj", 2),
        (verb, verb, "VERB", form, "root", 2),
    ])
    result = portuguese_interpretation(raw)
    auxiliary, _, action = result.tokens
    assert (auxiliary.lemma, auxiliary.pos, auxiliary.dependency) == ("ir", "AUX", "aux")
    assert auxiliary.head_start == action.start
    assert auxiliary.morphology == {
        "Mood": "Ind", "Person": "1", "Number": "Sing", "Tense": "Pres", "VerbForm": "Fin",
    }
    assert action.morphology == {"VerbForm": "Inf"}
    assert raw.tokens[0].pos == "PROPN"
    assert portuguese_interpretation(result) is result
    raw.tokens[1].head_start = raw.tokens[0].start
    assert portuguese_interpretation(raw) is raw
    raw.tokens[1].head_start = raw.tokens[2].start
    raw.tokens[2].lemma = "contar"
    assert portuguese_interpretation(raw) is raw


@pytest.mark.parametrize(("clitic_dep", "connector", "predicate", "valid"), [
    ("expl:pv", "Para", "preciso", True),
    ("expl:pv", "Para", "necessário", True),
    ("nsubj", "Para", "preciso", False),
    ("expl:pass", "Para", "preciso", False),
    ("obj", "Para", "preciso", False),
    ("expl:pv", "Sem", "preciso", False),
    ("expl:pv", "Para", "difícil", False),
])
def test_portuguese_impersonal_requirement_needs_a_pronominal_purpose_clause(clitic_dep, connector, predicate, valid):
    text = f"{connector} se candidatar é {predicate} estudar"
    raw = _pt_news_reading(text, [
        (connector, connector.lower(), "SCONJ", {}, "mark", 2),
        ("se", "se", "PRON", {}, clitic_dep, 2),
        ("candidatar", "candidatar", "VERB", {"VerbForm": "Inf"}, "advcl", 4),
        ("é", "ser", "AUX", {"VerbForm": "Fin", "Number": "Sing", "Person": "3"}, "cop", 4),
        (predicate, predicate, "ADJ", {}, "root", 4),
        ("estudar", "estudar", "VERB", {"VerbForm": "Inf"}, "csubj", 4),
    ])
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-purposes", "language": "pt-br",
        "concept_sets": [{"name": "Planos", "kind": "lexical", "concepts": [
            {"id": "acao", "text": "candidatar-se", "pos": "verb", "sense": "apresentar uma candidatura"},
        ]}],
    }).compile()

    def recognized():
        markup = text.replace("candidatar", "[candidatar](concept:acao)")
        result = validate_annotation(inventory, markup, analysis=raw, validation_closure="open")
        return all(issue.code == "uncovered_text" for issue in result.issues)

    assert recognized() is valid
    raw.tokens[5].dependency = "nsubj"
    assert not recognized()
    raw.tokens[5].dependency = "csubj"
    raw.tokens[1].head_start = raw.tokens[3].start
    assert not recognized()


def test_mexican_spanish_proper_names_keep_their_article():
    assert lexical_citation_head("El Salvador", "es-mx", "proper_noun") is None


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
