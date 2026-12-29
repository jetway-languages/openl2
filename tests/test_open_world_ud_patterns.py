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
from openl2.courses.exercise_preview import (
    ExercisePreviewContext,
    build_exercise_preview_context,
    resolve_practice_segments_for_ref,
)
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.learning_units import placeholder_ranges
from openl2.courses.libraries import load_library, validate_skill_examples
from openl2.courses.linguistic_analysis import (
    AnalysisToken,
    AnalyzerIdentity,
    LinguisticAnalysis,
    _stanza_doc_to_analysis,
    project_analysis,
    stanza_analyses,
    udpipe_analyses,
)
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


def test_branch_specific_token_constraints_do_not_disqualify_other_readings():
    analysis = _ud_sentence("She runs", [
        ("She", "she", "PRON", {}, "nsubj", 1),
        ("runs", "run", "VERB", {}, "root", 1),
    ])
    matcher = {
        "pattern": {"any_of": ["v -[aux]-> aux", "v -[nsubj]-> actor"]},
        "roles": {"aux": "<AUX, lemma=do>", "v": "<VERB, lemma=run>", "actor": "<PRON, surface=she>"},
    }
    hits = match_exported_matcher_definition("concept:run", matcher, analysis)
    assert [m.matched_pattern for m in hits] == ["v -[nsubj]-> actor"]
    matcher["roles"]["v"] = "<VERB, lemma=walk>"
    assert not match_exported_matcher_definition("concept:walk", matcher, analysis)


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


def test_stanza_pronominal_contraction_blanks_the_whole_comparison_link(tmp_path):
    text = "igual ao do trem"
    analysis = _stanza_analysis(text, [[
        _stanza_token(0, "igual", _stanza_word(1, "igual", "ADJ", "root", 0)),
        _stanza_token(6, "ao", _stanza_word(2, "a", "ADP", "case", 3, start=6, end=7),
                      _stanza_word(3, "o", "PRON", "obl", 1, start=7, end=8, feats="Gender=Masc|Number=Sing")),
        _stanza_token(9, "do", _stanza_word(4, "de", "ADP", "case", 6),
                      _stanza_word(5, "o", "DET", "det", 6, feats="Gender=Masc|Number=Sing")),
        _stanza_token(12, "trem", _stanza_word(6, "trem", "NOUN", "nmod", 3)),
    ]])
    _, link, _, noun = analysis.tokens
    assert (link.text, link.pos, link.lemma, link.head_start) == ("ao", "PRON", "a o", 0)
    assert noun.head_start == link.start
    words, = analysis.alignments
    assert words.tokens[1].head_start == words.tokens[2].start
    assert words.sources[1] == words.sources[2]

    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "pt-br")
    graph = ProviderGraph(source.compile())
    store = AnalysisStore(tmp_path)
    store.save_prediction("pt-br", analysis)
    context = ExercisePreviewContext(language="pt-br", skill_definitions=graph.concepts, analysis_store=store)
    assert resolve_practice_segments_for_ref(text, graph.resolve_ref("igual-a"), context) == [(6, 8)]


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
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    store = AnalysisStore(tmp_path)
    context = build_exercise_preview_context([], [], inventory=inventory, analysis_store=store, language="pt-br")
    for form, prep, article, noun, gender, target in [
        ("ao", "a", "o", "parque", "Masc", "ao"),
        ("do", "de", "o", "livro", "Masc", "do"),
        ("da", "de", "a", "feira", "Fem", "da"),
        ("no", "em", "o", "mercado", "Masc", "no"),
        ("nas", "em", "as", "ruas", "Fem", "nas-n"),
        ("ao", "a", "o", "feira", "Fem", None),
    ]:
        text = f"{form} {noun}"
        number = "Plur" if article == "as" else "Sing"
        lemma = "rua" if noun == "ruas" else noun
        spans = {"ao": "split", "do": "same", "nas": "same"}.get(form, "parent")
        words = _stanza_phrase(prep, article, form, noun, gender, number, spans=spans)
        words[1].words[0].lemma = lemma
        if article == "o":
            words[0].words[1].feats = "Gender=Masc|Number=Sing|PronType=Art|Definite=Def"
        analysis = _stanza_analysis(text, [words])
        store.save_prediction("pt-br", analysis)
        # The ending of parque does not establish its gender. Supply the
        # selected lexical sense from the library as a real exercise does.
        selected = {(len(form) + 1, len(text), graph.resolve_ref(lemma))}
        if noun == "parque":
            assert not resolve_practice_segments_for_ref(text, graph.resolve_ref("ao"), context)
        for label in ("ao", "do", "da", "no", "nas-n", "art-o", "art-a", "art-as"):
            ref = graph.resolve_ref(label)
            matches = match_dependencies(
                ref, graph.concepts[ref], None, analysis, None, selected,
                language="pt-br", lexical_features=graph.lexical_features,
            )
            assert bool(matches) is (label == target)
            segments = resolve_practice_segments_for_ref(text, ref, context, lexical_occurrences=selected)
            assert segments == ([(0, len(form))] if label == target else [])


def test_european_stanza_contractions_practice_whole_spelling_and_exclude_free_article(tmp_path):
    cases = [
        ("fr", "au", "à", "le", "café", "Masc", "Sing", "fr-contraction-au", ("le",)),
        ("fr", "du", "de", "le", "pain", "Masc", "Sing", "fr-contraction-du", ("le",)),
        ("es-mx", "al", "a", "el", "parque", "Masc", "Sing", "al-direccion", ("el-articulo",)),
        ("it", "al", "a", "il", "bar", "Masc", "Sing", "al", ("il",)),
        ("it", "nel", "in", "il", "parco", "Masc", "Sing", "it2-incontr0", ("il",)),
        ("de", "am", "an", "dem", "Bahnhof", "Masc", "Sing", "am-ort", ("dem",)),
    ]
    root = Path(__file__).resolve().parents[1] / "libraries"
    for lang, form, prep, article, noun, gender, number, target_key, free_article_keys in cases:
        _, source = load_library(root / lang)
        inventory = source.compile()
        graph = ProviderGraph(inventory)
        store = AnalysisStore(tmp_path / lang)
        context = build_exercise_preview_context([], [], inventory=inventory, analysis_store=store, language=lang)
        text = f"{form} {noun}"
        words = _stanza_phrase(prep, article, form, noun, gender, number, spans="parent")
        if lang == "de":
            words[0].words[1].feats = f"Case=Dat|Definite=Def|Gender={gender}|Number={number}|PronType=Art"
            words[1].words[0].feats = f"Case=Dat|Gender={gender}|Number={number}"
        analysis = _stanza_analysis(text, [words])
        store.save_prediction(lang, analysis)

        target_ref = graph.resolve_ref(target_key)
        assert match_dependencies(
            target_ref, graph.concepts[target_ref], None, analysis, None, set(),
            language=lang, lexical_features=graph.lexical_features,
        )
        assert resolve_practice_segments_for_ref(text, target_ref, context) == [(0, len(form))]

        for art_key in free_article_keys:
            if art_key not in {c.key for c in graph.concepts.values()}:
                continue
            art_ref = graph.resolve_ref(art_key)
            concept = graph.concepts[art_ref]
            if getattr(concept, "pattern", None):
                assert not match_dependencies(
                    art_ref, concept, None, analysis, None, set(),
                    language=lang, lexical_features=graph.lexical_features,
                )


def test_portuguese_me_chamo_matches_official_stanza_iobj_parse():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "pt-br")
    inventory = source.compile()
    graph = ProviderGraph(inventory)
    me_chamo = graph.resolve_ref("me-chamo")
    sentence = _ud_sentence("Não, eu me chamo Alex.", [
        ("Não", "não", "ADV", {"Polarity": "Neg"}, "advmod", 4),
        (",", ",", "PUNCT", {}, "punct", 0),
        ("eu", "eu", "PRON", {"Case": "Nom", "Number": "Sing", "Person": "1", "PronType": "Prs"}, "nsubj", 4),
        ("me", "eu", "PRON", {"Case": "Acc", "Number": "Sing", "Person": "1", "PronType": "Prs"}, "iobj", 4),
        ("chamo", "chamar", "VERB", {"Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Pres", "VerbForm": "Fin"}, "root", 4),
        ("Alex", "Alex", "PROPN", {"Gender": "Masc", "Number": "Sing"}, "obj", 4),
        (".", ".", "PUNCT", {}, "punct", 4),
    ])
    assert match_dependencies(
        me_chamo, graph.concepts[me_chamo], None, sentence, None, set(),
        language="pt-br", lexical_features=graph.lexical_features,
    )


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


@pytest.mark.parametrize(("citation", "pos", "lemma", "surface", "upos", "gender", "valid"), [
    ("meu", "determiner", "meu", "minha", "DET", "Fem", True),
    ("meu", "determiner", "meu", "minha", "DET", "Masc", False),
    ("meu", "determiner", "meu", "mea", "DET", "Fem", False),
    ("meu", "determiner", "seu", "sua", "DET", "Fem", False),
    ("esse", "determiner", "esse", "essa", "PRON", "Fem", True),
    ("nenhum", "determiner", "nenhum", "nenhuma", "DET", "Fem", True),
    ("algum", "determiner", "algum", "alguma", "DET", "Masc", False),
    ("algum", "determiner", "algum", "alguns", "DET", "Masc", True),
    ("algum", "determiner", "algum", "alguns", "DET", "Fem", False),
    ("outro", "determiner", "outro", "outra", "PRON", "Fem", True),
    ("todo", "determiner", "todo", "toda", "PRON", "Fem", True),
    ("mesmo", "adjective", "mesmo", "mesma", "DET", "Fem", True),
    ("azul", "adjective", "azul", "azuis", "ADJ", "Fem", True),
    ("azul", "adjective", "azul", "azuls", "ADJ", "Fem", False),
    ("azul", "adjective", "azul", "azuis", "NOUN", "Fem", False),
    ("marrom", "adjective", "marrom", "marrons", "ADJ", "Fem", True),
    ("marrom", "adjective", "marrom", "marroms", "ADJ", "Masc", False),
    ("fácil", "adjective", "fácil", "fáceis", "ADJ", "Fem", True),
    ("útil", "adjective", "útil", "úteis", "ADJ", "Masc", True),
    ("gentil", "adjective", "gentil", "gentis", "ADJ", "Masc", True),
    ("gentil", "adjective", "gentil", "genteis", "ADJ", "Masc", False),
    ("cru", "adjective", "cru", "crua", "ADJ", "Fem", True),
    ("cru", "adjective", "cru", "crua", "ADJ", "Masc", False),
    ("branco", "adjective", "branco", "branca", "ADJ", "Fem", True),
    ("branco", "adjective", "branco", "branca", "NOUN", "Fem", False),
    ("o filho", "noun", "filho", "filha", "NOUN", "Fem", True),
    ("o prato", "noun", "prato", "prata", "NOUN", "Fem", False),
    ("dois", "numeral", "dois", "duas", "NUM", None, True),
    ("dois", "numeral", "dois", "doas", "NUM", None, False),
])
def test_portuguese_agreement_requires_lemma_form_and_part_of_speech(citation, pos, lemma, surface, upos, gender, valid):
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "portuguese-forms", "language": "pt-br",
        "concept_sets": [{"name": "Palavras", "kind": "lexical", "concepts": [
            {"id": "item", "text": citation, "pos": pos, "sense": "teste",
             "features": {"noun_class": "person"} if citation == "o filho" else {}},
        ]}],
    }).compile()
    number = "Plur" if pos in {"adjective", "determiner"} and surface.endswith("s") else "Sing"
    morph = {"Gender": gender, "Number": number} if gender else {"NumType": "Card"}
    analysis = _ud_sentence(surface, [(surface, lemma, upos, morph, "root", 0)])
    result = validate_annotation(inventory, f"[{surface}](concept:item)", analysis=analysis, validation_closure="open")
    if number == "Plur":
        # The spelling check is independent of evidence for a plural grammar rule.
        assert {issue.code for issue in result.issues} == {"unlicensed_plural_realization"}
        assert (not result.unchecked) == valid
    else:
        assert (not result.unchecked and not result.issues) == valid


@pytest.mark.parametrize(("lemma", "surface", "person", "number", "valid"), [
    ("lavar", "lavarem", "3", "Plur", True),
    ("lavar", "lavarmos", "1", "Plur", True),
    ("sair", "saírem", "3", "Plur", True),
    ("sair", "sairmos", "1", "Plur", True),
    ("seguir", "seguirem", "3", "Plur", True),
    ("construir", "construírem", "3", "Plur", True),
    ("pôr", "porem", "3", "Plur", True),
    ("sair", "sairem", "3", "Plur", False),
    ("seguir", "seguírem", "3", "Plur", False),
    ("lavar", "lavarem", "1", "Plur", False),
    ("lavar", "lavarem", "3", "Sing", False),
    ("lavar", "lavassem", "3", "Plur", False),
])
def test_portuguese_personal_infinitive_needs_agreement_and_a_grammar_license(lemma, surface, person, number, valid):
    source = {"course": "formas", "language": "pt-br", "concept_sets": [
        {"name": "Ações", "kind": "lexical", "concepts": [
            {"id": "acao", "text": lemma, "pos": "verb", "sense": "ação"},
        ]},
    ]}
    morph = {"VerbForm": "Inf", "Person": person, "Number": number}
    analysis = _ud_sentence(f"Para {surface}", [
        ("Para", "para", "ADP", {}, "mark", 1),
        (surface, lemma, "VERB", morph, "root", 1),
    ])

    def check():
        inventory = CourseInventoryAuthoringSource.model_validate(source).compile()
        return validate_annotation(inventory, f"Para [{surface}](concept:acao)", analysis=analysis, validation_closure="open")

    bare = check()
    assert (not bare.unchecked) == valid
    if valid:
        assert "unlicensed_verb_realization" in {i.code for i in bare.issues}
        rule = {"id": "finalidade", "p": "para", "v": "<VERB, VerbForm=Inf>", "pattern": "v -[mark]-> p; p < v"}
        source["concept_sets"].append({
            "name": "Finalidade", "kind": "skill", "skill": {"type": "syntax", "name": "Finalidade"}, "concepts": [rule],
        })
        assert "unlicensed_verb_realization" in {i.code for i in check().issues}
        rule["v"] = f"<VERB, VerbForm=Inf, Person={person}, Number=Plur>"
        assert "unlicensed_verb_realization" not in {i.code for i in check().issues}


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
    analysis = _ud_sentence(text, tokens)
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
    raw = _ud_sentence(text, [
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
    raw = _ud_sentence(f"{subject} {pronoun} {verb}", [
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
    raw = _ud_sentence(text, [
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
    raw = _ud_sentence("O filme se passa aqui", [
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


def test_explicit_reading_requires_both_a_selected_span_and_a_matching_dependency():
    inventory = _wrapper_free_inventory()
    concept = next(c for skill in inventory.skills for c in skill.concepts if c.authoring_id == "adjective-before-noun")
    concept.explicit_annotation_required = True
    ref = ProviderGraph(inventory).resolve_ref("adjective-before-noun")
    words = "[new](concept:new) [colleague](concept:colleague)"
    marked = f"[{words}]({ref})"
    analysis = _ud_sentence("new colleague", [
        ("new", "new", "ADJ", {}, "amod", 1),
        ("colleague", "colleague", "NOUN", {}, "root", 1),
    ])

    implicit = validate_annotation(inventory, words, analysis=analysis)
    assert not implicit.dependency_matches
    assert "unmatched_dependency" in {issue.code for issue in implicit.issues}
    selected = validate_annotation(inventory, marked, analysis=analysis)
    assert not selected.issues
    assert [m.concept_ref for m in selected.dependency_matches] == [ref]

    analysis.tokens[0].dependency = "nmod"
    unsupported = validate_annotation(inventory, marked, analysis=analysis)
    assert "dependency_pattern_unresolved" in {issue.code for issue in unsupported.issues}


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


def test_korean_citation_lookup_preserves_whole_words_and_grammar_evidence():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "numeric-track", "language": "ko-kr", "stable_ids": True,
        "concept_sets": [
            {"name": "어휘", "kind": "lexical", "concepts": [
                {"id": "water", "text": "물", "sense": "마시는 물", "pos": "noun"},
                {"id": "drink", "text": "마시다", "sense": "물 등을 삼키다", "pos": "verb"},
                {"id": "give", "text": "주다", "sense": "건네다", "pos": "verb"},
                {"id": "junho", "text": "준호", "sense": "사람 이름", "pos": "proper_noun"},
                {"id": "study", "text": "공부하다", "sense": "배우다", "pos": "verb"},
            ]},
            {"name": "목적어", "kind": "skill", "skill": {"name": "목적어", "type": "function_words"},
             "concepts": [{"id": "object", "text": "을/를", "pattern": "word",
                           "word": "<NOUN, lemma_ends=+을|+를>"}]},
        ],
    }).compile()
    analysis = _ud_sentence("준호가 물을 마시고 공부해요", [
        ("준호가", "준호+가", "NOUN", {}, "nsubj", 2),
        ("물을", "물+을", "NOUN", {}, "obj", 2),
        ("마시고", "마시+고", "VERB", {}, "root", 2),
        ("공부해요", "공부+하+어+요", "VERB", {}, "conj", 2),
    ])
    analysis.tokens[-1].tag = "ncpa+xsv+ef"
    report = analyze_passage(inventory, analysis)
    assert set(report.matched_lexical_refs) == {"concept:junho", "concept:water", "concept:drink", "concept:study"}
    assert [b.text for match in report.matched_skills for b in match.bindings] == ["물을"]
    assert analysis.tokens[1].lemma == "물+을"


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


def test_pattern_alternatives_use_the_current_literals_and_slot_features():
    sentence = _ud_sentence("Moro em casa", [
        ("Moro", "morar", "VERB", {}, "root", 0),
        ("em", "em", "ADP", {}, "case", 2),
        ("casa", "casa", "NOUN", {"Gender": "Fem"}, "obl", 0),
    ])
    branches = ["verb -[obl]-> place; place -[case]-> prep", "place -[cop]-> cop; place -[case]-> prep"]
    roles = {"verb": "moro", "cop": "estou", "prep": "em", "place": "<NOUN, Gender=Fem>"}
    rule = {"pattern": {"any_of": branches}, "roles": roles}

    def matches():
        return match_exported_matcher_definition("concept:location", rule, sentence, language="pt-br")

    assert [m.matched_pattern for m in matches()] == [branches[0]]
    roles["place"] = "<NOUN, Gender=Masc>"
    assert not matches()
    roles.update(place="<NOUN, Gender=Fem>", prep="de")
    assert not matches()
    roles["prep"] = "em"
    assert [m.matched_pattern for m in matches()] == [branches[0]]


def test_negative_dependent_uses_the_selected_lexical_features():
    rule = {
        "roles": {"v": "<VERB, lemma=chegar>"},
        "pattern": "v; ! v -[obl]-> <NOUN, closed_class=weekday|month>",
    }

    def matches(noun, features):
        sentence = _ud_sentence(f"Chega em {noun}", [
            ("Chega", "chegar", "VERB", {}, "root", 0),
            ("em", "em", "ADP", {}, "case", 2),
            (noun, noun, "NOUN", {}, "obl", 0),
        ])
        token = sentence.tokens[2]
        return match_exported_matcher_definition(
            "concept:arrival.place", rule, sentence, language="pt-br",
            occurrences={(token.start, token.end, "concept:destination")},
            lexical_features={"concept:destination": features},
        )

    assert matches("casa", {"noun_class": "facility"})
    assert not matches("setembro", {"closed_class": "month"})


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


@pytest.fixture(scope="module")
def russian_inventory():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries" / "ru")
    return source.compile()


def _russian_matches(inventory, analysis):
    matches = analyze_passage(inventory, analysis).matched_skills
    spans = [(min(b.start for b in m.bindings), max(b.end for b in m.bindings)) for m in matches]
    assert len(spans) == len(set(spans)), [(m.concept_ref, span) for m, span in zip(matches, spans, strict=True)]
    return {m.concept_ref.rsplit(".", 1)[-1] for m in matches}


def test_russian_modifier_agreement_requires_the_bound_nouns_features(russian_inventory):
    def readings(**features):
        common = {"Case": "Dat", "Number": "Sing", "Gender": "Fem"}
        return _russian_matches(russian_inventory, _ud_sentence("к нашей новой оранжерее", [
            ("к", "к", "ADP", {}, "case", 3),
            ("нашей", "наш", "DET", common, "det", 3),
            ("новой", "новый", "ADJ", common, "amod", 3),
            ("оранжерее", "оранжерея", "NOUN", {**common, **features}, "root", 3),
        ]))

    targets = {"poss-dat", "adj-dat-fem"}
    assert targets | {"toward"} <= readings()
    for mismatch in ({"Number": "Plur"}, {"Case": "Loc"}, {"Gender": "Neut"}):
        assert not targets & readings(**mismatch)


def test_russian_motion_keeps_temporal_and_spatial_dependents_separate(russian_inventory):
    analysis = _ud_sentence("Приехали в среду в заповедник", [
        ("Приехали", "приехать", "VERB", {}, "root", 0),
        ("в", "в", "ADP", {}, "case", 2),
        ("среду", "среда", "NOUN", {"Case": "Acc"}, "obl", 0),
        ("в", "в", "ADP", {}, "case", 4),
        ("заповедник", "заповедник", "NOUN", {"Case": "Acc"}, "obl", 0),
    ])
    assert _russian_matches(russian_inventory, analysis) == {"weekday", "motion-arrive"}
    arrivals = [m for m in analyze_passage(russian_inventory, analysis).matched_skills if m.concept_ref.endswith(".motion-arrive")]
    assert [max(b.end for b in match.bindings) for match in arrivals] == [len(analysis.text)]


def test_russian_when_depends_on_the_governing_clause(russian_inventory):
    for text, specs, expected in [
        ("Когда стемнеет?", [
            ("Когда", "когда", "SCONJ", {}, "mark", 1),
            ("стемнеет", "стемнеть", "VERB", {}, "root", 1),
            ("?", "?", "PUNCT", {}, "punct", 1),
        ], set()),
        ("Знаешь, когда стемнеет?", [
            ("Знаешь", "знать", "VERB", {}, "root", 0),
            (",", ",", "PUNCT", {}, "punct", 3),
            ("когда", "когда", "SCONJ", {}, "mark", 3),
            ("стемнеет", "стемнеть", "VERB", {}, "ccomp", 0),
            ("?", "?", "PUNCT", {}, "punct", 0),
        ], {"ask-when"}),
        ("Когда стемнеет, вернёмся", [
            ("Когда", "когда", "SCONJ", {}, "mark", 1),
            ("стемнеет", "стемнеть", "VERB", {}, "advcl", 3),
            (",", ",", "PUNCT", {}, "punct", 1),
            ("вернёмся", "вернуться", "VERB", {}, "root", 3),
        ], {"when"}),
    ]:
        assert _russian_matches(russian_inventory, _ud_sentence(text, specs)) == expected


def test_russian_negative_concord_requires_one_predicate(russian_inventory):
    for head in (2, 4):
        analysis = _ud_sentence("Никто не спит, работает", [
            ("Никто", "никто", "PRON", {"Case": "Nom"}, "nsubj", 2),
            ("не", "не", "PART", {}, "advmod", head),
            ("спит", "спать", "VERB", {}, "root", 2),
            (",", ",", "PUNCT", {}, "punct", 4),
            ("работает", "работать", "VERB", {}, "conj", 2),
        ])
        assert ("negative-person" in _russian_matches(russian_inventory, analysis)) == (head == 2)


def test_russian_locative_specializations_preserve_a_separate_place(russian_inventory):
    analysis = _ud_sentence("В апреле работаем в павильоне", [
        ("В", "в", "ADP", {}, "case", 1),
        ("апреле", "апрель", "NOUN", {"Case": "Loc"}, "obl:tmod", 2),
        ("работаем", "работать", "VERB", {}, "root", 2),
        ("в", "в", "ADP", {}, "case", 4),
        ("павильоне", "павильон", "NOUN", {"Case": "Loc"}, "obl", 2),
    ])
    matches = analyze_passage(russian_inventory, analysis).matched_skills
    assert sorted((m.concept_ref.split(".")[-1], max(b.end for b in m.bindings)) for m in matches) == [
        ("inside", len(analysis.text)),
        ("month", len("В апреле")),
    ]


def test_russian_absence_needs_a_bare_genitive_attached_to_net(russian_inventory):
    for relation, expected in [("nsubj", True), ("parataxis", False)]:
        analysis = _ud_sentence("Нет свободных кабин", [
            ("Нет", "нет", "PART", {}, "root", 0),
            ("свободных", "свободный", "ADJ", {"Case": "Gen", "Number": "Plur"}, "amod", 2),
            ("кабин", "кабина", "NOUN", {"Case": "Gen", "Number": "Plur"}, relation, 0),
        ])
        assert ("absent" in _russian_matches(russian_inventory, analysis)) is expected


def test_russian_unlisted_objects_keep_their_own_case_and_animacy(russian_inventory):
    inventory = russian_inventory
    for obj, lemma, animacy, expected in [
        ("скрипача", "скрипач", "Anim", "animate"),
        ("скрипку", "скрипка", "Inan", "inanimate"),
    ]:
        analysis = _ud_sentence(f"Вижу {obj} в павильоне", [
            ("Вижу", "видеть", "VERB", {}, "root", 0),
            (obj, lemma, "NOUN", {"Case": "Acc", "Animacy": animacy}, "obj", 0),
            ("в", "в", "ADP", {}, "case", 3),
            ("павильоне", "павильон", "NOUN", {"Case": "Loc"}, "obl", 0),
        ])
        matches = analyze_passage(inventory, analysis).matched_skills
        assert sorted(m.concept_ref.rsplit(".", 1)[-1] for m in matches) == sorted([expected, "inside"])
        spans = [(min(b.start for b in m.bindings), max(b.end for b in m.bindings)) for m in matches]
        assert len(set(spans)) == len(spans)


def test_russian_prepositions_filter_only_the_bound_time_or_vehicle(russian_inventory):
    inventory = russian_inventory
    analysis = _ud_sentence("В субботу едем на автобусе в дендрарий на встречу", [
        ("В", "в", "ADP", {}, "case", 1),
        ("субботу", "суббота", "NOUN", {"Case": "Acc"}, "obl", 2),
        ("едем", "ехать", "VERB", {}, "root", 2),
        ("на", "на", "ADP", {}, "case", 4),
        ("автобусе", "автобус", "NOUN", {"Case": "Loc"}, "obl", 2),
        ("в", "в", "ADP", {}, "case", 6),
        ("дендрарий", "дендрарий", "NOUN", {"Case": "Acc"}, "obl", 2),
        ("на", "на", "ADP", {}, "case", 8),
        ("встречу", "встреча", "NOUN", {"Case": "Acc"}, "obl", 2),
    ])
    matches = analyze_passage(inventory, analysis).matched_skills
    assert sorted(
        (m.concept_ref.rsplit(".", 1)[-1], analysis.text[min(b.start for b in m.bindings):max(b.end for b in m.bindings)])
        for m in matches
    ) == [
        ("by-transport", "на автобусе"),
        ("into", "в дендрарий"),
        ("onto", "на встречу"),
        ("weekday", "В субботу"),
    ]


def test_russian_simple_and_compound_comparatives_have_distinct_evidence(russian_inventory):
    inventory = russian_inventory
    simple = _ud_sentence("удобнее", [
        ("удобнее", "удобный", "ADJ", {"Degree": "Cmp"}, "root", 0),
    ])
    result = validate_annotation(inventory, "[удобнее](concept:lex-udobnyj)", analysis=simple)
    assert not result.issues
    assert not result.unchecked_checks
    compound = _ud_sentence("более удобный", [
        ("более", "более", "ADV", {"Degree": "Cmp"}, "advmod", 1),
        ("удобный", "удобный", "ADJ", {"Degree": "Pos"}, "root", 1),
    ])
    for analysis, expected in [(simple, "compare"), (compound, "more")]:
        matches = analyze_passage(inventory, analysis).matched_skills
        assert [m.concept_ref.rsplit(".", 1)[-1] for m in matches] == [expected]


def test_russian_parser_ambiguities_do_not_double_credit_a_finite_verb(russian_inventory):
    inventory = russian_inventory
    # SynTagRus can drop the reflexive suffix in the lemma or retain tense on an imperative.
    for form, lemma, features, expected in [
        ("оплачивается", "оплачивать", {"Tense": "Pres", "Number": "Sing", "Mood": "Ind"}, "reflex-sya"),
        ("встретите", "встретить", {"Tense": "Fut", "Number": "Plur", "Mood": "Imp", "Aspect": "Perf"}, "request"),
        ("встретите", "встретить", {"Tense": "Fut", "Number": "Plur", "Mood": "Ind", "Aspect": "Perf"}, "future-pf"),
    ]:
        analysis = _ud_sentence(form, [
            (form, lemma, "VERB", {"VerbForm": "Fin", **features}, "root", 0),
        ])
        matches = analyze_passage(inventory, analysis).matched_skills
        assert [m.concept_ref.rsplit(".", 1)[-1] for m in matches] == [expected]


def test_russian_dotted_vowel_needs_surface_evidence_when_parser_omits_dots():
    inventory = CourseInventoryAuthoringSource.model_validate({
        "course": "ru-colours", "language": "ru",
        "concept_sets": [{"name": "Цвет", "kind": "lexical", "concepts": [
            {"id": "dark", "text": "тёмный", "pos": "adjective", "sense": "с малым количеством света"},
        ]}],
    }).compile()
    for surface in ("тёмная", "темная"):
        analysis = _ud_sentence(surface, [
            (surface, "темный", "ADJ", {"Gender": "Fem", "Case": "Nom"}, "root", 0),
        ])
        result = validate_annotation(inventory, f"[{surface}](concept:dark)", analysis=analysis)
        assert any(i.code == "lexical_lemma_mismatch" for i in result.issues) == ("ё" not in surface)


def test_russian_syntagrus_grammar_contrasts(russian_inventory):
    pytest.importorskip("stanza")
    # Exercise the individual matcher even when passage analysis prefers a larger construction.
    cases = {
        "conj-1-2": (["Ты улыбаешься."], ["Ты учишься."]),
        "conj-1-3": (["Они улыбаются."], ["Они учатся."]),
        "conj-2-2": (["Ты учишься."], ["Ты улыбаешься."]),
        "conj-2-3": (["Они учатся."], ["Они улыбаются."]),
        "past-masc": (["Я читал.", "Ты читал."], ["Я читала."]),
        "past-fem": (["Я читала.", "Ты читала."], ["Ты читал."]),
        "past-neut": (["Окно открылось."], ["Я читала."]),
        "reflex-self": (["Я одеваюсь.", "Маша одевается."], ["Мы встречаемся."]),
        "reflex-each": (["Мы встречаемся.", "Я встречаюсь с подругой."], ["Дети одеваются."]),
        "reflex-change": (["Дверь открывается.", "Урок начинается.", "Телефон сломался."], ["Маша одевается."]),
        "in-locative": (["Он в лесу."], ["Экзамен в мае."]),
        "on-locative": (["Мы на берегу."], ["Встреча на этой неделе."]),
        "month": (["Экзамен в мае."], ["Он в лесу."]),
        "week": (["Встреча на этой неделе."], ["Он уехал на две недели."]),
        "year": (["Свадьба в следующем году."], ["Экзамен в мае."]),
        "planned-duration": (["Мы приедем на три дня.", "Он уехал на две недели."], ["Встреча на этой неделе."]),
        "elapsed": (
            ["Она читала час.", "Мы гуляли неделю.", "Она читала всю ночь.", "Мы пели целый час.", "Я ел целый час.",
             "Я вспоминал целый час, как его зовут.", "Мы обсуждали целый час.",
             "Я болел целый месяц каникул.", "Мы спорили целый день отпуска."],
            ["Я работал два дня назад.", "Я помню этот день.", "Я люблю летние вечера.", "Я помню целый год своей жизни.",
             "Я вспоминал целый год своей жизни.", "Мы обсуждали целый век русской истории."],
        ),
        "prohibit-one": (["Не открывай!"], ["Открой!", "Не забудь!"]),
        "prohibit-many": (["Не открывайте!"], ["Не упадите!"]),
        "purpose-past": (["Я ушёл, чтобы он отдохнул."], ["Я пришёл, чтобы помочь."]),
        "wish-past": (["Я хочу, чтобы ты остался.", "Важно, чтобы все пришли."],
                      ["Я не думаю, чтобы он это сделал.", "Я боюсь, чтобы он не упал."]),
        "age-one": (["Ему двадцать один год.", "Мне 21 год."], ["Мне 11 лет."]),
        "age-few": (["Ей двадцать два года.", "Мне 22 года."], ["Мне 12 лет.", "Мне 13 лет.", "Ему 14 лет."]),
        "age-many": (["Мне было двадцать лет.", "Мне 11 лет.", "Ему 14 лет."], ["Мне 22 года."]),
        "date": (["Сегодня первое мая."], ["Сегодня первое май."]),
        "date-gen": (["Мы приедем первого мая."], ["Мы приедем первого май."]),
        "object-pl-animate": (["Я вижу учителей.", "Я вижу новых учителей."], ["Я вижу новые учителей."]),
        "object-pl-inanimate": (["Я купил билеты.", "Я вижу новые дома."], ["Я вижу новых дома."]),
        "sg-acc-masc": (["Я вижу нового учителя."], ["Я вижу новый учителя."]),
        "acc-inan-masc": (["Я вижу новый дом."], ["Я вижу нового учителя."]),
        "adj-acc-masc": (["Я вижу нового учителя."], ["Я вижу новый учителя."]),
        "down-from": (["Я снял книгу с полки."], ["У меня болит горло с утра."]),
        "along": (["Мы шли по набережной."], ["Я говорю по телефону.", "Я отправил письмо по электронной почте.",
                                              "Мы гуляем по средам.", "Он работает по договору."]),
        "out-of": (
            ["Я вышел из метро.", "Я из города.", "Мы из деревни.", "Он из деревни.", "Она из города.",
             "Она из соседнего посёлка.", "Он из Сибири.",
             "Он из соседнего микрорайона.", "Она из соседней долины."],
            ["Он сделал стол из дерева.", "Один из нас.", "Сумка? Она из кожи.", "Стол? Он из дерева.",
             "Ваза? Она из хрусталя.", "Он из шоколада.", "Он из хлопка.",
             "Мы не из железа.", "Ты из железа?"],
        ),
        "away-from": (["Мы отошли от окна."], ["Это зависит от погоды."]),
        "under-to": (["Кот забежал под диван."], ["Мы танцевали под музыку."]),
        "behind-to": (["Я положил ключи за шкаф.", "Она поставила сумку за дверь.", "Он сел за стол.",
                       "Убери коробку за шкаф."], ["Я заплатил за билет."]),
        "while": (["Пока я готовил, она читала."], ["Я ждал, пока не пришёл автобус."]),
        "motion-enter": (["Входите!", "Он вошёл во двор."], ["Интернет входит в стоимость."]),
        "walking": (
            ["Я иду домой.", "Мы идём в школу.", "Вся семья идёт пешком в парк.", "Группа туристов идёт пешком.",
             "Группа туристов идёт по лесной тропе.", "Вся семья идёт по тротуару."],
            ["Куда идёт этот трамвай?", "Идёт дождь.", "Поезд идёт по расписанию.",
             "Колонна машин идёт по трассе.", "Компания идёт на уступки.",
             "Вода идёт по лестнице.", "Колонна машин идёт по аллее."],
        ),
        "motion-exit": (
            ["Мы вышли изо двора.", "Автобус выехал.", "Поезд уже выехал.", "Машина выехала за ворота."],
            ["Он вошёл во двор.", "Она вышла замуж.", "Газета вышла в пятницу."],
        ),
        "motion-arrive": (["Он уже приехал.", "Я приехал во Францию."], ["Мы уехали со станции."]),
        "motion-depart": (["Мы уехали со станции.", "Они уехали ото всех."], ["Он уже приехал."]),
        "motion-approach": (["Она подошла ко мне."], ["Она дошла до окна."]),
        "motion-reach": (["Мы доехали."], ["Она подошла ко мне."]),
        "motion-set-off": (["Он поехал ко мне.", "Он пошёл домой."], ["Она перешла улицу."]),
        "motion-cross": (["Она перешла улицу."], ["Мы перенесли встречу."]),
        "let-us": (["Давайте вместе работать."], ["Давайте мы начнём."]),
        "let-future": (["Давайте мы начнём."], ["Давайте вместе работать."]),
        "own": (["Он любит свою жену."], ["Он любит его жену."]),
        "other-owner": (["Он любит его жену."], ["Он любит свою жену."]),
        "gen-pl-zero": (["Я знаю много слов."], ["В корзине много помидоров."]),
        "gen-pl-ov": (["В корзине много помидоров."], ["Я знаю много слов."]),
        "passive-result": (["Книга написана.", "Магазин закрыт."], ["Дом строится."]),
        "passive-process": (["Дом строится."], ["Магазин закрыт."]),
        "plural-dat": (["Я пишу друзьям."], ["Я пишу другу."]),
        "plural-ins": (["Мы гуляем с друзьями."], ["Мы говорим о друзьях."]),
        "plural-loc": (["Мы говорим о друзьях."], ["Мы гуляем с друзьями."]),
        "quantity-few": (["У нас мало денег."], ["Здесь мало воды."]),
        "quantity-some": (["Я купил несколько книг."], ["Я купил пять билетов."]),
        "absent-now": (["У меня нет денег."], ["Нет, я дома."]),
        "absent-past": (["Вчера не было света."], ["Завтра не будет занятий."]),
        "absent-future": (["Завтра не будет занятий."], ["Вчера не было света."]),
        "contrast": (["Я врач, а он учитель."], ["Я устал, но продолжаю работать."]),
        "addition": (["Я открыл дверь и вошёл."], ["Я купил хлеб и молоко."]),
        "space-where": (["Где ты живёшь?"], ["Куда ты идёшь?"]),
        "space-to": (["Куда ты идёшь?"], ["Откуда ты приехал?"]),
        "space-from": (["Откуда ты приехал?"], ["Где ты живёшь?"]),
        "indef-specific": (["Я кого-то вижу."], ["Ты кого-нибудь знаешь?"]),
        "indef-any": (["Ты кого-нибудь знаешь?"], ["Я кого-то вижу."]),
        "position-stand": (["Чашка стоит на столе."], ["В магазине чашка стоит сто рублей.",
            "Чашка стоит в магазине сто рублей.", "Сколько стоит в магазине эта чашка?"]),
        "position-lay": (["Я кладу ключи в карман."], ["Книга лежит на столе."]),
        "position-sit-down": (["Она села на стул."], ["Она сидит на стуле."]),
        "unspecified-action": (["Здесь продают хлеб."], ["Они продают хлеб.", "Они выращивают и продают хлеб."]),
        "unspecified-report": (["Говорят, что завтра будет дождь."], ["Они говорят, что завтра будет дождь.",
            "Они приходят и говорят, что устали."]),
        "impersonal-seems": (["Мне кажется, что он прав."], ["Я думаю, что он прав."]),
        "whole-plural": (["Все дети здесь."], ["Всё лето шёл дождь."]),
        "emphatic-fem": (["Я сама всё сделала."], ["Я сам всё сделаю."]),
    }
    rules = {c.key: (f"concept:{s.key}.{c.key}", c) for s in russian_inventory.skills for c in s.concepts}
    texts = list(dict.fromkeys(text for pair in cases.values() for group in pair for text in group))
    analyses = {a.text: a for a in stanza_analyses(texts, language="ru")}
    for key, (hits, misses) in cases.items():
        ref, rule = rules[key]
        for text in hits + misses:
            matches = match_dependencies(ref, rule, None, analyses[text], None, set(), language="ru")
            assert bool(matches) == (text in hits), (key, text)
            if matches and key in {"purpose-past", "wish-past"}:
                practiced = {b.text for b in matches[0].bindings if b.role in rule.practice}
                assert "чтобы" in practiced
                assert any(t.text in practiced and t.morphology.get("Tense") == "Past" for t in analyses[text].tokens)
    for analysis in analyses.values():
        _russian_matches(russian_inventory, analysis)


def test_russian_age_inflection_depends_on_last_two_digits(russian_inventory):
    # Hold the dependency tree fixed and vary the inflection independently of the numeral.
    for value, expected in [(101, "age-one"), (102, "age-few"), (104, "age-few"), (105, "age-many"),
                            (111, "age-many"), (112, "age-many"), (113, "age-many"), (114, "age-many")]:
        for form, case, number, key in [("год", "Nom", "Sing", "age-one"), ("года", "Gen", "Sing", "age-few"),
                                        ("лет", "Gen", "Plur", "age-many")]:
            analysis = _ud_sentence(f"Ему {value} {form}", [
                ("Ему", "он", "PRON", {"Case": "Dat"}, "iobj", 2),
                (str(value), str(value), "NUM", {}, "nummod", 2),
                (form, "год", "NOUN", {"Case": case, "Number": number}, "root", 2),
            ])
            assert (key in _russian_matches(russian_inventory, analysis)) == (key == expected)


def test_russian_joint_proposal_needs_dependency_link(russian_inventory):
    for relation in ("xcomp", "parataxis"):
        analysis = _ud_sentence("Давайте вместе работать", [
            ("Давайте", "давать", "VERB", {"Mood": "Imp"}, "root", 0),
            ("вместе", "вместе", "ADV", {}, "advmod", 2),
            ("работать", "работать", "VERB", {"VerbForm": "Inf", "Aspect": "Imp"}, relation, 0),
        ])
        assert ("let-us" in _russian_matches(russian_inventory, analysis)) == (relation == "xcomp")


def test_specialization_preserves_other_senses_and_separate_occurrences():
    def inventory(parents):
        return CourseInventoryAuthoringSource.model_validate({
            "course": "case", "language": "ru", "stable_ids": True,
            "concept_sets": [{
                "name": "Endings", "kind": "skill", "skill": {"name": "Endings", "type": "morphology"},
                "concepts": [{
                    "id": key, "sense": key, "pattern": "n", "n": role, "practice": ["n"], "specializes": targets,
                } for key, role, targets in (
                    ("plural", "<NOUN, Number=Plur>", []),
                    ("subject", "<NOUN, Case=Nom>", []),
                    ("plural-nom", "<NOUN, Number=Plur, Case=Nom>", parents),
                )],
            }],
        }).compile()

    analysis = _ud_sentence("Дети ждут друзей", [
        ("Дети", "ребёнок", "NOUN", {"Case": "Nom", "Number": "Plur"}, "nsubj", 1),
        ("ждут", "ждать", "VERB", {}, "root", 1),
        ("друзей", "друг", "NOUN", {"Case": "Acc", "Number": "Plur"}, "obj", 1),
    ])
    matches = analyze_passage(inventory(["plural"]), analysis).matched_skills
    assert sorted((m.concept_ref.split(".")[-1], m.bindings[0].text) for m in matches) == [
        ("plural", "друзей"), ("plural-nom", "Дети"), ("subject", "Дети"),
    ]
    with pytest.raises(ValueError, match="unknown skill concept"):
        inventory(["unknown"])
    with pytest.raises(ValueError, match="Cyclic"):
        inventory(["plural-nom"])
