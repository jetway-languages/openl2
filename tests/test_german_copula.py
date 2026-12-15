"""Distinguish German constructions that share function words in actual practice."""

from functools import cache
from pathlib import Path

import pytest

from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@cache
def _inventory():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/de")
    return source.compile()


@cache
def _rules():
    return {item.authoring_id: item for skill in _inventory().skills for item in skill.concepts}


def _analysis(words):
    text = " ".join(word[0] for word in words)
    starts = []
    offset = 0
    for word, *_ in words:
        starts.append(offset)
        offset += len(word) + 1
    return LinguisticAnalysis(text=text, tokens=[
        AnalysisToken(
            text=word, start=start, end=start + len(word), pos=pos, dependency=dep,
            head_start=starts[head], lemma=lemma, morphology=features,
        )
        for start, (word, pos, dep, head, lemma, features) in zip(starts, words, strict=True)
    ])


def _matches(candidates, *words):
    analysis = _analysis(words)
    return {
        name for name in candidates
        if match_dependencies(name, _rules()[name], None, analysis, None, set(), language="de")
    }


@pytest.mark.parametrize(("subject", "predicate", "pos", "expected"), [
    ("Vorname", "Anna", "PROPN", {"ist"}),
    ("Vorwahl", "null", "NUM", {"ist-2"}),
    ("Morgen", "Mittwoch", "NOUN", {"relativer-tag-ist-wochentag"}),
    ("Karte", "Problem", "NOUN", set()),
])
def test_field_labels_and_weekdays(subject, predicate, pos, expected):
    assert _matches(
        ("ist", "ist-2", "relativer-tag-ist-wochentag"),
        (subject, "NOUN", "nsubj", 2, subject, {}),
        ("ist", "AUX", "cop", 2, "sein", {}),
        (predicate, pos, "root", 2, predicate, {}),
    ) == expected


def test_weekday_date_and_location():
    roles = ("am", "de2-date-am", "de2-an-location", "am-ort")
    for place, expected in (("Bahnhof", "am-ort"), ("Montag", "am")):
        assert _matches(
            roles, ("am", "ADP", "case", 1, "an", {}), (place, "NOUN", "root", 1, place, {"Gender": "Masc", "Case": "Dat"}),
        ) == {expected}
    assert _matches(
        roles, ("an", "ADP", "case", 2, "an", {}), ("der", "DET", "det", 2, "der", {}),
        ("Ecke", "NOUN", "root", 2, "Ecke", {"Gender": "Fem", "Case": "Dat"}),
    ) == {"de2-an-location"}
    assert _matches(
        roles, ("am", "ADP", "case", 2, "an", {}),
        ("ersten", "ADJ", "amod", 2, "erst", {}), ("Mai", "NOUN", "root", 2, "Mai", {}),
    ) == {"de2-date-am"}


@pytest.mark.parametrize(("surface", "lemma", "features", "expected"), [
    ("windig", "windig", {}, {"de2-weather-adjective"}),
    ("wichtig", "wichtig", {}, set()),
    ("geschlossen", "schließen", {"VerbForm": "Part"}, {"de2-result-state"}),
    ("schneller", "schnell", {"Degree": "Cmp"}, {"de2-comparative-er"}),
    ("größer", "groß", {"Degree": "Cmp"}, set()),
    ("besser", "gut", {"Degree": "Cmp"}, set()),
])
def test_predicate_readings(surface, lemma, features, expected):
    assert _matches(
        ("de2-weather-adjective", "de2-result-state", "de2-comparative-er"),
        ("Es", "PRON", "nsubj", 2, "es", {}),
        ("ist", "AUX", "cop", 2, "sein", {}),
        (surface, "ADJ", "root", 2, lemma, features),
    ) == expected


def test_perfect_statement_has_subject_before_auxiliary_and_does_not_imply_result_state():
    roles = ("perfekt-haben-einfache-verbklammer", "de2-result-state")
    subject = ("wir", "PRON", "nsubj", 3, "wir", {})
    auxiliary = ("sind", "AUX", "aux", 3, "sein", {"VerbForm": "Fin", "Tense": "Pres", "Mood": "Ind"})
    tail = (("gestern", "ADV", "advmod", 3, "gestern", {}),
            ("gefahren", "VERB", "root", 3, "fahren", {"VerbForm": "Part"}))
    assert _matches(roles, subject, auxiliary, *tail) == {"perfekt-haben-einfache-verbklammer"}
    assert not _matches(roles, auxiliary, subject, *tail)


def test_possessive_noun_checks_number_gender_and_case():
    male = "mein-maskulines-nomen-im-nominativ"
    neuter = "mein-neutrum-nominativ"
    for noun, gender, case in (("Vater", "Masc", "Nom"), ("Auge", "Neut", "Nom"), ("Buch", "Neut", "Acc")):
        assert _matches(
            (male, neuter), ("Mein", "DET", "det:poss", 1, "mein", {}),
            (noun, "NOUN", "root", 1, noun, {"Number": "Sing", "Gender": gender, "Case": case}),
        ) == {"Vater": {male}, "Auge": {neuter}, "Buch": set()}[noun]


def test_where_a_building_is_does_not_exercise_names_numbers_or_weekdays():
    assert _matches(
        ("ist", "ist-2", "ist-zuordnung", "relativer-tag-ist-wochentag", "subjekt-ist-adjektiv"),
        ("Der", "DET", "det", 1, "der", {}),
        ("Bahnhof", "NOUN", "nsubj", 3, "Bahnhof", {"Number": "Sing"}),
        ("ist", "AUX", "cop", 3, "sein", {}),
        ("links", "ADV", "root", 3, "links", {}),
    ) == {"ist-zuordnung"}


def test_verb_before_subject_is_a_component_of_two_larger_patterns():
    inverted = "verb-subjekt"
    direct = "w-frage-konstituentenfolge"
    fronted = "de2-v2-time-place"
    roles = inverted, direct, fronted
    verb = ("beginnen", "VERB", "root", 1, "beginnen", {"VerbForm": "Fin"})
    subject = ("wir", "PRON", "nsubj", 1, "wir", {})
    assert _matches(roles, ("Wann", "ADV", "advmod", 1, "wann", {}), verb, subject) == {inverted, direct}
    assert _matches(roles, ("Morgen", "ADV", "advmod", 1, "morgen", {}), verb, subject) == {inverted, fronted}
    assert not _matches(
        roles, ("wann", "ADV", "advmod", 2, "wann", {}),
        ("wir", "PRON", "nsubj", 2, "wir", {}),
        ("beginnen", "VERB", "root", 2, "beginnen", {"VerbForm": "Fin"}),
    )


def test_same_possessive_ending_does_not_make_the_object_a_subject():
    nominative = "meine-feminines-nomen-nominativ"
    accusative = "de2-poss-acc-fem"
    roles = nominative, accusative
    assert _matches(
        roles, ("Meine", "DET", "det:poss", 1, "mein", {}),
        ("Tasche", "NOUN", "nsubj", 3, "Tasche", {"Number": "Sing", "Gender": "Fem", "Case": "Nom"}),
        ("ist", "AUX", "cop", 3, "sein", {}), ("rot", "ADJ", "root", 3, "rot", {}),
    ) == {nominative}
    assert _matches(
        roles, ("Ich", "PRON", "nsubj", 1, "ich", {}), ("suche", "VERB", "root", 1, "suchen", {}),
        ("meine", "DET", "det:poss", 3, "mein", {}),
        ("Tasche", "NOUN", "obj", 1, "Tasche", {"Number": "Sing", "Gender": "Fem", "Case": "Acc"}),
    ) == {accusative}


def test_waiting_for_a_bus_and_replying_to_a_question_are_not_spatial_goals():
    refs = {
        item.authoring_id: f"concept:{skill.key}.{item.key}"
        for skill in _inventory().skills for item in skill.concepts
    }
    prepared = {refs[key] for key in ("de2-auf-ziel", "de2-warten-auf", "de2-antworten-auf")}
    for verb, lemma, article, noun, rule in (
        ("warte", "warten", "den", "Bus", "de2-warten-auf"),
        ("antworte", "antworten", "die", "Frage", "de2-antworten-auf"),
    ):
        analysis = _analysis([
            ("Ich", "PRON", "nsubj", 1, "ich", {}),
            (verb, "VERB", "root", 1, lemma, {"VerbForm": "Fin"}),
            ("auf", "ADP", "case", 4, "auf", {}),
            (article, "DET", "det", 4, "der", {"Case": "Acc"}),
            (noun, "NOUN", "obl", 1, noun, {"Case": "Acc"}),
        ])
        result = validate_annotation(
            _inventory(), analysis.text, analysis=analysis, prepared=prepared, previously_taught=prepared,
        )
        assert prepared.intersection(match.concept_ref for match in result.dependency_matches) == {refs[rule]}
