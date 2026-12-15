"""Check the distinction between common Mexican Spanish beginner constructions."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@pytest.fixture(scope="module")
def matches():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/es-mx")
    rules = {r.authoring_id: r for group in source.compile().skills for r in group.concepts}

    def check(skill, *words):
        text = " ".join(word[0] for word in words)
        offsets = []
        start = 0
        for word, *_ in words:
            offsets.append(start)
            start += len(word) + 1
        tokens = [
            AnalysisToken(
                text=word, lemma=lemma, pos=pos, start=offset, end=offset + len(word),
                dependency=relation, head_start=offsets[parent], morphology=morph,
            )
            for offset, (word, lemma, pos, relation, parent, morph) in zip(offsets, words, strict=True)
        ]
        analysis = LinguisticAnalysis(text=text, tokens=tokens, provenance="test")
        return bool(match_dependencies(skill, rules[skill], None, analysis, None, set(), language="es-mx"))

    return check


@pytest.mark.parametrize("word,lemma,person", [
    ("tengo", "tener", "1"), ("tienes", "tener", "2"), ("tiene", "tener", "3"), ("cuesta", "costar", "3"),
])
def test_singular_present_requires_the_right_verb_person_and_tense(matches, word, lemma, person):
    morph = {"Mood": "Ind", "Tense": "Pres", "Person": person, "Number": "Sing", "VerbForm": "Fin"}
    form = (word, lemma, "VERB", "root", 0)
    assert matches(word + "-presente", (*form, morph))
    assert not matches(word + "-presente", (*form, morph | {"Tense": "Past"}))
    assert not matches(word + "-presente", (*form, morph | {"Person": "2" if person == "1" else "1"}))
    assert not matches(word + "-presente", ("vive", "vivir", *form[2:], morph))


def test_prices_and_ownership_are_different_answers(matches):
    amount = [("diez", "diez", "NUM", "nummod", 2, {}), ("pesos", "peso", "NOUN", "obj", 0, {})]
    costs = ("cuesta", "costar", "VERB", "root", 0, {})
    have = ("tengo", "tener", "VERB", "root", 0, {})
    assert matches("cuesta-importe", costs, *amount)
    assert not matches("cuesta-importe", have, *amount)
    assert matches("accion-objeto-directo", have, *amount)
    assert not matches("cuesta-importe", costs, amount[0], ("minutos", "minuto", "NOUN", "obl", 0, {}))


def test_noun_predicates_allow_omitted_subjects_but_keep_the_copula(matches):
    noun = {"Number": "Sing"}
    assert matches("ser-identificacion", ("Es", "ser", "AUX", "cop", 2, {}),
                   ("mi", "mi", "DET", "det", 2, {}), ("hermana", "hermano", "NOUN", "root", 2, noun))
    ana = ("Ana", "Ana", "PROPN", "nsubj", 2, noun)
    copula = ("es", "ser", "AUX", "cop", 2, {})
    assert matches("ser-identificacion", ana, copula, ("maestra", "maestro", "NOUN", "root", 2, noun))
    assert not matches("ser-identificacion", ana, copula, ("alta", "alto", "ADJ", "root", 2, noun))
    assert not matches("ser-identificacion", ana, ("está", "estar", "AUX", "cop", 2, {}),
                       ("aquí", "aquí", "ADV", "root", 2, {}))


def test_calendar_and_location_markers(matches):
    march = ("marzo", "marzo", "NOUN", "root", 1, {})
    marker = ("en", "en", "ADP", "case", 1, {})
    assert matches("en-mes", marker, march)
    assert not matches("en-mes", marker, ("casa", "casa", "NOUN", "root", 1, {}))
    day = [("el", "el", "DET", "det", 1, {}), ("tres", "tres", "NUM", "root", 1, {}),
           ("de", "de", "ADP", "case", 3, {})]
    assert matches("dia-de-mes", *day, ("mayo", "mayo", "NOUN", "nmod", 1, {}))
    assert not matches("dia-de-mes", *day, ("orilla", "orilla", "NOUN", "nmod", 1, {}))
    work = ("trabajas", "trabajar", "VERB", "root", 0, {"VerbForm": "Fin"})
    week = ("semana", "semana", "NOUN", "obl", 0, {})
    assert matches("accion-periodo", work, ("esta", "este", "DET", "det", 2, {}), week)
    assert not matches("accion-periodo", work, ("durante", "durante", "ADP", "case", 2, {}), week)


def test_cerca_de_needs_a_landmark_and_a_link(matches):
    nearby = ("cerca", "cerca", "ADV", "case", 3, {})
    stop = [("la", "el", "DET", "det", 3, {}), ("parada", "parada", "NOUN", "root", 3, {})]
    assert matches("cerca-de-lugar", nearby, ("de", "de", "ADP", "fixed", 0, {}), *stop)
    assert not matches("cerca-de-lugar", nearby, ("en", "en", "ADP", "fixed", 0, {}), *stop)


@pytest.mark.parametrize("noun,gender,adjective", [
    ("café", "Masc", "dulce"), ("salsa", "Fem", "picante"), ("cuarto", "Masc", "doble"),
    ("mesa", "Fem", "libre"), ("trabajo", "Masc", "temporal"), ("dinero", "Masc", "suficiente"),
    ("habitación", "Fem", "disponible"), ("tiempo", "Masc", "restante"),
])
def test_gender_invariant_adjectives_still_require_number(matches, noun, gender, adjective):
    head = (noun, noun, "NOUN", "root", 0, {"Gender": gender, "Number": "Sing"})
    skill = "acuerdo-adj-" + gender.lower() + "-sing"
    modifier = (adjective, adjective, "ADJ", "amod", 0)
    assert matches(skill, head, (*modifier, {"Number": "Sing"}))
    assert not matches(skill, head, (*modifier, {"Number": "Plur"}))
    assert not matches(skill, head, ("nuevo", "nuevo", "ADJ", "amod", 0, {"Number": "Sing"}))
