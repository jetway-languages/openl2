"""Italian agreement and mood must describe the form the learner actually uses."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@pytest.fixture(scope="module")
def italian_forms():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/it")
    families = ("presente-", "it2-cmd", "it2-refl", "it2-pp", "congiuntivo-")
    forms = {
        "che",
        "it2-recip",
        "it2-vieni",
        "it2-scelgo",
        "sono-singolare",
        "sei-persona",
        "periodo-ipotetico-possibilita",
    }
    return {
        key: concept
        for group in source.compile().skills
        for concept in group.concepts
        if (key := concept.authoring_id) and (key in forms or key.startswith(families))
    }


def _matches(rules, form, lemma, morphology, *, pos="VERB", dependent=None):
    """Use the same UD head and dependents as the course analyses."""
    prefix = f"{dependent.text} " if dependent else ""
    text = prefix + form
    start = len(prefix)
    head = AnalysisToken(
        text=form,
        lemma=lemma,
        pos=pos,
        start=start,
        end=len(text),
        dependency="root",
        head_start=start,
        morphology=morphology,
    )
    facts = LinguisticAnalysis(text=text, tokens=[dependent, head] if dependent else [head])
    return {ref for ref, rule in rules.items() if match_dependencies(ref, rule, None, facts, None, set(), language="it")}


@pytest.mark.parametrize(
    "form,lemma,person,number,mood,expected",
    [
        ("parlo", "parlare", "1", "Sing", "Ind", "presente-are-io"),
        ("prendo", "prendere", "1", "Sing", "Ind", "presente-are-io"),
        ("dormi", "dormire", "2", "Sing", "Ind", "presente-are-tu"),
        ("cerchi", "cercare", "2", "Sing", "Ind", "presente-are-tu"),
        ("lavora", "lavorare", "3", "Sing", "Ind", "presente-are-terza"),
        ("mangiamo", "mangiare", "1", "Plur", "Ind", "presente-are-noi"),
        ("paghiamo", "pagare", "1", "Plur", "Ind", "presente-are-noi"),
        ("lavorate", "lavorare", "2", "Plur", "Ind", "presente-are-voi"),
        ("arrivano", "arrivare", "3", "Plur", "Ind", "presente-are-loro"),
        ("parte", "partire", "3", "Sing", "Ind", "presente-ere-ire-terza"),
        ("leggete", "leggere", "2", "Plur", "Ind", "presente-ere-voi"),
        ("partite", "partire", "2", "Plur", "Ind", "presente-ire-voi"),
        ("dormono", "dormire", "3", "Plur", "Ind", "presente-ere-ire-loro"),
        ("scelgo", "scegliere", "1", "Sing", "Ind", "it2-scelgo"),
        ("finisco", "finire", "1", "Sing", "Ind", None),
        ("Lavora", "lavorare", "2", "Sing", "Imp", "it2-cmdtu"),
        ("Apri", "aprire", "2", "Sing", "Imp", "it2-cmdtu"),
        ("Prendiamo", "prendere", "1", "Plur", "Imp", "it2-cmdnoi"),
        ("Lavorate", "lavorare", "2", "Plur", "Imp", "it2-cmdvoi"),
        ("Vieni", "venire", "2", "Sing", "Imp", "it2-vieni"),
        ("Vieni", "venire", "2", "Sing", "Ind", None),
        ("finisca", "finire", "3", "Sing", "Sub", None),
        ("parta", "partire", "3", "Sing", "Sub", None),
        ("tornerei", "tornare", "1", "Sing", "Cnd", None),
    ],
)
def test_regular_present_and_commands(italian_forms, form, lemma, person, number, mood, expected):
    features = {"VerbForm": "Fin", "Person": person, "Number": number, "Tense": "Pres", "Mood": mood}
    assert _matches(italian_forms, form, lemma, features) == ({expected} if expected else set())


@pytest.mark.parametrize(
    "form,person,mood,tense,expected",
    [
        ("Sono", "1", "Ind", "Pres", {"sono-singolare"}),
        ("sono", "3", "Ind", "Pres", set()),
        ("Sei", "2", "Ind", "Pres", {"sei-persona"}),
        ("ero", "1", "Ind", "Imp", set()),
        ("sarò", "1", "Ind", "Fut", set()),
        ("sarei", "1", "Cnd", "Pres", set()),
        ("fossi", "1", "Sub", "Imp", set()),
    ],
)
def test_essere_present_requires_present_form(italian_forms, form, person, mood, tense, expected):
    features = {
        "VerbForm": "Fin",
        "Mood": mood,
        "Tense": tense,
        "Number": "Plur" if person == "3" else "Sing",
        "Person": person,
    }
    assert _matches(italian_forms, form, "essere", features, pos="AUX") == expected


def test_six_is_not_an_essere_form(italian_forms):
    assert not _matches(italian_forms, "sei", "sei", {"NumType": "Card"}, pos="NUM")


@pytest.mark.parametrize(
    "auxiliary,lemma,form,verb,gender,number,expected",
    [
        ("è", "essere", "arrivato", "arrivare", "Masc", "Sing", {"it2-ppms"}),
        ("è", "essere", "tornata", "tornare", "Fem", "Sing", {"it2-ppfs"}),
        ("sono", "essere", "tornati", "tornare", "Masc", "Plur", {"it2-ppmp"}),
        ("sono", "essere", "arrivate", "arrivare", "Fem", "Plur", {"it2-ppfp"}),
        ("ho", "avere", "chiamato", "chiamare", "Masc", "Sing", set()),
        ("ha", "avere", "chiamata", "chiamare", "Fem", "Sing", set()),
        ("è", "essere", "nato", "nascere", "Masc", "Sing", set()),
    ],
)
def test_regular_subject_agreement_with_essere(italian_forms, auxiliary, lemma, form, verb, gender, number, expected):
    aux = AnalysisToken(
        text=auxiliary,
        lemma=lemma,
        pos="AUX",
        start=0,
        end=len(auxiliary),
        dependency="aux",
        head_start=len(auxiliary) + 1,
        morphology={"VerbForm": "Fin"},
    )
    features = {"VerbForm": "Part", "Tense": "Past", "Gender": gender, "Number": number}
    assert _matches(italian_forms, form, verb, features, dependent=aux) == expected


@pytest.mark.parametrize(
    "pronoun,person,form,lemma,verb_person,expected",
    [
        ("Ci", "1", "vediamo", "vedere", "1", {"presente-are-noi", "it2-recip"}),
        ("Vi", "2", "vedete", "vedere", "2", {"presente-ere-voi", "it2-recip"}),
        ("Si", "3", "vedono", "vedere", "3", {"presente-ere-ire-loro", "it2-recip"}),
        ("Ci", "1", "vedono", "vedere", "3", {"presente-ere-ire-loro"}),
        ("Ci", None, "sono", "essere", "3", set()),
        ("Ci", "1", "alziamo", "alzare", "1", {"presente-are-noi", "it2-refl4"}),
        ("Vi", "2", "preparate", "preparare", "2", {"presente-are-voi", "it2-refl5"}),
        ("Si", "3", "alzano", "alzare", "3", {"presente-are-loro", "it2-refl6"}),
    ],
)
def test_reciprocal_requires_matching_people(italian_forms, pronoun, person, form, lemma, verb_person, expected):
    clitic = AnalysisToken(
        text=pronoun,
        lemma=pronoun.lower(),
        pos="PRON",
        start=0,
        end=len(pronoun),
        dependency="obj" if pronoun == "Vi" or (person == "1" and verb_person == "3") else "expl",
        head_start=len(pronoun) + 1,
        morphology={"Person": person} if person else {},
    )
    features = {"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres", "Number": "Plur", "Person": verb_person}
    assert _matches(italian_forms, form, lemma, features, dependent=clitic) == expected


@pytest.mark.parametrize(
    "rule,words,head,sub,marker,role",
    [
        ("congiuntivo-opinione", "Credo che arrivi", 0, 2, 1, 2),
        ("congiuntivo-necessita", "Bisogna che finisca", 0, 2, 1, 2),
        ("congiuntivo-concessione", "Benché piova partiamo", 2, 1, 0, 1),
        ("congiuntivo-prima-che", "Prima che parta telefono", 3, 2, 0, 2),
        ("periodo-ipotetico-possibilita", "Se partissi tornerei", 2, 1, 0, 2),
        ("periodo-ipotetico-possibilita", "Se partissi tornerei", 2, 1, 0, 1),
    ],
)
def test_clause_requires_the_finite_form_it_teaches(italian_forms, rule, words, head, sub, marker, role):
    lemmas = {
        "Credo": "credere",
        "Bisogna": "bisognare",
        "arrivi": "arrivare",
        "finisca": "finire",
        "piova": "piovere",
        "partiamo": "partire",
        "parta": "partire",
        "telefono": "telefonare",
        "partissi": "partire",
        "tornerei": "tornare",
    }
    tokens = []
    parts = words.split()
    offsets = [words.index(word) for word in parts]
    for i, word in enumerate(parts):
        morph = {}
        if i in (head, sub):
            pos = "VERB"
            dependency = "root" if i == head else "ccomp" if head == 0 else "advcl"
            parent = head
            mood = "Sub" if i == sub else "Cnd" if word == "tornerei" else "Ind"
            morph = {"VerbForm": "Fin", "Tense": "Imp" if word == "partissi" else "Pres", "Mood": mood}
        elif i == marker:
            pos, dependency, parent = "ADV" if word == "Prima" else "SCONJ", "mark", sub
        else:
            pos, dependency, parent = "SCONJ", "fixed", marker
        tokens.append(
            AnalysisToken(
                text=word,
                lemma=lemmas.get(word, word.lower()),
                pos=pos,
                start=offsets[i],
                end=offsets[i] + len(word),
                dependency=dependency,
                head_start=offsets[parent],
                morphology=morph,
            )
        )

    def matches(**changes):
        variant = tokens.copy()
        variant[role] = tokens[role].model_copy(update={"morphology": tokens[role].morphology | changes})
        facts = LinguisticAnalysis(text=words, tokens=variant)
        return match_dependencies(rule, italian_forms[rule], None, facts, None, set(), language="it")

    assert matches()
    assert not matches(VerbForm="Inf")
    assert not matches(Mood="Ind")


@pytest.mark.parametrize(
    "pos,pronoun_type,expected",
    [
        ("DET", "Int", {"che"}),
        ("PRON", "Int", {"che"}),
        ("PRON", "Rel", set()),
        ("SCONJ", None, set()),
    ],
)
def test_question_word_does_not_cover_relative_che(italian_forms, pos, pronoun_type, expected):
    features = {"PronType": pronoun_type} if pronoun_type else {}
    assert _matches(italian_forms, "Che", "che", features, pos=pos) == expected
