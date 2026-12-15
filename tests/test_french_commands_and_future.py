"""Distinguish French commands, coordinated indicatives and regular future stems."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@pytest.fixture(scope="module")
def french_verbs():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    verbs = {
        concept.authoring_id: concept
        for group in source.compile().skills
        for concept in group.concepts
        if concept.authoring_id and concept.authoring_id.startswith(("fr-imperatif-er-", "fr-futur-regulier-"))
    }
    assert len(verbs) == 10
    return verbs


def _hits(verbs, facts):
    return {
        key
        for key, rule in verbs.items()
        if match_dependencies(key, rule, None, facts, None, set(), language="fr")
    }


@pytest.mark.parametrize(
    "form,lemma,person,number,mood,attached,expected",
    [
        ("Tourne", "tourner", "2", "Sing", "Imp", False, "tu"),
        ("Continue", "continuer", "2", "Sing", "Imp", False, "tu"),
        ("Continuez", "continuer", "2", "Plur", "Imp", False, "vous"),
        ("Tournez", "tourner", "2", "Plur", "Imp", False, "vous"),
        ("Excusez", "excuser", "2", "Plur", "Imp", False, "vous"),
        ("Excusez", "excuser", "2", "Plur", "Imp", True, None),
        ("Préparons", "préparer", "1", "Plur", "Imp", False, "nous"),
        ("Travaillons", "travailler", "1", "Plur", "Imp", False, "nous"),
        ("Prends", "prendre", "2", "Sing", "Imp", False, None),
        ("Fais", "faire", "2", "Sing", "Imp", False, None),
        ("Viens", "venir", "2", "Sing", "Imp", False, None),
        ("Prenez", "prendre", "2", "Plur", "Imp", False, None),
        ("Faites", "faire", "2", "Plur", "Imp", False, None),
        ("Venez", "venir", "2", "Plur", "Imp", False, None),
        ("Allez", "aller", "2", "Plur", "Imp", False, None),
        ("Achetez", "acheter", "2", "Plur", "Imp", False, "vous"),
        ("Achète", "acheter", "2", "Sing", "Imp", False, None),
        ("Commençons", "commencer", "1", "Plur", "Imp", False, None),
        ("Mangeons", "manger", "1", "Plur", "Imp", False, None),
        ("Préparons", "préparer", "2", "Plur", "Imp", False, None),
        ("Tourne", "tourner", "2", "Sing", "Ind", False, None),
        ("Cite", "citer", "3", "Sing", "Ind", False, None),
    ],
)
def test_commands_match_the_regular_stem_and_person(french_verbs, form, lemma, person, number, mood, attached, expected):
    text = form + ("-moi" if attached else "") + " !"
    tokens = [
        AnalysisToken(
            text=form, start=0, end=len(form), pos="VERB", lemma=lemma,
            dependency="root", head_start=0,
            morphology={"VerbForm": "Fin", "Mood": mood, "Person": person, "Number": number, "Tense": "Pres"},
        ),
    ]
    if attached:
        tokens.append(AnalysisToken(
            text="-moi", start=len(form), end=len(form) + 4, pos="PRON", lemma="moi", dependency="iobj", head_start=0,
        ))
    tokens.append(AnalysisToken(
        text="!", start=len(text) - 1, end=len(text), pos="PUNCT", dependency="punct", head_start=0,
    ))
    matches = _hits(french_verbs, LinguisticAnalysis(text=text, tokens=tokens))
    assert matches == ({"fr-imperatif-er-" + expected} if expected else set())


@pytest.mark.parametrize(
    "subject,form,lemma,person,number,expected",
    [
        ("Je", "travaillerai", "travailler", "1", "Sing", "1s"),
        ("J’", "habiterai", "habiter", "1", "Sing", "1e"),
        ("Tu", "travailleras", "travailler", "2", "Sing", "2s"),
        ("Elle", "habitera", "habiter", "3", "Sing", "3s"),
        ("Il", "arrivera", "arriver", "3", "Sing", "3s"),
        ("Nous", "travaillerons", "travailler", "1", "Plur", "1p"),
        ("Vous", "écouterez", "écouter", "2", "Plur", "2p"),
        ("Ils", "travailleront", "travailler", "3", "Plur", "3p"),
        ("J’", "irai", "aller", "1", "Sing", None),
        ("Tu", "auras", "avoir", "2", "Sing", None),
        ("Elle", "sera", "être", "3", "Sing", None),
        ("Nous", "ferons", "faire", "1", "Plur", None),
        ("Vous", "viendrez", "venir", "2", "Plur", None),
        ("Ils", "iront", "aller", "3", "Plur", None),
        ("Je", "viendrai", "venir", "1", "Sing", None),
        ("Elle", "achètera", "acheter", "3", "Sing", None),
        ("Ils", "enverront", "envoyer", "3", "Plur", None),
    ],
)
def test_regular_future_preserves_the_infinitive(french_verbs, subject, form, lemma, person, number, expected):
    head = len(subject) + int(subject != "J’")
    text = subject.ljust(head) + form
    agreement = {"Person": person, "Number": number}
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(
                text=subject, start=0, end=len(subject), pos="PRON", dependency="nsubj",
                head_start=head, morphology=agreement,
            ),
            AnalysisToken(
                text=form, start=head, end=len(text), pos="VERB", lemma=lemma,
                dependency="root", head_start=head,
                morphology={**agreement, "VerbForm": "Fin", "Tense": "Fut", "Mood": "Ind"},
            ),
        ],
    )
    assert _hits(french_verbs, facts) == ({"fr-futur-regulier-" + expected} if expected else set())


@pytest.fixture(scope="module")
def present_third_person():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    return next(
        item for group in source.compile().skills for item in group.concepts
        if item.authoring_id == "fr-present-troisieme"
    )


@pytest.mark.parametrize(
    "subject,first,insert,verb,lemma,expected_subject",
    [
        ("Il", "part", "", "arrive", "arriver", "Il"),
        ("Il", "cite", "", "explique", "expliquer", "Il"),
        ("Il", "explique", "", "cite", "citer", "Il"),
        ("Il", "part", "elle", "arrive", "arriver", "elle"),
        ("Il", "part", "", "vient", "venir", None),
        ("Il", "part", "", "commence", "commencer", None),
        ("Il", "part", "se", "présente", "présenter", None),
        ("Ils", "partent", "", "arrivent", "arriver", None),
    ],
)
def test_coordinated_indicative_keeps_its_subject(
    present_third_person, french_verbs, subject, first, insert, verb, lemma, expected_subject,
):
    text = " ".join(word for word in [subject, first, "et", insert, verb] if word)
    start = len(subject) + 1
    second = len(text) - len(verb)
    linker = start + len(first) + 1
    number = "Plur" if subject == "Ils" else "Sing"
    agreement = {"Number": number, "Person": "3"}
    indicative = {**agreement, "VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"}
    tokens = [
        AnalysisToken(
            text=subject, start=0, end=len(subject), pos="PRON", dependency="nsubj",
            head_start=start, morphology=agreement,
        ),
        AnalysisToken(
            text=first, start=start, end=start + len(first), pos="VERB", dependency="root",
            head_start=start, morphology=indicative, lemma={"cite": "citer", "explique": "expliquer"}.get(first, "partir"),
        ),
        AnalysisToken(
            text="et", start=linker, end=linker + 2, pos="CCONJ", lemma="et", dependency="cc", head_start=second,
        ),
    ]
    if insert:
        tokens.append(AnalysisToken(
            text=insert, start=linker + 3, end=second - 1, pos="PRON", dependency="obj" if insert == "se" else "nsubj",
            head_start=second, morphology=agreement,
        ))
    tokens.append(AnalysisToken(
        text=verb, start=second, end=len(text), pos="VERB", lemma=lemma,
        dependency="conj", head_start=start, morphology=indicative,
    ))
    facts = LinguisticAnalysis(text=text, tokens=tokens)
    assert not _hits(french_verbs, facts)
    matches = match_dependencies(
        present_third_person.authoring_id, present_third_person, None, facts, None, set(), language="fr",
    )
    bindings = [{r.role: r for r in match.bindings} for match in matches]
    subjects = {pair["subject"].text for pair in bindings if pair["verb"].start == second}
    assert subjects == ({expected_subject} if expected_subject else set())
