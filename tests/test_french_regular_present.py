"""Match ordinary French -er forms separately from irregular and reflexive verbs."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@pytest.fixture(scope="module")
def french_present():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    supporting_forms = {
        "part", "fr-pouvoir-action", "fr-erer-singulier", "fr-dre-singulier",
        "fr-ouvrir-3s", "fr-valoir-3s", "fr-connaitre-3s", "subj-regular-il",
        "fr-commencer-3s", "fr-ger-nous", "fr-ger-troisieme", "fr-b1-conditionnel-present",
    }
    return {
        concept.authoring_id: concept
        for group in source.compile().skills
        for concept in group.concepts
        if concept.authoring_id in supporting_forms
        or concept.authoring_id and concept.authoring_id.startswith(("fr-present-", "fr-reflexif-", "fr-se-lever-"))
    }


@pytest.mark.parametrize(
    "subject,clitic,form,lemma,person,number,expected",
    [
        ("Je", "", "parle", "parler", "1", "Sing", "je"),
        ("J’", "", "habite", "habiter", "1", "Sing", "je-elide"),
        ("Je", "n’", "habite", "habiter", "1", "Sing", "je"),
        ("Tu", "lui", "téléphones", "téléphoner", "2", "Sing", "tu"),
        ("Elle", "", "arrive", "arriver", "3", "Sing", "troisieme"),
        ("Nous", "", "travaillons", "travailler", "1", "Plur", "nous"),
        ("Vous", "", "cherchez", "chercher", "2", "Plur", "vous"),
        ("Elles", "", "préparent", "préparer", "3", "Plur", "ils"),
        ("J’", "", "ai", "avoir", "1", "Sing", None),
        ("Je", "", "bois", "boire", "1", "Sing", None),
        ("Je", "", "paye", "payer", "1", "Sing", "je"),
        ("Je", "", "paie", "payer", "1", "Sing", None),
        ("Tu", "", "sors", "sortir", "2", "Sing", None),
        ("Elle", "", "finit", "finir", "3", "Sing", None),
        ("Elle", "", "mange", "manger", "3", "Sing", None),
        ("Nous", "", "allons", "aller", "1", "Plur", None),
        ("Vous", "", "allez", "aller", "2", "Plur", None),
        ("Nous", "", "achetons", "acheter", "1", "Plur", None),
        ("Vous", "", "appelez", "appeler", "2", "Plur", None),
        ("Nous", "", "envoyons", "envoyer", "1", "Plur", None),
        ("Vous", "", "préférez", "préférer", "2", "Plur", None),
        ("Elle", "", "annonce", "annoncer", "3", "Sing", "troisieme"),
        ("Il", "", "lance", "lancer", "3", "Sing", "troisieme"),
        ("Nous", "", "lançons", "lancer", "1", "Plur", None),
        ("Nous", "", "changeons", "changer", "1", "Plur", None),
        ("Elle", "", "change", "changer", "3", "Sing", None),
        ("Elle", "", "commence", "commencer", "3", "Sing", None),
        ("Nous", "", "annonçons", "annoncer", "1", "Plur", None),
        ("Elles", "", "achètent", "acheter", "3", "Plur", None),
        ("Elles", "le", "préparent", "préparer", "3", "Plur", "ils"),
        ("Tu", "te", "prépares", "préparer", "2", "Sing", None),
        ("Elle", "se", "repose", "reposer", "3", "Sing", None),
        ("Vous", "vous", "reposez", "reposer", "2", "Plur", None),
        ("Je", "me", "prépare", "préparer", "1", "Sing", None),
        ("Nous", "nous", "préparons", "préparer", "1", "Plur", None),
        ("Elles", "se", "préparent", "préparer", "3", "Plur", None),
    ],
)
def test_regular_present_subject_and_stem(french_present, subject, clitic, form, lemma, person, number, expected):
    prefix = " ".join(word for word in (subject, clitic) if word)
    start = len(prefix) + int(not prefix.endswith("’"))
    verb_end = start + len(form)
    text = prefix.ljust(start) + form + (" pas" if clitic == "n’" else "")
    agreement = {"Number": number, "Person": person}
    tokens = [
        AnalysisToken(
            text=subject, start=0, end=len(subject), pos="PRON", morphology=agreement,
            dependency="nsubj", head_start=start,
        ),
    ]
    if clitic:
        negative = clitic == "n’"
        tokens.append(AnalysisToken(
            text=clitic, start=len(subject) + 1, end=len(prefix), pos="ADV" if negative else "PRON",
            dependency="advmod" if negative else "iobj" if clitic == "lui" else "obj", head_start=start,
        ))
    tokens.append(AnalysisToken(
        text=form, start=start, end=verb_end, lemma=lemma, pos="VERB", dependency="root", head_start=start,
        morphology={**agreement, "VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"},
    ))
    if clitic == "n’":
        tokens.append(AnalysisToken(text="pas", start=verb_end + 1, end=len(text), pos="ADV", dependency="advmod", head_start=start))
    facts = LinguisticAnalysis(text=text, tokens=tokens)
    matches = {
        ref for ref, rule in french_present.items()
        if match_dependencies(ref, rule, None, facts, None, set(), language="fr")
    }
    assert {ref for ref in matches if ref.startswith("fr-present-")} == (
        {"fr-present-" + expected} if expected else set()
    )
    if lemma.endswith("ger"):
        assert matches == {"fr-ger-nous" if subject == "Nous" else "fr-ger-troisieme"}
    if lemma == "commencer":
        assert matches == {"fr-commencer-3s"}
    if clitic in {"me", "te", "nous", "vous", "se"}:
        assert f"fr-reflexif-{person}{number[0].lower()}" in matches


@pytest.mark.parametrize(
    "subject,form,lemma,person,mood,expected",
    [
        ("Il", "part", "partir", "3", "Ind", "part"),
        ("Il", "parte", "partir", "3", "Sub", "subj-regular-il"),
        ("Tu", "préfères", "préférer", "2", "Ind", "fr-erer-singulier"),
        ("Il", "espère", "espérer", "3", "Ind", "fr-erer-singulier"),
        ("Je", "comprends", "comprendre", "1", "Ind", "fr-dre-singulier"),
        ("Elle", "répond", "répondre", "3", "Ind", "fr-dre-singulier"),
        ("Il", "entend", "entendre", "3", "Ind", "fr-dre-singulier"),
        ("Elle", "ouvre", "ouvrir", "3", "Ind", "fr-ouvrir-3s"),
        ("Il", "vaut", "valoir", "3", "Ind", "fr-valoir-3s"),
        ("Elle", "connaît", "connaître", "3", "Ind", "fr-connaitre-3s"),
        ("Je", "comprend", "comprendre", "1", "Ind", None),
        ("Tu", "préfère", "préférer", "2", "Ind", None),
        ("Elle", "réponds", "répondre", "3", "Ind", None),
        ("Elle", "vaux", "valoir", "3", "Ind", None),
        ("Je", "ouvre", "ouvrir", "1", "Ind", None),
    ],
)
def test_taught_singular_forms_get_their_own_support(french_present, subject, form, lemma, person, mood, expected):
    text = f"{subject} {form}"
    start = len(subject) + 1
    agreement = {"Number": "Sing", "Person": person}
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(
                text=subject, start=0, end=len(subject), pos="PRON", morphology=agreement, dependency="nsubj", head_start=start,
            ),
            AnalysisToken(
                text=form, start=start, end=len(text), lemma=lemma, pos="VERB", dependency="root", head_start=start,
                morphology={**agreement, "VerbForm": "Fin", "Mood": mood, "Tense": "Pres"},
            ),
        ],
    )
    matches = {
        ref for ref, rule in french_present.items()
        if match_dependencies(ref, rule, None, facts, None, set(), language="fr")
    }
    assert matches == ({expected} if expected else set())
    if expected == "subj-regular-il":
        assert tuple(french_present[expected].practice) == ("verb",)


def test_modal_action_accounts_for_the_agreeing_subject(french_present):
    facts = LinguisticAnalysis(
        text="Thomas peut venir.",
        tokens=[
            AnalysisToken(text="Thomas", start=0, end=6, pos="PROPN", dependency="nsubj", head_start=7),
            AnalysisToken(
                text="peut", start=7, end=11, lemma="pouvoir", pos="VERB", dependency="root", head_start=7,
                morphology={"VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres", "Person": "3", "Number": "Sing"},
            ),
            AnalysisToken(
                text="venir", start=12, end=17, lemma="venir", pos="VERB", dependency="xcomp",
                head_start=7, morphology={"VerbForm": "Inf"},
            ),
            AnalysisToken(text=".", start=17, end=18, pos="PUNCT", dependency="punct", head_start=7),
        ],
    )
    rule = french_present["fr-pouvoir-action"]
    matches = match_dependencies("fr-pouvoir-action", rule, None, facts, None, set(), language="fr")
    assert any({b.role for b in match.bindings} == {"subject", "verb", "action"} for match in matches)


@pytest.mark.parametrize(
    "subject,form,person,mood,role",
    [
        ("J’", "aimerais", "1", "Cnd", "elide"),
        ("J'", "aimerais", "1", "Cnd", "elide"),
        ("Je", "ferais", "1", "Cnd", "subj"),
        ("Elle", "aimerait", "3", "Cnd", "subj"),
        ("J’", "aime", "1", "Ind", None),
        ("J’", "aimerait", "3", "Cnd", None),
    ],
)
def test_conditional_preserves_the_subject_license(french_present, subject, form, person, mood, role):
    space = "" if subject.endswith(("’", "'")) else " "
    text = subject + space + form
    start = len(subject) + len(space)
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(
                text=subject, start=0, end=len(subject), pos="PRON", dependency="nsubj", head_start=start,
                morphology={"Number": "Sing", "Person": "3" if subject == "Elle" else "1"},
            ),
            AnalysisToken(
                text=form, start=start, end=len(text), lemma="faire" if form == "ferais" else "aimer",
                pos="VERB", dependency="root", head_start=start,
                morphology={"Number": "Sing", "Person": person, "VerbForm": "Fin", "Mood": mood, "Tense": "Pres"},
            ),
        ],
    )
    key = "fr-b1-conditionnel-present"
    matches = match_dependencies(key, french_present[key], None, facts, None, set(), language="fr")
    assert [{b.role for b in match.bindings} for match in matches] == ([{role, "verb"}] if role else [])


@pytest.mark.parametrize(
    "form,lemma,expected",
    [
        ("prépare", "préparer", {"fr-reflexif-1s"}),
        ("repose", "reposer", {"fr-reflexif-1s"}),
        ("lève", "lever", {"fr-se-lever-je"}),
        ("lave", "laver", set()),
    ],
)
def test_reflexive_je_uses_the_two_taught_stems(french_present, form, lemma, expected):
    text = "Je me " + form
    agreement = {"Number": "Sing", "Person": "1"}
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text="Je", start=0, end=2, pos="PRON", morphology=agreement, dependency="nsubj", head_start=6),
            AnalysisToken(text="me", start=3, end=5, pos="PRON", morphology=agreement, dependency="obj", head_start=6),
            AnalysisToken(
                text=form, start=6, end=len(text), lemma=lemma, pos="VERB", dependency="root", head_start=6,
                morphology={**agreement, "VerbForm": "Fin", "Mood": "Ind", "Tense": "Pres"},
            ),
        ],
    )
    assert {
        ref for ref, rule in french_present.items()
        if match_dependencies(ref, rule, None, facts, None, set(), language="fr")
    } == expected
