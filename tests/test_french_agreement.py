"""Separate French agreement evidence from lexical and irregular adjective forms."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis

MASCULINE = "fr-adjectif-ms"
FEMININE = "fr-adjectif-fs-e"
MASCULINE_PLURAL = "fr-adjectif-mp-s"
FEMININE_PLURAL = "fr-adjectif-fp-es"
UNCHANGED_E = "fr-adj-e-feminin"
PLURAL_AFTER_E = "fr-adj-e-pluriel"


@pytest.fixture(scope="module")
def agreement_rules():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    keys = {MASCULINE, FEMININE, MASCULINE_PLURAL, FEMININE_PLURAL, UNCHANGED_E, PLURAL_AFTER_E}
    rules = {
        concept.authoring_id: concept
        for group in source.compile().skills
        for concept in group.concepts
        if concept.authoring_id in keys
    }
    assert set(rules) == keys
    return rules


@pytest.mark.parametrize(
    "subject,form,lemma,expected",
    [
        ("Il", "grand", "grand", MASCULINE),
        ("Elle", "grande", "grand", FEMININE),
        ("Ils", "grands", "grand", MASCULINE_PLURAL),
        ("Elles", "grandes", "grand", FEMININE_PLURAL),
        ("Il", "petit", "petit", MASCULINE),
        ("Elle", "petite", "petit", FEMININE),
        ("Ils", "petits", "petit", MASCULINE_PLURAL),
        ("Elles", "petites", "petit", FEMININE_PLURAL),
        ("Il", "cassé", "cassé", MASCULINE),
        ("Elle", "cassée", "cassé", FEMININE),
        ("Elle", "prête", "prêt", FEMININE),
        ("Il", "fatigué", "fatiguer", MASCULINE),
        ("Elle", "fatiguée", "fatiguer", FEMININE),
        ("Ils", "fatigués", "fatiguer", MASCULINE_PLURAL),
        ("Elles", "fatiguées", "fatiguer", FEMININE_PLURAL),
        ("Il", "calme", "calme", None),
        ("Elle", "calme", "calme", UNCHANGED_E),
        ("Elle", "libre", "libre", UNCHANGED_E),
        ("Il", "libre", "libre", None),
        ("Elle", "rouge", "rouge", UNCHANGED_E),
        ("Elle", "disponible", "disponible", UNCHANGED_E),
        ("Elles", "calmes", "calme", PLURAL_AFTER_E),
        ("Ils", "libres", "libre", PLURAL_AFTER_E),
        ("Elles", "rouges", "rouge", PLURAL_AFTER_E),
        ("Elles", "belles", "beau", PLURAL_AFTER_E),
        ("Elles", "nouvelles", "nouveau", PLURAL_AFTER_E),
        ("Il", "beau", "beau", None),
        ("Elle", "belle", "beau", None),
        ("Il", "nouveau", "nouveau", None),
        ("Elle", "nouvelle", "nouveau", None),
        ("Ils", "beaux", "beau", None),
        ("Ils", "nouveaux", "nouveau", None),
        ("Il", "cher", "cher", None),
        ("Elle", "chère", "cher", None),
        ("Il", "heureux", "heureux", None),
        ("Ils", "heureux", "heureux", None),
        ("Elle", "heureuse", "heureux", None),
        ("Elles", "heureuses", "heureux", None),
        ("Il", "bon", "bon", None),
        ("Elle", "bonne", "bon", None),
        ("Ils", "mauvais", "mauvais", None),
        ("Ils", "nationaux", "national", None),
    ],
)
def test_adj_form_matches_only_its_intended_agreement_rule(agreement_rules, subject, form, lemma, expected):
    plural = subject.endswith("s")
    copula = "sont" if plural else "est"
    prefix = f"{subject} {copula} "
    text = prefix + form
    head = len(prefix)
    agreement = {
        "Gender": "Fem" if subject.startswith("Elle") else "Masc",
        "Number": "Plur" if plural else "Sing",
    }
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(
                text=subject, start=0, end=len(subject), pos="PRON", dependency="nsubj",
                morphology=agreement, head_start=head,
            ),
            AnalysisToken(
                text=copula, start=len(subject) + 1, end=head - 1, pos="AUX", lemma="être",
                dependency="cop", head_start=head, morphology={"VerbForm": "Fin", "Number": agreement["Number"]},
            ),
            AnalysisToken(
                text=form, start=head, end=len(text), lemma=lemma, pos="ADJ", dependency="root",
                head_start=head, morphology=agreement,
            ),
        ],
    )
    matched = {
        key
        for key, rule in agreement_rules.items()
        if match_dependencies(key, rule, None, facts, None, set(), language="fr")
    }
    assert matched == ({expected} if expected else set())

@pytest.fixture(scope="module")
def noun_plural_rule():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    return next(
        c for g in source.compile().skills for c in g.concepts if c.authoring_id == "fr-nom-pluriel-s"
    )


@pytest.mark.parametrize(
    "word,lemma,expected",
    [
        ("livres", "livre", True),
        ("tables", "table", True),
        ("billets", "billet", True),
        ("fois", "fois", False),
        ("mois", "mois", False),
        ("bus", "bus", False),
        ("cours", "cours", False),
        ("prix", "prix", False),
        ("chevaux", "cheval", False),
    ],
)
def test_regular_noun_plural_requires_an_added_s(noun_plural_rule, word, lemma, expected):
    text = "Deux " + word
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text="Deux", start=0, end=4, pos="NUM", lemma="deux", dependency="nummod", head_start=5),
            AnalysisToken(
                text=word, start=5, end=len(text), pos="NOUN", lemma=lemma, dependency="root",
                head_start=5, morphology={"Number": "Plur"},
            ),
        ],
    )
    matches = match_dependencies(
        noun_plural_rule.authoring_id, noun_plural_rule, None, facts, None, set(), language="fr",
    )
    assert bool(matches) == expected
