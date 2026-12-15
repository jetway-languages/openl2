"""Keep occupation practice distinct from ordinary copular complements."""

from pathlib import Path

import pytest

from openl2.courses.dependency_patterns import match_dependencies
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


@pytest.fixture(scope="module")
def profession_rule():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/fr")
    return next(
        concept
        for group in source.compile().skills
        for concept in group.concepts
        if concept.authoring_id == "fr-profession-sans-article"
    )


@pytest.mark.parametrize(
    "noun,lemma,pos,expected",
    [
        ("professeure", "professeur", "NOUN", True),
        ("cuisinière", "cuisinier", "NOUN", True),
        ("étudiante", "étudiant", "NOUN", True),
        ("employée", "employé", "NOUN", True),
        ("médecin", "médecin", "NOUN", True),
        ("ministre", "ministre", "NOUN", True),
        ("présidente", "président", "NOUN", True),
        ("seule", "seul", "ADJ", False),
        ("calme", "calme", "ADJ", False),
        ("prête", "prêt", "ADJ", False),
        ("mère", "mère", "NOUN", False),
    ],
)
def test_bare_noun_must_be_a_profession_or_student_role(profession_rule, noun, lemma, pos, expected):
    text = "Anna est " + noun
    facts = LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text="Anna", start=0, end=4, pos="PROPN", dependency="nsubj", head_start=9),
            AnalysisToken(
                text="est", start=5, end=8, pos="AUX", lemma="être", dependency="cop", head_start=9,
                morphology={"VerbForm": "Fin", "Number": "Sing", "Person": "3"},
            ),
            AnalysisToken(text=noun, start=9, end=len(text), lemma=lemma, pos=pos, dependency="root", head_start=9),
        ],
    )
    matches = match_dependencies(profession_rule.authoring_id, profession_rule, None, facts, None, set(), language="fr")
    assert bool(matches) == expected
    if expected:
        assert {b.role: b.text for b in matches[0].bindings} == {"prof": noun, "be": "est"}


@pytest.mark.parametrize(
    "subject,word,pos,relation",
    [
        ("Elle", "une", "DET", "det"),
        ("Elle", "bonne", "ADJ", "amod"),
        ("Elle", "sans", "ADP", "case"),
        ("C’", "", "", ""),
    ],
)
def test_professional_title_excludes_identity_and_modified_nouns(profession_rule, subject, word, pos, relation):
    be = len(subject) + int(subject != "C’")
    text = subject.ljust(be) + "est " + (word + " " if word else "") + "professeure"
    head = text.index("professeure")
    tokens = [
        AnalysisToken(text=subject, start=0, end=len(subject), pos="PRON", dependency="nsubj", head_start=head),
        AnalysisToken(
            text="est", start=be, end=be + 3, pos="AUX", lemma="être", dependency="cop", head_start=head,
            morphology={"VerbForm": "Fin", "Number": "Sing", "Person": "3"},
        ),
    ]
    if word:
        tokens.append(AnalysisToken(
            text=word, start=be + 4, end=head - 1, pos=pos, dependency=relation, head_start=head,
        ))
    tokens.append(AnalysisToken(
        text="professeure", start=head, end=len(text), lemma="professeur", pos="NOUN", dependency="root", head_start=head,
    ))
    assert not match_dependencies(
        profession_rule.authoring_id, profession_rule, None, LinguisticAnalysis(text=text, tokens=tokens),
        None, set(), language="fr",
    )


def test_professional_title_requires_a_finite_copula(profession_rule):
    facts = LinguisticAnalysis(
        text="Être médecin",
        tokens=[
            AnalysisToken(
                text="Être", start=0, end=4, pos="AUX", lemma="être", dependency="cop", head_start=5,
                morphology={"VerbForm": "Inf"},
            ),
            AnalysisToken(text="médecin", start=5, end=12, lemma="médecin", pos="NOUN", dependency="root", head_start=5),
        ],
    )
    assert not match_dependencies(profession_rule.authoring_id, profession_rule, None, facts, None, set(), language="fr")
