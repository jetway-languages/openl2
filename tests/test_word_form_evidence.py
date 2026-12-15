"""Analyzer evidence for lexical forms is narrower than a grammar license."""

import pytest

from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.word_form_evidence import french_determined_noun
from partial_inventory import validate_template


def inventory(language, citation, pos, *, frame=None, features=None):
    groups = [
        {
            "name": "Words",
            "kind": "lexical",
            "concepts": [
                {"id": "word", "text": citation, "sense": "test", "pos": pos, "features": features or {}},
            ],
        }
    ]
    if frame:
        groups.append({"name": "Inflection", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [{"id": "form", "text": frame}]})
    return CourseInventoryAuthoringSource.model_validate({"course": "test", "language": language, "concept_sets": groups}).compile()


def checked(source, markup, text, *facts):
    tokens = []
    cursor = 0
    for data in facts:
        start = text.index(data["text"], cursor)
        cursor = start + len(data["text"])
        tokens.append({"start": start, "end": cursor, **data})
    analysis = LinguisticAnalysis(text=text, tokens=tokens)
    result = validate_template(source, markup, analysis=analysis)
    return "word_form_unchecked" not in {issue.code for issue in result.unchecked_checks}


def test_dutch_capitalized_numeral_keeps_the_second_stress_mark():
    source = inventory("nl-nl", "één", "numeral")
    token = {"text": "Eén", "pos": "NUM", "lemma": "één"}
    assert checked(source, "[Eén](concept:word)", "Eén", token)
    assert not checked(source, "[Eén](concept:word)", "Eén", dict(token, pos="DET", lemma="een"))
    assert not checked(source, "[Een](concept:word)", "Een", dict(token, text="Een"))
    assert not checked(source, "[eén](concept:word)", "eén", dict(token, text="eén"))


@pytest.mark.parametrize(
    "language,lemma,surface,features",
    [
        ("fr", "parfait", "parfaite", {"Gender": "Fem", "Number": "Sing"}),
        ("fr", "prêt", "prête", {"Gender": "Fem", "Number": "Sing"}),
        ("fr", "cher", "chère", {"Gender": "Fem", "Number": "Sing"}),
        ("fr", "nouveau", "nouvelle", {"Gender": "Fem", "Number": "Sing"}),
        ("fr", "grand", "grandes", {"Gender": "Fem", "Number": "Plur"}),
        ("fr", "calme", "calmes", {"Gender": "Masc", "Number": "Plur"}),
        ("it", "aperto", "aperta", {"Gender": "Fem", "Number": "Sing"}),
        ("it", "piccolo", "piccole", {"Gender": "Fem", "Number": "Plur"}),
        ("it", "alto", "alti", {"Gender": "Masc", "Number": "Plur"}),
        ("it", "gentile", "gentili", {"Number": "Plur"}),
        ("es-mx", "pequeño", "pequeña", {"Gender": "Fem", "Number": "Sing"}),
        ("es-mx", "blanco", "blancas", {"Gender": "Fem", "Number": "Plur"}),
        ("es-mx", "amarillo", "amarillos", {"Gender": "Masc", "Number": "Plur"}),
        ("de", "klein", "kleines", {"Case": "Acc", "Degree": "Pos", "Gender": "Neut", "Number": "Sing"}),
        ("de", "groß", "großen", {"Case": "Dat", "Degree": "Pos", "Gender": "Masc", "Number": "Sing"}),
        ("nl-nl", "groot", "grote", {"Degree": "Pos"}),
        ("nl-nl", "snel", "snelle", {"Degree": "Pos"}),
        ("nl-nl", "klein", "kleine", {"Degree": "Pos"}),
    ],
)
def test_adjective_needs_lemma_spelling_and_agreement_evidence(language, lemma, surface, features):
    source = inventory(language, lemma, "adjective")
    token = {
        "text": surface,
        "pos": "ADJ",
        "lemma": lemma,
        "morphology": features,
        "dependency": "amod",
        "tag": "ADJ|prenom|basis|met-e|stan",
    }
    markup = f"[{surface}](concept:word)"
    assert checked(source, markup, surface, token)
    assert not checked(source, markup, surface, dict(token, lemma="other"))
    assert not checked(source, markup, surface, dict(token, morphology={}))
    assert not checked(source, markup, surface, dict(token, pos="NOUN"))
    assert not checked(source, f"[{surface}x](concept:word)", surface + "x", dict(token, text=surface + "x"))
    if language.startswith("nl"):
        assert not checked(source, markup, surface, dict(token, tag="ADJ|vrij|basis|zonder"))
    if language == "de":
        assert not checked(source, markup, surface, dict(token, dependency="root"))
    if language in {"it", "es-mx"} and lemma.endswith("o"):
        wrong = features | {"Gender": "Masc" if features["Gender"] == "Fem" else "Fem"}
        assert not checked(source, markup, surface, dict(token, morphology=wrong))
        wrong = features | {"Number": "Sing" if features["Number"] == "Plur" else "Plur"}
        assert not checked(source, markup, surface, dict(token, morphology=wrong))


@pytest.mark.parametrize(
    "lemma,surface,pos,tag",
    [
        ("libro", "libra", "noun", "NOUN"),
        ("grande", "granda", "adjective", "ADJ"),
        ("blanco", "blance", "adjective", "ADJ"),
    ],
)
def test_spanish_agreement_only_covers_regular_adjectives_in_o(lemma, surface, pos, tag):
    token = {"text": surface, "pos": tag, "lemma": lemma, "morphology": {"Gender": "Fem", "Number": "Sing"}}
    assert not checked(inventory("es-mx", lemma, pos), f"[{surface}](concept:word)", surface, token)


@pytest.mark.parametrize(
    "language,citation,lemma,surface,features",
    [
        ("it", "l’amico", "amico", "amica", {"Gender": "Fem", "Number": "Sing"}),
        ("de", "der Regen", "Regen", "Regens", {"Gender": "Masc", "Case": "Gen", "Number": "Sing"}),
        ("de", "der Student", "Student", "Studenten", {"Gender": "Masc", "Case": "Dat", "Number": "Sing"}),
        ("de", "der Kollege", "Kollege", "Kollegen", {"Gender": "Masc", "Case": "Acc", "Number": "Sing"}),
    ],
)
def test_declined_noun_requires_a_matching_case_or_gender(language, citation, lemma, surface, features):
    token = {"text": surface, "pos": "NOUN", "lemma": lemma, "morphology": features}
    source = inventory(language, citation, "noun")
    markup = f"[{surface}](concept:word)"
    assert checked(source, markup, surface, token)
    wrong = features | ({"Gender": "Masc"} if language == "it" else {"Case": "Nom"})
    assert not checked(source, markup, surface, dict(token, morphology=wrong))


@pytest.mark.parametrize(
    "lemma,word,stem,features",
    [
        ("werken", "werkt", "werk", {"VerbForm": "Fin", "Number": "Sing", "Tense": "Pres"}),
        ("wonen", "woonden", "woon", {"VerbForm": "Fin", "Number": "Plur", "Tense": "Past"}),
        ("koken", "gekookt", "kook", {"VerbForm": "Part"}),
        ("bellen", "gebeld", "bel", {"VerbForm": "Part"}),
        ("bellen", "opgebeld", "bel", {"VerbForm": "Part"}),
        ("vertellen", "verteld", "vertel", {"VerbForm": "Part"}),
        ("antwoorden", "geantwoord", "antwoord", {"VerbForm": "Part"}),
    ],
)
def test_annotated_dutch_stem_requires_the_right_verb_form_and_morphology_frame(lemma, word, stem, features):
    source = inventory("nl-nl", lemma, "verb", frame=word.replace(stem, "<Words>"))
    token = {"text": word, "lemma": "opbellen" if word == "opgebeld" else lemma, "pos": "VERB", "morphology": features}
    inner = word.replace(stem, f"[{stem}](concept:word)")
    markup = f"[{inner}](concept:form)"
    assert checked(source, markup, word, token)
    assert not checked(source, inner, word, token)
    assert not checked(source, markup, word, dict(token, lemma="kijken"))
    assert not checked(source, markup, word, dict(token, morphology={}))
    assert not checked(source, markup, word, dict(token, pos="NOUN"))


def test_arbitrary_substring_or_wrong_suffix_is_not_a_dutch_stem():
    token = {"text": "gewerkt", "lemma": "werken", "pos": "VERB", "morphology": {"VerbForm": "Part"}}
    for frame, word, markup in [
        ("gew<Words>t", "gewerkt", "gew[erk](concept:word)t"),
        ("ge<Words>d", "gewerkd", "ge[werk](concept:word)d"),
    ]:
        source = inventory("nl-nl", "werken", "verb", frame=frame)
        assert not checked(source, f"[{markup}](concept:form)", word, dict(token, text=word))


def test_german_dative_plural_needs_the_external_n_and_plural_facts():
    source = inventory("de", "der Tag", "noun", frame="<Words>n")
    token = {"text": "Tagen", "lemma": "Tag", "pos": "NOUN", "morphology": {"Number": "Plur", "Case": "Dat"}}
    markup = "[[Tage](concept:word)n](concept:form)"
    assert checked(source, markup, "Tagen", token)
    assert not checked(source, markup, "Tagen", dict(token, morphology={"Number": "Sing", "Case": "Dat"}))
    assert not checked(source, markup, "Tagen", dict(token, morphology={"Number": "Plur", "Case": "Acc"}))


@pytest.mark.parametrize(
    "language,lemma,verb,particle,head_lemma",
    [
        ("nl-nl", "opengaan", "gaat", "open", "gaan"),
        ("de", "ankommen", "kommt", "an", "ankommen"),
    ],
)
def test_separated_verb_needs_both_marked_spans_and_attached_particle(language, lemma, verb, particle, head_lemma):
    source = inventory(language, lemma, "verb")
    text = f"{verb} {particle}"
    markup = f"[{verb}](concept:word) [{particle}](concept:word)"
    head = {"text": verb, "lemma": head_lemma, "pos": "VERB", "morphology": {"VerbForm": "Fin"}, "dependency": "root", "head_start": 0}
    tail = {"text": particle, "lemma": particle, "pos": "ADP", "dependency": "compound:prt", "head_start": 0}
    assert checked(source, markup, text, head, tail)
    assert not checked(source, markup, text, head, dict(tail, dependency="obl"))
    assert not checked(source, markup, text, dict(head, morphology={}), tail)
    assert not checked(source, markup, text, dict(head, lemma="laufen"), tail)
    assert not checked(source, f"{verb} [{particle}](concept:word)", text, head, tail)


@pytest.mark.parametrize(
    "language,citation,verb,lemma,other,analysis,markup",
    [
        (
            "de",
            "sich interessieren",
            "interessiere",
            "interessieren",
            "mich",
            {"pos": "PRON", "dependency": "obj", "morphology": {"Reflex": "Yes"}},
            "[interessiere](concept:word) mich",
        ),
        ("it", "avere bisogno", "Ho", "avere", "bisogno", {"pos": "NOUN", "dependency": "obj"}, "[Ho bisogno](concept:word)"),
    ],
)
def test_phrase_with_inflected_head_needs_attached_complement(language, citation, verb, lemma, other, analysis, markup):
    source = inventory(language, citation, "verb")
    text = f"{verb} {other}"
    head = {"text": verb, "lemma": lemma, "pos": "VERB", "morphology": {"VerbForm": "Fin"}, "dependency": "root", "head_start": 0}
    tail = dict(text=other, head_start=0, **analysis)
    assert checked(source, markup, text, head, tail)
    assert not checked(source, markup, text, head, dict(tail, dependency="amod"))
    assert not checked(source, markup, text, dict(head, morphology={}), tail)


def test_projected_morphology_keeps_only_its_own_attached_reflexive():
    source = inventory("de", "sich interessieren", "verb", frame="Ich <Words>")
    occurrence = ConceptOccurrence.model_validate(
        {
            "concept_ref": "concept:form",
            "segments": [{"start": 0, "end": 16, "text": "Ich interessiere"}],
        }
    )
    analysis = LinguisticAnalysis.model_validate(
        {
            "text": "Ich interessiere mich",
            "tokens": [
                {"text": "Ich", "start": 0, "end": 3, "pos": "PRON", "head_start": 4, "dependency": "nsubj"},
                {
                    "text": "interessiere",
                    "start": 4,
                    "end": 16,
                    "pos": "VERB",
                    "lemma": "interessieren",
                    "morphology": {"VerbForm": "Fin"},
                    "head_start": 4,
                    "dependency": "root",
                },
                {
                    "text": "mich",
                    "start": 17,
                    "end": 21,
                    "pos": "PRON",
                    "morphology": {"Reflex": "Yes"},
                    "head_start": 4,
                    "dependency": "obj",
                },
            ],
        }
    )

    def verify(head_start):
        analysis.tokens[2].head_start = head_start
        result = validate_template(source, "Ich [interessiere](concept:word) mich", analysis=analysis, concept_occurrences=(occurrence,))
        assert not any(issue.code == "invalid_occurrence" for issue in result.issues), result.issues
        return [check.code for check in result.unchecked_checks]

    assert "word_form_unchecked" not in verify(4)
    assert "word_form_unchecked" in verify(0)
    assert "word_form_unchecked" not in verify(4)


def test_german_one_stem_needs_a_compound_cardinal():
    source = inventory("de", "eins", None, frame="<Words>unddreißig")
    token = {"text": "einunddreißig", "lemma": "einunddreißig", "pos": "NUM", "morphology": {"NumType": "Card"}}
    markup = "[[ein](concept:word)unddreißig](concept:form)"
    assert checked(source, markup, token["text"], token)
    assert not checked(source, markup, token["text"], dict(token, lemma="ein"))
    assert not checked(source, markup, token["text"], dict(token, morphology={"NumType": "Ord"}))
    assert not checked(source, "[ein](concept:word)unddreißig", token["text"], token)
    other = "einundvier"
    source = inventory("de", "eins", None, frame="<Words>undvier")
    assert not checked(source, markup.replace("dreißig", "vier"), other, dict(token, lemma=other, text=other))


@pytest.mark.parametrize(
    "citation,prefix,stem,suffix,lemma",
    [
        ("venti", "", "vent", "otto", "ventotto"),
        ("venti", "", "vent", "un", "ventuno"),
        ("uno", "vent", "un", "", "ventuno"),
        ("settanta", "millenovecento", "settant", "otto", "millenovecentosettantotto"),
        ("millenovecento", "", "millenovecent", "ottantadue", "millenovecentottantadue"),
        ("tre", "trenta", "tré", "", "trentatré"),
        ("tre", "duemila", "tré", "", "duemilatré"),
    ],
)
def test_italian_compound_cardinal_has_local_form_and_lemma_evidence(citation, prefix, stem, suffix, lemma):
    source = inventory("it", citation, None, frame=f"{prefix}<Words>{suffix}")
    text = prefix + stem + suffix
    token = {"text": text, "lemma": lemma, "pos": "NUM", "morphology": {"NumType": "Card"}}
    markup = f"{prefix}[{stem}](concept:word){suffix}"
    wrapped = f"[{markup}](concept:form)"
    assert checked(source, wrapped, text, token)
    assert not checked(source, markup, text, token)
    assert not checked(source, wrapped, text, dict(token, lemma="nove"))
    assert not checked(source, wrapped, text, dict(token, morphology={}))
    assert not checked(source, wrapped, text, dict(token, pos="NOUN"))


@pytest.mark.parametrize(
    "citation,prefix,stem,suffix",
    [
        ("venti", "", "vent", "due"),
        ("venti", "", "vent", "’"),
        ("trenta", "", "vent", "uno"),
        ("tre", "vent", "tré", ""),
        ("millenovecento", "", "millenovecent", "settantadue"),
    ],
)
def test_italian_compound_cardinal_rejects_unlicensed_spelling(citation, prefix, stem, suffix):
    source = inventory("it", citation, None, frame=f"{prefix}<Words>{suffix}")
    text = prefix + stem + suffix
    token = {"text": text, "lemma": text, "pos": "NUM", "morphology": {"NumType": "Card"}}
    markup = f"[{prefix}[{stem}](concept:word){suffix}](concept:form)"
    assert not checked(source, markup, text, token)


@pytest.mark.parametrize("mark", ["’", "'"])
def test_elided_italian_decade_requires_the_analyzed_age_phrase(mark):
    source = inventory("it", "venti", None, features={"closed_class": "cardinal_number"})
    numeral = {
        "text": "vent" + mark,
        "pos": "NUM",
        "lemma": "venti",
        "dependency": "nummod",
        "head_start": 5,
        "morphology": {"NumType": "Card"},
    }
    years = {"text": "anni", "pos": "NOUN", "lemma": "anno", "morphology": {"Number": "Plur"}}
    text = numeral["text"] + "anni"
    markup = f"[vent](concept:word){mark}anni"
    assert checked(source, markup, text, numeral, years)
    assert not checked(source, markup, text, dict(numeral, lemma="vento"), years)
    assert not checked(source, markup, text, dict(numeral, head_start=0), years)
    assert not checked(source, markup, text, dict(numeral, morphology={}), years)
    assert not checked(source, markup, text, numeral, dict(years, lemma="altro"))
    assert not checked(inventory("it", "venti", None), markup, text, numeral, years)


@pytest.mark.parametrize("form,lemma,pos,dep", [
    ("l’", "il", "DET", "det"), ("all'", "a", "ADP", "case"), ("dall’", "da", "ADP", "case"),
])
def test_feminine_italian_one_requires_an_attached_hour_marker(form, lemma, pos, dep):
    source = inventory("it", "uno", None, features={"closed_class": "cardinal_number"})
    marker = {"text": form, "lemma": lemma, "pos": pos, "dependency": dep, "head_start": len(form)}
    numeral = {"text": "una", "lemma": "uno", "pos": "PRON", "morphology": {"Gender": "Fem", "Number": "Sing"}}
    markup = form + "[una](concept:word)"
    text = form + "una"
    assert checked(source, markup, text, marker, numeral)
    assert checked(source, markup, text, marker, dict(numeral, pos="NUM", morphology={"NumType": "Card"}))
    assert not checked(source, markup, text, marker, dict(numeral, pos="DET"))
    assert not checked(source, markup, text, dict(marker, head_start=0), numeral)
    assert not checked(source, markup, text, marker, dict(numeral, morphology={}))
    assert not checked(source, "[una](concept:word)", "una", numeral)
    assert checked(source, "[una](concept:word)", "una", dict(numeral, pos="NUM", morphology={"NumType": "Card"}))
    assert not checked(source, "[una](concept:word)", "una", dict(numeral, pos="NUM", morphology={"NumType": "Ord"}))


@pytest.mark.parametrize("lemma,short", [("primero", "primer"), ("tercero", "tercer")])
def test_short_spanish_ordinal_needs_a_following_masculine_singular_noun(lemma, short):
    source = inventory("es-mx", lemma, "numeral")
    features = {"Gender": "Masc", "Number": "Sing"}
    token = {
        "text": short,
        "lemma": lemma,
        "pos": "ADJ",
        "morphology": features | {"NumType": "Ord"},
        "dependency": "amod",
        "head_start": len(short) + 1,
    }
    noun = {"text": "piso", "lemma": "piso", "pos": "NOUN", "morphology": features}
    text = f"{short} piso"
    markup = f"[{short}](concept:word) piso"
    assert checked(source, markup, text, token, noun)
    assert not checked(source, markup, text, dict(token, lemma="segundo"), noun)
    assert not checked(source, markup, text, dict(token, morphology=features), noun)
    assert not checked(source, markup, text, dict(token, head_start=0), noun)
    assert not checked(source, markup, text, dict(token, dependency="advmod"), noun)
    assert not checked(source, markup, text, token, dict(noun, pos="VERB"))
    for mismatch in ({"Number": "Plur"}, {"Gender": "Fem"}):
        assert not checked(source, markup, text, token, dict(noun, morphology=features | mismatch))
        assert not checked(source, markup, text, dict(token, morphology=token["morphology"] | mismatch), noun)
    assert not checked(source, f"piso [{short}](concept:word)", f"piso {short}", noun, dict(token, head_start=0))
    assert not checked(source, f"[{short}](concept:word)", short, dict(token, head_start=0))
    assert not checked(inventory("es-mx", lemma, None), markup, text, token, noun)


@pytest.mark.parametrize(
    "pronoun,word,lemma,person,number",
    [
        ("Me", "levanto", "levantar", "1", "Sing"),
        ("te", "bañas", "bañar", "2", "Sing"),
        ("se", "despierta", "despertar", "3", "Sing"),
        ("nos", "levantamos", "levantar", "1", "Plur"),
        ("se", "bañan", "bañar", "3", "Plur"),
    ],
)
def test_spanish_pronominal_citation_needs_the_agreeing_attached_clitic(pronoun, word, lemma, person, number):
    source = inventory("es-mx", lemma + "se", "verb")
    features = {"Person": person, "Number": number}
    start = len(pronoun) + 1
    pron = {"text": pronoun, "pos": "PRON", "dependency": "expl:pv", "head_start": start, "morphology": features}
    verb = {
        "text": word,
        "pos": "VERB",
        "lemma": lemma,
        "dependency": "root",
        "head_start": start,
        "morphology": features | {"VerbForm": "Fin"},
    }
    text, markup = f"{pronoun} {word}", f"{pronoun} [{word}](concept:word)"
    assert checked(source, markup, text, pron, verb)
    if pronoun == "se":
        assert checked(source, markup, text, dict(pron, morphology={"Person": person}), verb)
    assert not checked(source, f"[{word}](concept:word)", word, dict(verb, head_start=0))
    assert not checked(source, markup, text, pron, dict(verb, lemma="caminar"))
    assert not checked(source, markup, text, pron, dict(verb, morphology=features))
    assert not checked(source, markup, text, dict(pron, head_start=0), verb)
    assert not checked(source, markup, text, dict(pron, dependency="obj"), verb)
    assert not checked(source, markup, text, dict(pron, morphology=features | {"Person": "0"}), verb)
    assert not checked(source, markup, text, dict(pron, morphology=features | {"Number": "Dual"}), verb)
    assert not checked(source, markup, text, dict(pron, pos="DET"), verb)
    assert not checked(inventory("it", lemma + "se", "verb"), markup, text, pron, verb)
    assert not checked(inventory("es-mx", lemma + "se", "noun"), markup, text, pron, verb)


def test_spanish_pronominal_form_cannot_borrow_a_different_object_pronoun():
    source = inventory("es-mx", "levantarse", "verb")
    features = {"Person": "1", "Number": "Sing"}
    pron = {"text": "Te", "pos": "PRON", "dependency": "expl:pv", "head_start": 3, "morphology": features}
    verb = {
        "text": "levanto",
        "pos": "VERB",
        "lemma": "levantar",
        "dependency": "root",
        "head_start": 3,
        "morphology": features | {"VerbForm": "Fin"},
    }
    assert not checked(source, "Te [levanto](concept:word)", "Te levanto", pron, verb)


@pytest.mark.parametrize("lemma,word", [("employé", "employée"), ("professeur", "professeure"), ("cuisinier", "cuisinière")])
def test_french_occupation_agrees_with_feminine_noun(lemma, word):
    source = inventory("fr", "un " + lemma, "noun")
    token = {"text": word, "pos": "NOUN", "lemma": lemma, "morphology": {"Gender": "Fem", "Number": "Sing"}}
    markup = f"[{word}](concept:word)"
    assert checked(source, markup, word, token)
    assert not checked(source, markup, word, dict(token, morphology={"Number": "Sing"}))
    assert not checked(source, markup, word, dict(token, pos="ADJ"))


@pytest.mark.parametrize("word,features", [
    ("parlais", {"VerbForm": "Fin", "Tense": "Imp", "Person": "1", "Number": "Sing"}),
    ("parlé", {"VerbForm": "Part"}),
])
def test_french_stem_requires_lemma_and_matching_ending_in_morphology(word, features):
    source = inventory("fr", "parler", "verb", frame="<Words>" + word[4:])
    token = {"text": word, "lemma": "parler", "pos": "VERB", "morphology": features}
    inner = "[parl](concept:word)" + word[4:]
    markup = f"[{inner}](concept:form)"
    assert checked(source, markup, word, token)
    assert not checked(source, inner, word, token)
    assert not checked(source, markup, word, dict(token, lemma="partir"))
    assert not checked(source, markup, word, dict(token, morphology={"VerbForm": "Fin", "Tense": "Pres"}))


@pytest.mark.parametrize("prefix,clitic,pos,dep,noun,lemma,number", [
    ("au", "à", "ADP", "case", "café", "café", "Sing"),
    ("les", "le", "DET", "det", "livres", "livre", "Plur"),
])
def test_french_article_requires_attached_noun_with_matching_lemma(prefix, clitic, pos, dep, noun, lemma, number):
    offset = len(prefix) + 1
    article = AnalysisToken(text=prefix, start=0, end=len(prefix), pos=pos, lemma=clitic,
                            dependency=dep, head_start=offset, morphology={"Number": number})
    head = AnalysisToken(text=noun, start=offset, end=offset + len(noun), pos="NOUN", lemma=lemma,
                         morphology={"Number": number, "Gender": "Masc"})
    assert french_determined_noun(article, head, lemma)
    assert not french_determined_noun(article, head, "autre")
    assert not french_determined_noun(article.model_copy(update={"head_start": 0}), head, lemma)
    assert not french_determined_noun(article, head.model_copy(update={"morphology": {}}), lemma)


def test_french_reflexive_requires_a_matching_clitic_and_agreeing_auxiliary():
    source = inventory("fr", "se lever", "verb")
    clitic = {"text": "me", "pos": "PRON", "dependency": "obj", "head_start": 8, "morphology": {"Person": "1", "Number": "Sing"}}
    aux = {
        "text": "suis",
        "pos": "AUX",
        "lemma": "être",
        "dependency": "aux:tense",
        "head_start": 8,
        "morphology": {"VerbForm": "Fin", "Person": "1", "Number": "Sing"},
    }
    verb = {"text": "levé", "pos": "VERB", "lemma": "lever", "morphology": {"VerbForm": "Part"}}
    markup, text = "me suis [levé](concept:word)", "me suis levé"
    assert checked(source, markup, text, clitic, aux, verb)
    assert not checked(source, markup, text, dict(clitic, head_start=3), aux, verb)
    assert not checked(source, markup, text, clitic, dict(aux, lemma="avoir"), verb)
    assert not checked(source, markup, text, clitic, dict(aux, morphology=aux["morphology"] | {"Person": "3"}), verb)


@pytest.mark.parametrize("markup", ["[se prépare](concept:word)", "se [prépare](concept:word)"])
def test_french_finite_reflexive_span_checks_pronoun_attachment(markup):
    source = inventory("fr", "se préparer", "verb")
    person = {"Person": "3", "Number": "Sing"}
    clitic = {"text": "se", "pos": "PRON", "dependency": "obj", "head_start": 3, "morphology": {"Person": "3"}}
    verb = {"text": "prépare", "pos": "VERB", "lemma": "préparer", "morphology": person | {"VerbForm": "Fin"}}
    assert checked(source, markup, "se prépare", clitic, verb)
    assert not checked(source, markup, "se prépare", dict(clitic, dependency="nsubj"), verb)
    assert not checked(source, markup, "se prépare", dict(clitic, head_start=0), verb)
    assert not checked(source, markup, "se prépare", clitic, dict(verb, lemma="lever"))
