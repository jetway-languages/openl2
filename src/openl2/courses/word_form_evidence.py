"""Check source spellings against local analyzer evidence, independent of grammar licensing."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from .linguistic_analysis import AnalysisToken


def _dutch_e_form(stem: str) -> str:
    """Regular attributive -e: groot → grote, dik → dikke, klein → kleine."""
    if re.search(r"([aeou])\1[^aeiou]$", stem):
        return stem[:-2] + stem[-1] + "e"
    if re.search(r"(?:^|[^aeiou])[aeiou][^aeiouwy]$", stem):
        return stem + stem[-1] + "e"
    return stem + "e"


def _german_adjective_endings(case: str, number: str, gender: str) -> tuple[str, ...]:
    # Include weak as well as strong endings. Determiner choice and attachment
    # are independent checks on the surrounding noun phrase.
    if number == "Plur":
        return {"Nom": ("e", "en"), "Acc": ("e", "en"), "Dat": ("en",), "Gen": ("er", "en")}.get(case, ())
    if number != "Sing" or gender not in {"Masc", "Fem", "Neut"}:
        return ()
    if case == "Acc" and gender == "Masc":
        return ("en",)
    if case in {"Nom", "Acc"}:
        return {"Fem": ("e",), "Masc": ("er", "e"), "Neut": ("es", "e")}[gender]
    if case in {"Dat", "Gen"}:
        if gender == "Fem":
            return ("er", "en")
        return ("em", "en") if case == "Dat" else ("en",)
    return ()


def declension_evidence(token: AnalysisToken, language: str) -> bool:
    """The caller has checked the dictionary lemma and any declared part of speech."""
    stem, word = (token.lemma or "").lower(), token.text.lower()
    morph = token.morphology
    number, gender, case = (morph.get(k, "") for k in ("Number", "Gender", "Case"))
    if language == "es" and token.pos == "ADJ" and stem.endswith("o"):
        ending = {("Sing", "Fem"): "a", ("Plur", "Masc"): "os", ("Plur", "Fem"): "as"}.get((number, gender))
        return ending is not None and word == stem[:-1] + ending
    if language == "it" and token.pos in {"NOUN", "ADJ"}:
        if stem.endswith("e"):
            return token.pos == "ADJ" and number == "Plur" and word == stem[:-1] + "i"
        if stem.endswith("o"):
            ending = {("Sing", "Fem"): "a", ("Plur", "Masc"): "i", ("Plur", "Fem"): "e"}.get((number, gender))
            return ending is not None and word == stem[:-1] + ending
    if token.pos == "ADJ" and morph.get("Degree") == "Pos":
        if language == "nl":
            return "met-e" in (token.tag or "").split("|") and word == _dutch_e_form(stem)
        if language == "de":
            return token.dependency == "amod" and any(word == stem + ending for ending in _german_adjective_endings(case, number, gender))
    if language == "de" and token.pos == "NOUN" and number == "Sing":
        if case == "Gen" and gender in {"Masc", "Neut"} and word in {stem + "s", stem + "es"}:
            return True
        if case in {"Acc", "Dat", "Gen"} and gender == "Masc":
            return (stem.endswith("e") and word == stem + "n") or (stem.endswith(("ent", "ant", "ist")) and word == stem + "en")
    return False


def spanish_ordinal_evidence(token: AnalysisToken, lemmas: Collection[str], tokens: Sequence[AnalysisToken]) -> bool:
    """Primero and tercero lose -o before a masculine singular noun, as in primer piso."""
    lemma = (token.lemma or "").lower()
    masculine = {"Gender": "Masc", "Number": "Sing"}
    if not (
        lemma in {"primero", "tercero"} and lemma in lemmas and token.text.lower() == lemma[:-1]
        and token.pos == "ADJ" and token.dependency == "amod" and token.morphology.get("NumType") == "Ord"
        and masculine.items() <= token.morphology.items()
    ):
        return False
    return any(
        head.start == token.head_start and head.start >= token.end and head.pos == "NOUN"
        and masculine.items() <= head.morphology.items()
        for head in tokens
    )


def spanish_pronominal_evidence(head: AnalysisToken, citation: str, tokens: Sequence[AnalysisToken]) -> bool:
    """A Spanish pronominal infinitive such as levantarse can surface as me levanto."""
    lemma = (head.lemma or "").lower()
    if not (
        head.pos == "VERB" and head.morphology.get("VerbForm") == "Fin"
        and lemma.endswith(("ar", "er", "ir", "ír")) and citation.lower() == lemma + "se"
    ):
        return False
    person, number = (head.morphology.get(key) for key in ("Person", "Number"))
    clitic = {
        ("1", "Sing"): "me", ("2", "Sing"): "te", ("3", "Sing"): "se",
        ("1", "Plur"): "nos", ("2", "Plur"): "os", ("3", "Plur"): "se",
    }.get((person, number))
    return any(
        token.pos == "PRON" and token.text.lower() == clitic
        and token.dependency == "expl:pv" and token.head_start == head.start and token.end + 1 == head.start
        and token.morphology.get("Person") == person
        and (token.morphology.get("Number") == number or (clitic == "se" and "Number" not in token.morphology))
        for token in tokens
    )


def _dutch_verb_stem(infinitive: str) -> str:
    stem = infinitive.removesuffix("en")
    if re.search(r"([^aeiou])\1$", stem):
        return stem[:-1]
    if re.search(r"(?:^|[^aeiou])[aeou][^aeiou]$", stem):
        return stem[:-1] + stem[-2:]
    return stem


_ITALIAN_TENS = ("venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta")


def italian_cardinal_evidence(
    tokens: Sequence[AnalysisToken], lemmas: Collection[str], left: int, right: int
) -> bool:
    """Check an elided decade before anni or feminine uno in an hour expression."""
    for i, token in enumerate(tokens):
        if token.start != left:
            continue
        lemma = (token.lemma or "").lower()
        if lemma not in lemmas:
            return False
        word = token.text.lower().replace("’", "'")
        cardinal = token.pos == "NUM" and token.morphology.get("NumType") == "Card"
        if lemma in _ITALIAN_TENS and word == lemma[:-1] + "'" and right == token.end - 1:
            if not cardinal or token.dependency != "nummod" or i + 1 == len(tokens):
                return False
            years = tokens[i + 1]
            return (
                token.end == years.start == token.head_start
                and years.text.lower() == "anni"
                and years.lemma == "anno"
                and years.pos == "NOUN"
                and years.morphology.get("Number") == "Plur"
            )
        if lemma != "uno" or word != "una" or token.end != right:
            return False
        # A projected occurrence such as "una e mezza" can lose the article.
        # Require a local marker for a pronominal reading. A tagged cardinal stands alone.
        if cardinal:
            return True
        if not i:
            return False
        feminine = (
            token.pos == "PRON"
            and token.morphology.get("Gender") == "Fem"
            and token.morphology.get("Number") == "Sing"
        )
        marker = tokens[i - 1]
        if not feminine or marker.end != left or marker.head_start != left:
            return False
        return (marker.text.lower().replace("’", "'"), marker.lemma, marker.pos, marker.dependency) in {
            ("l'", "il", "DET", "det"),
            ("all'", "a", "ADP", "case"),
            ("dall'", "da", "ADP", "case"),
        }
    return False


def _italian_cardinal_stem(
    lemmas: Collection[str], lemma: str, prefix: str, stem: str, suffix: str
) -> bool:
    """Check one changed segment in a single analyzed Italian cardinal."""
    word = prefix + stem + suffix
    # In ventun anni the numeral can be shortened, with lemma ventuno.
    if lemma != word and not (word.endswith("un") and lemma == word + "o"):
        return False
    if stem == "millenovecent":
        # The final -o of cento elides before ottanta in years such as 1982.
        return (
            not prefix
            and "millenovecento" in lemmas
            and re.fullmatch(r"ottant(?:uno|otto|a(?:due|tré|quattro|cinque|sei|sette|nove)?)", suffix) is not None
        )
    if not suffix and stem == "tré" and "tre" in lemmas and prefix in {"duemila", "millenovecento"}:
        return True
    for ten in _ITALIAN_TENS:
        # The form of a decade inside a year obeys the same rules.
        for base in ("", "duemila", "millenovecent" if ten == "ottanta" else "millenovecento"):
            if stem == "tré" and not suffix and "tre" in lemmas and prefix == base + ten:
                return True
            if stem == "un" and not suffix and "uno" in lemmas and prefix == base + ten[:-1] and lemma == word + "o":
                return True
            if stem == ten[:-1] and ten in lemmas and prefix == base:
                return suffix in {"uno", "otto"} or (suffix == "un" and lemma == word + "o")
    return False


def annotated_stem_evidence(
    token: AnalysisToken,
    language: str,
    lemmas: Collection[str],
    left: int,
    right: int,
    pos: str | None,
) -> bool:
    """Require an exact lexical subspan and an independently analyzed inflected token."""
    if not (token.start <= left < right <= token.end and token.lemma):
        return False
    lemma, word = token.lemma.lower(), token.text.lower()
    prefix, stem, suffix = word[: left - token.start], word[left - token.start : right - token.start], word[right - token.start :]
    morph = token.morphology
    if language == "it" and token.pos == "NUM" and pos is None and morph.get("NumType") == "Card":
        return _italian_cardinal_stem(lemmas, lemma, prefix, stem, suffix)
    if language == "de" and token.pos == "NUM" and pos is None:
        # A cardinal eins loses its final s before und + tens, e.g. einunddreißig.
        return (
            "eins" in lemmas
            and morph.get("NumType") == "Card"
            and word == lemma
            and not prefix
            and stem == "ein"
            and re.fullmatch(r"und(?:zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig)", suffix) is not None
        )
    if language == "de" and token.pos == "NOUN" and pos in {None, "noun"}:
        return (
            lemma.casefold() in lemmas
            and morph.get("Number") == "Plur"
            and morph.get("Case") == "Dat"
            and not prefix
            and stem == lemma + "e"
            and suffix == "n"
        )
    if language != "nl" or token.pos != "VERB" or pos != "verb":
        return False
    if not lemma.endswith("en") or stem != _dutch_verb_stem(lemma):
        # Separable participles place ge between the particle and the stem.
        if not (prefix.endswith("ge") and len(prefix) > 2 and lemma.startswith(prefix[:-2])):
            return False
        lemma = lemma[len(prefix) - 2 :]
        if not lemma.endswith("en") or stem != _dutch_verb_stem(lemma):
            return False
        prefix = "ge"
    if lemma not in lemmas:
        return False
    ending = "t" if lemma[:-2].endswith(("t", "k", "f", "s", "ch", "p", "x")) else "d"
    if morph.get("VerbForm") == "Part":
        expected_prefix = "" if re.match(r"(?:be|ver|ont|her|ge).*?[aeiou]", lemma[:-2]) else "ge"
        return prefix == expected_prefix and suffix == ("" if stem.endswith(ending) else ending)
    if prefix or morph.get("VerbForm") != "Fin":
        return False
    if morph.get("Tense") == "Pres":
        return morph.get("Number") == "Sing" and not stem.endswith("t") and suffix == "t"
    if morph.get("Tense") == "Past":
        return suffix == {"Sing": ending + "e", "Plur": ending + "en"}.get(morph.get("Number"))
    return False


def separable_evidence(
    head: AnalysisToken,
    particle: AnalysisToken,
    lemmas: Collection[str],
) -> bool:
    """Some analyzers include the particle in the finite head's lemma, others omit it."""
    if not (
        head.pos == "VERB"
        and head.lemma
        and head.morphology.get("VerbForm") == "Fin"
        and particle.dependency == "compound:prt"
        and particle.head_start == head.start
    ):
        return False
    prefix, lemma = particle.text.casefold(), head.lemma.casefold()
    return prefix + lemma in lemmas or (lemma in lemmas and lemma.startswith(prefix) and len(lemma) > len(prefix))


def verb_phrase_evidence(
    tokens: list[AnalysisToken],
    language: str,
    citation: str,
    start: int,
    end: int,
    *,
    projected_reflexive: bool = False,
) -> bool:
    """Verify a finite verb and its attested reflexive or fixed object."""
    head = next((t for t in tokens if t.start == start), None)
    if not (head and head.pos == "VERB" and head.lemma and head.morphology.get("VerbForm") == "Fin"):
        return False
    if language == "de" and head.end == end and citation.casefold() == "sich " + head.lemma.casefold():
        return projected_reflexive or any(
            t.head_start == head.start
            and t.pos == "PRON"
            and t.morphology.get("Reflex") == "Yes"
            and t.dependency in {"obj", "iobj", "expl:pv"}
            for t in tokens
        )
    if language == "it":
        return any(
            t.head_start == head.start
            and t.pos == "NOUN"
            and t.dependency == "obj"
            and t.start == head.end + 1
            and t.end == end
            and citation.casefold() == head.lemma.casefold() + " " + t.text.casefold()
            for t in tokens
        )
    return False
