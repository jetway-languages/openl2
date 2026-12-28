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


def _french_declension(stem: str, word: str, pos: str, gender: str, number: str) -> bool:
    if pos not in {"ADJ", "NOUN"} or gender not in {"Masc", "Fem"} or number not in {"Sing", "Plur"}:
        return False
    if pos == "NOUN":
        # Occupational nouns with a productive feminine, e.g. employé, cuisinier.
        if gender != "Fem" or stem not in {"employé", "professeur", "cuisinier"}:
            return False
        base = "cuisinière" if stem == "cuisinier" else stem + "e"
    elif gender == "Fem":
        special = {"beau": "belle", "nouveau": "nouvelle", "cher": "chère"}
        base = special.get(stem, stem if stem.endswith("e") else stem + "e")
    else:
        base = stem
    return word == base + ("s" if number == "Plur" else "")


def french_determined_noun(
    article: AnalysisToken, noun: AnalysisToken, citation_head: str
) -> bool:
    """An explicitly annotated article precedes its own lexical head."""
    base = citation_head.casefold()
    if (
        noun.pos != "NOUN" or (noun.lemma or "").casefold() != base
        or article.head_start != noun.start or article.end + 1 != noun.start
    ):
        return False
    if article.pos == "ADP" and article.dependency == "case" and article.text.casefold() == "au":
        return (
            article.lemma == "à" and noun.text.casefold() == base
            and noun.morphology.get("Gender") == "Masc" and noun.morphology.get("Number") == "Sing"
        )
    return (
        article.pos == "DET" and article.dependency == "det" and article.text.casefold() == "les"
        and article.morphology.get("Number") == noun.morphology.get("Number") == "Plur"
        and noun.text.casefold() == base + "s"
    )


def _french_pronominal(tokens: Sequence[AnalysisToken], citation: str, start: int, end: int) -> bool:
    # The lexical span may include the clitic (se prépare) or just the
    # predicate (me [prépare], me suis [levé]).
    head = next((t for t in tokens if t.end == end and t.pos == "VERB"), None)
    if not head or not head.lemma or citation.casefold() != "se " + head.lemma.casefold():
        return False
    finite = head
    if head.morphology.get("VerbForm") == "Part":
        aux = next((t for t in tokens if t.pos == "AUX" and t.lemma == "être"
                    and t.dependency in {"aux", "aux:tense"} and t.head_start == head.start
                    and t.end + 1 == head.start), None)
        if not aux:
            return False
        finite = aux
    if finite.morphology.get("VerbForm") != "Fin":
        return False
    person, number = (finite.morphology.get(k) for k in ("Person", "Number"))
    pronouns = {
        ("1", "Sing"): {"me", "m'"}, ("2", "Sing"): {"te", "t'"},
        ("1", "Plur"): {"nous"}, ("2", "Plur"): {"vous"},
        ("3", "Sing"): {"se", "s'"}, ("3", "Plur"): {"se", "s'"},
    }.get((person, number), set())
    for clitic in tokens:
        word = clitic.text.casefold().replace("’", "'")
        if (
            word in pronouns and clitic.pos == "PRON" and clitic.head_start == head.start
            and clitic.dependency in {"obj", "iobj", "expl:pv", "expl:pass"}
            and clitic.morphology.get("Person") == person
            and clitic.morphology.get("Number", number) == number
            and clitic.end + (0 if word.endswith("'") else 1) == finite.start
            and (start == head.start or (finite is head and start == clitic.start))
        ):
            return True
    return False


def declension_evidence(token: AnalysisToken, language: str) -> bool:
    """The caller has checked the dictionary lemma and any declared part of speech."""
    stem, word = (token.lemma or "").lower(), token.text.lower()
    morph = token.morphology
    number, gender, case = (morph.get(k, "") for k in ("Number", "Gender", "Case"))
    if language == "fr":
        return _french_declension(stem, word, token.pos, gender, number)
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


def portuguese_agreement_evidence(token: AnalysisToken, pos: str | None, *, person_noun: bool) -> bool:
    """Check spelling after lemma identity. Agreement with a head is a separate grammar check."""
    lemma, word = (token.lemma or "").casefold(), token.text.casefold()
    gender = token.morphology.get("Gender")
    number = token.morphology.get("Number")
    if pos == "numeral" and token.pos == "NUM":
        # Portuguese UD often supplies only NumType on cardinals.
        if token.morphology.get("NumType") != "Card" or gender == "Masc" or number == "Sing":
            return False
        return (lemma == "dois" and word == "duas") or (lemma.endswith("entos") and word == lemma[:-2] + "as")
    if number not in {"Sing", "Plur"}:
        return False
    if pos == "verb" and token.pos in {"VERB", "AUX"} and token.morphology.get("VerbForm") == "Inf":
        # In the personal infinitive the stress moves in saírem but not sairmos.
        person = token.morphology.get("Person")
        if number != "Plur" or person not in {"1", "3"} or not lemma.endswith("r"):
            return False
        stem = "por" if lemma == "pôr" else lemma
        if person == "1":
            return word == stem + "mos"
        if re.search(r"(?:a|[^gq]u)ir$", stem):
            stem = stem[:-2] + "ír"
        return word == stem + "em"
    ending = "s" if number == "Plur" else ""
    if pos == "noun" and token.pos == "NOUN" and person_noun and gender == "Fem":
        if lemma.endswith("or"):
            return word == lemma + "a" + ending
        return lemma.endswith("o") and word == lemma[:-1] + "a" + ending
    if pos == "determiner" and (
        token.pos == "DET" or (token.pos == "PRON" and lemma in {"esse", "este", "aquele", "outro", "todo"})
    ):
        feminine = {
            "meu": "minha", "seu": "sua", "teu": "tua", "esse": "essa", "este": "esta", "aquele": "aquela",
            "algum": "alguma", "nenhum": "nenhuma",
        }
    elif pos == "adjective" and (token.pos == "ADJ" or (token.pos == "DET" and lemma == "mesmo")):
        if number == "Plur" and lemma.endswith(("al", "ul")):
            return word == lemma[:-1] + "is"
        if number == "Plur" and lemma.endswith("il"):
            # The stress stays on the stem in fácil → fáceis, on the ending in gentil → gentis.
            return word == (lemma[:-2] + "eis" if re.search("[áéíóú]", lemma) else lemma[:-1] + "s")
        feminine = {"bom": "boa", "mau": "má", "cru": "crua"}
    else:
        return False
    if gender == "Fem" and (lemma.endswith("o") or lemma in feminine):
        return word == feminine.get(lemma, lemma[:-1] + "a") + ending
    if number == "Plur" and lemma.endswith("m"):
        return word == lemma[:-1] + "ns"
    return number == "Plur" and (gender == "Masc" or lemma.endswith("e")) and word == lemma + ending


def portuguese_feminine_modifier(
    noun: AnalysisToken, adjective: AnalysisToken, citation: str,
) -> bool | None:
    """Check regular feminine -as inside a two-word noun, e.g. tarefas domésticas.

    UD uses the masculine singular lemma doméstico. Compare the feminine
    spelling in the citation separately from that lemma. Return None for
    other patterns so the ordinary lexical checks still apply.
    """
    words = citation.casefold().split()
    if not (
        len(words) == 2 and words[1].endswith("a")
        and noun.pos == "NOUN" and adjective.pos == "ADJ"
        and noun.text.casefold() == words[0] + "s"
    ):
        return None
    return (
        (noun.lemma or "").casefold() == words[0]
        and (adjective.lemma or "").casefold() in {words[1], words[1][:-1] + "o"}
        and adjective.text.casefold() == words[1] + "s"
        and adjective.dependency == "amod" and adjective.head_start == noun.start
        and all(t.morphology.get("Number") == "Plur" and t.morphology.get("Gender") == "Fem"
                for t in (noun, adjective))
    )


def _pronominal_requirement(head: AnalysisToken, predicate: AnalysisToken, tokens: Sequence[AnalysisToken]) -> bool:
    """Para se candidatar, é preciso estudar has a generic subject in both clauses."""
    if predicate.pos != "ADJ" or predicate.text.casefold() not in {"preciso", "necessário"}:
        return False
    if any(t.head_start in {head.start, predicate.start} and t.dependency.startswith("nsubj") for t in tokens):
        return False
    if not any(
        t.head_start == predicate.start and t.dependency == "cop" and t.lemma == "ser"
        and t.text.casefold() == "é" and head.end < t.start < predicate.start for t in tokens
    ) or not any(
        t.head_start == predicate.start and t.dependency == "csubj" and t.morphology.get("VerbForm") == "Inf"
        and t.start > predicate.end for t in tokens
    ):
        return False
    # A generic subject cannot identify a reflexive from an ambiguous
    # object. Require the explicit pronominal label and attached purpose marker.
    return any(
        clitic.head_start == head.start and clitic.dependency == "expl:pv" and clitic.pos == "PRON"
        and clitic.text.casefold() == "se" and clitic.end + 1 == head.start
        and clitic.morphology.get("Person", "3") == "3"
        and any(
            t.head_start == head.start and t.dependency == "mark" and t.text.casefold() == "para"
            and t.end + 1 == clitic.start for t in tokens
        ) for clitic in tokens
    )


def portuguese_pronominal_head(head: AnalysisToken, citation: str, tokens: Sequence[AnalysisToken]) -> bool:
    """Identify a split -se citation. Finite morphology still needs its own license."""
    lemma = (head.lemma or "").casefold()
    finite = head.morphology.get("VerbForm") == "Fin"
    if not (
        head.pos == "VERB" and lemma.endswith(("ar", "er", "ir", "or", "ôr"))
        and citation.casefold() == lemma + "-se"
        and (finite or (head.morphology.get("VerbForm") == "Inf" and lemma == head.text.casefold()))
    ):
        return False
    predicate = head
    if finite:
        # In "ela se adaptou", both the subject and clitic belong to
        # the verb. Do not infer a reflexive from an impersonal se.
        subjects = [t for t in tokens if t.head_start == head.start and t.dependency == "nsubj"]
        if len(subjects) != 1 or subjects[0].end >= head.start:
            return False
        subject = subjects[0]
        if subject.pos == "PRON":
            if any(key not in subject.morphology for key in ("Person", "Number")):
                return False
        elif subject.pos in {"NOUN", "PROPN"}:
            # O filme se passa aqui. Nouns have no explicit person. Demand
            # third-person agreement and the specific pronominal edge so
            # that a passive or an unspecified se cannot license a citation.
            if not (
                subject.morphology.get("Number") in {"Sing", "Plur"}
                and head.morphology.get("Person") == "3"
                and any(
                    t.head_start == head.start and t.dependency == "expl:pv"
                    and t.text.casefold() == "se" and subject.end < t.start and t.end + 1 == head.start
                    for t in tokens
                )
            ):
                return False
        else:
            return False
    elif head.dependency == "advcl":
        parent = next((t for t in tokens if t.start == head.head_start), None)
        if parent and _pronominal_requirement(head, parent, tokens):
            return True
        # In "consigo voltar sem me perder", the understood subject of
        # perder is the mover. Require the intransitive reading and an
        # attached sem. A purpose clause can have a different subject.
        motion = parent
        if not (
            motion and motion.pos == "VERB"
            and motion.lemma in {"andar", "caminhar", "chegar", "entrar", "ir", "sair", "voltar"}
            and any(
                t.head_start == head.start and t.dependency == "mark" and t.text.casefold() == "sem"
                and motion.end < t.start < head.start for t in tokens
            )
            and not any(
                (t.head_start == head.start and t.dependency.startswith("nsubj"))
                or (t.head_start == motion.start and t.dependency in {"obj", "iobj", "ccomp", "xcomp"})
                for t in tokens
            )
        ):
            return False
        predicate = motion
    if predicate.morphology.get("VerbForm") == "Inf" and predicate.dependency == "xcomp":
        # Only subject control. In "mandei o João se vestir" the matrix
        # subject cannot establish the person of the reflexive.
        parent = next((token for token in tokens if token.start == predicate.head_start), None)
        if not (
            parent and parent.pos in {"VERB", "AUX"} and parent.end < predicate.start
            and parent.lemma in {"poder", "querer", "dever", "conseguir", "precisar", "pretender", "tentar"}
            and not any(t.head_start == predicate.start and t.dependency == "nsubj" for t in tokens)
        ):
            return False
        predicate = parent
    if predicate.morphology.get("VerbForm") == "Fin":
        controller = predicate
    elif predicate.morphology.get("VerbForm") == "Inf":
        # In "vou (tentar) me organizar" UD attaches the finite future
        # auxiliary to the infinitive that carries the subject.
        auxiliaries = [
            t for t in tokens if t.head_start == predicate.start and t.dependency == "aux"
            and t.pos == "AUX" and t.lemma == "ir" and t.morphology.get("VerbForm") == "Fin"
            and t.end < predicate.start
        ]
        if len(auxiliaries) != 1:
            return False
        controller = auxiliaries[0]
    else:
        return False
    person, number = (controller.morphology.get(key) for key in ("Person", "Number"))
    for subject in tokens:
        if subject.head_start != predicate.start or subject.dependency != "nsubj":
            continue
        if subject.morphology.get("Person", person) != person or subject.morphology.get("Number", number) != number:
            return False
    clitic = {
        ("1", "Sing"): "me", ("2", "Sing"): "te", ("3", "Sing"): "se",
        ("1", "Plur"): "nos", ("2", "Plur"): "vos", ("3", "Plur"): "se",
    }.get((person, number))
    return any(
        token.pos == "PRON" and token.text.casefold() == clitic
        and token.head_start == head.start and token.dependency in {"expl", "expl:pv", "obj"}
        and token.end + 1 == head.start and (finite or controller.end < token.start)
        and token.morphology.get("Person", person) == person
        and token.morphology.get("Number", number) == number
        for token in tokens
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
    if language == "fr" and token.pos == "VERB" and pos in {None, "verb"}:
        if prefix or lemma not in lemmas or lemma != stem + "er":
            return False
        if morph.get("VerbForm") == "Part":
            return suffix in {"é", "ée", "és", "ées"}
        if morph.get("VerbForm") == "Fin" and morph.get("Tense") == "Imp":
            endings = {
                ("1", "Sing"): "ais", ("2", "Sing"): "ais", ("3", "Sing"): "ait",
                ("1", "Plur"): "ions", ("2", "Plur"): "iez", ("3", "Plur"): "aient",
            }
            return suffix == endings.get((morph.get("Person"), morph.get("Number")))
        return False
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
    if language == "fr":
        return _french_pronominal(tokens, citation, start, end)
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
