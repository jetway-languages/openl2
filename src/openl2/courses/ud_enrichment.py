"""Language-level derived UD v2 features and tiered closure relation sets.

These helpers compute small, universal linguistic facts directly from a
LinguisticAnalysis without mutating saved token predictions or requiring
per-course YAML wrapper plumbing.
"""

from __future__ import annotations

import re

from .linguistic_analysis import LinguisticAnalysis

# Default tiered UD v2 relation split. Can be calibrated from empirical surveys.
UD_PERIPHERAL_RELATIONS: frozenset[str] = frozenset({
    "punct",
    "root",
    "discourse",
    "vocative",
    "parataxis",
    "flat",
    "fixed",
    "goeswith",
    "reparandum",
    "list",
})

UD_CORE_RELATIONS: frozenset[str] = frozenset({
    "nsubj",
    "csubj",
    "obj",
    "iobj",
    "obl",
    "xcomp",
    "ccomp",
    "advcl",
    "acl",
    "aux",
    "cop",
    "det",
    "amod",
    "advmod",
    "case",
    "mark",
    "cc",
    "conj",
    "compound",
    "compound:prt",
    "expl",
    "nummod",
    "nmod",
    "appos",
})

_DISJUNCTIVE_CC: frozenset[str] = frozenset({"or", "nor", "oder", "ou", "o", "of"})
_VOWEL_SOUND_EXCEPTIONS: tuple[str, ...] = (
    "honest",
    "honor",
    "honour",
    "hour",
    "heir",
    "herb",
)
_CONSONANT_SOUND_EXCEPTIONS: tuple[str, ...] = (
    "uni",
    "use",
    "user",
    "usual",
    "utensil",
    "util",
    "euro",
    "eul",
    "one",
    "once",
    "ouija",
    "ubi",
    "ukulele",
)


def base_ud_relation(label: str | None) -> str:
    """Return the canonical UD base relation (preserving compound:prt)."""
    if not label:
        return ""
    lowered = label.strip().lower()
    if lowered == "compound:prt":
        return lowered
    return lowered.split(":", 1)[0]


def is_peripheral_ud_relation(label: str | None, peripheral: frozenset[str] = UD_PERIPHERAL_RELATIONS) -> bool:
    """Return True when a UD relation is exempt from strict syntactic edge closure."""
    if not label:
        return False
    lowered = label.strip().lower()
    return lowered in peripheral or base_ud_relation(lowered) in peripheral


def dependency_children(analysis: LinguisticAnalysis) -> dict[int, list[int]]:
    """Map token index -> list of non-punctuation dependent token indices."""
    by_offset = {token.start: index for index, token in enumerate(analysis.tokens)}
    children: dict[int, list[int]] = {}
    for index, token in enumerate(analysis.tokens):
        parent = by_offset.get(token.head_start)
        if parent is not None and parent != index and token.pos != "PUNCT":
            children.setdefault(parent, []).append(index)
    return children


def dependency_subtree(analysis: LinguisticAnalysis, head_index: int, children: dict[int, list[int]] | None = None) -> list[int]:
    """Return sorted token indices in the non-punctuation UD subtree rooted at head_index."""
    graph = dependency_children(analysis) if children is None else children
    found: set[int] = set()
    pending = [head_index]
    while pending:
        node = pending.pop()
        if node not in found:
            found.add(node)
            pending.extend(graph.get(node, ()))
    return sorted(found)


def effective_number(analysis: LinguisticAnalysis, token_index: int, children: dict[int, list[int]] | None = None) -> str | None:
    """Resolve effective grammatical number for agreement checks.

    Additive nominal coordination (e.g. 'Anna and Ben') resolves to 'Plur'
    even when the UD head token is singular. Proper nouns without explicit
    Number morphology default to 'Sing'.
    """
    tokens = analysis.tokens
    token = tokens[token_index]
    graph = dependency_children(analysis) if children is None else children
    direct = graph.get(token_index, ())
    conj_children = [idx for idx in direct if base_ud_relation(tokens[idx].dependency) == "conj"]
    if conj_children and token.pos in {"NOUN", "PROPN", "PRON"}:
        # Check for a disjunctive coordinator ('or', 'oder', 'ou') on either the head or conjunct.
        cc_words = {
            tokens[idx].text.casefold()
            for parent in (token_index, *conj_children)
            for idx in graph.get(parent, ())
            if base_ud_relation(tokens[idx].dependency) == "cc"
        }
        if cc_words and cc_words.isdisjoint(_DISJUNCTIVE_CC):
            return "Plur"
        if not cc_words:
            # Asyndetic coordination (e.g. "Anna, Ben") still coordinates multiple nominals.
            return "Plur"
    # Partitive quantifiers ("some of the pens", "all of the bags", "a lot of apples")
    # inherit effective agreement number from their 'of <NOUN>' nmod complement.
    if token.lemma and token.lemma.casefold() in {
        "some",
        "all",
        "most",
        "many",
        "few",
        "several",
        "both",
        "none",
        "half",
        "lot",
    }:
        for idx in direct:
            if base_ud_relation(tokens[idx].dependency) == "nmod":
                nmod_num = tokens[idx].morphology.get("Number")
                if nmod_num:
                    return nmod_num
    number = token.morphology.get("Number")
    if number:
        return number
    if token.pos == "PRON" and token.morphology.get("PronType") == "Rel":
        # Relative pronoun subject (e.g. French 'qui' in 'Le train qui arrive')
        # inherits effective_number from its antecedent noun head.
        idx_by_start = {t.start: idx for idx, t in enumerate(tokens)}
        verb_idx = idx_by_start.get(token.head_start)
        if verb_idx is not None and verb_idx != token_index:
            ant_idx = idx_by_start.get(tokens[verb_idx].head_start)
            if ant_idx is not None and ant_idx != verb_idx:
                ant_num = tokens[ant_idx].morphology.get("Number")
                if ant_num:
                    return ant_num
    if token.pos == "PRON":
        # Languages whose UD treebank omits Number on personal/demonstrative pronouns (e.g. Dutch Alpino/LassySmall).
        low = token.text.casefold()
        if low in {"ik", "jij", "u", "hij", "het", "dit", "dat", "mij", "me", "hem", "haar"}:
            return "Sing"
        if low in {"wij", "we", "jullie", "ons", "hen", "hun"}:
            return "Plur"
        if low in {"zij", "ze", "je"}:
            idx_by_start = {t.start: idx for idx, t in enumerate(tokens)}
            head_idx = idx_by_start.get(token.head_start)
            if head_idx is not None and head_idx != token_index:
                head_num = tokens[head_idx].morphology.get("Number")
                if head_num:
                    return head_num
                for c_idx in graph.get(head_idx, ()):
                    if tokens[c_idx].pos == "AUX" and base_ud_relation(tokens[c_idx].dependency) in {"cop", "aux", "aux:pass"}:
                        aux_num = tokens[c_idx].morphology.get("Number")
                        if aux_num:
                            return aux_num
    if token.pos in {"PROPN", "NUM"}:
        return "Sing"
    return None


def effective_person(analysis: LinguisticAnalysis, token_index: int) -> str | None:
    """Resolve effective grammatical person; nominals and non-personal pronouns default to '3'."""
    token = analysis.tokens[token_index]
    if token.pos == "PRON" and token.morphology.get("Poss") == "Yes":
        return "3"
    person = token.morphology.get("Person")
    if person:
        return person
    if token.pos in {"NOUN", "PROPN", "NUM"}:
        return "3"
    if token.pos == "ADJ" and base_ud_relation(token.dependency) in {"nsubj", "nsubj:pass"}:
        return "3"
    if token.pos == "PRON" and token.morphology.get("PronType") in {
        "Dem",
        "Ind",
        "Int",
        "Rel",
        "Tot",
        "Neg",
    }:
        return "3"
    return None


def overt_subject_person(
    analysis: LinguisticAnalysis,
    token_index: int,
    children: dict[int, list[int]] | None = None,
) -> str | None:
    """Find person evidence from an overt subject, including a shared conjunct subject."""
    graph = dependency_children(analysis) if children is None else children
    by_offset = {token.start: index for index, token in enumerate(analysis.tokens)}
    visited = set()
    while token_index not in visited:
        visited.add(token_index)
        subjects = [
            index for index in graph.get(token_index, ())
            if base_ud_relation(analysis.tokens[index].dependency) == "nsubj"
        ]
        if subjects:
            people = {effective_person(analysis, index) for index in subjects}
            return next(iter(people)) if len(people) == 1 else None
        token = analysis.tokens[token_index]
        if base_ud_relation(token.dependency) not in {"conj", "cop", "aux"}:
            return None
        parent = by_offset.get(token.head_start)
        if parent is None:
            return None
        token_index = parent
    return None


def english_initial_sound(word: str) -> str | None:
    """Classify the English initial sound of a surface word as 'vowel' or 'consonant'."""
    cleaned = re.sub(r"^[^A-Za-z]+", "", word).casefold()
    if not cleaned:
        return None
    if any(cleaned.startswith(prefix) for prefix in _VOWEL_SOUND_EXCEPTIONS):
        return "vowel"
    if any(cleaned.startswith(prefix) for prefix in _CONSONANT_SOUND_EXCEPTIONS):
        return "consonant"
    return "vowel" if cleaned[0] in "aeiou" else "consonant"


def effective_initial_sound(
    analysis: LinguisticAnalysis,
    token_index: int,
    children: dict[int, list[int]] | None = None,
    *,
    language: str = "en",
) -> str | None:
    """Resolve initial_sound on the leftmost pre-nominal modifier (or head) of a nominal."""
    tokens = analysis.tokens
    token = tokens[token_index]
    graph = dependency_children(analysis) if children is None else children
    # Only walk pre-nominal modifiers (amod, compound, nummod, advmod) that precede
    # the head, so copular predicates like "Is this a computer?" do not pick up "Is",
    # and coordinated NPs like "and a small coffee" pick up "small", not "and".
    np_mod_rels = {"amod", "compound", "nummod", "advmod"}
    found = {token_index}
    pending = [
        idx
        for idx in graph.get(token_index, ())
        if idx < token_index and base_ud_relation(tokens[idx].dependency) in np_mod_rels
    ]
    while pending:
        node = pending.pop()
        if node not in found:
            found.add(node)
            for child in graph.get(node, ()):
                if child < token_index and base_ud_relation(tokens[child].dependency) in np_mod_rels:
                    pending.append(child)
    target = tokens[min(found)]
    explicit = target.morphology.get("InitialSound")
    if explicit:
        return explicit.casefold()
    if language.split("-")[0] == "en":
        return english_initial_sound(target.text)
    return None


def derived_token_feature(
    analysis: LinguisticAnalysis,
    token_index: int,
    feature: str,
    children: dict[int, list[int]] | None = None,
    *,
    language: str = "en",
) -> str | None:
    """Look up a derived UD feature on a dependency head."""
    if feature == "effective_number":
        return effective_number(analysis, token_index, children)
    if feature == "effective_person":
        return effective_person(analysis, token_index)
    if feature == "effective_person_number":
        # Keep alternatives paired. Independent Person and Number lists would
        # admit their entire cross product. A partial reading such as "2" must
        # be explicitly allowed alongside complete readings such as "2Sing".
        person = effective_person(analysis, token_index)
        number = effective_number(analysis, token_index, children)
        return f"{person or ''}{number or ''}" or None
    if feature == "overt_subject_person":
        return overt_subject_person(analysis, token_index, children)
    if feature == "initial_sound":
        return effective_initial_sound(analysis, token_index, children, language=language)
    return None
