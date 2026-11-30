"""Interpret unambiguous Spanish morphology without changing saved parser facts."""

from .linguistic_analysis import LinguisticAnalysis


def spanish_interpretation(analysis: LinguisticAnalysis) -> LinguisticAnalysis:
    """Recover indicative morphology on two unambiguous regular endings."""
    if analysis.analyzer is None or analysis.analyzer.engine != "stanza":
        return analysis
    tokens = list(analysis.tokens)
    changed = False
    for index, token in enumerate(tokens):
        lemma = (token.lemma or "").casefold()
        form = token.text.casefold()
        if token.pos not in {"VERB", "AUX"}:
            continue
        if (
            token.morphology.get("Mood") == "Sub"
            and token.morphology.get("Tense") == "Imp"
            and lemma.endswith("ar")
            and form == lemma[:-2] + "ábamos"
        ):
            tense = "Imp"
        elif (
            token.morphology.get("Tense") == "Pres"
            and lemma.endswith(("ar", "er", "ir", "ír"))
            and form == lemma + "emos"
        ):
            tense = "Fut"
        else:
            continue
        tokens[index] = token.model_copy(update={"morphology": {
            **token.morphology, "Tense": tense, "Mood": "Ind", "Person": "1", "Number": "Plur", "VerbForm": "Fin",
        }})
        changed = True
    return analysis.model_copy(update={"tokens": tokens}) if changed else analysis
