from __future__ import annotations


ALLOWED_HOMOGRAPH_OVERLAPS: dict[str, set[tuple[str, str, str]]] = {
    "fr": {
        ("nous", "Pronoms sujets", "Pronoms personnels compléments"),
        ("vous", "Pronoms sujets", "Pronoms personnels compléments"),
        ("le", "Articles définis et indéfinis", "Pronoms personnels compléments"),
        ("la", "Articles définis et indéfinis", "Pronoms personnels compléments"),
        ("l'", "Articles définis et indéfinis", "Pronoms personnels compléments"),
        ("les", "Articles définis et indéfinis", "Pronoms personnels compléments"),
        ("leur", "Déterminants possessifs", "Pronoms personnels compléments"),
    },
    "de": {
        ("deutsch", "Sprachen benennen", "Nationalitäten benennen"),
        ("französisch", "Sprachen benennen", "Nationalitäten benennen"),
        ("spanisch", "Sprachen benennen", "Nationalitäten benennen"),
        ("ihr", "Personalpronomen", "Possessivbegleiter"),
    },
    "en": {
        ("french", "Languages", "Nationalities"),
        ("german", "Languages", "Nationalities"),
        ("spanish", "Languages", "Nationalities"),
        ("italian", "Languages", "Nationalities"),
    },
}


def is_allowed_homograph_overlap(language: str | None, concept: str, left_skill: str, right_skill: str) -> bool:
    if not language:
        return False

    allowed = ALLOWED_HOMOGRAPH_OVERLAPS.get(language.lower(), set())
    normalized_concept = concept.strip().lower()
    pair = (normalized_concept, left_skill, right_skill)
    reverse_pair = (normalized_concept, right_skill, left_skill)
    return pair in allowed or reverse_pair in allowed
