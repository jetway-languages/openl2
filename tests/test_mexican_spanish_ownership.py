from pathlib import Path

from openl2.courses.annotation_validation import validate_annotation
from openl2.courses.libraries import load_library
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis


def test_nominal_complement_alone_does_not_teach_possession():
    _, source = load_library(Path(__file__).resolve().parents[1] / "libraries/es-mx")
    inventory = source.compile()
    refs = {
        item.authoring_id: f"concept:{skill.key}.{item.key}"
        for skill in inventory.skills for item in skill.concepts
    }
    ownership = refs["de-pertenencia"]
    complement = refs["de-complemento-nominal"]

    def matches(head, dependent, pos, role):
        text = f"{head} de {dependent}"
        offset = len(head) + 4
        analysis = LinguisticAnalysis(text=text, tokens=[
            AnalysisToken(text=head, start=0, end=len(head), pos="NOUN", dependency="root", head_start=0),
            AnalysisToken(text="de", start=offset - 3, end=offset - 1, pos="ADP", dependency="case", head_start=offset),
            AnalysisToken(text=dependent, start=offset, end=len(text), pos=pos, dependency="nmod", head_start=0),
        ])
        result = validate_annotation(
            inventory, f"[{text}]({role})", analysis=analysis,
            prepared={ownership, complement}, previously_taught={ownership, complement},
        )
        return {match.concept_ref for match in result.dependency_matches}

    assert ownership in matches("tía", "Ana", "PROPN", ownership)
    assert complement in matches("vaso", "agua", "NOUN", complement)
    boarding_pass = next(f"concept:{item.key}" for item in inventory.concepts
                         if item.authoring_id == "tarjeta-de-embarque")
    assert ownership not in matches("tarjeta", "embarque", "NOUN", boarding_pass)
