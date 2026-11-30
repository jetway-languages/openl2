from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from openl2.courses.annotation_matches import annotation_gaps, unannotated_content_spans
from openl2.courses.concept_occurrences import ConceptOccurrence
from openl2.courses.task_material_text import parse_annotated_text
from test_task_material_constraints import issues_for, make_course


@pytest.mark.parametrize("bare_verb", [False, True])
def test_overlapping_occurrences_cover_fixed_words_but_not_bare_fillers(bare_verb: bool) -> None:
    verb = "ontbijt" if bare_verb else "[ontbijt](concept:verb)"
    nodes = parse_annotated_text(f"Hoe laat {verb} [je](concept:subject)?")
    catalog = {
        "concept:question": {"concept": "hoe laat <persoonsvorm> <onderwerp>"},
        "concept:form": {"concept": "<werkwoordstam> jij/je"},
        "concept:verb": {"concept": "ontbijten"},
        "concept:subject": {"concept": "jij/je"},
        "concept:when": {"concept": "hoe laat"},
        "concept:breakfast": {"concept": "ontbijt"},
    }
    occurrences = [ConceptOccurrence.model_validate(value) for value in [
        {"concept_ref": "concept:question", "segments": [{"start": 0, "end": 19, "text": "Hoe laat ontbijt je"}]},
        {"concept_ref": "concept:form", "segments": [{"start": 9, "end": 19, "text": "ontbijt je"}]},
    ]]
    gaps = unannotated_content_spans(nodes, catalog, concept_occurrences=occurrences)
    assert [(gap.text, gap.start, gap.end) for gap in gaps] == ([("ontbijt", 9, 16)] if bare_verb else [])
    assert [gap.text for gap in annotation_gaps(nodes, catalog, concept_occurrences=occurrences)] == (["ontbijt"] if bare_verb else [])


def test_stale_or_unknown_occurrence_does_not_supply_coverage() -> None:
    nodes = parse_annotated_text("Hoe laat [ontbijt](concept:verb) [je](concept:subject)?")
    catalog = {"concept:question": {"concept": "hoe laat <verb> <subject>"}}
    for ref, text in [("concept:question", "Hoe laat werken zij"), ("concept:unknown", "Hoe laat ontbijt je")]:
        occurrence = ConceptOccurrence(concept_ref=ref, segments=[{"start": 0, "end": 19, "text": text}])
        assert [gap.text for gap in unannotated_content_spans(nodes, catalog, concept_occurrences=[occurrence])] == ["Hoe laat"]


@pytest.mark.parametrize(("text", "expected"), [
    ("[Hello](concept:hello), unfamiliar inflections 42!", ["unfamiliar inflections 42"]),
    ("[Hello](concept:hello), — … !", []),
    ("[Hello](concept:hello) $4 → café", ["$4 → café"]),
    ("[你好](concept:hello)朋友。", ["朋友"]),
    ("[Hello](concept:hello) e\u0301", ["e\u0301"]),
    ("[How are you](concept:greeting)?", []),
    ("[This is [Anna](concept:anna)](concept:identify).", []),
    ("[This is Anna](concept:identify).", ["Anna"]),
    ("[This is [Anna](concept:anna) Smith](concept:identify).", ["Smith"]),
])
def test_coverage_uses_content_ranges_not_inventory_literal_matches(text: str, expected: list[str]) -> None:
    catalog = {
        "concept:hello": {"concept": "hello"},
        "concept:greeting": {"concept": "how are you"},
        "concept:identify": {"concept": "This is <Name>"},
        "concept:anna": {"concept": "Anna", "support_only": True},
    }
    spans = unannotated_content_spans(parse_annotated_text(text), catalog)
    assert [span.text for span in spans] == expected
    # Offsets refer to rendered text, not authoring markup.
    if spans and text.startswith("[Hello]"):
        assert spans[0].start >= len("Hello")


@pytest.mark.parametrize(("unit", "link", "tens"), [
    ("een", "en", "twintig"), ("zeven", "en", "veertig"),
    ("vijf", "en", "twintig"), ("twee", "ën", "twintig"),
])
def test_joined_number_literals_do_not_cut_through_annotated_fillers(unit: str, link: str, tens: str) -> None:
    catalog = {"concept:number": {"concept": f"<unit>{link}<tens>"},
               "concept:unit": {"concept": unit}, "concept:tens": {"concept": tens}}
    annotated = f"[[{unit}](concept:unit){link}[{tens}](concept:tens)](concept:number)"
    assert unannotated_content_spans(parse_annotated_text(annotated), catalog) == []
    # A fixed linking literal covers only that literal, not a bare filler.
    bare_tens = f"[[{unit}](concept:unit){link}{tens}](concept:number)"
    gaps = unannotated_content_spans(parse_annotated_text(bare_tens), catalog)
    assert [(gap.text, gap.start, gap.end) for gap in gaps] == [
        (tens, len(unit + link), len(unit + link + tens)),
    ]
    extra = f"[[{unit}](concept:unit){link}extra[{tens}](concept:tens)](concept:number)"
    assert [gap.text for gap in unannotated_content_spans(parse_annotated_text(extra), catalog)] == ["extra"]
    bare_unit = f"[{unit}{link}[{tens}](concept:tens)](concept:number)"
    assert unannotated_content_spans(parse_annotated_text(bare_unit), catalog)


@pytest.mark.parametrize("surface", ["exercise", "learner", "partner", "narrator", "listening"])
def test_strict_coverage_checks_every_scripted_material_surface(tmp_path: Path, surface: str) -> None:
    exercise = {
        "type": "presentation", "presentation_concepts": ["hello"],
        "annotated_text": "[Hello](concept:hello).", "explanation": "Use this greeting.",
    }
    lessons = [{"type": "core", "title": "Hello.", "concepts": ["hello"], "exercises": [exercise]}]
    uncovered = "[Hello](concept:hello), unfamiliar 42."
    if surface == "exercise":
        exercise["annotated_text"] = uncovered
    elif surface == "listening":
        lessons.append({
            "type": "listening", "name": "greeting", "title": "A greeting",
            "speakers": [{"id": "a", "name": "Alex", "voice_gender": "male"}],
            "cues": [{"id": "c", "speaker": "a", "annotated_text": uncovered}],
            "comprehension_questions": [{"question": "What greeting?", "reference_answer": "Hello."}],
        })
    else:
        turns = [{"role": "learner", "expect_annotated_text": "[Hello](concept:hello)."}]
        if surface == "learner":
            turns[0]["expect_annotated_text"] = uncovered
        else:
            turns.insert(0, {"role": surface, "annotated_text": uncovered})
        lessons.append({"type": "perform", "scenario": {"title": "Greet someone", "turns": turns}})
    body = yaml.safe_dump({"task": "cefr.a1.en.greet", "outcome": "Greet someone.", "lessons": lessons})
    level = make_course(tmp_path, {"cefr.a1.en.greet": body})
    found = [issue for issue in issues_for(level) if issue.rule == "task-text-unannotated-span"]
    assert len(found) == 1
    assert found[0].severity == "ERROR"
    assert found[0].details["unannotated_spans"] == [{"text": "unfamiliar 42", "start": 7, "end": 20}]


@pytest.mark.parametrize("closure", ["strict", "open"])
def test_plain_partner_acknowledgement_requires_coverage_only_in_strict_mode(tmp_path: Path, closure: str) -> None:
    body = """task: cefr.a1.en.greet
outcome: Greet someone.
lessons:
- type: core
  title: Hello.
  concepts: [hello]
  exercises:
  - type: presentation
    presentation_concepts: [hello]
    annotated_text: '[Hello](concept:hello).'
    explanation: Use this greeting.
- type: perform
  scenario:
    title: Greet someone
    turns:
    - {role: partner, text: 'Okay.'}
    - {role: learner, expect_annotated_text: '[Hello](concept:hello).'}
"""
    level = make_course(tmp_path, {"cefr.a1.en.greet": body})
    (level.parent.parent / "course.yaml").write_text(yaml.safe_dump({
        "course_id": "cefr", "name": "CEFR", "framework_id": "cefr",
        "default_track": "en", "default_level": "a1", "tracks": {"en": {"language": "en"}},
        "validation": {"closure": closure},
    }))
    found = [issue for issue in issues_for(level) if issue.rule == "task-text-unannotated-span"]
    assert bool(found) == (closure == "strict")
