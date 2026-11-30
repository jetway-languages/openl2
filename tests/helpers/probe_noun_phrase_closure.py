"""Run strict dependency closure on Work Location and an in-memory noun phrase experiment."""

import argparse
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import yaml

from openl2.courses.analysis_store import TextLocation
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import spacy_analyses
from openl2.courses.text_context import text_context, text_context_session
from openl2.courses.workspace import CourseWorkspace


COURSE = Path(__file__).resolve().parents[2] / "courses/work-location"
CLEARNLP_FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/work_location_clearnlp_concepts.yaml"
CASES = (
    "Does the colleague work here?",
    "Does the new colleague work here?",
    "Does the new young colleague work here?",
    "Does the colleague work at the new office?",
    "Does the new office work here?",
    "Does the new colleague work at the colleague?",
    "Does the colleague at the office work here?",
)


def experiment_source(*, model_at=False):
    # Use the self-contained ClearNLP fixture so this closure probe stays decoupled
    # from the live UD v2 work-location course inventory.
    source_path = CLEARNLP_FIXTURE if CLEARNLP_FIXTURE.exists() else COURSE / "concepts.yaml"
    source = yaml.safe_load(source_path.read_text())
    groups = {g["name"]: g for g in source["concept_sets"]}
    groups["Identifying a person"] = {"name": "Identifying a person", "concept_sets": [
        {"name": "Definite noun phrases", "slots": {"Noun": "Person nominal"}}
    ]}
    groups.pop("Articles")
    groups["ThirdPersonSingularSubject"]["concept_sets"][-1] = {
        "name": "Definite noun phrases",
        "slots": {"Noun": "Person nominal"},
        "features": {"number": "singular"},
    }
    groups["Place"] = {"name": "Place", "concept_sets": [{"name": "Definite noun phrases", "slots": {"Noun": "Place nominal"}}]}
    groups["Workplace question"]["templates"].append({"text": "<Asking present questions with do> <Location adverbs>"})

    extra = yaml.safe_load("""
- name: Adjectives
  kind: lexical
  concepts:
  - concept:new
  - {id: young, text: young, pos: adjective, sense: at an early stage of life}
- name: Location adverbs
  kind: lexical
  concepts:
  - {id: here, text: here, pos: adverb, sense: at this place}
- name: Modifying a noun
  kind: skill
  skill: {type: word_order, name: Placing an attributive adjective}
  concepts:
  - id: adjective-placement
    adjective: <Adjectives>
    noun: <Noun>
    pattern: noun -[amod]-> adjective; adjective << noun
- name: Noun
  concept_sets:
  - {name: PlaceNoun}
  - {name: PersonNoun}
  - {name: Modifying a noun}
- name: Definite noun phrases
  kind: skill
  skill: {type: function_words, name: Referring to an identifiable noun}
  concepts:
  - id: definite-article
    article: the
    noun: <Noun>
    pattern: noun -[det]-> article; article << noun
- name: Giving a location with here
  kind: skill
  skill: {type: syntax, name: Giving a location with here}
  concepts:
  - id: verb-location
    verb: <ActivityVerb>
    place: <Location adverbs>
    pattern: verb -[advmod]-> place; verb << place
""")
    for name, lexical in [("Person nominal", "PersonNoun"), ("Place nominal", "PlaceNoun")]:
        extra.append({"name": name, "concept_sets": [{"name": lexical}, {"name": "Modifying a noun", "slots": {"Noun": name}}]})
    # This comparison withholds the previously modeled locative dependencies.
    locative = groups["LocationPhrase"]["concepts"][0]
    for field in ("pattern", "place", "preposition", "governor"):
        locative.pop(field, None)
    groups.pop("Location governor", None)
    if model_at:
        groups["LocationPhrase"]["concepts"][0].update(
            preposition="at", place="<Place>", pattern="preposition -[pobj]-> place; preposition << place"
        )
        extra.extend(
            yaml.safe_load("""
- name: Location governor
  concept_sets:
  - {name: ActivityVerb}
  - {name: BeForm}
- name: Attaching a place to a predicate
  kind: skill
  skill: {type: syntax, name: Attaching a location}
  concepts:
  - id: predicate-location
    verb: <Location governor>
    place: <LocationPhrase>
    pattern: verb -[prep]-> place
""")
        )
    source["concept_sets"] = [*groups.values(), *extra]
    return CourseInventoryAuthoringSource.model_validate(source)


def contextual_locative_source():
    source = experiment_source(model_at=True)
    source.concept_sets = [g for g in source.concept_sets if g.name != "Attaching a place to a predicate"]
    locative = next(g for g in source.concept_sets if g.name == "LocationPhrase").concepts[0]
    locative.roles["verb"] = "<Location governor>"
    locative.pattern += "; verb -[prep]-> preposition"
    return source


def course_material():
    course = CourseWorkspace.from_level(COURSE)
    session = text_context_session(course, "main")
    for file in sorted((COURSE / "tasks").glob("*.yaml")):
        task = yaml.safe_load(file.read_text())
        for lesson in task["lessons"]:
            if lesson["type"] == "perform":
                selectors = (
                    dict(turn_index=i, field="expect_annotated_text" if "expect" in turn else "annotated_text")
                    for i, turn in enumerate(lesson["scenario"]["turns"])
                )
            else:
                selectors = (dict(exercise_id=e["id"]) for e in lesson["exercises"] if "annotated_text" in e)
            for selector in selectors:
                location = TextLocation(level="main", task_id=task["task"], lesson_type=lesson["type"], **selector)
                yield text_context(course, location, _session=session), session.graph


def run_corpus(inventory, replace_articles, *, assume_attachment_taught=False):
    graph = ProviderGraph(inventory, "main")
    passed = authored_passed = total = 0
    gaps = Counter()
    passing_texts = set()
    for item, original_graph in course_material():

        def mapped(refs):
            aliases = {original_graph.resolve_ref(id) for id in ["the-person", "the-place"]}
            if replace_articles and refs & aliases:
                return (refs - aliases) | {graph.resolve_ref("definite-article")}
            return set(refs)

        prepared = mapped(item.available_concept_refs | item.presentation_target_refs)
        if assume_attachment_taught:
            prepared.add(graph.resolve_ref("predicate-location"))
        kwargs = dict(
            level="main",
            prepared=prepared,
            required=mapped(item.presentation_target_refs),
            previously_taught=mapped(item.available_concept_refs),
            concept_occurrences=item.occurrences,
            analysis=item.linguistic_analysis.analysis,
        )
        result = propose_annotations(inventory, item.text, **kwargs)
        annotated = item.content[item.address.field]
        if replace_articles:

            def map_reference(match):
                ref = original_graph.resolve_ref(match[1])
                return "](" + next(iter(mapped({ref}))) + ")"

            annotated = re.sub(r"\]\(([^)]+)\)", map_reference, annotated)
        chosen = validate_annotation(inventory, annotated, **kwargs)
        authored_passed += not chosen.issues
        gaps.update(i.message for i in chosen.issues if i.code in {"dependency_analysis_missing", "unmatched_dependency"})
        if result.search_truncated:
            raise RuntimeError("Incomplete comparison for " + item.text)
        if result.valid_candidate_count:
            passing_texts.add(item.text)
        total += 1
        passed += bool(result.valid_candidate_count)
    if passed < 5:
        print("Passing texts:", sorted(passing_texts))
    print(
        f"{passed}/{total} locations have a valid reading; {authored_passed}/{total} authored readings pass. Most frequent gaps: {gaps.most_common(10)}"
    )


def reviewed_analysis(analysis):
    """Human reference parses for the expanded subjects in this experiment."""
    if analysis.text not in {CASES[1], CASES[2], CASES[-1]}:
        raise ValueError("No reviewed analysis for this sentence")
    result = analysis.model_copy(deep=True)
    by_word = {t.text: t for t in result.tokens}
    work = by_word["work"]
    work.pos, work.tag, work.morphology = "VERB", "VB", {"VerbForm": "Inf"}
    work.dependency, work.head_start = "ROOT", work.start
    for word, label, head in [
        ("Does", "aux", "work"),
        ("the", "det", "colleague"),
        ("new", "amod", "colleague"),
        ("young", "amod", "colleague"),
        ("colleague", "nsubj", "work"),
        ("here", "advmod", "work"),
    ]:
        if word in by_word:
            token = by_word[word]
            token.dependency, token.head_start = label, by_word[head].start
    if analysis.text == CASES[-1]:
        # The subject includes a locative PP headed by "at"; the second article belongs to "office".
        by_word["Does"].pos, by_word["Does"].tag = "AUX", "VBZ"
        by_word["Does"].lemma = "do"
        for word, head, label in [("at", "colleague", "prep"), ("office", "at", "pobj"), ("?", "work", "punct")]:
            by_word[word].dependency, by_word[word].head_start = label, by_word[head].start
        articles = [t for t in result.tokens if t.text == "the"]
        for article, noun in zip(articles, ("colleague", "office"), strict=True):
            article.dependency, article.head_start = "det", by_word[noun].start
    result.provenance = "reviewed Work Location example"
    return result


def compare_withdrawals(trial, graph, analysis, withheld_names: Iterable[str | None]):
    for withheld in withheld_names:
        prepared = set(graph.concepts) - ({graph.resolve_ref(withheld)} if withheld else set())
        p = propose_annotations(trial, analysis.text, level="main", analysis=analysis, prepared=prepared)
        best = min(p.candidates, key=lambda c: len(c.issues), default=None)
        print(
            withheld or "all prepared",
            p.valid_candidate_count,
            p.valid_connected_candidate_count,
            [(i.code, i.message) for i in best.issues] if best else p.diagnostics,
        )
        if p.search_truncated:
            raise RuntimeError("Search truncated for " + analysis.text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spacy-python", type=Path, required=True)
    parser.add_argument("--model", default="en_core_web_sm")
    args = parser.parse_args()
    source = CourseInventoryAuthoringSource.model_validate(yaml.safe_load((COURSE / "concepts.yaml").read_text()))
    run_corpus(source.compile(), False)
    trial = experiment_source().compile()
    run_corpus(trial, True)
    print("Testing both location edges, first with the historical preparation and then with predicate attachment prepared:")
    trial = experiment_source(model_at=True).compile()
    run_corpus(trial, True)
    run_corpus(trial, True, assume_attachment_taught=True)
    print("Both location edges on the existing at-place Concept, using historical preparation:")
    trial = contextual_locative_source().compile()
    run_corpus(trial, True)
    graph = ProviderGraph(trial, "main")
    for a in spacy_analyses(list(CASES), python=args.spacy_python, model=args.model):
        print(a.text, a.provenance)
        compare_withdrawals(trial, graph, a, [None, "adjective-placement", "definite-article"])
        if a.text in {CASES[1], CASES[2], CASES[-1]}:
            corrected = reviewed_analysis(a)
            print(corrected.text, corrected.provenance)
            controls = [None] if a.text == CASES[-1] else [None, "adjective-placement", "definite-article", "new", "does-question"]
            compare_withdrawals(trial, graph, corrected, controls)


if __name__ == "__main__":
    main()
