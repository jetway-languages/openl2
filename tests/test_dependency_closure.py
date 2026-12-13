import re

import pytest

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.annotation_validation import propose_annotations, validate_annotation
from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseConceptSetInput, CourseInventoryAuthoringSource
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from tests.helpers.probe_noun_phrase_closure import COURSE, contextual_locative_source, experiment_source


@pytest.fixture(scope="module")
def inventory():
    return experiment_source(model_at=True).compile()


def question(modifiers=(), *, at_office=False):
    """Reviewed reference parse. Both articles have separate offsets and heads."""
    text = (
        "Does the " + "".join(word + " " for word in modifiers) + "colleague work " + ("at the office?" if at_office else "here?")
    )
    spans = list(re.finditer(r"\w+|\?", text))
    starts = {m.group(): m.start() for m in spans}
    tokens = []
    for match in spans:
        word = match.group()
        if word == "the":
            head = "colleague" if match.start() < starts["colleague"] else "office"
            pos, tag, rel = "DET", "DT", "det"
        else:
            pos, tag, rel, head = {
                "Does": ("AUX", "VBZ", "aux", "work"),
                "new": ("ADJ", "JJ", "amod", "colleague"),
                "young": ("ADJ", "JJ", "amod", "colleague"),
                "colleague": ("NOUN", "NN", "nsubj", "work"),
                "work": ("VERB", "VB", "ROOT", "work"),
                "here": ("ADV", "RB", "advmod", "work"),
                "at": ("ADP", "IN", "prep", "work"),
                "office": ("NOUN", "NN", "pobj", "at"),
                "?": ("PUNCT", ".", "punct", "work"),
            }[word]
        tokens.append(
            AnalysisToken(
                text=word,
                start=match.start(),
                end=match.end(),
                pos=pos,
                tag=tag,
                lemma="do" if word == "Does" else word,
                morphology={"VerbForm": "Inf"} if word == "work" else {"Number": "Sing"} if pos == "NOUN" else {},
                dependency=rel,
                head_start=starts[head],
            )
        )
    return LinguisticAnalysis(text=text, tokens=tokens)


@pytest.mark.parametrize("modifiers", [(), ("new",), ("new", "young")])
def test_subject_extends_without_changing_question(inventory, modifiers):
    graph = ProviderGraph(inventory, "main")
    analysis = question(modifiers)
    prepared = set(graph.concepts)

    def check(available):
        return propose_annotations(inventory, analysis.text, level="main", analysis=analysis, prepared=available)

    p = check(prepared)
    assert p.valid_candidate_count == 1 and not p.search_truncated
    chosen = next(c for c in p.candidates if not c.issues)
    match = next(m for m in chosen.dependency_matches if m.concept_ref == graph.resolve_ref("does-question"))
    subject = next(b for b in match.bindings if b.role == "subject")
    assert subject.text == " ".join(("the", *modifiers, "colleague"))
    assert subject.head_start == analysis.text.index("colleague")
    for target in ["definite-article", "adjective-placement", *modifiers]:
        ref = graph.resolve_ref(target)
        result = check(prepared - {ref})
        if not modifiers and target == "adjective-placement":
            assert result.valid_candidate_count == 1
        else:
            assert result.valid_candidate_count == 0
            assert any(i.code == "unprepared_concept" and ref in i.concept_refs for c in result.candidates for i in c.issues)


@pytest.mark.parametrize("defect", ["missing-label", "wrong-noun", "undeclared-label", "missing-head"])
def test_each_attachment_needs_evidence_on_the_chosen_reading(inventory, defect):
    analysis = question(("new",), at_office=True)
    original = propose_annotations(inventory, analysis.text, analysis=analysis, level="main")
    assert original.valid_candidate_count == 1
    selected = next(c for c in original.candidates if not c.issues)
    article = next(t for t in analysis.tokens if t.text == "the")
    if defect == "missing-label":
        article.dependency = None
    elif defect == "wrong-noun":
        article.head_start = analysis.text.index("office")
    elif defect == "undeclared-label":
        article.dependency = "dep"
    else:
        article.head_start = None
    rejected = propose_annotations(inventory, analysis.text, level="main", analysis=analysis)
    assert rejected.valid_candidate_count == 0
    override = validate_annotation(inventory, selected.annotated_text, level="main", analysis=analysis)
    assert override.issues
    assert any(
        i.code in {"dependency_analysis_missing", "unmatched_dependency", "dependency_pattern_unresolved"} for i in override.issues
    )
    if defect in {"missing-label", "missing-head", "undeclared-label"}:
        assert any(i.start == article.start and i.end == article.end for i in override.issues)


def test_unmodeled_edge_and_absent_analysis_fail_strict_validation(inventory):
    analysis = question(at_office=True)
    selected = next(
        c for c in propose_annotations(inventory, analysis.text, analysis=analysis, level="main").candidates if not c.issues
    )
    strict = experiment_source().compile()
    assert not validate_annotation(strict, selected.annotated_text, analysis=analysis, level="main", validation_closure="open").issues
    result = validate_annotation(strict, selected.annotated_text, analysis=analysis, level="main")
    assert [i.message for i in result.issues if i.code == "unmatched_dependency"] == [
        "No matched Concept explains work -[prep]-> at.",
        "No matched Concept explains at -[pobj]-> office.",
    ]
    without_parse = validate_annotation(strict, selected.annotated_text, level="main")
    assert any(i.code == "dependency_analysis_missing" for i in without_parse.issues)


def test_fixed_question_requires_the_phrase_but_no_internal_dependency_targets(inventory):
    ref = ProviderGraph(inventory, "main").resolve_ref("where-are-you")
    markup = "[Where are you](concept:where-are-you)?"
    for analysis in [None, AnalysisStore(COURSE).resolve("en", "Where are you?").analysis]:
        selected = validate_annotation(inventory, markup, analysis=analysis, level="main", prepared={ref})
        assert not selected.issues
        withheld = validate_annotation(inventory, markup, analysis=analysis, level="main", prepared=set())
        assert [(i.code, i.concept_refs) for i in withheld.issues] == [("unprepared_concept", [ref])]


def _i_am_at_the_cafe_clearnlp():
    """ClearNLP reference parse for the self-contained ClearNLP closure fixture."""
    text = "I am at the cafe."
    return LinguisticAnalysis(
        text=text,
        tokens=[
            AnalysisToken(text="I", start=0, end=1, pos="PRON", tag="PRP", lemma="I", morphology={"Case": "Nom", "Number": "Sing", "Person": "1"}, dependency="nsubj", head_start=2),
            AnalysisToken(text="am", start=2, end=4, pos="AUX", tag="VBP", lemma="be", morphology={"Mood": "Ind", "Number": "Sing", "Person": "1", "Tense": "Pres", "VerbForm": "Fin"}, dependency="ROOT", head_start=2),
            AnalysisToken(text="at", start=5, end=7, pos="ADP", tag="IN", lemma="at", morphology={}, dependency="prep", head_start=2),
            AnalysisToken(text="the", start=8, end=11, pos="DET", tag="DT", lemma="the", morphology={"Definite": "Def", "PronType": "Art"}, dependency="det", head_start=12),
            AnalysisToken(text="cafe", start=12, end=16, pos="NOUN", tag="NN", lemma="cafe", morphology={"Number": "Sing"}, dependency="pobj", head_start=5),
            AnalysisToken(text=".", start=16, end=17, pos="PUNCT", tag=".", lemma=".", morphology={}, dependency="punct", head_start=2),
        ],
    )


def test_fixed_phrase_exemption_is_specific_to_the_occurrence():
    trial = contextual_locative_source().compile()
    analysis = _i_am_at_the_cafe_clearnlp()
    assert analysis
    selected = next(
        c for c in propose_annotations(trial, analysis.text, level="main", analysis=analysis).candidates if not c.issues
    )
    # The internal I -> am subject relationship needs no independent target.
    # Changing the head to a word outside the phrase must trigger a coverage issue.
    first = analysis.tokens[0]
    first.head_start = analysis.text.index("cafe")
    rejected = validate_annotation(trial, selected.annotated_text, level="main", analysis=analysis)
    assert any(i.code == "unmatched_dependency" and i.start == first.start for i in rejected.issues)


def test_one_locative_concept_proves_its_external_governor_and_internal_object():
    trial = contextual_locative_source().compile()
    graph = ProviderGraph(trial, "main")
    analysis = question(at_office=True)
    prepared = set(graph.concepts)
    reading = propose_annotations(trial, analysis.text, level="main", analysis=analysis, prepared=prepared)
    assert reading.valid_candidate_count == 1
    selected = next(c for c in reading.candidates if not c.issues)
    ref = graph.resolve_ref("at-place")
    proof = next(m for m in selected.dependency_matches if m.concept_ref == ref)
    assert {b.role: b.text for b in proof.bindings} == {"verb": "work", "preposition": "at", "place": "the office"}
    withheld = validate_annotation(trial, selected.annotated_text, level="main", analysis=analysis, prepared=prepared - {ref})
    assert any(i.code == "unprepared_concept" and ref in i.concept_refs for i in withheld.issues)
    at = next(t for t in analysis.tokens if t.text == "at")
    at.head_start = analysis.text.index("colleague")
    override = validate_annotation(trial, selected.annotated_text, level="main", analysis=analysis, prepared=prepared)
    assert any(i.code == "dependency_pattern_unresolved" and ref in i.concept_refs for i in override.issues)
    assert any(i.code == "unmatched_dependency" and i.start == at.start for i in override.issues)


def test_literal_part_of_template_does_not_exempt_link_into_slot():
    source = experiment_source()
    source.concept_sets.append(
        CourseConceptSetInput.model_validate(
            {
                "name": "Introducing my location",
                "kind": "skill",
                "skill": {"type": "syntax", "name": "Introducing my location"},
                "concepts": [{"id": "my-location", "text": "I am at <Place>"}],
            }
        )
    )
    trial = source.compile()
    analysis = _i_am_at_the_cafe_clearnlp()
    selected = "[I am at [the [cafe](concept:cafe)](concept:definite-article)](concept:my-location)."
    result = validate_annotation(trial, selected, level="main", analysis=analysis)
    assert [(i.code, i.message) for i in result.issues] == [
        ("unmatched_dependency", "No matched Concept explains at -[pobj]-> cafe.")
    ]


def test_dependency_between_two_copies_of_same_fixed_phrase_is_external(inventory):
    selected = "[I am](concept:i-am). [I am](concept:i-am)."
    analysis = LinguisticAnalysis(
        text="I am. I am.",
        tokens=[
            AnalysisToken(text="I", start=0, end=1, dependency="nsubj", head_start=2),
            AnalysisToken(text="am", start=2, end=4, dependency="ROOT", head_start=2),
            AnalysisToken(text=".", start=4, end=5, pos="PUNCT"),
            AnalysisToken(text="I", start=6, end=7, dependency="nsubj", head_start=8),
            AnalysisToken(text="am", start=8, end=10, dependency="ROOT", head_start=8),
            AnalysisToken(text=".", start=10, end=11, pos="PUNCT"),
        ],
    )
    assert not validate_annotation(inventory, selected, analysis=analysis, level="main").issues
    analysis.tokens[3].head_start = 2
    result = validate_annotation(inventory, selected, analysis=analysis, level="main")
    assert [(i.code, i.start) for i in result.issues] == [("unmatched_dependency", 6)]


@pytest.mark.parametrize("policy,valid", [("strict", False), ("open", True)])
@pytest.mark.parametrize("exercise_source", ["course", "runtime"])
def test_course_policy_controls_saved_and_proposed_readings(tmp_path, monkeypatch, policy, valid, exercise_source):
    import shutil
    import yaml
    from pydantic import ValidationError
    from openl2.courses.context import resolve_level_context
    from openl2.courses.inventory_models import CourseInventoryAuthoringSource
    from openl2.courses.inventory_storage import load_inventory
    from openl2.courses.task_validation import validate_task_files
    from openl2.mcp.construction_tools import get_material_annotation_candidates

    original = COURSE.parent / "where-are-you"
    course = tmp_path / original.name
    shutil.copytree(original, course)
    monkeypatch.setenv("OPENL2_COURSES_DIR", str(tmp_path))
    data = load_inventory(original).model_dump(mode="json")
    meta = course / "course.yaml"
    metadata = yaml.safe_load(meta.read_text())
    metadata.pop("uses_library", None)
    metadata["exercise_source"] = exercise_source
    if policy == "open":
        metadata["validation"] = {"closure": "open"}
    meta.write_text(yaml.safe_dump(metadata, sort_keys=False))
    path = course / "concepts.yaml"
    # An older checkout may still contain this setting. It cannot disable closure.
    data["require_dependency_coverage"] = False
    for g in data["concept_sets"]:
        for c in g.get("concepts", []):
            if isinstance(c, dict) and (c.get("id") == "the-place" or c.get("id") == "the-noun"):
                for field in ("pattern", "roles", "article", "noun", "practice", "slots"):
                    c.pop(field, None)
    with pytest.raises(ValidationError, match="require_dependency_coverage"):
        CourseInventoryAuthoringSource.model_validate(data)
    del data["require_dependency_coverage"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    response = get_material_annotation_candidates(original.name, "main", "I am at the cafe.", analyzer="exact")
    assert bool(response.proposals.valid_candidate_count) is valid
    issues = validate_task_files(resolve_level_context(course))
    uncovered = [i for i in issues if i.rule == "task-derivation-unmatched_dependency"]
    assert bool(uncovered) is (not valid)
    if uncovered:
        assert any("cafe -[det]-> the" in i.message for i in uncovered)
    from openl2.courses.exports.compiler import compile_level_export
    plan = compile_level_export(course).tasks[0].teaching_plan
    article_ref = ProviderGraph(resolve_level_context(course).target_inventory).resolve_ref("the-place")
    assert (article_ref in plan.lessons[-1].available_after) is valid


def test_fixed_help_offer_does_not_require_a_separate_direct_object_lesson():
    from openl2.courses.inventory_storage import load_inventory

    inventory = load_inventory(COURSE.parent / "cefr/en").compile()
    graph = ProviderGraph(inventory, "a1")
    direct_object = graph.resolve_ref("direct-object-after-verb")
    offer = graph.resolve_ref("offer-help-can-i-you")
    selected = f"[Can I help you]({offer})?"
    analysis = LinguisticAnalysis(text="Can I help you?", tokens=[
        AnalysisToken(text=word, start=start, end=start+len(word), pos=pos, lemma=word.lower(), dependency=rel, head_start=head)
        for word, start, pos, rel, head in [("Can", 0, "AUX", "aux", 6), ("I", 4, "PRON", "nsubj", 6),
            ("help", 6, "VERB", "root", 6), ("you", 11, "PRON", "obj", 6), ("?", 14, "PUNCT", "punct", 6)]])
    prepared = set(graph.concepts) - {direct_object}
    chunk = validate_annotation(inventory, selected, level="a1", prepared={offer}, analysis=analysis)
    assert not chunk.issues
    assert chunk.preparation_refs == [offer]
    assert graph.resolve_ref("you-object-pronouns") in chunk.concept_refs

    # A lesson may deliberately use the same utterance to teach its grammar.
    targeted = validate_annotation(inventory, selected, level="a1", prepared=prepared | {direct_object},
                                   required={direct_object}, previously_taught=prepared, analysis=analysis)
    assert not targeted.issues
    assert direct_object in targeted.preparation_refs


def test_article_attaches_to_head_but_checks_sound_on_first_word():
    source = experiment_source()
    source.concept_sets.append(CourseConceptSetInput.model_validate({
        "name": "Indefinite articles", "kind": "skill", "skill": {"type": "function_words"},
        "surface": ["article", "nominal"], "pattern": "nominal -[det]-> article; article < nominal",
        "concepts": [{"id": "indefinite-a", "article": "a", "nominal": "<Noun, number=singular, initial_sound=consonant>"}],
    }))
    inventory = source.compile()
    ref = ProviderGraph(inventory, "main").resolve_ref("indefinite-a")
    analysis = LinguisticAnalysis(text="a new office", tokens=[
        AnalysisToken(text="a", start=0, end=1, pos="DET", dependency="det", head_start=6),
        AnalysisToken(text="new", start=2, end=5, pos="ADJ", dependency="amod", head_start=6),
        AnalysisToken(text="office", start=6, end=12, pos="NOUN", dependency="ROOT", head_start=6,
                      morphology={"Number": "Sing", "InitialSound": "vowel"}),
    ])
    nominal = "[[new](concept:new) [office](concept:office)](concept:adjective-placement)"
    def read(markup):
        return validate_annotation(inventory, markup, level="main", analysis=analysis)
    chosen = f"[a {nominal}](concept:indefinite-a)"
    missing = read(chosen)
    assert not missing.issues
    assert any(u.feature == "initial_sound" for u in missing.unchecked_checks)
    assert not any(m.concept_ref == ref for m in read("a " + nominal).dependency_matches)
    analysis.tokens[1].morphology["InitialSound"] = "consonant"
    verified = read(chosen)
    assert not verified.issues
    assert not any(u.feature == "initial_sound" for u in verified.unchecked_checks)
    match = next(m for m in verified.dependency_matches if m.concept_ref == ref)
    filler = next(b for b in match.bindings if b.role == "nominal")
    assert (filler.text, filler.head_start, filler.features["initial_sound"]) == ("new office", 6, "consonant")
    analysis.tokens[0].head_start = 2
    assert any(i.code == "unmatched_dependency" for i in read(chosen).issues)
    analysis.tokens[0].head_start = 6
    analysis.tokens[1].morphology["InitialSound"] = "vowel"
    assert any(i.code == "feature_mismatch" for i in read(chosen).issues)


@pytest.mark.parametrize("check_subject", [False, True])
def test_fixed_modifier_requires_its_declared_governor(check_subject):
    source = experiment_source(model_at=True).model_dump(mode="json")
    locations = next(group for group in source["concept_sets"] if group["name"] == "Location adverbs")
    locations["concept_sets"].append({"name": "Activity-specific locations"})
    source["concept_sets"].append({
        "name": "Activity-specific locations",
        "kind": "skill",
        "skill": {"type": "construction", "name": "Activity-specific locations"},
        "concepts": [
            {"id": f"here-with-{verb}", "text": "here", "sense": f"location of {verb}",
             "place": "here", "activity": verb, "pattern": "activity -[advmod]-> place",
             **({"speaker": "<ThirdPersonSingularSubject>", "pattern": (
                 "activity -[advmod]-> place; activity -[nsubj]-> speaker; speaker << place; activity < place"
             )} if check_subject else {})}
            for verb in ("work", "sleep")
        ],
    })
    inventory = CourseInventoryAuthoringSource.model_validate(source).compile()
    graph = ProviderGraph(inventory, "main")
    analysis = question()
    proposal = propose_annotations(inventory, analysis.text, level="main", analysis=analysis)
    good = next(c for c in proposal.candidates if not c.issues and graph.resolve_ref("here-with-work") in c.concept_refs)
    wrong = good.annotated_text.replace(graph.resolve_ref("here-with-work"), graph.resolve_ref("here-with-sleep"))
    checked = validate_annotation(inventory, wrong, level="main", analysis=analysis)
    assert any(i.code == "dependency_pattern_unresolved" and graph.resolve_ref("here-with-sleep") in i.concept_refs
               for i in checked.issues)


def test_polysemous_skill_concepts_require_explicit_annotation():
    inventory = CourseInventoryAuthoringSource(
        course="demo-en",
        language="en",
        concept_sets=[
            {
                "name": "Lexical",
                "kind": "lexical",
                "concepts": [
                    {"id": "it", "text": "it", "pos": "pronoun", "sense": "third-person singular neuter pronoun"},
                    {"id": "dry", "text": "dry", "pos": "adjective", "sense": "free from moisture"},
                ],
            },
            {
                "name": "Must Obligation",
                "kind": "skill",
                "skill": {"name": "Express obligation with must be", "type": "construction"},
                "concepts": [
                    {
                        "id": "must-be-obligation",
                        "text": "must be <adjective>",
                        "sense": "say something is required to have a quality",
                        "pattern": "adj -[aux]-> must; adj -[cop]-> be; must << be; be << adj",
                        "must": "must",
                        "be": "be",
                        "adj": "<ADJ>",
                    }
                ],
            },
            {
                "name": "Must Deduction",
                "kind": "skill",
                "skill": {"name": "Express deduction with must be", "type": "construction"},
                "concepts": [
                    {
                        "id": "must-be-deduction",
                        "text": "must be <adjective>",
                        "sense": "state a logical deduction about a current state",
                        "pattern": "adj -[aux]-> must; adj -[cop]-> be; must << be; be << adj",
                        "must": "must",
                        "be": "be",
                        "adj": "<ADJ>",
                    }
                ],
            },
        ],
    ).compile()
    analysis = LinguisticAnalysis(
        text="it must be dry",
        tokens=[
            AnalysisToken(text="it", start=0, end=2, pos="PRON", lemma="it", dependency="nsubj", head_start=11),
            AnalysisToken(text="must", start=3, end=7, pos="AUX", lemma="must", dependency="aux", head_start=11),
            AnalysisToken(text="be", start=8, end=10, pos="AUX", lemma="be", dependency="cop", head_start=11),
            AnalysisToken(text="dry", start=11, end=14, pos="ADJ", lemma="dry", dependency="root", head_start=11),
        ],
    )
    graph = ProviderGraph(inventory, "main")
    # Unannotated polysemous match is flagged as ambiguous even when both concepts are prepared
    unannotated = validate_annotation(
        inventory,
        "[it](concept:it) must be [dry](concept:dry)",
        level="main",
        analysis=analysis,
        prepared=set(graph.concepts),
    )
    assert any(i.code == "ambiguous_dependency_sense" for i in unannotated.issues)

    # Explicit inline annotation disambiguates cleanly and suppresses the unprepared twin too
    annotated = validate_annotation(
        inventory,
        "[it](concept:it) [must be [dry](concept:dry)](concept:must-be-obligation)",
        level="main",
        analysis=analysis,
        prepared={graph.resolve_ref("it"), graph.resolve_ref("dry"), graph.resolve_ref("must-be-obligation")},
    )
    assert not any(i.code in {"ambiguous_dependency_sense", "unprepared_concept"} for i in annotated.issues)
