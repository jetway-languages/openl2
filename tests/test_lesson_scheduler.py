from dataclasses import replace
from pathlib import Path

import pytest

from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.exports.introduction import IntroductionOrigin, resolve_introduction_units
from openl2.courses.exports.models import CompiledConcept, CompiledLevel, CompiledTask, ConceptSource
from openl2.courses.inventory_models import TargetCourseInventory
from openl2.courses.lesson_scheduler import Format, Material, Span, plan_lesson, progressive_mask_steps, render_progression_report, suffix_fade_levels
from openl2.courses.task_files import TaskDocument, TaskSource
from openl2.courses.task_material_text import collect_annotations, parse_annotated_text, render_nodes


@pytest.fixture(scope="module")
def a1_level() -> CompiledLevel:
    # Scheduler cases only read this export; compile the authored course once.
    return compile_level_export(Path("courses/cefr/en/a1"), required_tasks=True)


@pytest.fixture(scope="module")
def french_level() -> CompiledLevel:
    return compile_level_export(Path("courses/french-subjunctive"), required_tasks=True)


@pytest.fixture
def dependency_level() -> CompiledLevel:
    # This report contract must not depend on the evolving CEFR course order.
    groups = (("greetings", ("hello", "hi", "morning", "evening")),
              ("responses", ("yes", "no", "thanks", "goodbye")))
    tasks = []
    catalog = {f"concept:{name.lower()}": {"concept": name, "support_only": True}
               for name in ("Anna", "Thomas")}
    for index, (task_id, words) in enumerate(groups, start=1):
        concepts = tuple(CompiledConcept(
            ref=f"concept:{word}", skill="", concept=word, skill_type="", support_only=False,
            teaching="", kind="lexical", concept_key=word,
        ) for word in words)
        catalog.update({concept.ref: {"concept": concept.concept, "support_only": False}
                        for concept in concepts})
        exercises = [{"type": "utterance", "annotated_text": f"[{word}](concept:{word})."}
                     for word in words]
        if index == 1:
            exercises.extend([
                {"type": "utterance", "annotated_text": "[Hello](concept:hello), [Anna](concept:anna)."},
                {"type": "utterance", "annotated_text": "[Hi](concept:hi), [Thomas](concept:thomas)."},
            ])
        else:
            exercises.extend([
                {"type": "utterance", "annotated_text": "[Hello](concept:hello). [Yes](concept:yes)."},
                {"type": "utterance", "annotated_text": "[Hi](concept:hi). [No](concept:no)."},
            ])
        document = TaskDocument.model_validate({"task": task_id, "lessons": [{
            "type": "core", "title": words[0].capitalize() + ".",
            "concepts": [concept.ref for concept in concepts], "exercises": exercises,
        }]})
        path = Path(f"{task_id}.yaml")
        tasks.append(CompiledTask(task_id=task_id, index=index, outcome="Use short everyday words.",
            register="neutral", source_path=path,
            task_source=TaskSource(task_id=task_id, index=index, path=path, document=document), concepts=concepts))
    return CompiledLevel(level_dir=Path("test-dependencies"), framework="test", language="en", level="a1",
        validation_closure="", skills=(), skill_records=(), shard_paths=(), concept_catalog=catalog,
        support_policy={}, tasks=tuple(tasks), target_inventory=TargetCourseInventory(course="dependencies", language="en"))


def _authored_task(task_id: str, targets: tuple[tuple[str, str, str], ...], models: tuple[str, ...]) -> CompiledTask:
    document = TaskDocument.model_validate({"task": task_id, "lessons": [{
        "type": "core", "title": "A short exchange.", "concepts": [f"concept:{key}" for key, _, _ in targets],
        "exercises": [{"id": f"E{i:03d}", "type": "utterance", "annotated_text": model}
                      for i, model in enumerate(models, start=1)],
    }]})
    sources = []
    for i, model in enumerate(models, start=1):
        nodes = parse_annotated_text(model)
        annotations = collect_annotations(nodes)
        sources.append(ConceptSource(source_kind="utterance", source_key=f"{task_id}:exercises:E{i:03d}",
            text=render_nodes(nodes), annotated_text=model, surface=render_nodes(nodes),
            all_refs=tuple(annotation["ref"] for annotation in annotations)))
    concepts = tuple(CompiledConcept(ref=f"concept:{key}", skill="", concept=label, skill_type="",
        support_only=False, teaching="", kind=kind, concept_key=key,
        sources=tuple(source for source in sources if f"concept:{key}" in source.all_refs))
        for key, label, kind in targets)
    path = Path(f"{task_id}.yaml")
    return CompiledTask(task_id=task_id, index=1, outcome="Use a short exchange.", register="neutral",
        source_path=path, task_source=TaskSource(task_id=task_id, index=1, path=path, document=document), concepts=concepts)


@pytest.fixture
def material_level(dependency_level: CompiledLevel) -> CompiledLevel:
    drink = _authored_task("drink", (("coffee", "coffee", "lexical"), ("water", "water", "lexical"),
        ("or", "or", "lexical"), ("please", "please", "lexical")), (
        "[Coffee](concept:coffee), [please](concept:please).", "[Water](concept:water).",
        "[Coffee](concept:coffee) [or](concept:or) [water](concept:water)?"))
    question = _authored_task("question", (("speak-question", "do you speak <language>", "skill"),
        ("english", "English", "lexical"), ("french", "French", "lexical"), ("dutch", "Dutch", "lexical")), (
        "[Do you speak [English](concept:english)](concept:speak-question)?",
        "[French](concept:french).", "[Dutch](concept:dutch)."))
    catalog = {concept.ref: {"concept": concept.concept, "support_only": False}
               for task in (drink, question) for concept in task.concepts}
    return replace(dependency_level, tasks=(drink, question), concept_catalog=catalog)


def test_task_document_rejects_application_lesson_wrapper() -> None:
    with pytest.raises(ValueError):
        TaskDocument.model_validate(
            {
                "task": "cefr.a1.en.wrapped-perform",
                "lessons": [
                    {"title": "Hello.", "type": "core", "concepts": [], "exercises": []},
                    {
                        "type": "application",
                        "experience_type": "perform",
                        "scenario": {"title": "Wrapped", "turns": []},
                    },
                ],
            }
        )


def test_progressive_mask_steps_keep_slot_filler_visible() -> None:
    ref = "concept:introducing-yourself-and-others.my-name-is-name"
    material = Material(
        key="intro",
        kind="presentation",
        text="My name is Anna.",
        spans=(
            Span(
                ref=ref,
                start=0,
                end=15,
                surface="My name is Anna",
                children=(Span(ref="concept:names-of-people.anna", start=11, end=15, surface="Anna"),),
            ),
        ),
        refs=(ref,),
    )

    assert progressive_mask_steps(material, (ref,), "en") == [
        ("____ name is Anna.", "My"),
        ("____ ____ is Anna.", "My name"),
        ("____ ____ ____ Anna.", "My name is"),
    ]


def test_progressive_mask_steps_can_fade_cjk_pattern_slots() -> None:
    want_ref = "concept:modal-verbs.want"
    drink_ref = "concept:drinks.tea"
    material = Material(
        key="drink",
        kind="utterance",
        text="我要茶。",
        spans=(
            Span(ref="concept:personal-pronouns.i", start=0, end=1, surface="我"),
            Span(ref=want_ref, start=1, end=2, surface="要"),
            Span(ref=drink_ref, start=2, end=3, surface="茶"),
        ),
        refs=(want_ref, drink_ref),
    )

    assert progressive_mask_steps(material, (want_ref, drink_ref), "zh-cn") == [
        ("我____茶。", "要"),
        ("我________。", "要茶"),
    ]


def test_static_scheduler_uses_faded_course_progression_for_real_a1_task(a1_level: CompiledLevel) -> None:
    level = a1_level
    task = level.task_by_id["cefr.a1.en.introduce-yourself"]

    plan = plan_lesson(level, task, strategy="static", mode="text")

    assert plan.strategy == "static"
    assert any(
        step.format == Format.CLOZE
        and step.material is not None
        and step.material.text == "My name is Anna."
        and step.answer == "is"
        and any("My name ____ Anna." in line for line in step.prompt_lines)
        for step in plan.steps
    )


def test_static_scheduler_skips_multiple_choice_without_distractors(french_level: CompiledLevel) -> None:
    level = french_level
    task = level.task_by_id["relier-des-actions-selon-leur-sujet"]

    plan = plan_lesson(level, task, strategy="static", mode="text")

    assert not any(
        step.format == Format.CHOOSE
        and step.prompt_lines[-1].startswith("choices: ")
        and " / " not in step.prompt_lines[-1]
        for step in plan.steps
    )
    assert any(
        step.format == Format.CLOZE
        and step.answer == "pour"
        and any("____ répondre clairement" in line for line in step.prompt_lines)
        for step in plan.steps
    )


def test_static_scheduler_keeps_curly_apostrophe_words_in_one_mask(french_level: CompiledLevel) -> None:
    level = french_level
    task = level.task_by_id["former-avoir-au-subjonctif"]

    plan = plan_lesson(level, task, strategy="static", mode="text")

    assert not any("____’____" in line for step in plan.steps for line in step.prompt_lines)
    j_aie_choice = next(step for step in plan.steps if step.format == Format.CHOOSE and step.answer == "j’aie")
    assert j_aie_choice.prompt_lines[-1] == "choices: j’aie / tu aies"


def test_deep_fade_masks_internal_anchor_words_included_in_the_answer() -> None:
    # "you" is prior context between current targets. Once the answer spans
    # both sides, it must be masked too instead of leaking part of the answer.
    refs = ("concept:do", "concept:speak", "concept:english")
    material = Material(key="question", kind="utterance", text="Do you speak English?", refs=refs, spans=(
        Span(ref=refs[0], start=0, end=2, surface="Do"),
        Span(ref="concept:you", start=3, end=6, surface="you"),
        Span(ref=refs[1], start=7, end=12, surface="speak"),
        Span(ref=refs[2], start=13, end=20, surface="English"),
    ))
    levels = suffix_fade_levels(material, refs, "en")

    assert levels[-1].sentence == "____ ____ ____ ____?"
    assert levels[-1].answer == "Do you speak English"
    assert not any(level.sentence == "____ you ____ ____?" for level in levels)


def test_progression_report_includes_dependency_checks_and_review_appendix(dependency_level: CompiledLevel) -> None:
    level = dependency_level
    plans = [plan_lesson(level, task, strategy="static", mode="text") for task in level.tasks[:2]]

    report = render_progression_report(level, plans, title="Test Progression")

    assert "## Summary" in report
    assert "Dependency check: OK" in report
    assert "## Individual Exercises For Review" in report
    assert "greetings" in report
    assert "responses" in report

    assert "Support-only context: Anna, Thomas" in report
    assert "Prior course concepts used: hello, hi" in report
    assert "Dependency issues:" not in report


def test_progression_report_flags_annotations_before_their_course_dependencies(dependency_level: CompiledLevel) -> None:
    level = dependency_level
    reordered_level = replace(level, tasks=(level.tasks[1], level.tasks[0], *level.tasks[2:]))
    plan = plan_lesson(reordered_level, reordered_level.tasks[0], strategy="static", mode="text")

    report = render_progression_report(reordered_level, [plan], title="Reordered Progression")

    summary_line = next(line for line in report.splitlines() if "`responses`" in line)
    assert "| OK | 2 issue(s) | OK |" in summary_line
    assert "'hello' appears before any earlier lesson teaches it" in report
    assert "'hi' appears before any earlier lesson teaches it" in report


def test_introduction_resolver_uses_concrete_learner_surfaces_and_groups_only_when_needed(material_level: CompiledLevel) -> None:
    task = material_level.task_by_id["drink"]
    resolution = resolve_introduction_units(material_level, task)
    request = next(unit for unit in resolution.units if unit.text == "Coffee, please.")
    water_index = next(index for index, unit in enumerate(resolution.units) if unit.text == "Water.")
    or_index = next(index for index, unit in enumerate(resolution.units) if unit.text == "Coffee or water?")

    assert {task.concept_by_ref[ref].concept for ref in request.introduced_refs} == {"coffee", "please"}
    assert water_index < or_index
    assert request.origin == IntroductionOrigin.UTTERANCE
    assert resolution.units[water_index].introduced_refs == ("concept:water",)
    assert not resolution.unresolved_refs


def test_introduction_resolver_uses_lexical_fallback_but_rejects_abstract_structures(material_level: CompiledLevel) -> None:
    level = material_level
    lexical = level.task_by_id["drink"].concept_by_ref["concept:coffee"]
    pattern = level.task_by_id["question"].concept_by_ref["concept:speak-question"]

    def bare_task(task_id: str, concept) -> CompiledTask:
        document = TaskDocument.model_validate(
            {
                "task": task_id,
                "lessons": [
                    {
                        "title": "Hello.",
                        "type": "core",
                        "concepts": [concept.ref],
                        "exercises": [],
                    }
                ],
            }
        )
        return CompiledTask(
            task_id=task_id,
            index=1,
            outcome="",
            register="neutral",
            source_path=Path(f"{task_id}.yaml"),
            task_source=TaskSource(task_id=task_id, index=1, path=Path(f"{task_id}.yaml"), document=document),
            concepts=(replace(concept, sources=()),),
        )

    lexical_resolution = resolve_introduction_units(level, bare_task("test.lexical", lexical))
    structural_resolution = resolve_introduction_units(level, bare_task("test.structural", pattern))

    assert lexical_resolution.units[0].origin == IntroductionOrigin.LEXICAL
    assert lexical_resolution.units[0].text == "coffee"
    assert not lexical_resolution.unresolved_refs
    assert not structural_resolution.units
    assert structural_resolution.unresolved_refs == (pattern.ref,)


def test_progression_report_has_concrete_introduction_provenance_without_placeholders(material_level: CompiledLevel) -> None:
    level = material_level
    plans = [plan_lesson(level, task, strategy="static", mode="text") for task in level.tasks[:10]]

    report = render_progression_report(level, plans, title="Concrete Introductions")

    assert "| Introduction check |" in report
    assert "Coffee, please. | coffee, please | utterance" in report
    assert "Water. | water | utterance" in report
    assert "Introduction origin: utterance" in report
    assert "⟨" not in report


def test_progression_report_materializes_exercise_and_l1_support_by_mode(a1_level: CompiledLevel) -> None:
    level = a1_level
    task = level.task_by_id["cefr.a1.en.make-simple-request"]

    text_report = render_progression_report(
        level,
        [plan_lesson(level, task, strategy="static", mode="text")],
        title="Text Progression",
    )
    voice_report = render_progression_report(
        level,
        [plan_lesson(level, task, strategy="static", mode="audio")],
        title="Voice Progression",
    )

    assert "introduce" not in level.support_policy
    assert "- Mode: `text`" in text_report
    assert "| 2 | imitate | ASSEMBLE | full_sentence (runtime L1) | excuse me" in text_report
    assert "| 5 | fade | TYPED_CLOZE | concept_hint (runtime L1) | excuse me" in text_report
    assert "- Mode: `voice`" in voice_report
    assert "| 2 | imitate | REPEAT_AFTER_ME | full_sentence (runtime L1) | excuse me" in voice_report
    assert "| 5 | fade | SPOKEN_CLOZE | concept_hint (runtime L1) | excuse me" in voice_report
    assert "INVALID" not in voice_report


def test_static_scheduler_defers_introduction_until_linked_concepts_are_available(material_level: CompiledLevel) -> None:
    level = material_level
    task = level.task_by_id["drink"]

    plan = plan_lesson(level, task, strategy="static", mode="text")
    intro_step_by_label = {plan.concept_labels[ref]: step.index for step in plan.steps for ref in step.new_refs}
    report = render_progression_report(level, [plan], title="Order Drink")

    assert intro_step_by_label["water"] < intro_step_by_label["or"]
    assert "Dependency issues" not in report

    for label in ("coffee", "water"):
        ref = next(ref for ref, concept_label in plan.concept_labels.items() if concept_label == label)
        introduction = next(step for step in plan.steps if ref in step.new_refs)
        imitation = next(
            step for step in plan.steps if step.index > introduction.index and ref in step.target_refs and step.format != Format.INTRODUCE
        )
        assert introduction.material is not None
        assert imitation.material is not None
        assert imitation.material.key == introduction.material.key
        assert imitation.material.text == introduction.material.text


# --- Merged from test_lesson_planning.py ---

from pathlib import Path

import pytest

from openl2.courses.lesson_planning import compile_lesson_schedule
from openl2.courses.task_files import TaskDocument, TaskSource


def _source(index: int, task_id: str, *, expansions: list[str] | None = None, uses: list[str] | None = None) -> TaskSource:
    lessons: list[dict] = [
        {"title": "Hello.", "type": "core", "concepts": [], "exercises": []},
        {
            "type": "perform",
            "scenario": {
                "title": task_id,
                "setting": "A short interaction.",
                "turns": [
                    {"role": "partner", "text": "Hello."},
                    {
                        "role": "learner",
                        **({"expect_annotated_text": " ".join(f"[Okay](concept:{ref})." for ref in uses)} if uses else {"expect": "Okay."}),
                    },
                    {"role": "partner", "text": "Thanks."},
                ],
            },
        },
    ]
    lessons.extend(
        {
            "title": "Hello.",
            "type": "expansion",
            "name": name,
            "concepts": [f"concept:{name}"],
            "exercises": [],
        }
        for name in expansions or []
    )
    return TaskSource(
        task_id=task_id,
        index=index,
        path=Path(f"{task_id}.yaml"),
        document=TaskDocument.model_validate({"task": task_id, "outcome": task_id, "lessons": lessons}),
    )


def _keys(*sources: TaskSource) -> list[str]:
    return [item.address.key for item in compile_lesson_schedule(sources)]


def test_schedule_spreads_unrecruited_expansions_across_legal_task_gaps() -> None:
    first = _source(1, "first", expansions=["alpha", "beta", "gamma"])
    second = _source(2, "second")
    third = _source(3, "third")

    assert _keys(first, second, third) == [
        "first#core",
        "first#perform",
        "first#expansion:alpha",
        "second#core",
        "second#perform",
        "first#expansion:beta",
        "third#core",
        "third#perform",
        "first#expansion:gamma",
    ]


def test_schedule_places_recruited_expansion_before_first_downstream_use() -> None:
    first = _source(1, "first", expansions=["needed", "optional"])
    second = _source(2, "second")
    third = _source(3, "third", uses=["needed"])

    keys = _keys(first, second, third)

    assert keys.index("first#perform") < keys.index("first#expansion:needed")
    assert keys.index("first#expansion:needed") < keys.index("third#core")
    assert keys == [
        "first#core",
        "first#perform",
        "first#expansion:needed",
        "second#core",
        "second#perform",
        "first#expansion:optional",
        "third#core",
        "third#perform",
    ]


def _use_in_expansion(source: TaskSource, name: str, ref: str) -> TaskSource:
    data = source.document.model_dump(mode="json")
    lesson = next(item for item in data["lessons"] if item.get("name") == name)
    lesson["exercises"] = [{"type": "utterance", "annotated_text": f"[Okay](concept:{ref})."}]
    return TaskSource(source.task_id, source.index, source.path, TaskDocument.model_validate(data))


def test_schedule_respects_dependencies_between_sibling_expansions() -> None:
    source = _source(1, "first", expansions=["a-consumer", "z-provider"])
    source = _use_in_expansion(source, "a-consumer", "z-provider")
    keys = _keys(source, _source(2, "second"))
    assert keys.index("first#expansion:z-provider") < keys.index("first#expansion:a-consumer")


def test_schedule_respects_transitive_expansion_dependencies_and_fixed_task_order() -> None:
    source = _source(1, "first", expansions=["a", "b", "c"])
    source = _use_in_expansion(_use_in_expansion(source, "a", "b"), "b", "c")
    keys = _keys(source, _source(2, "second", uses=["a"]))
    assert keys.index("first#perform") < keys.index("first#expansion:c")
    assert keys.index("first#expansion:c") < keys.index("first#expansion:b") < keys.index("first#expansion:a")
    assert keys.index("first#expansion:a") < keys.index("second#perform")
    assert keys.index("first#core") < keys.index("second#core")


def test_schedule_rejects_an_expansion_cycle_instead_of_inventing_an_order() -> None:
    source = _source(1, "first", expansions=["a", "b"])
    source = _use_in_expansion(_use_in_expansion(source, "a", "b"), "b", "a")
    with pytest.raises(ValueError, match="cycle"):
        _keys(source)


def test_an_earlier_level_provider_does_not_create_a_false_reteaching_cycle() -> None:
    source = _source(1, "first", expansions=["a", "b"])
    source = _use_in_expansion(_use_in_expansion(source, "a", "b"), "b", "a")
    schedule = compile_lesson_schedule([source], prior_refs={"concept:a"})
    keys = [item.address.key for item in schedule]
    assert keys.index("first#expansion:b") < keys.index("first#expansion:a")
