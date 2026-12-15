from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from openl2.courses import io, target_authoring
from openl2.courses.inventory_models import (
    CourseConceptReferenceResolver,
    CourseConceptSetInput,
    CourseConceptSetSkillInput,
    CourseInventoryAuthoringSource,
    LexicalConceptInput,
    SkillConceptInput,
    lexical_concept_key,
)
from openl2.courses.operations import ConceptGlossUpdate, UpdateConceptGlossesOp
from openl2.courses.target_authoring import (
    LessonTargetsEdit,
    TargetReferenceReplacement,
    TargetTaskCreate,
    TargetTaskEdit,
    add_course_concept_sets,
    add_course_concept_set_expressions,
    course_authoring_content_hash,
    load_course_inventory,
    revise_course_inventory,
    render_task_authoring_payload,
    save_course_inventory,
    resolve_task_authoring_payload,
)
from openl2.courses.target_validation import validate_target_course
from openl2.courses.concept_proposals import ProposedLexicalConcept, ConceptQuery, ConceptSuggestion, ConceptSuggestionResult
from openl2.courses.workspace import CourseWorkspace


def _lexical_result(index: int, text: str, sense: str, pos: str = "noun") -> ConceptSuggestionResult:
    return ConceptSuggestionResult(
        index=index,
        suggestions=[
            ConceptSuggestion(
                candidate_id=f"{text}-key",
                concept=ProposedLexicalConcept(
                    kind="lexical",
                    text=text,
                    sense=sense,
                    pos=pos,
                ),
            )
        ],
    )


def test_authoring_hash_and_scratch_preview_share_only_unchanged_parses(tmp_path, monkeypatch):
    inventory = CourseInventoryAuthoringSource(course="sample", language="en")
    document = tmp_path / "a1/tasks.yaml"
    document.parent.mkdir()
    text = "tasks: [sample.a1.en.greet]\n"
    document.write_text(text)
    scratch = tmp_path / "scratch.yaml"
    scratch.write_text(text)
    io.invalidate_yaml_cache()
    load = yaml.load
    parses = []

    def record(stream, *args, **kwargs):
        parses.append(stream)
        return load(stream, *args, **kwargs)

    monkeypatch.setattr(yaml, "load", record)
    before = course_authoring_content_hash(tmp_path, inventory)
    io.load_yaml(scratch)["tasks"].clear()
    assert io.load_yaml(document)["tasks"] == ["sample.a1.en.greet"]
    assert course_authoring_content_hash(tmp_path, inventory) == before
    assert len(parses) == 1

    # An editor can replace a file without changing its length or timestamp.
    stat = document.stat()
    scratch.write_text(text.replace("greet", "leave"))
    os.utime(scratch, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    scratch.replace(document)
    assert course_authoring_content_hash(tmp_path, inventory) != before
    assert io.load_yaml(document)["tasks"] == ["sample.a1.en.leave"]
    assert len(parses) == 2
    document.unlink()
    with pytest.raises(FileNotFoundError):
        io.load_yaml(document)


@pytest.mark.parametrize("shared_membership", [False, True])
def test_skill_type_inference_emits_each_reference_once_across_sets(shared_membership: bool) -> None:
    current = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Present forms",
                skill=CourseConceptSetSkillInput(name="Choosing present forms", type="syntax"),
                concepts=[SkillConceptInput(kind="skill", text="I work")],
            ),
            CourseConceptSetInput(
                name="More present forms",
                level="a2",
                skill=CourseConceptSetSkillInput(name="Choosing present forms", type="syntax"),
                concepts=[SkillConceptInput(kind="skill", text="we work")],
            ),
        ],
    )
    if not shared_membership:
        current.concept_sets[0].concepts.extend(current.concept_sets.pop().concepts)
    proposed = current.model_copy(deep=True)
    for concept_set in proposed.concept_sets:
        concept_set.skill.type = "morphology"

    replacements = target_authoring.infer_skill_type_reference_replacements(current, proposed)

    old_skill = current.compile().skills[0]
    new_skill = proposed.compile().skills[0]
    assert len(replacements) == 2
    assert {(item.from_ref, item.to_ref) for item in replacements} == {
        (f"concept:{old_skill.key}.{concept.key}", f"concept:{new_skill.key}.{concept.key}")
        for concept in old_skill.concepts
    }
    assert target_authoring.infer_skill_type_reference_replacements(current, current) == []


def test_add_concept_sets_adds_one_atomic_mixed_batch() -> None:
    source = CourseInventoryAuthoringSource(course="sample", language="en")

    result = add_course_concept_sets(
        source,
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="nausea", sense="a feeling of sickness", pos="noun")],
            ),
            CourseConceptSetInput(
                name="Using have in the present",
                skill=CourseConceptSetSkillInput(type="morphology"),
                concepts=[SkillConceptInput(kind="skill", text="I have <Symptoms>")],
            ),
        ],
    )

    assert result.accepted
    assert result.source is not None
    assert [concept_set.name for concept_set in result.source.concept_sets] == ["Symptoms", "Using have in the present"]
    assert result.mappings[0]["concept_set_ref"].startswith("concept_set:")
    assert result.mappings[1]["skill_ref"].startswith("skill:")


def test_add_expressions_resolves_complete_batch_and_is_idempotent() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[CourseConceptSetInput(name="Symptoms")],
    )
    expressions = [ConceptQuery(query="nausea")]

    def resolver(_: list[ConceptQuery]) -> list[ConceptSuggestionResult]:
        return [_lexical_result(0, "nausea", "a feeling of sickness with an urge to vomit")]

    first = add_course_concept_set_expressions(
        source,
        concept_set_name="Symptoms",
        expressions=expressions,
        resolver=resolver,
    )
    assert first.accepted
    assert first.source is not None
    second = add_course_concept_set_expressions(
        first.source,
        concept_set_name="Symptoms",
        expressions=expressions,
        resolver=resolver,
    )

    assert second.accepted
    assert second.source is not None
    assert len(second.source.concept_sets[0].concepts) == 1


def test_resolution_blocker_leaves_source_unchanged() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[CourseConceptSetInput(name="Ambiguous")],
    )
    blocker = ConceptSuggestionResult(
        index=0,
        suggestions=[
            ConceptSuggestion(
                candidate_id="bus-vehicle",
                concept=ProposedLexicalConcept(kind="lexical", text="bus", sense="a passenger vehicle"),
            ),
            ConceptSuggestion(
                candidate_id="bus-clear-table",
                concept=ProposedLexicalConcept(kind="lexical", text="bus", sense="clear a table"),
            ),
        ],
    )

    result = add_course_concept_set_expressions(
        source,
        concept_set_name="Ambiguous",
        expressions=[ConceptQuery(query="bus")],
        resolver=lambda _: [blocker],
    )

    assert not result.accepted
    assert result.source is None
    assert result.blockers[0]["code"] == "concept.selection_required"
    assert source.concept_sets[0].concepts == []


def test_add_concept_sets_rejects_duplicate_set_identity_without_partial_write() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="de",
        concept_sets=[CourseConceptSetInput(name="Vergangenheit")],
    )

    result = add_course_concept_sets(
        source,
        concept_sets=[CourseConceptSetInput(name="Vergangenheit")],
    )

    assert not result.accepted
    assert result.source is None
    assert result.blockers[0]["code"] == "concept_set.invalid"
    assert len(source.concept_sets) == 1


def test_target_course_validation_resolves_new_refs_without_skills_yaml(tmp_path: Path) -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="fever", sense="an abnormally high body temperature", pos="noun")],
            )
        ],
    )
    save_course_inventory(tmp_path / "concepts.yaml", source)
    ref = f"concept:{source.compile().concepts[0].key}"
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks.yaml").write_text("tasks:\n- sample.report\n", encoding="utf-8")
    (tmp_path / "tasks" / "report.yaml").write_text(
        yaml.safe_dump(
            {
                "task": "sample.report",
                "outcome": "report a fever",
                "lessons": [{"title": "Hello.", "type": "core", "concepts": [ref]}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = validate_target_course(tmp_path)

    assert result.accepted
    assert result.task_refs == {ref}
    assert result.mutation_issues == []
    assert result.readiness_issues == []


def test_task_payload_round_trips_friendly_concept_references() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Greetings",
                concepts=[LexicalConceptInput(kind="lexical", text="hello", sense="a greeting", pos="interjection")],
            ),
            CourseConceptSetInput(
                name="Transportation",
                concepts=[LexicalConceptInput(kind="lexical", id="bus-vehicle", text="bus", sense="passenger vehicle", pos="noun")],
            ),
        ],
    )
    authored = {
        "task": "sample.greet",
        "lessons": [
            {
                "title": "Hello.",
                "type": "core",
                "concepts": ["hello", "bus-vehicle"],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": ["hello"],
                        "text": "Hello.",
                        "annotated_text": "[Hello](concept:hello).",
                    }
                ],
            }
        ],
    }

    compiled = resolve_task_authoring_payload(authored, source)

    assert all(ref.startswith("concept:") for ref in compiled["lessons"][0]["concepts"])
    assert render_task_authoring_payload(compiled, source) == authored


def test_task_payload_preserves_canonical_refs_when_friendly_refs_are_ambiguous() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Finance",
                concepts=[
                    LexicalConceptInput(kind="lexical", text="bank", sense="a financial institution", pos="noun"),
                    LexicalConceptInput(kind="lexical", text="bank", sense="the land beside a river", pos="noun"),
                ],
            )
        ],
    )
    resolver = CourseConceptReferenceResolver(source.compile())
    institution = resolver.resolve({"text": "bank", "sense": "a financial institution"})
    canonical = {
        "task": "sample.bank",
        "lessons": [
            {
                "title": "Hello.",
                "type": "core",
                "concepts": [institution],
                "exercises": [
                    {
                        "type": "presentation",
                        "presentation_concepts": [institution],
                        "annotated_text": f"Visit the [bank]({institution}).",
                        "expect_annotated_text": f"I visited the [bank]({institution}).",
                    }
                ],
            }
        ],
    }

    authored = render_task_authoring_payload(canonical, source)

    assert authored["lessons"][0]["concepts"] == [institution]
    assert authored["lessons"][0]["exercises"][0]["presentation_concepts"] == [institution]
    assert authored["lessons"][0]["exercises"][0]["annotated_text"] == f"Visit the [bank]({institution})."
    assert authored["lessons"][0]["exercises"][0]["expect_annotated_text"] == f"I visited the [bank]({institution})."
    assert resolve_task_authoring_payload(authored, source) == canonical


def _revision_course(tmp_path: Path) -> tuple[CourseInventoryAuthoringSource, str]:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="fever", sense="a high body temperature", pos="noun")],
            )
        ],
    )
    save_course_inventory(tmp_path / "concepts.yaml", source)
    ref = f"concept:{source.compile().concepts[0].key}"
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks.yaml").write_text("tasks:\n- sample.report\n", encoding="utf-8")
    (tmp_path / "tasks" / "report.yaml").write_text(
        yaml.safe_dump(
            {
                "task": "sample.report",
                "outcome": "report a fever",
                "lessons": [
                    {
                        "title": "Hello.",
                        "type": "core",
                        "concepts": [ref],
                        "annotated_text": f"[fever]({ref})",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return source, ref


def test_revision_compiles_existing_and_proposed_inventory_once_each(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proposal, _ = _revision_course(tmp_path)
    revision = course_authoring_content_hash(tmp_path)
    compile_source = CourseInventoryAuthoringSource.compile
    calls = []

    def count_compile(source):
        calls.append(source)
        return compile_source(source)

    monkeypatch.setattr(CourseInventoryAuthoringSource, "compile", count_compile)
    result = revise_course_inventory(tmp_path, expected_content_hash=revision, source=proposal)
    assert result.accepted
    assert len(calls) == 2
    assert sum(source is proposal for source in calls) == 1


def test_inventory_revision_replaces_immutable_identity_and_cascades_all_task_refs(tmp_path: Path) -> None:
    current, old_ref = _revision_course(tmp_path)
    replacement = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[
                    LexicalConceptInput(
                        kind="lexical",
                        text="fever",
                        sense="an abnormally high body temperature caused by illness",
                        pos="noun",
                    )
                ],
            )
        ],
    )
    new_ref = f"concept:{replacement.compile().concepts[0].key}"

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=replacement,
        reference_replacements=[TargetReferenceReplacement(from_ref=old_ref, to_ref=new_ref)],
    )

    assert result.accepted
    assert result.changed == ["concepts.yaml", "tasks/report.yaml"]
    task = (tmp_path / "tasks" / "report.yaml").read_text(encoding="utf-8")
    assert old_ref not in task
    assert "concept:fever" in task
    assert yaml.safe_load(task)["lessons"][0]["concepts"] == ["fever"]
    assert load_course_inventory(tmp_path / "concepts.yaml") == replacement


def test_inventory_revision_resolves_friendly_replacement_target_against_proposed_inventory(tmp_path: Path) -> None:
    current, old_ref = _revision_course(tmp_path)
    replacement = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[
                    LexicalConceptInput(
                        kind="lexical",
                        id="illness-fever",
                        text="fever",
                        sense="an abnormally high body temperature caused by illness",
                        pos="noun",
                    )
                ],
            )
        ],
    )

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=replacement,
        reference_replacements=[TargetReferenceReplacement(from_ref=old_ref, to_ref="concept:illness-fever")],
    )

    assert result.accepted
    task = yaml.safe_load((tmp_path / "tasks" / "report.yaml").read_text(encoding="utf-8"))
    assert task["lessons"][0]["concepts"] == ["illness-fever"]
    assert "(concept:illness-fever)" in task["lessons"][0]["annotated_text"]


def test_gloss_update_operation_cascades_task_and_realization_refs(tmp_path: Path) -> None:
    old_sense = "a high body temperature"
    new_sense = "an abnormally high body temperature caused by illness"
    old_key = lexical_concept_key("en", "fever", old_sense, "noun")
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="fever", sense=old_sense, pos="noun")],
            ),
            CourseConceptSetInput(
                name="Describe a symptom",
                skill=CourseConceptSetSkillInput(type="construction"),
                concepts=[SkillConceptInput(kind="skill", text="have fever", realizes_concept=old_key)],
            ),
        ],
    )
    save_course_inventory(tmp_path / "concepts.yaml", source)
    old_ref = f"concept:{old_key}"
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks.yaml").write_text("tasks:\n- sample.report\n", encoding="utf-8")
    (tmp_path / "tasks" / "report.yaml").write_text(
        yaml.safe_dump(
            {
                "task": "sample.report",
                "outcome": "report a fever",
                "lessons": [{"title": "Hello.", "type": "core", "concepts": [old_ref]}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    workspace = CourseWorkspace(tmp_path, language="en")
    operation = UpdateConceptGlossesOp(
        expected_content_hash=course_authoring_content_hash(tmp_path),
        updates=(
            ConceptGlossUpdate(
                concept_set="Symptoms",
                text="fever",
                old_sense=old_sense,
                new_sense=new_sense,
                pos="noun",
            ),
        ),
    )

    changed = workspace.apply(operation)

    updated = load_course_inventory(tmp_path / "concepts.yaml")
    new_key = lexical_concept_key("en", "fever", new_sense, "noun")
    assert sorted(path.relative_to(tmp_path).as_posix() for path in changed) == ["concepts.yaml", "tasks/report.yaml"]
    assert updated.concept_sets[0].concepts[0].sense == new_sense
    assert updated.concept_sets[1].concepts[0].realizes_concept == new_key
    task = yaml.safe_load((tmp_path / "tasks" / "report.yaml").read_text(encoding="utf-8"))
    resolved = resolve_task_authoring_payload(task, updated)
    assert resolved["lessons"][0]["concepts"] == [f"concept:{new_key}"]


def test_inventory_revision_rejects_stale_hash_without_writing(tmp_path: Path) -> None:
    current, _ = _revision_course(tmp_path)
    before = (tmp_path / "concepts.yaml").read_bytes()

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash="sha256:stale",
        source=current,
    )

    assert not result.accepted
    assert result.blockers[0]["code"] == "inventory.revision_conflict"
    assert (tmp_path / "concepts.yaml").read_bytes() == before


def test_inventory_revision_edits_task_outcome_and_order_atomically(tmp_path: Path) -> None:
    current, _ = _revision_course(tmp_path)
    second_ref = f"concept:{current.compile().concepts[0].key}"

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=current,
        task_creations=[
            TargetTaskCreate(
                task_id="sample.practice",
                outcome="practice reporting a fever",
                lessons=[{"title": "I have a fever.", "concepts": [second_ref]}],
            )
        ],
        task_edits=[TargetTaskEdit(task_id="sample.report", outcome="briefly report a fever")],
        task_order=["sample.practice", "sample.report"],
    )

    assert result.accepted
    assert yaml.safe_load((tmp_path / "tasks.yaml").read_text(encoding="utf-8")) == {"tasks": ["sample.practice", "sample.report"]}
    report = yaml.safe_load((tmp_path / "tasks" / "report.yaml").read_text(encoding="utf-8"))
    assert report["outcome"] == "briefly report a fever"


def test_inventory_revision_rejects_task_order_that_omits_a_task(tmp_path: Path) -> None:
    current, _ = _revision_course(tmp_path)

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=current,
        task_order=[],
    )

    assert not result.accepted
    assert result.blockers == [
        {
            "code": "course.task_order_mismatch",
            "missing": ["sample.report"],
            "unknown": [],
        }
    ]


def test_inventory_revision_orders_only_tasks_in_requested_level(tmp_path: Path) -> None:
    current, _ = _revision_course(tmp_path)
    level = tmp_path / "a2"
    (level / "tasks").mkdir(parents=True)
    for name in ("first", "second"):
        (level / "tasks" / f"{name}.yaml").write_text(
            yaml.safe_dump({"task": f"sample.{name}", "outcome": name, "lessons": []}),
            encoding="utf-8",
        )
    (level / "tasks.yaml").write_text("tasks:\n- sample.first\n- sample.second\n", encoding="utf-8")
    outside_before = (tmp_path / "tasks.yaml").read_bytes()

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=current,
        task_root=level,
        task_order=["sample.second", "sample.first"],
    )

    assert result.accepted
    assert "a2/tasks.yaml" in result.changed
    assert yaml.safe_load((level / "tasks.yaml").read_text())["tasks"] == ["sample.second", "sample.first"]
    assert (tmp_path / "tasks.yaml").read_bytes() == outside_before


def test_inventory_revision_rejects_unmapped_removed_target_without_writing(tmp_path: Path) -> None:
    current, old_ref = _revision_course(tmp_path)
    empty = CourseInventoryAuthoringSource(course="sample", language="en")
    before = (tmp_path / "concepts.yaml").read_bytes()

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=empty,
    )

    assert not result.accepted
    assert result.blockers == [{"code": "course.target_outside_inventory", "path": "tasks/report.yaml", "ref": old_ref}]
    assert (tmp_path / "concepts.yaml").read_bytes() == before


def test_inventory_revision_can_place_ordered_lesson_targets(tmp_path: Path) -> None:
    current, existing_ref = _revision_course(tmp_path)
    expanded = current.model_copy(
        update={
            "concept_sets": [
                *current.concept_sets,
                CourseConceptSetInput(
                    name="Nausea",
                    concepts=[
                        LexicalConceptInput(
                            kind="lexical",
                            text="nausea",
                            sense="a feeling of sickness with an urge to vomit",
                            pos="noun",
                        )
                    ],
                ),
            ]
        },
        deep=True,
    )
    nausea = next(concept for concept in expanded.compile().concepts if concept.text == "nausea")
    nausea_ref = f"concept:{nausea.key}"

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=expanded,
        lesson_target_edits=[
            LessonTargetsEdit(
                task_id="sample.report",
                lesson_index=0,
                concepts=[existing_ref, nausea_ref],
            )
        ],
    )

    assert result.accepted
    payload = yaml.safe_load((tmp_path / "tasks" / "report.yaml").read_text(encoding="utf-8"))
    assert payload["lessons"][0]["concepts"] == ["fever", "nausea"]


def test_inventory_revision_creates_ordered_task_and_learn_lesson(tmp_path: Path) -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="fever", sense="a high body temperature", pos="noun")],
            )
        ],
    )
    save_course_inventory(tmp_path / "concepts.yaml", source)
    (tmp_path / "tasks.yaml").write_text("tasks: []\n", encoding="utf-8")
    ref = f"concept:{source.compile().concepts[0].key}"
    before_hash = course_authoring_content_hash(tmp_path)

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=before_hash,
        source=source,
        task_creations=[
            TargetTaskCreate(
                task_id="sample.report-fever",
                outcome="report a fever",
                lessons=[{"title": "I have a fever.", "concepts": [ref]}],
            )
        ],
    )

    assert result.accepted
    assert result.content_hash != before_hash
    assert result.changed == ["tasks.yaml", "tasks/report-fever.yaml"]
    assert yaml.safe_load((tmp_path / "tasks.yaml").read_text(encoding="utf-8")) == {"tasks": ["sample.report-fever"]}
    assert yaml.safe_load((tmp_path / "tasks" / "report-fever.yaml").read_text(encoding="utf-8")) == {
        "task": "sample.report-fever",
        "outcome": "report a fever",
        "lessons": [{"title": "I have a fever.", "type": "core", "concepts": ["fever"]}],
    }
    validation = validate_target_course(tmp_path)
    assert validation.mutation_issues == []
    assert validation.readiness_issues == []

    task_path = tmp_path / "tasks" / "report-fever.yaml"
    task_payload = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    task_payload["outcome"] = "report a high fever"
    task_path.write_text(yaml.safe_dump(task_payload, sort_keys=False), encoding="utf-8")
    stale = revise_course_inventory(
        tmp_path,
        expected_content_hash=result.content_hash or "",
        source=source,
    )
    assert not stale.accepted
    assert stale.blockers[0]["code"] == "inventory.revision_conflict"


def test_inventory_revision_rejects_created_lesson_target_outside_inventory(tmp_path: Path) -> None:
    source = CourseInventoryAuthoringSource(course="sample", language="en")
    save_course_inventory(tmp_path / "concepts.yaml", source)
    (tmp_path / "tasks.yaml").write_text("tasks: []\n", encoding="utf-8")

    result = revise_course_inventory(
        tmp_path,
        expected_content_hash=course_authoring_content_hash(tmp_path),
        source=source,
        task_creations=[
            TargetTaskCreate(
                task_id="sample.invalid",
                outcome="target an invalid concept",
                lessons=[{"title": "I have a fever.", "concepts": ["concept:not-in-inventory"]}],
            )
        ],
    )

    assert not result.accepted
    assert result.blockers == [
        {
            "code": "course.target_outside_inventory",
            "path": "tasks/invalid.yaml",
            "ref": "concept:not-in-inventory",
        }
    ]
    assert yaml.safe_load((tmp_path / "tasks.yaml").read_text(encoding="utf-8")) == {"tasks": []}
    assert not (tmp_path / "tasks" / "invalid.yaml").exists()


def test_inventory_revision_rolls_back_created_task_when_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="fever", sense="a high body temperature", pos="noun")],
            )
        ],
    )
    save_course_inventory(tmp_path / "concepts.yaml", source)
    (tmp_path / "tasks.yaml").write_text("tasks: []\n", encoding="utf-8")
    order_before = (tmp_path / "tasks.yaml").read_bytes()
    ref = f"concept:{source.compile().concepts[0].key}"
    original_write = target_authoring.write_yaml_atomic

    def fail_on_task(path: Path, document: dict) -> None:
        if path.name == "report-fever.yaml":
            raise OSError("simulated created task write failure")
        original_write(path, document)

    monkeypatch.setattr(target_authoring, "write_yaml_atomic", fail_on_task)

    with pytest.raises(OSError, match="simulated created task"):
        revise_course_inventory(
            tmp_path,
            expected_content_hash=course_authoring_content_hash(tmp_path),
            source=source,
            task_creations=[
                TargetTaskCreate(
                    task_id="sample.report-fever",
                    outcome="report a fever",
                    lessons=[{"title": "I have a fever.", "concepts": [ref]}],
                )
            ],
        )

    assert (tmp_path / "tasks.yaml").read_bytes() == order_before
    assert not (tmp_path / "tasks" / "report-fever.yaml").exists()


def test_inventory_revision_restores_all_files_when_promotion_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current, old_ref = _revision_course(tmp_path)
    replacement = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Symptoms",
                concepts=[LexicalConceptInput(kind="lexical", text="temperature", sense="a measured degree of heat", pos="noun")],
            )
        ],
    )
    new_ref = f"concept:{replacement.compile().concepts[0].key}"
    inventory_before = (tmp_path / "concepts.yaml").read_bytes()
    task_before = (tmp_path / "tasks" / "report.yaml").read_bytes()
    original_write = target_authoring.write_yaml_atomic

    def fail_on_task(path: Path, document: dict) -> None:
        if path.name == "report.yaml":
            raise OSError("simulated task write failure")
        original_write(path, document)

    monkeypatch.setattr(target_authoring, "write_yaml_atomic", fail_on_task)

    with pytest.raises(OSError, match="simulated"):
        revise_course_inventory(
            tmp_path,
            expected_content_hash=course_authoring_content_hash(tmp_path),
            source=replacement,
            reference_replacements=[TargetReferenceReplacement(from_ref=old_ref, to_ref=new_ref)],
        )

    assert (tmp_path / "concepts.yaml").read_bytes() == inventory_before
    assert (tmp_path / "tasks" / "report.yaml").read_bytes() == task_before
