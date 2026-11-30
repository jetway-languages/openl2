from __future__ import annotations

import pytest
from openl2.courses.inventory_models import (
    CourseConceptReferenceResolver,
    CourseConceptSet,
    CourseConceptSetInput,
    CourseConceptSetSkillInput,
    CourseInventoryAuthoringSource,
    GenuineSkill,
    GenuineSkillInput,
    LexicalConcept,
    LexicalConceptInput,
    OrthographyConcept,
    SkillConcept,
    SkillConceptInput,
    TargetCourseInventory,
    course_inventory_authoring_payload,
    lexical_concept_key,
    normalize_course_concept_sets,
)
from openl2.courses.target_authoring import course_inventory_refs, target_inventory_refs
from openl2.courses.task_material_text import build_target_concept_catalog
from openl2.languages import CANONICAL_STUDY_LANGUAGE_CODES, LANGUAGE_NAMES
from pydantic import ValidationError


def test_realization_relationship_accepts_stable_authoring_id() -> None:
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en", "concept_sets": [
            {"name": "Movement", "kind": "lexical", "concepts": [
                {"id": "move-go", "text": "go", "sense": "travel somewhere", "pos": "verb"},
            ]},
            {"name": "Past movement", "kind": "skill", "skill": {"type": "morphology"}, "concepts": [
                {"text": "went", "realizes_concept": "concept:move-go"},
            ]},
        ],
    })
    inventory = source.compile()
    assert inventory.skills[0].concepts[0].realizes_concept == inventory.concepts[0].key
    assert source.concept_sets[1].concepts[0].realizes_concept == "concept:move-go"


def test_track_provider_validation_resolves_slots_in_the_owning_level() -> None:
    source = CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "en",
        "concept_sets": [
            {"name": "Value", "level": "a1", "kind": "lexical", "concepts": [
                {"text": "coffee", "sense": "a drink"},
            ]},
            {"name": "Value", "level": "a2", "kind": "lexical", "concepts": [
                {"text": "booking", "sense": "a reservation"},
            ]},
            {"name": "Requests", "level": "a1", "kind": "skill", "skill": {"type": "syntax"},
             "concepts": [{"text": "give me <Value>"}]},
            {"name": "Requests", "level": "a2", "kind": "skill", "skill": {"type": "syntax"},
             "concepts": [{"text": "confirm <Value>"}]},
        ],
    })
    assert len(source.compile().concept_sets) == 4


def test_course_inventory_rejects_noncanonical_study_language_alias() -> None:
    with pytest.raises(ValidationError, match="use 'nl-nl'"):
        CourseInventoryAuthoringSource(course="cefr", language="nl")


def test_lexical_source_key_is_deterministic_from_complete_identity() -> None:
    first = lexical_concept_key("fr", "voler", "move through the air using wings", "verb")
    second = lexical_concept_key("fr", "voler", "move through the air using wings", "verb")
    theft = lexical_concept_key("fr", "voler", "take another person's property without permission", "verb")

    assert first == second
    assert first != theft


def test_lexical_concept_requires_a_sense() -> None:
    with pytest.raises(ValidationError):
        LexicalConcept(key="bus", language="en", text="bus", sense="")
    with pytest.raises(ValidationError, match="Concept sense must not be empty"):
        LexicalConcept(key="bus", language="en", text="bus", sense=".")


def test_no_skill_concept_set_can_mix_lexical_and_orthography_concepts() -> None:
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "mandarin-a1",
            "language": "zh-cn",
            "concept_sets": [
                {
                    "name": "Banking and written forms",
                    "concepts": [
                        {"kind": "lexical", "text": "银行", "sense": "bank", "pos": "noun"},
                        {"kind": "orthography", "text": "行"},
                    ],
                }
            ],
        }
    ).compile()

    orthography = next(concept for concept in inventory.concepts if isinstance(concept, OrthographyConcept))
    assert orthography.text == "行"
    assert orthography.sense is None
    assert orthography.key in inventory.concept_sets[0].concepts


def test_skill_concept_senses_disambiguate_same_text_inside_one_skill() -> None:
    skill = GenuineSkillInput(
        name="Relativsätze im Nominativ und Akkusativ",
        type="clause_linking",
        concepts=[
            SkillConceptInput(kind="skill", text="<Nomen>, der <Verb>"),
            SkillConceptInput(kind="skill", text="<Nomen>, die <Verb>", sense="Femininum Singular im Nominativ"),
            SkillConceptInput(kind="skill", text="<Nomen>, die <Verb>", sense="Plural aller Genera im Nominativ"),
            SkillConceptInput(kind="skill", text="<Nomen>, den <Subjekt> <Verb>"),
        ],
    ).resolve("de")

    assert [concept.sense for concept in skill.concepts] == [
        None,
        "Femininum Singular im Nominativ",
        "Plural aller Genera im Nominativ",
        None,
    ]


def test_identical_skill_concept_phrases_use_senses_only_for_distinct_identities() -> None:
    skill = GenuineSkill(
        key="pronomen",
        language="de",
        name="Personalpronomen verwenden",
        type="function_words",
        concepts=[
            SkillConcept(key="sie-singular", text="sie", sense="dritte Person Singular feminin", pos="pronoun"),
            SkillConcept(key="sie-plural", text="sie", sense="dritte Person Plural", pos="pronoun"),
        ],
    )

    assert [concept.sense for concept in skill.concepts] == ["dritte Person Singular feminin", "dritte Person Plural"]
    with pytest.raises(ValidationError, match="require distinct non-null senses"):
        GenuineSkill(
            key="pronomen",
            language="de",
            name="Personalpronomen verwenden",
            type="function_words",
            concepts=[
                SkillConcept(key="sie-singular", text="sie", sense="dritte Person Singular feminin", pos="pronoun"),
                SkillConcept(key="sie-plural", text="sie", pos="pronoun"),
            ],
        )


def test_concept_phrase_rejects_parentheses_and_square_brackets() -> None:
    with pytest.raises(ValidationError, match="parentheses or square brackets"):
        SkillConcept(key="sie-plural", text="sie (Plural)")
    with pytest.raises(ValidationError, match="parentheses or square brackets"):
        LexicalConcept(key="bank", language="de", text="Bank [Finanzen]", sense="Finanzinstitut")


def test_target_inventory_rejects_unknown_set_member() -> None:
    with pytest.raises(ValidationError, match="unknown Concepts"):
        TargetCourseInventory(
            course="sample",
            language="en",
            concept_sets=[CourseConceptSet(key="transport", name="Transportation", concepts=["missing"])],
        )


def test_concept_decomposition_is_literal_course_metadata(mocker) -> None:
    resolver_init = mocker.spy(CourseConceptReferenceResolver, "__init__")
    inventory = normalize_course_concept_sets(
        course="sample",
        language="nl-nl",
        concept_sets=[
            CourseConceptSetInput(name="naam", concepts=["concept:ik"]),
            CourseConceptSetInput(
                name="Voorstellen",
                skill=CourseConceptSetSkillInput(type="construction"),
                concepts=[
                    SkillConceptInput(
                        kind="skill",
                        id="name-frame",
                        text="ik heet <naam>",
                        decomposition="[ik](concept:ik) [heet](concept:heten) <naam>",
                    ),
                    SkillConceptInput(
                        kind="skill",
                        id="question-frame",
                        text="heet ik <naam>",
                        decomposition="[heet](concept:heten) [ik](concept:ik) <naam>",
                    ),
                    SkillConceptInput(kind="skill", id="ik", text="ik"),
                    SkillConceptInput(kind="skill", id="heten", text="heten"),
                ],
            )
        ],
    )

    frame = next(concept for concept in inventory.skills[0].concepts if concept.authoring_id == "name-frame")
    assert frame.decomposition == "[ik](concept:ik) [heet](concept:heten) <naam>"
    # Rebuilding the whole inventory index per decomposition made real course
    # compilation quadratic. Validation and catalog export each need one index.
    assert resolver_init.call_count == 1
    catalog = build_target_concept_catalog(inventory)
    assert resolver_init.call_count == 2
    components = {entry["concept"]: entry["components"] for entry in catalog.values() if "components" in entry}
    assert [part["surface"] for part in components["ik heet <naam>"]] == ["ik", "heet"]
    assert [part["ref"] for part in components["heet ik <naam>"]] == [
        part["ref"] for part in reversed(components["ik heet <naam>"])
    ]


@pytest.mark.parametrize(
    "decomposition, error",
    [
        ("[[ik](concept:name-frame)](concept:heten) heet <naam>", "cannot decompose into itself"),
        ("[[ik](concept:missing)](concept:heten) heet <naam>", "does not match the course inventory"),
        ("ik heet [<naam>](concept:ik)", "cannot annotate placeholder"),
        ("[ik](concept:missing) heet <naam>", "does not match the course inventory"),
    ],
)
def test_concept_decomposition_rejects_ambiguous_structure(decomposition: str, error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        normalize_course_concept_sets(
            course="sample",
            language="nl-nl",
            concept_sets=[
                CourseConceptSetInput(
                    name="Voorstellen",
                    skill=CourseConceptSetSkillInput(type="construction"),
                    concepts=[
                        SkillConceptInput(
                            kind="skill",
                            id="name-frame",
                            text="ik heet <naam>",
                            decomposition=decomposition,
                        ),
                        SkillConceptInput(kind="skill", id="ik", text="ik"),
                        SkillConceptInput(kind="skill", id="heten", text="heten"),
                    ],
                )
            ],
        )


def test_inline_concept_set_authoring_generates_internal_addresses() -> None:
    authored = CourseConceptSetInput(
        name="Transportation",
        concepts=[
            LexicalConceptInput(
                kind="lexical",
                text="bus",
                sense="a large road vehicle that carries passengers",
                pos="noun",
            )
        ],
    )

    inventory = normalize_course_concept_sets(course="sample", language="en", concept_sets=[authored])

    assert authored.model_dump(exclude_none=True, exclude_defaults=True) == {
        "name": "Transportation",
        "concepts": [
            {
                "kind": "lexical",
                "text": "bus",
                "sense": "a large road vehicle that carries passengers",
                "pos": "noun",
            }
        ],
    }
    assert inventory.concept_sets[0].concepts == [inventory.concepts[0].key]


def test_inline_concept_authoring_normalizes_pos_aliases() -> None:
    assert LexicalConceptInput(kind="lexical", text="ChatGPT", sense="a chatbot", pos="proper noun").pos == "proper_noun"
    assert LexicalConceptInput(kind="lexical", text="good morning", sense="a morning greeting", pos="intj").pos == "interjection"
    with pytest.raises(ValidationError, match="Unsupported canonical POS"):
        SkillConceptInput(kind="skill", text="<Subjekt> hat <Partizip II>", pos="construction")


def test_inline_authoring_reuses_one_identity_across_sets() -> None:
    bus = LexicalConceptInput(kind="lexical", text="bus", sense="a large road vehicle that carries passengers", pos="noun")

    inventory = normalize_course_concept_sets(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(name="Transportation", concepts=[bus]),
            CourseConceptSetInput(name="City life", concepts=[bus]),
        ],
    )

    assert len(inventory.concepts) == 1
    assert inventory.concept_sets[0].concepts == inventory.concept_sets[1].concepts


def test_skill_backed_concept_set_owns_one_skill() -> None:
    authored = CourseConceptSetInput(
        name="Das Präsens bilden",
        skill=CourseConceptSetSkillInput(type="morphology"),
        concepts=[SkillConceptInput(kind="skill", text="ich arbeite"), SkillConceptInput(kind="skill", text="wir arbeiten")],
    )

    inventory = normalize_course_concept_sets(course="sample", language="de", concept_sets=[authored])

    assert [skill.name for skill in inventory.skills] == ["Das Präsens bilden"]
    assert inventory.concept_sets[0].skill == inventory.skills[0].key
    assert len(inventory.concept_sets[0].concepts) == 2


def test_authoring_source_compiles_lexical_and_skill_backed_sets() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="de",
        concept_sets=[
            CourseConceptSetInput(
                name="Krankmeldung",
                concepts=[LexicalConceptInput(kind="lexical", text="krank", sense="gesundheitlich beeinträchtigt")],
            ),
            CourseConceptSetInput(
                name="Das Präsens bilden",
                skill=CourseConceptSetSkillInput(type="morphology"),
                concepts=[SkillConceptInput(kind="skill", text="ich arbeite")],
            ),
        ],
    )

    inventory = source.compile()

    assert inventory.concepts[0].sense == "gesundheitlich beeinträchtigt"
    assert inventory.skills[0].name == "Das Präsens bilden"
    unassigned_catalog = build_target_concept_catalog(inventory, frozenset())
    assert all(entry["teaching"] == "unassigned" for entry in unassigned_catalog.values())
    assert all(not entry["support_only"] for entry in unassigned_catalog.values())


def test_support_only_concept_set_resolves_without_becoming_course_targets() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="fr",
        concept_sets=[
            CourseConceptSetInput(
                name="Verbes de contexte",
                support_only=True,
                concepts=[
                    LexicalConceptInput(
                        kind="lexical",
                        id="lex-finir",
                        text="finir",
                        sense="mener une action à son terme",
                        pos="verb",
                    )
                ],
            ),
            CourseConceptSetInput(
                name="Former le subjonctif",
                skill=CourseConceptSetSkillInput(type="morphology"),
                concepts=[SkillConceptInput(kind="skill", id="subj-tu", text="tu <Verbes de contexte>es")],
            ),
        ],
    )

    inventory = source.compile()
    resolver = CourseConceptReferenceResolver(inventory)

    assert [concept.authoring_id for concept in inventory.concepts] == ["lex-finir"]
    support_ref = f"concept:{inventory.concepts[0].key}"
    assert resolver.resolve("lex-finir") == support_ref
    assert support_ref in course_inventory_refs(source)
    assert support_ref not in target_inventory_refs(source)
    assert build_target_concept_catalog(inventory)[support_ref] == {
        "kind": "lexical",
        "language": "fr",
        "concept_key": inventory.concepts[0].key,
        "skill": "",
        "skill_type": "",
        "concept": "finir",
        "concept_pos": "verb",
        "concept_sense": "mener une action à son terme",
        "teaching": "support_only",
        "support_only": True,
        "identity_key": "lexical\0fr\0finir\0mener une action à son terme\0verb",
        "inventory_owned": True,
        "concept_sets": ["Verbes de contexte"],
    }
    assert course_inventory_authoring_payload(source)["concept_sets"][0]["support_only"] is True


def test_non_support_set_membership_promotes_a_shared_identity_to_a_target() -> None:
    finir = LexicalConceptInput(
        kind="lexical",
        id="lex-finir",
        text="finir",
        sense="mener une action à son terme",
        pos="verb",
    )
    inventory = normalize_course_concept_sets(
        course="sample",
        language="fr",
        concept_sets=[
            CourseConceptSetInput(name="Verbes de contexte", support_only=True, concepts=[finir]),
            CourseConceptSetInput(name="Actions", concepts=[finir]),
        ],
    )
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="fr",
        concept_sets=[
            CourseConceptSetInput(name="Verbes de contexte", support_only=True, concepts=[finir]),
            CourseConceptSetInput(name="Actions", concepts=[finir]),
        ],
    )

    assert [concept.authoring_id for concept in inventory.concepts] == ["lex-finir"]
    assert target_inventory_refs(source) == {f"concept:{inventory.concepts[0].key}"}


def test_support_only_concept_set_cannot_define_a_skill() -> None:
    with pytest.raises(ValidationError, match="Support-only Concept Sets"):
        CourseConceptSetInput(
            name="Context morphology",
            support_only=True,
            skill=CourseConceptSetSkillInput(type="morphology"),
        )


def test_authoring_source_resolves_proposed_skill_dependency_names() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="de",
        concept_sets=[
            CourseConceptSetInput(
                name="Partizip II bilden",
                skill=CourseConceptSetSkillInput(type="morphology"),
                concepts=[SkillConceptInput(kind="skill", text="gemacht")],
            ),
            CourseConceptSetInput(
                name="Das Perfekt bilden",
                depends_on=["Partizip II bilden"],
                skill=CourseConceptSetSkillInput(type="morphology"),
                concepts=[SkillConceptInput(kind="skill", text="habe gemacht")],
            ),
        ],
    )

    inventory = source.compile()
    by_name = {concept_set.name: concept_set for concept_set in inventory.concept_sets}

    assert by_name["Das Perfekt bilden"].prerequisites == [by_name["Partizip II bilden"].key]


def test_friendly_reference_resolution_uses_text_set_or_id() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Transportation",
                concepts=[
                    LexicalConceptInput(
                        kind="lexical",
                        id="bus-vehicle",
                        text="bus",
                        sense="a large road vehicle that carries passengers",
                        pos="noun",
                    )
                ],
            ),
            CourseConceptSetInput(
                name="Restaurant work",
                concepts=[
                    LexicalConceptInput(
                        kind="lexical",
                        id="bus-tables",
                        text="bus",
                        sense="clear dirty dishes from tables",
                        pos="verb",
                    )
                ],
            ),
        ],
    )
    resolver = CourseConceptReferenceResolver(source.compile())

    vehicle = resolver.resolve("bus-vehicle")
    assert vehicle == resolver.resolve({"set": "Transportation", "text": "bus"})
    assert vehicle == resolver.resolve({"text": "bus", "pos": "noun"})
    assert resolver.authoring_value(vehicle) == "bus-vehicle"
    with pytest.raises(ValueError, match="ambiguous"):
        resolver.resolve("bus")


def test_ambiguous_text_without_ids_renders_as_structured_set_selector() -> None:
    source = CourseInventoryAuthoringSource(
        course="sample",
        language="en",
        concept_sets=[
            CourseConceptSetInput(
                name="Transportation",
                concepts=[LexicalConceptInput(kind="lexical", text="bus", sense="passenger road vehicle", pos="noun")],
            ),
            CourseConceptSetInput(
                name="Restaurant work",
                concepts=[LexicalConceptInput(kind="lexical", text="bus", sense="clear tables", pos="verb")],
            ),
        ],
    )
    resolver = CourseConceptReferenceResolver(source.compile())
    vehicle = resolver.resolve({"set": "Transportation", "text": "bus"})

    assert resolver.authoring_value(vehicle) == {"set": "Transportation", "text": "bus"}
    assert resolver.authoring_value(vehicle, annotation=True) == vehicle


def test_ambiguous_text_without_unique_set_preserves_canonical_reference() -> None:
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

    assert resolver.authoring_value(institution) == institution
    assert resolver.authoring_value(institution, annotation=True) == institution


def test_course_local_concept_ids_are_validated_and_unique() -> None:
    with pytest.raises(ValidationError, match="lowercase"):
        LexicalConceptInput(kind="lexical", id="Bus Vehicle", text="bus", sense="passenger vehicle")

    with pytest.raises(ValidationError, match="must be unique"):
        CourseInventoryAuthoringSource(
            course="sample",
            language="en",
            concept_sets=[
                CourseConceptSetInput(
                    name="Transportation",
                    concepts=[LexicalConceptInput(kind="lexical", id="bus", text="bus", sense="passenger vehicle")],
                ),
                CourseConceptSetInput(
                    name="Restaurant work",
                    concepts=[LexicalConceptInput(kind="lexical", id="bus", text="bus", sense="clear tables")],
                ),
            ],
        ).compile()


@pytest.mark.parametrize(
    ("kind", "member", "skill"),
    [
        ("lexical", {"text": "bus", "sense": "a road vehicle carrying passengers", "pos": "noun"}, None),
        ("communicative_expression", {"text": "bonjour", "sense": "saluer quelqu’un"}, None),
        ("skill", {"text": "elles parlaient"}, {"name": "Former l’imparfait", "type": "morphology"}),
        ("orthography", {"text": "行"}, None),
    ],
)
def test_set_kind_inheritance_preserves_explicit_concept_identities_and_yaml(kind, member, skill) -> None:
    raw = {"name": "Targets", "kind": kind, "concepts": [member], **({"skill": skill} if skill else {})}
    inherited = CourseConceptSetInput.model_validate(raw)
    explicit = CourseConceptSetInput.model_validate(
        {k: v for k, v in raw.items() if k != "kind"} | {"concepts": [{"kind": kind, **member}]}
    )
    source = CourseInventoryAuthoringSource(course="test", language="fr", concept_sets=[inherited])
    expected = CourseInventoryAuthoringSource(course="test", language="fr", concept_sets=[explicit])
    assert source.compile() == expected.compile()
    assert inherited.concepts[0].kind == kind
    assert "kind" not in member  # Normalization does not mutate the caller's payload.
    payload = course_inventory_authoring_payload(source)
    assert payload["concept_sets"][0]["kind"] == kind
    assert "kind" not in payload["concept_sets"][0]["concepts"][0]
    assert CourseInventoryAuthoringSource.model_validate(payload).compile() == expected.compile()
    if skill:
        compiled_skill = source.compile().skills[0]
        assert (compiled_skill.name, compiled_skill.type) == (skill["name"], skill["type"])


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"kind": "lexical", "concepts": [{"kind": "communicative_expression", "text": "bonjour", "sense": "saluer"}]}, "must match"),
        ({"kind": "skill", "concepts": []}, "requires an owning Skill"),
        ({"kind": "lexical", "skill": {"type": "morphology"}, "concepts": []}, "Only a skill Concept Set"),
        ({"kind": "skill", "skill": {"name": "Former le présent"}, "concepts": []}, "Field required"),
        ({"concepts": [{"text": "bonjour", "sense": "saluer"}]}, "Unable to extract tag"),
        ({"kind": "lexical", "concepts": [{"text": "bus"}]}, "Field required"),
        ({"kind": "orthography", "concepts": [{"text": "行", "sense": "written form"}]}, "Extra inputs"),
    ],
)
def test_set_kind_validates_member_shape_and_skill_ownership(payload, error) -> None:
    with pytest.raises(ValidationError, match=error):
        CourseConceptSetInput.model_validate({"name": "Targets", **payload})


def test_untyped_set_keeps_explicit_member_kinds_for_mixed_sets() -> None:
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "fr",
            "concept_sets": [
                {
                    "name": "Mixed",
                    "concepts": [
                        {"kind": "lexical", "text": "pardon", "sense": "action de pardonner"},
                        {"kind": "communicative_expression", "text": "pardon", "sense": "demander de répéter"},
                    ],
                }
            ],
        }
    )
    payload = course_inventory_authoring_payload(source)
    assert "kind" not in payload["concept_sets"][0]
    assert {c["kind"] for c in payload["concept_sets"][0]["concepts"]} == {"lexical", "communicative_expression"}
    assert CourseInventoryAuthoringSource.model_validate(payload).compile() == source.compile()


def test_compile_rejects_member_kind_conflict_introduced_after_validation() -> None:
    source = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "test",
            "language": "fr",
            "concept_sets": [
                {
                    "name": "Forms",
                    "kind": "orthography",
                    "concepts": [{"text": "é"}],
                }
            ],
        }
    )
    source.concept_sets[0].concepts.append(LexicalConceptInput(kind="lexical", text="été", sense="saison chaude"))
    with pytest.raises(ValueError, match="must match"):
        source.compile()
    with pytest.raises(ValidationError, match="must match"):
        CourseInventoryAuthoringSource.model_validate(course_inventory_authoring_payload(source))


# --- Merged from test_inventory_lifecycle.py ---

from pathlib import Path

import yaml

from openl2.courses.inventory_lifecycle import (
    CourseTargetCoverage,
    check_publication_readiness,
    validate_inventory_payload,
    validate_target_associations,
)


FIXTURE = Path(__file__).parent / "fixtures" / "target_inventory_issue_codes.yaml"


def _payload() -> dict:
    return {
        "course": "sample",
        "language": "de",
        "concepts": [
            {"kind": "lexical", "key": "bank-finance", "language": "de", "text": "die Bank", "sense": "Finanzinstitut", "pos": "noun"},
            {"kind": "lexical", "key": "bank-duplicate", "language": "de", "text": "die Bank", "sense": "Finanzinstitut.", "pos": "noun"},
            {"kind": "lexical", "key": "missing-sense", "language": "de", "text": "krank"},
        ],
        "concept_sets": [],
        "skills": [
            {
                "key": "articles",
                "language": "de",
                "name": "Bestimmte Artikel",
                "type": "function_words",
                "concepts": [
                    {"kind": "skill", "key": "der-one", "text": "der (Nominativ)", "feature": "formula"},
                    {"kind": "skill", "key": "der-two", "text": "der (Nominativ)"},
                    {
                        "kind": "skill",
                        "key": "der-three",
                        "text": "der (Nominativ)",
                        "sense": "Maskulinum",
                        "realizes_concept": "unknown",
                    },
                    {"kind": "skill", "key": "der-four", "text": "der (Nominativ)", "sense": "Maskulinum."},
                ],
            }
        ],
    }


def test_mutation_validation_uses_stable_identity_issue_codes() -> None:
    expected = set(yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))["mutation_validation"])

    result = validate_inventory_payload(_payload())

    assert result.accepted is False
    assert expected <= {issue.code for issue in result.issues}
    assert {issue.authority for issue in result.issues} == {"mutation_validation"}


def test_valid_inventory_does_not_run_readiness_or_audit() -> None:
    payload = {
        "course": "sample",
        "language": "de",
        "concepts": [{"kind": "lexical", "key": "krank", "language": "de", "text": "krank", "sense": "gesundheitlich beeinträchtigt"}],
        "concept_sets": [],
        "skills": [],
    }

    result = validate_inventory_payload(payload)

    assert result.accepted is True
    assert result.issues == []


def test_readiness_and_integrity_are_distinct_boundaries() -> None:
    coverage = CourseTargetCoverage(
        inventory_refs={"one", "two", "three"},
        task_targets={"one", "outside"},
        lesson_targets={"two", "outside"},
        primary_payload_targets={"three"},
    )

    integrity = validate_target_associations(coverage)
    readiness = check_publication_readiness(coverage)

    assert {issue.authority for issue in integrity} == {"mutation_validation"}
    assert {issue.authority for issue in readiness} == {"publication_readiness"}
    assert "course.lesson_target_required" in {issue.code for issue in readiness}
    assert "course.target_outside_inventory" in {issue.code for issue in integrity}
    assert all(issue.code not in yaml.safe_load(FIXTURE.read_text())["semantic_audit"] for issue in integrity + readiness)


# --- Merged from test_concept_id_text_collisions.py ---

from pathlib import Path

import pytest
import yaml

from openl2.courses.exports.compiler import compile_level_export
from openl2.courses.inventory_models import CourseConceptReferenceResolver, CourseInventoryAuthoringSource
from openl2.courses.target_authoring import render_task_authoring_payload, resolve_task_authoring_payload
from openl2.courses.task_material_text import concept_decomposition_parts
from openl2.plugins.jetway.sync import collect_level_learning_tasks, course_inventory_payload


def source(*, new_ids: bool = True) -> CourseInventoryAuthoringSource:
    return CourseInventoryAuthoringSource.model_validate({
        "course": "sample", "language": "it", "concept_sets": [
            {"name": "A1", "kind": "lexical", "concepts": [
                {"id": "la", "text": "la", "sense": "Articolo determinativo femminile singolare"},
                {"id": "te", "text": "il tè", "sense": "Bevanda"},
            ]},
            {"name": "A2", "kind": "lexical", "concepts": [
                {**({"id": "it2-objla"} if new_ids else {}), "text": "la", "sense": "Pronome oggetto femminile singolare"},
                {**({"id": "it2-tonte"} if new_ids else {}), "text": "te", "sense": "Pronome tonico di seconda persona"},
                {"id": "con-te", "text": "con te", "sense": "In tua compagnia", "decomposition": "con [te](concept:it2-tonte)"},
            ]},
        ],
    })


def test_explicit_ids_preserve_scalar_priority_and_structured_text_ambiguity() -> None:
    authored_source = source()
    original = CourseConceptReferenceResolver(authored_source.model_copy(update={"concept_sets": authored_source.concept_sets[:1]}).compile())
    resolver = CourseConceptReferenceResolver(authored_source.compile())
    old = resolver.resolve("la")
    new = resolver.resolve("it2-objla")
    assert old != new
    assert resolver.resolve("la") == original.resolve("la")
    assert resolver.resolve("te") == original.resolve("te")
    assert resolver.resolve("concept:la") == old
    assert resolver.resolve({"id": "la"}) == old
    assert resolver.resolve({"text": "la", "sense": "Pronome oggetto femminile singolare"}) == new
    with pytest.raises(ValueError, match="ambiguous"):
        resolver.resolve({"text": "la"})
    assert resolver.resolve("te") != resolver.resolve({"text": "te"})
    assert resolver.resolve({"text": "te"}) == resolver.resolve("it2-tonte")
    for candidate in resolver.candidates:
        assert resolver.resolve(resolver.authoring_value(candidate.ref, annotation=True)) == candidate.ref


def test_idless_text_shadowing_is_still_rejected() -> None:
    with pytest.raises(ValueError, match="conflicts with another Concept's text reference"):
        source(new_ids=False).compile()


@pytest.mark.parametrize("old_kind,new_kind", [("skill", "skill"), ("skill", "lexical"), ("lexical", "skill")])
def test_explicit_shadowing_across_skill_and_lexical_concepts(old_kind: str, new_kind: str) -> None:
    groups = [
        {"name": name, "kind": kind, **({"skill": {"type": "function_words"}} if kind == "skill" else {}),
         "concepts": [{"id": identifier, "text": "la", "sense": meaning}]}
        for name, kind, identifier, meaning in [
            ("Articoli", old_kind, "la", "Articolo determinativo femminile singolare"),
            ("Pronomi", new_kind, "it2-objla", "Pronome oggetto femminile singolare"),
        ]
    ]
    inventory = CourseInventoryAuthoringSource.model_validate({"course": "sample", "language": "it", "concept_sets": groups}).compile()
    resolver = CourseConceptReferenceResolver(inventory)
    assert resolver.resolve("la") != resolver.resolve("it2-objla")
    with pytest.raises(ValueError, match="ambiguous"):
        resolver.resolve({"text": "la"})


def test_annotations_decomposition_and_export_keep_distinct_identities(tmp_path: Path) -> None:
    inventory_source = source()
    inventory = inventory_source.compile()
    resolver = CourseConceptReferenceResolver(inventory)
    refs = {identifier: resolver.resolve(identifier) for identifier in ("la", "te", "it2-objla", "it2-tonte")}
    authored = {"task": "sample.a2.pronomi", "outcome": "Use distinct forms", "lessons": [{
        "type": "core", "title": "La vedo.", "concepts": list(refs), "exercises": [
            {"type": "utterance", "id": "EX01", "text": "la la il tè te",
             "annotated_text": "[la](concept:la) [la](concept:it2-objla) [il tè](concept:te) [te](concept:it2-tonte)"},
        ],
    }]}
    canonical = resolve_task_authoring_payload(authored, resolver)
    assert render_task_authoring_payload(canonical, resolver) == authored
    assert all(ref in canonical["lessons"][0]["exercises"][0]["annotated_text"] for ref in refs.values())
    parts = concept_decomposition_parts(inventory, resolver.resolve("con-te"))
    assert [(part.ref, part.surface) for part in parts] == [(refs["it2-tonte"], "te")]

    (tmp_path / "course.yaml").write_text(yaml.safe_dump({
        "course_id": "sample", "default_track": "it",
        "default_level": "a2",
    }))
    (tmp_path / "concepts.yaml").write_text(yaml.safe_dump(inventory_source.model_dump(mode="json", exclude_none=True)))
    level = tmp_path / "a2"
    (level / "tasks").mkdir(parents=True)
    (level / "tasks.yaml").write_text("tasks: [sample.a2.pronomi]\n")
    (level / "tasks" / "pronomi.yaml").write_text(yaml.safe_dump(authored))
    original_bytes = (level / "tasks" / "pronomi.yaml").read_bytes()
    compiled = compile_level_export(level)
    assert {concept.ref for concept in compiled.tasks[0].concepts} == set(refs.values())
    exported = course_inventory_payload(compiled)
    by_key = {item["key"]: item for item in exported["lexical_concepts"]}
    assert len(by_key) == 5
    assert by_key[refs["la"].removeprefix("concept:")]["sense"] != by_key[refs["it2-objla"].removeprefix("concept:")]["sense"]
    assert by_key[resolver.resolve("con-te").removeprefix("concept:")]["components"] == [
        {"key": refs["it2-tonte"].removeprefix("concept:"), "start": 4, "end": 6},
    ]
    task = collect_level_learning_tasks(compiled)[0]
    assert set(task["concept_keys"]) == {ref.removeprefix("concept:") for ref in refs.values()}
    assert task["lessons"][0]["exercise_templates"][0]["annotated_text"] == canonical["lessons"][0]["exercises"][0]["annotated_text"]
    assert (level / "tasks" / "pronomi.yaml").read_bytes() == original_bytes
