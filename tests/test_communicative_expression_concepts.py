from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openl2.courses import task_state
from openl2.courses.inventory_lifecycle import validate_inventory_payload
from openl2.courses.inventory_models import (
    CommunicativeExpressionConceptInput,
    CourseConceptReferenceResolver,
    CourseConceptSetInput,
    CourseConceptSetSkillInput,
    CourseInventoryAuthoringSource,
    InheritedConceptInput,
    OrthographyConceptInput,
    SkillConceptInput,
    course_inventory_authoring_payload,
)
from openl2.courses.target_authoring import (
    add_course_concept_set_members,
)
from openl2.courses.task_material_text import build_target_concept_catalog
from openl2.plugins.jetway.sync import course_inventory_payload


def source():
    return CourseInventoryAuthoringSource.model_validate(
        {
            "course": "repair",
            "language": "fr",
            "concept_sets": [
                {
                    "name": "Communication",
                    "concepts": [
                        {"kind": "communicative_expression", "text": "pardon", "sense": "demander de répéter"},
                        {"kind": "communicative_expression", "text": "pardon", "sense": "présenter des excuses"},
                    ],
                },
                {"name": "Vocabulary", "concepts": [{"kind": "lexical", "text": "pardon", "sense": "demander de répéter"}]},
            ],
        }
    )


def test_communicative_expressions_compile_serialize_and_publish_without_skills(tmp_path, monkeypatch):
    authored = source()
    inventory = authored.compile()
    assert not inventory.skills
    assert len({c.key for c in inventory.concepts}) == 3
    assert CourseInventoryAuthoringSource.model_validate(course_inventory_authoring_payload(authored)).compile() == inventory
    catalog = build_target_concept_catalog(inventory)
    assert {r["kind"] for r in catalog.values()} == {"communicative_expression", "lexical"}
    context = SimpleNamespace(target_inventory=inventory, target_teaching_refs=frozenset(catalog), level_dir=tmp_path)
    payload = course_inventory_payload(context)
    assert len(payload["communicative_expression_concepts"]) == 2
    assert len(payload["lexical_concepts"]) == 1
    assert payload["skills"] == []
    assert all(c["sense"] for c in payload["communicative_expression_concepts"])


def test_old_skill_type_and_untyped_inventory_are_rejected():
    with pytest.raises(ValidationError):
        CourseConceptSetSkillInput(type="speech_act")
    with pytest.raises(ValidationError):
        CourseInventoryAuthoringSource.model_validate(
            {"course": "x", "language": "fr", "concept_sets": [{"name": "x", "concepts": [{"text": "pardon", "sense": "apologize"}]}]}
        )




def test_mixed_set_keeps_separate_coverage_thresholds(tmp_path, monkeypatch):

    authored = source()
    authored.concept_sets[0].concepts.append(authored.concept_sets.pop().concepts[0])
    monkeypatch.setattr(task_state, "infer_target_from_path", lambda _: SimpleNamespace(track_root=tmp_path))
    monkeypatch.setattr(task_state, "load_course_inventory", lambda _: authored)
    groups = task_state._inventory_groups(tmp_path)
    assert {g["kind"]: len(g["refs"]) for g in groups} == {"communicative_expression": 2, "lexical": 1}
    assert {task_state._inventory_coverage(g, set()).threshold for g in groups} == {1.0, 0.2}


def test_skill_realization_cannot_point_to_a_communicative_expression():

    authored = source()
    speech_key = authored.compile().concepts[0].key
    authored.concept_sets.append(
        CourseConceptSetInput(
            name="Former le présent",
            skill=CourseConceptSetSkillInput(type="morphology"),
            concepts=[SkillConceptInput(kind="skill", text="je pardonne", realizes_concept=speech_key)],
        )
    )
    with pytest.raises(ValueError, match="Lexical Concept"):
        authored.compile()


def test_mcp_member_tool_supports_explicit_or_inherited_kinds_without_a_lexical_shortcut(mcp_server):

    schema = mcp_server._tool_manager._tools
    assert "apply_add_course_concept_set_expressions" not in schema
    parameters = schema["apply_add_course_concept_set_members"].parameters
    explicit, inherited = parameters["properties"]["concepts"]["items"]["anyOf"]
    assert explicit["discriminator"]["propertyName"] == "kind"
    assert set(explicit["discriminator"]["mapping"]) == {
        "lexical",
        "communicative_expression",
        "orthography",
    }
    assert inherited == {"$ref": "#/$defs/InheritedConceptInput"}


def test_member_addition_cannot_infer_kind_when_the_set_has_none():
    result = add_course_concept_set_members(
        source(), concept_set_name="Communication", concepts=[InheritedConceptInput(text="merci", sense="remercier quelqu’un")]
    )
    assert not result.accepted
    assert result.blockers[0]["code"] == "concept_set.invalid"


def test_adding_communicative_expression_members_is_idempotent_and_preserves_kind():

    authored = source()
    concept = CommunicativeExpressionConceptInput(kind="communicative_expression", text="pardon", sense="demander de répéter")
    result = add_course_concept_set_members(authored, concept_set_name="Communication", concepts=[concept, concept])
    assert result.accepted
    assert len(result.source.compile().concepts) == 3
    assert all(m["disposition"] == "reused" for m in result.mappings)


def test_selector_distinguishes_kind_when_wording_and_sense_are_identical():

    resolver = CourseConceptReferenceResolver(source().compile())
    selector = {"text": "pardon", "sense": "demander de répéter"}
    with pytest.raises(ValueError, match="ambiguous"):
        resolver.resolve(selector)
    lexical = resolver.resolve({**selector, "kind": "lexical"})
    speech = resolver.resolve({**selector, "kind": "communicative_expression"})
    assert lexical != speech


def test_lifecycle_validation_accepts_distinct_kinds_and_orthography():

    authored = source()
    authored.concept_sets[0].concepts.append(OrthographyConceptInput(kind="orthography", text="é"))
    result = validate_inventory_payload(authored.compile().model_dump(mode="json"))
    assert result.accepted, result.issues


@pytest.mark.parametrize("kind", ["lexical", "communicative_expression"])
def test_concept_set_identity_includes_pos_and_still_rejects_exact_duplicates(kind):

    payload = {
        "name": "Forms",
        "concepts": [{"kind": kind, "text": "bien", "sense": "ce qui est bon", "pos": pos} for pos in ["noun", "adjective"]],
    }
    concept_set = CourseConceptSetInput.model_validate(payload)
    compiled = CourseInventoryAuthoringSource(course="forms", language="fr", concept_sets=[concept_set]).compile()
    assert len({c.key for c in compiled.concepts}) == 2
    assert {c.pos for c in compiled.concepts} == {"noun", "adjective"}
    payload["concepts"].append({**payload["concepts"][0], "text": " bien "})
    with pytest.raises(ValidationError, match="identities must be unique"):
        CourseConceptSetInput.model_validate(payload)


def test_communicative_expression_rejects_productive_slots():
    with pytest.raises(ValidationError, match="productive slots"):
        CommunicativeExpressionConceptInput(kind="communicative_expression", text="je m'appelle <name>", sense="dire son prénom")
