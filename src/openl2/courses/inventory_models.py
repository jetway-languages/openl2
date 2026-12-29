from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
import json
from typing import Annotated, Any, Literal, Mapping

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, field_serializer, field_validator, model_serializer, model_validator
from pydantic.json_schema import SkipJsonSchema

from openl2.languages import require_canonical_study_language_code

from .annotation_syntax import decomposition_parts
from .dependency_patterns import PatternAlternatives, branch_roles, check_coverage_anchors, check_declaration, ordered_role_template, surface_element
from .construction_providers import validate_provider_inventory as _validate_provider_inventory

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ConceptKind = Literal["lexical", "communicative_expression", "skill", "orthography"]
SkillType = Literal[
    "function_words",
    "morphology",
    "syntax",
    "clause_linking",
    "word_order",
    "construction",
]


class PartOfSpeech(str, Enum):
    ADJECTIVE = "adjective"
    ADVERB = "adverb"
    ADPOSITION = "adposition"
    ARTICLE = "article"
    AUXILIARY = "auxiliary"
    CLASSIFIER = "classifier"
    CONJUNCTION = "conjunction"
    DETERMINER = "determiner"
    INTERJECTION = "interjection"
    INTERROGATIVE = "interrogative"
    NOUN = "noun"
    NUMERAL = "numeral"
    PARTICLE = "particle"
    PREPOSITION = "preposition"
    PRONOUN = "pronoun"
    PROPER_NOUN = "proper_noun"
    VERB = "verb"


_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_FORBIDDEN_PHRASE_DELIMITERS_RE = re.compile(r"[()\[\]]")
_POS_ALIASES = {
    "a": "adjective",
    "adj": "adjective",
    "adv": "adverb",
    "intj": "interjection",
    "interj": "interjection",
    "n": "noun",
    "name": "proper_noun",
    "pron": "pronoun",
    "proper noun": "proper_noun",
    "propn": "proper_noun",
    "r": "adverb",
    "s": "adjective",
    "v": "verb",
}
_VALID_POS_VALUES = {item.value for item in PartOfSpeech}


def normalize_identity_part(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", value or "").strip().split()).casefold()


def normalize_sense(value: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", value).strip().split()).rstrip(".。")
    if not normalized:
        raise ValueError("Concept sense must not be empty")
    return normalized


def normalize_pos(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().casefold().replace("-", "_")
    return _POS_ALIASES.get(normalized, normalized or None)


def validate_pos(value: str | PartOfSpeech | None) -> PartOfSpeech | None:
    canonical = normalize_pos(value)
    if canonical is not None and canonical not in _VALID_POS_VALUES:
        raise ValueError(f"Unsupported canonical POS: {canonical!r}")
    return PartOfSpeech(canonical) if canonical is not None else None


def validate_concept_phrase(value: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", value).strip().split())
    if _FORBIDDEN_PHRASE_DELIMITERS_RE.search(normalized):
        raise ValueError("Concept Phrase cannot contain parentheses or square brackets")
    return normalized


def validate_authoring_id(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = unicodedata.normalize("NFC", value.strip())
    if (
        not normalized
        or not normalized[0].isalpha()
        or normalized.lower() != normalized
        or any(not (character.isalnum() or character == "-") for character in normalized)
    ):
        raise ValueError("Concept id must begin with a lowercase letter and contain only lowercase Unicode letters, numbers, and hyphens")
    return normalized


def _semantic_key(label: str, *identity: str | None, fallback: str) -> str:
    normalized = tuple(normalize_identity_part(value) for value in identity)
    base = _NON_WORD_RE.sub("-", normalize_identity_part(label)).strip("-") or fallback
    digest = sha256("\0".join(normalized).encode("utf-8")).hexdigest()[:10]
    return f"{base}-{digest}"


def lexical_concept_key(language: str, text: str, sense: str, pos: str | None = None) -> str:
    return _semantic_key(text, language, text, sense, pos, fallback="concept")


def communicative_expression_concept_key(language: str, text: str, sense: str, pos: str | None = None) -> str:
    return _semantic_key(text, language, "communicative_expression", text, sense, pos, fallback="communicative-expression")


def orthography_concept_key(language: str, text: str) -> str:
    return _semantic_key(text, language, text, "orthography", fallback="orthography")


def skill_key(language: str, name: str, skill_type: str) -> str:
    return _semantic_key(name, language, name, skill_type, fallback="skill")


def skill_concept_key(text: str, sense: str | None = None, pos: str | None = None) -> str:
    return _semantic_key(text, text, sense, pos, fallback="skill-concept")


def course_concept_set_key(course: str, name: str, level: str | None = None) -> str:
    identity = f"{level}/{name}" if level else name
    return _semantic_key(name, course, identity, fallback="concept-set")


class LexicalConceptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["lexical"]

    id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    text: NonEmptyString
    sense: NonEmptyString
    pos: PartOfSpeech | None = None
    decomposition: NonEmptyString | None = None
    idiomatic: SkipJsonSchema[bool] = Field(default=False, exclude_if=lambda value: not value)
    features: SkipJsonSchema[dict[str, NonEmptyString]] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return validate_concept_phrase(value)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        return validate_authoring_id(value)

    @field_validator("sense")
    @classmethod
    def normalize_sense_value(cls, value: str) -> str:
        return normalize_sense(value)

    @field_validator("pos", mode="before")
    @classmethod
    def normalize_pos_value(cls, value: str | PartOfSpeech | None) -> PartOfSpeech | None:
        return validate_pos(value)

    def identity(self, language: str) -> tuple[str, str, str, str]:
        return (
            normalize_identity_part(language),
            normalize_identity_part(self.text),
            normalize_identity_part(self.sense),
            normalize_identity_part(self.pos),
        )

    def resolve(self, language: str, *, stable_ids: bool = False) -> "LexicalConcept":
        return LexicalConcept(
            key=self.id if (stable_ids and self.id) else lexical_concept_key(language, self.text, self.sense, self.pos),
            authoring_id=self.id,
            aliases=list(self.aliases),
            language=language,
            text=self.text,
            sense=self.sense,
            pos=self.pos,
            decomposition=self.decomposition,
            idiomatic=self.idiomatic,
            features=dict(self.features),
        )


class DependencyPatternInput(BaseModel):
    """Shared validation for Concept kinds that declare a dependency rule."""

    @model_validator(mode="before")
    @classmethod
    def read_named_slots(cls, value):
        if isinstance(value, dict) and value.get("pattern"):
            value = dict(value)
            without = value.pop("without", None)
            if without:
                neg_parts = [f"! {c.strip()}" for c in re.split(r"[;\n]+", str(without).strip()) if c.strip()]
                if neg_parts:
                    neg_suffix = "; " + "; ".join(neg_parts)
                    pat = value["pattern"]
                    if isinstance(pat, str):
                        value["pattern"] = pat + neg_suffix
                    elif isinstance(pat, dict) and isinstance(pat.get("any_of"), list):
                        value["pattern"] = {"any_of": [b + neg_suffix for b in pat["any_of"]]}
            named = {k: value.pop(k) for k in list(value) if k not in cls.model_fields}
            if named:
                if "roles" in value:
                    raise ValueError("Declare slots inline or in roles, once")
                value["roles"] = named
        return value

    @model_validator(mode="after")
    def check_dependency_pattern(self):
        if self.roles and self.roles.keys() & type(self).model_fields.keys():
            raise ValueError("Named slots cannot shadow Concept fields")
        check_declaration(self.pattern, self.roles)
        return self


class CommunicativeExpressionConceptInput(LexicalConceptInput):
    kind: Literal["communicative_expression"]

    graduated_by_skill: SkipJsonSchema[NonEmptyString | None] = None

    @field_validator("text")
    @classmethod
    def reject_expression_slots(cls, value: str) -> str:
        if re.search(r"<[^>]+>", value):
            raise ValueError(
                "Communicative expressions cannot declare productive slots; "
                "model slot-bearing frames as a construction Skill."
            )
        return value

    def identity(self, language: str) -> tuple[str, ...]:
        return ("communicative_expression", *super().identity(language))

    def resolve(self, language: str, *, stable_ids: bool = False) -> "CommunicativeExpressionConcept":
        return CommunicativeExpressionConcept(
            key=self.id if (stable_ids and self.id) else communicative_expression_concept_key(language, self.text, self.sense, self.pos),
            authoring_id=self.id,
            aliases=list(self.aliases),
            language=language,
            text=self.text,
            sense=self.sense,
            pos=self.pos,
            decomposition=self.decomposition,
            idiomatic=self.idiomatic,
            graduated_by_skill=self.graduated_by_skill,
        )


class OrthographyConceptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["orthography"]
    id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    text: NonEmptyString

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return validate_concept_phrase(value)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        return validate_authoring_id(value)

    @property
    def identity(self) -> tuple[str, str]:
        return ("orthography", normalize_identity_part(self.text))

    def resolve(self, language: str, *, stable_ids: bool = False) -> "OrthographyConcept":
        return OrthographyConcept(
            key=self.id if (stable_ids and self.id) else orthography_concept_key(language, self.text),
            authoring_id=self.id,
            aliases=list(self.aliases),
            language=language,
            text=self.text,
        )


IndependentConceptInput = Annotated[LexicalConceptInput | CommunicativeExpressionConceptInput | OrthographyConceptInput, Field(discriminator="kind")]


class PhraseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    number: Literal["singular", "plural"]


class SkillExamples(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matches: list[NonEmptyString] = Field(default_factory=list, exclude_if=lambda value: not value)
    near_misses: list[NonEmptyString] = Field(default_factory=list, exclude_if=lambda value: not value)


class SkillConceptInput(DependencyPatternInput):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["skill"]

    id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    text: NonEmptyString = Field(default_factory=str)
    display_text: SkipJsonSchema[NonEmptyString | None] = Field(default=None, exclude_if=lambda value: value is None)
    sense: NonEmptyString | None = None
    pos: PartOfSpeech | None = None
    realizes_concept: NonEmptyString | None = None
    decomposition: NonEmptyString | None = None

    result: PhraseResult | None = None

    roles: dict[str, str] | None = None
    pattern: NonEmptyString | PatternAlternatives | None = None
    practice: SkipJsonSchema[tuple[NonEmptyString, ...]] = Field(default=(), exclude_if=lambda value: not value)
    slots: SkipJsonSchema[dict[NonEmptyString, NonEmptyString]] = Field(default_factory=dict, exclude_if=lambda value: not value)
    examples: SkipJsonSchema[SkillExamples | None] = Field(default=None, exclude_if=lambda value: value is None)
    coverage_anchors: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    specializes: SkipJsonSchema[tuple[NonEmptyString, ...]] = Field(default=(), exclude_if=lambda value: not value)
    explicit_annotation_required: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def infer_pattern_text(self):
        check_coverage_anchors(self.roles, self.coverage_anchors)
        if self.specializes and not (self.id and self.pattern):
            raise ValueError("A specialization requires a skill concept ID and a dependency pattern")
        if self.practice:
            if not self.roles:
                raise ValueError("Explicit practice roles require a dependency pattern and roles")
            unknown_practice = [r for r in self.practice if r not in self.roles]
            if unknown_practice:
                raise ValueError(f"Unknown practice role(s): {', '.join(unknown_practice)}")
        if self.slots:
            if not self.roles:
                raise ValueError("Explicit slot bindings require a dependency pattern and roles")
            unknown_slots = [r for r in self.slots.values() if r not in self.roles]
            if unknown_slots:
                raise ValueError(f"Unknown slot target role(s): {', '.join(unknown_slots)}")
        surface = ordered_role_template(self.pattern, self.roles) if self.pattern else None
        if "text" not in self.model_fields_set:
            if not self.pattern or not self.id:
                raise ValueError("Supply text or an id and dependency pattern")
            # The id gives a relation-only Concept its stable inventory identity.
            object.__setattr__(self, "text", surface or self.id)
        return self

    @model_serializer(mode="wrap")
    def serialize_authored_text(self, handler):
        result = handler(self)
        if "text" not in self.model_fields_set:
            result.pop("text", None)
        return result

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return validate_concept_phrase(value)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        return validate_authoring_id(value)

    @field_validator("sense")
    @classmethod
    def normalize_sense_value(cls, value: str | None) -> str | None:
        return normalize_sense(value) if value is not None else None

    @field_validator("pos", mode="before")
    @classmethod
    def normalize_pos_value(cls, value: str | PartOfSpeech | None) -> PartOfSpeech | None:
        return validate_pos(value)

    @property
    def identity(self) -> tuple[str, str, str]:
        return (
            normalize_identity_part(self.text),
            normalize_identity_part(self.sense),
            normalize_identity_part(self.pos),
        )

    def resolve(self, *, stable_ids: bool = False) -> "SkillConcept":
        return SkillConcept(
            key=self.id if (stable_ids and self.id) else skill_concept_key(self.text, self.sense, self.pos),
            authoring_id=self.id,
            aliases=list(self.aliases),
            text=self.text,
            display_text=self.display_text,
            sense=self.sense,
            pos=self.pos,
            realizes_concept=self.realizes_concept,
            result=self.result,
            roles=self.roles,
            pattern=self.pattern,
            practice=self.practice,
            slots=dict(self.slots),
            examples=self.examples,
            coverage_anchors=self.coverage_anchors,
            specializes=self.specializes,
            explicit_annotation_required=self.explicit_annotation_required,
            dependency_only="text" not in self.model_fields_set and self.text == self.id,
            decomposition=self.decomposition,
        )


class GenuineSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: NonEmptyString
    type: SkillType
    description: NonEmptyString | None = None
    concepts: list[SkillConceptInput] = Field(default_factory=list)

    def resolve(self, language: str, *, stable_ids: bool = False, skill_id: str | None = None) -> "GenuineSkill":
        return GenuineSkill(
            key=skill_id or skill_key(language, self.name, self.type),
            language=language,
            name=self.name,
            type=self.type,
            description=self.description,
            concepts=[concept.resolve(stable_ids=stable_ids) for concept in self.concepts],
        )


class CourseConceptSetSkillInput(BaseModel):
    """Optional capability taught by one course-local Concept Set."""

    model_config = ConfigDict(extra="forbid")

    type: SkillType
    id: NonEmptyString | None = Field(default=None, exclude_if=lambda v: v is None)
    name: NonEmptyString | None = None
    description: NonEmptyString | None = None

    _validate_id = field_validator("id")(validate_authoring_id)


ConceptInput = Annotated[
    LexicalConceptInput | CommunicativeExpressionConceptInput | SkillConceptInput | OrthographyConceptInput,
    Field(discriminator="kind"),
]


class InheritedConceptInput(DependencyPatternInput):
    """Authoring fields for a member whose kind is declared on its Concept Set."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    text: NonEmptyString
    display_text: SkipJsonSchema[NonEmptyString | None] = Field(default=None, exclude_if=lambda value: value is None)
    sense: NonEmptyString | None = None
    pos: PartOfSpeech | None = None
    realizes_concept: NonEmptyString | None = None
    decomposition: NonEmptyString | None = None
    idiomatic: SkipJsonSchema[bool] = Field(default=False, exclude_if=lambda value: not value)
    graduated_by_skill: SkipJsonSchema[NonEmptyString | None] = None
    roles: dict[str, str] | None = None
    pattern: NonEmptyString | PatternAlternatives | None = None


class SharedRoleMemberInput(BaseModel):
    """A Skill Concept whose surface and dependency pattern come from its set."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmptyString
    roles: dict[str, str]


class ConceptSetSelection(BaseModel):
    """Union/filter a provider, retaining restrictions on selected constructors."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyString
    id: NonEmptyString | None = None
    pos: PartOfSpeech | None = None
    kind: ConceptKind | None = None
    text: NonEmptyString | None = None
    features: dict[str, str] = Field(default_factory=dict)
    slots: dict[str, NonEmptyString] = Field(default_factory=dict)


class StructuralTemplateInput(BaseModel):
    """An ordered composition of prepared parts, without a teaching identity."""

    model_config = ConfigDict(extra="forbid")

    text: NonEmptyString
    decomposition: NonEmptyString | None = None

    result: PhraseResult | None = Field(default=None, exclude_if=lambda v: v is None)
    surface: list[str] | None = Field(default=None, exclude_if=lambda v: v is None)
    pattern: NonEmptyString | PatternAlternatives | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def check_bound_slots(self):
        if self.surface and not self.pattern:
            raise ValueError("Structural surface roles require a dependency pattern")
        if self.pattern:
            slots = re.findall(r"<([^<>]+)>", self.text)
            names = [slot.split(",")[0].strip() for slot in slots]
            if self.surface:
                parts = decomposition_parts(self.text, self.decomposition, str, self.text)
                if len(self.surface) != len(slots) + len(parts):
                    raise ValueError("Name each bound slot and fixed component once in surface order")
                names = self.surface
            if len(set(names)) != len(names):
                raise ValueError("Use distinct surface roles for repeated providers")
            check_declaration(self.pattern, {name: "<component>" for name in names})
        return self

    @model_validator(mode="before")
    @classmethod
    def read_legacy_string(cls, value: object) -> object:
        return {"text": value} if isinstance(value, str) else value


class CourseConceptSetInput(BaseModel):
    """An authoring group with an optional shared kind and owning Skill."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyString
    level: NonEmptyString | None = Field(default=None, description="Owning level; derived from the file for per-level source.")
    kind: ConceptKind | None = Field(default=None, description="Shared member kind; omit for individually typed members.")
    description: NonEmptyString | None = None
    support_only: bool = False
    prerequisites: list[NonEmptyString] = Field(default_factory=list, validation_alias=AliasChoices("prerequisites", "depends_on"))
    skill: CourseConceptSetSkillInput | None = None
    surface: list[NonEmptyString] = Field(
        default_factory=list, min_length=1, exclude_if=lambda value: not value, description="Named roles in phrase order."
    )
    pattern: NonEmptyString | PatternAlternatives | None = None
    roles: dict[str, str] | None = None
    concepts: list[ConceptInput | NonEmptyString] = Field(default_factory=list)
    concept_sets: list[ConceptSetSelection] = Field(default_factory=list)
    templates: list[StructuralTemplateInput] = Field(default_factory=list)

    @field_validator("concepts", mode="before", json_schema_input_type=list[ConceptInput | InheritedConceptInput | SharedRoleMemberInput | NonEmptyString])
    @classmethod
    def inherit_member_kind(cls, value: object, info: ValidationInfo) -> object:
        kind = info.data.get("kind")
        pattern = info.data.get("pattern")
        shared_roles = info.data.get("roles")
        if shared_roles and not pattern:
            raise ValueError("Shared named slots require a shared dependency pattern")
        if pattern and kind != "skill":
            raise ValueError("Shared dependency patterns require a Skill set")
        surface = info.data.get("surface")
        if (kind is None and not surface) or not isinstance(value, list):
            return value
        members = []
        for member in value:
            if isinstance(member, SharedRoleMemberInput) or (surface and isinstance(member, SkillConceptInput)):
                member = member.model_dump(exclude_none=True)
            if isinstance(member, dict):
                member = {"kind": kind, **member}
                if pattern:
                    member.setdefault("pattern", pattern)
                if shared_roles:
                    if "roles" in member:
                        if not isinstance(member["roles"], dict):
                            raise ValueError("Named roles must be a mapping")
                        member["roles"] = {**shared_roles, **member["roles"]}
                    else:
                        member = {**shared_roles, **member}
                if surface:
                    if not member.get("pattern"):
                        raise ValueError("A surface requires a dependency pattern on the set or member")
                    member = SkillConceptInput.read_named_slots(member)
                    member.setdefault("text", cls.surface_text(surface, member.get("roles")))
            members.append(member)
        return members

    @staticmethod
    def surface_text(surface: list[str], roles: dict[str, str] | None) -> str:
        if not isinstance(roles, dict):
            raise ValueError("A shared surface requires named roles")
        for role in surface:
            if not isinstance(roles.get(role), str):
                raise ValueError(f"Unknown surface role {role!r}")
        return " ".join(surface_element(roles[role]) for role in surface)

    @field_serializer("concepts", mode="wrap")
    def serialize_members(self, members, handler):
        payload = handler(members)
        if self.surface:
            for member in payload:
                if isinstance(member, dict):
                    member.pop("text", None)
        return payload

    @model_validator(mode="after")
    def validate_unique_members(self) -> "CourseConceptSetInput":
        if self.surface:
            if self.skill is None or len(set(self.surface)) != len(self.surface):
                raise ValueError("A shared surface requires an owning Skill and distinct role names")
            for member in self.concepts:
                if isinstance(member, str):
                    continue
                if not isinstance(member, SkillConceptInput) or not member.pattern:
                    raise ValueError("A surface requires a Skill Concept with a dependency pattern")
                text = validate_concept_phrase(self.surface_text(self.surface, member.roles))
                if member.text != text:
                    raise ValueError(f"Member text conflicts with the shared surface {text!r}")
                if isinstance(member.pattern, PatternAlternatives):
                    for branch in member.pattern.any_of:
                        if not set(self.surface).issubset(branch_roles(branch, member.roles)):
                            raise ValueError(f"Every pattern alternative must bind the surface roles on {member.id!r}")
        self.templates = [StructuralTemplateInput.model_validate(template) for template in self.templates]
        definitions = [concept for concept in self.concepts if not isinstance(concept, str)]
        if self.kind is not None and any(concept.kind != self.kind for concept in definitions):
            raise ValueError("Concept kinds must match the Concept Set kind")
        if self.kind == "skill" and self.skill is None:
            raise ValueError("A skill Concept Set requires an owning Skill")
        if self.kind not in {None, "skill"} and self.skill is not None:
            raise ValueError("Only a skill Concept Set may define a Skill")
        identities = [
            (
                concept.kind,
                normalize_identity_part(concept.text),
                normalize_identity_part(getattr(concept, "sense", None)),
                normalize_identity_part(getattr(concept, "pos", None)),
            )
            for concept in definitions
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("Concept identities must be unique within a Course Concept Set")
        if self.skill is None:
            if any(concept.kind == "skill" for concept in definitions):
                raise ValueError("Skill Concepts require an owning Skill")
        elif any(concept.kind != "skill" for concept in definitions):
            raise ValueError("Skill-backed Concept Sets contain only Skill Concepts")
        if self.support_only and self.skill is not None:
            raise ValueError("Support-only Concept Sets cannot define a Skill")
        return self


class ClosureBaselineEdge(BaseModel):
    """Unmarked structural UD edge licensed by a language library when both endpoints are prepared."""

    model_config = ConfigDict(extra="forbid")

    relation: NonEmptyString
    head_pos: tuple[str, ...] = ()
    dep_pos: tuple[str, ...] = ()


class CourseInventoryAuthoringSource(BaseModel):
    """Human- and MCP-facing source; internal keys are compiled, not authored."""

    model_config = ConfigDict(extra="forbid")

    course: NonEmptyString
    language: NonEmptyString
    stable_ids: SkipJsonSchema[bool] = Field(default=False, exclude_if=lambda value: not value)
    closure_baseline_edges: SkipJsonSchema[tuple[ClosureBaselineEdge, ...]] = Field(
        default=(), exclude_if=lambda value: not value
    )
    concept_sets: list[CourseConceptSetInput] = Field(default_factory=list)

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        return require_canonical_study_language_code(value)

    def compile(self) -> "TargetCourseInventory":
        inv = normalize_course_concept_sets(
            course=self.course,
            language=self.language,
            concept_sets=self.concept_sets,
            stable_ids=self.stable_ids,
        )
        if self.closure_baseline_edges:
            return inv.model_copy(update={"closure_baseline_edges": self.closure_baseline_edges})
        return inv


def course_inventory_authoring_payload(source: CourseInventoryAuthoringSource) -> dict[str, Any]:
    """Serialize concise authoring YAML while keeping Concept Set dependencies explicit when present."""

    payload = source.model_dump(mode="json", exclude_none=True)
    for concept_set in payload["concept_sets"]:
        if concept_set.get("kind") is not None:
            for concept in concept_set["concepts"]:
                if isinstance(concept, dict) and concept.get("kind") == concept_set["kind"]:
                    concept.pop("kind")
        for concept in concept_set["concepts"]:
            if isinstance(concept, dict) and concept.get("pattern") == concept_set.get("pattern"):
                concept.pop("pattern", None)
            if isinstance(concept, dict) and concept.get("roles"):
                shared = concept_set.get("roles") or {}
                concept.update({k: v for k, v in concept.pop("roles").items() if v != shared.get(k)})
        if not concept_set.get("prerequisites"):
            concept_set.pop("prerequisites", None)
        if not concept_set.get("support_only"):
            concept_set.pop("support_only", None)
        if not concept_set.get("concept_sets"):
            concept_set.pop("concept_sets", None)
        if not concept_set.get("templates"):
            concept_set.pop("templates", None)
    return payload


class LexicalConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["lexical"] = "lexical"

    key: NonEmptyString
    authoring_id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    language: NonEmptyString
    text: NonEmptyString
    sense: NonEmptyString
    pos: PartOfSpeech | None = None
    decomposition: NonEmptyString | None = None
    idiomatic: SkipJsonSchema[bool] = Field(default=False, exclude_if=lambda value: not value)
    features: SkipJsonSchema[dict[str, NonEmptyString]] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return validate_concept_phrase(value)

    @field_validator("authoring_id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        return validate_authoring_id(value)

    @field_validator("sense")
    @classmethod
    def normalize_sense_value(cls, value: str) -> str:
        return normalize_sense(value)

    @field_validator("pos", mode="before")
    @classmethod
    def normalize_pos_value(cls, value: str | PartOfSpeech | None) -> PartOfSpeech | None:
        return validate_pos(value)

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return (
            normalize_identity_part(self.language),
            normalize_identity_part(self.text),
            normalize_identity_part(self.sense),
            normalize_identity_part(self.pos),
        )


class CommunicativeExpressionConcept(LexicalConcept):
    kind: Literal["communicative_expression"] = "communicative_expression"

    graduated_by_skill: NonEmptyString | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("text")
    @classmethod
    def reject_expression_slots(cls, value: str) -> str:
        if re.search(r"<[^>]+>", value):
            raise ValueError(
                "Communicative expressions cannot declare productive slots; "
                "model slot-bearing frames as a construction Skill."
            )
        return value


class OrthographyConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyString
    kind: Literal["orthography"] = "orthography"
    authoring_id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    language: NonEmptyString
    text: NonEmptyString
    sense: None = None
    pos: None = None
    decomposition: None = None

    @property
    def identity(self) -> tuple[str, str]:
        return (normalize_identity_part(self.language), normalize_identity_part(self.text))


class SkillConcept(BaseModel):
    dependency_only: bool = Field(default=False, exclude_if=lambda v: not v)
    model_config = ConfigDict(extra="forbid")

    kind: Literal["skill"] = "skill"

    key: NonEmptyString
    authoring_id: NonEmptyString | None = None
    aliases: SkipJsonSchema[list[NonEmptyString]] = Field(default_factory=list, exclude_if=lambda value: not value)
    text: NonEmptyString
    display_text: NonEmptyString | None = Field(default=None, exclude_if=lambda value: value is None)
    sense: NonEmptyString | None = None
    pos: PartOfSpeech | None = None
    realizes_concept: NonEmptyString | None = None
    decomposition: NonEmptyString | None = None

    roles: dict[str, str] | None = None
    pattern: NonEmptyString | PatternAlternatives | None = None
    practice: tuple[NonEmptyString, ...] = Field(default=(), exclude_if=lambda value: not value)
    slots: dict[NonEmptyString, NonEmptyString] = Field(default_factory=dict, exclude_if=lambda value: not value)
    examples: SkillExamples | None = Field(default=None, exclude_if=lambda value: value is None)
    coverage_anchors: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    specializes: SkipJsonSchema[tuple[NonEmptyString, ...]] = Field(default=(), exclude_if=lambda value: not value)
    explicit_annotation_required: bool = Field(default=False, exclude_if=lambda value: not value)
    result: PhraseResult | None = None

    @model_validator(mode="after")
    def check_dependency_pattern(self):
        check_declaration(self.pattern, self.roles)
        check_coverage_anchors(self.roles, self.coverage_anchors)
        if self.practice:
            if not self.roles:
                raise ValueError("Explicit practice roles require a dependency pattern and roles")
            unknown_practice = [r for r in self.practice if r not in self.roles]
            if unknown_practice:
                raise ValueError(f"Unknown practice role(s): {', '.join(unknown_practice)}")
        if self.slots:
            if not self.roles:
                raise ValueError("Explicit slot bindings require a dependency pattern and roles")
            unknown_slots = [r for r in self.slots.values() if r not in self.roles]
            if unknown_slots:
                raise ValueError(f"Unknown slot target role(s): {', '.join(unknown_slots)}")
        return self

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return validate_concept_phrase(value)

    @field_validator("authoring_id")
    @classmethod
    def validate_id(cls, value: str | None) -> str | None:
        return validate_authoring_id(value)

    @field_validator("sense")
    @classmethod
    def normalize_sense_value(cls, value: str | None) -> str | None:
        return normalize_sense(value) if value is not None else None

    @field_validator("pos", mode="before")
    @classmethod
    def normalize_pos_value(cls, value: str | PartOfSpeech | None) -> PartOfSpeech | None:
        return validate_pos(value)

    @property
    def identity(self) -> tuple[str, str, str]:
        return (
            normalize_identity_part(self.text),
            normalize_identity_part(self.sense),
            normalize_identity_part(self.pos),
        )


class GenuineSkill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyString
    language: NonEmptyString
    name: NonEmptyString
    type: SkillType
    description: NonEmptyString | None = None
    concepts: list[SkillConcept] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_members(self) -> "GenuineSkill":
        keys = [concept.key.casefold() for concept in self.concepts]
        if len(keys) != len(set(keys)):
            raise ValueError("Skill Concept keys must be unique within a Skill")
        identities = [concept.identity for concept in self.concepts]
        if len(identities) != len(set(identities)):
            raise ValueError("Skill Concept identities must be unique within a Skill")
        variants: dict[tuple[str, str], list[SkillConcept]] = {}
        for concept in self.concepts:
            variants.setdefault((normalize_identity_part(concept.text), normalize_identity_part(concept.pos)), []).append(concept)
        for concepts in variants.values():
            if len(concepts) > 1 and any(concept.sense is None for concept in concepts):
                raise ValueError("Same-Skill same-Phrase same-POS variants require distinct non-null senses")
        return self


class CourseConceptSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: NonEmptyString
    name: NonEmptyString
    level: NonEmptyString | None = None
    description: NonEmptyString | None = None
    support_only: bool = False
    skill: NonEmptyString | None = None
    concepts: list[NonEmptyString] = Field(default_factory=list)
    prerequisites: list[NonEmptyString] = Field(default_factory=list, validation_alias=AliasChoices("prerequisites", "depends_on"))
    references: list[NonEmptyString] = Field(default_factory=list)
    concept_sets: list[ConceptSetSelection] = Field(default_factory=list)
    templates: list[StructuralTemplateInput] = Field(default_factory=list)

    @field_validator("concepts")
    @classmethod
    def validate_unique_concepts(cls, concepts: list[str]) -> list[str]:
        normalized = [concept.casefold() for concept in concepts]
        if len(normalized) != len(set(normalized)):
            raise ValueError("Course Concept Set membership must be unique")
        return concepts

    @field_validator("prerequisites")
    @classmethod
    def validate_unique_dependencies(cls, prerequisites: list[str]) -> list[str]:
        normalized = [key.casefold() for key in prerequisites]
        if len(normalized) != len(set(normalized)):
            raise ValueError("Course Concept Set dependencies must be unique")
        return prerequisites


class TargetCourseInventory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course: NonEmptyString
    language: NonEmptyString
    concepts: list[Annotated[LexicalConcept | CommunicativeExpressionConcept | OrthographyConcept, Field(discriminator="kind")]] = Field(
        default_factory=list
    )
    concept_sets: list[CourseConceptSet] = Field(default_factory=list)
    skills: list[GenuineSkill] = Field(default_factory=list)
    concept_levels: dict[str, str] | None = Field(default=None, exclude=True)
    closure_baseline_edges: tuple[ClosureBaselineEdge, ...] = Field(default=(), exclude=True)

    @model_validator(mode="after")
    def validate_graph(self) -> "TargetCourseInventory":
        concept_keys = [concept.key.casefold() for concept in self.concepts]
        if len(concept_keys) != len(set(concept_keys)):
            raise ValueError("Lexical Concept keys must be unique within the course source")
        identities = [(concept.kind, *concept.identity) for concept in self.concepts]
        if len(identities) != len(set(identities)):
            raise ValueError("Lexical Concept identities must be unique")

        skill_keys = [skill.key.casefold() for skill in self.skills]
        if len(skill_keys) != len(set(skill_keys)):
            raise ValueError("Skill keys must be unique")
        known_skills = set(skill_keys)
        known_concepts = set(concept_keys)
        lexical_keys = {concept.key.casefold() for concept in self.concepts if concept.kind == "lexical"}
        no_skill_keys = set(concept_keys)
        for skill in self.skills:
            for concept in skill.concepts:
                full_ref = f"{skill.key}.{concept.key}".casefold()
                known_concepts.add(full_ref)
                if concept.realizes_concept and concept.realizes_concept.casefold() not in lexical_keys:
                    raise ValueError(f"Skill Concept {full_ref!r} realizes unknown Lexical Concept {concept.realizes_concept!r}")

        authoring_ids: dict[str, str] = {}
        texts: dict[str, set[str]] = {}
        for concept in self.concepts:
            ref = f"concept:{concept.key}"
            texts.setdefault(normalize_identity_part(concept.text), set()).add(ref)
            if concept.authoring_id:
                previous = authoring_ids.setdefault(concept.authoring_id.casefold(), ref)
                if previous != ref:
                    raise ValueError(f"Concept id {concept.authoring_id!r} must be unique within the course")
        for skill in self.skills:
            for concept in skill.concepts:
                ref = f"concept:{skill.key}.{concept.key}"
                texts.setdefault(normalize_identity_part(concept.text), set()).add(ref)
                if concept.authoring_id:
                    previous = authoring_ids.setdefault(concept.authoring_id.casefold(), ref)
                    if previous != ref:
                        raise ValueError(f"Concept id {concept.authoring_id!r} must be unique within the course")
        if any(concept.specializes for skill in self.skills for concept in skill.concepts):
            parents = {
                concept.authoring_id: concept.specializes
                for skill in self.skills
                for concept in skill.concepts
                if concept.authoring_id
            }
            for child, targets in parents.items():
                for target in targets:
                    if target not in parents:
                        raise ValueError(f"Skill concept {child!r} specializes unknown skill concept {target!r}")
            try:
                TopologicalSorter(parents).prepare()
            except CycleError as exc:
                raise ValueError(f"Cyclic skill specialization: {exc.args[1]}") from exc
        explicitly_addressed_refs = set(authoring_ids.values())
        for authoring_id, ref in authoring_ids.items():
            shadowed = texts.get(normalize_identity_part(authoring_id), set()) - {ref}
            # Scalar references prefer IDs. Homographs remain addressable by
            # their own explicit IDs, without changing existing short-ID refs.
            # An ID-less target must not lose its unique text round trip.
            if shadowed - explicitly_addressed_refs:
                raise ValueError(f"Concept id {authoring_id!r} conflicts with another Concept's text reference")

        homes: dict[str, str | None] = {}
        for group in self.concept_sets:
            for key in group.concepts:
                if key in homes and homes[key] != group.level:
                    raise ValueError(f"Concept {key!r} is defined in more than one home level")
                homes[key] = group.level
        set_keys = [concept_set.key.casefold() for concept_set in self.concept_sets]
        if len(set_keys) != len(set(set_keys)):
            raise ValueError("Course Concept Set keys must be unique")
        known_sets = set(set_keys)
        known_concept_refs = {f"concept:{concept.key}".casefold() for concept in self.concepts} | {
            f"concept:{skill.key}.{concept.key}".casefold() for skill in self.skills for concept in skill.concepts
        }
        for concept_set in self.concept_sets:
            normalized_dependencies = [key.casefold() for key in concept_set.prerequisites]
            if len(normalized_dependencies) != len(set(normalized_dependencies)):
                raise ValueError(f"Course Concept Set {concept_set.key!r} has duplicate dependencies")
            missing_dependencies = [
                key
                for key in concept_set.prerequisites
                if key.casefold() not in known_sets and key.casefold() not in known_concept_refs
            ]
            if missing_dependencies:
                raise ValueError(
                    f"Course Concept Set {concept_set.key!r} references unknown dependencies: {', '.join(missing_dependencies)}"
                )
            if concept_set.key.casefold() in {key.casefold() for key in concept_set.prerequisites}:
                raise ValueError("A Course Concept Set cannot depend on itself")
            if concept_set.skill and concept_set.skill.casefold() not in known_skills:
                raise ValueError(f"Course Concept Set {concept_set.key!r} references unknown Skill {concept_set.skill!r}")
            if concept_set.support_only and concept_set.skill is not None:
                raise ValueError("Support-only Concept Sets cannot define a Skill")
            missing = [key for key in concept_set.concepts if key.casefold() not in known_concepts]
            if missing:
                raise ValueError(f"Course Concept Set {concept_set.key!r} references unknown Concepts: {', '.join(missing)}")
            if concept_set.skill:
                prefix = f"{concept_set.skill}.".casefold()
                invalid = [key for key in concept_set.concepts if not key.casefold().startswith(prefix)]
                if invalid:
                    raise ValueError(f"Skill-backed Concept Set {concept_set.key!r} contains Concepts from another identity")
            else:
                invalid = [key for key in concept_set.concepts if key.casefold() not in no_skill_keys]
                if invalid:
                    raise ValueError(f"No-Skill Concept Set {concept_set.key!r} contains Skill Concepts")
        dependencies = {
            concept_set.key.casefold(): [dependency.casefold() for dependency in concept_set.prerequisites]
            for concept_set in self.concept_sets
        }
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(key: str) -> None:
            if key in visiting:
                raise ValueError("Course Concept Set dependencies must not contain a cycle")
            if key in visited:
                return
            visiting.add(key)
            for dependency in dependencies.get(key, []):
                visit(dependency)
            visiting.remove(key)
            visited.add(key)

        for key in dependencies:
            visit(key)

        # Decomposition annotations are course authoring metadata, not Concept
        # identity. Validate them only after the complete inventory exists so
        # friendly Concept handles can resolve deterministically.
        from .task_material_text import concept_decomposition_parts

        decomposition_refs = [f"concept:{concept.key}" for concept in self.concepts if concept.decomposition is not None]
        decomposition_refs.extend(
            f"concept:{skill.key}.{concept.key}"
            for skill in self.skills
            for concept in skill.concepts
            if concept.decomposition is not None
        )
        # Index the inventory once for the whole graph, not once per annotation.
        resolver = CourseConceptReferenceResolver(self) if decomposition_refs else None
        decomposition_graph = {
            ref: [part.ref for part in concept_decomposition_parts(self, ref, resolver)]
            for ref in decomposition_refs
        }
        visiting.clear()
        visited.clear()

        def visit_decomposition(ref: str) -> None:
            if ref in visiting:
                raise ValueError("Concept decompositions must not contain a cycle")
            if ref in visited:
                return
            visiting.add(ref)
            for component_ref in decomposition_graph.get(ref, []):
                visit_decomposition(component_ref)
            visiting.remove(ref)
            visited.add(ref)

        for ref in decomposition_graph:
            visit_decomposition(ref)
        _validate_provider_inventory(self)
        return self


def explicit_support_only_concept_refs(inventory: TargetCourseInventory) -> set[str]:
    """Return Concepts owned only by authoring support sets, never target sets."""

    support_members = {
        f"concept:{key}" for concept_set in inventory.concept_sets if concept_set.support_only for key in concept_set.concepts
    }
    target_members = {
        f"concept:{key}" for concept_set in inventory.concept_sets if not concept_set.support_only for key in concept_set.concepts
    }
    return support_members - target_members


def concept_definition_hash(concept: object) -> str:
    """Compute a deterministic content hash over a concept's linguistic definition."""
    pattern = getattr(concept, "pattern", None)
    if hasattr(pattern, "model_dump"):
        pattern = pattern.model_dump(mode="json")
    pos = getattr(concept, "pos", None)
    if isinstance(pos, Enum):
        pos = pos.value
    payload = {
        "kind": getattr(concept, "kind", None),
        "text": getattr(concept, "text", None),
        "sense": getattr(concept, "sense", None),
        "pos": pos,
        "pattern": pattern,
        "roles": getattr(concept, "roles", None),
        "decomposition": getattr(concept, "decomposition", None),
        "realizes_concept": getattr(concept, "realizes_concept", None),
    }
    features = getattr(concept, "features", None)
    if features:
        payload["features"] = dict(features)
    practice = getattr(concept, "practice", None)
    if practice:
        payload["practice"] = list(practice)
    slots = getattr(concept, "slots", None)
    if slots:
        payload["slots"] = dict(slots)
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def normalize_course_concept_sets(
    *,
    course: str,
    language: str,
    concept_sets: list[CourseConceptSetInput],
    stable_ids: bool = False,
) -> TargetCourseInventory:
    """Compile convenient inline authoring payloads into the normalized graph."""

    language = require_canonical_study_language_code(language)
    concepts_by_identity: dict[tuple[str, ...], LexicalConcept | CommunicativeExpressionConcept] = {}
    orthography_by_identity: dict[tuple[str, str], OrthographyConcept] = {}
    skills_by_identity: dict[tuple[str, str], GenuineSkill] = {}

    def resolve_meaning(concept_input: LexicalConceptInput | CommunicativeExpressionConceptInput) -> LexicalConcept | CommunicativeExpressionConcept:
        identity = concept_input.identity(language)
        existing = concepts_by_identity.get(identity)
        if existing is not None:
            if existing.authoring_id and concept_input.id and existing.authoring_id != concept_input.id:
                raise ValueError(f"Conflicting ids for Concept {concept_input.text!r}")
            if existing.authoring_id is None and concept_input.id is not None:
                existing = existing.model_copy(update={"authoring_id": concept_input.id})
                concepts_by_identity[identity] = existing
            if existing.decomposition is None and concept_input.decomposition is not None:
                existing = existing.model_copy(update={"decomposition": concept_input.decomposition})
                concepts_by_identity[identity] = existing
            elif (
                existing.decomposition is not None
                and concept_input.decomposition is not None
                and existing.decomposition != concept_input.decomposition
            ):
                raise ValueError(f"Conflicting decompositions for Concept {concept_input.text!r}")
            return existing
        concept = concept_input.resolve(language, stable_ids=stable_ids)
        concepts_by_identity[identity] = concept
        return concept

    def resolve_skill(skill_input: GenuineSkillInput, skill_id: str | None) -> GenuineSkill:
        identity = (normalize_identity_part(skill_input.name), normalize_identity_part(skill_input.type))
        proposed = skill_input.resolve(language, stable_ids=stable_ids, skill_id=skill_id)
        existing = skills_by_identity.get(identity)
        if existing is None:
            skills_by_identity[identity] = proposed
            return proposed
        if existing.model_dump(exclude={"concepts"}) != proposed.model_dump(exclude={"concepts"}):
            raise ValueError(f"Conflicting inline definitions for Skill {skill_input.name!r}")
        members = {concept.key: concept for concept in existing.concepts}
        for concept in proposed.concepts:
            if concept.key in members and members[concept.key] != concept:
                raise ValueError(f"Conflicting definitions for Skill Concept {concept.text!r}")
            members[concept.key] = concept
        merged = GenuineSkill.model_validate({**existing.model_dump(), "concepts": list(members.values())})
        skills_by_identity[identity] = merged
        return proposed

    def resolve_orthography(concept_input: OrthographyConceptInput) -> OrthographyConcept:
        identity = (normalize_identity_part(language), normalize_identity_part(concept_input.text))
        existing = orthography_by_identity.get(identity)
        if existing is not None:
            if existing.authoring_id and concept_input.id and existing.authoring_id != concept_input.id:
                raise ValueError(f"Conflicting ids for Orthography Concept {concept_input.text!r}")
            return existing
        concept = concept_input.resolve(language, stable_ids=stable_ids)
        orthography_by_identity[identity] = concept
        return concept

    normalized_sets: list[CourseConceptSet] = []
    for concept_set in concept_sets:
        # Typed mutations can copy or append members after initial input validation.
        concept_set.validate_unique_members()
        if concept_set.skill is None:
            members: list[str] = []
            for concept in concept_set.concepts:
                if isinstance(concept, str):
                    continue
                if isinstance(concept, OrthographyConceptInput):
                    members.append(resolve_orthography(concept).key)
                    continue
                members.append(resolve_meaning(concept).key)
            set_skill = None
        else:
            skill = resolve_skill(
                GenuineSkillInput(
                    name=concept_set.skill.name or concept_set.name,
                    type=concept_set.skill.type,
                    description=concept_set.skill.description,
                    concepts=[concept for concept in concept_set.concepts if isinstance(concept, SkillConceptInput)],
                ),
                concept_set.skill.id,
            )
            members = [f"{skill.key}.{concept.key}" for concept in skill.concepts]
            set_skill = skill.key
        normalized_sets.append(
            CourseConceptSet(
                key=course_concept_set_key(course, concept_set.name, concept_set.level),
                name=concept_set.name,
                level=concept_set.level,
                description=concept_set.description,
                support_only=concept_set.support_only,
                skill=set_skill,
                concepts=members,
                prerequisites=list(concept_set.prerequisites),
                references=[concept for concept in concept_set.concepts if isinstance(concept, str)],
                concept_sets=concept_set.concept_sets,
                templates=concept_set.templates,
            )
        )

    set_by_name = {(concept_set.level, normalize_identity_part(concept_set.name)): concept_set for concept_set in normalized_sets}
    set_by_qualified_name = {
        normalize_identity_part(f"{concept_set.level}/{concept_set.name}"): concept_set for concept_set in normalized_sets
    }
    set_by_key = {normalize_identity_part(concept_set.key): concept_set for concept_set in normalized_sets}
    sets_by_skill_key: dict[str, list[CourseConceptSet]] = {}
    for concept_set in normalized_sets:
        if concept_set.skill is not None:
            sets_by_skill_key.setdefault(normalize_identity_part(concept_set.skill), []).append(concept_set)
    concept_keys_by_alias: dict[str, str] = {}
    for concept in concepts_by_identity.values():
        concept_keys_by_alias[concept.key.casefold()] = concept.key
        if concept.authoring_id:
            concept_keys_by_alias[concept.authoring_id.casefold()] = concept.key
        for alias in concept.aliases:
            concept_keys_by_alias[alias.casefold()] = concept.key
    for skill in skills_by_identity.values():
        for concept in skill.concepts:
            full_key = concept.key if "." in concept.key else f"{skill.key}.{concept.key}"
            concept_keys_by_alias[full_key.casefold()] = full_key
            concept_keys_by_alias[concept.key.casefold()] = full_key
            if concept.authoring_id:
                concept_keys_by_alias[concept.authoring_id.casefold()] = full_key
            for alias in concept.aliases:
                concept_keys_by_alias[alias.casefold()] = full_key

    resolved_sets: list[CourseConceptSet] = []
    for concept_set in normalized_sets:
        dependencies: list[str] = []
        for dependency in concept_set.prerequisites:
            if dependency.startswith("concept:"):
                raw_ref = dependency.removeprefix("concept:").strip()
                resolved_concept_key = concept_keys_by_alias.get(raw_ref.casefold())
                if resolved_concept_key is None:
                    raise ValueError(
                        f"Course Concept Set {concept_set.name!r} references unknown prerequisite Concept {dependency!r}"
                    )
                dependencies.append(f"concept:{resolved_concept_key}")
                continue
            normalized_dependency = normalize_identity_part(dependency)
            target = (
                set_by_key.get(normalized_dependency)
                or set_by_name.get((concept_set.level, normalized_dependency))
                or set_by_qualified_name.get(normalized_dependency)
                or set_by_name.get((None, normalized_dependency))
            )
            if target is None:
                candidates = sets_by_skill_key.get(normalized_dependency, [])
                local = [item for item in candidates if item.level == concept_set.level]
                candidates = local or candidates
                if len(candidates) > 1:
                    raise ValueError(f"Ambiguous Concept Set dependency {dependency!r}; use level/name or a set key")
                target = candidates[0] if candidates else None
            if target is None:
                raise ValueError(f"Course Concept Set {concept_set.name!r} references unknown dependency {dependency!r}")
            dependencies.append(target.key)
        resolved_sets.append(concept_set.model_copy(update={"prerequisites": dependencies}))

    # Authoring relationships may use stable IDs even when a lexical identity
    # changes (for example, adding POS). Normalize these after all definitions
    # are known, before validating the compiled graph.
    lexical_aliases = {
        alias.casefold(): concept.key
        for concept in concepts_by_identity.values() if concept.kind == "lexical"
        for alias in (concept.key, concept.authoring_id, *concept.aliases) if alias
    }
    for skill in skills_by_identity.values():
        for concept in skill.concepts:
            if concept.realizes_concept:
                value = concept.realizes_concept.removeprefix("concept:")
                concept.realizes_concept = lexical_aliases.get(value.casefold(), value)

    inventory = TargetCourseInventory(
        course=course,
        language=language,
        concepts=sorted(
            [*concepts_by_identity.values(), *orthography_by_identity.values()],
            key=lambda concept: (concept.text.casefold(), (concept.sense or "").casefold(), concept.key),
        ),
        concept_sets=resolved_sets,
        skills=sorted(skills_by_identity.values(), key=lambda skill: (skill.name.casefold(), skill.key)),
    )
    # Lazy module loading avoids the reference-resolver dependency cycle.
    return _validate_provider_inventory(inventory)


@dataclass(frozen=True)
class ConceptReferenceCandidate:
    kind: str
    ref: str
    authoring_id: str | None
    text: str
    sense: str | None
    pos: str | None
    concept_sets: tuple[str, ...]
    aliases: tuple[str, ...] = ()


class CourseConceptReferenceResolver:
    """Resolve friendly course-authoring selectors to immutable Concept refs."""

    def __init__(self, inventory: TargetCourseInventory):
        set_names_by_ref: dict[str, list[str]] = {}
        for concept_set in inventory.concept_sets:
            for key in concept_set.concepts:
                names = [concept_set.name, concept_set.key]
                if concept_set.level:
                    names.insert(0, f"{concept_set.level}/{concept_set.name}")
                set_names_by_ref.setdefault(f"concept:{key}", []).extend(names)

        candidates: list[ConceptReferenceCandidate] = []
        for concept in inventory.concepts:
            ref = f"concept:{concept.key}"
            candidates.append(
                ConceptReferenceCandidate(
                    kind=concept.kind,
                    ref=ref,
                    authoring_id=concept.authoring_id,
                    text=concept.text,
                    sense=concept.sense,
                    pos=concept.pos,
                    concept_sets=tuple(set_names_by_ref.get(ref, ())),
                    aliases=tuple(concept.aliases),
                )
            )
        for skill in inventory.skills:
            for concept in skill.concepts:
                ref = f"concept:{skill.key}.{concept.key}"
                candidates.append(
                    ConceptReferenceCandidate(
                        kind=concept.kind,
                        ref=ref,
                        authoring_id=concept.authoring_id,
                        text=concept.text,
                        sense=concept.sense,
                        pos=concept.pos,
                        concept_sets=tuple(set_names_by_ref.get(ref, ())),
                        aliases=tuple(concept.aliases),
                    )
                )
        self.candidates = tuple(candidates)
        self.by_ref = {candidate.ref.casefold(): candidate for candidate in candidates}
        self.by_authoring_id = self._index_candidates(candidates, lambda candidate: candidate.authoring_id)
        self.by_alias = self._index_candidates(candidates, lambda candidate: candidate.aliases)
        self.by_text = self._index_candidates(candidates, lambda candidate: candidate.text)
        self.by_set = self._index_candidates(candidates, lambda candidate: candidate.concept_sets)
        self.by_sense = self._index_candidates(candidates, lambda candidate: candidate.sense)
        self.by_pos = self._index_candidates(candidates, lambda candidate: candidate.pos)
        self.by_kind = self._index_candidates(candidates, lambda candidate: candidate.kind)

    @staticmethod
    def _index_candidates(
        candidates: list[ConceptReferenceCandidate],
        values: Any,
    ) -> dict[str, tuple[ConceptReferenceCandidate, ...]]:
        indexed: dict[str, list[ConceptReferenceCandidate]] = {}
        for candidate in candidates:
            raw_values = values(candidate)
            items = raw_values if isinstance(raw_values, tuple) else (raw_values,)
            for item in items:
                if not item:
                    continue
                indexed.setdefault(normalize_identity_part(item), []).append(candidate)
        return {key: tuple(value) for key, value in indexed.items()}

    def resolve(self, selector: str | Mapping[str, Any]) -> str:
        return self._one(selector, list(self.matching_candidates(selector)))

    def matching_candidates(self, selector: str | Mapping[str, Any]) -> tuple[ConceptReferenceCandidate, ...]:
        """Return every candidate matching a validated authoring selector."""

        if isinstance(selector, str):
            return self._matching_scalar_candidates(selector)
        if not isinstance(selector, Mapping):
            raise ValueError("Concept selector must be a string or mapping")
        allowed = {"id", "set", "text", "sense", "pos", "kind"}
        unexpected = set(selector) - allowed
        if unexpected:
            raise ValueError(f"Unsupported Concept selector fields: {', '.join(sorted(unexpected))}")
        if selector.get("id") is not None:
            if set(selector) != {"id"}:
                raise ValueError("A Concept id selector cannot be combined with other selector fields")
            return self._matching_scalar_candidates(str(selector["id"]))
        indexed_candidates: list[tuple[ConceptReferenceCandidate, ...]] = []
        if selector.get("kind") is not None:
            indexed_candidates.append(self.by_kind.get(str(selector["kind"]), ()))
        if selector.get("set") is not None:
            set_name = normalize_identity_part(str(selector["set"]))
            indexed_candidates.append(self.by_set.get(set_name, ()))
        if selector.get("text") is not None:
            text = normalize_identity_part(str(selector["text"]))
            indexed_candidates.append(self.by_text.get(text, ()))
        if selector.get("sense") is not None:
            sense = normalize_identity_part(str(selector["sense"]))
            indexed_candidates.append(self.by_sense.get(sense, ()))
        if selector.get("pos") is not None:
            pos = normalize_identity_part(validate_pos(str(selector["pos"])))
            indexed_candidates.append(self.by_pos.get(pos, ()))
        if not selector or not any(selector.get(field) is not None for field in ("set", "text", "sense", "pos")):
            raise ValueError("A structured Concept selector requires set, text, sense, or pos")
        allowed_refs = set.intersection(*({candidate.ref for candidate in group} for group in indexed_candidates))
        return tuple(candidate for candidate in self.candidates if candidate.ref in allowed_refs)

    def _matching_scalar_candidates(self, raw: str) -> tuple[ConceptReferenceCandidate, ...]:
        value = raw.strip()
        if not value:
            raise ValueError("Concept reference must be non-empty")
        if value.startswith("concept:"):
            payload = value.removeprefix("concept:")
            canonical = self.by_ref.get(value.casefold())
            if canonical is not None:
                return (canonical,)
            value = payload
        folded = normalize_identity_part(value)
        by_id = self.by_authoring_id.get(folded, ())
        if by_id:
            return by_id
        by_alias = self.by_alias.get(folded, ())
        if by_alias:
            return by_alias
        return self.by_text.get(folded, ())

    def _one(self, selector: object, candidates: list[ConceptReferenceCandidate]) -> str:
        unique = {candidate.ref: candidate for candidate in candidates}
        if len(unique) == 1:
            return next(iter(unique))
        if not unique:
            raise ValueError(f"Concept selector {selector!r} does not match the course inventory")
        choices = "; ".join(
            f"{candidate.authoring_id or candidate.text!r} ({candidate.pos or 'no POS'}; {candidate.sense or 'no sense'})"
            for candidate in unique.values()
        )
        raise ValueError(f"Concept selector {selector!r} is ambiguous: {choices}")

    def authoring_value(self, ref: str, *, annotation: bool = False) -> str | dict[str, str]:
        candidate = self.by_ref.get(ref.casefold())
        if candidate is None:
            raise ValueError(f"Unknown canonical Concept reference: {ref}")
        if candidate.authoring_id:
            return candidate.authoring_id
        same_text = list(self.by_text.get(normalize_identity_part(candidate.text), ()))
        if len(same_text) == 1:
            return candidate.text
        if annotation:
            return candidate.ref
        for set_name in candidate.concept_sets:
            in_set = [
                other
                for other in same_text
                if any(normalize_identity_part(name) == normalize_identity_part(set_name) for name in other.concept_sets)
            ]
            if len(in_set) == 1:
                return {"set": set_name, "text": candidate.text}
        return candidate.ref
