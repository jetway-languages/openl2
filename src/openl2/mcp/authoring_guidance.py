"""Deterministic MCP context for client-executed Concept and Skill design.

Normative Skill and Concept rules are sourced from ``openl2.courses.course_rulebook``
so authoring guidance never drifts from semantic audit criteria.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from openl2.courses.concept_authoring_rules import load_concept_authoring_rules
from openl2.courses.course_rulebook import load_course_rulebook
from openl2.courses.design_search import concept_match_priority, tokenize
from openl2.courses.gloss_sources import CombinedGlossSource
from openl2.courses.inventory_models import PartOfSpeech, SkillType
from openl2.courses.target_authoring import load_course_inventory
from openl2.courses.targets import resolve_course_target
from openl2.languages import LANGUAGE_NAMES, resolve_study_language_code
from openl2.mcp.contracts import (
    PrepareConceptDesignResponse,
    PreparedSkillConceptGeneration,
    PreparedSkillDesignGuidance,
    PrepareSkillDesignResponse,
    SkillDesignExample,
    SkillDesignGuidance,
)


JSON = dict[str, Any]
SKILL_MATCH_LIMIT = 5
CONCEPT_DICTIONARY_CANDIDATE_LIMIT = 8

_TYPE_EXAMPLES: dict[str, list[str]] = {
    "morphology": ["he/she/it <verb root>s", "j’ai <participe passé>", "ich habe ge<Stamm>t", "ich war"],
    "function_words": ["por <causa>", "para <destinatario>", "en <pays féminin>", "au <pays masculin>"],
    "syntax": ["did not <verb>", "Did <subject> <verb>?"],
    "clause_linking": ["<Nomen>, den <Subjekt> <Verb>", "<result> parce que <cause>", "si <condition>, <résultat>"],
    "word_order": ["<Vorfeld> <finites Verb> <Subjekt> <Mittelfeld>", "<Subjekt> <Hilfsverb> <Mittelfeld> <Partizip II>"],
    "construction": ["depend on <condition>", "warten auf <Akkusativ>", "there is <noun>"],
}

_WORKED_EXAMPLES: list[dict[str, Any]] = [
    {
        "request": "German relative clauses divided into Nominative/Accusative and Dative case groups.",
        "rationale": "The case groups use different taught selection systems, while gender and number forms inside each group remain alternatives under one clause-linking operation.",
        "skills": [
            {
                "name": "Relativsätze im Nominativ und Akkusativ",
                "type": "clause_linking",
                "concepts": [
                    {"text": "<Nomen>, der <Verb>", "sense": "Maskulinum Singular im Nominativ"},
                    {"text": "<Nomen>, die <Verb>", "sense": "Femininum Singular oder Plural im Nominativ"},
                    {"text": "<Nomen>, das <Verb>", "sense": "Neutrum Singular im Nominativ"},
                    {"text": "<Nomen>, den <Subjekt> <Verb>", "sense": "Maskulinum Singular im Akkusativ"},
                    {"text": "<Nomen>, die <Subjekt> <Verb>", "sense": "Femininum Singular oder Plural im Akkusativ"},
                    {"text": "<Nomen>, das <Subjekt> <Verb>", "sense": "Neutrum Singular im Akkusativ"},
                ],
            },
            {
                "name": "Relativsätze im Dativ",
                "type": "clause_linking",
                "concepts": [
                    {"text": "<Nomen>, dem <Subjekt> <Verb>", "sense": "Maskulinum oder Neutrum Singular im Dativ"},
                    {"text": "<Nomen>, der <Subjekt> <Verb>", "sense": "Femininum Singular im Dativ"},
                    {"text": "<Nomen>, denen <Subjekt> <Verb>", "sense": "Plural aller Genera im Dativ"},
                ],
            },
        ],
    },
    {
        "request": "Präteritum von sein.",
        "rationale": "The full bounded person paradigm is the morphology Skill being taught; questions, negation, and time expressions remain out of scope.",
        "skills": [
            {
                "name": "Präteritum von sein bilden",
                "type": "morphology",
                "concepts": [
                    {"text": "ich war", "sense": "erste Person Singular"},
                    {"text": "du warst", "sense": "zweite Person Singular"},
                    {"text": "er/sie/es war", "sense": "dritte Person Singular"},
                    {"text": "wir waren", "sense": "erste Person Plural"},
                    {"text": "ihr wart", "sense": "zweite Person Plural"},
                    {"text": "sie/Sie waren", "sense": "dritte Person Plural oder Höflichkeitsform"},
                ],
            }
        ],
    },
    {
        "request": "Spanish por versus para for cause, means, purpose, and recipient.",
        "rationale": "Keep one function_words Skill because selecting among the four explicitly requested functions is the learner operation.",
        "skills": [
            {
                "name": "Distinguir por y para",
                "type": "function_words",
                "concepts": [
                    {"text": "por <causa>", "sense": "causa o motivo"},
                    {"text": "por <medio>", "sense": "medio o modo"},
                    {"text": "para <propósito>", "sense": "finalidad"},
                    {"text": "para <destinatario>", "sense": "persona o entidad destinataria"},
                ],
            }
        ],
    },
    {
        "request": "German verb-second word order in main clauses.",
        "rationale": "The learner arranges already selected constituents; the operation does not introduce new grammatical material.",
        "skills": [
            {
                "name": "Verbzweitstellung im Hauptsatz verwenden",
                "type": "word_order",
                "concepts": [
                    {"text": "<Subjekt> <finites Verb> <Mittelfeld>", "sense": "Subjekt im Vorfeld"},
                    {"text": "<Vorfeld> <finites Verb> <Subjekt> <Mittelfeld>", "sense": "anderes Satzglied im Vorfeld"},
                ],
            }
        ],
    },
    {
        "request": "Use German warten auf with the accusative.",
        "rationale": "The open-class verb governs the required preposition and complement, so the complete frame is one construction rather than an isolated function-word choice.",
        "skills": [
            {
                "name": "Warten auf mit Akkusativ verwenden",
                "type": "construction",
                "concepts": [{"text": "warten auf <Akkusativ>"}],
            }
        ],
    },
    {
        "request": "English present-perfect affirmative statements, negatives, and questions.",
        "rationale": "The affirmative form selection is morphology, while negative and question formation are separately taught sentence operations.",
        "skills": [
            {
                "name": "Form present-perfect affirmative statements",
                "type": "morphology",
                "concepts": [
                    {"text": "I have <past participle>"},
                    {"text": "you have <past participle>"},
                    {"text": "we have <past participle>"},
                    {"text": "they have <past participle>"},
                    {"text": "he/she/it has <past participle>"},
                ],
            },
            {
                "name": "Form present-perfect negative statements",
                "type": "syntax",
                "concepts": [
                    {"text": "I/you/we/they have not <past participle>"},
                    {"text": "he/she/it has not <past participle>"},
                ],
            },
            {
                "name": "Form present-perfect questions",
                "type": "syntax",
                "concepts": [
                    {"text": "Have I/you/we/they <past participle>?"},
                    {"text": "Has he/she/it <past participle>?"},
                ],
            },
        ],
    },
]


class ConceptDesignQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    pos: PartOfSpeech | None = None
    intended_sense: str | None = None
    context: str = ""


@lru_cache(maxsize=1)
def _skill_design_guidance() -> SkillDesignGuidance:
    """Build Skill design guidance backed by canonical course_rulebook rules."""
    rb = load_course_rulebook()
    return SkillDesignGuidance.model_validate(
        {
            "scope": {
                "objective": "Define the exact language capability requested before decomposing it.",
                "rules": [
                    "The request and explicit outcome set scope; do not expand to adjacent capabilities (negation, questions, time expressions) unless requested.",
                    rb.rule("skill.capability").requirement,
                    rb.rule("skill.transfer").requirement,
                    "Respect coherent explicit author or curriculum boundaries rather than expanding for theoretical paradigm completeness.",
                ],
            },
            "decomposition": {
                "objective": "Split the selected scope into independently teachable and assessable Skills.",
                "rules": [
                    rb.rule("skill.decomposition").requirement,
                    "Order prerequisite form systems before operations that use them and simpler contrasts before later ones.",
                ],
            },
            "type_selection": {
                "objective": "Choose exactly one SkillType from the learner operation being assessed, in priority order.",
                "decision_tree": [
                    {
                        "type": "clause_linking",
                        "when": "The learner builds a semantic or grammatical relationship between independently expressible propositions.",
                        "boundary": "Isolated conjunctions are function_words; mere constituent order is word_order.",
                    },
                    {
                        "type": "word_order",
                        "when": "The learner arranges already selected constituents in a required linear order.",
                        "boundary": "Adding or changing grammatical material belongs to syntax or morphology.",
                    },
                    {
                        "type": "morphology",
                        "when": "The learner forms or selects inflection, derivation, agreement, tense, aspect, person, number, gender, or case.",
                        "boundary": "Whole-sentence operations are syntax; lexically governed frames are construction.",
                    },
                    {
                        "type": "construction",
                        "when": "An open-class head governs required wording or the target is a reusable language-specific form-meaning frame.",
                        "boundary": "Closed-class choices are function_words; conventional routines are communicative_expression Concepts without a Skill.",
                    },
                    {
                        "type": "function_words",
                        "when": "The learner selects or interprets a closed-class word by semantic or grammatical function.",
                        "boundary": "Lexically governed prepositions belong with their head in construction.",
                    },
                    {
                        "type": "syntax",
                        "when": "The learner applies another productive sentence-level operation such as negation or question formation.",
                        "boundary": "Use syntax only after ruling out the narrower types above.",
                    },
                ],
            },
            "concept_generation": {
                "objective": "Choose the smallest complete set of learner-visible Skill Concepts that teaches and assesses each Skill.",
                "common_rules": [
                    rb.rule("skill.name").requirement,
                    rb.rule("skill.concepts").requirement,
                    rb.rule("concept.placeholder").requirement,
                    rb.rule("concept.pattern_fidelity").requirement,
                    rb.rule("concept.exact_form").requirement,
                    rb.rule("concept.realization_link").requirement,
                    "Use conventional terminal punctuation for complete utterances, not for fragments or abstract patterns.",
                ],
                "by_type": [
                    {
                        "type": skill_type,
                        "rules": [rb.rule(f"skill.{skill_type}").requirement],
                        "examples": examples,
                    }
                    for skill_type, examples in _TYPE_EXAMPLES.items()
                ],
            },
            "review": {
                "objective": "Verify the proposal against the canonical rulebook before mutating the inventory.",
                "rules": [
                    "Every grammatical request maps to a genuine Skill; lexical meanings and conventional expressions stay Skill-less.",
                    "Each Skill passes the single-instruction, single-practice-family, single-correction-rubric test.",
                    "Every in-scope alternative learners must choose among appears in the Concepts; remove padding and incidental examples.",
                    "Concept identities are unambiguous, nonredundant, and ordered conventionally.",
                ],
            },
            "worked_examples": _WORKED_EXAMPLES,
        }
    )


SKILL_DESIGN_GUIDANCE = _skill_design_guidance()


def _resolved_rules(language: str) -> JSON:
    root = files("openl2.courses").joinpath("concept_authoring_rules")
    rules = load_concept_authoring_rules(
        language,
        root=root,
        language_name=LANGUAGE_NAMES.get(language, language),
    )
    return rules.model_dump(mode="json", exclude_none=True)


def prepare_concept_design(
    language: str,
    queries: list[ConceptDesignQuery],
    course: str = "",
    level: str = "",
    track: str = "",
) -> PrepareConceptDesignResponse:
    """Return public Concept rules and dictionary evidence; the MCP client does the semantic selection."""

    language = resolve_study_language_code(language)
    if not queries or len(queries) > 30:
        raise ValueError("prepare_concept_design requires between 1 and 30 queries")
    inventory = None
    resolved_context: JSON = {}
    if course:
        target = resolve_course_target(course, level, track=track)
        inventory = load_course_inventory(target.track_root / "concepts.yaml").compile()
        resolved_context = {"course": target.course, "track": target.track, "level": target.level}
    gloss_source = CombinedGlossSource()
    prepared = []
    for index, query in enumerate(queries):
        lookup = gloss_source.lookup(language, query.text, pos=query.pos)
        dictionary = lookup.model_dump(mode="json", exclude_none=True)
        candidates = dictionary.get("candidates", [])
        dictionary["candidate_count"] = len(candidates)
        dictionary["candidates"] = candidates[:CONCEPT_DICTIONARY_CANDIDATE_LIMIT]
        dictionary["returned_candidate_count"] = len(dictionary["candidates"])
        if len(candidates) > CONCEPT_DICTIONARY_CANDIDATE_LIMIT:
            dictionary["omitted_candidate_count"] = len(candidates) - CONCEPT_DICTIONARY_CANDIDATE_LIMIT
        existing_concepts = []
        if inventory is not None:
            scores = []
            candidates = [(f"concept:{concept.key}", concept, concept.kind, "") for concept in inventory.concepts] + [
                (f"concept:{skill.key}.{concept.key}", concept, "skill", skill.name)
                for skill in inventory.skills
                for concept in skill.concepts
            ]
            for ref, concept, kind, skill_name in candidates:
                score = _match_score(
                    " ".join(filter(None, (query.text, query.intended_sense or "", query.context))),
                    [concept.text, concept.sense or "", concept.pos or ""],
                )
                priority = concept_match_priority(query.text, concept.text, ref)
                if priority < 3 or score != (0, 0):
                    scores.append((priority, score, ref, concept, kind, skill_name))
            scores.sort(key=lambda item: (item[0], -item[1][0], -item[1][1], item[3].text.casefold(), item[2]))
            existing_concepts = [
                {
                    "ref": ref,
                    "text": concept.text,
                    "sense": concept.sense or "",
                    "kind": kind,
                    **({"skill": skill_name} if skill_name else {}),
                    **({"pos": concept.pos} if concept.pos else {}),
                }
                for _priority, _score, ref, concept, kind, skill_name in scores[:SKILL_MATCH_LIMIT]
            ]
        prepared.append(
            {
                "index": index,
                "query": query.model_dump(mode="json", exclude_none=True),
                "dictionary": dictionary,
                "existing_concepts": existing_concepts,
            }
        )
    payload: JSON = {
        "ok": True,
        **resolved_context,
        "language": language,
        "rules": _resolved_rules(language),
        "queries": prepared,
        "proposal_contract": {"tool": "apply_add_course_concept_sets", "argument": "concept_sets"},
        "next_tools": [
            "apply_add_course_concept_sets",
            "apply_add_course_concept_set_members",
            "apply_replace_course_skill_concepts",
            "apply_revise_course_inventory",
        ],
        "mutated": False,
    }
    return PrepareConceptDesignResponse.model_validate(payload)


def prepare_skill_design(
    language: str,
    skill_type: SkillType,
) -> PrepareSkillDesignResponse:
    """Return read-only design guidance for one already selected Skill type."""

    language = resolve_study_language_code(language)
    skill_type = TypeAdapter(SkillType).validate_python(skill_type)
    skill_guidance = _skill_design_guidance()
    type_guidance = next(guidance for guidance in skill_guidance.concept_generation.by_type if guidance.type == skill_type)
    worked_examples = []
    for example in skill_guidance.worked_examples:
        selected_skills = [skill for skill in example.skills if skill.type == skill_type]
        if selected_skills:
            worked_examples.append(
                SkillDesignExample(
                    request=example.request,
                    rationale=example.rationale,
                    skills=selected_skills,
                )
            )
    guidance = PreparedSkillDesignGuidance(
        scope=skill_guidance.scope,
        decomposition=skill_guidance.decomposition,
        concept_generation=PreparedSkillConceptGeneration(
            objective=skill_guidance.concept_generation.objective,
            common_rules=skill_guidance.concept_generation.common_rules,
            type_guidance=type_guidance,
        ),
        review=skill_guidance.review,
        worked_examples=worked_examples,
    )
    payload: JSON = {
        "ok": True,
        "language": language,
        "skill_type": skill_type,
        "guidance": guidance.model_dump(mode="json"),
        "concept_rules": _resolved_rules(language),
        "proposal_contract": {"tool": "apply_add_course_concept_sets", "argument": "concept_sets"},
        "next_tools": [
            "apply_add_course_concept_sets",
            "apply_update_course_skill",
            "apply_replace_course_skill_concepts",
            "apply_revise_course_inventory",
        ],
        "mutated": False,
    }
    return PrepareSkillDesignResponse.model_validate(payload)


def _match_score(query: str, texts: list[str]) -> tuple[int, int]:
    query_text = query.casefold()
    query_tokens = tokenize(query)
    haystack = " ".join(text for text in texts if text).casefold()
    overlap = len(query_tokens & tokenize(haystack))
    phrase_match = int(bool(query_text and query_text in haystack))
    return phrase_match, overlap
