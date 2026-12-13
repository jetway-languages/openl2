"""Compact course-authoring guidelines for tools and agents.

Normative quality rules live in ``openl2.courses.course_rulebook``; this module
provides concise workflow guidance and points to the relevant rulebook checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .repository import LevelRepository


@dataclass(frozen=True)
class GuidelineTopic:
    name: str
    title: str
    summary: str
    rules: tuple[str, ...]
    related_checks: tuple[str, ...] = ()
    rubrics: dict[str, Any] | None = None

    def to_dict(self, *, level_dir: Path | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "topic": self.name,
            "title": self.title,
            "summary": self.summary,
            "rules": list(self.rules),
            "related_checks": list(self.related_checks),
        }
        if self.rubrics:
            payload["rubrics"] = self.rubrics
        if level_dir is not None:
            criteria = LevelRepository(level_dir).load_exit_criteria()
            if criteria:
                payload["level_criteria"] = criteria
        return payload


EXERCISE_QUALITY_RUBRIC: dict[str, Any] = {
    "summary": "Judge exercises by type. Short beginner language is fine when the exercise type supplies or licenses the context the learner move needs.",
    "context_licenses": [
        {
            "id": "target_license",
            "rule": "Context-dependent language is valid when the phrase or discourse move is itself the taught target and the explanation states when to use it.",
            "examples": ["And you?", "Me too."],
        },
        {
            "id": "cue_license",
            "rule": "Context-dependent language is valid when the immediately preceding turn supplies the required cue.",
            "examples": ["clerk: Would you like coffee or tea? / learner: Tea, please."],
        },
        {
            "id": "scenario_license",
            "rule": "Context-dependent language is valid when the exercise prepares an exact learner move used in the task's Perform dialogue.",
            "examples": ["A short 'too' utterance that matches a learner turn after another speaker states the same fact."],
        },
    ],
    "by_type": {
        "presentation": {
            "purpose": "Introduce a reusable form, phrase, or frame with a concise L1-tailored explanation.",
            "good": [
                "The text is a natural, usable learner phrase, sentence, or frame.",
                "Context-dependent phrases explain their use condition.",
            ],
            "flag": [
                "A reply, repair, or discourse move omits when to use it.",
                "The explanation describes app mechanics, pads with jargon, or merely duplicates the translation.",
            ],
        },
        "utterance": {
            "purpose": "Practice one learner-producible target turn.",
            "good": [
                "The utterance is a useful learner move or conventional short answer.",
                "Context-dependent utterances are target-licensed or scenario-licensed.",
            ],
            "flag": [
                "A cue-dependent repair or reply appears without its required context.",
                "A context-dependent word such as 'too' is neither a target nor used in the Perform dialogue.",
            ],
        },
        "perform": {
            "purpose": "Integrate prepared task targets in a connected, believable interaction.",
            "good": [
                "Learner turns advance the outcome and change what the partner knows or does.",
                "Context-dependent phrases pay off where the preceding turn supplies their cue.",
            ],
            "flag": [
                "Unmotivated echo turns pad the dialogue.",
                "Exercises fail to prepare the actual learner turns.",
            ],
        },
    },
}


GUIDELINE_TOPICS: dict[str, GuidelineTopic] = {
    "course-structure": GuidelineTopic(
        name="course-structure",
        title="Course Structure",
        summary="How a course is organized across levels, Concepts, Skills, tasks, task material, and audits.",
        rules=(
            "Each level owns concepts.yaml with level-local Concept Sets and home Concepts; all levels compile into one track inventory with shared genuine Skills.",
            "Level directories own chronological tasks, criteria, and task material; lesson targets place home Concepts while annotations may reuse Concepts from earlier levels.",
            "Use support_only: true on lexical/orthography sets for incidental contextual fillers that are never taught as course targets; support-only sets cannot define Skills.",
            "exercise_source selects course-authored or runtime-generated instructional exercises; runtime courses must not contain authored exercises.",
            "When naturalness, learner speaking power, author judgment, audit findings, and validation rules conflict, resolve them in that order.",
            "Prefer bounded edits that preserve the course's existing organization unless the structure itself is the problem.",
        ),
        related_checks=("structure", "consistency", "skill-reachability"),
    ),
    "levels": GuidelineTopic(
        name="levels",
        title="Levels",
        summary="How to decide whether content belongs at a level.",
        rules=(
            "Use the level's exit criteria as the authority for level fit.",
            "Check opportunities for every outcome across the level, including permitted help. Trace each available delivery path. A supplied answer cannot establish independent use.",
            "Place a Concept or Skill at the first level where it is load-bearing for a task or explicitly required by the course design.",
            "Move misplaced inventory to its proper level rather than dropping it.",
            "For A1-style levels, prefer short, concrete, predictable communication with strong support.",
        ),
        related_checks=("course.progression", "course.task.level_fit", "course.tasks.sequence", "skill-reachability"),
    ),
    "concepts": GuidelineTopic(
        name="concepts",
        title="Concepts",
        summary="How Lexical, Communicative Expression, Skill, and Orthography Concepts are authored.",
        rules=(
            "Every Concept represents one teachable unit with an explicit kind: lexical, communicative_expression, skill, or orthography.",
            "Lexical and communicative_expression Concepts have no Skill and require a target-language sense; Skill Concepts belong to one genuine Skill and add a sense only when text plus Skill is ambiguous.",
            "Follow language citation conventions (concept_authoring_rules) and reuse one canonical Lexical Concept identity whenever language, text, POS, and sense match.",
            "Avoid comma lists, bundled concepts, or parenthetical author notes in Concept text.",
            "In Concept Set template courses, declare UDv2 patterns/roles accurately and use typed provider-set placeholders (<SetName, feature=value>).",
        ),
        related_checks=("concept.lexical_shape", "concept.sense", "concept.citation_form", "concept.placeholder", "concept.pattern_fidelity"),
    ),
    "skills": GuidelineTopic(
        name="skills",
        title="Skills",
        summary="How to design coherent, predictable Skills and provider sets.",
        rules=(
            "Create a Skill only for an assessable grammatical ability beyond recalling a meaning or communicative expression; vocabulary topics are lexical Concept Sets, never Skills.",
            "Name Skills in the target language for the learner ability, not implementation mechanics.",
            "Use Concept Set prerequisites only for explicit prior teaching gates; decomposition and provider membership do not imply prior teaching.",
            "Keep structural provider sets (concept_sets/templates without a teaching kind) tight so they license only valid slot fillers.",
            "When task-material authoring exposes a missing prerequisite or reusable filler, update the inventory so material stays natural.",
        ),
        related_checks=("skill.capability", "skill.decomposition", "skill.type", "course.concept_set.coherence", "course.skills.redundancy"),
    ),
    "tasks": GuidelineTopic(
        name="tasks",
        title="Tasks",
        summary="How to design tasks, apply the 4-step placement and class-weaving decision tree, and select Concept targets.",
        rules=(
            "Each task states one observable communicative act in chronological order of introduction.",
            "Step 1 (Outcome-Driving Spine Target): Teach Skills, high-leverage verbs/modals/connectors, primary speech-act expressions, and anchor scenario nouns/adjectives as primary targets of the Spine task whose outcome depends on them.",
            "Step 2 (Closed-Class Anchor + Carrier-Slot Weaving): When introducing a closed reference set (cardinal numbers, months, weekdays, ordinals, core colors), teach only 1-2 representative exemplars alongside the communicative frame in the anchor task, then weave remaining members 1-2 per task into downstream Spine tasks with natural carrier slots (e.g., 'Room 17', 'Gate 19', 'March 12', 'a black coat') practiced in both Core and the integrative scenario without hijacking the host task's topic or Core title.",
            "Step 3 (Open-Taxonomy Optional Breadth -> VocabPack): Put non-essential open-taxonomy domain nouns/adjectives (extra foods, furniture, clothing items, animals, exam wordlists) in level vocab_packs anchored after_task; never park high-leverage communicative power or foundational closed-class reference sets in topical packs.",
            "Step 4 (Incidental Proper Names -> support_only): Put proper names and untaught background labels in support_only sets rather than Spine targets or Vocab Packs.",
            "Keep Core load within 4-7 newly taught targets (default max 7; max 2 new targets from the same closed_class unless concept_dose_override is set); never over-stuff under-tasked levels to 7/7 instead of adding real communicative Spine tasks.",
            "Set register only when it shapes the produced language; omit it for neutral default.",
        ),
        related_checks=(
            "course.task.outcome",
            "course.task.target_fit",
            "course.task.load",
            "task-concept-load",
            "task-closed-class-overload",
            "task-closed-class-unwoven",
            "course.vocab_pack.no_power_leak",
            "course.communicative_priority",
            "skill-reachability",
        ),
    ),
    "task-arc": GuidelineTopic(
        name="task-arc",
        title="Task Arc",
        summary="How tasks should progress within and across levels.",
        rules=(
            "Introduce prerequisite structures before breadth (near-synonyms, expression variants, or vocabulary lists).",
            "Interleave themes across tasks for retention rather than clustering every same-theme task back-to-back.",
            "When material authoring reveals a progression flaw, edit the task arc (reorder, split, narrow, merge) rather than forcing awkward scripts.",
            "Higher-level revisiting of an outcome must add meaningful complexity, register, independence, or scope.",
        ),
        related_checks=(
            "course.progression",
            "course.communicative_priority",
            "course.task_duplication",
            "course.tasks.sequence",
            "skill-reachability",
        ),
    ),
    "task_material": GuidelineTopic(
        name="task_material",
        title="Task Material",
        summary="How to author Core exercises and integrative Perform, Role Play, Listening, Reading, and Writing lessons.",
        rules=(
            "Inspect task state first so material only uses prior-task, current-task, or support-only Concepts.",
            "Give every Core lesson a short, natural target-language example sentence title from its exercises (course.lesson.title).",
            "For everyday beginner tasks, try a short spoken Perform after Core. With a new script, plan print practice alongside speech. Follow the stated goals of reading and exam courses.",
            "Around A2 or equivalent, choose freely among activities. Use Perform for an unfamiliar routine, Role Play for independent choices using familiar language, and Listening, Reading or Writing when those abilities need practice.",
            "Keep each supplementary activity tied to the task. Put a written source in a Reading lesson, keep the answers out of the setting, and avoid using a document as a speaker.",
            "Use presentation to introduce targets needing explanation (listing all co-introduced targets in presentation_concepts) and utterance for additional producible practice; do not duplicate the same sentence as both.",
            "Declare reusable literal components once on the Concept's decomposition; in lesson annotations, annotate the enclosing construction and its concrete slot fillers rather than repeating fixed components.",
            "In Perform, write the expected learner reply in the target language. The setting and preceding dialogue should make its purpose and referents clear.",
            "Give every Perform and Role Play a natural conversational entry and closure: never open with an unprompted cold-start declarative statement out of thin air, and never pad a resolved exchange by polling sibling closed-class items ('And in March? And in June or July?').",
            "Keep Perform/Role Play turns purposeful: learner turns should change what the partner knows or does; avoid unmotivated echo replies (course.task_material.echo_purpose).",
            "For comprehension questions (Listening, Video, Reading), ask one independently answerable question per item in its declared language with a minimal source-grounded reference answer.",
            "Use level Vocab Packs to teach additional lexical vocabulary and communicative expressions outside Core lessons.",
            "Verify annotations via get_text_annotation_candidates / apply_select_text_annotation and inspect annotation_review before marking semantic audits clean.",
        ),
        related_checks=(
            "task-sentence-unannotated",
            "task-concept-not-producible",
            "task-scenario-consecutive-speaker",
            "course.lesson.title",
            "course.exercise.annotation_fidelity",
            "course.exercise.explanation",
            "course.exercise.naturalness",
            "course.exercise.target_fit",
            "course.task_material.annotation_fidelity",
            "course.task_material.echo_purpose",
            "course.task_material.role_play_fit",
            "course.task_material.capability_integration",
            "course.task_material.comprehension_questions",
            "course.task_material.dialogue_coherence",
            "course.task_material.outcome_fidelity",
            "course.lesson.expression_extension",
            "course.lesson.expression_contrast",
        ),
        rubrics={"exercise_quality": EXERCISE_QUALITY_RUBRIC},
    ),
}


def list_guideline_topics() -> list[dict[str, str]]:
    return [{"topic": topic.name, "title": topic.title, "summary": topic.summary} for topic in GUIDELINE_TOPICS.values()]


def get_authoring_guidelines(topic: str, *, level_dir: Path | None = None) -> dict[str, Any]:
    key = topic.strip().lower()
    if key not in GUIDELINE_TOPICS:
        raise KeyError(f"Unknown guideline topic '{topic}'. Available: {', '.join(GUIDELINE_TOPICS)}")
    return GUIDELINE_TOPICS[key].to_dict(level_dir=level_dir)


def guideline_markdown(topic: str) -> str:
    data = get_authoring_guidelines(topic)
    lines = [f"# {data['title']}", "", data["summary"], "", "## Rules"]
    lines.extend(f"- {rule}" for rule in data["rules"])
    if data["related_checks"]:
        lines.extend(["", "## Related Checks"])
        lines.extend(f"- {check}" for check in data["related_checks"])
    return "\n".join(lines) + "\n"
