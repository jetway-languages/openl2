from __future__ import annotations

import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Protocol

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from .models import (
    GeneratedClozeHint,
    GeneratedConceptNote,
    GeneratedUnitContent,
    TaskBookContext,
)


PROMPT_VERSION = "openl2-book-v3"
DEFAULT_BOOK_MODEL = "gpt-6-luna"

BOOK_SYSTEM_PROMPT = """You are a senior language-textbook editor rendering a compact self-study unit from a structured OpenL2 task.

L1 / target-language rules:
- `l1` is the learner's native / instruction language. Write ALL learner-facing text in `l1`: `unit_title`, `goal_l1`, `context_lead`, `part_of_speech`, `gloss`, `watch_out`, every cloze `hint` and `translation`, `dialogue_note`, `role_play_setting_l1`, `role_play_goals_l1`, `practice_writing_prompt`, and `practice_speaking_prompt`.
- Even if source fields in the input JSON (such as `outcome`, `explanation`, `role_play.setting`, or `role_play.goals`) are written in a different language than `l1`, translate and adapt them cleanly into natural `l1`.
- Keep ALL target-language headwords, `useful_frames`, and `sample_practice_dialogue` lines in `language`.

Editorial style (strictly avoid AI/LLM-isms):
- Write like a real printed coursebook (e.g., English File, Assimil): crisp, direct, natural, zero fluff.
- Do NOT write motivational throat-clearing ("When traveling abroad...", "You don't need complicated vocabulary...", "Master the art of...", "Let's dive in", "Notice how effortlessly...").
- Avoid em-dashes ("—"). Use periods, colons, or parentheses instead.
- Never force target words into unnatural sentences. Every target-language line in `sample_practice_dialogue` must sound like something a real speaker would actually say.
- Keep `context_lead` to 1-2 short, factual sentences describing the situation.
- Keep `dialogue_note` to 1 concrete, practical observation, or `null` if nothing useful needs pointing out.

Pedagogical grounding:
- Produce one `concept_notes` entry for every item in `new_concepts`, preserving its exact `concept_ref`. Ground each `gloss` and optional `watch_out` in `explanation`, `sense`, and `examples`.
- Build `useful_frames` directly from the task's actual sentences (`cloze_exercises` and `dialogue_turns`).
- Produce one `cloze_hints` entry for EVERY item in `cloze_exercises`, preserving its exact `exercise_id`:
  - `hint`: the direct `l1` translation of the blanked `answer` in context (for example, in Spanish: "farmacéutico" for "pharmacist", "explicar" for "explain", "médica" for "medical", "urgente" for "urgent", "¿podría ayudar" for "Could you help"). Do NOT write vague riddles or indirect descriptions like "A quién necesitas ver" or "Lo que necesitas".
  - `translation`: a natural `l1` translation of `full_text`.
- Do NOT invent extra grammar-conjugation or error-spotting drills outside the task's authored exercises.
- If `role_play` is provided, render `role_play_setting_l1` and `role_play_goals_l1` in `l1`, and in `practice_writing_prompt` / `sample_practice_dialogue` invite the learner to try an alternative valid branch of the scenario. Never quote private `partner_summary` instructions directly to the learner.
"""


class BookGenerator(Protocol):
    model_name: str

    def generate(self, context: TaskBookContext) -> GeneratedUnitContent: ...


def task_context_payload(context: TaskBookContext) -> dict[str, object]:
    return asdict(context)


def cache_key_for(context: TaskBookContext, *, model: str, prompt_version: str = PROMPT_VERSION) -> str:
    payload = {
        "prompt_version": prompt_version,
        "model": model,
        "context": task_context_payload(context),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def load_cached_unit(cache_dir: Path, key: str) -> GeneratedUnitContent | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return GeneratedUnitContent.model_validate(data)
    except Exception:
        return None


def save_cached_unit(cache_dir: Path, key: str, content: GeneratedUnitContent) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(json.dumps(content.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


class TemplateBookGenerator:
    """Deterministic, zero-LLM generator built directly from compiled OpenL2 task data."""

    model_name = "template"

    def generate(self, context: TaskBookContext) -> GeneratedUnitContent:
        concept_notes: list[GeneratedConceptNote] = []
        for concept in context.new_concepts:
            gloss = concept.explanation or concept.sense or concept.skill or concept.display
            pos = concept.pos or ("phrase" if " " in concept.display else "item")
            concept_notes.append(
                GeneratedConceptNote(
                    concept_ref=concept.ref,
                    headword=concept.display,
                    part_of_speech=pos,
                    gloss=gloss,
                    watch_out=None,
                )
            )

        cloze_hints = [
            GeneratedClozeHint(
                exercise_id=ex.exercise_id,
                hint=ex.target_concept_sense or ex.target_concept_display,
                translation="",
            )
            for ex in context.cloze_exercises
        ]

        writing_prompt = ""
        if context.role_play:
            writing_prompt = (
                f"Write a short dialogue with {context.role_play.character_name} ({context.role_play.character_role}) "
                f'starting from: "{context.role_play.opening_question}"'
            )
        elif context.writing_prompts:
            writing_prompt = context.writing_prompts[0]
        else:
            writing_prompt = f"Write 3-4 sentences using the key language from this unit to {context.outcome}."

        return GeneratedUnitContent(
            unit_title=context.lesson_title or context.outcome,
            goal_l1=context.outcome,
            context_lead=context.extra_notes[0] if context.extra_notes else "",
            concept_notes=concept_notes,
            useful_frames=[],
            cloze_hints=cloze_hints,
            dialogue_note=None,
            role_play_setting_l1=context.role_play.setting if context.role_play else None,
            role_play_goals_l1=list(context.role_play.goals) if context.role_play else [],
            practice_writing_prompt=writing_prompt,
            practice_speaking_prompt=None,
            sample_practice_dialogue=[],
        )


class OpenAIBookGenerator:
    """Default LLM generator backed by the OpenAI Responses API structured outputs."""

    def __init__(self, *, model: str | None = None, timeout: float = 90.0) -> None:
        self.model_name = model or os.environ.get("OPENL2_BOOK_MODEL") or os.environ.get("OPENL2_OPENAI_MODEL") or DEFAULT_BOOK_MODEL
        self.timeout = timeout

    def generate(self, context: TaskBookContext) -> GeneratedUnitContent:
        if OpenAI is None:
            raise RuntimeError("Install openl2[analysis] (or `pip install openai`) to render books with OpenAI.")
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY in your environment or .env file to render books.")
        client = OpenAI(timeout=self.timeout, max_retries=1)
        user_payload = json.dumps(task_context_payload(context), ensure_ascii=False)
        try:
            response = client.responses.parse(
                model=self.model_name,
                store=False,
                input=[
                    {"role": "system", "content": BOOK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                text_format=GeneratedUnitContent,
            )
        except Exception as error:
            raise RuntimeError(f"OpenAI book generation failed ({type(error).__name__}): {error}") from error
        if response.status != "completed" or response.output_parsed is None:
            raise RuntimeError(f"OpenAI did not return a complete book unit (status={response.status!r}).")
        return response.output_parsed
