from __future__ import annotations

import json
import os
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Protocol

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from .models import (
    AnkiConceptEnrichment,
    AnkiTaskConceptInput,
    AnkiTaskEnrichmentContext,
    GeneratedAnkiConceptEnrichment,
    GeneratedAnkiTaskEnrichment,
)


PROMPT_VERSION = "openl2-anki-v3"
DEFAULT_ANKI_MODEL = "gpt-6-luna"
DEFAULT_ANKI_CACHE_DIR = Path(".openl2-anki-cache")

ANKI_SYSTEM_PROMPT = """You are a senior language-learning flashcard editor enriching Anki notes from a structured OpenL2 task.

L1 / target-language rules:
- `l1` is the learner's native language. Write ALL learner-facing glosses, translations, hints, cues, and notes in natural `l1`.
- Keep target-language forms intact only when quoting a target word inside a short `usage_note`.

Card-design discipline (strictly avoid clutter and LLM fluff):
- Atomic, scannable cards: every field is read in 2-5 seconds during spaced repetition.
- `native_meaning`: crisp, direct L1 meaning (typically 2-8 words, like a great learner dictionary gloss). No full-paragraph essays.
- `part_of_speech`: compact label in `l1` (e.g. 'n. (m.)', 'n. (f.)', 'v.', 'adj.', 'phrase', 'greeting', 'pattern').
- `literal_gloss`: include ONLY when literal structure meaningfully helps memory (e.g., Spanish 'Mucho gusto' -> 'much pleasure'). Otherwise return "".
- `example_translation`: natural, idiomatic `l1` translation of `example_text` (match sentence vs. fragment punctuation cleanly).
- `cloze_hint`: direct `l1` cue for the blanked `cloze_surface` in context (e.g., 'coffee', 'to go', 'a (masc.)').
  - NEVER repeat `cloze_surface` or its headword in `cloze_hint`, even for loanwords or cultural foods (for example, write 'thick corn-based drink' instead of 'atole', and 'sweet rice drink' instead of 'horchata').
  - For proper nouns (city/person names like 'Puebla' or 'Oaxaca') where no non-leaking L1 cue exists, return "" so Anki skips generating a giveaway Cloze card.
- `usage_note`: at most ONE concise, practical sentence in `l1` (register, gender, contraction, or false-friend tip). Return "" if the meaning is already self-evident.
- `production_cue`: a crisp, 1-second L1 cue whose EXACT target-language answer is `target_surface` (grounded strictly in `target_surface` and `example_text`).
  - NEVER invent a different noun, verb, or scenario than `target_surface` (if `target_surface` is "Hubo una fiesta", write "There was a party (event that took place)" — NEVER "Tell a friend a meeting took place"; if `target_surface` is "Estudié para viajar", write "I studied in order to travel" — NEVER "Explain that you worked to help").
  - For concrete nouns/phrases, use the direct L1 gloss (e.g., "hot chocolate", "for here or to go?"), not wordy instructions like "Name a warm chocolate drink."
  - Never include the target-language answer in `production_cue`.
- Produce one entry in `concepts` for EVERY item in the input `concepts` list, preserving its exact `concept_ref`.
"""


class AnkiEnrichmentGenerator(Protocol):
    model_name: str

    def generate(self, context: AnkiTaskEnrichmentContext) -> GeneratedAnkiTaskEnrichment: ...


def enrichment_context_payload(context: AnkiTaskEnrichmentContext) -> dict[str, object]:
    return asdict(context)


def cache_key_for(
    context: AnkiTaskEnrichmentContext,
    *,
    model: str,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    payload = {
        "prompt_version": prompt_version,
        "model": model,
        "context": enrichment_context_payload(context),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def load_cached_enrichment(cache_dir: Path, key: str) -> GeneratedAnkiTaskEnrichment | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return GeneratedAnkiTaskEnrichment.model_validate(data)
    except Exception:
        return None


def save_cached_enrichment(cache_dir: Path, key: str, content: GeneratedAnkiTaskEnrichment) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(json.dumps(content.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _first_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ""
    # Only break on sentence-ending punctuation followed by an uppercase start (avoids breaking inside "Use Hola. anytime...")
    match = re.search(r"^(.+?[.!?])(?=\s+[A-ZÁÉÍÓÚÑ¿¡]|$)", cleaned)
    return match.group(1).strip() if match else cleaned


_POS_LABELS: dict[str, str] = {
    "noun": "n.",
    "proper_noun": "proper n.",
    "verb": "v.",
    "adjective": "adj.",
    "adverb": "adv.",
    "pronoun": "pron.",
    "preposition": "prep.",
    "conjunction": "conj.",
    "determiner": "det.",
    "interjection": "interj.",
    "numeral": "num.",
    "particle": "part.",
}


def format_pos_label(pos: object, *, kind: str = "", skill_type: str = "") -> str:
    if pos is not None:
        raw = getattr(pos, "value", None)
        if not isinstance(raw, str):
            raw = str(pos)
            if "." in raw:
                raw = raw.rsplit(".", 1)[-1]
        norm = raw.strip().lower()
        if norm:
            return _POS_LABELS.get(norm, norm.replace("_", " "))
    if kind == "communicative_expression":
        return "phrase"
    if kind == "skill":
        return skill_type.replace("_", " ") if skill_type else "pattern"
    if kind == "lexical":
        return "vocab"
    return kind.replace("_", " ")


def _compact_pos(concept: AnkiTaskConceptInput) -> str:
    return format_pos_label(concept.pos, kind=concept.kind, skill_type=concept.skill_type)


def _strip_target_leak(text: str, target_surface: str, concept_text: str = "") -> str:
    if not text:
        return text
    text_lower = text.casefold()
    for candidate in (target_surface, concept_text):
        cleaned = re.sub(r"[¿?¡!.,;:]+", "", candidate or "").strip()
        # Also check without leading determiner (e.g. "El chocolate caliente" -> "chocolate caliente")
        variants = [cleaned]
        parts = cleaned.split()
        if len(parts) >= 2 and parts[0].casefold() in {"el", "la", "los", "las", "un", "una", "le", "la", "les", "der", "die", "das", "the", "a", "an"}:
            variants.append(" ".join(parts[1:]))
        for variant in variants:
            if len(variant) >= 3 and variant.casefold() in text_lower:
                return ""
    return text


def _template_concept_enrichment(
    concept: AnkiTaskConceptInput,
    *,
    language: str,
    l1: str,
    register: str,
) -> GeneratedAnkiConceptEnrichment:
    same_lang = language.split("-")[0].casefold() == l1.split("-")[0].casefold()
    explanation_clean = re.sub(r"\s+", " ", concept.explanation or "").strip()
    sense_clean = (concept.sense or "").strip()

    # OpenL2 concept senses are target-language; task explanations are in instruction language (L1).
    if not same_lang and explanation_clean:
        meaning = _first_sentence(explanation_clean)
    elif sense_clean:
        meaning = sense_clean
    elif explanation_clean:
        meaning = _first_sentence(explanation_clean)
    else:
        meaning = concept.concept

    usage_note = ""
    if explanation_clean and explanation_clean.casefold() != meaning.casefold():
        if explanation_clean.startswith(meaning):
            usage_note = explanation_clean[len(meaning) :].strip()
        else:
            usage_note = explanation_clean

    # Only emit a Cloze hint when we have a specific, non-leaking cue (never a bare POS tag like "n." or "proper n.")
    cloze_hint = ""
    if not same_lang and explanation_clean:
        cloze_hint = _strip_target_leak(_first_sentence(explanation_clean), concept.target_surface, concept.concept)
    else:
        cloze_hint = _strip_target_leak(sense_clean or meaning, concept.target_surface, concept.concept)
    if len(cloze_hint) > 72:
        cloze_hint = cloze_hint[:69].rsplit(" ", 1)[0] + "…"

    register_suffix = f" ({register})" if register and register != "neutral" else ""
    safe_meaning = _strip_target_leak(meaning, concept.target_surface, concept.concept)
    if safe_meaning and safe_meaning.casefold() != concept.target_surface.casefold():
        production_cue = f"{safe_meaning}{register_suffix}"
    else:
        # Avoid generating a leaking Production card in --no-llm mode when no clean L1 cue exists.
        production_cue = ""

    return GeneratedAnkiConceptEnrichment(
        concept_ref=concept.concept_ref,
        native_meaning=meaning,
        part_of_speech=_compact_pos(concept),
        literal_gloss="",
        example_translation="",
        cloze_hint=cloze_hint,
        usage_note=usage_note,
        production_cue=production_cue,
    )


class TemplateAnkiGenerator:
    """Deterministic, zero-LLM enrichment generator built directly from compiled OpenL2 task metadata."""

    model_name = "template"

    def generate(self, context: AnkiTaskEnrichmentContext) -> GeneratedAnkiTaskEnrichment:
        title = (context.lesson_title or "").strip()
        if not title:
            title = _first_sentence(context.outcome or context.task_id).rstrip(".")
        if len(title) > 48:
            title = title[:45].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
        items = [
            _template_concept_enrichment(
                concept,
                language=context.language,
                l1=context.l1,
                register=context.register,
            )
            for concept in context.concepts
        ]
        return GeneratedAnkiTaskEnrichment(task_title_l1=title, concepts=items)


class OpenAIAnkiGenerator:
    """LLM enrichment generator backed by OpenAI Responses API structured outputs."""

    def __init__(self, *, model: str | None = None, timeout: float = 90.0) -> None:
        self.model_name = model or os.environ.get("OPENL2_ANKI_MODEL") or os.environ.get("OPENL2_OPENAI_MODEL") or DEFAULT_ANKI_MODEL
        self.timeout = timeout

    def generate(self, context: AnkiTaskEnrichmentContext) -> GeneratedAnkiTaskEnrichment:
        if OpenAI is None:
            raise RuntimeError("Install openl2[analysis] (or `pip install openai`) to enrich Anki decks with OpenAI.")
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY in your environment or .env file to enrich Anki decks with OpenAI, or pass --no-llm.")
        client = OpenAI(timeout=self.timeout, max_retries=1)
        user_payload = json.dumps(enrichment_context_payload(context), ensure_ascii=False)
        try:
            response = client.responses.parse(
                model=self.model_name,
                store=False,
                input=[
                    {"role": "system", "content": ANKI_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                text_format=GeneratedAnkiTaskEnrichment,
            )
        except Exception as error:
            raise RuntimeError(f"OpenAI Anki enrichment failed ({type(error).__name__}): {error}") from error
        if response.status != "completed" or response.output_parsed is None:
            raise RuntimeError(f"OpenAI did not return a complete Anki enrichment (status={response.status!r}).")
        return response.output_parsed


def generate_task_enrichment(
    context: AnkiTaskEnrichmentContext,
    *,
    generator: AnkiEnrichmentGenerator,
    cache_dir: Path | None = DEFAULT_ANKI_CACHE_DIR,
    use_cache: bool = True,
) -> tuple[GeneratedAnkiTaskEnrichment, bool]:
    key = cache_key_for(context, model=generator.model_name)
    if use_cache and cache_dir is not None:
        cached = load_cached_enrichment(cache_dir, key)
        if cached is not None:
            return cached, True
    content = generator.generate(context)
    if use_cache and cache_dir is not None:
        save_cached_enrichment(cache_dir, key, content)
    return content, False


def resolve_anki_generator(
    generator: AnkiEnrichmentGenerator | None = None,
    *,
    model: str | None = None,
    no_llm: bool = False,
) -> AnkiEnrichmentGenerator:
    if generator is not None:
        return generator
    if no_llm:
        return TemplateAnkiGenerator()
    return OpenAIAnkiGenerator(model=model)


def enrichment_map_from_generated(generated: GeneratedAnkiTaskEnrichment) -> dict[str, AnkiConceptEnrichment]:
    result: dict[str, AnkiConceptEnrichment] = {}
    for item in generated.concepts:
        result[item.concept_ref] = AnkiConceptEnrichment(
            native_meaning=item.native_meaning.strip(),
            literal_gloss=item.literal_gloss.strip(),
            usage_note=item.usage_note.strip(),
            production_cue=item.production_cue.strip(),
            example_translation=item.example_translation.strip(),
            cloze_hint=item.cloze_hint.strip(),
            part_of_speech=item.part_of_speech.strip(),
        )
    return result
