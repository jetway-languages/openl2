"""Sliding-window numeric (0–100) difficulty predictor for passages and transcripts.

Combines OpenL2's open-world UD v2 skill/lexical analysis with continuous
curriculum task-position features (and optional ``wordfreq`` Zipf frequency
signals when installed) using per-language calibrated weights.

Scores live on OpenL2's canonical ``0.0–100.0`` proficiency scale and are
mapped onto any course or framework's levels (CEFR A1–C2, JLPT N5–N1,
HSK 1–9, or custom ``proficiency_range`` bands in ``level.yaml``).

Text-based difficulty and listening difficulty (speech rate / ASR quality)
are kept strictly separate so spoken-register calibration can evolve
independently of written text difficulty.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .analyzers import AnalyzerConfig, analyze_texts
from .construction_providers import ProviderGraph
from .context import LevelContext, resolve_course_contexts
from .inventory_models import TargetCourseInventory
from .linguistic_analysis import LinguisticAnalysis, stanza_analyses
from .passage_analysis import (
    _adjacent_apostrophe_spans,
    _deduplicate_skills_by_level,
    _normalize_apostrophes,
    analyze_passage,
)
from .proficiency_scale import (
    DEFAULT_SCALES,
    ProficiencyScale,
    get_framework_scale,
    scale_for_course,
)
from .task_files import load_level_tasks

_WEIGHTS_PATH = Path(__file__).resolve().parent / "data" / "level_weights.json"

_DEFAULT_CEFR_MIDPOINTS: tuple[float, ...] = (10.0, 30.0, 50.0, 70.0)

_SPOKEN_FILLERS: dict[str, frozenset[str]] = {
    "de": frozenset({
        "äh", "ähm", "hm", "hmm", "mhm", "aha", "na", "tja", "naja",
        "okay", "ok", "ne", "gell", "halt", "eben", "quasi", "sozusagen",
        "ey", "boah",
    }),
    "fr": frozenset({
        "euh", "heu", "hm", "hmm", "bah", "ben", "hein", "bon", "bref",
        "voilà", "quoi", "okay", "ok", "ouais", "genre", "enfin", "tiens",
    }),
    "en": frozenset({"uh", "um", "er", "erm", "hm", "hmm", "mhm", "uh-huh", "okay", "ok", "yeah", "yep"}),
    "nl": frozenset({"eh", "uh", "uhm", "hm", "hmm", "nou", "hè", "oké", "okay", "ok", "ja"}),
    "it": frozenset({"eh", "ehm", "uhm", "mah", "boh", "beh", "allora", "cioè", "insomma", "ok", "okay"}),
    "ja": frozenset({"えっと", "えーと", "えー", "あの", "あのう", "その", "まあ", "なんか", "うん", "ええ"}),
}

_STUTTER_RE = re.compile(
    r"\b("
    r"de|le|la|les|je|tu|il|elle|on|nous|vous|et|à|un|une|des|que|qui|ce|se|ne|pas|"
    r"der|die|das|ich|du|er|sie|es|wir|und|in|zu|ein|eine|den|dem|mit|von|"
    r"the|a|an|i|you|he|she|we|they|and|to|of|in|it|is|was|that|"
    r"het|een|ik|jij|hij|zij|wij|en|van|op|te|"
    r"il|lo|la|i|gli|le|di|a|da|in|che|non|un|una|io|tu|noi"
    r")\s+\1\b",
    re.IGNORECASE,
)

_NON_SPEECH_TAG_RE = re.compile(r"[\[\(][^\]\)]{1,30}[\]\)]")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿäöüßÄÖÜ\u0620-\u065F\u066E-\u06D3]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouyàâäéèêëîïôöùûüæœáíóúñäöüß]+", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


class TranscriptCue(BaseModel):
    """A single timed transcript or subtitle cue."""

    model_config = ConfigDict(extra="ignore")
    start: float = Field(ge=0.0)
    duration: float = Field(default=0.0, ge=0.0)
    text: str


class WindowDifficulty(BaseModel):
    """Textual (and optional local speech-rate) difficulty for one sliding window."""

    model_config = ConfigDict(extra="forbid")
    index: int
    start_sec: float | None = None
    end_sec: float | None = None
    sentence_count: int
    token_count: int
    score: float | None
    level: str | None
    band_probabilities: dict[str, float]
    wpm: float | None = None
    features: dict[str, float]


class ListeningDifficulty(BaseModel):
    """Spoken-audio listening load, kept strictly separate from textual difficulty."""

    model_config = ConfigDict(extra="forbid")
    wpm: float | None = None
    active_wpm: float | None = None
    burst_p85_wpm: float | None = None
    syllables_per_sec: float | None = None
    pause_ratio: float | None = None
    timing_reliable: bool = True
    speech_rate_band: Literal["slow", "moderate", "fast", "very_fast"] | None = None
    listening_score: float | None = None
    unpunctuated_asr_ratio: float = 0.0
    foreign_language_ratio: float = 0.0


class DifficultyProfile(BaseModel):
    """Sliding-window numeric (0–100) difficulty profile for a passage or transcript."""

    model_config = ConfigDict(extra="forbid")
    language: str
    framework_id: str = "cefr"
    model_variant: Literal["zipf", "core"]
    bands: tuple[str, ...]
    overall_score: float | None
    overall_level: str | None
    band_probabilities: dict[str, float]
    baseline_score: float | None
    easy_p10_score: float | None
    peak_p90_score: float | None
    peak_timestamp_sec: float | None = None
    sentence_count: int
    token_count: int
    features: dict[str, float]
    windows: list[WindowDifficulty]
    listening: ListeningDifficulty | None = None
    status: Literal["scored", "unsupported"] = "scored"


def _base_lang(language: str) -> str:
    return language.casefold().split("-")[0].strip()


@lru_cache(maxsize=8)
def _cached_frequency_dict(lang: str) -> dict[str, float]:
    from wordfreq import get_frequency_dict  # type: ignore[import-not-found]

    return get_frequency_dict(lang)


def _safe_zipf_frequency(word: str, lang: str) -> float:
    from wordfreq import zipf_frequency  # type: ignore[import-not-found]

    if lang == "ja":
        freq = _cached_frequency_dict("ja").get(word, 0.0)
        return round(math.log10(freq) + 9.0, 2) if freq > 0.0 else 0.0
    try:
        return float(zipf_frequency(word, lang))
    except (ImportError, LookupError, OSError):
        freq = _cached_frequency_dict(lang).get(word, 0.0)
        return round(math.log10(freq) + 9.0, 2) if freq > 0.0 else 0.0


def _get_zipf_fn(use_wordfreq: bool) -> Callable[[str, str], float] | None:
    if not use_wordfreq:
        return None
    try:
        import wordfreq  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return None
    return _safe_zipf_frequency


@lru_cache(maxsize=1)
def load_level_weights(path: Path = _WEIGHTS_PATH) -> dict:
    """Load bundled per-language level predictor weights."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_curriculum_position_map(
    contexts: Sequence[LevelContext],
    *,
    scale: ProficiencyScale | None = None,
) -> dict[str, float]:
    """Map every taught Concept ref onto the canonical 0–100 proficiency axis.

    Each task's position is interpolated inside its level's ``[min_score, max_score)``
    range on ``scale`` (falling back to ``scale_for_course`` when omitted).
    Each concept receives the earliest position at which it is introduced in a
    ``core`` lesson.
    """
    if not contexts:
        return {}
    resolved_scale = scale or scale_for_course(
        contexts[0].framework,
        [(ctx.level, ctx.proficiency_range) for ctx in contexts],
    )
    pos_by_ref: dict[str, float] = {}
    for ctx in contexts:
        bounds = ctx.proficiency_range or resolved_scale.level_range(ctx.level)
        if bounds is None:
            continue
        lo, hi = bounds
        lt = load_level_tasks(ctx.level_dir)
        n_tasks = max(1, len(lt.tasks))
        for t_idx, src in enumerate(lt.tasks):
            pos = lo + ((t_idx + 0.5) / n_tasks) * (hi - lo)
            for lesson in src.document.lessons:
                if lesson.type == "core":
                    for decl in lesson.concepts:
                        ref = (
                            decl
                            if isinstance(decl, str)
                            else (
                                getattr(decl, "ref", None)
                                or getattr(decl, "concept", None)
                                or getattr(decl, "id", None)
                            )
                        )
                        if ref:
                            if ref not in pos_by_ref:
                                pos_by_ref[ref] = pos
                            try:
                                resolved_ref = ctx.concept_resolver.resolve(ref)
                            except (TypeError, ValueError):
                                resolved_ref = None
                            if resolved_ref and resolved_ref not in pos_by_ref:
                                pos_by_ref[resolved_ref] = pos
    return pos_by_ref


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _is_target_language(
    text: str,
    base_lang: str,
    zipf_fn: Callable[[str, str], float] | None,
) -> bool:
    """Fast per-sentence foreign-language guard (rejects English turns in non-English interviews)."""
    if zipf_fn is None or base_lang == "en":
        return True
    if base_lang in {"ja", "zh"} and _CJK_RE.search(text):
        return True
    words = [w.casefold() for w in _WORD_RE.findall(text) if len(w) >= 2]
    if len(words) < 3:
        return True
    z_tgt = sum(zipf_fn(w, base_lang) for w in words) / len(words)
    z_en = sum(zipf_fn(w, "en") for w in words) / len(words)
    return not (z_en - z_tgt > 0.75 and z_en > 4.2)


def split_text_into_sentences(text: str) -> list[str]:
    """Split clean prose into sentences."""
    clean = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()
    if not clean:
        return []
    if _CJK_RE.search(clean):
        sents = [s.strip() for s in re.split(r"(?<=[。！？!?])\s*", clean) if len(s.strip()) >= 2]
        return sents or [clean]
    sents = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", clean) if len(s.strip()) >= 4]
    return sents or [clean]


def reassemble_transcript_cues(
    cues: Sequence[TranscriptCue],
    language: str,
    *,
    use_wordfreq: bool = True,
    max_words: int | None = None,
) -> tuple[list[tuple[float, float, str]], float, float]:
    """Reassemble timed ASR/subtitle cues into clean sentences with ``(start_sec, end_sec, text)``.

    Handles embedded newlines, non-speech tags (``[Musik]``), immediate stutter
    repetitions (``de de``), unpunctuated subtitle breaks (using pause gaps and
    capitalization), long unpunctuated ASR runs, and foreign-language turns.

    Returns ``(sentences, unpunctuated_asr_ratio, foreign_language_ratio)``.
    """
    base_lang = _base_lang(language)
    zipf_fn = _get_zipf_fn(use_wordfreq)

    cleaned: list[tuple[float, float, str]] = []
    for cue in cues:
        txt = re.sub(r"\s+", " ", (cue.text or "").replace("\n", " ")).strip()
        txt = _NON_SPEECH_TAG_RE.sub("", txt).strip()
        if not txt:
            continue
        txt = _STUTTER_RE.sub(r"\1", txt)
        txt = _STUTTER_RE.sub(r"\1", txt)
        cleaned.append((cue.start, cue.duration, txt))

    pieces: list[str] = []
    offsets: list[tuple[int, float, float]] = []  # (char_start, cue_start, cue_end)
    cur_len = 0
    total_words = 0
    is_cjk = base_lang in {"ja", "zh"}
    for i, (st, dur, txt) in enumerate(cleaned):
        if i + 1 < len(cleaned) and not re.search(r"[.!?؟…,،;؛:。！？、]$", txt):
            next_st, _next_dur, next_txt = cleaned[i + 1]
            gap = next_st - (st + dur)
            next_cap = bool(next_txt and next_txt[0].isupper())
            if gap >= 0.45 or (not is_cjk and base_lang != "de" and next_cap and len(txt.split()) >= 5):
                txt = txt + ("。" if is_cjk else ".")
        offsets.append((cur_len, st, st + dur))
        pieces.append(txt)
        cur_len += len(txt) + (0 if is_cjk else 1)
        total_words += len(txt) if is_cjk else len(txt.split())
        if max_words is not None and total_words >= max_words:
            break

    full = ("" if is_cjk else " ").join(pieces)
    if not full:
        return [], 0.0, 0.0

    def _ts_at(char_pos: int) -> tuple[float, float]:
        lo, hi = 0, len(offsets) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if offsets[mid][0] <= char_pos:
                lo = mid
            else:
                hi = mid - 1
        return offsets[lo][1], offsets[lo][2]

    raw_spans: list[tuple[int, int, str]] = []
    start = 0
    pattern = r"[。！？!?]+(?:\s*)" if is_cjk else r"[.!?؟]+(?:\s+|$)"
    for m in re.finditer(pattern, full):
        seg = full[start : m.end()].strip()
        if seg:
            raw_spans.append((start, max(start, m.end() - 1), seg))
        start = m.end()
    if start < len(full):
        tail = full[start:].strip()
        if tail:
            raw_spans.append((start, len(full) - 1, tail))

    sents: list[tuple[float, float, str]] = []
    unpunct_words = 0
    all_words = 0
    foreign_sents = 0
    cand_sents = 0
    for char_s, char_e, seg in raw_spans:
        s_ts, _ = _ts_at(char_s)
        _, e_ts = _ts_at(char_e)
        chunks: list[tuple[float, float, str]] = []
        if is_cjk:
            all_words += len(seg)
            if len(seg) > 80:
                unpunct_words += len(seg)
                for i in range(0, len(seg), 40):
                    chunk = seg[i : i + 40].strip()
                    if len(chunk) >= 2:
                        chunks.append((s_ts, max(s_ts, e_ts), chunk))
            elif len(seg) >= 2:
                chunks.append((s_ts, max(s_ts, e_ts), seg))
        else:
            words = seg.split()
            all_words += len(words)
            if len(words) > 38:
                unpunct_words += len(words)
                for i in range(0, len(words), 20):
                    chunk = " ".join(words[i : i + 20])
                    if len(chunk) >= 8:
                        chunks.append((s_ts, max(s_ts, e_ts), chunk))
            elif len(words) >= 3 or (base_lang == "ar" and _WORD_RE.search(seg)):
                chunks.append((s_ts, max(s_ts, e_ts), seg))
        for st_sec, en_sec, ch in chunks:
            cand_sents += 1
            if _is_target_language(ch, base_lang, zipf_fn):
                sents.append((st_sec, en_sec, ch))
            else:
                foreign_sents += 1

    return sents, (unpunct_words / max(1, all_words)), (foreign_sents / max(1, cand_sents))


def _estimate_syllables(text: str, base_lang: str) -> int:
    clean = _NON_SPEECH_TAG_RE.sub("", text).strip()
    if not clean:
        return 0
    if base_lang == "ar":
        # Unwritten short vowels make syllable counts unreliable. Use the word-rate path.
        return 0
    if base_lang in {"ja", "zh"}:
        return len(_CJK_RE.findall(clean))
    total = 0
    for raw_word in clean.split():
        word = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿäöüßÄÖÜ]", "", raw_word)
        if not word:
            continue
        syl = len(_VOWEL_GROUP_RE.findall(word))
        if base_lang in {"en", "fr"} and len(word) > 3 and word.lower().endswith("e") and syl > 1:
            syl -= 1
        total += max(1, syl)
    return total


def _merge_same_start_cues(cues: Sequence[TranscriptCue]) -> list[tuple[float, float, str]]:
    """Merge word-level cues sharing identical start timestamps (within 50ms)."""
    ordered = sorted(
        (
            (c.start, max(0.0, c.duration), _NON_SPEECH_TAG_RE.sub("", c.text or "").strip())
            for c in cues
        ),
        key=lambda item: item[0],
    )
    merged: list[tuple[float, float, str]] = []
    for start, dur, clean in ordered:
        if not clean:
            continue
        if merged and abs(start - merged[-1][0]) <= 0.05:
            prev_st, prev_dur, prev_txt = merged[-1]
            merged[-1] = (prev_st, max(prev_dur, dur), f"{prev_txt} {clean}".strip())
        else:
            merged.append((start, dur, clean))
    return merged


def compute_listening_difficulty(
    cues: Sequence[TranscriptCue],
    *,
    language: str = "en",
    unpunctuated_asr_ratio: float = 0.0,
    foreign_language_ratio: float = 0.0,
) -> ListeningDifficulty:
    """Compute spoken-register listening load from cue timings, independent of text level.

    Handles common YouTube/ASR caption artifacts (word-level duplicate starts,
    hardcoded dummy durations, overlapping cues, lingering subtitle silence) and
    computes burst-median articulation rate in both WPM and syllables/sec.
    """
    from collections import Counter

    base_lang = _base_lang(language)
    is_cjk = base_lang in {"ja", "zh"}
    merged = _merge_same_start_cues(cues)
    if not merged:
        return ListeningDifficulty(
            unpunctuated_asr_ratio=round(unpunctuated_asr_ratio, 4),
            foreign_language_ratio=round(foreign_language_ratio, 4),
        )

    # Detect dummy constant durations (e.g. >=75% of cues hardcoded to 2.00s).
    rounded_durs = [round(dur, 2) for _, dur, _ in merged if dur > 0]
    most_common_frac = (Counter(rounded_durs).most_common(1)[0][1] / len(rounded_durs)) if rounded_durs else 0.0
    is_dummy_duration = len(rounded_durs) >= 5 and most_common_frac >= 0.75

    segments: list[tuple[float, float, int, int]] = []  # (start, end, words, syls)
    clamped_dur_sum = 0.0
    total_words = 0
    for i, (start, raw_dur, text) in enumerate(merged):
        words = len(text.split())
        syls = _estimate_syllables(text, base_lang)
        if words == 0 and syls == 0:
            continue
        total_words += words
        next_delta = (merged[i + 1][0] - start) if i + 1 < len(merged) else raw_dur
        if is_dummy_duration:
            dur = min(max(0.0, next_delta), max(2.0, words * 0.75))
        else:
            dur = raw_dur
            if i + 1 < len(merged) and next_delta > 0 and dur > next_delta:
                dur = next_delta
            # Cap extreme subtitle linger (e.g. 2 words lingering 8s).
            dur = min(dur, max(1.5, (syls * 0.75) if is_cjk else (words * 1.5)))
        if dur <= 0:
            continue
        clamped_dur_sum += dur
        segments.append((start, start + dur, words, syls))

    if not segments:
        return ListeningDifficulty(
            unpunctuated_asr_ratio=round(unpunctuated_asr_ratio, 4),
            foreign_language_ratio=round(foreign_language_ratio, 4),
        )

    span_start = min(s for s, _, _, _ in segments)
    span_end = max(e for _, e, _, _ in segments)
    span_sec = max(0.0, span_end - span_start)
    wpm = (total_words / (span_sec / 60.0)) if (not is_cjk and span_sec >= 5.0) else None
    pause_ratio = max(0.0, min(1.0, 1.0 - (clamped_dur_sum / span_sec))) if span_sec > 0 else 0.0

    # Group consecutive segments separated by < 0.75s into continuous speech bursts (sliced at ~10s).
    bursts: list[tuple[float, int, int]] = []  # (dur_sec, words, syls)
    cur_dur = 0.0
    cur_words = 0
    cur_syls = 0
    prev_end: float | None = None

    def _flush() -> None:
        nonlocal cur_dur, cur_words, cur_syls
        if cur_dur >= 1.5 and (cur_words >= 4 or cur_syls >= 8):
            bursts.append((cur_dur, cur_words, cur_syls))
        cur_dur = 0.0
        cur_words = 0
        cur_syls = 0

    for st, en, w, sy in segments:
        gap = (st - prev_end) if prev_end is not None else 0.0
        if prev_end is not None and (gap >= 0.75 or cur_dur >= 10.0):
            _flush()
        cur_dur += max(0.0, en - st)
        cur_words += w
        cur_syls += sy
        prev_end = en
    _flush()

    if not bursts:
        return ListeningDifficulty(
            wpm=round(wpm, 1) if wpm is not None else None,
            pause_ratio=round(pause_ratio, 4),
            timing_reliable=False,
            unpunctuated_asr_ratio=round(unpunctuated_asr_ratio, 4),
            foreign_language_ratio=round(foreign_language_ratio, 4),
        )

    burst_wpms = [w / (d / 60.0) for d, w, _ in bursts]
    burst_sps = [sy / d for d, _, sy in bursts]
    p50_wpm = _percentile(burst_wpms, 50)
    p85_wpm = _percentile(burst_wpms, 85)
    p50_sps = _percentile(burst_sps, 50)

    # Guard against physically implausible caption timing artifacts (>8.5 syl/s or >320 WPM)
    # or full transcripts yielding <3 valid speech bursts.
    timing_reliable = (
        p50_sps <= 8.5
        and (is_cjk or p50_wpm <= 320.0)
        and (len(merged) < 8 or len(bursts) >= 3)
    )

    rate_band: Literal["slow", "moderate", "fast", "very_fast"] | None = None
    listening_score: float | None = None
    if timing_reliable:
        total_burst_words = sum(w for _, w, _ in bursts)
        total_burst_syls = sum(sy for _, _, sy in bursts)
        avg_syl_per_word = (total_burst_syls / total_burst_words) if total_burst_words > 0 else 0.0
        use_syllable_bands = is_cjk or avg_syl_per_word >= 1.15

        if use_syllable_bands:
            if p50_sps < 3.6:
                rate_band = "slow"
            elif p50_sps < 4.8:
                rate_band = "moderate"
            elif p50_sps < 6.0:
                rate_band = "fast"
            else:
                rate_band = "very_fast"
            # Map 2.5 syl/s -> 10, 4.2 syl/s -> 35, 6.0 syl/s -> 60+
            raw_score = 10.0 + ((p50_sps - 2.5) / 3.5) * 50.0 + 7.0 * unpunctuated_asr_ratio
        else:
            if p50_wpm < 115.0:
                rate_band = "slow"
            elif p50_wpm < 150.0:
                rate_band = "moderate"
            elif p50_wpm < 185.0:
                rate_band = "fast"
            else:
                rate_band = "very_fast"
            raw_score = 10.0 + ((p50_wpm - 80.0) / 120.0) * 50.0 + 7.0 * unpunctuated_asr_ratio
        listening_score = round(max(10.0, min(70.0, raw_score)), 1)

    return ListeningDifficulty(
        wpm=round(wpm, 1) if wpm is not None else None,
        active_wpm=round(p50_wpm, 1) if not is_cjk else None,
        burst_p85_wpm=round(p85_wpm, 1) if not is_cjk else None,
        syllables_per_sec=round(p50_sps, 2) if p50_sps else None,
        pause_ratio=round(pause_ratio, 4),
        timing_reliable=timing_reliable,
        speech_rate_band=rate_band,
        listening_score=listening_score,
        unpunctuated_asr_ratio=round(unpunctuated_asr_ratio, 4),
        foreign_language_ratio=round(foreign_language_ratio, 4),
    )


def _fallback_pos_for_level(level: str | None, scale: ProficiencyScale) -> float | None:
    if not level:
        return None
    mid = scale.level_midpoint(level)
    if mid is not None:
        return mid
    return DEFAULT_SCALES["cefr"].level_midpoint(level)


def _extract_sentence_stats(
    analyses: Sequence[LinguisticAnalysis],
    *,
    inventory: TargetCourseInventory,
    graph: ProviderGraph,
    position_map: dict[str, float],
    base_lang: str,
    zipf_fn: Callable[[str, str], float] | None,
    scale: ProficiencyScale,
    top_level: str | None = None,
    legacy_coverage: bool = True,
) -> list[dict]:
    fillers = _SPOKEN_FILLERS.get(base_lang, frozenset())
    analysis_level = top_level or (scale.bands[-1].level.casefold() if scale.bands else "b1")
    stats: list[dict] = []
    for analysis in analyses:
        rep = analyze_passage(
            inventory,
            analysis,
            level=analysis_level,
            graph=graph,
            legacy_coverage=legacy_coverage,
        )
        tot_tok = rep.content_token_count
        matched_tok = rep.matched_token_count
        non_propn_tok = non_propn_unm = oov_mid = oov_low = 0
        content_zipfs: list[float] = []
        skill_positions: list[float] = []
        lex_positions: list[float] = []
        unx = len(rep.unexplained_core_edges)
        subord = char_len = 0
        n_verbs = n_non_present_verbs = n_irrealis_verbs = 0
        word_tokens: list[str] = []
        pt_tenses: set[tuple[str, str]] = set()
        pt_complex_forms = 0
        pt_verb_lemmas: set[str] = set()
        pt_linked_lemmas: set[str] = set()

        skill_refs = [
            match.concept_ref
            for match in _deduplicate_skills_by_level(
                rep.matched_skills,
                graph,
                preserve_morphology_matches=base_lang == "es" and not legacy_coverage,
            )
        ]
        skill_refs.extend(
            chunk.concept_ref
            for chunk in rep.matched_chunks
            if graph.concepts[chunk.concept_ref].kind == "skill"
        )
        for ref in skill_refs:
            p = position_map.get(ref)
            if p is None:
                p = _fallback_pos_for_level(graph.definition_levels.get(ref), scale)
            if p is not None:
                skill_positions.append(p)
        for ref in rep.matched_lexical_refs:
            p = position_map.get(ref)
            if p is None:
                p = _fallback_pos_for_level(graph.definition_levels.get(ref), scale)
            if p is not None:
                lex_positions.append(p)

        # Score-bucketed counts (derived from level midpoints on 0–100).
        lex_0_20 = lex_20_40 = lex_40_60 = 0
        for lvl, count in rep.lexical_by_level.items():
            mid = _fallback_pos_for_level(lvl, scale)
            if mid is None:
                continue
            if mid < 20.0:
                lex_0_20 += count
            elif mid < 40.0:
                lex_20_40 += count
            elif mid < 60.0:
                lex_40_60 += count

        sk_0_20 = sk_20_40 = sk_40_60 = 0
        for lvl, count in rep.skills_by_level.items():
            mid = _fallback_pos_for_level(lvl, scale)
            if mid is None:
                continue
            if mid < 20.0:
                sk_0_20 += count
            elif mid < 40.0:
                sk_20_40 += count
            elif mid < 60.0:
                sk_40_60 += count

        # Precompute Zipf overrides for adjacent apostrophe-joined spans (e.g. aujourd + 'hui -> aujourd'hui)
        # without mutating Stanza's UD token indices.
        joined_zipf_by_start: dict[int, float] = {}
        joined_zipf_content_leader: dict[int, float] = {}
        if zipf_fn is not None:
            for span_tokens, norm_joined in _adjacent_apostrophe_spans(analysis):
                span_content = [
                    t for t in span_tokens
                    if not (t.pos in {"PUNCT", "SYM"} and not any(c.isalnum() for c in t.text))
                ]
                if not span_content or any(t.start in joined_zipf_by_start for t in span_content):
                    continue
                z_joined = zipf_fn(norm_joined, base_lang)
                if z_joined <= 0.0:
                    continue
                indiv_zipfs = [
                    max(
                        zipf_fn(_normalize_apostrophes(t.lemma or t.text).casefold(), base_lang),
                        zipf_fn(_normalize_apostrophes(t.text).casefold(), base_lang),
                    )
                    for t in span_content
                ]
                if z_joined > min(indiv_zipfs):
                    for t in span_content:
                        joined_zipf_by_start[t.start] = z_joined
                    if any(
                        t.pos in {"NOUN", "VERB", "ADJ", "ADV"} and any(c.isalpha() for c in t.text)
                        for t in span_content
                    ):
                        leader = next(
                            (
                                t for t in span_content
                                if t.pos != "PROPN"
                                and t.pos != "INTJ"
                                and t.dependency not in {"discourse", "reparandum"}
                                and _normalize_apostrophes(t.text).casefold() not in fillers
                            ),
                            None,
                        )
                        if leader is not None:
                            joined_zipf_content_leader[leader.start] = z_joined

        unm_starts = {u.start for u in rep.unmatched_tokens}
        for tok in analysis.tokens:
            if tok.pos in {"PUNCT", "SYM"} and not any(c.isalnum() for c in tok.text):
                continue
            char_len += len(tok.text)
            low_txt = _normalize_apostrophes(tok.text).casefold()
            is_filler = (
                tok.pos == "INTJ"
                or tok.dependency in {"discourse", "reparandum"}
                or low_txt in fillers
            )
            if tok.pos != "PROPN" and not is_filler:
                non_propn_tok += 1
                z: float | None = None
                if zipf_fn is not None:
                    if tok.start in joined_zipf_by_start:
                        z = joined_zipf_by_start[tok.start]
                        if tok.start in joined_zipf_content_leader:
                            content_zipfs.append(joined_zipf_content_leader[tok.start])
                    else:
                        probe = _normalize_apostrophes(tok.lemma or tok.text).casefold()
                        z = max(zipf_fn(probe, base_lang), zipf_fn(low_txt, base_lang))
                        if tok.pos in {"NOUN", "VERB", "ADJ", "ADV"} and any(c.isalpha() for c in tok.text):
                            content_zipfs.append(z)
                if tok.start in unm_starts:
                    non_propn_unm += 1
                    if z is not None:
                        if 4.0 <= z < 5.0:
                            oov_mid += 1
                        elif z < 4.0:
                            oov_low += 1
            if tok.dependency in {"advcl", "ccomp", "xcomp", "acl", "acl:relcl"}:
                subord += 1
            if any(c.isalpha() for c in tok.text):
                word_tokens.append(low_txt)
                if (
                    base_lang == "pt"
                    and tok.dependency in {"advcl", "ccomp", "xcomp", "acl", "acl:relcl", "csubj", "parataxis", "conj"}
                    and tok.pos not in {"PROPN", "INTJ", "NUM", "X"}
                ):
                    pt_linked_lemmas.add((tok.lemma or tok.text).casefold())
            if tok.pos in {"VERB", "AUX"}:
                n_verbs += 1
                morph = _parse_morphology(tok.morphology)
                if morph.get("Tense") in {"Past", "Fut", "Imp", "Pqp"} or morph.get("VerbForm") == "Part":
                    n_non_present_verbs += 1
                if morph.get("Mood") in {"Sub", "Cnd"}:
                    n_irrealis_verbs += 1
                if base_lang == "pt":
                    if tok.pos == "VERB" and any(c.isalpha() for c in tok.text):
                        pt_verb_lemmas.add((tok.lemma or tok.text).casefold())
                    if morph.get("Tense"):
                        pt_tenses.add((morph.get("Mood", ""), morph["Tense"]))
                    if (
                        morph.get("Mood") in {"Sub", "Cnd"}
                        or morph.get("Tense") in {"Fut", "Pqp", "Imp"}
                        or morph.get("VerbForm") in {"Part", "Ger"}
                    ):
                        pt_complex_forms += 1

        stats.append({
            "tot_tok": tot_tok,
            "matched_tok": matched_tok,
            "non_propn_tok": non_propn_tok,
            "non_propn_unm": non_propn_unm,
            "oov_mid": oov_mid,
            "oov_low": oov_low,
            "content_zipfs": content_zipfs,
            "lex_0_20": lex_0_20,
            "lex_20_40": lex_20_40,
            "lex_40_60": lex_40_60,
            "sk_0_20": sk_0_20,
            "sk_20_40": sk_20_40,
            "sk_40_60": sk_40_60,
            "unx": unx,
            "subord": subord,
            "char_len": char_len,
            "skill_pos": skill_positions,
            "lex_pos": lex_positions,
            "n_verbs": n_verbs,
            "n_non_present_verbs": n_non_present_verbs,
            "n_irrealis_verbs": n_irrealis_verbs,
            "word_tokens": word_tokens,
        })
        if base_lang == "pt":
            stats[-1].update(
                pt_tenses=sorted(pt_tenses),
                pt_complex_forms=pt_complex_forms,
                pt_verb_lemmas=sorted(pt_verb_lemmas),
                pt_linked_lemmas=sorted(pt_linked_lemmas),
            )
    return stats


def _parse_morphology(morph: object) -> dict[str, str]:
    if not morph:
        return {}
    if isinstance(morph, dict):
        return {str(k): str(v) for k, v in morph.items()}
    out: dict[str, str] = {}
    for part in str(morph).split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def _mattr(tokens: Sequence[str], window: int = 50) -> float:
    """Moving-Average Type-Token Ratio over a fixed sliding window (length-invariant)."""
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    counts: dict[str, int] = {}
    uniq = 0
    for tok in tokens[:window]:
        if counts.get(tok, 0) == 0:
            uniq += 1
        counts[tok] = counts.get(tok, 0) + 1
    total = uniq / window
    for i in range(window, n):
        out_tok = tokens[i - window]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            uniq -= 1
        in_tok = tokens[i]
        if counts.get(in_tok, 0) == 0:
            uniq += 1
        counts[in_tok] = counts.get(in_tok, 0) + 1
        total += uniq / window
    return total / (n - window + 1)


def _portuguese_window_features(
    stats: Sequence[dict], features: dict[str, float], words: Sequence[str], n_verbs: int,
) -> dict[str, float]:
    """Reading features independent of course contents, including for short windows.

    A single uncommon word or past participle should have much less influence
    in a two-line notice than repeated evidence in a longer passage. Smooth
    means towards a short, common-word text and regularize sparse verb counts.
    The regularizers and diversity exponents were selected on development data.
    """
    n = len(words)
    tenses = {tuple(pair) for sent in stats for pair in sent["pt_tenses"]}
    lemmas = {lemma for sent in stats for lemma in sent["pt_verb_lemmas"]}
    linked = {lemma for sent in stats for lemma in sent["pt_linked_lemmas"]}
    complex_forms = sum(sent["pt_complex_forms"] for sent in stats)
    # Below a full MATTR window, a short list of different words can easily
    # have a raw ratio of 1.0. Use the A1 training mean for the missing part.
    weight = min(1.0, n / 50)
    verb_weight = n_verbs / (n_verbs + 3)
    return {
        "pt_mean_length": (features["avg_word_len"] * n + 18 * 4.0) / (n + 18),
        "pt_non_present": features["non_present_verb_ratio"] * verb_weight,
        "pt_irrealis": features["irrealis_mood_ratio"] * verb_weight,
        "pt_mattr": features["mattr_50"] * weight + 0.78 * (1 - weight),
        "pt_complex_per_sentence": min(2.0, complex_forms / max(1, len(stats))),
        "pt_tense_range": len(tenses) / max(30, n) ** 0.25,
        "pt_word_range": len(set(words)) / max(1, n) ** 0.65,
        "pt_verb_range": len(lemmas) / max(1, n) ** 0.75,
        # Repetitions of the same coordinated or embedded head count once
        # per window. Regularize short turns more heavily than whole texts.
        "pt_linked_range": len(linked) / (n + 10) ** 0.65,
        # A long conversation with many very short turns behaves more like
        # a short excerpt than a single stretch of continuous prose.
        "pt_effective_span": min(float(n), 12.0 * features["tok_per_sent"]),
        "pt_sentence_count": float(len(stats)),
        # The full-reading classifier can use document length as evidence.
        # Beyond a page, another sentence should add no further length credit.
        "pt_document_sentences": float(min(30, len(stats))),
        "pt_mean_zipf": (features["mean_content_zipf"] * n + 40 * 5.15) / (n + 40),
    }


def _aggregate_window_features(win_stats: Sequence[dict]) -> dict[str, float]:
    n_sents = max(1, len(win_stats))
    tot_tok = max(1, sum(s["tot_tok"] for s in win_stats))
    np_tok = max(1, sum(s["non_propn_tok"] for s in win_stats))
    cz = [z for s in win_stats for z in s["content_zipfs"]] or [5.0]
    sp = [p for s in win_stats for p in s["skill_pos"]] or [0.0]
    lp = [p for s in win_stats for p in s["lex_pos"]] or [0.0]
    n_verbs = sum(s.get("n_verbs", 0) for s in win_stats)
    word_tokens = [w for s in win_stats for w in s.get("word_tokens", ())]

    sk_0_10 = sum(1 for p in sp if p < 10.0)
    sk_10_20 = sum(1 for p in sp if 10.0 <= p < 20.0)
    sk_20_30 = sum(1 for p in sp if 20.0 <= p < 30.0)
    sk_30_40 = sum(1 for p in sp if 30.0 <= p < 40.0)

    features = {
        "lex_cov": sum(s["matched_tok"] for s in win_stats) / tot_tok,
        "oov_non_propn": sum(s["non_propn_unm"] for s in win_stats) / np_tok,
        "oov_mid_freq_pct": sum(s["oov_mid"] for s in win_stats) / np_tok,
        "oov_low_freq_pct": sum(s["oov_low"] for s in win_stats) / np_tok,
        "p10_content_zipf": _percentile(cz, 10),
        "mean_content_zipf": sum(cz) / len(cz),
        "lex_0_20_pct": sum(s["lex_0_20"] for s in win_stats) / tot_tok,
        "lex_20_40_pct": sum(s["lex_20_40"] for s in win_stats) / tot_tok,
        "lex_40_60_pct": sum(s["lex_40_60"] for s in win_stats) / tot_tok,
        "sk_0_20_s": sum(s["sk_0_20"] for s in win_stats) / n_sents,
        "sk_20_40_s": sum(s["sk_20_40"] for s in win_stats) / n_sents,
        "sk_40_60_s": sum(s["sk_40_60"] for s in win_stats) / n_sents,
        "sk_20_40_100": 100.0 * sum(s["sk_20_40"] for s in win_stats) / tot_tok,
        "sk_40_60_100": 100.0 * sum(s["sk_40_60"] for s in win_stats) / tot_tok,
        "unx_s": sum(s["unx"] for s in win_stats) / n_sents,
        "unx_100": 100.0 * sum(s["unx"] for s in win_stats) / tot_tok,
        "zero_edge_pct": sum(1 for s in win_stats if s["unx"] == 0) / n_sents,
        "tok_per_sent": tot_tok / n_sents,
        "subord_per_sent": sum(s["subord"] for s in win_stats) / n_sents,
        "avg_word_len": sum(s["char_len"] for s in win_stats) / tot_tok,
        "non_present_verb_ratio": (
            sum(s.get("n_non_present_verbs", 0) for s in win_stats) / n_verbs if n_verbs else 0.0
        ),
        "irrealis_mood_ratio": (
            sum(s.get("n_irrealis_verbs", 0) for s in win_stats) / n_verbs if n_verbs else 0.0
        ),
        "mattr_50": _mattr(word_tokens, window=50),
        "skill_pos_mean": sum(sp) / len(sp),
        "skill_pos_p75": _percentile(sp, 75),
        "skill_pos_p90": _percentile(sp, 90),
        "skill_pos_p95": _percentile(sp, 95),
        "skill_pos_max": max(sp),
        "lex_pos_mean": sum(lp) / len(lp),
        "lex_pos_p75": _percentile(lp, 75),
        "lex_pos_p90": _percentile(lp, 90),
        "sk_0_10_100": 100.0 * sk_0_10 / tot_tok,
        "sk_10_20_100": 100.0 * sk_10_20 / tot_tok,
        "sk_20_30_100": 100.0 * sk_20_30 / tot_tok,
        "sk_30_40_100": 100.0 * sk_30_40 / tot_tok,
    }
    if win_stats and "pt_tenses" in win_stats[0]:
        features.update(_portuguese_window_features(win_stats, features, word_tokens, n_verbs))
    return features


def _score_features(
    base_lang: str,
    features: dict[str, float],
    *,
    variant: Literal["zipf", "core"],
    weights_bundle: dict,
    scale: ProficiencyScale,
) -> tuple[float, str, dict[str, float], tuple[str, ...]]:
    per_lang = weights_bundle["per_lang"]
    lang_entry = per_lang[base_lang]
    n_classes = int(lang_entry["n_classes"])
    raw_bands = lang_entry.get("bands") or weights_bundle["bands"][:n_classes]
    bands = tuple(raw_bands[:n_classes])
    feature_key = "features_zipf" if variant == "zipf" else "features_core"
    default_names = lang_entry.get(feature_key) or weights_bundle[feature_key]

    def probabilities(layer: dict) -> list[float]:
        model = layer[variant]
        fnames = layer.get(feature_key, default_names)
        means: list[float] = model["mean"]
        stds: list[float] = model["std"]
        weights: list[list[float]] = model["W"]
        bias: list[float] = model["b"]
        z = [(features.get(name, 0.0) - means[i]) / stds[i] for i, name in enumerate(fnames)]
        logits = [bias[c] + sum(v * weights[i][c] for i, v in enumerate(z)) for c in range(n_classes)]
        maximum = max(logits)
        exps = [math.exp(v - maximum) for v in logits]
        total = sum(exps)
        return [v / total for v in exps]

    probs = probabilities(lang_entry)
    # Short excerpts have different feature distributions from complete texts.
    # Blend predictions continuously so another word cannot flip model selection.
    for calibration in ("short_text", "brief_text", "sentence", "short_turns"):
        short = lang_entry.get(calibration)
        if not short or (length := features.get(short["length_feature"])) is None:
            continue
        lower, upper = short["blend_range"]
        weight = min(1.0, max(0.0, (upper - length) / (upper - lower)))
        # Several terse turns give stronger evidence for conversational
        # calibration than a single short sentence, even at the same mean length.
        if "context_feature" in short:
            start, full = short["context_range"]
            context = features.get(short["context_feature"], start)
            weight *= min(1.0, max(0.0, (context - start) / (full - start)))
        weight *= short.get("max_weight", 1.0)
        if weight > 0:
            excerpt = probabilities(short)
            probs = [(1 - weight) * p + weight * q for p, q in zip(probs, excerpt, strict=True)]

    midpoints = lang_entry.get("class_midpoints") or weights_bundle.get("class_midpoints")
    if not midpoints or len(midpoints) < n_classes:
        midpoints = list(_DEFAULT_CEFR_MIDPOINTS[:n_classes])
    score = round(sum(probs[c] * float(midpoints[c]) for c in range(n_classes)), 1)
    level_scale = get_framework_scale(scale.framework_id) or scale
    level = level_scale.score_to_level(score)
    if bands and bands[-1].endswith("+"):
        top_band = bands[-1]
        top_range = level_scale.level_range(top_band) or level_scale.level_range(top_band.rstrip("+"))
        if top_range is not None and score >= top_range[0]:
            level = top_band
    prob_map = {bands[c]: round(probs[c], 4) for c in range(n_classes)}
    return score, level, prob_map, bands


def profile_analyses_difficulty(
    analyses: Sequence[LinguisticAnalysis],
    *,
    inventory: TargetCourseInventory,
    graph: ProviderGraph,
    position_map: dict[str, float],
    language: str,
    scale: ProficiencyScale | None = None,
    top_level: str | None = None,
    timestamps: Sequence[tuple[float, float]] | None = None,
    cues: Sequence[TranscriptCue] | None = None,
    unpunctuated_asr_ratio: float = 0.0,
    foreign_language_ratio: float = 0.0,
    window_size: int = 10,
    stride: int = 5,
    use_wordfreq: bool = True,
) -> DifficultyProfile:
    """Compute a sliding-window 0–100 difficulty profile over pre-analyzed sentences."""
    base_lang = _base_lang(language)
    resolved_scale = scale or get_framework_scale("cefr")
    assert resolved_scale is not None
    zipf_fn = _get_zipf_fn(use_wordfreq)
    variant: Literal["zipf", "core"] = "zipf" if zipf_fn is not None else "core"
    weights_bundle = load_level_weights()
    weights = weights_bundle["per_lang"].get(base_lang)
    supported = weights is not None
    listening = None
    if cues is not None:
        listening = compute_listening_difficulty(
            cues,
            language=base_lang,
            unpunctuated_asr_ratio=unpunctuated_asr_ratio,
            foreign_language_ratio=foreign_language_ratio,
        )
        if not supported or base_lang == "pt":
            # Keep observed rates. These heuristic difficulty categories lack validation for this language.
            listening = listening.model_copy(update={"speech_rate_band": None, "listening_score": None})

    s_stats = _extract_sentence_stats(
        analyses,
        inventory=inventory,
        graph=graph,
        position_map=position_map,
        base_lang=base_lang,
        zipf_fn=zipf_fn,
        scale=resolved_scale,
        top_level=top_level,
        legacy_coverage=weights is not None and weights.get("feature_coverage") != "explicit_anchors",
    )
    n_sents = len(s_stats)
    total_tokens = sum(s["tot_tok"] for s in s_stats)

    if n_sents == 0:
        first_band = resolved_scale.bands[0]
        first_score = first_band.midpoint
        raw_bands = (weights.get("bands") if weights else None) or weights_bundle["bands"]
        empty_bands = tuple(raw_bands) if supported else ()
        return DifficultyProfile(
            language=language,
            framework_id=resolved_scale.framework_id,
            model_variant=variant,
            bands=empty_bands,
            overall_score=first_score if supported else None,
            overall_level=first_band.level if supported else None,
            band_probabilities={empty_bands[0]: 1.0} if (supported and empty_bands) else {},
            baseline_score=first_score if supported else None,
            easy_p10_score=first_score if supported else None,
            peak_p90_score=first_score if supported else None,
            peak_timestamp_sec=None,
            sentence_count=0,
            token_count=0,
            features={},
            windows=[],
            listening=listening,
            status="scored" if supported else "unsupported",
        )

    eff_win = min(max(1, window_size), n_sents)
    eff_stride = max(1, min(stride, eff_win))
    windows: list[WindowDifficulty] = []
    win_indices = list(range(0, max(1, n_sents - eff_win + 1), eff_stride))
    # Ensure the tail of the text is covered if stride skipped the final sentences
    if win_indices[-1] + eff_win < n_sents:
        win_indices.append(n_sents - eff_win)

    for w_idx, start_i in enumerate(win_indices):
        end_i = min(n_sents, start_i + eff_win)
        w_slice = s_stats[start_i:end_i]
        wf = _aggregate_window_features(w_slice)
        sc, lvl, probs, _bands = (None, None, {}, ())
        if supported:
            sc, lvl, probs, _bands = _score_features(
                base_lang, wf, variant=variant, weights_bundle=weights_bundle, scale=resolved_scale
            )
        w_tok = sum(s["tot_tok"] for s in w_slice)
        start_sec = timestamps[start_i][0] if timestamps and start_i < len(timestamps) else None
        end_sec = timestamps[end_i - 1][1] if timestamps and (end_i - 1) < len(timestamps) else None
        w_wpm: float | None = None
        if start_sec is not None and end_sec is not None and (end_sec - start_sec) >= 5.0:
            w_wpm = round(w_tok / ((end_sec - start_sec) / 60.0), 1)
        windows.append(
            WindowDifficulty(
                index=w_idx,
                start_sec=round(start_sec, 1) if start_sec is not None else None,
                end_sec=round(end_sec, 1) if end_sec is not None else None,
                sentence_count=len(w_slice),
                token_count=w_tok,
                score=sc,
                level=lvl,
                band_probabilities=probs,
                wpm=w_wpm,
                features={k: round(v, 4) for k, v in wf.items()},
            )
        )

    overall_feats = _aggregate_window_features(s_stats)
    ov_sc, ov_lvl, ov_probs, bands = (None, None, {}, ())
    baseline = easy = peak = peak_time = None
    if supported:
        ov_sc, ov_lvl, ov_probs, bands = _score_features(
            base_lang, overall_feats, variant=variant, weights_bundle=weights_bundle, scale=resolved_scale
        )
        scored = [(w.score, w) for w in windows if w.score is not None]
        win_scores = [score for score, _ in scored]
        baseline = round(_percentile(win_scores, 50), 1)
        easy = round(_percentile(win_scores, 10), 1)
        peak = round(_percentile(win_scores, 90), 1)
        peak_time = max(scored, key=lambda item: item[0])[1].start_sec

    return DifficultyProfile(
        language=language,
        framework_id=resolved_scale.framework_id,
        model_variant=variant,
        bands=bands,
        overall_score=ov_sc,
        overall_level=ov_lvl,
        band_probabilities=ov_probs,
        baseline_score=baseline,
        easy_p10_score=easy,
        peak_p90_score=peak,
        peak_timestamp_sec=peak_time,
        sentence_count=n_sents,
        token_count=total_tokens,
        features={k: round(v, 4) for k, v in overall_feats.items()},
        windows=windows,
        listening=listening,
        status="scored" if supported else "unsupported",
    )


def analyze_portuguese_sentences(sentences: list[str], language: str) -> list[LinguisticAnalysis]:
    """Use the UD parser used to fit the Portuguese reading model."""
    return analyze_texts(sentences, language, AnalyzerConfig(provider="spacy", model="pt_core_news_sm"))


def _analyze_for_profile(sentences: list[str], language: str) -> list[LinguisticAnalysis]:
    if _base_lang(language) == "pt":
        return analyze_portuguese_sentences(sentences, language)
    return stanza_analyses(sentences, language=language)


def profile_text_difficulty(
    text: str,
    *,
    course_dir: Path,
    scale: ProficiencyScale | None = None,
    analyze_sentences: Callable[[list[str], str], list[LinguisticAnalysis]] | None = None,
    window_size: int = 10,
    stride: int = 5,
    use_wordfreq: bool = True,
) -> DifficultyProfile:
    """Profile raw written text against a course directory on the 0–100 scale."""
    contexts = resolve_course_contexts(course_dir)
    top_ctx = contexts[-1]
    resolved_scale = scale or scale_for_course(
        top_ctx.framework,
        [(ctx.level, ctx.proficiency_range) for ctx in contexts],
    )
    inv = top_ctx.target_inventory
    graph = ProviderGraph(inv, top_ctx.level)
    position_map = build_curriculum_position_map(contexts, scale=resolved_scale)
    sents = split_text_into_sentences(text)
    runner = analyze_sentences or _analyze_for_profile
    analyses = runner(sents, inv.language) if sents else []
    return profile_analyses_difficulty(
        analyses,
        inventory=inv,
        graph=graph,
        position_map=position_map,
        language=inv.language,
        scale=resolved_scale,
        top_level=top_ctx.level,
        window_size=window_size,
        stride=stride,
        use_wordfreq=use_wordfreq,
    )


def profile_transcript_difficulty(
    cues: Sequence[TranscriptCue],
    *,
    course_dir: Path,
    scale: ProficiencyScale | None = None,
    analyze_sentences: Callable[[list[str], str], list[LinguisticAnalysis]] | None = None,
    window_size: int = 10,
    stride: int = 5,
    use_wordfreq: bool = True,
    max_words: int | None = None,
) -> DifficultyProfile:
    """Profile a timed spoken transcript against a course directory on the 0–100 scale.

    Computes both textual difficulty (sliding-window baseline/peak/curve) and
    a separate ``ListeningDifficulty`` (speech rate WPM, active WPM, ASR quality).
    """
    contexts = resolve_course_contexts(course_dir)
    top_ctx = contexts[-1]
    resolved_scale = scale or scale_for_course(
        top_ctx.framework,
        [(ctx.level, ctx.proficiency_range) for ctx in contexts],
    )
    inv = top_ctx.target_inventory
    graph = ProviderGraph(inv, top_ctx.level)
    position_map = build_curriculum_position_map(contexts, scale=resolved_scale)

    reassembled, unp_ratio, foreign_ratio = reassemble_transcript_cues(
        cues,
        inv.language,
        use_wordfreq=use_wordfreq,
        max_words=max_words,
    )
    sent_texts = [t for _, _, t in reassembled]
    timestamps = [(st, en) for st, en, _ in reassembled]
    runner = analyze_sentences or _analyze_for_profile
    analyses = runner(sent_texts, inv.language) if sent_texts else []
    return profile_analyses_difficulty(
        analyses,
        inventory=inv,
        graph=graph,
        position_map=position_map,
        language=inv.language,
        scale=resolved_scale,
        top_level=top_ctx.level,
        timestamps=timestamps,
        cues=cues,
        unpunctuated_asr_ratio=unp_ratio,
        foreign_language_ratio=foreign_ratio,
        window_size=window_size,
        stride=stride,
        use_wordfreq=use_wordfreq,
    )
