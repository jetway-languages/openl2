"""Structured data extraction for standalone OpenL2 course and library sites."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ...languages import LANGUAGE_NAMES as REGISTERED_LANGUAGES
from ..context import resolve_level_context
from ..course_project import (
    CourseMetadata,
    explicit_levels,
    explicit_tracks,
    load_course_metadata,
)
from ..inventory_models import CourseInventoryAuthoringSource
from ..libraries import (
    default_libraries_root,
    load_library,
    parse_library_spec,
)
from ..repository import LevelRepository
from ..task_files import task_document_payload
from ..vocab_packs import vocab_pack_document_payload, vocab_pack_slug

LANGUAGE_NAMES: dict[str, str] = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "es-mx": "Mexican Spanish",
    "fr": "French",
    "it": "Italian",
    "la": "Classical Latin",
    "nl": "Dutch",
    "nl-nl": "Dutch",
    "zh": "Mandarin Chinese",
    "zh-cn": "Mandarin Chinese",
}

SKILL_TYPE_LABELS: dict[str, str] = {
    "syntax": "Syntax",
    "morphology": "Morphology & Inflection",
    "word_order": "Word Order",
    "construction": "Constructions",
    "clause_linking": "Clause Linking",
    "function_words": "Function Words",
    "pragmatics": "Pragmatics & Discourse",
    "phonology": "Phonology & Script",
    "other": "Other Skills",
}

_MIGRATED_HASH_RE = re.compile(r"^migrated-|-[0-9a-f]{8,10}$")
_HASH_SEGMENT_RE = re.compile(r"-[0-9a-f]{8,10}(?=-|$)")
_ANNOTATION_SPAN_RE = re.compile(r"\[([^\[\]]+)\]\(concept:([^)]+)\)")
_SLOT_CONSTRAINTS_RE = re.compile(r"<([^>,]+)(?:,\s*[^>]+)>")


def strip_slot_constraints(text: str) -> str:
    """Strip internal `, key=val` constraint clauses from display `<slot>` placeholders."""
    return _SLOT_CONSTRAINTS_RE.sub(r"<\1>", text)


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.lower(), REGISTERED_LANGUAGES.get(code.lower(), code))


def is_display_id(cid: str, text: str) -> bool:
    if not cid or cid == text:
        return False
    if _MIGRATED_HASH_RE.search(cid):
        return False
    return len(cid) <= 36


def clean_concept_text(text: str, sense: str = "", skill_name: str = "") -> str:
    text = strip_slot_constraints(text)
    if not _MIGRATED_HASH_RE.search(text):
        return text
    parts = [p for p in _HASH_SEGMENT_RE.split(text.removeprefix("migrated-")) if p.strip("-")]
    if parts:
        tail = parts[-1].strip("-").replace("-", " ")
        if tail:
            return tail
    if sense:
        first = sense.split(".")[0].strip()
        return first[:60] + ("…" if len(first) > 60 else "")
    return skill_name or text


def format_level_label(course_id: str, level_id: str) -> str:
    if course_id == "cefr" or course_id.startswith("cefr-") or level_id.lower() in {"a1", "a2", "b1", "b2", "c1", "c2"}:
        return level_id.upper()
    if course_id == "hsk":
        return f"HSK {level_id}"
    if course_id == "latin":
        return f"Stage {level_id}"
    if level_id == "main":
        return "Overview"
    cleaned = re.sub(r"^\d+-", "", level_id).replace("-", " ").strip()
    return cleaned.title() if cleaned else level_id


def format_pattern(pattern: Any) -> str | None:
    if pattern is None:
        return None
    if isinstance(pattern, str):
        return pattern.strip() or None
    if isinstance(pattern, dict):
        if "any_of" in pattern and pattern["any_of"]:
            first = str(pattern["any_of"][0]).strip()
            extra = len(pattern["any_of"]) - 1
            return f"{first} (+{extra} variants)" if extra > 0 else first
        return json.dumps(pattern, ensure_ascii=False)
    return str(pattern)


def _to_concept_dict(c: Any) -> dict[str, Any]:
    if isinstance(c, str):
        return {"id": c, "text": c}
    if isinstance(c, dict):
        return c
    if hasattr(c, "model_dump"):
        return c.model_dump(exclude_none=True)
    return {"id": str(c), "text": str(c)}


def _concept_keys(c_dict: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for field in ("id", "text"):
        val = c_dict.get(field)
        if isinstance(val, str) and val.strip():
            keys.append(val.strip())
    for alias in c_dict.get("aliases") or []:
        if isinstance(alias, str) and alias.strip():
            keys.append(alias.strip())
    return keys


def concept_anchor_id(cid: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", cid.strip()).strip("-").lower()
    return f"concept-{slug}" if slug else f"concept--{cid.encode().hex()}"


def _library_anchors(source: CourseInventoryAuthoringSource) -> dict[str, str]:
    """Keep working links stable. Encode the full ID when a slug loses its identity."""
    anchors = {}
    for group in source.concept_sets:
        for concept in group.concepts:
            cid = concept if isinstance(concept, str) else concept.id or concept.text
            anchors[cid] = concept_anchor_id(cid)
    counts = Counter(anchors.values())
    # A normal slug never starts with a hyphen. The double hyphen reserves
    # a separate space for IDs such as 花-verb and 还-verb that share a slug.
    return {cid: anchor if counts[anchor] == 1 else f"concept--{cid.encode().hex()}" for cid, anchor in anchors.items()}


def extract_library_data(
    library_dir: Path,
    *,
    github_url: str = "",
    used_by: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load a single language library into a site-ready dict and concept lookup map."""
    lib_dir = Path(library_dir).resolve()
    manifest, source = load_library(lib_dir)
    lang = manifest.language
    anchors = _library_anchors(source)

    skill_groups_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    expressions: list[dict[str, Any]] = []
    lexicon_items: list[dict[str, Any]] = []
    skill_concept_count = 0
    skill_group_count = 0
    lang_index: dict[str, dict[str, Any]] = {}

    for cs in source.concept_sets:
        kind = str(cs.kind or "lexical")
        skill_type = str(cs.skill.type) if cs.skill and cs.skill.type else "other"
        skill_name = (cs.skill.name if cs.skill and cs.skill.name else cs.name) or "Untitled"
        skill_desc = (cs.skill.description if cs.skill and cs.skill.description else "") or ""

        if kind == "skill":
            skill_group_count += 1
            concepts_out: list[dict[str, Any]] = []
            for c in cs.concepts:
                skill_concept_count += 1
                c_dict = _to_concept_dict(c)
                cid = str(c_dict.get("id") or c_dict.get("text") or "")
                sense = str(c_dict.get("sense") or "")
                text = clean_concept_text(str(c_dict.get("display_text") or c_dict.get("text") or cid), sense, skill_name)
                pat = format_pattern(c_dict.get("pattern"))
                anchor = anchors[cid]
                concepts_out.append(
                    {
                        "id": cid,
                        "anchor": anchor,
                        "display_id": cid if is_display_id(cid, text) else None,
                        "text": text,
                        "sense": sense,
                        "pattern": pat,
                    }
                )
                meta_entry = {
                    "id": cid,
                    "anchor": anchor,
                    "text": text,
                    "sense": sense,
                    "kind": "skill",
                    "skill_name": skill_name,
                    "skill_type": skill_type,
                    "skill_description": skill_desc,
                }
                lang_index[cid] = meta_entry
                for key in _concept_keys(c_dict):
                    lang_index.setdefault(key, meta_entry)

            skill_groups_by_type[skill_type].append(
                {
                    "name": skill_name,
                    "description": skill_desc.strip(),
                    "concept_count": len(concepts_out),
                    "concepts": concepts_out,
                }
            )
        elif kind == "communicative_expression":
            for c in cs.concepts:
                c_dict = _to_concept_dict(c)
                cid = str(c_dict.get("id") or c_dict.get("text") or "")
                sense = str(c_dict.get("sense") or "")
                text = clean_concept_text(str(c_dict.get("text") or cid), sense)
                anchor = anchors[cid]
                expressions.append({"id": cid, "anchor": anchor, "text": text, "sense": sense})
                meta_entry = {
                    "id": cid,
                    "anchor": anchor,
                    "text": text,
                    "sense": sense,
                    "kind": "communicative_expression",
                    "skill_name": cs.name or "",
                    "skill_type": "",
                    "skill_description": "",
                }
                lang_index[cid] = meta_entry
                for key in _concept_keys(c_dict):
                    lang_index.setdefault(key, meta_entry)
        else:
            for c in cs.concepts:
                c_dict = _to_concept_dict(c)
                cid = str(c_dict.get("id") or c_dict.get("text") or "")
                sense = str(c_dict.get("sense") or "")
                text = clean_concept_text(str(c_dict.get("text") or cid), sense)
                anchor = anchors[cid]
                lexicon_items.append({"id": cid, "anchor": anchor, "text": text, "sense": sense})
                meta_entry = {
                    "id": cid,
                    "anchor": anchor,
                    "text": text,
                    "sense": sense,
                    "kind": "lexical",
                    "skill_name": "",
                    "skill_type": "",
                    "skill_description": "",
                }
                lang_index[cid] = meta_entry
                for key in _concept_keys(c_dict):
                    lang_index.setdefault(key, meta_entry)

    categories_out = []
    ordered_types = list(SKILL_TYPE_LABELS.keys()) + sorted(
        t for t in skill_groups_by_type.keys() if t not in SKILL_TYPE_LABELS
    )
    for stype in ordered_types:
        groups = skill_groups_by_type.get(stype)
        if not groups:
            continue
        groups_sorted = sorted(groups, key=lambda g: g["name"].lower())
        categories_out.append(
            {
                "type": stype,
                "label": SKILL_TYPE_LABELS.get(stype, stype.replace("_", " ").title()),
                "group_count": len(groups_sorted),
                "concept_count": sum(g["concept_count"] for g in groups_sorted),
                "groups": groups_sorted,
            }
        )

    lexicon_items.sort(key=lambda x: x["text"].lower())

    data = {
        "code": lang,
        "name": language_name(lang),
        "version": manifest.version,
        "description": manifest.description.strip(),
        "analyzer": {
            "provider": manifest.analyzer.provider,
            "model": manifest.analyzer.model,
        },
        "counts": {
            "skill_groups": skill_group_count,
            "skill_concepts": skill_concept_count,
            "expressions": len(expressions),
            "lexicon": len(lexicon_items),
        },
        "skill_categories": categories_out,
        "expressions": expressions,
        "lexicon": lexicon_items,
        "used_by": list(used_by or []),
        "github_url": github_url,
    }
    return data, lang_index


def _build_skill_meta_index(level_ctx: Any) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for rec in getattr(level_ctx, "skill_records", ()) or ():
        sk = getattr(rec, "skill", None)
        if not isinstance(sk, dict):
            continue
        info = {
            "name": str(sk.get("name") or sk.get("key") or "Untitled"),
            "type": str(sk.get("type") or "other"),
            "description": str(sk.get("description") or "").strip(),
        }
        for key_field in ("key", "name"):
            k = sk.get(key_field)
            if isinstance(k, str) and k.strip():
                index.setdefault(k.strip(), info)
    return index


def _resolve_concept(
    ref: str,
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if level_ctx is not None:
        cr = level_ctx.concept_resolver
        canon = cr.resolve(ref)
        cand = cr.by_ref.get(canon)
        if cand is not None:
            kind = str(cand.kind or "lexical")
            raw_text = str(cand.text or cand.authoring_id or canon.removeprefix("concept:"))
            sense = str(cand.sense or "").strip()
            skill_name = ""
            skill_type = "other"
            skill_desc = ""
            if kind == "skill":
                for cs_key in cand.concept_sets or ():
                    meta = skill_meta_index.get(cs_key)
                    if meta:
                        skill_name = meta["name"]
                        skill_type = meta["type"]
                        skill_desc = meta["description"]
                        break
                if not skill_name and cand.concept_sets:
                    skill_name = str(cand.concept_sets[0])
            cid = str(cand.authoring_id or canon.removeprefix("concept:"))
            # A course-local sense may share a library spelling or alias.
            # Only link to the corresponding entry in the actual library.
            entry = lang_index.get(cid)
            anchor = ""
            if entry and entry["id"] == cid and entry["kind"] == kind and entry["sense"].strip() == sense:
                anchor = entry["anchor"]
            return {
                "canonical_key": canon,
                "id": cid,
                "anchor": anchor,
                "text": clean_concept_text(raw_text, sense, skill_name),
                "sense": sense,
                "kind": kind,
                "skill_name": skill_name,
                "skill_type": skill_type,
                "skill_description": skill_desc,
            }

    bare = ref.removeprefix("concept:").strip()
    for candidate_key in (bare, bare.split(".")[-1]):
        hit = lang_index.get(candidate_key)
        if hit:
            return {
                "canonical_key": hit["id"],
                "id": hit["id"],
                "anchor": hit["anchor"],
                "text": hit["text"],
                "sense": hit["sense"],
                "kind": hit["kind"],
                "skill_name": hit["skill_name"],
                "skill_type": hit["skill_type"] or "other",
                "skill_description": hit["skill_description"],
            }

    clean_label = clean_concept_text(bare.split(".")[-1])
    return {
        "canonical_key": bare,
        "id": bare,
        "anchor": "",
        "text": clean_label,
        "sense": "",
        "kind": "lexical",
        "skill_name": "",
        "skill_type": "",
        "skill_description": "",
    }


def _parse_annotated_sentence(
    annotated_text: str,
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Parse nested ``[surface](concept:ref)`` spans into a recursive segment tree."""
    n = len(annotated_text)

    def parse_range(start: int, end: int) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        i = start
        buf_start = start

        def flush_text(until: int) -> None:
            if until > buf_start:
                nodes.append({"type": "text", "surface": annotated_text[buf_start:until]})

        while i < end:
            if annotated_text[i] == "[":
                # Find matching closing ']' respecting nested brackets
                depth = 1
                j = i + 1
                while j < end and depth > 0:
                    if annotated_text[j] == "[":
                        depth += 1
                    elif annotated_text[j] == "]":
                        depth -= 1
                    j += 1
                close_bracket = j - 1
                if depth == 0 and j < end and annotated_text[j:].startswith("(concept:"):
                    close_paren = annotated_text.find(")", j + 9, end)
                    if close_paren != -1:
                        flush_text(i)
                        ref_body = annotated_text[j + 9 : close_paren].strip()
                        ref = f"concept:{ref_body}"
                        resolved = _resolve_concept(ref, level_ctx, skill_meta_index, lang_index)
                        children = parse_range(i + 1, close_bracket)
                        nodes.append(
                            {
                                "type": "concept",
                                "id": resolved["id"],
                                "anchor": resolved["anchor"],
                                "concept": resolved["text"],
                                "sense": resolved["sense"],
                                "kind": resolved["kind"],
                                "skill_name": resolved["skill_name"],
                                "children": children,
                            }
                        )
                        i = close_paren + 1
                        buf_start = i
                        continue
            i += 1
        flush_text(end)
        return nodes

    return parse_range(0, n)


def _task_slug(task_id: str, used: set[str]) -> str:
    raw = task_id.split(".")[-1].strip() or task_id
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw).strip("-").lower() or "task"
    candidate = slug
    n = 2
    while candidate in used:
        candidate = f"{slug}-{n}"
        n += 1
    used.add(candidate)
    return candidate


def _extract_segments_or_text(
    obj: dict[str, Any],
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
    *,
    annotated_key: str = "annotated_text",
    text_key: str = "text",
) -> tuple[list[dict[str, Any]], str]:
    ann = obj.get(annotated_key)
    plain = str(obj.get(text_key) or "").strip()
    if isinstance(ann, str) and ann.strip():
        segs = _parse_annotated_sentence(ann.strip(), level_ctx, skill_meta_index, lang_index)
        return segs, plain
    return [], plain


def _extract_question_text(q: Any) -> str:
    if isinstance(q, str):
        return q.strip()
    if isinstance(q, dict):
        return str(q.get("text") or q.get("annotated_text") or "").strip()
    return str(q or "").strip()


def _extract_exercise_views(
    raw_exercises: Any,
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    exercises_out: list[dict[str, Any]] = []
    for ex in raw_exercises or []:
        if not isinstance(ex, dict):
            continue
        segs, plain = _extract_segments_or_text(ex, level_ctx, skill_meta_index, lang_index)
        pres_concepts = []
        for ref in ex.get("presentation_concepts") or []:
            if isinstance(ref, str) and ref.strip():
                r = _resolve_concept(ref.strip(), level_ctx, skill_meta_index, lang_index)
                pres_concepts.append(r["text"])
        exercises_out.append(
            {
                "type": str(ex.get("type") or "utterance"),
                "explanation": str(ex.get("explanation") or "").strip(),
                "presentation_concepts": pres_concepts,
                "annotated_text": str(ex.get("annotated_text") or "").strip(),
                "segments": segs,
                "text": plain,
            }
        )
    return exercises_out


def _extract_lesson_view(
    lesson: dict[str, Any],
    idx: int,
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ltype = str(lesson.get("type") or "core")
    title = str(lesson.get("title") or "").strip()
    intro = str(lesson.get("introduction") or lesson.get("intro") or lesson.get("instructions") or "").strip()
    modalities = [str(m) for m in (lesson.get("modalities") or [])]

    concepts_resolved = []
    for ref in lesson.get("concepts") or []:
        if isinstance(ref, str) and ref.strip():
            r = _resolve_concept(ref.strip(), level_ctx, skill_meta_index, lang_index)
            concepts_resolved.append(
                {
                    "id": r["id"],
                    "anchor": r["anchor"],
                    "text": r["text"],
                    "sense": r["sense"],
                    "kind": r["kind"],
                    "skill_name": r["skill_name"],
                }
            )

    exercises_out = _extract_exercise_views(lesson.get("exercises"), level_ctx, skill_meta_index, lang_index)

    scenario_out = None
    if isinstance(lesson.get("scenario"), dict):
        sc = lesson["scenario"]
        if not title and sc.get("title"):
            title = str(sc["title"]).strip()
        turns_out = []
        for turn in sc.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("speaker") or "turn")
            segs, plain = _extract_segments_or_text(turn, level_ctx, skill_meta_index, lang_index)
            if not segs and not plain:
                segs, plain = _extract_segments_or_text(
                    turn,
                    level_ctx,
                    skill_meta_index,
                    lang_index,
                    annotated_key="expect_annotated_text",
                    text_key="expect",
                )
            prompt = str(turn.get("prompt") or turn.get("instruction") or "").strip()
            is_learner = role.casefold() == "learner" or bool(turn.get("expect") or turn.get("expect_annotated_text"))
            turns_out.append({"role": role, "is_learner": is_learner, "prompt": prompt, "segments": segs, "text": plain})
        scenario_out = {
            "title": str(sc.get("title") or "").strip(),
            "setting": str(sc.get("setting") or "").strip(),
            "turns": turns_out,
        }

    role_play_out = None
    if isinstance(lesson.get("role_play"), dict):
        rp = lesson["role_play"]
        if not title and rp.get("title"):
            title = str(rp["title"]).strip()
        role_play_out = {
            "title": str(rp.get("title") or "").strip(),
            "setting": str(rp.get("setting") or "").strip(),
            "character_name": str(rp.get("character_name") or "").strip(),
            "character_role": str(rp.get("character_role") or "").strip(),
            "opening_question": str(rp.get("opening_question") or "").strip(),
            "goals": [str(g).strip() for g in (rp.get("goals") or []) if str(g).strip()],
        }

    cues_out: list[dict[str, Any]] = []
    speaker_map = {
        str(s.get("id")): str(s.get("name") or s.get("id"))
        for s in (lesson.get("speakers") or [])
        if isinstance(s, dict) and s.get("id")
    }
    for cue in lesson.get("cues") or []:
        if not isinstance(cue, dict):
            continue
        sp_id = str(cue.get("speaker") or "")
        segs, plain = _extract_segments_or_text(cue, level_ctx, skill_meta_index, lang_index)
        cues_out.append(
            {
                "speaker": speaker_map.get(sp_id, sp_id or "Speaker"),
                "segments": segs,
                "text": plain,
            }
        )

    passage_out = None
    if isinstance(lesson.get("passage"), dict):
        segs, plain = _extract_segments_or_text(lesson["passage"], level_ctx, skill_meta_index, lang_index)
        if segs or plain:
            passage_out = {"segments": segs, "text": plain}

    questions_out: list[dict[str, Any]] = []
    for q in (lesson.get("comprehension_questions") or []) + (lesson.get("questions") or []):
        if not isinstance(q, dict):
            continue
        q_text = _extract_question_text(q.get("question"))
        raw_ans = q.get("reference_answer") if q.get("reference_answer") is not None else q.get("answer")
        ans_segments: list[dict[str, Any]] = []
        ans_text = ""
        if isinstance(raw_ans, dict):
            ans_segments, ans_text = _extract_segments_or_text(raw_ans, level_ctx, skill_meta_index, lang_index)
        elif raw_ans is not None:
            ans_text = str(raw_ans).strip()
        if q_text:
            questions_out.append(
                {
                    "question": q_text,
                    "reference_answer": ans_text,
                    "reference_answer_segments": ans_segments,
                }
            )

    prompt_text = str(lesson.get("prompt") or "").strip()
    est_min = lesson.get("estimated_minutes")

    return {
        "index": idx,
        "type": ltype,
        "title": title,
        "intro": intro,
        "modalities": modalities,
        "concepts": concepts_resolved,
        "exercises": exercises_out,
        "scenario": scenario_out,
        "role_play": role_play_out,
        "cues": cues_out,
        "passage": passage_out,
        "questions": questions_out,
        "prompt": prompt_text,
        "estimated_minutes": int(est_min) if isinstance(est_min, (int, float)) else None,
    }


def _collect_task_details(
    payload: dict[str, Any],
    level_ctx: Any | None,
    skill_meta_index: dict[str, dict[str, str]],
    lang_index: dict[str, dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Return (concept_refs, lessons_out, lesson_types, sample_examples)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    lesson_types: list[str] = []
    lessons_out: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for idx, lesson in enumerate(payload.get("lessons") or [], start=1):
        if not isinstance(lesson, dict):
            continue
        ltype = str(lesson.get("type") or "core")
        if ltype not in lesson_types:
            lesson_types.append(ltype)
        for ref in lesson.get("concepts") or []:
            if isinstance(ref, str) and ref.strip() and ref.strip() not in seen_set:
                seen_set.add(ref.strip())
                seen.append(ref.strip())
        for ex in lesson.get("exercises") or []:
            if not isinstance(ex, dict):
                continue
            for ref in ex.get("presentation_concepts") or []:
                if isinstance(ref, str) and ref.strip() and ref.strip() not in seen_set:
                    seen_set.add(ref.strip())
                    seen.append(ref.strip())
            if len(examples) < 2:
                ann = ex.get("annotated_text")
                if isinstance(ann, str) and ann.strip() and "[" in ann and ann.strip() not in seen_texts:
                    seen_texts.add(ann.strip())
                    segments = _parse_annotated_sentence(ann.strip(), level_ctx, skill_meta_index, lang_index)
                    if any(s["type"] == "concept" for s in segments):
                        examples.append(
                            {
                                "type": str(ex.get("type") or "example"),
                                "segments": segments,
                            }
                        )
        lessons_out.append(_extract_lesson_view(lesson, idx, level_ctx, skill_meta_index, lang_index))
    return seen, lessons_out, lesson_types, examples


def extract_course_data(
    course_dir: Path,
    *,
    github_url: str = "",
    libraries_root: Path | None = None,
    library_lookup_cache: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Load a single course (all tracks & levels) into a site-ready dict."""
    cdir = Path(course_dir).resolve()
    meta: CourseMetadata = load_course_metadata(cdir)
    tracks = explicit_tracks(cdir, meta)
    lib_root = Path(libraries_root).resolve() if libraries_root else default_libraries_root(cdir)
    cache = library_lookup_cache if library_lookup_cache is not None else {}

    tracks_out: list[dict[str, Any]] = []
    total_course_tasks = 0
    total_course_lessons = 0

    for track_id in tracks:
        track_dir = cdir if meta.track_axis == "implicit" else cdir / track_id
        level_ids = explicit_levels(track_dir, meta)
        study_lang = meta.language_for_track(track_id)
        instr_lang = meta.instruction_language_for_track(track_id)
        lib_spec = meta.uses_library_for_track(track_id)
        lib_code: str | None = None
        if lib_spec:
            try:
                lib_code, _ = parse_library_spec(lib_spec)
            except ValueError:
                lib_code = None

        lookup_key = lib_code or study_lang
        if lookup_key not in cache:
            candidate_lib = lib_root / lookup_key
            if (candidate_lib / "library.yaml").is_file():
                _, cache[lookup_key] = extract_library_data(candidate_lib)
            else:
                cache[lookup_key] = {}
        lang_index = cache[lookup_key]

        seen_concepts_in_track: set[str] = set()
        levels_out: list[dict[str, Any]] = []
        track_tasks = 0
        track_lessons = 0

        for lv_id in level_ids:
            lv_dir = track_dir if meta.level_axis == "implicit" else track_dir / lv_id
            repo = LevelRepository(lv_dir)
            level_tasks = repo.load_level_tasks()
            level_vocab_packs = repo.load_level_vocab_packs(required=False)
            exit_criteria = repo.load_exit_criteria()

            level_ctx = None
            skill_meta_index: dict[str, dict[str, str]] = {}
            if len(level_tasks.tasks) > 0 or len(level_vocab_packs.packs) > 0:
                try:
                    level_ctx = resolve_level_context(lv_dir)
                    skill_meta_index = _build_skill_meta_index(level_ctx)
                except Exception:
                    level_ctx = None

            tasks_out: list[dict[str, Any]] = []
            used_slugs: set[str] = set()
            level_lessons = 0
            level_new_skills: dict[tuple[str, str], dict[str, Any]] = {}
            level_new_vocab: list[dict[str, Any]] = []
            level_new_expressions: list[dict[str, Any]] = []

            for idx, task_src in enumerate(level_tasks.tasks, start=1):
                payload = task_document_payload(task_src.document)
                task_id = str(payload.get("task") or task_src.task_id)
                slug = _task_slug(task_id, used_slugs)
                outcome = str(payload.get("outcome") or "").strip()
                register = str(payload.get("register") or "neutral").strip()
                outcome_refs = [str(r) for r in (payload.get("level_outcome_refs") or [])]
                concept_refs, lessons_out, lesson_types, examples = _collect_task_details(
                    payload, level_ctx, skill_meta_index, lang_index
                )
                lesson_count = len(lessons_out)
                level_lessons += lesson_count

                new_in_task: list[str] = []
                task_concepts_resolved: list[dict[str, Any]] = []
                for ref in concept_refs:
                    resolved = _resolve_concept(ref, level_ctx, skill_meta_index, lang_index)
                    canonical_key = resolved["canonical_key"]
                    is_new = canonical_key not in seen_concepts_in_track
                    task_concepts_resolved.append(
                        {
                            "id": resolved["id"],
                            "anchor": resolved["anchor"],
                            "text": resolved["text"],
                            "sense": resolved["sense"],
                            "kind": resolved["kind"],
                            "skill_name": resolved["skill_name"],
                            "is_new": is_new,
                        }
                    )
                    if not is_new:
                        continue
                    seen_concepts_in_track.add(canonical_key)
                    new_in_task.append(resolved["text"])

                    if resolved["kind"] == "skill":
                        sk_type = resolved["skill_type"] or "other"
                        sk_name = resolved["skill_name"] or resolved["text"]
                        sk_key = (sk_type, sk_name)
                        grp = level_new_skills.setdefault(
                            sk_key,
                            {
                                "skill_type": sk_type,
                                "skill_type_label": SKILL_TYPE_LABELS.get(
                                    sk_type,
                                    sk_type.replace("_", " ").title(),
                                ),
                                "skill_name": sk_name,
                                "description": resolved["skill_description"],
                                "concepts": [],
                            },
                        )
                        grp["concepts"].append(
                            {
                                "id": resolved["id"],
                                "text": resolved["text"],
                                "sense": resolved["sense"],
                            }
                        )
                    elif resolved["kind"] == "communicative_expression":
                        level_new_expressions.append(
                            {
                                "id": resolved["id"],
                                "text": resolved["text"],
                                "sense": resolved["sense"],
                            }
                        )
                    else:
                        level_new_vocab.append(
                            {
                                "id": resolved["id"],
                                "text": resolved["text"],
                                "sense": resolved["sense"],
                            }
                        )

                task_gh = ""
                if github_url and getattr(task_src, "path", None):
                    try:
                        t_rel = Path(task_src.path).resolve().relative_to(cdir).as_posix()
                        task_gh = f"{github_url.rstrip('/')}/{t_rel}"
                    except ValueError:
                        task_gh = ""

                tasks_out.append(
                    {
                        "index": idx,
                        "id": task_id,
                        "slug": slug,
                        "outcome": outcome,
                        "register": register,
                        "level_outcome_refs": outcome_refs,
                        "lesson_count": lesson_count,
                        "lesson_types": lesson_types,
                        "new_concepts": new_in_task[:8],
                        "concepts": task_concepts_resolved,
                        "examples": examples,
                        "lessons": lessons_out,
                        "github_url": task_gh,
                    }
                )

            skills_list = sorted(
                level_new_skills.values(),
                key=lambda s: (s["skill_type"], s["skill_name"].lower()),
            )
            outcomes_raw = exit_criteria.get("outcomes") or []
            outcomes_out = [
                {"id": str(o["id"]), "statement": str(o["statement"])}
                for o in outcomes_raw
                if isinstance(o, dict) and o.get("id") and o.get("statement")
            ]

            lv_rel = lv_dir.relative_to(cdir).as_posix()
            lv_gh = f"{github_url.rstrip('/')}/{lv_rel}" if github_url and lv_rel != "." else github_url
            track_tasks += len(tasks_out)
            track_lessons += level_lessons

            tasks_by_id = {t["id"]: t for t in tasks_out}
            vocab_packs_out: list[dict[str, Any]] = []
            for vp_src in level_vocab_packs.packs:
                vp_doc = vp_src.document
                vp_payload = vocab_pack_document_payload(vp_doc)
                anchor_task = tasks_by_id.get(vp_doc.after_task) if vp_doc.after_task else None
                vp_concepts: list[dict[str, Any]] = []
                for c in vp_doc.concepts:
                    r = _resolve_concept(c.ref, level_ctx, skill_meta_index, lang_index)
                    anchor = r["anchor"]
                    vp_concepts.append(
                        {
                            "id": r["id"],
                            "anchor": anchor,
                            "text": r["text"],
                            "sense": r["sense"],
                            "kind": r["kind"],
                            "skill": r["skill_name"],
                            "lib_url": f"{lib_code}/#{anchor}" if lib_code and anchor else None,
                        }
                    )
                vp_exercises = _extract_exercise_views(
                    vp_payload.get("exercises"), level_ctx, skill_meta_index, lang_index
                )
                vocab_packs_out.append(
                    {
                        "pack": vp_doc.pack,
                        "slug": vocab_pack_slug(vp_doc.pack),
                        "title": vp_doc.title,
                        "topic": vp_doc.topic,
                        "category": vp_doc.category,
                        "priority": str(getattr(vp_doc, "priority", None) or ""),
                        "intro": str(vp_doc.introduction or "").strip(),
                        "after_task": vp_doc.after_task,
                        "after_task_slug": anchor_task["slug"] if anchor_task else None,
                        "after_task_index": anchor_task["index"] if anchor_task else None,
                        "after_task_outcome": anchor_task["outcome"] if anchor_task else "",
                        "concepts": vp_concepts,
                        "exercises": vp_exercises,
                    }
                )

            levels_out.append(
                {
                    "id": lv_id,
                    "label": format_level_label(meta.course_id, lv_id),
                    "status": "active" if len(tasks_out) > 0 else "planned",
                    "exit_criteria": {
                        "summary": str(exit_criteria.get("summary") or "").strip(),
                        "outcomes": outcomes_out,
                        "conditions": [str(c) for c in (exit_criteria.get("conditions") or [])],
                        "boundaries": [str(b) for b in (exit_criteria.get("boundaries") or [])],
                    },
                    "stats": {
                        "tasks": len(tasks_out),
                        "lessons": level_lessons,
                        "vocab_packs": len(vocab_packs_out),
                        "outcomes": len(outcomes_out),
                        "skill_groups": len(skills_list),
                        "skill_concepts": sum(len(s["concepts"]) for s in skills_list),
                        "vocab": len(level_new_vocab),
                        "expressions": len(level_new_expressions),
                    },
                    "tasks": tasks_out,
                    "vocab_packs": vocab_packs_out,
                    "skills_introduced": skills_list,
                    "vocab_introduced": level_new_vocab,
                    "expressions_introduced": level_new_expressions,
                    "github_url": lv_gh,
                }
            )

        tr_rel = track_dir.relative_to(cdir).as_posix()
        tr_gh = f"{github_url.rstrip('/')}/{tr_rel}" if github_url and tr_rel != "." else github_url
        total_course_tasks += track_tasks
        total_course_lessons += track_lessons

        tracks_out.append(
            {
                "id": track_id,
                "language": study_lang,
                "language_name": language_name(study_lang),
                "instruction_language": instr_lang,
                "instruction_language_name": language_name(instr_lang),
                "library_code": lib_code,
                "total_tasks": track_tasks,
                "total_lessons": track_lessons,
                "levels": levels_out,
                "github_url": tr_gh,
            }
        )

    if meta.course_id == "cefr":
        tracks_out.sort(key=lambda t: (0 if t["id"] == "en" else 1, t["language_name"]))

    return {
        "course_id": meta.course_id,
        "name": meta.name,
        "framework_id": meta.framework_id,
        "description": meta.description.strip(),
        "track_axis": meta.track_axis,
        "level_axis": meta.level_axis,
        "total_tasks": total_course_tasks,
        "total_lessons": total_course_lessons,
        "tracks": tracks_out,
        "github_url": github_url,
    }
