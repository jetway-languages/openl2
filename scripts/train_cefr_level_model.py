#!/usr/bin/env python3
"""Download UniversalCEFR datasets, extract OpenL2 features, and train CEFR level weights.

This script reproduces ``src/openl2/courses/data/level_weights.json`` without
committing third-party corpora to git. Raw datasets and extracted feature caches
default to ``openl2/.openl2/cefr_training_data/`` (which is gitignored).

Usage examples (from ``openl2/``):

    # Run the full pipeline (download -> extract -> train)
    PYTHONPATH=src python scripts/train_cefr_level_model.py --all

    # Run individual stages
    PYTHONPATH=src python scripts/train_cefr_level_model.py --download
    PYTHONPATH=src python scripts/train_cefr_level_model.py --extract --languages en de
    PYTHONPATH=src python scripts/train_cefr_level_model.py --train

Prerequisites:
    - ``numpy`` (for training)
    - ``stanza`` + ``wordfreq`` (for ``--extract``)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from openl2.courses.proficiency_scale import DEFAULT_SCALES

try:
    from wordfreq import zipf_frequency as _zipf_frequency  # type: ignore[import-not-found]
except ImportError:
    _zipf_frequency = None

OPENL2_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = OPENL2_ROOT / ".openl2" / "cefr_training_data"
DEFAULT_OUTPUT = OPENL2_ROOT / "src" / "openl2" / "courses" / "data" / "level_weights.json"
DEFAULT_COURSES_DIR = OPENL2_ROOT / "courses" / "cefr"
SPANISH_SNAPSHOT_REVISIONS = {
    "kwiziq-es.json": "8c40d064a960dacf23f8daa64a5bd4015d639602",
    "hablacultura.json": "14738d1699a01bca7c4a70120268c5554fa74d32",
    "caes-es.json": "b2519a72c4fe14a51c10cc7a25f1f3f84842771a",
}
RUSSIAN_CEFR_SHORT_URL = (
    "https://raw.githubusercontent.com/Digital-Pushkin-Lab/RU-CEFR-Short/"
    "d3db59bbf168d24e33f8d5405e335db8b994aa43/ru_cefr_short.csv"
)
RUSSIAN_BAND_TARGET = 200
RUSSIAN_LEVEL_MAP = {"1": "A1", "2": "A2", "3": "B1", "4": "B2", "5": "C1", "6": "C2"}
SPANISH_TRAIN_SOURCES = frozenset({"kwiziq", "caes"})
SPANISH_BAND_TARGET = 90
SPANISH_KWIZIQ_BAND_CAP = 60

BANDS = ["A1", "A2", "B1", "B2+"]
CLASS_MIDPOINTS = [10.0, 30.0, 50.0, 70.0]
BAND_TO_IDX = {band: idx for idx, band in enumerate(BANDS)}

FEATURES_CORE = [
    "oov_non_propn",
    "lex_0_20_pct",
    "lex_20_40_pct",
    "skill_pos_mean",
    "skill_pos_p75",
    "skill_pos_p90",
    "skill_pos_p95",
    "lex_pos_mean",
    "lex_pos_p90",
    "sk_0_10_100",
    "sk_10_20_100",
    "sk_20_30_100",
    "sk_30_40_100",
    "sk_40_60_100",
    "unx_100",
    "zero_edge_pct",
    "tok_per_sent",
    "subord_per_sent",
    "avg_word_len",
    "non_present_verb_ratio",
    "irrealis_mood_ratio",
    "mattr_50",
]

FEATURES_ZIPF = FEATURES_CORE + [
    "oov_mid_freq_pct",
    "oov_low_freq_pct",
    "p10_content_zipf",
    "mean_content_zipf",
]

# Official UniversalCEFR HuggingFace dataset repositories and JSON filenames.
# Note: Most ELG/Kwiziq/ReadMe subsets carry CC BY-NC(-SA) 4.0 licenses;
# merlin_it is CC BY-SA 4.0. Do not commit raw dataset files to the repository.
UNIVERSAL_CEFR_SOURCES: dict[str, tuple[str, str]] = {
    "elg-cefr-en.json": ("UniversalCEFR/elg_cefr_en", "elg-cefr-en.json"),
    "elg-cefr-de.json": ("UniversalCEFR/elg_cefr_de", "elg-cefr-de.json"),
    "kwiziq-fr.json": ("UniversalCEFR/kwiqiz_fr", "kwiziq-fr.json"),
    "readme_fr.json": ("UniversalCEFR/readme_fr", "readme_fr.json"),
    "elg-cefr-nl.json": ("UniversalCEFR/elg_cefr_nl", "elg-cefr-nl.json"),
    "merlin-it.json": ("UniversalCEFR/merlin_it", "merlin-it.json"),
    "kwiziq-es.json": ("UniversalCEFR/kwiqiz_es", "kwiziq-es.json"),
    "caes-es.json": ("UniversalCEFR/caes_es", "caes.json"),
    "hablacultura.json": ("UniversalCEFR/hablacultura_es", "hablacultura.json"),
}

LANG_CONFIG: dict[str, dict[str, Any]] = {
    "en": {"stanza_lang": "en", "n_classes": 4, "max_sents": None, "files": ["elg-cefr-en.json"]},
    "de": {"stanza_lang": "de", "n_classes": 4, "max_sents": 25, "files": ["elg-cefr-de.json"]},
    "fr": {"stanza_lang": "fr", "n_classes": 4, "max_sents": 25, "files": ["kwiziq-fr.json"]},
    "nl": {"stanza_lang": "nl-nl", "n_classes": 4, "max_sents": 25, "files": ["elg-cefr-nl.json"]},
    "it": {"stanza_lang": "it", "n_classes": 4, "max_sents": 25, "files": []},
    "es": {
        "stanza_lang": "es",
        "n_classes": 4,
        "max_sents": 25,
        "files": ["kwiziq-es.json", "caes-es.json", "hablacultura.json"],
        "track": "es-mx",
    },
    "ru": {
        "stanza_lang": "ru",
        "n_classes": 4,
        "max_sents": 25,
        "files": ["ru_cefr_short.csv"],
        "track": "ru",
    },
}
DEFAULT_LANGUAGES = list(LANG_CONFIG.keys())


def download_datasets(data_dir: Path, languages: list[str], *, force: bool = False) -> None:
    """Download UniversalCEFR JSON datasets from HuggingFace."""
    data_dir.mkdir(parents=True, exist_ok=True)
    needed_files: list[str] = []
    for lang in languages:
        for fname in LANG_CONFIG[lang]["files"]:
            if fname not in needed_files:
                needed_files.append(fname)

    for fname in needed_files:
        dest = data_dir / fname
        if dest.exists() and not force:
            print(f"  [skip] {dest} already exists (use --force to re-download)")
            continue
        if fname == "ru_cefr_short.csv":
            print(f"  Downloading Digital-Pushkin-Lab/RU-CEFR-Short -> {dest.name} ...")
            req = urllib.request.Request(RUSSIAN_CEFR_SHORT_URL, headers={"User-Agent": "openl2-cefr-trainer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read()
            dest.write_bytes(payload)
            with dest.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            lvls = Counter(RUSSIAN_LEVEL_MAP.get(row.get("textbook-assigned cefr level", ""), "?") for row in rows)
            print(f"    Saved {len(rows)} fragments ({len(payload) / 1024:.1f} KB) | levels={dict(sorted(lvls.items()))}")
            continue
        repo, remote_name = UNIVERSAL_CEFR_SOURCES[fname]
        revision = SPANISH_SNAPSHOT_REVISIONS.get(fname, "main")
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote_name}"
        print(f"  Downloading {repo} -> {dest.name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "openl2-cefr-trainer/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
        dest.write_bytes(payload)
        rows = json.loads(payload.decode("utf-8"))
        lvls = Counter(row.get("cefr_level") for row in rows)
        print(f"    Saved {len(rows)} passages ({len(payload) / 1024:.1f} KB) | levels={dict(sorted(lvls.items()))}")


def _split_sentences(text: str, *, max_sents: int | None = None) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 8]
    return sents[:max_sents] if max_sents is not None else sents


def _spanish_band(level: str) -> str | None:
    if level in ("B2", "C1", "C2"):
        return "B2+"
    return level if level in ("A1", "A2", "B1") else None


def _detokenize_caes(text: str) -> str:
    """Clean UDPipe/Freeling tokenization artifacts (underscores and spaced punctuation) in CAES."""
    cleaned = text.replace("_", " ")
    cleaned = re.sub(r"\s+([.,!?;:)\]])", r"\1", cleaned)
    cleaned = re.sub(r"([¿¡(\[])\s+", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _spanish_reference_passages(data_dir: Path, *, seed: int = 42) -> list[tuple[str, str, dict[str, Any]]]:
    """Build a balanced Spanish training set (Kwiziq + clean CAES) plus HablaCultura publisher holdout."""
    if _zipf_frequency is None:
        raise RuntimeError("wordfreq is required to filter Spanish CAES passages during extraction.")

    by_text: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    for filename, source in (("kwiziq-es.json", "kwiziq"), ("hablacultura.json", "hablacultura")):
        rows = json.loads((data_dir / filename).read_text(encoding="utf-8"))
        for index, row in enumerate(rows):
            band = _spanish_band(row["cefr_level"])
            raw_text = row["text"] or ""
            text = " ".join(raw_text.casefold().split())
            if row["category"] == "reference" and band and text and _is_clean_passage(raw_text):
                by_text[text].append((band, f"{source}:{index}", {**row, "source_name": source}))
    # A repeated passage is one observation. Drop conflicting labels and cross-publisher copies.
    deduped = [
        matches[0]
        for matches in by_text.values()
        if len({(band, row["source_name"]) for band, _, row in matches}) == 1
    ]

    rng = random.Random(seed)
    kw_by_band: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    hc_passages: list[tuple[str, str, dict[str, Any]]] = []
    for item in deduped:
        band, _idx, row = item
        if row["source_name"] == "kwiziq":
            kw_by_band[band].append(item)
        else:
            hc_passages.append(item)

    selected: list[tuple[str, str, dict[str, Any]]] = []
    kw_counts: dict[str, int] = {}
    for band in BANDS:
        pool = kw_by_band[band]
        chosen = pool if len(pool) <= SPANISH_KWIZIQ_BAND_CAP else rng.sample(pool, SPANISH_KWIZIQ_BAND_CAP)
        selected.extend(chosen)
        kw_counts[band] = len(chosen)

    # Top up each band to SPANISH_BAND_TARGET using clean, detokenized CAES passages.
    caes_path = data_dir / "caes-es.json"
    if not caes_path.exists():
        raise FileNotFoundError(
            f"Missing Spanish CAES dataset {caes_path}. Run with --download --languages es first."
        )
    caes_rows = json.loads(caes_path.read_text(encoding="utf-8"))
    caes_by_level: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(caes_rows):
        lvl = row.get("cefr_level")
        if lvl not in ("A1", "A2", "B1", "B2", "C1"):
            continue
        txt = _detokenize_caes(row.get("text") or "")
        words = txt.split()
        if not (50 <= len(words) <= 300 and _is_clean_passage(txt, min_sents=4, min_words=50, max_words_per_sent=30.0)):
            continue
        alpha = [re.sub(r"[^a-zA-ZáéíóúüñÁÉÍÓÚÜÑ]", "", w).lower() for w in words]
        alpha = [w for w in alpha if len(w) >= 2]
        if len(alpha) >= 30 and sum(_zipf_frequency(w, "es") > 0 for w in alpha) / len(alpha) >= 0.94:
            caes_by_level[lvl].append((index, txt, row))

    for band in ("A1", "A2", "B1"):
        need = max(0, SPANISH_BAND_TARGET - kw_counts[band])
        pool = caes_by_level[band]
        for index, txt, row in rng.sample(pool, min(need, len(pool))):
            selected.append((band, f"caes:{index}", {**row, "text": txt, "source_name": "caes"}))

    need_b2p = max(0, SPANISH_BAND_TARGET - kw_counts["B2+"])
    half = need_b2p // 2
    for lvl, quota in (("B2", half), ("C1", need_b2p - half)):
        pool = caes_by_level[lvl]
        for index, txt, row in rng.sample(pool, min(quota, len(pool))):
            selected.append(("B2+", f"caes:{index}", {**row, "text": txt, "source_name": "caes"}))

    selected.extend(hc_passages)
    return selected


def _is_clean_passage(
    text: str,
    *,
    min_sents: int = 3,
    min_words: int = 30,
    max_words_per_sent: float = 35.0,
) -> bool:
    """Return True if a passage is multi-sentence and free of unpunctuated run-on artifacts."""
    cleaned = text.strip()
    if not cleaned:
        return False
    sents = _split_sentences(cleaned) or [cleaned]
    words = cleaned.split()
    if len(sents) < min_sents or len(words) < min_words:
        return False
    return (len(words) / len(sents)) <= max_words_per_sent


def _sample_passages(lang: str, data_dir: Path, *, seed: int = 42) -> list[tuple[str, str, dict[str, Any]]]:
    """Build a deterministic, structurally clean, band-balanced sample of passages for a language."""
    rng = random.Random(seed)
    sample: list[tuple[str, str, dict[str, Any]]] = []

    if lang == "en":
        rows = json.loads((data_dir / "elg-cefr-en.json").read_text(encoding="utf-8"))
        by: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for i, row in enumerate(rows):
            lvl = row.get("cefr_level")
            if lvl in ("A1", "A2", "B1", "B2", "C1", "C2") and _is_clean_passage(row.get("text") or ""):
                by.setdefault(lvl, []).append((str(i), row))
        sample.extend(("A1", i, r) for i, r in by["A1"])
        sample.extend(("A2", i, r) for i, r in rng.sample(by["A2"], min(110, len(by["A2"]))))
        sample.extend(("B1", i, r) for i, r in rng.sample(by["B1"], min(120, len(by["B1"]))))
        for sub in ("B2", "C1", "C2"):
            sample.extend(("B2+", i, r) for i, r in rng.sample(by[sub], min(40, len(by[sub]))))

    elif lang in ("de", "nl"):
        fname = "elg-cefr-de.json" if lang == "de" else "elg-cefr-nl.json"
        cap = 90 if lang == "de" else 120
        sub_cap = 33 if lang == "de" else 40
        rows = json.loads((data_dir / fname).read_text(encoding="utf-8"))
        by = {}
        for i, row in enumerate(rows):
            lvl = row.get("cefr_level")
            if lvl in ("A1", "A2", "B1", "B2", "C1", "C2") and _is_clean_passage(row.get("text") or ""):
                by.setdefault(lvl, []).append((str(i), row))
        sample.extend(("A1", i, r) for i, r in by["A1"])
        sample.extend(("A2", i, r) for i, r in rng.sample(by["A2"], min(cap, len(by["A2"]))))
        sample.extend(("B1", i, r) for i, r in rng.sample(by["B1"], min(cap, len(by["B1"]))))
        for sub in ("B2", "C1", "C2"):
            sample.extend(("B2+", i, r) for i, r in rng.sample(by[sub], min(sub_cap, len(by[sub]))))

    elif lang == "fr":
        kw = json.loads((data_dir / "kwiziq-fr.json").read_text(encoding="utf-8"))
        by_kw: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for i, row in enumerate(kw):
            if _is_clean_passage(row.get("text") or ""):
                by_kw.setdefault(row.get("cefr_level") or "", []).append((f"kw_{i}", row))
        # Use clean multi-sentence Kwiziq passages only (ReadMe-FR is single-sentence snippets)
        sample.extend(("A1", i, r) for i, r in by_kw.get("A1", []))
        sample.extend(("A2", i, r) for i, r in by_kw.get("A2", []))
        sample.extend(("B1", i, r) for i, r in rng.sample(by_kw["B1"], min(90, len(by_kw["B1"]))))
        sample.extend(("B2+", i, r) for i, r in rng.sample(by_kw["B2"], min(50, len(by_kw["B2"]))))
        sample.extend(("B2+", i, r) for i, r in rng.sample(by_kw["C1"], min(40, len(by_kw["C1"]))))

    elif lang == "it":
        bundled_path = OPENL2_ROOT / "scripts" / "data" / "openl2_cefr_it.json"
        custom_path = data_dir / "openl2-cefr-it.json"
        it_path = custom_path if custom_path.exists() else bundled_path
        if it_path.exists():
            rows = json.loads(it_path.read_text(encoding="utf-8"))
            for i, row in enumerate(rows):
                lvl = (row.get("cefr_level") or "").upper().strip()
                band = "B2+" if lvl in ("B2", "C1", "C2") else lvl
                if band in ("A1", "A2", "B1", "B2+") and _is_clean_passage(row.get("text") or ""):
                    sample.append((band, f"it_{i}", row))
        else:
            rows = json.loads((data_dir / "merlin-it.json").read_text(encoding="utf-8"))
            by = {}
            for i, row in enumerate(rows):
                lvl = row.get("cefr_level")
                cleaned_text = re.sub(r"-unreadable-\S*", "", row.get("text") or "").strip()
                if lvl in ("A1", "A2", "B1") and _is_clean_passage(cleaned_text):
                    by.setdefault(lvl, []).append((str(i), {**row, "text": cleaned_text}))
            sample.extend(("A1", i, r) for i, r in by["A1"])
            sample.extend(("A2", i, r) for i, r in rng.sample(by["A2"], min(90, len(by["A2"]))))
            sample.extend(("B1", i, r) for i, r in rng.sample(by["B1"], min(90, len(by["B1"]))))

    elif lang == "es":
        return _spanish_reference_passages(data_dir, seed=seed)

    elif lang == "ru":
        csv_path = data_dir / "ru_cefr_short.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing Russian RU-CEFR-Short dataset {csv_path}. Run with --download --languages ru first."
            )
        by_lvl: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        seen_texts: set[str] = set()
        with csv_path.open(encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                lvl = RUSSIAN_LEVEL_MAP.get((row.get("textbook-assigned cefr level") or "").strip())
                raw_text = re.sub(r"\s+", " ", (row.get("fragment") or "")).strip()
                if lvl not in ("A1", "A2", "B1", "B2", "C1") or not raw_text:
                    continue
                if re.search(r"\b\d+:\d{2}\b", raw_text):
                    continue
                norm = raw_text.casefold()
                if norm in seen_texts:
                    continue
                if not _is_clean_passage(raw_text, min_sents=2, min_words=15, max_words_per_sent=30.0):
                    continue
                seen_texts.add(norm)
                by_lvl[lvl].append((f"ru_short:{index}", {"text": raw_text, "cefr_level": lvl}))
        for band in ("A1", "A2", "B1"):
            pool = by_lvl[band]
            if not pool:
                raise ValueError(f"Missing Russian RU-CEFR-Short passages for band {band}.")
            chosen = pool if len(pool) <= RUSSIAN_BAND_TARGET else rng.sample(pool, RUSSIAN_BAND_TARGET)
            sample.extend((band, idx, r) for idx, r in chosen)
        half = RUSSIAN_BAND_TARGET // 2
        for sub, quota in (("B2", half), ("C1", RUSSIAN_BAND_TARGET - half)):
            pool = by_lvl[sub]
            if not pool:
                raise ValueError(f"Missing Russian RU-CEFR-Short passages for level {sub}.")
            chosen = pool if len(pool) <= quota else rng.sample(pool, quota)
            sample.extend(("B2+", idx, r) for idx, r in chosen)
    else:
        raise ValueError(f"Unsupported language: {lang}")

    return sample


def extract_features(
    data_dir: Path,
    courses_dir: Path,
    languages: list[str],
    *,
    seed: int = 42,
    spanish_holdouts: list[Path] | None = None,
) -> None:
    """Run Stanza + OpenL2 open-world analysis and cache per-language feature vectors."""
    from wordfreq import zipf_frequency  # type: ignore[import-not-found]

    from openl2.courses.construction_providers import ProviderGraph
    from openl2.courses.context import resolve_course_contexts
    from openl2.courses.level_predictor import (
        _aggregate_window_features,
        _extract_sentence_stats,
        build_curriculum_position_map,
        split_text_into_sentences,
    )
    from openl2.courses.linguistic_analysis import stanza_analyses
    from openl2.courses.passage_analysis import load_passages_from_path

    for lang in languages:
        cfg = LANG_CONFIG[lang]
        print(f"\n=== Extracting features for {lang.upper()} ===")
        sample = _sample_passages(lang, data_dir, seed=seed)
        if lang == "es":
            seen_sources = set(SPANISH_TRAIN_SOURCES) | {"hablacultura"}
            for path in spanish_holdouts or ():
                source = path.stem
                if source in seen_sources:
                    raise ValueError(f"Duplicate Spanish holdout source name: {source}")
                seen_sources.add(source)
                passages = load_passages_from_path(path)
                if not passages:
                    raise ValueError(f"No Spanish holdout passages found: {path}")
                for passage in passages:
                    level = passage.name.split("-", 1)[0].upper()
                    band = _spanish_band(level)
                    if band is None:
                        raise ValueError(f"Start each holdout passage name with its CEFR band: {passage.name}")
                    sample.append((band, f"{source}:{passage.name}", {
                        "text": " ".join(passage.sentences), "cefr_level": level, "source_name": source,
                    }))
        from openl2.courses.proficiency_scale import scale_for_course

        contexts = resolve_course_contexts(courses_dir / cfg.get("track", lang))
        top_ctx = contexts[-1]
        course_scale = scale_for_course(
            top_ctx.framework,
            [(ctx.level, ctx.proficiency_range) for ctx in contexts],
        )
        inv = top_ctx.target_inventory
        graph = ProviderGraph(inv, top_ctx.level)
        pos_map = build_curriculum_position_map(contexts, scale=course_scale)

        passage_spans: list[tuple[str, str, str, str, str, int, int]] = []
        flat_sents: list[str] = []
        for band, idx, row in sample:
            text = row.get("text") or ""
            sents = split_text_into_sentences(text)[: cfg["max_sents"]] if lang in ("es", "ru") else _split_sentences(text, max_sents=cfg["max_sents"])
            if not sents:
                continue
            start_i = len(flat_sents)
            flat_sents.extend(sents)
            analyzed_norm = " ".join(" ".join(sents).casefold().split())
            text_hash = hashlib.sha256(analyzed_norm.encode()).hexdigest() if lang == "es" else ""
            passage_spans.append((band, idx, str(row.get("cefr_level") or ""), row.get("source_name", ""), text_hash, start_i, len(sents)))

        print(f"  Running Stanza ({cfg['stanza_lang']}) on {len(flat_sents)} sentences ({len(passage_spans)} passages)...")
        all_stats = []
        batch_size = 512 if lang in ("es", "ru") else len(flat_sents) or 1
        for offset in range(0, len(flat_sents), batch_size):
            batch = flat_sents[offset : offset + batch_size]
            invalid: set[int] = set()
            analyses = stanza_analyses(batch, language=cfg["stanza_lang"], on_invalid_bulk_spans=invalid.add)
            valid_stats = iter(_extract_sentence_stats(
                analyses, inventory=inv, graph=graph, position_map=pos_map, base_lang=lang,
                zipf_fn=zipf_frequency, scale=course_scale, top_level=top_ctx.level,
                legacy_coverage=lang not in ("es", "ru"),
            ))
            all_stats.extend(None if index in invalid else next(valid_stats) for index in range(len(batch)))
            if lang in ("es", "ru"):
                print(f"    {len(all_stats)}/{len(flat_sents)} sentences", flush=True)

        records: list[dict[str, Any]] = []
        skipped: Counter[tuple[str, str]] = Counter()
        for band, idx, raw_lvl, source, text_hash, start_i, n_sents in passage_spans:
            slice_stats = all_stats[start_i : start_i + n_sents]
            if None in slice_stats:
                skipped[source, band] += 1
                continue
            tot_tok = sum(s["tot_tok"] for s in slice_stats)
            if tot_tok == 0:
                continue
            feats = _aggregate_window_features(slice_stats)
            records.append(
                {
                    "lang": lang,
                    "idx": idx,
                    "band": band,
                    "raw_level": raw_lvl,
                    **({"source": source, "text_hash": text_hash} if lang == "es" else {}),
                    "n_sents": n_sents,
                    "n_toks": tot_tok,
                    "features": feats,
                }
            )

        out_fp = data_dir / f"features_{lang}.json"
        out_fp.write_text(json.dumps(records, indent=2), encoding="utf-8")
        if skipped:
            print(f"  Excluded passages with invalid Stanza token spans by source and band: {dict(skipped)}")
        print(f"  Wrote {len(records)} feature records -> {out_fp}")


def _stratified_folds(y: np.ndarray, *, k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0].copy()
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            folds[i % k].append(int(idx))
    return [np.array(f, dtype=int) for f in folds]


def _fit_logreg(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int = 4,
    lam: float = 3.0,
    lr: float = 0.2,
    steps: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit class-balanced L2-regularized multinomial logistic regression."""
    n, d = X.shape
    present = np.unique(y)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    cw = np.zeros(n_classes)
    for c in present:
        cw[c] = n / (len(present) * counts[c])
    sw = cw[y]
    W = np.zeros((d, n_classes))
    b = np.zeros(n_classes)
    Y_oh = np.eye(n_classes)[y]
    for _ in range(steps):
        logits = X @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        diff = (probs - Y_oh) * sw[:, None] / n
        W -= lr * (X.T @ diff + (lam / n) * W)
        b -= lr * diff.sum(axis=0)
    return W, b


def _load_feature_records(data_dir: Path, lang: str) -> list[dict[str, Any]]:
    primary = data_dir / f"features_{lang}.json"
    if primary.exists():
        return json.loads(primary.read_text(encoding="utf-8"))
    if lang == "en":
        legacy = data_dir / "elg_features_continuous.json"
        if legacy.exists():
            return json.loads(legacy.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Missing extracted feature cache {primary}. Run with --download --extract first."
    )


def _fit_weights(X: np.ndarray, y: np.ndarray, n_classes: int, **options) -> dict[str, list]:
    mean, std = X.mean(0), X.std(0) + 1e-8
    W, b = _fit_logreg((X - mean) / std, y, n_classes=n_classes, **options)
    return {"mean": mean.tolist(), "std": std.tolist(), "W": W.tolist(), "b": b.tolist()}


def _predict_probabilities(X: np.ndarray, weights: dict[str, list]) -> np.ndarray:
    scaled = (X - weights["mean"]) / weights["std"]
    logits = scaled @ weights["W"] + weights["b"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _deployed_band_indices(probabilities: np.ndarray) -> np.ndarray:
    """Map class probabilities to CEFR band indices using the deployed score->level mapping."""
    scale = DEFAULT_SCALES["cefr"]
    scores = np.round(probabilities @ np.array(CLASS_MIDPOINTS), 1)
    indices = np.zeros(len(scores), dtype=int)
    for i, sc in enumerate(scores):
        level = "B2+" if sc >= 60.0 else scale.score_to_level(float(sc))
        indices[i] = BAND_TO_IDX[level]
    return indices


def _classification_metrics(
    y: np.ndarray,
    probabilities: np.ndarray,
    *,
    use_deployed_mapping: bool = False,
) -> dict[str, Any]:
    argmax_predictions = probabilities.argmax(axis=1)
    predictions = _deployed_band_indices(probabilities) if use_deployed_mapping else argmax_predictions
    confusion = np.zeros((len(BANDS), len(BANDS)), dtype=int)
    np.add.at(confusion, (y, predictions), 1)
    support = confusion.sum(axis=1)
    active = np.flatnonzero(support)
    diagonal = confusion.diagonal()
    denom = support[active] + confusion.sum(axis=0)[active]
    f1 = np.where(denom > 0, 2 * diagonal[active] / denom, 0.0)
    exact = predictions == y
    confidence = probabilities[np.arange(len(y)), predictions] if use_deployed_mapping else probabilities.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    calibration_error = 0.0
    for bin_index in np.unique(bins):
        mask = bins == bin_index
        calibration_error += abs(float(exact[mask].mean() - confidence[mask].mean())) * float(mask.mean())
    metrics: dict[str, Any] = {
        "n": len(y), "exact": float(exact.mean()), "macro_f1": float(f1.mean()),
        "within_one_band": float((np.abs(predictions - y) <= 1).mean()),
        "two_or_more_bands_off": float((np.abs(predictions - y) >= 2).mean()),
        "recall": {BANDS[i]: float(diagonal[i] / support[i]) for i in active},
        "support": dict(zip(BANDS, support.tolist(), strict=True)),
        "ece_10": float(calibration_error),
        "log_loss": float(-np.log(probabilities[np.arange(len(y)), y].clip(1e-12)).mean()),
        "confusion_true_by_predicted": confusion.tolist(),
    }
    if use_deployed_mapping:
        metrics["argmax_exact"] = float((argmax_predictions == y).mean())
    return metrics


def _source_stratified_folds(records: list[dict[str, Any]], *, k: int = 5, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = np.array([f"{r.get('source', '')}:{r['band']}" for r in records])
    folds: list[list[int]] = [[] for _ in range(k)]
    for key in np.unique(keys):
        idxs = np.where(keys == key)[0].copy()
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            folds[i % k].append(int(idx))
    return [np.array(f, dtype=int) for f in folds]


def _fit_spanish_candidate(records: list[dict[str, Any]], **options) -> tuple[dict, dict]:
    train = [r for r in records if r["source"] in SPANISH_TRAIN_SOURCES]
    missing_sources = SPANISH_TRAIN_SOURCES - {r["source"] for r in train}
    if missing_sources:
        raise ValueError(
            f"Spanish training requires all sources {sorted(SPANISH_TRAIN_SOURCES)}; missing {sorted(missing_sources)}."
        )
    if {r["band"] for r in train} != set(BANDS):
        raise ValueError("The Spanish training split must have passages in all four bands")
    train_hashes = {r["text_hash"] for r in train}
    heldouts = defaultdict(list)
    for row in records:
        if row["source"] in SPANISH_TRAIN_SOURCES:
            continue
        if row["text_hash"] in train_hashes:
            raise ValueError(f"The holdout {row['idx']} duplicates a training passage")
        heldouts[row["source"]].append(row)
    if "hablacultura" not in heldouts:
        raise ValueError("Missing the Spanish HablaCultura publisher holdout")

    def matrix(rows, features):
        return np.array([[row["features"][name] for name in features] for row in rows], dtype=float)

    y = np.array([BAND_TO_IDX[r["band"]] for r in train])
    folds = _source_stratified_folds(train, k=5, seed=42)
    fit: dict[str, Any] = {
        "n_classes": len(BANDS),
        "feature_coverage": "explicit_anchors",
    }
    report: dict[str, Any] = {
        "training_sources": sorted({r["source"] for r in train}),
        "training_counts": dict(Counter(r["band"] for r in train)),
        "training_source_counts": dict(Counter(f"{r['source']}:{r['band']}" for r in train)),
        "bands": BANDS,
        "optimizer": options,
        "cv": {},
        "holdouts": {},
    }
    baseline_names = ["tok_per_sent", "avg_word_len", "p10_content_zipf", "mean_content_zipf"]
    baseline = _fit_weights(matrix(train, baseline_names), y, len(BANDS), **options)
    for variant, names in (("core", FEATURES_CORE), ("zipf", FEATURES_ZIPF)):
        X = matrix(train, names)
        oof = np.zeros((len(y), len(BANDS)))
        for k in range(len(folds)):
            va = folds[k]
            tr = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
            fold_weights = _fit_weights(X[tr], y[tr], len(BANDS), **options)
            oof[va] = _predict_probabilities(X[va], fold_weights)
        cv_metrics = _classification_metrics(y, oof, use_deployed_mapping=True)
        cv_scores = np.round(oof @ np.array(CLASS_MIDPOINTS), 1)
        cv_metrics["band_mean_scores"] = {
            BANDS[c]: round(float(cv_scores[y == c].mean()), 1) for c in range(len(BANDS))
        }
        report["cv"][variant] = cv_metrics
        print(
            f"  ES 5-fold CV ({variant}, N={len(train)}): deployed_exact={cv_metrics['exact']:.1%} "
            f"(argmax={cv_metrics['argmax_exact']:.1%}) F1={cv_metrics['macro_f1']:.3f} "
            f"±1={cv_metrics['within_one_band']:.1%} ECE={cv_metrics['ece_10']:.3f} "
            f"means={cv_metrics['band_mean_scores']}"
        )
        fit[variant] = _fit_weights(X, y, len(BANDS), **options)

    prior = np.bincount(y, minlength=len(BANDS)) / len(y)
    for source, rows in heldouts.items():
        actual = np.array([BAND_TO_IDX[row["band"]] for row in rows])
        scores = {
            "majority": np.tile(prior, (len(rows), 1)),
            "length_frequency": _predict_probabilities(matrix(rows, baseline_names), baseline),
            "core": _predict_probabilities(matrix(rows, FEATURES_CORE), fit["core"]),
            "zipf": _predict_probabilities(matrix(rows, FEATURES_ZIPF), fit["zipf"]),
        }
        report["holdouts"][source] = {
            name: _classification_metrics(actual, score, use_deployed_mapping=True)
            for name, score in scores.items()
        }
        for name, m in report["holdouts"][source].items():
            print(f"  ES {source}/{name} (N={m['n']}): deployed_exact={m['exact']:.1%} "
                  f"(argmax={m['argmax_exact']:.1%}) F1={m['macro_f1']:.3f} "
                  f"±1={m['within_one_band']:.1%} ECE={m['ece_10']:.3f}")
    return fit, report


def train_models(
    data_dir: Path,
    output_path: Path,
    languages: list[str],
    *,
    lam: float = 3.0,
    lr: float = 0.2,
    steps: int = 600,
) -> None:
    """Fit existing tracks with stratified CV and evaluate Spanish on separate sources."""
    datasets = {lang: _load_feature_records(data_dir, lang) for lang in languages}

    cv_languages = [lang for lang in languages if lang not in ("es", "ru")]
    for variant, fset in (("core", FEATURES_CORE), ("zipf", FEATURES_ZIPF)):
        if cv_languages:
            print(f"\n=== 5-Fold Stratified CV ({variant}, {len(fset)} features) ===")
        for lang in cv_languages:
            recs = datasets[lang]
            n_cls = int(LANG_CONFIG[lang]["n_classes"])
            X = np.array([[r["features"][f] for f in fset] for r in recs], dtype=float)
            y = np.array([BAND_TO_IDX[r["band"]] for r in recs], dtype=int)
            folds = _stratified_folds(y, k=5, seed=42)
            oof = np.zeros_like(y)
            for k in range(5):
                va = folds[k]
                tr = np.concatenate([folds[j] for j in range(5) if j != k])
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
                W, b = _fit_logreg((X[tr] - mu) / sd, y[tr], n_classes=n_cls, lam=lam, lr=lr, steps=steps)
                oof[va] = ((X[va] - mu) / sd @ W + b).argmax(1)
            exact = float((oof == y).mean())
            adj = float((np.abs(oof - y) <= 1).mean())
            print(f"  {lang.upper()} (N={len(recs):3d}, {n_cls} classes): Exact={exact * 100:5.1f}% | ±1 band={adj * 100:5.1f}%")

    existing_bundle: dict[str, Any] = {}
    if output_path.exists():
        try:
            existing_bundle = json.loads(output_path.read_text(encoding="utf-8"))
        except Exception:
            existing_bundle = {}

    bundle: dict[str, Any] = {
        "features_core": FEATURES_CORE,
        "features_zipf": FEATURES_ZIPF,
        "bands": BANDS,
        "class_midpoints": CLASS_MIDPOINTS,
        "per_lang": {},
    }
    for old_lang, old_entry in existing_bundle.get("per_lang", {}).items():
        if old_lang not in languages:
            preserved = dict(old_entry)
            if (
                "features_core" not in preserved
                and "features_core" in existing_bundle
                and existing_bundle["features_core"] != FEATURES_CORE
            ):
                preserved["features_core"] = existing_bundle["features_core"]
            if (
                "features_zipf" not in preserved
                and "features_zipf" in existing_bundle
                and existing_bundle["features_zipf"] != FEATURES_ZIPF
            ):
                preserved["features_zipf"] = existing_bundle["features_zipf"]
            bundle["per_lang"][old_lang] = preserved
    for lang in languages:
        recs = datasets[lang]
        if lang == "es":
            entry, report = _fit_spanish_candidate(recs, lam=lam, lr=lr, steps=steps)
            bundle["per_lang"][lang] = entry
            report_path = data_dir / "cefr_spanish_evaluation.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"  Wrote Spanish CV & holdout evaluation -> {report_path}")
            continue
        if lang == "ru":
            if {r["band"] for r in recs} != set(BANDS):
                raise ValueError("Russian training requires passages in all four CEFR bands (A1, A2, B1, B2+).")
            y = np.array([BAND_TO_IDX[r["band"]] for r in recs], dtype=int)
            folds = _stratified_folds(y, k=5, seed=42)
            entry = {"n_classes": len(BANDS), "feature_coverage": "explicit_anchors"}
            for variant, fset in (("core", FEATURES_CORE), ("zipf", FEATURES_ZIPF)):
                X = np.array([[r["features"][f] for f in fset] for r in recs], dtype=float)
                oof = np.zeros((len(y), len(BANDS)))
                for k in range(len(folds)):
                    va = folds[k]
                    tr = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
                    fold_weights = _fit_weights(X[tr], y[tr], len(BANDS), lam=lam, lr=lr, steps=steps)
                    oof[va] = _predict_probabilities(X[va], fold_weights)
                cv_metrics = _classification_metrics(y, oof, use_deployed_mapping=True)
                cv_scores = np.round(oof @ np.array(CLASS_MIDPOINTS), 1)
                band_means = {BANDS[c]: round(float(cv_scores[y == c].mean()), 1) for c in range(len(BANDS))}
                print(
                    f"  RU 5-fold CV ({variant}, N={len(recs)}): deployed_exact={cv_metrics['exact']:.1%} "
                    f"(argmax={cv_metrics['argmax_exact']:.1%}) F1={cv_metrics['macro_f1']:.3f} "
                    f"±1={cv_metrics['within_one_band']:.1%} ECE={cv_metrics['ece_10']:.3f} means={band_means}"
                )
                entry[variant] = _fit_weights(X, y, len(BANDS), lam=lam, lr=lr, steps=steps)
            bundle["per_lang"][lang] = entry
            continue
        n_cls = int(LANG_CONFIG[lang]["n_classes"])
        y = np.array([BAND_TO_IDX[r["band"]] for r in recs], dtype=int)
        entry: dict[str, Any] = {"n_classes": n_cls}
        for variant, fset in (("core", FEATURES_CORE), ("zipf", FEATURES_ZIPF)):
            X = np.array([[r["features"][f] for f in fset] for r in recs], dtype=float)
            entry[variant] = _fit_weights(X, y, n_cls, lam=lam, lr=lr, steps=steps)
        bundle["per_lang"][lang] = entry

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote CEFR level weights for {languages} -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UniversalCEFR corpora and train CEFR level weights.")
    parser.add_argument("--all", action="store_true", help="Run --download, --extract, and --train in sequence.")
    parser.add_argument("--download", action="store_true", help="Download UniversalCEFR JSON datasets from HuggingFace.")
    parser.add_argument("--extract", action="store_true", help="Extract OpenL2 + Zipf features using Stanza.")
    parser.add_argument("--train", action="store_true", help="Evaluate the selected tracks and write level weights.")
    parser.add_argument("--force", action="store_true", help="Re-download existing dataset files.")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=DEFAULT_LANGUAGES,
        choices=list(LANG_CONFIG.keys()),
        help="Languages to process (default: en de fr nl it).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for raw datasets and caches.")
    parser.add_argument("--courses-dir", type=Path, default=DEFAULT_COURSES_DIR, help="Path to courses/cefr.")
    parser.add_argument("--output", type=Path, help="Output weights path. Spanish runs default to a local candidate in the data directory.")
    parser.add_argument("--spanish-holdout", type=Path, action="append", help="Additional source for Spanish evaluation only. Name each passage with a CEFR prefix (for example a1-title). Repeat for independent sources.")
    args = parser.parse_args()

    do_download = args.all or args.download
    do_extract = args.all or args.extract
    do_train = args.all or args.train
    if not (do_download or do_extract or do_train):
        parser.error("Specify at least one stage: --all, --download, --extract, or --train.")
    if args.spanish_holdout and ("es" not in args.languages or not do_extract):
        parser.error("--spanish-holdout requires Spanish feature extraction (--languages es --extract).")

    if do_download:
        print("=== Downloading UniversalCEFR datasets ===")
        download_datasets(args.data_dir, args.languages, force=args.force)
    if do_extract:
        extract_features(args.data_dir, args.courses_dir, args.languages, spanish_holdouts=args.spanish_holdout)
    if do_train:
        train_models(args.data_dir, args.output or DEFAULT_OUTPUT, args.languages)


if __name__ == "__main__":
    main()
