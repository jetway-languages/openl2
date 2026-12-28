"""Fit the Portuguese text model from public, curriculum-tagged readings.

Run PYTHONPATH=src python scripts/train_portuguese_cefr.py --write from the
repository root with NumPy, Stanza 1.15.1 and wordfreq 3.1.1. For the shipped
fit, STANZA_RESOURCES_DIR contained the local_br_9d2f15fe90f9 Portuguese
package. Changing Stanza weights can change the extracted features.
Raw material stays in the ignored training cache. The Brazilian B1/B2
materials are draft readings. The score estimates the level of the written
material. The top class has B2 training examples only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import unicodedata
import urllib.error
import urllib.request
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yaml
from train_cefr_level_model import BANDS, DEFAULT_DATA_DIR, DEFAULT_OUTPUT, _fit_logreg
from wordfreq import zipf_frequency

from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.inventory_models import CourseInventoryAuthoringSource
from openl2.courses.level_predictor import (
    _aggregate_window_features,
    _extract_sentence_stats,
    _score_features,
    split_text_into_sentences,
)
from openl2.courses.linguistic_analysis import stanza_analyses
from openl2.courses.proficiency_scale import DEFAULT_SCALES

BRAZIL = "zhangerbocker/learn-portuguese-app/5d94ec54498831abb0c5421de57df34ce9d97c9b"
PORTUGAL = "beango2025/azulejo/e9ea6c386eec46e39f408ad7270fadf94ea99d11"
TOPICS = (
    "actions",
    "body-health",
    "culture-leisure",
    "daily-life-transport",
    "descriptions",
    "feelings-opinions",
    "food-drink",
    "function-words",
    "nature-environment",
    "numbers-measures",
    "people-family",
    "places-directions",
    "school-work",
    "society-news",
    "time",
    "weather-colors",
)
# Keep predictors independent of a changing course inventory.
CORE = [
    "tok_per_sent",
    "subord_per_sent",
    "pt_mean_length",
    "pt_non_present",
    "pt_irrealis",
    "pt_mattr",
    "pt_complex_per_sentence",
    "pt_tense_range",
    "pt_word_range",
    "pt_verb_range",
    "pt_linked_range",
]
ZIPF = CORE + ["pt_mean_zipf"]


def sources():
    for band in ("A1", "A2", "B1", "B2"):
        for topic in TOPICS:
            yield band, "br", f"{BRAZIL}/data/drafts/stories/{band.lower()}-{topic}.json"
        for part in range(1, 5 if band == "A1" else 3):
            yield band, "pt", f"{PORTUGAL}/content/readings-{band}-{part}.json"


def source_text(cache: Path, path: str) -> str:
    url = f"https://raw.githubusercontent.com/{path}"
    local = cache / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500:
                raise
            owner, repo, revision, name = path.split("/", 3)
            api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{name}?ref={revision}"
            with urllib.request.urlopen(api_url, timeout=45) as response:
                raw = base64.b64decode(json.load(response)["content"])
        if path.endswith(".json"):
            json.loads(raw)
        local.write_bytes(raw)
    return local.read_text(encoding="utf-8")


def readings(cache: Path, spec: tuple[str, str, str]) -> list[dict]:
    band, variety, path = spec
    url = f"https://raw.githubusercontent.com/{path}"
    rows = []
    for index, item in enumerate(json.loads(source_text(cache, path))):
        text = " ".join(s["pt"] for s in item["sentences"]) if variety == "br" else item["text"]
        sentences = split_text_into_sentences(text)
        if len(sentences) < 2:
            continue
        # Withhold complete readings before generating windows. Also reserve
        # every story in two topic families for a Brazilian topic shift.
        held_out = index % 2 == 1 or path.endswith(("-time.json", "-people-family.json"))
        rows.append(
            {
                "id": f"{variety}-{item['id']}",
                "variety": variety,
                "holdout": held_out,
                "source": url,
                "band": "B2+" if band == "B2" else band,
                "sentences": sentences,
                "digest": hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(),
            }
        )
    return rows


# Completely separate curricula for out-of-source evaluation. Keep these
# inputs out of feature selection, calibration and coefficient fitting.
STORIES = "emagers/portuguese/0948cc9a9c5e24425b53f762b94542d9c79ab272/backend/content/stories"
DIALOGUES = "greentheo/langue/8f7d6e16b92ba916190ef42818197e682f72fad3/data/curriculum/portuguese"
READERS = "dadagames/Azulejo/e32a6f11be3ba47a961fd0856ed9b047a770cc49/public/data"
STORY_IDS = (
    "a1-apresentacoes",
    "a1-cafe",
    "a1-cumprimentos",
    "a1-direcoes",
    "a1-feira-numeros",
    "a1-minha-casa",
    "a1-o-gato",
    "a1-onde-e-a-farmacia",
    "a1-rotina-do-joao",
    "a2-chamando-carro",
    "a2-festa-de-aniversario",
    "a2-hotel",
    "a2-medico",
    "a2-na-farmacia",
    "a2-rotina-diaria",
    "a2-supermercado",
    "a2-telefone",
    "a2-um-fim-de-semana",
    "b1-a-viagem",
    "b1-alugando-apartamento",
    "b1-entrevista-emprego",
    "b1-fazendo-planos",
    "b1-memoria-de-infancia",
    "b1-reclamacao-restaurante",
    "b1-retorno-entrevista",
    "b1-viagem-que-deu-errado",
    "b2-cronica-da-enchente",
    "b2-debate-cidade-campo",
    "b2-debate-mobilidade",
    "b2-negociacao-aluguel",
    "b2-o-estagio",
    "b2-reclamacao-entrega",
    "b2-reflexao-silencio",
)


def evaluation_row(source: str, path: str, item_id: str, level: str, text: str, genre: str) -> dict:
    return {
        "id": f"{source}-{item_id}",
        "variety": "pt" if source in {"readers", "mil"} else "br",
        "dataset": source,
        "genre": genre,
        "holdout": True,
        "source": f"https://raw.githubusercontent.com/{path}",
        "band": "B2+" if level == "B2" else level,
        "sentences": split_text_into_sentences(text),
        "digest": hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(),
    }


PORTULINGO = "Aras1907/portulingo/56ab8ff1590140ab10f162f1bcccaa9c9c994cf1/lib/data"
PORTUGLOVE = "JanTrejtnar/learn-portuguese/50cbc0cc17a1c0598fc83a8a483850608088fd9d/src/content"
MIL = "mikebenaron/mil-palavras/38cf0c9aec5b4b81a5ac9db94a5158da326320cd/readings.js"
ENTRELINHAS = "Shentuyuxia/entrelinhas/b5141dbbed9337dcbd12b43f4e769361c7015809/marginalia"
SHORT_READINGS = "heze9187/portuguese/01f90261b2b534dec63709b7b6eba1db501eda0e/js/data/readings.js"


def dialogue_calibration(cache: Path) -> list[dict]:
    """Short European Portuguese stories. Unlock section is a weak label."""
    rows = []
    for name in ("stories", "course_c", "course_d", "course_e", "course_f", "course_g"):
        path = f"{PORTULINGO}/{name}.dart"
        raw = source_text(cache, path)
        for block in re.split(r"^  Story\(", raw, flags=re.MULTILINE)[1:]:
            story_id = block.split(",")[0].strip("'")
            # Zero-based unit boundaries from cefrSections in course.dart
            # (8 A1, 16 A2, 10 B1, 10 B2). The opening story is unlocked at -1.
            unit = int(re.search(r", (-?\d+), \[", block)[1])
            band = BANDS[bisect_right((8, 24, 34), unit)]
            utterances = [
                m[1].replace("\\'", "'")
                for m in re.finditer(r"""StoryLine\([^,]*, ['"](.+?)['"], ['"]""", block)
            ]
            if not utterances or len(utterances) != block.count("StoryLine("):
                raise ValueError(f"Could not extract all story lines for {story_id}")
            text = " ".join(utterances)
            rows.append({
                "id": f"portulingo-{story_id}",
                "variety": "pt",
                "calibration_only": True,
                "calibration": "brief",
                "source": f"https://raw.githubusercontent.com/{path}",
                "holdout": False,
                "band": band,
                "sentences": split_text_into_sentences(text),
                "digest": hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(),
            })
    if len(rows) != 31:
        raise ValueError("Missing auxiliary dialogue material")
    return rows


def unit_dialogues(cache: Path) -> list[dict]:
    """Use the unit labels of Portuglove's European Portuguese dialogues."""
    rows = []
    for level in ("A1", "A2", "B1"):
        for unit in range(1, 9):
            path = f"{PORTUGLOVE}/{level.lower()}/unit{unit}.ts"
            raw = source_text(cache, path)
            if f"level: '{level}'" not in raw:
                raise ValueError(f"Missing unit level in {path}")
            for index, block in enumerate(re.findall(r"dialogue: \[(.*?)\]", raw, re.DOTALL)):
                turns = re.findall(r"pt: '([^']+)'", block)
                if not turns or len(turns) != block.count("speaker:"):
                    raise ValueError(f"Could not extract every dialogue turn in {path}")
                text = " ".join(turns)
                rows.append({
                    "id": f"portuglove-{level.lower()}-{unit}-{index}",
                    "variety": "pt",
                    "calibration_only": True,
                    "calibration": "short",
                    "source": f"https://raw.githubusercontent.com/{path}",
                    "holdout": False,
                    "band": level,
                    "sentences": split_text_into_sentences(text),
                    "digest": hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest(),
                })
    if len(rows) != 26:
        raise ValueError("Missing unit dialogue material")
    return rows


def fresh_readings(cache: Path) -> list[dict]:
    """Final evaluation on new sources after the first external diagnosis."""
    docs = []
    raw = source_text(cache, MIL)
    records, _ = json.JSONDecoder().raw_decode(raw.split("window.MIL_READINGS = ", 1)[1])
    for rec in records:
        text = " ".join(line["pt"] for line in rec["lines"])
        docs.append(evaluation_row("mil", MIL, rec["id"], rec["level"], text, "reading"))

    # The pinned repository has no November 1 issue.
    start = date(2026, 10, 18)
    issues = [start + timedelta(days=i) for i in range(70)]
    paths = [f"{ENTRELINHAS}/{day}.json" for day in issues if day != date(2026, 11, 1)]
    with ThreadPoolExecutor(3) as pool:
        for path, issue in zip(paths, pool.map(lambda p: json.loads(source_text(cache, p)), paths), strict=True):
            for i, rec in enumerate(issue["items"]):
                if rec.get("lang") != "pt" or not rec.get("paragraphs"):
                    continue
                item_id = f"{issue['date']}-{i}"
                text = " ".join(rec["paragraphs"])
                docs.append(evaluation_row("entrelinhas", path, item_id, rec["level"], text, rec["kind"]))

    pattern = r"""id: '([^']+)', level: '([^']+)',[^\n]+\n\s*text: \x60([^\x60]+)\x60"""
    for item_id, level, text in re.findall(pattern, source_text(cache, SHORT_READINGS)):
        # A B1+ reading belongs to the B1 interval on the four-band scale.
        docs.append(evaluation_row("heze", SHORT_READINGS, item_id, level.removesuffix("+"), text, "reading"))
    if len(docs) != 213 or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Expected 101 Mil Palavras, 107 Entrelinhas and five Brazilian readings")
    if any(d["band"] not in BANDS or not d["sentences"] for d in docs):
        raise ValueError("Empty or unlabeled evaluation item")
    return docs


def external_readings(cache: Path) -> list[dict]:
    docs = []
    paths = [f"{STORIES}/{slug}.json" for slug in STORY_IDS]
    with ThreadPoolExecutor(3) as pool:
        for path, item in zip(paths, pool.map(lambda p: json.loads(source_text(cache, p)), paths), strict=True):
            body = " ".join(line["pt"] for line in (item.get("lines") or item["paragraphs"]))
            docs.append(evaluation_row("stories", path, item["id"], item["level"], body, item["type"]))

    for band in ("A1", "A2"):
        path = f"{DIALOGUES}/{band.lower()}/dialogues.yaml"
        for dialogue in yaml.safe_load(source_text(cache, path))["dialogues"]:
            # Use the first acceptable reply. Exclude English cues and alternative answers.
            body = " ".join(line["them"] if "them" in line else line["answers"][0] for line in dialogue["lines"])
            docs.append(evaluation_row("dialogues", path, band + "-" + dialogue["id"], band, body, "conversation"))

    # Only extract the text field from the pinned data, never execute downloaded JS.
    pattern = r"""\{\s*id:\s*'([^']+)',\s*lvl:\s*'([^']+)',[^\n]+\n\s*text:\s*`([^`]*)`"""
    for name in ("readings.js", "readings2.js"):
        path = f"{READERS}/{name}"
        for item_id, band, text in re.findall(pattern, source_text(cache, path)):
            docs.append(evaluation_row("readers", path, item_id, band, text, "reading"))
    if len(docs) != 96 or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("External evaluation must include 33 stories, 32 dialogues and 31 readings")
    if any(d["band"] not in BANDS or not d["sentences"] for d in docs):
        raise ValueError("Empty or unlabeled evaluation item")
    return docs


def check_overlap(reference: list[dict], candidates: list[dict]) -> None:
    """Reject duplicates and near-copies across and within the new evaluation sets."""
    def shingles(row: dict) -> set[tuple[str, ...]]:
        normalized = unicodedata.normalize("NFC", " ".join(row["sentences"]).casefold())
        words = re.findall(r"\w+", normalized)
        return {tuple(words[i : i + 5]) for i in range(max(1, len(words) - 4))}

    seen = [(row["id"], shingles(row)) for row in reference]
    for row in candidates:
        sample = shingles(row)
        for item_id, previous in seen:
            if len(sample & previous) >= 0.8 * min(len(sample), len(previous)):
                raise ValueError(f"Overlapping readings: {item_id} and {row['id']}")
        seen.append((row["id"], sample))


def extract(cache: Path, *, external: bool = False, fresh: bool = False) -> list[dict]:
    with ThreadPoolExecutor(3) as pool:
        docs = [doc for group in pool.map(lambda spec: readings(cache, spec), sources()) for doc in group]
    auxiliary = dialogue_calibration(cache) + unit_dialogues(cache)
    check_overlap(docs, auxiliary)
    docs.extend(auxiliary)
    if external or fresh:
        diagnostic = external_readings(cache)
        check_overlap(docs, diagnostic)
        if fresh:
            final = fresh_readings(cache)
            check_overlap(docs + diagnostic, final)
            docs = final
        else:
            docs = diagnostic
    return featurize(docs, training=not (external or fresh))


def excerpt_features(sentences: list[dict], widths: tuple[int, ...]) -> list[dict]:
    """Sample three positions per width, without duplicating coincident windows."""
    features = []
    for width in widths:
        last = len(sentences) - width
        if last >= 0:
            for start in sorted({0, last // 2, last}):
                features.append(_aggregate_window_features(sentences[start : start + width]))
    return features


def featurize(documents: list[dict], *, training: bool = False) -> list[dict]:
    """Analyze readings independently, generating excerpt features only for training."""
    docs = [dict(document) for document in documents]
    if len({doc["digest"] for doc in docs}) != len(docs):
        raise ValueError("Duplicate reading in Portuguese training data")
    sentences = [s for doc in docs for s in doc["sentences"]]
    analyses = [
        analysis
        for start in range(0, len(sentences), 64)
        for analysis in stanza_analyses(sentences[start : start + 64], language="pt-br")
    ]
    inventory = CourseInventoryAuthoringSource.model_validate(
        {
            "course": "cefr",
            "language": "pt-br",
            "concept_sets": [],
        }
    ).compile()
    stats = _extract_sentence_stats(
        analyses,
        inventory=inventory,
        graph=ProviderGraph(inventory),
        position_map={},
        base_lang="pt",
        zipf_fn=zipf_frequency,
        scale=DEFAULT_SCALES["cefr"],
        legacy_coverage=False,
    )
    if len(stats) != len(sentences):
        raise ValueError("Sentence count mismatch")
    offset = 0
    for doc in docs:
        n = len(doc.pop("sentences"))
        doc["sentence_count"] = n
        doc["token_count"] = sum(x["tot_tok"] for x in stats[offset : offset + n])
        whole = stats[offset : offset + n]
        doc["features"] = _aggregate_window_features(whole)
        if training and not doc.get("calibration_only"):
            # Split by reading, never by excerpt. All windows inherit the split
            # of the complete text, including in the source transfer diagnostic.
            doc["excerpts"] = excerpt_features(whole, (3, 7, 10, 14))
            doc["brief"] = excerpt_features(whole, (2, 3, 4))
            doc["sentence"] = excerpt_features(whole, (1, 2))
        offset += n
    return docs


def fit_variant(samples: list[tuple[str, dict]], names: list[str], *, penalty: float) -> dict:
    x = np.array([[features[name] for name in names] for _, features in samples])
    y = np.array([BANDS.index(band) for band, _ in samples])
    mean = x.mean(0)
    std = x.std(0) + 1e-8
    # Frequency is a weak and domain-sensitive predictor on these curricula.
    # Increase its L2 penalty by scaling just its standardized input.
    if "pt_mean_zipf" in names:
        std[names.index("pt_mean_zipf")] *= 5
    weights, bias = _fit_logreg((x - mean) / std, y, n_classes=4, lam=penalty)
    return {"mean": mean.tolist(), "std": std.tolist(), "W": weights.tolist(), "b": bias.tolist()}


def fit(rows: list[dict]) -> dict:
    entry = {"n_classes": 4, "bands": BANDS, "feature_coverage": "explicit_anchors"}
    train = [r for r in rows if not r["holdout"]]
    if not train or any("dataset" in r for r in train):
        raise ValueError("Training requires graded passages from the two training sources")
    whole = [r for r in train if not r.get("calibration_only")]
    texts = [(r["band"], r["features"]) for r in whole]
    turns = list(texts)
    excerpts = [(r["band"], part) for r in whole for part in r["excerpts"]]
    brief_samples = [(r["band"], part) for r in whole for part in r["brief"]]
    sentence_samples = [(r["band"], part) for r in whole for part in r["sentence"]]
    for row in train:
        if not row.get("calibration_only"):
            continue
        # A passage contributes up to three windows of each length. Balance
        # those windows with independent conversations of both lengths.
        excerpts.extend([(row["band"], row["features"])] * 3)
        if row["calibration"] == "short":
            turns.append((row["band"], row["features"]))
        elif row["calibration"] == "brief":
            # A full reading supplies up to nine brief windows. Give each
            # independent conversational example the weight of four windows.
            brief_samples.extend([(row["band"], row["features"])] * 4)
            turns.extend([(row["band"], row["features"])] * 5)
        else:
            raise ValueError(f"Unknown calibration set for {row['id']}")
    # The longer excerpts overlap the transition to whole documents. Keep
    # this transition independent of how many tokens a long sentence has.
    short = {"length_feature": "pt_effective_sentences", "blend_range": [7, 14]}
    brief = {"length_feature": "pt_sentence_count", "blend_range": [3, 7]}
    # Whole dialogues are a poor proxy for an isolated sentence. Fit on
    # excerpts only, using the grade of their parent reading as a weak label.
    sentence = {"length_feature": "pt_sentence_count", "blend_range": [1, 4]}
    # Use conversational calibration for several terse turns. Fade it out
    # for longer sentences and for isolated lines without dialogue context.
    short_turns = {
        "length_feature": "tok_per_sent", "blend_range": [3, 8],
        "context_feature": "pt_sentence_count", "context_range": [1, 4],
    }
    for variant, base in (("core", CORE), ("zipf", ZIPF)):
        # Only whole documents have meaningful lengths. Short windows
        # instead use lexical variety and the spread of subordination.
        full_names = [*base, "pt_document_sentences"]
        names = [*base, "pt_long_word_range", "pt_subordinate_share"]
        entry["features_" + variant] = full_names
        entry[variant] = fit_variant(texts, full_names, penalty=3.0)
        for layer in (short, brief, sentence, short_turns):
            layer["features_" + variant] = names
        short[variant] = fit_variant(excerpts, names, penalty=18.0)
        brief[variant] = fit_variant(brief_samples, names, penalty=4.0)
        sentence[variant] = fit_variant(sentence_samples, names, penalty=3.0)
        short_turns[variant] = fit_variant(turns, names, penalty=6.0)
    entry["short_text"] = short
    entry["brief_text"] = brief
    entry["sentence"] = sentence
    entry["short_turns"] = short_turns
    return entry


def evaluate(rows: list[dict], bundle: dict) -> dict:
    results = {}
    for variant in ("core", "zipf"):
        for variety in ("br", "pt", "both"):
            matrix = np.zeros((4, 4), dtype=int)
            for row in rows:
                if not row["holdout"] or variety not in ("both", row["variety"]):
                    continue
                _, level, _, _ = _score_features(
                    "pt",
                    row["features"],
                    variant=variant,
                    weights_bundle=bundle,
                    scale=DEFAULT_SCALES["cefr"],
                )
                matrix[BANDS.index(row["band"]), BANDS.index(level)] += 1
            if not matrix.sum():
                continue
            distance = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
            results[f"{variety}-{variant}"] = {
                "matrix": matrix.tolist(),
                "samples": int(matrix.sum()),
                "accuracy": float(matrix.trace() / matrix.sum()),
                "balanced_accuracy": float(np.mean([
                    row[i] / row.sum() for i, row in enumerate(matrix) if row.sum()
                ])),
                "mean_absolute_band_error": float((matrix * distance).sum() / matrix.sum()),
                "adjacent": float(sum(matrix.trace(i) for i in (-1, 0, 1)) / matrix.sum()),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_DATA_DIR / "portuguese")
    parser.add_argument("--write", action="store_true", help="Update only the Portuguese coefficients.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--external", action="store_true", help="Evaluate the first three diagnostic curricula.")
    group.add_argument("--fresh", action="store_true", help="Evaluate the second three diagnostic curricula.")
    args = parser.parse_args()
    if args.external or args.fresh:
        if args.write:
            parser.error("Cannot train on external data")
        bundle = json.loads(DEFAULT_OUTPUT.read_text())
        prefix = "fresh" if args.fresh else "external"
        rows = extract(args.cache, external=args.external, fresh=args.fresh)
        report = evaluate(rows, bundle)
        for source in sorted({r["dataset"] for r in rows}):
            subset = [row for row in rows if row["dataset"] == source]
            results = evaluate(subset, bundle)
            for variant in ("core", "zipf"):
                report[f"{source}-{variant}"] = results[f"both-{variant}"]
        (args.cache / f"{prefix}_features.json").write_text(json.dumps(rows, indent=2))
        (args.cache / f"{prefix}_evaluation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
        return
    rows = extract(args.cache)
    (args.cache / "features.json").write_text(json.dumps(rows, indent=2))
    bundle = json.loads(DEFAULT_OUTPUT.read_text())
    bundle["per_lang"]["pt"] = fit(rows)
    report = evaluate(rows, bundle)
    # Stress-test transfer between the two original reading curricula.
    # Omit the auxiliary dialogues from both sides in these diagnostics.
    for variety in ("br", "pt"):
        split = [dict(row, holdout=row["variety"] == variety) for row in rows if not row.get("calibration_only")]
        cross = evaluate(split, {**bundle, "per_lang": {"pt": fit(split)}})
        for variant in ("core", "zipf"):
            report[f"unseen-source-{variety}-{variant}"] = cross[f"{variety}-{variant}"]
    print(json.dumps(report))
    (args.cache / "evaluation.json").write_text(json.dumps(report, indent=2))
    if args.write:
        DEFAULT_OUTPUT.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
