"""Fit the Korean TOPIK 1-4 difficulty model from saved Stanza KAIST analyses.

Run from the repository root:

    PYTHONPATH=src python scripts/train_korean_topik.py
    PYTHONPATH=src python scripts/train_korean_topik.py --write
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from train_cefr_level_model import DEFAULT_OUTPUT, _fit_logreg

from openl2.courses.construction_providers import ProviderGraph
from openl2.courses.context import resolve_course_contexts
from openl2.courses.level_predictor import (
    _aggregate_window_features,
    _extract_sentence_stats,
    _get_zipf_fn,
    build_curriculum_position_map,
)
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from openl2.courses.proficiency_scale import DEFAULT_SCALES
from openl2.courses.task_material_text import resolve_task_material_text_fields

BANDS = ("TOPIK 1", "TOPIK 2", "TOPIK 3", "TOPIK 4")
CLASS_MIDPOINTS = [10.0, 30.0, 50.0, 70.0]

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
]
FEATURES_ZIPF = FEATURES_CORE + [
    "oov_mid_freq_pct",
    "oov_low_freq_pct",
    "p10_content_zipf",
    "mean_content_zipf",
]


def _plain(text: str | None, annotated: str | None) -> str:
    if annotated is not None:
        return resolve_task_material_text_fields(text, annotated, context="topik-train").plain_text.strip()
    return (text or "").strip()


def _load_predictions(course_dir: Path) -> dict[str, LinguisticAnalysis]:
    by_text: dict[str, LinguisticAnalysis] = {}
    pred_path = course_dir / "analysis" / "predictions.jsonl"
    with pred_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            an = LinguisticAnalysis.model_validate(row["analysis"])
            by_text[an.text.strip()] = an
    return by_text


def _collect_task_passages(course_dir: Path, preds: dict[str, LinguisticAnalysis]) -> list[tuple[int, str, list[LinguisticAnalysis]]]:
    """Collect one multi-sentence passage per reading/listening/integrative lesson grouped by task."""
    samples: list[tuple[int, str, list[LinguisticAnalysis]]] = []
    for lvl_idx, lvl in enumerate(("1", "2", "3", "4")):
        tasks_dir = course_dir / lvl / "tasks"
        for task_file in sorted(tasks_dir.glob("*.yaml")):
            doc = yaml.safe_load(task_file.read_text(encoding="utf-8")) or {}
            task_id = str(doc.get("task") or task_file.stem)
            for lesson in doc.get("lessons", []):
                ltype = lesson.get("type")
                texts: list[str] = []
                if ltype == "reading":
                    passage = lesson.get("passage") or {}
                    p = _plain(passage.get("text"), passage.get("annotated_text"))
                    if p:
                        texts.append(p)
                elif ltype == "listening":
                    for cue in lesson.get("cues", []):
                        c = _plain(cue.get("text"), cue.get("annotated_text"))
                        if c:
                            texts.append(c)
                elif ltype in {"perform", "role_play"}:
                    turns = lesson.get("turns") or (lesson.get("example_scenario") or {}).get("turns") or []
                    for turn in turns:
                        t = _plain(turn.get("text"), turn.get("annotated_text"))
                        if t:
                            texts.append(t)
                analyses = [preds[t] for t in texts if t in preds]
                if len(analyses) >= 1 and sum(len(a.tokens) for a in analyses) >= 8:
                    samples.append((lvl_idx, f"{task_id}:{ltype}", analyses))
    return samples


def _fit_variant(X: np.ndarray, y: np.ndarray, *, n_classes: int, lam: float) -> dict:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Z = (X - mean) / std
    W, b = _fit_logreg(Z, y, n_classes=n_classes, lam=lam)
    return {
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "W": [[round(float(v), 6) for v in row] for row in W],
        "b": [round(float(v), 6) for v in b],
    }


def _stratified_cv_metrics(
    X: np.ndarray,
    y: np.ndarray,
    task_groups: list[str],
    *,
    n_classes: int,
    lam: float,
    folds: int = 5,
) -> tuple[float, float, float, list[float]]:
    """5-fold task-grouped stratified CV so no task leaks across train and validation."""
    by_class: dict[int, list[str]] = defaultdict(list)
    seen_groups: set[tuple[int, str]] = set()
    for yi, grp in zip(y, task_groups, strict=True):
        key = (int(yi), grp)
        if key not in seen_groups:
            seen_groups.add(key)
            by_class[int(yi)].append(grp)
    group_fold: dict[str, int] = {}
    for cls, grps in sorted(by_class.items()):
        for idx, grp in enumerate(sorted(grps)):
            group_fold[grp] = idx % folds

    preds = np.zeros(len(y), dtype=int)
    scores = np.zeros(len(y), dtype=float)
    for f in range(folds):
        val_mask = np.array([group_fold[g] == f for g in task_groups], dtype=bool)
        tr_mask = ~val_mask
        model = _fit_variant(X[tr_mask], y[tr_mask], n_classes=n_classes, lam=lam)
        mean = np.array(model["mean"], dtype=float)
        std = np.array(model["std"], dtype=float)
        W = np.array(model["W"], dtype=float)
        b = np.array(model["b"], dtype=float)
        Z = (X[val_mask] - mean) / std
        logits = Z @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        preds[val_mask] = probs.argmax(axis=1)
        scores[val_mask] = probs @ np.array(CLASS_MIDPOINTS[:n_classes], dtype=float)

    exact = float((preds == y).mean())
    within_one = float((np.abs(preds - y) <= 1).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        f1s.append((2 * tp) / max(1, 2 * tp + fp + fn))
    macro_f1 = float(sum(f1s) / len(f1s))
    per_band_mean = [round(float(scores[y == c].mean()), 1) for c in range(n_classes)]
    return exact, within_one, macro_f1, per_band_mean


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Korean TOPIK 1-4 level predictor weights.")
    parser.add_argument("--write", action="store_true", help="Write the ko entry to level_weights.json.")
    parser.add_argument("--lam", type=float, default=3.0, help="L2 regularization lambda for multinomial logreg.")
    args = parser.parse_args()

    course_dir = Path("courses/topik")
    contexts = resolve_course_contexts(course_dir)
    scale = DEFAULT_SCALES["topik"]
    top_ctx = contexts[-1]
    inv = top_ctx.target_inventory
    graph = ProviderGraph(inv, top_ctx.level)
    pos_map = build_curriculum_position_map(contexts, scale=scale)
    zipf_fn = _get_zipf_fn(True)

    preds = _load_predictions(course_dir)
    samples = _collect_task_passages(course_dir, preds)
    print(f"Loaded {len(preds)} cached KAIST analyses -> {len(samples)} lesson passages across TOPIK 1-4")

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    groups: list[str] = []
    for lvl_idx, sample_id, analyses in samples:
        stats = _extract_sentence_stats(
            analyses,
            inventory=inv,
            graph=graph,
            position_map=pos_map,
            base_lang="ko",
            zipf_fn=zipf_fn,
            scale=scale,
            top_level=top_ctx.level,
            legacy_coverage=False,
        )
        feats = _aggregate_window_features(stats)
        rows.append(feats)
        labels.append(lvl_idx)
        groups.append(sample_id.split(":", 1)[0])

    y = np.array(labels, dtype=int)
    for c in range(len(BANDS)):
        print(f"  {BANDS[c]}: {int((y == c).sum())} passages")

    entry: dict = {
        "n_classes": len(BANDS),
        "feature_coverage": "explicit_anchors",
        "bands": list(BANDS),
        "class_midpoints": list(CLASS_MIDPOINTS),
        "features_core": list(FEATURES_CORE),
        "features_zipf": list(FEATURES_ZIPF),
    }
    for variant, feat_names in (("core", FEATURES_CORE), ("zipf", FEATURES_ZIPF)):
        X = np.array([[r.get(k, 0.0) for k in feat_names] for r in rows], dtype=float)
        exact, w1, mf1, band_means = _stratified_cv_metrics(
            X, y, groups, n_classes=len(BANDS), lam=args.lam
        )
        print(
            f"[{variant:4s}] 5-fold task-grouped CV: exact={exact*100:.1f}%, "
            f"+/-1={w1*100:.1f}%, macro-F1={mf1*100:.1f}%, band_means={band_means}"
        )
        entry[variant] = _fit_variant(X, y, n_classes=len(BANDS), lam=args.lam)

    if args.write:
        bundle = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
        bundle["per_lang"]["ko"] = entry
        DEFAULT_OUTPUT.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote ko model to {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
