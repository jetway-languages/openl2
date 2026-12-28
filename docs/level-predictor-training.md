# Training the Level Predictor

OpenL2's difficulty predictor ([`src/openl2/courses/level_predictor.py`](../src/openl2/courses/level_predictor.py)) scores passages and transcripts on OpenL2's canonical **`0.0–100.0` proficiency scale**, then maps that score onto **any** course or framework's levels—CEFR (`A1–C2`), JLPT (`N5–N1`), HSK (`1–9`), or custom `proficiency_range` bands defined in `level.yaml` ([`src/openl2/courses/proficiency_scale.py`](../src/openl2/courses/proficiency_scale.py)).

Pre-trained per-language weights live in [`src/openl2/courses/data/level_weights.json`](../src/openl2/courses/data/level_weights.json) and currently include models for `en`, `de`, `fr`, `nl`, `it`, `pt` (CEFR bands `A1–B2+`) and `ja` (JLPT bands `N5–N1`).

Raw third-party training corpora are **not** committed to git. Use [`scripts/train_cefr_level_model.py`](../scripts/train_cefr_level_model.py) to download CEFR corpora locally and reproduce or retrain weights whenever a course's inventory or task progression changes.

## How framework-agnostic scoring works

1. **Extract proficiency-scale features:** Every lexical Concept and grammatical Skill matched in a passage is mapped to its position on the `0–100` proficiency scale (using the course's `proficiency_range` or framework defaults), rather than hardcoding CEFR level names.
2. **Predict a `0–100` score:** Per-language calibrated multinomial logistic regression weights produce band probabilities and an expected `0–100` score using each model's `class_midpoints` (for example, `[10, 30, 50, 70]` for CEFR `A1–B2+` or `[10.0, 27.5, 45.0, 65.0, 83.5]` for JLPT `N5–N1`).
3. **Map to any target framework:** At inference time, the `0–100` score maps cleanly onto whatever framework or custom level bands the target course declares.

## Datasets (UniversalCEFR)

The following models train on passages from the open [UniversalCEFR](https://huggingface.co/UniversalCEFR) collection on HuggingFace:

| Language | HuggingFace Dataset | File | Passages | Bands Trained | License |
| --- | --- | --- | ---: | --- | --- |
| English (`en`) | `UniversalCEFR/elg_cefr_en` | `elg-cefr-en.json` | 712 | A1, A2, B1, B2+ | CC BY-NC-SA 4.0 |
| German (`de`) | `UniversalCEFR/elg_cefr_de` | `elg-cefr-de.json` | 509 | A1, A2, B1, B2+ | CC BY-NC-SA 4.0 |
| French (`fr`) | `UniversalCEFR/kwiqiz_fr` + `UniversalCEFR/readme_fr` | `kwiziq-fr.json`, `readme_fr.json` | 344 + 1,669 | A1, A2, B1, B2+ | CC BY-NC 4.0 / CC BY-SA-NC 4.0 |
| Dutch (`nl`) | `UniversalCEFR/elg_cefr_nl` | `elg-cefr-nl.json` | 3,596 | A1, A2, B1, B2+ | CC BY-NC-SA 4.0 |
| Italian (`it`) | `UniversalCEFR/merlin_it` | `merlin-it.json` | 813 | A1, A2, B1 | CC BY-SA 4.0 |
| Spanish candidate (`es`) | [`UniversalCEFR/kwiqiz_es`](https://huggingface.co/datasets/UniversalCEFR/kwiqiz_es) | `kwiziq-es.json` | 206 before filtering | A1, A2, B1, B2+ | CC BY-NC 4.0 |

> **License note:** The ELG, Kwiziq, and ReadMe-FR subsets carry non-commercial
> (`NC`) Creative Commons licenses. Raw datasets are downloaded into
> `openl2/.openl2/cefr_training_data/` (gitignored) and must not be committed.

## Prerequisites

- `numpy` (required for `--train`)
- `stanza` and `wordfreq` (required for `--extract`)
- Stanza models for the target languages (downloaded automatically on first run)

## Reproducing or Retraining the Weights

From the `openl2/` directory:

```bash
# 1. Full pipeline: download -> extract features -> train & overwrite weights
PYTHONPATH=src python scripts/train_cefr_level_model.py --all
```

You can also run each stage independently:

```bash
# Download UniversalCEFR JSON files into .openl2/cefr_training_data/
PYTHONPATH=src python scripts/train_cefr_level_model.py --download

# Run Stanza + OpenL2 open-world analysis to cache per-language feature vectors
PYTHONPATH=src python scripts/train_cefr_level_model.py --extract

# Run 5-fold stratified CV and write src/openl2/courses/data/level_weights.json
PYTHONPATH=src python scripts/train_cefr_level_model.py --train
```

To test on a subset of languages or write to an alternate output file:

```bash
PYTHONPATH=src python scripts/train_cefr_level_model.py \
  --download --extract --train \
  --languages en de \
  --output /tmp/level_weights.json
```

## Portuguese reading model

Run the Portuguese trainer separately from the UniversalCEFR pipeline. Install
NumPy, Stanza 1.15.1 and `wordfreq` 3.1.1 for training. Set
`STANZA_RESOURCES_DIR` to the directory containing `resources.json` and
the `pt` resources for tokenization, multiword tokens, POS, lemmas and
dependencies. Both Portuguese varieties use the same parser. Scoring
uses the core coefficients when `wordfreq` is unavailable.

```bash
PYTHONPATH=src python scripts/train_portuguese_cefr.py
# Add --write to replace the pt entry in the bundled weights.
PYTHONPATH=src python scripts/train_portuguese_cefr.py --external
PYTHONPATH=src python scripts/train_portuguese_cefr.py --fresh
openl2 estimate-level courses/cefr/pt-br example.txt --json
```

[The trainer](../scripts/train_portuguese_cefr.py) pins two sets of graded readings,
[Brazilian stories](https://github.com/zhangerbocker/learn-portuguese-app/tree/5d94ec54498831abb0c5421de57df34ce9d97c9b/data/drafts/stories)
and [Azulejo readings](https://github.com/beango2025/azulejo/tree/e9ea6c386eec46e39f408ad7270fadf94ea99d11/content).
The labels reflect each curriculum. They have no independent exam calibration.
The Brazilian set includes drafts. Only B2 readings represent the B2+ class.
The trainer keeps raw data, feature rows with IDs and hashes, and confusion
matrices under `.openl2/cefr_training_data/portuguese/`.

The classifier uses sentence length, subordinate clauses, word length, tense,
mood and moving-average type-token ratio. It blends whole-text predictions
with estimates for short passages, single sentences and exchanges with
several short turns. The optional model adds two lexical frequency features.
Course coverage is reported separately and does not drive the Portuguese
score. Transcript scores measure textual difficulty. The profiler reports
observed timing when usable and leaves speech difficulty unset.

The split reserves odd zero-based reading indices within each file and two
whole Brazilian topics (time and family). This leaves 121 training readings,
57 short calibration dialogues and 127 test readings. To test generalization,
`--external` and `--fresh` score separate curricula against the saved weights.
Neither option trains the model.

The bundled fit used the local Stanza package `local_br_9d2f15fe90f9`,
trained with UD Portuguese Bosque and Porttinari, morphological lexicons
and generated examples. The package name identifies the first 12 hex
digits of the SHA-256 of its weights manifest. These parser weights are
separate from the CEFR coefficients and are not in the repository. With
other Stanza resources, including the standard Portuguese download, rerun
feature extraction and evaluation before comparing results. The table
shows exact agreement with the four curriculum labels.

| Test set | Texts | Core | With frequency |
| --- | ---: | ---: | ---: |
| Both sources | 127 | 92.9% | 92.9% |
| Brazilian | 72 | 87.5% | 87.5% |
| European | 55 | 100.0% | 100.0% |
| Brazilian source withheld | 128 | 73.4% | 73.4% |
| European source withheld | 120 | 86.7% | 86.7% |
| External curricula | 96 | 66.7% | 67.7% |
| Second external set | 213 | 67.6% | 69.0% |

The first three rows share sources with the training data. In the two
source-withheld runs, the classifier trains on the other reading source
alone, without the calibration dialogues. Use the external rows to gauge
transfer. Short conversations can score too low even when the situation
requires sustained negotiation or inference. Review the task demands
separately before assigning a learner level.

## Spanish research candidate

Run `PYTHONPATH=src python scripts/train_cefr_level_model.py --all --languages es`.
This uses Spanish Stanza parses and the Mexican Spanish course inventory. It
fits on Kwiziq documents and evaluates on the entire [HablaCultura publisher
holdout](https://huggingface.co/datasets/UniversalCEFR/hablacultura_es). The
HablaCultura sample contains A2–C1 and has no A1 support. B2 and C1 are grouped
into the B2+ prediction band. Repeated text counts once, ambiguous duplicate
labels are discarded, and any passage with invalid parser spans is reported and
excluded in full.

Use `--spanish-holdout` once per additional source during extraction. Passages
must have an A1–C2 prefix, for example `a1-title.txt`. Those sources are used only
for evaluation. Output defaults to `cefr_spanish_candidate.json` and
`cefr_spanish_candidate.evaluation.json` in the local data directory. The report
includes per-band recall, confusion matrices, calibration error and comparisons
against majority and length-and-frequency baselines.

The datasets carry non-commercial licenses. Credit Vásquez-Rodríguez et al.'s
[Spanish readability benchmark](https://aclanthology.org/2022.tsar-1.18/) and
the UniversalCEFR transformations.

## Model & Features

For each language, the training pipeline fits two standardized, class-balanced, L2-regularized multinomial logistic regression models (`lam=3.0`, `lr=0.2`, `steps=600`):

- **`core` (19 features, zero optional dependencies at inference):**
  - Open-world lexical coverage & proficiency-band distribution: `oov_non_propn`, `lex_0_20_pct`, `lex_20_40_pct`
  - Continuous proficiency-scale task-position percentiles: `skill_pos_mean`, `skill_pos_p75`, `skill_pos_p90`, `skill_pos_p95`, `lex_pos_mean`, `lex_pos_p90`
  - Banded skill density per 100 tokens: `sk_0_10_100`, `sk_10_20_100`, `sk_20_30_100`, `sk_30_40_100`, `sk_40_60_100`
  - Structural complexity: `unx_100`, `zero_edge_pct`, `tok_per_sent`, `subord_per_sent`, `avg_word_len`
- **`zipf` (23 features, used automatically when `wordfreq` is installed):**
  - All 19 `core` features plus `oov_mid_freq_pct`, `oov_low_freq_pct`, `p10_content_zipf`, and `mean_content_zipf`.

Training calls the same `_extract_sentence_stats` and `_aggregate_window_features` helpers used at inference time in `level_predictor.py`, keeping training and inference features identical.
