# Analyze text & difficulty

Because OpenL2 language libraries pair lexical entries with Universal Dependencies (UD) grammar patterns, you can analyze real-world sentences, dialogues, or transcripts **deterministically** against any language library and course progression.

## Prerequisites

Install the optional `analysis` extra:

```bash
python -m pip install -e ".[analysis]"
```

## Profile a passage against a course

`openl2 analyze-text` parses a passage, matches lexical Concepts and grammatical Skills against the library, and scores readiness across every level in the course:

```bash
# Emit an interactive HTML report across all levels of CEFR German
openl2 analyze-text courses/cefr/de "Ich hatte gestern einen Termin in Berlin..." --html report.html

# Estimate CEFR difficulty band and diagnostic features
openl2 estimate-level --help
```

Each report shows:
- **Readiness per level** (A1, A2, B1, …) with an interactive checkpoint switcher
- **Matched words and grammatical Skills** grouped by the level where they are introduced, with human-readable labels and UD bindings
- **Unseen vocabulary** outside the inventory, alongside a calibrated level estimate

This lets learning apps recommend authentic reading and listening material right at a learner's edge (*i+1*) without relying on inconsistent LLM guesses.

## Analyze Korean

For local Korean parsing, install the Korean spaCy model and Kiwi in a parser
environment. These commands use the versions tested with the TOPIK course.

```bash
python3.12 -m venv .venv-ko
export OPENL2_SPACY_PYTHON="$PWD/.venv-ko/bin/python"
"$OPENL2_SPACY_PYTHON" -m pip install spacy==3.8.21 kiwipiepy==0.26.0
"$OPENL2_SPACY_PYTHON" -m spacy download ko_core_news_sm
openl2 analyze-text courses/topik/3 "오늘은 공부할 수 있어요." --analyzer spacy --json
```

OpenL2 automatically uses Kiwi when it is installed with spaCy. To run it
separately, set `OPENL2_KIWI_PYTHON` to its Python executable. Without Kiwi
the analyzer uses the available token, lemma and tag evidence. An explicitly
configured Kiwi interpreter must work.

Korean analysis and TOPIK audits use Kiwi's CoNg model with
`load_multi_dict=False`. Skipping the supplementary dictionary of multiword
names reduces memory use and helps keep readings within individual spaCy
tokens. OpenL2 supplies two readings of `계세요` so Kiwi can use context
to distinguish the verb in `집에 계세요` from the auxiliary in `일하고 계세요`.
New analyses record the dictionary setting and local lexicon version.
Use `--analyzer spacy` to reparse a passage that already has saved analysis.

The report records exact lexical spans in `lexical_occurrences`. For example,
the `수` in `공부할 수 있어요` belongs to the grammar construction.
If the inventory teaches only `공부`, `derived_words` identifies that noun
inside `공부할`. A base alone gives no preparation credit for the derived
predicate. The `word_endings` list records the final particle or ending on
each analyzed word, including forms whose meaning remains unclear.
When multiple uses of a form compete and context is inconclusive,
`ambiguous_skills` lists the alternatives separately from matched skills.
Offsets count Unicode characters from zero and exclude the end position.

## Check subject agreement

Use `effective_person_number` when a form accepts particular combinations
of person and number. For example, English *are* takes *we*, *you* or
*they*. A pronoun role can use
`<PRON, effective_person_number=1Plur|2Sing|2Plur|2|3Plur>`. Separate
lists of people and numbers would also admit *I* and *she*. The value
`2` accepts second person when the analyzer leaves number unspecified.
Include a partial value only when the missing feature cannot change the
choice of form. Check a singular noun, a coordinated subject and a
counterexample against the exported pattern.

## Live sample reports

Each report below was generated directly with `openl2 analyze-text --html` across OpenL2's open courses and language libraries:

| Language | Sample passage | Highlights | Report |
| --- | --- | --- | --- |
| **German** | Past-tense work narrative (**CEFR A1–B1**) | 100% recognized · A1 61% → A2 100% · 0 unexplained edges | [View German report →](/sites/demos/analysis/german-a1-narrative.html) |
| **Italian** | Evening plans story (**CEFR A1–B1**) | 100% recognized · A1 80% → A2 100% · 0 unexplained edges | [View Italian report →](/sites/demos/analysis/italian-a1-story.html) |
| **French** | Weekend journal (**CEFR A1–B1**) | 100% recognized · A1 73% → A2 100% · 0 unexplained edges | [View French report →](/sites/demos/analysis/french-a1-journal.html) |
| **Spanish** | Neighborhood & commute (**CEFR A1–B1**) | 95% recognized · multi-level skills spanning A1, A2, and B1 | [View Spanish report →](/sites/demos/analysis/spanish-a1-b1-passage.html) |
| **Mandarin Chinese** | Community news passage (**HSK 1–6**) | 96% recognized · vocabulary progression across HSK 1–6 | [View Mandarin report →](/sites/demos/analysis/mandarin-hsk-news.html) |
| **English** | Community garden (**CEFR A1–B2**) | 98% recognized · A1 72% → A2 98% · clause-linking skills | [View English report →](/sites/demos/analysis/english-a1-garden.html) |

See [Training the Level Predictor](level-predictor-training.md) for how OpenL2 trains and calibrates its framework-agnostic `0–100` difficulty estimator.
