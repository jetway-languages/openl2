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

The Korean library uses Stanza’s default Korean package (KAIST). Install the
Korean models in the environment that runs OpenL2.

```bash
python -c "import stanza; stanza.download('ko', processors='tokenize,pos,lemma,depparse')"
openl2 analyze-text courses/topik/1 "저는 물을 마셔요." --analyzer stanza --json
```

A token such as **물을** has the lemma **물+을**. The passage report can
look up **물** while a grammar pattern tests the full lemma for the object
particle. KAIST labels **수영장에** as an adverbial word. Its XPOS tags
(`ncn+jca`) identify **수영장** as a noun. Dictionary lookup uses that
information and preserves compounds such as **전화번호** in **전화+번호+만**.
All grammar matchers still see the original words, tags and dependencies.

An ending alone can admit several readings. For **만나서**,
check whether the second event follows the meeting or describes a reaction
to it before selecting a meaning in an authored example.

KAIST sometimes leaves the past marker inside a syllable. For example,
**갔어요** can contain **가+ㅆ** in the lemma, while **줬어요** can start with
**줬**. The fallback in the past and present patterns tests a single written
syllable immediately before the ending. In precomposed Hangul it covers every
onset with ㅏ, ㅐ, ㅓ, ㅔ, ㅕ, ㅘ, ㅙ or ㅝ and final ㅆ, except **겠**.
This also keeps present **있어요** out of the past tense. Check contractions
against both the past and present readings when changing either pattern.

Some counters need a sense before the number system can be identified.
For **몇 분만 기다리세요**, the time sense of **분** supplies
`counter_series=sino`. In **두 분이 오셨어요**, **분** counts people.
When testing a matcher with lexical features, pass the selected reference
on the whole token (**분만** or **분이**). A range covering just **분** does
not supply a feature to the longer token. Check the raw parse separately
to see which readings are possible without that information.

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
