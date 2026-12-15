# Mandarin Chinese · HSK 1–6

In [Level 1](1/overview.md), a classmate asks when you’re free. You agree
to meet at three. Later, rain spoils a plan to go to the cinema and you
suggest watching TV at home. In [Level 6](6/overview.md), a city paper
wants to know whether a bus still has passengers. You have interviews
from a subway station and an account from workers on an early shift.
What can you publish, and what still needs checking?

Each task has a Core lesson. Learners meet each target in an example and
practise recalling it in a different sentence. A conversation, message,
recording or passage gives them a reason to use what they know. The
[grammar guide](grammar_spine.md) follows some of those patterns through the
six levels.

## What the course covers

The first three levels have a teaching target for each of the first 1,000
vocabulary entries in the syllabus. **141 depend on optional vocabulary
packs.** Someone following only the main sequence will miss those lessons.

Levels 4–6 develop the communication skills in each level’s
`level.yaml`. Their 87 tasks select vocabulary to support that work.
They leave 3,861 of the 4,400 additional syllabus entries without a matching
primary target. Allow for that gap when planning exam preparation.

| Course | Tasks | Packs | New syllabus entries | Target at this level | Taught earlier | No match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [HSK 1](1/overview.md) | 48 | 4 | [300](1/vocab.md) | 300 | 0 | 0 |
| [HSK 2](2/overview.md) | 32 | 3 | [200](2/vocab.md) | 197 | 3 | 0 |
| [HSK 3](3/overview.md) | 66 | 20 | [500](3/vocab.md) | 493 | 7 | 0 |
| [HSK 4](4/overview.md) | 31 | 0 | [1,000](4/vocab.md) | 186 | 13 | 801 |
| [HSK 5](5/overview.md) | 34 | 0 | [1,600](5/vocab.md) | 193 | 13 | 1,394 |
| [HSK 6](6/overview.md) | 22 | 0 | [1,800](6/vocab.md) | 123 | 11 | 1,666 |

The vocabulary links take you to the teaching locations. Counts use the
printed row in the syllabus. For example, the two rows written 站 mean
“station” and “stand”. A lesson teaching the noun can account for just
one of them. Some words are part of a larger pattern. Learners meet 一边
in 一边…一边… when describing actions that happen together.

A match identifies where to look. Check the examples and the later tasks
before drawing conclusions about a particular meaning or skill. See
[coverage limits](GAPS.md) for the distinction between vocabulary, character
recognition and exam performance.

## Source

Use the [November 2025 HSK examination syllabus (PDF)](https://download.chinesetest.cn/newhsk-site/Syllabus/H_DG_1110.pdf).
Its vocabulary tables for Levels 1–6 run from PDF pages 80 to 214.
The `level.yaml` files condense the task areas into outcomes for authors.
The course includes examples of speaking, reading, listening and writing.
Their order follows the needs of the task. A learner can practise hearing a
price and asking for a cheaper option in a single spoken exchange.

## Check vocabulary placement

Download the syllabus from the link above. From the repository root, use an
environment with OpenL2 and `pypdf` installed. Pass the path to your local PDF.

```sh
python scripts/audit_hsk_vocabulary.py H_DG_1110.pdf > /tmp/hsk-placements.tsv
python scripts/audit_hsk_vocabulary.py H_DG_1110.pdf --level 1 --level 2 --level 3 --require-by-level --gaps
python scripts/audit_hsk_vocabulary.py H_DG_1110.pdf --level 3 --tasks-only --gaps
python scripts/audit_hsk_vocabulary.py H_DG_1110.pdf --level 4 --level 5 --level 6 --gaps
```

The first command writes one row per entry, with pinyin, the earliest teaching
level, task or pack position, Concept ID and file name. The second fails if
any of the first 1,000 entries is missing or taught late. The third shows
what learners miss at Level 3 if they skip packs. The last lists upper-level
entries to investigate. Check homographs and phrases before treating an
unmatched row as a word to add. The [script](../../scripts/audit_hsk_vocabulary.py)
uses explicit row assignments for ambiguous forms.

## Extend a level

1. Choose a [level outcome](4/level.yaml) and find the first place a learner
   has to make the decision you want to teach. Check what they can already
   say and understand by then.
2. Inspect the [Mandarin library](../../libraries/zh-cn/). Check the
   reading and sense before reusing a Concept. Give a new target one
   teaching home. Keep anything needed for a later task in the main sequence.
3. Use the [authoring tools](../../docs/authoring-a-course.md) to prepare
   the change. Read the rendered Core examples, the proposed blanks and the
   full [integrative lesson](../../docs/choosing-integrative-lessons.md).
   Try answering using only the information available on that turn.
4. Review affected tasks, packs and outcomes using the
   [quality guide](../../docs/quality-and-review.md). Check the vocabulary
   links whenever teaching order changes. Run the full course check after
   saving the reviews.

```sh
openl2 validate courses/hsk --scope all --require-audit
```
