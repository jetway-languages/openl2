# Japanese · JLPT N5–N1

In [N5](n5/tasks/point-out-objects-and-places.yaml), the clerk picks up a
book and asks “この本ですか。” You confirm it’s the red one and buy it.
In [N1](n1/tasks/decide-what-a-news-report-can-claim.yaml), a
headline claims that more people are reading. You compare the survey with a
researcher’s comments, then rewrite the story to say exactly what increased.

## Following the course

Each task starts with a Core lesson. You meet a word or pattern in context,
then recall it in another sentence. The [grammar guide](grammar_spine.md)
follows a few of these patterns across levels.

| Level | Tasks | Optional packs | One task you’ll work through |
| --- | ---: | ---: | --- |
| [N5](n5/tasks.yaml) | 76 | 37 | [Read a study group notice](n5/tasks/ask-directions-and-nearby-places.yaml) and correct a visitor who has the wrong teacher for the evening session. |
| [N4](n4/tasks.yaml) | 50 | 58 | [Choose a train](n4/tasks/compare-options-and-plan-a-trip.yaml) when your friend’s flight arrives too late for the one you suggested. |
| [N3](n3/tasks.yaml) | 32 | 0 | [Check a report about missing bicycles](n3/tasks/report-news-and-draw-strong-conclusions.yaml) and tell an editor which facts belong in the headline. |
| [N2](n2/tasks.yaml) | 14 | 3 | [Negotiate a delivery](n2/tasks/decline-requests-and-submit-formal-proposals.yaml) and put the quantities and dates in writing. |
| [N1](n1/tasks.yaml) | 20 | 5 | [Reopen a decision about the last bus](n1/tasks/weigh-tradeoffs-and-necessity.yaml) when the committee learns which nights are busiest. |

At N5, 64 of the 76 tasks include a guided conversation. Each turn
provides a cue. In N4 you also start role plays, where you decide how
to reach a goal as the conversation unfolds. By N1, 16 of the 20 tasks ask
you to write in Japanese.

The 192 tasks teach 1,073 vocabulary items, 28 expressions and 148 grammar
targets. The 103 optional packs teach another 582 vocabulary items.
Try [Household mishaps and fixes](n4/vocab_packs/household-mishaps-and-fixes.yaml)
to practise the difference between breaking something (壊す) and something
breaking (壊れる). You can skip the pack and continue with the next task.

## What the levels mean

The lessons use Japanese script from the start, with instructions in English.
Some phrases simply set the scene. When the clerk greets you with
いらっしゃいませ, you can respond by asking the price of the book.

If you’re preparing for the exam, plan separate time for kana, kanji and
timed practice. The 14 N2 tasks and 20 N1 tasks sample a few kinds of
advanced Japanese. You’ll need wider reading and listening at both levels.

Each `level.yaml` places the material on OpenL2’s 0–100 difficulty scale.
Completing a level doesn’t predict an exam score.
A CEFR reference on a passing JLPT score report depends on the exam level
and total score. It covers language knowledge, reading and listening.
Speaking, writing and interaction fall outside that reference. See the
[Japan Foundation’s explanation](https://www.jpf.go.jp/e/project/japanese/teach/tsushin/news/202601.html).

## Sources and checks

The course draws on the JF Standard, Japan’s Reference Framework for
Japanese Language Education and the JLPT Can-do Self-Evaluation List.
[OpenJLPT](https://github.com/evanclan/OpenJLPT)
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) provided
a cross-check for vocabulary and grammar. The [Japanese library](../../libraries/ja-jp/)
defines the words, expressions and patterns used here.

From the repository root, inspect teaching coverage and check the course
against its saved reviews. Here the 582 items listed as `not scheduled`
belong to the optional packs.

```sh
openl2 course progress courses/jlpt
openl2 validate courses/jlpt --scope all --require-audit
```
