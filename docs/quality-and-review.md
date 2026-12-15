# Quality and review

Valid YAML does not guarantee good language teaching. OpenL2 separates quality into four layers so structural bugs are caught immediately and pedagogical judgment is tracked explicitly.

## The four quality layers

| Layer | What it checks | How it runs |
| --- | --- | --- |
| **Authoring validation** | Valid fields, identities, references, and ownership. | Automatically before MCP edits are saved. |
| **Source validation** | File layout, prerequisite/introduction order, closed-class dose caps, annotations, cross-level consistency, persisted audit findings, and audit freshness (`WARN` by default; `ERROR` with `--require-audit`). | **CLI:** `openl2 validate <path> [--require-audit]` · **MCP:** `check_course_health` |
| **Publication readiness** | Completeness and audit freshness gates (every Task target has a teaching Lesson; exercises are present when `exercise_source: course`; all `task` and `vocab_pack` semantic walkthrough audits are fresh with no unresolved `error` findings). | [Publishing checks](export-and-publish.md) · **MCP:** `check_course_health` |
| **Semantic audit** | Holistic pedagogical quality: rendered task walkthroughs, dialogue naturalness and conversational entry/closure, explanation clarity, level fit, and transfer readiness. | **CLI:** prepare packets (`openl2 audit`) · **MCP:** `prepare_audit_checks` + `submit_audit_results` |

## CLI validation

```bash
# Validate an entire course (warns on unchecked/stale task or vocab_pack audits)
openl2 validate courses/cefr/en

# Enforce fresh semantic walkthrough audits as a CI gate
openl2 validate courses/cefr/en --require-audit

# Validate only task files in one level
openl2 validate courses/cefr/en/a1 --only tasks
```

### Repeated previews

OpenL2 reuses grammar matches and annotation checks within a running process.
If you start a fresh CLI process for each edit, you can share those results
across runs. Set the directory before starting OpenL2.

```bash
export OPENL2_COMPILER_CACHE_DIR="$PWD/.cache/openl2-compiler"
```

OpenL2 creates a disposable SQLite database named `openl2-compiler.sqlite3`
in that directory. The first run fills it. Later runs can reuse unchanged
work. A new database can grow to 512 MiB before OpenL2 recycles space.
SQLite also uses temporary files while the cache is open.
If OpenL2 can’t open the cache, it continues in memory and tries again
on the next build.
Keep the directory private because it can contain course text.
Git ignores the database and its temporary files. Leave them out of
course exports. To start over, close the processes using this cache and
delete the directory. Unset the variable for in-memory reuse only.

Changing a sentence, its linguistic analysis, the grammar or what the learner
has already studied makes OpenL2 check the affected material again. Each
preview still reads the course and checks revisions. Audit decisions stay in
the course's review records.

### Check practice after an edit

Use `course practice` to see the blank the walkthrough selects for each
target in Core or a vocabulary pack. Use the full task or pack ID to focus
on one edit. Omit `--id` to scan a level or track.

```bash
openl2 course practice courses/cefr/en/a1 --id cefr.a1.en.introduce-yourself
openl2 course practice courses/cefr/en --gaps
openl2 course practice courses/cefr/es-mx/a1 --shared-prompts
```

The tab-separated output pairs each prompt with its answer and exercise ID.
`span` tells you whether the author marked the blank, the renderer inferred it
from the analysis, or the renderer projected a possible answer for a pattern.
An introduction alone leaves the practice columns empty. `transfers` counts
distinct practice sentences that differ from the introduction.

`--gaps` prints only targets that need attention and exits with status 1 if
it finds any. Check for a missing introduction or target span, practice that
comes too early, missing practice or transfer, a shared blank, or a visible
answer. Read the full output to see other answers the same prompt takes in
this task or pack. Consider what a learner could infer from a meaning cue.

`--shared-prompts` groups selected blanks across tasks and packs and lists
the prompts with the most distinct answers first. Case and spacing don’t
affect the count. Use the owner IDs to inspect the lessons. A shopper can
ask `¿Tiene _____?` about many different products. That repetition can be
useful with a meaning cue. If a prompt asks learners to locate cash when
they need to pay, try `No tengo _____. ¿Puedo pagar con tarjeta?` instead.
Sharing a prompt by itself doesn’t count as a gap.

The command shows one practice choice per target. Try the other blanks
in the walkthrough too. In Spanish, hiding two parts of a sentence can
leave just `_____ el _____`. Both `Pagué el desayuno` and `Llegó el camión`
fit. For spaced review, choose an example with more context or try a cue
for the whole sentence in the learner’s language. The preview uses saved
material. It can’t tell you which hints an application will supply.

## Semantic audits (CLI vs. MCP)

Each task check (`task:<level>:<task_id>`) follows the lesson order a
learner sees. Read the outcome, targets, Core exercises, annotations and
integrative lessons together. Attach each finding to the specific
`task`, `task_material`, `lesson` or `exercise` using its `object_ref`.

The [course rulebook](../src/openl2/courses/course_rulebook/) and
[language rules](../src/openl2/courses/concept_authoring_rules/) define
the checks. OpenL2 tracks revisions separately for `concept`, `skill`,
`concept_set`, `skill_cluster`, `task`, `vocab_pack`, `level` and `course`.

### Walk through the task from both sides

Cover the model replies, answer key and private instructions. Start with
what learners already know, including any earlier lesson the task relies
on. Try the first turn before you read the example.

1. **Perform.** If the learner speaks first, what gets them started?
   “Order soup” invites an order straight away. In the
   [restaurant lesson](../courses/cefr/de/a1/tasks/im-restaurant-bestellen.yaml),
   the learner needs to ask for the menu first, so the setting mentions it.
   Leave room for another natural way to make the same request.
2. **Role Play.** Now take the partner’s part. Follow the private instructions
   and see whether you could say each line of the example. In the
   [library exchange](../courses/cefr/it/b1/tasks/media-notizie-e-internet.yaml),
   Maria works until two. She can suggest meeting on the square, but she
   can’t offer to be there at two. Try a second exchange in which the
   learner declines the first offer or asks for clarification. Count the
   opening line once. The later example turns show one possible exchange.
3. **Listening and Reading.** Answer each question from the recording script
   or passage. Point to the detail that supports your answer. Check what a
   translation would reveal. If the same person returns in the next lesson,
   compare the speaker label, pronouns and voice settings. In
   [Luca’s train delay](../courses/cefr/it/a2/tasks/precisare-dettagli-e-collegare-idee.yaml),
   the learner hears from Luca, talks to him and then writes to a third
   person. Keep track of who knows about the delay at each step.

When the author offers both spoken and written exchanges, try both. A
signature can work in a message and sound odd aloud. If the author leaves
the mode open, the walkthrough makes no assumption based on the character’s
name or role.

Check the blank in the saved exercise. A correction to a word boundary or
grammatical reading follows that exercise or turn, even if another task
uses the same sentence. If the text changes, review the correction again.

When [reviewing the whole level](choosing-integrative-lessons.md#reviewing-the-whole-level), follow each outcome across its mapped tasks. If you find a gap, name the ability learners have no chance to practice. Check both voice and text choices against the given level conditions. Use the lesson evidence to distinguish a missing opportunity from an application choice that the course leaves open.

### Prepare and record a review

The CLI exports review packets without running a model or saving judgments.

```bash
openl2 audit courses/cefr/en/a1 task --scope focus
```

To record a review through MCP, call `prepare_audit_checks` for the
material, rules, `check_id` and `revision`. For an independent second
pass, set `only_needing_review` to `false` and work through all the pages.
Otherwise a scope search can skip tasks with current reviews.

Use `submit_audit_results` with the revision you reviewed. Submit an empty
list of findings for a clean review. After an edit, open each affected
walkthrough again. Check that the fix works in context before renewing
the review.

### Checking a grammar match

Try a nearby sentence that should fail the same check. In Japanese,
`読みます` shows how to form the polite stem of `読む`. In `読んでいます`,
`ます` follows `い`. A parser can attach `ます` to the main verb in both
sentences. Inspect the words between them before counting the second
sentence as practice for `読みます`.

When the same error affects several concepts, check whether they share
a template in `constructions.yaml`. Use the revision from `inspect_library`
with `apply_library_concepts` and the `replace_construction_pattern`
operation. Supply the template ID and the complete pattern. For a stem
immediately followed by its ending, `verb < aux` requires adjacent tokens.
`verb << aux` allows words in between. Check a positive example and a
near miss for each affected form, then render the affected tasks again.
The blank can look right even when the matcher inferred the wrong
prerequisite.

### Incidental language in an open course

An open course may use words outside the teaching inventory. A Japanese
example might teach a new noun in a familiar request. Read the entire
sentence and try the blank. Can the learner tell what to do without looking
up the surrounding words? If a reply depends on knowing a word from an
optional pack, teach it in a required lesson or rewrite the exchange.

The audit keeps each gap in `annotation_reviews`. For an open course,
`context.open_background` lists the material key, character offsets and
text of potential background spans. Check each one in context. Repair
missing targets and report any unresolved issue. For a clean result, include
the exact spans you reviewed in `reviewed_background`. The submission must
match the current walkthrough. A stale analysis, a missing prerequisite or
a faulty annotation still blocks a clean result. Strict courses require full
coverage.

## Compare the same word across lessons

A sentence can sound right and still carry the wrong analysis. In *Nous
attendons le bus*, for instance, a future-tense label would be wrong. A
single consistent label across all the examples could still be wrong.

Run the following checks on a level or on the whole language track. The
report uses the saved readings and any corrections selected for individual
exercises, turns, cues and passages. It includes optional vocabulary packs.

```bash
openl2 course word-forms courses/cefr/fr --pos VERB --pos AUX > verbs.tsv
openl2 course word-forms courses/cefr/fr --word attendons --all-examples
openl2 course word-forms courses/cefr/it/a1 --boundaries
```

1. Read the form, lemma, part of speech and grammatical features together.
   Check each verb against its subject and the time of the action. Look at
   questions and commands side by side. *Ga je mee?* asks a question even
   though *Ga!* is a command.
2. Each row gives a count and one example for that reading. Use
   `--all-examples` to inspect every occurrence. Drop the part-of-speech
   filter when looking up a particular word. A greeting may have been
   mistaken for a name or a verb. Each occurrence identifies its task or
   pack, the material key in the walkthrough and the character offset.
3. In languages that separate words with spaces, `--boundaries` highlights
   splits such as `Ha|i` in Italian *Hai tempo oggi?* and tokens that include
   punctuation, such as `Hoi.` in Dutch. Check legitimate clitics,
   hyphenated words and abbreviations before making a correction.
4. Correct the affected fields, rerender the exercises and check what the
   learner must supply. Look at other uses of the same surface form before
   changing a shared prediction.

The report flags missing or stale evidence and exits with a nonzero
status in those cases. It neither runs a new analysis nor approves a
walkthrough. A complete report still needs linguistic review.

### Check which meaning the learner gets

In 我得了七十分, the speaker scored 70 points. In 七点十分, the same
character 分 means minutes. A blank can have the right answer in both
sentences even if the second example sends the learner to the wrong
meaning for review.

```bash
openl2 course word-senses courses/hsk > senses.tsv
openl2 course word-senses courses/hsk --word 分 --word 好
openl2 course word-senses courses/cefr/en/a2 --all > english-a2.tsv
```

The first command groups spellings linked to more than one lexical Concept
or communicative expression. Each row shows the assigned meaning, the
number of uses of that spelling with that Concept, and one occurrence in
context. Read down the rows for a meaning. Does it fit every example,
including partner turns and packs? Check multiword expressions and the
words marked inside them separately.

Use `--word` for a particular written form, ignoring case, or `--all` to
include forms with just one assigned meaning. A course can use the same
Concept everywhere and still need a second sense. These commands follow
authored annotations. They cannot find a missing annotation by themselves.
If a later meaning is needed early, check when the learner first practises
it and give it a recall prompt of its own.

### Check where one word ends and the next begins

In 你有时间吗？, the speaker asks whether someone has time. A label for
有时 (“sometimes”) followed by 间 (a counter for rooms) would send both
words to the wrong review queues. The sentence would still look right.

```bash
openl2 course word-senses courses/hsk --boundaries
openl2 course word-senses courses/hsk --boundaries --word 有时间
```

The first command compares adjacent annotations across lessons and
packs. It shows different splits of the same 2–8 letters or digits,
such as `有|时间` and `有时|间`. It uses the innermost labels and skips
repeated differences inside longer strings. Use `--word` to inspect a
specific string of any length, even if every occurrence agrees.

Read both contexts before editing. For instance, 个人 can mean
“individual”, while in 三个人 the counter 个 and the noun 人 belong
separately. Check the saved analysis with `word-forms` if the parser
also seems to have chosen the wrong boundary.

## Checking vocabulary pack sentences

In strict courses, edit previews and validation check each annotated pack
sentence against its saved analysis. Correct mismatches before saving. If
the analysis is missing, validation reports an unchecked exercise. Supply
the evidence before signing off on the pack. To inspect it in MCP, take
`pack_detail_group_id` from the linguistic coverage in
`list_validation_groups` and pass it to `inspect_validation_group`
with the pack ID as the subject.

Run `openl2 level check-pack-annotations courses/cefr/en/a2` on the level
you’re reviewing. This read-only check uses the saved analysis for each
exercise and reports the pack, exercise and sentence when a check fails
or the evidence is incomplete. It exits with a nonzero status in either case.
The check counts incidental spans with a current open-course review separately.

The pack walkthrough includes linguistic evidence for each exercise with
a stable ID in `context.annotation_reviews`. To correct a reading in just one
example, use `get_text_analysis_state` with the level, `lesson_type` set to
`vocab_pack`, the full `pack_id` and the `exercise_id`. Save the reviewed
analysis and your reason with `apply_text_analysis_correction`. To change
the sentence and its analysis together, stage the pack edit first, then
`prepare_refactor_analysis`, and preview both handles together. Read the
resulting exercise again before renewing its audit.

Check what the annotation actually claims. For example, “My brother has
short hair” is natural English. A pattern that explicitly expects “he has”,
“she has” or “it has” cannot account for “My brother has”. Check the other
examples, too, before changing the pattern. Rerender the pack to verify
the resulting blanks and hints. Regular validation still checks where the
pack belongs and whether its prerequisites have been taught.

## Check what learners see first

Read the exercises in order. If a practice prompt uses a target before
its introduction, the walkthrough names the exercise and looks for
another example after the introduction. In a lesson about shop hours,
for instance, teach *treize* before asking learners to recall it in
*Le café est ouvert de huit heures et demie à _____ heures.*

## Check each target separately

In *It costs two _____*, answering *dollars* uses the word and its plural
ending together. Can the learner also retrieve *dollar* in *One _____,
please*? Can they form a plural with another noun? Give each target a
practice example that works when it comes up on its own for review.

The walkthrough looks for a different prompt and answer pair for each
target in a task or pack. **Shared practice blank** means the available
examples left at least two targets competing for the same recall prompt.
Check the words the learner has to supply. A word and a suffix can both
have useful blanks in the same sentence, as in *你住哪间_____？* (屋子)
and *你住哪间屋_____？* (子). The learner needs to know what the blank
asks for in each case. Check the proposed meaning cue as well.

Try the exercise again with a different sentence. If the only way to
practice *meet*, *him* and *there* is *Please meet him there*, a learner
can get all three right by remembering the line. Give the listener a new
reason to use a word. After *Please meet him there*, try *Thomas is at the
station. Can you call him?*

When three or more targets draw on one sentence, the walkthrough looks
for another usable example in the lesson. It points out remaining groups
in the answer key. Some short exchanges work well as a unit. Read the
whole exchange and check what each blank asks for. In Spanish, *la camisa
blanca* lets a learner practice the feminine ending. *La camisa azul*
shows a second kind of adjective. Swapping one example for the other
changes what the learner has to recall.

Read the examples in order. A learner who sees *I lost my card* while
learning *lost* may still be waiting to learn *card*. The walkthrough
points to earlier presentations that use the target as context. An
example can make sense before every part has been explained. If the
meaning hinges on the unfamiliar word, teach it first or use a familiar
object in the example.

Repeating *Then left* as *Then left?* can teach someone to confirm
directions. The walkthrough counts it as practice. For evidence of
transfer, look for different wording, such as *Turn left at the bank*.

## When a word appears twice

Try both the phrase and the individual word. In *Vous vous appelez Thomas ?*,
hiding the first *vous* leaves the second one visible. Keep *vous vous appelez*
together here, then check the subject in another sentence such as
*_____ êtes Anna ?* The walkthrough counts the introduction and shows which
component repeats. A prompt that gives away the answer earns no independent
practice credit. Projected grammar blanks still need a reviewer to decide
which words to hide.

In Chinese and Japanese, check the writing as well as the word boundaries.
In *电脑没有_____了*, the first character of *电脑* gives the learner the
spelling of *电*. Try *手机没有_____了* instead. The walkthrough flags
these clues and looks for another prompt for blind review. Keep useful
collocations in the introduction. A shared character alone tells you little
about pronunciation. For example, *本* sounds different in *日本語* and
when it means “book.”

## Following a target across levels

In a course audit, find the target’s numeric ID in `context.targets`.
Find its introduction in `core_target_ids`, then follow the same ID through
later tasks in `practice_mentions`. IDs are local to the prepared course
review. A level review has its own numbering.

For example, after teaching how to ask for a price, look for the learner
asking again in a different shop. A price question in `partner` gives the
learner a chance to understand it. A `perform_reply` asks the learner to
produce it. An `illustrative_reply` shows one route through a Role Play.
Check the goals and partner instructions to see whether a learner could
finish without asking.

Look for `writing_support` when a learner reads a message before replying.
`reading_question` includes the question and any answer choices in the
target language. Both show input. A word that appears only in a reference
answer earns no entry in this index.

This index follows explicit annotations. A Core utterance can contain a
word outside the blank. A recording or passage can contain it without
asking the learner to act on it. Writing and unscripted turns can invite
reuse without specifying the words. Read the walkthrough before judging
a gap or adding more practice.

## Reviewed annotation matches (MCP)

When `task-text-partially-annotated` flags a surface match against an inventory Concept:

- If the text genuinely uses that Concept, annotate it.
- Otherwise, use MCP `list_annotation_matches` and `apply_annotation_match_exclusion` to record a reviewed exclusion:
  - `different_sense`: this occurrence has a different meaning than the candidate Concept.
  - `incidental_surface_match`: accidental substring inside a name or unrelated expression.

Exclusions are tied to the sentence context and Concept revision, so rewriting the sentence automatically invalidates stale exclusions.

## Passage analysis & level estimation (CLI)

Install the optional `analysis` extra first:

```bash
python -m pip install -e ".[analysis]"
```

Then analyze external texts or estimate their level against a course inventory:

```bash
openl2 analyze-text courses/cefr/de/a1 "Ich möchte einen Kaffee, bitte." --html report.html
openl2 analyze-passages courses/cefr/de/a1 passages.txt --html corpus.html
openl2 estimate-level --help
```

Use `analyze-passages --analysis-jsonl <path>` to supply reviewed token metadata for exact sentences. The file contains one `LinguisticAnalysis` JSON object per line. An explicit `--analyzer stanza` runs Stanza for sentences without an override and skips saved course predictions. Run once without overrides to evaluate the parser itself.

The passage report tracks tokens covered only by an identified grammatical form as `grammar_only_token_count`. These tokens do not add lexical Concept matches. Course preparation is reported at the requested level from scheduled material. `estimate-level` reports an unsupported status for languages without bundled CEFR weights and still returns descriptive features.
