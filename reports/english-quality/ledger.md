# English quality work ledger

Start at `1c360b8` on main. Scope and acceptance checks are in
[the run prompt](../../prompts/english-quality.md). Work locally in OpenL2.
Keep all material edits in typed authoring tools. No publication or deployment.

[Review register](reviews.tsv) lists each task in teaching order, followed by
packs and the level review. Numbers refer to this register. A render alone
leaves both the substantive review and verification open.

## Baseline and resume points

- Rendered all 195 checks from the starting commit. A1 has 873 exercises,
  A2 has 1,389, including packs. Each review includes both the complete
  evidence and the Markdown a reviewer sees.
- Local working files live under `.openl2/english-quality/`. The baseline
  directory holds numbered reviews by level, strict validation logs and exit
  codes. `findings.tsv` indexes all 65 saved findings, including shared
  inventory and later-level records. Check current applicability before
  resolving each. Preserve unrelated B1 work.
- To resume, compare HEAD to the last verified batch and inspect the register
  and outstanding queue. Regenerate changed evidence with
  `prepare_audit_checks`. Recheck downstream dependencies and current
  revisions before `submit_audit_results` and `check_records`.

## Outstanding queue

| Area | Evidence to examine | Status |
| --- | --- | --- |
| Progression | Trace 13 A1 and 14 A2 outcomes through controlled practice, later retrieval, choice, and the B1 handoff. | Under review |
| Integrative lessons | Inspect both paths, rehearse Perform turns and challenge Role Plays. The earliest A2 dedicated listening, reading and writing are 42, 51 and 54. | Under review |
| Core and packs | Inspect each example, French explanation, cloze and hint. Check repeated answers in A1 7, 12, 14, 18, 26, 34, 36, 51, 56, 79 and 82. | Under review |
| Inventory | Check shared Skills, senses, sets, prerequisites, useful optional language, ownership and productive reuse. | Open |
| Analysis | Trace every incomplete word form to the selected span, analysis and license. | Under review |
| Annotations | Distinguish literal decomposition from slot fillers and accidental substrings. Check teaching credit after edits. | Open |
| Semantic review | Revisit saved findings and inspect every current render for additional problems. | Open |
| Verification | Re-render, request independent review, refresh all applicable checks, run strict validation and tests, check guidance. | Open |

## Strict baseline

Both focus validations with `--require-audit` exited 0 with no errors.
A1 returned 197 warnings (148 nested annotations, 44 shared findings,
5 task findings) and 207 incomplete fields. A2 returned 109 warnings
(43 nested annotations, 9 dense turns, the same 44 shared findings,
13 level, task or pack findings) and 713 incomplete fields. The 44
shared findings include one course progression warning.

## Infrastructure checks

- `c94988e` separates substrings in grammatical labels from fixed words.
  `c9f00d2` follows individual prerequisites and includes off-spine pack
  evidence. The four focused suites passed 322 tests. Level selection now
  returns 1,209 Concepts, 277 sets and 196 Skills, plus cluster and course.
- Replayed 1,101 word-form notices in 920 fields across both levels.
  903 have matching token, lemma, part of speech and inflection evidence,
  194 have an exact dictionary mapping and four have a verified segmented
  alignment. Strict derivation replay found no unchecked fields or errors.
  The linguistic suites passed 259 tests. Retest after material changes.
- Baseline inventory includes findings on 19 retired identifiers with no
  matching result rows. Check replacements, retain all live findings for
  review and use explicit revision-checked removal only for retired IDs.

- `fde3378` handles orphan findings. 80 audit tests passed. Checked
  identities against the entire current inventory and attempted to prepare
  all 73 missing checks. None resolved. Removed 54 retired result rows and
  19 orphan findings through `clear_audit_results` with exact revisions.
  Confirmed every other row and finding is unchanged. The retired entries
  included separate size and ticket requests now covered by the general
  polite request pattern, and obsolete keys for past states, reporting
  and time questions. Review current equivalents and all 25 live shared
  findings in the inventory and course passes.

## Learner review

Independent first passes now cover all 873 A1 and 1,389 A2 exercises, the
integrative paths, 27 level outcomes and all 12 B1 entry tasks. See local
`a1review.md`, `a2core.md` and `transition.md` for item findings and
alternative responses. First review means the material was examined and
findings recorded. Rerendered rows still need a final independent pass.

- `807694b` supports atomic Reading and Writing changes with the other
  lessons. Nineteen focused transport, schema and closure tests passed.
- `c633e68` introduces the first recorded message, listings, short account
  and correspondence in A2 2, 10, 25 and 39. Checked the rendered wording,
  answer sources and placement alongside the preceding and following tasks.
- Opening A2 revision keeps independent comparison and clarification in 1–2.
  Spoken rehearsals in 3 and 12 practice household jobs and clothing fit.
  In 10, the park hotel costs least, the station saves time and the café
  hotel offers space. The partner has all three offers. The reading precedes
  the discussion. Verified the compiled order and all 19 rerenders in
  `first/a2`. No invalid annotations or stale corrections in these checks.
- The first A1 number moves exceeded the target limit at 6, 7 and 22.
  The revised distribution passed preview. Recheck the actual lesson order
  and production evidence after application.

- A1 1–33 applied with 34 rechecked as the next task. All 34 walkthroughs
  have valid selected annotations and current facts. Four people now form
  a group in 19. Six is a message time in 32, fourteen a ticket price in
  11 and twenty a price in 20. Task 16 can concentrate on residence.
  The name exchange in 8 now gives both speakers a reason to ask for a
  repetition. Revisit the price echo, ticket handover and hotel choices
  when rehearsing the final audio path.
- d1f31aa adds course-wide reuse evidence. The 191 tasks include the B1
  handoff. Scripted replies, examples, partner turns, texts and recordings
  are separate. Explicit mentions miss some implicit constructions.
  Investigate apparent gaps against the actual exercises. 89 focused
  tests passed.
- A2 17–41 applied and rendered with 16 as the entry point. The dropped
  phone in 30 now calls for a brief scripted exchange. Corrected the parse
  of “Where were they?” in 23. Revisit the illustrative conversations
  about missed calls, the photo and Saturday plans in 29–35 and 41.
  A1 34–62 preview caught a lost evening introduction and a dependency
  on watch. Restore the prerequisites before applying.
- 669d90f supports retirement after checking consumers, provider
  selections, course material and overlays. All 17 library tests passed.
  Retain the health and pronoun entries used by other courses.
- A2 Core edits across 62 tasks applied. Rendered all 91 tasks and
  checked their selected analyses, with zero stale or invalid results.
  For example, learners now use “almost” to report progress with homework
  and “even” to express surprise that the early bus is late. Examine the
  available hint inputs for ambiguous times, incidental words and names
  in the next pass. The first preview of later A2 dialogue identified
  seven parsing and preparation issues. Corrections are in progress.
- 0bd3419 covers the A2 Core pass. The revised 42–91 interaction
  batch passed preview and application. Inspected fresh renders for
  41–91, all selected annotations valid. A caller leaves an actionable
  callback in 57. In 59 the guest must catch a ten-dollar discrepancy.
  In 91 the learner now follows a recovery story and responds to a
  friend's reaction. Check the abrupt jump to the driver in 90 and
  questions about the teacher in 48 during the independent review.
- 385b5dc covers the latter A2 interactions. d9fb4af allows joint previews
  with new tasks, existing lessons and packs. All six targeted MCP tests
  passed, including a rejected duplicate assignment with unchanged files.
- Corrected senses and auxiliary annotations in 31 A2 tasks. Rerendered all
  91. The follow-up to “Have you ever been abroad?” in 67 now leaves
  London visible and asks for “abroad”. Reviewed the short answers in 47
  and the rate and agreement in 82. No invalid selected annotations.
- The current A1 preview is retrying 34–88 after an isolated “I was”
  failed the predicate check. The next steps are to regroup vocabulary,
  repair agreement across shared patterns and normalize annotations,
  then repeat the course and task reviews with their final revisions.
- d1090e3 covers A2 sense repairs. 5b63621 adds paired agreement
  checks. In a temporary copy the six affected English constructions
  accepted 14 valid controls and rejected 10 mismatches. Focused pattern
  tests passed with three optional spaCy UDPipe cases skipped.
- Applied and rerendered A1 34–88 with its neighbors and both packs.
  Task 42 now introduces “evening” on its own. In 83 “She was with
  me” connects the confirmation to Anna. Writing in 74 and 84 and
  a recorded message in 81 create opportunities beyond the flexible
  conversation path. Reviewed 58 fresh walkthroughs with zero invalid
  selected annotations. Speech synthesis covers the scripted turns,
  including initiations. It does not verify timing on a client device.
  Follow up on support names, clipped hint formatting, and the punctuation
  of the reservation in 45.
