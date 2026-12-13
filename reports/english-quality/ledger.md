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

## Second pass

Task numbers below retain the starting order so earlier evidence remains
traceable. Identify moved tasks by ID in the register.

- 98cb6d7 completes the first A1 changes. An independent reread of
  all 88 A1 tasks restored 821 rendered clozes and tried alternative
  responses in 72, 86 and 88. Sixteen tasks need further changes,
  including room dates, possessive cues and the partner's choices in 86.
- c9367aa keeps an incidental name visible and avoids cutting off a
  quotation inside a hint. Thirteen renderer tests passed. The previous
  cutoff broke 48 A1 hints. Check the final hints again.
- 5808b2b and 2725c18 correct shared definitions, practice boundaries
  and English agreement. The latter includes four analyses where
  “yesterday” had displaced “you” as the subject. The six revised
  patterns passed the 24 positive and negative probes in the live
  library. Six unreferenced duplicate definitions were removed after
  checking all dependent courses.
- The broader infrastructure run found four failures in the fixtures
  for words selected across a gap. 005cb23 now checks the publication
  gate before and after review. It credits validated segments without
  crediting the intervening words. All 68 tests in the three affected
  suites passed. Repeat the combined run at the end.
- b5aa306 keeps the inventory identity scheme across revisions. An
  unchanged library word previously appeared to leave the inventory
  when replacing local groups. The regression test covers a task that
  references such a word. Revised local groups retain all existing
  Concept IDs, remove one duplicate definition and separate work,
  physical objects, personal history, opinions and games. Added
  “full-time” to contrast with “part-time” in the revised work pack.
  Four diagnostics concerned the reporting verb in A2 91. Its selection
  is just the verb, so the label now describes that selection. The
  dependency pattern still requires earlier quoted speech and a speaker.
  The three other diagnostics concern B1 duration and progress. Check
  those against the original handoff before closing.
- The independent A2 Core review identified six conflicting prompts,
  vague French hints, repeated examples and the distinction between
  “hope to” and “want to”. See `a2second.md` for every decision.
  Verified the English library against the existing “doesn’t have to”
  selections and negative examples without an obligation. The new
  infinitive pattern distinguishes hope from want and decide.

## Outcome review

These are the paths to verify in the new renders. Each row starts with
the language the learner practices and ends with a different use of it.
A dialogue example shows one possible answer. The role instructions and
facts available to each person determine whether a decision is real.

| A1 outcome | Controlled practice, later use and transfer |
| --- | --- |
| Direct speech | 1–8 greetings and simple questions, 25 price or quantity, 63–66 directions and calls. A2 2 checks a changed detail. |
| Recordings | 5–6 and 11–13 isolate an item or number. 65 and 81 require picking out the relevant detail. A2 2 changes the expected day. |
| Functional print | 64 menu, 75–77 notices and personal details. A2 10 requires choosing among real differences in hotel offers. |
| Social exchange | 1–3 names and replies, 8 repairing an introduction, 21 offering help and 72 speaking to a seller. A2 42 adds a polite refusal and counteroffer. |
| Personal information | 14–19 residence and identity, 31–36 descriptions, 54–57 family, 77–81 contact details. A2 74 extends a description with duration. |
| Repair | 8 asks for a repeated name, 10 and 26 check details, 66 and 77 confirm information. A2 53 and 59 check a route and dispute a price. |
| Concrete information | 7 and 11–13 numbers, 22–27 prices and times, 45–46 accommodation, 70–72 purchase choices. A2 21 applies quantities to a shared meal. |
| Service transactions | 4–5 ordering, 28–30 polite requests, 45–47 hotel help, 68–72 shopping. A2 54 requires a remedy for a purchase. |
| Plans | 33 and 57–60 preferences, 67 and 73–75 invitations, 85 and 88 future arrangements. A2 39–42 changes a plan and negotiates a time. |
| Description | 31–36 people, 39–43 work and routines, 54–57 relatives. A2 1 and 4 contrast habits with actions in progress. |
| Immediate needs | 47 and 52–53 a problem and a request, 61–62 health. A2 55–56 calls for help and checks availability. |
| Short writing | 32 simple message, 74 invitation response, 77–78 personal details, 84 past activities. A2 25 combines sequence and reaction in a message. |
| Relay | 32 a message time, 66 a telephone arrangement, 75–76 notices. A2 77 and 87–90 change the speaker and intended recipient. |

| A2 outcome | Controlled practice, later use and transfer |
| --- | --- |
| Relevant speech | 2 clarifying a detail, 53 following directions, 55–58 dealing with a phone call and connection problems. |
| Everyday print | 10 comparing listings, 51 instructions, 60 collection notice, 81–82 schedule and accommodation constraints. |
| Familiar information | 1 and 4–8 routines and circumstances, 14–16 quantities, 36 resources, 52–53 places and routes. |
| Social and service exchanges | 12–19 fit, preferences and ordering, 42 rescheduling, 54 returns, 59 billing and 64 identifying an item. |
| Everyday description | 1–8 home and habits, 23–27 past context, 33–35 education, 74 length of residence and work. |
| Plans and views | 8–10 comparison, 37–42 intentions, 46 contingencies, 80 recommendations, 85–86 responding to other people's preferences. |
| Correspondence | 25 news, 39 a change of plan, 54 a service request, 60 collection arrangements, 78 and 86 replies to specific proposals. |
| Relay | 48 obligations and 51 instructions prepare 77 reported speech. In 87–90 the original message supplies facts to pass to someone else. |
| Recordings | 2 revised class details, 42 and 55–57 plans and calls, 69 readiness, 84 a closure, 86 changed plans, 91 a story. |
| Written accounts | 51 and 60 prepare following practical details. 76, 89 and 91 require following information or events beyond a single fact. |
| Connected writing | 23–25 past states and ordered events, 25 birthday message, 79 an event narrative with a reason or reaction. |
| Repair | 2 an uncertain detail, 53 a repeated instruction, 58 a password, 59 a conflicting total, 64 proof of payment. |
| Collaboration | 3 and 5 offering help, 21–22 allocating supplies, 36 budget, 43–44 sharing duties, 68–69 work still to do, 86 agreement. |
| Past experiences | 23–35 short past accounts, 66–67 experience and follow-up, 71 a recovered item, 79–80 narrative detail, 91 reaction to events. |

The first B1 billing task can build on A2 59 and 64. Later B1 work combines
separate strands of A2 practice, including dividing work and reporting a
rule (43–51), comparing imperfect offers (10 and 82), handling uncertainty
(46 and 81) and explaining a change to someone else (77 and 87–90).
B1 introduces new demands in chronology, hypothetical reasoning and source
comparison. Its own extended reading and writing still need B1 evidence.

## Second walkthrough

- A1 second review covered all 88 tasks and both packs. All 821
  original cloze answers restored their examples. After the revisions
  the possessive cue at 38 now gives two owners for “their”. In 81,
  the caller asks for Anna, who is busy. The learner knows when to
  suggest a callback. At 86 either object can go in either place.
  All 90 fresh walkthroughs in `tidy1/a1` have current annotation
  facts and no invalid selections. Four remaining placement warnings
  concern four, twenty, six and May. Check these in context.
- The A2 register now includes a current position alongside the original
  one. Use original numbers in the earlier notes and outcome tables.
  New tasks 46, 51 and 60 cover getting to a new job, putting off lunch
  and asking a friend about calling the dentist, and borrowing a pen
  to take a phone message. The bus saves two dollars but costs twenty
  extra minutes. Either route works. The receptionist accepts a request
  to write the number down and can repeat just the last digit. Checked
  all 94 tasks and 11 packs after insertion. No annotation issues or
  stale corrections were reported. The partner in 16 assumes the customer
  is buying for a kitchen. Give that question a reason on the next pass.
- c257921 makes the allowed modes visible in the reviewer walkthrough.
  The sign-off in A1 74 is appropriate for a written exchange. Without
  the explicit mode it looked like a spoken goodbye. The renderer and
  audit suites passed 46 tests.
- Verified A1 18–21, 31–34 and 49–51 after redistributing the numbers.
  The classmate example models age with “She is four”. The ticket
  exercise joins “Look at the ticket” with its price. Availability at
  six in 33 gives the learner a reason to suggest seven from 32.
  The room enquiry and the park now share “in May”. Independent review
  of the five changed Core lessons confirmed the cues and transfer.

## Independent checks and repairs

- Confirmed by replaying the affected B1 material at `1c360b8` that
  the affirmative agreement repair had left a gap for “I haven’t
  finished”. The perfect negative now recognizes the contraction with
  its original restrictions on subject, order and past participle.
  All 19 current A2 selections and eight additional positive examples
  matched. Forty near misses failed as intended. The B1 duration task
  passed the scoped replay. The two unrelated B1 form notices predate
  this work.
- Removed two duplicate requests from the English library after moving
  active uses in tasks and packs onto the same A1 forms. Earlier
  selection receipts preserve the annotation at the time of selection.
  The writing support message in original A2 86 now uses the shared
  action request. The new pattern following “hope” selects the infinitive
  like “learn to” and “decide to”, leaving the governing verb visible.
- The A1 reviewer found two clozes that hid both objects along with
  “put” and “on”. The placement pattern now leaves the objects visible.
  A1 74 and 78 will explicitly cue the medium, 75 will use different
  places before the shop notice, and 86 will signal when to open the door.
- The combined run passed 888 tests with four skips. While revising
  packs we found that typed pack edits rejected a segmented occurrence
  even if the author left it unchanged. 7058c74 adds support for both
  exercise types. All 14 focused tests passed. Full suite in progress.
- Independent final A1 review covered the fresh 88 task and two pack
  renders. All nine latest changes and the earlier five placement
  changes passed. The current 893 exercises include 811 partial
  clozes and four prompts that ask for the whole expression. All 13
  outcomes have practice, with no unmet task prerequisites in the
  level check. Of 87 scripted or open interactions, 83 allow either
  mode, two specify speech and two specify writing. There are 12
  listening lessons, three readings and four writing assignments.
  Rehearsal included offline synthesis of 84 Perform scripts. This
  checks the scripted sequence and text supplied to synthesis. Voice
  quality and live response handling remain application concerns.
- Submitted 91 judgments against the reviewed A1 revisions. The typed
  response confirmed 88 tasks, two packs and one level, all clean.
  Checked the full track for retired identities before clearing the
  former borrowing pack and the orphaned Modal can finding. Neither
  identity could be prepared. Both removals used their saved revisions.
  All other persisted results and findings were unchanged by that cleanup.
- During A2 review, integrated “repeat” and “number” into the call
  about the dentist. The holiday camp’s kitchen and café now have
  separate accounts, so the assistant can ask which one to charge.
  Use the reviewed `refine` preview for task and pack verification.
  Compare the final renders to `provisional/a2` by stable ID. Recheck
  the role instructions and examples in 29, 43, 50, 61, 66, 86 and 87
  and the Core expressions flagged in 42, 82 and 84. Positions here
  refer to the current 94-task order.
- The A2 batch changed 73 tasks and five packs. Compared each of the
  105 current walkthroughs with the proposed version used by the two
  independent reviewers. They match exactly. No stale facts or invalid
  annotations. The shopping note at 17 distinguishes food already at
  home from what to buy. The missed call at 29 lets the listener identify
  a time before explaining what they were doing. Later, 84 gives the
  travelers a new arrival time. The writing task uses a different route.
- Cross-checking the original five A1 findings identified one more
  change. In 56 the learner still only gave ages during registration.
  Core had both moves but the Perform exchange promised both. Use
  two family photos to prompt a question and an answer. The earlier
  submission for 56 and the level review will need replacement once
  that exchange changes.
- Complete test run passed 1,590 with eight skips. Discovered the
  installed language pipelines in the separate authoring environment.
  All four Stanza and three UDPipe cases passed there. The remaining
  skip is the legacy flat-catalog test, which finds no concepts.yaml
  in the shipped courses. Verify exports against the actual level roots.
- The final A2 changes cover 20 tasks and one pack. Independently read
  every changed render against the previous review. The missed call in
  29 now matches the goal. A request for help in 30 permits a polite
  refusal. In 42, 57 and 59 the listener has to hear the relevant
  detail. The work in 43 can be divided without splitting a single job
  between two people. In 76 “Would you like…?” returns as a way of
  responding to a tired visitor, after its introduction in A1 30.
  The verb “move” now belongs to 77. The learner can tell a neighbor
  when they moved here without taking the family vocabulary pack.
  Rechecked 42 renders including adjacent tasks and the level review.
  Both reviewers cleared the changes. The 94 tasks compile to 222
  scheduled lessons with no expression gaps or task load issues.
- A1 56 now uses family photos. After identifying Thomas, the learner
  says how old he is and asks about Anna’s brother. Replayed the lines
  with local speech synthesis and checked the new exchange alongside
  55 and 57. The independent review found no further issue. The 88
  tasks compile to 194 scheduled lessons. The course description now
  describes the actual A1, A2 and introductory B1 material. The metadata
  tool also made the existing default track (en) explicit.
