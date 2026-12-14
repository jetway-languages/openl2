# French course review

The review covers the 187 authored tasks and 11 optional vocabulary packs in the French CEFR course. The current B1 material covers 14 tasks. Its results describe that sequence and its eight declared outcomes.

## What changed

| Level | Tasks | Packs | Core targets with a separate practice blank, before and after | Pack targets with a separate practice blank | Core and pack exercises, before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 61 | 1 | 327 → 388 of 388 | 4 of 4 | 589 → 641 |
| A2 | 112 | 2 | 516 → 624 of 624 | 11 of 11 | 1,045 → 1,153 |
| B1 | 14 | 8 | 71 → 73 of 73 | 47 of 47 | 240 → 240 |

Each target has an explanation and an opportunity to retrieve it in a different utterance. The course now has 1,085 Core target placements and 62 in packs. The starting counts refer to the blanks visible in the first walkthrough. The final count includes the greeting *Enchanté*. That response needs a situation or a meaning cue since the blank covers the whole reply. Two passive forms in B1 already had separate practice sentences. The preview now shows those sentences first. The [task and pack index](multilevel-review.tsv) lists outcomes, lesson sequences, example dialogue openings and endings, and the revisions reviewed.

## What learners do

A1 keeps 59 guided spoken exchanges. The two role plays give learners a choice they can make with familiar words. In task 36 they can accept Monday or offer a different day. In task 52 they can reject the blue book and describe their own. In the closing station exchange the learner corrects a friend about a landmark and checks which platform the friend needs. The friend corrects the platform number in turn. Three pronouns that learners met inside longer phrases now have their own explanations and blanks. Task 6 contrasts *je* in *Je n’aime pas la musique* with the shorter *j’* in *J’aime*. In task 9, learners supply *tu* before *es* when asking about one friend, and *nous* before *sommes* when describing their group. Eleven listening, three reading and three writing lessons provide chances to work with a message, schedule or other source.

A2 has 112 role plays. The assistant at the café now answers the learner’s question about a key inside a lost bag. At the station, the clerk replies when asked about bringing a suitcase. In task 64 the learner has ten minutes before leaving a café. Anna needs help finding something and is waiting for someone. The jacket, its color and the name Thomas emerge in response to the learner’s questions. The learner can now decide whether to wait. In task 91, the receptionist reveals an alternative appointment only after the learner explains when they are available. In task 110 Anna suggests a film. The learner declines because of work and proposes a different day. A separate written invitation from Thomas changes the times, so copying the first reply would produce a scheduling mistake. A2 now has five listening, four reading and six writing lessons, up from eight such lessons combined.

B1 adds four listening, four reading and five writing lessons alongside 14 role plays. In task 9 a message about a parcel supplies the facts for tracing a delivery. In task 14 travelers need to distinguish a cancellation from a predicted arrival time. A friend pushes back on the proposed bus. The learner then sends a third person a usable plan. These are different reasons to listen, speak and write about the same problem.

## Continuity

In A1 task 59 the learner follows a script to ask about two possible dates for a room. In A2 task 1, Anna asks about tomorrow before disclosing her own conflict. Agreeing immediately is a plausible first answer. The learner still has to find a day that works. The next task returns to the station from the end of A1, this time to locate Anna and agree on a short wait.

A2 task 91 asks the learner to find a time that works for a doctor’s appointment. B1 task 1 makes timing harder. The friend proposes meeting at eight, exactly when the train leaves. The learner needs to explain the problem and agree when to leave. In B1 task 2 the bus gives the friends two hours at the museum. Taking the train means accepting a shorter visit. Either choice can work if they agree on the tradeoff.

The review checks the order of all introductions, practice evidence for all 35 declared outcomes and dependencies on earlier material. Explicit references in the next level’s annotated Core examples reuse at least 184 A1 targets in A2 and 85 A2 targets in B1. Including the illustrative dialogues and other marked lesson spans raises those counts to 229 and 114. These counts omit unmarked reuse and inferred matches. They measure opportunities for reuse. An illustrative reply cannot tell us which words a learner will actually produce.

## Language and review checks

The lexical review distinguished coffee from the place that serves it, taking a train from taking a piece of fruit, and location from other uses of *être*. The examples and stored annotations now agree on the French text for nine A2 dialogue turns that had drifted apart. Learners practice forming passive sentences separately from expressing simultaneous action with a gerund. *Il faut attendre* now illustrates an impersonal construction. In task 94, the blank leaves *dix minutes* as a clue. The previous example gave away *il faut* in the next sentence. The original concept IDs remain available. The course records two reviewed word matches in B1. *Bien que* and *même si* introduce concessions. Treating *bien* as a description of how well an action went, or *même* as a standalone adverb, would teach the wrong use in these sentences.

In 13 patterns, smaller blanks leave a useful clue on the page. For *Comment est Anna ?*, hide *Comment est* and cue a request for a description. For *Qui est Thomas ?*, hide *Qui est* and cue an identity question. To practice *Ne ferme pas la fenêtre*, leave the command in view and supply *Ne … pas*. In *Les clés ont été trouvées dans le sac*, hide *ont été trouvées* so the learner can use *les clés* to work out agreement.

OpenL2 uses local word forms and analysis evidence for French agreement, contracted articles, reflexives and regular verb stems. When the analysis marked *cuisinière* as an adjective in a question about a profession, the correction belongs to that particular line.

Across 3,484 annotated locations, OpenL2 had analysis evidence for every line. The three pack checks completed without errors. The course passed strict validation with 1,806 current audit results covering tasks, packs, levels, the course and the French inventory. We retired 97 saved results for removed definitions. The focused tests for word forms, French analysis, annotation coverage, pattern matching and library changes passed all 289 cases.

The results describe the OpenL2 walkthrough and authored opportunities for practice. Application scheduling, generated hints, accepted alternatives, speech recognition and learner performance were outside this review.

---

# Earlier French A1 review

The initial review covered all 57 tasks, three optional vocabulary packs and 13 exit outcomes in the English-instruction track. Review uses the OpenL2 walkthrough and schedule. Local working evidence and MCP batch scripts are under `.openl2/french-quality`.

## Baseline

- 49 Perform, eight Role Play, 11 Listening. Printed material was embedded in scripted turns. No dedicated reading or writing.
- The 61 prepared reviews exposed 294 text fields with unchecked evidence, including determiner changes such as `un livre` becoming `de livre`. No missing facts or annotation validation errors at preparation.
- Opening examples included an unexplained question about a number after a name exchange and a one-coffee brief that scripted two coffees.
- Later checks found conflicting times and dates (breakfast at nine versus a meal at 15:00, a noon train versus 13:00 and Monday versus Sunday), a phone listening repeated verbatim in Perform, and a relay giving away the contents of a voicemail. The last campsite scene introduced train platforms without a station.

## Spoken exchanges and use of print

- Opening pass `58a0f01` changed tasks 1–14. The learner asks a name, agrees who has which study supplies, buys one coffee, repairs a misheard question and checks a reservation. Review of the new render led to a further change in task 8 so that the friend finds the book.
- The timetable, café notice and menu each have a Reading lesson. The mailing label, birthday entry and invitation each have a Writing lesson. The phone exercise no longer claims to teach writing. Listen for 06, then handle a new number beginning 07 in the conversation.
- Learners now know the lunch time, departure time and fallback day when they need to give them. When passing on Anna’s voicemail, the learner gets the day of the call and can replay it. The recording supplies the arrival details.
- Two open choices remain. In task 36 a friend can accept, counteroffer or decline. In task 52 Lucie can offer a different book or agree to look elsewhere. Six other role plays now use scripted exchanges, including an explanation for missing a visit in task 55.

## Recall and explanation review

- The exchange and print work was committed as `ce6d5b8`. Follow-up `6debe1f` added 52 Core utterances and six month exercises. The July, August, November and December dates now have a second use, as do February and June. The invitation for Anna belongs to the following week.
- In `56a7094` shorter explanations and recording introductions replace author-facing guidance. The two station recordings now explicitly concern different days. The library senses of *grand* and *petit* cover size as well as height, matching examples with rooms, books and tables.
- In the opening name question, try hiding *Comment* while leaving *tu t’appelles ?* visible. Cue the purpose in English, “ask for a name”. In *Est-ce que tu t’appelles Thomas ?* hide the question marker with a “check a guess” cue. For a description and an identity question using *est Anna ?*, give the learner “what is she like?” or “who is she?” respectively.
- To review *puis*, keep the two clauses visible and cue “then”. To review the two number patterns, give an amount in digits, then ask the learner to supply the words, including the link *et* in 21. A full reply such as *À bientôt* needs a situation or a meaning cue. Try “say you’ll see your friend soon” to distinguish it from a simple goodbye. These are review decisions about OpenL2 material. Hints and answer acceptance remain application choices.

## Calendar and progression

In `002b062` the first birthday task keeps January and May. The final task numbers below refer to the revised order. Each month has its own presentation, a different date for recall, and a role in the spoken exchange. The ten moved months retain all 20 exercise IDs. The text of several exercises changed because the detached date labels did not reliably show the day–month relationship in analysis.

| Position | Months | Learner’s decision |
| --- | --- | --- |
| 34 | January, May | Correct the date of birth on file. |
| 37 | February, March | Move a café visit to a day when it is open. |
| 45 | April, June | Keep the day and correct the month of travel. |
| 49 | July, August | Distinguish a personal birthday from a sibling’s. |
| 55 | September, October | Explain a work conflict and consider another date. |
| 59 | November, December | Find an available night and check the price. |

*Mercredi* and *jeudi* enter with train departures before the learner uses them to relay a voicemail. The guesthouse now draws on the last train and distance to the station. The next levels require *soleil* and *nature*, so both remain on the spine. Optional age and season vocabulary includes *vieux* for age and *ancien* for an object that has existed a long time.

## Numbers and days

The first strict check found four numbers or weekdays that were isolated in Core. The customer now checks a pair of digits with *Pardon ? Zéro sept ?* At a welcome dinner the learner gives both names and has an invitation to table 10 when the host suggests table 1. The booking task adds two weekday checks with dates. For *Mercredi, le six avril ?* cue “Wednesday” in English. Without a hint or calendar, the learner cannot work out the weekday from a day and month alone.

I corrected four parses. In *Table un ?*, *un* identifies the table by number. In the two weekday confirmations, the month belongs to the numbered day in the date.

## Final walkthrough

The OpenL2 renderer and compiled schedule agree on 139 lessons. The [review list](reviews.tsv) covers 61 tasks and one optional pack. Together they contain 581 Core exercises and eight pack exercises. All 13 outcomes have mapped practice. The independent relay has a single main opportunity, Anna’s message at position 46. That narrower coverage is worth revisiting after a learner trial.

| Review measure | Baseline | Revised |
| --- | ---: | ---: |
| Tasks | 57 | 61 |
| Perform / Role Play | 49 / 8 | 59 / 2 |
| Listening / Reading / Writing | 11 / 0 / 0 | 11 / 3 / 3 |
| Optional packs | 3 | 1 |
| Exercises, including packs | 529 | 589 |
| Targets with a separate practice utterance | 242 | 332 |
| Targets using a presentation for recall | 147 | 57 |
| Text fields with incomplete automatic checks | 294 | 44 |

Each of 389 targets has a Core or pack recall opportunity. The preview shows 321 authored spans, 52 inferred spans, nine whole responses and seven projected constructions. Those categories describe the example selected for each target. The application still has to choose a usable blank and an appropriate cue. Perform alone was never counted as controlled retrieval.

Required Reading asks about opening days, available hours and a menu budget at positions 32, 33 and 42. Required Writing uses a mailing label, a birthday entry and a new invitation at 26, 34 and 35. The learner encounters those activities whichever mode is chosen for the conversations.

The export check found no missing prerequisites, target-load violations, inventory mutation issues or gaps in practice for communicative expressions. All 1,036 reviewed text fields had analysis available. I checked the 44 remaining automated exceptions against their context. They are adjective agreement (*grande*, *petites*, *parfaite*, *haute*, *froide*, *chaude* and related forms), feminine job names (*employée*, *professeure*, *cuisinière*) and contractions in *au café* and *au quai*. These checks remain incomplete in the validator.

## Reuse across tasks

Ten Core utterances have no local blank in the preview. I traced the annotations in each back to the earlier task that teaches the target. Each has a separate retrieval opportunity there, including two patterns for which the application must select a span. Proper names supply context. The preview does not demonstrate that a particular application schedules these ten examples as clozes.

| Task | Review utterance | Where to try the earlier blank |
| --- | --- | --- |
| 3 | FR3-EX005 | Task 1 FR1-EX010 can hide *Est-ce que* before a proposition. Task 2 FR-A1-02-RECALL-2 hides *Tu habites* and FR-A1-02-RECALL-1 hides *à* before a city. |
| 9 | FR7-ET001, FR7-ET005, FR7-ET009 | Task 7 FR-A1-07-RECALL-1 tests third-person *est*. Task 8 FR7-EX005 tests *est* for location, FR7-EX004 tests *dans*, and FR7-EX006 tests *un café*. Task 9 FR7-ET002 introduces *on est* as a conversational alternative to *nous sommes*. There is no separate target for *on* here. |
| 9 | FR7-ET010, FR7-ET011 | Task 5 FR-A1-05-RECALL-2 and FR-A1-05-RECALL-1 test *je suis* and *tu es*. Tasks 2 and 8 supply the location blanks. |
| 12 | FR34-EX005 | Task 1 FR1-EX005 hides *Je m’appelle* before a different name. |
| 25 | FR30-EX006 | The ten digits have individual blanks in tasks 10 (*deux*), 11 (*zéro*, *sept*), 12 (*un*), 13 (*quatre*, *six*), 22 (*trois*, *cinq*) and 23 (*huit*, *neuf*). Use a digit cue for each. |
| 26 | FR36-EX006 | Task 25 FR-A1-25-RECALL-2 hides *C’est bien*. Task 24 FR33-EX005 supports a projected blank for a compound number. Tasks 16 and 22 test *vingt* and *cinq*. |
| 33 | FR38-EX009 | Task 23 FR15-EX006 tests *Le train*, *part*, *heures* and *à neuf heures*. Task 30 FR36-N-DIX-HUIT tests *dix-huit* in a different sentence. |

## Verification

The final review covered the 61 tasks, one pack and the level, plus the eight shared skills and three supporting concepts with existing A1 audit records. All 74 saved reviews matched the revisions checked. Six findings referred to retired skill or concept IDs. I checked their replacements before clearing those records and removed the two obsolete month pack records. Other review records were left alone.

The French analysis, construction and pattern realization test selection passed all 89 tests. This review concerns the OpenL2 preview and exported schedule. It does not establish how an application supplies hints or how learners perform.

After `bbb5c1c` I rerendered all 63 task, pack and level checks. Only tasks 11, 12 and 45 and the level changed. I reviewed the new blanks and exchanges and saved those four updated revisions. The compiled schedule still matched every walkthrough. Running `openl2 validate courses/cefr/fr/a1 --scope focus --require-audit` returned zero errors and zero warnings. The 44 partial linguistic checks are separate from that result.
