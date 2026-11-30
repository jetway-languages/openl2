# HSK Course Gaps

This is a running list of known gaps in the HSK 3.0 course (Levels 1–6) against
the November 2025 syllabus. Entries here track remaining authoring and
cross-system work.

## Reading, writing, and listening coverage

OpenL2 now supports explicit `reading`, `writing`, `listening`, and open
`role_play` lesson contracts as well as `reading_writing` modalities on
integrative lessons. Initial coverage has been added across Levels 1–3:

- **Open `role_play` (with `example_scenario`)**: Level 2 (`choose-clothes-in-a-shop`,
  `arrange-a-weekend-activity`) and Level 3 (`order-and-review-a-meal`,
  `report-a-lost-bank-card`, `compare-two-products`).
- **Explicit `reading`**: Level 1 (`describe-a-school-day`), Level 2
  (`give-a-simple-route`), Level 3 (`order-and-review-a-meal`,
  `invite-someone-to-an-event`).
- **Explicit `writing`**: Level 2 (`explain-a-schedule-change`), Level 3
  (`invite-someone-to-an-event`, `give-an-office-status-update`).
- **Explicit `listening`**: Level 1 (`order-a-simple-meal`), Level 2
  (`compare-todays-weather`), Level 3 (`describe-a-delayed-train-journey`).
- **`reading_writing` modality**: enabled on all Level 2 and Level 3 `perform`
  and `role_play` lessons.

### Remaining task-specific modality opportunities

- Level 1 `say-when-you-are-free`, `ask-where-nearby-places-are`, and
  `choose-and-pay-for-an-item` would benefit from additional calendar, sign,
  and price-tag `reading` lessons.
- Level 2 `describe-classmate-appearance-and-birthday`, `ask-a-name-formally`,
  and `share-new-year-customs` would benefit from form-reading and written
  greeting `reading`/`writing` lessons.
- Level 3 `report-a-lost-bank-card`, `share-arts-event-information`,
  `describe-a-sports-match`, `describe-a-modern-city-change`, and
  `explain-a-study-plan` would benefit from additional notice, schedule, city
  guide, and course-plan `reading`/`writing` lessons.
- Structured form-filling (field-by-field controlled production) still does not
  have a dedicated OpenL2 exercise shape beyond open `writing` prompts.

## Levels 4–6 syllabus alignment

- `4/vocab.md` (~972 rows), `5/vocab.md` (~1,060 rows), and `6/vocab.md`
  (~1,124 rows) were imported from the older 2021 HSK 3.0 draft rather than the
  November 2025 exam syllabus (which specifies 1,000 / 1,600 / 1,800 new words
  for Levels 4–6, reaching 2,000 / 3,600 / 5,400 cumulative words).
- Replace `4/vocab.md`–`6/vocab.md` from the official November 2025 PDF and
  extend `grammar_spine.md` to Levels 5–6 before authoring HSK 4–6 tasks.

## Orthography

- The HSK course does not author Orthography Concepts or character-recognition
  lessons. Jetway generates Orthography Concepts explicitly and owns their
  scheduling and recognition practice at runtime.
- Because orthography is runtime-derived, OpenL2 does not yet verify that the
  generated character inventory fully covers the official character targets
  for each HSK level. This needs an eventual cross-system coverage check, not
  authored character Concepts added merely for bookkeeping.

## Course-wide follow-up

- Add a cross-system report that compares Jetway-generated Orthography
  Concepts with the official recognition-character inventory by HSK level.
- Continue expanding `role_play`, `reading`, `writing`, and `listening`
  coverage across remaining Level 1–3 tasks before authoring HSK 4.
