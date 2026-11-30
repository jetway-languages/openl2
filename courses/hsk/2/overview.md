# HSK 3.0 Level 2 Overview

This level follows the **November 2025 HSK syllabus**, effective July 2026.
“HSK 2” here means HSK 3.0 Level 2, not the older HSK 2.0 exam.

Primary source: [国际中文教育中文水平等级标准·HSK考试大纲（2025年11月）](https://hsk.cn-bj.ufileos.com/3.0/%E6%96%B0%E7%89%88HSK%E8%80%83%E8%AF%95%E5%A4%A7%E7%BA%B21219.pdf)

## Level boundary

An HSK 3.0 Level 2 learner can sustain short exchanges about familiar social
and daily-life topics. Compared with Level 1, the learner combines simple
sentences more freely, gives short reasons or comparisons, and extracts
specific information from short supported texts.

The 2025 syllabus introduces 200 Level 2 words, for 500 cumulative words. Each
word is represented by a scheduled Concept at Level 2. A small number of
additional Skill Concepts make required comparison, route, and social formulas
explicit, so the authored target count is not itself the vocabulary-list count.
Orthography Concepts and character-recognition scheduling remain a Jetway
runtime concern and are not authored as lesson targets.

## Authored task progression

The level contains **20 bounded communicative tasks** (ordered in `tasks.yaml`),
covering daily exchanges across personal info, schedules, trips, directions,
weather, dining, shopping, health, leisure, study, work, and cultural customs.

Core lessons introduce the principal language for each outcome. Integrative
lessons combine scripted `perform` and open `role_play` (with `example_scenario`)
across both `listening_speaking` and `reading_writing` modalities, supplemented
by dedicated `reading`, `writing`, and `listening` lessons (such as
`give-a-simple-route`, `explain-a-schedule-change`, and
`compare-todays-weather`). Expansion lessons add four to seven exact syllabus
Concepts in a relevant interaction.

## Expected performance

Learners should be able to:

- manage brief exchanges about family, study, work, shopping, dining, health,
  transport, weather, and leisure
- ask and answer connected simple questions, give a short reason, and make a
  basic comparison
- understand common notices, messages, labels, routes, and forms with support
- write simple personal or study information when the runtime supplies an
  appropriate text interaction
- remain understandable in predictable situations with clear, relatively slow
  input and contextual support

## Modality boundary

The official Level 2 task syllabus includes reading and controlled writing,
including basic forms. OpenL2 cannot currently force a Perform into text mode
or represent structured form fields, so the course does not claim guaranteed
reading or writing coverage from these tasks. The affected cases are tracked
in `../GAPS.md` rather than represented with placeholder lessons.
