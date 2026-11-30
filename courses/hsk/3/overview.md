# HSK 3.0 Level 3 Overview

This level follows the **November 2025 HSK syllabus**, effective July 2026.
“HSK 3” here means HSK 3.0 Level 3, not the older 600-word HSK 2.0 exam.

Primary source: [国际中文教育中文水平等级标准·HSK考试大纲（2025年11月）](https://hsk.cn-bj.ufileos.com/3.0/%E6%96%B0%E7%89%88HSK%E8%80%83%E8%AF%95%E5%A4%A7%E7%BA%B21219.pdf)

## Level boundary

An HSK 3.0 Level 3 learner can handle short everyday communication about
life, study, and work using longer simple sentences and some compound
structures. The learner can report a short sequence, compare options, explain
a practical choice, and find main ideas and details in short narrative or
expository material.

The 2025 syllabus introduces 500 Level 3 words, for 1,000 cumulative words.
This course assigns each of those 500 exact Concepts to one lesson at Level 3;
there are no duplicate target owners. Orthography Concepts and character
recognition are generated and scheduled by Jetway at runtime.

## Authored task progression

The level contains **30 bounded communicative tasks** (ordered in `tasks.yaml`),
covering social, travel, shopping, dining, health, home, family, study,
workplace, environment, arts, sports, and cultural topics.

Core lessons own new Skills and the principal vocabulary for each task.
Integrative lessons combine scripted `perform` and open `role_play` (with
`example_scenario`) across both `listening_speaking` and `reading_writing`
modalities, supplemented by dedicated `reading`, `writing`, and `listening`
lessons (such as `order-and-review-a-meal`, `invite-someone-to-an-event`,
`give-an-office-status-update`, and `describe-a-delayed-train-journey`).
Expansion lessons add four to seven exact syllabus Concepts in a coherent
interaction.

## Expected performance

Learners should be able to:

- participate briefly in everyday, study, and workplace exchanges
- report simple sequences, compare options, explain choices, and give basic
  practical advice
- understand the main idea and selected details in short supported narrative
  and expository material
- use some simple compound structures without attempting sustained discussion
  or abstract argument
- write a short practical message, notice, email, or narrative when the
  runtime supplies an appropriate text interaction

## Modality boundary

The official Level 3 task syllabus includes practical reading and short
writing. OpenL2 cannot currently force text mode or attach a specific written
artifact to a Perform, so authored tasks provide the communicative content but
do not guarantee those modalities. Concrete task gaps are tracked in
`../GAPS.md`; no placeholder lessons or `required_evidence` fields are used.
