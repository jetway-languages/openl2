# Specification overview

OpenL2 separates **language knowledge**, **curriculum sequencing**, and **learner study state** into distinct, composable formats so courses, libraries, and learning apps can evolve independently.

## Core components

- **Concepts & Skills** ([concepts-and-skills.md](concepts-and-skills.md)) — The atomic units of language knowledge (`lexical`, `communicative_expression`, `skill`, and `orthography`), typed Skill categories, and inline span annotations.
- **Language Libraries** ([library-format.md](library-format.md)) — Shared, SemVer-versioned, L1-independent inventories (`libraries/<lang>/`) of canonical Concepts, Universal Dependencies Skill patterns, and provider sets.
- **Courses** ([course-format.md](course-format.md)) — Named single-language progressions (`Course → Level`) defining *what* to teach, *in what order*, exit criteria (`level.yaml`), and optional course-local Concepts (`local_concepts.yaml`).
- **Tasks, Lessons, and Vocab Packs** ([tasks-and-lessons.md](tasks-and-lessons.md)) — Communicative Spine Tasks, lesson arcs (`core`, `perform`, `role_play`, `listening`, `reading`, `writing`, `video`), optional off-spine `vocab_packs` (`topical` and `exam`), and authored exercise schemas.
- **Study Interchange** ([study-interchange-format.md](study-interchange-format.md)) — Portable JSON format (`openl2-study`, draft `0.1.0`) for exchanging spaced-repetition memory state and optional review history between learning applications.

## How they fit together

| Layer | Format | Owned by | Changes when… |
| --- | --- | --- | --- |
| Concepts & Libraries | YAML (`libraries/<lang>/`) | Language maintainers | Language inventory or UD patterns improve |
| Courses & Tasks | YAML (`courses/<id>/`) | Curriculum authors | Teaching order, lessons, or exercises change |
| Study Interchange | JSON (`.openl2-study.json`) | Learners & learning apps | A learner reviews or studies |

## Language codes

Across all OpenL2 specifications (`language` and `instruction_language`), languages are represented as **lowercase [BCP 47](https://www.rfc-editor.org/info/bcp47) language tags** using hyphens (e.g., `de`, `en`, `es-mx`, `zh-cn`, `ja-jp`, `pt-br`). Use a base language subtag when region does not matter (`de`, `fr`, `la`), and include a region subtag when distinguishing varieties (`es-mx` vs. `es-es`, `zh-cn` vs. `zh-tw`).
