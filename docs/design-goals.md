# Design Goals

Most language learning today is stuck between two broken worlds:

- **Closed apps** — One-size-fits-all tracks locked in proprietary databases, with learner progress trapped inside.
- **Unstructured tools & pure-LLM tutors** — Flashcard decks, PDFs, and chat prompts with no prerequisite graph, where LLMs hallucinate difficulty and forget what a learner already knows.

OpenL2 takes an opinionated stance on how language knowledge, curricula, and learner state should be modeled instead.

## 1. Language libraries and curricula should be an open commons

Every language app currently rebuilds the same grammar rules, vocabulary lists, and beginner progressions behind closed doors. OpenL2 publishes canonical language libraries and open curricula under CC BY-SA 4.0 so educators, communities, and developers can build on a shared foundation instead of starting from scratch.

## 2. Language apps should be an open ecosystem

Learners rarely stay inside a single tool—they combine courses, flashcard decks, readers, and conversation tutors over years of study. With shared Concept identities and the `openl2-study` interchange format, learner memory moves freely across apps and plugins, letting tools compete on learning experience rather than lock-in.

## 3. Model linguistic knowledge, not flashcards

A flashcard is a UI artifact, not a unit of knowledge. OpenL2 models typed **Lexical Concepts**, assessable grammatical **Skills**, **Communicative Expressions**, and **Orthography**—so apps can diagnose *why* a learner struggled, credit implicit reuse when a word or Skill appears in a real conversation, and schedule contextual reviews instead of repeating stale cards.

## 4. Make teaching decisions explicit

Authors can trace a level outcome to the tasks that teach it, inspect the prerequisites for each task and see how the compiler scored the difficulty of a passage.

For beginners we favor [short spoken exchanges](choosing-integrative-lessons.md) because authors can plan exactly when learners will need earlier vocabulary and grammar again. The course records the dialogue and its teaching targets. Applications decide when to offer a hint, a replay or a model answer.

## 5. Curricula should be forkable, not one-size-fits-all

Traditional courses are rigid because changing a single lesson means manually tracing side effects across dozens of others. By separating canonical language libraries (`libraries/<lang>/`) from course sequencing (`courses/<course>/`) and checking prerequisites automatically, OpenL2 makes it practical to fork and compile a course for a specific job, city, or goal—just like software.

## 6. AI should draft; compilers should verify

LLMs are great at drafting natural dialogues, examples, and explanations—and terrible at enforcing curriculum invariants across 100 lessons. OpenL2 pairs human and AI authoring with a deterministic compiler and Universal Dependencies (UD) parser so prerequisites, new-concept dose, grammar coverage, and semantic audits are machine-checked on every edit.

## 7. Bridge structured study and authentic immersion

Classroom courses and real-world media usually live in separate silos. Because OpenL2 grounds grammatical Skills in deterministic UD patterns on a canonical `0–100` proficiency scale, the *same* model that validates a course also analyzes real-world articles, podcasts, and transcripts—pinpointing exact vocabulary and grammar gaps to surface *i+1* immersion material.

## 8. Learn any language from any language—including low-resource languages

Most tools hardcode English as the base language, CEFR as the only ruler, and heavy commercial infrastructure as a prerequisite. OpenL2 is designed around a **minimal authoring surface**:

- **Study-language first:** Lexical senses are written in the target language, so one German or Japanese library serves learners from any first language without duplicating the linguistic graph.
- **Framework-agnostic:** Difficulty lives on a canonical `0–100` scale that maps cleanly onto CEFR, HSK, JLPT, or custom level bands.
- **Accessible to low-resource & heritage languages:** Plain YAML in Git, `validation.closure: open` for compact focused courses, and progressive linguistic tooling mean communities can build structured, open courses for languages commercial apps ignore.
