<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/src/assets/openl2-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="website/src/assets/openl2-logo-light.svg" />
    <img alt="OpenL2" src="website/src/assets/openl2-logo-light.svg" width="180" />
  </picture>
</p>

**A typed model, compiler, and quality system for second-language learning.**

OpenL2 represents language knowledge and curricula—Concepts, Skills, Level Outcomes, Tasks, Lessons, and Exercises—as machine-readable, Git-friendly YAML. Courses can be authored by humans and AI agents, checked for prerequisite and pedagogical quality, adapted for specific learners, and compiled for any learning application.

## What an OpenL2 lesson looks like

Each Task pairs a concrete real-world outcome with lessons whose target-language spans link directly to shared Concepts and Skills:

```yaml
task: calling-in-sick.en.report-absence
outcome: start a sick call, say you are not feeling well, and clearly say you cannot work today
lessons:
  - type: core
    title: Sorry for the short notice.
    concepts: [call in sick, lex-come-in, feel adjective, Sorry for the short notice]
    exercises:
      - type: presentation
        id: sick-call-meaning
        presentation_concepts: [call in sick]
        explanation: "`Call in sick` signifie prévenir son employeur qu'on ne peut pas travailler parce qu'on est malade."
        text: I'm calling in sick today.
        annotated_text: I'm [calling in sick](concept:call in sick) today.
  - type: role_play
    modalities: [listening_speaking, reading_writing]
    role_play:
      title: Prévenir de son absence
      character_name: Alex
      character_role: Your manager
      opening_question: Hi, it's Alex. Is everything OK?
```

From that source, OpenL2 validates references and teaching order, publishes a browsable **Course Reference** site, exports to **Anki** or **Jetway**, and tracks which reviews go stale when you edit.

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/jetway-languages/openl2.git
cd openl2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# Validate a course
openl2 validate courses/calling-in-sick

# Publish a static Course Reference site
openl2 site course courses/calling-in-sick --out dist/calling-in-sick
```

## Documentation

### Start here
- [Getting started](docs/getting-started.md) — Install OpenL2, validate a course or library, publish a reference site, and connect an AI agent (MCP).
- [Build your first course](docs/first-course.md) — Complete, minimal 1-task course walkthrough from scratch.
- [Why this model?](docs/why-this-model.md) — Core pedagogical and architectural principles.

### For course authors
- [Authoring a course](docs/authoring-a-course.md) — Create a focused course, personalize an existing progression, and collaborate with an AI agent.
- [Quality and review](docs/quality-and-review.md) — CLI validation, MCP semantic audits, reviewed annotation matches, and passage analysis.

### For app & tool builders
- [Integrating OpenL2](docs/integrating.md) — Compile courses in Python (`CompiledLevel`, `CompiledTask`, `CompiledConcept`), build learner models, export to Anki or Jetway, and register plugins.

### Format specification
- [Specification overview](spec/overview.md) — How Concepts, Libraries, Courses, Tasks, and Study Interchange fit together.
- [Concepts, Skills, and annotations](spec/concepts-and-skills.md) — Concept kinds, IDs, `support_only`, `decomposition`, Skill types, and annotation syntax.
- [Language library format](spec/library-format.md) — `library.yaml`, shard layout (`skills/`, `lexicon/`, `expressions.yaml`), UD `pattern`/`roles`, and `_providers.yaml`.
- [Course format](spec/course-format.md) — `Course → Track → Level`, `course.yaml`, `level.yaml`, and `local_concepts.yaml`.
- [Tasks, Lessons, and Exercises](spec/tasks-and-lessons.md) — Task slugs, Lesson arcs, YAML examples for every lesson/exercise type, and target dose bounds.
- [Study interchange format](spec/study-interchange-format.md) — Draft JSON format for exchanging spaced-repetition state (FSRS, SM-2) and optional review history keyed to OpenL2 Concepts.

## Open courses & language libraries

Courses under `courses/` and shared language concept libraries under `libraries/` (`de`, `en`, `es-mx`, `fr`, `it`, `la`, `nl-nl`, `zh-cn`) are developed in the open under **CC BY-SA 4.0**:

| Course | Framework / Focus | Levels | Path |
| --- | --- | --- | --- |
| English | CEFR | A1–B1 | [courses/cefr/en](courses/cefr/en) |
| German | CEFR | A1–B1 | [courses/cefr/de](courses/cefr/de) |
| French | CEFR | A1–B1 | [courses/cefr/fr](courses/cefr/fr) |
| Italian | CEFR | A1–B1 | [courses/cefr/it](courses/cefr/it) |
| Dutch | CEFR | A1–B1 | [courses/cefr/nl](courses/cefr/nl) |
| Mandarin Chinese | HSK | Levels 1–6 | [courses/hsk](courses/hsk) |
| Latin | Custom | Levels 1–6 | [courses/latin](courses/latin) |
| Focused courses | Calling in Sick, French Subjunctive, Vineyard Spanish, German Everyday Confidence, and more | Single / Multi | [courses/](courses/) |

## Licensing

- **Code, specification, and documentation:** [Apache License 2.0](LICENSE)
- **Course content (`courses/`):** [CC BY-SA 4.0](courses/LICENSE)

## Status

OpenL2 is under active pre-1.0 development; schema and CLI changes are expected.
