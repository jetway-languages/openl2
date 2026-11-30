<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/src/assets/openl2-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="website/src/assets/openl2-logo-light.svg" />
    <img alt="OpenL2" src="website/src/assets/openl2-logo-light.svg" width="180" />
  </picture>
</p>

**An open model for language knowledge and curricula.**

Typed language libraries, forkable curricula, and a compiler for second-language learning.

**[Website & Docs](https://jetway-languages.github.io/openl2/)** · **[Browse Curricula](https://jetway-languages.github.io/openl2/courses/)** · **[Language Libraries](https://jetway-languages.github.io/openl2/libraries/)** · **[Specification](https://jetway-languages.github.io/openl2/spec/overview/)** · **[Discord (`#openl2`)](https://discord.gg/34jKdMJzcC)**

---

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

## Explore on the website

Full documentation, interactive reference sites, and format specifications are published at **[jetway-languages.github.io/openl2](https://jetway-languages.github.io/openl2/)**:

- **[Getting Started & Guides](https://jetway-languages.github.io/openl2/guides/getting-started/)** — Install, connect an AI agent (MCP), adapt a course, analyze text difficulty, and integrate in Python.
- **[Open Curricula](https://jetway-languages.github.io/openl2/courses/)** — Browse CEFR (6 languages), HSK, JLPT, Lingua Latina, and focused courses (`courses/`).
- **[Language Libraries](https://jetway-languages.github.io/openl2/libraries/)** — Shared grammar skills, UD patterns, expressions, and lexicons across 9 languages (`libraries/`).
- **[Format Specification](https://jetway-languages.github.io/openl2/spec/overview/)** — Schemas for Concepts, Skills, Libraries, Courses, Tasks, and Study Interchange (`docs/` & `spec/`).

## Community & Contributing

OpenL2 grew out of [Jetway](https://jetway.ai) (by Dan Diephouse / [Jetway Languages](https://jetway.ai/about)). Join the **`#openl2`** channel on the **[Jetway Languages Discord](https://discord.gg/34jKdMJzcC)** to discuss the specification, language libraries, or curricula.

Contributions are welcome across three areas:

- **Language Libraries (`libraries/`):** Add or refine grammar skills, UD dependency patterns, expressions, and lexicon entries.
- **Open Curricula (`courses/`):** Improve existing progressions, fix annotations, or author new focused courses.
- **Compiler, CLI & Plugins (`src/openl2/`):** Improve validation, analysis, exporters, or MCP authoring tools.

To run checks locally:

```bash
python -m pip install -e ".[dev]"
openl2 validate courses/calling-in-sick
pytest -q -n auto --dist loadfile
```

By contributing, you agree that code/specification/documentation changes are licensed under **Apache-2.0** and curriculum/library content under `courses/` and `libraries/` is licensed under **CC BY-SA 4.0**.

## Licensing & Status

- **Code, specification, and documentation:** [Apache License 2.0](LICENSE)
- **Course & library content (`courses/`, `libraries/`):** [CC BY-SA 4.0](courses/LICENSE)

OpenL2 is under active pre-1.0 development; schema and CLI changes are expected.
