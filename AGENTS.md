# OpenL2 AI Coding Instructions

- Never import in the middle of a file.
- Do not write summary documents unless explicitly asked.

## Environment Setup

Activate the conda environment first:

```bash
conda activate openl2
```

Python 3.14 is used throughout.

## Course Inventory Mutations

All mutations to course inventory YAML go through typed operations in
`src/openl2/courses/operations.py`. Use typed operations for changes to
identities, Concept Set membership, task structure, and teaching ownership
that require related references to change together.

Use the exposed MCP authoring tools for course-content edits, including teaching
prose, explanations, example sentences, and dialogue material. Preserve stable
IDs and references, run source validation, and review the affected material
afterward. If a tool cannot represent a required field, report and fix that
tooling gap rather than editing course YAML directly. See
[Authoring a course](docs/authoring-a-course.md).

- MCP tools and focused CLI workflows compile requests to `Operation`
  instances and apply them through `CourseWorkspace.apply(...)` or
  `CourseWorkspace.apply_all(...)`.
- Public inventory mutations require the latest `content_hash` from
  `get_course_inventory`; it covers the inventory and ordered task source.
  Never add a last-write-wins inventory endpoint.
- Do not add new inventory or structural mutation APIs that edit course YAML inline.
- New mutation primitives go in `src/openl2/courses/operations.py`, or stay
  in `refactor.py` behind an operation wrapper.
- Inventory operations must report affected audit checks so their saved results
  become stale when relevant content changes.
- Consolidate task, task-material, lesson, and exercise semantic audit into one
  holistic walkthrough check per task (`task:<level>:<task_id>`) and one per
  Vocab Pack (`vocab_pack:<level>:<pack_id>`), while keeping object-level
  finding `object_ref`s (`task:...`, `task_material:...`, `lesson:...`,
  `exercise:...`, `vocab_pack:...`).
- Audit trail is git. Operations do not snapshot or roll back; if an apply
  fails mid-stream, recover with git.

See `src/openl2/courses/operations.py`,
`src/openl2/courses/workspace.py`, and the operation tests for the current
design.

## MCP Contracts

Every registered MCP tool must declare typed inputs and outputs, including
nested records. Use closed models for stable objects; reserve recursive JSON
values for caller-authored evidence and rule-specific diagnostic details.
Do not expose `Any`, untyped dictionaries, or unresolved union branches.
Keep the registration-time schema guard and transport contract tests passing.
Keep each advertised input below the client's 5 KB compaction limit. A valid
JSON Schema alone is insufficient: verify client rendering when changing a
large contract. Use typed preparation handles for mixed refactor batches.

## Architecture Overview

OpenL2 is a typed course-authoring toolkit for second-language acquisition. It
models shared per-language libraries (`libraries/<lang>/`), course-local
extensions (`local_concepts.yaml`), Concept Sets, genuine Skills, tasks,
lessons, annotations, typed constructions/slot types, quality gates, and
framework-aligned or custom progressions.

### Key Concepts

**Concepts** are exact study targets. Lexical Concepts are independently
meaningful words or lexicalized expressions with target-language senses. Skill
Concepts are grammatical forms or patterns practiced under one genuine Skill.
Communicative expression Concepts pair a conventional expression with its communicative sense
and have no Skill. Orthography Concepts are optionally authored exact written forms
with no Skill or sense; Jetway may also derive them at runtime.

**Concept Sets** are course-local authoring groups. Optional `kind` supplies the
kind for every member; conflicting member kinds are rejected. Without a set
kind, each member declares its kind. A Skill set defines one nested `skill`
(name and type) shared by its ordered Skill Concepts. Other kinds have no Skill.

**Skills** are abilities a learner can practice and be assessed on. Current
Skill types are `function_words`, `morphology`, `syntax`, `clause_linking`,
`word_order`, and `construction`. Vocabulary topics are Concept
Sets, not lexical Skills. Orthography is a Concept kind, not a Skill type;
phonology is not yet supported.

**Tasks** describe one observable learner outcome. A task may own one `core`
and one `perform` or `role_play` lesson in that order; optional off-spine
topical and exam vocabulary lives in level `vocab_packs`.
Named Listening and Video lessons may precede Perform/Role Play or occur later.
Video requires a YouTube URL; comprehension questions are optional and no Concepts are required.
Core lessons and optional Vocab Packs own Concept targets and exercises; Perform is
scripted while Role Play is open.
A listening-focused task may use Listening with comprehension questions instead
of Perform or Role Play; its outcome must describe receptive understanding.

**Courses** organize a language inventory, slot types, ordered tasks, lessons,
and level criteria into framework-aligned or custom progressions.

**Annotations** connect authored target-language spans to friendly
`concept:<text-or-id>` refs.

**Quality gates** separate mutation validation, publication readiness,
semantic audit, and filesystem source validation. Canonical semantic rules live
in the machine-readable `src/openl2/courses/course_rulebook/` package. The author
guide is `docs/authoring-a-course.md`.

Jetway publication must run static validation and publication readiness
(including fresh `task` and `vocab_pack` semantic walkthrough audits with no
unresolved `error` findings) before authentication or network writes. CLI
`openl2-course validate` warns on unchecked/stale `task` and `vocab_pack`
audits by default and fails when `--require-audit` is passed.

**Authoring quality rules** use the same course rulebook as semantic audit.
Concept proposal guidance and dictionary evidence are returned by
`prepare_concept_design`; the client selects the proposal. Skill scope,
decomposition, type selection, and Concept-generation guidance lives in
`openl2/mcp/authoring_guidance.py` and is returned by `prepare_skill_design`
until the Course Design Guide loader replaces that temporary source. These
procedures describe how to produce a proposal, not how to judge saved course
content. Language-specific Concept conventions remain in
`openl2/courses/concept_authoring_rules/` and are supplied as rulebook overlays.

Before expanding a course inventory, review [Authoring a course](docs/authoring-a-course.md)
and [Concepts, Skills, and annotations](spec/concepts-and-skills.md) and record
the bounded model, transfer examples and teaching evidence. This guide maps to
the canonical audit rules rather than defining a competing rule set.

**Audit runtime invariants** keep one independently versioned result per
semantic boundary (`concept`, `concept_set`, `skill`, `skill_cluster`, `task`,
`vocab_pack`, `level`, `course`). Within a consolidated `task` walkthrough
check, address lessons by lesson type or media lesson name and exercises by
authored exercise ID; positional indexes are only a legacy fallback for unsaved
or older ID-less input. Skill-cluster review is one track-wide check. Resolve
finding freshness in batches when returning a list or building validation
issues, and keep finding identity independent of human-readable message wording.
MCP preparation uses scope-aware page defaults and caps; `limit=0` selects the
default for the requested scope.

Keep function procedures, cross-package enforcement coverage, security
contracts, and unresolved implementation questions with their implementation
or in the YAML catalog. Public docs should present only the author-facing rules.

## Critical File Organization

```text
openl2/
├── courses/             # Authored course source (CC BY-SA 4.0)
├── docs/                # User and integrator guides
├── spec/                # Normative format specification
├── src/openl2/
│   ├── courses/         # Course model, validators, CLI, operations
│   ├── mcp/             # Course-design MCP server
│   ├── plugins/         # Exporter plugin registry (anki, jetway)
│   └── tokenizer/       # Language tokenizers
└── tests/               # Unit, integration, and browser tests
```

## Developer Workflows

### Running Tests

```bash
pytest
```

Run focused tests near the changed surface when possible:

```bash
pytest tests/test_task_material_constraints.py
pytest tests/test_jetway_sync.py
pytest tests/test_course_viewer.py
```

Tests use pytest with markers:

- `@pytest.mark.serial` - no parallel execution.

### Test Authoring Guidelines

- **Add to existing domain test files** instead of creating new 1–3 test `test_<fix>.py` splinter files unless introducing a new top-level subsystem.
- **No removed-feature tombstones or brittle prose/content snapshots:** don't add tests asserting deleted schemas/fields stay deleted, pinning exact sentences in shipped courses, or matching English wording substrings in rulebook/authoring YAML.
- **No trivial Pydantic/constant/wrapper tests:** don't test `extra="forbid"`, `Literal` rejection, static dict lookups, or test/benchmark helpers.
- **Reuse expensive fixtures at module scope:** avoid repeating `stdio_client` subprocess launches, live NLP pipeline calls (`stanza`/`udpipe`), or `tmp_path` course writes+compiles across `@pytest.mark.parametrize` cases when a shared read-only fixture or `SimpleNamespace` works.

### Linting

```bash
ruff check .
```

### Course Commands

```bash
openl2-course validate courses/cefr/en
openl2-course validate courses/cefr/en/a1 --only tasks
openl2-course audit courses/cefr/en/a1 task --scope focus
openl2-course view serve courses/cefr/en --watch --port 8765
```

### MCP Authoring

The course-design MCP server is registered as:

```bash
openl2-course-design-mcp
```

Use MCP inspection and typed tools for inventory and coordinated structural
edits. Direct material edits follow the workflow above. The server's tool list
is generated from the registered FastMCP tools, function docstrings, and
Pydantic schemas.

## Project-Specific Patterns

### Language Codes

Use `openl2/languages.py` constants. Example:
`LANGUAGE_NAMES["pt-br"]` -> `"Portuguese (Brazilian)"`.

Supported: `de`, `en`, `en-uk`, `en-us`, `es`, `es-mx`, `es-es`, `fa`, `fr`,
`it`, `ja-jp`, `ko-kr`, `la`, `pl`, `pt-br`, `pt-pt`, `ru`, `sa-lk`, `ta-in`,
`uk`, `zh-tw`, `zh-cn`.

Include determiners in lexical noun concepts for gendered languages according
to the language-specific citation rules.

### Type System

Pydantic 2.x is used throughout for validation. Use `@field_validator` and
`@model_validator` for complex validation rules.

Course task files use discriminated Pydantic models for exercise types. Invalid
exercise shapes should be rejected by the schema whenever possible, with
cross-record checks in validators and judgment-heavy pedagogy checks in the
semantic audit rulebook.
