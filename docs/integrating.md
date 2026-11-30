# Integrating OpenL2

OpenL2 separates **curriculum and language-knowledge definitions** from **learner delivery**. Learning apps, flashcard tools, audio generators, and media analyzers can all consume the same compiled courses.

## Core architectural boundary

- **OpenL2 owns:** Concept and Skill identities, prerequisite and introduction order, authored Tasks/Lessons/Exercises, annotations, and quality validation.
- **Your application owns:** Learner state (recognition vs. production mastery), spaced-repetition scheduling, modality selection, speaking/roleplay coaching, and runtime L1 adaptation.

## Compiling courses in Python

Use `compile_level_export` to load a resolved, validated level with its compiled tasks, concepts, and teaching plans:

```python
from pathlib import Path
from openl2.courses.exports.compiler import compile_level_export

level = compile_level_export(Path("courses/calling-in-sick"))
print(level.language, level.level, len(level.tasks))

for task in level.tasks:
    print(task.task_id, "→", task.outcome)
    for concept in task.concepts:
        print(" ", concept.ref, f"({concept.kind})", "sources:", len(concept.sources))
```

### Key compiled types (`openl2.courses.exports.models`)

- **`CompiledLevel`**:
  - `level_dir`, `framework`, `language`, `level`, `validation_closure`, `exercise_source`
  - `tasks: tuple[CompiledTask, ...]` (also `level.task_by_id`)
  - `level_outcomes: tuple[LevelOutcome, ...]`
  - `skills`, `skill_records`, `concept_catalog`, `target_inventory`
- **`CompiledTask`**:
  - `task_id`, `index`, `outcome`, `register`, `source_path`, `task_source`
  - `concepts: tuple[CompiledConcept, ...]` (also `task.concept_refs`, `task.concept_by_ref`)
  - `level_outcome_refs`, `integrative_modalities`, `prior_teaching`, `prerequisites_by_ref`, `teaching_plan`
- **`CompiledConcept`**:
  - `ref`, `kind`, `concept`, `concept_key`, `sense`, `pos`, `support_only`
  - `skill`, `skill_type`, `skill_key`, `realizes_concept`
  - `sources: tuple[ConceptSource, ...]` (every presentation, utterance, or dialogue turn where the Concept appears)

### Building a learner model

Key learner mastery state on **`(language, concept_key)`** (or `(library, concept_key)`), **not** on a bare `concept_key` alone. Concept keys are canonical within one language library, not globally across languages—for example, both English and Dutch export `payment-card` (`card` in English vs. `met pin` in Dutch). For Skill Concepts, pair `language` with `skill_key` and `concept_key`.

Because `CompiledConcept` preserves `kind`, `sense`, and `realizes_concept`, and `CompiledTask` preserves `prerequisites_by_ref` and `prior_teaching`, your runtime can track recognition vs. production separately and select targeted practice for gaps.

## Built-in exporters

List registered exporter plugins:

```bash
openl2 plugins list
```

### Anki

Export Concept notes and card previews from authored task material:

```bash
openl2 anki --help
```

### Jetway

Publish validated courses to a Jetway instance (runs static validation and publication readiness before any network calls):

```bash
openl2 jetway login
openl2 jetway publish courses/cefr/en --visibility private
```

> **Prerequisite boundary:** Jetway's exported `concept_sets[].depends_on_concept_set_keys` carries **Concept Set–level** dependencies only. Individual Concept prerequisites declared on a set (such as requiring `I` and `you` before a `have` possession set) are enforced by OpenL2 during validation and compilation (`CompiledTask.prerequisites_by_ref`) and are filtered out of `depends_on_concept_set_keys`. If your runtime needs Concept-level prerequisite edges for adaptive sequencing, read `CompiledTask.prerequisites_by_ref` directly from `compile_level_export`.

To preview finished levels locally while later levels are still in progress:

```bash
openl2 jetway publish courses/cefr/en \
  --jetway-url http://localhost:3000 \
  --local-preview-through a1
```

## Registering a third-party plugin

External packages can advertise themselves to `openl2 plugins list` and `openl2.plugins.registry.list_plugins()` by declaring an entry point in the `openl2.plugins` group:

```toml
[project.entry-points."openl2.plugins"]
my_target = "my_package.openl2_plugin"
```

In `my_package/openl2_plugin.py`:

```python
from openl2.plugins.registry import OpenL2Plugin, register_plugin

register_plugin(
    OpenL2Plugin(
        name="my_target",
        package="my_package",
        description="Export OpenL2 courses to My Target.",
        commands=("my-target-export",),
    )
)
```

> **Note:** `OpenL2Plugin` registers discovery metadata only—it does not automatically mount a subcommand onto `openl2`. Ship your own CLI entry point (for example, `my-target-export`) that calls `compile_level_export(...)`, and list its command names in `commands` for discoverability.

See `src/openl2/plugins/anki/` and `src/openl2/plugins/jetway/` for reference exporter implementations.
