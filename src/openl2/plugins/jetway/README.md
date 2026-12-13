# Jetway exporter

Use the Jetway plugin to publish a compiled OpenL2 course. For example, to publish a private copy of the German CEFR course, run these commands from the repository root.

```bash
openl2 jetway login
openl2 jetway publish courses/cefr/de --visibility private
```

Run `openl2 jetway publish --help` for the available visibility and destination options.

## Prerequisites in the export

The Jetway field `concept_sets[].depends_on_concept_set_keys` contains only dependencies between Concept Sets. A set can also require individual Concepts. For example, the set for possession with *have* might require *I* and *you*.

OpenL2 checks individual prerequisites during validation and compilation. If you need these dependencies for adaptive sequencing, read `CompiledTask.prerequisites_by_ref` from `compile_level_export`.
