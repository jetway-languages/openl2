# English A1 and A2 quality pass

## Goal

Bring the OpenL2 CEFR English A1 and A2 courses to an exceptionally high
standard of pedagogical quality, naturalness, coherence and technical
correctness. Resolve all outstanding issues and independently verify
the result.

Work persistently and autonomously until the goal is achieved. This is
an implementation, curriculum development and quality improvement task.
Do not stop after producing an audit, recommendations or a plan.

## Context

Work from the OpenL2 repository root. English course material is in
`courses/cefr/en`. The adjacent `../jetway-monorepo` is available as a
reference implementation for understanding how learners actually
encounter the material.

Read `AGENTS.md` and the relevant documentation, particularly

- [Choosing integrative lessons](../docs/choosing-integrative-lessons.md)
- [Authoring a course](../docs/authoring-a-course.md)
- [Quality and review](../docs/quality-and-review.md)
- [Design goals](../docs/design-goals.md)
- The [course rulebook](../src/openl2/courses/course_rulebook/) and
  [English-specific authoring rules](../src/openl2/courses/concept_authoring_rules/)
- The exit criteria for [A1](../courses/cefr/en/a1/level.yaml) and
  [A2](../courses/cefr/en/a2/level.yaml)

Inspect the working tree and current commit before making changes.
Preserve existing work. Commit `35840d2` records the previous English
curriculum and audit baseline, including the tooling changes in `3854f55`.
Work from the current checkout and establish a fresh baseline.

| Previous review | A1 | A2 |
| --- | ---: | ---: |
| Tasks | 88 | 91 |
| Vocabulary packs | 2 | 12 |
| Outstanding semantic warnings | 5 | 13 |
| Broader validation warnings, including semantic findings | 197 | 109 |
| Text fields with incomplete automatic linguistic checks | 207 | 713 |

Treat these as starting points. Discover additional issues independently.

## Pedagogical philosophy

Preserve the philosophy established in the integrative lesson guide.

- At A1 or similar beginner levels, favor short, natural spoken
  exchanges, particularly Perform lessons.
- Introduce bounded Role Play when learners have acquired enough
  language to make meaningful independent choices.
- At A2, give greater weight to independent interaction, comprehension
  and production. Choose the lesson format appropriate to the task.
- Distinguish teaching a capability from testing it. A conversation
  can develop several capabilities simultaneously.
- Give learners genuine opportunities to read, listen, write and speak
  across the course.
- Do not impose arbitrary lesson-type ratios or mechanically reproduce
  CEFR assessment formats.
- Favor meaningful retrieval, spaced reuse, recombination and transfer
  over repetitive drills or artificial vocabulary coverage.
- Keep OpenL2 application-independent.

Do not introduce new lesson types, scaffolding levels, scenario support
fields or stimulus schemas. Work within the existing lesson model.

## Workstreams

### 1. Longitudinal curriculum review

Review A1 and A2 together as a continuous learning experience.

For every significant communicative capability, trace

- Where the necessary language is introduced.
- Where it receives meaningful controlled practice.
- Where it is retrieved in subsequent tasks.
- Where it is combined with previously learned language.
- Where the learner must independently decide how to use it.
- Whether the learner receives adequate preparation before that point.
- Whether the capability continues to receive practice after introduction.

Examine the progression of vocabulary, grammar, constructions,
communicative functions and interaction complexity.

Identify and repair gaps, premature demands, redundant teaching,
forgotten concepts, excessive cognitive load and missed opportunities
for consolidation.

Pay particular attention to the transition from A1 to A2. The previous
distribution changed from 84 Perform lessons and 3 Role Plays in A1
to 5 Perform lessons and 86 Role Plays in A2. Investigate whether
that transition is pedagogically justified, task by task.

Review the handoff into existing B1 material for continuity.

### 2. Integrative lesson quality

Review every Perform, Role Play, Listening, Reading and Writing lesson
using the updated renderer. Evaluate the experience from the learner's
perspective.

#### Perform

- Read the conversation aloud.
- Ensure every expected reply has a clear conversational purpose.
- Ensure the learner possesses the facts necessary to respond.
- Remove unnatural repetition, stacked alternatives, manufactured
  misunderstandings and unnecessary exchanges.
- Consider both translated-cue delivery and audio-only delivery.
- Preserve meaningful opportunities to initiate, clarify and respond.

#### Role Play

- Verify that the learner has sufficient previously taught language.
- Ensure goals are concrete, achievable and appropriate to the level.
- Ensure partner instructions create a believable interaction.
- Simulate several plausible learner responses, including refusals,
  misunderstandings, clarification requests and alternative solutions.
- Verify that the scenario works beyond its illustrative transcript.
- Simplify or convert unsuitable Role Plays to Perform where appropriate.

#### Receptive and written lessons

- Ensure the learner genuinely needs to understand the source.
- Ensure the source and questions are natural and level-appropriate.
- Remove answer leakage, ambiguous questions and unnecessary demands.
- Ensure writing assignments have a plausible recipient and purpose.
- Connect supplementary activities to the task they serve.

Investigate the long stretch at the beginning of A2 without dedicated
listening, reading or writing opportunities. In the previous review,
the first Listening, Reading and Writing lessons were in tasks 42, 51
and 54 respectively. Trace both the voice and text paths. Improve the
progression where there is a meaningful pedagogical reason.

### 3. Core exercise quality

Review every Core exercise through the actual renderer, including
presentations, utterances, cloze previews and available hint inputs.
Distinguish authored and inferred spans from projected blanks. For grammar,
try hiding only the target form. Record what stays visible and what a short
French meaning cue could convey without giving away the answer. Try another
blank before flagging a sentence. Judge generated exercises separately.

Check for

- Natural, idiomatic contemporary English.
- Accurate, concise and useful French explanations.
- Answerability and sufficient context.
- Ambiguous blanks and multiple equally valid answers.
- Answers revealed by surrounding text or hints.
- Accidental duplication and excessive repetition.
- Incorrect senses, constructions, spans or grammatical annotations.
- Exercises that practice incidental language instead of their targets.
- Meaningful variation between introductions and subsequent practice.

Repair the underlying material and any systematic renderer defects.

### 4. Concept inventory and vocabulary placement

Review the English inventory, Skills, Concepts, Concept Sets,
dependencies, teaching ownership and vocabulary packs.

Resolve

- Duplicate or overlapping concepts.
- Overly specific constructions and unnecessary abstractions.
- Incorrect lexical senses and grammatical classifications.
- Missing or inaccurate prerequisites.
- High-value everyday language relegated to optional packs.
- Vocabulary forced into unrelated tasks.
- Closed-class items introduced without meaningful subsequent use.
- Concepts that receive exposure but insufficient productive practice.

Move material to better communicative contexts where appropriate.
Create or restructure tasks when that produces a materially better
course. Preserve useful coverage and stable identities wherever possible.

### 5. Technical correctness

Resolve all structural, linguistic, annotation and audit findings.

Investigate the incomplete automatic linguistic checks. Determine their
underlying causes and improve the English language library, matching,
analysis or validation infrastructure where necessary.

Inspect every warning category. Fix legitimate problems and correct
demonstrably inaccurate validators or audit rules at their source.

Do not suppress warnings, weaken quality standards, introduce broad
exclusions or mark findings clean simply to improve the numbers.

### 6. Improve OpenL2's ability to maintain quality

Where recurring problems expose weaknesses in OpenL2's authoring tools,
renderer, semantic audits or validation infrastructure, improve those
systems so future courses benefit.

In particular, consider whether reviewers have adequate evidence to
evaluate longitudinal consolidation, meaningful retrieval, progression
and learner independence.

Prefer general-purpose improvements with focused regression tests.
Avoid unnecessary architecture, new curriculum abstractions and
English-specific exceptions in shared infrastructure.

Keep documentation, agent guidance and audit rules consistent.

## Execution approach

1. Establish the baseline and maintain a persistent work ledger covering
   every task, level, issue category and outstanding finding.

2. Review the course globally before making local fixes that could
   distort the progression.

3. Work in manageable batches, resolving root causes before repeatedly
   repairing symptoms.

4. Use the repository's MCP authoring tools for course-content changes.
   If a necessary operation is missing, improve the tooling.

5. Render and inspect changed material after each batch. Verify its
   effect on neighboring tasks, dependencies and later practice.

6. Use independent reviewers or subagents for substantive second-pass
   reviews where useful. Have them challenge assumptions and identify
   problems missed during implementation. Coordinate edits carefully.

7. Perform fresh holistic audits of the completed material. Do not
   reuse previous judgments without reviewing the current evidence.
   Prepare checks with `prepare_audit_checks`, submit judgments with
   `submit_audit_results` against the reviewed revisions, and verify
   freshness with `check_records`.

8. Repeat the repair, render, review and validation cycle until the
   completion criteria are satisfied.

Maintain progress across context compactions and restarts. Record enough
information to resume without repeating completed work or losing
unresolved findings.

Provide periodic concise progress updates with actual results, important
discoveries and remaining work.

Do not stop merely because a large amount of work has been completed,
a review pass has finished or the remaining issues are individually
small.

## Completion criteria

- Every A1 and A2 task, lesson, exercise and vocabulary pack has received
  substantive review.
- Every declared level outcome has credible evidence of appropriate
  practice and progression.
- Longitudinal consolidation and the A1–A2 transition have been
  independently reviewed and repaired.
- All legitimate semantic, structural, linguistic and annotation
  findings have been resolved.
- All remaining incomplete linguistic checks have been investigated
  and resolved wherever technically possible.
- All applicable saved audits are current against the final content
  and rules, with zero unresolved errors or actionable warnings.
- Both levels pass strict validation with `--require-audit`.
- Relevant automated tests pass, including regression tests for
  infrastructure changes.
- A final independent review of the rendered course finds no
  substantive outstanding quality problems.
- Documentation accurately describes the resulting authoring approach.

If a genuine external blocker prevents an item from being completed,
document the precise blocker, affected material and remaining work.
Continue all independent work before stopping.

Do not claim that automated validation establishes pedagogical quality
or that authored practice proves learner mastery.

## Boundaries

- Preserve unrelated work.
- Do not expand this into authoring the entire B1 course.
- Do not change Jetway application behavior.
- Do not publish, deploy or push changes.
- Do not spend money on external services without approval.
- Do not weaken standards to reach completion.

## Final report

Provide

- Before-and-after metrics for both levels.
- A summary of substantive curriculum improvements.
- Concrete examples of improved learner experiences.
- Evidence of progression and consolidation across levels.
- Improvements to OpenL2's tooling and quality controls.
- Final validation, test and audit results.
- Any remaining limitations or unresolved issues, stated plainly.
