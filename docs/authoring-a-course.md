# Authoring a course

If you haven't seen a minimal course yet, start with [Build your first course](first-course.md). This guide covers day-to-day authoring with an AI agent, personalizing existing courses, and publishing reference sites.

## 1. Design from outcomes backward

1. **Define Level Outcomes** (`level.yaml`): observable capabilities expected by the end of a level.
2. **Sequence Tasks** (`tasks.yaml`): concrete, bounded scenarios serving those outcomes.
3. **Select or add Concepts and Skills**: reuse entries from the shared language library (`uses_library`), and add any course-specific items in `local_concepts.yaml`. Prefer shared `constructions.yaml` templates, explicit `practice`/`slots`, typed lexical `features:` (declared in `library.yaml`), and inline `examples` (`matches` / `near_misses`) for repeatable grammar families (verified via `openl2-course library validate <lib> --run-examples`).
4. **Author Lessons, Weaving, and Optional Vocab Packs** (`tasks/<slug>.yaml`, `vocab_packs/<slug>.yaml`): Core presentations and utterances leading into an integrative activity, plus optional off-spine `vocab_packs` (`topical` or `exam`) for non-essential open-taxonomy breadth.

For a beginner task, try writing the conversation a learner could have after Core. Use the [decision tree for authors](choosing-integrative-lessons.md#decision-tree-for-authors) to choose between Perform and Role Play and decide what else to include.

### Placement & class-weaving decision tree

Use one four-step decision tree when deciding where every Concept belongs:

1. **Outcome-driving capability → Primary Spine Task target:** Genuine `Skill`s, high-leverage verbs/modals/connectors, primary speech-act `communicative_expression`s, and anchor scenario nouns/adjectives belong in the `core` lesson of the Spine task whose communicative outcome depends on them.
2. **Closed-class reference set (cardinal numbers, months, weekdays, ordinals, core colors) → Anchor + Carrier-Slot Weaving:**
   - **Anchor task (1–2 exemplars):** Introduce the communicative frame (`in <month>`, `on <weekday>`, `How much is ...?`) with only **1–2** representative members of the closed class, never a 5–7 item checklist dump.
   - **Downstream carrier-slot weaving (1–2 per host task):** Piggyback the remaining closed-class items into later Spine tasks that already have a natural slot for them (`Room 17`, `Platform 14`, `March 12`, `a black jacket`). Practice the woven target inside the host task's own frame and integrative scenario—never hijack a hotel or transit task with an off-topic `"Seventeen dollars, please"` sub-drill, and never pad a resolved dialogue by polling extra siblings (`"And in March? And in June or July?"`).
3. **Open-taxonomy breadth → Optional `VocabPack` (`vocab_packs/<slug>.yaml`):** Non-essential domain nouns/adjectives (extra foods, tableware, furniture, animals, exam-only wordlists) that plug cleanly into `<= after_task` frames go into `topical` (`priority: high | normal`) or `exam` Vocab Packs. Never hide high-leverage verbs, connectors, or foundational numbers/months/weekdays in a topical pack.
4. **Incidental proper names & background labels → `support_only: true`:** Given names, place names, and untaught scene props go into `support_only` Concept Sets rather than taught targets.

## 2. Author with an AI agent (MCP)

With the MCP server connected ([Getting started](getting-started.md#connect-an-ai-agent-mcp)), describe the learners, language, and goal:

> Create a short French course for English-speaking beginners visiting a café.
> Teach them to order a drink, ask its price, and pay. Use English explanations.
> Propose the learning goals and Tasks, then build the first Task for review.

Use the agent's MCP authoring tools for:
- **Inventory edits** (adding Concepts, managing Concept Sets and Skills)
- **Structural changes** (reordering Tasks, moving teaching targets between lessons)
- **Material edits** (explanations, examples, dialogues, and annotations)

When a change spans several lessons, prepare the Core and conversation with
`prepare_refactor_lessons`. Keep named lessons by index. Use
`prepare_refactor_media_lessons` for Listening, Video, Reading and Writing.
Supply the complete lesson and its zero-based position after the preceding
edits. Set `insert` to add a lesson. Preview the handles together with
`apply_refactor_batch`, inspect the result, then apply with the preview token.
Read the new walkthrough in order. Check whether the setup for one activity
reveals an answer in the next.

When vocabulary moves from a pack into a new task, prepare the original
lessons, then use `prepare_refactor_new_tasks` to place the new task after
an existing one. Use `prepare_refactor_vocab_packs` to replace the remaining
pack or remove it if it is empty. A replacement can name the new task as
its anchor by full ID. Preview all handles together so that the validator
sees the final teaching order. Check the pack walkthrough as well as the
tasks where the words now appear.

All inventory edits are checked against the latest file state so stale or conflicting writes are rejected automatically. Use Git to diff, commit, and revert versions as you iterate.

## 3. Personalize an existing course

Because prerequisites and teaching placements are explicit, you can fork a general course and adapt it for a specific audience:

- Move domain-relevant Tasks earlier in `tasks.yaml`.
- Add workplace vocabulary or expressions in `local_concepts.yaml`.
- Run `openl2 validate COURSE_DIR` to see which prerequisites, Exercises, or prior reviews need to move with your changes.

## 4. Build and inspect the Course Reference

Generate a static multi-page reference site to review lessons, dialogues, and annotations in a browser:

```bash
openl2 site course COURSE_DIR --out dist/site
```

Agents can inspect the same rendered sequence via the MCP tools `render_course_material` and `render_presentation_progression`, and run `check_course_health` to triage validation findings and stale audits.

### Review a task or vocabulary pack

1. Try the blanks before reading the answers. What would you say? If several answers work, decide which alternatives to accept or what a short cue in the learner’s language would need to convey. A generated cue can come from the sentence and the intended sense. Check the actual cue in any application that relies on it.
2. Follow each taught Concept to an answer the learner can produce in a later review. A presentation can supply the sentence. In “We need two _____”, *boxes* could test the word *box* or how to form its plural. Check that each can be selected and reviewed separately. For a whole reply like “Thank you”, try the partner turn or meaning cue that prompts it.
3. For a dialogue, hide the expected replies and take the learner’s part. Use what earlier lessons established. Keep the partner’s private directions hidden. Read the turns aloud, including the one after each reply. Does the exchange still make sense if the learner gives a different reasonable answer?
4. Identify what the learner accomplished. For a request, who actually asked for the item? For listening or reading, what information did the learner need to understand to answer? A successful conversation still leaves the independent clozes to check.

An **authored span** comes from the course annotations. An **inferred span** comes from analysis, matching a component or expanding a partial word. For a **projected blank**, the application may choose different words to hide.

For grammar, try a blank yourself. In “Das ist der Mann, dem ich helfe”, hide *dem* and leave *ich helfe* visible. An English cue like “whom” conveys the meaning while the learner still has to choose the correct German form. Hiding *Mann* would test vocabulary. If a projection misses the point, look for a better blank in the same sentence. Flag the course if none of its examples can elicit the target even with a cue. Check any generated exercise separately.

Record the exercise or turn, what the learner could see or hear, and where the attempt broke down. A shared blank or a repeated reply calls for judgment. Repeating a time to confirm an appointment can be exactly right.

## 5. Export and test with learners

Use [Export and publish](export-and-publish.md) to try the course in a learning application. Compare the cues and answer choices the learner receives with the material you reviewed.
