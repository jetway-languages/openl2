# Tasks, Lessons, and Exercises

## Task sequencing & filenames (`tasks.yaml`)

Each level declares an ordered list of stable Task IDs in `tasks.yaml`:

```yaml
tasks:
  - calling-in-sick.en.report-absence
  - calling-in-sick.en.give-health-reason
```

Each task ID resolves to `tasks/<slug>.yaml`, where `<slug>` is the **final dot-separated segment** of the task ID:
- `calling-in-sick.en.report-absence` → `tasks/report-absence.yaml`
- `cefr.a1.en.ask-about-postage-or-a-simple-repair` → `tasks/ask-about-postage-or-a-simple-repair.yaml`

The order in `tasks.yaml` is pedagogically meaningful: later tasks may rely on Concepts introduced by earlier tasks.

## Task top-level fields

```yaml
task: calling-in-sick.en.report-absence
outcome: start a sick call, say you are not feeling well, and clearly say you cannot work today
level_outcome_refs:
  - state-immediate-need
register: neutral          # informal | neutral | formal
lessons: [...]
```

An empty `lessons: []` list is valid while drafting; publication readiness checks completeness before shipping.

## Lesson arc

A populated Spine Task follows this sequence:

1. **`core`** (required first): Introduces and practices the Concepts needed for the task outcome (including woven closed-system members such as numbers, days, months, clock times, or prices used in the scenario).
2. **Integrative practice**. A task with authored Core exercises includes at least one of `perform`, `role_play`, `reading`, `writing`, or `listening` with comprehension questions. A task may contain at most one interaction lesson (`perform` or `role_play`).

Named `listening`, `reading`, `writing`, and `video` lessons may also supplement an interaction task before or after `perform` / `role_play`.

### Modalities
- `perform` and `role_play` declare `modalities` (`listening_speaking`, `reading_writing`, or both).
- `core` lessons omit `modalities`—the learning runtime chooses how to deliver practice.

---

## Lesson & Exercise YAML reference

### `core` (with `presentation` and `utterance` exercises)

Every exercise requires a stable `id`, plain `text`, and `annotated_text`. Presentations additionally declare `presentation_concepts` and an `explanation` in `instruction_language`:

```yaml
- type: core
  title: I'm sorry.
  introduction: Apologize briefly and offer to fix a small accident.
  concepts:
    - I'm sorry
    - are you OK
    - I'll take care of it
    - that's all right
  exercises:
    - type: presentation
      id: P01
      presentation_concepts:
        - I'm sorry
      explanation: "`I'm sorry` sirve para disculparte por un error o una molestia."
      text: I'm sorry. I took your pen.
      annotated_text: "[I'm sorry](concept:I'm sorry). I took your pen."
    - type: utterance
      id: E01
      text: I'm sorry I'm late.
      annotated_text: "[I'm sorry](concept:I'm sorry) I'm late."
```

### `perform` (bounded scripted dialogue)

Character turns provide `text` and `annotated_text`; learner turns provide `expect` and `expect_annotated_text`:

```yaml
- type: perform
  modalities: [listening_speaking, reading_writing]
  scenario:
    title: A spilled drink
    setting: You knock over a colleague's coffee at a shared table. Help put things right.
    turns:
      - role: Alex
        text: Oh! My coffee!
        annotated_text: Oh! My coffee!
      - role: learner
        expect: I'm sorry. Are you OK?
        expect_annotated_text: "[I'm sorry](concept:I'm sorry). [Are you OK](concept:are you OK)?"
      - role: Alex
        text: Yes, I'm fine.
        annotated_text: Yes, I'm fine.
```

### `role_play` (open-ended interaction)

```yaml
- type: role_play
  modalities: [listening_speaking, reading_writing]
  role_play:
    title: Prévenir de son absence
    setting: Vous êtes malade ce matin et votre journée commence bientôt. Prévenez Alex.
    character_name: Alex
    character_role: Your manager
    partner_instructions: Speak as the learner's manager in short A2 English. Let them explain the absence and close naturally.
    register: neutral
    opening_question: Hi, it's Alex. Is everything OK?
    goals:
      - Dites rapidement que vous êtes malade et que vous ne pouvez pas venir aujourd'hui.
      - Excusez-vous de prévenir tard.
```

### Outcome evidence

An outcome in `level.yaml` may declare `evidence_any` to identify alternatives
for the reviewer. For example, `[reading, read_to_write]` allows either a
question on a passage or a writing assignment that requires interpreting a
supplied text. Mark the relevant writing support block with `is_source: true`.
Check that changing a detail of the text changes the answer.
Giving a writer a model to copy, or talking about a sign, cannot show this.
Use `interaction` for an exchange in either mode and `speaking` when oral
delivery matters on every path (voice only). `listening` and `writing` mean following a recording and
producing a written response respectively. Validation checks the presence of an opportunity.
Review the instruction, the available paths and the actual response before
crediting an outcome.

### `listening`

All cues play in order. A cue defaults to dictation after listening. Set
`transcribe: false` on context lines, including every line when the
comprehension questions alone check the intended skill. Keep at least one
question or transcription prompt. Choose dictation where hearing and spelling
the particular line is useful.

```yaml
- type: listening
  name: an-accident-and-reassurance
  title: A spilled drink
  introduction: Listen to how the speakers apologize and resolve the situation.
  speakers:
    - id: a
      name: Sam
      voice_gender: male
    - id: b
      name: Alex
      voice_gender: female
  cues:
    - id: c1
      speaker: b
      transcribe: false
      text: Oh! My coffee!
    - id: c2
      speaker: a
      text: I'm sorry. Are you OK?
      annotated_text: "[I'm sorry](concept:I'm sorry). [Are you OK](concept:are you OK)?"
  comprehension_questions: []
```

### `video`

Video lessons link to a YouTube URL with optional comprehension questions (no Concepts required):

```yaml
- type: video
  name: cafe-clip
  title: Ordering at a café
  url: https://www.youtube.com/watch?v=example
  comprehension_questions: []
```

## Optional off-spine Vocab Packs (`vocab_packs.yaml` & `vocab_packs/<slug>.yaml`)

Genuinely optional vocabulary breadth lives off the communicative Spine in level-scoped **Vocab Packs** rather than inside Tasks. Essential vocabulary and closed compositional systems (numbers, days, months, clock times) belong on the Spine (`core` lessons).

A level with Vocab Packs lists ordered pack slugs in `vocab_packs.yaml` and defines each pack in `vocab_packs/<slug>.yaml`:

```yaml
# vocab_packs.yaml
vocab_packs:
  - bakery-and-dairy
```

```yaml
# vocab_packs/bakery-and-dairy.yaml
pack: bakery-and-dairy
title: More bread and dairy items.
topic: Everyday bakery and dairy items
category: topical        # topical | exam
after_task: order-drink
concepts:
  - bread
  - butter
  - cheese
  - milk
exercises:
  - type: presentation
    id: VP01
    presentation_concepts: [bread, butter]
    explanation: "`Bread` y `butter` amplían tus opciones en la cafetería."
    text: I would like bread and butter.
    annotated_text: "[I would like [bread](concept:bread) [and](concept:and) [butter](concept:butter)](concept:requesting-an-item-1)."
```

Vocab Pack invariants:
- **One-way dependency (`Tasks → Packs`, never `Packs → Tasks`):** A pack unlocks after `after_task` and may reuse any Spine Concepts taught up to `after_task`, but Spine Tasks must never depend on Concepts owned by a Vocab Pack.
- **Target kinds and load:** Packs teach **4–8** `lexical` or slot-free `communicative_expression` Concepts (`skill` Concepts must be taught on the Spine).
- **Categories:** `topical` packs provide optional situational domain breadth; `exam` packs cover official test-wordlist vocabulary (e.g., HSK, JLPT) without bloating the communicative Spine.

## New-target dose bounds

`core` lessons count distinct **new** explicit Concept targets 1:1 (excluding previously taught Concepts and `support_only` items):

- Default Spine `core` bounds: **4–7 new targets** (more than 7 blocks publication; fewer than 4 raises a design warning).
- Default `vocab_pack` bounds: **4–8 new targets**.
- Override explicitly with `concept_dose_override` on a Lesson, Task, or Vocab Pack when a coherent unit requires different bounds:

```yaml
concept_dose_override:
  minimum: 3
  maximum: 7
  reason: The three dative relative-clause patterns form a complete focused lesson.
```
