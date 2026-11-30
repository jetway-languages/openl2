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

A populated Task follows this sequence:

1. **`core`** (required first): Introduces and practices the Concepts needed for the task outcome.
2. **Main integrative activity**: `perform`, `role_play`, or (for receptive outcomes) `listening` with comprehension questions.
3. **`expansion`** (optional, named): Additional lessons building on the task with new targets or stylistic variants.

Named `listening` and `video` lessons may also supplement an interaction task before or after `perform` / `role_play`.

### Modalities
- `perform` and `role_play` declare `modalities` (`listening_speaking`, `reading_writing`, or both).
- `core` and `expansion` omit `modalities`—the learning runtime chooses how to deliver practice.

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

### `listening`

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

### `expansion`

Expansion lessons require a `name` and may link new targets back to earlier ones with `extends`:

```yaml
- type: expansion
  name: Apology styles
  title: I'm so sorry.
  concepts:
    - ref: I'm so sorry
      extends: I'm sorry
    - ref: my bad
      extends: I'm sorry
  exercises:
    - type: utterance
      id: E03
      text: I'm so sorry.
      annotated_text: "[I'm so sorry](concept:I'm so sorry)."
```

## New-target dose bounds

`core` and `expansion` lessons count distinct **new** explicit Concept targets (excluding previously taught Concepts and `support_only` items):

- Default bounds: **4–7 new targets** (more than 7 blocks publication; fewer than 4 raises a design warning).
- Override explicitly with `concept_dose_override` on a Lesson or Task when a coherent unit requires different bounds:

```yaml
concept_dose_override:
  minimum: 3
  maximum: 7
  reason: The three dative relative-clause patterns form a complete focused lesson.
```
