from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


OPENL2_NOTE_TYPE_NAME = "OpenL2 Card"

OPENL2_NOTE_FIELDS: tuple[str, ...] = (
    "OpenL2NoteId",
    "Target",
    "PartOfSpeech",
    "Meaning",
    "Example",
    "ExamplePlain",
    "ExampleContext",
    "ExampleTranslation",
    "ClozeSentence",
    "ClozeHint",
    "ClozeAnswer",
    "ProductionPrompt",
    "ContextCue",
    "Audio",
    "ListeningAudio",
    "UsageNote",
    "Meta",
)


@dataclass(frozen=True)
class AnkiCardTemplate:
    name: str
    qfmt: str
    afmt: str


CARD_CSS = """\
:root {
  --ol2-bg: #f6f7f9;
  --ol2-surface: #ffffff;
  --ol2-border: #e2e8f0;
  --ol2-text: #0f172a;
  --ol2-muted: #64748b;
  --ol2-accent: #2563eb;
  --ol2-accent-soft: #dbeafe;
  --ol2-accent-text: #1d4ed8;
  --ol2-blank-bg: #eff6ff;
  --ol2-blank-border: #60a5fa;
  --ol2-note-bg: #f8fafc;
  --ol2-badge-bg: #f1f5f9;
  --ol2-badge-text: #475569;
  --ol2-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
}

.nightMode,
.night_mode {
  color-scheme: dark;
  --ol2-bg: #111827;
  --ol2-surface: #1e293b;
  --ol2-border: #334155;
  --ol2-text: #f1f5f9;
  --ol2-muted: #94a3b8;
  --ol2-accent: #60a5fa;
  --ol2-accent-soft: rgba(96, 165, 250, 0.18);
  --ol2-accent-text: #93c5fd;
  --ol2-blank-bg: rgba(96, 165, 250, 0.14);
  --ol2-blank-border: #60a5fa;
  --ol2-note-bg: rgba(15, 23, 42, 0.45);
  --ol2-badge-bg: #0f172a;
  --ol2-badge-text: #cbd5e1;
  --ol2-shadow: 0 2px 14px rgba(0, 0, 0, 0.35);
}

.card {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 18px;
  line-height: 1.5;
  color: var(--ol2-text);
  background-color: var(--ol2-bg);
  margin: 0;
  padding: 20px 14px;
  text-align: left;
}

.ol2-card {
  max-width: 560px;
  margin: 0 auto;
  background: var(--ol2-surface);
  border: 1px solid var(--ol2-border);
  border-radius: 14px;
  padding: 22px 24px;
  box-shadow: var(--ol2-shadow);
}

.ol2-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 16px;
}

.ol2-pill {
  display: inline-block;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 3px 9px;
  border-radius: 999px;
  background: var(--ol2-badge-bg);
  color: var(--ol2-badge-text);
}

.ol2-pill-accent {
  background: var(--ol2-accent-soft);
  color: var(--ol2-accent-text);
}

.ol2-meta {
  font-size: 12px;
  color: var(--ol2-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ol2-sentence {
  font-size: 24px;
  line-height: 1.4;
  font-weight: 500;
  letter-spacing: -0.01em;
  margin: 4px 0 12px;
}

.ol2-hl {
  background: var(--ol2-accent-soft);
  color: var(--ol2-accent-text);
  padding: 0 4px;
  border-radius: 5px;
  font-weight: 600;
}

.ol2-blank {
  display: inline-block;
  min-width: 64px;
  padding: 0 8px;
  margin: 0 1px;
  text-align: center;
  border-bottom: 2px solid var(--ol2-blank-border);
  background: var(--ol2-blank-bg);
  color: var(--ol2-accent-text);
  border-radius: 5px 5px 2px 2px;
  font-weight: 600;
}

.ol2-hint {
  font-size: 15px;
  color: var(--ol2-muted);
  margin-top: 8px;
}

.ol2-hint strong {
  color: var(--ol2-text);
  font-weight: 600;
}

.ol2-cue {
  font-size: 14px;
  color: var(--ol2-muted);
  margin: 0 0 10px;
  padding-left: 10px;
  border-left: 3px solid var(--ol2-border);
}

.ol2-audio {
  margin-top: 12px;
}

.ol2-listen-prompt {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 20px 8px 12px;
  gap: 10px;
}

.ol2-listen-label {
  font-size: 15px;
  color: var(--ol2-muted);
}

.ol2-divider {
  border: 0;
  border-top: 1px solid var(--ol2-border);
  margin: 18px 0;
}

.ol2-answer-row {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}

.ol2-meaning {
  font-size: 21px;
  font-weight: 600;
  color: var(--ol2-text);
}

.ol2-target-answer {
  font-size: 24px;
  font-weight: 700;
  color: var(--ol2-accent-text);
}

.ol2-translation {
  font-size: 15px;
  color: var(--ol2-muted);
  margin: 6px 0 0;
}

.ol2-example-back {
  font-size: 17px;
  margin: 8px 0 2px;
}

.ol2-note {
  margin-top: 14px;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--ol2-note-bg);
  border: 1px solid var(--ol2-border);
  font-size: 14px;
  line-height: 1.45;
  color: var(--ol2-muted);
}
"""


RECOGNITION_FRONT = """\
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Recognition</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-sentence">{{Example}}</div>
</div>
"""

RECOGNITION_BACK = """\
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Recognition</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-sentence">{{Example}}</div>
  <hr class="ol2-divider" id="answer">
  <div class="ol2-answer-row">
    <span class="ol2-meaning">{{Meaning}}</span>
    {{#PartOfSpeech}}<span class="ol2-pill">{{PartOfSpeech}}</span>{{/PartOfSpeech}}
  </div>
  {{#ExampleTranslation}}<div class="ol2-translation">{{ExampleTranslation}}</div>{{/ExampleTranslation}}
  {{#UsageNote}}<div class="ol2-note">{{UsageNote}}</div>{{/UsageNote}}
  {{#Audio}}<div class="ol2-audio">{{Audio}}</div>{{/Audio}}
</div>
"""

CLOZE_FRONT = """\
{{#ClozeSentence}}
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Recall in Context</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  {{#ContextCue}}<div class="ol2-cue">{{ContextCue}}</div>{{/ContextCue}}
  <div class="ol2-sentence">{{ClozeSentence}}</div>
  {{#ClozeHint}}<div class="ol2-hint">Cue: <strong>{{ClozeHint}}</strong></div>{{/ClozeHint}}
</div>
{{/ClozeSentence}}
"""

CLOZE_BACK = """\
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Recall in Context</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-sentence">{{Example}}</div>
  <hr class="ol2-divider" id="answer">
  <div class="ol2-answer-row">
    <span class="ol2-target-answer">{{ClozeAnswer}}</span>
    {{#PartOfSpeech}}<span class="ol2-pill">{{PartOfSpeech}}</span>{{/PartOfSpeech}}
  </div>
  <div class="ol2-translation">{{Meaning}}</div>
  {{#ExampleTranslation}}<div class="ol2-translation">{{ExampleTranslation}}</div>{{/ExampleTranslation}}
  {{#UsageNote}}<div class="ol2-note">{{UsageNote}}</div>{{/UsageNote}}
  {{#Audio}}<div class="ol2-audio">{{Audio}}</div>{{/Audio}}
</div>
"""

PRODUCTION_FRONT = """\
{{#ProductionPrompt}}
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Production</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  {{#ContextCue}}<div class="ol2-cue">{{ContextCue}}</div>{{/ContextCue}}
  <div class="ol2-sentence">{{ProductionPrompt}}</div>
  {{#PartOfSpeech}}<div class="ol2-hint"><span class="ol2-pill">{{PartOfSpeech}}</span></div>{{/PartOfSpeech}}
</div>
{{/ProductionPrompt}}
"""

PRODUCTION_BACK = """\
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Production</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-hint">{{ProductionPrompt}}</div>
  <hr class="ol2-divider" id="answer">
  <div class="ol2-answer-row">
    <span class="ol2-target-answer">{{Target}}</span>
    {{#PartOfSpeech}}<span class="ol2-pill">{{PartOfSpeech}}</span>{{/PartOfSpeech}}
  </div>
  {{#ExampleContext}}<div class="ol2-example-back">{{ExampleContext}}</div>{{/ExampleContext}}
  {{#ExampleTranslation}}<div class="ol2-translation">{{ExampleTranslation}}</div>{{/ExampleTranslation}}
  {{#UsageNote}}<div class="ol2-note">{{UsageNote}}</div>{{/UsageNote}}
  {{#Audio}}<div class="ol2-audio">{{Audio}}</div>{{/Audio}}
</div>
"""

LISTENING_FRONT = """\
{{#ListeningAudio}}
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Listening</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-listen-prompt">
    <div class="ol2-audio">{{ListeningAudio}}</div>
    <div class="ol2-listen-label">Listen and recall the meaning</div>
  </div>
</div>
{{/ListeningAudio}}
"""

LISTENING_BACK = """\
<div class="ol2-card">
  <div class="ol2-header">
    <span class="ol2-pill ol2-pill-accent">Listening</span>
    {{#Meta}}<span class="ol2-meta">{{Meta}}</span>{{/Meta}}
  </div>
  <div class="ol2-sentence">{{Example}}</div>
  <hr class="ol2-divider" id="answer">
  <div class="ol2-answer-row">
    <span class="ol2-meaning">{{Meaning}}</span>
    {{#PartOfSpeech}}<span class="ol2-pill">{{PartOfSpeech}}</span>{{/PartOfSpeech}}
  </div>
  {{#ExampleTranslation}}<div class="ol2-translation">{{ExampleTranslation}}</div>{{/ExampleTranslation}}
  {{#UsageNote}}<div class="ol2-note">{{UsageNote}}</div>{{/UsageNote}}
  {{#Audio}}<div class="ol2-audio">{{Audio}}</div>{{/Audio}}
</div>
"""


OPENL2_CARD_TEMPLATES: tuple[AnkiCardTemplate, ...] = (
    AnkiCardTemplate(name="Recognition", qfmt=RECOGNITION_FRONT, afmt=RECOGNITION_BACK),
    AnkiCardTemplate(name="Cloze", qfmt=CLOZE_FRONT, afmt=CLOZE_BACK),
    AnkiCardTemplate(name="Production", qfmt=PRODUCTION_FRONT, afmt=PRODUCTION_BACK),
    AnkiCardTemplate(name="Listening", qfmt=LISTENING_FRONT, afmt=LISTENING_BACK),
)


def export_template_files(output_dir: Path) -> list[Path]:
    """Write HTML/CSS card templates to a directory (anki-llm style template-as-code)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    css_path = output_dir / "style.css"
    css_path.write_text(CARD_CSS, encoding="utf-8")
    written.append(css_path)
    for tmpl in OPENL2_CARD_TEMPLATES:
        slug = tmpl.name.lower().replace(" ", "_")
        front_path = output_dir / f"{slug}_front.html"
        back_path = output_dir / f"{slug}_back.html"
        front_path.write_text(tmpl.qfmt, encoding="utf-8")
        back_path.write_text(tmpl.afmt, encoding="utf-8")
        written.extend([front_path, back_path])
    return written
