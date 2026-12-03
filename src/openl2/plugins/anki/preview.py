from __future__ import annotations

import base64
import html
import re
from pathlib import Path

from .models import AnkiDeckNote, AnkiDeckPackage
from .templates import CARD_CSS, OPENL2_CARD_TEMPLATES, AnkiCardTemplate


_SECTION_RE = re.compile(r"\{\{#([A-Za-z0-9_]+)\}\}(.*?)\{\{/\1\}\}", re.DOTALL)
_FIELD_RE = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
_SOUND_RE = re.compile(r"\[sound:([^\]]+)\]")


def _render_mustache(template: str, fields: dict[str, str]) -> str:
    rendered = template
    # Resolve conditional blocks (single pass is enough for our flat templates, loop for safety)
    for _ in range(3):
        next_rendered = _SECTION_RE.sub(
            lambda m: m.group(2) if fields.get(m.group(1), "").strip() else "",
            rendered,
        )
        if next_rendered == rendered:
            break
        rendered = next_rendered
    return _FIELD_RE.sub(lambda m: fields.get(m.group(1), ""), rendered)


def _inline_audio_controls(markup: str, audio_data_uris: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        filename = match.group(1)
        data_uri = audio_data_uris.get(filename)
        if data_uri:
            return (
                f'<audio class="ol2-audio-player" controls preload="metadata" src="{data_uri}">'
                f"{html.escape(filename)}</audio>"
            )
        return f'<span class="ol2-audio-stub">🔊 {html.escape(filename)}</span>'

    return _SOUND_RE.sub(_replace, markup)


def _active_templates_for_note(
    note: AnkiDeckNote,
    *,
    enabled_card_types: tuple[str, ...] | None = None,
) -> list[AnkiCardTemplate]:
    fields = note.fields_dict()
    allowed = {c.strip().lower() for c in enabled_card_types} if enabled_card_types is not None else None
    active: list[AnkiCardTemplate] = []
    for tmpl in OPENL2_CARD_TEMPLATES:
        if allowed is not None and tmpl.name.lower() not in allowed:
            continue
        rendered_front = _render_mustache(tmpl.qfmt, fields).strip()
        if rendered_front:
            active.append(tmpl)
    return active


def render_anki_preview_html(package: AnkiDeckPackage, *, embed_audio: bool = True) -> str:
    """Render an interactive Anki card previewer (Light/Dark + Front/Back + Audio) as standalone HTML."""
    audio_data_uris: dict[str, str] = {}
    if embed_audio:
        for asset in package.media_assets:
            if asset.path.is_file():
                mime = "audio/mp4" if asset.filename.endswith(".m4a") else "audio/mpeg"
                encoded = base64.b64encode(asset.path.read_bytes()).decode("ascii")
                audio_data_uris[asset.filename] = f"data:{mime};base64,{encoded}"

    card_blocks: list[str] = []
    deck_names: list[str] = []
    card_types_seen: list[str] = []
    total_cards = 0

    for note in package.notes:
        if note.deck_name not in deck_names:
            deck_names.append(note.deck_name)
        fields = note.fields_dict()
        for tmpl in _active_templates_for_note(note, enabled_card_types=package.enabled_card_types):
            if tmpl.name not in card_types_seen:
                card_types_seen.append(tmpl.name)
            total_cards += 1
            front_html = _inline_audio_controls(_render_mustache(tmpl.qfmt, fields), audio_data_uris)
            back_html = _inline_audio_controls(_render_mustache(tmpl.afmt, fields), audio_data_uris)
            card_blocks.append(
                f'<section class="preview-pair" data-deck="{html.escape(note.deck_name)}" '
                f'data-card-type="{html.escape(tmpl.name)}">'
                f'<div class="pair-meta">'
                f'<span>{html.escape(note.deck_name)}</span>'
                f'<span>#{total_cards} · {html.escape(tmpl.name)} · {html.escape(note.concept_ref)}</span>'
                f"</div>"
                f'<div class="pair-grid">'
                f'<div class="pair-side"><div class="side-label">Front</div><div class="card">{front_html}</div></div>'
                f'<div class="pair-side"><div class="side-label">Back</div><div class="card">{back_html}</div></div>'
                f"</div>"
                f"</section>"
            )

    deck_options = "\n".join(
        f'<option value="{html.escape(name)}">{html.escape(name)}</option>' for name in deck_names
    )
    type_options = "\n".join(
        f'<option value="{html.escape(name)}">{html.escape(name)}</option>' for name in card_types_seen
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(package.root_deck_name)} — Anki Card Preview</title>
<style>
{CARD_CSS}
body {{
  margin: 0;
  background: var(--ol2-bg);
  color: var(--ol2-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
.preview-toolbar {{
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 20px;
  background: var(--ol2-surface);
  border-bottom: 1px solid var(--ol2-border);
}}
.preview-title {{
  font-size: 16px;
  font-weight: 700;
}}
.preview-stats {{
  font-size: 13px;
  color: var(--ol2-muted);
}}
.preview-controls {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}
.preview-controls select,
.preview-controls button {{
  font-size: 13px;
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid var(--ol2-border);
  background: var(--ol2-bg);
  color: var(--ol2-text);
  cursor: pointer;
}}
.preview-main {{
  max-width: 1180px;
  margin: 20px auto 60px;
  padding: 0 16px;
  display: flex;
  flex-direction: column;
  gap: 24px;
}}
.preview-pair {{
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.pair-meta {{
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--ol2-muted);
  padding: 0 4px;
}}
.pair-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  align-items: start;
  gap: 16px;
}}
@media (max-width: 820px) {{
  .pair-grid {{ grid-template-columns: 1fr; }}
}}
.pair-side {{
  border: 1px dashed var(--ol2-border);
  border-radius: 14px;
  overflow: hidden;
}}
.side-label {{
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ol2-muted);
  padding: 6px 12px;
  background: var(--ol2-surface);
  border-bottom: 1px solid var(--ol2-border);
}}
.ol2-audio-player {{
  height: 34px;
  max-width: 100%;
}}
.ol2-audio-stub {{
  display: inline-block;
  font-size: 13px;
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--ol2-badge-bg);
  color: var(--ol2-badge-text);
}}
</style>
</head>
<body>
<header class="preview-toolbar">
  <div>
    <div class="preview-title">{html.escape(package.root_deck_name)}</div>
    <div class="preview-stats">{len(package.notes)} notes · {total_cards} cards · {len(package.media_assets)} audio clips</div>
  </div>
  <div class="preview-controls">
    <select id="deckFilter">
      <option value="">All decks ({len(deck_names)})</option>
      {deck_options}
    </select>
    <select id="typeFilter">
      <option value="">All card types</option>
      {type_options}
    </select>
    <button id="themeToggle" type="button">Toggle Dark Mode</button>
  </div>
</header>
<main class="preview-main">
  {"".join(card_blocks)}
</main>
<script>
const deckFilter = document.getElementById('deckFilter');
const typeFilter = document.getElementById('typeFilter');
const themeToggle = document.getElementById('themeToggle');
function applyFilters() {{
  const d = deckFilter.value;
  const t = typeFilter.value;
  document.querySelectorAll('.preview-pair').forEach(el => {{
    const okDeck = !d || el.dataset.deck === d;
    const okType = !t || el.dataset.cardType === t;
    el.style.display = (okDeck && okType) ? '' : 'none';
  }});
}}
deckFilter.addEventListener('change', applyFilters);
typeFilter.addEventListener('change', applyFilters);
themeToggle.addEventListener('click', () => {{
  document.body.classList.toggle('nightMode');
}});
</script>
</body>
</html>
"""


def write_anki_preview_html(package: AnkiDeckPackage, output_path: Path, *, embed_audio: bool = True) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_anki_preview_html(package, embed_audio=embed_audio), encoding="utf-8")
    return output_path
