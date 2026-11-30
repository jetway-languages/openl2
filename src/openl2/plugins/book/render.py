from __future__ import annotations

import html

from .models import BookConceptItem, GeneratedClozeHint, RenderedBook, RenderedUnit


_UI_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "unit": "Unit",
        "goal": "Goal",
        "new_in_unit": "New in this unit",
        "recycled": "Recycled",
        "key_language": "1. Key Language",
        "watch_out": "Watch out",
        "useful_frames": "Useful frames",
        "frame": "Frame",
        "example": "Example",
        "practice": "2. Practice: Fill in the Blanks",
        "practice_hint": "Complete each sentence using the hint in parentheses.",
        "model_dialogue": "3. Model Dialogue",
        "note": "Note",
        "your_turn": "4. Your Turn",
        "situation": "Situation",
        "writing": "Writing",
        "speaking": "Speaking",
        "self_check": "Checklist",
        "answer_key": "Answer Key",
        "sample_answer": "Sample dialogue",
        "toc": "Contents",
    },
    "fr": {
        "unit": "Unité",
        "goal": "Objectif",
        "new_in_unit": "Nouveau dans cette unité",
        "recycled": "Révisé",
        "key_language": "1. Langue clé",
        "watch_out": "Attention",
        "useful_frames": "Structures utiles",
        "frame": "Structure",
        "example": "Exemple",
        "practice": "2. Exercices : Textes à trous",
        "practice_hint": "Complétez chaque phrase à l'aide de l'indice entre parenthèses.",
        "model_dialogue": "3. Dialogue modèle",
        "note": "Remarque",
        "your_turn": "4. À votre tour",
        "situation": "Situation",
        "writing": "À l'écrit",
        "speaking": "À l'oral",
        "self_check": "Vérification",
        "answer_key": "Corrigé",
        "sample_answer": "Exemple de dialogue",
        "toc": "Sommaire",
    },
    "es": {
        "unit": "Unidad",
        "goal": "Objetivo",
        "new_in_unit": "Nuevo en esta unidad",
        "recycled": "Repaso",
        "key_language": "1. Lengua clave",
        "watch_out": "Atención",
        "useful_frames": "Estructuras útiles",
        "frame": "Estructura",
        "example": "Ejemplo",
        "practice": "2. Práctica: Completa los espacios",
        "practice_hint": "Completa cada frase usando la pista entre paréntesis.",
        "model_dialogue": "3. Diálogo modelo",
        "note": "Nota",
        "your_turn": "4. Tu turno",
        "situation": "Situación",
        "writing": "Escritura",
        "speaking": "Conversación",
        "self_check": "Lista de control",
        "answer_key": "Soluciones",
        "sample_answer": "Diálogo de ejemplo",
        "toc": "Índice",
    },
    "de": {
        "unit": "Einheit",
        "goal": "Ziel",
        "new_in_unit": "Neu in dieser Einheit",
        "recycled": "Wiederholung",
        "key_language": "1. Schlüsselwörter und Ausdrücke",
        "watch_out": "Achtung",
        "useful_frames": "Nützliche Satzmuster",
        "frame": "Muster",
        "example": "Beispiel",
        "practice": "2. Übungen: Lückentext",
        "practice_hint": "Ergänzen Sie jeden Satz mithilfe des Hinweises in Klammern.",
        "model_dialogue": "3. Beispieldialog",
        "note": "Hinweis",
        "your_turn": "4. Jetzt sind Sie dran",
        "situation": "Situation",
        "writing": "Schreiben",
        "speaking": "Sprechen",
        "self_check": "Checkliste",
        "answer_key": "Lösungen",
        "sample_answer": "Beispiellösung",
        "toc": "Inhalt",
    },
}


def _labels_for(lang: str) -> dict[str, str]:
    base = lang.lower().split("-")[0]
    return _UI_LABELS.get(base, _UI_LABELS["en"])


def _concept_lookup(concepts: tuple[BookConceptItem, ...]) -> dict[str, BookConceptItem]:
    return {c.ref: c for c in concepts}


def _hint_lookup(hints: list[GeneratedClozeHint]) -> dict[str, GeneratedClozeHint]:
    return {h.exercise_id: h for h in hints}


def _inject_hint_markdown(cloze_prompt: str, hint: str) -> str:
    if not hint:
        return cloze_prompt
    if "_____" in cloze_prompt:
        return cloze_prompt.replace("_____", f"_____ *({hint})*", 1)
    return f"{cloze_prompt} *({hint})*"


def _inject_hint_html(cloze_prompt: str, hint: str) -> str:
    escaped_prompt = html.escape(cloze_prompt, quote=True)
    if not hint:
        return escaped_prompt
    hint_html = f'<span class="cloze-hint">({html.escape(hint, quote=True)})</span>'
    if "_____" in escaped_prompt:
        return escaped_prompt.replace("_____", f'<span class="blank">_____</span> {hint_html}', 1)
    return f"{escaped_prompt} {hint_html}"


def render_unit_markdown(unit: RenderedUnit, *, heading_level: int = 1) -> str:
    ctx = unit.context
    gen = unit.content
    labels = _labels_for(ctx.l1)
    h1 = "#" * heading_level
    h2 = "#" * (heading_level + 1)
    h3 = "#" * (heading_level + 2)
    concept_map = _concept_lookup(ctx.new_concepts)
    hint_map = _hint_lookup(gen.cloze_hints)

    goal_text = gen.goal_l1.strip() or ctx.outcome
    rp_setting = (gen.role_play_setting_l1 or "").strip() or (ctx.role_play.setting if ctx.role_play else "")
    rp_goals = gen.role_play_goals_l1 or (list(ctx.role_play.goals) if ctx.role_play else [])

    lines: list[str] = []
    lines.append(f"{h1} {labels['unit']} {ctx.unit_number}: {gen.unit_title}")
    lines.append("")
    badge = f"**{ctx.framework.upper()} {ctx.level.upper()}** · `{ctx.task_id}` · L1: `{ctx.l1}`"
    lines.append(f"> {badge}")
    lines.append(">")
    lines.append(f"> **{labels['goal']}:** {goal_text}")
    lines.append("")

    if gen.context_lead.strip():
        lines.append(gen.context_lead.strip())
        lines.append("")

    new_list = ", ".join(f"**{note.headword}** *({note.part_of_speech})*" for note in gen.concept_notes)
    recycled_list = ", ".join(f"`{item}`" for item in ctx.recycled_concepts[:8]) if ctx.recycled_concepts else "-"
    lines.append(f"| {labels['new_in_unit']} | {labels['recycled']} |")
    lines.append("| :--- | :--- |")
    lines.append(f"| {new_list} | {recycled_list} |")
    lines.append("")

    # Section 1: Key Language
    lines.append(f"{h2} {labels['key_language']}")
    lines.append("")
    for idx, note in enumerate(gen.concept_notes, start=1):
        lines.append(f"{idx}. **`{note.headword}`** *({note.part_of_speech})*: {note.gloss}")
        src = concept_map.get(note.concept_ref)
        if src and src.examples:
            for ex in src.examples[:2]:
                lines.append(f"   - *{ex}*")
        if note.watch_out:
            lines.append(f"   - **{labels['watch_out']}:** {note.watch_out}")
    lines.append("")

    if gen.useful_frames:
        lines.append(f"{h3} {labels['useful_frames']}")
        lines.append("")
        lines.append(f"| {labels['frame']} | {labels['example']} |")
        lines.append("| :--- | :--- |")
        for frame in gen.useful_frames:
            lines.append(f"| `{frame.pattern}` | *{frame.example}* |")
        lines.append("")

    # Section 2: Practice (all authored exercises as cloze with L1 hints)
    if ctx.cloze_exercises:
        lines.append(f"{h2} {labels['practice']}")
        lines.append(f"*{labels['practice_hint']}*")
        lines.append("")
        for idx, ex in enumerate(ctx.cloze_exercises, start=1):
            hint_obj = hint_map.get(ex.exercise_id)
            hint_text = hint_obj.hint if hint_obj else (ex.target_concept_sense or ex.target_concept_display)
            prompt_md = _inject_hint_markdown(ex.cloze_prompt, hint_text)
            lines.append(f"{idx}. {prompt_md}")
        lines.append("")

    # Section 3: Model Dialogue
    if ctx.dialogue_turns:
        title_suffix = f": {ctx.dialogue_title}" if ctx.dialogue_title else ""
        lines.append(f"{h2} {labels['model_dialogue']}{title_suffix}")
        lines.append("")
        for turn in ctx.dialogue_turns:
            lines.append(f"> **{turn.speaker}:** {turn.text}")
            lines.append(">")
        if lines[-1] == ">":
            lines.pop()
        lines.append("")
        if gen.dialogue_note:
            lines.append(f"**{labels['note']}:** {gen.dialogue_note}")
            lines.append("")

    # Section 4: Your Turn
    lines.append(f"{h2} {labels['your_turn']}")
    lines.append("")
    if rp_setting:
        lines.append(f"**{labels['situation']}:** {rp_setting}")
        lines.append("")
    if gen.practice_writing_prompt:
        lines.append(f"- **{labels['writing']}:** {gen.practice_writing_prompt}")
    if gen.practice_speaking_prompt:
        lines.append(f"- **{labels['speaking']}:** {gen.practice_speaking_prompt}")
    if gen.practice_writing_prompt or gen.practice_speaking_prompt:
        lines.append("")
    if rp_goals:
        lines.append(f"**{labels['self_check']}:**")
        for goal in rp_goals:
            lines.append(f"- [ ] {goal}")
        lines.append("")

    # Answer Key
    if ctx.cloze_exercises or gen.sample_practice_dialogue:
        lines.append("---")
        lines.append("")
        lines.append(f"{h2} {labels['answer_key']}")
        lines.append("")
        for idx, ex in enumerate(ctx.cloze_exercises, start=1):
            hint_obj = hint_map.get(ex.exercise_id)
            translation = hint_obj.translation.strip() if hint_obj and hint_obj.translation else ""
            if translation:
                lines.append(f"{idx}. **`{ex.answer}`** : *{ex.full_text}* ({translation})")
            else:
                lines.append(f"{idx}. **`{ex.answer}`** : *{ex.full_text}*")
        if gen.sample_practice_dialogue:
            lines.append("")
            lines.append(f"**{labels['sample_answer']}:**")
            for turn in gen.sample_practice_dialogue:
                lines.append(f"- **{turn.speaker}:** {turn.text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_book_markdown(book: RenderedBook) -> str:
    labels = _labels_for(book.l1)
    lines: list[str] = [
        f"# {book.title}",
        "",
        f"*{book.framework.upper()} {book.level.upper()} · {book.language} (L1: {book.l1})*",
        "",
        f"## {labels['toc']}",
        "",
    ]
    for unit in book.units:
        lines.append(f"- {labels['unit']} {unit.context.unit_number}: {unit.content.unit_title}")
    lines.append("")
    for unit in book.units:
        lines.append("---")
        lines.append("")
        lines.append(render_unit_markdown(unit, heading_level=2).rstrip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_HTML_CSS = """
:root {
  --ink: #1f2428;
  --muted: #586069;
  --accent: #1d4ed8;
  --border: #d8dee4;
  --bg-soft: #f6f8fa;
  --bg-warn: #fffbeb;
  --border-warn: #f59e0b;
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Georgia, serif;
  color: var(--ink);
  line-height: 1.6;
  max-width: 820px;
  margin: 0 auto;
  padding: 2rem 1.5rem 4rem;
}
h1, h2, h3 { line-height: 1.25; margin-top: 1.6rem; }
h1 { font-size: 1.9rem; border-bottom: 2px solid var(--ink); padding-bottom: 0.4rem; }
h2 { font-size: 1.35rem; color: var(--accent); margin-top: 1.8rem; }
h3 { font-size: 1.05rem; margin-top: 1.2rem; }
.meta-box {
  background: var(--bg-soft);
  border-left: 4px solid var(--accent);
  padding: 0.85rem 1rem;
  border-radius: 0 6px 6px 0;
  margin: 1rem 0;
}
.badge { font-size: 0.85rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.95rem; }
th, td { border: 1px solid var(--border); padding: 0.55rem 0.75rem; text-align: left; vertical-align: top; }
th { background: var(--bg-soft); font-weight: 600; }
.blank { font-weight: 600; letter-spacing: 0.05em; }
.cloze-hint { color: var(--muted); font-style: italic; font-size: 0.93em; }
.cloze-list li { margin: 0.55rem 0; }
.watch-out {
  background: var(--bg-warn);
  border-left: 3px solid var(--border-warn);
  padding: 0.35rem 0.7rem;
  margin-top: 0.35rem;
  font-size: 0.92rem;
}
.dialogue {
  background: var(--bg-soft);
  border-left: 3px solid var(--border);
  padding: 0.9rem 1.1rem;
  margin: 0.9rem 0;
}
.dialogue p { margin: 0.45rem 0; }
.answer-key {
  margin-top: 2rem;
  padding-top: 1rem;
  border-top: 2px dashed var(--border);
  font-size: 0.94rem;
}
.unit { margin-bottom: 3rem; }
code { background: var(--bg-soft); padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.9em; }
@media print {
  body { max-width: none; padding: 0.5in; font-size: 11pt; }
  .unit { page-break-after: always; }
  .unit:last-child { page-break-after: auto; }
}
"""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _render_unit_html_fragment(unit: RenderedUnit) -> str:
    ctx = unit.context
    gen = unit.content
    labels = _labels_for(ctx.l1)
    concept_map = _concept_lookup(ctx.new_concepts)
    hint_map = _hint_lookup(gen.cloze_hints)

    goal_text = gen.goal_l1.strip() or ctx.outcome
    rp_setting = (gen.role_play_setting_l1 or "").strip() or (ctx.role_play.setting if ctx.role_play else "")
    rp_goals = gen.role_play_goals_l1 or (list(ctx.role_play.goals) if ctx.role_play else [])

    parts: list[str] = []
    parts.append('<article class="unit">')
    parts.append(f"<h1>{_esc(labels['unit'])} {ctx.unit_number}: {_esc(gen.unit_title)}</h1>")
    parts.append(
        '<div class="meta-box">'
        f'<div class="badge">{_esc(ctx.framework.upper())} {_esc(ctx.level.upper())} · <code>{_esc(ctx.task_id)}</code> · L1: <code>{_esc(ctx.l1)}</code></div>'
        f"<div><strong>{_esc(labels['goal'])}:</strong> {_esc(goal_text)}</div>"
        "</div>"
    )
    if gen.context_lead.strip():
        parts.append(f"<p>{_esc(gen.context_lead.strip())}</p>")

    new_html = ", ".join(f"<strong>{_esc(n.headword)}</strong> <em>({_esc(n.part_of_speech)})</em>" for n in gen.concept_notes)
    recycled_html = ", ".join(f"<code>{_esc(r)}</code>" for r in ctx.recycled_concepts[:8]) if ctx.recycled_concepts else "-"
    parts.append(
        "<table><thead><tr>"
        f"<th>{_esc(labels['new_in_unit'])}</th><th>{_esc(labels['recycled'])}</th>"
        "</tr></thead><tbody><tr>"
        f"<td>{new_html}</td><td>{recycled_html}</td>"
        "</tr></tbody></table>"
    )

    parts.append(f"<h2>{_esc(labels['key_language'])}</h2>")
    parts.append("<ol>")
    for note in gen.concept_notes:
        src = concept_map.get(note.concept_ref)
        ex_html = ""
        if src and src.examples:
            ex_items = "".join(f"<li><em>{_esc(ex)}</em></li>" for ex in src.examples[:2])
            ex_html = f"<ul>{ex_items}</ul>"
        warn_html = (
            f'<div class="watch-out"><strong>{_esc(labels["watch_out"])}:</strong> {_esc(note.watch_out)}</div>'
            if note.watch_out
            else ""
        )
        parts.append(
            f"<li><strong><code>{_esc(note.headword)}</code></strong> "
            f"<em>({_esc(note.part_of_speech)})</em>: {_esc(note.gloss)}{ex_html}{warn_html}</li>"
        )
    parts.append("</ol>")

    if gen.useful_frames:
        parts.append(f"<h3>{_esc(labels['useful_frames'])}</h3>")
        parts.append(
            f"<table><thead><tr><th>{_esc(labels['frame'])}</th><th>{_esc(labels['example'])}</th></tr></thead><tbody>"
        )
        for frame in gen.useful_frames:
            parts.append(f"<tr><td><code>{_esc(frame.pattern)}</code></td><td><em>{_esc(frame.example)}</em></td></tr>")
        parts.append("</tbody></table>")

    if ctx.cloze_exercises:
        parts.append(f"<h2>{_esc(labels['practice'])}</h2>")
        parts.append(f"<p><em>{_esc(labels['practice_hint'])}</em></p>")
        parts.append('<ol class="cloze-list">')
        for ex in ctx.cloze_exercises:
            hint_obj = hint_map.get(ex.exercise_id)
            hint_text = hint_obj.hint if hint_obj else (ex.target_concept_sense or ex.target_concept_display)
            parts.append(f"<li>{_inject_hint_html(ex.cloze_prompt, hint_text)}</li>")
        parts.append("</ol>")

    if ctx.dialogue_turns:
        suffix = f": {ctx.dialogue_title}" if ctx.dialogue_title else ""
        parts.append(f"<h2>{_esc(labels['model_dialogue'])}{_esc(suffix)}</h2>")
        parts.append('<div class="dialogue">')
        for turn in ctx.dialogue_turns:
            parts.append(f"<p><strong>{_esc(turn.speaker)}:</strong> {_esc(turn.text)}</p>")
        parts.append("</div>")
        if gen.dialogue_note:
            parts.append(f"<p><strong>{_esc(labels['note'])}:</strong> {_esc(gen.dialogue_note)}</p>")

    parts.append(f"<h2>{_esc(labels['your_turn'])}</h2>")
    if rp_setting:
        parts.append(f"<p><strong>{_esc(labels['situation'])}:</strong> {_esc(rp_setting)}</p>")
    if gen.practice_writing_prompt or gen.practice_speaking_prompt:
        parts.append("<ul>")
        if gen.practice_writing_prompt:
            parts.append(f"<li><strong>{_esc(labels['writing'])}:</strong> {_esc(gen.practice_writing_prompt)}</li>")
        if gen.practice_speaking_prompt:
            parts.append(f"<li><strong>{_esc(labels['speaking'])}:</strong> {_esc(gen.practice_speaking_prompt)}</li>")
        parts.append("</ul>")
    if rp_goals:
        parts.append(f"<p><strong>{_esc(labels['self_check'])}:</strong></p><ul>")
        for goal in rp_goals:
            parts.append(f"<li>&#9744; {_esc(goal)}</li>")
        parts.append("</ul>")

    if ctx.cloze_exercises or gen.sample_practice_dialogue:
        parts.append(f'<section class="answer-key"><h2>{_esc(labels["answer_key"])}</h2>')
        if ctx.cloze_exercises:
            parts.append("<ol>")
            for ex in ctx.cloze_exercises:
                hint_obj = hint_map.get(ex.exercise_id)
                translation = hint_obj.translation.strip() if hint_obj and hint_obj.translation else ""
                trans_html = f" ({_esc(translation)})" if translation else ""
                parts.append(f"<li><strong><code>{_esc(ex.answer)}</code></strong>: <em>{_esc(ex.full_text)}</em>{trans_html}</li>")
            parts.append("</ol>")
        if gen.sample_practice_dialogue:
            dlg_items = "".join(
                f"<li><strong>{_esc(t.speaker)}:</strong> {_esc(t.text)}</li>" for t in gen.sample_practice_dialogue
            )
            parts.append(f"<p><strong>{_esc(labels['sample_answer'])}:</strong></p><ul>{dlg_items}</ul>")
        parts.append("</section>")
    parts.append("</article>")
    return "\n".join(parts)


def render_unit_html(unit: RenderedUnit) -> str:
    title = f"Unit {unit.context.unit_number}: {unit.content.unit_title}"
    body = _render_unit_html_fragment(unit)
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{_esc(unit.context.l1)}">\n'
        f"<head><meta charset=\"utf-8\"><title>{_esc(title)}</title><style>{_HTML_CSS}</style></head>\n"
        f"<body>{body}</body>\n</html>\n"
    )


def render_book_html(book: RenderedBook) -> str:
    labels = _labels_for(book.l1)
    toc_items = "".join(
        f"<li>{_esc(labels['unit'])} {u.context.unit_number}: {_esc(u.content.unit_title)}</li>" for u in book.units
    )
    units_html = "\n".join(_render_unit_html_fragment(u) for u in book.units)
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{_esc(book.l1)}">\n'
        f"<head><meta charset=\"utf-8\"><title>{_esc(book.title)}</title><style>{_HTML_CSS}</style></head>\n"
        "<body>\n"
        f"<header><h1>{_esc(book.title)}</h1>"
        f"<p><em>{_esc(book.framework.upper())} {_esc(book.level.upper())} · {_esc(book.language)} (L1: {_esc(book.l1)})</em></p>"
        f"<h2>{_esc(labels['toc'])}</h2><ul>{toc_items}</ul></header>\n"
        f"{units_html}\n"
        "</body>\n</html>\n"
    )
