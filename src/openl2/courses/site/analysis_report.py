"""Self-contained HTML report renderers for ``openl2 analyze-text`` and ``openl2 analyze-passages``."""

from __future__ import annotations

import json
import re
from collections import OrderedDict, defaultdict
from html import escape
from pathlib import Path
from typing import Any

from ..linguistic_analysis import LinguisticAnalysis
from ..passage_analysis import PassageAnalysisReport, PassageCorpusReport
from .data import clean_concept_text, strip_slot_constraints

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

_LEVEL_PALETTE = [
    ("var(--lex-bg)", "var(--lex-border)", "var(--lex-text)"),
    ("rgba(59, 130, 246, 0.14)", "rgba(59, 130, 246, 0.45)", "var(--text)"),
    ("var(--skill-bg)", "var(--skill-border)", "var(--skill-text)"),
    ("var(--expr-bg)", "var(--expr-border)", "var(--expr-text)"),
    ("rgba(236, 72, 153, 0.14)", "rgba(236, 72, 153, 0.45)", "var(--text)"),
    ("rgba(14, 165, 233, 0.14)", "rgba(14, 165, 233, 0.45)", "var(--text)"),
]

_EXTRA_CSS = """
.report-shell { max-width: 1020px; margin: 0 auto; padding: 2rem 1.5rem 4rem; }
.report-subtitle { color: var(--text-muted); margin: -0.35rem 0 1.25rem; font-size: 0.96rem; line-height: 1.55; }
.report-text-box {
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  border-radius: 0.65rem;
  padding: 1.15rem 1.25rem;
  font-size: 1.08rem;
  line-height: 2.05;
  white-space: pre-wrap;
  margin: 0.65rem 0 1.25rem;
}
.tok {
  display: inline-block;
  line-height: 1.45;
  white-space: nowrap;
  padding: 0.08rem 0.3rem;
  border-radius: 0.28rem;
  border: 1px solid transparent;
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, box-shadow 120ms ease;
}
.tok:hover, .tok:focus-visible {
  box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.35);
  outline: none;
}
.tok-popover {
  position: fixed;
  z-index: 1000;
  width: min(340px, calc(100vw - 24px));
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 0.65rem;
  box-shadow: 0 12px 28px rgba(15, 23, 42, 0.18);
  padding: 0.75rem 0.9rem;
  font-size: 0.84rem;
  line-height: 1.45;
  pointer-events: none;
}
.tok-popover[hidden] { display: none; }
.tok-pop-head { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.35rem; }
.tok-pop-word { font-size: 1rem; font-weight: 700; }
.tok-pop-meta { font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.35rem; }
.tok-pop-sense { font-size: 0.8rem; color: var(--text); margin-bottom: 0.4rem; }
.tok-pop-sec { border-top: 1px solid var(--border); padding-top: 0.38rem; margin-top: 0.38rem; }
.tok-pop-sec-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); margin-bottom: 0.22rem; }
.tok-pop-list { margin: 0; padding-left: 1rem; font-size: 0.79rem; }
.tok-pop-list li { margin-bottom: 0.15rem; }
.tok-matched { background: var(--lex-bg); border-color: var(--lex-border); color: var(--lex-text); }
.tok-later { background: var(--expr-bg); border-color: var(--expr-border); color: var(--expr-text); }
.tok-unmatched { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.45); color: inherit; }
.tok-poly { background: var(--skill-bg); border-color: var(--skill-border); color: var(--skill-text); }
.tok-lv-0 { background: var(--lex-bg); border-color: var(--lex-border); color: var(--lex-text); }
.tok-lv-1 { background: rgba(59, 130, 246, 0.14); border-color: rgba(59, 130, 246, 0.45); color: var(--text); }
.tok-lv-2 { background: var(--skill-bg); border-color: var(--skill-border); color: var(--skill-text); }
.tok-lv-3 { background: var(--expr-bg); border-color: var(--expr-border); color: var(--expr-text); }
.tok-lv-4 { background: rgba(236, 72, 153, 0.14); border-color: rgba(236, 72, 153, 0.45); color: var(--text); }
.tok-lv-5 { background: rgba(14, 165, 233, 0.14); border-color: rgba(14, 165, 233, 0.45); color: var(--text); }

.readiness-panel {
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  border-radius: 0.65rem;
  padding: 1rem 1.15rem;
  margin: 0.75rem 0 1.35rem;
  display: grid;
  gap: 0.95rem;
}
.comp-bar-title {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
  margin-bottom: 0.4rem;
}
.comp-bar-track { position: relative; }
.comp-bar {
  display: flex;
  height: 0.85rem;
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg);
}
.comp-threshold {
  position: absolute;
  left: 95%;
  top: -3px;
  bottom: -3px;
  width: 0;
  border-left: 1.5px dashed var(--text-muted);
  opacity: 0.75;
  pointer-events: none;
}
.comp-seg { height: 100%; min-width: 3px; }
.comp-seg-0 { background: #16a34a; }
.comp-seg-1 { background: #3b82f6; }
.comp-seg-2 { background: #8b5cf6; }
.comp-seg-3 { background: #f59e0b; }
.comp-seg-4 { background: #ec4899; }
.comp-seg-5 { background: #0ea5e9; }
.comp-seg-other { background: #94a3b8; }
.comp-seg-out { background: #ef4444; }
.comp-legend { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 0.45rem; font-size: 0.8rem; color: var(--text-muted); }
.comp-dot { display: inline-block; width: 0.58rem; height: 0.58rem; border-radius: 999px; margin-right: 0.3rem; vertical-align: middle; }

.legend { display: flex; flex-wrap: wrap; gap: 0.55rem; font-size: 0.82rem; margin: 0.35rem 0 0.55rem; }
.legend-item { display: inline-flex; align-items: center; gap: 0.35rem; }
.level-bars { display: grid; gap: 0.45rem; margin: 0.75rem 0 1.25rem; }
.level-bar-row { display: grid; grid-template-columns: 108px minmax(0, 1fr) 48px; align-items: center; gap: 0.65rem; font-size: 0.86rem; }
.level-bar-track { height: 0.65rem; border-radius: 999px; background: var(--bg-subtle); border: 1px solid var(--border); overflow: hidden; }
.level-bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }

.level-pill {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 0.1rem 0.45rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  text-transform: uppercase;
  white-space: nowrap;
}
.hit-badge {
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 700;
  padding: 0.1rem 0.45rem;
  border-radius: 999px;
  background: var(--skill-bg);
  border: 1px solid var(--skill-border);
  color: var(--skill-text);
}
.skill-title { font-weight: 650; display: block; line-height: 1.35; }
.skill-title-link {
  font-weight: 650;
  display: inline-block;
  line-height: 1.35;
  color: inherit;
  text-decoration: none;
}
.skill-title-link:hover { color: var(--accent); text-decoration: underline; }
.skill-sig {
  display: inline-block;
  font-size: 0.8rem;
  font-weight: 500;
  color: var(--skill-text);
  background: var(--skill-bg);
  border: 1px solid var(--skill-border);
  border-radius: 0.3rem;
  padding: 0.08rem 0.42rem;
  margin-top: 0.24rem;
}
.span-chips { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-bottom: 0.35rem; }
.span-chip {
  display: inline-block;
  font-size: 0.84rem;
  padding: 0.12rem 0.45rem;
  border-radius: 0.3rem;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}
.bindings-details summary { font-size: 0.76rem; color: var(--text-muted); cursor: pointer; user-select: none; }
.binding-list { display: flex; flex-wrap: wrap; gap: 0.28rem; margin-top: 0.3rem; }
.binding-pill {
  display: inline-block;
  font-size: 0.75rem;
  padding: 0.08rem 0.38rem;
  border-radius: 0.25rem;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}
.lex-group { margin: 0.75rem 0 1.15rem; }
.lex-group-head { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.45rem; font-size: 0.92rem; }
.lex-chip {
  display: inline-flex;
  flex-direction: column;
  justify-content: center;
  gap: 0.08rem;
  padding: 0.35rem 0.6rem;
  border-radius: 0.45rem;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  text-decoration: none;
  color: inherit;
  max-width: 280px;
}
a.lex-chip:hover { border-color: var(--accent); }
.lex-chip-top { display: flex; align-items: baseline; gap: 0.4rem; }
.lex-chip-word { font-weight: 650; font-size: 0.9rem; }
.lex-chip-pos { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.03em; }
.lex-chip-sense { font-size: 0.76rem; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
"""


def _e(value: Any) -> str:
    return escape(str(value or ""), quote=True)


def _inline_css() -> str:
    base = (ASSETS_DIR / "site.css").read_text(encoding="utf-8")
    return base + "\n" + _EXTRA_CSS


def _format_level(level_id: str, level_labels: dict[str, str] | None = None) -> str:
    if level_labels and level_id in level_labels:
        return level_labels[level_id]
    lower = level_id.lower()
    if lower in {"multi-level", "ambiguous"}:
        return "Multi-level"
    if lower == "other":
        return "Function words & other"
    if lower == "unassigned":
        return "Unassigned"
    if level_id.isdigit():
        return f"HSK {level_id}"
    return level_id.upper()


def _humanize_slug(slug: str) -> str:
    cleaned = re.sub(r"-[0-9a-f]{8,10}$", "", slug.strip())
    cleaned = cleaned.replace("_", " ").replace("-", " ").strip()
    return cleaned


def _build_concept_metadata(
    inventory: Any | None,
    library_lookup: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Build a unified ref -> human-readable metadata map from inventory + optional library lookup."""
    meta: dict[str, dict[str, Any]] = {}
    concept_levels: dict[str, str] = {}
    set_names: dict[str, str] = {}

    if inventory is not None:
        concept_levels = dict(getattr(inventory, "concept_levels", {}) or {})
        for cs in getattr(inventory, "concept_sets", ()) or ():
            key = getattr(cs, "key", "")
            name = getattr(cs, "name", "")
            if key and name:
                set_names[key] = name
        for c in getattr(inventory, "concepts", ()) or ():
            key = getattr(c, "key", "")
            if not key:
                continue
            ref = key if key.startswith("concept:") else f"concept:{key}"
            pos_val = getattr(c, "pos", None)
            pos_str = pos_val.value if hasattr(pos_val, "value") else (str(pos_val) if pos_val else "")
            entry = {
                "ref": ref,
                "text": str(getattr(c, "text", "") or _humanize_slug(key)),
                "sense": str(getattr(c, "sense", "") or ""),
                "pos": pos_str,
                "kind": str(getattr(c, "kind", "") or "lexical"),
                "level": concept_levels.get(ref, ""),
                "skill_name": "",
                "anchor": "",
            }
            meta[ref] = entry
            meta[key] = entry

    if library_lookup:
        for key, lib_entry in library_lookup.items():
            ref = key if key.startswith("concept:") else f"concept:{key}"
            existing = meta.get(ref) or meta.get(key)
            if existing:
                if not existing.get("skill_name") and lib_entry.get("skill_name"):
                    existing["skill_name"] = lib_entry["skill_name"]
                if not existing.get("sense") and lib_entry.get("sense"):
                    existing["sense"] = lib_entry["sense"]
                if lib_entry.get("anchor"):
                    existing["anchor"] = lib_entry["anchor"]
                if lib_entry.get("text") and (not existing.get("text") or existing["text"] == key):
                    existing["text"] = lib_entry["text"]
            else:
                entry = {
                    "ref": ref,
                    "text": str(lib_entry.get("text") or _humanize_slug(key)),
                    "sense": str(lib_entry.get("sense") or ""),
                    "pos": "",
                    "kind": str(lib_entry.get("kind") or "lexical"),
                    "level": concept_levels.get(ref, ""),
                    "skill_name": str(lib_entry.get("skill_name") or ""),
                    "anchor": str(lib_entry.get("anchor") or ""),
                }
                meta[ref] = entry
                meta[key] = entry

    # Store auxiliary maps under private keys
    meta["__concept_levels__"] = concept_levels  # type: ignore[assignment]
    meta["__set_names__"] = set_names  # type: ignore[assignment]
    return meta


def _resolve_ref_meta(ref: str, meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    concept_levels: dict[str, str] = meta.get("__concept_levels__", {})  # type: ignore[assignment]
    set_names: dict[str, str] = meta.get("__set_names__", {})  # type: ignore[assignment]
    bare = ref.removeprefix("concept:")
    if ref in meta:
        out = dict(meta[ref])
        if not out.get("level"):
            out["level"] = concept_levels.get(ref, "")
        return out
    if bare in meta:
        out = dict(meta[bare])
        if not out.get("level"):
            out["level"] = concept_levels.get(ref, "")
        return out

    # Skill ref pattern: concept:<set-key>.<sub-concept-key>
    if "." in bare:
        set_key, sub_key = bare.split(".", 1)
        sub_entry = meta.get(sub_key) or meta.get(f"concept:{sub_key}")
        group_name = (
            (sub_entry.get("skill_name") if sub_entry else "")
            or set_names.get(set_key)
            or _humanize_slug(set_key).capitalize()
        )
        sub_label = (
            (sub_entry.get("text") if sub_entry else "")
            or clean_concept_text(sub_key, "", group_name)
        )
        return {
            "ref": ref,
            "text": sub_label,
            "sense": (sub_entry.get("sense") if sub_entry else "") or "",
            "pos": "",
            "kind": "skill",
            "level": concept_levels.get(ref, ""),
            "skill_name": group_name,
            "anchor": (sub_entry.get("anchor") if sub_entry else "") or "",
        }

    return {
        "ref": ref,
        "text": _humanize_slug(bare),
        "sense": "",
        "pos": "",
        "kind": "lexical",
        "level": concept_levels.get(ref, ""),
        "skill_name": "",
        "anchor": "",
    }


def _wrap_report_html(
    *,
    title: str,
    badge: str,
    body_html: str,
    brand: str = "OpenL2 Text Analysis",
    extra_script: str = "",
    hub_url: str | None = None,
    hub_label: str = "Back",
) -> str:
    css = _inline_css()
    hub_link = (
        f'<a class="header-link" href="{_e(hub_url)}">← {_e(hub_label)}</a>'
        if hub_url
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_e(title)}</title>
  <style>{css}</style>
</head>
<body>
  <header class="site-header">
    <span class="site-brand">
      <span>{_e(brand)}</span>
      <span class="site-brand-badge">{_e(badge)}</span>
    </span>
    <div class="site-header-actions">
      {hub_link}
      <button type="button" class="theme-toggle" data-theme-toggle>Dark mode</button>
    </div>
  </header>
  <main class="report-shell">
    {body_html}
  </main>
  <script>
    (() => {{
      const root = document.documentElement;
      const saved = localStorage.getItem('starlight-theme');
      if (saved === 'dark' || saved === 'light') root.dataset.theme = saved;
      else if (window.matchMedia('(prefers-color-scheme: dark)').matches) root.dataset.theme = 'dark';
      const btn = document.querySelector('[data-theme-toggle]');
      if (btn) {{
        const sync = () => {{ btn.textContent = root.dataset.theme === 'dark' ? 'Light mode' : 'Dark mode'; }};
        sync();
        btn.addEventListener('click', () => {{
          root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
          localStorage.setItem('starlight-theme', root.dataset.theme);
          sync();
        }});
      }}
    }})();
    {extra_script}
  </script>
</body>
</html>
"""


def _render_level_bars(
    title: str,
    counts: dict[str, int],
    level_labels: dict[str, str] | None = None,
) -> str:
    if not counts:
        return ""
    total = max(sum(counts.values()), 1)
    rows = []
    for lv, cnt in counts.items():
        pct = min(100.0, (cnt / total) * 100.0)
        label = _format_level(lv, level_labels)
        rows.append(
            '<div class="level-bar-row">'
            f'<strong>{_e(label)}</strong>'
            f'<div class="level-bar-track"><div class="level-bar-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span style="text-align:right;">{cnt}</span>'
            "</div>"
        )
    return f'<h3>{_e(title)}</h3><div class="level-bars">{"".join(rows)}</div>'


def _render_analyzed_text_section(
    report: PassageAnalysisReport,
    analysis: LinguisticAnalysis | None,
    *,
    level_reports: list[tuple[str, PassageAnalysisReport]] | None,
    level_labels: dict[str, str] | None,
    default_view: str,
    meta: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Return (section_html, interactive_js)."""
    text = report.text
    if analysis is None or not analysis.tokens:
        return (
            f'<h2>Analyzed Text</h2><div class="report-text-box" lang="{_e(report.language)}">{_e(text)}</div>',
            "",
        )

    ordered_levels = [lv for lv, _ in (level_reports or [])]
    level_rank = {lv: idx for idx, lv in enumerate(ordered_levels)}

    unmatched_spans = {(t.start, t.end): t for t in report.unmatched_tokens}
    later_spans_default = {(t.start, t.end): t for t in report.later_level_tokens}
    poly_spans = {(t.start, t.end): t for t in report.polysemous_tokens}
    # A Korean surface such as 수 can be a lexical noun at one position
    # and a grammatical element at another. Prefer position-specific evidence.
    words = {w.start: w for w in report.derived_words}
    endings = {w.start: w for w in report.word_endings}
    lexical = {m.start: m.concept_ref for m in report.lexical_occurrences}
    unresolved: dict[int, list[str]] = defaultdict(list)
    for item in report.ambiguous_skills:
        choices = [_resolve_ref_meta(ref, meta) for ref in item.candidate_refs]
        for tok in analysis.tokens:
            if item.start <= tok.start < item.end:
                unresolved[tok.start].extend(choice.get("sense") or choice.get("skill_name") or choice["text"] for choice in choices)

    # For each token span, compute earliest level where it is prepared across level_reports
    token_intro_level: dict[tuple[int, int], str] = {}
    if level_reports:
        later_by_level = {
            lv: {(t.start, t.end) for t in rep.later_level_tokens}
            for lv, rep in level_reports
        }
        unmatched_by_level = {
            lv: {(t.start, t.end) for t in rep.unmatched_tokens}
            for lv, rep in level_reports
        }
        for tok in analysis.tokens:
            span = (tok.start, tok.end)
            if span in unmatched_spans:
                continue
            for lv, _ in level_reports:
                if span not in later_by_level[lv] and span not in unmatched_by_level[lv]:
                    token_intro_level[span] = lv
                    break

    # Map token (start, end) -> matched skills & chunks for rich hover popovers
    skills_by_span: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    for sk in report.matched_skills:
        ref = getattr(sk, "concept_ref", "") or getattr(sk, "ref", "") or ""
        info = _resolve_ref_meta(ref, meta)
        skill_label = info.get("skill_name") or info.get("text") or _humanize_slug(ref.removeprefix("concept:"))
        sk_lv = _format_level(info["level"], level_labels) if info.get("level") else ""
        for b in getattr(sk, "bindings", ()) or ():
            b_start = getattr(b, "start", None)
            b_end = getattr(b, "end", None)
            if isinstance(b_start, int) and isinstance(b_end, int):
                entry = {"skill": skill_label, "role": str(getattr(b, "role", "") or ""), "level": sk_lv}
                if entry not in skills_by_span[(b_start, b_end)]:
                    skills_by_span[(b_start, b_end)].append(entry)

    chunks_by_span: dict[tuple[int, int], list[str]] = defaultdict(list)
    for ch in report.matched_chunks:
        for tok in analysis.tokens:
            if tok.start >= ch.start and tok.end <= ch.end:
                if ch.text not in chunks_by_span[(tok.start, tok.end)]:
                    chunks_by_span[(tok.start, tok.end)].append(ch.text)

    # Index matched lexical concepts by lowercased lemma/text for quick token lookup
    lex_by_lemma: dict[str, dict[str, Any]] = {}
    for ref in report.matched_lexical_refs:
        info = _resolve_ref_meta(ref, meta)
        for cand_key in (
            info.get("text", "").lower(),
            re.sub(r"^(der|die|das|el|la|le|un|une|il|lo|i|gli|le|de|het)\s+", "", info.get("text", "").lower()),
            ref.removeprefix("concept:").lower(),
        ):
            if cand_key and cand_key not in lex_by_lemma:
                lex_by_lemma[cand_key] = info

    tok_popovers: dict[str, dict[str, Any]] = {}
    parts: list[str] = []
    cursor = 0
    tok_id_counter = 0
    for tok in sorted(analysis.tokens, key=lambda t: (t.start, t.end)):
        if tok.start < cursor or tok.end > len(text):
            continue
        if tok.start > cursor:
            parts.append(_e(text[cursor : tok.start]))
        span_key = (tok.start, tok.end)
        surface = text[tok.start : tok.end]
        pos = getattr(tok, "pos", None) or ""
        lemma = getattr(tok, "lemma", None) or ""

        if pos in {"PUNCT", "SPACE", "SYM"}:
            parts.append(_e(surface))
        else:
            tok_id = f"t{tok_id_counter}"
            tok_id_counter += 1
            intro_lv = token_intro_level.get(span_key, "")
            lv_idx = level_rank.get(intro_lv, -1)
            if report.lexical_occurrences:
                lex_info = _resolve_ref_meta(lexical[tok.start], meta) if tok.start in lexical and span_key not in poly_spans else None
            else:
                lex_info = lex_by_lemma.get((lemma or surface).lower()) or lex_by_lemma.get(surface.lower())
            pop: dict[str, Any] = {
                "surface": surface,
                "lemma": lemma or surface,
                "pos": pos,
                "level": _format_level(intro_lv, level_labels) if intro_lv else "",
                "status": "recognized",
                "concept": lex_info["text"] if lex_info else "",
                "sense": lex_info["sense"] if lex_info else "",
                "skills": skills_by_span.get(span_key, [])[:6],
                "chunks": chunks_by_span.get(span_key, []),
                "candidates": [],
            }
            if word := words.get(tok.start):
                pop["derivation"] = f"{text[word.start:word.base_end]} + -{word.suffix} → {word.citation}"
            if ending := endings.get(tok.start):
                pop["ending"] = f"{ending.form} · {ending.tag}"
            if tok.start in unresolved:
                pop["unresolved"] = unresolved[tok.start]
            if span_key in unmatched_spans:
                status = "unmatched"
                cls = "tok tok-unmatched"
                pop["status"] = "outside"
            elif span_key in poly_spans:
                status = "poly"
                cands = []
                for ref in poly_spans[span_key].candidate_refs[:5]:
                    option = _resolve_ref_meta(ref, meta)
                    label = option["text"]
                    if report.lexical_occurrences and option.get("sense"):
                        label += f" · {option['sense']}"
                    cands.append(label)
                cls = f"tok tok-lv-{lv_idx % 6}" if (default_view == "by-level" and lv_idx >= 0) else "tok tok-poly"
                pop["status"] = "polysemous"
                pop["candidates"] = cands
            elif default_view == "by-level" and lv_idx >= 0:
                status = "matched"
                cls = f"tok tok-lv-{lv_idx % 6}"
            elif span_key in later_spans_default:
                status = "matched"
                cls = "tok tok-later"
            else:
                status = "matched"
                cls = "tok tok-matched"

            tok_popovers[tok_id] = pop
            parts.append(
                f'<span class="{cls}" tabindex="0" data-tok="1" data-tid="{tok_id}" '
                f'data-status="{status}" data-lv-idx="{lv_idx}" data-lv="{_e(intro_lv)}">{_e(surface)}</span>'
            )
        cursor = tok.end

    if cursor < len(text):
        parts.append(_e(text[cursor:]))

    # Color-coded legend
    if level_reports:
        by_level_legend_items = "".join(
            f'<span class="legend-item"><span class="tok tok-lv-{idx % 6}">{_e(_format_level(lv, level_labels))}</span></span>'
            for idx, lv in enumerate(ordered_levels)
        )
        legend_html = (
            '<div class="legend">'
            f"{by_level_legend_items}"
            '<span class="legend-item"><span class="tok tok-unmatched">Outside inventory</span></span>'
            "</div>"
        )
    else:
        legend_html = (
            '<div class="legend">'
            '<span class="legend-item"><span class="tok tok-matched">Recognized / Prepared</span></span>'
            '<span class="legend-item"><span class="tok tok-later">Later level (untaught)</span></span>'
            '<span class="legend-item"><span class="tok tok-unmatched">Outside inventory</span></span>'
            '<span class="legend-item"><span class="tok tok-poly">Polysemous</span></span>'
            "</div>"
        )
    js = ""

    popover_js = f"""
    (() => {{
      const popData = {json.dumps(tok_popovers, ensure_ascii=False)};
      const pop = document.querySelector('[data-tok-popover]');
      if (!pop) return;
      const esc = (s) => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      function showPop(el) {{
        const d = popData[el.dataset.tid];
        if (!d) return;
        const lvPill = d.status === 'outside'
          ? '<span class="level-pill" style="border-color:rgba(239,68,68,0.5);">Outside inventory</span>'
          : (d.level ? `<span class="level-pill">${{esc(d.level)}}</span>` : '');
        const posPill = d.pos ? `<span class="lex-chip-pos">${{esc(d.pos)}}</span>` : '';
        let html = `<div class="tok-pop-head"><span class="tok-pop-word">${{esc(d.surface)}}</span>${{lvPill}}${{posPill}}</div>`;
        const conceptLine = d.concept && d.concept.toLowerCase() !== d.surface.toLowerCase()
          ? `Concept: <strong>${{esc(d.concept)}}</strong> · lemma: ${{esc(d.lemma)}}`
          : `Lemma: <strong>${{esc(d.lemma)}}</strong>`;
        html += `<div class="tok-pop-meta">${{conceptLine}}</div>`;
        if (d.sense) html += `<div class="tok-pop-sense">${{esc(d.sense)}}</div>`;
        if (d.ending) html += `<div class="tok-pop-meta">Final form · ${{esc(d.ending)}}</div>`;
        if (d.derivation) {{
          html += `<div class="tok-pop-sec"><div class="tok-pop-sec-title">Recognized base</div>${{esc(d.derivation)}}</div>`;
        }}
        if (d.unresolved) {{
          const uses = d.unresolved.map(esc).join(' · ');
          html += `<div class="tok-pop-sec"><div class="tok-pop-sec-title">Unresolved grammar</div>${{uses}}</div>`;
        }}
        if (d.chunks && d.chunks.length) {{
          html += `<div class="tok-pop-sec"><div class="tok-pop-sec-title">Expression</div><div>${{d.chunks.map(esc).join(', ')}}</div></div>`;
        }}
        if (d.candidates && d.candidates.length) {{
          html += `<div class="tok-pop-sec"><div class="tok-pop-sec-title">Polysemous candidates</div><div>${{d.candidates.map(esc).join(' · ')}}</div></div>`;
        }}
        if (d.skills && d.skills.length) {{
          const items = d.skills.map((s) => {{
            const meta = [s.role, s.level].filter(Boolean).join(' · ');
            return `<li>${{esc(s.skill)}}${{meta ? ` <span style="color:var(--text-muted);">(${{esc(meta)}})</span>` : ''}}</li>`;
          }}).join('');
          html += `<div class="tok-pop-sec"><div class="tok-pop-sec-title">Grammar skills (${{d.skills.length}})</div><ul class="tok-pop-list">${{items}}</ul></div>`;
        }}
        pop.innerHTML = html;
        pop.hidden = false;
        const rect = el.getBoundingClientRect();
        const pw = pop.offsetWidth || 300;
        const ph = pop.offsetHeight || 120;
        let left = rect.left + rect.width / 2 - pw / 2;
        left = Math.max(12, Math.min(window.innerWidth - pw - 12, left));
        let top = rect.top - ph - 8;
        if (top < 12) top = rect.bottom + 8;
        pop.style.left = `${{left}}px`;
        pop.style.top = `${{top}}px`;
      }}
      function hidePop() {{ pop.hidden = true; }}
      for (const el of document.querySelectorAll('[data-tok="1"]')) {{
        el.addEventListener('mouseenter', () => showPop(el));
        el.addEventListener('focus', () => showPop(el));
        el.addEventListener('mouseleave', hidePop);
        el.addEventListener('blur', hidePop);
      }}
    }})();
"""

    section_html = (
        f'<h2>Analyzed Text</h2>{legend_html}'
        f'<div class="report-text-box" lang="{_e(report.language)}">{"".join(parts)}</div>'
        '<div class="tok-popover" data-tok-popover hidden role="tooltip"></div>'
    )
    return section_html, js + popover_js


def _render_grouped_skills(
    report: PassageAnalysisReport,
    *,
    meta: dict[str, dict[str, Any]],
    level_labels: dict[str, str] | None,
    library_url: str | None,
) -> str:
    if not report.matched_skills:
        return ""

    grouped: dict[str, list[Any]] = OrderedDict()
    for sk in report.matched_skills:
        ref = getattr(sk, "concept_ref", "") or getattr(sk, "ref", "") or str(sk)
        grouped.setdefault(ref, []).append(sk)

    entries: list[tuple[str, int, str, dict[str, Any], list[Any]]] = []
    for ref, items in grouped.items():
        info = _resolve_ref_meta(ref, meta)
        lv = info.get("level") or ""
        entries.append((lv or "zzz", -len(items), ref, info, items))
    entries.sort(key=lambda x: (x[0], x[1], x[2]))

    rows = []
    for _, _, ref, info, items in entries:
        skill_group = info.get("skill_name") or info.get("text") or _humanize_slug(ref.removeprefix("concept:"))
        pattern_label = strip_slot_constraints(info.get("text") or "")
        if pattern_label and " " not in pattern_label and "-" in pattern_label:
            pattern_label = ""
        show_sub = bool(pattern_label) and pattern_label.lower() != skill_group.lower()
        lv = info.get("level") or ""
        lv_pill = f'<span class="level-pill">{_e(_format_level(lv, level_labels))}</span>' if lv else "—"
        anchor = info.get("anchor") or ""
        if library_url and anchor:
            href = f"{library_url.rstrip('/')}/#{anchor}"
            title_html = f'<a class="skill-title-link" href="{_e(href)}" title="{_e(ref)}">{_e(skill_group)}</a>'
        else:
            title_html = f'<span class="skill-title" title="{_e(ref)}">{_e(skill_group)}</span>'

        spans_seen: list[str] = []
        binding_blocks: list[str] = []
        for sk in items:
            bindings = getattr(sk, "bindings", ()) or ()
            span_text = ""
            if bindings:
                starts = [b.start for b in bindings if isinstance(getattr(b, "start", None), int)]
                ends = [b.end for b in bindings if isinstance(getattr(b, "end", None), int)]
                if starts and ends and 0 <= min(starts) < max(ends) <= len(report.text):
                    span_text = report.text[min(starts) : max(ends)]
                pills = "".join(
                    f'<span class="binding-pill"><strong>{_e(b.role)}</strong>: {_e(b.text)}</span>'
                    for b in sorted(bindings, key=lambda b: getattr(b, "start", 0))
                )
                binding_blocks.append(f'<div class="binding-list">{pills}</div>')
            else:
                start = getattr(sk, "start", None)
                end = getattr(sk, "end", None)
                if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(report.text):
                    span_text = report.text[start:end]
            if span_text and span_text not in spans_seen:
                spans_seen.append(span_text)

        spans_html = '<div class="span-chips">' + "".join(
            f'<span class="span-chip" lang="{_e(report.language)}">{_e(s)}</span>'
            for s in spans_seen[:6]
        )
        if len(spans_seen) > 6:
            spans_html += f'<span class="span-chip">+{len(spans_seen) - 6} more</span>'
        spans_html += "</div>"

        bindings_html = ""
        if binding_blocks:
            if len(binding_blocks) == 1:
                bindings_html = binding_blocks[0]
            else:
                bindings_html = (
                    '<details class="bindings-details">'
                    f'<summary>UD role bindings ({len(binding_blocks)} occurrences)</summary>'
                    f'{"".join(binding_blocks[:8])}'
                    "</details>"
                )

        rows.append(
            "<tr>"
            f"<td>{title_html}"
            + (f'<br><span class="skill-sig" lang="{_e(report.language)}">{_e(pattern_label)}</span>' if show_sub else "")
            + "</td>"
            f"<td>{lv_pill}</td>"
            f'<td><span class="hit-badge">×{len(items)}</span></td>'
            f"<td>{spans_html}{bindings_html}</td>"
            "</tr>"
        )

    return (
        f'<h2>Matched Grammar Skills ({len(grouped)} unique · {len(report.matched_skills)} hits)</h2>'
        '<table class="task-table"><thead><tr>'
        "<th>Skill</th><th>Level</th><th>Hits</th><th>Matched Spans &amp; UD Bindings</th>"
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def _render_lexical_concepts(
    report: PassageAnalysisReport,
    *,
    meta: dict[str, dict[str, Any]],
    level_labels: dict[str, str] | None,
    library_url: str | None,
) -> str:
    if not report.matched_lexical_refs:
        return ""

    by_level: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ref in report.matched_lexical_refs:
        info = _resolve_ref_meta(ref, meta)
        lv = info.get("level") or "unassigned"
        by_level[lv].append(info)

    ordered_keys = sorted(by_level.keys(), key=lambda k: (k == "unassigned", k))
    groups_html = []
    for lv in ordered_keys:
        items = sorted(by_level[lv], key=lambda x: x["text"].lower())
        chips = []
        for info in items:
            word = info["text"]
            pos = info.get("pos") or ""
            sense = info.get("sense") or ""
            anchor = info.get("anchor") or ""
            ref = info["ref"]
            inner = (
                '<span class="lex-chip-top">'
                f'<span class="lex-chip-word" lang="{_e(report.language)}">{_e(word)}</span>'
                + (f'<span class="lex-chip-pos">{_e(pos)}</span>' if pos else "")
                + "</span>"
                + (f'<span class="lex-chip-sense">{_e(sense)}</span>' if sense else "")
            )
            tip = f"{word} ({pos}) — {sense} [{ref}]" if sense else f"{word} [{ref}]"
            if library_url and anchor:
                href = f"{library_url.rstrip('/')}/#{anchor}"
                chips.append(f'<a class="lex-chip" href="{_e(href)}" title="{_e(tip)}">{inner}</a>')
            else:
                chips.append(f'<span class="lex-chip" title="{_e(tip)}">{inner}</span>')
        label = "Unassigned" if lv == "unassigned" else _format_level(lv, level_labels)
        groups_html.append(
            '<div class="lex-group">'
            f'<div class="lex-group-head"><span class="level-pill">{_e(label)}</span>'
            f'<span style="color:var(--text-muted);">{len(items)} concepts</span></div>'
            f'<div class="chip-list">{"".join(chips)}</div>'
            "</div>"
        )

    return f'<h2>Matched Lexical Concepts ({len(report.matched_lexical_refs)})</h2>{"".join(groups_html)}'


def render_analysis_report_html(
    report: PassageAnalysisReport,
    *,
    analysis: LinguisticAnalysis | None = None,
    inventory: Any | None = None,
    level_reports: list[tuple[str, PassageAnalysisReport]] | None = None,
    level_labels: dict[str, str] | None = None,
    default_view: str | None = None,
    difficulty_profile: Any | None = None,
    library_lookup: dict[str, dict[str, Any]] | None = None,
    library_url: str | None = None,
    title: str = "OpenL2 Text Analysis Report",
    subtitle: str | None = None,
    hub_url: str | None = None,
    hub_label: str = "Back",
) -> str:
    """Render a self-contained HTML breakdown of a ``PassageAnalysisReport``."""
    meta = _build_concept_metadata(inventory, library_lookup)
    if report.ambiguous_skills and inventory is not None:
        for skill in inventory.skills:
            for concept in skill.concepts:
                ref = f"concept:{skill.key}.{concept.key}"
                if ref not in meta:
                    meta[ref] = {**_resolve_ref_meta(ref, meta), "sense": concept.sense or skill.name}
    effective_view = default_view or (
        report.level if (report.level and not level_reports) else ("by-level" if level_reports else "checkpoint")
    )

    if level_reports:
        lvl_badge = f"{report.language} · {len(level_reports)} levels"
    else:
        lvl_badge = (
            f"{report.language} · {_format_level(report.level, level_labels)}"
            if report.level
            else report.language
        )
    subtitle_html = f'<p class="report-subtitle">{_e(subtitle)}</p>' if subtitle else ""

    unique_skill_count = len({getattr(sk, "concept_ref", str(sk)) for sk in report.matched_skills})

    # Determine earliest "comfortable reading" level (>= 95% prepared)
    comfortable_lv: tuple[str, float] | None = None
    if level_reports:
        for lv, rep in level_reports:
            pct = (rep.prepared_coverage or 0.0) * 100.0
            if pct >= 95.0:
                comfortable_lv = (lv, pct)
                break

    stat_cards: list[str] = []
    if comfortable_lv is not None:
        lv_id, pct = comfortable_lv
        stat_cards.append(
            f'<div class="stat-card"><div class="stat-value">{_e(_format_level(lv_id, level_labels))}</div>'
            f'<div class="stat-label">Comfortable at ({pct:.0f}% prepared)</div></div>'
        )
    elif level_reports:
        top_lv, top_rep = level_reports[-1]
        top_pct = (top_rep.prepared_coverage or 0.0) * 100.0
        stat_cards.append(
            f'<div class="stat-card"><div class="stat-value">&gt;{_e(_format_level(top_lv, level_labels))}</div>'
            f'<div class="stat-label">{top_pct:.0f}% prepared at {_e(_format_level(top_lv, level_labels))}</div></div>'
        )
    elif report.prepared_coverage is not None:
        stat_cards.append(
            f'<div class="stat-card"><div class="stat-value">{report.prepared_coverage * 100:.1f}%</div>'
            f'<div class="stat-label">Prepared ({report.prepared_token_count}/{report.content_token_count})</div></div>'
        )

    if difficulty_profile is not None and getattr(difficulty_profile, "overall_band", None):
        band = str(difficulty_profile.overall_band)
        probs = getattr(difficulty_profile, "band_probabilities", None) or {}
        top_prob = probs.get(band)
        prob_str = f" · {top_prob * 100:.0f}% conf" if isinstance(top_prob, (int, float)) else ""
        stat_cards.append(
            f'<div class="stat-card"><div class="stat-value">{_e(band)}</div>'
            f'<div class="stat-label">Predictor Estimate{prob_str}</div></div>'
        )
        sent_cnt = getattr(difficulty_profile, "sentence_count", 0) or 0
        p90 = getattr(difficulty_profile, "peak_p90_score", None)
        if sent_cnt >= 10 and isinstance(p90, (int, float)):
            stat_cards.append(
                f'<div class="stat-card"><div class="stat-value">{p90:.2f}</div>'
                f'<div class="stat-label">Peak Difficulty (P90 · {sent_cnt} sents)</div></div>'
            )

    stat_cards.append(
        f'<div class="stat-card"><div class="stat-value">{report.lexical_coverage * 100:.1f}%</div>'
        f'<div class="stat-label">Inventory Coverage ({report.matched_token_count}/{report.content_token_count})</div></div>'
    )
    stat_cards.append(
        f'<div class="stat-card"><div class="stat-value">{unique_skill_count}</div>'
        f'<div class="stat-label">Grammar Skills ({len(report.matched_skills)} hits)</div></div>'
    )
    if report.matched_chunks:
        stat_cards.append(
            f'<div class="stat-card"><div class="stat-value">{len(report.matched_chunks)}</div>'
            f'<div class="stat-label">Matched Expressions</div></div>'
        )
    stats = f'<div class="stat-grid">{"".join(stat_cards)}</div>'

    readiness_html = ""
    if level_reports:
        ordered_levels = [lv for lv, _ in level_reports]
        level_idx_map = {lv: idx for idx, lv in enumerate(ordered_levels)}

        # 1. Cumulative Vocabulary stacked bar
        prev_prepared = 0
        lex_segments: list[tuple[str, int, str]] = []
        total_toks = max(level_reports[0][1].content_token_count, 1)
        for idx, (lv, rep) in enumerate(level_reports):
            delta = max(0, (rep.prepared_token_count or 0) - prev_prepared)
            prev_prepared = max(prev_prepared, rep.prepared_token_count or 0)
            if delta > 0:
                lex_segments.append((_format_level(lv, level_labels), delta, f"comp-seg-{idx % 6}"))
        outside_cnt = len(report.unmatched_tokens)
        other_cnt = max(0, total_toks - prev_prepared - outside_cnt)
        if other_cnt > 0:
            lex_segments.append(("Function words & other", other_cnt, "comp-seg-other"))
        if outside_cnt > 0:
            lex_segments.append(("Outside inventory", outside_cnt, "comp-seg-out"))

        # 2. Cumulative Skills stacked bar
        skill_segments: list[tuple[str, int, str]] = []
        total_skills = max(sum(report.skills_by_level.values()), 1) if report.skills_by_level else 0
        if report.skills_by_level:
            for lv, cnt in report.skills_by_level.items():
                if cnt <= 0:
                    continue
                idx = level_idx_map.get(lv, len(skill_segments))
                cls = f"comp-seg-{idx % 6}" if lv in level_idx_map else "comp-seg-out"
                skill_segments.append((_format_level(lv, level_labels), cnt, cls))

        def _render_stacked_bar(heading: str, segments: list[tuple[str, int, str]], total: int, *, show_95: bool = False) -> str:
            if not segments:
                return ""
            seg_divs = "".join(
                f'<div class="comp-seg {cls}" style="width:{(cnt / total) * 100:.1f}%" '
                f'title="{_e(label)}: {cnt} ({(cnt / total) * 100:.0f}%)"></div>'
                for label, cnt, cls in segments
            )
            cum = 0
            legend_items = []
            for label, cnt, cls in segments:
                cum += cnt
                pct = (cnt / total) * 100.0
                cum_pct = (cum / total) * 100.0
                cum_note = f" → {cum_pct:.0f}% cum." if cls != "comp-seg-out" and len(segments) > 1 else ""
                legend_items.append(
                    f'<span><span class="comp-dot {cls}"></span>{_e(label)}: <strong>{cnt}</strong> ({pct:.0f}%{cum_note})</span>'
                )
            thresh = '<span class="comp-threshold" title="95% comfortable reading threshold"></span>' if show_95 else ""
            right_note = "<span>95% comfortable</span>" if show_95 else f"<span>{total} total</span>"
            return (
                "<div>"
                f'<div class="comp-bar-title"><span>{_e(heading)}</span>{right_note}</div>'
                f'<div class="comp-bar-track"><div class="comp-bar">{seg_divs}</div>{thresh}</div>'
                f'<div class="comp-legend">{"".join(legend_items)}</div>'
                "</div>"
            )

        bars_inner = _render_stacked_bar("Vocabulary by Level", lex_segments, total_toks, show_95=True)
        if skill_segments:
            bars_inner += _render_stacked_bar("Grammar Skills by Level", skill_segments, total_skills)
        readiness_html = f'<h2>Level Breakdown</h2><div class="readiness-panel">{bars_inner}</div>'

    highlighted_html, interactive_js = _render_analyzed_text_section(
        report,
        analysis,
        level_reports=level_reports,
        level_labels=level_labels,
        default_view=effective_view,
        meta=meta,
    )

    bars = ""
    if not level_reports and (report.lexical_by_level or report.skills_by_level):
        bars = (
            "<h2>Level Breakdown</h2>"
            '<div class="criteria-grid">'
            + (
                f'<div class="criteria-box">{_render_level_bars("Lexical by Level", report.lexical_by_level, level_labels)}</div>'
                if report.lexical_by_level
                else ""
            )
            + (
                f'<div class="criteria-box">{_render_level_bars("Skills by Level", report.skills_by_level, level_labels)}</div>'
                if report.skills_by_level
                else ""
            )
            + "</div>"
        )

    skills_html = _render_grouped_skills(
        report,
        meta=meta,
        level_labels=level_labels,
        library_url=library_url,
    )

    chunks_html = ""
    if report.matched_chunks:
        chips = []
        for c in report.matched_chunks:
            info = _resolve_ref_meta(c.concept_ref, meta)
            lv = c.level or info.get("level") or ""
            sense = info.get("sense") or ""
            anchor = info.get("anchor") or ""
            lv_str = f" · {_format_level(lv, level_labels)}" if lv else ""
            sub = f"{sense}{lv_str}" if sense else (_format_level(lv, level_labels) if lv else info["text"])
            if library_url and anchor:
                href = f"{library_url.rstrip('/')}/#{anchor}"
                chips.append(
                    f'<a class="lex-chip" href="{_e(href)}" title="{_e(c.concept_ref)}">'
                    f'<span class="lex-chip-word" lang="{_e(report.language)}">{_e(c.text)}</span>'
                    f'<span class="lex-chip-sense">{_e(sub)}</span></a>'
                )
            else:
                chips.append(
                    f'<span class="lex-chip" title="{_e(c.concept_ref)}">'
                    f'<span class="lex-chip-word" lang="{_e(report.language)}">{_e(c.text)}</span>'
                    f'<span class="lex-chip-sense">{_e(sub)}</span></span>'
                )
        chunks_html = f'<h2>Matched Chunks &amp; Expressions ({len(report.matched_chunks)})</h2><div class="chip-list">{"".join(chips)}</div>'

    lexical_html = _render_lexical_concepts(
        report,
        meta=meta,
        level_labels=level_labels,
        library_url=library_url,
    )

    gaps_parts: list[str] = []
    if report.unmatched_tokens:
        chips = "".join(
            f'<span class="chip"><strong>{_e(t.text)}</strong>'
            f'<span class="chip-sense">{_e(t.lemma or "")} {_e(t.pos or "")}</span></span>'
            for t in report.unmatched_tokens
        )
        gaps_parts.append(f'<h3>Outside Inventory ({len(report.unmatched_tokens)})</h3><div class="chip-list">{chips}</div>')
    if report.later_level_tokens and not level_reports:
        chips = "".join(
            f'<span class="chip"><strong>{_e(t.text)}</strong>'
            f'<span class="chip-sense">{_e(t.lemma or "")} {_e(t.pos or "")}</span></span>'
            for t in report.later_level_tokens
        )
        gaps_parts.append(f'<h3>Later-Level Tokens ({len(report.later_level_tokens)})</h3><div class="chip-list">{chips}</div>')
    if report.unexplained_core_edges:
        lis = "".join(f"<li><code>{_e(edge.code)}</code>: {_e(edge.message)}</li>" for edge in report.unexplained_core_edges)
        gaps_parts.append(f'<h3>Unexplained Core UD Edges ({len(report.unexplained_core_edges)})</h3><ul>{lis}</ul>')
    gaps_html = f'<h2>Gaps &amp; Diagnostics</h2>{"".join(gaps_parts)}' if gaps_parts else ""

    body = (
        f"<h1>{_e(title)}</h1>{subtitle_html}{stats}{readiness_html}"
        f"{highlighted_html}{bars}{skills_html}{chunks_html}{lexical_html}{gaps_html}"
    )
    return _wrap_report_html(
        title=title,
        badge=lvl_badge,
        body_html=body,
        extra_script=interactive_js,
        hub_url=hub_url,
        hub_label=hub_label,
    )


def render_corpus_report_html(
    report: PassageCorpusReport,
    *,
    title: str = "OpenL2 Passage Corpus Report",
    subtitle: str | None = None,
    hub_url: str | None = None,
    hub_label: str = "Back",
) -> str:
    """Render a self-contained HTML report for ``openl2 analyze-passages``."""
    lvl_label = report.level.upper() if report.level else "ALL LEVELS"
    subtitle_html = f'<p class="report-subtitle">{_e(subtitle)}</p>' if subtitle else ""
    prep_card = (
        f'<div class="stat-card"><div class="stat-value">{report.prepared_coverage * 100:.1f}%</div>'
        f'<div class="stat-label">Prepared ({report.prepared_token_count}/{report.content_token_count})</div></div>'
        if report.prepared_coverage is not None
        else ""
    )
    stats = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{report.passage_count}</div><div class="stat-label">Passages ({report.sentence_count} sents)</div></div>'
        f'<div class="stat-card"><div class="stat-value">{report.lexical_coverage * 100:.1f}%</div>'
        f'<div class="stat-label">Recognized ({report.matched_token_count}/{report.content_token_count})</div></div>'
        f"{prep_card}"
        f'<div class="stat-card"><div class="stat-value">{report.sentence_closure_rate * 100:.1f}%</div><div class="stat-label">0-Edge Closure</div></div>'
        f'<div class="stat-card"><div class="stat-value">{report.total_matched_skills}</div><div class="stat-label">Matched Skills</div></div>'
        "</div>"
    )

    bars = ""
    if report.lexical_by_level or report.skills_by_level:
        bars = (
            "<h2>Level Breakdown</h2>"
            '<div class="criteria-grid">'
            + (f'<div class="criteria-box">{_render_level_bars("Lexical by Level", report.lexical_by_level)}</div>' if report.lexical_by_level else "")
            + (f'<div class="criteria-box">{_render_level_bars("Skills by Level", report.skills_by_level)}</div>' if report.skills_by_level else "")
            + "</div>"
        )

    p_rows = []
    for p in report.passages:
        prep = f"{p.prepared_coverage * 100:.1f}%" if p.prepared_coverage is not None else "—"
        p_rows.append(
            "<tr>"
            f"<td><strong>{_e(p.name)}</strong></td>"
            f"<td>{p.sentence_count}</td>"
            f"<td>{p.lexical_coverage * 100:.1f}%</td>"
            f"<td>{prep}</td>"
            f"<td>{p.sentence_closure_rate * 100:.1f}%</td>"
            f"<td>{p.matched_skill_count}</td>"
            f"<td>{p.unexplained_core_edge_count}</td>"
            "</tr>"
        )
    passages_html = (
        f'<h2>Per-Passage Summary ({len(report.passages)})</h2>'
        '<table class="task-table"><thead><tr>'
        "<th>Passage</th><th>Sents</th><th>Recognized</th><th>Prepared</th><th>0-Edge</th><th>Skills</th><th>Unexplained Edges</th>"
        f'</tr></thead><tbody>{"".join(p_rows)}</tbody></table>'
    )

    def _lemma_section(heading: str, items: list[Any]) -> str:
        if not items:
            return ""
        chips = "".join(
            f'<span class="chip"><strong>{_e(it.lemma)}</strong>'
            f'<span class="chip-sense">×{it.count}{" · " + _e(it.pos) if it.pos else ""}</span></span>'
            for it in items
        )
        return f'<h3>{_e(heading)}</h3><div class="chip-list">{chips}</div>'

    gaps = (
        _lemma_section("Top Missing Lemmas (Outside Inventory)", report.top_missing_lemmas)
        + _lemma_section(f"Top Later-Level Lemmas (After {lvl_label})", report.top_later_level_lemmas)
    )
    if report.top_unexplained_edges:
        lis = "".join(
            f"<li><strong>{it.count}×</strong> <code>{_e(it.pattern)}</code>"
            + (f' — {", ".join(_e(ex) for ex in it.examples)}' if it.examples else "")
            + "</li>"
            for it in report.top_unexplained_edges
        )
        gaps += f'<h3>Top Unexplained Core UD Edge Patterns</h3><ul>{lis}</ul>'
    gaps_html = f"<h2>Top Gaps</h2>{gaps}" if gaps else ""

    body = f"<h1>{_e(title)}</h1>{subtitle_html}{stats}{bars}{passages_html}{gaps_html}"
    return _wrap_report_html(title=title, badge=lvl_label, body_html=body, hub_url=hub_url, hub_label=hub_label)
