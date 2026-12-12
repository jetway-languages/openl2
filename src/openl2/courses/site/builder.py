"""Static multi-page HTML generator for standalone OpenL2 course and library sites."""

from __future__ import annotations

import json
import re
import shutil
from html import escape
from pathlib import Path
from typing import Any

from .data import extract_course_data, extract_library_data

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _e(value: Any) -> str:
    return escape(str(value or ""), quote=True)


def _strip_concept_markup(value: str) -> str:
    """Recursively unwrap `[surface](concept:...)` annotations to plain surface text."""
    text = str(value or "")
    for _ in range(6):
        updated = re.sub(r"\[([^\[\]]+)\]\(concept:[^)]+\)", r"\1", text)
        if updated == text:
            break
        text = updated
    return text


def _e_inline(value: Any) -> str:
    """Escape HTML and render simple markdown backticks as <code>."""
    escaped = _e(_strip_concept_markup(str(value or "")))
    return _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)


_FRAMEWORK_ACRONYMS = frozenset({"cefr", "hsk", "jlpt", "actfl", "topik", "dele", "delf", "dalf", "tcf", "goethe"})


def _format_framework_badge(framework_id: str) -> str:
    raw = str(framework_id or "").strip()
    if not raw:
        return ""
    lower = raw.lower()
    if lower in _FRAMEWORK_ACRONYMS or ("-" not in raw and "_" not in raw and len(raw) <= 5):
        return raw.upper()
    if raw == lower and ("-" in raw or "_" in raw):
        return re.sub(r"[-_]+", " ", raw).title()
    if raw == lower:
        return raw.title()
    return raw


def _sentence_case_outcome(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    if cleaned[0].islower() and (len(cleaned) == 1 or not cleaned[1].isupper()):
        return cleaned[0].upper() + cleaned[1:]
    return cleaned


def _truncate_words(text: str, limit: int = 64) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[:limit]
    if limit < len(cleaned) and not cleaned[limit].isspace() and " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    clipped = clipped.rstrip(" ,;:-–—/(")
    return f"{clipped}…"


def _render_concept_chip(concept: dict[str, Any], *, library_url: str = "") -> str:
    text = str(concept.get("text") or "")
    kind = str(concept.get("kind") or "lexical")
    sense = str(concept.get("sense") or "")
    skill = str(concept.get("skill") or concept.get("skill_name") or "")
    anchor = str(concept.get("anchor") or "")
    lib_href = f"{library_url}#{anchor}" if library_url and anchor else ""
    tooltip_parts = [text]
    if skill:
        tooltip_parts.append(f"Skill: {skill}")
    if sense:
        tooltip_parts.append(sense)
    tooltip = " · ".join(p for p in tooltip_parts if p)
    return (
        f'<span class="xray-span" tabindex="0" role="button" '
        f'data-kind="{_e(kind)}" '
        f'data-concept="{_e(text)}" '
        f'data-sense="{_e(sense)}" '
        f'data-skill="{_e(skill)}" '
        f'data-lib-url="{_e(lib_href)}" '
        f'title="{_e(tooltip)}">{_e(text)}</span>'
    )


def _render_exercise_list(
    exercises: list[dict[str, Any]],
    *,
    study_lang: str = "",
    instr_lang: str = "",
    library_url: str = "",
) -> str:
    expl_lang_attr = f' lang="{_e(instr_lang)}"' if instr_lang else ""
    study_lang_attr = f' lang="{_e(study_lang)}"' if study_lang else ""
    ex_items = []
    for ex in exercises:
        etype = (ex.get("type") or "utterance").replace("_", " ").title()
        sent_html = (
            _render_xray_sentence({"segments": ex["segments"]}, lang=study_lang, library_url=library_url)
            if ex.get("segments")
            else (f'<div class="xray-sentence"{study_lang_attr}>{_e(ex["text"])}</div>' if ex.get("text") else "")
        )
        expl_html = (
            f'<p class="exercise-expl"{expl_lang_attr}>{_e_inline(ex["explanation"])}</p>'
            if ex.get("explanation")
            else ""
        )
        ex_items.append(
            '<div class="exercise-item">'
            f'<div class="exercise-kind">{_e(etype)}</div>'
            f"{sent_html}{expl_html}"
            "</div>"
        )
    return f'<div class="exercise-list">{"".join(ex_items)}</div>'


def _render_vocab_pack_badges(vp: dict[str, Any]) -> str:
    category = str(vp.get("category") or "topical").lower()
    if category == "exam":
        cat_badge = '<span class="badge badge-exam">Exam</span>'
    else:
        cat_badge = '<span class="badge badge-muted">Topical</span>'
    prio_badge = (
        '<span class="badge badge-recommended">Recommended</span>'
        if str(vp.get("priority") or "").lower() == "high"
        else ""
    )
    return f"{cat_badge}{prio_badge}"


def _join_rel(prefix: str, target: str) -> str:
    if not target or target == "./":
        return prefix or "./"
    return f"{prefix}{target}"


def _level_rel_path(course: dict[str, Any], track: dict[str, Any], level: dict[str, Any]) -> str:
    if course["track_axis"] == "explicit":
        return f"{track['id']}/{level['id']}/"
    if course["level_axis"] == "explicit":
        return f"{level['id']}/"
    return ""


def _track_rel_path(course: dict[str, Any], track: dict[str, Any]) -> str:
    if course["track_axis"] == "explicit":
        return f"{track['id']}/"
    return ""


def _level_title(course: dict[str, Any], track: dict[str, Any], level: dict[str, Any]) -> str:
    if course["course_id"] == "cefr":
        return f"CEFR {level['label']} — {track['language_name']}"
    if course["framework_id"] == "cefr":
        return f"{course['name']} — {level['label']}"
    if course["course_id"] == "hsk":
        return f"{level['label']} — {track['language_name']}"
    if course["level_axis"] == "explicit":
        return f"{course['name']} — {level['label']}"
    return course["name"]


def _render_shell(
    *,
    title: str,
    description: str,
    brand_title: str,
    brand_badge: str,
    depth: int,
    sidebar_html: str,
    main_html: str,
    hub_url: str = "",
    hub_label: str = "OpenL2 Docs",
    github_url: str = "",
    data_json_rel: str = "data.json",
    sibling_links: list[dict[str, Any]] | None = None,
) -> str:
    prefix = "../" * depth
    switcher_html = ""
    if sibling_links and len(sibling_links) > 1:
        opts = "".join(
            f'<option value="{_e(item["url"])}"{" selected" if item.get("active") else ""}>{_e(item["label"])}</option>'
            for item in sibling_links
        )
        switcher_html = (
            '<select aria-label="Switch language" onchange="if(this.value)location.href=this.value" '
            'style="font:inherit;font-size:0.82rem;padding:0.2rem 0.45rem;border-radius:0.35rem;'
            'border:1px solid var(--border);background:var(--bg-subtle);color:var(--text);cursor:pointer;">'
            f"{opts}</select>"
        )
    hub_link = (
        f'<a href="{_e(hub_url)}">← {_e(hub_label)}</a>'
        if hub_url
        else ""
    )
    gh_link = (
        f'<a href="{_e(github_url)}" target="_blank" rel="noopener noreferrer">GitHub ↗</a>'
        if github_url
        else ""
    )
    json_link = f'<a href="{_e(prefix + data_json_rel)}">JSON</a>'

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_e(title)}</title>
  <meta name="description" content="{_e(description)}" />
  <link rel="stylesheet" href="{_e(prefix)}assets/site.css" />
</head>
<body>
  <header class="site-header">
    <a class="site-brand" href="{_e(prefix or './')}">
      <span>{_e(brand_title)}</span>
      <span class="site-brand-badge">{_e(brand_badge)}</span>
    </a>
    <div class="site-header-actions">
      {switcher_html}
      {hub_link}
      {json_link}
      {gh_link}
      <button type="button" class="theme-toggle" data-theme-toggle>Dark mode</button>
    </div>
  </header>
  <div class="site-shell">
    <aside class="site-sidebar" aria-label="Site navigation">
      <details class="sidebar-drawer" open>
        <summary class="sidebar-drawer-toggle">Navigation</summary>
        <div class="sidebar-drawer-body">{sidebar_html}</div>
      </details>
    </aside>
    <main class="site-main" data-pagefind-body>
      {main_html}
    </main>
  </div>
  <div class="xray-popover hidden" id="xray-popover" role="dialog" aria-label="Concept details"></div>
  <script src="{_e(prefix)}assets/site.js"></script>
</body>
</html>
"""


def _render_course_sidebar(course: dict[str, Any], depth: int, active_rel: str) -> str:
    prefix = "../" * depth
    parts: list[str] = []

    overview_cls = "sidebar-link active" if active_rel == "" else "sidebar-link"
    parts.append(
        '<div class="sidebar-group">'
        '<div class="sidebar-group-title">Course</div>'
        f'<a class="{overview_cls}" href="{_e(prefix or "./")}"><span>Overview</span>'
        f'<span class="sidebar-link-meta">{course["total_tasks"]}t</span></a>'
        "</div>"
    )

    if course["track_axis"] == "explicit":
        for track in course["tracks"]:
            tr_rel = _track_rel_path(course, track)
            tr_cls = "sidebar-link active" if active_rel == tr_rel else "sidebar-link"
            items = [
                f'<a class="{tr_cls}" href="{_e(_join_rel(prefix, tr_rel))}">'
                f'<span>{_e(track["language_name"])}</span>'
                f'<span class="sidebar-link-meta">{track["total_tasks"]}t</span></a>'
            ]
            for lv in track["levels"]:
                lv_rel = _level_rel_path(course, track, lv)
                lv_cls = "sidebar-link active" if active_rel == lv_rel else "sidebar-link"
                meta = f'{lv["stats"]["tasks"]}t' if lv["stats"]["tasks"] > 0 else "planned"
                items.append(
                    f'<a class="{lv_cls}" style="padding-left:1.2rem;" href="{_e(_join_rel(prefix, lv_rel))}">'
                    f'<span>{_e(lv["label"])}</span>'
                    f'<span class="sidebar-link-meta">{meta}</span></a>'
                )
            parts.append(
                f'<div class="sidebar-group">'
                f'<div class="sidebar-group-title">{_e(track["language_name"])}</div>'
                + "".join(items)
                + "</div>"
            )
    elif course["level_axis"] == "explicit":
        track = course["tracks"][0]
        items = []
        for lv in track["levels"]:
            lv_rel = _level_rel_path(course, track, lv)
            lv_cls = "sidebar-link active" if active_rel == lv_rel else "sidebar-link"
            meta = f'{lv["stats"]["tasks"]}t' if lv["stats"]["tasks"] > 0 else "planned"
            items.append(
                f'<a class="{lv_cls}" href="{_e(_join_rel(prefix, lv_rel))}">'
                f'<span>{_e(lv["label"])}</span>'
                f'<span class="sidebar-link-meta">{meta}</span></a>'
            )
        parts.append(
            '<div class="sidebar-group">'
            '<div class="sidebar-group-title">Levels</div>'
            + "".join(items)
            + "</div>"
        )

    return "\n".join(parts)


def _render_xray_segments(segments: list[dict[str, Any]], *, library_url: str = "") -> str:
    spans: list[str] = []
    for seg in segments:
        if seg["type"] == "text":
            spans.append(_e(seg["surface"]))
        else:
            tooltip_parts = [seg["concept"]]
            if seg.get("skill_name"):
                tooltip_parts.append(f"Skill: {seg['skill_name']}")
            if seg.get("sense"):
                tooltip_parts.append(seg["sense"])
            tooltip = " · ".join(tooltip_parts)
            inner = (
                _render_xray_segments(seg["children"], library_url=library_url)
                if seg.get("children")
                else _e(seg.get("surface") or "")
            )
            lib_href = (
                f"{library_url}#{seg['anchor']}"
                if library_url and seg.get("anchor")
                else ""
            )
            spans.append(
                f'<span class="xray-span" tabindex="0" role="button" '
                f'data-kind="{_e(seg.get("kind") or "lexical")}" '
                f'data-concept="{_e(seg["concept"])}" '
                f'data-sense="{_e(seg.get("sense") or "")}" '
                f'data-skill="{_e(seg.get("skill_name") or "")}" '
                f'data-lib-url="{_e(lib_href)}" '
                f'title="{_e(tooltip)}">{inner}</span>'
            )
    return "".join(spans)


def _render_xray_sentence(
    example: dict[str, Any],
    *,
    lang: str = "",
    library_url: str = "",
) -> str:
    lang_attr = f' lang="{_e(lang)}"' if lang else ""
    return f'<div class="xray-sentence"{lang_attr}>{_render_xray_segments(example.get("segments") or [], library_url=library_url)}</div>'


def _render_level_main(
    course: dict[str, Any],
    track: dict[str, Any],
    level: dict[str, Any],
    depth: int,
    *,
    library_base_url: str = "",
) -> str:
    prefix = "../" * depth
    title = _level_title(course, track, level)

    # Breadcrumbs
    crumbs = [f'<a href="{_e(prefix or "./")}">{_e(course["name"])}</a>']
    if course["track_axis"] == "explicit":
        crumbs.append(f'<a href="{_e(_join_rel(prefix, _track_rel_path(course, track)))}">{_e(track["language_name"])}</a>')
    if course["level_axis"] == "explicit":
        crumbs.append(f'<span>{_e(level["label"])}</span>')
    breadcrumbs_html = f'<nav class="breadcrumbs" aria-label="Breadcrumb">{" <span>/</span> ".join(crumbs)}</nav>'

    # Meta bar
    lib_url = (
        f"{library_base_url.rstrip('/')}/{track['library_code']}/"
        if track.get("library_code") and library_base_url
        else ""
    )
    lib_html = ""
    if track.get("library_code"):
        if lib_url:
            lib_html = f'<span><strong>Library:</strong> <a href="{_e(lib_url)}">{_e(track["library_code"])}</a></span>'
        else:
            lib_html = f'<span><strong>Library:</strong> <code>{_e(track["library_code"])}</code></span>'
    gh_html = (
        f'<a href="{_e(level["github_url"])}" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>'
        if level.get("github_url")
        else ""
    )
    meta_bar = (
        '<div class="meta-bar">'
        f'<span><strong>Language:</strong> {_e(track["language_name"])} (<code>{_e(track["language"])}</code>)</span>'
        f'<span><strong>Explanations:</strong> {_e(track["instruction_language_name"])}</span>'
        f"{lib_html}"
        '<span><strong>License:</strong> CC BY-SA 4.0</span>'
        f"{gh_html}"
        "</div>"
    )

    # Top section jump bar
    jump_links = []
    ec = level["exit_criteria"]
    if ec["summary"] or ec["outcomes"] or ec["conditions"] or ec["boundaries"]:
        jump_links.append('<a class="jump-link" href="#exit-criteria">Exit Criteria</a>')
    if level["tasks"]:
        jump_links.append(f'<a class="jump-link" href="#syllabus">Syllabus ({len(level["tasks"])} tasks)</a>')
    if level.get("vocab_packs"):
        jump_links.append(f'<a class="jump-link" href="#vocab-packs">Vocab Packs ({len(level["vocab_packs"])})</a>')
    if level["skills_introduced"]:
        jump_links.append(f'<a class="jump-link" href="#grammar-skills">Grammar ({len(level["skills_introduced"])})</a>')
    if level["expressions_introduced"] or level["vocab_introduced"]:
        jump_links.append('<a class="jump-link" href="#vocabulary">Vocabulary</a>')
    jump_bar = (
        f'<nav class="section-jump-bar" aria-label="On this page">{"".join(jump_links)}</nav>'
        if jump_links
        else ""
    )

    # Level switcher pills
    switcher_html = ""
    if len(track["levels"]) > 1:
        pills = []
        for lv in track["levels"]:
            cls = "pill"
            if lv["id"] == level["id"]:
                cls += " active"
            if lv["status"] == "planned":
                cls += " planned"
            suffix = f" ({lv['stats']['tasks']})" if lv["stats"]["tasks"] > 0 else " (planned)"
            pills.append(
                f'<a class="{cls}" href="{_e(_join_rel(prefix, _level_rel_path(course, track, lv)))}">'
                f'{_e(lv["label"])}{suffix}</a>'
            )
        switcher_html = f'<div class="pill-row" role="navigation" aria-label="Levels">{"".join(pills)}</div>'

    # Stats
    st = level["stats"]
    vocab_packs_stat = (
        f'<div class="stat-card"><div class="stat-value">{len(level["vocab_packs"])}</div><div class="stat-label">Vocab Packs</div></div>'
        if level.get("vocab_packs")
        else ""
    )
    stats_html = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{st["tasks"]}</div><div class="stat-label">Authored Tasks</div></div>'
        f'<div class="stat-card"><div class="stat-value">{st["lessons"]}</div><div class="stat-label">Lessons</div></div>'
        f"{vocab_packs_stat}"
        f'<div class="stat-card"><div class="stat-value">{st["outcomes"]}</div><div class="stat-label">Exit Outcomes</div></div>'
        f'<div class="stat-card"><div class="stat-value">{st["skill_groups"]}</div><div class="stat-label">Grammar Skills</div></div>'
        f'<div class="stat-card"><div class="stat-value">{st["vocab"] + st["expressions"]}</div><div class="stat-label">Vocab &amp; Expressions</div></div>'
        "</div>"
    )

    planned_banner = ""
    if level["status"] == "planned":
        planned_banner = (
            '<div class="criteria-box" style="margin-bottom:1.5rem;">'
            "<h4>In Progress</h4>"
            "<p style='margin:0;'>Exit criteria and scope are defined for this level; authored tasks are still in progress.</p>"
            "</div>"
        )

    # Exit criteria
    ec = level["exit_criteria"]
    exit_html = ""
    if ec["summary"] or ec["outcomes"] or ec["conditions"] or ec["boundaries"]:
        parts = ['<h2 id="exit-criteria">Exit Criteria &amp; Scope</h2>']
        if ec["summary"]:
            parts.append(f'<p class="lead">{_e(ec["summary"])}</p>')
        if ec["conditions"] or ec["boundaries"]:
            boxes = []
            if ec["conditions"]:
                lis = "".join(f"<li>{_e(c)}</li>" for c in ec["conditions"])
                boxes.append(f'<div class="criteria-box"><h4>Supported Conditions</h4><ul>{lis}</ul></div>')
            if ec["boundaries"]:
                lis = "".join(f"<li>{_e(b)}</li>" for b in ec["boundaries"])
                boxes.append(f'<div class="criteria-box"><h4>Explicit Boundaries (Not Included)</h4><ul>{lis}</ul></div>')
            parts.append(f'<div class="criteria-grid">{"".join(boxes)}</div>')
        if ec["outcomes"]:
            parts.append(
                f'<h3 id="outcomes">Communicative Outcomes ({len(ec["outcomes"])})</h3>'
                '<p class="filter-status" style="margin-top:0;">Click any outcome to filter the syllabus below to matching tasks.</p>'
            )
            btns = []
            for o in ec["outcomes"]:
                label = o["id"].replace("-", " ")
                btns.append(
                    f'<li><button type="button" class="outcome-btn" data-outcome-filter="{_e(o["id"])}">'
                    f'<span class="outcome-tag">{_e(label)}</span>'
                    f'<span>{_e(o["statement"])}</span></button></li>'
                )
            parts.append(f'<ul class="outcome-list">{"".join(btns)}</ul>')
        exit_html = "".join(parts)

    # Grammar skills
    skills_html = ""
    if level["skills_introduced"]:
        by_type: dict[str, list[dict[str, Any]]] = {}
        for sg in level["skills_introduced"]:
            by_type.setdefault(sg["skill_type_label"], []).append(sg)
        sec_parts = [f'<h2 id="grammar-skills">Grammar &amp; Skills Introduced ({st["skill_groups"]})</h2>']
        for type_label, groups in by_type.items():
            sec_parts.append(f"<h3>{_e(type_label)} ({len(groups)})</h3>")
            for sg in groups:
                desc = f'<p class="skill-desc">{_e(sg["description"])}</p>' if sg["description"] else ""
                items = "".join(
                    f'<li><code>{_e(c["text"])}</code>'
                    + (f' — {_e(c["sense"])}' if c["sense"] else "")
                    + "</li>"
                    for c in sg["concepts"]
                )
                count_lbl = f'{len(sg["concepts"])} {"pattern" if len(sg["concepts"]) == 1 else "patterns"}'
                sec_parts.append(
                    '<details class="skill-group">'
                    f'<summary><span class="skill-title">{_e(sg["skill_name"])}</span>'
                    f'<span class="badge badge-muted">{count_lbl}</span></summary>'
                    f'{desc}<ul class="skill-list">{items}</ul></details>'
                )
        skills_html = "".join(sec_parts)

    # Syllabus tasks with X-ray annotated examples
    tasks_html = ""
    if level["tasks"]:
        rows = []
        for t in level["tasks"]:
            all_concepts_text = " ".join(c["text"] for c in (t.get("concepts") or []))
            hay = f'{t["id"]} {t["outcome"]} {all_concepts_text}'.lower()
            outcomes_attr = ",".join(t["level_outcome_refs"])
            tags = "".join(f'<span class="concept-tag">{_e(c)}</span>' for c in t["new_concepts"])
            tags_block = f'<div class="concept-tags">{tags}</div>' if tags else ""

            examples_block = ""
            if t.get("examples"):
                ex_html = "".join(
                    _render_xray_sentence(ex, lang=track["language"], library_url=lib_url)
                    for ex in t["examples"]
                )
                examples_block = (
                    '<details class="task-examples">'
                    f'<summary>Annotated example{"s" if len(t["examples"]) > 1 else ""} (tap or click spans)</summary>'
                    f"{ex_html}</details>"
                )

            lesson_pills = "".join(
                f'<span class="lesson-type-pill">{_e(lt)}</span>'
                for lt in t.get("lesson_types") or []
            )
            rows.append(
                f'<tr data-search="{_e(hay)}" data-outcomes="{_e(outcomes_attr)}">'
                f'<td>{t["index"]}</td>'
                f'<td><div><a class="task-row-link" href="tasks/{_e(t["slug"])}/"><strong>{_e(t["outcome"] or t["id"])}</strong></a></div>'
                f'{tags_block}{examples_block}</td>'
                f'<td><div>{t["lesson_count"]}</div>'
                f'<div class="lesson-type-row">{lesson_pills}</div></td>'
                f'<td><span class="badge badge-muted">{_e(t["register"])}</span></td>'
                "</tr>"
            )
        tasks_html = (
            f'<h2 id="syllabus">Communicative Syllabus ({len(level["tasks"])} Tasks)</h2>'
            '<div class="search-row">'
            '<input type="search" class="search-input" placeholder="Filter tasks by outcome or concept..." data-task-filter />'
            f'<span class="filter-status" data-task-count>Showing {len(level["tasks"])} of {len(level["tasks"])} tasks</span>'
            '<button type="button" class="filter-btn hidden" data-clear-outcome>Clear outcome filter</button>'
            "</div>"
            '<div style="overflow-x:auto;"><table class="task-table">'
            "<thead><tr><th>#</th><th>Communicative Outcome &amp; Introduced Concepts</th><th>Lessons</th><th>Register</th></tr></thead>"
            f'<tbody data-task-list>{"".join(rows)}</tbody>'
            "</table></div>"
        )

    # Optional Vocabulary Packs
    vocab_packs_html = ""
    if level.get("vocab_packs"):
        vp_cards = []
        for vp in level["vocab_packs"]:
            badges_html = _render_vocab_pack_badges(vp)
            topic_html = f'<p class="vocab-pack-topic">{_e(vp["topic"])}</p>' if vp.get("topic") else ""
            intro_html = f'<p class="lesson-intro">{_e(vp["intro"])}</p>' if vp.get("intro") else ""
            anchor_html = ""
            if vp.get("after_task_slug"):
                anchor_outcome = _sentence_case_outcome(vp.get("after_task_outcome") or vp.get("after_task") or "")
                anchor_label = (
                    f'Task {vp["after_task_index"]}: {anchor_outcome}'
                    if vp.get("after_task_index") is not None
                    else anchor_outcome
                )
                anchor_html = (
                    '<div class="vocab-pack-anchor">'
                    f'After <a href="tasks/{_e(vp["after_task_slug"])}/">{_e(anchor_label)}</a>'
                    "</div>"
                )
            chips_html = ""
            if vp.get("concepts"):
                chips = "".join(
                    _render_concept_chip(c, library_url=lib_url)
                    for c in vp["concepts"]
                    if isinstance(c, dict)
                )
                if chips:
                    chips_html = f'<div class="chip-list vocab-pack-concepts">{chips}</div>'
            exercises_html = ""
            if vp.get("exercises"):
                ex_list_html = _render_exercise_list(
                    vp["exercises"],
                    study_lang=track["language"],
                    instr_lang=track["instruction_language"],
                    library_url=lib_url,
                )
                exercises_html = (
                    '<details class="vocab-pack-exercises">'
                    f'<summary>Exercises ({len(vp["exercises"])})</summary>'
                    f"{ex_list_html}</details>"
                )
            vp_cards.append(
                f'<article class="vocab-pack-card" id="pack-{_e(vp["pack"])}">'
                '<div class="vocab-pack-header">'
                f'<h3 class="vocab-pack-title">{_e(vp["title"])}</h3>'
                f'<div class="vocab-pack-badges">{badges_html}</div>'
                "</div>"
                f"{topic_html}{intro_html}{anchor_html}{chips_html}{exercises_html}"
                "</article>"
            )
        vocab_packs_html = (
            f'<h2 id="vocab-packs">Optional Vocabulary Packs ({len(level["vocab_packs"])})</h2>'
            '<p class="filter-status" style="margin-top:0;">Optional off-spine vocabulary breadth anchored to tasks in this level. Tap or click any concept chip or annotated span for details.</p>'
            f'<div class="vocab-pack-grid">{"".join(vp_cards)}</div>'
        )

    # Vocabulary & Expressions
    vocab_html = ""
    if level["expressions_introduced"] or level["vocab_introduced"]:
        total_v = len(level["expressions_introduced"]) + len(level["vocab_introduced"])
        vparts = [
            '<h2 id="vocabulary">Vocabulary &amp; Expressions Introduced</h2>',
            '<div class="search-row">'
            '<input type="search" class="search-input" placeholder="Filter vocabulary and expressions..." data-vocab-filter />'
            f'<span class="filter-status" data-vocab-count>Showing {total_v} items</span>'
            "</div>",
        ]
        if level["expressions_introduced"]:
            items = "".join(
                f'<div class="expr-item" data-vocab-item data-search="{_e((e["text"] + " " + e["sense"]).lower())}">'
                f'<strong>{_e(e["text"])}</strong>'
                + (f'<span class="expr-sense">{_e(e["sense"])}</span>' if e["sense"] else "")
                + "</div>"
                for e in level["expressions_introduced"]
            )
            vparts.append(
                f'<div data-vocab-section><h3>Communicative Expressions ({len(level["expressions_introduced"])})</h3>'
                f'<div class="expr-grid">{items}</div></div>'
            )
        if level["vocab_introduced"]:
            chips = "".join(
                f'<span class="chip" data-vocab-item data-search="{_e((v["text"] + " " + v["sense"]).lower())}">'
                f'<span>{_e(v["text"])}</span>'
                + (f'<span class="chip-sense">{_e(v["sense"])}</span>' if v["sense"] else "")
                + "</span>"
                for v in level["vocab_introduced"]
            )
            vparts.append(
                f'<div data-vocab-section><h3>Vocabulary ({len(level["vocab_introduced"])})</h3>'
                f'<div class="chip-list">{chips}</div></div>'
            )
        vocab_html = "".join(vparts)

    # Prev / Next footer
    footer_html = ""
    if len(track["levels"]) > 1:
        idx = next((i for i, lv in enumerate(track["levels"]) if lv["id"] == level["id"]), 0)
        prev_html = ""
        if idx > 0:
            plv = track["levels"][idx - 1]
            prev_html = (
                f'<a class="footer-nav-link" href="{_e(_join_rel(prefix, _level_rel_path(course, track, plv)))}">'
                f'<span class="footer-nav-dir">← Previous</span><strong>{_e(plv["label"])}</strong></a>'
            )
        else:
            back_rel = _track_rel_path(course, track)
            back_lbl = track["language_name"] if course["track_axis"] == "explicit" else course["name"]
            prev_html = (
                f'<a class="footer-nav-link" href="{_e(_join_rel(prefix, back_rel))}">'
                f'<span class="footer-nav-dir">← Back</span><strong>{_e(back_lbl)}</strong></a>'
            )
        next_html = ""
        if idx + 1 < len(track["levels"]):
            nlv = track["levels"][idx + 1]
            next_html = (
                f'<a class="footer-nav-link" style="text-align:right;" href="{_e(_join_rel(prefix, _level_rel_path(course, track, nlv)))}">'
                f'<span class="footer-nav-dir">Next →</span><strong>{_e(nlv["label"])}</strong></a>'
            )
        footer_html = f'<footer class="page-footer">{prev_html}{next_html}</footer>'

    return (
        f"{breadcrumbs_html}"
        f"<h1>{_e(title)}</h1>"
        f"{meta_bar}{switcher_html}{jump_bar}{stats_html}{planned_banner}"
        f"{exit_html}{skills_html}{tasks_html}{vocab_packs_html}{vocab_html}{footer_html}"
    )


def _render_lesson_card(
    lesson: dict[str, Any],
    *,
    study_lang: str = "",
    instr_lang: str = "",
    library_url: str = "",
) -> str:
    ltype = lesson.get("type") or "core"
    ltype_label = ltype.replace("_", " ").title()
    heading = lesson.get("title") or f"Lesson {lesson['index']}"
    modalities = lesson.get("modalities") or []
    mod_html = "".join(
        f'<span class="badge badge-muted">{_e(m.replace("_", " / "))}</span>'
        for m in modalities
    )
    est_html = (
        f'<span class="badge badge-muted">~{lesson["estimated_minutes"]} min</span>'
        if lesson.get("estimated_minutes")
        else ""
    )
    expl_lang_attr = f' lang="{_e(instr_lang)}"' if instr_lang else ""
    study_lang_attr = f' lang="{_e(study_lang)}"' if study_lang else ""

    body_parts: list[str] = []
    if lesson.get("intro"):
        body_parts.append(f'<p class="lesson-intro"{expl_lang_attr}>{_e(lesson["intro"])}</p>')

    if lesson.get("concepts"):
        chips = "".join(
            _render_concept_chip(c, library_url=library_url)
            for c in lesson["concepts"]
        )
        body_parts.append(f'<div class="concept-tags" style="margin-bottom:0.75rem;">{chips}</div>')

    # Core exercises
    if lesson.get("exercises"):
        body_parts.append(
            _render_exercise_list(
                lesson["exercises"],
                study_lang=study_lang,
                instr_lang=instr_lang,
                library_url=library_url,
            )
        )

    # Perform scenario
    if lesson.get("scenario"):
        sc = lesson["scenario"]
        if sc.get("setting"):
            body_parts.append(f'<p class="lesson-intro"{expl_lang_attr}><strong>Setting:</strong> {_e(sc["setting"])}</p>')
        if sc.get("turns"):
            turns_html = []
            for turn in sc["turns"]:
                role_lbl = (turn.get("role") or "turn").replace("_", " ").title()
                prompt_html = f'<div class="expr-sense"{expl_lang_attr}>{_e(turn["prompt"])}</div>' if turn.get("prompt") else ""
                sent_html = (
                    _render_xray_sentence({"segments": turn["segments"]}, lang=study_lang, library_url=library_url)
                    if turn.get("segments")
                    else (f'<div class="xray-sentence"{study_lang_attr}>{_e(turn["text"])}</div>' if turn.get("text") else "")
                )
                is_learner = bool(turn.get("is_learner")) or (turn.get("role") or "").casefold() == "learner"
                if is_learner and sent_html:
                    turn_body = f'{prompt_html}<details class="qa-answer"><summary>Expected reply</summary>{sent_html}</details>'
                else:
                    turn_body = f"{prompt_html}{sent_html}"
                turns_html.append(
                    f'<div class="turn-row" data-role="{_e(turn.get("role") or "")}">'
                    f'<span class="turn-role">{_e(role_lbl)}</span>'
                    f'<div class="turn-body">{turn_body}</div>'
                    "</div>"
                )
            body_parts.append(f'<div class="turn-list">{"".join(turns_html)}</div>')

    # Role-play
    if lesson.get("role_play"):
        rp = lesson["role_play"]
        rp_lines = []
        if rp.get("character_name") or rp.get("character_role"):
            who = " — ".join(p for p in (rp.get("character_name"), rp.get("character_role")) if p)
            rp_lines.append(f"<p><strong>Character:</strong> {_e(who)}</p>")
        if rp.get("setting"):
            rp_lines.append(f'<p{expl_lang_attr}><strong>Setting:</strong> {_e(rp["setting"])}</p>')
        if rp.get("opening_question"):
            rp_lines.append(f'<p{study_lang_attr}><strong>Opening:</strong> “{_e(rp["opening_question"])}”</p>')
        if rp.get("goals"):
            goals_html = "".join(f"<li{expl_lang_attr}>{_e(g)}</li>" for g in rp["goals"])
            rp_lines.append(f'<div><strong>Goals:</strong><ul class="rp-goals">{goals_html}</ul></div>')
        if rp_lines:
            body_parts.append(f'<div class="exercise-item">{"".join(rp_lines)}</div>')

    # Listening cues
    if lesson.get("cues"):
        cue_rows = []
        for cue in lesson["cues"]:
            sent_html = (
                _render_xray_sentence({"segments": cue["segments"]}, lang=study_lang, library_url=library_url)
                if cue.get("segments")
                else (f'<div class="xray-sentence"{study_lang_attr}>{_e(cue["text"])}</div>' if cue.get("text") else "")
            )
            cue_rows.append(
                '<div class="turn-row">'
                f'<span class="turn-role">{_e(cue["speaker"])}</span>'
                f'<div class="turn-body">{sent_html}</div>'
                "</div>"
            )
        body_parts.append(f'<div class="turn-list">{"".join(cue_rows)}</div>')

    # Reading passage
    if lesson.get("passage"):
        ps = lesson["passage"]
        sent_html = (
            _render_xray_sentence({"segments": ps["segments"]}, lang=study_lang, library_url=library_url)
            if ps.get("segments")
            else f'<div class="xray-sentence"{study_lang_attr}>{_e(ps["text"])}</div>'
        )
        body_parts.append(f'<div class="exercise-item"><div class="exercise-kind">Passage</div>{sent_html}</div>')

    # Writing prompt
    if lesson.get("prompt"):
        body_parts.append(f'<div class="exercise-item"><div class="exercise-kind">Writing Prompt</div><p{expl_lang_attr} style="margin:0.3rem 0 0;">{_e(lesson["prompt"])}</p></div>')

    # Comprehension questions
    if lesson.get("questions"):
        q_items = []
        for idx_q, q in enumerate(lesson["questions"], start=1):
            ans_body = ""
            if q.get("reference_answer_segments"):
                ans_body = _render_xray_sentence(
                    {"segments": q["reference_answer_segments"]},
                    lang=study_lang,
                    library_url=library_url,
                )
            elif q.get("reference_answer"):
                ans_body = f'<p{expl_lang_attr}>{_e_inline(q["reference_answer"])}</p>'
            ans = (
                f'<details class="qa-answer"><summary>Reference answer</summary>{ans_body}</details>'
                if ans_body
                else ""
            )
            q_items.append(f'<div class="qa-item"{expl_lang_attr}><strong>Q{idx_q}:</strong> {_e_inline(q["question"])}{ans}</div>')
        body_parts.append(f'<div class="qa-list"><div class="exercise-kind">Comprehension Questions</div>{"".join(q_items)}</div>')

    return (
        '<article class="lesson-card">'
        '<div class="lesson-header">'
        f'<div><span class="badge">{_e(ltype_label)}</span> '
        f'<strong class="lesson-title">{_e(heading)}</strong></div>'
        f'<div class="card-meta">{mod_html}{est_html}</div>'
        "</div>"
        f'{"".join(body_parts)}'
        "</article>"
    )


def _render_task_main(
    course: dict[str, Any],
    track: dict[str, Any],
    level: dict[str, Any],
    task: dict[str, Any],
    depth: int,
    *,
    library_base_url: str = "",
) -> str:
    prefix = "../" * depth
    lv_rel = _level_rel_path(course, track, level)
    lv_href = _join_rel(prefix, lv_rel)

    crumbs = [f'<a href="{_e(prefix or "./")}">{_e(course["name"])}</a>']
    if course["track_axis"] == "explicit":
        crumbs.append(f'<a href="{_e(_join_rel(prefix, _track_rel_path(course, track)))}">{_e(track["language_name"])}</a>')
    if course["level_axis"] == "explicit":
        crumbs.append(f'<a href="{_e(lv_href)}">{_e(level["label"])}</a>')
    crumbs.append(f'<span>Task {task["index"]}</span>')
    breadcrumbs_html = f'<nav class="breadcrumbs" aria-label="Breadcrumb">{" <span>/</span> ".join(crumbs)}</nav>'

    lib_url = (
        f"{library_base_url.rstrip('/')}/{track['library_code']}/"
        if track.get("library_code") and library_base_url
        else ""
    )
    lib_html = f'<span><strong>Library:</strong> <a href="{_e(lib_url)}">{_e(track["library_code"])}</a></span>' if lib_url else ""
    gh_html = (
        f'<a href="{_e(task["github_url"])}" target="_blank" rel="noopener noreferrer">View task YAML on GitHub ↗</a>'
        if task.get("github_url")
        else ""
    )
    meta_bar = (
        '<div class="meta-bar">'
        f'<span><strong>Task ID:</strong> <code>{_e(task["id"])}</code></span>'
        f'<span><strong>Register:</strong> <span class="badge badge-muted">{_e(task["register"])}</span></span>'
        f'<span><strong>Lessons:</strong> {task["lesson_count"]}</span>'
        f"{lib_html}{gh_html}"
        "</div>"
    )

    outcomes_html = ""
    if task.get("level_outcome_refs"):
        pills = "".join(
            f'<a class="pill" href="{_e(lv_href)}?outcome={_e(r)}#syllabus">{_e(r.replace("-", " "))}</a>'
            for r in task["level_outcome_refs"]
        )
        outcomes_html = f'<div class="pill-row" style="margin-top:0.4rem;">{pills}</div>'

    concepts_html = ""
    if task.get("concepts"):
        new_c = [c for c in task["concepts"] if c.get("is_new")]
        recycled_c = [c for c in task["concepts"] if not c.get("is_new")]
        cparts = ['<h2>Target Concepts</h2>']
        if new_c:
            chips = "".join(
                _render_concept_chip(c, library_url=lib_url)
                for c in new_c
            )
            cparts.append(f'<h3>Newly Introduced ({len(new_c)})</h3><div class="chip-list">{chips}</div>')
        if recycled_c:
            chips = "".join(
                f'<span class="chip" title="{_e(c.get("sense") or c["text"])}">{_e(c["text"])}</span>'
                for c in recycled_c
            )
            cparts.append(f'<h3>Practiced / Recycled ({len(recycled_c)})</h3><div class="chip-list">{chips}</div>')
        concepts_html = "".join(cparts)

    lessons_html = ""
    if task.get("lessons"):
        cards = "".join(
            _render_lesson_card(
                l,
                study_lang=track["language"],
                instr_lang=track["instruction_language"],
                library_url=lib_url,
            )
            for l in task["lessons"]
        )
        lessons_html = (
            f'<h2>Lessons ({len(task["lessons"])})</h2>'
            '<p class="filter-status" style="margin-top:0;">Tap, click, or focus any highlighted span in target-language sentences to inspect its Concept, Skill, and sense.</p>'
            f"{cards}"
        )

    # Anchored optional vocabulary packs
    anchored_packs = [
        vp for vp in (level.get("vocab_packs") or []) if vp.get("after_task") == task["id"]
    ]
    anchored_packs_html = ""
    if anchored_packs:
        pack_items = []
        for vp in anchored_packs:
            badges_html = _render_vocab_pack_badges(vp)
            topic_html = f'<p class="vocab-pack-topic">{_e(vp["topic"])}</p>' if vp.get("topic") else ""
            chips = "".join(
                _render_concept_chip(c, library_url=lib_url)
                for c in (vp.get("concepts") or [])
                if isinstance(c, dict)
            )
            chips_html = f'<div class="chip-list vocab-pack-concepts">{chips}</div>' if chips else ""
            pack_href = f'{lv_href}#pack-{vp["pack"]}'
            pack_items.append(
                '<div class="vocab-pack-callout-item">'
                '<div class="vocab-pack-header">'
                f'<a class="vocab-pack-callout-title" href="{_e(pack_href)}"><strong>{_e(vp["title"])}</strong></a>'
                f'<div class="vocab-pack-badges">{badges_html}</div>'
                "</div>"
                f"{topic_html}{chips_html}"
                "</div>"
            )
        anchored_packs_html = (
            '<section class="vocab-pack-callout" aria-label="Optional vocabulary packs after this task">'
            f'<h2>Optional Vocabulary Packs After This Task ({len(anchored_packs)})</h2>'
            f'<div class="vocab-pack-callout-list">{"".join(pack_items)}</div>'
            "</section>"
        )

    # Prev / Next task footer
    tasks = level["tasks"]
    idx = task["index"] - 1
    prev_label = _truncate_words(_sentence_case_outcome(tasks[idx - 1]["outcome"] or tasks[idx - 1]["id"])) if idx > 0 else ""
    next_label = _truncate_words(_sentence_case_outcome(tasks[idx + 1]["outcome"] or tasks[idx + 1]["id"])) if idx + 1 < len(tasks) else ""
    prev_html = (
        f'<a class="footer-nav-link" href="../{_e(tasks[idx - 1]["slug"])}/">'
        f'<span class="footer-nav-dir">← Task {tasks[idx - 1]["index"]}</span>'
        f"<strong>{_e(prev_label)}</strong></a>"
        if idx > 0
        else f'<a class="footer-nav-link" href="{_e(lv_href)}"><span class="footer-nav-dir">← Back</span><strong>{_e(level["label"])} Syllabus</strong></a>'
    )
    next_html = (
        f'<a class="footer-nav-link" style="text-align:right;" href="../{_e(tasks[idx + 1]["slug"])}/">'
        f'<span class="footer-nav-dir">Task {tasks[idx + 1]["index"]} →</span>'
        f"<strong>{_e(next_label)}</strong></a>"
        if idx + 1 < len(tasks)
        else ""
    )
    footer_html = f'<footer class="page-footer">{prev_html}{next_html}</footer>'

    heading_text = _sentence_case_outcome(task["outcome"] or task["id"])
    return (
        f"{breadcrumbs_html}"
        f"<h1>{_e(heading_text)}</h1>"
        f"{meta_bar}{outcomes_html}{concepts_html}{lessons_html}{anchored_packs_html}{footer_html}"
    )


def _write_task_pages(
    course: dict[str, Any],
    track: dict[str, Any],
    level: dict[str, Any],
    level_out: Path,
    level_depth: int,
    *,
    library_base_url: str = "",
    hub_url: str = "",
    hub_label: str = "OpenL2 Docs",
) -> None:
    if not level.get("tasks"):
        return
    badge = _format_framework_badge(course["framework_id"])
    lv_rel = _level_rel_path(course, track, level)
    task_depth = level_depth + 2  # .../tasks/<slug>/
    tasks_root = level_out / "tasks"
    for task in level["tasks"]:
        t_out = tasks_root / task["slug"]
        t_out.mkdir(parents=True, exist_ok=True)
        task_title = _sentence_case_outcome(task["outcome"] or task["id"])
        html = _render_shell(
            title=f"{task_title} — {_level_title(course, track, level)}",
            description=task["outcome"] or f"Task {task['index']} in {course['name']}",
            brand_title=course["name"],
            brand_badge=badge,
            depth=task_depth,
            sidebar_html=_render_course_sidebar(course, task_depth, lv_rel),
            main_html=_render_task_main(
                course, track, level, task, task_depth, library_base_url=library_base_url
            ),
            hub_url=hub_url,
            hub_label=hub_label,
            github_url=task.get("github_url") or level["github_url"],
        )
        (t_out / "index.html").write_text(html, encoding="utf-8")


def _render_course_overview(
    course: dict[str, Any],
    *,
    library_base_url: str = "",
) -> str:
    desc = f'<p class="lead">{_e(course["description"])}</p>' if course["description"] else ""
    gh = (
        f'<a href="{_e(course["github_url"])}" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>'
        if course.get("github_url")
        else ""
    )
    meta_bar = (
        '<div class="meta-bar">'
        f'<span><strong>Framework:</strong> <code>{_e(course["framework_id"])}</code></span>'
        '<span><strong>License:</strong> CC BY-SA 4.0</span>'
        '<a href="data.json">Download JSON</a>'
        f"{gh}"
        "</div>"
    )
    stats = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{len(course["tracks"])}</div>'
        f'<div class="stat-label">{"Language" if len(course["tracks"]) == 1 else "Languages"}</div></div>'
        f'<div class="stat-card"><div class="stat-value">{course["total_tasks"]}</div><div class="stat-label">Authored Tasks</div></div>'
        f'<div class="stat-card"><div class="stat-value">{course["total_lessons"]}</div><div class="stat-label">Lessons</div></div>'
        "</div>"
    )

    if course["track_axis"] == "explicit":
        cards = []
        for tr in course["tracks"]:
            tr_rel = _track_rel_path(course, tr)
            lib_part = ""
            if tr.get("library_code") and library_base_url:
                lib_part = f' · <a href="{_e(library_base_url.rstrip("/") + "/" + tr["library_code"] + "/")}">Library</a>'
            pills = "".join(
                f'<a class="pill{" planned" if lv["status"] == "planned" else ""}" '
                f'href="{_e(_level_rel_path(course, tr, lv))}">'
                f'{_e(lv["label"])}{" (" + str(lv["stats"]["tasks"]) + ")" if lv["stats"]["tasks"] > 0 else " (planned)"}</a>'
                for lv in tr["levels"]
            )
            cards.append(
                '<div class="card">'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
                f'<h3><a href="{_e(tr_rel)}">{_e(tr["language_name"])}</a></h3>'
                f'<span class="badge badge-muted">{_e(tr["language"])}</span></div>'
                f'<div class="card-meta"><span>{tr["total_tasks"]} tasks</span> · <span>{tr["total_lessons"]} lessons</span>{lib_part}</div>'
                f'<div class="pill-row" style="margin:0.4rem 0 0;">{pills}</div>'
                "</div>"
            )
        body = f'<h2>Languages &amp; Levels</h2><div class="card-grid">{"".join(cards)}</div>'
    else:
        tr = course["tracks"][0]
        cards = []
        for lv in tr["levels"]:
            lv_rel = _level_rel_path(course, tr, lv)
            badge = (
                f'<span class="badge">{lv["stats"]["tasks"]} tasks</span>'
                if lv["status"] == "active"
                else '<span class="badge badge-muted">Planned</span>'
            )
            summary = f'<p style="margin:0.25rem 0 0;font-size:0.88rem;color:var(--text-muted);">{_e(lv["exit_criteria"]["summary"])}</p>' if lv["exit_criteria"]["summary"] else ""
            cards.append(
                '<div class="card">'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
                f'<h3><a href="{_e(lv_rel)}">{_e(lv["label"])}</a></h3>{badge}</div>'
                f'<div class="card-meta"><span>{lv["stats"]["outcomes"]} outcomes</span> · '
                f'<span>{lv["stats"]["skill_groups"]} skills</span> · '
                f'<span>{lv["stats"]["vocab"] + lv["stats"]["expressions"]} vocab</span></div>'
                f"{summary}</div>"
            )
        body = f'<h2>Levels</h2><div class="card-grid">{"".join(cards)}</div>'

    return f"<h1>{_e(course['name'])}</h1>{desc}{meta_bar}{stats}{body}"


def _render_track_overview(
    course: dict[str, Any],
    track: dict[str, Any],
    *,
    library_base_url: str = "",
) -> str:
    prefix = "../"
    crumbs = (
        '<nav class="breadcrumbs" aria-label="Breadcrumb">'
        f'<a href="{prefix}">{_e(course["name"])}</a> <span>/</span> <span>{_e(track["language_name"])}</span>'
        "</nav>"
    )
    lib_html = ""
    if track.get("library_code"):
        if library_base_url:
            lib_html = f'<span><strong>Shared library:</strong> <a href="{_e(library_base_url.rstrip("/") + "/" + track["library_code"] + "/")}">{_e(track["library_code"])}</a></span>'
        else:
            lib_html = f'<span><strong>Shared library:</strong> <code>{_e(track["library_code"])}</code></span>'
    gh_html = (
        f'<a href="{_e(track["github_url"])}" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>'
        if track.get("github_url")
        else ""
    )
    meta_bar = (
        '<div class="meta-bar">'
        f'<span><strong>Study language:</strong> {_e(track["language_name"])} (<code>{_e(track["language"])}</code>)</span>'
        f"{lib_html}{gh_html}"
        "</div>"
    )
    pills = "".join(
        f'<a class="pill{" active" if tr["id"] == track["id"] else ""}" '
        f'href="{_e(prefix + _track_rel_path(course, tr))}">{_e(tr["language_name"])}</a>'
        for tr in course["tracks"]
    )
    stats = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{len(track["levels"])}</div><div class="stat-label">Levels</div></div>'
        f'<div class="stat-card"><div class="stat-value">{track["total_tasks"]}</div><div class="stat-label">Authored Tasks</div></div>'
        f'<div class="stat-card"><div class="stat-value">{track["total_lessons"]}</div><div class="stat-label">Lessons</div></div>'
        "</div>"
    )
    cards = []
    for lv in track["levels"]:
        lv_href = f"{lv['id']}/"
        badge = (
            f'<span class="badge">{lv["stats"]["tasks"]} tasks</span>'
            if lv["status"] == "active"
            else '<span class="badge badge-muted">Planned</span>'
        )
        summary = f'<p style="margin:0.25rem 0 0;font-size:0.88rem;color:var(--text-muted);">{_e(lv["exit_criteria"]["summary"])}</p>' if lv["exit_criteria"]["summary"] else ""
        cards.append(
            '<div class="card">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
            f'<h3><a href="{_e(lv_href)}">{_e(lv["label"])}</a></h3>{badge}</div>'
            f'<div class="card-meta"><span>{lv["stats"]["outcomes"]} outcomes</span> · '
            f'<span>{lv["stats"]["skill_groups"]} skills</span> · '
            f'<span>{lv["stats"]["vocab"] + lv["stats"]["expressions"]} vocab</span></div>'
            f"{summary}"
            f'<div style="margin-top:auto;padding-top:0.4rem;"><a href="{_e(lv_href)}">Inspect {_e(lv["label"])} reference →</a></div>'
            "</div>"
        )

    return (
        f"{crumbs}"
        f"<h1>{_e(course['name'])} — {_e(track['language_name'])}</h1>"
        f"{meta_bar}"
        f'<div class="pill-row">{pills}</div>'
        f"{stats}"
        f'<h2>Level Progression</h2><div class="card-grid">{"".join(cards)}</div>'
    )


def _copy_assets(out_dir: Path) -> None:
    dest = out_dir / "assets"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("site.css", "site.js"):
        shutil.copy2(ASSETS_DIR / name, dest / name)


def build_course_site(
    course_dir: Path,
    out_dir: Path,
    *,
    library_base_url: str = "",
    hub_url: str = "",
    hub_label: str = "OpenL2 Docs",
    github_url: str = "",
    libraries_root: Path | None = None,
    library_lookup_cache: dict[str, dict[str, dict[str, Any]]] | None = None,
    sibling_links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a standalone multi-page static HTML site for a single OpenL2 course."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _copy_assets(out)

    course = extract_course_data(
        course_dir,
        github_url=github_url,
        libraries_root=libraries_root,
        library_lookup_cache=library_lookup_cache,
    )
    (out / "data.json").write_text(json.dumps(course, ensure_ascii=False, indent=2), encoding="utf-8")

    is_single_level = course["track_axis"] == "implicit" and course["level_axis"] == "implicit"
    badge = _format_framework_badge(course["framework_id"])

    if is_single_level and course["tracks"] and course["tracks"][0]["levels"]:
        tr = course["tracks"][0]
        lv = tr["levels"][0]
        html = _render_shell(
            title=course["name"],
            description=course["description"] or f"{course['name']} curriculum reference",
            brand_title=course["name"],
            brand_badge=badge,
            depth=0,
            sidebar_html=_render_course_sidebar(course, 0, ""),
            main_html=_render_level_main(course, tr, lv, 0, library_base_url=library_base_url),
            hub_url=hub_url,
            hub_label=hub_label,
            github_url=course["github_url"],
            sibling_links=sibling_links,
        )
        (out / "index.html").write_text(html, encoding="utf-8")
        _write_task_pages(
            course, tr, lv, out, 0, library_base_url=library_base_url, hub_url=hub_url, hub_label=hub_label
        )
        return course

    # Course root overview
    root_html = _render_shell(
        title=course["name"],
        description=course["description"] or f"{course['name']} curriculum reference",
        brand_title=course["name"],
        brand_badge=badge,
        depth=0,
        sidebar_html=_render_course_sidebar(course, 0, ""),
        main_html=_render_course_overview(course, library_base_url=library_base_url),
        hub_url=hub_url,
        hub_label=hub_label,
        github_url=course["github_url"],
        sibling_links=sibling_links,
    )
    (out / "index.html").write_text(root_html, encoding="utf-8")

    for tr in course["tracks"]:
        if course["track_axis"] == "explicit":
            tr_rel = _track_rel_path(course, tr)
            tr_dir = out / tr["id"]
            tr_dir.mkdir(parents=True, exist_ok=True)
            tr_html = _render_shell(
                title=f"{course['name']} — {tr['language_name']}",
                description=f"{course['name']} curriculum reference for {tr['language_name']}.",
                brand_title=course["name"],
                brand_badge=badge,
                depth=1,
                sidebar_html=_render_course_sidebar(course, 1, tr_rel),
                main_html=_render_track_overview(course, tr, library_base_url=library_base_url),
                hub_url=hub_url,
                hub_label=hub_label,
                github_url=tr["github_url"],
                sibling_links=sibling_links,
            )
            (tr_dir / "index.html").write_text(tr_html, encoding="utf-8")

        for lv in tr["levels"]:
            lv_rel = _level_rel_path(course, tr, lv)
            depth = 2 if course["track_axis"] == "explicit" else 1
            lv_out = out / tr["id"] / lv["id"] if course["track_axis"] == "explicit" else out / lv["id"]
            lv_out.mkdir(parents=True, exist_ok=True)
            lv_html = _render_shell(
                title=_level_title(course, tr, lv),
                description=lv["exit_criteria"]["summary"] or f"{course['name']} {lv['label']} reference.",
                brand_title=course["name"],
                brand_badge=badge,
                depth=depth,
                sidebar_html=_render_course_sidebar(course, depth, lv_rel),
                main_html=_render_level_main(course, tr, lv, depth, library_base_url=library_base_url),
                hub_url=hub_url,
                hub_label=hub_label,
                github_url=lv["github_url"],
                sibling_links=sibling_links,
            )
            (lv_out / "index.html").write_text(lv_html, encoding="utf-8")
            _write_task_pages(
                course, tr, lv, lv_out, depth, library_base_url=library_base_url, hub_url=hub_url, hub_label=hub_label
            )

    return course


def build_library_site(
    library_dir: Path,
    out_dir: Path,
    *,
    hub_url: str = "",
    hub_label: str = "OpenL2 Docs",
    github_url: str = "",
    used_by: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a standalone static HTML reference site for a single language library."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _copy_assets(out)

    lib, _ = extract_library_data(library_dir, github_url=github_url, used_by=used_by)
    (out / "data.json").write_text(json.dumps(lib, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sidebar
    cat_links = "".join(
        f'<a class="sidebar-link" href="#cat-{_e(cat["type"])}" data-cat-link="{_e(cat["type"])}">'
        f'<span>{_e(cat["label"])}</span>'
        f'<span class="sidebar-link-meta">{cat["group_count"]}</span></a>'
        for cat in lib["skill_categories"]
    )
    sidebar_html = (
        '<div class="sidebar-group">'
        '<div class="sidebar-group-title">Sections</div>'
        '<a class="sidebar-link active" href="#top"><span>Overview</span></a>'
        + ('<a class="sidebar-link" href="#courses"><span>Used By Courses</span></a>' if lib["used_by"] else "")
        + '<a class="sidebar-link" href="#grammar-skills"><span>Typed Grammar Skills</span></a>'
        + (f'<a class="sidebar-link" href="#expressions"><span>Expressions</span><span class="sidebar-link-meta">{len(lib["expressions"])}</span></a>' if lib["expressions"] else "")
        + (f'<a class="sidebar-link" href="#lexicon"><span>Lexicon</span><span class="sidebar-link-meta">{len(lib["lexicon"])}</span></a>' if lib["lexicon"] else "")
        + "</div>"
        + f'<div class="sidebar-group"><div class="sidebar-group-title">Skill Categories</div>{cat_links}</div>'
    )

    desc = f'<p class="lead">{_e(lib["description"])}</p>' if lib["description"] else ""
    major = lib["version"].split(".")[0]
    gh = (
        f'<a href="{_e(lib["github_url"])}" target="_blank" rel="noopener noreferrer">View source on GitHub ↗</a>'
        if lib["github_url"]
        else ""
    )
    meta_bar = (
        '<div class="meta-bar">'
        f'<span><strong>Spec:</strong> <code>uses_library: {_e(lib["code"])}@^{_e(major)}.0</code></span>'
        f'<span><strong>Analyzer:</strong> <code>{_e(lib["analyzer"]["provider"])}:{_e(lib["analyzer"]["model"])}</code></span>'
        '<a href="data.json">Download JSON</a>'
        f"{gh}"
        "</div>"
    )
    c = lib["counts"]
    stats = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{c["skill_groups"]}</div><div class="stat-label">Skill Groups</div></div>'
        f'<div class="stat-card"><div class="stat-value">{c["skill_concepts"]}</div><div class="stat-label">Skill Patterns</div></div>'
        f'<div class="stat-card"><div class="stat-value">{c["expressions"]}</div><div class="stat-label">Expressions</div></div>'
        f'<div class="stat-card"><div class="stat-value">{c["lexicon"]}</div><div class="stat-label">Lexicon Entries</div></div>'
        "</div>"
    )

    used_html = ""
    if lib["used_by"]:
        pills = "".join(
            f'<a class="pill" href="{_e(u["url"])}">{_e(u["label"])} ({u["tasks"]} tasks)</a>'
            for u in lib["used_by"]
        )
        used_html = f'<h2 id="courses">Courses Using This Library</h2><div class="pill-row">{pills}</div>'

    # Skill filter & categories
    cat_btns = [f'<button type="button" class="filter-btn active" data-cat-btn="all">All ({c["skill_groups"]})</button>']
    cat_sections = []
    for cat in lib["skill_categories"]:
        cat_btns.append(
            f'<button type="button" class="filter-btn" data-cat-btn="{_e(cat["type"])}">'
            f'{_e(cat["label"])} ({cat["group_count"]})</button>'
        )
        cards = []
        for grp in cat["groups"]:
            hay = " ".join(
                [cat["label"], grp["name"], grp["description"]]
                + [f'{x["id"]} {x["text"]} {x["sense"]} {x.get("pattern") or ""}' for x in grp["concepts"]]
            ).lower()
            gdesc = f'<p class="skill-desc">{_e(grp["description"])}</p>' if grp["description"] else ""
            lis = []
            for x in grp["concepts"]:
                did = f' <span class="expr-sense">({_e(x["display_id"])})</span>' if x.get("display_id") else ""
                sense = f' — {_e(x["sense"])}' if x["sense"] else ""
                pat = f'<div class="ud-pattern">{_e(x["pattern"])}</div>' if x.get("pattern") else ""
                anchor = x.get("anchor") or ""
                id_attr = f' id="{_e(anchor)}"' if anchor else ""
                lis.append(f'<li{id_attr}><div><strong><code>{_e(x["text"])}</code></strong>{did}{sense}</div>{pat}</li>')
            clbl = f'{grp["concept_count"]} {"concept" if grp["concept_count"] == 1 else "concepts"}'
            cards.append(
                f'<details class="skill-group" data-skill-card data-cat="{_e(cat["type"])}" data-search="{_e(hay)}">'
                f'<summary><span class="skill-title">{_e(grp["name"])}</span>'
                f'<span class="badge badge-muted">{clbl}</span></summary>'
                f'{gdesc}<ul class="skill-list">{"".join(lis)}</ul></details>'
            )
        cat_sections.append(
            f'<div id="cat-{_e(cat["type"])}" data-cat-section="{_e(cat["type"])}">'
            f'<h3>{_e(cat["label"])} ({cat["group_count"]})</h3>{"".join(cards)}</div>'
        )

    skills_html = (
        '<h2 id="grammar-skills">Typed Grammar Skills</h2>'
        '<div class="search-row">'
        f'<input type="search" class="search-input" placeholder="Filter {_e(lib["name"])} skills by name, sense, or UD pattern..." data-skill-search />'
        f'<span class="filter-status" data-skill-count>Showing {c["skill_groups"]} of {c["skill_groups"]} skill groups</span>'
        "</div>"
        f'<div class="filter-bar">{"".join(cat_btns)}</div>'
        + "".join(cat_sections)
    )

    expr_html = ""
    if lib["expressions"]:
        items = "".join(
            f'<div class="expr-item" id="{_e(e["anchor"])}" data-expr-item data-search="{_e((e["text"] + " " + e["sense"]).lower())}">'
            f'<strong>{_e(e["text"])}</strong>'
            + (f'<span class="expr-sense">{_e(e["sense"])}</span>' if e["sense"] else "")
            + "</div>"
            for e in lib["expressions"]
        )
        expr_html = (
            f'<h2 id="expressions">Communicative Expressions ({len(lib["expressions"])})</h2>'
            '<div class="search-row">'
            '<input type="search" class="search-input" placeholder="Filter communicative expressions..." data-expr-search />'
            f'<span class="filter-status" data-expr-count>Showing {len(lib["expressions"])} of {len(lib["expressions"])} expressions</span>'
            "</div>"
            f'<div class="expr-grid">{items}</div>'
        )

    lex_html = ""
    if lib["lexicon"]:
        chips = "".join(
            f'<span class="chip" id="{_e(x["anchor"])}" data-lex-item data-search="{_e((x["text"] + " " + x["sense"]).lower())}">'
            f'<span>{_e(x["text"])}</span>'
            + (f'<span class="chip-sense">{_e(x["sense"])}</span>' if x["sense"] else "")
            + "</span>"
            for x in lib["lexicon"]
        )
        lex_html = (
            f'<h2 id="lexicon">Lexicon ({len(lib["lexicon"])})</h2>'
            '<details class="skill-group" id="lexicon-details">'
            f'<summary><span class="skill-title">Browse all {len(lib["lexicon"])} lexical entries</span>'
            f'<span class="badge badge-muted">{len(lib["lexicon"])} entries</span></summary>'
            '<div class="search-row" style="margin-top:0.75rem;">'
            '<input type="search" class="search-input" placeholder="Filter lexicon entries..." data-lex-search />'
            f'<span class="filter-status" data-lex-count>Showing {len(lib["lexicon"])} of {len(lib["lexicon"])} entries</span>'
            "</div>"
            f'<div class="chip-list">{chips}</div>'
            "</details>"
        )

    main_html = (
        f'<div id="top"><h1>{_e(lib["name"])} Language Library ({_e(lib["code"])})</h1></div>'
        f"{desc}{meta_bar}{stats}{used_html}{skills_html}{expr_html}{lex_html}"
    )

    html = _render_shell(
        title=f"{lib['name']} Language Library ({lib['code']})",
        description=lib["description"] or f"Typed grammar skills and expressions for {lib['name']}.",
        brand_title=f"{lib['name']} Library",
        brand_badge=f"{lib['code']} v{lib['version']}",
        depth=0,
        sidebar_html=sidebar_html,
        main_html=main_html,
        hub_url=hub_url,
        hub_label=hub_label,
        github_url=lib["github_url"],
    )
    (out / "index.html").write_text(html, encoding="utf-8")
    return lib
