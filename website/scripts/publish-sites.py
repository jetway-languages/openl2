"""Publish standalone course and language-library sites into public/sites/ and write registry.json."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from openl2.courses.analysis_store import AnalysisStore
from openl2.courses.cli import resolve_course_contexts
from openl2.courses.course_project import iter_course_roots, load_course_metadata
from openl2.courses.libraries import default_libraries_root
from openl2.courses.passage_analysis import analyze_passage
from openl2.courses.site import build_course_site, build_library_site, render_analysis_report_html
from openl2.courses.site.data import extract_library_data, language_name

WEBSITE_ROOT = Path(__file__).resolve().parents[1]
OPENL2_ROOT = WEBSITE_ROOT.parent
COURSES_ROOT = OPENL2_ROOT / "courses"
SITES_OUT = WEBSITE_ROOT / "public" / "sites"
REGISTRY_OUT = WEBSITE_ROOT / "src" / "data" / "generated" / "registry.json"

GITHUB_REPO = os.environ.get("OPENL2_GITHUB_REPO", "jetway-languages/openl2")
GITHUB_REF = os.environ.get("OPENL2_GITHUB_REF", "main")
SITE_BASE = os.environ.get("SITE_BASE", "/openl2").rstrip("/")

FRAMEWORK_COURSES = {"cefr", "hsk", "jlpt", "latin"}
DEMO_COURSES = {"calling-in-sick", "where-are-you", "work-location"}
LIBRARY_ORDER = ["en", "de", "es-mx", "fr", "it", "nl-nl", "zh-cn", "ja-jp", "la"]

ANALYSIS_DEMOS: list[dict[str, str]] = [
    {
        "slug": "german-a1-narrative",
        "title": "German — Past-Tense Narrative",
        "subtitle": "CEFR German (A1–B1)",
        "course_rel": "cefr/de",
        "library_code": "de",
        "text": (
            "Ich hatte gestern einen Termin in Berlin, aber ich war krank. "
            "Ich habe telefoniert, weil ich krank war. Ich habe am Freitag einen Termin. "
            "Ich habe zu Hause gearbeitet und ich habe einen Brief geschrieben. "
            "Ich habe die Nachbarin nicht besucht. Ich habe ihr den Brief geschickt. "
            "Ich möchte am Freitag nach Berlin fahren."
        ),
    },
    {
        "slug": "italian-a1-story",
        "title": "Italian — Evening Plans",
        "subtitle": "CEFR Italian (A1–B1)",
        "course_rel": "cefr/it",
        "library_code": "it",
        "text": (
            "Ieri Anna ha lavorato a Roma. Alle sette era stanca e aveva fame. "
            "Ha scritto un’email: «Vuoi mangiare con me al bar alle otto?»\n\n"
            "Luca era a casa. Ha letto l’email e ha scritto un messaggio: «D’accordo. Ci vediamo al bar.»\n\n"
            "Alle otto erano al bar, ma il bar era chiuso. Anna e Luca sono tornati a casa. "
            "Prima hanno cucinato, poi hanno parlato insieme.\n\n"
            "Oggi il bar è aperto. Anna e Luca fanno colazione insieme."
        ),
    },
    {
        "slug": "french-a1-journal",
        "title": "French — Weekend Journal",
        "subtitle": "CEFR French (A1–B1)",
        "course_rel": "cefr/fr",
        "library_code": "fr",
        "text": (
            "Dimanche matin, j’ai travaillé au café de huit heures à onze heures. J’étais fatigué.\n"
            "À midi, j’ai rencontré Thomas. Nous avons lu un message : « Le concert est complet ».\n"
            "Nous avons fait une promenade dans le quartier. Il était calme.\n"
            "Ensuite, nous avons visité le musée à quatorze heures. J’ai fait une photo parce qu’il était beau.\n"
            "Enfin, nous sommes rentrés à dix-huit heures. J’étais content.\n"
            "Lundi, nous allons visiter l’exposition."
        ),
    },
    {
        "slug": "spanish-a1-b1-passage",
        "title": "Spanish — Neighborhood & Commute",
        "subtitle": "CEFR Mexican Spanish (A1–B1)",
        "course_rel": "cefr/es-mx",
        "library_code": "es-mx",
        "text": (
            "Primero esperé. Llovía.\n\n"
            "La vecina con la que trabajé dijo que hoy la escuela no abre. "
            "El amigo con quien comí dijo que mañana la escuela abre a la una.\n\n"
            "Después llegó el camión. Ella subió. Él esperó."
        ),
    },
    {
        "slug": "mandarin-hsk-news",
        "title": "Mandarin — Community News",
        "subtitle": "HSK Mandarin (HSK 1–6)",
        "course_rel": "hsk",
        "library_code": "zh-cn",
        "text": "最近一个新闻报道介绍了城市社区服务的数据。在生活节奏变快的背景下，这个报道引发了大家的反思。",
    },
    {
        "slug": "english-a1-garden",
        "title": "English — Community Garden",
        "subtitle": "CEFR English (A1–B2)",
        "course_rel": "cefr/en",
        "library_code": "en",
        "text": (
            "Anna and Sam are neighbors. On Saturday, they work together in a garden behind the library. "
            "Each pair can grow vegetables. They share the work because the garden is big. "
            "After work, they sit together and have lunch. They use fresh vegetables from the garden. "
            "They keep the chairs in the garage because it is dry there."
        ),
    },
]


def publish_analysis_demos(lib_lookup_cache: dict[str, dict[str, Any]] | None = None) -> int:
    demos_out = SITES_OUT / "demos" / "analysis"
    demos_out.mkdir(parents=True, exist_ok=True)
    lib_root = default_libraries_root()
    cache = lib_lookup_cache if lib_lookup_cache is not None else {}
    count = 0
    for demo in ANALYSIS_DEMOS:
        course_dir = COURSES_ROOT / demo["course_rel"]
        if not course_dir.is_dir():
            continue
        ctxs = resolve_course_contexts(course_dir)
        if not ctxs:
            continue
        top_inv = ctxs[-1].target_inventory
        store = AnalysisStore(course_dir)
        analysis = store.resolve(top_inv.language, demo["text"]).analysis
        if analysis is None:
            continue
        lib_code = demo["library_code"]
        if lib_code not in cache:
            lib_dir = lib_root / lib_code
            if (lib_dir / "library.yaml").is_file():
                _, cache[lib_code] = extract_library_data(lib_dir)
        level_reports = [
            (c.level, analyze_passage(top_inv, analysis, level=c.level))
            for c in ctxs
        ]
        overall_report = analyze_passage(top_inv, analysis, level=None)
        html = render_analysis_report_html(
            overall_report,
            analysis=analysis,
            inventory=top_inv,
            level_reports=level_reports,
            default_view="by-level",
            library_lookup=cache.get(lib_code),
            library_url=f"{SITE_BASE}/sites/libraries/{lib_code}/",
            title=demo["title"],
            subtitle=demo["subtitle"],
            hub_url=f"{SITE_BASE}/guides/text-analysis/",
            hub_label="Use cases",
        )
        (demos_out / f"{demo['slug']}.html").write_text(html, encoding="utf-8")
        count += 1
    return count


def github_tree_url(rel_path: str) -> str:
    return f"https://github.com/{GITHUB_REPO}/tree/{GITHUB_REF}/{rel_path.strip('/')}"


def course_category(course_id: str, framework_id: str = "") -> str:
    if course_id in FRAMEWORK_COURSES or framework_id in FRAMEWORK_COURSES:
        return "framework"
    if course_id in DEMO_COURSES:
        return "demo"
    return "focused"


def main() -> None:
    t0 = time.time()
    if SITES_OUT.exists():
        shutil.rmtree(SITES_OUT)
    (SITES_OUT / "courses").mkdir(parents=True, exist_ok=True)
    (SITES_OUT / "libraries").mkdir(parents=True, exist_ok=True)
    REGISTRY_OUT.parent.mkdir(parents=True, exist_ok=True)

    lib_lookup_cache: dict[str, dict[str, dict[str, Any]]] = {}
    used_by_lib: dict[str, list[dict[str, Any]]] = {}
    courses_registry: list[dict[str, Any]] = []

    discovered_roots = list(iter_course_roots(COURSES_ROOT))
    # Precompute CEFR sibling language links for header switcher
    cefr_siblings: list[dict[str, str]] = []
    for cdir in discovered_roots:
        meta = load_course_metadata(cdir)
        if meta.framework_id == "cefr":
            rel = cdir.relative_to(COURSES_ROOT).as_posix()
            lang_code = meta.language_for_track(meta.default_track)
            cefr_siblings.append({"course_id": meta.course_id, "label": language_name(lang_code), "url": f"{SITE_BASE}/sites/courses/{rel}/"})
    cefr_siblings.sort(key=lambda s: s["label"].lower())

    for course_dir in discovered_roots:
        meta = load_course_metadata(course_dir)
        rel_path = course_dir.relative_to(COURSES_ROOT).as_posix()
        cid = meta.course_id
        cat = course_category(cid, meta.framework_id)
        if cat == "demo":
            if cid == "calling-in-sick":
                build_course_site(
                    course_dir,
                    SITES_OUT / "courses" / rel_path,
                    library_base_url=f"{SITE_BASE}/sites/libraries",
                    hub_url=f"{SITE_BASE}/guides/first-course/",
                    hub_label="First-course tutorial",
                    github_url=github_tree_url(f"courses/{rel_path}"),
                    library_lookup_cache=lib_lookup_cache,
                )
            continue

        site_url = f"{SITE_BASE}/sites/courses/{rel_path}/"
        siblings = (
            [{"label": s["label"], "url": s["url"], "active": s["course_id"] == cid} for s in cefr_siblings]
            if meta.framework_id == "cefr"
            else None
        )
        course_data = build_course_site(
            course_dir,
            SITES_OUT / "courses" / rel_path,
            library_base_url=f"{SITE_BASE}/sites/libraries",
            hub_url=f"{SITE_BASE}/courses/#cefr" if meta.framework_id == "cefr" else f"{SITE_BASE}/courses/",
            hub_label="CEFR languages" if meta.framework_id == "cefr" else "All curricula",
            github_url=github_tree_url(f"courses/{rel_path}"),
            library_lookup_cache=lib_lookup_cache,
            sibling_links=siblings,
        )

        tracks_summary = []
        for tr in course_data["tracks"]:
            tr_url = f"{site_url}{tr['id']}/" if course_data["track_axis"] == "explicit" else site_url
            if tr.get("library_code"):
                used_by_lib.setdefault(tr["library_code"], []).append(
                    {
                        "label": (
                            f"{course_data['name']} — {tr['language_name']}"
                            if course_data["track_axis"] == "explicit"
                            else course_data["name"]
                        ),
                        "url": tr_url,
                        "tasks": tr["total_tasks"],
                    }
                )
            levels_summary = []
            for lv in tr["levels"]:
                if course_data["track_axis"] == "explicit":
                    lv_url = f"{site_url}{tr['id']}/{lv['id']}/"
                elif course_data["level_axis"] == "explicit":
                    lv_url = f"{site_url}{lv['id']}/"
                else:
                    lv_url = site_url
                levels_summary.append(
                    {
                        "id": lv["id"],
                        "label": lv["label"],
                        "status": lv["status"],
                        "tasks": lv["stats"]["tasks"],
                        "url": lv_url,
                    }
                )
            tracks_summary.append(
                {
                    "id": tr["id"],
                    "language": tr["language"],
                    "language_name": tr["language_name"],
                    "instruction_language": tr["instruction_language"],
                    "instruction_language_name": tr["instruction_language_name"],
                    "library_code": tr["library_code"],
                    "total_tasks": tr["total_tasks"],
                    "url": tr_url,
                    "levels": levels_summary,
                }
            )

        courses_registry.append(
            {
                "course_id": cid,
                "name": course_data["name"],
                "framework_id": course_data["framework_id"],
                "description": course_data["description"],
                "category": cat,
                "track_axis": course_data["track_axis"],
                "level_axis": course_data["level_axis"],
                "total_tasks": course_data["total_tasks"],
                "total_lessons": course_data["total_lessons"],
                "url": site_url,
                "github_url": course_data["github_url"],
                "tracks": tracks_summary,
            }
        )

    # Write lightweight redirect at /sites/courses/cefr/ -> /courses/#cefr
    cefr_index = SITES_OUT / "courses" / "cefr" / "index.html"
    cefr_index.parent.mkdir(parents=True, exist_ok=True)
    cefr_index.write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8" />'
        f'<meta http-equiv="refresh" content="0;url={SITE_BASE}/courses/#cefr" />'
        '<title>CEFR Curricula</title></head><body>'
        f'<p>Redirecting to <a href="{SITE_BASE}/courses/#cefr">CEFR Curricula</a>…</p></body></html>',
        encoding="utf-8",
    )

    order = {"cefr": 0, "hsk": 1, "latin": 2}
    courses_registry.sort(
        key=lambda c: (
            0 if c["category"] == "framework" else 1,
            order.get(c["framework_id"], order.get(c["course_id"], 99)),
            -c["total_tasks"],
            c["name"].lower(),
        )
    )

    # Publish all language library sites with reverse course links
    lib_root = default_libraries_root()
    libraries_registry: list[dict[str, Any]] = []
    for lib_dir in sorted(lib_root.iterdir(), key=lambda p: p.name):
        if not (lib_dir / "library.yaml").is_file():
            continue
        code = lib_dir.name
        lib_url = f"{SITE_BASE}/sites/libraries/{code}/"
        lib_data = build_library_site(
            lib_dir,
            SITES_OUT / "libraries" / code,
            hub_url=f"{SITE_BASE}/libraries/",
            hub_label="All libraries",
            github_url=github_tree_url(f"libraries/{code}"),
            used_by=used_by_lib.get(code, []),
        )
        libraries_registry.append(
            {
                "code": lib_data["code"],
                "name": lib_data["name"],
                "version": lib_data["version"],
                "description": lib_data["description"],
                "counts": lib_data["counts"],
                "used_by": lib_data["used_by"],
                "url": lib_url,
                "github_url": lib_data["github_url"],
            }
        )

    lib_order = {code: idx for idx, code in enumerate(LIBRARY_ORDER)}
    libraries_registry.sort(key=lambda l: (lib_order.get(l["code"], 99), l["name"].lower()))

    REGISTRY_OUT.write_text(
        json.dumps(
            {
                "courses": courses_registry,
                "libraries": libraries_registry,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    demo_count = publish_analysis_demos(lib_lookup_cache)

    elapsed = time.time() - t0
    print(
        f"Published {len(courses_registry)} standalone course sites, "
        f"{len(libraries_registry)} standalone library sites, and "
        f"{demo_count} analysis demo reports to public/sites/ in {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
