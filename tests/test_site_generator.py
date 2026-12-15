from __future__ import annotations

import re
from pathlib import Path

from typer.testing import CliRunner

from openl2.courses.cli import app
from openl2.courses.linguistic_analysis import AnalysisToken, LinguisticAnalysis
from openl2.courses.passage_analysis import PassageAnalysisReport, PassageCorpusReport, UnmatchedToken
from openl2.courses.site import (
    build_course_site,
    build_library_site,
    render_analysis_report_html,
    render_corpus_report_html,
)
from openl2.courses.site.builder import (
    _format_framework_badge,
    _render_vocab_pack_badges,
    _sentence_case_outcome,
    _truncate_words,
)
from openl2.courses.site.data import _parse_annotated_sentence

OPENL2_ROOT = Path(__file__).resolve().parents[1]


def test_parse_nested_annotated_sentence() -> None:
    nodes = _parse_annotated_sentence(
        "[Ich heiße [Anna](concept:Anna)](concept:ich-heisse-name).",
        None,
        {},
        {},
    )
    assert len(nodes) == 2
    assert nodes[0]["type"] == "concept"
    assert nodes[0]["concept"] == "ich-heisse-name"
    assert len(nodes[0]["children"]) == 2
    assert nodes[0]["children"][0] == {"type": "text", "surface": "Ich heiße "}
    assert nodes[0]["children"][1]["type"] == "concept"
    assert nodes[0]["children"][1]["concept"] == "Anna"
    assert nodes[1] == {"type": "text", "surface": "."}


def test_build_course_and_library_sites(tmp_path: Path) -> None:
    lib_out = tmp_path / "lib-en"
    lib = build_library_site(OPENL2_ROOT / "libraries" / "en", lib_out, hub_url="/libraries/")
    assert lib["code"] == "en"
    assert (lib_out / "index.html").is_file()
    assert (lib_out / "data.json").is_file()
    assert (lib_out / "assets" / "site.css").is_file()
    assert (lib_out / "assets" / "site.js").is_file()

    course_out = tmp_path / "calling-in-sick"
    course = build_course_site(
        OPENL2_ROOT / "courses" / "calling-in-sick",
        course_out,
        library_base_url="/sites/libraries",
        hub_url="/courses/",
    )
    assert course["course_id"] == "calling-in-sick"
    assert (course_out / "index.html").is_file()
    assert (course_out / "data.json").is_file()
    html = (course_out / "index.html").read_text(encoding="utf-8")
    assert "](concept:" not in html
    first_task = course["tracks"][0]["levels"][0]["tasks"][0]
    task_page = course_out / "tasks" / first_task["slug"] / "index.html"
    assert task_page.is_file()
    task_html = task_page.read_text(encoding="utf-8")
    assert "lesson-card" in task_html
    assert "](concept:" not in task_html


def test_mandarin_library_links_identify_one_entry_each(tmp_path: Path) -> None:
    destination = tmp_path / "zh-cn"
    library = build_library_site(OPENL2_ROOT / "libraries" / "zh-cn", destination)
    html = (destination / "index.html").read_text(encoding="utf-8")
    anchors = re.findall(r' id="(concept[^"]*)"', html)
    assert len(anchors) == len(set(anchors)) == sum(
        library["counts"][kind] for kind in ("skill_concepts", "lexicon", "expressions")
    )
    ids = {entry["id"]: entry["anchor"] for entry in library["lexicon"]}
    assert ids["一"] != ids["二"]
    assert ids["花-verb"] != ids["还-verb"]
    assert ids["shanghai-city"] == "concept-shanghai-city"

    course = build_course_site(OPENL2_ROOT / "courses" / "hsk", tmp_path / "hsk", library_base_url="/sites/libraries")
    targets = {
        item["id"]: item["anchor"]
        for level in course["tracks"][0]["levels"]
        for owner in (*level["tasks"], *level["vocab_packs"])
        for item in owner["concepts"]
    }
    for cid in ("一", "二", "花-verb", "还-verb"):
        assert targets[cid] == ids[cid]


def test_site_cli_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "cli-lib"
    result = runner.invoke(
        app,
        ["site", "library", str(OPENL2_ROOT / "libraries" / "la"), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert (out / "index.html").is_file()


def test_render_analysis_and_corpus_html_reports() -> None:
    analysis = LinguisticAnalysis(
        text="I am at the station.",
        provenance="reviewed",
        tokens=[
            AnalysisToken(text="I", start=0, end=1, pos="PRON", lemma="I"),
            AnalysisToken(text="am", start=2, end=4, pos="AUX", lemma="be"),
            AnalysisToken(text="at", start=5, end=7, pos="ADP", lemma="at"),
            AnalysisToken(text="the", start=8, end=11, pos="DET", lemma="the"),
            AnalysisToken(text="station", start=12, end=19, pos="NOUN", lemma="station"),
            AnalysisToken(text=".", start=19, end=20, pos="PUNCT", lemma="."),
        ],
    )
    report = PassageAnalysisReport(
        text="I am at the station.",
        language="en",
        level="a1",
        content_token_count=5,
        matched_token_count=4,
        lexical_coverage=0.8,
        prepared_token_count=4,
        prepared_coverage=0.8,
        lexical_by_level={"a1": 4},
        matched_lexical_refs=["concept:I", "concept:be"],
        unmatched_tokens=[UnmatchedToken(text="station", lemma="station", pos="NOUN", start=12, end=19)],
    )
    html = render_analysis_report_html(report, analysis=analysis)
    assert "tok-unmatched" in html
    assert "station" in html
    assert "80.0%" in html

    corpus = PassageCorpusReport(
        language="en",
        level="a1",
        passage_count=1,
        sentence_count=1,
        content_token_count=5,
        matched_token_count=4,
        lexical_coverage=0.8,
        prepared_token_count=4,
        prepared_coverage=0.8,
        closed_sentence_count=1,
        sentence_closure_rate=1.0,
        total_matched_skills=1,
        total_matched_chunks=0,
        total_unexplained_core_edges=0,
        lexical_by_level={"a1": 4},
        passages=[],
    )
    corpus_html = render_corpus_report_html(corpus)
    assert "OpenL2 Passage Corpus Report" in corpus_html
    assert "80.0%" in corpus_html


def test_site_typography_and_badge_helpers() -> None:
    assert _format_framework_badge("cefr") == "CEFR"
    assert _format_framework_badge("hsk") == "HSK"
    assert _format_framework_badge("jlpt") == "JLPT"
    assert _format_framework_badge("classical-latin-grammar") == "Classical Latin Grammar"
    assert _format_framework_badge("workplace-english") == "Workplace English"

    assert _sentence_case_outcome("ask and answer a question") == "Ask and answer a question"
    assert _sentence_case_outcome("CEFR A1 greeting") == "CEFR A1 greeting"
    assert _sentence_case_outcome("问候朋友") == "问候朋友"

    short = "Ask about nationality"
    assert _truncate_words(short, 64) == short
    long_text = "Give simple instructions to put belongings on furniture, and open the door for a visitor"
    truncated = _truncate_words(long_text, 58)
    assert truncated == "Give simple instructions to put belongings on furniture…"

    assert "Exam" in _render_vocab_pack_badges({"category": "exam", "priority": "high"})
    assert "Recommended" in _render_vocab_pack_badges({"category": "exam", "priority": "high"})
    assert "Topical" in _render_vocab_pack_badges({"category": "topical", "priority": ""})
    assert "Recommended" not in _render_vocab_pack_badges({"category": "topical", "priority": ""})


def test_course_site_renders_vocab_packs_and_xray_metadata(tmp_path: Path) -> None:
    out = tmp_path / "cefr-en"
    course = build_course_site(
        OPENL2_ROOT / "courses" / "cefr" / "en",
        out,
        library_base_url="/sites/libraries",
    )
    a1 = next(lv for lv in course["tracks"][0]["levels"] if lv["id"] == "a1")
    assert a1["vocab_packs"], "Expected CEFR EN A1 to have vocab packs"

    vp = a1["vocab_packs"][0]
    assert vp["pack"]
    assert vp["title"]
    assert vp["topic"]
    assert vp["category"] in {"topical", "exam"}
    assert vp["after_task"]
    assert vp["after_task_slug"]
    assert isinstance(vp["after_task_index"], int)
    assert vp["after_task_outcome"]
    assert vp["concepts"] and isinstance(vp["concepts"][0], dict)
    assert {"id", "text", "sense", "kind", "skill", "lib_url"} <= set(vp["concepts"][0].keys())
    assert vp["exercises"] and vp["exercises"][0]["segments"]

    level_html = (out / "a1" / "index.html").read_text(encoding="utf-8")
    assert 'href="#vocab-packs"' in level_html
    assert ">Vocab Packs<" in level_html
    assert f'id="pack-{vp["pack"]}"' in level_html
    assert f'href="tasks/{vp["after_task_slug"]}/"' in level_html
    assert "vocab-pack-exercises" in level_html
    assert "data-lib-url=" in level_html
    assert "data-skill=" in level_html
    assert "](concept:" not in level_html

    task_html = (out / "a1" / "tasks" / vp["after_task_slug"] / "index.html").read_text(encoding="utf-8")
    assert "Optional Vocabulary Packs After This Task" in task_html
    assert f'#pack-{vp["pack"]}' in task_html
    assert "data-lib-url=" in task_html
    library = tmp_path / "english-library"
    build_library_site(OPENL2_ROOT / "libraries" / "en", library)
    anchors = set(re.findall(r' id="([^"]+)"', (library / "index.html").read_text(encoding="utf-8")))
    linked = {
        anchor
        for page in out.rglob("*.html")
        for anchor in re.findall(r'data-lib-url="/sites/libraries/en/#([^"]+)"', page.read_text(encoding="utf-8"))
    }
    assert "concept-hello" in linked
    assert linked <= anchors
    first = (out / "a1/tasks/introduce-yourself/index.html").read_text(encoding="utf-8")
    assert re.search(r'data-concept="Anna"[^>]+data-lib-url=""', first)
    assert "data-skill=" in task_html
    expected_h1 = _sentence_case_outcome(vp["after_task_outcome"])
    assert f"<h1>{expected_h1}</h1>" in task_html
    assert "](concept:" not in task_html
