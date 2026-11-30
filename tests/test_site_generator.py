from __future__ import annotations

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
