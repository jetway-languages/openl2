"""Standalone static reference site generator for OpenL2 courses and language libraries."""

from .analysis_report import render_analysis_report_html, render_corpus_report_html
from .builder import build_course_site, build_library_site
from .data import extract_course_data, extract_library_data

__all__ = [
    "build_course_site",
    "build_library_site",
    "extract_course_data",
    "extract_library_data",
    "render_analysis_report_html",
    "render_corpus_report_html",
]
