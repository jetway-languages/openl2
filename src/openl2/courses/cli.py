from __future__ import annotations

import csv
import json
import logging
import os
import sys
import unicodedata
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from pydantic import ValidationError

from . import audit_checks
from .analysis_provider import analyze_text as analyze_text_provider
from .analysis_store import AnalysisStore, TextLocation
from .annotation_validation import propose_annotations, reject_stale_analysis, validate_annotation
from .audit_changes import resolve_scope
from .build_session import build_session
from .check_findings import describe_finding
from .composition_check import check_course_composition
from .consistency import validate_consistency
from .context import LevelContext, resolve_course_contexts, resolve_course_root, resolve_level_context
from .course_duplicates import validate_level_duplicates_across_course
from .course_progress import course_progress
from .course_project import OPEN_CLOSURE
from .course_rulebook import load_course_rulebook
from .exercise_preview import PracticeCoverage, build_exercise_preview_context, practice_coverage
from .inventory_layout import plan_level_migration, teaching_placements
from .inventory_storage import load_inventory
from .issues import Severity, ValidationIssue, sort_issues
from .lesson_planning import prior_level_target_refs
from .linguistic_analysis import LinguisticAnalysis, TextAnalyzer
from .linguistic_coverage import split_linguistic_coverage
from .operations import MigrateLevelInventoryOp, MoveInventoryConceptsOp, SetExerciseSourceOp
from .passage_analysis import analyze_passage, analyze_passage_corpus, load_passages_from_path
from .preparation import PreparationSession
from .provider_inspection import inspect_provider
from .repository import LevelRepository
from .structure import validate_structure
from .target_authoring import course_authoring_content_hash
from .target_load import lesson_target_loads
from .targets import list_courses as discover_course_targets
from .task_material_text import resolve_task_material_text_fields
from .task_validation import validate_task_files
from .text_context import text_context
from .validators import REGISTRY, run_validators
from .word_form_review import review_word_forms, review_word_senses
from .workspace import CourseWorkspace

app = typer.Typer(help="OpenL2 CLI for language libraries, courses, validation, and publishing.")
level_app = typer.Typer(help="Single-level commands.")
course_app = typer.Typer(help="Course-wide commands spanning all levels.")
library_app = typer.Typer(help="Inspect, validate, and scaffold shared language libraries.")
site_app = typer.Typer(help="Build standalone static reference websites for courses and language libraries.")
anki_app = typer.Typer(help="Export OpenL2 task material for Anki import.")
book_app = typer.Typer(help="Render OpenL2 courses into a self-study textbook and workbook.")
plugins_app = typer.Typer(help="List installed OpenL2 target plugins.")
jetway_app = typer.Typer(help="Publish OpenL2 course material to Jetway.")
schedule_app = typer.Typer(help="Prototype lesson scheduling from task material.")
inventory_app = typer.Typer(help="Inspect, place, and migrate level-local inventory.")
app.add_typer(inventory_app, name="inventory")
app.add_typer(level_app, name="level")
app.add_typer(course_app, name="course")
app.add_typer(library_app, name="library")
app.add_typer(site_app, name="site")
app.add_typer(anki_app, name="anki")
app.add_typer(book_app, name="book")
app.add_typer(plugins_app, name="plugins")
app.add_typer(jetway_app, name="jetway")
app.add_typer(schedule_app, name="schedule")


@schedule_app.command("task", help="Print the prototype lesson schedule for one task.")
def schedule_task_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    task_id: str = typer.Argument(..., help="Fully qualified task id from tasks.yaml"),
    strategy: str = typer.Option("static", "--strategy", "-s", help="Scheduler strategy: static, speak, or faded"),
    mode: str = typer.Option("audio", "--mode", "-m", help="Lesson mode: audio (mic-only) or text (no mic)"),
) -> None:
    from .exports.compiler import compile_task_export_by_id
    from .lesson_scheduler import plan_lesson, render_plan

    try:
        compiled_level, compiled_task = compile_task_export_by_id(level_dir, task_id)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    try:
        plan = plan_lesson(compiled_level, compiled_task, strategy=strategy, mode=mode)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    typer.echo(render_plan(plan))


@schedule_app.command("compare", help="Compare scheduler strategies on one task or a whole level.")
def schedule_compare_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    task_id: str | None = typer.Argument(None, help="Optional task id; omit to aggregate over all authored tasks"),
    mode: str = typer.Option("audio", "--mode", "-m", help="Lesson mode: audio or text"),
) -> None:
    from .exports.compiler import compile_level_export
    from .lesson_scheduler import SchedulerStrategy, plan_lesson, plan_metrics

    compiled_level = compile_level_export(level_dir, required_tasks=True)
    if task_id is not None:
        tasks = [task for task in compiled_level.tasks if task.task_id == task_id]
        if not tasks:
            typer.echo(f"BackgroundJob {task_id!r} not found in {level_dir}")
            raise typer.Exit(1)
    else:
        tasks = [task for task in compiled_level.tasks if task.concept_refs]

    header = (
        f"{'strategy':<8} {'steps':>6} {'produced':>9} {'modeled':>8} {'tgt/concept':>12}"
        f" {'med gap':>8} {'massed%':>8} {'surfaces':>9} {'monotone%':>10}"
    )
    typer.echo(f"mode: {mode} · tasks: {len(tasks)}")
    typer.echo(header)
    for strategy in SchedulerStrategy:
        rows = []
        for task in tasks:
            plan = plan_lesson(compiled_level, task, strategy=strategy, mode=mode)
            rows.append(plan_metrics(plan))
        count = max(len(rows), 1)
        typer.echo(
            f"{strategy.value:<8} {sum(r.steps for r in rows) / count:>6.1f}"
            f" {sum(r.produced_units for r in rows) / count:>9.1f}"
            f" {sum(r.modeled_units for r in rows) / count:>8.1f}"
            f" {sum(r.mean_targeted_per_concept for r in rows) / count:>12.1f}"
            f" {sum(r.median_gap for r in rows) / count:>8.1f}"
            f" {sum(r.massed_share for r in rows) / count * 100:>7.0f}%"
            f" {sum(r.surfaces_per_concept for r in rows) / count:>9.1f}"
            f" {sum(r.demand_monotonic_share for r in rows) / count * 100:>9.0f}%"
        )


@schedule_app.command("report", help="Write a Markdown progression report for the first N lessons in a level.")
def schedule_report_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    output: Path = typer.Argument(..., help="Markdown report output path"),
    limit: int = typer.Option(10, "--limit", "-n", min=1, help="Number of authored lessons to include"),
    strategy: str = typer.Option("static", "--strategy", "-s", help="Scheduler strategy: static, speak, or faded"),
    mode: str = typer.Option("text", "--mode", "-m", help="Lesson mode: audio or text"),
) -> None:
    from .exports.compiler import compile_level_export
    from .lesson_scheduler import plan_lesson, render_progression_report

    compiled_level = compile_level_export(level_dir, required_tasks=True)
    tasks = [task for task in compiled_level.tasks if task.concept_refs][:limit]
    try:
        plans = [plan_lesson(compiled_level, task, strategy=strategy, mode=mode) for task in tasks]
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)

    report = render_progression_report(
        compiled_level,
        plans,
        title=f"{compiled_level.framework.upper()} {compiled_level.level.upper()} {compiled_level.language.upper()} First {len(plans)} Static Exercise Progression",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    typer.echo(f"Wrote {output}")


def _resolve_jetway_url(explicit_url: str | None = None) -> str:
    return explicit_url or os.environ.get("JETWAY_URL") or os.environ.get("JETWAY_API_BASE_URL") or "http://localhost:8000"


@course_app.command("list", help="List available course ids and levels.")
def list_course_targets() -> None:
    try:
        courses = discover_course_targets()
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    for course in courses:
        track_summary = "; ".join(f"{track.id}:{','.join(track.levels)}" for track in course.tracks)
        typer.echo(f"{course.id}\t{course.track_axis}/{course.level_axis}\t{track_summary}")


@app.callback()
def app_callback() -> None:
    """Top-level entrypoint for openl2."""
    load_dotenv(".env")


@plugins_app.command("list", help="List available OpenL2 target plugins.")
def list_openl2_plugins_command() -> None:
    from openl2.plugins.registry import list_plugins

    for plugin in list_plugins():
        commands = ", ".join(plugin.commands) if plugin.commands else "-"
        typer.echo(f"{plugin.name}\t{plugin.package}\t{commands}\t{plugin.description}")


@anki_app.command("export-task", help="Export one task as an Anki .apkg deck, HTML preview, or TSV/JSON.")
def anki_export_task_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    task_id: str = typer.Argument(..., help="Fully qualified task id from tasks.yaml"),
    output: Path | None = typer.Option(None, "--out", "-o", help="Output path. Prints to stdout for text formats when omitted."),
    output_format: str = typer.Option(
        "notes-tsv",
        "--format",
        help="Output format: apkg, preview-html, notes-tsv, preview-tsv, json, or template.",
    ),
    native_language: str = typer.Option(
        "en",
        "--native-language",
        "--l1",
        help="Learner/native language for meanings, translations, and cues.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="OpenAI model name for apkg/preview-html enrichment.",
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Build cards deterministically from task YAML without calling an LLM.",
    ),
    cache_dir: Path | None = typer.Option(
        Path(".openl2-anki-cache"),
        "--cache-dir",
        help="Directory for caching LLM enrichment JSON by content hash.",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass the LLM enrichment cache.",
    ),
    tts: str = typer.Option(
        "none",
        "--tts",
        help="Optional TTS audio provider: none, openai, macos, or edge.",
    ),
    tts_voice: str | None = typer.Option(
        None,
        "--tts-voice",
        help="Optional TTS voice override.",
    ),
    tts_cache_dir: Path = typer.Option(
        Path(".openl2-anki-tts-cache"),
        "--tts-cache-dir",
        help="Directory for caching synthesized TTS audio files.",
    ),
    cards: str | None = typer.Option(
        None,
        "--cards",
        help="Comma-separated card types to include: recognition,cloze,production,listening (default: all).",
    ),
    subdecks: bool = typer.Option(
        False,
        "--subdecks",
        help="Split tasks into Anki subdecks instead of using a single deck with hierarchical tags.",
    ),
    include_proper_nouns: bool = typer.Option(
        False,
        "--include-proper-nouns",
        help="Include proper_noun concepts as standalone flashcards (skipped by default).",
    ),
) -> None:
    from openl2.plugins.anki.apkg import write_apkg
    from openl2.plugins.anki.export import (
        anki_json_text,
        anki_note_type_template_text,
        anki_notes_tsv_text,
        anki_preview_tsv_text,
        build_task_anki_package,
        export_task_anki,
        write_anki_json,
        write_anki_notes_tsv,
        write_anki_preview_tsv,
    )
    from openl2.plugins.anki.preview import render_anki_preview_html, write_anki_preview_html

    normalized_format = output_format.strip().lower()
    if normalized_format not in {"apkg", "preview-html", "notes-tsv", "preview-tsv", "json", "template"}:
        typer.echo(f"Unsupported Anki export format: {output_format}")
        raise typer.Exit(2)

    if normalized_format == "template":
        payload = anki_note_type_template_text()
        if output is None:
            typer.echo(payload, nl=False)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")
            typer.echo(f"Wrote OpenL2 Anki note type template info to {output}")
        return

    if normalized_format in {"apkg", "preview-html"}:
        if normalized_format == "apkg" and output is None:
            typer.echo("--out / -o is required when exporting .apkg files.")
            raise typer.Exit(2)
        try:
            package = build_task_anki_package(
                level_dir,
                task_id,
                l1=native_language,
                model=model,
                no_llm=no_llm,
                cache_dir=None if no_cache else cache_dir,
                use_cache=not no_cache,
                tts_provider=tts,
                tts_voice=tts_voice,
                tts_cache_dir=tts_cache_dir,
                subdecks=subdecks,
                include_proper_nouns=include_proper_nouns,
                card_types=cards,
            )
        except (ValueError, RuntimeError) as error:
            typer.echo(str(error))
            raise typer.Exit(2)
        if normalized_format == "apkg":
            assert output is not None
            write_apkg(package, output)
            typer.echo(
                f"Wrote Anki .apkg ({len(package.notes)} notes, {len(package.media_assets)} audio clips) to {output}"
            )
            return
        if output is None:
            typer.echo(render_anki_preview_html(package), nl=False)
        else:
            write_anki_preview_html(package, output)
            typer.echo(f"Wrote Anki HTML preview ({len(package.notes)} notes) to {output}")
        return

    try:
        export = export_task_anki(level_dir, task_id, native_language=native_language)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    if output is None:
        if normalized_format == "json":
            payload = anki_json_text(export)
        elif normalized_format == "preview-tsv":
            payload = anki_preview_tsv_text(export.preview_cards)
        else:
            payload = anki_notes_tsv_text(export.notes)
        typer.echo(payload, nl=False)
        return

    if normalized_format == "json":
        write_anki_json(export, output)
    elif normalized_format == "preview-tsv":
        write_anki_preview_tsv(export.preview_cards, output)
    else:
        write_anki_notes_tsv(export.notes, output)
    typer.echo(f"Wrote {len(export.notes)} Anki concept notes ({len(export.preview_cards)} preview cards) to {output}")


@anki_app.command("export-level", help="Export an entire level (or task subset) as a subdecked Anki .apkg or HTML preview.")
def anki_export_level_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    output: Path = typer.Option(..., "--out", "-o", help="Output .apkg or .html file path."),
    output_format: str = typer.Option(
        "apkg",
        "--format",
        help="Output format: apkg or preview-html.",
    ),
    l1: str | None = typer.Option(
        None,
        "--l1",
        "--native-language",
        help="Learner L1 / instruction language for meanings, translations, and cues.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="Only export the first N tasks from the level.",
    ),
    task: list[str] | None = typer.Option(
        None,
        "--task",
        help="Specific task ID(s) to include (repeatable).",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="OpenAI model name. Defaults to OPENL2_ANKI_MODEL, OPENL2_OPENAI_MODEL, or gpt-6-luna.",
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Build cards deterministically from task YAML without calling an LLM.",
    ),
    cache_dir: Path | None = typer.Option(
        Path(".openl2-anki-cache"),
        "--cache-dir",
        help="Directory for caching LLM enrichment JSON by content hash.",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass the disk cache and regenerate from the LLM.",
    ),
    tts: str = typer.Option(
        "none",
        "--tts",
        help="Optional TTS audio provider: none, openai, macos, or edge.",
    ),
    tts_voice: str | None = typer.Option(
        None,
        "--tts-voice",
        help="Optional TTS voice override.",
    ),
    tts_cache_dir: Path = typer.Option(
        Path(".openl2-anki-tts-cache"),
        "--tts-cache-dir",
        help="Directory for caching synthesized TTS audio files.",
    ),
    cards: str | None = typer.Option(
        None,
        "--cards",
        help="Comma-separated card types to include: recognition,cloze,production,listening (default: all).",
    ),
    subdecks: bool = typer.Option(
        False,
        "--subdecks",
        help="Split tasks into Anki subdecks instead of using a single deck with hierarchical tags.",
    ),
    include_proper_nouns: bool = typer.Option(
        False,
        "--include-proper-nouns",
        help="Include proper_noun concepts as standalone flashcards (skipped by default).",
    ),
) -> None:
    from openl2.plugins.anki.apkg import write_apkg
    from openl2.plugins.anki.export import build_level_anki_package
    from openl2.plugins.anki.preview import write_anki_preview_html

    normalized_format = output_format.strip().lower()
    if normalized_format not in {"apkg", "preview-html"}:
        typer.echo(f"Unsupported level Anki export format: {output_format}")
        raise typer.Exit(2)

    try:
        package = build_level_anki_package(
            level_dir,
            l1=l1,
            limit=limit,
            task_ids=tuple(task) if task else None,
            model=model,
            no_llm=no_llm,
            cache_dir=None if no_cache else cache_dir,
            use_cache=not no_cache,
            tts_provider=tts,
            tts_voice=tts_voice,
            tts_cache_dir=tts_cache_dir,
            subdecks=subdecks,
            include_proper_nouns=include_proper_nouns,
            card_types=cards,
        )
    except (ValueError, RuntimeError) as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    if normalized_format == "preview-html":
        write_anki_preview_html(package, output)
        typer.echo(
            f"Wrote Anki HTML preview ({len(package.notes)} notes across {package.total_tasks} tasks, "
            f"{len(package.media_assets)} audio clips) to {output}"
        )
        return

    write_apkg(package, output)
    typer.echo(
        f"Wrote Anki .apkg ({len(package.notes)} notes across {package.total_tasks} tasks, "
        f"{len(package.media_assets)} audio clips) to {output}"
    )


@anki_app.command("sync", help="Sync a level or task subset directly into Anki Desktop via AnkiConnect.")
def anki_sync_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    l1: str | None = typer.Option(None, "--l1", "--native-language", help="Learner L1 language."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Only sync the first N tasks."),
    task: list[str] | None = typer.Option(None, "--task", help="Specific task ID(s) to sync (repeatable)."),
    model: str | None = typer.Option(None, "--model", help="OpenAI model name for enrichment."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Build cards deterministically without calling an LLM."),
    cache_dir: Path | None = typer.Option(Path(".openl2-anki-cache"), "--cache-dir", help="LLM cache directory."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass the LLM cache."),
    tts: str = typer.Option("none", "--tts", help="Optional TTS provider: none, openai, macos, or edge."),
    tts_voice: str | None = typer.Option(None, "--tts-voice", help="Optional TTS voice override."),
    tts_cache_dir: Path = typer.Option(Path(".openl2-anki-tts-cache"), "--tts-cache-dir", help="TTS cache directory."),
    cards: str | None = typer.Option(
        None,
        "--cards",
        help="Comma-separated card types to include: recognition,cloze,production,listening (default: all).",
    ),
    subdecks: bool = typer.Option(False, "--subdecks", help="Split tasks into Anki subdecks."),
    include_proper_nouns: bool = typer.Option(False, "--include-proper-nouns", help="Include proper_noun concepts."),
    url: str = typer.Option("http://127.0.0.1:8765", "--url", help="AnkiConnect endpoint URL."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview sync counts without modifying Anki."),
) -> None:
    from openl2.plugins.anki.ankiconnect import sync_package_to_ankiconnect
    from openl2.plugins.anki.export import build_level_anki_package

    try:
        package = build_level_anki_package(
            level_dir,
            l1=l1,
            limit=limit,
            task_ids=tuple(task) if task else None,
            model=model,
            no_llm=no_llm,
            cache_dir=None if no_cache else cache_dir,
            use_cache=not no_cache,
            tts_provider=tts,
            tts_voice=tts_voice,
            tts_cache_dir=tts_cache_dir,
            subdecks=subdecks,
            include_proper_nouns=include_proper_nouns,
            card_types=cards,
        )
        summary = sync_package_to_ankiconnect(package, url=url, dry_run=dry_run)
    except (ValueError, RuntimeError) as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    prefix = "[dry-run] " if summary.dry_run else ""
    typer.echo(
        f"{prefix}Synced {package.root_deck_name}: "
        f"{summary.notes_added} added, {summary.notes_updated} updated, "
        f"{summary.media_uploaded} media, {summary.decks_created} decks."
    )


@anki_app.command("export-templates", help="Export OpenL2 Anki HTML/CSS card templates to a directory.")
def anki_export_templates_command(
    output_dir: Path = typer.Argument(..., help="Directory to write style.css and front/back HTML templates."),
) -> None:
    from openl2.plugins.anki.templates import export_template_files

    written = export_template_files(output_dir)
    typer.echo(f"Wrote {len(written)} Anki template files to {output_dir}")


@book_app.command("render-task", help="Render one task as a self-study textbook and workbook unit.")
def book_render_task_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    task_id: str = typer.Argument(..., help="Fully qualified task id from tasks.yaml"),
    output: Path | None = typer.Option(None, "--out", "-o", help="Output path. Prints to stdout when omitted."),
    output_format: str = typer.Option(
        "markdown",
        "--format",
        help="Output format: markdown or html.",
    ),
    l1: str | None = typer.Option(
        None,
        "--l1",
        "--instruction-language",
        help="Learner L1 / instruction language for explanations, cloze hints, and prompts (e.g. en, fr, es, de).",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="OpenAI model name. Defaults to OPENL2_BOOK_MODEL, OPENL2_OPENAI_MODEL, or gpt-6-luna.",
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Render deterministically from task YAML without calling an LLM.",
    ),
    cache_dir: Path | None = typer.Option(
        Path(".openl2-book-cache"),
        "--cache-dir",
        help="Directory for caching generated unit JSON by content hash.",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass the disk cache and regenerate from the LLM.",
    ),
) -> None:
    from openl2.plugins.book.export import build_task_book_unit, render_task_book_text

    normalized_format = output_format.strip().lower()
    if normalized_format not in {"markdown", "html"}:
        typer.echo(f"Unsupported book output format: {output_format}")
        raise typer.Exit(2)

    try:
        unit = build_task_book_unit(
            level_dir,
            task_id,
            l1=l1,
            model=model,
            no_llm=no_llm,
            cache_dir=None if no_cache else cache_dir,
            use_cache=not no_cache,
        )
    except (ValueError, RuntimeError) as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    rendered = render_task_book_text(unit, output_format=normalized_format)
    if output is None:
        typer.echo(rendered, nl=False)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    cache_note = " (cached)" if unit.cached else ""
    typer.echo(f"Wrote {normalized_format} unit for {task_id} to {output}{cache_note}")


@book_app.command("render-level", help="Render an entire level as a multi-unit course book.")
def book_render_level_command(
    level_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Level directory"),
    output: Path | None = typer.Option(None, "--out", "-o", help="Output path. Prints to stdout when omitted."),
    output_format: str = typer.Option(
        "markdown",
        "--format",
        help="Output format: markdown or html.",
    ),
    l1: str | None = typer.Option(
        None,
        "--l1",
        "--instruction-language",
        help="Learner L1 / instruction language for explanations, cloze hints, and prompts (e.g. en, fr, es, de).",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="OpenAI model name. Defaults to OPENL2_BOOK_MODEL, OPENL2_OPENAI_MODEL, or gpt-6-luna.",
    ),
    no_llm: bool = typer.Option(
        False,
        "--no-llm",
        help="Render deterministically from task YAML without calling an LLM.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="Render only the first N tasks in tasks.yaml.",
    ),
    cache_dir: Path | None = typer.Option(
        Path(".openl2-book-cache"),
        "--cache-dir",
        help="Directory for caching generated unit JSON by content hash.",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass the disk cache and regenerate from the LLM.",
    ),
) -> None:
    from openl2.plugins.book.export import build_level_book, render_level_book_text

    normalized_format = output_format.strip().lower()
    if normalized_format not in {"markdown", "html"}:
        typer.echo(f"Unsupported book output format: {output_format}")
        raise typer.Exit(2)

    try:
        book = build_level_book(
            level_dir,
            l1=l1,
            model=model,
            no_llm=no_llm,
            limit=limit,
            cache_dir=None if no_cache else cache_dir,
            use_cache=not no_cache,
        )
    except (ValueError, RuntimeError) as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    rendered = render_level_book_text(book, output_format=normalized_format)
    if output is None:
        typer.echo(rendered, nl=False)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    typer.echo(f"Wrote {len(book.units)} {normalized_format} units to {output}")


@app.command(
    "validate",
    help=(
        "Validate a level or course. Runs the structural pipeline (schema, "
        "consistency, inventory, tasks, task_material). Fast, deterministic, suitable for "
        "pre-commit and CI. For client-executed semantic audits, use the separate "
        "`audit` command."
    ),
)
def validate_command(
    path: Path = typer.Argument(
        None,
        exists=False,
        file_okay=False,
        dir_okay=True,
        help="Level or course directory. Omit when using --list-rules.",
    ),
    only: str = typer.Option(
        "all",
        "--only",
        help="Structural subset: all, structure, consistency, inventory, tasks, task_material.",
    ),
    rule: list[str] = typer.Option(
        [],
        "--rule",
        help="Run/show only structural rules matching these names. Globs allowed. Repeatable.",
    ),
    exclude_rule: list[str] = typer.Option(
        [],
        "--exclude-rule",
        help="Drop structural rules matching these names. Globs allowed. Repeatable.",
    ),
    scope: str = typer.Option(
        "auto",
        "--scope",
        help=(
            "'all' (every level), 'focus' (just the level you pointed at), "
            "or a level slug. 'auto' = focus when path is a level dir, all "
            "when path is a course dir."
        ),
    ),
    list_rules: bool = typer.Option(
        False,
        "--list-rules",
        help="Print the validator registry and exit.",
    ),
    require_audit: bool = typer.Option(
        False,
        "--require-audit",
        help="Treat unchecked or stale task and vocab_pack semantic walkthrough audits as ERRORs.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Print per-rule progress.",
    ),
) -> None:
    if verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(name)s] %(message)s",
            force=True,
        )
    if list_rules:
        _print_validator_registry()
        raise typer.Exit(0)
    if path is None:
        typer.echo("validate requires a level or course path (or use --list-rules).")
        raise typer.Exit(2)
    if not path.exists() or not path.is_dir():
        typer.echo(f"Path is not a directory: {path}")
        raise typer.Exit(2)

    from .libraries import is_library_dir, library_concept_files, validate_library

    if is_library_dir(path):
        manifest, lib_issues = validate_library(path)
        if manifest is not None:
            files = library_concept_files(path)
            typer.echo(f"Library: {manifest.language}@{manifest.version}")
            typer.echo(f"Analyzer: {manifest.analyzer.provider}" + (f" ({manifest.analyzer.model})" if manifest.analyzer.model else ""))
            typer.echo(f"Shards: {len(files)}")
        if not lib_issues:
            typer.echo("\nNo issues found")
            raise typer.Exit(0)
        errors = sum(1 for item in lib_issues if item.severity == Severity.ERROR)
        warns = sum(1 for item in lib_issues if item.severity == Severity.WARN)
        typer.echo(f"\n{len(lib_issues)} issues: {errors} ERROR, {warns} WARN, 0 INFO\n")
        for item in lib_issues:
            typer.echo(f"[{item.severity}] {item.rule}\n  {item.location}\n  {item.message}")
        raise typer.Exit(1 if errors else 0)

    try:
        course_root = resolve_course_root(path)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(2)

    resolved_path = path.resolve()
    pointed_at_level = resolved_path != course_root

    # ── Structural pass ───────────────────────────────────────────────
    contexts, structural_issues = collect_course_validation_issues(course_root, only=only)

    focus_level: str | None = None
    if pointed_at_level:
        for ctx in contexts:
            if ctx.level_dir.resolve() == resolved_path:
                focus_level = ctx.level
                break

    issues = list(structural_issues)
    if only == "all" or require_audit:
        course_ws = CourseWorkspace(course_root, focus=focus_level) if focus_level else CourseWorkspace(course_root)
        issues.extend(audit_checks.load_issues(course_ws, include_overridden=False))
        issues.extend(
            audit_checks.audit_freshness_issues(
                course_ws,
                pending_severity=Severity.ERROR if require_audit else Severity.WARN,
            )
        )
    issues = sort_issues(issues)

    # ── Output filtering: --rule / --exclude-rule applied to merged ──
    if rule:
        issues = [i for i in issues if _any_match(i.rule, rule)]
    if exclude_rule:
        issues = [i for i in issues if not _any_match(i.rule, exclude_rule)]

    # ── Scope filter ─────────────────────────────────────────────────
    effective_scope = scope
    if effective_scope == "auto":
        effective_scope = "focus" if pointed_at_level else "all"
    if effective_scope == "focus":
        target = focus_level
        if target is not None:
            issues = [i for i in issues if i.level in ("", target)]
    elif effective_scope != "all":
        target = effective_scope.lower().strip()
        issues = [i for i in issues if i.level in ("", target)]

    # ── Report ───────────────────────────────────────────────────────
    if pointed_at_level and effective_scope == "focus":
        report_ctx = next((ctx for ctx in contexts if ctx.level == focus_level), contexts[0])
        emit_level_report(report_ctx, issues, only)
    else:
        emit_course_report(contexts, issues)

    if any(i.severity == Severity.ERROR for i in issues):
        raise typer.Exit(1)


# ── audit command ────────────────────────────────────────────────────


@app.command(
    "audit",
    help=("Export independently versioned semantic checks as JSON. Use --list to see check scopes and their rules."),
)
def audit_command(
    path: Path = typer.Argument(
        None,
        exists=False,
        file_okay=False,
        dir_okay=True,
        help="Level or course directory. Omit when using --list.",
    ),
    check_scope: str = typer.Argument(
        "task",
        help="Rule scope to export, such as concept, skill, task, level, or course.",
    ),
    scope: str = typer.Option(
        "auto",
        "--scope",
        help=(
            "'course'/'all' (every level), 'focus' (the level you pointed at), "
            "or a level slug. 'auto' selects focus for a level path and all levels otherwise."
        ),
    ),
    clear: bool = typer.Option(
        False,
        "--clear",
        help="Delete all persisted semantic check results for the course and exit.",
    ),
    list_scopes: bool = typer.Option(
        False,
        "--list",
        help="Print check scopes and their canonical rules, then exit.",
    ),
) -> None:
    if list_scopes:
        _print_check_registry()
        raise typer.Exit(0)
    if path is None or not path.exists() or not path.is_dir():
        typer.echo("audit requires an existing level or course directory (or use --list).")
        raise typer.Exit(2)

    try:
        course_root = resolve_course_root(path)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(2)
    resolved_path = path.resolve()
    focus_level = next(
        (ctx.level for ctx in resolve_course_contexts(course_root) if ctx.level_dir.resolve() == resolved_path),
        None,
    )
    course = CourseWorkspace(course_root, focus=focus_level) if focus_level else CourseWorkspace(course_root)
    effective_scope = "focus" if scope == "auto" and focus_level else "course" if scope == "auto" else scope
    levels, resolved_scope = resolve_scope(course, course.focus, effective_scope)
    rulebook = load_course_rulebook()
    known_scopes = {rulebook.scope_for_rule(rule.id) for rule in rulebook.rules}
    if check_scope not in known_scopes:
        typer.echo(f"Unknown check scope {check_scope!r}; expected one of {', '.join(sorted(known_scopes))}")
        raise typer.Exit(2)

    if clear:
        removed = audit_checks.clear_audit_state(course.course_dir)
        typer.echo(f"Cleared {len(removed)} audit state file(s).")
        return

    check_ids = audit_checks.check_ids_for_scope(course, check_scope, levels=levels)
    checks = audit_checks.prepare_audit_checks(course, check_ids)
    payload = {
        "course": str(course.course_dir),
        "level_scope": resolved_scope,
        "check_scope": check_scope,
        "checks": [check.model_dump(mode="json", exclude_none=True) for check in checks],
    }
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_check_registry() -> None:
    rulebook = load_course_rulebook()
    typer.echo("Client-executed semantic check scopes:")
    for scope in sorted({rulebook.scope_for_rule(rule.id) for rule in rulebook.rules}):
        typer.echo("")
        typer.echo(f"  {scope}")
        typer.echo(f"      rules: {', '.join(rule.id for rule in rulebook.rules_for_scope(scope))}")


def _any_match(rule_id: str, patterns: list[str]) -> bool:
    import fnmatch

    return any(fnmatch.fnmatchcase(rule_id, p) for p in patterns)


def _print_validator_registry() -> None:
    from ._import_all_validators import import_all_validators

    import_all_validators()
    if not REGISTRY.specs:
        typer.echo("(no validators registered)")
        return

    # Group by scope. A rule may belong to several scopes (e.g. "level"
    # and "course"), in which case it appears under each.
    by_scope: dict[str, list[str]] = {}
    for rule_id, spec in REGISTRY.specs.items():
        for scope in spec.scopes:
            by_scope.setdefault(scope, []).append(rule_id)

    typer.echo("Registered structural validators (grouped by scope):")
    typer.echo("(For client-executed semantic audits, run `openl2 audit --list`.)")
    for scope in sorted(by_scope):
        rule_ids = sorted(by_scope[scope])
        typer.echo("")
        typer.echo(f"[{scope}]  ({len(rule_ids)} rule{'s' if len(rule_ids) != 1 else ''})")
        for rule_id in rule_ids:
            spec = REGISTRY.specs[rule_id]
            langs = ",".join(spec.languages) if spec.languages else "all"
            typer.echo(f"  {rule_id}")
            typer.echo(f"      languages={langs}")
            if spec.description:
                typer.echo(f"      {spec.description}")


@jetway_app.command("login", help="Log in to Jetway for publishing via browser OAuth.")
def jetway_login_command(
    jetway_url: str | None = typer.Option(
        None,
        "--jetway-url",
        "--api-base-url",
        help="Jetway site URL. Falls back to JETWAY_URL, JETWAY_API_BASE_URL, or http://localhost:8000.",
    ),
) -> None:
    from openl2.plugins.jetway.auth import login

    resolved_api_base_url = _resolve_jetway_url(jetway_url)
    try:
        login(resolved_api_base_url, progress=typer.echo)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)


@jetway_app.command("publish", help="Publish a reusable Jetway course catalog entry.")
def publish_course_to_jetway_command(
    course_dir: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=False,
        dir_okay=True,
        help="Path to a course root or target-language track root",
    ),
    course_title: str | None = typer.Option(
        None,
        "--course-title",
        help="Course title in Jetway. Defaults to the authored course name.",
    ),
    jetway_url: str | None = typer.Option(
        None,
        "--jetway-url",
        "--api-base-url",
        help="Jetway site URL. Falls back to JETWAY_URL, JETWAY_API_BASE_URL, or http://localhost:8000.",
    ),
    token: str | None = typer.Option(
        None,
        "--token",
        help="Jetway API token. Falls back to JETWAY_API_TOKEN; OAuth login is used when omitted.",
    ),
    official: bool = typer.Option(False, "--official", help="Mark the course as official."),
    visibility: str = typer.Option(
        "public",
        "--visibility",
        help="Course visibility: private, unlisted, or public.",
    ),
    local_preview_through: str | None = typer.Option(
        None,
        "--local-preview-through",
        help="Publish through this level to a separate private localhost review course, retaining earlier levels.",
    ),
    isolate_preview_inventory: bool = typer.Option(
        False,
        "--isolate-preview-inventory",
        help="Isolate a private local preview by inventory hash. Requires --local-preview-through and --visibility private; task-only edits reuse the snapshot.",
    ),
) -> None:
    from openl2.plugins.jetway.sync import register_course_to_jetway

    try:
        result = register_course_to_jetway(
            course_dir,
            course_title=course_title,
            api_base_url=_resolve_jetway_url(jetway_url),
            token=token,
            official=official,
            visibility=visibility,
            progress=typer.echo,
            local_preview_through=local_preview_through,
            isolate_preview_inventory=isolate_preview_inventory,
        )
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)

    typer.echo(
        f"Registered course '{result.course_title}' (id={result.course_id}) "
        f"with {result.level_count} levels, {result.concept_count} Concepts, "
        f"and {result.lesson_count} Jetway lessons"
        + (f" ({result.lesson_introduction_count} lesson introductions)" if result.lesson_introduction_count else "")
    )
    if result.course_url:
        typer.echo(f"Course URL: {result.course_url}")


VALIDATION_SUBSETS = ("all", "structure", "consistency", "inventory", "tasks", "task_material")


def _selected_subsets(only: str) -> set[str]:
    if only not in VALIDATION_SUBSETS:
        raise typer.BadParameter(f"--only must be one of: {', '.join(VALIDATION_SUBSETS)}")
    if only == "all":
        return {"structure", "consistency", "inventory", "tasks", "task_material"}
    return {only}


def _collect_inventory_issues(context: LevelContext) -> list[ValidationIssue]:
    target_inventory_path = resolve_course_root(context.level_dir) / "concepts.yaml"
    try:
        load_inventory(target_inventory_path).compile()
    except (ValueError, FileNotFoundError) as exc:
        return [
            ValidationIssue(
                severity=Severity.ERROR,
                rule="target-inventory",
                location=str(target_inventory_path),
                message=str(exc),
                level=context.level,
            )
        ]
    return []


def collect_level_validation_issues(
    level_dir: Path,
    only: str,
    override_path: Path | None = None,
) -> tuple[LevelContext, list[ValidationIssue], None]:
    del override_path
    context = resolve_level_context(level_dir)
    return context, _validate_level(context, only), None


def _validate_level(context: LevelContext, only: str) -> list[ValidationIssue]:
    subsets = _selected_subsets(only)

    issues: list[ValidationIssue] = []
    if "structure" in subsets:
        issues.extend(validate_structure(context))
    if "consistency" in subsets:
        issues.extend(validate_consistency(context))
    if "inventory" in subsets:
        issues.extend(_collect_inventory_issues(context))
    if "tasks" in subsets or "task_material" in subsets:
        issues.extend(validate_task_files(context))

    return sort_issues(issues)


def collect_course_validation_issues(
    course_dir: Path,
    override_path: Path | None = None,
    *,
    only: str = "all",
) -> tuple[tuple[LevelContext, ...], list[ValidationIssue]]:
    del override_path
    contexts = resolve_course_contexts(course_dir)

    issues: list[ValidationIssue] = []
    for context in contexts:
        issues.extend(_validate_level(context, only))
    if only in ("all", "consistency"):
        issues.extend(validate_level_duplicates_across_course(contexts))
    if only in ("all", "tasks"):
        issues.extend(run_validators(CourseWorkspace(course_dir)))

    return contexts, sort_issues(issues)


def run_level_validation(
    level_dir: Path,
    only: str,
    override_path: Path | None = None,
) -> None:
    del override_path
    context, issues, _ = collect_level_validation_issues(
        level_dir,
        only,
    )

    emit_level_report(context, issues, only)

    if any(issue.severity == Severity.ERROR for issue in issues):
        raise typer.Exit(1)


def run_course_validation(
    course_dir: Path,
    override_path: Path | None = None,
) -> None:
    del override_path
    contexts, issues = collect_course_validation_issues(course_dir)

    emit_course_report(contexts, issues)

    if any(issue.severity == Severity.ERROR for issue in issues):
        raise typer.Exit(1)


def emit_level_report(context: LevelContext, issues: list[ValidationIssue], only: str) -> None:
    typer.echo(f"Level: {context.level_dir}")
    typer.echo(f"Validation: {only}")
    typer.echo("")

    issues, coverage = split_linguistic_coverage(issues)
    if coverage.unchecked_text_count:
        typer.echo(f"Linguistic coverage: {coverage.unchecked_text_count} text fields have incomplete automatic language checks "
                   f"across {coverage.affected_task_count} tasks (independent of validation and review).")
        for group in coverage.groups:
            typer.echo(f"  {group.reason}: {group.text_count} fields")
        typer.echo("Inspect a material annotation or the task-derivation-unchecked MCP detail group for exact reasons.")
        typer.echo("")
    if not issues:
        typer.echo("No issues found")
        return

    counts = Counter(issue.severity for issue in issues)
    typer.echo(
        f"{len(issues)} issues: {counts.get(Severity.ERROR, 0)} ERROR, {counts.get(Severity.WARN, 0)} WARN, {counts.get(Severity.INFO, 0)} INFO"
    )
    typer.echo("")
    for issue in issues:
        _emit_issue(issue)


def emit_course_report(contexts: tuple[LevelContext, ...], issues: list[ValidationIssue]) -> None:
    anchor = contexts[0]
    levels = ", ".join(context.level.upper() for context in contexts)

    typer.echo(f"Course: {anchor.framework}/{anchor.language}")
    typer.echo(f"Levels: {levels}")
    typer.echo("")

    issues, coverage = split_linguistic_coverage(issues)
    if coverage.unchecked_text_count:
        typer.echo(f"Linguistic coverage: {coverage.unchecked_text_count} text fields have incomplete automatic language checks "
                   f"across {coverage.affected_task_count} tasks (independent of validation and review).")
        for group in coverage.groups:
            typer.echo(f"  {group.reason}: {group.text_count} fields")
        typer.echo("Inspect a material annotation or the task-derivation-unchecked MCP detail group for exact reasons.")
        typer.echo("")
    if not issues:
        typer.echo("No issues found")
        return

    counts = Counter(issue.severity for issue in issues)
    typer.echo(
        f"{len(issues)} issues: {counts.get(Severity.ERROR, 0)} ERROR, {counts.get(Severity.WARN, 0)} WARN, {counts.get(Severity.INFO, 0)} INFO"
    )
    typer.echo("")
    for issue in issues:
        _emit_issue(issue)


def _emit_issue(issue: ValidationIssue) -> None:
    finding = describe_finding(issue)
    typer.echo(f"[{finding.severity}] {finding.title}")
    if finding.breadcrumbs:
        typer.echo("  " + " › ".join(finding.breadcrumbs))
    typer.echo("  " + finding.explanation)
    typer.echo(f"  Code: {finding.code}")
    for line in issue.format_recommendations():
        typer.echo(line)


@inventory_app.command("show")
def inventory_show(path: Path, inbox: bool = False) -> None:
    """Print level-local inventory, or the whole track when passed its root."""
    root = resolve_course_root(path)
    source = load_inventory(root / "concepts.yaml")
    placed = teaching_placements(root, source)
    inventory = source.compile()
    level = path.resolve().name if path.resolve() != root.resolve() else None
    for group in inventory.concept_sets:
        if level and group.level != level:
            continue
        refs = [f"concept:{key}" for key in group.concepts if not inbox or f"concept:{key}" not in placed]
        if inbox and group.support_only:
            continue
        if not inbox:
            provider = inspect_provider(inventory, group.key)
            typer.echo(f"{group.level or 'unassigned'}/{group.name}: {len(refs)} owned Concepts; "
                       f"{len(provider.references)} references; {len(provider.selections)} selections; "
                       f"{len(provider.templates)} templates; {provider.resolved_option_count} resolved options")
            for selection in provider.selections:
                typer.echo("  selects " + selection.model_dump_json(exclude_none=True, exclude_defaults=True))
            for template in provider.templates:
                typer.echo("  template " + template.model_dump_json(exclude_none=True))
        else:
            typer.echo(f"{group.level or 'unassigned'}/{group.name}: {len(refs)} Concepts")
        for ref in refs:
            typer.echo(f"  {ref}")
    typer.echo(course_authoring_content_hash(root))


@inventory_app.command("inbox")
def inventory_inbox(path: Path) -> None:
    """Show Concepts without an explicit Core teaching placement."""
    inventory_show(path, inbox=True)


@inventory_app.command("migrate")
def inventory_migrate(path: Path, apply: bool = typer.Option(False, "--apply")) -> None:
    """Preview legacy inventory migration; --apply writes through a typed operation."""
    root = resolve_course_root(path)
    workspace = CourseWorkspace(root)
    operation = MigrateLevelInventoryOp(expected_content_hash=course_authoring_content_hash(root))
    if apply:
        result = workspace.apply(operation)
        typer.echo(str(result))
    else:
        proposed = plan_level_migration(root, load_inventory(root / "concepts.yaml")).compile()
        homes: dict[str, set[str]] = {}
        for group in proposed.concept_sets:
            homes.setdefault(group.level or "unassigned", set()).update(group.concepts)
        for level, concepts in homes.items():
            typer.echo(f"{level}: {len(concepts)} Concepts")
        typer.echo("Migration uses first teaching placement; unresolved Concepts remain in concepts.unassigned.yaml. Use --apply to write.")


@inventory_app.command("move")
def inventory_move(path: Path, concept: list[str] = typer.Option(..., "--concept"),
                   to_level: str = typer.Option(..., "--to-level"),
                   expected_content_hash: str = typer.Option(..., "--expected-content-hash")) -> None:
    """Move Concept definitions, preserving their identities and references."""
    workspace = CourseWorkspace(resolve_course_root(path))
    typer.echo(str(workspace.apply(MoveInventoryConceptsOp(expected_content_hash, tuple(concept), to_level))))


@app.command("exercise-source")
def set_exercise_source(
    path: Path, source: str,
    expected_content_hash: str = typer.Option(..., "--expected-content-hash"),
) -> None:
    """Choose course or runtime exercises without discarding existing material."""
    workspace = CourseWorkspace(resolve_course_root(path))
    typer.echo(str(workspace.apply(SetExerciseSourceOp(expected_content_hash, source))))


@inventory_app.command("providers")
def inventory_providers(path: Path, name: str, offset: int = 0, limit: int = 50) -> None:
    """Inspect a bounded page of provider options and their constraints as JSON."""
    if offset < 0 or not 1 <= limit <= 200:
        raise typer.BadParameter("Use offset >= 0 and limit between 1 and 200")
    root = resolve_course_root(path)
    inventory = load_inventory(root / "concepts.yaml").compile()
    typer.echo(inspect_provider(inventory, name, level=path.name if path.resolve() != root else None,
                               offset=offset, limit=limit).model_dump_json(indent=2))


@level_app.command("target-load")
def level_target_load(path: Path) -> None:
    """Report new, review and joint targets using the same calculation as validation."""
    context = resolve_level_context(path)
    sources = LevelRepository(context.level_dir).load_level_tasks().tasks
    loads = lesson_target_loads(sources, inventory=context.target_inventory, prior_refs=prior_level_target_refs(path))
    typer.echo(json.dumps({key: {"new_target_count": load.new_target_count, "review_target_count": load.review_target_count,
                               **load.model_dump(mode="json")} for key, load in loads.items()}, indent=2))


@level_app.command("composition")
def level_composition(path: Path, require_connected: bool = False, task: list[str] = typer.Option(None, "--task")) -> None:
    """Inspect saved source roots with saved/corrected language analysis; never write."""
    rows = check_course_composition(path, task_ids=set(task) if task else None)
    typer.echo(json.dumps(rows, indent=2))
    if require_connected and any(row["state"] != "connected" for row in rows):
        raise typer.Exit(1)


def _reviewed_pack_background(context: LevelContext) -> set[tuple[str, str, int, int, str]]:
    """Recover exact spans only from current, explicit reviews of open packs."""
    if context.validation_closure != OPEN_CLOSURE:
        return set()
    course = CourseWorkspace(resolve_course_root(context.level_dir), focus=context.level)
    counts = {row["check_id"]: row.get("reviewed_background_count") for row in audit_checks.load_check_records(course.course_dir)}
    ids = [
        key for key in audit_checks.check_ids_for_scope(course, "vocab_pack", levels=[context.level])
        if counts.get(key)
    ]
    reviewed = set()
    for check in audit_checks.prepare_audit_checks(course, ids):
        spans = check.content.context.get("open_background", ())
        if check.status == "clean" and len(spans) == counts[check.check_id]:
            reviewed.update(
                (check.check_id, span["material"], span["start"], span["end"], span["text"]) for span in spans
            )
    return reviewed


@level_app.command("check-pack-annotations")
def level_check_pack_annotations(path: Path) -> None:
    """Check each optional vocabulary exercise against saved linguistic evidence."""
    context = resolve_level_context(path)
    store = AnalysisStore(resolve_course_root(path))
    grammar = PreparationSession(context.target_inventory, context.level).matcher
    reviewed = _reviewed_pack_background(context)
    checked = failed = background = 0
    for pack in LevelRepository(context.level_dir).load_level_vocab_packs().packs:
        check_id = audit_checks.vocab_pack_check_id(context.level, pack.pack_id)
        for index, exercise in enumerate(pack.document.exercises, 1):
            checked += 1
            label = f"{pack.pack_id}/{exercise.id or index}"
            pair = resolve_task_material_text_fields(exercise.text, exercise.annotated_text, context=label)
            problems = [error.message for error in pair.errors]
            if not pair.annotated_text:
                problems.append("Missing annotation")
            if not problems:
                address = TextLocation.for_pack(context.level, pack.pack_id, exercise.id) if exercise.id else None
                facts = store.resolve(context.language, pair.plain_text, address, legacy=exercise.analysis)
                problems.extend(facts.diagnostics)
                if facts.analysis:
                    result = validate_annotation(
                        context.target_inventory, pair.annotated_text,
                        validation_closure=context.validation_closure, level=context.level,
                        analysis=facts.analysis, concept_occurrences=tuple(exercise.concept_occurrences),
                        _matcher=grammar.with_analyzer(TextAnalyzer(context.language, [facts.analysis])),
                    )
                    for issue in result.issues:
                        key = (check_id, exercise.id, issue.start, issue.end, issue.message)
                        if issue.code == "uncovered_text" and key in reviewed:
                            background += 1
                        else:
                            problems.append(f"{issue.code} {issue.message}")
                    problems.extend(result.unchecked)
            if problems:
                failed += 1
                typer.echo(f"{label}  {pair.plain_text}")
                for problem in problems:
                    typer.echo(f"  {problem}")
    if background:
        noun = "span" if background == 1 else "spans"
        typer.echo(f"{background} incidental {noun} covered by current open-course reviews.")
    typer.echo(f"Checked {checked} vocabulary exercises. {failed} need review.")
    if failed:
        raise typer.Exit(1)


@level_app.command("annotation-candidates")
def level_annotation_candidates(path: Path, address_file: Path, offset: int = 0, limit: int = 20) -> None:
    """Inspect candidates using the same saved language analysis and teaching context as MCP. Select/review through MCP."""
    if offset < 0 or not 1 <= limit <= 50:
        raise typer.BadParameter("Use offset >= 0 and limit between 1 and 50")
    course = CourseWorkspace.from_level(path)
    address = TextLocation.model_validate_json(address_file.read_text())
    if address.level != course.focus:
        raise typer.BadParameter("Address level differs from level directory")
    material = text_context(course, address)
    context = course.focus_view.context()
    proposals = propose_annotations(context.target_inventory, material.text,
        validation_closure=context.validation_closure, level=address.level, analysis=material.linguistic_analysis.analysis,
        prepared=material.available_concept_refs | material.presentation_target_refs, required=material.presentation_target_refs,
        previously_taught=material.available_concept_refs, concept_occurrences=material.occurrences)
    if material.linguistic_analysis.source == "stale":
        reject_stale_analysis(proposals)
    total = len(proposals.candidates)
    proposals.candidates = proposals.candidates[offset:offset + limit]
    store = AnalysisStore(course.course_dir)
    selected = store.selection(address)
    check = audit_checks.prepare_audit_check(course, audit_checks.task_check_id(address.level, address.task_id))
    typer.echo(json.dumps({"linguistic_analysis": material.linguistic_analysis.model_dump(mode="json"),
        "text_location": address.model_dump(mode="json"),
        "available_concept_refs": sorted(material.available_concept_refs),
        "presentation_target_refs": sorted(material.presentation_target_refs),
        "facts": material.linguistic_analysis.model_dump(mode="json"),  # Compatibility field.
        "authored_annotation": material.content.get(address.field),
        "selected": selected.model_dump(mode="json") if selected else None,
        "selection_receipt_current": bool(selected and selected.text == material.text and selected.annotated_text == material.content.get(address.field) and selected.analysis_revision == material.linguistic_analysis.revision),
        "review_status": check.status, "review_revision": check.revision,
        "candidate_count": total, "returned_candidate_count": len(proposals.candidates), "offset": offset, "next_offset": offset + limit if offset + limit < total else None,
        "proposals": proposals.model_dump(mode="json")}, indent=2))


def _review_scope(path: Path) -> tuple[CourseWorkspace, list[str] | None]:
    root = resolve_course_root(path)
    course = CourseWorkspace(root, cache_contexts=True)
    if path.resolve() == root.resolve():
        return course, None
    for level in course.level_names:
        if course.level(level).level_dir.resolve() == path.resolve():
            return course, [level]
    raise typer.BadParameter("Choose a course track or level directory.")


def _practice_sources(repo: LevelRepository, owner: str | None):
    # Look at the order files first so an edit to one pack needn't parse every task.
    if owner is None or owner in repo.load_task_order().tasks:
        for task in repo.load_level_tasks().tasks:
            if owner is None or owner == task.task_id:
                yield "task", task.task_id, task.document
    if owner is None or owner in repo.load_vocab_pack_order().vocab_packs:
        for pack in repo.load_level_vocab_packs().packs:
            if owner is None or owner == pack.pack_id:
                yield "vocab_pack", pack.pack_id, pack.document


def _practice_columns(coverage: PracticeCoverage, ref: str) -> tuple[str, ...]:
    choice = coverage.selected.get(ref)
    key = prompt = answer = span = origin = alternatives = ""
    review = []
    # A walkthrough may fall back to showing a presentation. Keep those out
    # of the practice columns so a model alone never looks like retrieval.
    if choice and choice[0].type == "utterance":
        _, key, example = choice
        prompt, answer = example.prompt, example.answer
        span, origin = example.blank_source, example.source
        alternatives = " | ".join(coverage.alternatives(example))
        if example.whole_response:
            review.append("whole response")
        if example.written_cue:
            review.append("possible spelling cue")
    if ref in coverage.earlier_models and coverage.intros.get(ref):
        review.append("earlier model")
    return key, prompt, answer, span, origin, alternatives, ", ".join(review)


def _shared_practice_rows(examples: list[tuple[str, str, str]]):
    """Group the selected blanks only, preserving each first spelling and owner order."""
    def key(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())

    groups: dict[str, list[tuple[str, str, str]]] = {}
    for prompt, answer, owner in examples:
        if prompt and answer:
            groups.setdefault(key(prompt), []).append((prompt, answer, owner))
    rows = []
    for items in groups.values():
        answers: dict[str, str] = {}
        for _, answer, _ in items:
            answers.setdefault(key(answer), answer)
        if len(answers) > 1:
            owners = dict.fromkeys(owner for _, _, owner in items)
            rows.append((items[0][0], len(answers), " | ".join(answers.values()), " | ".join(owners)))
    return sorted(rows, key=lambda row: -row[1])


@course_app.command("practice")
@build_session
def course_practice_command(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Course track or level directory.")],
    owner: Annotated[str | None, typer.Option("--id", help="Select one task or vocabulary pack by its full ID.")] = None,
    gaps_only: Annotated[bool, typer.Option("--gaps", help="Show only gaps and exit 1 if any are found.")] = False,
    shared_prompts: Annotated[bool, typer.Option("--shared-prompts", help="Group selected prompts that take different answers across the selected tasks and packs.")] = False,
) -> None:
    """List the cloze selected for each target in the walkthrough as TSV."""
    if gaps_only and shared_prompts:
        raise typer.BadParameter("Choose either --gaps or --shared-prompts.")
    course, levels = _review_scope(path)
    inventory = course.focus_view.context().target_inventory
    store = AnalysisStore(course.course_dir)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    examples: list[tuple[str, str, str]] = []
    if shared_prompts:
        writer.writerow(("prompt", "distinct_answers", "answers", "owners"))
    else:
        writer.writerow(("level", "kind", "owner", "ref", "target", "intros", "practice", "transfers",
                         "exercise", "prompt", "answer", "span", "source", "alternatives", "review", "gaps"))
    checked = missing = 0
    found = False
    for level in levels or course.level_names:
        repo = course.level(level).repository()
        for kind, name, document in _practice_sources(repo, owner):
            found = True
            targets = audit_checks.walkthrough_targets(document, inventory)
            exercises = document.exercises
            context = build_exercise_preview_context(
                targets, exercises, inventory=inventory, analysis_store=store, level=level,
                task_id=name if kind == "task" else "", pack_id=name if kind == "vocab_pack" else "",
            )
            coverage = practice_coverage(exercises, context)
            for ref, target in context.focus_targets.items():
                gaps = coverage.gaps(ref)
                checked += 1
                missing += bool(gaps)
                if gaps_only and not gaps:
                    continue
                if shared_prompts:
                    choice = coverage.selected.get(ref)
                    if choice and choice[0].type == "utterance":
                        examples.append((choice[2].prompt, choice[2].answer, name))
                    continue
                writer.writerow((
                    level, kind, name, ref, target.get("text"), coverage.intros.get(ref, 0),
                    coverage.utterances.get(ref, 0), coverage.transfers.get(ref, 0),
                    *_practice_columns(coverage, ref), ", ".join(gaps),
                ))
    if owner is not None and not found:
        raise typer.BadParameter(f"No task or vocabulary pack has the ID {owner!r} in this scope.", param_hint="--id")
    if shared_prompts:
        writer.writerows(_shared_practice_rows(examples))
    noun = "target" if checked == 1 else "targets"
    typer.echo(f"Checked {checked} {noun} for authored practice. Gaps found for {missing}.", err=True)
    if missing and gaps_only:
        raise typer.Exit(1)


@course_app.command("word-senses")
def course_word_senses_command(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Course track or level directory.")],
    word: Annotated[list[str] | None, typer.Option("--word", help="Select a surface form, ignoring case. Repeat for others.")] = None,
    include_single: Annotated[bool, typer.Option("--all", help="Also show forms with one meaning or split.")] = False,
    boundaries: Annotated[bool, typer.Option("--boundaries", help="Compare adjacent annotations split differently across examples (2–8 characters, or use --word).")] = False,
) -> None:
    """Compare annotations where one spelling has several lexical meanings. Output TSV."""
    try:
        course, levels = _review_scope(path)
        missing = review_word_senses(
            course, levels, sys.stdout, sys.stderr, words=word or (), include_single=include_single, boundaries=boundaries
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    if missing:
        raise typer.Exit(1)


@course_app.command("word-forms")
def course_word_forms_command(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Course track or level directory.")],
    pos: Annotated[list[str] | None, typer.Option("--pos", help="Select a part of speech, e.g. VERB. Repeat for others.")] = None,
    word: Annotated[list[str] | None, typer.Option("--word", help="Select a surface form, ignoring case. Repeat for others.")] = None,
    boundaries: Annotated[bool, typer.Option("--boundaries", help="Inspect split words and attached punctuation in space-delimited text.")] = False,
    all_examples: Annotated[bool, typer.Option("--all-examples", help="Show all occurrences instead of one per reading.")] = False,
) -> None:
    """Compare selected linguistic analyses in tasks and vocabulary packs as TSV."""
    course, levels = _review_scope(path)
    missing = review_word_forms(
        course, levels, sys.stdout, sys.stderr, pos=pos or (), words=word or (), boundaries=boundaries, all_examples=all_examples
    )
    if missing:
        raise typer.Exit(1)


@course_app.command("progress")
def course_progress_command(path: Path, json_output: bool = typer.Option(False, "--json")) -> None:
    """Show scheduled targets and compiler-verified teaching, separately from review."""
    progress = course_progress(CourseWorkspace(path, cache_contexts=True))
    if json_output:
        typer.echo(progress.model_dump_json(indent=2))
        return
    typer.echo(f"{progress.counts.inventory_count} inventory Concepts · {progress.counts.scheduled_target_count} scheduled targets · {progress.counts.unscheduled_inventory_count} not scheduled")
    for level in progress.levels:
        typer.echo(f"{level.level.upper()}: {level.state.replace('_', ' ')} · {level.task_count} tasks · {level.lesson_count} lessons · {level.counts.new_target_count} new targets · {level.counts.cumulative_target_count} cumulative targets · {level.counts.available_target_count} available in the teaching plan")


@app.command("analyze-text")
def analyze_text_command(
    path: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Course or level directory"),
    text: str = typer.Argument(..., help="Target-language text to profile"),
    analyzer: str = typer.Option("auto", "--analyzer", help="Analyzer backend: auto, udpipe, spacy, openai"),
    allow_openai: bool = typer.Option(False, "--allow-openai", help="Allow OpenAI fallback when no local parser is configured"),
    json_output: bool = typer.Option(False, "--json", help="Print full JSON report"),
    html_output: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML analysis report to this path"),
) -> None:
    """Profile raw text against a course inventory using open-world UD v2 matching."""
    course_root = resolve_course_root(path)
    level = None
    try:
        level_ctx = resolve_level_context(path)
        level = level_ctx.level
        inventory = level_ctx.target_inventory
    except ValueError:
        contexts = resolve_course_contexts(path)
        inventory = contexts[-1].target_inventory if contexts else load_inventory(course_root).compile()
    store = AnalysisStore(course_root)
    saved = store.resolve(inventory.language, text).analysis
    if saved is not None and analyzer == "auto":
        analysis = saved
    else:
        preview = analyze_text_provider(inventory.language, text, analyzer=analyzer, allow_openai=allow_openai)
        if preview.analysis is None:
            typer.echo("Could not analyze text: " + "; ".join(preview.diagnostics))
            raise typer.Exit(1)
        analysis = preview.analysis
    report = analyze_passage(inventory, analysis, level=level)
    if html_output is not None:
        from .site import render_analysis_report_html

        all_ctxs = resolve_course_contexts(course_root)
        top_inv = all_ctxs[-1].target_inventory if all_ctxs else inventory
        level_reports = [
            (ctx.level, analyze_passage(top_inv, analysis, level=ctx.level))
            for ctx in all_ctxs
        ] if len(all_ctxs) > 1 else None
        html_output.parent.mkdir(parents=True, exist_ok=True)
        html_output.write_text(
            render_analysis_report_html(
                report,
                analysis=analysis,
                inventory=top_inv,
                level_reports=level_reports,
                default_view=level or ("by-level" if level_reports else None),
            ),
            encoding="utf-8",
        )
        typer.echo(f"Wrote HTML analysis report to {html_output.resolve()}")
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return
    prep_str = (
        f" · prepared ({level}): {report.prepared_token_count}/{report.content_token_count} ({report.prepared_coverage * 100:.1f}%)"
        if report.prepared_coverage is not None and level
        else ""
    )
    typer.echo(
        f"Recognized: {report.matched_token_count}/{report.content_token_count} ({report.lexical_coverage * 100:.1f}%)"
        f"{prep_str} · grammar-only tokens: {report.grammar_only_token_count}"
        f" · skills: {len(report.matched_skills)} · chunks: {len(report.matched_chunks)}"
        f" · unexplained core edges: {len(report.unexplained_core_edges)}"
    )
    if report.lexical_by_level:
        typer.echo(f"Lexical by level: {report.lexical_by_level}")
    if report.skills_by_level:
        typer.echo(f"Skills by level: {report.skills_by_level}")
    if report.unmatched_tokens:
        typer.echo("Unmatched tokens: " + ", ".join(t.text for t in report.unmatched_tokens))
    if report.polysemous_tokens:
        typer.echo("Polysemous tokens: " + ", ".join(f"{t.text} ({len(t.candidate_refs)})" for t in report.polysemous_tokens))
    for edge in report.unexplained_core_edges:
        typer.echo(f"  - {edge.message}")


@app.command("analyze-passages")
def analyze_passages_command(
    path: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Course, level, or language library directory"),
    passages_path: Path = typer.Argument(..., exists=True, help="Passage file (.json, .md, .txt) or directory of passages"),
    analyzer: str = typer.Option("auto", "--analyzer", help="Analyzer backend: auto, stanza, udpipe, spacy, openai"),
    analysis_jsonl: Annotated[Path | None, typer.Option(
        "--analysis-jsonl", exists=True, dir_okay=False,
        help="Exact-sentence analysis overrides, one LinguisticAnalysis JSON record per line",
    )] = None,
    allow_openai: bool = typer.Option(False, "--allow-openai", help="Allow OpenAI fallback when no local parser is configured"),
    top: int = typer.Option(15, "--top", min=1, help="Number of top missing lemmas and unexplained edge patterns to show"),
    json_output: bool = typer.Option(False, "--json", help="Print full JSON corpus report"),
    html_output: Path | None = typer.Option(None, "--html", help="Write a self-contained HTML corpus report to this path"),
) -> None:
    """Analyze a file or directory of passages against a course or language library and print coverage & gap stats."""
    from .analyzers import get_analyzer
    from .libraries import is_library_dir, load_library

    passages = load_passages_from_path(passages_path)
    if not passages:
        typer.echo(f"No passages found in {passages_path}")
        raise typer.Exit(1)

    overrides: dict[str, LinguisticAnalysis] = {}
    if analysis_jsonl is not None:
        sentences = {sentence for passage in passages for sentence in passage.sentences}
        for line_number, line in enumerate(analysis_jsonl.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                analysis = LinguisticAnalysis.model_validate_json(line)
            except ValidationError as exc:
                raise typer.BadParameter(f"Line {line_number}: {exc}", param_hint="--analysis-jsonl") from exc
            if analysis.text not in sentences:
                raise typer.BadParameter(f"Line {line_number}: no exact sentence match", param_hint="--analysis-jsonl")
            if analysis.text in overrides:
                raise typer.BadParameter(f"Line {line_number}: duplicate sentence", param_hint="--analysis-jsonl")
            overrides[analysis.text] = analysis

    library_analyzer_fn = None
    if is_library_dir(path):
        lib_manifest, lib_source = load_library(path)
        inventory = lib_source.compile()
        level = None
        store = None
        if analyzer == "auto":
            library_analyzer_fn = get_analyzer(lib_manifest.language, lib_manifest.analyzer)
    else:
        course_root = resolve_course_root(path)
        level = None
        inventory = None
        try:
            level_ctx = resolve_level_context(path)
            level = level_ctx.level
            inventory = level_ctx.target_inventory
        except ValueError:
            contexts = resolve_course_contexts(path)
            inventory = contexts[-1].target_inventory if contexts else load_inventory(course_root).compile()
        store = AnalysisStore(course_root)

    analysis_cache: dict[str, object] = {}

    def _analyze_sentence(sentence: str):
        if sentence in overrides:
            return overrides[sentence]
        if sentence in analysis_cache:
            return analysis_cache[sentence]
        saved = store.resolve(inventory.language, sentence).analysis if store is not None else None
        if saved is not None and analyzer == "auto":
            analysis_cache[sentence] = saved
            return saved
        if library_analyzer_fn is not None:
            result = library_analyzer_fn([sentence])[0]
            analysis_cache[sentence] = result
            return result
        preview = analyze_text_provider(inventory.language, sentence, analyzer=analyzer, allow_openai=allow_openai)
        analysis_cache[sentence] = preview.analysis
        return preview.analysis

    report = analyze_passage_corpus(inventory, passages, _analyze_sentence, level=level, top_n=top)
    if html_output is not None:
        from .site import render_corpus_report_html

        html_output.parent.mkdir(parents=True, exist_ok=True)
        html_output.write_text(render_corpus_report_html(report), encoding="utf-8")
        typer.echo(f"Wrote HTML corpus report to {html_output.resolve()}")
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return

    lvl_label = level.upper() if level else "ALL LEVELS"
    prep_str = (
        f" · prepared ({lvl_label}): {report.prepared_token_count}/{report.content_token_count} ({report.prepared_coverage * 100:.1f}%)"
        if report.prepared_coverage is not None
        else ""
    )
    typer.echo(
        f"Corpus ({report.passage_count} passages, {report.sentence_count} sentences, target={lvl_label}):\n"
        f"  Recognized: {report.matched_token_count}/{report.content_token_count} ({report.lexical_coverage * 100:.1f}%)"
        f"{prep_str}\n"
        f"  Grammar-only tokens: {report.grammar_only_token_count}\n"
        f"  Sentence 0-edge closure: {report.closed_sentence_count}/{report.sentence_count} ({report.sentence_closure_rate * 100:.1f}%)"
        f" · skills: {report.total_matched_skills} · chunks: {report.total_matched_chunks}"
        f" · unexplained core edges: {report.total_unexplained_core_edges}"
    )
    if report.lexical_by_level:
        typer.echo(f"  Lexical by level: {report.lexical_by_level}")
    if report.skills_by_level:
        typer.echo(f"  Skills by level:  {report.skills_by_level}")

    typer.echo("\nPer-passage summary:")
    header = f"  {'Passage':<24} {'Sents':>5} {'Recognized':>10} {'Prepared':>9} {'0-Edge':>9} {'Skills':>6} {'Edges':>6}"
    typer.echo(header)
    typer.echo("  " + "-" * (len(header) - 2))
    for p in report.passages:
        prep_cell = f"{p.prepared_coverage * 100:6.1f}%" if p.prepared_coverage is not None else "    -  "
        typer.echo(
            f"  {p.name[:24]:<24} {p.sentence_count:>5} {p.lexical_coverage * 100:9.1f}% {prep_cell:>9}"
            f" {p.sentence_closure_rate * 100:8.1f}% {p.matched_skill_count:>6} {p.unexplained_core_edge_count:>6}"
        )

    if report.top_missing_lemmas:
        typer.echo(f"\nTop {len(report.top_missing_lemmas)} missing lemmas (not in inventory):")
        for item in report.top_missing_lemmas:
            pos_str = f" ({item.pos})" if item.pos else ""
            ex_str = f" — {', '.join(item.examples)}" if item.examples else ""
            typer.echo(f"  {item.count:4d}  {item.lemma}{pos_str}{ex_str}")

    if report.top_later_level_lemmas:
        typer.echo(f"\nTop {len(report.top_later_level_lemmas)} later-level lemmas (taught after {lvl_label}):")
        for item in report.top_later_level_lemmas:
            pos_str = f" ({item.pos})" if item.pos else ""
            ex_str = f" — {', '.join(item.examples)}" if item.examples else ""
            typer.echo(f"  {item.count:4d}  {item.lemma}{pos_str}{ex_str}")

    if report.top_unexplained_edges:
        typer.echo(f"\nTop {len(report.top_unexplained_edges)} unexplained core UD edge patterns:")
        for item in report.top_unexplained_edges:
            ex_str = f"  e.g. {', '.join(item.examples)}" if item.examples else ""
            typer.echo(f"  {item.count:4d}  {item.pattern:<28}{ex_str}")


@app.command("estimate-level")
def estimate_level_command(
    course_dir: Path = typer.Argument(..., help="Course directory (e.g. courses/cefr/de, courses/jlpt, courses/hsk)."),
    input_path: Path = typer.Argument(..., help="Text file (.txt) or JSON transcript cues file (.json)."),
    scale: str | None = typer.Option(None, "--scale", help="Optional target framework scale for mapping the 0–100 score (e.g. cefr, jlpt, hsk)."),
    window_size: int = typer.Option(10, "--window-size", help="Sentences per sliding window."),
    stride: int = typer.Option(5, "--stride", help="Sentence stride between sliding windows."),
    no_wordfreq: bool = typer.Option(False, "--no-wordfreq", help="Disable optional wordfreq Zipf features."),
    json_output: bool = typer.Option(False, "--json", help="Emit full DifficultyProfile JSON."),
) -> None:
    """Estimate sliding-window 0–100 textual difficulty and mapped course level (plus separate listening load for transcripts)."""
    from .level_predictor import (
        TranscriptCue,
        profile_text_difficulty,
        profile_transcript_difficulty,
    )
    from .proficiency_scale import get_framework_scale, list_framework_scales

    resolved_scale = None
    if scale is not None:
        resolved_scale = get_framework_scale(scale)
        if resolved_scale is None:
            typer.echo(f"Unknown scale {scale!r}. Available built-in scales: {', '.join(list_framework_scales())}")
            raise typer.Exit(1)

    if input_path.suffix.casefold() == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        cue_items = raw.get("cues", raw) if isinstance(raw, dict) else raw
        cues = [
            TranscriptCue(
                start=float(c.get("start", 0.0)),
                duration=float(c.get("duration", c.get("dur", 0.0))),
                text=str(c.get("text", "")),
            )
            for c in cue_items
        ]
        profile = profile_transcript_difficulty(
            cues,
            course_dir=course_dir,
            scale=resolved_scale,
            window_size=window_size,
            stride=stride,
            use_wordfreq=not no_wordfreq,
        )
    else:
        profile = profile_text_difficulty(
            input_path.read_text(encoding="utf-8"),
            course_dir=course_dir,
            scale=resolved_scale,
            window_size=window_size,
            stride=stride,
            use_wordfreq=not no_wordfreq,
        )

    if json_output:
        typer.echo(profile.model_dump_json(indent=2))
        return

    typer.echo(f"Textual Difficulty ({profile.language}, {profile.sentence_count} sents, "
               f"{profile.token_count} toks, {len(profile.windows)} windows)")
    if profile.status == "unsupported":
        typer.echo(f"  Level estimate unavailable: no calibrated weights for {profile.language}.")
    else:
        typer.echo(
            f"  Overall:  {profile.overall_level} ({profile.overall_score:.1f}/100) · framework={profile.framework_id} · "
            f"model={profile.model_variant} · probs={profile.band_probabilities}\n"
            f"  Curve:    baseline(med)={profile.baseline_score:.1f} · easy(P10)={profile.easy_p10_score:.1f} · peak(P90)={profile.peak_p90_score:.1f}"
            + (f" (peak @ {int(profile.peak_timestamp_sec // 60):02d}:{int(profile.peak_timestamp_sec % 60):02d})" if profile.peak_timestamp_sec is not None else "")
        )
    f = profile.features
    typer.echo(
        f"  Features: OOV={f.get('oov_non_propn', 0.0)*100:.1f}% · mid_sk/100={f.get('sk_40_60_100', 0.0):.2f} · "
        f"Unx/100={f.get('unx_100', 0.0):.1f} · skill_p90={f.get('skill_pos_p90', 0.0):.1f} · "
        f"W/S={f.get('tok_per_sent', 0.0):.1f} · Sub/S={f.get('subord_per_sent', 0.0):.2f}"
    )
    if profile.listening is not None:
        ls = profile.listening
        rate = f"{ls.active_wpm or ls.wpm} active WPM (overall {ls.wpm} WPM)"
        if ls.speech_rate_band is not None:
            rate += f" · {ls.speech_rate_band} · listening_score={ls.listening_score}"
        typer.echo(
            f"\nListening Load (separate from textual difficulty):\n"
            f"  Speech rate: {rate}\n"
            f"  Transcript:  unpunctuated_asr={ls.unpunctuated_asr_ratio*100:.1f}% · foreign_lang={ls.foreign_language_ratio*100:.1f}%"
        )


@site_app.command("course", help="Build a standalone static reference website for an OpenL2 course.")
def site_course_command(
    course_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Course directory containing course.yaml"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory for the static HTML site"),
    library_base_url: str = typer.Option("", "--library-base-url", help="Optional base URL for linking to published library sites"),
    hub_url: str = typer.Option("", "--hub-url", help="Optional link back to a parent docs/hub site"),
    github_url: str = typer.Option("", "--github-url", help="Optional GitHub repository URL for this course"),
) -> None:
    from .site import build_course_site

    course = build_course_site(
        course_dir,
        out,
        library_base_url=library_base_url,
        hub_url=hub_url,
        github_url=github_url,
    )
    typer.echo(
        f"Built course site for {course['name']} ({course['total_tasks']} tasks) -> {out.resolve()}"
    )


@site_app.command("library", help="Build a standalone static reference website for an OpenL2 language library.")
def site_library_command(
    library_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Language library directory containing library.yaml"),
    out: Path = typer.Option(..., "--out", "-o", help="Output directory for the static HTML site"),
    hub_url: str = typer.Option("", "--hub-url", help="Optional link back to a parent docs/hub site"),
    github_url: str = typer.Option("", "--github-url", help="Optional GitHub repository URL for this library"),
) -> None:
    from .site import build_library_site

    lib = build_library_site(
        library_dir,
        out,
        hub_url=hub_url,
        github_url=github_url,
    )
    typer.echo(
        f"Built library site for {lib['name']} ({lib['counts']['skill_groups']} skill groups) -> {out.resolve()}"
    )


@course_app.command("init", help="Scaffold a new OpenL2 course directory.")
def course_init_command(
    course_dir: Path = typer.Argument(..., help="Directory to create for the new course"),
    lang: str = typer.Option("en", "--lang", "-l", help="Study language code (e.g. en, de, es-mx, fr, it, nl-nl, zh-cn, la)"),
    instruction_lang: str | None = typer.Option(None, "--instruction-lang", help="Explanation language code (defaults to fr for en, else en)"),
    name: str = typer.Option("", "--name", help="Human-readable course name"),
    framework_id: str = typer.Option("", "--framework-id", help="Framework identifier (defaults to course directory name)"),
    description: str = typer.Option("", "--description", help="Short course description"),
    library: str | None = typer.Option(None, "--library", help="Shared library spec (defaults to <lang>@^1.0)"),
    levels: str = typer.Option("", "--levels", help="Optional comma-separated level IDs (e.g. a1,a2,b1)"),
    closure: str = typer.Option("open", "--closure", help="Validation closure mode: open or strict"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing scaffold files"),
) -> None:
    from .course_project import init_course

    level_list = [item.strip() for item in levels.split(",") if item.strip()] if levels else None
    try:
        metadata = init_course(
            course_dir,
            language=lang,
            instruction_language=instruction_lang,
            name=name,
            framework_id=framework_id,
            description=description,
            uses_library=library,
            levels=level_list,
            closure=closure,
            overwrite=overwrite,
        )
    except (FileExistsError, ValueError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(1)
    typer.echo(
        f"Initialized course {metadata.course_id!r} ({metadata.default_track}, "
        f"uses_library={metadata.uses_library}) -> {course_dir.resolve()}"
    )


@library_app.command("list", help="List available language libraries.")
def library_list_command(
    libraries_dir: Path | None = typer.Option(None, "--libraries-dir", help="Optional libraries root directory"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    from .libraries import list_libraries

    items = list_libraries(libraries_root=libraries_dir)
    if json_output:
        payload = [
            {
                "language": manifest.language,
                "version": manifest.version,
                "analyzer": f"{manifest.analyzer.provider}:{manifest.analyzer.model}",
                "path": str(lib_dir),
            }
            for lib_dir, manifest in items
        ]
        typer.echo(json.dumps(payload, indent=2))
        return
    if not items:
        typer.echo("No language libraries found.")
        return
    for lib_dir, manifest in items:
        typer.echo(
            f"{manifest.language:<8} v{manifest.version:<8} "
            f"{manifest.analyzer.provider}:{manifest.analyzer.model:<10} {lib_dir}"
        )


@library_app.command("validate", help="Validate a language library manifest, shards, IDs, and UD patterns.")
def library_validate_command(
    library_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Language library directory containing library.yaml"),
    run_examples: bool = typer.Option(False, "--run-examples", help="Run inline skill examples (matches/near_misses) using the library's analyzer"),
) -> None:
    from .analyzers import get_analyzer
    from .libraries import load_library_manifest, validate_library

    analyze_fn = None
    if run_examples:
        manifest_for_analyzer = load_library_manifest(library_dir)
        batch_analyzer = get_analyzer(manifest_for_analyzer.language, manifest_for_analyzer.analyzer)
        analyze_fn = lambda sentence: batch_analyzer([sentence])[0]
    manifest, issues = validate_library(library_dir, analyze_fn=analyze_fn)
    errors = [i for i in issues if i.severity == Severity.ERROR]
    warnings = [i for i in issues if i.severity == Severity.WARN]
    for issue in issues:
        typer.echo(f"[{issue.severity}] {issue.rule}: {issue.message} ({issue.location})")
    label = f"{manifest.language}@{manifest.version}" if manifest else str(library_dir)
    typer.echo(f"Library {label}: {len(errors)} error(s), {len(warnings)} warning(s)")
    if errors:
        raise typer.Exit(1)


@library_app.command("info", help="Show summary counts, skill breakdown, and dependent courses for a library.")
def library_info_command(
    library_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True, help="Language library directory containing library.yaml"),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output"),
) -> None:
    from .libraries import library_summary

    try:
        summary = library_summary(library_dir)
    except (FileNotFoundError, ValueError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(1)
    if json_output:
        typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    c = summary["counts"]
    typer.echo(f"{summary['language']} v{summary['version']} ({summary['analyzer']['provider']}:{summary['analyzer']['model']})")
    if summary["description"]:
        typer.echo(f"  {summary['description']}")
    typer.echo(
        f"  Skills: {c['skill_groups']} groups ({c['skill_concepts']} patterns) · "
        f"Expressions: {c['expressions']} · Lexicon: {c['lexicon']}"
    )
    if summary["by_skill_type"]:
        breakdown = ", ".join(f"{k}={v}" for k, v in summary["by_skill_type"].items())
        typer.echo(f"  Skill types: {breakdown}")
    if summary["dependent_courses"]:
        deps = ", ".join(f"{d['course_id']}/{d['track']}" for d in summary["dependent_courses"])
        typer.echo(f"  Used by: {deps}")


@library_app.command("init", help="Scaffold a new shared language library directory.")
def library_init_command(
    library_dir: Path = typer.Argument(..., help="Directory to create for the new language library"),
    lang: str = typer.Option(..., "--lang", "-l", help="Canonical language code (e.g. en, de, es-mx, ja)"),
    analyzer: str = typer.Option("stanza", "--analyzer", help="Analyzer provider (default: stanza)"),
    model: str | None = typer.Option(None, "--model", help="Analyzer model name (defaults to primary language subtag)"),
    description: str = typer.Option("", "--description", help="Short library description"),
    version: str = typer.Option("1.0.0", "--version", help="Initial SemVer version"),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing scaffold files"),
) -> None:
    from .libraries import init_library

    try:
        manifest = init_library(
            library_dir,
            language=lang,
            version=version,
            analyzer_provider=analyzer,
            analyzer_model=model,
            description=description,
            overwrite=overwrite,
        )
    except (FileExistsError, ValueError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(1)
    typer.echo(
        f"Initialized library {manifest.language}@{manifest.version} "
        f"({manifest.analyzer.provider}:{manifest.analyzer.model}) -> {library_dir.resolve()}"
    )

