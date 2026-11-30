from __future__ import annotations

from pathlib import Path

from openl2.courses.context import resolve_level_context
from openl2.courses.exports.compiler import compile_level_export, compile_task_export_by_id

from .extract import extract_task_book_context
from .llm import (
    BookGenerator,
    OpenAIBookGenerator,
    TemplateBookGenerator,
    cache_key_for,
    load_cached_unit,
    save_cached_unit,
)
from .models import BookOutputFormat, RenderedBook, RenderedUnit, TaskBookContext
from .render import render_book_html, render_book_markdown, render_unit_html, render_unit_markdown


DEFAULT_CACHE_DIR = Path(".openl2-book-cache")


def _generate_unit(
    context: TaskBookContext,
    *,
    generator: BookGenerator,
    cache_dir: Path | None,
    use_cache: bool,
) -> RenderedUnit:
    key = cache_key_for(context, model=generator.model_name)
    if use_cache and cache_dir is not None:
        cached = load_cached_unit(cache_dir, key)
        if cached is not None:
            return RenderedUnit(context=context, content=cached, model=generator.model_name, cached=True)
    content = generator.generate(context)
    if use_cache and cache_dir is not None:
        save_cached_unit(cache_dir, key, content)
    return RenderedUnit(context=context, content=content, model=generator.model_name, cached=False)


def _resolve_generator(generator: BookGenerator | None, *, model: str | None, no_llm: bool) -> BookGenerator:
    if generator is not None:
        return generator
    if no_llm:
        return TemplateBookGenerator()
    return OpenAIBookGenerator(model=model)


def build_task_book_unit(
    level_dir: Path,
    task_id: str,
    *,
    l1: str | None = None,
    generator: BookGenerator | None = None,
    model: str | None = None,
    no_llm: bool = False,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> RenderedUnit:
    level_context = resolve_level_context(level_dir)
    compiled_level, compiled_task = compile_task_export_by_id(level_dir, task_id)
    resolved_l1 = l1 or level_context.instruction_language
    task_ctx = extract_task_book_context(
        compiled_level,
        compiled_task,
        l1=resolved_l1,
    )
    active_generator = _resolve_generator(generator, model=model, no_llm=no_llm)
    return _generate_unit(
        task_ctx,
        generator=active_generator,
        cache_dir=None if no_llm else cache_dir,
        use_cache=False if no_llm else use_cache,
    )


def build_level_book(
    level_dir: Path,
    *,
    l1: str | None = None,
    generator: BookGenerator | None = None,
    model: str | None = None,
    no_llm: bool = False,
    limit: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> RenderedBook:
    level_context = resolve_level_context(level_dir)
    compiled_level = compile_level_export(level_dir, required_tasks=True)
    resolved_l1 = l1 or level_context.instruction_language
    active_generator = _resolve_generator(generator, model=model, no_llm=no_llm)
    tasks = compiled_level.tasks[:limit] if limit is not None else compiled_level.tasks

    units: list[RenderedUnit] = []
    for compiled_task in tasks:
        task_ctx = extract_task_book_context(
            compiled_level,
            compiled_task,
            l1=resolved_l1,
        )
        units.append(
            _generate_unit(
                task_ctx,
                generator=active_generator,
                cache_dir=None if no_llm else cache_dir,
                use_cache=False if no_llm else use_cache,
            )
        )

    title = f"{compiled_level.framework.upper()} {compiled_level.language.upper()} {compiled_level.level.upper()} Course Book"
    return RenderedBook(
        title=title,
        framework=compiled_level.framework,
        level=compiled_level.level,
        language=compiled_level.language,
        l1=resolved_l1,
        units=tuple(units),
    )


def render_task_book_text(unit: RenderedUnit, *, output_format: BookOutputFormat = "markdown") -> str:
    if output_format == "html":
        return render_unit_html(unit)
    return render_unit_markdown(unit)


def render_level_book_text(book: RenderedBook, *, output_format: BookOutputFormat = "markdown") -> str:
    if output_format == "html":
        return render_book_html(book)
    return render_book_markdown(book)
