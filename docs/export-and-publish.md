# Export & publish a course

Once your course passes `openl2 validate`, you can publish it as a static web reference, export flashcards for Anki, or publish it directly to Jetway—using the same YAML source.

## Publish a static reference site

Generate a searchable, multi-page Course Reference site ready for GitHub Pages, Cloudflare Pages, or S3:

```bash
openl2 site course courses/cefr --out dist/cefr
```

You can also publish a standalone reference site for any language library:

```bash
openl2 site library libraries/de --out dist/de
```

## Export a course to Anki

OpenL2 includes a built-in Anki exporter that turns compiled tasks into Anki flashcard notes (TSV/JSON) and preview cards:

```bash
openl2 anki --help
```

## Render a self-study textbook & workbook

The built-in `book` plugin renders a single task or an entire level into a self-study Markdown or printable HTML guide (key language notes, useful frames, all authored exercises as cloze-with-L1-hints, model dialogue, role-play prompt, and answer key):

```bash
# Render one task in Spanish (L1) as printable HTML using an LLM
openl2 book render-task courses/cefr/en/a2 cefr.a2.en.ask-a-pharmacist-for-help \
  --l1 es --format html --out dist/pharmacist-es.html

# Render deterministically without an LLM (fast, offline, useful for testing)
openl2 book render-task courses/cefr/en/a2 cefr.a2.en.ask-a-pharmacist-for-help \
  --no-llm --out dist/pharmacist.md

# Render the first 5 tasks of a level into a multi-unit course book
openl2 book render-level courses/cefr/en/a2 --limit 5 --format html --out dist/a2-book.html
```

Key options:
- `--l1` / `--instruction-language`: Language for explanations, cloze hints, answer-key translations, and prompts (defaults to the course's `instruction_language`).
- `--format`: `markdown` (default) or `html` (self-contained with `@media print` page breaks).
- `--model`: OpenAI model name (defaults to `OPENL2_BOOK_MODEL`, `OPENL2_OPENAI_MODEL`, or `gpt-6-luna`; requires `OPENAI_API_KEY`).
- `--no-llm`: Deterministic template mode with zero API calls.
- `--cache-dir` / `--no-cache`: Caches generated unit JSON by content hash in `.openl2-book-cache/` so unchanged tasks are not re-generated.

## Publish a course to Jetway

Publish a private or public course directly to Jetway:

```bash
openl2 jetway publish courses/cefr/de --visibility private
```

---

Want to build an exporter for another app or integrate OpenL2 in Python? See [Building plugins](plugins.md) and [Integrating OpenL2](integrating.md).
