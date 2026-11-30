# Getting started

Install the OpenL2 CLI and Python package, then jump straight into the workflow you need.

## Step 1: Install OpenL2

### Prerequisites

- Git
- Python 3.11 or newer
- Optional: an AI client that supports local MCP servers (Claude Desktop, Cursor, Codex, etc.)

### Install

```bash
git clone https://github.com/jetway-languages/openl2.git
cd openl2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Optional extras:

- **Passage analysis / level estimation**:
  ```bash
  python -m pip install -e ".[analysis]"
  ```
- **Contributors** (`pytest`, `ruff`):
  ```bash
  python -m pip install -e ".[dev]"
  ```

Verify the install:

```bash
openl2 library list
openl2 validate courses/calling-in-sick
```

### Connect an AI agent (MCP)

If you plan to author or adapt courses with an AI client, register `openl2-course-design-mcp` as a local MCP server using absolute paths:

```json
{
  "mcpServers": {
    "openl2": {
      "command": "/absolute/path/to/openl2/.venv/bin/openl2-course-design-mcp",
      "args": [],
      "env": {
        "OPENL2_COURSES_DIR": "/absolute/path/to/courses"
      }
    }
  }
}
```

Where to place this config for common clients:
- **Claude Desktop (macOS):** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Cursor:** `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global)
- **Codex / Claude Code:** Add via your client's MCP config (`~/.codex/config.toml` or `.mcp.json`)

Omit the `env` block if you want the agent to work directly on the repository's built-in `courses/` directory.

---

## Step 2: Pick your path

- **[Adapt a Course](adapt-a-course.md)** — Fork CEFR, HSK, JLPT, or Latin for a specific learner, job, or goal using MCP or Git.
- **[Build Your First Course](first-course.md)** — Author a new focused course from scratch on top of a language library.
- **[Analyze Text & Difficulty](text-analysis.md)** — Score real-world passages against a language library and inspect interactive HTML reports.
- **[Export & Publish](export-and-publish.md)** — Publish static reference sites, [export a course to Anki](export-and-publish.md#export-a-course-to-anki), or [publish a course to Jetway](export-and-publish.md#publish-a-course-to-jetway).

### Developers

- **[Integrating OpenL2](integrating.md)** — Compile courses in Python (`compile_level_export`) and render lessons in your own app.
- **[Learner Modeling & SRS](learner-modeling.md)** — Track per-Concept/Skill mastery, schedule contextual reviews, and exchange state via `openl2-study`.
- **[Building Plugins](plugins.md)** — Register an `openl2.plugins` exporter or integrate via `.openl2-study.json`.
- **[Level Predictor Training](level-predictor-training.md)** — Reproduce or retrain OpenL2's `0–100` difficulty predictor weights.
