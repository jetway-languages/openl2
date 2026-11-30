"""Fresh-process driver for exercising OpenL2 MCP tools during development."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from mcp.server.fastmcp.exceptions import ToolError

from .course_design import mcp


JSON = dict[str, Any]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openl2-course-design-call",
        description="Invoke one OpenL2 course-design MCP tool in a fresh Python process.",
    )
    parser.add_argument("tool", nargs="?", help="Registered MCP tool name")
    parser.add_argument(
        "--input",
        default="-",
        metavar="JSON_OR_DASH",
        help="JSON object containing tool arguments, or '-' to read stdin",
    )
    parser.add_argument("--list", action="store_true", help="List registered tool names")
    parser.add_argument("--schema", action="store_true", help="Return the selected tool's input and output schemas")
    return parser


def _arguments(raw: str) -> JSON:
    text = sys.stdin.read() if raw == "-" else raw
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("Tool input must be a JSON object")
    return value


def _tool_manager():  # noqa: ANN202
    return mcp._tool_manager  # noqa: SLF001


async def call_tool(tool: str, arguments: JSON) -> JSON:
    """Call one registered tool through FastMCP's real validation boundary."""

    result = await _tool_manager().call_tool(tool, arguments, context=None, convert_result=True)
    if result.structuredContent is None:
        raise RuntimeError(f"Tool {tool!r} did not return structured content")
    return result.structuredContent


def _schema(tool: str) -> JSON:
    registered = _tool_manager()._tools.get(tool)  # noqa: SLF001
    if registered is None:
        raise KeyError(f"Unknown tool {tool!r}")
    return {
        "tool": tool,
        "input_schema": registered.parameters,
        "output_schema": registered.output_schema,
    }


def _write(payload: JSON | list[str]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = _parser()
    options = parser.parse_args()
    try:
        if options.list:
            _write(sorted(_tool_manager()._tools))  # noqa: SLF001
            return
        if not options.tool:
            parser.error("tool is required unless --list is used")
        if options.schema:
            _write(_schema(options.tool))
            return
        _write(asyncio.run(call_tool(options.tool, _arguments(options.input))))
    except (KeyError, RuntimeError, ToolError, ValueError) as exc:
        _write(
            {
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
