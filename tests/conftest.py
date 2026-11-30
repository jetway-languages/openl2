import sys
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP

from openl2.mcp.course_design import mcp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def mcp_server() -> FastMCP:
    # Tool registration and schemas are immutable in these tests. Course files
    # and authoring state still belong to each test's temporary workspace.
    # Transport tests launch their own server to cover process startup.
    return mcp
