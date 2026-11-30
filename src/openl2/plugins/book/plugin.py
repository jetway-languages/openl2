from __future__ import annotations

from openl2.plugins.registry import OpenL2Plugin, register_plugin


PLUGIN = register_plugin(
    OpenL2Plugin(
        name="book",
        package="openl2.plugins.book",
        description="Render compiled OpenL2 tasks and levels into a self-study textbook and workbook.",
        commands=("book render-task", "book render-level"),
    )
)
