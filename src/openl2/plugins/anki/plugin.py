from __future__ import annotations

from openl2.plugins.registry import OpenL2Plugin, register_plugin


PLUGIN = register_plugin(
    OpenL2Plugin(
        name="anki",
        package="openl2.plugins.anki",
        description="Export compiled OpenL2 tasks as Anki concept notes and preview cards.",
        commands=("anki export-task",),
    )
)
