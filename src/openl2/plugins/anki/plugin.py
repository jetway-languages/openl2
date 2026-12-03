from __future__ import annotations

from openl2.plugins.registry import OpenL2Plugin, register_plugin


PLUGIN = register_plugin(
    OpenL2Plugin(
        name="anki",
        package="openl2.plugins.anki",
        description="Build enriched Anki .apkg decks, HTML previews, and AnkiConnect syncs from OpenL2 tasks and levels.",
        commands=("anki export-task", "anki export-level", "anki sync", "anki export-templates"),
    )
)
