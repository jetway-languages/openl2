from __future__ import annotations

from openl2.plugins.registry import OpenL2Plugin, register_plugin


PLUGIN = register_plugin(
    OpenL2Plugin(
        name="jetway",
        package="openl2.plugins.jetway",
        description="Publish compiled OpenL2 levels as Jetway courses.",
        commands=("jetway login", "jetway publish"),
    )
)
