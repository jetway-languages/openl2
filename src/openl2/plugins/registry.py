from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from typing import Callable


PLUGIN_ENTRY_POINT_GROUP = "openl2.plugins"


@dataclass(frozen=True)
class OpenL2Plugin:
    name: str
    package: str
    description: str
    commands: tuple[str, ...] = ()


_REGISTRY: dict[str, OpenL2Plugin] = {}
_ENTRY_POINTS_LOADED = False


def register_plugin(plugin: OpenL2Plugin) -> OpenL2Plugin:
    if plugin.name in _REGISTRY:
        raise ValueError(f"OpenL2 plugin already registered: {plugin.name}")
    _REGISTRY[plugin.name] = plugin
    return plugin


def get_plugin(name: str) -> OpenL2Plugin:
    _ensure_plugins_loaded()
    try:
        return _REGISTRY[name]
    except KeyError as error:
        raise ValueError(f"Unknown OpenL2 plugin: {name}") from error


def list_plugins() -> tuple[OpenL2Plugin, ...]:
    _ensure_plugins_loaded()
    return tuple(_REGISTRY[name] for name in sorted(_REGISTRY))


def plugin(name: str, *, package: str, description: str, commands: tuple[str, ...] = ()) -> Callable[[object], object]:
    def decorator(target: object) -> object:
        register_plugin(OpenL2Plugin(name=name, package=package, description=description, commands=commands))
        return target

    return decorator


def _ensure_plugins_loaded() -> None:
    global _ENTRY_POINTS_LOADED
    if "anki" not in _REGISTRY:
        import openl2.plugins.anki.plugin  # noqa: F401
    if "book" not in _REGISTRY:
        import openl2.plugins.book.plugin  # noqa: F401
    if "jetway" not in _REGISTRY:
        import openl2.plugins.jetway.plugin  # noqa: F401
    if not _ENTRY_POINTS_LOADED:
        _ENTRY_POINTS_LOADED = True
        for entry_point in metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
            if entry_point.name not in _REGISTRY:
                entry_point.load()
