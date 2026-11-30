"""Normalize compatibility names without silently choosing conflicting values."""
from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel


def merge_aliases(value, aliases: Mapping[str, str], *, models=None):
    if not isinstance(value, dict):
        return value
    result = dict(value)
    for alias, field in aliases.items():
        if alias not in result:
            continue
        incoming = result.pop(alias)
        if field in result:
            old, new = result[field], incoming
            model = (models or {}).get(field)
            if model is not None:
                old = model.model_validate(old).model_dump(mode="json", exclude_none=True) if old is not None else None
                new = model.model_validate(new).model_dump(mode="json", exclude_none=True) if new is not None else None
            elif isinstance(old, BaseModel):
                old = old.model_dump(mode="json")
            if old != new:
                raise ValueError(f"Conflicting values for {field!r} and compatibility name {alias!r}")
        else:
            result[field] = incoming
    return result


def check_derived_count(value, field: str, expected: int):
    if field in value and value[field] != expected:
        raise ValueError(f"{field} must equal the returned record count ({expected})")
    value.pop(field, None)
    return value
