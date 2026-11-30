"""Check the actual JSON schemas sent to MCP clients, including nested fields."""

from __future__ import annotations

import json
import string

from collections.abc import Mapping
from copy import deepcopy


def assert_typed_schema(schema: Mapping[str, object], *, name: str) -> None:
    """Reject opaque values, open objects, and dangling local references."""
    definitions = schema.get("$defs", {})

    def visit(node: object, path: str) -> None:
        if not isinstance(node, dict):
            raise TypeError(f"{name}: invalid schema at {path}")
        if not any(key in node for key in ("type", "$ref", "anyOf", "oneOf", "allOf", "enum", "const")):
            raise TypeError(f"{name}: opaque schema at {path}")
        reference = node.get("$ref")
        if reference is not None:
            if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
                raise TypeError(f"{name}: unsupported schema reference at {path}: {reference}")
            if not isinstance(definitions, dict) or reference.removeprefix("#/$defs/") not in definitions:
                raise TypeError(f"{name}: unresolved schema reference at {path}: {reference}")
        if node.get("type") == "object":
            additional = node.get("additionalProperties", True)
            if additional is True:
                raise TypeError(f"{name}: open object at {path}")
            if isinstance(additional, dict):
                visit(additional, f"{path}/additionalProperties")
        if node.get("type") == "array":
            visit(node.get("items"), f"{path}/items")
        for key in ("properties", "$defs"):
            for field, child in node.get(key, {}).items():
                visit(child, f"{path}/{key}/{field}")
        for key in ("anyOf", "oneOf", "allOf"):
            for index, child in enumerate(node.get(key, [])):
                visit(child, f"{path}/{key}/{index}")

    visit(dict(schema), "$")


# Codex's MCP input compactor drops definitions above 5 KB after stripping
# descriptions. Stay below that limit without dropping any validation rules.
_MAX_INPUT_SCHEMA_BYTES = 5_000
_CLIENT_SCHEMA_KEYS = {
    "$ref",
    "type",
    "description",
    "enum",
    "items",
    "minItems",
    "properties",
    "required",
    "additionalProperties",
    "anyOf",
    "oneOf",
    "allOf",
    "$defs",
    "definitions",
}


def client_input_schema_size(schema: Mapping[str, object]) -> int:
    """Measure the schema subset retained by the MCP client before compaction."""

    def subset(node: object) -> object:
        if isinstance(node, list):
            return [subset(item) for item in node]
        if not isinstance(node, dict):
            return node
        fields = dict(node)
        if "const" in fields:
            fields["enum"] = [fields["const"]]
        return {
            key: (
                {name: subset(child) for name, child in value.items()} if key in ("properties", "$defs", "definitions") else subset(value)
            )
            for key, value in fields.items()
            if key in _CLIENT_SCHEMA_KEYS and key != "description"
        }

    return len(json.dumps(subset(dict(schema)), ensure_ascii=False, separators=(",", ":")).encode())


def compact_input_schema(schema: Mapping[str, object], *, name: str) -> dict[str, object]:
    """Preserve validation rules while fitting typed inputs to the client budget."""
    result = deepcopy(dict(schema))
    if client_input_schema_size(result) > _MAX_INPUT_SCHEMA_BYTES:
        definitions = result.get("$defs", {})
        aliases = {key: (string.ascii_uppercase[index] if index < 26 else f"T{index}")
                   for index, key in enumerate(definitions)}

        def rename(node: object) -> None:
            if isinstance(node, list):
                for child in node:
                    rename(child)
            elif isinstance(node, dict):
                reference = node.get("$ref")
                if isinstance(reference, str) and reference.startswith("#/$defs/"):
                    node["$ref"] = "#/$defs/" + aliases[reference.removeprefix("#/$defs/")]
                discriminator = node.get("discriminator")
                if isinstance(discriminator, dict):
                    discriminator["mapping"] = {
                        key: "#/$defs/" + aliases[reference.removeprefix("#/$defs/")]
                        for key, reference in discriminator.get("mapping", {}).items()
                    }
                for child in node.values():
                    rename(child)

        rename(result)
        result["$defs"] = {aliases[key]: value for key, value in definitions.items()}
    # Large compound tools repeat nullable types across member definitions.
    # Reference the common union while retaining each property's own metadata.
    if client_input_schema_size(result) > _MAX_INPUT_SCHEMA_BYTES:
        definitions = result.setdefault("$defs", {})
        shared = {}
        def share_nullable(node):
            if isinstance(node, list):
                for child in node:
                    share_nullable(child)
            elif isinstance(node, dict):
                variants = node.get("anyOf", [])
                if len(variants) >= 2 and variants[-1] == {"type": "null"}:
                    key = json.dumps(variants, sort_keys=True)
                    index = len(shared)
                    short_name = string.ascii_lowercase[index] if index < 26 else f"N{index}"
                    label = shared.setdefault(key, (short_name, variants))[0]
                    del node["anyOf"]
                    node["$ref"] = f"#/$defs/{label}"
                for child in node.values():
                    share_nullable(child)
        share_nullable(result)
        definitions.update({label: {"anyOf": variants} for label, variants in shared.values()})
    # Deduplicate repeated non-nullable compound sub-schemas (e.g. arrays, enums,
    # maps, unions) when still near or above the client budget.
    if client_input_schema_size(result) > 4_000:
        definitions = result.setdefault("$defs", {})
        occurrences: dict[str, list[dict[str, object]]] = {}

        def _structural_copy(node: dict[str, object]) -> dict[str, object]:
            return {k: v for k, v in node.items() if k in _CLIENT_SCHEMA_KEYS and k != "description"}

        def collect_repeated(node: object, *, in_def_root: bool = False) -> None:
            if isinstance(node, list):
                for child in node:
                    collect_repeated(child)
            elif isinstance(node, dict):
                if (
                    not in_def_root
                    and "$ref" not in node
                    and any(k in node for k in ("anyOf", "oneOf", "enum", "items", "additionalProperties"))
                ):
                    struct = _structural_copy(node)
                    encoded = json.dumps(struct, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    if len(encoded.encode()) >= 32:
                        occurrences.setdefault(encoded, []).append(node)
                for key, child in node.items():
                    if key == "$defs" and isinstance(child, dict):
                        for def_val in child.values():
                            collect_repeated(def_val, in_def_root=True)
                    else:
                        collect_repeated(child)

        collect_repeated(result)
        next_idx = 0
        for encoded, nodes in sorted(occurrences.items(), key=lambda item: -len(item[0]) * (len(item[1]) - 1)):
            if len(nodes) < 2:
                continue
            while f"s{next_idx}" in definitions:
                next_idx += 1
            label = f"s{next_idx}"
            next_idx += 1
            ref_size = len(f'{{"$ref":"#/$defs/{label}"}}')
            if (len(encoded) - ref_size) * len(nodes) <= len(encoded) + len(label) + 4:
                continue
            struct = json.loads(encoded)
            definitions[label] = struct
            for site in nodes:
                meta = {k: site[k] for k in ("description", "title", "default") if k in site}
                site.clear()
                site["$ref"] = f"#/$defs/{label}"
                site.update(meta)
    while client_input_schema_size(result) > 4_000 and "$defs" in result:
        # Inlining a single-use definition saves its name and reference. Count
        # again after each rewrite so a chain of references remains valid.
        definitions = result["$defs"]
        references = {}

        def collect(node):
            if isinstance(node, list):
                for child in node:
                    collect(child)
            elif isinstance(node, dict):
                if "$ref" in node:
                    references.setdefault(node["$ref"], []).append(node)
                for ref in node.get("discriminator", {}).get("mapping", {}).values():
                    references.setdefault(ref, []).append(None)
                for child in node.values():
                    collect(child)

        collect(result)
        for label in definitions:
            sites = references.get(f"#/$defs/{label}", [])
            if len(sites) == 1 and sites[0] and sites[0].keys() <= {"$ref", "description", "title", "default"}:
                site = sites[0]
                del site["$ref"]
                for key, value in definitions.pop(label).items():
                    site.setdefault(key, value)
                break
        else:
            break
    size = client_input_schema_size(result)
    if size > _MAX_INPUT_SCHEMA_BYTES:
        raise TypeError(f"{name}: input schema is {size} bytes; split the tool before the client drops its types (limit 5000)")
    return result


def inline_schema_refs(schema: Mapping[str, object]) -> dict[str, object]:
    """Inline an acyclic response so repeated references cannot exhaust clients."""
    root = deepcopy(dict(schema))
    definitions = root.get("$defs", {})

    def inline(node: object, active: tuple[str, ...] = ()) -> object:
        if isinstance(node, list):
            return [inline(child, active) for child in node]
        if not isinstance(node, dict):
            return node
        reference = node.get("$ref")
        if reference is not None:
            if reference in active:
                raise TypeError(f"Cannot inline recursive response reference {reference}")
            target = definitions[reference.removeprefix("#/$defs/")]
            return inline({**target, **{key: value for key, value in node.items() if key != "$ref"}}, (*active, reference))
        return {key: inline(value, active) for key, value in node.items() if key not in ("$defs", "discriminator")}

    return inline(root)


def assert_inline_response_budget(schema: Mapping[str, object], *, name: str) -> None:
    """Conservatively bound the client's rendered bytes and intermediate work.

    This is for reference-free responses produced by inline_schema_refs. Quoted
    property names deliberately overestimate the client's identifier rendering.
    The client returns unknown after 16 KB of output or 64 KB of render work.
    """
    work = 0

    def charge(text: str) -> str:
        nonlocal work
        work += len(text.encode())
        if work > 64_000:
            raise TypeError(f"{name}: response exceeds client render work budget")
        return text

    def render(node: dict) -> str:
        if "$ref" in node:
            raise TypeError(f"{name}: response budget check requires inlined references")
        if "const" in node:
            result = json.dumps(node["const"], ensure_ascii=False)
        elif "enum" in node:
            result = " | ".join(charge(json.dumps(value, ensure_ascii=False)) for value in node["enum"])
        elif "anyOf" in node or "oneOf" in node:
            result = " | ".join(render(child) for child in node.get("anyOf", node.get("oneOf")))
        elif node.get("type") == "array":
            result = f"Array<{render(node['items'])}>"
        elif node.get("type") == "object":
            lines = []
            for key, child in sorted(node.get("properties", {}).items()):
                for line in child.get("description", "").splitlines():
                    if line.strip():
                        lines.append(charge("  // " + line.strip()))
                optional = "" if key in node.get("required", []) else "?"
                lines.append(charge(f"  {json.dumps(key, ensure_ascii=False)}{optional}: {render(child)};"))
            additional = node.get("additionalProperties", False)
            if isinstance(additional, dict):
                lines.append(charge(f"  [key: string]: {render(additional)};"))
            elif additional is not False:
                raise TypeError(f"{name}: open response object")
            result = charge("{") + "\n" + "\n".join(lines) + "\n" + charge("}")
        else:
            result = {"string": "string", "integer": "number", "number": "number", "boolean": "boolean", "null": "null"}.get(
                node.get("type")
            )
            if result is None:
                raise TypeError(f"{name}: unsupported response schema in budget check")
        return charge(result)

    rendered = render(dict(schema))
    if len(rendered.encode()) > 16_000:
        raise TypeError(f"{name}: response exceeds client rendered type budget")
