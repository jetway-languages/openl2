"""JSON-only extension values for rule-specific evidence and diagnostics.

Use a record model for data with a stable field contract. This recursive alias
is reserved for caller-authored evidence and rule-dependent diagnostic values.
"""

from typing import Union

from typing_extensions import TypeAliasType


JsonValue = TypeAliasType(
    "JsonValue",
    Union[str, int, float, bool, None, list["JsonValue"], dict[str, "JsonValue"]],
)
