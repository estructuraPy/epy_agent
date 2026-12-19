"""A small JSON Schema checker for tool arguments.

Covers the subset tool schemas use: ``type``, ``enum``, ``required``,
``properties`` and ``items``. It reports the first problem as text the
model can read and correct.
"""

from __future__ import annotations

from typing import Any

__all__ = ["validate"]

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
}


def validate(
    schema: dict[str, Any], value: Any, path: str = "arguments"
) -> str | None:
    """Return the first way ``value`` breaks ``schema``, or ``None``."""
    kind = schema.get("type")
    if kind is not None:
        accepted = _TYPES.get(str(kind))
        if accepted is None:
            return f"{path}: the schema uses the unknown type {kind!r}"
        is_bool = isinstance(value, bool)
        if not isinstance(value, accepted) or (is_bool and kind != "boolean"):
            return f"{path} must be of type {kind}"
    if "enum" in schema and value not in schema["enum"]:
        options = ", ".join(repr(o) for o in schema["enum"])
        return f"{path} must be one of {options}"
    if isinstance(value, dict):
        for name in schema.get("required", ()):
            if name not in value:
                return f"{path} lacks the required field {name!r}"
        props = schema.get("properties", {})
        for name, sub in props.items():
            if name in value:
                problem = validate(sub, value[name], f"{path}.{name}")
                if problem:
                    return problem
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            problem = validate(schema["items"], item, f"{path}[{index}]")
            if problem:
                return problem
    return None
