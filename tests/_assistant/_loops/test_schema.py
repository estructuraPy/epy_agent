"""Tests for the tool-argument schema checker."""

from __future__ import annotations

from typing import Any

import pytest

from epy_agent._assistant._loops._schema import validate

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "n": {"type": "integer"},
        "mode": {"enum": ["a", "b"]},
        "xs": {"type": "array", "items": {"type": "number"}},
    },
    "required": ["n"],
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"n": 1}, None),
        ({"n": 1, "mode": "a", "xs": [1, 2.5]}, None),
        ([], "arguments must be of type object"),
        ({}, "required field 'n'"),
        ({"n": True}, "arguments.n must be of type integer"),
        ({"n": "x"}, "arguments.n must be of type integer"),
        ({"n": 1, "mode": "c"}, "must be one of 'a', 'b'"),
        ({"n": 1, "xs": [1, "x"]}, "arguments.xs[1] must be of type number"),
    ],
)
def test_validate(value: Any, expected: str | None) -> None:
    problem = validate(SCHEMA, value)
    if expected is None:
        assert problem is None
    else:
        assert problem is not None and expected in problem


def test_boolean_type_and_unknown_type() -> None:
    assert validate({"type": "boolean"}, True) is None
    assert "unknown type" in (validate({"type": "blob"}, 1) or "")
