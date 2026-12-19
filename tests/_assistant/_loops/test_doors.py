"""The door tools discover suite libraries and reach them by their door."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from epy_agent._assistant._loops._doors import door_tools, find_doors
from epy_agent.epy_suite_connect._adapters import ToolSpec

_DOOR = '''"""Door of a fake suite library."""

__all__ = ["area", "LIMIT", "untyped"]

LIMIT = 3


def area(width: float, height: float = 1.0) -> dict:
    """Return the area of a rectangle.

    Second line.
    """
    return {"area": width * height}


def hidden() -> int:
    return 1


class _Odd:
    __signature__ = "not a signature"

    def __call__(self) -> int:
        return 0


untyped = _Odd()
'''


def _library(root: Path, name: str, door: str | None) -> None:
    package = root / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    if door is not None:
        (package / "epy_suite_connect").mkdir()
        (package / "epy_suite_connect" / "__init__.py").write_text(
            door, encoding="utf-8"
        )


@pytest.fixture
def suite(tmp_path: Path) -> Iterator[Path]:
    """Put three fake packages on the import path; one has no door."""
    _library(tmp_path, "zz_alpha", _DOOR)
    _library(tmp_path, "zz_bare", None)
    _library(tmp_path, "zz_empty", '"""Empty door."""\n')
    (tmp_path / "zz_module.py").write_text("", encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    yield tmp_path
    sys.path.remove(str(tmp_path))
    for name in [m for m in sys.modules if m.startswith("zz_")]:
        del sys.modules[name]


def _tools(result_chars: int = 2000) -> dict[str, ToolSpec]:
    tools = door_tools(
        prefix="zz_",
        door_module="epy_suite_connect",
        result_chars=result_chars,
    )
    return {tool.name: tool for tool in tools}


def test_only_packages_with_a_door_are_found(suite: Path) -> None:
    assert find_doors("zz_", "epy_suite_connect") == ["zz_alpha", "zz_empty"]
    assert _tools()["list_doors"].handler() == "zz_alpha\nzz_empty"


def test_an_added_library_appears_and_a_removed_one_disappears(
    suite: Path,
) -> None:
    _library(suite, "zz_new", '"""New door."""\n')
    assert "zz_new" in find_doors("zz_", "epy_suite_connect")
    (suite / "zz_new" / "epy_suite_connect" / "__init__.py").unlink()
    assert "zz_new" not in find_doors("zz_", "epy_suite_connect")


def test_nothing_found_says_so(suite: Path) -> None:
    tools = door_tools(
        prefix="zz_none_", door_module="epy_suite_connect", result_chars=99
    )
    assert tools[0].handler() == "(none)"


def test_a_finder_without_a_path_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Finder:
        pass

    class Info:
        module_finder = Finder()
        name = "zz_ghost"
        ispkg = True

    monkeypatch.setattr(
        "epy_agent._assistant._loops._doors.pkgutil.iter_modules",
        lambda: [Info()],
    )
    assert find_doors("zz_", "epy_suite_connect") == []


def test_describe_lists_the_published_names(suite: Path) -> None:
    describe = _tools()["describe_door"].handler
    text = describe("zz_alpha")
    assert "area: Return the area of a rectangle." in text
    assert "hidden" not in text
    assert describe("zz_empty") == "(publishes nothing)"


def test_describe_one_name_gives_its_signature(suite: Path) -> None:
    describe = _tools()["describe_door"].handler
    text = describe("zz_alpha", "area")
    assert text.startswith("area(width: float, height: float = 1.0)")
    assert "Second line." in text
    assert describe("zz_alpha", "untyped") == "untyped"


def test_an_unknown_library_or_name_is_refused_by_name(suite: Path) -> None:
    describe = _tools()["describe_door"].handler
    with pytest.raises(LookupError, match="zz_bare"):
        describe("zz_bare")
    with pytest.raises(LookupError, match="hidden"):
        describe("zz_alpha", "hidden")


def test_call_needs_approval_and_returns_json(suite: Path) -> None:
    call = _tools()["call_door"]
    assert call.requires_confirmation is True
    result = call.handler("zz_alpha", "area", {"width": 2.0, "height": 3.0})
    assert json.loads(result) == {"area": 6.0}
    assert json.loads(call.handler("zz_alpha", "area", {"width": 2})) == {
        "area": 2.0
    }


def test_a_value_that_is_not_callable_is_refused(suite: Path) -> None:
    with pytest.raises(TypeError, match="LIMIT"):
        _tools()["call_door"].handler("zz_alpha", "LIMIT")


def test_long_results_are_clipped(suite: Path) -> None:
    text = _tools(result_chars=5)["describe_door"].handler("zz_alpha")
    assert text.endswith("[truncated]")
    assert len(text) == 5 + len("\n[truncated]")
