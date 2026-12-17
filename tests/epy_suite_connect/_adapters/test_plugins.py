"""Tools and skills: registration, entry points, narrowing."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from epy_agent.epy_suite_connect._adapters import _plugins
from epy_agent.epy_suite_connect._adapters._plugins import (
    LOAD_SKILL,
    SKILLS_GROUP,
    TOOLS_GROUP,
    PluginError,
    SkillSpec,
    ToolSpec,
    available_skills,
    available_tools,
    narrow_tools,
    register_skills,
    register_tools,
    skills_prompt,
    unregister_all,
)

SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def tool(name: str, description: str = "does something") -> ToolSpec:
    return ToolSpec(name, description, SCHEMA, lambda: name)


@dataclass
class Point:
    name: str
    value: Any

    def load(self) -> Any:
        return self.value


@pytest.fixture(autouse=True)
def clean() -> Iterator[None]:
    unregister_all()
    yield
    unregister_all()


@pytest.fixture
def points(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Point]]:
    table: dict[str, list[Point]] = {}
    monkeypatch.setattr(
        _plugins, "entry_points", lambda group: table.get(group, [])
    )
    return table


def test_groups_are_the_published_contract() -> None:
    assert TOOLS_GROUP == "epy_agent.tools"
    assert SKILLS_GROUP == "epy_agent.skills"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("", "d", SCHEMA, print), "name"),
        (("n", " ", SCHEMA, print), "description"),
        (("n", "d", {"type": "array"}, print), "object schema"),
        (("n", "d", SCHEMA, 3), "callable"),
    ],
)
def test_a_malformed_tool_is_refused(
    args: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(PluginError, match=message):
        ToolSpec(*args)


@pytest.mark.parametrize(
    ("name", "trigger"), [("", "t"), ("n", ""), ("n", "a\nb")]
)
def test_a_malformed_skill_is_refused(name: str, trigger: str) -> None:
    with pytest.raises(PluginError):
        SkillSpec(name, trigger, "body")


def test_registered_tools_are_available(points: dict) -> None:
    register_tools([tool("a"), tool("b")])
    assert [t.name for t in available_tools()] == ["a", "b"]


def test_a_tool_registered_twice_is_refused() -> None:
    register_tools([tool("a")])
    with pytest.raises(PluginError, match="already registered"):
        register_tools([tool("a")])


def test_a_skill_registered_twice_is_refused() -> None:
    register_skills([SkillSpec("s", "when x", "b")])
    with pytest.raises(PluginError, match="already registered"):
        register_skills([SkillSpec("s", "when x", "b")])


def test_no_skills_means_no_load_skill_tool_and_no_prompt(
    points: dict,
) -> None:
    assert available_tools() == []
    assert skills_prompt() == ""


def test_skills_load_lazily_through_the_tool(points: dict) -> None:
    calls: list[int] = []

    def body() -> str:
        calls.append(1)
        return "# Steps"

    register_skills(
        [SkillSpec("a", "when a", body), SkillSpec("b", "when b", "text")]
    )
    prompt = skills_prompt()
    assert "- a: when a" in prompt
    assert "# Steps" not in prompt
    assert calls == []
    loader = next(t for t in available_tools() if t.name == LOAD_SKILL)
    assert loader.input_schema["properties"]["name"]["enum"] == ["a", "b"]
    assert loader.handler("a") == "# Steps"
    assert loader.handler("b") == "text"
    with pytest.raises(KeyError, match="available: a, b"):
        loader.handler("c")


def test_load_skill_is_reserved(points: dict) -> None:
    register_skills([SkillSpec("s", "t", "b")])
    register_tools([tool(LOAD_SKILL)])
    with pytest.raises(PluginError, match="reserved"):
        available_tools()


def test_entry_points_publish_specs_lists_and_factories(
    points: dict,
) -> None:
    points[TOOLS_GROUP] = [
        Point("one", tool("one")),
        Point("many", [tool("two"), tool("three")]),
        Point("factory", lambda: [tool("four")]),
    ]
    points[SKILLS_GROUP] = [Point("s", SkillSpec("s", "t", "b"))]
    names = [t.name for t in available_tools()]
    assert names == ["one", "two", "three", "four", LOAD_SKILL]
    assert [s.name for s in available_skills()] == ["s"]


def test_an_entry_point_publishing_the_wrong_type_is_refused(
    points: dict,
) -> None:
    points[TOOLS_GROUP] = [Point("bad", ["not a tool"])]
    with pytest.raises(PluginError, match="published str"):
        available_tools()


def test_a_name_published_twice_is_refused(points: dict) -> None:
    points[TOOLS_GROUP] = [Point("a", tool("x"))]
    register_tools([tool("x")])
    with pytest.raises(PluginError, match="published twice"):
        available_tools()


def make_catalogue(count: int) -> list[ToolSpec]:
    return [tool(f"tool_{i}", f"handles item{i}") for i in range(count)]


def test_a_small_catalogue_is_offered_whole() -> None:
    tools = make_catalogue(3)
    assert narrow_tools(tools, "anything") == tools


def test_a_large_catalogue_is_cut_to_the_budget_by_words() -> None:
    tools = make_catalogue(40)
    tools[30] = tool("render_pdf", "render a pdf document")
    picked = narrow_tools(tools, "please render the pdf")
    assert len(picked) == 12
    assert tools[30] in picked
    assert [t.name for t in picked[:11]] == [
        t.name for t in tools[:11]
    ]


def test_ties_keep_the_catalogue_order() -> None:
    picked = narrow_tools(make_catalogue(40), "zzz")
    assert [t.name for t in picked] == [f"tool_{i}" for i in range(12)]


def test_load_skill_is_never_cut() -> None:
    tools = [*make_catalogue(40), tool(LOAD_SKILL, "load a skill")]
    picked = narrow_tools(tools, "item1")
    assert len(picked) == 12
    assert picked[-1].name == LOAD_SKILL
    assert "tool_1" in [t.name for t in picked]
