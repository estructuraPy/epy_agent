"""Tools and skills published by other packages, and their selection.

epy_agent knows no library by name.  A package offers tools and skills
in one of two ways:

* the entry-point groups :data:`TOOLS_GROUP` and :data:`SKILLS_GROUP`,
  read with :mod:`importlib.metadata`;
* :func:`register_tools` and :func:`register_skills`, for an application
  that embeds the agent.

A skill costs the prompt one line (its name and trigger); its body is
fetched by the ``load_skill`` tool when the model asks for it.  When the
catalogue is larger than the declared budget, :func:`narrow_tools` keeps
the tools whose name and description share the most words with the
request.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, cast

from epy_agent._core._loaders._loader import load_settings, require

__all__ = [
    "LOAD_SKILL",
    "SKILLS_GROUP",
    "TOOLS_GROUP",
    "PluginError",
    "SkillSpec",
    "ToolSpec",
    "available_skills",
    "available_tools",
    "narrow_tools",
    "register_skills",
    "register_tools",
    "skills_prompt",
    "unregister_all",
]

TOOLS_GROUP = "epy_agent.tools"
"""Entry-point group whose objects are tools."""

SKILLS_GROUP = "epy_agent.skills"
"""Entry-point group whose objects are skills."""

LOAD_SKILL = "load_skill"
"""Name of the tool that returns the body of a skill."""

_WORD = re.compile(r"[^\W_]+")


class PluginError(ValueError):
    """A published tool or skill is malformed or clashes with another."""


@dataclass(frozen=True)
class ToolSpec:
    """One tool a package offers to the agent.

    Attributes:
        name: Unique tool name.
        description: What it does, in one or two sentences.
        input_schema: JSON Schema of the arguments; an object schema.
        handler: Called with the arguments as keywords.
        requires_confirmation: The user must approve each call.
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]
    requires_confirmation: bool = False

    def __post_init__(self) -> None:
        """Reject a tool the model could not call."""
        if not self.name.strip():
            raise PluginError("a tool needs a name")
        if not self.description.strip():
            raise PluginError(f"tool {self.name!r} needs a description")
        if self.input_schema.get("type") != "object":
            raise PluginError(
                f"tool {self.name!r}: input_schema must be an object schema"
            )
        if not callable(self.handler):
            raise PluginError(f"tool {self.name!r}: handler is not callable")


@dataclass(frozen=True)
class SkillSpec:
    """A body of instructions the agent loads only when it needs it.

    Attributes:
        name: Unique skill name.
        trigger: One line saying when to load it.
        body: The Markdown text, or a function returning it.
    """

    name: str
    trigger: str
    body: str | Callable[[], str] = field(repr=False)

    def __post_init__(self) -> None:
        """Reject a skill the model could not choose."""
        if not self.name.strip():
            raise PluginError("a skill needs a name")
        if not self.trigger.strip() or "\n" in self.trigger.strip():
            raise PluginError(
                f"skill {self.name!r}: trigger must be one non-empty line"
            )

    def read(self) -> str:
        """Return the Markdown body."""
        return self.body if isinstance(self.body, str) else self.body()


_tools: dict[str, ToolSpec] = {}
_skills: dict[str, SkillSpec] = {}


def register_tools(tools: Iterable[ToolSpec]) -> None:
    """Add tools for the running process.

    Args:
        tools: The tools to add.

    Raises:
        PluginError: If a name is already registered.
    """
    for tool in tools:
        if tool.name in _tools:
            raise PluginError(f"tool {tool.name!r} is already registered")
        _tools[tool.name] = tool


def register_skills(skills: Iterable[SkillSpec]) -> None:
    """Add skills for the running process.

    Args:
        skills: The skills to add.

    Raises:
        PluginError: If a name is already registered.
    """
    for skill in skills:
        if skill.name in _skills:
            raise PluginError(f"skill {skill.name!r} is already registered")
        _skills[skill.name] = skill


def unregister_all() -> None:
    """Forget every explicitly registered tool and skill."""
    _tools.clear()
    _skills.clear()


def _published(group: str, kind: type) -> list[Any]:
    """Load what the entry points of a group publish.

    An entry point may name a spec, an iterable of specs, or a function
    returning either.
    """
    found: list[Any] = []
    for point in entry_points(group=group):
        value: Any = point.load()
        if callable(value) and not isinstance(value, kind):
            value = value()
        many = cast("Iterable[Any]", value)
        items: list[Any] = [value] if isinstance(value, kind) else list(many)
        for item in items:
            if not isinstance(item, kind):
                raise PluginError(
                    f"entry point {point.name!r} of {group} published "
                    f"{type(item).__name__}, not {kind.__name__}"
                )
            found.append(item)
    return found


def _merge(items: Iterable[Any], what: str) -> dict[str, Any]:
    """Index specs by name, refusing a name published twice."""
    merged: dict[str, Any] = {}
    for item in items:
        if item.name in merged:
            raise PluginError(f"{what} {item.name!r} is published twice")
        merged[item.name] = item
    return merged


def available_skills() -> list[SkillSpec]:
    """Return the skills of the entry points and of the registry."""
    return list(
        _merge(
            [*_published(SKILLS_GROUP, SkillSpec), *_skills.values()],
            "skill",
        ).values()
    )


def _load_skill_tool(skills: list[SkillSpec]) -> ToolSpec:
    """Build the tool that returns a skill body by name."""
    by_name = {skill.name: skill for skill in skills}

    def load_skill(name: str) -> str:
        """Return the instructions of one skill."""
        if name not in by_name:
            known = ", ".join(sorted(by_name))
            raise KeyError(f"no skill {name!r}; available: {known}")
        return by_name[name].read()

    return ToolSpec(
        name=LOAD_SKILL,
        description=(
            "Load the full instructions of a listed skill by name, "
            "before doing the task it is meant for."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": sorted(by_name)},
            },
            "required": ["name"],
        },
        handler=load_skill,
    )


def available_tools() -> list[ToolSpec]:
    """Return every tool on offer, ``load_skill`` included.

    The ``load_skill`` tool is present only when at least one skill is
    published.
    """
    skills = available_skills()
    tools = _merge(
        [*_published(TOOLS_GROUP, ToolSpec), *_tools.values()], "tool"
    )
    if skills:
        if LOAD_SKILL in tools:
            raise PluginError(f"tool {LOAD_SKILL!r} is reserved")
        tools[LOAD_SKILL] = _load_skill_tool(skills)
    return list(tools.values())


def skills_prompt() -> str:
    """Return the prompt lines that list the skills, or an empty string."""
    skills = available_skills()
    if not skills:
        return ""
    rows = [f"- {skill.name}: {skill.trigger}" for skill in skills]
    return "Skills (load one with the load_skill tool):\n" + "\n".join(rows)


def _words(text: str, min_chars: int) -> set[str]:
    """Lower-case words of a text that are long enough to matter."""
    return {
        word
        for word in _WORD.findall(text.lower())
        if len(word) >= min_chars
    }


def narrow_tools(tools: list[ToolSpec], request: str) -> list[ToolSpec]:
    """Keep the tools that best match a request, within the budget.

    The budget is ``tool_budget`` of the ``plugins`` settings.  A tool is
    scored by how many distinct words of the request occur in its name
    and description; ties keep the catalogue order.  ``load_skill`` is
    always kept.

    Args:
        tools: The full catalogue.
        request: The text of the current step.

    Returns:
        The catalogue itself when it fits the budget, otherwise the best
        tools in their original order.
    """
    settings = load_settings("plugins")
    budget = int(require(settings, "tool_budget"))
    if len(tools) <= budget:
        return list(tools)
    min_chars = int(require(settings, "min_token_chars"))
    wanted = _words(request, min_chars)
    scored = [
        (
            len(wanted & _words(f"{t.name} {t.description}", min_chars)),
            index,
        )
        for index, t in enumerate(tools)
    ]
    pinned = {i for i, t in enumerate(tools) if t.name == LOAD_SKILL}
    ranked = sorted(
        (row for row in scored if row[1] not in pinned),
        key=lambda row: (-row[0], row[1]),
    )
    keep = pinned | {index for _, index in ranked[: budget - len(pinned)]}
    return [t for i, t in enumerate(tools) if i in keep]
