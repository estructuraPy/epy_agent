"""The agent loop: chat, registered tools and short-term memory."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from epy_agent._assistant._session.guide import (
    Stage,
    Step,
    render_workflow,
)

__all__ = ["Agent", "Tool", "ToolAction"]

Complete = Callable[[list[dict[str, str]], str], str]
Handler = Callable[..., Any]

MAX_TOOL_RESULT_CHARS = 4_000
"""How much of one tool result is kept in memory and sent back.

Memory is replayed on every step, so an unbounded result (a table, a
file) would be paid again at each later step of the same run."""


@dataclass(frozen=True)
class Tool:
    """One capability the agent may call."""
    name: str
    handler: Handler
    description: str = ""


@dataclass(frozen=True)
class ToolAction:
    """A request from the model to run one tool."""
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


def _no_model(messages: list[dict[str, str]], system: str) -> str:
    """The default completion: no model configured, no invention."""
    return "No model is configured; register a completion function."


def _parse_action(text: str) -> ToolAction | None:
    """Read a tool request from the model's answer, if it is one."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or "tool" not in data:
        return None
    name = data.get("tool")
    if not isinstance(name, str) or not name:
        return None
    arguments = data.get("arguments") or {}
    if not isinstance(arguments, dict):
        return None
    return ToolAction(name=name, arguments=arguments)


class Agent:
    """Resolve a task or a conversation with the tools it is given."""

    def __init__(
        self, complete: Complete | None = None, *, memory_limit: int = 20
    ) -> None:
        """Start with the completion function and a short-term memory."""
        self._complete = complete or _no_model
        self._memory: list[dict[str, str]] = []
        self._tools: dict[str, Tool] = {}
        self._memory_limit = memory_limit
        self._steps: tuple[Step, ...] = ()
        self._stages: tuple[Stage, ...] = ()
        self._current = 0

    def set_workflow(
        self,
        steps: Sequence[Step],
        stages: Sequence[Stage] = (),
        current: int = 0,
    ) -> None:
        """Receive the steps an application declares and guide along them.

        Nothing is built in: the agent guides only the steps it is
        given, and refuses an empty list or an index outside it.
        """
        render_workflow(steps, stages, current)
        self._steps = tuple(steps)
        self._stages = tuple(stages)
        self._current = current

    def go_to_step(self, current: int) -> None:
        """Move the guidance to another declared step."""
        render_workflow(self._steps, self._stages, current)
        self._current = current

    def current_step(self) -> int:
        """Return the zero-based index of the step being guided."""
        return self._current

    def register_tool(
        self, name: str, handler: Handler, description: str = ""
    ) -> None:
        """Make one capability available to the agent."""
        self._tools[name] = Tool(name, handler, description)

    def tools(self) -> list[Tool]:
        """Return the registered tools."""
        return list(self._tools.values())

    def memory(self) -> list[dict[str, str]]:
        """Return the conversation so far."""
        return list(self._memory)

    def _system(self) -> str:
        lines = [
            "You are the ePy agent. Answer in the user's language.",
            ("To use a tool, answer with only a JSON object like "
            '{"tool": "<name>", "arguments": {}}. Otherwise answer '
            "normally."),
        ]
        for tool in self._tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
        if self._steps:
            lines.append(
                "Guide the user step by step along the workflow below: "
                "say the current step and the one next action; never "
                "invent or skip a step."
            )
            lines.append(
                render_workflow(self._steps, self._stages, self._current)
            )
        return "\n".join(lines)

    def _trim(self) -> None:
        if len(self._memory) > self._memory_limit:
            del self._memory[: len(self._memory) - self._memory_limit]

    def chat(self, message: str) -> str:
        """Answer one conversational turn."""
        self._memory.append({"role": "user", "content": message})
        answer = self._complete(self._memory, self._system())
        self._memory.append({"role": "assistant", "content": answer})
        self._trim()
        return answer

    def run(self, task: str, *, max_steps: int = 4) -> str:
        """Resolve ``task``, calling the registered tools when asked."""
        self._memory.append({"role": "user", "content": task})
        for _ in range(max_steps):
            raw = self._complete(self._memory, self._system())
            action = _parse_action(raw)
            if action is None:
                self._memory.append({"role": "assistant", "content": raw})
                self._trim()
                return raw
            tool = self._tools.get(action.name)
            if tool is None:
                result = f"unknown tool {action.name!r}"
            else:
                try:
                    result = tool.handler(**action.arguments)
                except Exception as exc:  # noqa: BLE001 - the agent reports
                    result = f"tool failed: {exc}"
            self._memory.append({"role": "assistant", "content": raw})
            self._memory.append(
                {
                    "role": "tool",
                    "name": action.name,
                    "content": str(result)[:MAX_TOOL_RESULT_CHARS],
                }
            )
            self._trim()
        final = self._complete(self._memory, self._system())
        self._memory.append({"role": "assistant", "content": final})
        self._trim()
        return final
