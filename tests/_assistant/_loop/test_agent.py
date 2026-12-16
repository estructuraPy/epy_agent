"""Tests for the agent loop."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from epy_agent import Agent, Tool, ToolAction
from epy_agent._assistant._loop._agent import _parse_action


def _scripted(*answers: str) -> tuple[Agent, list[str]]:
    """Return an agent answering from a script, and the systems it saw."""
    replies: Iterator[str] = iter(answers)
    systems: list[str] = []

    def complete(messages: list[dict[str, str]], system: str) -> str:
        systems.append(system)
        return next(replies)

    return Agent(complete), systems


def _add(a: int, b: int) -> int:
    return a + b


def test_run_calls_the_registered_tool() -> None:
    agent, _ = _scripted(
        '{"tool": "add", "arguments": {"a": 2, "b": 3}}', "La suma es 5."
    )
    agent.register_tool("add", _add, "suma dos enteros")

    assert agent.run("cuanto es 2+3") == "La suma es 5."
    tool_rows = [row for row in agent.memory() if row["role"] == "tool"]
    assert tool_rows == [{"role": "tool", "name": "add", "content": "5"}]


def test_registered_tools_are_listed_and_described_to_the_model() -> None:
    agent, systems = _scripted("hola")
    agent.register_tool("add", _add, "suma dos enteros")
    agent.register_tool("noop", lambda: None)

    assert agent.tools() == [
        Tool("add", _add, "suma dos enteros"),
        Tool("noop", agent.tools()[1].handler, ""),
    ]
    agent.chat("hola")
    assert "- add: suma dos enteros" in systems[0]
    assert "- noop: " in systems[0]


def test_registering_a_name_twice_replaces_the_tool() -> None:
    agent, _ = _scripted()
    agent.register_tool("t", lambda: 1, "first")
    agent.register_tool("t", lambda: 2, "second")
    assert [tool.description for tool in agent.tools()] == ["second"]


def test_a_fenced_json_tool_call_is_understood() -> None:
    agent, _ = _scripted(
        '```json\n{"tool": "add", "arguments": {"a": 1, "b": 1}}\n```',
        "dos",
    )
    agent.register_tool("add", _add)
    assert agent.run("1+1") == "dos"
    assert agent.memory()[2]["content"] == "2"


def test_a_tool_call_without_arguments_uses_none() -> None:
    agent, _ = _scripted('{"tool": "ping"}', "listo")
    calls: list[str] = []
    agent.register_tool("ping", lambda: calls.append("ping"))
    assert agent.run("ping") == "listo"
    assert calls == ["ping"]


@pytest.mark.parametrize(
    "answer",
    [
        "plain prose",
        "```\nnot json\n```",
        "[1, 2, 3]",
        '{"answer": 5}',
        '{"tool": ""}',
        '{"tool": 7}',
        '{"tool": "add", "arguments": [1, 2]}',
        "",
    ],
)
def test_a_malformed_tool_request_is_returned_as_the_answer(
    answer: str,
) -> None:
    agent, _ = _scripted(answer)
    agent.register_tool("add", _add)
    assert agent.run("task") == answer
    assert agent.memory()[-1] == {"role": "assistant", "content": answer}
    assert all(row["role"] != "tool" for row in agent.memory())


def test_parse_action_returns_the_typed_request() -> None:
    assert _parse_action(' {"tool": "x", "arguments": {"k": 1}} ') == (
        ToolAction("x", {"k": 1})
    )
    assert _parse_action("nope") is None


def test_an_unknown_tool_is_reported_to_the_model() -> None:
    agent, _ = _scripted('{"tool": "ghost"}', "sin herramienta")
    assert agent.run("task") == "sin herramienta"
    tool_row = agent.memory()[2]
    assert tool_row["content"] == "unknown tool 'ghost'"


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ('{"tool": "boom"}', "tool failed: kaput"),
        ('{"tool": "boom", "arguments": {"x": 1}}', "tool failed:"),
    ],
)
def test_a_failing_tool_is_reported_not_raised(
    answer: str, message: str
) -> None:
    def boom() -> None:
        raise RuntimeError("kaput")

    agent, _ = _scripted(answer, "recuperado")
    agent.register_tool("boom", boom)
    assert agent.run("task") == "recuperado"
    assert agent.memory()[2]["content"].startswith(message)


def test_the_step_limit_forces_a_final_answer() -> None:
    call = '{"tool": "add", "arguments": {"a": 1, "b": 1}}'
    agent, systems = _scripted(call, call, "final")
    agent.register_tool("add", _add)
    assert agent.run("loop", max_steps=2) == "final"
    assert len(systems) == 3
    assert agent.memory()[-1] == {"role": "assistant", "content": "final"}


def test_zero_steps_goes_straight_to_the_final_answer() -> None:
    agent, systems = _scripted("directo")
    assert agent.run("task", max_steps=0) == "directo"
    assert len(systems) == 1


def test_chat_keeps_the_exchange() -> None:
    agent = Agent(lambda messages, system: "hola")
    assert agent.chat("hola") == "hola"
    assert [row["role"] for row in agent.memory()] == ["user", "assistant"]


def test_memory_is_a_copy() -> None:
    agent = Agent(lambda messages, system: "ok")
    agent.chat("hi")
    agent.memory().clear()
    assert len(agent.memory()) == 2


def test_memory_is_bounded_in_chat() -> None:
    agent = Agent(lambda messages, system: "ok", memory_limit=3)
    for index in range(4):
        agent.chat(f"m{index}")
    memory = agent.memory()
    assert len(memory) == 3
    assert memory[-1] == {"role": "assistant", "content": "ok"}


def test_memory_is_bounded_in_run() -> None:
    call = '{"tool": "add", "arguments": {"a": 1, "b": 1}}'
    agent, _ = _scripted(call, call, call, "done")
    agent.register_tool("add", _add)
    agent._memory_limit = 2
    agent.run("task", max_steps=3)
    assert len(agent.memory()) == 2


def test_the_default_completion_does_not_invent() -> None:
    agent = Agent()
    assert "No model" in agent.chat("hola")
    assert "No model" in agent.run("tarea")


def test_a_failing_completion_propagates() -> None:
    def broken(messages: list[dict[str, str]], system: str) -> str:
        raise ConnectionError("down")

    agent = Agent(broken)
    with pytest.raises(ConnectionError):
        agent.chat("hola")


_STEPS = (("Receive", "Read it."), ("Quote", "Price it."))


def test_the_agent_guides_along_the_declared_steps() -> None:
    seen: list[str] = []

    def complete(messages: list[dict[str, str]], system: str) -> str:
        seen.append(system)
        return "ok"

    agent = Agent(complete)
    agent.chat("hi")
    assert "WORKFLOW GUIDE" not in seen[0]
    agent.set_workflow(_STEPS, ((0, "Outreach"),))
    agent.chat("hi")
    assert "CURRENT STEP 1 of 2: Receive" in seen[1]
    assert "never invent or skip a step" in seen[1]
    agent.go_to_step(1)
    agent.chat("hi")
    assert agent.current_step() == 1
    assert "NEXT ACTION: none" in seen[2]


def test_a_workflow_outside_its_steps_is_refused_and_kept() -> None:
    agent = Agent()
    agent.set_workflow(_STEPS)
    with pytest.raises(ValueError, match="outside"):
        agent.go_to_step(2)
    with pytest.raises(ValueError, match="no steps"):
        agent.set_workflow(())
    assert agent.current_step() == 0


def test_a_tool_result_is_bounded_in_memory() -> None:
    from epy_agent._assistant._loop._agent import MAX_TOOL_RESULT_CHARS

    answers = iter(['{"tool": "big", "arguments": {}}', "done"])
    agent = Agent(lambda messages, system: next(answers))
    agent.register_tool("big", lambda: "x" * (MAX_TOOL_RESULT_CHARS * 3))
    agent.run("go")
    tool_rows = [m for m in agent.memory() if m["role"] == "tool"]
    assert len(tool_rows[0]["content"]) == MAX_TOOL_RESULT_CHARS
