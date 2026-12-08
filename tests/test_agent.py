"""Tests for the agent loop."""

from epy_agent import Agent


def test_run_calls_the_registered_tool() -> None:
    calls: list[tuple[int, int]] = []

    def add(a: int, b: int) -> int:
        calls.append((a, b))
        return a + b

    replies = iter(
        [
            '{"tool": "add", "arguments": {"a": 2, "b": 3}}',
            "La suma es 5.",
        ]
    )
    agent = Agent(lambda messages, system: next(replies))
    agent.register_tool("add", add, "suma dos enteros")

    assert agent.run("cuanto es 2+3") == "La suma es 5."
    assert calls == [(2, 3)]
    assert any(row.get("role") == "tool" for row in agent.memory())


def test_chat_keeps_the_exchange() -> None:
    agent = Agent(lambda messages, system: "hola")
    assert agent.chat("hola") == "hola"
    assert [row["role"] for row in agent.memory()] == ["user", "assistant"]


def test_the_default_completion_does_not_invent() -> None:
    agent = Agent()
    assert "No model" in agent.chat("hola")
