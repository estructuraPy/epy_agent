"""Tests for the agent loop, native and structured protocols."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

import epy_agent
from epy_agent import Agent, Tool, ToolAction
from epy_agent._assistant._loops import _agent as agent_mod
from epy_agent._assistant._providers.base import ChatRequest, ChatResponse
from epy_agent._assistant._providers.errors import ProviderError
from epy_agent._core._loaders._loader import load_settings
from epy_agent._core._utils._board import BoardEvent, TaskBoard
from epy_agent.epy_suite_connect._adapters import ToolSpec

NATIVE = {
    "provider_id": "fake",
    "tool_protocol": "native",
    "constrained_output": "none",
    "decoding": {"temperature": 0.0, "seed": 7},
    "server_web_search": {"type": "web_search_20250305", "name": "web"},
}
SMALL = {
    "provider_id": "small",
    "tool_protocol": "structured_text",
    "constrained_output": "format",
    "decoding": {"temperature": 0.0, "seed": 7},
}


def reply(text: str = "", calls: tuple = ()) -> ChatResponse:
    return ChatResponse(text, "m", None, None, None, {}, calls=calls)


def call(name: str, arguments: dict[str, Any], cid: str = "t1") -> dict:
    return {"id": cid, "name": name, "arguments": arguments}


class Script:
    """A scripted model: replies chosen by a marker in the first turn."""

    def __init__(self, *replies: ChatResponse, **by_task: list) -> None:
        self.default = list(replies)
        self.by_task = by_task
        self.requests: list[ChatRequest] = []
        self.lock = threading.Lock()

    def __call__(self, request: ChatRequest) -> ChatResponse:
        with self.lock:
            self.requests.append(request)
            head = request.messages[0]["text"]
            for key, queue in self.by_task.items():
                if f"TASK: {key}" in head:
                    return queue.pop(0)
            return self.default.pop(0)


def add(a: int, b: int) -> int:
    return a + b


ADD = ToolSpec(
    "add",
    "Add two integers.",
    {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
    add,
)
OBJ = {"type": "object"}


def make(script, entry=NATIVE, tools=(ADD,), **options):
    board = TaskBoard()
    events: list[BoardEvent] = []
    board.subscribe(events.append)
    agent = Agent(script, entry, "m", board=board, tools=tools, **options)
    return agent, board, events


def statuses(board: TaskBoard) -> dict[str, str]:
    return {c.title: c.status for c in board.snapshot()[1]}


def of_task(script: Script, task: str) -> list[ChatRequest]:
    return [
        r for r in script.requests if f"TASK: {task}" in r.messages[0]["text"]
    ]


def tool_texts(request: ChatRequest) -> list[str]:
    return [t["text"] for t in request.messages if t["role"] == "tool"]


def test_native_call_then_final_with_self_check() -> None:
    script = Script(
        reply(calls=(call("add", {"a": 2, "b": 3}),)),
        reply("5"),
        reply("5 (source: add)"),
    )
    agent, board, events = make(script)
    assert agent.run("sum 2 and 3") == "5 (source: add)"
    first = script.requests[0]
    assert first.temperature == 0.0 and first.seed == 7
    assert first.web_search is True and first.schema is None
    names = {t["name"] for t in first.tools}
    assert names >= {"add", "plan_tasks", "ask_user", "delegate"}
    assert "SELF-CHECK" in script.requests[2].messages[-1]["text"]
    assert script.requests[1].messages[1]["calls"][0]["name"] == "add"
    assert script.requests[1].messages[2]["text"] == "5"
    cards = statuses(board)
    assert cards["sum 2 and 3"] == "done"
    assert cards['add {"a": 2, "b": 3}'] == "done"
    assert board.snapshot()[0][0].status == "done"
    assert events[0].kind == "agent_added"
    assert agent.memory() == [("sum 2 and 3", "5 (source: add)")]


def test_plan_cards_and_substeps_follow_the_calls() -> None:
    plan = {
        "steps": [
            {"title": "compute", "substeps": ["first", "second"]},
            {"title": "alone"},
        ]
    }
    script = Script(
        reply(calls=(call("plan_tasks", plan),)),
        reply(calls=(call("add", {"a": 1, "b": 1}, "t2"),)),
        reply(calls=(call("add", {"a": 2, "b": 2}, "t3"),)),
        reply(calls=(call("add", {"a": 3, "b": 3}, "t4"),)),
        reply("done"),
        reply("done"),
    )
    agent, board, _ = make(script)
    assert agent.run("big job") == "done"
    cards = statuses(board)
    assert cards["first"] == cards["second"] == cards["alone"] == "done"
    assert cards["compute"] == "done"
    assert "CURRENT STEP: first" in script.requests[1].messages[0]["text"]
    assert "PROGRESS" in script.requests[2].messages[0]["text"]


def test_unfinished_plan_cards_are_blocked() -> None:
    plan = {"steps": [{"title": "never"}]}
    script = Script(
        reply(calls=(call("plan_tasks", plan),)), reply("stop"), reply("stop")
    )
    agent, board, _ = make(script)
    agent.run("x")
    assert statuses(board)["never"] == "blocked"


def test_errors_block_the_card_and_the_loop_continues() -> None:
    def boom() -> str:
        raise ValueError("bad thing")

    tools = (
        ADD,
        ToolSpec("boom", "Always fails.", OBJ, boom),
        ToolSpec(
            "danger",
            "Needs approval.",
            OBJ,
            lambda: "ok",
            requires_confirmation=True,
        ),
    )
    script = Script(
        reply(
            calls=(
                call("nope", {}, "1"),
                call("add", {"a": "x", "b": 1}, "2"),
                call("boom", {}, "3"),
                call("danger", {}, "4"),
            )
        ),
        reply("fine"),
        reply("fine"),
    )
    agent, board, _ = make(script, tools=tools)
    assert agent.run("try") == "fine"
    results = tool_texts(script.requests[1])
    assert results[0].startswith("unknown tool")
    assert results[1].startswith("invalid arguments")
    assert "tool failed: bad thing" in results[2]
    assert results[3].startswith("refused")
    blocked = [c for c in board.snapshot()[1] if c.status == "blocked"]
    assert len(blocked) == 4


def test_a_native_call_with_broken_arguments_is_reported_and_retried() -> None:
    broken = {
        "id": "b1",
        "name": "add",
        "arguments": {},
        "error": "the arguments are not valid JSON: '{a:'",
    }
    script = Script(
        reply(calls=(broken,)),
        reply(calls=(call("add", {"a": 1, "b": 2}, "b2"),)),
        reply("3"),
        reply("3"),
    )
    agent, board, _ = make(script)
    assert agent.run("sum") == "3"
    first = tool_texts(script.requests[1])[0]
    assert first.startswith("invalid arguments: the arguments are not valid")
    assert tool_texts(script.requests[2])[-1] == "3"


def test_a_native_model_that_writes_the_action_as_text_still_acts() -> None:
    script = Script(
        reply('```json\n{"tool": "add", "arguments": {"a": 4, "b": 5}}\n```'),
        reply("9"),
        reply("9"),
    )
    agent, _, _ = make(script)
    assert agent.run("sum") == "9"
    assert tool_texts(script.requests[1]) == ["9"]
    assert script.requests[1].messages[1]["calls"][0]["id"] == "text-call"


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ('{"tool": "final", "answer": "ok"}', "ok"),
        ('{"tool": "ghost"}', '{"tool": "ghost"}'),
        ("{broken", "{broken"),
    ],
)
def test_native_text_that_is_not_an_action_is_the_answer(
    text: str, answer: str
) -> None:
    script = Script(reply(text), reply(text))
    agent, _, _ = make(script)
    assert agent.run("say") == answer


def test_confirmation_lets_the_call_through() -> None:
    seen: list[tuple[str, dict]] = []

    def confirm(name: str, arguments: dict) -> bool:
        seen.append((name, arguments))
        return True

    tools = (
        ToolSpec(
            "danger",
            "Needs approval.",
            OBJ,
            lambda: "ok",
            requires_confirmation=True,
        ),
    )
    script = Script(reply(calls=(call("danger", {}),)), reply("o"), reply("o"))
    agent, _, _ = make(script, tools=tools, confirm=confirm)
    agent.run("go")
    assert seen == [("danger", {})]
    assert script.requests[1].messages[2]["text"] == "ok"


def test_structured_protocol_with_one_repair_turn() -> None:
    script = Script(
        reply("I will add them"),
        reply('```json\n{"tool": "add", "arguments": {"a": 4, "b": 5}}\n```'),
        reply('{"tool": "final", "answer": "9"}'),
        reply('{"tool": "final", "answer": "9 from add"}'),
    )
    agent, board, _ = make(script, entry=SMALL)
    assert agent.run("add 4 and 5") == "9 from add"
    first, repair = script.requests[0], script.requests[1]
    assert first.tools == () and first.schema is not None
    assert "final" in first.schema["properties"]["tool"]["enum"]
    assert "- add(a: integer, b: integer)" in first.system
    assert "Reply with ONE JSON object" in first.system
    last = repair.messages[-1]["text"]
    assert last.startswith("INVALID: the reply is not valid JSON")
    assert repair.messages[-2]["text"] == "I will add them"
    after = script.requests[2].messages
    assert after[-1]["text"] == "RESULT of add:\n9"
    assert statuses(board)['add {"a": 4, "b": 5}'] == "done"


@pytest.mark.parametrize(
    ("bad", "problem"),
    [
        ("nonsense", "not valid JSON"),
        ("[1]", 'a "tool" field'),
        ('{"tool": "ghost"}', "unknown tool 'ghost'"),
        ('{"tool": "final"}', "non-empty"),
        ('{"tool": "add", "arguments": {"a": 1}}', "required field 'b'"),
    ],
)
def test_two_invalid_actions_block_the_card(bad: str, problem: str) -> None:
    script = Script(reply(bad), reply(bad))
    agent, board, _ = make(script, entry=SMALL)
    answer = agent.run("go")
    assert answer.startswith("Invalid action:") and problem in answer
    assert statuses(board)["invalid action"] == "blocked"
    assert board.snapshot()[0][0].status == "failed"
    assert agent.memory() == []


def test_step_limit_fails_the_run() -> None:
    replies = [
        reply(calls=(call("add", {"a": 1, "b": 1}, str(i)),)) for i in range(3)
    ]
    agent, board, _ = make(Script(*replies), max_steps=3)
    assert "step limit (3)" in agent.run("loop")
    assert board.snapshot()[0][0].status == "failed"


def test_context_window_drops_the_oldest_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = load_settings("agent")
    monkeypatch.setattr(
        agent_mod,
        "load_settings",
        lambda name: {
            **real,
            "context_budget_chars": 1,
            "self_check_turns": 0,
        },
    )
    replies = [
        reply(calls=(call("add", {"a": 1, "b": i}, str(i)),)) for i in range(3)
    ]
    script = Script(*replies, reply("end"))
    agent, _, _ = make(script)
    assert agent.run("many") == "end"
    last = script.requests[-1].messages
    assert len([t for t in last if t["role"] == "assistant"]) == 1
    assert last[2]["text"] == "3"


def _wait_for_question(agent: Agent) -> None:
    for _ in range(300):
        if agent.pending_questions():
            return
        time.sleep(0.01)
    raise AssertionError("no question was asked")


def test_ask_user_pauses_and_resumes() -> None:
    asked: list[tuple[str, str]] = []
    script = Script(
        reply(calls=(call("ask_user", {"question": "Which unit?"}),)),
        reply("done in mm"),
        reply("done in mm"),
    )
    board = TaskBoard()
    agent = Agent(script, NATIVE, "m", board=board)
    agent._dialogue._on_question = lambda who, q: asked.append((who, q))
    out: list[str] = []
    worker = threading.Thread(target=lambda: out.append(agent.run("convert")))
    worker.start()
    _wait_for_question(agent)
    assert agent.pending_questions() == [(agent.id, "Which unit?")]
    assert board.snapshot()[0][0].status == "waiting"
    assert any(c.status == "blocked" for c in board.snapshot()[1])
    agent.provide_answer("mm")
    worker.join(5)
    assert out == ["done in mm"]
    assert asked == [(agent.id, "Which unit?")]
    assert script.requests[1].messages[2]["text"] == "mm"
    assert board.snapshot()[0][0].status == "done"


def test_ask_user_through_an_asker_callback() -> None:
    script = Script(
        reply(calls=(call("ask_user", {"question": "Which?"}),)),
        reply("ok"),
        reply("ok"),
    )
    agent = Agent(script, NATIVE, "m")
    agent._dialogue._asker = lambda q: "blue"
    assert agent.run("pick") == "ok"
    assert script.requests[1].messages[2]["text"] == "blue"


def test_ask_user_refuses_two_questions() -> None:
    script = Script(
        reply(calls=(call("ask_user", {"question": "a? b?"}),)),
        reply("x"),
        reply("x"),
    )
    agent, _, _ = make(script)
    agent.run("q")
    assert "exactly one question" in script.requests[1].messages[2]["text"]


def test_cancel_releases_a_waiting_question() -> None:
    script = Script(reply(calls=(call("ask_user", {"question": "ok?"}),)))
    agent, board, _ = make(script)
    out: list[str] = []
    worker = threading.Thread(target=lambda: out.append(agent.run("q")))
    worker.start()
    _wait_for_question(agent)
    agent.cancel()
    worker.join(5)
    assert out == ["Cancelled."]
    assert board.snapshot()[0][0].status == "failed"
    assert agent.run("again") == "Cancelled."


def test_delegate_runs_a_child_agent_on_its_own_node() -> None:
    script = Script(
        reply(calls=(call("delegate", {"task": "inner", "role": "helper"}),)),
        reply("outer done"),
        reply("outer done"),
        inner=[reply("inner answer"), reply("inner answer")],
    )
    agent, board, _ = make(script)
    assert agent.run("outer") == "outer done"
    agents = board.snapshot()[0]
    assert [a.role for a in agents] == ["main", "helper"]
    assert agents[1].parent_id == agent.id and agents[1].status == "done"
    child = next(
        r for r in script.requests if "TASK: inner" in r.messages[0]["text"]
    )
    assert "delegate" not in {t["name"] for t in child.tools}
    assert of_task(script, "outer")[1].messages[2]["text"] == "inner answer"
    card = next(c for c in board.snapshot()[1] if c.title == "inner")
    assert card.parent_id is not None


def test_parallel_delegates_and_a_failed_child() -> None:
    loop = [reply(calls=(call("add", {"a": 1, "b": 1}),)) for _ in range(12)]
    script = Script(
        reply(
            calls=(
                call("delegate", {"task": "one"}, "1"),
                call("delegate", {"task": "two"}, "2"),
            )
        ),
        reply("joined"),
        reply("joined"),
        one=[reply("ONE"), reply("ONE")],
        two=loop,
    )
    agent, _, _ = make(script, max_steps=20)
    assert agent.run("fan out") == "joined"
    results = tool_texts(of_task(script, "fan out")[1])
    assert results[0] == "ONE"
    assert results[1].startswith("tool failed: sub-agent failed")


def test_a_child_provider_error_reaches_the_parent_card() -> None:
    outer = Script(
        reply(calls=(call("delegate", {"task": "inner"}),)),
        reply("ok"),
        reply("ok"),
    )

    def route(request: ChatRequest) -> ChatResponse:
        if "TASK: inner" in request.messages[0]["text"]:
            raise ProviderError("down", provider="fake")
        return outer(request)

    agent = Agent(route, NATIVE, "m", tools=(ADD,))
    assert agent.run("outer") == "ok"
    assert "down" in outer.requests[1].messages[2]["text"]


def test_provider_error_marks_the_agent_failed_and_propagates() -> None:
    def down(request: ChatRequest) -> ChatResponse:
        raise ProviderError("offline", provider="fake")

    agent = Agent(down, NATIVE, "m")
    with pytest.raises(ProviderError):
        agent.run("x")
    assert agent.board.snapshot()[0][0].status == "failed"


def test_an_entry_without_a_declared_protocol_refuses_to_start() -> None:
    with pytest.raises(ProviderError, match="tool_protocol"):
        Agent(Script(), {"provider_id": "x"}, "m")


def test_no_web_search_when_the_provider_declares_none() -> None:
    entry = {k: v for k, v in NATIVE.items() if k != "server_web_search"}
    script = Script(reply("a"), reply("a"))
    agent, _, _ = make(script, entry=entry)
    agent.run("q")
    assert script.requests[0].web_search is False


def test_self_check_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    real = load_settings("agent")
    monkeypatch.setattr(
        agent_mod,
        "load_settings",
        lambda name: {**real, "self_check_turns": 0},
    )
    script = Script(reply("only once"))
    agent, _, _ = make(script)
    assert agent.run("q") == "only once"
    assert len(script.requests) == 1


def test_workflow_rules_memory_and_registration() -> None:
    script = Script(reply("a"), reply("a"), reply("b"), reply("b"))
    agent, _, _ = make(script, output_rules=("QUOTE RULE: price only.",))
    agent.set_workflow([("s1", "First"), ("s2", "Second")])
    agent.go_to_step(1)
    assert agent.current_step() == 1
    noop = ToolSpec("noop", "Does nothing.", OBJ, lambda: "")
    agent.register_tool(noop)
    assert [t.name for t in agent.tools()] == ["add", "noop"]
    agent.run("one")
    agent.run("two")
    assert len(agent.memory()) == 2
    first = script.requests[0]
    assert "QUOTE RULE" in first.system
    assert "EARLIER" not in first.messages[0]["text"]
    assert "Second" in first.messages[0]["text"]
    assert "EARLIER" in script.requests[2].messages[0]["text"]


def test_legacy_names_stay_importable() -> None:
    assert epy_agent.Tool is Tool is ToolSpec
    assert ToolAction("x").arguments == {}
