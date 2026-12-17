"""Tests for the task board."""

from __future__ import annotations

import pytest

from epy_agent._core._utils._board import AgentNode, BoardEvent, TaskBoard


def _board() -> tuple[TaskBoard, list[BoardEvent]]:
    board = TaskBoard()
    events: list[BoardEvent] = []
    board.subscribe(events.append)
    board.add_agent(AgentNode("a", "main", "lead", None, "idle"))
    return board, events


def test_agent_lifecycle_and_events():
    board, events = _board()
    child = board.add_agent(AgentNode("b", "sub", "worker", "a", "idle"))
    assert child.parent_id == "a"
    node = board.set_agent_status("b", "running")
    assert node.status == "running"
    assert [e.kind for e in events] == [
        "agent_added", "agent_added", "agent_status"
    ]
    assert board.snapshot()[0][1].status == "running"


def test_agent_rejections():
    board, _ = _board()
    with pytest.raises(ValueError):
        board.add_agent(AgentNode("a", "x", "x", None, "idle"))
    with pytest.raises(KeyError):
        board.add_agent(AgentNode("z", "x", "x", "nope", "idle"))
    with pytest.raises(KeyError):
        board.set_agent_status("nope", "done")


def test_cards_move_update_children():
    board, events = _board()
    root = board.add_card("plan", "a")
    sub = board.add_card("step", "a", root.id)
    assert board.children(root.id) == [sub]
    doing = board.move(sub.id, "doing")
    assert doing.started_at is not None and doing.finished_at is None
    again = board.move(sub.id, "doing")
    assert again.started_at == doing.started_at
    blocked = board.move(sub.id, "blocked")
    assert blocked.started_at == doing.started_at
    done = board.move(sub.id, "done")
    assert done.finished_at is not None
    assert board.update(sub.id, "ok").detail == "ok"
    assert events[-1].kind == "card_updated"
    assert events[-1].card is not None
    assert board.snapshot()[1][0].id == root.id


def test_card_rejections():
    board, _ = _board()
    with pytest.raises(KeyError):
        board.add_card("t", "nope")
    with pytest.raises(KeyError):
        board.add_card("t", "a", "nope")
    with pytest.raises(KeyError):
        board.move("nope", "done")
    with pytest.raises(KeyError):
        board.children("nope")


def test_unsubscribe_stops_events():
    board = TaskBoard()
    seen: list[BoardEvent] = []
    off = board.subscribe(seen.append)
    board.add_agent(AgentNode("a", "m", "r", None, "idle"))
    off()
    off()
    board.add_agent(AgentNode("b", "m", "r", None, "idle"))
    assert len(seen) == 1
