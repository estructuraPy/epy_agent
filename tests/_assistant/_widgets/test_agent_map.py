"""Tests for the agent map."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._text import Texts, Theme
from epy_agent._assistant._widgets.agent_map import AgentMapPanel
from epy_agent._core._utils._board import AgentNode, BoardEvent, TaskBoard


def _panel(board: TaskBoard) -> AgentMapPanel:
    panel = AgentMapPanel(Texts("es"), Theme())
    panel.load(*board.snapshot())
    return panel


def test_tree_status_and_current_card(
    qapp: QApplication, board: TaskBoard
) -> None:
    board.add_agent(AgentNode("sub", "Sub", "worker", "main", "idle"))
    card = board.add_card("Paso uno", "sub")
    board.move(card.id, "doing")
    panel = _panel(board)
    assert panel.item_of("sub").parent() is panel.item_of("main")
    assert panel.status_text("main") == "En ejecución"
    assert panel.current_title("sub") == "Paso uno"
    board.move(card.id, "done")
    done = board.snapshot()[1][0]
    panel.apply(BoardEvent("card_moved", None, done))
    assert panel.current_title("sub") == ""
    other = board.add_card("Otro", "sub")
    panel.apply(BoardEvent("card_added", None, other))
    assert panel.current_title("sub") == ""


def test_waiting_agent_is_highlighted(
    qapp: QApplication, board: TaskBoard
) -> None:
    panel = _panel(board)
    assert panel.waiting_agents() == []
    waiting = AgentNode("main", "Main", "lead", None, "waiting")
    panel.apply(BoardEvent("agent_status", waiting, None))
    assert panel.waiting_agents() == ["main"]
    brush = panel.item_of("main").background(0)
    assert brush.color().name() == Theme().color("waiting_row")
    panel.apply(
        BoardEvent(
            "agent_status",
            AgentNode("main", "Main", "lead", None, "done"),
            None,
        )
    )
    assert panel.item_of("main").background(0).color().name() != (
        Theme().color("waiting_row")
    )


def test_click_filters_and_toggles(
    qapp: QApplication, board: TaskBoard
) -> None:
    board.add_agent(AgentNode("sub", "Sub", "worker", "main", "idle"))
    panel = _panel(board)
    picked: list[object] = []
    panel.agent_selected.connect(picked.append)
    panel.tree.itemClicked.emit(panel.item_of("sub"), 0)
    panel.tree.itemClicked.emit(panel.item_of("sub"), 0)
    panel.tree.itemClicked.emit(panel.item_of("main"), 0)
    panel.all_button.click()
    assert picked == ["sub", None, "main", None]


def test_repeated_agent_event_keeps_one_item(
    qapp: QApplication, board: TaskBoard
) -> None:
    panel = _panel(board)
    agent = board.snapshot()[0][0]
    panel.apply(BoardEvent("agent_added", agent, None))
    assert panel.tree.topLevelItemCount() == 1
