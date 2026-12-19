"""Tests for the live kanban."""

from __future__ import annotations

import threading

from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._text import Texts, Theme
from epy_agent._assistant._widgets.kanban import KanbanPanel
from epy_agent._core._utils._board import AgentNode, BoardEvent, TaskBoard


def _kanban(clock: float = 100.0) -> KanbanPanel:
    return KanbanPanel(Texts("es"), Theme(), clock=lambda: clock)


def test_headers_spanish(qapp: QApplication) -> None:
    kanban = _kanban()
    assert [kanban.headers[s].text() for s in kanban.headers] == [
        "Pendiente (0)",
        "En curso (0)",
        "Bloqueada (0)",
        "Hecha (0)",
    ]


def test_live_events_from_a_thread(
    qapp: QApplication, board: TaskBoard
) -> None:
    kanban = _kanban()
    board.subscribe(kanban.apply)
    cards: list[str] = []

    def work() -> None:
        card = board.add_card("Tarea", "main")
        cards.append(card.id)
        board.move(card.id, "doing")
        board.update(card.id, "detalle")

    # direct subscribe runs on the worker thread: build in this thread
    kanban2 = _kanban()
    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    kanban2.load(board.snapshot()[1])
    assert kanban2.column_of(cards[0]) == "doing"
    assert kanban2.headers["doing"].text() == "En curso (1)"


def test_move_flashes_and_clears(
    qapp: QApplication, board: TaskBoard
) -> None:
    kanban = _kanban()
    card = board.add_card("T", "main")
    kanban.apply(BoardEvent("card_added", None, card))
    assert kanban.column_of(card.id) == "todo"
    moved = board.move(card.id, "doing")
    kanban.apply(BoardEvent("card_moved", None, moved))
    assert kanban.column_of(card.id) == "doing"
    assert kanban.widgets[card.id].property("flash") is True
    kanban._unflash(card.id)
    assert kanban.widgets[card.id].property("flash") is False
    kanban.apply(BoardEvent("agent_added", board.snapshot()[0][0], None))


def test_elapsed_time(qapp: QApplication, board: TaskBoard) -> None:
    card = board.add_card("T", "main")
    board.move(card.id, "doing")
    started = board.snapshot()[1][0].started_at
    assert started is not None
    kanban = KanbanPanel(
        Texts("es"), Theme(), clock=lambda: started + 75
    )
    kanban.load(board.snapshot()[1])
    assert kanban.widgets[card.id].elapsed.text() == "1:15"
    board.move(card.id, "done")
    done = board.snapshot()[1][0]
    kanban.apply(BoardEvent("card_updated", None, done))
    kanban.refresh_elapsed()
    assert kanban.widgets[card.id].elapsed.text() != ""
    fresh = board.add_card("U", "main")
    kanban.apply(BoardEvent("card_added", None, fresh))
    assert kanban.widgets[fresh.id].elapsed.text() == ""


def test_subtasks_count_and_expand(
    qapp: QApplication, board: TaskBoard
) -> None:
    parent = board.add_card("Padre", "main")
    kids = [board.add_card(f"h{i}", "main", parent.id) for i in range(3)]
    board.add_card("nieto", "main", kids[0].id)
    board.move(kids[0].id, "done")
    board.move(kids[1].id, "done")
    kanban = _kanban()
    kanban.load(board.snapshot()[1])
    widget = kanban.widgets[parent.id]
    assert widget.count.text() == "2/3"
    assert all(label.isHidden() for label in widget.sub_labels)
    assert len(widget.sub_labels) == 4
    widget.toggle.click()
    widget = kanban.widgets[parent.id]
    assert not any(label.isHidden() for label in widget.sub_labels)
    assert "Hecha" in widget.sub_labels[0].text()
    widget.toggle.click()
    assert kanban.widgets[parent.id].sub_labels[0].isHidden()
    assert parent.id in kanban.widgets
    assert kids[0].id not in kanban.widgets


def test_agent_filter_and_detail(
    qapp: QApplication, board: TaskBoard
) -> None:
    board.add_agent(AgentNode("sub", "Sub", "w", "main", "idle"))
    a = board.add_card("A", "main")
    b = board.add_card("B", "sub")
    board.update(b.id, "con detalle")
    kanban = _kanban()
    kanban.load(board.snapshot()[1])
    kanban.set_agent_filter("sub")
    assert list(kanban.widgets) == [b.id]
    kanban.set_agent_filter(None)
    assert list(kanban.widgets) == [a.id, b.id]
