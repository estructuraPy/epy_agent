"""Tests for the thread bridges."""

from __future__ import annotations

import threading

from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._bridge import (
    BoardBridge,
    Pending,
    PromptBridge,
)
from epy_agent._core._utils._board import BoardEvent, TaskBoard


def test_events_cross_threads_queued(
    qapp: QApplication, board: TaskBoard
) -> None:
    bridge = BoardBridge(board)
    got: list[BoardEvent] = []
    seen_thread: list[int] = []

    def slot(event: BoardEvent) -> None:
        got.append(event)
        seen_thread.append(threading.get_ident())

    from PySide6.QtCore import Qt

    bridge.board_event.connect(slot, Qt.ConnectionType.QueuedConnection)
    worker = threading.Thread(target=lambda: board.add_card("t", "main"))
    worker.start()
    worker.join()
    assert got == []
    qapp.processEvents()
    assert [e.kind for e in got] == ["card_added"]
    assert seen_thread == [threading.get_ident()]
    bridge.close()
    bridge.close()
    board.add_card("u", "main")
    qapp.processEvents()
    assert len(got) == 1


def test_pending_resolves() -> None:
    pending = Pending()
    pending.resolve("x")
    assert pending.wait() == "x"


def test_prompt_bridge_blocks_until_answered(qapp: QApplication) -> None:
    bridge = PromptBridge()
    bridge.question_requested.connect(lambda q, p: p.resolve(q + "!"))
    bridge.confirmation_requested.connect(
        lambda tool, summary, p: p.resolve(tool == "ok")
    )
    out: dict[str, object] = {}

    def run() -> None:
        out["a"] = bridge.ask_user("why")
        out["b"] = bridge.confirm("ok", "s")

    worker = threading.Thread(target=run)
    worker.start()
    while worker.is_alive():
        qapp.processEvents()
        worker.join(0.01)
    assert out == {"a": "why!", "b": True}
