"""Tests for the workspace composition."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._bridge import PromptBridge
from epy_agent._assistant._widgets.agent_chat import ConfirmCard
from epy_agent._assistant._widgets.workspace import AgentWorkspace
from epy_agent._core._utils._board import AgentNode, TaskBoard


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(
        str(tmp_path / "layout.ini"), QSettings.Format.IniFormat
    )


def _drain(qapp: QApplication, worker: threading.Thread) -> None:
    while worker.is_alive():
        qapp.processEvents()
        worker.join(0.01)
    qapp.processEvents()


def test_live_board_reaches_both_panels(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    earlier = board.add_card("antes", "main")
    ws = AgentWorkspace(board, settings=_settings(tmp_path))
    assert ws.kanban.column_of(earlier.id) == "todo"

    def work() -> None:
        board.add_agent(AgentNode("sub", "Sub", "w", "main", "running"))
        card = board.add_card("vivo", "sub")
        board.move(card.id, "doing")

    worker = threading.Thread(target=work)
    worker.start()
    _drain(qapp, worker)
    assert ws.map.current_title("sub") == "vivo"
    assert "En curso (1)" in ws.kanban.headers["doing"].text()
    ws.map.tree.itemClicked.emit(ws.map.item_of("main"), 0)
    assert list(ws.kanban.widgets) == [earlier.id]
    ws.close()


def test_status_line(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    ws = AgentWorkspace(board, settings=_settings(tmp_path), language="en")
    assert ws.status_line.text() == (
        "Provider: no model | Model: no model | Protocol: -"
    )
    ws.set_runtime("ollama", "qwen", "structured_text")
    assert ws.status_line.text() == (
        "Provider: ollama | Model: qwen | Protocol: structured text"
    )
    ws.set_runtime("a", "b", "native")
    assert "Protocol: native" in ws.status_line.text()
    ws.close()


def test_layout_persists(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    ws = AgentWorkspace(board, settings=settings)
    ws.resize(900, 600)
    ws.show()
    ws.board_toggle.click()
    ws.main.setSizes([300, 600])
    ws.main.splitterMoved.emit(300, 1)
    assert ws.kanban.isHidden() and not ws.side.isHidden()
    ws.map_toggle.click()
    assert ws.side.isHidden()
    saved = ws.layout_state()
    ws.close()
    again = AgentWorkspace(board, settings=_settings(tmp_path))
    assert again.layout_state()["map"] is False
    assert again.layout_state()["board"] is False
    left, right = again.layout_state()["main"]
    assert abs(right / left - saved["main"][1] / saved["main"][0]) < 0.1
    again.close()


def test_default_layout(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    ws = AgentWorkspace(board, settings=_settings(tmp_path))
    state = ws.layout_state()
    assert state["map"] is True and state["board"] is True
    ws.close()


def test_default_store_is_the_catalog_one(
    qapp: QApplication, board: TaskBoard
) -> None:
    ws = AgentWorkspace(board)
    assert ws._settings.organizationName() == "epy_agent"
    ws.bridge.close()
    ws.deleteLater()


def test_question_and_confirmation_reach_the_chat(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    prompts = PromptBridge()
    ws = AgentWorkspace(board, prompts, settings=_settings(tmp_path))
    ws.show()
    out: dict[str, object] = {}

    def run() -> None:
        out["a"] = prompts.ask_user("¿Cuál?")
        out["ok"] = prompts.confirm("run_python", "print(1)")

    worker = threading.Thread(target=run)
    worker.start()
    while ws.chat.question is None:
        qapp.processEvents()
    assert ws.chat.focusWidget() is ws.chat.question.input
    ws.chat.question.input.setText("esta")
    ws.chat.question.submit()
    cards: list[ConfirmCard] = []
    while not cards:
        qapp.processEvents()
        cards = ws.chat.findChildren(ConfirmCard)
    cards[0].approve_button.click()
    _drain(qapp, worker)
    assert out == {"a": "esta", "ok": True}
    ws.close()
