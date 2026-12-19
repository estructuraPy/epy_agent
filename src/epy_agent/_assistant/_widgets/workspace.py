"""The agent workspace: chat, agent map and kanban in collapsible splits."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from epy_agent._assistant._widgets._bridge import (
    BoardBridge,
    Pending,
    PromptBridge,
)
from epy_agent._assistant._widgets._text import Texts, Theme, load_ui
from epy_agent._assistant._widgets.agent_chat import AgentChat
from epy_agent._assistant._widgets.agent_map import AgentMapPanel
from epy_agent._assistant._widgets.appearance import AppearanceDialog
from epy_agent._assistant._widgets.kanban import KanbanPanel
from epy_agent._core._loaders._loader import require
from epy_agent._core._utils._board import BoardEvent, TaskBoard

__all__ = ["AgentWorkspace"]


def _sizes(state: dict[str, Any], key: str, default: list[int]) -> list[int]:
    """Return the saved splitter sizes, or the catalog weights."""
    saved = state.get(key)
    return [int(v) for v in saved] if saved else default


class AgentWorkspace(QWidget):
    """The chat as the main area, with the agent map and kanban beside it.

    Args:
        board: The task board to follow.
        prompts: Bridge a worker thread calls to ask or confirm.
        language: Label language; ``None`` takes the catalog default.
        theme: Palette name; ``None`` takes the catalog default.
        settings: Where the layout persists; ``None`` opens the store
            the catalog names.
        clock: Time source of the elapsed labels.
    """

    def __init__(
        self,
        board: TaskBoard,
        prompts: PromptBridge | None = None,
        *,
        language: str | None = None,
        theme: str | None = None,
        settings: QSettings | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Build the workspace and restore its saved layout."""
        super().__init__()
        ui = load_ui()
        self._ui = ui
        self.texts = Texts(language)
        self._settings = settings or QSettings(
            require(ui, "settings_organization"),
            require(ui, "settings_application"),
        )
        saved = self._settings.value(require(ui, "theme_key"))
        self.theme = Theme(theme or (str(saved) if saved else None))
        self.setStyleSheet(self.theme.stylesheet())
        self.board = board
        self.prompts = prompts or PromptBridge(self)
        self.chat = AgentChat(self.texts)
        self.map = AgentMapPanel(self.texts, self.theme)
        self.kanban = KanbanPanel(self.texts, self.theme, clock=clock)

        outer = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.status_line = QLabel()
        self.status_line.setObjectName("StatusLine")
        bar.addWidget(self.status_line, 1)
        self.map_toggle = self._toggle_button("show_map", self.map)
        self.board_toggle = self._toggle_button("show_board", self.kanban)
        self.appearance_button = QPushButton(self.texts.t("appearance"))
        self.appearance_button.clicked.connect(self.choose_theme)
        bar.addWidget(self.appearance_button)
        bar.addWidget(self.map_toggle)
        bar.addWidget(self.board_toggle)
        outer.addLayout(bar)

        self.side = QSplitter(Qt.Orientation.Vertical)
        self.side.addWidget(self.map)
        self.side.addWidget(self.kanban)
        self.main = QSplitter(Qt.Orientation.Horizontal)
        self.main.addWidget(self.chat)
        self.main.addWidget(self.side)
        self.main.setChildrenCollapsible(True)
        self.side.setChildrenCollapsible(True)
        outer.addWidget(self.main, 1)

        self.set_runtime("", "", "")
        self._restore_layout()
        self.main.splitterMoved.connect(self._save_layout)
        self.side.splitterMoved.connect(self._save_layout)

        self.map.agent_selected.connect(self.kanban.set_agent_filter)
        self.prompts.question_requested.connect(self._question)
        self.prompts.confirmation_requested.connect(self._confirmation)
        self.bridge = BoardBridge(board, self)
        self.bridge.board_event.connect(
            self._on_event, Qt.ConnectionType.QueuedConnection
        )
        agents, cards = board.snapshot()
        self.map.load(agents, cards)
        self.kanban.load(cards)

    # -- runtime line -------------------------------------------------
    def set_runtime(self, provider: str, model: str, protocol: str) -> None:
        """Show the active provider, model and tool protocol."""
        t = self.texts.t
        self.status_line.setText(
            t(
                "status_line",
                {
                    "provider": provider or t("no_model"),
                    "model": model or t("no_model"),
                    "protocol": (
                        t(f"protocol_{protocol}") if protocol else "-"
                    ),
                },
            )
        )

    # -- events -------------------------------------------------------
    def _on_event(self, event: BoardEvent) -> None:
        self.map.apply(event)
        self.kanban.apply(event)

    def _question(self, question: str, pending: Pending) -> None:
        self.chat.show_question(question, pending)

    def _confirmation(
        self, tool: str, summary: str, pending: Pending
    ) -> None:
        self.chat.show_confirmation(tool, summary, pending)

    # -- appearance ---------------------------------------------------
    def apply_theme(self, name: str) -> None:
        """Switch the palette everywhere and remember the choice."""
        self.theme = Theme(name)
        self.setStyleSheet(self.theme.stylesheet())
        self.map.set_theme(self.theme)
        self.kanban.set_theme(self.theme)
        self._settings.setValue(require(self._ui, "theme_key"), name)
        self._settings.sync()

    def choose_theme(self) -> None:
        """Open the thumbnail selector and apply the picked theme."""
        dialog = AppearanceDialog(self.texts, self.theme.name)
        dialog.exec()
        if dialog.chosen != self.theme.name:
            self.apply_theme(dialog.chosen)

    # -- layout -------------------------------------------------------
    def _toggle_button(self, key: str, panel: QWidget) -> QPushButton:
        button = QPushButton(self.texts.t(key))
        button.setCheckable(True)
        button.setChecked(True)
        button.toggled.connect(lambda shown: self._show_panel(panel, shown))
        return button

    def _show_panel(self, panel: QWidget, shown: bool) -> None:
        panel.setVisible(shown)
        self.side.setVisible(
            not self.map.isHidden() or not self.kanban.isHidden()
        )
        self._save_layout()

    def layout_state(self) -> dict[str, Any]:
        """Return the state that persists between sessions."""
        return {
            "main": self.main.sizes(),
            "side": self.side.sizes(),
            "map": self.map_toggle.isChecked(),
            "board": self.board_toggle.isChecked(),
        }

    def _save_layout(self, *_: int) -> None:
        key = require(self._ui, "layout_key")
        self._settings.setValue(key, json.dumps(self.layout_state()))
        self._settings.sync()

    def _restore_layout(self) -> None:
        key = require(self._ui, "layout_key")
        raw = self._settings.value(key)
        weights = require(self._ui, "default_splitter_weights")
        shown = require(self._ui, "default_panels_shown")
        state: dict[str, Any] = (
            json.loads(str(raw)) if raw is not None else {}
        )
        self.main.setSizes(
            _sizes(state, "main", [weights["chat"], weights["side"]])
        )
        self.side.setSizes(
            _sizes(state, "side", [weights["map"], weights["board"]])
        )
        self.map_toggle.setChecked(bool(state.get("map", shown["map"])))
        self.board_toggle.setChecked(
            bool(state.get("board", shown["board"]))
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        """Stop listening to the board and save the layout."""
        self.bridge.close()
        self._save_layout()
        super().closeEvent(event)
