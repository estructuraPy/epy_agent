"""Carry board events from worker threads to the Qt thread."""

from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from epy_agent._core._utils._board import BoardEvent, TaskBoard

__all__ = ["BoardBridge", "Pending", "PromptBridge"]


class BoardBridge(QObject):
    """Re-emit every board event as a Qt signal.

    The board announces in the thread that mutated it; connecting the
    ``event`` signal with a queued connection delivers it in the thread
    this object lives in.
    """

    board_event = Signal(object)

    def __init__(self, board: TaskBoard, parent: QObject | None = None):
        """Subscribe to ``board``."""
        super().__init__(parent)
        self._unsubscribe: Callable[[], None] | None = board.subscribe(
            self._relay
        )

    def _relay(self, event: BoardEvent) -> None:
        self.board_event.emit(event)

    def close(self) -> None:
        """Stop listening to the board."""
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None


class Pending:
    """One answer a worker thread waits for."""

    def __init__(self) -> None:
        """Start unanswered."""
        self._event = threading.Event()
        self.value: object = None

    def resolve(self, value: object) -> None:
        """Deliver the answer and wake the waiting thread."""
        self.value = value
        self._event.set()

    def wait(self) -> object:
        """Block until the answer arrives and return it."""
        self._event.wait()
        return self.value


class PromptBridge(QObject):
    """Let a worker thread ask the user and block for the answer."""

    question_requested = Signal(str, object)
    confirmation_requested = Signal(str, str, object)

    def ask_user(self, question: str) -> str:
        """Show ``question`` in the chat; block until it is answered."""
        pending = Pending()
        self.question_requested.emit(question, pending)
        return str(pending.wait())

    def confirm(self, tool: str, summary: str) -> bool:
        """Show an approve/deny card; block until the user decides."""
        pending = Pending()
        self.confirmation_requested.emit(tool, summary, pending)
        return bool(pending.wait())
