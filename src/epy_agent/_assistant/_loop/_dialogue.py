"""The single channel through which agents ask the user one question."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

__all__ = ["CancelledError", "Dialogue"]


class CancelledError(Exception):
    """The run was cancelled while it waited for an answer."""


@dataclass
class _Pending:
    agent_id: str
    question: str
    answered: threading.Event = field(default_factory=threading.Event)
    answer: str = ""


class Dialogue:
    """Questions waiting for the user, shared by an agent and its children."""

    def __init__(
        self,
        on_question: Callable[[str, str], None] | None = None,
        asker: Callable[[str], str] | None = None,
    ) -> None:
        """Start empty.

        ``on_question(agent_id, question)`` is told of each question;
        the answer then arrives through :meth:`answer`. ``asker`` is the
        other way: a function that blocks until the user answers, such
        as a user-interface prompt, and returns the answer itself.
        """
        self._asker = asker
        self._lock = threading.Lock()
        self._pending: list[_Pending] = []
        self._on_question = on_question
        self._cancelled = threading.Event()

    def ask(self, agent_id: str, question: str) -> str:
        """Block until the user answers ``question``; return the answer."""
        if self._cancelled.is_set():
            raise CancelledError("the run was cancelled")
        if self._asker is not None:
            answer = self._asker(question)
            if self._cancelled.is_set():
                raise CancelledError("the run was cancelled")
            return answer
        item = _Pending(agent_id, question)
        with self._lock:
            self._pending.append(item)
        if self._on_question is not None:
            self._on_question(agent_id, question)
        item.answered.wait()
        if self._cancelled.is_set():
            raise CancelledError("the run was cancelled")
        return item.answer

    def answer(self, text: str) -> None:
        """Give the oldest waiting question its answer.

        Raises:
            LookupError: If no question is waiting.
        """
        with self._lock:
            if not self._pending:
                raise LookupError("no question is waiting for an answer")
            item = self._pending.pop(0)
        item.answer = text
        item.answered.set()

    def pending(self) -> list[tuple[str, str]]:
        """Return the waiting questions as ``(agent_id, question)``."""
        with self._lock:
            return [(p.agent_id, p.question) for p in self._pending]

    def cancel(self) -> None:
        """Wake every waiting question and refuse new ones."""
        self._cancelled.set()
        with self._lock:
            waiting, self._pending = self._pending, []
        for item in waiting:
            item.answered.set()

    @property
    def cancelled(self) -> bool:
        """Whether the run was cancelled."""
        return self._cancelled.is_set()
