"""A thread-safe task board: agents, task cards and change events.

The board holds no Qt and no model code. Every mutation replaces the
frozen record it changes with a new one, then tells the subscribers
synchronously, in the caller's thread; a user interface marshals the
events to its own thread.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

__all__ = [
    "AgentNode",
    "AgentStatus",
    "BoardEvent",
    "CardStatus",
    "EventKind",
    "TaskBoard",
    "TaskCard",
]

AgentStatus = Literal["idle", "running", "waiting", "done", "failed"]
CardStatus = Literal["todo", "doing", "blocked", "done"]
EventKind = Literal[
    "agent_added", "agent_status", "card_added", "card_moved", "card_updated"
]


@dataclass(frozen=True)
class AgentNode:
    """One agent on the map, linked to the agent that spawned it."""

    id: str
    name: str
    role: str
    parent_id: str | None
    status: AgentStatus


@dataclass(frozen=True)
class TaskCard:
    """One task or subtask on the kanban."""

    id: str
    title: str
    status: CardStatus
    agent_id: str
    parent_id: str | None
    detail: str
    started_at: float | None
    finished_at: float | None


@dataclass(frozen=True)
class BoardEvent:
    """A change the board announces to its subscribers."""

    kind: EventKind
    agent: AgentNode | None
    card: TaskCard | None


Listener = Callable[[BoardEvent], None]


class TaskBoard:
    """The agents and cards of one conversation, safe across threads."""

    def __init__(self) -> None:
        """Start with an empty board."""
        self._lock = threading.RLock()
        self._agents: dict[str, AgentNode] = {}
        self._cards: dict[str, TaskCard] = {}
        self._listeners: dict[int, Listener] = {}
        self._listener_ids = itertools.count()
        self._card_ids = itertools.count(1)

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Register ``listener``; the returned callable removes it."""
        with self._lock:
            key = next(self._listener_ids)
            self._listeners[key] = listener

        def unsubscribe() -> None:
            with self._lock:
                self._listeners.pop(key, None)

        return unsubscribe

    def _emit(self, event: BoardEvent) -> None:
        with self._lock:
            listeners = list(self._listeners.values())
        for listener in listeners:
            listener(event)

    def add_agent(self, agent: AgentNode) -> AgentNode:
        """Add ``agent``; refuse a repeated id or an unknown parent."""
        with self._lock:
            if agent.id in self._agents:
                raise ValueError(f"agent {agent.id!r} already on the board")
            if agent.parent_id and agent.parent_id not in self._agents:
                raise KeyError(f"unknown parent agent {agent.parent_id!r}")
            self._agents[agent.id] = agent
            event = BoardEvent("agent_added", agent, None)
            self._emit(event)
        return agent

    def set_agent_status(
        self, agent_id: str, status: AgentStatus
    ) -> AgentNode:
        """Change the status of one agent."""
        with self._lock:
            agent = replace(self._agent(agent_id), status=status)
            self._agents[agent_id] = agent
            self._emit(BoardEvent("agent_status", agent, None))
        return agent

    def add_card(
        self, title: str, agent_id: str, parent_id: str | None = None
    ) -> TaskCard:
        """Add a ``todo`` card owned by ``agent_id``."""
        with self._lock:
            self._agent(agent_id)
            if parent_id is not None:
                self._card(parent_id)
            card = TaskCard(
                id=f"c{next(self._card_ids)}",
                title=title,
                status="todo",
                agent_id=agent_id,
                parent_id=parent_id,
                detail="",
                started_at=None,
                finished_at=None,
            )
            self._cards[card.id] = card
            self._emit(BoardEvent("card_added", None, card))
        return card

    def move(self, card_id: str, status: CardStatus) -> TaskCard:
        """Move a card to ``status``, stamping its start and end times."""
        with self._lock:
            card = self._card(card_id)
            now = time.time()
            started = card.started_at
            if status == "doing" and started is None:
                started = now
            finished = now if status == "done" else None
            card = replace(
                card,
                status=status,
                started_at=started,
                finished_at=finished,
            )
            self._cards[card_id] = card
            self._emit(BoardEvent("card_moved", None, card))
        return card

    def update(self, card_id: str, detail: str) -> TaskCard:
        """Replace the detail text of a card."""
        with self._lock:
            card = replace(self._card(card_id), detail=detail)
            self._cards[card_id] = card
            self._emit(BoardEvent("card_updated", None, card))
        return card

    def snapshot(self) -> tuple[list[AgentNode], list[TaskCard]]:
        """Return a copy of every agent and card, in creation order."""
        with self._lock:
            return list(self._agents.values()), list(self._cards.values())

    def children(self, card_id: str) -> list[TaskCard]:
        """Return the subtasks of ``card_id``."""
        with self._lock:
            self._card(card_id)
            return [c for c in self._cards.values() if c.parent_id == card_id]

    def _agent(self, agent_id: str) -> AgentNode:
        try:
            return self._agents[agent_id]
        except KeyError:
            raise KeyError(f"unknown agent {agent_id!r}") from None

    def _card(self, card_id: str) -> TaskCard:
        try:
            return self._cards[card_id]
        except KeyError:
            raise KeyError(f"unknown card {card_id!r}") from None
