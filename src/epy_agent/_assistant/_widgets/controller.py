"""Connect an agent session to the workspace widgets.

The session runs on a worker thread; prompts and confirmations reach the
user through the workspace's prompt bridge, which blocks that thread
until the user decides, and answers return to the chat through a queued
signal.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from epy_agent._assistant._sessions.agent_session import AgentSession
from epy_agent._assistant._widgets.workspace import AgentWorkspace
from epy_agent._core._utils._board import TaskBoard

__all__ = ["AgentController", "open_agent_workspace"]


class AgentController(QObject):
    """Run each chat message through the session on a worker thread."""

    answered = Signal(str)

    def __init__(
        self, workspace: AgentWorkspace, session: AgentSession
    ) -> None:
        """Wire ``workspace`` to ``session``."""
        super().__init__(workspace)
        self.workspace = workspace
        self.session = session
        self.thread: threading.Thread | None = None
        self.answered.connect(workspace.chat.add_agent_message)
        workspace.chat.message_submitted.connect(self.submit)
        workspace.set_runtime(
            session.provider, session.model, session.protocol
        )

    def submit(self, message: str) -> None:
        """Start one run for ``message`` unless one is still running."""
        if self.thread is not None and self.thread.is_alive():
            return
        self.thread = threading.Thread(
            target=self._work, args=(message,), name="agent-run"
        )
        self.thread.start()

    def _work(self, message: str) -> None:
        try:
            text = self.session.send(message)
        except (RuntimeError, ValueError, OSError) as exc:
            text = f"{type(exc).__name__}: {exc}"
        self.answered.emit(text)


def open_agent_workspace(
    provider: str,
    model: str,
    *,
    project_root: Path,
    language: str | None = None,
    theme: str | None = None,
    interpreter: str | None = None,
) -> AgentWorkspace:
    """Return a workspace whose chat drives a new agent session."""
    board = TaskBoard()
    workspace = AgentWorkspace(board, language=language, theme=theme)
    prompts = workspace.prompts

    def confirm(tool: str, arguments: dict[str, object]) -> bool:
        return prompts.confirm(tool, json.dumps(arguments)[:300])

    session = AgentSession(
        provider,
        model,
        project_root=project_root,
        confirm=confirm,
        asker=prompts.ask_user,
        interpreter=interpreter,
        board=board,
    )
    AgentController(workspace, session)
    return workspace
