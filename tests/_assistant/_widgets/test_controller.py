"""Tests for the workspace controller."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from epy_agent._assistant._providers import registry  # noqa: E402
from epy_agent._assistant._providers.base import (  # noqa: E402
    ChatRequest,
    ChatResponse,
)
from epy_agent._assistant._widgets.controller import (  # noqa: E402
    AgentController,
    open_agent_workspace,
)


@pytest.fixture(scope="module")
def app() -> QCoreApplication:
    return QApplication.instance() or QApplication([])


def test_a_message_runs_on_a_worker_and_the_answer_reaches_the_chat(
    app: QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    replies = iter(
        [
            '{"tool": "final", "answer": "hello"}',
            '{"tool": "final", "answer": "hello"}',
            '{"tool": "final", "answer": "hello again"}',
            '{"tool": "final", "answer": "hello again"}',
        ]
    )

    def complete(provider: str, request: ChatRequest) -> ChatResponse:
        return ChatResponse(next(replies), "m", None, None, None, {})

    monkeypatch.setattr(registry, "complete", complete)
    workspace = open_agent_workspace("ollama", "m", project_root=tmp_path)
    controller = workspace.findChild(AgentController)
    assert controller is not None
    assert "ollama" in workspace.status_line.text()
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        workspace.prompts,
        "confirm",
        lambda tool, summary: seen.append((tool, summary)) or True,
    )
    assert controller.session.agent._confirm("run_python", {"code": "1"})
    assert seen == [("run_python", '{"code": "1"}')]
    controller.submit("hi")
    assert controller.thread is not None
    controller.thread.join(10)
    controller.submit("again")
    controller.thread.join(10)
    app.processEvents()
    assert "hello again" in workspace.chat.transcript.toPlainText()


def test_a_second_message_is_ignored_while_running(
    app: QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = open_agent_workspace("ollama", "m", project_root=tmp_path)
    controller = workspace.findChild(AgentController)
    assert controller is not None

    class Alive:
        def is_alive(self) -> bool:
            return True

    controller.thread = Alive()  # type: ignore[assignment]
    controller.submit("ignored")
    assert isinstance(controller.thread, Alive)


def test_a_failure_is_shown_not_raised(
    app: QCoreApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def down(provider: str, request: ChatRequest) -> ChatResponse:
        raise RuntimeError("offline")

    monkeypatch.setattr(registry, "complete", down)
    workspace = open_agent_workspace("ollama", "m", project_root=tmp_path)
    controller = workspace.findChild(AgentController)
    assert controller is not None
    controller.submit("hi")
    assert controller.thread is not None
    controller.thread.join(10)
    app.processEvents()
    assert "RuntimeError: offline" in workspace.chat.transcript.toPlainText()
