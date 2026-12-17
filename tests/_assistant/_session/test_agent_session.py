"""Tests for the agent session."""

from __future__ import annotations

from pathlib import Path

import pytest

from epy_agent._assistant._providers import registry
from epy_agent._assistant._providers.base import ChatRequest, ChatResponse
from epy_agent._assistant._session import agent_session as module
from epy_agent._assistant._session.agent_session import AgentSession


def answer(text: str) -> ChatResponse:
    return ChatResponse(text, "m", None, None, None, {})


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[ChatRequest]:
    requests: list[ChatRequest] = []
    replies = iter(
        [
            '{"tool": "list_dir", "arguments": {}}',
            '{"tool": "final", "answer": "listed"}',
            '{"tool": "final", "answer": "listed ok"}',
        ]
    )

    def complete(provider: str, request: ChatRequest) -> ChatResponse:
        requests.append(request)
        return answer(next(replies))

    monkeypatch.setattr(registry, "complete", complete)
    return requests


def test_send_runs_the_agent_over_the_project_root(
    sent: list[ChatRequest], tmp_path: Path
) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    session = AgentSession("ollama", "small", project_root=tmp_path)
    assert (session.provider, session.model) == ("ollama", "small")
    assert session.protocol == "structured_text"
    assert session.send("  list files ") == "listed ok"
    assert "RESULT of list_dir:\na.txt" in sent[1].messages[-1]["text"]
    assert session.agent.memory() == [("list files", "listed ok")]
    data = session.snapshot()
    assert data["agents"][0].status == "done" and data["cards"]


def test_empty_message_and_missing_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(module.chat, "default_model", lambda provider: "")
    with pytest.raises(ValueError, match="no model"):
        AgentSession("ollama", " ", project_root=tmp_path)
    monkeypatch.setattr(module.chat, "default_model", lambda provider: "dflt")
    session = AgentSession("ollama", "", project_root=tmp_path)
    assert session.model == "dflt"
    with pytest.raises(ValueError, match="empty"):
        session.send("  ")


def test_questions_flow_through_the_session(tmp_path: Path) -> None:
    told: list[tuple[str, str]] = []
    session = AgentSession(
        "ollama",
        "m",
        project_root=tmp_path,
        on_question=lambda who, q: told.append((who, q)),
    )
    assert session.pending_questions() == []
    with pytest.raises(LookupError):
        session.answer("x")
    session.cancel()
    assert session.dialogue.cancelled
