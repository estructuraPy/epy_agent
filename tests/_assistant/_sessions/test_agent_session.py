"""Tests for the agent session."""

from __future__ import annotations

from pathlib import Path

import pytest

from epy_agent._assistant._chats import ChatUnavailableError
from epy_agent._assistant._providers import registry
from epy_agent._assistant._providers.base import ChatRequest, ChatResponse
from epy_agent._assistant._providers.errors import (
    ProviderNotApprovedError,
    ProviderUnavailableError,
)
from epy_agent._assistant._sessions import agent_session as module
from epy_agent._assistant._sessions.agent_session import AgentSession
from epy_agent.epy_suite_connect import preferred_provider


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
    monkeypatch.setattr(module.chat, "list_models", lambda provider: [])
    with pytest.raises(ValueError, match="no model"):
        AgentSession("ollama", " ", project_root=tmp_path)
    monkeypatch.setattr(
        module.chat, "list_models", lambda provider: ["dflt", "other"]
    )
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


def test_the_default_provider_is_local_and_opus_only_when_selected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EPY_SUITE_HOME", str(tmp_path / "suite"))
    assert preferred_provider() == "ollama"
    monkeypatch.setattr(
        registry,
        "fetch_models",
        lambda provider: ["claude-opus-5-5", "claude-sonnet-5-5"],
    )
    by_default = AgentSession("anthropic", "", project_root=tmp_path)
    assert by_default.model == "claude-sonnet-5-5"
    chosen = AgentSession(
        "anthropic", "claude-opus-5-5", project_root=tmp_path
    )
    assert chosen.model == "claude-opus-5-5"
    assert chosen.hosted is True and chosen.approved is False


@pytest.mark.parametrize(
    "failure",
    [
        ChatUnavailableError("gone"),
        ProviderUnavailableError("down", provider="ollama"),
    ],
)
def test_an_unreachable_roster_yields_no_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: Exception
) -> None:
    def fail(provider: str) -> list[str]:
        raise failure

    monkeypatch.setattr(module.chat, "list_models", fail)
    with pytest.raises(ValueError, match="no model"):
        AgentSession("ollama", "", project_root=tmp_path)


def test_a_local_provider_needs_no_approval(
    sent: list[ChatRequest], tmp_path: Path
) -> None:
    asked: list[str] = []

    def confirm(tool: str, arguments: dict[str, object]) -> bool:
        asked.append(tool)
        return True

    session = AgentSession(
        "ollama", "small", project_root=tmp_path, confirm=confirm
    )
    assert session.hosted is False
    session.send("list files")
    assert "use_hosted_provider" not in asked


def test_a_hosted_provider_without_a_gate_sends_nothing(
    sent: list[ChatRequest], tmp_path: Path
) -> None:
    session = AgentSession(
        "deepseek", "deepseek-v4-flash", project_root=tmp_path
    )
    with pytest.raises(ProviderNotApprovedError, match="deepseek"):
        session.send("list files")
    assert sent == []


def test_a_denied_hosted_provider_sends_nothing_and_asks_again(
    sent: list[ChatRequest], tmp_path: Path
) -> None:
    asked: list[tuple[str, dict[str, object]]] = []

    def deny(tool: str, arguments: dict[str, object]) -> bool:
        asked.append((tool, arguments))
        return False

    session = AgentSession(
        "deepseek", "deepseek-v4-flash", project_root=tmp_path, confirm=deny
    )
    for _ in range(2):
        with pytest.raises(ProviderNotApprovedError):
            session.send("list files")
    assert sent == []
    assert asked[0] == (
        "use_hosted_provider",
        {"provider": "deepseek", "model": "deepseek-v4-flash"},
    )
    assert len(asked) == 2


def test_an_approved_hosted_provider_is_asked_once_per_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def complete(provider: str, request: ChatRequest) -> ChatResponse:
        return answer('{"tool": "final", "answer": "done"}')

    monkeypatch.setattr(registry, "complete", complete)
    asked: list[str] = []

    def approve(tool: str, arguments: dict[str, object]) -> bool:
        asked.append(tool)
        return True

    session = AgentSession(
        "deepseek", "deepseek-v4-flash", project_root=tmp_path, confirm=approve
    )
    assert session.send("first") == "done"
    assert session.send("second") == "done"
    assert asked.count("use_hosted_provider") == 2
    assert session.approved is True
