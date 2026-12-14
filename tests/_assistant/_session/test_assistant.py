"""Tests for the document-aware assistant session."""

from __future__ import annotations

import pytest

from epy_agent._assistant import _chat as chat
from epy_agent._assistant._session.assistant import (
    MAX_CONTEXT_CHARS,
    MAX_HISTORY_TURNS,
    AssistantContext,
    AssistantSession,
)


class _Calls:
    """Record what the session sends and answer with a fixed text."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
        self.sent: list[tuple[str, str, str, str, int]] = []
        self.default = "picked"

        def complete(
            provider: str,
            model: str,
            system: str,
            user: str,
            *,
            max_tokens: int,
        ) -> str:
            self.sent.append((provider, model, system, user, max_tokens))
            return answer

        monkeypatch.setattr(chat, "complete", complete)
        monkeypatch.setattr(
            chat, "default_model", lambda provider: self.default
        )


def _session(model: str = "", max_tokens: int = 1500) -> AssistantSession:
    return AssistantSession(
        app_id="epy_reports",
        profile="PROFILE",
        provider="p",
        model=model,
        max_tokens=max_tokens,
    )


def test_a_reply_sends_the_request_and_remembers_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "the answer")
    session = _session(model="m", max_tokens=99)
    reply = session.reply("  what now?  ", AssistantContext(app_id="a"))
    assert (reply.text, reply.edit_mode, reply.provider, reply.model) == (
        "the answer",
        False,
        "p",
        "m",
    )
    assert calls.sent[0][0] == "p"
    assert calls.sent[0][1] == "m"
    assert calls.sent[0][4] == 99
    assert session.history == [
        ("user", "what now?"),
        ("assistant", "the answer"),
    ]


def test_an_empty_message_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    with pytest.raises(ValueError, match="message is empty"):
        _session().reply("   ", AssistantContext(app_id="a"))
    assert calls.sent == []


def test_without_a_model_the_provider_default_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    reply = _session(model="  ").reply("hi", AssistantContext(app_id="a"))
    assert reply.model == "picked"
    assert calls.sent[0][1] == "picked"


def test_without_any_model_the_session_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    calls.default = ""
    with pytest.raises(ValueError, match="no model selected"):
        _session().reply("hi", AssistantContext(app_id="a"))
    assert calls.sent == []


def test_the_system_prompt_follows_the_language_and_the_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    session = _session(model="m")
    session.reply("a", AssistantContext(app_id="a", language="es"))
    session.reply(
        "b", AssistantContext(app_id="a", language="en"), edit_mode=True
    )
    spanish, english = calls.sent[0][2], calls.sent[1][2]
    assert "epy_reports" in spanish
    assert "Answer in Spanish." in spanish
    assert "Answer in English." in english
    assert spanish.endswith("PROFILE")
    assert "Return ONLY the revised text" not in spanish
    assert "PROFILE" in english
    assert english.endswith("no Markdown code fence.")


def test_the_user_prompt_carries_only_what_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    _session(model="m").reply("ask", AssistantContext(app_id="a"))
    assert calls.sent[0][3] == (
        "APPLICATION: a\n\nDOCUMENT: (untitled)\n\nREQUEST:\nask"
    )


def test_the_user_prompt_carries_the_document_and_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "second")
    session = _session(model="m")
    context = AssistantContext(
        app_id="a",
        title="Title",
        document="D" * (MAX_CONTEXT_CHARS + 50),
        selection="SEL",
        notes="NOTE",
    )
    session.reply("one", context)
    session.reply("two", context)
    user = calls.sent[1][3]
    assert "DOCUMENT: Title" in user
    assert "D" * MAX_CONTEXT_CHARS in user
    assert "D" * (MAX_CONTEXT_CHARS + 1) not in user
    assert "CURRENT SELECTION:\nSEL" in user
    assert "PROJECT NOTES:\nNOTE" in user
    assert "RECENT CONVERSATION:\nUSER: one\n\nASSISTANT: second" in user
    assert user.endswith("REQUEST:\ntwo")


def test_only_the_recent_turns_are_rendered_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "a")
    session = _session(model="m")
    context = AssistantContext(app_id="a")
    for index in range(MAX_HISTORY_TURNS):
        session.reply(f"q{index}", context)
    user = calls.sent[-1][3]
    assert "USER: q0" not in user
    assert f"USER: q{MAX_HISTORY_TURNS - 2}" in user
