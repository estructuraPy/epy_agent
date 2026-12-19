"""Tests for the document-aware assistant session."""

from __future__ import annotations

import pytest

from epy_agent._assistant import _chats as chat
from epy_agent._assistant._sessions.assistant import (
    MAX_CONTEXT_CHARS,
    MAX_HISTORY_CHARS,
    MAX_HISTORY_TURNS,
    AssistantContext,
    AssistantSession,
)


class _Calls:
    """Record what the session sends and answer with a fixed text."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
        self.sent: list[tuple[str, str, str, str, int, str]] = []
        self.default = "picked"

        def complete(
            provider: str,
            model: str,
            system: str,
            user: str,
            *,
            max_tokens: int,
            context: str,
        ) -> str:
            self.sent.append(
                (provider, model, system, user, max_tokens, context)
            )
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


def test_the_system_prompt_is_identical_whatever_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    session = _session(model="m")
    session.reply("a", AssistantContext(app_id="a", language="es"))
    session.reply(
        "b", AssistantContext(app_id="a", language="en"), edit_mode=True
    )
    assert calls.sent[0][2] == calls.sent[1][2]
    assert "epy_reports" in calls.sent[0][2]
    assert calls.sent[0][2].endswith("PROFILE")


def test_the_language_and_the_mode_travel_in_the_changing_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    session = _session(model="m")
    session.reply("a", AssistantContext(app_id="a", language="es"))
    session.reply(
        "b", AssistantContext(app_id="a", language="en"), edit_mode=True
    )
    assert "ANSWER LANGUAGE: Spanish" in calls.sent[0][3]
    assert "Return ONLY" not in calls.sent[0][3]
    assert "ANSWER LANGUAGE: English" in calls.sent[1][3]
    assert "return ONLY the revised text" in calls.sent[1][3]


def test_the_stable_context_is_sent_apart_and_is_identical_between_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "second")
    session = _session(model="m")
    base = AssistantContext(
        app_id="a",
        title="Title",
        document="D" * (MAX_CONTEXT_CHARS + 50),
        notes="NOTE",
    )
    session.reply("one", base)
    changed = AssistantContext(**{**base.__dict__, "selection": "S"})
    session.reply("two", changed)
    first, second = calls.sent[0][5], calls.sent[1][5]
    assert first == second
    assert "DOCUMENT: Title" in first
    assert "D" * MAX_CONTEXT_CHARS in first
    assert "D" * (MAX_CONTEXT_CHARS + 1) not in first
    assert "PROJECT NOTES:\nNOTE" in first
    assert "DOCUMENT" not in calls.sent[1][3]


def test_the_user_prompt_carries_only_what_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    _session(model="m").reply("ask", AssistantContext(app_id="a"))
    assert calls.sent[0][3] == "ANSWER LANGUAGE: Spanish\n\nREQUEST:\nask"
    assert calls.sent[0][5] == "APPLICATION: a\n\nDOCUMENT: (untitled)"


def test_the_user_prompt_carries_the_selection_and_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "second")
    session = _session(model="m")
    context = AssistantContext(app_id="a", selection="SEL")
    session.reply("one", context)
    session.reply("two", context)
    user = calls.sent[1][3]
    assert "CURRENT SELECTION:\nSEL" in user
    assert "RECENT CONVERSATION:\nUSER: one\n\nASSISTANT: second" in user
    assert user.endswith("REQUEST:\ntwo")


def test_the_history_is_bounded_in_characters_newest_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "A" * (MAX_HISTORY_CHARS * 2))
    session = _session(model="m")
    context = AssistantContext(app_id="a")
    session.reply("old", context)
    session.reply("new", context)
    history = calls.sent[1][3].split("REQUEST:")[0]
    assert len(history) < MAX_HISTORY_CHARS + 500
    assert "A" * (MAX_HISTORY_CHARS + 1) not in history
    assert "USER: old" not in history


def test_the_provider_default_is_asked_once_per_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    asked: list[str] = []

    def default(provider: str) -> str:
        asked.append(provider)
        return "picked"

    monkeypatch.setattr(chat, "default_model", default)
    session = _session()
    context = AssistantContext(app_id="a")
    session.reply("a", context)
    session.reply("b", context)
    assert asked == ["p"]
    session.provider = "q"
    session.reply("c", context)
    assert asked == ["p", "q"]
    assert [row[1] for row in calls.sent] == ["picked"] * 3


def test_the_declared_steps_reach_the_prompt_as_a_guide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, "x")
    context = AssistantContext(
        app_id="a",
        steps=(("Intake", "Read the message"), ("Draft", "Write it")),
        stages=((0, "Understand"), (1, "Answer")),
        current_step=1,
    )
    _session(model="m").reply("help", context)
    user = calls.sent[0][3]
    assert "CURRENT STEP 2 of 2: Draft" in user
    assert "NEXT ACTION: none" in user
    assert "WORKFLOW GUIDE" in calls.sent[0][2]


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
