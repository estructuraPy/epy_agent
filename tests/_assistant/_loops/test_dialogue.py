"""Tests for the user-question channel."""

from __future__ import annotations

import threading

import pytest

from epy_agent._assistant._loops._dialogue import CancelledError, Dialogue


def test_answer_without_a_question_is_refused() -> None:
    with pytest.raises(LookupError):
        Dialogue().answer("x")


def test_ask_blocks_until_answered() -> None:
    told: list[tuple[str, str]] = []
    dialogue = Dialogue(on_question=lambda a, q: told.append((a, q)))
    out: list[str] = []
    worker = threading.Thread(
        target=lambda: out.append(dialogue.ask("a1", "q?"))
    )
    worker.start()
    while not dialogue.pending():
        pass
    assert dialogue.pending() == [("a1", "q?")]
    dialogue.answer("yes")
    worker.join(5)
    assert out == ["yes"] and told == [("a1", "q?")]
    assert dialogue.pending() == []


def test_asker_answers_directly_and_cancel_is_honoured() -> None:
    dialogue = Dialogue(asker=lambda q: q.upper())
    assert dialogue.ask("a1", "go") == "GO"
    cancelling = Dialogue(asker=lambda q: "late")
    cancelling._asker = lambda q: (cancelling.cancel(), "late")[1]
    with pytest.raises(CancelledError):
        cancelling.ask("a1", "q")


def test_cancel_wakes_waiters_and_refuses_new_questions() -> None:
    dialogue = Dialogue()
    errors: list[Exception] = []

    def wait() -> None:
        try:
            dialogue.ask("a1", "q")
        except CancelledError as exc:
            errors.append(exc)

    worker = threading.Thread(target=wait)
    worker.start()
    while not dialogue.pending():
        pass
    dialogue.cancel()
    worker.join(5)
    assert len(errors) == 1 and dialogue.cancelled
    with pytest.raises(CancelledError):
        dialogue.ask("a1", "again")
