"""Tests for the assistant panel, run headless on the offscreen platform."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from epy_agent import create_panel
from epy_agent._assistant import _chats as chat
from epy_agent._assistant._sessions.assistant import (
    AssistantContext,
    AssistantReply,
)
from epy_agent._assistant._widgets import assistant as ui
from epy_agent._assistant._widgets.assistant import (
    AssistantPanel,
    _clean_proposal,
)

_CONTEXT = {
    "title": "T",
    "document": "old line\nsecond",
    "selection": "old line",
    "language": "en",
    "notes": "N",
}


@pytest.fixture(scope="module")
def app() -> Iterator[QApplication]:
    """One offscreen application for the whole module."""
    instance = QApplication.instance() or QApplication([])
    assert isinstance(instance, QApplication)
    yield instance


class _Backend:
    """Scriptable stand-in for the chat door the panel talks to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.providers: list[str] | Exception = ["alpha", "beta"]
        self.answer: str | Exception = "the answer"
        self.preferred = ("beta", "pref-model")
        self.default = "default-model"
        self.sent: list[tuple[str, str, str, str, str]] = []
        monkeypatch.setattr(chat, "list_providers", self._providers)
        monkeypatch.setattr(
            chat, "preferred_provider", lambda: self.preferred[0]
        )
        monkeypatch.setattr(chat, "preferred_model", lambda: self.preferred[1])
        monkeypatch.setattr(
            chat, "default_model", lambda provider: self.default
        )
        monkeypatch.setattr(chat, "complete", self._complete)

    def _providers(self) -> list[str]:
        if isinstance(self.providers, Exception):
            raise self.providers
        return self.providers

    def _complete(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        *,
        context: str,
        **_: int,
    ) -> str:
        self.sent.append((provider, model, system, user, context))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> _Backend:
    return _Backend(monkeypatch)


def _panel(
    app: QApplication,
    *,
    context: Callable[[], Any] | None = None,
    apply: Callable[[str], bool] | None = None,
    language: str = "en",
) -> AssistantPanel:
    return AssistantPanel(
        app_id="epy_test",
        profile="PROFILE",
        context_provider=context or (lambda: _CONTEXT),
        apply_callback=apply,
        language=language,
    )


def _finish(panel: AssistantPanel) -> None:
    """Let the worker thread end and deliver its queued signals."""
    worker = panel._worker
    assert worker is not None
    assert worker.wait(10_000)
    for _ in range(5):
        QApplication.processEvents()


def _send(panel: AssistantPanel, text: str, *, propose: bool = False) -> None:
    panel.input.setPlainText(text)
    panel.edit_mode.setChecked(propose)
    panel.send()
    _finish(panel)


# --- labels and construction ------------------------------------------------


def test_both_languages_publish_the_same_labels() -> None:
    assert set(ui._LABELS["en"]) == set(ui._LABELS["es"])


def test_the_panel_loads_providers_and_the_suite_preference(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    items = [panel.provider_box.itemText(i) for i in range(2)]
    assert items == ["alpha", "beta"]
    assert panel.provider_box.currentText() == "beta"
    assert panel.model_box.currentText() == "pref-model"
    assert panel._status.text().startswith("The assistant sees")
    assert panel.send_button.text() == "Send"
    assert panel.proposal_box.isHidden()


def test_an_unknown_preference_and_no_preferred_model_are_tolerated(
    app: QApplication, backend: _Backend
) -> None:
    backend.preferred = ("missing", "")
    panel = _panel(app)
    assert panel.provider_box.currentText() == "alpha"
    assert panel.model_box.currentText() == ""


def test_an_unknown_language_falls_back_to_english(
    app: QApplication, backend: _Backend
) -> None:
    assert _panel(app, language="fr").send_button.text() == "Send"
    assert _panel(app, language="es").send_button.text() == "Enviar"


def test_an_unreachable_catalog_disables_sending(
    app: QApplication, backend: _Backend
) -> None:
    backend.providers = RuntimeError("no layer")
    panel = _panel(app)
    assert "unavailable: no layer" in panel._status.text()
    assert not panel.send_button.isEnabled()


def test_an_empty_catalog_disables_sending(
    app: QApplication, backend: _Backend
) -> None:
    backend.providers = []
    panel = _panel(app)
    assert panel._status.text().startswith("No model provider")
    assert not panel.send_button.isEnabled()


def test_a_missing_label_falls_back_to_english_then_to_the_key(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, language="es")
    panel._language = "fr"
    assert panel._tr("send") == "Send"
    assert panel._tr("nothing") == "nothing"
    assert panel._tr("unavailable", {"error": "E"}) == (
        "The assistant is unavailable: E"
    )


def test_the_language_and_profile_can_change_without_losing_the_chat(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "hello")
    panel.set_language("es", "NEW PROFILE")
    assert panel.send_button.text() == "Enviar"
    assert panel._status.text().startswith("El asistente ve")
    assert panel._session is not None
    assert panel._session.profile == "NEW PROFILE"
    assert len(panel._session.history) == 2
    panel.set_language("zz")
    assert panel.send_button.text() == "Send"
    assert panel._profile == "NEW PROFILE"


def test_changing_the_profile_before_the_first_message(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel.set_language("en", "P2")
    assert panel._profile == "P2"
    assert panel._session is None


def test_the_status_is_kept_while_the_panel_is_busy(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel._status.setText("working")
    panel.send_button.setEnabled(False)
    panel.set_language("es")
    assert panel._status.text() == "working"


# --- selectors --------------------------------------------------------------


def test_selectors_keep_the_session_in_step(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "hello")
    panel.provider_box.setCurrentIndex(0)
    assert panel._session is not None
    assert panel._session.provider == "alpha"
    assert panel._session.model == ""
    panel.model_box.setEditText("typed-model")
    assert panel._session.model == "typed-model"


def test_selectors_before_a_session_only_clear_the_models(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    assert panel.model_box.currentText() == "pref-model"
    panel.provider_box.setCurrentIndex(0)
    assert panel.model_box.currentText() == ""
    panel._model_changed("m")
    assert panel._session is None


def test_a_model_of_the_previous_provider_is_not_sent_to_the_next(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel.provider_box.setCurrentIndex(0)
    _send(panel, "hello")
    assert backend.sent[0][:2] == ("alpha", "default-model")


# --- sending ----------------------------------------------------------------


def test_a_message_round_trips_through_the_worker_thread(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "  hello  ")
    provider, model, system, user, stable = backend.sent[0]
    assert (provider, model) == ("beta", "pref-model")
    assert "epy_test" in system
    assert "DOCUMENT: T" in stable
    assert "CURRENT SELECTION:\nold line" in user
    assert "PROJECT NOTES:\nN" in stable
    text = panel.transcript.toPlainText()
    assert "You: hello" in text
    assert "Assistant: the answer" in text
    assert panel._status.text() == "beta / pref-model"
    assert panel.input.toPlainText() == ""
    assert panel.proposal_box.isHidden()
    assert panel._worker is None
    assert panel.send_button.isEnabled()
    assert panel.input.isEnabled()


def test_the_same_session_is_reused_between_messages(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "one")
    first = panel._session
    _send(panel, "two")
    assert panel._session is first
    assert "RECENT CONVERSATION" in backend.sent[1][3]


def test_html_in_a_message_is_escaped_in_the_transcript(
    app: QApplication, backend: _Backend
) -> None:
    backend.answer = "<b>bold</b>"
    panel = _panel(app)
    _send(panel, "a < b")
    text = panel.transcript.toPlainText()
    assert "a < b" in text
    assert "<b>bold</b>" in text


def test_an_empty_message_is_not_sent(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel.input.setPlainText("   ")
    panel.send()
    assert panel._status.text() == "Write a message first."
    assert panel._worker is None
    assert backend.sent == []


def test_a_failing_context_is_reported_and_nothing_is_sent(
    app: QApplication, backend: _Backend
) -> None:
    def broken() -> dict[str, str]:
        raise RuntimeError("no document")

    panel = _panel(app, context=broken)
    panel.input.setPlainText("hi")
    panel.send()
    assert panel._status.text() == "The document context failed: no document"
    assert panel._worker is None
    assert backend.sent == []


def test_a_second_send_while_busy_is_ignored(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel.input.setPlainText("one")
    panel.send()
    panel.send()
    _finish(panel)
    assert len(backend.sent) == 1


def test_a_provider_failure_reaches_the_status_line(
    app: QApplication, backend: _Backend
) -> None:
    backend.answer = ConnectionError("provider down")
    panel = _panel(app)
    _send(panel, "hi")
    assert panel._status.text() == "provider down"
    assert panel.transcript.toPlainText() == ""
    assert panel.send_button.isEnabled()


def test_a_context_without_fields_still_builds_a_context(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, context=dict)
    _send(panel, "hi")
    assert "DOCUMENT: (untitled)" in backend.sent[0][4]


def test_a_wrong_kind_of_answer_is_refused(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel._finished("not a reply", "msg")
    assert panel._status.text() == "The assistant returned an invalid answer."
    assert panel.transcript.toPlainText() == ""


def test_the_worker_reports_success_and_failure_on_its_signals(
    app: QApplication, backend: _Backend
) -> None:
    from epy_agent._assistant._sessions.assistant import AssistantSession

    session = AssistantSession(
        app_id="a", profile="p", provider="alpha", model="m"
    )
    context = AssistantContext(app_id="a")
    answers: list[object] = []
    failures: list[str] = []
    worker = ui._Worker(session, "hi", context, edit_mode=False)
    worker.answered.connect(answers.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert isinstance(answers[0], AssistantReply)
    backend.answer = ValueError("bad")
    worker.run()
    assert failures == ["bad"]


# --- proposals --------------------------------------------------------------


def test_a_proposal_shows_a_diff_and_can_be_applied(
    app: QApplication, backend: _Backend
) -> None:
    backend.answer = "```\nnew line\n```"
    applied: list[str] = []
    panel = _panel(app, apply=lambda text: applied.append(text) or True)
    _send(panel, "rewrite", propose=True)
    assert not panel.proposal_box.isHidden()
    assert panel.preview.toPlainText() == "new line"
    diff = panel.diff.toPlainText()
    assert "-old line" in diff
    assert "+new line" in diff
    assert "--- current" in diff
    assert "+++ proposal" in diff
    assert "RECENT" not in backend.sent[0][3]
    assert "return ONLY the revised text" in backend.sent[0][3]
    panel.apply()
    assert applied == ["new line"]
    assert panel._status.text() == "Proposal applied."
    assert panel.proposal_box.isHidden()
    assert panel._proposal == ""


def test_a_refused_proposal_stays_for_review(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, apply=lambda text: False)
    _send(panel, "rewrite", propose=True)
    panel.apply()
    assert panel._status.text() == "The application refused the proposal."
    assert not panel.proposal_box.isHidden()


def test_a_failing_apply_callback_is_reported(
    app: QApplication, backend: _Backend
) -> None:
    def broken(text: str) -> bool:
        raise RuntimeError("locked")

    panel = _panel(app, apply=broken)
    _send(panel, "rewrite", propose=True)
    panel.apply()
    assert panel._status.text() == "The proposal could not be applied: locked"
    assert panel._proposal == "the answer"


def test_a_panel_without_a_callback_is_advisory(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "rewrite", propose=True)
    panel.apply()
    assert panel._status.text().startswith("This assistant is advisory")
    assert panel._proposal == "the answer"


def test_applying_nothing_does_nothing(
    app: QApplication, backend: _Backend
) -> None:
    called: list[str] = []
    panel = _panel(app, apply=lambda text: called.append(text) or True)
    status = panel._status.text()
    panel.apply()
    assert called == []
    assert panel._status.text() == status


def test_a_proposal_without_previous_text_says_it_will_be_inserted(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, context=lambda: {"title": "T"})
    _send(panel, "write", propose=True)
    assert panel.diff.toPlainText().startswith("No previous text")


def test_the_diff_falls_back_to_the_document_without_a_selection(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, context=lambda: {"document": "doc text"})
    assert "-doc text" in panel._make_diff("other")


def test_reject_discards_the_proposal(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    _send(panel, "rewrite", propose=True)
    panel.reject()
    assert panel._proposal == ""
    assert panel.preview.toPlainText() == ""
    assert panel.proposal_box.isHidden()


def test_clear_forgets_the_conversation(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app)
    panel.clear()
    _send(panel, "hello", propose=True)
    assert panel._session is not None
    panel.input.setPlainText("draft")
    panel.clear()
    assert panel._session.history == []
    assert panel.transcript.toPlainText() == ""
    assert panel.input.toPlainText() == ""
    assert panel.proposal_box.isHidden()


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("  plain  ", "plain"),
        ("```md\nbody\nmore\n```", "body\nmore"),
        ("```\nbody", "```\nbody"),
        ("```", "```"),
        ("```\nbody\nnot closed ```", "```\nbody\nnot closed ```"),
    ],
)
def test_one_markdown_fence_is_removed_from_a_proposal(
    text: str, cleaned: str
) -> None:
    assert _clean_proposal(text) == cleaned


def test_the_public_factory_builds_this_panel(
    app: QApplication, backend: _Backend
) -> None:
    panel = create_panel(
        app_id="epy_test",
        profile="P",
        context_provider=dict,
        language="es",
    )
    assert isinstance(panel, AssistantPanel)
    assert panel.send_button.text() == "Enviar"


def test_the_declared_steps_travel_to_the_assistant(
    app: QApplication, backend: _Backend
) -> None:
    steps = [("Receive", "Read it."), ("Quote", "Price it.")]
    panel = _panel(
        app,
        context=lambda: {
            "steps": steps,
            "stages": [(0, "A")],
            "current_step": 0,
        },
    )
    _send(panel, "what now?")
    user = backend.sent[0][3]
    assert "CURRENT STEP 1 of 2: Receive" in user
    assert "go to step 2 of 2, Quote" in user


def test_a_malformed_declared_workflow_is_reported_not_sent(
    app: QApplication, backend: _Backend
) -> None:
    panel = _panel(app, context=lambda: {"steps": ["only-one"]})
    panel.input.setPlainText("hi")
    panel.send()
    assert panel._worker is None
    assert backend.sent == []
    assert "malformed" in panel._status.text()
