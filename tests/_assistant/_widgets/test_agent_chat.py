"""Tests for the agent chat."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._bridge import Pending
from epy_agent._assistant._widgets._text import Texts
from epy_agent._assistant._widgets.agent_chat import AgentChat


def test_guide_and_submit(qapp: QApplication) -> None:
    chat = AgentChat(Texts("es"))
    assert "Paso a paso" in chat.transcript.toPlainText()
    sent: list[str] = []
    chat.message_submitted.connect(sent.append)
    chat.submit()
    chat.input.setPlainText("  hola <b>  ")
    chat.send_button.click()
    assert sent == ["hola <b>"]
    assert "Usted: hola <b>" in chat.transcript.toPlainText()
    chat.add_agent_message("listo")
    assert "Agente: listo" in chat.transcript.toPlainText()


def test_question_focus_and_answer(qapp: QApplication) -> None:
    chat = AgentChat(Texts("es"))
    chat.show()
    pending = Pending()
    chat.show_question("¿Qué archivo?", pending)
    card = chat.question
    assert card is not None
    qapp.processEvents()
    assert chat.focusWidget() is card.input
    card.submit()
    assert pending.value is None
    card.input.setText("a.md")
    card.input.returnPressed.emit()
    assert pending.wait() == "a.md"
    assert not card.input.isEnabled()
    second = Pending()
    chat.show_question("otra", second)
    assert chat.question is not card


def test_confirmation_card(qapp: QApplication) -> None:
    chat = AgentChat(Texts("es"))
    yes, no = Pending(), Pending()
    card = chat.show_confirmation("run_python", "print(1)", yes)
    card.approve_button.click()
    assert yes.wait() is True
    assert "Aprobada" in card.title.text()
    assert not card.deny_button.isEnabled()
    other = chat.show_confirmation("write_file", "x", no)
    other.deny_button.click()
    assert no.wait() is False
    assert "Denegada" in other.title.text()
