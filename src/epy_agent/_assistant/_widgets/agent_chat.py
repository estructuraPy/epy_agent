"""The agent chat: transcript, input, single question, confirmations."""

from __future__ import annotations

import html

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from epy_agent._assistant._widgets._bridge import Pending
from epy_agent._assistant._widgets._text import Texts

__all__ = ["AgentChat", "ConfirmCard", "QuestionCard"]


class QuestionCard(QFrame):
    """The one question the agent asked, with a focused answer line."""

    answered = Signal(str)

    def __init__(self, question: str, texts: Texts) -> None:
        """Show ``question`` and an input for its answer."""
        super().__init__()
        self.setObjectName("Prompt")
        layout = QVBoxLayout(self)
        title = QLabel(texts.t("question_title"))
        title.setObjectName("Title")
        layout.addWidget(title)
        self.text = QLabel(question)
        self.text.setWordWrap(True)
        layout.addWidget(self.text)
        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText(texts.t("answer_placeholder"))
        self.input.returnPressed.connect(self.submit)
        row.addWidget(self.input, 1)
        self.button = QPushButton(texts.t("answer"))
        self.button.setObjectName("Primary")
        self.button.clicked.connect(self.submit)
        row.addWidget(self.button)
        layout.addLayout(row)

    def submit(self) -> None:
        """Send the typed answer; an empty line is not an answer."""
        answer = self.input.text().strip()
        if not answer:
            return
        self.input.setEnabled(False)
        self.button.setEnabled(False)
        self.answered.emit(answer)


class ConfirmCard(QFrame):
    """An inline approve/deny request for one tool call."""

    decided = Signal(bool)

    def __init__(self, tool: str, summary: str, texts: Texts) -> None:
        """Show what ``tool`` is about to do."""
        super().__init__()
        self._texts = texts
        self.setObjectName("Prompt")
        layout = QVBoxLayout(self)
        self.title = QLabel(f"{texts.t('confirm_title')}: {tool}")
        self.title.setObjectName("Title")
        layout.addWidget(self.title)
        self.summary = QPlainTextEdit(summary)
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(110)
        layout.addWidget(self.summary)
        row = QHBoxLayout()
        row.addStretch(1)
        self.deny_button = QPushButton(texts.t("deny"))
        self.deny_button.clicked.connect(lambda: self._decide(False))
        row.addWidget(self.deny_button)
        self.approve_button = QPushButton(texts.t("approve"))
        self.approve_button.setObjectName("Primary")
        self.approve_button.clicked.connect(lambda: self._decide(True))
        row.addWidget(self.approve_button)
        layout.addLayout(row)

    def _decide(self, approved: bool) -> None:
        self.deny_button.setEnabled(False)
        self.approve_button.setEnabled(False)
        verdict = self._texts.t("approved" if approved else "denied")
        self.title.setText(f"{self.title.text()} - {verdict}")
        self.decided.emit(approved)


class AgentChat(QWidget):
    """The conversation area of the agent."""

    message_submitted = Signal(str)

    def __init__(self, texts: Texts) -> None:
        """Build the chat with the step-by-step guide as first content."""
        super().__init__()
        self._texts = texts
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        layout.addWidget(self.transcript, 1)
        self._cards = QVBoxLayout()
        layout.addLayout(self._cards)
        row = QHBoxLayout()
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText(texts.t("input_placeholder"))
        self.input.setMaximumHeight(80)
        row.addWidget(self.input, 1)
        self.send_button = QPushButton(texts.t("send"))
        self.send_button.setObjectName("Primary")
        self.send_button.clicked.connect(self.submit)
        row.addWidget(self.send_button)
        layout.addLayout(row)
        self.question: QuestionCard | None = None
        self.show_guide()

    def show_guide(self) -> None:
        """Print the step-by-step guide into the empty transcript."""
        t = self._texts.t
        lines = "".join(
            f"<p>{html.escape(t(key))}</p>"
            for key in ("guide_1", "guide_2", "guide_3")
        )
        self.transcript.setHtml(
            f"<h3>{html.escape(t('guide_title'))}</h3>{lines}"
        )

    def submit(self) -> None:
        """Send the typed message to the agent."""
        message = self.input.toPlainText().strip()
        if not message:
            return
        self.input.clear()
        self.add_message(self._texts.t("you"), message)
        self.message_submitted.emit(message)

    def add_message(self, who: str, text: str) -> None:
        """Append one message to the transcript."""
        self.transcript.append(
            f"<b>{html.escape(who)}:</b> {html.escape(text)}"
        )

    def add_agent_message(self, text: str) -> None:
        """Append one message from the agent."""
        self.add_message(self._texts.t("agent"), text)

    def show_question(self, question: str, pending: Pending) -> None:
        """Ask the user one question and resolve ``pending`` with it."""
        if self.question is not None:
            self.question.deleteLater()
        card = QuestionCard(question, self._texts)
        self.question = card
        self.add_agent_message(question)
        self._cards.addWidget(card)

        def done(answer: str) -> None:
            self.add_message(self._texts.t("you"), answer)
            pending.resolve(answer)

        card.answered.connect(done)
        card.input.setFocus()

    def show_confirmation(
        self, tool: str, summary: str, pending: Pending
    ) -> ConfirmCard:
        """Add an approve/deny card and resolve ``pending`` with it."""
        card = ConfirmCard(tool, summary, self._texts)
        card.decided.connect(pending.resolve)
        self._cards.addWidget(card)
        return card
