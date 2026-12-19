"""The reusable assistant panel for the ePy document editors."""

from __future__ import annotations

import difflib
from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from epy_agent._assistant import _chats as chat
from epy_agent._assistant._sessions.assistant import (
    AssistantContext,
    AssistantReply,
    AssistantSession,
)
from epy_agent._assistant._sessions.guide import read_declared

__all__ = ["AssistantPanel"]

_LABELS = {
    "en": {
        "provider": "Provider",
        "model": "Model",
        "ask": "Ask for a change or a revision...",
        "propose": "Propose replacement",
        "clear": "Clear",
        "send": "Send",
        "proposal": "Proposal",
        "reject": "Reject",
        "apply": "Apply",
        "unavailable": "The assistant is unavailable: {error}",
        "no_providers": "No model provider is configured. "
        "Configure one in ePy Draft.",
        "ready": "The assistant sees the active document and the selection. "
        "Use Propose replacement to review a change before applying it.",
        "write_first": "Write a message first.",
        "context_failed": "The document context failed: {error}",
        "invalid_answer": "The assistant returned an invalid answer.",
        "no_previous": "No previous text to compare; "
        "the proposal will be inserted.",
        "advisory": "This assistant is advisory; apply the text manually.",
        "apply_failed": "The proposal could not be applied: {error}",
        "applied": "Proposal applied.",
        "refused": "The application refused the proposal.",
        "you": "You",
        "assistant": "Assistant",
        "current_file": "current",
        "proposal_file": "proposal",
    },
    "es": {
        "provider": "Proveedor",
        "model": "Modelo",
        "ask": "Pida un cambio o una revisión...",
        "propose": "Proponer reemplazo",
        "clear": "Limpiar",
        "send": "Enviar",
        "proposal": "Propuesta",
        "reject": "Rechazar",
        "apply": "Aplicar",
        "unavailable": "El asistente no está disponible: {error}",
        "no_providers": "No hay un proveedor de modelos configurado. "
        "Configúrelo en ePy Draft.",
        "ready": "El asistente ve el documento activo y la selección. "
        "Use Proponer reemplazo para revisar un cambio antes de aplicarlo.",
        "write_first": "Escriba un mensaje primero.",
        "context_failed": "Falló el contexto del documento: {error}",
        "invalid_answer": "El asistente devolvió una respuesta inválida.",
        "no_previous": "No hay texto previo para comparar; "
        "la propuesta se insertará.",
        "advisory": "Este asistente es consultivo; "
        "aplique el texto manualmente.",
        "apply_failed": "No se pudo aplicar la propuesta: {error}",
        "applied": "Propuesta aplicada.",
        "refused": "La aplicación rechazó la propuesta.",
        "you": "Usted",
        "assistant": "Asistente",
        "current_file": "actual",
        "proposal_file": "propuesta",
    },
}


class _Worker(QThread):
    """Run one model request off the interface thread."""

    answered = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        session: AssistantSession,
        message: str,
        context: AssistantContext,
        *,
        edit_mode: bool,
    ) -> None:
        super().__init__()
        self._session = session
        self._message = message
        self._context = context
        self._edit_mode = edit_mode

    def run(self) -> None:
        try:
            answer = self._session.reply(
                self._message,
                self._context,
                edit_mode=self._edit_mode,
            )
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self.failed.emit(str(exc))
            return
        self.answered.emit(answer)


class AssistantPanel(QWidget):
    """A chat with the active document and an optional edit proposal.

    Args:
        app_id: Interface id, for example ``epy_reports``.
        profile: App-specific rules for the assistant.
        context_provider: Returns the active document context.
        apply_callback: Applies a proposed replacement; ``None`` keeps the
            panel advisory.
        language: ``es`` or ``en``.
        parent: Owning widget.
    """

    def __init__(
        self,
        *,
        app_id: str,
        profile: str,
        context_provider: Callable[[], Mapping[str, Any]],
        apply_callback: Callable[[str], bool] | None = None,
        language: str = "es",
        parent: QWidget | None = None,
    ) -> None:
        """Build the panel and load the provider list."""
        super().__init__(parent)
        self._app_id = app_id
        self._profile = profile
        self._context_provider = context_provider
        self._apply_callback = apply_callback
        self._language = language if language in _LABELS else "en"
        self._session: AssistantSession | None = None
        self._worker: _Worker | None = None
        self._proposal: str = ""

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setObjectName("Muted")
        layout.addWidget(self._status)

        provider_row = QHBoxLayout()
        self.provider_label = QLabel()
        provider_row.addWidget(self.provider_label)
        self.provider_box = QComboBox()
        provider_row.addWidget(self.provider_box, 1)
        layout.addLayout(provider_row)

        model_row = QHBoxLayout()
        self.model_label = QLabel()
        model_row.addWidget(self.model_label)
        self.model_box = QComboBox()
        self.model_box.setEditable(True)
        self.model_box.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        model_row.addWidget(self.model_box, 1)
        layout.addLayout(model_row)

        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        layout.addWidget(self.transcript, 1)

        self.input = QPlainTextEdit()
        self.input.setPlaceholderText(self._tr("ask"))
        self.input.setMaximumHeight(110)
        layout.addWidget(self.input)

        controls = QHBoxLayout()
        self.edit_mode = QCheckBox()
        controls.addWidget(self.edit_mode)
        self.clear_button = QPushButton()
        self.clear_button.clicked.connect(self.clear)
        controls.addWidget(self.clear_button)
        controls.addStretch(1)
        self.send_button = QPushButton()
        self.send_button.setDefault(True)
        self.send_button.clicked.connect(self.send)
        controls.addWidget(self.send_button)
        layout.addLayout(controls)

        self.proposal_box = QGroupBox()
        proposal_layout = QVBoxLayout(self.proposal_box)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(130)
        proposal_layout.addWidget(self.preview)
        self.diff = QTextBrowser()
        self.diff.setMaximumHeight(130)
        proposal_layout.addWidget(self.diff)
        proposal_buttons = QHBoxLayout()
        proposal_buttons.addStretch(1)
        self.reject_button = QPushButton()
        self.reject_button.clicked.connect(self.reject)
        proposal_buttons.addWidget(self.reject_button)
        self.apply_button = QPushButton()
        self.apply_button.clicked.connect(self.apply)
        proposal_buttons.addWidget(self.apply_button)
        proposal_layout.addLayout(proposal_buttons)
        self.proposal_box.hide()
        layout.addWidget(self.proposal_box)

        self._retranslate_labels()
        self.provider_box.currentTextChanged.connect(self._provider_changed)
        self.model_box.currentTextChanged.connect(self._model_changed)
        self._load_providers()


    def _tr(
        self, key: str, values: Mapping[str, object] | None = None
    ) -> str:
        """Translate one panel label into the active language."""
        table = _LABELS.get(self._language, _LABELS["en"])
        text = table.get(key, _LABELS["en"].get(key, key))
        return text.format_map(values) if values else text

    def _retranslate_labels(self) -> None:
        """Apply the active language to the static controls."""
        self.provider_label.setText(self._tr("provider"))
        self.model_label.setText(self._tr("model"))
        self.input.setPlaceholderText(self._tr("ask"))
        self.edit_mode.setText(self._tr("propose"))
        self.clear_button.setText(self._tr("clear"))
        self.send_button.setText(self._tr("send"))
        self.proposal_box.setTitle(self._tr("proposal"))
        self.reject_button.setText(self._tr("reject"))
        self.apply_button.setText(self._tr("apply"))

    def set_language(
        self, language: str, profile: str | None = None
    ) -> None:
        """Switch the panel language without losing the conversation."""
        self._language = language if language in _LABELS else "en"
        if profile is not None:
            self._profile = profile
            if self._session is not None:
                self._session.profile = profile
        self._retranslate_labels()
        if self._worker is None and self.send_button.isEnabled():
            self._status.setText(self._tr("ready"))

    def _load_providers(self) -> None:
        """Fill the provider selector from epy_draft's catalog."""
        self.provider_box.clear()
        try:
            providers = chat.list_providers()
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            self._status.setText(
                self._tr("unavailable", {"error": str(exc)})
            )
            self.send_button.setEnabled(False)
            return
        if not providers:
            self._status.setText(self._tr("no_providers"))
            self.send_button.setEnabled(False)
            return
        self.provider_box.addItems(providers)
        preferred = chat.preferred_provider()
        index = self.provider_box.findText(preferred)
        if index >= 0:
            self.provider_box.setCurrentIndex(index)
        preferred_model = chat.preferred_model()
        if preferred_model:
            self.model_box.setCurrentText(preferred_model)
        self._status.setText(self._tr("ready"))

    def _provider_changed(self, provider: str) -> None:
        """Forget the model: it belonged to the previous provider."""
        self.model_box.clear()
        # clear() drops the items but leaves the typed text of an editable
        # combo, which the next send would read as the new provider's model.
        self.model_box.setEditText("")
        if self._session is not None:
            self._session.provider = provider
            self._session.model = ""

    def _model_changed(self, model: str) -> None:
        if self._session is not None:
            self._session.model = model

    def _session_for(self) -> AssistantSession:
        provider = self.provider_box.currentText().strip()
        model = self.model_box.currentText().strip()
        if self._session is None:
            self._session = AssistantSession(
                app_id=self._app_id,
                profile=self._profile,
                provider=provider,
                model=model,
            )
        else:
            self._session.provider = provider
            self._session.model = model
        return self._session

    def send(self) -> None:
        """Send the typed message to the assistant."""
        if self._worker is not None:
            return
        message = self.input.toPlainText().strip()
        if not message:
            self._status.setText(self._tr("write_first"))
            return
        try:
            raw = self._context_provider()
        except Exception as exc:  # noqa: BLE001 - reported here
            self._status.setText(
                self._tr("context_failed", {"error": str(exc)})
            )
            return
        try:
            steps, stages, current = read_declared(raw)
        except ValueError as exc:
            self._status.setText(
                self._tr("context_failed", {"error": str(exc)})
            )
            return
        context = AssistantContext(
            app_id=self._app_id,
            title=str(raw.get("title") or ""),
            document=str(raw.get("document") or ""),
            selection=str(raw.get("selection") or ""),
            language=str(raw.get("language") or self._language),
            notes=str(raw.get("notes") or ""),
            steps=steps,
            stages=stages,
            current_step=current,
        )
        session = self._session_for()
        self._set_busy(True)
        self._worker = _Worker(
            session,
            message,
            context,
            edit_mode=self.edit_mode.isChecked(),
        )
        self._worker.answered.connect(
            lambda answer: self._finished(answer, message)
        )
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._worker_done)
        self._worker.start()

    def _finished(self, answer: object, message: str) -> None:
        reply = answer
        if not isinstance(reply, AssistantReply):
            self._failed(self._tr("invalid_answer"))
            return
        self._append(self._tr("you"), message)
        self._append(self._tr("assistant"), reply.text)
        if reply.edit_mode:
            self._proposal = _clean_proposal(reply.text)
            self.preview.setPlainText(self._proposal)
            self.diff.setPlainText(self._make_diff(self._proposal))
            self.proposal_box.show()
        self.input.clear()
        self._status.setText(f"{reply.provider} / {reply.model}")

    def _failed(self, message: str) -> None:
        self._status.setText(message)

    def _worker_done(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.send_button.setEnabled(not busy)
        self.input.setEnabled(not busy)
        self.provider_box.setEnabled(not busy)
        self.model_box.setEnabled(not busy)
        self.edit_mode.setEnabled(not busy)

    def _append(self, who: str, text: str) -> None:
        import html

        self.transcript.append(
            f"<b>{html.escape(who)}:</b> {html.escape(text)}"
        )
        self.transcript.verticalScrollBar().setValue(
            self.transcript.verticalScrollBar().maximum()
        )

    def _make_diff(self, proposal: str) -> str:
        raw = self._context_provider()
        old = str(raw.get("selection") or raw.get("document") or "")
        if not old:
            return self._tr("no_previous")
        return "\n".join(
            difflib.unified_diff(
                old.splitlines(),
                proposal.splitlines(),
                fromfile=self._tr("current_file"),
                tofile=self._tr("proposal_file"),
                lineterm="",
            )
        )

    def apply(self) -> None:
        """Apply the reviewed proposal through the app's callback."""
        if not self._proposal:
            return
        if self._apply_callback is None:
            self._status.setText(self._tr("advisory"))
            return
        try:
            applied = self._apply_callback(self._proposal)
        except Exception as exc:  # noqa: BLE001 - reported here
            self._status.setText(
                self._tr("apply_failed", {"error": str(exc)})
            )
            return
        if applied:
            self._status.setText(self._tr("applied"))
            self.reject()
        else:
            self._status.setText(self._tr("refused"))

    def reject(self) -> None:
        """Discard the current proposal."""
        self._proposal = ""
        self.preview.clear()
        self.diff.clear()
        self.proposal_box.hide()

    def clear(self) -> None:
        """Clear the conversation and any pending proposal."""
        if self._session is not None:
            self._session.history.clear()
        self.transcript.clear()
        self.input.clear()
        self.reject()


def _clean_proposal(text: str) -> str:
    """Remove one Markdown fence a model may wrap around a proposal."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return stripped
