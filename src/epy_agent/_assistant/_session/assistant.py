"""Document-aware assistant sessions shared by the ePy editors.

The assistant is a conversation about ONE active document. It receives
the document, the current selection and the application profile, and it
either answers a question or proposes a replacement text. It never
writes to the document: the caller shows the proposal and decides.

Consumers reach this module only through their ``epy_suite_connect``
assistant door, so a consumer never imports a provider or sees a
credential.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from epy_agent._assistant import _chat as chat

__all__ = [
    "AssistantContext",
    "AssistantReply",
    "AssistantSession",
    "MAX_CONTEXT_CHARS",
    "MAX_HISTORY_TURNS",
]

MAX_CONTEXT_CHARS = 16_000
"""How much of the active document is sent with one request."""

MAX_HISTORY_TURNS = 12
"""How many previous turns are rendered back to the model."""


@dataclass(frozen=True)
class AssistantContext:
    """What the assistant may know about the active document."""

    app_id: str
    title: str = ""
    document: str = ""
    selection: str = ""
    language: str = "es"
    notes: str = ""


@dataclass(frozen=True)
class AssistantReply:
    """One answer from the assistant."""

    text: str
    edit_mode: bool
    provider: str
    model: str


@dataclass
class AssistantSession:
    """One conversation about one document."""

    app_id: str
    profile: str
    provider: str
    model: str = ""
    max_tokens: int = 1500
    history: list[tuple[str, str]] = field(default_factory=list)

    def reply(
        self,
        message: str,
        context: AssistantContext,
        *,
        edit_mode: bool = False,
    ) -> AssistantReply:
        """Answer one message, optionally as a replacement proposal."""
        text = message.strip()
        if not text:
            raise ValueError("the assistant message is empty.")
        model = self.model.strip()
        if not model:
            model = chat.default_model(self.provider)
        if not model:
            raise ValueError(
                "the provider has no model selected; choose one in the "
                "assistant or configure it in ePy Draft."
            )
        answer = chat.complete(
            self.provider,
            model,
            self._system(context, edit_mode=edit_mode),
            self._user(text, context),
            max_tokens=self.max_tokens,
        )
        self.history.append(("user", text))
        self.history.append(("assistant", answer))
        return AssistantReply(
            text=answer,
            edit_mode=edit_mode,
            provider=self.provider,
            model=model,
        )

    def _system(self, context: AssistantContext, *, edit_mode: bool) -> str:
        language = "Spanish" if context.language == "es" else "English"
        rules = (
            f"You are the writing assistant of {self.app_id}. "
            "Work only on the active document and the material given. "
            "Never invent sources, measurements, prices, dates or "
            "citations. Preserve the document's technical meaning and "
            "the conventions of its format. "
            f"Answer in {language}."
        )
        if edit_mode:
            return "\n\n".join(
                (
                    rules,
                    self.profile,
                    "Return ONLY the revised text that should replace the "
                    "current selection. No preamble, no explanation and no "
                    "Markdown code fence.",
                )
            )
        return "\n\n".join((rules, self.profile))

    def _user(self, message: str, context: AssistantContext) -> str:
        document = context.document[:MAX_CONTEXT_CHARS]
        selection = context.selection[:MAX_CONTEXT_CHARS]
        blocks = [
            f"APPLICATION: {context.app_id}",
            f"DOCUMENT: {context.title or '(untitled)'}",
            f"DOCUMENT TEXT:\n{document}" if document else "",
            f"CURRENT SELECTION:\n{selection}" if selection else "",
            f"PROJECT NOTES:\n{context.notes}" if context.notes else "",
            "RECENT CONVERSATION:\n"
            + "\n\n".join(
                f"{role.upper()}: {value}"
                for role, value in self.history[-MAX_HISTORY_TURNS:]
            )
            if self.history
            else "",
            f"REQUEST:\n{message}",
        ]
        return "\n\n".join(block for block in blocks if block)
