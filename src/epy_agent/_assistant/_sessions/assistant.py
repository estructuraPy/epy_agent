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

from epy_agent._assistant import _chats as chat
from epy_agent._assistant._sessions.guide import Stage, Step, render_workflow

__all__ = [
    "AssistantContext",
    "AssistantReply",
    "AssistantSession",
    "MAX_CONTEXT_CHARS",
    "MAX_HISTORY_CHARS",
    "MAX_HISTORY_TURNS",
]

MAX_CONTEXT_CHARS = 16_000
"""How much of the active document is sent with one request."""

MAX_HISTORY_TURNS = 12
"""How many previous turns are rendered back to the model."""


MAX_HISTORY_CHARS = 6_000
"""How many characters of previous turns are rendered back, newest first.

Each turn is also cut to this bound, so one long answer (for example a
whole proposed rewrite) cannot crowd out the rest of the history."""


@dataclass(frozen=True)
class AssistantContext:
    """What the assistant may know about the active document."""

    app_id: str
    title: str = ""
    document: str = ""
    selection: str = ""
    language: str = "es"
    notes: str = ""
    steps: tuple[Step, ...] = ()
    stages: tuple[Stage, ...] = ()
    current_step: int = 0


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
    _resolved: tuple[str, str] | None = field(
        default=None, init=False, repr=False
    )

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
            model = self._provider_default()
        if not model:
            raise ValueError(
                "the provider has no model selected; choose one in the "
                "assistant or configure it in ePy Draft."
            )
        answer = chat.complete(
            self.provider,
            model,
            self._system(),
            self._user(text, context, edit_mode=edit_mode),
            max_tokens=self.max_tokens,
            context=self._stable(context),
        )
        self.history.append(("user", text))
        self.history.append(("assistant", answer))
        return AssistantReply(
            text=answer,
            edit_mode=edit_mode,
            provider=self.provider,
            model=model,
        )

    def _provider_default(self) -> str:
        """Return the provider's default model, asked once per provider.

        The lookup is a network call; repeating it on every turn of a
        conversation is wasted latency. An empty answer is not kept, so
        a provider that was unreachable is asked again.
        """
        if self._resolved and self._resolved[0] == self.provider:
            return self._resolved[1]
        model = chat.default_model(self.provider)
        if model:
            self._resolved = (self.provider, model)
        return model

    def _system(self) -> str:
        """Return the system prompt: identical on every turn.

        Nothing that changes between turns (language, edit mode, the
        current workflow step) is written here, so a provider that
        caches the prefix keeps hitting it.
        """
        rules = (
            f"You are the writing assistant of {self.app_id}. "
            "Work only on the active document and the material given. "
            "Never invent sources, measurements, prices, dates or "
            "citations. Preserve the document's technical meaning and "
            "the conventions of its format. "
            "Answer in the language named in the request. "
            "When a WORKFLOW GUIDE block is given, state which step the "
            "user is on and the one next action, follow only the steps "
            "it declares and never invent or skip one."
        )
        return "\n\n".join((rules, self.profile))

    @staticmethod
    def _stable(context: AssistantContext) -> str:
        """Return the part of the turn that repeats between turns."""
        document = context.document[:MAX_CONTEXT_CHARS]
        blocks = [
            f"APPLICATION: {context.app_id}",
            f"DOCUMENT: {context.title or '(untitled)'}",
            f"DOCUMENT TEXT:\n{document}" if document else "",
            f"PROJECT NOTES:\n{context.notes}" if context.notes else "",
        ]
        return "\n\n".join(block for block in blocks if block)

    def _history(self) -> str:
        """Render the newest turns that fit the history budget."""
        kept: list[str] = []
        used = 0
        for role, value in reversed(self.history[-MAX_HISTORY_TURNS:]):
            row = f"{role.upper()}: {value[:MAX_HISTORY_CHARS]}"
            if used + len(row) > MAX_HISTORY_CHARS:
                break
            kept.append(row)
            used += len(row)
        return "\n\n".join(reversed(kept))

    def _user(
        self,
        message: str,
        context: AssistantContext,
        *,
        edit_mode: bool,
    ) -> str:
        """Return the changing part of the turn."""
        language = "Spanish" if context.language == "es" else "English"
        selection = context.selection[:MAX_CONTEXT_CHARS]
        history = self._history()
        blocks = [
            f"ANSWER LANGUAGE: {language}",
            render_workflow(
                context.steps, context.stages, context.current_step
            )
            if context.steps
            else "",
            f"CURRENT SELECTION:\n{selection}" if selection else "",
            f"RECENT CONVERSATION:\n{history}" if history else "",
            "MODE: return ONLY the revised text that should replace the "
            "current selection. No preamble, no explanation and no "
            "Markdown code fence."
            if edit_mode
            else "",
            f"REQUEST:\n{message}",
        ]
        return "\n\n".join(block for block in blocks if block)
