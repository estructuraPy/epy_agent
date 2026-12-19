"""A tool-using agent conversation bound to one provider and one folder.

The session wires the pieces a user interface needs: the provider entry
and its transport, the general tools confined to the project root, the
door tools that reach every installed suite library through its
``epy_suite_connect``, the tools and skills other packages (Blender's
included) publish through the plugin mechanism, a
confirmation callback, and the task board to subscribe to.

The default provider is the local one; a model named by nobody is the
provider's declared default, so Opus runs only when the user selects it.
A provider whose catalog entry declares ``hosting: hosted`` is used only
after the user approves it through the confirmation callback, once per
message sent (the approval gate); without a callback or without approval
nothing is sent.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from epy_agent._assistant import _chats as chat
from epy_agent._assistant._loops._agent import Agent, Confirm
from epy_agent._assistant._loops._dialogue import Dialogue
from epy_agent._assistant._loops._doors import door_tools
from epy_agent._assistant._loops._tools import builtin_tools
from epy_agent._assistant._providers import registry
from epy_agent._assistant._providers._tooling import tool_protocol
from epy_agent._assistant._providers.base import ChatRequest, ChatResponse
from epy_agent._assistant._providers.errors import ProviderNotApprovedError
from epy_agent._core._loaders._loader import load_settings, require
from epy_agent._core._utils._board import TaskBoard
from epy_agent.epy_suite_connect._adapters import available_tools

__all__ = ["AgentSession"]


class AgentSession:
    """One conversation with the agent over a project folder."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        project_root: Path,
        confirm: Confirm | None = None,
        interpreter: str | None = None,
        on_question: Callable[[str, str], None] | None = None,
        board: TaskBoard | None = None,
        output_rules: Sequence[str] = (),
        asker: Callable[[str], str] | None = None,
    ) -> None:
        """Build the agent for ``provider`` and ``model``.

        Raises:
            ValueError: If no model is given and the provider has none.
            ProviderError: If the provider declares no tool protocol.
        """
        chosen = model.strip() or chat.default_model(provider)
        if not chosen:
            raise ValueError(
                f"the provider {provider!r} has no model selected; choose one."
            )
        entry = registry.get_provider(provider)
        self.provider = provider
        self.model = chosen
        self.protocol = tool_protocol(entry)
        self.hosted = require(entry, "hosting") == "hosted"
        self.approved = not self.hosted
        self._confirm = confirm
        settings = load_settings("agent")

        def complete(request: ChatRequest) -> ChatResponse:
            self._approve()
            return registry.complete(provider, request)

        general = builtin_tools(
            project_root,
            interpreter=interpreter or sys.executable,
            timeout_s=float(require(settings, "run_timeout_s")),
            read_chars=int(require(settings, "read_chars")),
        )
        doors = door_tools(
            prefix=str(require(settings, "door_package_prefix")),
            door_module=str(require(settings, "door_module")),
            result_chars=int(require(settings, "read_chars")),
        )
        self.board = board or TaskBoard()
        self.dialogue = Dialogue(on_question, asker)
        self._agent = Agent(
            complete,
            entry,
            chosen,
            board=self.board,
            tools=[*general, *doors, *available_tools()],
            confirm=confirm,
            dialogue=self.dialogue,
            output_rules=output_rules,
        )

    def _approve(self) -> None:
        """Pass the approval gate of a hosted provider, or refuse by name."""
        if self.approved:
            return
        tool = str(require(load_settings("app"), "hosted_approval_tool"))
        arguments = {"provider": self.provider, "model": self.model}
        if self._confirm is None or not self._confirm(tool, arguments):
            raise ProviderNotApprovedError(
                f"the hosted provider {self.provider!r} was not approved; "
                f"nothing was sent. Approve {tool!r} or choose a local "
                f"provider.",
                provider=self.provider,
                model=self.model,
            )
        self.approved = True

    @property
    def agent(self) -> Agent:
        """The main agent."""
        return self._agent

    def send(self, message: str) -> str:
        """Run one user message to its final answer (blocking)."""
        text = message.strip()
        if not text:
            raise ValueError("the message is empty.")
        self.approved = not self.hosted
        return self._agent.run(text)

    def answer(self, text: str) -> None:
        """Deliver the user's answer to the question the agent asked."""
        self.dialogue.answer(text)

    def pending_questions(self) -> list[tuple[str, str]]:
        """Return the ``(agent_id, question)`` pairs waiting for the user."""
        return self.dialogue.pending()

    def cancel(self) -> None:
        """Stop the run and release any waiting question."""
        self.dialogue.cancel()

    def snapshot(self) -> dict[str, Any]:
        """Return the board as plain data, for a log or a test."""
        agents, cards = self.board.snapshot()
        return {"agents": agents, "cards": cards}
