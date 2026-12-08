"""Autonomous agent for the ePy suite."""

from collections.abc import Callable

from epy_agent._agent import Agent, Tool, ToolAction
from epy_agent._chat import (
    ChatUnavailableError,
    available,
    complete,
    default_model,
    list_models,
    list_providers,
    preferred_model,
    preferred_provider,
)

__all__ = [
    "Agent",
    "ChatUnavailableError",
    "Tool",
    "ToolAction",
    "__version__",
    "available",
    "chat_completion",
    "complete",
    "default_model",
    "list_models",
    "list_providers",
    "preferred_model",
    "preferred_provider",
]
__version__ = "0.2.0"


def chat_completion(
    provider: str | None = None, model: str | None = None
) -> Callable[[list[dict[str, str]], str], str]:
    """Return the completion callable the agent uses.

    Args:
        provider: Provider id; the preferred one when omitted.
        model: Model id; the provider default when omitted.

    Returns:
        ``(messages, system) -> answer`` ready for :class:`Agent`.
    """
    chosen = provider or preferred_provider()
    chosen_model = model or preferred_model()

    def complete_turn(
        messages: list[dict[str, str]], system: str
    ) -> str:
        transcript = "\n".join(
            f"{row.get('role', '')}: {row.get('content', '')}"
            for row in messages
        )
        return complete(chosen, chosen_model, system, transcript)

    return complete_turn
