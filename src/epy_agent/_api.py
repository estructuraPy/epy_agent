"""The one public API module of epy_agent.

``epy_agent/__init__.py`` only re-exports the names defined or gathered
here. The Qt panel is resolved lazily, so importing the package never
imports Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from epy_agent._assistant._chat import (
    ChatUnavailableError,
    available,
    complete,
    default_model,
    list_models,
    list_providers,
    preferred_model,
    preferred_provider,
)
from epy_agent._assistant._loop._agent import Agent, Tool, ToolAction

if TYPE_CHECKING:
    from epy_agent._assistant._providers.base import (
        ChatRequest,
        ChatResponse,
    )
    from epy_agent._assistant._ui.assistant import AssistantPanel

__all__ = [
    "Agent",
    "AssistantPanel",
    "ChatUnavailableError",
    "Tool",
    "ToolAction",
    "available",
    "chat_completion",
    "complete",
    "complete_request",
    "create_panel",
    "default_model",
    "list_models",
    "list_providers",
    "panel_available",
    "preferred_model",
    "preferred_provider",
]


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

    def complete_turn(messages: list[dict[str, str]], system: str) -> str:
        transcript = "\n".join(
            f"{row['role']}: {row['content']}" for row in messages
        )
        return complete(chosen, chosen_model, system, transcript)

    return complete_turn


def complete_request(
    provider_id: str, request: ChatRequest
) -> ChatResponse:
    """Send one request-level completion and return the full response.

    Unlike :func:`complete`, which returns only the answer text, this
    keeps the token tallies (cache reads and writes included), the stop
    reason and the refusal and retry handling of the provider layer, for
    callers that bill or batch.

    Args:
        provider_id: Catalog id of the provider.
        request: The request, built from ``ChatRequest``.

    Returns:
        The provider response with its usage counters.
    """
    from epy_agent._assistant._providers import registry

    return registry.complete(provider_id, request)


def create_panel(
    *,
    app_id: str,
    profile: str,
    context_provider: Callable[[], Mapping[str, Any]],
    apply_callback: Callable[[str], bool] | None = None,
    language: str = "es",
    parent: Any = None,
) -> object:
    """Open the assistant panel (requires the ``ui`` extra).

    Args:
        app_id: Identifier of the host application.
        profile: Assistant profile id.
        context_provider: Returns the active document context.
        apply_callback: Applies a proposed replacement; ``None`` hides it.
        language: Interface language.
        parent: Optional Qt parent widget.

    Returns:
        The assistant panel widget.
    """
    from epy_agent._assistant._ui.assistant import AssistantPanel

    return AssistantPanel(
        app_id=app_id,
        profile=profile,
        context_provider=context_provider,
        apply_callback=apply_callback,
        language=language,
        parent=parent,
    )


def __getattr__(name: str) -> object:
    """Resolve the Qt panel lazily, so the core imports without Qt."""
    if name == "AssistantPanel":
        from epy_agent._assistant._ui.assistant import AssistantPanel

        return AssistantPanel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def panel_available() -> bool:
    """Return whether the Qt assistant panel can be imported."""
    import importlib.util

    return (
        importlib.util.find_spec("PySide6") is not None
        and importlib.util.find_spec("epy_agent._assistant._ui.assistant")
        is not None
    )
