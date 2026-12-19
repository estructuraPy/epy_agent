"""The one public API module of epy_agent.

``epy_agent/__init__.py`` only re-exports the names defined or gathered
here, the user-editable configuration included (list, read, write,
reset). The Qt panel is resolved lazily, so importing the package never
imports Qt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from epy_agent._assistant._chats import (
    ChatUnavailableError,
    available,
    complete,
    default_model,
    list_models,
    list_providers,
    preferred_model,
    preferred_provider,
)
from epy_agent._assistant._loops._agent import Agent, Tool, ToolAction
from epy_agent._core._loaders._loader import (
    ConfigEntryError,
    clear_config_caches,
    config_catalogue,
    config_categories,
    config_schema,
    list_config,
    read_config,
    remove_config,
    reset_config,
    set_config_value,
    user_config_home,
    write_config,
)

if TYPE_CHECKING:
    from epy_agent._assistant._providers.base import (
        ChatRequest,
        ChatResponse,
    )
    from epy_agent._assistant._sessions.agent_session import AgentSession
    from epy_agent._assistant._widgets.assistant import AssistantPanel
    from epy_agent._assistant._widgets.workspace import AgentWorkspace

__all__ = [
    "Agent",
    "AgentSession",
    "AgentWorkspace",
    "AssistantPanel",
    "ChatUnavailableError",
    "ConfigEntryError",
    "Tool",
    "ToolAction",
    "available",
    "chat_completion",
    "clear_config_caches",
    "complete",
    "complete_request",
    "config_catalogue",
    "config_categories",
    "config_schema",
    "create_agent_workspace",
    "create_panel",
    "default_model",
    "list_config",
    "list_models",
    "list_providers",
    "panel_available",
    "preferred_model",
    "preferred_provider",
    "read_config",
    "remove_config",
    "reset_config",
    "set_config_value",
    "user_config_home",
    "write_config",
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
    chosen_model = (
        model or preferred_model() or default_model(chosen)
    )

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


def create_agent_workspace(
    provider: str,
    model: str,
    *,
    project_root: Path,
    language: str | None = None,
    theme: str | None = None,
    interpreter: str | None = None,
) -> object:
    """Open the agent workspace: chat, agent map and live kanban.

    Requires the ``ui`` extra. The chat drives an :class:`AgentSession`
    over ``project_root`` and the tools other packages publish.

    Args:
        provider: Provider id.
        model: Model id; the provider default when empty.
        project_root: Folder the file and Python tools are confined to.
        language: Interface language; the catalog default when omitted.
        theme: Palette name; the catalog default when omitted.
        interpreter: Python used by ``run_python``; this one by default.

    Returns:
        The workspace widget.
    """
    from epy_agent._assistant._widgets.controller import open_agent_workspace

    return open_agent_workspace(
        provider,
        model,
        project_root=project_root,
        language=language,
        theme=theme,
        interpreter=interpreter,
    )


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
    from epy_agent._assistant._widgets.assistant import AssistantPanel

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
    if name == "AgentSession":
        from epy_agent._assistant._sessions.agent_session import AgentSession

        return AgentSession
    if name == "AgentWorkspace":
        from epy_agent._assistant._widgets.workspace import AgentWorkspace

        return AgentWorkspace
    if name == "AssistantPanel":
        from epy_agent._assistant._widgets.assistant import AssistantPanel

        return AssistantPanel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def panel_available() -> bool:
    """Return whether the Qt assistant panel can be imported."""
    import importlib.util

    return (
        importlib.util.find_spec("PySide6") is not None
        and importlib.util.find_spec("epy_agent._assistant._widgets.assistant")
        is not None
    )
