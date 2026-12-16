"""The only channel between epy_agent and the other ePy Suite libraries.

Consumers import every name from here and never from the package root.
Only the cheap adapters are bound eagerly; the rest resolve on first
access, so importing this door pulls neither Qt nor the provider layer
(and it cannot close an import cycle with the chat module, which reads
the preference adapters from here).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from epy_agent.epy_suite_connect._adapters import (
    get_suite_info,
    preferred_model,
    preferred_provider,
)

if TYPE_CHECKING:
    from epy_agent._api import (
        Agent,
        ChatUnavailableError,
        Tool,
        ToolAction,
        available,
        chat_completion,
        complete,
        create_panel,
        default_model,
        list_models,
        list_providers,
        panel_available,
    )
    from epy_agent._assistant._session.assistant import (
        AssistantContext,
        AssistantReply,
        AssistantSession,
    )
    from epy_agent._assistant._session.guide import (
        read_declared,
        render_workflow,
    )
    from epy_agent._assistant._ui.assistant import AssistantPanel

_LAZY = {
    "Agent": "epy_agent._api",
    "AssistantContext": "epy_agent._assistant._session.assistant",
    "AssistantPanel": "epy_agent._assistant._ui.assistant",
    "AssistantReply": "epy_agent._assistant._session.assistant",
    "AssistantSession": "epy_agent._assistant._session.assistant",
    "ChatUnavailableError": "epy_agent._api",
    "Tool": "epy_agent._api",
    "ToolAction": "epy_agent._api",
    "available": "epy_agent._api",
    "chat_completion": "epy_agent._api",
    "complete": "epy_agent._api",
    "create_panel": "epy_agent._api",
    "default_model": "epy_agent._api",
    "list_models": "epy_agent._api",
    "list_providers": "epy_agent._api",
    "panel_available": "epy_agent._api",
    "read_declared": "epy_agent._assistant._session.guide",
    "render_workflow": "epy_agent._assistant._session.guide",
}

__all__ = [
    "Agent",
    "AssistantContext",
    "AssistantPanel",
    "AssistantReply",
    "AssistantSession",
    "ChatUnavailableError",
    "Tool",
    "ToolAction",
    "available",
    "chat_completion",
    "complete",
    "create_panel",
    "default_model",
    "get_suite_info",
    "list_models",
    "list_providers",
    "panel_available",
    "preferred_model",
    "preferred_provider",
    "read_declared",
    "render_workflow",
]


def __getattr__(name: str) -> object:
    """Resolve a published name from its module on first access."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
