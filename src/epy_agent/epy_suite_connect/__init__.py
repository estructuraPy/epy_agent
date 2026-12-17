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
    LOAD_SKILL,
    SKILLS_GROUP,
    TOOLS_GROUP,
    PluginError,
    SkillSpec,
    ToolSpec,
    available_skills,
    available_tools,
    general_guidance,
    get_suite_info,
    narrow_tools,
    preferred_model,
    preferred_provider,
    register_skills,
    register_tools,
    skills_prompt,
    unregister_all,
)

if TYPE_CHECKING:
    from epy_agent._api import (
        Agent,
        AgentSession,
        AgentWorkspace,
        ChatUnavailableError,
        Tool,
        ToolAction,
        available,
        chat_completion,
        complete,
        complete_request,
        create_agent_workspace,
        create_panel,
        default_model,
        list_models,
        list_providers,
        panel_available,
    )
    from epy_agent._assistant._providers.base import (
        ChatRequest,
        ChatResponse,
        ImageAttachment,
    )
    from epy_agent._assistant._providers.credentials import (
        adopt_legacy_keys,
        delete_key,
        requires_key,
        resolve_key,
        store_key,
    )
    from epy_agent._assistant._providers.errors import (
        ProviderAuthError,
        ProviderError,
        ProviderRateLimitedError,
        ProviderRefusalError,
        ProviderRequestError,
        ProviderUnavailableError,
    )
    from epy_agent._assistant._providers.registry import (
        fetch_models,
        get_provider,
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
    "AgentSession": "epy_agent._api",
    "AgentWorkspace": "epy_agent._api",
    "AssistantContext": "epy_agent._assistant._session.assistant",
    "AssistantPanel": "epy_agent._assistant._ui.assistant",
    "AssistantReply": "epy_agent._assistant._session.assistant",
    "AssistantSession": "epy_agent._assistant._session.assistant",
    "ChatRequest": "epy_agent._assistant._providers.base",
    "ChatResponse": "epy_agent._assistant._providers.base",
    "ChatUnavailableError": "epy_agent._api",
    "ImageAttachment": "epy_agent._assistant._providers.base",
    "ProviderAuthError": "epy_agent._assistant._providers.errors",
    "ProviderError": "epy_agent._assistant._providers.errors",
    "ProviderRateLimitedError": "epy_agent._assistant._providers.errors",
    "ProviderRefusalError": "epy_agent._assistant._providers.errors",
    "ProviderRequestError": "epy_agent._assistant._providers.errors",
    "ProviderUnavailableError": "epy_agent._assistant._providers.errors",
    "Tool": "epy_agent._api",
    "ToolAction": "epy_agent._api",
    "adopt_legacy_keys": "epy_agent._assistant._providers.credentials",
    "available": "epy_agent._api",
    "chat_completion": "epy_agent._api",
    "complete": "epy_agent._api",
    "complete_request": "epy_agent._api",
    "create_agent_workspace": "epy_agent._api",
    "create_panel": "epy_agent._api",
    "default_model": "epy_agent._api",
    "delete_key": "epy_agent._assistant._providers.credentials",
    "fetch_models": "epy_agent._assistant._providers.registry",
    "get_provider": "epy_agent._assistant._providers.registry",
    "list_models": "epy_agent._api",
    "list_providers": "epy_agent._api",
    "panel_available": "epy_agent._api",
    "read_declared": "epy_agent._assistant._session.guide",
    "render_workflow": "epy_agent._assistant._session.guide",
    "requires_key": "epy_agent._assistant._providers.credentials",
    "resolve_key": "epy_agent._assistant._providers.credentials",
    "store_key": "epy_agent._assistant._providers.credentials",
}

__all__ = [
    "Agent",
    "AgentSession",
    "AgentWorkspace",
    "AssistantContext",
    "AssistantPanel",
    "AssistantReply",
    "AssistantSession",
    "ChatRequest",
    "ChatResponse",
    "ChatUnavailableError",
    "ImageAttachment",
    "LOAD_SKILL",
    "PluginError",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRateLimitedError",
    "ProviderRefusalError",
    "ProviderRequestError",
    "ProviderUnavailableError",
    "SKILLS_GROUP",
    "SkillSpec",
    "TOOLS_GROUP",
    "Tool",
    "ToolAction",
    "ToolSpec",
    "adopt_legacy_keys",
    "available",
    "available_skills",
    "available_tools",
    "chat_completion",
    "complete",
    "complete_request",
    "create_agent_workspace",
    "create_panel",
    "default_model",
    "delete_key",
    "fetch_models",
    "general_guidance",
    "get_provider",
    "get_suite_info",
    "list_models",
    "list_providers",
    "narrow_tools",
    "panel_available",
    "preferred_model",
    "preferred_provider",
    "read_declared",
    "register_skills",
    "register_tools",
    "render_workflow",
    "requires_key",
    "resolve_key",
    "skills_prompt",
    "store_key",
    "unregister_all",
]


def __getattr__(name: str) -> object:
    """Resolve a published name from its module on first access."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
