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
        ConfigEntryError,
        Tool,
        ToolAction,
        available,
        chat_completion,
        clear_config_caches,
        complete,
        complete_request,
        config_catalogue,
        config_categories,
        config_schema,
        create_agent_workspace,
        create_panel,
        default_model,
        list_config,
        list_models,
        list_providers,
        panel_available,
        read_config,
        remove_config,
        reset_config,
        set_config_value,
        user_config_home,
        write_config,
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
    from epy_agent._assistant._sessions.assistant import (
        AssistantContext,
        AssistantReply,
        AssistantSession,
    )
    from epy_agent._assistant._sessions.guide import (
        read_declared,
        render_workflow,
    )
    from epy_agent._assistant._widgets.assistant import AssistantPanel

_LAZY = {
    "Agent": "epy_agent._api",
    "AgentSession": "epy_agent._api",
    "AgentWorkspace": "epy_agent._api",
    "AssistantContext": "epy_agent._assistant._sessions.assistant",
    "AssistantPanel": "epy_agent._assistant._widgets.assistant",
    "AssistantReply": "epy_agent._assistant._sessions.assistant",
    "AssistantSession": "epy_agent._assistant._sessions.assistant",
    "ChatRequest": "epy_agent._assistant._providers.base",
    "ChatResponse": "epy_agent._assistant._providers.base",
    "ChatUnavailableError": "epy_agent._api",
    "ConfigEntryError": "epy_agent._api",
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
    "clear_config_caches": "epy_agent._api",
    "complete": "epy_agent._api",
    "complete_request": "epy_agent._api",
    "config_catalogue": "epy_agent._api",
    "config_categories": "epy_agent._api",
    "config_schema": "epy_agent._api",
    "create_agent_workspace": "epy_agent._api",
    "create_panel": "epy_agent._api",
    "default_model": "epy_agent._api",
    "delete_key": "epy_agent._assistant._providers.credentials",
    "fetch_models": "epy_agent._assistant._providers.registry",
    "get_provider": "epy_agent._assistant._providers.registry",
    "list_config": "epy_agent._api",
    "list_models": "epy_agent._api",
    "list_providers": "epy_agent._api",
    "panel_available": "epy_agent._api",
    "read_config": "epy_agent._api",
    "read_declared": "epy_agent._assistant._sessions.guide",
    "remove_config": "epy_agent._api",
    "render_workflow": "epy_agent._assistant._sessions.guide",
    "requires_key": "epy_agent._assistant._providers.credentials",
    "reset_config": "epy_agent._api",
    "resolve_key": "epy_agent._assistant._providers.credentials",
    "set_config_value": "epy_agent._api",
    "store_key": "epy_agent._assistant._providers.credentials",
    "user_config_home": "epy_agent._api",
    "write_config": "epy_agent._api",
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
    "ConfigEntryError",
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
    "clear_config_caches",
    "complete",
    "complete_request",
    "config_catalogue",
    "config_categories",
    "config_schema",
    "create_agent_workspace",
    "create_panel",
    "default_model",
    "delete_key",
    "fetch_models",
    "general_guidance",
    "get_provider",
    "get_suite_info",
    "list_config",
    "list_models",
    "list_providers",
    "narrow_tools",
    "panel_available",
    "preferred_model",
    "preferred_provider",
    "read_config",
    "read_declared",
    "register_skills",
    "register_tools",
    "remove_config",
    "render_workflow",
    "requires_key",
    "reset_config",
    "resolve_key",
    "set_config_value",
    "skills_prompt",
    "store_key",
    "unregister_all",
    "user_config_home",
    "write_config",
]


def __getattr__(name: str) -> object:
    """Resolve a published name from its module on first access."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
