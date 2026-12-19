"""Autonomous agent for the ePy suite.

Re-exports the one public API module; see :mod:`epy_agent._api`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from epy_agent._api import (
    Agent,
    ChatUnavailableError,
    ConfigEntryError,
    Tool,
    ToolAction,
    available,
    chat_completion,
    clear_config_caches,
    complete,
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
    preferred_model,
    preferred_provider,
    read_config,
    remove_config,
    reset_config,
    set_config_value,
    user_config_home,
    write_config,
)
from epy_agent._api import __getattr__ as __getattr__

if TYPE_CHECKING:
    from epy_agent._assistant._sessions.agent_session import AgentSession
    from epy_agent._assistant._widgets.assistant import AssistantPanel
    from epy_agent._assistant._widgets.workspace import AgentWorkspace

__version__ = "0.2.0"
"""Single source of the package version; ``pyproject.toml`` reads it."""

__all__ = [
    "Agent",
    "AgentSession",
    "AgentWorkspace",
    "AssistantPanel",
    "ChatUnavailableError",
    "ConfigEntryError",
    "Tool",
    "ToolAction",
    "__version__",
    "available",
    "chat_completion",
    "clear_config_caches",
    "complete",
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
