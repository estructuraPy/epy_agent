"""The names the door publishes, pinned, and the lazy loading of Qt."""

from __future__ import annotations

import pytest

import epy_agent.epy_suite_connect as door

DOOR_NAMES = [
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


def test_the_door_names_are_pinned() -> None:
    assert door.__all__ == DOOR_NAMES


@pytest.mark.parametrize("name", DOOR_NAMES)
def test_every_door_name_resolves(name: str) -> None:
    pytest.importorskip("PySide6")
    assert getattr(door, name) is not None
