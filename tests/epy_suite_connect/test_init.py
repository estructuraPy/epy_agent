"""The names the door publishes, pinned, and the lazy loading of Qt."""

from __future__ import annotations

import pytest

import epy_agent.epy_suite_connect as door

DOOR_NAMES = [
    "Agent",
    "AssistantContext",
    "AssistantPanel",
    "AssistantReply",
    "AssistantSession",
    "ChatRequest",
    "ChatResponse",
    "ChatUnavailableError",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRateLimitedError",
    "ProviderRefusalError",
    "ProviderRequestError",
    "ProviderUnavailableError",
    "Tool",
    "ToolAction",
    "adopt_legacy_keys",
    "available",
    "chat_completion",
    "complete",
    "complete_request",
    "create_panel",
    "default_model",
    "delete_key",
    "fetch_models",
    "get_provider",
    "get_suite_info",
    "list_models",
    "list_providers",
    "panel_available",
    "preferred_model",
    "preferred_provider",
    "read_declared",
    "render_workflow",
    "requires_key",
    "resolve_key",
    "store_key",
]


def test_the_door_names_are_pinned() -> None:
    assert door.__all__ == DOOR_NAMES


@pytest.mark.parametrize("name", DOOR_NAMES)
def test_every_door_name_resolves(name: str) -> None:
    pytest.importorskip("PySide6")
    assert getattr(door, name) is not None
