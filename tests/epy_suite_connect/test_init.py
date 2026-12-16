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


def test_the_door_names_are_pinned() -> None:
    assert door.__all__ == DOOR_NAMES


@pytest.mark.parametrize("name", DOOR_NAMES)
def test_every_door_name_resolves(name: str) -> None:
    pytest.importorskip("PySide6")
    assert getattr(door, name) is not None
